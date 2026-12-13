"""Train the 7.40M control-only PertRake VAE and parameter-matched VAE ablations.

Supports three matched-capacity architectures (~7.40M parameters on 14,000 genes):
  - pertrake: HardMaskPathwayVAE with the 768-module Reactome + MSigDB C3 sparse mask (7.40M)
  - random:   HardMaskPathwayVAE with a Maslov-Sneppen degree-matched random mask (7.40M)
  - dense:    UnmaskedDenseVAE with matched factorized encoder and low-rank decoder (7.39M)
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from celldrifting import DEFAULT_ROOT
from celldrifting.vae.base_common import alignment
from celldrifting.vae.base_model import MergedPathwayVAE
from celldrifting.vae.hardmask_model import (
    HardMaskPathwayVAE,
    PERTRAKE_VAE_CONFIG,
    UnmaskedDenseVAE,
    mask_edge_sha256,
)
from celldrifting.vae.layers import objective
from celldrifting.vae.score_vae import score_split
from celldrifting.vae.train_vae import BATCH, Dataset, jsonfile, store, validate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Workspace root containing ProcessedData/tahoe_full_vae")
    ap.add_argument("--arm", choices=["pertrake", "random", "dense"], default="pertrake")
    ap.add_argument("--mask-dir", type=Path, default=None, help="Directory containing mask.npz and score_weights.npz")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for best.pt and metrics")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()

    vae_data_dir = args.root / "ProcessedData/tahoe_full_vae"
    if args.arm != "dense" and args.mask_dir is None:
        raise ValueError("--mask-dir is required for --arm pertrake or --arm random")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(2)

    align_w = 0.0 if args.arm == "dense" else 100.0
    cfg = dict(
        PERTRAKE_VAE_CONFIG,
        arm=args.arm,
        offmask_l1=0.001,
        seed=int(args.seed),
        component_initialization_stream=True,
        mask_dir=str(args.mask_dir) if args.mask_dir is not None else None,
        arch="UnmaskedDenseVAE" if args.arm == "dense" else "HardMaskPathwayVAE",
    )

    if args.arm == "dense":
        model = UnmaskedDenseVAE(cfg).cuda()
        weights = None
    else:
        mask_arr = sparse.load_npz(args.mask_dir / "mask.npz").toarray()
        cfg["mask_dir"] = args.mask_dir.name
        cfg["mask_sha256"] = mask_edge_sha256(mask_arr)
        model = HardMaskPathwayVAE(MergedPathwayVAE(mask_arr, cfg)).cuda()
        weights = torch.from_numpy(
            sparse.load_npz(args.mask_dir / "score_weights.npz").toarray().astype("f4")
        ).cuda().T

    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f"[train_pertrake_vae] arm={args.arm} seed={args.seed} params={n_params:,} ({n_params / 1e6:.2f}M)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-5, fused=True)
    jsonfile(
        args.out_dir / "config.json",
        dict(**cfg, epochs=args.epochs, batch=BATCH, beta_path=0.0004, beta_res=0.002, alignment_weight=align_w, params=n_params),
    )

    data = Dataset("train", directory=vae_data_dir)
    val = Dataset("validation", directory=vae_data_dir)
    nstep = math.ceil(data.size / BATCH)

    best = float("inf")
    step = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tick = time.monotonic()
        torch.cuda.manual_seed(args.seed + epoch)
        rows = torch.randperm(data.size, device="cuda", generator=torch.Generator(device="cuda").manual_seed(10000 + epoch))
        for batch in rows.split(BATCH):
            step += 1
            t = (step - 75) / max(nstep * args.epochs - 75, 1)
            lr = 0.01 * (0.1 + 0.9 * step / 75 if step <= 75 else 0.1 + 0.45 * (1 + math.cos(math.pi * t)))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            x, lib = data.batch(batch)
            with torch.autocast("cuda", torch.bfloat16):
                out = model(x)
            warm = min(1.0, step / 160.0)
            base, _ = objective(model, x, out, 0.0004 * warm, 0.002 * warm)
            if weights is not None and align_w > 0:
                targets = torch.log1p(x / lib * 10000.0) @ weights
                al, _ = alignment(out["m"][:, : cfg["pathways"]], targets)
                loss = base + align_w * al
            else:
                loss = base
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()

        score, by_line = validate(model, val)
        if score < best - 1e-5:
            best = score
            store(args.out_dir / "best.pt", dict(model=model.state_dict(), config=cfg, epoch=epoch, validation_nll=score), torch.save)
        elapsed = time.monotonic() - tick
        history.append(dict(epoch=epoch, step=step, nll=score, by_line=by_line, elapsed=round(elapsed, 2)))
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"[ep={epoch:02d}/{args.epochs}] val_nll={score:.5f} best={best:.5f} ({elapsed:.1f}s)", flush=True)
        jsonfile(args.out_dir / "history.json", history)

    ck = torch.load(args.out_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    del data, val
    torch.cuda.empty_cache()

    val_rec = score_split(model, "validation", directory=vae_data_dir)
    summary = dict(
        arm=args.arm,
        seed=args.seed,
        params=n_params,
        params_M=round(n_params / 1e6, 2),
        best_epoch=int(ck["epoch"]),
        best_val_nll=round(float(best), 6),
        score_split_validation=val_rec,
        wall_seconds=round(time.time() - t0, 1),
    )
    jsonfile(args.out_dir / "val_summary.json", summary)
    print(f"DONE arm={args.arm} seed={args.seed} in {time.time() - t0:.1f}s | best_nll={best:.5f}", flush=True)


if __name__ == "__main__":
    main()
