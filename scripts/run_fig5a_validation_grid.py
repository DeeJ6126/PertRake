"""Validation-set 7x7 [k_pre, k_post] raking convergence scan (Fig. 5a).

Evaluates all 5,762 validation New line conditions (6 validation cell lines) across
3 training seeds (42, 43, 44) x 3 sampling draws (71042, 71043, 71044) against the
official validation SWD references, using the production ``ipf_balance`` step and
the official New line hierarchy (plate -> drug -> dose -> parent_group -> line).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from celldrifting import DEFAULT_ROOT, GEN_DIR, write_json
from celldrifting.evaluation.protocol import N_PRED_CELLS
from celldrifting.model import ipf_balance, load_frozen_vae
from celldrifting.model.infer import CellDriftingPredictor, _load_population_ensemble

TRAIN_SEEDS = (42, 43, 44)
EVAL_SEEDS = (71042, 71043, 71044)


def raking_steps(q: torch.Tensor, target: torch.Tensor, normalize_zero: bool):
    """Yield k = 0..6 guarded IPF steps sharing production ``ipf_balance``."""
    p = q.clamp_min(0.0)
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-12)
    t = target.clamp_min(0.0)
    t = t / t.sum().clamp_min(1e-12)
    yield p if normalize_zero else q
    cur = p
    for _ in range(1, 7):
        cur = ipf_balance(cur, t, steps=1, eps=1e-12)
        yield cur


def apply_poisson(q: torch.Tensor, dmso_lib: np.ndarray, eval_seed: int, cond_id: int, device: torch.device):
    rng = np.random.default_rng([eval_seed, cond_id, 17])
    sizes = rng.choice(dmso_lib, N_PRED_CELLS, replace=True)
    mu = (q * torch.as_tensor(sizes, device=device, dtype=torch.float32)[:, None]).clamp_min_(0.0)
    seed = (eval_seed * 1000003 + cond_id) & 0x7FFFFFFFFFFFFFFF
    gen = torch.Generator(device=device).manual_seed(seed)
    counts = torch.poisson(mu, generator=gen)
    rs = counts.sum(dim=-1, keepdim=True)
    return torch.where(rs > 0, counts / rs.clamp_min(1e-12), q)


def load_pca(gen_dir: Path, val_ref: Path, device: torch.device):
    pca_path = val_ref / "pca_64.npz"
    if not pca_path.exists():
        pca_path = gen_dir / "eval_reference/pca_64.npz"
    with np.load(pca_path) as p:
        return tuple(
            torch.as_tensor(p[k], device=device, dtype=torch.float32)
            for k in ("center", "basis", "scale", "directions")
        )


def _file_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


@torch.inference_mode()
def run_seed(
    root: Path,
    vae_ckpt: Path,
    pop_ckpt: Path,
    out_dir: Path,
    train_seed: int,
    vae_dir: Path | None = None,
    device_name: str = "cuda",
    max_conds: int = 0,
) -> None:
    device = torch.device(device_name)
    gen_dir = root / GEN_DIR
    val_ref = gen_dir / "eval_reference/validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(val_ref / "public_manifest.parquet").sort_values("local_idx").reset_index(drop=True)
    nl_df = manifest.loc[manifest["task"] == "new_line"].reset_index(drop=True)
    if max_conds > 0:
        nl_df = nl_df.iloc[:max_conds].reset_index(drop=True)

    n_cond = len(nl_df)
    run_sig = {
        "train_seed": int(train_seed),
        "n_cond": int(n_cond),
        "vae_sha": _file_fingerprint(vae_ckpt),
        "pop_sha": _file_fingerprint(pop_ckpt),
    }

    vae = load_frozen_vae(vae_ckpt, vae_dir=vae_dir or root / "ProcessedData/tahoe_full_vae", device=device)
    pop_ens = _load_population_ensemble(pop_ckpt, device)
    model = CellDriftingPredictor(
        gen_dir, manifest, pop_ens, vae, device=device, split="validation", readout_mode="poisson_ipf",
    )
    center, basis, scale, directions = load_pca(gen_dir, val_ref, device)
    dir_t = directions.T.contiguous()
    proj_mat = ((basis / scale[None, :]) @ dir_t).contiguous()
    proj_bias = (center @ proj_mat).contiguous()

    local_idxs = nl_df["local_idx"].to_numpy(dtype=np.int64)
    cond_ids = nl_df["cond_id"].to_numpy(dtype=np.int64)
    pool_ids = nl_df["dmso_pool_id"].to_numpy(dtype=np.int64)
    target_rows = pd.Index(manifest["cond_id"].to_numpy()).get_indexer(cond_ids)

    prefix = f"smoke_{n_cond}_" if max_conds > 0 else ""
    for es in EVAL_SEEDS:
        swd_file = out_dir / f"{prefix}swd_{train_seed}_{es}.npy"
        l1_file = out_dir / f"{prefix}l1_{train_seed}_{es}.npy"
        meta_file = out_dir / f"{prefix}meta_{train_seed}_{es}.json"
        if (
            max_conds == 0
            and swd_file.exists()
            and l1_file.exists()
            and meta_file.exists()
            and json.loads(meta_file.read_text(encoding="utf-8")) == {**run_sig, "eval_seed": int(es)}
        ):
            continue

        t0 = time.time()
        model.seed = int(es)
        model.pool_cache.clear()

        with np.load(val_ref / f"swd_ref_{es}.npz") as ref_npz:
            indptr = ref_npz["indptr"]
            real_pc_all = ref_npz["real_pc"]
            swd_mat = np.empty((n_cond, 49), dtype=np.float32)
            l1_mat = np.empty((n_cond, 49), dtype=np.float32)

            for idx_i in range(n_cond):
                lidx = int(local_idxs[idx_i])
                cid = int(cond_ids[idx_i])
                pid = int(pool_ids[idx_i])
                trow = int(target_rows[idx_i])

                s0, s1 = int(indptr[lidx]), int(indptr[lidx + 1])
                m = s1 - s0
                real_pc = torch.as_tensor(real_pc_all[s0:s1], device=device, dtype=torch.float32)
                truth_sorted = (real_pc @ dir_t).sort(dim=0).values

                target = model.targets[trow].to(device=device, dtype=torch.float32)
                anchor = target.clamp_min(0.0)
                anchor = anchor / anchor.sum().clamp_min(1e-12)
                q0 = model._pool(pid).to(device=device, dtype=torch.float32)
                dmso_lib = model.dmso_libraries[pid]

                swd_rows, l1_rows = [], []
                for q in raking_steps(q0, target, True):
                    sample = apply_poisson(q, dmso_lib, int(es), cid, device)
                    ends = torch.stack(list(raking_steps(sample, target, False)), dim=0)
                    l1_7 = (ends.mean(dim=1) - anchor[None, :]).abs().sum(dim=-1)
                    x_log = torch.log1p((ends[:, :m, :] * 10000.0).clamp_min(0.0))
                    proj_7 = x_log.reshape(7 * m, -1) @ proj_mat - proj_bias[None, :]
                    est_sorted = proj_7.view(7, m, -1).sort(dim=1).values
                    swd_7 = (est_sorted - truth_sorted[None, :, :]).abs().mean(dim=(1, 2))
                    swd_rows.append(swd_7)
                    l1_rows.append(l1_7)

                swd_mat[idx_i] = torch.cat(swd_rows, dim=0).cpu().numpy()
                l1_mat[idx_i] = torch.cat(l1_rows, dim=0).cpu().numpy()

        tmp_s, tmp_l = swd_file.with_suffix(".tmp.npy"), l1_file.with_suffix(".tmp.npy")
        np.save(tmp_s, swd_mat)
        np.save(tmp_l, l1_mat)
        tmp_s.replace(swd_file)
        tmp_l.replace(l1_file)
        write_json(meta_file, {**run_sig, "eval_seed": int(es)})
        print(f"[seed={train_seed} es={es}] Saved {n_cond} conditions in {time.time() - t0:.1f}s.", flush=True)


def hierarchical_mean(df_meta: pd.DataFrame, mat_cond_49: np.ndarray) -> np.ndarray:
    """Official hierarchical equal-weight average for New line: plate -> drug -> dose -> parent_group -> line."""
    cols = [f"g{k}" for k in range(49)]
    df = df_meta[["line", "parent_group", "dose", "drug"]].copy()
    for k in range(49):
        df[cols[k]] = mat_cond_49[:, k]
    by_drug = df.groupby(["line", "parent_group", "dose", "drug"], observed=True)[cols].mean()
    by_dose = by_drug.groupby(["line", "parent_group", "dose"], observed=True)[cols].mean()
    by_parent = by_dose.groupby(["line", "parent_group"], observed=True)[cols].mean()
    by_line = by_parent.groupby(["line"], observed=True)[cols].mean()
    return by_line.mean(axis=0).to_numpy(dtype=np.float64)


def combine(root: Path, out_dir: Path) -> None:
    val_ref = root / GEN_DIR / "eval_reference/validation"
    manifest = pd.read_parquet(val_ref / "public_manifest.parquet").sort_values("local_idx").reset_index(drop=True)
    nl_df = manifest.loc[manifest["task"] == "new_line"].reset_index(drop=True)
    n_cond = len(nl_df)

    swd_runs, l1_runs, swd_h_runs, l1_h_runs = [], [], [], []
    for ts in TRAIN_SEEDS:
        ts_swd, ts_l1, ts_h_swd, ts_h_l1 = [], [], [], []
        for es in EVAL_SEEDS:
            s_arr = np.load(out_dir / f"swd_{ts}_{es}.npy")
            l_arr = np.load(out_dir / f"l1_{ts}_{es}.npy")
            assert s_arr.shape == (n_cond, 49) and l_arr.shape == (n_cond, 49)
            ts_swd.append(s_arr.mean(axis=0, dtype=np.float64))
            ts_l1.append(l_arr.mean(axis=0, dtype=np.float64))
            ts_h_swd.append(hierarchical_mean(nl_df, s_arr))
            ts_h_l1.append(hierarchical_mean(nl_df, l_arr))
        swd_runs.append(np.mean(ts_swd, axis=0))
        l1_runs.append(np.mean(ts_l1, axis=0))
        swd_h_runs.append(np.mean(ts_h_swd, axis=0))
        l1_h_runs.append(np.mean(ts_h_l1, axis=0))

    def save_surface(vec: np.ndarray, col_name: str, path: Path) -> None:
        pd.DataFrame([{"pre": k // 7, "post": k % 7, col_name: float(vec[k])} for k in range(49)]).to_csv(path, index=False)

    mean_swd, sd_swd = np.mean(swd_runs, axis=0), np.std(swd_runs, axis=0, ddof=1)
    mean_l1, sd_l1 = np.mean(l1_runs, axis=0), np.std(l1_runs, axis=0, ddof=1)
    mean_h_swd, sd_h_swd = np.mean(swd_h_runs, axis=0), np.std(swd_h_runs, axis=0, ddof=1)
    mean_h_l1, sd_h_l1 = np.mean(l1_h_runs, axis=0), np.std(l1_h_runs, axis=0, ddof=1)
    save_surface(mean_h_swd, "mean_swd", out_dir / "fig5a_swd_surface.csv")
    save_surface(mean_h_l1, "mean_l1", out_dir / "fig5a_l1_surface.csv")

    summary = {
        "split": "validation",
        "task": "new_line",
        "n_conditions": int(n_cond),
        "validation_lines": sorted(nl_df["line"].unique().tolist()),
        "n_train_seeds": len(TRAIN_SEEDS),
        "n_eval_seeds": len(EVAL_SEEDS),
        "hierarchy": "plate -> drug -> dose -> parent_group -> line",
        "hierarchical": {
            "swd": {f"{k // 7}_{k % 7}": float(mean_h_swd[k]) for k in (0, 4, 7, 28, 32, 48)},
            "swd_sd": {f"{k // 7}_{k % 7}": float(sd_h_swd[k]) for k in (0, 4, 7, 28, 32, 48)},
            "l1": {f"{k // 7}_{k % 7}": float(mean_h_l1[k]) for k in (0, 4, 7, 28, 32, 48)},
            "l1_sd": {f"{k // 7}_{k % 7}": float(sd_h_l1[k]) for k in (0, 4, 7, 28, 32, 48)},
            "delta_swd_44_to_66": float(mean_h_swd[32] - mean_h_swd[48]),
            "argmin_swd": [int(np.argmin(mean_h_swd) // 7), int(np.argmin(mean_h_swd) % 7), float(np.min(mean_h_swd))],
        },
        "unweighted": {
            "swd": {f"{k // 7}_{k % 7}": float(mean_swd[k]) for k in (0, 4, 7, 28, 32, 48)},
            "swd_sd": {f"{k // 7}_{k % 7}": float(sd_swd[k]) for k in (0, 4, 7, 28, 32, 48)},
            "l1": {f"{k // 7}_{k % 7}": float(mean_l1[k]) for k in (0, 4, 7, 28, 32, 48)},
            "l1_sd": {f"{k // 7}_{k % 7}": float(sd_l1[k]) for k in (0, 4, 7, 28, 32, 48)},
        },
    }
    write_json(out_dir / "fig5a_validation_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["score", "combine"])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vae-ckpt", type=Path, default=None)
    ap.add_argument("--vae-dir", type=Path, default=None)
    ap.add_argument("--pop-ckpt", type=Path, default=None)
    ap.add_argument("--train-seed", type=int, choices=list(TRAIN_SEEDS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-conds", type=int, default=0)
    args = ap.parse_args()

    if args.stage == "score":
        if args.vae_ckpt is None or args.pop_ckpt is None or args.train_seed is None:
            raise ValueError("--vae-ckpt, --pop-ckpt, and --train-seed are required for stage=score")
        run_seed(
            args.root,
            args.vae_ckpt,
            args.pop_ckpt,
            args.out,
            args.train_seed,
            vae_dir=args.vae_dir,
            device_name=args.device,
            max_conds=args.max_conds,
        )
    else:
        combine(args.root, args.out)


if __name__ == "__main__":
    main()
