"""Evaluate 'No Gene Anchor' ablation (Protocol Baseline mean + PertRake Poisson-IPF readout)
on Full Tahoe test_locked under Protocol v2-2a.

Replaces PertRake's learned Basal-Gated Population Anchor target pi_hat_pert with the exact
locked Protocol Baseline mean (mean_effect_baseline.npy / 10000.0) while keeping the identical
frozen HardMaskPathwayVAE DMSO positive support Q_0 and Calibrated Poisson-IPF readout.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("CELLDRIFTING_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))

from celldrifting import GEN_DIR, write_json
from celldrifting.evaluation.evaluate import evaluate_predictions
from celldrifting.model.infer import CellDriftingPredictor, _evaluation_vae, _load_population_ensemble


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--pop-ckpt", type=Path, default=None,
                        help="PertRake anchor checkpoint (default: <root>/Runs/pertrake_anchor/seed42/best.pt)")
    parser.add_argument("--vae-ckpt", type=Path, default=None,
                        help="PertRake VAE checkpoint (default: CELLDRIFTING_VAE_CKPT or <root>/Runs/pertrake_vae/seed42/best.pt)")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    t0 = time.time()
    root = args.root.resolve()
    out_dir = (args.out_dir or root / "Runs" / "ablation_no_gene_anchor").resolve()
    pop_ckpt = (args.pop_ckpt or Path(os.environ.get("PERTRAKE_POP_CKPT", root / "Runs/pertrake_anchor/seed42/best.pt"))).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "test_no_gene_anchor.json"
    out_raw = out_dir / "no_gene_anchor_raw.parquet"

    device = torch.device(args.device)
    directory = root / GEN_DIR
    ref = directory / "eval_reference" / "test_locked"
    manifest = pd.read_parquet(ref / "public_manifest.parquet").sort_values("local_idx")
    baseline_cp10k = np.load(ref / "mean_effect_baseline.npy", allow_pickle=False)
    assert baseline_cp10k.shape == (len(manifest), 14000), baseline_cp10k.shape
    assert np.isfinite(baseline_cp10k).all() and (baseline_cp10k >= 0).all()
    row_sums = baseline_cp10k.sum(axis=1)
    assert np.allclose(row_sums, 10000.0, atol=1e-4), (row_sums.min(), row_sums.max())

    # Initialize exact PertRake predictor (VAE + DMSO libraries + IPF), then swap targets to Protocol Baseline
    population = _load_population_ensemble(pop_ckpt, device)
    vae = _evaluation_vae(root, device, vae_ckpt=args.vae_ckpt)
    predictor = CellDriftingPredictor(
        directory, manifest, population, vae,
        device=device, split="test_locked",
        drifting=None, calibrate_mean=True,
        decode_batch_size=256, readout_mode="poisson_ipf",
    )
    del population

    assert np.array_equal(predictor.ids.to_numpy(), manifest.cond_id.to_numpy())
    pb_targets = torch.from_numpy((baseline_cp10k / 10000.0).astype(np.float32))
    assert pb_targets.shape == predictor.targets.shape
    predictor.targets = pb_targets
    print(f"[START] No Gene Anchor (Protocol Baseline + Poisson-IPF) | conds={len(manifest)}", flush=True)

    report = evaluate_predictions(ref, predictor, scale="cp10k", batch_size=32, raw_out=out_raw)
    write_json(out_json, report)

    print(
        f"[DONE] No Gene Anchor | overall={report['overall_score']:.6f} | "
        f"co={report['tasks']['combo']['score']:.3f} nl={report['tasks']['new_line']['score']:.3f} "
        f"nd={report['tasks']['new_drug']['score']:.3f} dn={report['tasks']['double_new']['score']:.3f} | "
        f"elapsed={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
