"""Evaluate 'No Gene Anchor' ablation (Protocol Baseline mean + PertRake Poisson-IPF readout)
on Full Tahoe test_locked under Protocol v2-2a.

Replaces PertRake's learned Basal-Gated Population Anchor target pi_hat_pert with the exact
locked Protocol Baseline mean (mean_effect_baseline.npy / 10000.0) while keeping the identical
frozen HardMaskPathwayVAE DMSO positive support Q_0 and Calibrated Poisson-IPF readout.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/home/shy/PertRake")
sys.path.insert(0, str(ROOT))

from celldrifting import GEN_DIR, write_json
from celldrifting.evaluation.evaluate import evaluate_predictions
from celldrifting.model.infer import CellDriftingPredictor, _evaluation_vae, _load_population_ensemble

OUT_DIR = ROOT / "Runs" / "Fig4_pertrake"
POP_CKPT = Path("/home/shy/CellDee/Runs/Fig4_ablation/pop_C3_fcfp4_only_seed42/best.pt")


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_json = OUT_DIR / "test_no_gene_anchor.json"
    out_raw = OUT_DIR / "no_gene_anchor_raw.parquet"

    device = torch.device("cuda")
    directory = ROOT / GEN_DIR
    ref = directory / "eval_reference" / "test_locked"
    manifest = pd.read_parquet(ref / "public_manifest.parquet").sort_values("local_idx")
    baseline_cp10k = np.load(ref / "mean_effect_baseline.npy", allow_pickle=False)
    assert baseline_cp10k.shape == (len(manifest), 14000), baseline_cp10k.shape
    assert np.isfinite(baseline_cp10k).all() and (baseline_cp10k >= 0).all()
    row_sums = baseline_cp10k.sum(axis=1)
    assert np.allclose(row_sums, 10000.0, atol=1e-4), (row_sums.min(), row_sums.max())

    # Initialize exact PertRake predictor (VAE + DMSO libraries + IPF), then swap targets to Protocol Baseline
    population = _load_population_ensemble(POP_CKPT, device)
    vae = _evaluation_vae(ROOT, device)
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
