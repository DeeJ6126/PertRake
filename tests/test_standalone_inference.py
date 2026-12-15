"""Unit tests for the standalone PertRake inference pipeline (CPU, zero Tahoe workspace)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import sparse

from celldrifting.model.pop_head import FROZEN_SIMPLIFIED_MODEL_CONFIG, StructuredPopResponseNet
from celldrifting.model.standalone import PertRakePipeline, floored_raking_kl
from celldrifting.vae.base_model import MergedPathwayVAE
from celldrifting.vae.hardmask_model import HardMaskPathwayVAE, PERTRAKE_VAE_CONFIG, mask_edge_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
MASK_DIR = REPO_ROOT / "Runs/pertrake_mask_768"
GENE_AXIS = REPO_ROOT / "Runs/Tahoe_full_features_20261121/gene_axis_14000.csv"


def _build_synthetic_bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "tahoe100m"
    (bundle / "vae").mkdir(parents=True)
    (bundle / "anchor").mkdir(parents=True)
    shutil.copytree(MASK_DIR, bundle / "pertrake_mask_768")
    shutil.copy2(GENE_AXIS, bundle / "gene_axis_14000.csv")

    mask_arr = sparse.load_npz(bundle / "pertrake_mask_768/mask.npz").toarray()
    cfg = dict(PERTRAKE_VAE_CONFIG)
    cfg["mask_dir"] = "pertrake_mask_768"
    cfg["mask_sha256"] = mask_edge_sha256(mask_arr)
    vae = HardMaskPathwayVAE(MergedPathwayVAE(mask_arr, cfg))
    torch.save({"model": vae.state_dict(), "config": cfg, "epoch": 1, "validation_nll": 0.2}, bundle / "vae/pertrake_vae_seed42.pt")

    anchor = StructuredPopResponseNet(view_dims={"ecfp4_count": 2048}, **FROZEN_SIMPLIFIED_MODEL_CONFIG)
    torch.save({"model": anchor.state_dict(), "config": anchor.config, "epoch": 1}, bundle / "anchor/anchor_seed42.pt")

    np.savez(
        bundle / "train_latent_stats.npz",
        dmso_mean=np.zeros(1024, dtype=np.float64),
        dmso_std=np.ones(1024, dtype=np.float64),
    )
    np.savez(
        bundle / "pca_64.npz",
        center=np.zeros(14000, dtype=np.float64),
        basis=np.zeros((14000, 64), dtype=np.float64),
        scale=np.ones(64, dtype=np.float64),
    )
    np.savez(
        bundle / "ecfp4_count_scaler.npz",
        mean=np.zeros(2048, dtype=np.float32),
        std=np.ones(2048, dtype=np.float32),
        clip_z=np.float32(10.0),
        fp_radius=np.int64(2),
        fp_size=np.int64(2048),
        include_chirality=np.bool_(True),
        log1p=np.bool_(True),
    )
    return tmp_path


def test_standalone_pipeline_end_to_end_cpu(tmp_path: Path) -> None:
    bundle_root = _build_synthetic_bundle(tmp_path)
    pipe = PertRakePipeline.from_pretrained(bundle_root, seeds=(42,), device="cpu")
    assert pipe.n_genes == 14000

    rng = np.random.default_rng(0)
    dmso = sparse.random(16, 14000, density=0.05, format="csr", random_state=0)
    dmso.data = rng.integers(1, 5, size=dmso.nnz).astype(np.float32)

    ecfp4 = rng.normal(size=2048).astype(np.float32)
    out = pipe.predict(dmso, ecfp4_standardized=ecfp4, dose_uM=5.0, n_cells=16, seed=71042)
    cells = out["cells_cp10k"]
    assert cells.shape == (16, 14000)
    assert cells.dtype == np.float32
    assert np.isfinite(cells).all() and (cells >= 0).all()
    assert np.allclose(cells.sum(axis=1), 10000.0, atol=1e-2)
    # [4, 4] Poisson-IPF enforces tight gene-marginal alignment with target_cp10k
    l1 = float(np.abs(cells.mean(axis=0) - out["target_cp10k"]).sum() / 10000.0)
    assert l1 < 1e-3, f"Expected tight IPF marginal alignment, got L1={l1}"
    assert out["raking_kl"] >= 0.0


def test_floored_raking_kl_nonnegative() -> None:
    p = np.array([0.5, 0.5, 0.0])
    q = np.array([0.25, 0.75, 0.0])
    kl = floored_raking_kl(p, q)
    assert kl > 0.0
    assert np.isclose(floored_raking_kl(p, p), 0.0, atol=1e-12)
