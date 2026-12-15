"""Standalone single-cell inference pipeline for PertRake Hugging Face releases.

Loads a self-contained PertRake release directory (either downloaded via
``huggingface_hub.snapshot_download`` or stored locally) and generates calibrated
single-cell CP10K perturbation profiles from raw DMSO control counts, a compound
SMILES string (or precomputed ECFP4-count vector), and a dose in {0.05, 0.5, 5.0} uM
without requiring the full Tahoe-100M workspace.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from ..evaluation.metrics import sparse_cp10k
from ..vae.base_model import MergedPathwayVAE
from ..vae.hardmask_model import HardMaskPathwayVAE, mask_edge_sha256
from . import encode_dose_features, ipf_balance
from .pop_head import _load_population

DEFAULT_HF_SUBDIR = "tahoe100m"
SUPPORTED_DOSES = (0.05, 0.5, 5.0)


def featurize_smiles_ecfp4_count(
    smiles: str | Sequence[str],
    mean: np.ndarray,
    std: np.ndarray,
    *,
    clip_z: float = 10.0,
    fp_radius: int = 2,
    fp_size: int = 2048,
    include_chirality: bool = True,
) -> np.ndarray:
    """Compute training-standardized chiral log1p ECFP4-count fingerprint(s) from SMILES."""
    try:
        from rdkit import Chem, rdBase
        from rdkit.Chem import AllChem
        try:
            from rdkit.Chem import rdFingerprintGenerator
        except ImportError:
            rdFingerprintGenerator = None
    except ImportError as exc:
        raise ImportError(
            "RDKit is required to featurize SMILES strings. Install via `pip install rdkit` "
            "or `pip install -e '.[chemistry]'`."
        ) from exc

    components = [smiles] if isinstance(smiles, str) else list(smiles)
    if not components or any(not isinstance(s, str) or not s.strip() for s in components):
        raise ValueError("Provide a non-empty SMILES string or sequence of component SMILES")

    get_morgan = getattr(rdFingerprintGenerator, "GetMorganGenerator", None) if rdFingerprintGenerator else None
    generator = (
        get_morgan(radius=int(fp_radius), fpSize=int(fp_size), includeChirality=bool(include_chirality))
        if get_morgan is not None
        else None
    )

    per_component = []
    block = None if generator is not None else rdBase.BlockLogs()
    try:
        for smi in components:
            mol = Chem.MolFromSmiles(smi.strip())
            if mol is None or not mol.GetNumAtoms():
                raise ValueError(f"RDKit could not parse SMILES: {smi!r}")
            if generator is not None:
                fp = generator.GetCountFingerprint(mol)
            else:
                fp = AllChem.GetHashedMorganFingerprint(
                    mol, int(fp_radius), nBits=int(fp_size), useChirality=bool(include_chirality)
                )
            counts = np.zeros(int(fp_size), dtype=np.float32)
            for bit, cnt in fp.GetNonzeroElements().items():
                counts[bit] = cnt
            per_component.append(np.log1p(counts))
    finally:
        del block

    raw = np.mean(per_component, axis=0, dtype=np.float64)
    z = (raw - np.asarray(mean, dtype=np.float64)) / np.asarray(std, dtype=np.float64)
    if clip_z is not None:
        np.clip(z, -float(clip_z), float(clip_z), out=z)
    return z.astype(np.float32)


def floored_raking_kl(pi_pert: np.ndarray, q0_mean: np.ndarray, eps: float = 1e-12) -> float:
    """Compute floored gene-marginal Raking KL divergence D_{KL,eps}(pi_pert || q0_mean) in nats."""
    pi = np.asarray(pi_pert, dtype=np.float64)
    q0 = np.asarray(q0_mean, dtype=np.float64)
    pos = pi > 0.0
    if not np.any(pos):
        return 0.0
    return float(np.sum(pi[pos] * np.log(pi[pos] / np.maximum(q0[pos], eps))))


def _to_csr(matrix) -> sparse.csr_matrix:
    if sparse.issparse(matrix):
        csr = matrix.tocsr().astype(np.float32, copy=False)
    else:
        arr = np.asarray(matrix, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D count matrix (n_cells, n_genes), got shape {arr.shape}")
        csr = sparse.csr_matrix(arr)
    if csr.shape[0] < 1:
        raise ValueError("DMSO control matrix must contain at least one cell")
    if csr.data.size and (not np.isfinite(csr.data).all() or np.any(csr.data < 0)):
        raise ValueError("DMSO control counts must be finite and non-negative")
    return csr


def _load_sanitized_vae(vae_ckpt_path: Path, bundle_dir: Path, device: torch.device) -> HardMaskPathwayVAE:
    state = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(state["config"])
    mask_rel = cfg.get("mask_dir", "pertrake_mask_768")
    mask_dir = Path(mask_rel)
    if not (mask_dir / "mask.npz").is_file():
        for probe in (bundle_dir / mask_rel, bundle_dir / mask_dir.name, bundle_dir / "pertrake_mask_768"):
            if (probe / "mask.npz").is_file():
                mask_dir = probe
                break
    if not (mask_dir / "mask.npz").is_file():
        raise FileNotFoundError(f"Could not locate mask.npz for PertRake VAE under {bundle_dir}")

    mask_arr = sparse.load_npz(mask_dir / "mask.npz").toarray()
    model = HardMaskPathwayVAE(MergedPathwayVAE(mask_arr, cfg))
    expected_sha = cfg.get("mask_sha256")
    if expected_sha is not None:
        actual_sha = mask_edge_sha256(model.member_indices)
        if actual_sha != expected_sha:
            raise ValueError(f"Mask SHA-256 mismatch: expected {expected_sha[:12]}, got {actual_sha[:12]}")
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).float().eval().requires_grad_(False)


class PertRakePipeline:
    """Self-contained PertRake inference pipeline (frozen VAE + Population Anchor + [4, 4] Poisson-IPF)."""

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        seeds: Sequence[int] = (42,),
        device: str | torch.device | None = None,
        subdir: str = DEFAULT_HF_SUBDIR,
    ) -> None:
        root = Path(bundle_dir)
        self.bundle_dir = (root / subdir) if (root / subdir / "gene_axis_14000.csv").is_file() else root
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.genes = pd.read_csv(self.bundle_dir / "gene_axis_14000.csv")
        self.n_genes = len(self.genes)

        self.vae = _load_sanitized_vae(
            self.bundle_dir / "vae/pertrake_vae_seed42.pt", self.bundle_dir, self.device
        )

        self.seeds = tuple(int(s) for s in seeds)
        if not self.seeds:
            raise ValueError("Provide at least one anchor seed from (42, 43, 44)")
        self.anchors = [
            _load_population(self.bundle_dir / f"anchor/anchor_seed{s}.pt", self.device) for s in self.seeds
        ]

        with np.load(self.bundle_dir / "train_latent_stats.npz") as f:
            self.dmso_z_mean_ref = np.asarray(f["dmso_mean"], dtype=np.float64)
            self.dmso_z_std_ref = np.asarray(f["dmso_std"], dtype=np.float64)

        with np.load(self.bundle_dir / "pca_64.npz") as f:
            self.pca = {k: np.asarray(f[k], dtype=np.float64) for k in ("center", "basis", "scale")}

        with np.load(self.bundle_dir / "ecfp4_count_scaler.npz") as f:
            self.ecfp4_mean = np.asarray(f["mean"], dtype=np.float64)
            self.ecfp4_std = np.asarray(f["std"], dtype=np.float64)
            self.ecfp4_clip_z = float(f["clip_z"])
            self.fp_radius = int(f["fp_radius"])
            self.fp_size = int(f["fp_size"])
            self.include_chirality = bool(f["include_chirality"])

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_path: str | Path,
        *,
        seeds: Sequence[int] = (42,),
        device: str | torch.device | None = None,
        revision: str | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
    ) -> "PertRakePipeline":
        """Load PertRake from a local directory or a Hugging Face Hub repository."""
        local_candidate = Path(repo_id_or_path)
        if local_candidate.is_dir():
            return cls(local_candidate, seeds=seeds, device=device)

        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "huggingface_hub is required to download checkpoints from Hugging Face. "
                "Install via `pip install huggingface_hub`."
            ) from exc

        allow = [
            "manifest.json",
            f"{DEFAULT_HF_SUBDIR}/vae/pertrake_vae_seed42.pt",
            f"{DEFAULT_HF_SUBDIR}/pertrake_mask_768/*",
            f"{DEFAULT_HF_SUBDIR}/gene_axis_14000.csv",
            f"{DEFAULT_HF_SUBDIR}/train_latent_stats.npz",
            f"{DEFAULT_HF_SUBDIR}/pca_64.npz",
            f"{DEFAULT_HF_SUBDIR}/ecfp4_count_scaler.npz",
            *[f"{DEFAULT_HF_SUBDIR}/anchor/anchor_seed{int(s)}.pt" for s in seeds],
        ]
        downloaded = snapshot_download(
            repo_id=str(repo_id_or_path),
            revision=revision,
            token=token,
            cache_dir=cache_dir,
            allow_patterns=allow,
        )
        return cls(downloaded, seeds=seeds, device=device)

    @torch.inference_mode()
    def encode_dmso_pool(self, dmso_counts, *, batch_size: int = 512) -> dict[str, np.ndarray]:
        """Compute PertRake VAE latents, standardized moments, CP10K mean, and 64D PCA summary."""
        csr = _to_csr(dmso_counts)
        if csr.shape[1] != self.n_genes:
            raise ValueError(f"Expected {self.n_genes} genes aligned to gene_axis_14000.csv, got {csr.shape[1]}")

        row_sums = np.asarray(csr.sum(axis=1, dtype=np.float64)).ravel()
        if np.any(row_sums <= 0):
            raise ValueError("Every DMSO control cell must have positive total count on the 14,000-gene axis")

        mu_chunks = []
        for start in range(0, csr.shape[0], batch_size):
            x = torch.as_tensor(csr[start:start + batch_size].toarray(), dtype=torch.float32, device=self.device)
            mu, _ = self.vae.encode(x)
            mu_chunks.append(mu.cpu().numpy())
        mu_all = np.concatenate(mu_chunks, axis=0).astype(np.float64)

        dmso_z_mean = ((mu_all.mean(axis=0) - self.dmso_z_mean_ref) / self.dmso_z_std_ref).astype(np.float32)
        dmso_z_std = (mu_all.std(axis=0, ddof=0) / self.dmso_z_std_ref).astype(np.float32)
        dmso_cp10k = np.asarray(sparse_cp10k(csr, row_sums).mean(axis=0), dtype=np.float64).ravel().astype(np.float32)
        # Compute 64D PCA projection in float64 PyTorch (matches pca_project bit-for-bit
        # and avoids MKL/OpenMP dual-runtime aborts on Windows Conda installations).
        log_mean = torch.log1p(torch.as_tensor(dmso_cp10k, dtype=torch.float64))
        center = torch.as_tensor(self.pca["center"], dtype=torch.float64)
        basis = torch.as_tensor(self.pca["basis"], dtype=torch.float64)
        scale = torch.as_tensor(self.pca["scale"], dtype=torch.float64)
        dmso_pca64 = (((log_mean - center) @ basis) / scale).numpy().astype(np.float32)
        return {
            "mu": mu_all.astype(np.float32),
            "dmso_z_mean": dmso_z_mean,
            "dmso_z_std": dmso_z_std,
            "dmso_cp10k": dmso_cp10k,
            "dmso_pca64": dmso_pca64,
            "library_sizes": row_sums.astype(np.float32),
        }

    def featurize_smiles(self, smiles: str | Sequence[str]) -> np.ndarray:
        """Convert SMILES into the training-standardized 2,048-d chiral ECFP4-count vector."""
        return featurize_smiles_ecfp4_count(
            smiles,
            self.ecfp4_mean,
            self.ecfp4_std,
            clip_z=self.ecfp4_clip_z,
            fp_radius=self.fp_radius,
            fp_size=self.fp_size,
            include_chirality=self.include_chirality,
        )

    @torch.inference_mode()
    def predict(
        self,
        dmso_counts,
        *,
        smiles: str | Sequence[str] | None = None,
        ecfp4_standardized: np.ndarray | None = None,
        dose_uM: float = 5.0,
        library_sizes: np.ndarray | None = None,
        n_cells: int = 256,
        pre_steps: int = 4,
        post_steps: int = 4,
        poisson_sample: bool = True,
        seed: int = 71042,
        pool_cache: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray | float]:
        """Predict calibrated single-cell CP10K profiles for one (DMSO pool, drug, dose) condition.

        Returns a dict containing:
          - ``cells_cp10k``: ``(n_cells, 14000)`` float32 calibrated CP10K single-cell matrix
          - ``target_pi``:   ``(14000,)`` float32 predicted target gene proportions (sum = 1)
          - ``target_cp10k``:``(14000,)`` float32 predicted population mean CP10K profile
          - ``raking_kl``:   float, floored inference Raking KL divergence (nats)
        """
        if (smiles is None) == (ecfp4_standardized is None):
            raise ValueError("Provide exactly one of `smiles` or `ecfp4_standardized`")
        if float(dose_uM) not in SUPPORTED_DOSES:
            raise ValueError(f"dose_uM must be one of {SUPPORTED_DOSES}, got {dose_uM!r}")

        pool = pool_cache if pool_cache is not None else self.encode_dmso_pool(dmso_counts)
        if ecfp4_standardized is None:
            ecfp4_vec = self.featurize_smiles(smiles)
        else:
            ecfp4_vec = np.asarray(ecfp4_standardized, dtype=np.float32).reshape(self.fp_size)

        dose_feats, dose_idx = encode_dose_features([float(dose_uM)])
        dose_feats, dose_idx = dose_feats.to(self.device), dose_idx.to(self.device)

        inputs = dict(
            dmso_z_mean=torch.as_tensor(pool["dmso_z_mean"][None], device=self.device),
            dmso_z_std=torch.as_tensor(pool["dmso_z_std"][None], device=self.device),
            dmso_pca64=torch.as_tensor(pool["dmso_pca64"][None], device=self.device),
            drug_feats={"ecfp4_count": torch.as_tensor(ecfp4_vec[None], device=self.device)},
            dose_feats=dose_feats,
            dose_idx=dose_idx,
            dmso_cp10k=torch.as_tensor(pool["dmso_cp10k"][None], device=self.device),
        )

        target_cp10k = torch.zeros((1, self.n_genes), dtype=torch.float32, device=self.device)
        for anchor in self.anchors:
            target_cp10k = target_cp10k + anchor.predict_mean(**inputs).float() / len(self.anchors)
        target_pi = (target_cp10k / 10000.0).clamp_min(0.0)
        target_pi = target_pi / target_pi.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # Sample n_cells DMSO control latents and decode to strictly positive support Q0 > 0
        rng = np.random.default_rng(int(seed))
        mu_pool = pool["mu"]
        cell_idx = rng.choice(len(mu_pool), size=int(n_cells), replace=len(mu_pool) < int(n_cells))
        z_sample = torch.as_tensor(mu_pool[cell_idx], dtype=torch.float32, device=self.device)
        decoded = self.vae.decode(z_sample)
        q0 = decoded[0] if isinstance(decoded, tuple) else decoded
        q0 = q0.float()

        q0_mean_np = q0.mean(dim=0).cpu().numpy()
        pi_np = target_pi[0].cpu().numpy()
        raking_kl = floored_raking_kl(pi_np, q0_mean_np)

        # Stage 1: pre-sampling IPF
        q_pre = ipf_balance(q0, target_pi[0], steps=int(pre_steps)) if pre_steps > 0 else q0

        # Stage 2: empirical library-size Poisson sampling
        if poisson_sample:
            libs_src = pool["library_sizes"] if library_sizes is None else np.asarray(library_sizes, dtype=np.float32)
            if libs_src.ndim != 1 or len(libs_src) < 1 or not np.isfinite(libs_src).all() or np.any(libs_src <= 0):
                raise ValueError("library_sizes must be a 1D array of finite positive numbers")
            drawn_libs = rng.choice(libs_src, size=int(n_cells), replace=True).astype(np.float32)
            libs_t = torch.as_tensor(drawn_libs[:, None], dtype=torch.float32, device=self.device)
            gen = torch.Generator(device=self.device).manual_seed(int(seed))
            rates = (libs_t * q_pre).clamp_min(0.0)
            counts = torch.poisson(rates, generator=gen)
            totals = counts.sum(dim=-1, keepdim=True)
            q_mid = torch.where(totals > 0, counts / totals.clamp_min(1.0), q_pre)
        else:
            q_mid = q_pre

        # Stage 3: post-sampling IPF + CP10K scaling
        q_final = ipf_balance(q_mid, target_pi[0], steps=int(post_steps)) if post_steps > 0 else q_mid
        cells_cp10k = (q_final * 10000.0).cpu().numpy().astype(np.float32)

        return {
            "cells_cp10k": cells_cp10k,
            "target_pi": pi_np.astype(np.float32),
            "target_cp10k": target_cp10k[0].cpu().numpy().astype(np.float32),
            "raking_kl": raking_kl,
        }


def load_example_h4_dmso(bundle_or_example_path: str | Path) -> tuple[sparse.csr_matrix, np.ndarray, dict]:
    """Load the bundled 256-cell H4 DMSO example pool from a PertRake HF release."""
    p = Path(bundle_or_example_path)
    if p.is_dir():
        p = p / "examples/sample_dmso_h4_256cells.npz"
    with np.load(p, allow_pickle=False) as f:
        csr = sparse.csr_matrix((f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"].tolist()))
        libs = np.asarray(f["library_sizes"], dtype=np.float32)
        meta = {
            "cell_line": str(f["cell_line"]),
            "plate": str(f["plate"]),
            "source": str(f["source"]),
        }
    return csr, libs, meta
