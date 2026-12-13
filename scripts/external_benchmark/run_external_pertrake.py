#!/usr/bin/env python3
"""Self-contained PertRake 3-seed x 3-draw training and evaluation on external datasets:
  - sci-Plex3 (New drug, n = 108 OOD conditions)
  - OP3       (New drug, n = 379 test conditions)
  - MIX-Seq   (New line, n = 118 test conditions)

Preserves each dataset's 2,000 training HVGs and frozen splits, builds the
dataset-specific Reactome + MSigDB C3 TFT sparse decoder mask (up to 768 modules,
Szymkiewicz-Simpson overlap <= 0.70), trains the PertRake control-only VAE and
basal-gated population anchor across 3 training seeds (42, 43, 44), runs [4, 4]
calibrated Poisson-IPF readout across 3 evaluation draws (71042, 71043, 71044),
and computes 2,000-resample condition bootstrap 95% CIs.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy import sparse
from torch import nn
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from celldrifting import write_json
from celldrifting.data.drug_features import fit_standardize
from celldrifting.evaluation.aggregate import _seed_metric
from celldrifting.evaluation.evaluate import _score_seed
from celldrifting.evaluation.metrics import (
    _drug_correlations,
    _drug_pds_values,
    _drug_tables,
    pca_project,
    select_top_k_degs,
    swd as compute_swd,
)
from celldrifting.evaluation.protocol import N_DIRS, N_PCA, PCA_DIR_SEED
from celldrifting.model import ipf_balance, train_pop as frozen_training
from celldrifting.model.infer import CellDriftingPredictor, _sample_cells
from celldrifting.model.pop_head import FROZEN_SIMPLIFIED_MODEL_CONFIG, StructuredPopResponseNet
from celldrifting.vae.base_common import alignment
from celldrifting.vae.base_model import MergedPathwayVAE
from celldrifting.vae.hardmask_model import HardMaskPathwayVAE
from celldrifting.vae.layers import objective

TRAIN_SEEDS = (42, 43, 44)
EVAL_SEEDS = (71042, 71043, 71044)
EXPRESSION_SCALE = 10000.0
SCIPLEX_LINES = ("A549", "K562", "MCF7")
SCIPLEX_DOSES = (10, 100, 1000, 10000)
SCIPLEX_KEYS = ["cell_line", "drug_name", "dose_nM"]

VAL_READOUT_SEED = 61042
VAL_CELLS = 64
MAX_STEPS = 6000
MIN_STEPS = 4200
VALIDATE_EVERY = 300
PATIENCE_STEPS = 1200
WARMUP_STEPS = 200
MAX_LR = 3e-4
MIN_LR = 3e-5
LOSS_WEIGHTS = frozen_training.DEFAULT_LOSS_WEIGHTS | dict(log1p_l1=2.0, dose_delta=1.5, drug_pds=0.25)


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _close_cp10k(x: np.ndarray) -> np.ndarray:
    x = np.maximum(0.0, x)
    return x * (EXPRESSION_SCALE / np.maximum(x.sum(axis=-1, keepdims=True), 1e-10))


def _canonical_log_cells(proportions: torch.Tensor, hvg_mass: torch.Tensor | float) -> torch.Tensor:
    return torch.log1p(proportions * hvg_mass)


class ExternalPopulationNet(StructuredPopResponseNet):
    """Basal-gated population anchor adapted to 2,000-HVG external benchmarks."""

    def __init__(self, latent_dim: int, doses: tuple[int, ...], n_genes: int = 2000):
        super().__init__(
            {"ecfp4_count": 2048},
            n_genes=n_genes,
            latent_dim=latent_dim,
            **FROZEN_SIMPLIFIED_MODEL_CONFIG,
        )
        self.doses = tuple(doses)
        width = self.config["hidden_dim"]
        rank = self.config["main_rank"]
        self.dose_encoder[0] = nn.Linear(1, self.dose_encoder[0].out_features)
        self.gate_net[-1] = nn.Linear(width, len(self.doses) * rank)
        self.dose_global_bias = nn.Parameter(torch.zeros(len(self.doses), n_genes))
        self.latent_bias = nn.Parameter(torch.zeros(len(self.doses), latent_dim))
        self.config.update(doses_nM=list(self.doses), dose_feature="log10(1 + dose_nM)")

    def _dose_context(self, h_cd, dose_feats, dose_idx):
        h_rho = self.dose_encoder(dose_feats)
        joint = torch.cat((h_cd, h_rho), dim=-1)
        chunks = self.gate_net(h_cd).float().chunk(len(self.doses), dim=-1)
        base = chunks[0][:, None]
        if len(chunks) > 1:
            inc = F.softplus(torch.stack(chunks[1:], dim=1)).cumsum(dim=1)
            all_gates = torch.cat((base, base + inc), dim=1).sigmoid()
        else:
            all_gates = base.sigmoid()
        chosen = all_gates[torch.arange(len(h_cd), device=h_cd.device), dose_idx]
        return h_rho, joint, chosen + 0.15 * self.biphasic_net(joint).float().tanh()


def build_external_mask(
    genes: list[str], reactome_gmt: Path, c3_tft_gmt: Path, out_dir: Path, target_k: int = 768
):
    """Greedy non-redundant Reactome + MSigDB C3 TFT decoder mask on 2,000 HVGs."""
    mask_p = out_dir / "pertrake_mask.npy"
    wt_p = out_dir / "pertrake_score_weights.npy"
    meta_p = out_dir / "pertrake_mask_meta.json"
    if mask_p.exists() and wt_p.exists() and meta_p.exists():
        return np.load(mask_p), np.load(wt_p), json.loads(meta_p.read_text(encoding="utf-8"))

    pos = {str(g): i for i, g in enumerate(genes)}
    n_genes = len(genes)
    candidates = {}

    n_reactome_parsed = 0
    for ln in reactome_gmt.read_text(encoding="utf-8").splitlines():
        parts = ln.split("\t")
        if len(parts) < 3:
            continue
        name, pid, *members = parts
        if not pid.startswith("R-HSA"):
            continue
        n_reactome_parsed += 1
        mset = set(members)
        cols = frozenset(pos[g] for g in mset if g in pos)
        cov = len(cols) / max(len(mset), 1)
        if 5 <= len(cols) <= 400 and cov >= 0.20 and cols not in candidates:
            candidates[cols] = {"id": pid, "name": name, "source": "Reactome", "size": len(cols), "cov": cov}
    if n_reactome_parsed == 0:
        raise ValueError(
            f"Parsed 0 R-HSA pathways from {reactome_gmt}. Supply Reactome's official ReactomePathways.gmt "
            "(tab-delimited with R-HSA-... in column 2), not MSigDB c2.cp.reactome."
        )

    for ln in c3_tft_gmt.read_text(encoding="utf-8").splitlines():
        parts = ln.split("\t")
        if len(parts) < 3:
            continue
        name, _url, *members = parts
        mset = set(members)
        cols = frozenset(pos[g] for g in mset if g in pos)
        if 5 <= len(cols) <= 400 and cols not in candidates:
            candidates[cols] = {
                "id": f"C3:{name}",
                "name": name,
                "source": "MSigDB_C3_TFT",
                "size": len(cols),
                "cov": len(cols) / max(len(mset), 1),
            }

    cand_list = list(candidates.items())
    cand_arrs = [np.array(sorted(cols), dtype=np.int32) for cols, _ in cand_list]
    cand_sizes = np.array([len(a) for a in cand_arrs], dtype=np.float32)

    rows_idx, cols_idx = [], []
    for i, arr in enumerate(cand_arrs):
        rows_idx.extend([i] * len(arr))
        cols_idx.extend(arr.tolist())
    C_mat = sparse.csr_matrix(
        (np.ones(len(rows_idx), dtype=np.float32), (rows_idx, cols_idx)),
        shape=(len(cand_list), n_genes),
    )

    k_sel = min(target_k, len(cand_list))
    selected = []
    selected_mask = np.zeros(len(cand_list), dtype=bool)
    gene_cov = np.zeros(n_genes, dtype=np.int32)
    max_ov = np.zeros(len(cand_list), dtype=np.float32)

    for _ in range(k_sel):
        g_w = np.where(gene_cov == 0, 1.0, np.where(gene_cov == 1, 0.15, 0.02)).astype(np.float32)
        gains = C_mat @ g_w
        pen = np.where(max_ov > 0.70, -1e6, -3.5 * (max_ov ** 2))
        sc = gains / (np.sqrt(cand_sizes) ** 0.40) + pen
        sc[selected_mask] = -1e9
        best_i = int(np.argmax(sc))
        if sc[best_i] < -1e5:
            sc2 = gains / (np.sqrt(cand_sizes) ** 0.40) - 3.5 * (max_ov ** 2)
            sc2[selected_mask] = -1e9
            best_i = int(np.argmax(sc2))
        selected.append(best_i)
        selected_mask[best_i] = True
        gene_cov[cand_arrs[best_i]] += 1
        inter = (C_mat @ C_mat[best_i].T).toarray().ravel()
        ov = inter / np.maximum(np.minimum(cand_sizes, cand_sizes[best_i]), 1.0)
        max_ov = np.maximum(max_ov, ov)

    M = C_mat[selected].toarray().astype(np.float32)
    W = (M / np.maximum(M.sum(axis=1, keepdims=True), 1.0)).astype(np.float32)
    n_react = sum(1 for i in selected if cand_list[i][1]["source"] == "Reactome")
    n_c3 = sum(1 for i in selected if cand_list[i][1]["source"] == "MSigDB_C3_TFT")
    cov_genes = int((M.sum(axis=0) > 0).sum())
    meta = dict(
        n_genes=n_genes,
        total_candidates=len(cand_list),
        n_modules=int(k_sel),
        n_reactome=int(n_react),
        n_c3_tft=int(n_c3),
        nnz=int(M.sum()),
        genes_covered=cov_genes,
        gene_coverage_pct=round(100.0 * cov_genes / n_genes, 2),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(mask_p, M)
    np.save(wt_p, W)
    write_json(meta_p, meta)
    log(f"Built external mask in {out_dir.name}: {meta}")
    return M, W, meta


def make_external_vae(mask: np.ndarray, device: torch.device) -> HardMaskPathwayVAE:
    cfg = dict(
        encoder_first_rank=256,
        encoder_hidden=[1024, 512],
        residual_hidden=[128],
        residual_dim=256,
        dropout=0.1,
        leak_scale=0.0,
        extra_posterior_noise_std=0.05,
        residual_l2=0.0001,
        offmask_l1=0.001,
        encoder_input="logcp10k",
        component_initialization_stream=True,
    )
    return HardMaskPathwayVAE(MergedPathwayVAE(mask, cfg)).to(device)


def fit_external_vae(
    control_t: torch.Tensor,
    mask: np.ndarray,
    score_w: np.ndarray,
    seed: int,
    out_dir: Path,
    device: torch.device,
    epochs: int = 30,
) -> HardMaskPathwayVAE:
    ckpt = out_dir / f"vae_{seed}.pt"
    if ckpt.exists():
        vae = make_external_vae(mask, device)
        vae.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        return vae.eval().requires_grad_(False)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    vae = make_external_vae(mask, device)
    n_path = mask.shape[0]
    w_t = torch.as_tensor(score_w.T, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(vae.parameters(), lr=0.003, weight_decay=1e-5, fused=(device.type == "cuda"))
    steps = epochs * int(math.ceil(len(control_t) / 256))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    step = 0
    history = []
    for ep in range(1, epochs + 1):
        vae.train()
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(control_t), device=device).split(256):
            x = control_t[batch]
            lib = x.sum(dim=1, keepdim=True).clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = vae(x)
            warm = min(1.0, (step + 1) / 160.0)
            base, _ = objective(vae, x, out, 0.0004 * warm, 0.002 * warm)
            targets = torch.log1p(x / lib * EXPRESSION_SCALE) @ w_t
            al, _ = alignment(out["m"][:, :n_path], targets)
            loss = base + 100.0 * al
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 5.0)
            opt.step()
            sched.step()
            total += loss.detach() * len(batch)
            step += 1
        history.append(float((total / len(control_t)).item()))
        if ep % 10 == 0 or ep == epochs:
            log(f"  [VAE s{seed} ep {ep}/{epochs}] loss={history[-1]:.4f}")
    torch.save(vae.state_dict(), ckpt)
    write_json(
        out_dir / f"vae_{seed}_meta.json",
        dict(
            seed=seed,
            params=int(sum(p.numel() for p in vae.parameters())),
            n_pathways=int(n_path),
            latent_dim=int(vae.latent_dim),
            n_train_dmso=int(len(control_t)),
            epochs=epochs,
            losses=history,
        ),
    )
    return vae.eval().requires_grad_(False)


def _select_batch(inputs: dict, rows) -> dict:
    return {
        k: ({n: v[rows] for n, v in val.items()} if isinstance(val, dict) else val[rows])
        for k, val in inputs.items()
    }


def _population_inputs(pool: dict, keys: list, fp: dict, lines: list[str] | tuple[str, ...], doses: tuple[int, ...], device: torch.device):
    line_idx = torch.as_tensor([lines.index(k[0]) for k in keys], device=device)
    dose_idx = torch.as_tensor([doses.index(k[2]) for k in keys], device=device)
    fidx = pd.Index(fp["names"]).get_indexer([k[1] for k in keys])
    if np.any(fidx < 0):
        raise ValueError("Missing drug fingerprint for external condition")
    return dict(
        dmso_z_mean=pool["z_mean"][line_idx],
        dmso_z_std=pool["z_std"][line_idx],
        dmso_pca64=pool["pca"][line_idx],
        dmso_cp10k=pool["cp"][line_idx],
        drug_feats={"ecfp4_count": torch.as_tensor(fp["values"][fidx], dtype=torch.float32, device=device)},
        dose_feats=torch.log10(1.0 + torch.as_tensor([k[2] for k in keys], dtype=torch.float32, device=device))[:, None],
        dose_idx=dose_idx,
    )


def _closed_hvg_means(log_mat):
    cp = log_mat.copy().astype(np.float64)
    np.expm1(cp.data, out=cp.data)
    mass = np.asarray(cp.sum(axis=1)).ravel()
    cp.data *= np.repeat(EXPRESSION_SCALE / mass.clip(1e-12), np.diff(cp.indptr))
    return cp, mass


def _moments(x):
    x = x.astype(np.float64)
    mean = np.asarray(x.mean(axis=0)).ravel()
    var = (np.asarray(x.power(2).mean(axis=0)).ravel() - mean ** 2) * len(x.indptr[1:]) / max(x.shape[0] - 1, 1)
    return mean, var.clip(0), x.shape[0]


def _val_de50(train_log, controls: dict, train_groups: list, val_groups: list):
    ctrl_stats = {line: _moments(train_log[rows]) for line, rows in controls.items()}
    by_key = dict(train_groups)
    result = []
    for (line, drug, _), _ in val_groups:
        treated = by_key[line, drug, 10000]
        if len(treated) < 5:
            treated = np.concatenate([by_key[line, drug, dose] for dose in SCIPLEX_DOSES])
        mean, var, n = _moments(train_log[treated])
        ctrl_mean, ctrl_var, nc = ctrl_stats[line]
        t_stat = np.abs(mean - ctrl_mean) / np.sqrt(var / n + ctrl_var / nc + 1e-12)
        result.append(np.argsort(-t_stat, kind="mergesort")[:50])
    return np.stack(result)


@torch.inference_mode()
def _sciplex_latent_summaries(vae, counts, controls: dict, train_groups: list, device: torch.device):
    n = counts.shape[0]
    z = np.empty((n, vae.latent_dim), dtype=np.float32)
    for start in range(0, n, 2048):
        x = torch.as_tensor(counts[start : start + 2048].toarray(), dtype=torch.float32, device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z[start : start + len(x)] = vae.encode(x)[0].cpu().numpy()
    control = np.concatenate(list(controls.values()))
    treated = np.ones(n, dtype=bool)
    treated[control] = False
    c = z[control]
    c_center, c_std = c.mean(axis=0), c.std(axis=0).clip(1e-6)
    p_std = z[treated].std(axis=0).clip(1e-6)
    raw_pools = {line: z[rows] for line, rows in controls.items()}
    center = {line: v.mean(axis=0) for line, v in raw_pools.items()}
    z_mean = np.stack([(center[line] - c_center) / c_std for line in SCIPLEX_LINES])
    z_std = np.stack([raw_pools[line].std(axis=0) / c_std for line in SCIPLEX_LINES])
    dz = np.stack([(z[rows].mean(axis=0) - center[line]) / p_std for (line, _, _), rows in train_groups])
    return raw_pools, z_mean, z_std, dz


class _SciPlexValReadout:
    def __init__(self, vae, pools, keys: list, device: torch.device):
        self.device = device
        positions = [SCIPLEX_LINES.index(key[0]) for key in keys]
        self.positions = torch.as_tensor(positions, device=device)
        self.mass = torch.as_tensor(pools["mass"][positions], dtype=torch.float32, device=device)
        bases, libraries = [], []
        with torch.no_grad():
            for i, line in enumerate(SCIPLEX_LINES):
                rng = np.random.default_rng([VAL_READOUT_SEED, i])
                z = pools[f"z_{line}"]
                rows = rng.choice(len(z), VAL_CELLS, replace=len(z) < VAL_CELLS)
                bases.append(vae.decode(torch.as_tensor(z[rows], dtype=torch.float32, device=device))[0])
                values = pools[f"lib_{line}"]
                libraries.append(values[values > 0])
        self.bases = torch.stack(bases)
        sizes = np.stack(
            [np.random.default_rng([VAL_READOUT_SEED, i, 17]).choice(libraries[line], VAL_CELLS) for i, line in enumerate(positions)]
        )
        self.sizes = torch.as_tensor(sizes, dtype=torch.float32, device=device)

    @torch.no_grad()
    def mean_log_cells(self, cp10k: torch.Tensor) -> torch.Tensor:
        targets = cp10k / EXPRESSION_SCALE
        draws = torch.Generator(device=self.device).manual_seed(VAL_READOUT_SEED)
        output = []
        for start in range(0, len(cp10k), 32):
            rows = slice(start, start + 32)
            target = targets[rows]
            q = ipf_balance(self.bases[self.positions[rows]], target)
            counts = torch.poisson(q * self.sizes[rows, :, None], generator=draws)
            totals = counts.sum(-1, keepdim=True)
            noisy = torch.where(totals > 0, counts / totals.clamp_min(1e-12), q)
            calibrated = ipf_balance(noisy, target)
            output.append(_canonical_log_cells(calibrated, self.mass[rows, None, None]).mean(1))
        return torch.cat(output)


def _sciplex_project(values: np.ndarray, pca) -> np.ndarray:
    return ((values - pca["center"]) @ pca["basis"][:, :50] / pca["scale"][:50]).astype(np.float32)


def _sciplex_panel(real: np.ndarray, condition: int, pca, controls: np.ndarray) -> list[np.ndarray]:
    out = []
    n = min(256, len(real), len(controls))
    for seed in EVAL_SEEDS:
        rng = np.random.default_rng(seed + condition)
        rows = rng.choice(len(real), n, replace=False)
        out.append(_sciplex_project(real[rows], pca))
    return out


def run_sciplex3(
    data_dir: Path,
    chem_dir: Path,
    out_dir: Path,
    reactome_gmt: Path,
    c3_tft_gmt: Path,
    device: torch.device,
    vae_epochs: int = 30,
) -> dict:
    """Train & evaluate PertRake (3 seeds x 3 draws) on sci-Plex3 (n = 108 OOD conditions)."""
    t0 = time.time()
    out = out_dir / "sciplex3"
    out.mkdir(parents=True, exist_ok=True)
    log("=== STARTING sci-Plex3 PertRake 3x3 ===")

    genes = json.loads((data_dir / "prep_ready.json").read_text(encoding="utf-8"))["canonical_hvgs"]
    mask, score_w, mask_meta = build_external_mask(genes, reactome_gmt, c3_tft_gmt, out, target_k=768)

    train_log = sparse.load_npz(data_dir / "train_log.npz")
    val_log = sparse.load_npz(data_dir / "val_log.npz")
    train_counts = sparse.load_npz(data_dir / "train_counts.npz")
    train_meta = pd.read_parquet(data_dir / "train_meta.parquet")
    val_meta = pd.read_parquet(data_dir / "val_meta.parquet")
    controls = {
        line: np.flatnonzero(train_meta.cell_line.eq(line) & train_meta.drug_name.eq("control"))
        for line in SCIPLEX_LINES
    }
    ctrl_t = torch.as_tensor(train_counts[np.concatenate(list(controls.values()))].toarray(), dtype=torch.float32, device=device)

    train_groups = [(k, g.index.to_numpy()) for k, g in train_meta[train_meta.drug_name != "control"].groupby(SCIPLEX_KEYS, sort=True, observed=True)]
    val_groups = [(k, g.index.to_numpy()) for k, g in val_meta[val_meta.drug_name != "control"].groupby(SCIPLEX_KEYS, sort=True, observed=True)]
    closed, mass_all = _closed_hvg_means(train_log)
    val_genes_arr = _val_de50(train_log, controls, train_groups, val_groups)
    pca = np.load(data_dir / "pca.npz")
    fp_train = np.load(data_dir / "train_ecfp4.npz", allow_pickle=False)
    fp_eval_arc = np.load(data_dir / "eval_ecfp4.npz", allow_pickle=False)
    fp_eval = {k: fp_eval_arc[k] for k in fp_eval_arc.files}

    for seed in TRAIN_SEEDS:
        vae = fit_external_vae(ctrl_t, mask, score_w, seed, out, device, epochs=vae_epochs)
        ctrl_npz = out / f"ctrl_{seed}.npz"
        if not ctrl_npz.exists():
            z_by_line, z_mean, z_std, dz = _sciplex_latent_summaries(vae, train_counts, controls, train_groups, device)
            np.save(out / f"train_delta_z_{seed}.npy", dz)
            pca_means = np.stack(
                [((train_log[controls[l]].toarray() - pca["center"]) @ pca["basis"] / pca["scale"]).mean(0).astype(np.float32) for l in SCIPLEX_LINES]
            )
            cp_means = np.stack([np.asarray(closed[controls[l]].mean(axis=0)).ravel().astype(np.float32) for l in SCIPLEX_LINES])
            cp_means = cp_means * (EXPRESSION_SCALE / cp_means.sum(1, keepdims=True).clip(1e-12))
            mass_line = np.array([float(mass_all[controls[l]].mean()) for l in SCIPLEX_LINES], dtype=np.float32)
            payload = dict(z_mean=z_mean, z_std=z_std, pca=pca_means, cp=cp_means, mass=mass_line)
            for l in SCIPLEX_LINES:
                payload[f"z_{l}"] = z_by_line[l]
                payload[f"lib_{l}"] = np.asarray(train_counts[controls[l]].sum(axis=1)).ravel().astype(np.float32)
            np.savez(ctrl_npz, **payload)

        pop_ckpt = out / f"pop_{seed}.pt"
        if not pop_ckpt.exists():
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            pools = np.load(ctrl_npz, allow_pickle=False)
            dz = np.load(out / f"train_delta_z_{seed}.npy", allow_pickle=False)
            t_fn = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
            pool = {k: t_fn(pools[k]) for k in ("z_mean", "z_std", "pca", "cp")}
            keys = [k for k, _ in train_groups]
            val_keys = [k for k, _ in val_groups]
            train_inputs = _population_inputs(pool, keys, fp_train, SCIPLEX_LINES, SCIPLEX_DOSES, device)
            val_inputs = _population_inputs(pool, val_keys, fp_train, SCIPLEX_LINES, SCIPLEX_DOSES, device)
            train_cp = t_fn(np.vstack([np.asarray(closed[rows].mean(axis=0)) for _, rows in train_groups]))
            train_cp = train_cp * (EXPRESSION_SCALE / train_cp.sum(1, keepdim=True))
            val_truth_full = t_fn(np.vstack([val_log[rows].toarray().mean(axis=0) for _, rows in val_groups]))
            val_genes_t = torch.as_tensor(val_genes_arr, device=device)
            val_truth = val_truth_full.gather(1, val_genes_t)
            val_ss = (val_truth - val_truth.mean(1, keepdim=True)).square().sum(1).clamp_min(1e-12)
            readout = _SciPlexValReadout(vae, pools, val_keys, device)
            delta_z = t_fn(dz)
            frame = pd.DataFrame(keys, columns=["line", "drug", "dose"]).assign(plate="pooled")
            frame["parent_group"] = frame["drug"]
            by_drug = {name: idx.to_numpy() for name, idx in frame.groupby("drug").groups.items()}
            frozen_training.DOSES = SCIPLEX_DOSES
            model = ExternalPopulationNet(vae.latent_dim, SCIPLEX_DOSES).to(device)
            ema = frozen_training._ModelEMA(model, 0.995)
            optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.10, fused=(device.type == "cuda"))

            def lr_factor(step_i: int) -> float:
                if step_i < WARMUP_STEPS:
                    return (step_i + 1) / WARMUP_STEPS
                progress = (step_i - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS)
                floor = MIN_LR / MAX_LR
                return floor + (1.0 - floor) * (1.0 + math.cos(math.pi * progress)) / 2.0

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_factor)
            best = (-float("inf"), -float("inf"))
            step = 0
            best_step = 0
            while step < MAX_STEPS:
                model.train()
                order = rng.permutation(list(by_drug))
                for start in range(0, len(order), 16):
                    rows = np.concatenate([by_drug[d] for d in order[start : start + 16]])
                    inp = _select_batch(train_inputs, rows)
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        output = model(**inp)
                    losses = frozen_training.population_losses(
                        output, train_cp[rows], inp["dmso_cp10k"], delta_z[rows], frame.iloc[rows], deg_weight_scale=6.0
                    )
                    loss = sum(w * losses[n] for n, w in LOSS_WEIGHTS.items())
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    step += 1
                    ema.update(model, step)
                    if step == MAX_STEPS:
                        break
                if step % VALIDATE_EVERY and step != MAX_STEPS:
                    continue
                with torch.no_grad():
                    pred = torch.cat(
                        [ema.model.predict_mean(**_select_batch(val_inputs, r)) for r in np.array_split(np.arange(len(val_keys)), 8)]
                    )
                    canonical_mean = readout.mean_log_cells(pred)
                    sq = (canonical_mean.gather(1, val_genes_t) - val_truth).square()
                    scores = ((1.0 - sq.sum(1) / val_ss).mean().item(), -sq.mean(1).sqrt().mean().item())
                if scores > best:
                    best, best_step = scores, step
                    tmp = pop_ckpt.with_suffix(".pt.tmp")
                    torch.save(dict(model=ema.shadow, latent_dim=vae.latent_dim, best_step=step), tmp)
                    tmp.replace(pop_ckpt)
                if step >= MIN_STEPS and step - best_step >= PATIENCE_STEPS:
                    break
            del ema, optimizer, model
        del vae
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    source = pd.read_parquet(chem_dir / "obs_meta.parquet")
    full_log = sparse.load_npz(chem_dir / "X_2000hvg_csr.npz")
    degs = json.loads((chem_dir / "degs_50.json").read_text(encoding="utf-8"))
    rng_ctrl = np.random.default_rng(42)
    ood_ctrl = {}
    for line in SCIPLEX_LINES:
        rows = np.flatnonzero(source.cell_line.eq(line) & source.drug_name.eq("control"))
        if len(rows) > 2000:
            rows = rng_ctrl.choice(rows, size=2000, replace=False)
        ood_ctrl[line] = full_log[rows].toarray()
    ood_cmean = {line: ctrl.mean(0) for line, ctrl in ood_ctrl.items()}
    ood_groups = source[source.split.eq("ood")].groupby(SCIPLEX_KEYS, observed=True, sort=True).groups
    keys = list(ood_groups)

    panel_df = pd.DataFrame(keys, columns=["line", "drug", "dose"]).assign(
        task="new_drug", plate="pooled", local_idx=np.arange(len(keys))
    )
    panel_df["parent_group"] = panel_df["drug"]

    def _avg_cp(arr_log: np.ndarray) -> np.ndarray:
        a = np.expm1(arr_log).clip(0)
        return (a * (EXPRESSION_SCALE / a.sum(1, keepdims=True).clip(1e-12))).mean(0)

    truth_cp_all = np.stack([_avg_cp(full_log[ix].toarray()) for ix in ood_groups.values()])
    real_cache = []
    for cid, (line, drug, dose) in enumerate(keys):
        real = full_log[ood_groups[line, drug, dose].to_numpy()].toarray()
        real_cache.append(
            (real.mean(0), ood_cmean[line], np.asarray(degs[f"{line}__{drug}"], dtype=np.int64), _sciplex_panel(real, cid, pca, ood_ctrl[line]))
        )

    per_run = []
    cond_swd = np.zeros((len(TRAIN_SEEDS), len(EVAL_SEEDS), len(keys)), dtype=np.float64)
    cond_deg = np.zeros((len(TRAIN_SEEDS), len(EVAL_SEEDS), len(keys)), dtype=np.float64)

    for si, seed in enumerate(TRAIN_SEEDS):
        st = torch.load(out / f"pop_{seed}.pt", map_location="cpu", weights_only=True)
        pop = ExternalPopulationNet(st["latent_dim"], SCIPLEX_DOSES).to(device)
        pop.load_state_dict(st["model"])
        pop.eval()
        vae = make_external_vae(mask, device)
        vae.load_state_dict(torch.load(out / f"vae_{seed}.pt", map_location="cpu", weights_only=True))
        vae.eval()
        pools = np.load(out / f"ctrl_{seed}.npz")
        t_fn = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
        inputs = {k: t_fn(pools[k]) for k in ("z_mean", "z_std", "pca", "cp")}
        with torch.inference_mode():
            targets = pop.predict_mean(**_population_inputs(inputs, keys, fp_eval, SCIPLEX_LINES, SCIPLEX_DOSES, device)) / EXPRESSION_SCALE
        libs = {i: pools[f"lib_{l}"][pools[f"lib_{l}"] > 0] for i, l in enumerate(SCIPLEX_LINES)}
        mass = pools["mass"]

        for di, draw in enumerate(EVAL_SEEDS):
            pool_q0 = {}
            with torch.inference_mode():
                for i, l in enumerate(SCIPLEX_LINES):
                    rng = np.random.default_rng([draw, i])
                    pool_q0[i] = vae.decode(t_fn(_sample_cells(pools[f"z_{l}"], 256, rng)))[0]

            pred_means_cp = np.empty((len(keys), 2000), dtype=np.float32)
            swd_list, deg_list = [], []
            state = SimpleNamespace(seed=draw, device=device, dmso_libraries=libs, negative_binomial=False, readout_mode="poisson_ipf")
            with torch.inference_mode():
                for cid, (line, drug, dose) in enumerate(keys):
                    li = SCIPLEX_LINES.index(line)
                    q = CellDriftingPredictor._sample_readout(state, pool_q0[li], None, targets[cid], cid, li)
                    cloud = _canonical_log_cells(q, mass[li]).cpu().numpy()
                    truth_m, _, de_idx, panels = real_cache[cid]
                    pred_m = cloud.mean(0)
                    d_rmse = float(np.sqrt(np.mean((pred_m[de_idx] - truth_m[de_idx]) ** 2, dtype=np.float64)))
                    r_pc = panels[di]
                    d_swd = float(compute_swd(r_pc, _sciplex_project(cloud[: len(r_pc)], pca), pca["directions"]))
                    cond_swd[si, di, cid] = d_swd
                    cond_deg[si, di, cid] = d_rmse
                    swd_list.append(d_swd)
                    deg_list.append(d_rmse)
                    pred_means_cp[cid] = _avg_cp(cloud)

            tables = _drug_tables(panel_df, pred_means_cp, truth_cp_all, _drug_correlations, _drug_pds_values)
            spec_r = float(_seed_metric(tables[0], "new_drug", "drug_spec_pearson")["model_value"])
            pds = float(_seed_metric(tables[1], "new_drug", "drug_pds")["model_value"])
            row = dict(
                dataset="sciplex3",
                model="pertrake",
                seed=seed,
                draw=draw,
                swd=float(np.mean(swd_list)),
                deg_rmse=float(np.mean(deg_list)),
                spec_r=spec_r,
                pds=pds,
            )
            per_run.append(row)
            log(f"  [sci-Plex3 s{seed} d{draw}] SWD={row['swd']:.4f} DEG={row['deg_rmse']:.4f} SpecR={spec_r:.4f} PDS={pds:.4f}")
        del pop, vae
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df_runs = pd.DataFrame(per_run)
    by_seed = df_runs.groupby("seed")[["swd", "deg_rmse", "spec_r", "pds"]].mean()
    cond_swd_m = cond_swd.mean(axis=(0, 1))
    cond_deg_m = cond_deg.mean(axis=(0, 1))
    swd_ci = np.quantile(np.random.default_rng(42).choice(cond_swd_m, (2000, len(cond_swd_m))).mean(1), [0.025, 0.975])
    deg_ci = np.quantile(np.random.default_rng(42).choice(cond_deg_m, (2000, len(cond_deg_m))).mean(1), [0.025, 0.975])

    summary = dict(
        dataset="sciplex3",
        n_conditions=len(keys),
        mask_meta=mask_meta,
        vae_params=int(json.loads((out / "vae_42_meta.json").read_text(encoding="utf-8"))["params"]),
        metrics=dict(
            swd=dict(value=float(by_seed["swd"].mean()), seed_sd=float(by_seed["swd"].std(ddof=1)), ci_low=float(swd_ci[0]), ci_high=float(swd_ci[1])),
            deg_rmse=dict(value=float(by_seed["deg_rmse"].mean()), seed_sd=float(by_seed["deg_rmse"].std(ddof=1)), ci_low=float(deg_ci[0]), ci_high=float(deg_ci[1])),
            spec_r=dict(value=float(by_seed["spec_r"].mean()), seed_sd=float(by_seed["spec_r"].std(ddof=1))),
            pds=dict(value=float(by_seed["pds"].mean()), seed_sd=float(by_seed["pds"].std(ddof=1))),
        ),
        per_run=per_run,
        wall_sec=round(time.time() - t0, 1),
    )
    write_json(out / "sciplex3_summary.json", summary)
    return summary


class ExternalPanel:
    """Prepared external cohort panel (OP3 or MIX-Seq) with matched DMSO pools."""

    def __init__(self, src: Path, *, dataset: str | None = None):
        self.out = src
        self.rows = pd.read_parquet(src / "rows.parquet").sort_values("raw_row").reset_index(drop=True)
        used_path = src / "used_conditions.csv"
        if used_path.is_file():
            self.cond = pd.read_csv(used_path)
        else:
            self.cond = pd.read_csv(src / "conditions.csv")
            struct_path = src / "structures.csv"
            if not struct_path.is_file() and (dataset == "mixseq" or src.name == "mixseq"):
                struct_path = Path(__file__).resolve().with_name("mixseq_structures.csv")
            if struct_path.is_file():
                s_df = pd.read_csv(struct_path)
                key_col = "drug" if "drug" in s_df.columns else ("sm_name" if "sm_name" in s_df.columns else s_df.columns[0])
                valid = set(s_df[key_col].astype(str))
                self.cond = self.cond[self.cond.drug.astype(str).isin(valid)].reset_index(drop=True)
        self.counts = sparse.load_npz(src / "counts.npz").tocsr()
        sizes = np.asarray(self.counts.sum(1)).ravel()
        self.cp = self.counts.multiply((EXPRESSION_SCALE / sizes.clip(1))[:, None]).tocsr()
        self.cells = self.rows.groupby("cond_id").indices
        self.rows["pool"] = self.rows.line.astype(str) + "|" + self.rows.plate.astype(str)
        if "pool" not in self.cond.columns:
            self.cond["pool"] = self.cond.line.astype(str) + "|" + self.cond.plate.astype(str)
        ctrl = self.rows[self.rows.cond_id.eq(-1)]
        self.ctrl = {k: v.index.to_numpy() for k, v in ctrl.groupby("pool")}
        if "dmso_pool_id" not in self.cond.columns:
            self.cond["dmso_pool_id"] = pd.Index(sorted(self.ctrl)).get_indexer(self.cond.pool)
        self.test = self.cond[self.cond.split.eq("test")].reset_index(drop=True)
        self.train = self.cond[self.cond.split.eq("train")].reset_index(drop=True)
        self.pca = np.load(src / "pca.npz")


class ExternalDrawReference:
    """Official multi-draw reference matching celldrifting.evaluation.evaluate._score_seed."""

    def __init__(self, p: ExternalPanel, dataset: str):
        self.p = p
        self.pca = dict(p.pca)
        self.n_genes = p.cp.shape[1]
        directions = np.random.default_rng(PCA_DIR_SEED).normal(size=(N_DIRS, N_PCA))
        self.pca["directions"] = directions / np.linalg.norm(directions, axis=1, keepdims=True)
        self.manifest = p.test.copy()
        self.task = "new_line" if dataset == "mixseq" else "new_drug"
        self.manifest["task"] = self.task
        self.manifest["local_idx"] = np.arange(len(self.manifest))
        self.cond_ids = p.test.cond_id.to_numpy()
        pools = sorted(p.ctrl)
        avg = lambda rows: np.asarray(p.cp[rows].mean(0)).ravel()
        self.dmso = np.stack([avg(p.ctrl[k]) for k in pools])
        self.real = np.stack([avg(p.cells[i]) for i in self.cond_ids])
        genes = json.loads((p.out / "prep_ready.json").read_text(encoding="utf-8"))["canonical_hvgs"]

        self.deg_genes, self.deg_counts = [], []
        ptr = [0]
        for r in self.manifest.itertuples():
            rows, ctrl = p.cells[r.cond_id], p.ctrl[r.pool]
            a, b = select_top_k_degs(p.cp[rows], p.cp[ctrl], genes)
            self.deg_genes.append(a)
            self.deg_counts.append(b)
            ptr.append(ptr[-1] + min(256, len(rows), len(ctrl)))
        self.deg_genes = np.stack(self.deg_genes)
        self.deg_counts = np.asarray(self.deg_counts)
        ptr_arr = np.array(ptr)

        self.panels = {}
        for seed in EVAL_SEEDS:
            real_pcs, ctrl_pcs = [], []
            for r in p.test.itertuples():
                ix, cc = p.cells[r.cond_id], p.ctrl[r.pool]
                n = min(256, len(ix), len(cc))
                rng = np.random.default_rng([seed, r.cond_id])
                real_pcs.append(pca_project(p.cp[rng.choice(ix, n, replace=False)], p.pca))
                ctrl_pcs.append(pca_project(p.cp[rng.choice(cc, n, replace=False)], p.pca))
            self.panels[seed] = (ptr_arr, np.vstack(real_pcs), np.vstack(ctrl_pcs))

        tr = p.train
        m = np.stack([avg(p.cells[r.cond_id]) for r in tr.itertuples()])
        delta = pd.DataFrame(m - self.dmso[tr.dmso_pool_id])
        axes = ["line", "dose", "parent_group", "drug"]
        delta = delta.groupby([tr[k] for k in axes]).mean().groupby(level=axes[:3]).mean().groupby(level=axes[:2]).mean()
        global_delta = delta.groupby(level="dose").mean()
        base = []
        for r in p.test.itertuples():
            dose = min(global_delta.index, key=lambda x: abs(x - r.dose))
            key = (r.line, dose)
            effect = delta.loc[key] if key in delta.index else global_delta.loc[dose]
            base.append(_close_cp10k(self.dmso[r.dmso_pool_id] + effect.to_numpy()))
        self.baseline = np.stack(base)

    @contextmanager
    def panel(self, seed: int):
        yield self.panels[seed]


def _line_pds(ref: ExternalDrawReference, means: np.ndarray) -> float:
    p = ref.p
    ctl = np.log1p(ref.dmso[p.test.dmso_pool_id])
    records = []
    for (_, _), group in p.test.groupby(["parent_group", "dose"]):
        obs, pred, lines = [], [], []
        for line, g in group.groupby("line"):
            ix = g.index
            lines.append(line)
            obs.append((np.log1p(ref.real[ix]) - ctl[ix]).mean(0))
            pred.append((np.log1p(means[ix]) - ctl[ix]).mean(0))
        if len(lines) >= 2:
            a, b = np.asarray(pred), np.asarray(obs)
            records.extend(zip(lines, _drug_pds_values(a - a.mean(0), b - b.mean(0))))
    return float(pd.DataFrame(records, columns=["line", "pds"]).groupby("line").pds.mean().mean())


def run_op3_or_mixseq(
    dataset: str,
    src: Path,
    out_dir: Path,
    reactome_gmt: Path,
    c3_tft_gmt: Path,
    device: torch.device,
    vae_epochs: int = 30,
) -> dict:
    """Train & evaluate PertRake (3 seeds x 3 draws) on OP3 or MIX-Seq."""
    t0 = time.time()
    out = out_dir / dataset
    out.mkdir(parents=True, exist_ok=True)
    log(f"=== STARTING {dataset.upper()} PertRake 3x3 ===")

    genes = json.loads((src / "prep_ready.json").read_text(encoding="utf-8"))["canonical_hvgs"]
    mask, score_w, mask_meta = build_external_mask(genes, reactome_gmt, c3_tft_gmt, out, target_k=768)

    rows = pd.read_parquet(src / "rows.parquet").sort_values("raw_row").reset_index(drop=True)
    cond_path = src / "used_conditions.csv" if (src / "used_conditions.csv").is_file() else src / "conditions.csv"
    cond = pd.read_csv(cond_path)
    struct_path = src / "structures.csv"
    if not struct_path.is_file() and dataset == "mixseq":
        struct_path = Path(__file__).resolve().with_name("mixseq_structures.csv")
    structures = pd.read_csv(struct_path).set_index("drug" if dataset == "mixseq" else "sm_name")
    absent = set(rows.drug.astype(str)) - set(structures.index.astype(str)) - {"DMSO"}
    cond_absent = set(cond.drug.astype(str)) - set(structures.index.astype(str))
    if cond_absent:
        cond = cond[~cond.drug.astype(str).isin(cond_absent)].copy()
    cond = cond.reset_index(drop=True)
    cond["pool"] = cond.line.astype(str) + "|" + cond.plate.astype(str)
    rows["pool"] = rows.line.astype(str) + "|" + rows.plate.astype(str)
    ctrl_rows = np.flatnonzero(rows.cond_id.eq(-1))
    controls = {p: ctrl_rows[v] for p, v in rows[rows.cond_id.eq(-1)].groupby("pool").indices.items()}
    pools = sorted(controls)
    cond["dmso_pool_id"] = pd.Index(pools).get_indexer(cond.pool)

    counts = sparse.load_npz(src / "counts.npz")
    libs = np.asarray(counts.sum(axis=1)).ravel()
    cp = counts.multiply((EXPRESSION_SCALE / libs.clip(1))[:, None]).tocsr()
    train_cell_mask = (rows.split.eq("train") & (~rows.drug.astype(str).isin(absent))).to_numpy()
    pca_path = src / "pca.npz"
    if not pca_path.is_file():
        from scripts.external_benchmark.prepare_expression import fit_train_pca

        log_cp = cp.copy()
        np.log1p(log_cp.data, out=log_cp.data)
        fit_train_pca(log_cp[train_cell_mask], pca_path, device)
    pca = np.load(pca_path)
    dmso_train_rows = np.flatnonzero(rows.split.eq("train").to_numpy() & rows.drug.eq("DMSO").to_numpy())
    ctrl_t = torch.as_tensor(counts[dmso_train_rows].toarray(), dtype=torch.float32, device=device)

    group_idx = rows.groupby("cond_id").indices
    calc_means = lambda mat, idxs: np.stack([np.asarray(mat[ix].mean(axis=0)).ravel() for ix in idxs])
    dmso_cp = calc_means(cp, [controls[p] for p in pools])
    real_cp = calc_means(cp, [group_idx[i] for i in cond.cond_id])
    pca_pool = np.stack([pca_project(cp[controls[p]], pca).mean(0) for p in pools])

    names = sorted(set(cond.drug))
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    comps = [
        [gen.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in str(structures.loc[n, "smiles"]).split(".")]
        for n in names
    ]
    feats = np.stack([np.log1p(np.asarray(c, dtype=np.float64)).mean(0) for c in comps])
    scaled, _, _, _ = fit_standardize(feats, pd.Index(names).isin(cond.loc[cond.split.eq("train"), "drug"]), drop_zero_var=False)

    doses = tuple(sorted(set((1000 * cond.dose).round().astype(int))))
    frozen_training.DOSES = doses
    keys = list(zip(cond.pool, cond.drug, (1000 * cond.dose).round().astype(int)))
    train_pos = np.flatnonzero(cond.split.eq("train"))
    val_pos = np.flatnonzero(cond.split.eq("validation"))
    test_pos = np.flatnonzero(cond.split.eq("test"))

    t_fn = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)
    target_all = t_fn(real_cp)
    panel_obj = ExternalPanel(src, dataset=dataset)
    if not np.array_equal(cond.iloc[test_pos].cond_id.to_numpy(), panel_obj.test.cond_id.to_numpy()):
        raise ValueError(
            f"{dataset}: test condition ID mismatch between runner ({len(test_pos)}) "
            f"and ExternalPanel ({len(panel_obj.test)})"
        )
    ref = ExternalDrawReference(panel_obj, dataset)
    dmso_libs_map = {i: libs[controls[p]][libs[controls[p]] > 0] for i, p in enumerate(pools)}

    per_run, cond_frames = [], []
    for seed in TRAIN_SEEDS:
        vae = fit_external_vae(ctrl_t, mask, score_w, seed, out, device, epochs=vae_epochs)
        z = np.empty((len(rows), vae.latent_dim), np.float32)
        with torch.inference_mode():
            for st_i in range(0, len(rows), 512):
                xb = torch.from_numpy(counts[st_i : st_i + 512].toarray()).float().to(device)
                z[st_i : st_i + len(xb)] = vae.encode(xb)[0].cpu().numpy()

        ctrl_m = (rows.cond_id.eq(-1).to_numpy()) & train_cell_mask
        center = z[ctrl_m].mean(0)
        std = z[ctrl_m].std(0).clip(1e-6)
        pertstd = z[(~rows.cond_id.eq(-1).to_numpy()) & train_cell_mask].std(0).clip(1e-6)
        zm = calc_means(z, [controls[p] for p in pools])
        pool_dict = {
            "z_mean": t_fn((zm - center) / std),
            "z_std": t_fn(np.stack([z[controls[p]].std(0) / std for p in pools])),
            "pca": t_fn(pca_pool),
            "cp": t_fn(dmso_cp),
        }
        inputs = _population_inputs(pool_dict, keys, {"names": names, "values": scaled}, pools, doses, device)
        dz_arr = np.zeros((len(cond), vae.latent_dim), np.float32)
        for i in train_pos:
            r = cond.iloc[i]
            dz_arr[i] = (z[group_idx[r.cond_id]].mean(0) - zm[r.dmso_pool_id]) / pertstd
        dz_t = t_fn(dz_arr)

        pop_ckpt = out / f"population_{seed}.pt"
        if not pop_ckpt.exists():
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = ExternalPopulationNet(vae.latent_dim, doses).to(device)
            ema = frozen_training._ModelEMA(model, 0.995)
            opt = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.10, fused=(device.type == "cuda"))
            best, best_step = np.inf, 0
            for step in range(1, MAX_STEPS + 1):
                sub = cond.iloc[train_pos]
                drugs = rng.choice(sub.drug.unique(), size=min(16, sub.drug.nunique()), replace=False)
                k = sub.index[sub.drug.isin(drugs)].to_numpy()
                if len(k) > 256:
                    k = rng.choice(k, 256, replace=False)
                inp = _select_batch(inputs, k)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pred = model(**inp)
                losses = frozen_training.population_losses(
                    pred, target_all[k], inp["dmso_cp10k"], dz_t[k], cond.iloc[k], deg_weight_scale=6.0
                )
                loss = sum(w * losses[n] for n, w in LOSS_WEIGHTS.items())
                lr = (
                    MAX_LR * min(step / WARMUP_STEPS, 1.0)
                    if step <= WARMUP_STEPS
                    else MIN_LR + (MAX_LR - MIN_LR) * (1.0 + math.cos(math.pi * (step - WARMUP_STEPS) / (MAX_STEPS - WARMUP_STEPS))) / 2.0
                )
                for g_opt in opt.param_groups:
                    g_opt["lr"] = lr
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                ema.update(model, step)
                if step % VALIDATE_EVERY == 0:
                    with torch.no_grad():
                        v = torch.cat(
                            [ema.model.predict_mean(**_select_batch(inputs, ix)) for ix in np.array_split(val_pos, max(1, int(math.ceil(len(val_pos) / 128))))]
                        )
                        err = float((v.log1p() - target_all[val_pos].log1p()).abs().mean().item())
                    if err < best:
                        best, best_step = err, step
                        torch.save(ema.model.state_dict(), pop_ckpt)
                    if step >= MIN_STEPS and step - best_step >= PATIENCE_STEPS:
                        break
            del ema, opt
        model = ExternalPopulationNet(vae.latent_dim, doses).to(device)
        model.load_state_dict(torch.load(pop_ckpt, map_location="cpu", weights_only=True))
        model.eval()

        for draw in EVAL_SEEDS:
            clouds = np.empty((len(test_pos), 256, 2000), dtype=np.float32)
            state = SimpleNamespace(seed=draw, device=device, negative_binomial=False, readout_mode="poisson_ipf", dmso_libraries=dmso_libs_map)
            with torch.inference_mode():
                for j, i in enumerate(test_pos):
                    r = cond.iloc[i]
                    pool_id = int(r.dmso_pool_id)
                    target = model.predict_mean(**_select_batch(inputs, [i]))[0] / EXPRESSION_SCALE
                    rng_d = np.random.default_rng([draw, pool_id])
                    inds = controls[r.pool]
                    zb = t_fn(z[rng_d.choice(inds, 256, replace=len(inds) < 256)])
                    base = vae.decode(zb)[0]
                    q = CellDriftingPredictor._sample_readout(state, base, None, target, int(r.cond_id), pool_id)
                    clouds[j] = (q * EXPRESSION_SCALE).cpu().numpy()

            means = np.empty_like(ref.real)
            batches = ((i, clouds[i : i + 4]) for i in range(0, len(panel_obj.test), 4))
            tables = _score_seed(ref, draw, predicted=means, batches=batches)
            m_fn = lambda k: float(_seed_metric(tables[k], ref.task, k)["model_value"])
            sc = dict(
                dataset=dataset,
                model="pertrake",
                seed=seed,
                draw=draw,
                swd=m_fn("swd"),
                deg_rmse=m_fn("deg_log1p_rmse"),
                spec_r=m_fn("drug_spec_pearson" if dataset == "op3" else "line_spec_pearson"),
                pds=m_fn("drug_pds") if dataset == "op3" else _line_pds(ref, means),
            )
            per_run.append(sc)
            r_df = tables["swd"][["cond_id", "line", "parent_group", "drug", "dose", "plate", "model_value"]].rename(columns={"model_value": "swd"})
            r_df = r_df.merge(tables["deg_log1p_rmse"][["cond_id", "model_value"]].rename(columns={"model_value": "deg_rmse"}), on="cond_id", validate="1:1")
            r_df["plate"] = r_df["plate"].astype(str)
            cond_frames.append(r_df.assign(seed=seed, draw=draw))
            log(f"  [{dataset} s{seed} d{draw}] SWD={sc['swd']:.4f} DEG={sc['deg_rmse']:.4f} SpecR={sc['spec_r']:.4f} PDS={sc['pds']:.4f}")
            del clouds
        del model, vae, z
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df_runs = pd.DataFrame(per_run)
    by_seed = df_runs.groupby("seed")[["swd", "deg_rmse", "spec_r", "pds"]].mean()
    cond_all = pd.concat(cond_frames, ignore_index=True)
    raw_c = cond_all.groupby("cond_id")[["swd", "deg_rmse"]].mean()
    metrics_out = {}
    for nm in ("swd", "deg_rmse", "spec_r", "pds"):
        entry = dict(value=float(by_seed[nm].mean()), seed_sd=float(by_seed[nm].std(ddof=1)))
        if nm in raw_c:
            v = raw_c[nm].dropna().to_numpy()
            lo, hi = np.quantile(np.random.default_rng(42).choice(v, (2000, len(v))).mean(1), [0.025, 0.975])
            entry["ci_low"] = float(lo)
            entry["ci_high"] = float(hi)
        metrics_out[nm] = entry

    summary = dict(
        dataset=dataset,
        n_conditions=int(len(test_pos)),
        mask_meta=mask_meta,
        vae_params=int(json.loads((out / "vae_42_meta.json").read_text(encoding="utf-8"))["params"]),
        metrics=metrics_out,
        per_run=per_run,
        wall_sec=round(time.time() - t0, 1),
    )
    write_json(out / f"{dataset}_summary.json", summary)
    cond_all.to_parquet(out / f"{dataset}_errors_by_cond.parquet", index=False)
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=["sciplex3", "op3", "mixseq", "all"])
    ap.add_argument("--data-root", type=Path, required=True, help="Root containing prepared sciplex3/, op3/, mixseq/ directories")
    ap.add_argument("--sciplex-chem-dir", type=Path, default=None, help="Directory holding sci-Plex3 obs_meta.parquet, X_2000hvg_csr.npz, degs_50.json (default: <data-root>/sciplex3)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--reactome-gmt", type=Path, required=True)
    ap.add_argument("--c3-tft-gmt", type=Path, required=True)
    ap.add_argument("--vae-epochs", type=int, default=30)
    ap.add_argument("--gpu", default="0", help="CUDA device index or cpu")
    args = ap.parse_args(argv)

    device = torch.device("cpu" if args.gpu == "cpu" else f"cuda:{int(args.gpu)}")
    if args.dataset in ("sciplex3", "all"):
        chem_dir = args.sciplex_chem_dir or (args.data_root / "sciplex3")
        run_sciplex3(args.data_root / "sciplex3", chem_dir, args.out_dir, args.reactome_gmt, args.c3_tft_gmt, device, args.vae_epochs)
    if args.dataset in ("mixseq", "all"):
        run_op3_or_mixseq("mixseq", args.data_root / "mixseq", args.out_dir, args.reactome_gmt, args.c3_tft_gmt, device, args.vae_epochs)
    if args.dataset in ("op3", "all"):
        run_op3_or_mixseq("op3", args.data_root / "op3", args.out_dir, args.reactome_gmt, args.c3_tft_gmt, device, args.vae_epochs)


if __name__ == "__main__":
    main()
