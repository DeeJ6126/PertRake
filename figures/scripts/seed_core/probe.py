"""Zero-retraining mechanistic probe: Raking Dynamics x Single-Cell Biology (NON-ABLATION).

Runs on GPU 4 over the locked 381 new_line conditions (6 unseen lines, 5 quintiles, 9 MoA families, 106 parents).
Zero competitor models, zero module-ablation comparisons — pure PertRake (VAE_DMSO -> Pre-IPF -> Poisson -> Post-IPF)
compared directly against held-out real single cells (Real_B) and real DMSO controls.

Probes:
  A. IPF iteration convergence dynamics:
     - A1: Pure pre-Poisson IPF steps t = 0,1,2,3,4,6,8,12,16 (marginal L1, max rel error, cell KL, step delta; by Q1/Q3/Q5)
     - A2: End-to-end deployed pipeline across K_pre in {0,1,2,3,4,8,16} (with K_post=4),
           joint K_pre=K_post=K in {0,1,2,3,4,8,16}, and K_post in {0,1,2,3,4,8} (with K_pre=4)
  B. Emergent single-cell heterogeneity (PertRake vs held-out Real_B & Real_DMSO):
     - All 50 MSigDB Hallmark pathways: absolute cell-to-cell SD, drug-induced Delta-SD (treated - DMSO),
       and within-pathway gene-gene co-expression correlation; plus Real_A vs Real_B noise ceiling
     - Gene-level cell-to-cell SD & drug-induced Delta-SD on DEGs
  C. Inside Raking dual multipliers (q'_{i,g} = r_i * q_{i,g} * c_g):
     - C1: Cell-level KL shift D_KL(q'_i || q_i) & log(r_i) across basal Tirosh cell-cycle phases (G1/S/G2M) by MoA
     - C2: Within-condition correlation between basal pathway score and Raking pathway shift (upper-tail compression check)
     - C3: Self-diagnostic Raking geometry (observable mean D_KL, p95 D_KL, log(c_g) SD, seeded mass) vs
           true novel_state_frac & true cSWD across 381 conditions, 9 MoAs, and HDAC doses (Panobinostat, Belinostat)
  D. Pathway spatial gradients on H4 (pool 3) frozen UMAP (Trametinib 5.0 uM & Panobinostat 5.0 uM)
"""

import json
import time
from collections import defaultdict
from contextlib import ExitStack
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from .paths import ROOT, OLD, RUN, reference_file

GEN = ROOT / "ProcessedData/tahoe_full_gen"
REF = GEN / "eval_reference/test_locked"
COHORT = GEN / "cohort"
BIO = OLD / "Runs/Fig5_bio"
TS = int(os.environ.get("PERTRAKE_TRAIN_SEED", 42))
EVAL_SEED = int(os.environ.get("PERTRAKE_EVAL_SEED", 71042))
OUT = RUN / f"fig5_{TS}_{EVAL_SEED}"
N_GENES = 14000
N_PRED = 256


from celldrifting.evaluation.evaluate import _Reference
from celldrifting.model.infer import (
    CellDriftingPredictor,
    _evaluation_vae,
    _load_population_ensemble,
)
from .bio_reference import build_raw_dmso_pool_cache
from .bio_reference import (
    apply_poisson,
    cell_entropy,
    load_hallmark_sets,
    load_real_cells_for_conds,
    pairwise_corr_subset,
    w1_1d_batch,
)

# Canonical Tirosh et al. (Science 2016) S and G2M cell-cycle gene sets
TIROSH_S = [
    "MCM5",
    "PCNA",
    "TYMS",
    "FEN1",
    "MCM2",
    "MCM4",
    "RRM1",
    "UNG",
    "GINS2",
    "MCM6",
    "CDCA7",
    "DTL",
    "PRIM1",
    "UHRF1",
    "MLF1IP",
    "HELLS",
    "RFC2",
    "RPA2",
    "NASP",
    "RAD51AP1",
    "GMNN",
    "WDR76",
    "SLBP",
    "CCNE2",
    "UBR7",
    "POLD3",
    "MSH2",
    "ATAD2",
    "RAD51",
    "RRM2",
    "CDC45",
    "CDC6",
    "EXO1",
    "TIPIN",
    "DSCC1",
    "BLM",
    "CASP8AP2",
    "USP1",
    "CLSPN",
    "POLA1",
    "CHAF1B",
    "BRIP1",
    "E2F8",
]
TIROSH_G2M = [
    "HMGB2",
    "CDK1",
    "NUSAP1",
    "UBE2C",
    "BIRC5",
    "TPX2",
    "TOP2A",
    "NDC80",
    "CKS2",
    "NUF2",
    "CKS1B",
    "MKI67",
    "TMPO",
    "CENPF",
    "TACC3",
    "FAM64A",
    "SMC4",
    "CCNB2",
    "CKAP2L",
    "CKAP2",
    "AURKB",
    "BUB1",
    "KIF11",
    "ANP32E",
    "TUBB4B",
    "GTSE1",
    "KIF20B",
    "HJURP",
    "CDCA3",
    "HN1",
    "CDC20",
    "TTK",
    "CDC25C",
    "KIF2C",
    "RANGAP1",
    "NCAPD2",
    "DLGAP5",
    "CDCA2",
    "CDCA8",
    "ECT2",
    "KIF23",
    "HMMR",
    "AURKA",
    "PSRC1",
    "ANLN",
    "LBR",
    "CKAP5",
    "CENPE",
    "CTCF",
    "NEK2",
    "G2E3",
    "GAS2L3",
    "CBX5",
    "CENPA",
]
MAPK_OUTPUT_GENES = [
    "DUSP6",
    "ETV4",
    "ETV5",
    "SPRY2",
    "SPRY4",
    "FOSL1",
    "PHLDA1",
    "CCND1",
    "MYC",
    "EGR1",
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] [PROBE] {msg}", flush=True)


@torch.inference_mode()
def ipf_step_trace(q0, target, max_steps=16, record_steps=(0, 1, 2, 3, 4, 6, 8, 12, 16), eps=1e-12):
    """Run IPF step-by-step and return tensors + convergence stats at requested steps."""
    p = q0.clamp_min(0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
    t = target.clamp_min(0.0)
    t = t / t.sum().clamp_min(eps)

    p_init = p.clone()
    a_cum = torch.ones(p.shape[0], device=p.device, dtype=p.dtype)
    b_cum = torch.ones(p.shape[1], device=p.device, dtype=p.dtype)
    seeded_mass = 0.0

    snaps = {}
    stats = {}

    def _record(step_idx, prev_p):
        col = p.mean(dim=0)
        marg_l1 = float((col - t).abs().sum().item())
        hi = t > 1e-4
        max_rel = float(((col[hi] - t[hi]).abs() / t[hi]).max().item()) if hi.any() else 0.0
        # KL(p_i || p_init_i) per cell (only on positive p_init support)
        mask = (p > eps) & (p_init > eps)
        kl_mat = torch.where(
            mask,
            p * (torch.log(p.clamp_min(eps)) - torch.log(p_init.clamp_min(eps))),
            torch.zeros_like(p),
        )
        kl_cell = kl_mat.sum(dim=-1)
        step_delta = (
            float((p - prev_p).abs().sum(dim=-1).mean().item()) if prev_p is not None else 0.0
        )
        stats[step_idx] = {
            "marg_l1": marg_l1,
            "max_rel_hi": max_rel,
            "kl_mean": float(kl_cell.mean().item()),
            "kl_p95": float(torch.quantile(kl_cell, 0.95).item()),
            "step_delta_l1": step_delta,
        }
        if step_idx in record_steps:
            snaps[step_idx] = (p.clone(), a_cum.clone(), b_cum.clone(), kl_cell.clone())

    _record(0, None)
    for step in range(1, max_steps + 1):
        prev_p = p
        col = p.mean(dim=0)
        if step == 1:
            zero_mask = (col <= eps) & (t > 0)
            if zero_mask.any():
                seeded_mass = float(t[zero_mask].sum().item())
                p = p.clone()
                p[:, zero_mask] = t[zero_mask]
                col = p.mean(dim=0)
        b = torch.where(col > eps, t / col.clamp_min(eps), torch.zeros_like(t))
        p = p * b[None, :]
        b_cum = b_cum * torch.where(b > 0, b, torch.ones_like(b))
        rs = p.sum(dim=-1, keepdim=True)
        a_step = 1.0 / rs.clamp_min(eps).squeeze(-1)
        a_cum = a_cum * a_step
        p = torch.where(rs > eps, p / rs.clamp_min(eps), t[None, :])
        if step in record_steps:
            _record(step, prev_p)

    return snaps, stats, seeded_mass


@torch.inference_mode()
def ipf_k(q, target, steps, eps=1e-12):
    if steps <= 0:
        return q
    p = q.clamp_min(0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(eps)
    t = target.clamp_min(0.0)
    t = t / t.sum().clamp_min(eps)
    for step in range(steps):
        col = p.mean(dim=0)
        if step == 0:
            zero_mask = (col <= eps) & (t > 0)
            if zero_mask.any():
                p = p.clone()
                p[:, zero_mask] = t[zero_mask]
                col = p.mean(dim=0)
        b = torch.where(col > eps, t / col.clamp_min(eps), torch.zeros_like(t))
        p = p * b[None, :]
        rs = p.sum(dim=-1, keepdim=True)
        p = torch.where(rs > eps, p / rs.clamp_min(eps), t[None, :])
    return p


@torch.inference_mode()
def swd_and_cswd(x_log_t, y_log_t, center_t, basis_t, scale_t, dirs_t):
    """Exact 64D PCA SWD and centered 64D SWD (supports unequal cell counts via quantile interpolation)."""
    px = ((x_log_t - center_t) @ basis_t) / scale_t
    py = ((y_log_t - center_t) @ basis_t) / scale_t

    def _swd(a, b):
        pa = a @ dirs_t.T  # (Na, D)
        pb = b @ dirs_t.T  # (Nb, D)
        if pa.shape[0] == pb.shape[0]:
            sa = torch.sort(pa, dim=0).values
            sb = torch.sort(pb, dim=0).values
            return float((sa - sb).abs().mean().item())
        qs = torch.linspace(0.0, 1.0, 129, device=a.device)
        qa = torch.quantile(pa, qs, dim=0)
        qb = torch.quantile(pb, qs, dim=0)
        return float((qa - qb).abs().mean().item())

    swd = _swd(px, py)
    cswd = _swd(px - px.mean(dim=0, keepdim=True), py - py.mean(dim=0, keepdim=True))
    return swd, cswd


def score_gene_set(x_log, idxs):
    return x_log[:, idxs].mean(axis=1)


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"Starting Raking x Biology Probe on {device}")

    # Load gene symbols
    genes_df = pd.read_csv(ROOT / "ProcessedData/tahoe_full_vae/genes.csv").sort_values(
        "gene_index"
    )
    sym2idx = dict(
        zip(genes_df["gene_symbol"].astype(str).str.upper(), genes_df["gene_index"].astype(int))
    )
    s_idx = np.array(sorted({sym2idx[g] for g in TIROSH_S if g in sym2idx}), dtype=np.int64)
    g2m_idx = np.array(sorted({sym2idx[g] for g in TIROSH_G2M if g in sym2idx}), dtype=np.int64)
    mapk_idx = np.array(
        sorted({sym2idx[g] for g in MAPK_OUTPUT_GENES if g in sym2idx}), dtype=np.int64
    )
    log(f"Gene sets: Tirosh S={len(s_idx)}, G2M={len(g2m_idx)}, MAPK_out={len(mapk_idx)}")

    hm_sets = load_hallmark_sets()
    hm_names = sorted(hm_sets.keys())
    log(f"Loaded {len(hm_names)} MSigDB Hallmark pathways")

    # Reuse exact 381 conditions + novel_state_frac from Exp 1 parquet
    exp1_df = (
        pd.read_parquet(
            reference_file(
                ROOT / "Runs/NewDiag_20261204/exp1_raking_geometry_per_cond_full.parquet"
            )
        )
        .sort_values("cond_id")
        .reset_index(drop=True)
    )
    log(
        f"Loaded Exp1 metadata for {len(exp1_df)} conditions across {exp1_df['moa_family'].nunique()} MoA families"
    )

    manifest = (
        pd.read_parquet(REF / "public_manifest.parquet")
        .sort_values("local_idx")
        .reset_index(drop=True)
    )
    sel = (
        manifest[manifest["cond_id"].isin(set(exp1_df["cond_id"].astype(int)))]
        .sort_values("cond_id")
        .reset_index(drop=True)
    )
    meta_cols = ["cond_id", "quintile", "moa_family", "novel_state_frac"]
    sel = sel.merge(exp1_df[meta_cols], on="cond_id", how="left")

    # Load real cells & DMSO raw cache
    real_cells = load_real_cells_for_conds(sel)
    needed_pools = sorted(set(int(p) for p in sel["dmso_pool_id"]))
    raw_dmso_cache = build_raw_dmso_pool_cache(needed_pools)

    # Load PertRake deployed model (frozen VAE + Population Anchor s42)
    from seed_core.paths import pertrake_anchor_ckpt

    vae = _evaluation_vae(ROOT, device)
    pop = _load_population_ensemble(pertrake_anchor_ckpt(TS), device)
    pr_pred = CellDriftingPredictor(
        GEN,
        manifest,
        pop,
        vae,
        device=device,
        split="test_locked",
        drifting=None,
        calibrate_mean=True,
        decode_batch_size=256,
        readout_mode="poisson_ipf",
    )
    dmso_libs = pr_pred.dmso_libraries
    pr_pred.seed = EVAL_SEED

    # PCA64 basis
    stack = ExitStack()
    ref = _Reference(REF, None, stack)
    center_t = torch.as_tensor(ref.pca["center"], device=device, dtype=torch.float32)
    basis_t = torch.as_tensor(ref.pca["basis"], device=device, dtype=torch.float32)
    scale_t = torch.as_tensor(ref.pca["scale"], device=device, dtype=torch.float32)
    dirs_t = torch.as_tensor(ref.pca["directions"], device=device, dtype=torch.float32)

    # High-detection within-Hallmark gene pairs (strictly from DMSO means)
    dmso_means_ref = np.load(REF / "dmso_means.npy")
    global_dmso_mean = dmso_means_ref[needed_pools].mean(axis=0)
    high_det_set = set(int(g) for g in np.where(global_dmso_mean > 0.5)[0])
    rng_p = np.random.default_rng(20261204)
    hm_pairs_a, hm_pairs_b = [], []
    for hname in hm_names:
        hd = [int(g) for g in hm_sets[hname] if int(g) in high_det_set]
        if len(hd) >= 6:
            all_p = [(hd[i], hd[j]) for i in range(len(hd)) for j in range(i + 1, len(hd))]
            if len(all_p) > 15:
                ch = rng_p.choice(len(all_p), size=15, replace=False)
                all_p = [all_p[i] for i in ch]
            for a, b in all_p:
                hm_pairs_a.append(a)
                hm_pairs_b.append(b)
    hm_pairs_a = np.array(hm_pairs_a, dtype=np.int64)
    hm_pairs_b = np.array(hm_pairs_b, dtype=np.int64)
    log(f"Sampled {len(hm_pairs_a)} high-detection within-Hallmark gene pairs")

    # Pre-build GPU Hallmark scoring matrix (14000, 50) & quantile grid for instant GPU _eval_q_end
    hm_mat_np = np.zeros((N_GENES, len(hm_names)), dtype=np.float32)
    for j, h in enumerate(hm_names):
        g = hm_sets[h]
        hm_mat_np[g, j] = 1.0 / len(g)
    hm_mat_t = torch.as_tensor(hm_mat_np, device=device, dtype=torch.float32)
    qs_t = torch.linspace(0.0, 1.0, 101, device=device, dtype=torch.float32)

    # Pre-decode VAE DMSO pools & compute basal cell states once per pool
    pool_q0 = {}
    pool_dmso_log = {}
    pool_basal_meta = {}
    for pid in needed_pools:
        q_cpu = pr_pred._pool(pid)  # (256, 14000) decoded probabilities
        pool_q0[pid] = q_cpu
        dmso_csr = raw_dmso_cache[pid]  # csr_matrix of raw counts
        n_avail = dmso_csr.shape[0]
        rng_d = np.random.default_rng([EVAL_SEED, pid, 99])
        idx_d = rng_d.choice(n_avail, size=min(256, n_avail), replace=False)
        d_raw = dmso_csr[idx_d].toarray().astype(np.float32)
        d_cp = d_raw * (10000.0 / np.maximum(d_raw.sum(axis=1, keepdims=True), 1e-12))
        d_log = np.log1p(d_cp).astype(np.float32)
        pool_dmso_log[pid] = d_log

        # Basal cell states on the 256 decoded VAE basal cells
        q0_log = np.log1p(q_cpu.numpy() * 10000.0).astype(np.float32)
        s_sc = score_gene_set(q0_log, s_idx)
        g2m_sc = score_gene_set(q0_log, g2m_idx)
        # Standard z-scored phase assignment within the pool
        sz = (s_sc - s_sc.mean()) / (s_sc.std() + 1e-8)
        gz = (g2m_sc - g2m_sc.mean()) / (g2m_sc.std() + 1e-8)
        phase = np.where((sz <= 0.3) & (gz <= 0.3), 0, np.where(sz > gz, 1, 2))  # 0=G1, 1=S, 2=G2M
        pool_basal_meta[pid] = {
            "q0_log": q0_log,
            "s_score": s_sc,
            "g2m_score": g2m_sc,
            "phase": phase,
            "hm_scores": np.stack(
                [score_gene_set(q0_log, hm_sets[h]) for h in hm_names], axis=1
            ),  # (256, 50)
            "dmso_hm_sd": np.array(
                [score_gene_set(d_log, hm_sets[h]).std() for h in hm_names], dtype=np.float32
            ),
            "dmso_hm_mean": np.array(
                [score_gene_set(d_log, hm_sets[h]).mean() for h in hm_names], dtype=np.float32
            ),
        }

    # Accumulators
    pre_steps_rec = (0, 1, 2, 3, 4, 6, 8, 12, 16)
    e2e_kpre_list = (0, 1, 2, 3, 4, 8, 16)
    e2e_kpost_list = (0, 1, 2, 3, 4, 8)

    probe_a1_rows = defaultdict(list)  # (step, quintile_or_ALL) -> list of dicts
    probe_a2_kpre = defaultdict(list)  # (k_pre, quintile_or_ALL) -> list of dicts (K_post=4)
    probe_a2_joint = defaultdict(
        list
    )  # (k_both, quintile_or_ALL) -> list of dicts (K_pre=K_post=K)
    probe_a2_kpost = defaultdict(list)  # (k_post, quintile_or_ALL) -> list of dicts (K_pre=4)

    # Probe B accumulators (381 x 50)
    n_c = len(sel)
    n_hm = len(hm_names)
    sd_real_b = np.zeros((n_c, n_hm), dtype=np.float32)
    sd_real_a = np.zeros((n_c, n_hm), dtype=np.float32)
    sd_pr = np.zeros((n_c, n_hm), dtype=np.float32)
    sd_dmso = np.zeros((n_c, n_hm), dtype=np.float32)
    iqr_real_b = np.zeros((n_c, n_hm), dtype=np.float32)
    iqr_pr = np.zeros((n_c, n_hm), dtype=np.float32)
    iqr_dmso = np.zeros((n_c, n_hm), dtype=np.float32)

    coex_corr_pr_vs_rb = []
    coex_corr_ra_vs_rb = []
    coex_corr_dmso_vs_rb = []
    gene_sd_corr_all = []
    gene_dsd_corr_deg = []
    gene_dsd_corr_ra_deg = []

    # Probe C accumulators
    cond_rows = []
    phase_kl_by_moa = defaultdict(lambda: {0: [], 1: [], 2: []})
    phase_logr_by_moa = defaultdict(lambda: {0: [], 1: [], 2: []})
    basal_vs_delta_corr = defaultdict(
        list
    )  # pathway -> list of r(basal_score, raked_delta) across relevant MoAs

    # Probe D (H4 UMAP conditions)
    h4_target_cids = {10048: "Trametinib_5uM", 10038: "Panobinostat_5uM"}
    probe_d_out = {}

    # Also build lookup for manifest row -> pr_pred.targets
    cid_to_row = {int(cid): i for i, cid in enumerate(manifest["cond_id"].to_numpy())}

    log(f"Running probes across {n_c} conditions...")
    for idx_c, row in sel.iterrows():
        cid = int(row["cond_id"])
        pid = int(row["dmso_pool_id"])
        qk = str(row["quintile"])
        moa = str(row["moa_family"])
        if cid not in real_cells:
            continue

        # Split real cells into Real_A and Real_B (exact same split seed as Exp 1)
        X_csr, L_real = real_cells[cid]
        n_real = X_csr.shape[0]
        rng_sp = np.random.default_rng([EVAL_SEED, cid, 55])
        perm = rng_sp.permutation(n_real)
        half = n_real // 2
        idx_a, idx_b = perm[:half], perm[half : 2 * half]
        # Convert to cp10k & log1p
        Xa = X_csr[idx_a].toarray().astype(np.float32)
        La = L_real[idx_a][:, None]
        Xa_cp = Xa / np.maximum(La, 1.0) * 10000.0
        Xa_log = np.log1p(Xa_cp)

        Xb = X_csr[idx_b].toarray().astype(np.float32)
        Lb = L_real[idx_b][:, None]
        Xb_cp = Xb / np.maximum(Lb, 1.0) * 10000.0
        Xb_log = np.log1p(Xb_cp)
        pi_b = (Xb_cp / 10000.0).mean(axis=0)

        Xb_log_t = torch.as_tensor(Xb_log, device=device, dtype=torch.float32)
        pi_b_t = torch.as_tensor(pi_b, device=device, dtype=torch.float32)
        ent_rb_t = torch.as_tensor(cell_entropy(Xb_cp), device=device, dtype=torch.float32)
        ent_rb_q = torch.quantile(ent_rb_t, qs_t)
        zero_rb = float((Xb_cp <= 0).mean())
        hm_rb_t = Xb_log_t @ hm_mat_t  # (Nb, 50)
        hm_rb = hm_rb_t.cpu().numpy()
        hm_rb_c_q = torch.quantile(
            hm_rb_t - hm_rb_t.mean(dim=0, keepdim=True), qs_t, dim=0
        )  # (101, 50)
        hm_ra = (
            (torch.as_tensor(Xa_log, device=device, dtype=torch.float32) @ hm_mat_t).cpu().numpy()
        )

        # Deployed PertRake target & basal pool
        m_row = cid_to_row[cid]
        pi_hat = pr_pred.targets[m_row].to(device=device, dtype=torch.float32)
        q0 = pool_q0[pid].to(device=device, dtype=torch.float32)
        dmso_lib = dmso_libs[pid]
        d_log = pool_dmso_log[pid]

        # ---- PROBE A1: Pure Pre-Poisson IPF convergence trace ----
        snaps, step_stats, seeded_mass = ipf_step_trace(
            q0, pi_hat, max_steps=16, record_steps=pre_steps_rec
        )
        for st in pre_steps_rec:
            probe_a1_rows[(st, "ALL")].append(step_stats[st])
            probe_a1_rows[(st, qk)].append(step_stats[st])

        # ---- PROBE A2: End-to-end sweep (100% GPU vectorized) ----
        def _eval_q_end(q_final, need_np=False):
            cp = (q_final * 10000.0).clamp_min(0.0)
            xl_t = torch.log1p(cp)
            swd, cswd = swd_and_cswd(xl_t, Xb_log_t, center_t, basis_t, scale_t, dirs_t)
            marg_l1 = float((q_final.mean(dim=0) - pi_b_t).abs().sum().item())
            hm_p_t = xl_t @ hm_mat_t  # (256, 50)
            hm_p_c_q = torch.quantile(hm_p_t - hm_p_t.mean(dim=0, keepdim=True), qs_t, dim=0)
            hm_w1 = float((hm_p_c_q - hm_rb_c_q).abs().mean().item())
            # GPU per-cell Shannon entropy
            p_norm = q_final.clamp_min(0.0)
            p_norm = p_norm / p_norm.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            ent_p = -(
                torch.where(
                    p_norm > 1e-12,
                    p_norm * torch.log(p_norm.clamp_min(1e-12)),
                    torch.zeros_like(p_norm),
                )
            ).sum(dim=-1)
            ent_w1 = float((torch.quantile(ent_p, qs_t) - ent_rb_q).abs().mean().item())
            zf = float((cp <= 0).float().mean().item())
            met = {
                "swd": swd,
                "cswd": cswd,
                "marg_l1": marg_l1,
                "hm_w1": hm_w1,
                "ent_w1": ent_w1,
                "zero_frac": zf,
                "zero_rb": zero_rb,
            }
            if need_np:
                return met, cp.cpu().numpy(), xl_t.cpu().numpy(), hm_p_t.cpu().numpy()
            return met, None, None, None

        # Cache Poisson output for each K_pre
        pr_4_4_data = None
        for kp in e2e_kpre_list:
            q_pre = snaps[kp][0]
            q_cnt = apply_poisson(q_pre, dmso_lib, EVAL_SEED, cid, device)
            # (a) Vary K_pre with fixed K_post=4
            q_fin = ipf_k(q_cnt, pi_hat, 4)
            met, cp_np, xl_np, hm_p = _eval_q_end(q_fin, need_np=(kp == 4))
            probe_a2_kpre[(kp, "ALL")].append(met)
            probe_a2_kpre[(kp, qk)].append(met)
            if kp == 4:
                pr_4_4_data = (met, cp_np, xl_np, hm_p, q_cnt)
            # (b) Joint K_pre = K_post = K
            if kp == 4:
                met_j = met
            else:
                q_j = ipf_k(q_cnt, pi_hat, kp)
                met_j, _, _, _ = _eval_q_end(q_j, need_np=False)
            probe_a2_joint[(kp, "ALL")].append(met_j)
            probe_a2_joint[(kp, qk)].append(met_j)

        # (c) Fixed K_pre=4, vary K_post
        q_cnt_4 = pr_4_4_data[4]
        for kpost in e2e_kpost_list:
            if kpost == 4:
                met_p = pr_4_4_data[0]
            else:
                q_p = ipf_k(q_cnt_4, pi_hat, kpost)
                met_p, _, _, _ = _eval_q_end(q_p, need_np=False)
            probe_a2_kpost[(kpost, "ALL")].append(met_p)
            probe_a2_kpost[(kpost, qk)].append(met_p)

        # ---- PROBE B: Emergent Single-Cell Heterogeneity (PertRake 4,4 vs Real_B) ----
        met_44, cp_pr, xl_pr, hm_pr, _ = pr_4_4_data
        bm = pool_basal_meta[pid]
        sd_real_b[idx_c] = hm_rb.std(axis=0)
        sd_real_a[idx_c] = hm_ra.std(axis=0)
        sd_pr[idx_c] = hm_pr.std(axis=0)
        sd_dmso[idx_c] = bm["dmso_hm_sd"]

        iqr_real_b[idx_c] = np.percentile(hm_rb, 75, axis=0) - np.percentile(hm_rb, 25, axis=0)
        iqr_pr[idx_c] = np.percentile(hm_pr, 75, axis=0) - np.percentile(hm_pr, 25, axis=0)
        hm_d = np.stack([score_gene_set(d_log, hm_sets[h]) for h in hm_names], axis=1)
        iqr_dmso[idx_c] = np.percentile(hm_d, 75, axis=0) - np.percentile(hm_d, 25, axis=0)

        # Pairwise Hallmark gene-gene correlation
        r_rb = pairwise_corr_subset(Xb_log, hm_pairs_a, hm_pairs_b)
        r_ra = pairwise_corr_subset(Xa_log, hm_pairs_a, hm_pairs_b)
        r_pr = pairwise_corr_subset(xl_pr, hm_pairs_a, hm_pairs_b)
        r_dm = pairwise_corr_subset(d_log, hm_pairs_a, hm_pairs_b)
        coex_corr_pr_vs_rb.append(float(pearsonr(r_pr, r_rb)[0]))
        coex_corr_ra_vs_rb.append(float(pearsonr(r_ra, r_rb)[0]))
        coex_corr_dmso_vs_rb.append(float(pearsonr(r_dm, r_rb)[0]))

        # Gene-level cell-to-cell SD & DEG Delta-SD
        gsd_rb = Xb_log.std(axis=0)
        gsd_ra = Xa_log.std(axis=0)
        gsd_pr = xl_pr.std(axis=0)
        gsd_dm = d_log.std(axis=0)
        gene_sd_corr_all.append(float(pearsonr(gsd_pr, gsd_rb)[0]))
        # Top-200 DEGs by Real_A vs DMSO mean shift (strictly cross-fit from Real_A!)
        deg_idx = np.argsort(np.abs(Xa_log.mean(axis=0) - d_log.mean(axis=0)))[-200:]
        dsd_rb = gsd_rb[deg_idx] - gsd_dm[deg_idx]
        dsd_ra = gsd_ra[deg_idx] - gsd_dm[deg_idx]
        dsd_pr = gsd_pr[deg_idx] - gsd_dm[deg_idx]
        if dsd_rb.std() > 1e-6 and dsd_pr.std() > 1e-6:
            gene_dsd_corr_deg.append(float(pearsonr(dsd_pr, dsd_rb)[0]))
        if dsd_rb.std() > 1e-6 and dsd_ra.std() > 1e-6:
            gene_dsd_corr_ra_deg.append(float(pearsonr(dsd_ra, dsd_rb)[0]))

        # ---- PROBE C: Inside Raking Dual Multipliers (step 4 pre-Poisson) ----
        q_pre4, a_cum4, b_cum4, kl_cell4 = snaps[4]
        kl_np = kl_cell4.cpu().numpy()
        log_r_np = np.log(np.maximum(a_cum4.cpu().numpy(), 1e-12))
        b_np = b_cum4.cpu().numpy()
        pos_b = b_np[b_np > 0]
        log_c_sd = float(np.std(np.log(np.maximum(pos_b, 1e-12))))
        frac_c_gt3 = float((b_np > 3.0).mean())
        frac_c_lt033 = float(((b_np > 0) & (b_np < 1.0 / 3.0)).mean())

        # Cell-cycle phase stratification of per-cell KL and log(r_i)
        ph = bm["phase"]
        for ph_id in (0, 1, 2):
            m_ph = ph == ph_id
            if m_ph.sum() >= 5:
                # Store relative KL (cell phase mean / condition mean) to remove condition scale!
                phase_kl_by_moa[moa][ph_id].append(
                    float(kl_np[m_ph].mean() / (kl_np.mean() + 1e-12))
                )
                phase_logr_by_moa[moa][ph_id].append(float(log_r_np[m_ph].mean() - log_r_np.mean()))

        # Within-condition correlation: basal pathway score vs Raking pre-IPF cell-level pathway shift
        q_pre4_log = np.log1p(q_pre4.cpu().numpy() * 10000.0).astype(np.float32)
        for h_focus in (
            "HALLMARK_G2M_CHECKPOINT",
            "HALLMARK_E2F_TARGETS",
            "HALLMARK_MYC_TARGETS_V1",
            "HALLMARK_KRAS_SIGNALING_UP",
            "HALLMARK_TNFA_SIGNALING_VIA_NFKB",
            "HALLMARK_P53_PATHWAY",
        ):
            if h_focus in hm_sets:
                hi = hm_names.index(h_focus)
                s0 = bm["hm_scores"][:, hi]
                s1 = score_gene_set(q_pre4_log, hm_sets[h_focus])
                ds = s1 - s0
                if s0.std() > 1e-6 and ds.std() > 1e-6:
                    basal_vs_delta_corr[(moa, h_focus)].append(float(pearsonr(s0, ds)[0]))

        cond_rows.append(
            {
                "cond_id": cid,
                "line": str(row["line"]),
                "parent_group": str(row["parent_group"]),
                "dose": float(row["dose"]),
                "quintile": qk,
                "moa_family": moa,
                "novel_state_frac": float(row["novel_state_frac"]),
                "kl_mean": float(kl_np.mean()),
                "kl_p95": float(np.percentile(kl_np, 95)),
                "kl_cv": float(kl_np.std() / (kl_np.mean() + 1e-12)),
                "log_r_sd": float(log_r_np.std()),
                "log_c_sd": log_c_sd,
                "frac_c_gt3": frac_c_gt3,
                "frac_c_lt033": frac_c_lt033,
                "seeded_mass": float(seeded_mass),
                "cswd": met_44["cswd"],
                "swd": met_44["swd"],
                "hm_w1": met_44["hm_w1"],
                "ent_w1": met_44["ent_w1"],
                "marg_l1": met_44["marg_l1"],
            }
        )

        # ---- PROBE D: H4 UMAP pathway scores ----
        if cid in h4_target_cids:
            tag = h4_target_cids[cid]
            all_real_cp = (
                X_csr.toarray().astype(np.float32) / np.maximum(L_real[:, None], 1.0)
            ) * 10000.0
            all_real_log = np.log1p(all_real_cp)
            sigs = {
                "MAPK_output_10g": mapk_idx,
                "G2M_CHECKPOINT": hm_sets["HALLMARK_G2M_CHECKPOINT"],
                "E2F_TARGETS": hm_sets["HALLMARK_E2F_TARGETS"],
                "KRAS_SIGNALING_UP": hm_sets["HALLMARK_KRAS_SIGNALING_UP"],
                "MYC_TARGETS_V1": hm_sets["HALLMARK_MYC_TARGETS_V1"],
                "P53_PATHWAY": hm_sets["HALLMARK_P53_PATHWAY"],
                "TNFA_NFKB": hm_sets["HALLMARK_TNFA_SIGNALING_VIA_NFKB"],
                "APOPTOSIS": hm_sets["HALLMARK_APOPTOSIS"],
            }
            if "CDKN1A" in sym2idx:
                sigs["CDKN1A"] = np.array([sym2idx["CDKN1A"]], dtype=np.int64)
            sig_stats = {}
            for sname, sidxs in sigs.items():
                vd = score_gene_set(d_log, sidxs)
                vr = score_gene_set(all_real_log, sidxs)
                vp = score_gene_set(xl_pr, sidxs)
                sig_stats[sname] = {
                    "dmso_mean": float(vd.mean()),
                    "dmso_sd": float(vd.std()),
                    "real_mean": float(vr.mean()),
                    "real_sd": float(vr.std()),
                    "pr_mean": float(vp.mean()),
                    "pr_sd": float(vp.std()),
                    "w1_real_pr": float(w1_1d_batch(vr[:, None], vp[:, None])[0]),
                    "w1_real_dmso": float(w1_1d_batch(vr[:, None], vd[:, None])[0]),
                }
            probe_d_out[tag] = {
                "cond_id": cid,
                "kl_mean": float(kl_np.mean()),
                "kl_p95": float(np.percentile(kl_np, 95)),
                "kl_corr_with_basal_g2m": float(pearsonr(kl_np, bm["g2m_score"])[0]),
                "kl_corr_with_basal_mapk": float(
                    pearsonr(kl_np, score_gene_set(bm["q0_log"], mapk_idx))[0]
                ),
                "signatures": sig_stats,
            }

        if (idx_c + 1) % 75 == 0:
            log(f"  processed {idx_c + 1}/{n_c} conditions ({time.time() - t0:.1f}s)")

    # Aggregate results cleanly
    def _agg_rows(row_dict):
        out = {}
        for (k, grp), lst in row_dict.items():
            out.setdefault(grp, {})[str(k)] = {
                m: float(np.mean([d[m] for d in lst])) for m in lst[0].keys()
            }
        return out

    # Probe B summaries
    # 1. Per-pathway mean SD across 381 conds (50 points)
    pw_sd_rb = sd_real_b.mean(axis=0)
    pw_sd_ra = sd_real_a.mean(axis=0)
    pw_sd_pr = sd_pr.mean(axis=0)

    # 2. Per-pathway mean Delta-SD (treated - DMSO) across 381 conds (50 points) and across Q4+Q5 strong conds
    dsd_rb = sd_real_b - sd_dmso
    dsd_ra = sd_real_a - sd_dmso
    dsd_pr = sd_pr - sd_dmso
    diqr_rb = iqr_real_b - iqr_dmso
    diqr_pr = iqr_pr - iqr_dmso
    q_arr = sel["quintile"].to_numpy()
    strong_m = np.isin(q_arr, ["Q4", "Q5"])
    q5_m = q_arr == "Q5"

    # Per-pathway delta-SD correlation across the 381 conditions
    per_pw_dsd_r = {}
    for j, hname in enumerate(hm_names):
        r_p = float(pearsonr(dsd_pr[:, j], dsd_rb[:, j])[0]) if dsd_rb[:, j].std() > 1e-6 else 0.0
        r_c = float(pearsonr(dsd_ra[:, j], dsd_rb[:, j])[0]) if dsd_rb[:, j].std() > 1e-6 else 0.0
        per_pw_dsd_r[hname] = {
            "pr_vs_rb_r": r_p,
            "ra_vs_rb_r": r_c,
            "mean_sd_rb": float(pw_sd_rb[j]),
            "mean_sd_pr": float(pw_sd_pr[j]),
            "mean_dsd_rb_q5": float(dsd_rb[q5_m, j].mean()),
            "mean_dsd_pr_q5": float(dsd_pr[q5_m, j].mean()),
        }

    probe_b_summary = {
        "n_pathways": n_hm,
        "pathway_mean_sd_50_pearson_r": float(pearsonr(pw_sd_pr, pw_sd_rb)[0]),
        "pathway_mean_sd_50_spearman_rho": float(spearmanr(pw_sd_pr, pw_sd_rb)[0]),
        "pathway_mean_sd_50_ceiling_ra_rb_r": float(pearsonr(pw_sd_ra, pw_sd_rb)[0]),
        "all_cond_pathway_sd_pearson_r": float(pearsonr(sd_pr.ravel(), sd_real_b.ravel())[0]),
        "all_cond_pathway_sd_ceiling_r": float(pearsonr(sd_real_a.ravel(), sd_real_b.ravel())[0]),
        "pathway_mean_delta_sd_50_all_r": float(
            pearsonr(dsd_pr.mean(axis=0), dsd_rb.mean(axis=0))[0]
        ),
        "pathway_mean_delta_sd_50_q5_r": float(
            pearsonr(dsd_pr[q5_m].mean(axis=0), dsd_rb[q5_m].mean(axis=0))[0]
        ),
        "pathway_mean_delta_sd_50_q5_ceiling_r": float(
            pearsonr(dsd_ra[q5_m].mean(axis=0), dsd_rb[q5_m].mean(axis=0))[0]
        ),
        "all_cond_pathway_delta_sd_r": float(pearsonr(dsd_pr.ravel(), dsd_rb.ravel())[0]),
        "all_cond_pathway_delta_sd_ceiling_r": float(pearsonr(dsd_ra.ravel(), dsd_rb.ravel())[0]),
        "strong_q45_cond_pathway_delta_sd_r": float(
            pearsonr(dsd_pr[strong_m].ravel(), dsd_rb[strong_m].ravel())[0]
        ),
        "strong_q45_cond_pathway_delta_sd_ceiling_r": float(
            pearsonr(dsd_ra[strong_m].ravel(), dsd_rb[strong_m].ravel())[0]
        ),
        "strong_q45_cond_pathway_delta_iqr_r": float(
            pearsonr(diqr_pr[strong_m].ravel(), diqr_rb[strong_m].ravel())[0]
        ),
        "coex_pairwise_r_pr_vs_rb_mean": float(np.mean(coex_corr_pr_vs_rb)),
        "coex_pairwise_r_ra_vs_rb_mean": float(np.mean(coex_corr_ra_vs_rb)),
        "coex_pairwise_r_dmso_vs_rb_mean": float(np.mean(coex_corr_dmso_vs_rb)),
        "gene_sd_all14k_pearson_r_mean": float(np.mean(gene_sd_corr_all)),
        "gene_delta_sd_top200deg_pr_r_mean": float(np.mean(gene_dsd_corr_deg)),
        "gene_delta_sd_top200deg_ra_ceiling_r_mean": float(np.mean(gene_dsd_corr_ra_deg)),
        "top_10_pathways_by_dsd_r": sorted(
            [{"pathway": k, **v} for k, v in per_pw_dsd_r.items()],
            key=lambda x: x["pr_vs_rb_r"],
            reverse=True,
        )[:10],
        "per_pathway_summary": per_pw_dsd_r,
    }

    # Probe C summaries
    cdf = pd.DataFrame(cond_rows)
    cdf.to_parquet(OUT / "raking_bio_probe_per_cond.parquet", index=False)

    diag_cols = ["kl_mean", "kl_p95", "log_r_sd", "log_c_sd", "frac_c_gt3", "seeded_mass"]
    target_cols = ["novel_state_frac", "cswd", "swd", "hm_w1", "ent_w1"]
    self_diag_corr = {}
    for dc in diag_cols:
        self_diag_corr[dc] = {}
        for tc in target_cols:
            rho, pval = spearmanr(cdf[dc], cdf[tc])
            r_p, _ = pearsonr(cdf[dc], cdf[tc])
            self_diag_corr[dc][tc] = {
                "spearman_rho": float(rho),
                "pearson_r": float(r_p),
                "p_spearman": float(pval),
            }

    by_moa_diag = {}
    for moa, grp in cdf.groupby("moa_family"):
        by_moa_diag[moa] = {
            "n": int(len(grp)),
            "novel_state_frac": float(grp["novel_state_frac"].mean()),
            "kl_mean": float(grp["kl_mean"].mean()),
            "kl_p95": float(grp["kl_p95"].mean()),
            "log_r_sd": float(grp["log_r_sd"].mean()),
            "log_c_sd": float(grp["log_c_sd"].mean()),
            "seeded_mass": float(grp["seeded_mass"].mean()),
            "cswd": float(grp["cswd"].mean()),
            "hm_w1": float(grp["hm_w1"].mean()),
        }

    hdac_dose = {}
    for drug in ("Panobinostat", "Belinostat"):
        sub = cdf[cdf["parent_group"].str.lower() == drug.lower()]
        if len(sub) > 0:
            hdac_dose[drug] = {}
            for dval, grp in sub.groupby("dose"):
                hdac_dose[drug][str(dval)] = {
                    "n": int(len(grp)),
                    "novel_state_frac": float(grp["novel_state_frac"].mean()),
                    "kl_mean": float(grp["kl_mean"].mean()),
                    "cswd": float(grp["cswd"].mean()),
                    "log_c_sd": float(grp["log_c_sd"].mean()),
                }

    phase_kl_summary = {}
    for moa, d_ph in phase_kl_by_moa.items():
        phase_kl_summary[moa] = {
            "rel_kl_G1": float(np.mean(d_ph[0])) if d_ph[0] else None,
            "rel_kl_S": float(np.mean(d_ph[1])) if d_ph[1] else None,
            "rel_kl_G2M": float(np.mean(d_ph[2])) if d_ph[2] else None,
            "rel_logr_G1": (
                float(np.mean(phase_logr_by_moa[moa][0])) if phase_logr_by_moa[moa][0] else None
            ),
            "rel_logr_S": (
                float(np.mean(phase_logr_by_moa[moa][1])) if phase_logr_by_moa[moa][1] else None
            ),
            "rel_logr_G2M": (
                float(np.mean(phase_logr_by_moa[moa][2])) if phase_logr_by_moa[moa][2] else None
            ),
            "n_conds": len(d_ph[0]),
        }

    basal_delta_summary = {}
    for (moa, hf), vals in basal_vs_delta_corr.items():
        basal_delta_summary.setdefault(moa, {})[hf] = float(np.mean(vals))

    summary = {
        "n_conditions": int(len(cdf)),
        "elapsed_sec": float(time.time() - t0),
        "probe_a1_pre_ipf_convergence": _agg_rows(probe_a1_rows),
        "probe_a2_e2e_vary_kpre_kpost4": _agg_rows(probe_a2_kpre),
        "probe_a2_e2e_joint_k": _agg_rows(probe_a2_joint),
        "probe_a2_e2e_kpre4_vary_kpost": _agg_rows(probe_a2_kpost),
        "probe_b_emergent_heterogeneity": probe_b_summary,
        "probe_c_self_diagnostic_corr": self_diag_corr,
        "probe_c_by_moa": by_moa_diag,
        "probe_c_hdac_dose": hdac_dose,
        "probe_c_phase_kl_by_moa": phase_kl_summary,
        "probe_c_basal_vs_delta_corr": basal_delta_summary,
        "probe_d_h4_umap_pathways": probe_d_out,
    }
    out_json = OUT / "raking_bio_probe_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"DONE in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()
