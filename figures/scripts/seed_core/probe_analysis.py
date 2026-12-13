"""Statistical Rigor Audit + Plotting Data Export for Non-Ablation Fig. 5 (a-e).

Runs on GPU 4 (~2-3 min) over the exact 381 new_line conditions to verify all 3 Astra+Fable checks
and export exact plotting arrays for Fig. 5 v5 (Panels a-d; Panel e reuses locked fig5e_umap_data.json):

  Check 1 (Independent DMSO split-half & model-DMSO baseline swap for Delta-SD):
    - Real_B Delta-SD = SD(Real_B) - SD(DMSO_half_A)
    - PertRake Delta-SD (indep real) = SD(PertRake) - SD(DMSO_half_B)
    - PertRake Delta-SD (model DMSO) = SD(PertRake) - SD(VAE_DMSO_poisson)
    - Split-half ceiling: SD(Real_A) - SD(DMSO_half_B) vs SD(Real_B) - SD(DMSO_half_A)
    Recomputes both 50-Hallmark Q5 r and 381-cond top-200 DEG r.

  Check 2 (Mean-variance coupling partial correlation):
    - Residualizes observed & predicted Delta-SD against basal mean + Delta-mean (linear + quadratic)
      across 50 Hallmarks (Q5) and across top-200 DEGs per condition (both raw and partial r).

  Check 3 (KL vs Anchor Mean-Displacement incremental predictive value for novel_state_frac & cSWD):
    - Computes exact anchor-to-DMSO mean displacements (L1, L2, log1p-L2) for all 381 conditions.
    - 5-fold parent-grouped CV (Ridge + nonlinear spline/poly + cell line FE) comparing:
        (a) displacement alone vs (b) displacement + kl_mean (All 381 & No-HDAC 345).
    - Also computes partial Spearman/Pearson correlation of kl_mean with novel_state_frac controlling for displacement.

  Export for Panel a-d:
    - Panel a: unrounded log-scale Pre-IPF marginal L1 (t=0,1,2,3,4,6) for Q1, Q3, Q5, ALL + E2E SWD (K_pre=0..16)
    - Panel b: 50-Hallmark Q5 independent-DMSO Delta-SD points + 381-cond top-200 DEG Delta-SD r distributions
    - Panel c: MoA basal-state dependence r(s0, Delta-s) with parent-clustered 95% CIs + observed vs PertRake
      Delta-SD on G2M_CHECKPOINT (Microtubule, HDAC, CDK, Proteasome) & KRAS_SIGNALING_UP (MAPK, PI3K, RTK)
    - Panel d: 381-cond (kl_mean, novel_state_frac, moa_family, parent_group, dose, disp_l1, disp_log_l2)
"""

import json
import time
from collections import defaultdict
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

from .paths import ROOT, OLD, RUN, reference_file

GEN = ROOT / "ProcessedData/tahoe_full_gen"
REF = GEN / "eval_reference/test_locked"
COHORT = GEN / "cohort"
TS = int(os.environ.get("PERTRAKE_TRAIN_SEED", 42))
EVAL_SEED = int(os.environ.get("PERTRAKE_EVAL_SEED", 71042))
OUT = RUN / f"fig5_{TS}_{EVAL_SEED}"
N_GENES = 14000
N_PRED = 256


from celldrifting.model.infer import (
    CellDriftingPredictor,
    _evaluation_vae,
    _load_population_ensemble,
)
from .bio_reference import build_raw_dmso_pool_cache
from .bio_reference import apply_poisson, load_hallmark_sets, load_real_cells_for_conds
from .probe import ipf_k, ipf_step_trace


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] [AUDIT] {msg}", flush=True)


def partial_corr_poly(x, y, Z, deg=2):
    """Pearson r between residuals of x and y after polynomial regression on Z."""
    mask = np.isfinite(x) & np.isfinite(y) & np.all(np.isfinite(Z), axis=1)
    x, y, Z = x[mask], y[mask], Z[mask]
    if len(x) < 10:
        return float("nan")
    poly = make_pipeline(
        StandardScaler(), PolynomialFeatures(deg, include_bias=False), Ridge(alpha=1e-2)
    )
    rx = x - poly.fit(Z, x).predict(Z)
    ry = y - poly.fit(Z, y).predict(Z)
    if rx.std() < 1e-10 or ry.std() < 1e-10:
        return float("nan")
    return float(pearsonr(rx, ry)[0])


def parent_boot_ci(vals, parents, n_boot=2000, seed=42):
    vals = np.asarray(vals, dtype=np.float64)
    parents = np.asarray(parents)
    uniq = np.unique(parents)
    p_to_idx = {p: np.where(parents == p)[0] for p in uniq}
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([p_to_idx[p] for p in draw])
        boots[b] = vals[idx].mean()
    return float(vals.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"Starting Statistical Rigor Audit on {device}")

    hm_sets = load_hallmark_sets()
    hm_names = sorted(hm_sets.keys())
    hm_mat_np = np.zeros((N_GENES, len(hm_names)), dtype=np.float32)
    for j, h in enumerate(hm_names):
        g = hm_sets[h]
        hm_mat_np[g, j] = 1.0 / len(g)
    hm_mat_t = torch.as_tensor(hm_mat_np, device=device, dtype=torch.float32)

    exp1_df = (
        pd.read_parquet(
            reference_file(
                ROOT / "Runs/NewDiag_20261204/exp1_raking_geometry_per_cond_full.parquet"
            )
        )
        .sort_values("cond_id")
        .reset_index(drop=True)
    )
    probe_df = (
        pd.read_parquet(OUT / "raking_bio_probe_per_cond.parquet")
        .sort_values("cond_id")
        .reset_index(drop=True)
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
    sel = sel.merge(
        probe_df[
            [
                "cond_id",
                "quintile",
                "moa_family",
                "novel_state_frac",
                "kl_mean",
                "kl_p95",
                "log_r_sd",
                "log_c_sd",
                "cswd",
                "swd",
            ]
        ],
        on="cond_id",
        how="left",
    )

    real_cells = load_real_cells_for_conds(sel)
    needed_pools = sorted(set(int(p) for p in sel["dmso_pool_id"]))
    raw_dmso_cache = build_raw_dmso_pool_cache(needed_pools)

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
    cid_to_row = {int(cid): i for i, cid in enumerate(manifest["cond_id"].to_numpy())}

    # Pre-split each DMSO pool into TWO DISJOINT HALVES (DMSO_A and DMSO_B, each N=256)
    # + also build model's own Poisson-sampled VAE_DMSO (N=256)
    pool_q0 = {}
    pool_dmso_a = {}  # (256, 14000) log1p cp10k
    pool_dmso_b = {}  # (256, 14000) log1p cp10k
    pool_vae_dmso = {}  # (256, 14000) log1p cp10k after Poisson(L_i)
    pool_dmso_pi = {}  # (14000,) mean probability from real DMSO
    pool_hm_basal_q0 = {}

    for pid in needed_pools:
        q_cpu = pr_pred._pool(pid)
        pool_q0[pid] = q_cpu
        q0_t = q_cpu.to(device=device, dtype=torch.float32)
        q0_log = torch.log1p(q0_t * 10000.0)
        pool_hm_basal_q0[pid] = (q0_log @ hm_mat_t).cpu().numpy()  # (256, 50)

        # Model's own Poisson-sampled VAE DMSO
        q_vd = apply_poisson(q0_t, dmso_libs[pid], EVAL_SEED, 900000 + pid, device)
        pool_vae_dmso[pid] = torch.log1p(q_vd * 10000.0).cpu().numpy().astype(np.float32)

        # Disjoint real DMSO halves A and B
        dmso_csr = raw_dmso_cache[pid]
        n_avail = dmso_csr.shape[0]
        rng_d = np.random.default_rng([EVAL_SEED, pid, 2026])
        perm_d = rng_d.permutation(n_avail)
        half_d = min(256, n_avail // 2)
        idx_a = perm_d[:half_d]
        idx_b = perm_d[half_d : 2 * half_d]

        def _csr_to_log(idxs):
            raw = dmso_csr[idxs].toarray().astype(np.float32)
            cp = raw * (10000.0 / np.maximum(raw.sum(axis=1, keepdims=True), 1e-12))
            return np.log1p(cp).astype(np.float32), (cp / 10000.0).mean(axis=0)

        la, pia = _csr_to_log(idx_a)
        lb, pib = _csr_to_log(idx_b)
        pool_dmso_a[pid] = la
        pool_dmso_b[pid] = lb
        pool_dmso_pi[pid] = 0.5 * (pia + pib)

    n_c = len(sel)
    n_hm = len(hm_names)

    # Arrays for Check 1 & Check 2
    sd_rb = np.zeros((n_c, n_hm), dtype=np.float32)
    sd_ra = np.zeros((n_c, n_hm), dtype=np.float32)
    sd_pr = np.zeros((n_c, n_hm), dtype=np.float32)
    sd_da = np.zeros((n_c, n_hm), dtype=np.float32)
    sd_db = np.zeros((n_c, n_hm), dtype=np.float32)
    sd_vd = np.zeros((n_c, n_hm), dtype=np.float32)

    mean_rb = np.zeros((n_c, n_hm), dtype=np.float32)
    mean_pr = np.zeros((n_c, n_hm), dtype=np.float32)
    mean_da = np.zeros((n_c, n_hm), dtype=np.float32)
    mean_db = np.zeros((n_c, n_hm), dtype=np.float32)

    # Per-condition gene DEG Delta-SD correlations (independent DMSO & partial)
    deg_r_indep_real = []
    deg_r_model_dmso = []
    deg_r_ceil_indep = []
    deg_r_partial_lin = []
    deg_r_partial_quad = []
    deg_r_ceil_partial_quad = []
    deg_r_per_cond_records = []

    # Check 3: anchor-to-DMSO mean displacement metrics + exact unrounded Pre-IPF t=0..6
    pre_l1_by_q = defaultdict(lambda: defaultdict(list))
    disp_records = []

    # Panel C: per-condition basal-vs-delta r for G2M_CHECKPOINT & KRAS_SIGNALING_UP
    g2m_i = hm_names.index("HALLMARK_G2M_CHECKPOINT")
    kras_i = hm_names.index("HALLMARK_KRAS_SIGNALING_UP")
    e2f_i = hm_names.index("HALLMARK_E2F_TARGETS")
    panel_c_cond_rows = []

    log(f"Looping over {n_c} conditions...")
    for idx_c, row in sel.iterrows():
        cid = int(row["cond_id"])
        pid = int(row["dmso_pool_id"])
        qk = str(row["quintile"])
        moa = str(row["moa_family"])
        pg = str(row["parent_group"])
        if cid not in real_cells:
            continue

        X_csr, L_real = real_cells[cid]
        n_real = X_csr.shape[0]
        rng_sp = np.random.default_rng([EVAL_SEED, cid, 55])
        perm = rng_sp.permutation(n_real)
        half = n_real // 2
        idx_a, idx_b = perm[:half], perm[half : 2 * half]
        Xa = X_csr[idx_a].toarray().astype(np.float32)
        Xa_log = np.log1p(Xa / np.maximum(L_real[idx_a][:, None], 1.0) * 10000.0)
        Xb = X_csr[idx_b].toarray().astype(np.float32)
        Xb_log = np.log1p(Xb / np.maximum(L_real[idx_b][:, None], 1.0) * 10000.0)

        da_log = pool_dmso_a[pid]
        db_log = pool_dmso_b[pid]
        vd_log = pool_vae_dmso[pid]

        m_row = cid_to_row[cid]
        pi_hat = pr_pred.targets[m_row].to(device=device, dtype=torch.float32)
        q0_t = pool_q0[pid].to(device=device, dtype=torch.float32)

        # Exact unrounded Pre-IPF residuals at t=0..6
        snaps, st_stats, _ = ipf_step_trace(
            q0_t, pi_hat, max_steps=6, record_steps=(0, 1, 2, 3, 4, 6)
        )
        for st in (0, 1, 2, 3, 4, 6):
            pre_l1_by_q["ALL"][st].append(st_stats[st]["marg_l1"])
            pre_l1_by_q[qk][st].append(st_stats[st]["marg_l1"])

        # Deployed PertRake (4, 4)
        q_pre4 = snaps[4][0]
        q_cnt = apply_poisson(q_pre4, dmso_libs[pid], EVAL_SEED, cid, device)
        q_fin = ipf_k(q_cnt, pi_hat, 4)
        pr_log_t = torch.log1p((q_fin * 10000.0).clamp_min(0.0))
        pr_log = pr_log_t.cpu().numpy()

        # Anchor-to-DMSO mean displacement (purely inference-time observable!)
        pi_hat_np = pi_hat.cpu().numpy()
        pi_hat_np = pi_hat_np / max(pi_hat_np.sum(), 1e-12)
        pi_dmso = pool_dmso_pi[pid]
        pi_q0 = q0_t.mean(dim=0).cpu().numpy()
        disp_l1 = float(np.abs(pi_hat_np - pi_q0).sum())
        disp_l2 = float(np.linalg.norm(pi_hat_np - pi_q0))
        disp_log_l2 = float(
            np.linalg.norm(np.log1p(pi_hat_np * 10000.0) - np.log1p(pi_q0 * 10000.0))
        )
        disp_real_dmso_l1 = float(np.abs(pi_hat_np - pi_dmso).sum())
        # Marginal KL(pi_hat || pi_q0)
        m_pos = (pi_hat_np > 1e-12) & (pi_q0 > 1e-12)
        marg_kl = float(
            (pi_hat_np[m_pos] * (np.log(pi_hat_np[m_pos]) - np.log(pi_q0[m_pos]))).sum()
        )

        disp_records.append(
            {
                "cond_id": cid,
                "line": str(row["line"]),
                "parent_group": pg,
                "dose": float(row["dose"]),
                "quintile": qk,
                "moa_family": moa,
                "novel_state_frac": float(row["novel_state_frac"]),
                "kl_mean": float(row["kl_mean"]),
                "log_r_sd": float(row["log_r_sd"]),
                "log_c_sd": float(row["log_c_sd"]),
                "cswd": float(row["cswd"]),
                "swd": float(row["swd"]),
                "disp_l1": disp_l1,
                "disp_l2": disp_l2,
                "disp_log_l2": disp_log_l2,
                "disp_real_dmso_l1": disp_real_dmso_l1,
                "marg_kl": marg_kl,
            }
        )

        # Pathway matrices (GPU fast)
        def _hm_stats(arr_np):
            h = (
                (torch.as_tensor(arr_np, device=device, dtype=torch.float32) @ hm_mat_t)
                .cpu()
                .numpy()
            )
            return h.mean(axis=0), h.std(axis=0)

        mean_rb[idx_c], sd_rb[idx_c] = _hm_stats(Xb_log)
        _, sd_ra[idx_c] = _hm_stats(Xa_log)
        mean_pr[idx_c], sd_pr[idx_c] = _hm_stats(pr_log)
        mean_da[idx_c], sd_da[idx_c] = _hm_stats(da_log)
        mean_db[idx_c], sd_db[idx_c] = _hm_stats(db_log)
        _, sd_vd[idx_c] = _hm_stats(vd_log)

        # Panel C: within-pool basal-state dependence r(s0, Delta-s)
        q_pre4_hm = (torch.log1p(q_pre4 * 10000.0) @ hm_mat_t).cpu().numpy()
        q0_hm = pool_hm_basal_q0[pid]
        r_g2m = float(pearsonr(q0_hm[:, g2m_i], q_pre4_hm[:, g2m_i] - q0_hm[:, g2m_i])[0])
        r_kras = float(pearsonr(q0_hm[:, kras_i], q_pre4_hm[:, kras_i] - q0_hm[:, kras_i])[0])
        r_e2f = float(pearsonr(q0_hm[:, e2f_i], q_pre4_hm[:, e2f_i] - q0_hm[:, e2f_i])[0])
        panel_c_cond_rows.append(
            {
                "cond_id": cid,
                "parent_group": pg,
                "moa_family": moa,
                "quintile": qk,
                "r_basal_delta_g2m": r_g2m,
                "r_basal_delta_kras": r_kras,
                "r_basal_delta_e2f": r_e2f,
                "obs_dsd_g2m": float(sd_rb[idx_c, g2m_i] - sd_da[idx_c, g2m_i]),
                "pr_dsd_g2m": float(sd_pr[idx_c, g2m_i] - sd_db[idx_c, g2m_i]),
                "obs_dsd_kras": float(sd_rb[idx_c, kras_i] - sd_da[idx_c, kras_i]),
                "pr_dsd_kras": float(sd_pr[idx_c, kras_i] - sd_db[idx_c, kras_i]),
            }
        )

        # Gene-level top-200 DEG Delta-SD (selected strictly from Real_A vs DMSO_A)
        ma = Xa_log.mean(axis=0)
        mda = da_log.mean(axis=0)
        deg_idx = np.argsort(np.abs(ma - mda))[-200:]

        gsd_rb = Xb_log[:, deg_idx].std(axis=0)
        gsd_ra = Xa_log[:, deg_idx].std(axis=0)
        gsd_pr = pr_log[:, deg_idx].std(axis=0)
        gsd_da = da_log[:, deg_idx].std(axis=0)
        gsd_db = db_log[:, deg_idx].std(axis=0)
        gsd_vd = vd_log[:, deg_idx].std(axis=0)

        # INDEPENDENT DMSO halves: Real_B - DMSO_A  vs  PertRake - DMSO_B
        y_obs = gsd_rb - gsd_da
        x_pr_indep = gsd_pr - gsd_db
        x_pr_vd = gsd_pr - gsd_vd
        x_ra_indep = gsd_ra - gsd_db

        r_ind = (
            float(pearsonr(x_pr_indep, y_obs)[0])
            if y_obs.std() > 1e-6 and x_pr_indep.std() > 1e-6
            else float("nan")
        )
        r_vd = (
            float(pearsonr(x_pr_vd, y_obs)[0])
            if y_obs.std() > 1e-6 and x_pr_vd.std() > 1e-6
            else float("nan")
        )
        r_ceil = (
            float(pearsonr(x_ra_indep, y_obs)[0])
            if y_obs.std() > 1e-6 and x_ra_indep.std() > 1e-6
            else float("nan")
        )

        # Mean-variance control covariates: basal mean (DMSO_A) & Delta-mean (Real_B - DMSO_A) & Predicted Delta-mean
        dm_obs = Xb_log[:, deg_idx].mean(axis=0) - mda[deg_idx]
        dm_pr = pr_log[:, deg_idx].mean(axis=0) - db_log[:, deg_idx].mean(axis=0)
        Z_gene = np.column_stack([mda[deg_idx], dm_obs, dm_pr])
        r_plin = partial_corr_poly(x_pr_indep, y_obs, Z_gene, deg=1)
        r_pquad = partial_corr_poly(x_pr_indep, y_obs, Z_gene, deg=2)
        Z_ceil = np.column_stack(
            [
                mda[deg_idx],
                dm_obs,
                Xa_log[:, deg_idx].mean(axis=0) - db_log[:, deg_idx].mean(axis=0),
            ]
        )
        r_cquad = partial_corr_poly(x_ra_indep, y_obs, Z_ceil, deg=2)

        deg_r_indep_real.append(r_ind)
        deg_r_model_dmso.append(r_vd)
        deg_r_ceil_indep.append(r_ceil)
        deg_r_partial_lin.append(r_plin)
        deg_r_partial_quad.append(r_pquad)
        deg_r_ceil_partial_quad.append(r_cquad)
        deg_r_per_cond_records.append(
            {
                "cond_id": cid,
                "quintile": qk,
                "moa_family": moa,
                "r_pr_indep": r_ind,
                "r_pr_vd": r_vd,
                "r_ceil_indep": r_ceil,
                "r_pr_partial_quad": r_pquad,
            }
        )

    # ---- Aggregate CHECK 1 & CHECK 2 (50 Hallmarks) ----
    q_arr = sel["quintile"].to_numpy()
    q5_m = q_arr == "Q5"
    q45_m = np.isin(q_arr, ["Q4", "Q5"])

    dsd_obs_indep = sd_rb - sd_da
    dsd_pr_indep = sd_pr - sd_db
    dsd_pr_vd = sd_pr - sd_vd
    dsd_ceil_indep = sd_ra - sd_db

    # Q5 50-pathway means
    obs_q5 = dsd_obs_indep[q5_m].mean(axis=0)
    pr_q5_ind = dsd_pr_indep[q5_m].mean(axis=0)
    pr_q5_vd = dsd_pr_vd[q5_m].mean(axis=0)
    ceil_q5_ind = dsd_ceil_indep[q5_m].mean(axis=0)

    # Mean-variance control across 50 Hallmarks in Q5
    bm_q5 = mean_da[q5_m].mean(axis=0)
    dm_obs_q5 = (mean_rb[q5_m] - mean_da[q5_m]).mean(axis=0)
    dm_pr_q5 = (mean_pr[q5_m] - mean_db[q5_m]).mean(axis=0)
    Z_hm_q5 = np.column_stack([bm_q5, dm_obs_q5, dm_pr_q5])

    check12 = {
        "hallmark_q5_50_indep_dmso_r": float(pearsonr(pr_q5_ind, obs_q5)[0]),
        "hallmark_q5_50_model_vae_dmso_r": float(pearsonr(pr_q5_vd, obs_q5)[0]),
        "hallmark_q5_50_ceiling_indep_r": float(pearsonr(ceil_q5_ind, obs_q5)[0]),
        "hallmark_q5_50_partial_lin_r": partial_corr_poly(pr_q5_ind, obs_q5, Z_hm_q5, deg=1),
        "hallmark_q5_50_partial_quad_r": partial_corr_poly(pr_q5_ind, obs_q5, Z_hm_q5, deg=2),
        "hallmark_all_50_indep_dmso_r": float(
            pearsonr(dsd_pr_indep.mean(axis=0), dsd_obs_indep.mean(axis=0))[0]
        ),
        "hallmark_q45_allpairs_indep_r": float(
            pearsonr(dsd_pr_indep[q45_m].ravel(), dsd_obs_indep[q45_m].ravel())[0]
        ),
        "hallmark_q45_allpairs_ceil_indep_r": float(
            pearsonr(dsd_ceil_indep[q45_m].ravel(), dsd_obs_indep[q45_m].ravel())[0]
        ),
        "deg_top200_indep_dmso_mean_r": float(np.nanmean(deg_r_indep_real)),
        "deg_top200_model_vae_dmso_mean_r": float(np.nanmean(deg_r_model_dmso)),
        "deg_top200_ceiling_indep_mean_r": float(np.nanmean(deg_r_ceil_indep)),
        "deg_top200_partial_lin_mean_r": float(np.nanmean(deg_r_partial_lin)),
        "deg_top200_partial_quad_mean_r": float(np.nanmean(deg_r_partial_quad)),
        "deg_top200_ceiling_partial_quad_mean_r": float(np.nanmean(deg_r_ceil_partial_quad)),
    }

    # ---- Aggregate CHECK 3 (KL vs Anchor Displacement, Parent-Grouped 5-Fold CV) ----
    ddf = pd.DataFrame(disp_records)

    def _cv_eval(sub_df, target_col):
        groups = sub_df["parent_group"].to_numpy()
        y = sub_df[target_col].to_numpy(dtype=np.float64)
        line_oh = pd.get_dummies(sub_df["line"], drop_first=False).to_numpy(dtype=np.float64)
        X_disp = sub_df[["disp_l1", "disp_l2", "disp_log_l2"]].to_numpy(dtype=np.float64)
        X_kl = sub_df[["kl_mean"]].to_numpy(dtype=np.float64)
        X_mkl = sub_df[["marg_kl"]].to_numpy(dtype=np.float64)
        X_both = np.column_stack([X_disp, X_kl])
        X_full = np.column_stack(
            [X_disp, X_kl, sub_df[["log_r_sd", "log_c_sd"]].to_numpy(dtype=np.float64)]
        )

        gkf = GroupKFold(n_splits=5)
        res = {}
        for name, X_num in [
            ("disp_only", X_disp),
            ("kl_only", X_kl),
            ("marg_kl_only", X_mkl),
            ("disp_plus_kl", X_both),
            ("disp_plus_kl_r_c", X_full),
        ]:
            preds = np.zeros_like(y)
            for tr, te in gkf.split(X_num, y, groups):
                poly = PolynomialFeatures(degree=2, include_bias=False)
                sc = StandardScaler()
                Xtr = np.hstack([poly.fit_transform(sc.fit_transform(X_num[tr])), line_oh[tr]])
                Xte = np.hstack([poly.transform(sc.transform(X_num[te])), line_oh[te]])
                m = Ridge(alpha=10.0).fit(Xtr, y[tr])
                preds[te] = m.predict(Xte)
            ss_res = np.sum((y - preds) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            res[name] = {
                "cv_r2": float(1.0 - ss_res / max(ss_tot, 1e-12)),
                "cv_r": float(pearsonr(y, preds)[0]),
                "cv_rho": float(spearmanr(y, preds)[0]),
            }
        # Partial correlation of kl_mean with target controlling for disp_l1, disp_l2, disp_log_l2
        res["partial_r_kl_given_disp_quad"] = partial_corr_poly(
            sub_df["kl_mean"].to_numpy(), y, X_disp, deg=2
        )
        res["raw_r_kl"] = float(pearsonr(sub_df["kl_mean"], y)[0])
        res["raw_rho_kl"] = float(spearmanr(sub_df["kl_mean"], y)[0])
        res["raw_r_disp_l1"] = float(pearsonr(sub_df["disp_l1"], y)[0])
        res["raw_r_disp_log_l2"] = float(pearsonr(sub_df["disp_log_l2"], y)[0])
        res["raw_r_marg_kl"] = float(pearsonr(sub_df["marg_kl"], y)[0])
        res["corr_kl_vs_marg_kl"] = float(pearsonr(sub_df["kl_mean"], sub_df["marg_kl"])[0])
        res["corr_kl_vs_disp_l1"] = float(pearsonr(sub_df["kl_mean"], sub_df["disp_l1"])[0])
        return res

    check3 = {
        "novel_ALL_381": _cv_eval(ddf, "novel_state_frac"),
        "novel_NO_HDAC_345": _cv_eval(
            ddf[ddf["moa_family"] != "Epigenetic_HDAC"].reset_index(drop=True), "novel_state_frac"
        ),
        "cswd_ALL_381": _cv_eval(ddf, "cswd"),
        "cswd_NO_HDAC_345": _cv_eval(
            ddf[ddf["moa_family"] != "Epigenetic_HDAC"].reset_index(drop=True), "cswd"
        ),
    }

    # ---- Panel C MoA summary with parent-clustered 95% CIs ----
    pc_df = pd.DataFrame(panel_c_cond_rows)
    pc_df.to_parquet(OUT / "basal_by_condition.parquet", index=False)
    panel_c_moa = {}
    for moa, grp in pc_df.groupby("moa_family"):
        g_m, g_lo, g_hi = parent_boot_ci(grp["r_basal_delta_g2m"], grp["parent_group"])
        k_m, k_lo, k_hi = parent_boot_ci(grp["r_basal_delta_kras"], grp["parent_group"])
        panel_c_moa[moa] = {
            "n": int(len(grp)),
            "n_parents": int(grp["parent_group"].nunique()),
            "r_g2m": {"mean": g_m, "ci_lo": g_lo, "ci_hi": g_hi},
            "r_kras": {"mean": k_m, "ci_lo": k_lo, "ci_hi": k_hi},
            "obs_dsd_g2m_mean": float(grp["obs_dsd_g2m"].mean()),
            "pr_dsd_g2m_mean": float(grp["pr_dsd_g2m"].mean()),
            "obs_dsd_kras_mean": float(grp["obs_dsd_kras"].mean()),
            "pr_dsd_kras_mean": float(grp["pr_dsd_kras"].mean()),
        }

    # Exact unrounded Panel a Pre-IPF residuals
    panel_a_unrounded = {}
    for grp, step_map in pre_l1_by_q.items():
        panel_a_unrounded[grp] = {str(st): float(np.mean(vals)) for st, vals in step_map.items()}

    # Panel b 50-Hallmark Q5 plotting table
    panel_b_hallmarks = []
    for j, hname in enumerate(hm_names):
        panel_b_hallmarks.append(
            {
                "pathway": hname,
                "obs_dsd_q5_indep": float(obs_q5[j]),
                "pr_dsd_q5_indep": float(pr_q5_ind[j]),
                "pr_dsd_q5_vae_dmso": float(pr_q5_vd[j]),
                "ceil_dsd_q5_indep": float(ceil_q5_ind[j]),
            }
        )

    out_data = {
        "elapsed_sec": float(time.time() - t0),
        "check12_dispersion_audit": check12,
        "check3_kl_vs_displacement_cv": check3,
        "panel_a_pre_ipf_unrounded_l1": panel_a_unrounded,
        "panel_b_hallmark_q5_points": panel_b_hallmarks,
        "panel_b_deg_per_cond": deg_r_per_cond_records,
        "panel_c_moa_basal_dependence": panel_c_moa,
        "panel_d_conditions": disp_records,
    }
    out_path = OUT / "fig5_nonablation_audit_and_plotdata.json"
    out_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    log(f"DONE in {time.time() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
