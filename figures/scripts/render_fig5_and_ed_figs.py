#!/usr/bin/env python3
"""Render Main Fig. 5 and Extended Data Figs. 1-8 directly from figures/source_data/.

Cross-platform pure-Matplotlib renderer (read-only on source_data, outputs to --out-dir).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, pearsonr

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.8,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#64748B",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

FIG_ROOT = Path(__file__).resolve().parents[1]
SRC_DATA = FIG_ROOT / "source_data"
OUT_DIR = FIG_ROOT / "rendered"

C_INK = "#0F172A"
C_TEXT = "#334155"
C_AXIS = "#475569"
C_GRID = "#EEF2F6"
C_TEAL = "#1D7A6B"
C_TEAL_DK = "#114B42"
C_TEAL_LT = "#A9DDD2"
C_TEAL_BG = "#EDF7F5"
C_BLUE = "#2563EB"
C_BLUE_LT = "#C6DCFB"
C_AMBER = "#D97706"
C_AMBER_DK = "#92400E"
C_AMBER_LT = "#FCE0AA"
C_BROWN = "#8C4A27"
C_BROWN_LT = "#E2C6B5"
C_PURPLE = "#7C3AED"
C_PURPLE_LT = "#E0D2FC"
C_SLATE = "#64748B"
C_SLATE_LT = "#D8DFE8"
C_STEEL = "#94A3B8"
C_STEEL_DK = "#475569"
C_STEEL_LT = "#CFD8E3"
C_CRIMSON = "#E11D48"
C_CRIMSON_LT = "#FBCAD5"
C_NAVY = "#1E3A5F"
C_GREY = "#AEBAC8"

TASKS = ("combo", "new_line", "new_drug", "double_new")
W4 = {"population_log1p_mae": 10 / 40, "swd": 15 / 40, "deg_log1p_rmse": 10 / 40, "deg_sign_acc": 5 / 40}


def load_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def panel_letter(ax, ch, x=-0.14, y=1.10):
    ax.text(x, y, ch, transform=ax.transAxes, fontsize=13, fontweight="bold",
            va="top", ha="left", color=C_INK)



def build_fig5():
    l1_grid = np.zeros((7, 7), dtype=np.float64)
    with (SRC_DATA / "pertrake_new_figs/fig5a_l1_surface.csv").open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            l1_grid[int(r["pre"]), int(r["post"])] = float(r["mean_l1"])

    swd_grid = np.zeros((7, 7), dtype=np.float64)
    with (SRC_DATA / "pertrake_new_figs/fig5a_swd_surface.csv").open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            swd_grid[int(r["pre"]), int(r["post"])] = float(r["mean_swd"])

    three_cases = load_json(SRC_DATA / "pertrake_new_figs/fig5b_ed6b_h4_umap.json")
    ix_umap = [c for c in three_cases if c["cond_id"] == 10023][0]

    q5_rows = []
    with (SRC_DATA / "pertrake_new_figs/fig5c_q5_hallmark_delta_sd.csv").open(newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            q5_rows.append(r)

    d5c = load_json(SRC_DATA / "pertrake_new_figs/fig5d_dose_gate_3seed.json")
    d5e_swap = load_json(SRC_DATA / "pertrake_new_figs/fig5e_counterfactual_anova.json")
    d5f_budget = load_json(SRC_DATA / "pertrake_new_figs/fig5f_split_half_budget.json")

    fig = plt.figure(figsize=(13.2, 11.9), facecolor="white")
    fig_let = lambda x, y, ch: fig.text(x, y, ch, fontsize=13.5, fontweight="bold", color=C_INK, va="top", ha="left")

    # Panel a: 7x7 step grid (L1 & SWD)
    fig_let(0.015, 0.985, "a")
    cmap_teal = LinearSegmentedColormap.from_list("raking2d", ["#F0FDFA", "#99D5C9", "#2E8B7D", "#124E57"])

    ax_a1 = fig.add_axes([0.068, 0.725, 0.195, 0.215])
    l1_log = np.log10(np.clip(l1_grid, 1e-9, 1.0))
    im1 = ax_a1.imshow(l1_log, origin="lower", cmap=cmap_teal, vmin=-7.5, vmax=-0.3, aspect="equal")
    for r in range(7):
        for c in range(7):
            v = l1_grid[r, c]
            if (r, c) in ((0, 0), (4, 0), (0, 4), (4, 4), (6, 6)):
                lbl = f"{v:.2f}" if v >= 0.01 else f"{v:.1e}".replace("e-0", "e-")
                tc = "white" if l1_log[r, c] > -3.8 else C_INK
                ax_a1.text(c, r, lbl, ha="center", va="center", fontsize=6.4,
                           fontweight="bold" if (r, c) in ((0, 0), (4, 4)) else "normal", color=tc)
    ax_a1.add_patch(Rectangle((3.5, 3.5), 1, 1, fill=False, edgecolor=C_AMBER, linewidth=1.8, zorder=5))
    ax_a1.set_xticks(range(7))
    ax_a1.set_yticks(range(7))
    ax_a1.set_xlabel("Post-Poisson steps", color=C_INK, labelpad=3)
    ax_a1.set_ylabel("Pre-Poisson steps", color=C_INK, labelpad=3)
    ax_a1.text(0.5, 1.05, r"Gene-marginal $L_1$ ($\log_{10}$, ↓)", transform=ax_a1.transAxes,
               ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_TEXT)
    for sp in ("top", "right"):
        ax_a1.spines[sp].set_visible(True)
        ax_a1.spines[sp].set_color("#CBD5E1")
    cb1 = fig.colorbar(im1, ax=ax_a1, fraction=0.045, pad=0.03, ticks=[-7, -5, -3, -1])
    cb1.ax.set_yticklabels([r"$10^{-7}$", r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$"], fontsize=7.0)
    cb1.outline.set_edgecolor("#CBD5E1")

    ax_a2 = fig.add_axes([0.312, 0.725, 0.195, 0.215])
    im2 = ax_a2.imshow(swd_grid, origin="lower", cmap=cmap_teal, vmin=0.116, vmax=0.218, aspect="equal")
    for r in range(7):
        for c in range(7):
            v = swd_grid[r, c]
            if (r, c) in ((0, 0), (4, 0), (0, 4), (4, 4), (6, 6), (1, 1)):
                tc = "white" if v > 0.165 else C_INK
                ax_a2.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=6.6,
                           fontweight="bold" if (r, c) in ((0, 0), (4, 4)) else "normal", color=tc)
    ax_a2.add_patch(Rectangle((3.5, 3.5), 1, 1, fill=False, edgecolor=C_AMBER, linewidth=1.8, zorder=5))
    ax_a2.set_xticks(range(7))
    ax_a2.set_yticks(range(7))
    ax_a2.set_yticklabels([])
    ax_a2.set_xlabel("Post-Poisson steps", color=C_INK, labelpad=3)
    ax_a2.text(0.5, 1.05, "Single-cell SWD (↓)", transform=ax_a2.transAxes,
               ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_TEXT)
    for sp in ("top", "right"):
        ax_a2.spines[sp].set_visible(True)
        ax_a2.spines[sp].set_color("#CBD5E1")
    cb2 = fig.colorbar(im2, ax=ax_a2, fraction=0.045, pad=0.03, ticks=[0.12, 0.15, 0.18, 0.21])
    cb2.ax.tick_params(labelsize=7.0)
    cb2.outline.set_edgecolor("#CBD5E1")
    l1_44_str = f"{l1_grid[4,4]:.2e}".replace("e-0", "e-")
    fig.text(0.285, 0.678, f"Amber frame: selected [4, 4] schedule on validation  (L1 = {l1_44_str}, SWD = {swd_grid[4,4]:.4f})",
             ha="center", va="center", fontsize=7.4, color=C_AMBER_DK)

    # Panel b: H4 Ixazomib citrate 5 uM 2x2 frozen UMAP trajectory
    fig_let(0.562, 0.985, "b")
    pts = {k: np.asarray(v, dtype=np.float32) for k, v in ix_umap["points"].items()}
    all_pts = np.vstack([pts[k] for k in ("dmso", "real", "0+0", "1+0", "4+4")])
    span = np.maximum(np.ptp(all_pts, axis=0), 1.0)
    lo, hi = all_pts.min(0) - span * 0.08, all_pts.max(0) + span * 0.08
    xx, yy = np.meshgrid(np.linspace(lo[0] - span[0] * 0.2, hi[0] + span[0] * 0.2, 160),
                         np.linspace(lo[1] - span[1] * 0.2, hi[1] + span[1] * 0.2, 140))
    kde_z = gaussian_kde(pts["real"].T)(np.stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    rk = np.sort(kde_z.ravel())[::-1]
    lvl80 = rk[np.searchsorted(np.cumsum(rk), 0.80 * rk.sum())]

    leg_b = [
        Line2D([], [], ls="", marker="o", ms=4.5, color=C_GREY, label="DMSO"),
        Line2D([], [], ls="", marker="o", ms=4.5, color=C_INK, label="Real"),
        Line2D([], [], ls="", marker="o", ms=4.5, color=C_TEAL, label="PertRake"),
        Line2D([], [], ls="--", lw=1.0, color=C_INK, label="Real 80% contour"),
    ]
    fig.legend(handles=leg_b, loc="upper left", bbox_to_anchor=(0.592, 0.988),
               ncol=4, frameon=False, fontsize=7.6, handlelength=1.1, columnspacing=0.9, handletextpad=0.3)

    umap_specs = [
        ("real", "Real", f"Anchor–real L1: {ix_umap['l1']['anchor_to_real']:.3f}", [0.600, 0.828, 0.175, 0.122]),
        ("0+0", "[0, 0]", f"Gen.–anchor L1: {ix_umap['l1']['0+0']:.3f}", [0.800, 0.828, 0.175, 0.122]),
        ("1+0", "[1, 0]", f"Gen.–anchor L1: {ix_umap['l1']['1+0']:.4f}", [0.600, 0.674, 0.175, 0.122]),
        ("4+4", "[4, 4]", f"Gen.–anchor L1: {ix_umap['l1']['4+4']:.2e}".replace("e-0", "e-"), [0.800, 0.674, 0.175, 0.122]),
    ]
    for key, tag, sublbl, rect in umap_specs:
        ax = fig.add_axes(rect)
        ax.contour(xx, yy, kde_z, levels=[lvl80], colors=[C_INK], linestyles="--", linewidths=0.85, alpha=0.65, zorder=2)
        ax.scatter(*pts["dmso"].T, s=8, c=C_GREY, alpha=0.65, linewidths=0, zorder=1)
        ax.scatter(*pts[key].T, s=9.5, c=C_INK if key == "real" else C_TEAL, alpha=0.82, linewidths=0, zorder=3)
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(C_TEAL if key == "4+4" else "#CBD5E1")
            sp.set_linewidth(1.2 if key == "4+4" else 0.75)
        ax.text(0.04, 0.94, tag, transform=ax.transAxes, ha="left", va="top",
                fontsize=8.2, fontweight="bold", color=C_TEAL if key == "4+4" else C_INK,
                bbox=dict(fc="white", ec="none", alpha=0.82, pad=1.2))
        ax.text(0.50, -0.04, sublbl, transform=ax.transAxes, ha="center", va="top",
                fontsize=7.3, color=C_TEAL_DK if key == "4+4" else C_TEXT,
                fontweight="bold" if key == "4+4" else "normal")

    # Panel c: Q5 50-Hallmark ΔSD (4+4 relative to 0+4)
    fig_let(0.015, 0.635, "c")
    focus_map = [
        ("HALLMARK_INTERFERON_ALPHA_RESPONSE", "IFN-α"),
        ("HALLMARK_NOTCH_SIGNALING", "Notch"),
        ("HALLMARK_MYC_TARGETS_V2", "MYC V2"),
        ("HALLMARK_OXIDATIVE_PHOSPHORYLATION", "OxPhos"),
    ]
    q5_by_p = {r["pathway"]: r for r in q5_rows}

    ax_c1 = fig.add_axes([0.115, 0.388, 0.165, 0.205])
    ax_c1.axvline(0.0, color=C_AXIS, linestyle="--", linewidth=0.95, zorder=1)
    y_pos = np.arange(len(focus_map))[::-1]
    ax_c1.text(-0.08, 1.03, "Obs ΔSD", transform=ax_c1.transAxes, ha="right", va="bottom",
               fontsize=7.6, fontweight="bold", color=C_AXIS)
    c1_vals = []
    for yi, (pkey, plbl) in zip(y_pos, focus_map):
        r = q5_by_p[pkey]
        obs = float(r["observed"])
        d0 = (float(r["pre0_post4"]) - obs) * 1e3
        d4 = (float(r["pre4_post4"]) - obs) * 1e3
        c1_vals.extend([d0, d4])
        clr = C_TEAL if abs(d4) < abs(d0) else C_AMBER
        ax_c1.annotate("", xy=(d4, yi), xytext=(d0, yi),
                       arrowprops=dict(arrowstyle="->", color=clr, lw=1.25, shrinkA=4, shrinkB=4), zorder=2)
        ax_c1.scatter([d0], [yi], s=32, facecolor="white", edgecolor=C_AXIS, linewidth=1.1, zorder=3,
                      label="[0, 4]" if yi == y_pos[0] else None)
        ax_c1.scatter([d4], [yi], s=34, facecolor=C_TEAL, edgecolor=C_TEAL, linewidth=0.8, zorder=4,
                      label="[4, 4]" if yi == y_pos[0] else None)
        ax_c1.text(-6.8, yi + 0.14, plbl, ha="right", va="center", fontsize=8.1, fontweight="bold", color=C_INK)
        ax_c1.text(-6.8, yi - 0.22, f"{obs:+.4f}", ha="right", va="center", fontsize=7.2, color=C_AXIS)
    ax_c1.set_xlim(min(-6.4, min(c1_vals) - 0.6), max(4.4, max(c1_vals) + 0.6))
    ax_c1.set_xticks([-6, -4, -2, 0, 2, 4])
    ax_c1.set_ylim(-0.6, len(focus_map) - 0.4)
    ax_c1.set_yticks([])
    ax_c1.spines["left"].set_visible(False)
    ax_c1.set_xlabel(r"Predicted − observed $\Delta$SD ($\times 10^{-3}$)", color=C_INK)
    ax_c1.grid(axis="x", color=C_GRID, linewidth=0.65, zorder=0)
    ax_c1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.18), ncol=2, frameon=False, fontsize=7.6, handletextpad=0.3)

    ax_c2 = fig.add_axes([0.315, 0.388, 0.195, 0.205])
    gains = np.sort(np.array([float(r["abs_error_reduction_0_to_4"]) * 1e3 for r in q5_rows]))
    n_pos = int((gains > 0).sum())
    ax_c2.axvline(0.0, color=C_AXIS, linestyle="--", linewidth=0.95, zorder=1)
    y_rk = np.arange(len(gains))
    ax_c2.scatter(gains[gains > 0], y_rk[gains > 0], s=14, color=C_TEAL, linewidths=0, zorder=3)
    ax_c2.scatter(gains[gains <= 0], y_rk[gains <= 0], s=14, color=C_AMBER, linewidths=0, zorder=3)
    ax_c2.text(0.50, 1.04, f"{n_pos}/50 closer with [4, 4]", transform=ax_c2.transAxes,
               ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_TEAL)
    ax_c2.set_yticks([])
    ax_c2.spines["left"].set_visible(False)
    ax_c2.set_xlabel(r"Abs. error reduction ($\times 10^{-3}$)", color=C_INK)
    ax_c2.set_xlim(min(-2.6, gains.min() - 0.5), max(5.4, gains.max() + 0.5))
    ax_c2.set_xticks([-2, 0, 2, 4])
    ax_c2.grid(axis="x", color=C_GRID, linewidth=0.65, zorder=0)

    # Panel d: Dose-gate clamp (3 seeds)
    fig_let(0.562, 0.635, "d")
    ix_c = d5c["cases_3seed_mean"]["ixazomib citrate|new_line"]
    doses_k = ("0.05", "0.5", "5.0")
    x_d = np.array([0, 1, 2])
    obs_y = [ix_c[k]["observed"] for k in doses_k]
    nat_y = [ix_c[k]["normal_mean"] for k in doses_k]
    nat_sd = [ix_c[k]["normal_sd"] for k in doses_k]
    fix_y = [ix_c[k]["lock_mid_mean"] for k in doses_k]
    fix_sd = [ix_c[k]["lock_mid_sd"] for k in doses_k]

    ax_d1 = fig.add_axes([0.610, 0.388, 0.165, 0.205])
    ax_d1.plot(x_d, obs_y, "-o", color=C_NAVY, lw=1.6, ms=4.8, label="Measured", zorder=3)
    ax_d1.errorbar(x_d, nat_y, yerr=nat_sd, fmt="-o", color=C_TEAL, lw=1.7, ms=4.8, capsize=2.5, label="Native gate", zorder=4)
    ax_d1.errorbar(x_d, fix_y, yerr=fix_sd, fmt="--s", color=C_AMBER, lw=1.6, ms=4.6, capsize=2.5, label="Fixed gate", zorder=4)
    ax_d1.set_xticks(x_d)
    ax_d1.set_xticklabels(["0.05", "0.5", "5.0"])
    ax_d1.set_xlabel("Ixazomib citrate (µM)", color=C_INK)
    ax_d1.set_ylabel("UPR score Δ (log1p CP10K)", color=C_INK)
    ax_d1.set_ylim(-0.005, 0.145)
    ax_d1.set_yticks([0.00, 0.04, 0.08, 0.12])
    ax_d1.grid(axis="y", color=C_GRID, linewidth=0.65, zorder=0)
    ax_d1.legend(loc="upper center", bbox_to_anchor=(0.52, 1.22), ncol=3, frameon=False,
                 fontsize=7.3, handlelength=1.2, columnspacing=0.65, handletextpad=0.3)

    ax_d2 = fig.add_axes([0.822, 0.388, 0.155, 0.205])
    p_nat = np.array([v["normal_mean"] for v in d5c["pathways_3seed_mean"].values()])
    p_fix = np.array([v["lock_mid_mean"] for v in d5c["pathways_3seed_mean"].values()])
    n_below = int((p_nat < p_fix).sum())
    lim_lo, lim_hi = 0.006, max(0.046, float(max(p_nat.max(), p_fix.max())) + 0.004)
    ax_d2.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "--", color=C_AXIS, lw=0.95, zorder=1)
    ax_d2.scatter(p_fix, p_nat, s=16, color=C_TEAL, alpha=0.85, edgecolor="white", linewidth=0.35, zorder=3)
    ax_d2.set_xlim(lim_lo, lim_hi)
    ax_d2.set_ylim(lim_lo, lim_hi)
    ax_d2.set_xticks([0.01, 0.02, 0.03, 0.04])
    ax_d2.set_yticks([0.01, 0.02, 0.03, 0.04])
    ax_d2.set_xlabel("Dose-step MAE · fixed (log1p)", color=C_INK)
    ax_d2.set_ylabel("Dose-step MAE · native", color=C_INK)
    ax_d2.grid(color=C_GRID, linewidth=0.6, zorder=0)
    ax_d2.text(0.50, 1.04, f"{n_below}/50 below equality", transform=ax_d2.transAxes,
               ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_TEAL)

    # Panel e: 1,080 cross-line counterfactual swap ANOVA
    fig_let(0.015, 0.312, "e")
    ax_e = fig.add_axes([0.168, 0.068, 0.340, 0.205])
    order_e = [
        ("Hallmark mean", "Hallmark mean"),
        ("Cell Shannon entropy", "Cell Shannon entropy"),
        ("Hallmark dispersion (SD)", "Hallmark dispersion (SD)"),
        ("Cell-cycle S & G2/M", "Cell-cycle S & G2/M"),
        ("Centered PCA dispersion", "Centered PCA dispersion"),
        ("Poisson count sparsity", "Poisson count sparsity"),
    ]
    keys_e = [k for k, _ in order_e][::-1]
    lbls_e = [l for _, l in order_e][::-1]
    sub_e = d5e_swap["drug_anchor_x_line_context"]
    ye = np.arange(len(keys_e))
    anc = np.array([sub_e[k]["anchor_mean"] * 100.0 for k in keys_e])
    anc_sd = np.array([sub_e[k]["anchor_sd"] * 100.0 for k in keys_e])
    ctx = np.array([sub_e[k]["context_mean"] * 100.0 for k in keys_e])
    itr = np.array([sub_e[k]["interaction_mean"] * 100.0 for k in keys_e])

    ax_e.barh(ye, anc, height=0.58, color="#F3C677", edgecolor=C_AMBER, linewidth=0.85, label="Population anchor")
    ax_e.barh(ye, ctx, left=anc, height=0.58, color=C_TEAL_LT, edgecolor=C_TEAL, linewidth=0.85, label="Readout context")
    ax_e.barh(ye, itr, left=anc + ctx, height=0.58, color="#E2E8F0", edgecolor="#94A3B8", linewidth=0.85, label="Interaction")
    ax_e.errorbar(anc, ye, xerr=anc_sd, fmt="none", ecolor=C_AMBER_DK, elinewidth=0.9, capsize=2.0, zorder=5)
    for i in range(len(keys_e)):
        if anc[i] >= 15:
            ax_e.text(anc[i] / 2, ye[i], f"{anc[i]:.0f}%", ha="center", va="center", color="#78350F", fontsize=7.6, fontweight="bold")
        if ctx[i] >= 15:
            ax_e.text(anc[i] + ctx[i] / 2, ye[i], f"{ctx[i]:.0f}%", ha="center", va="center", color=C_TEAL_DK, fontsize=7.6, fontweight="bold")
        if itr[i] >= 15:
            ax_e.text(anc[i] + ctx[i] + itr[i] / 2, ye[i], f"{itr[i]:.0f}%", ha="center", va="center", color=C_TEXT, fontsize=7.3, fontweight="bold")
    ax_e.axvline(50, color=C_AXIS, linestyle=":", linewidth=0.85, zorder=1)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels(lbls_e, color=C_INK, fontsize=8.2)
    ax_e.set_xlim(0, 100)
    ax_e.set_xticks([0, 25, 50, 75, 100])
    ax_e.set_xlabel("Model-internal variance share (%, 30 drugs × 6 × 6)", color=C_INK)
    ax_e.legend(loc="upper center", bbox_to_anchor=(0.48, 1.20), ncol=3, frameon=False,
                fontsize=7.6, handlelength=1.1, columnspacing=0.85)

    # Panel f: 4,238 split-half error budget & Drug PDS recovery (3x3)
    fig_let(0.562, 0.312, "f")
    tasks = ("combo", "new_line", "new_drug", "double_new")
    tlbls = ("Combo", "New\nline", "New\ndrug", "Double\nnew")
    xf = np.arange(len(tasks))

    ax_f1 = fig.add_axes([0.610, 0.068, 0.168, 0.205])
    floors = [d5f_budget["tasks"][t]["summary_3seed"]["split_half_real"]["swd"] for t in tasks]
    oracles = [d5f_budget["tasks"][t]["summary_3seed"]["oracle_anchor_ipf"]["swd"] for t in tasks]
    prs = [d5f_budget["tasks"][t]["summary_3seed"]["pertrake_mean"]["swd"] for t in tasks]
    pr_sds = [d5f_budget["tasks"][t]["summary_3seed"]["pertrake_train_seed_sd"]["swd"] for t in tasks]
    dmsos = [d5f_budget["tasks"][t]["summary_3seed"]["dmso_anchor_ipf"]["swd"] for t in tasks]
    shares = [d5f_budget["tasks"][t]["summary_3seed"]["pertrake_mean"]["anchor_share_swd"] * 100.0 for t in tasks]

    raking_gaps = [o - f for o, f in zip(oracles, floors)]
    anchor_gaps = [p - o for p, o in zip(prs, oracles)]

    ax_f1.bar(xf, floors, width=0.56, color="#CBD5E1", edgecolor="white", linewidth=0.5, label="Split-half floor", zorder=2)
    ax_f1.bar(xf, raking_gaps, bottom=floors, width=0.56, color=C_TEAL, edgecolor="white", linewidth=0.5, label="Raking gap", zorder=2)
    ax_f1.bar(xf, anchor_gaps, bottom=oracles, width=0.56, color=C_AMBER, edgecolor="white", linewidth=0.5, label="Anchor gap", zorder=2)
    ax_f1.errorbar(xf, prs, yerr=pr_sds, fmt="none", ecolor=C_INK, elinewidth=0.9, capsize=2.2, zorder=4)
    ax_f1.plot(xf, dmsos, "--D", color=C_AXIS, mfc="white", mec=C_AXIS, ms=4.5, lw=1.0, label="DMSO + IPF", zorder=5)
    for i, (top_y, bot_y, gap_h, sh) in enumerate(zip(prs, oracles, anchor_gaps, shares)):
        if gap_h >= 0.028:
            ax_f1.text(i, bot_y + gap_h * 0.5, f"{sh:.0f}%", ha="center", va="center",
                       fontsize=7.6, fontweight="bold", color="white", zorder=6)
        else:
            ax_f1.text(i, top_y + 0.006, f"{sh:.0f}%", ha="center", va="bottom",
                       fontsize=7.6, fontweight="bold", color=C_AMBER_DK, zorder=6)
    ax_f1.set_xticks(xf)
    ax_f1.set_xticklabels(tlbls, color=C_INK, fontsize=7.8)
    ax_f1.set_ylabel("Single-cell SWD (↓)", color=C_INK)
    ax_f1.set_ylim(0, 0.222)
    ax_f1.set_yticks([0.00, 0.05, 0.10, 0.15, 0.20])
    ax_f1.grid(axis="y", color=C_GRID, linewidth=0.65, zorder=0)
    ax_f1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.27), ncol=2, frameon=False,
                 fontsize=7.1, handlelength=1.1, columnspacing=0.65, handletextpad=0.3)

    ax_f2 = fig.add_axes([0.822, 0.068, 0.162, 0.205])
    pds_d = [d5f_budget["tasks"][t]["summary_3seed"]["dmso_anchor_ipf"]["drug_pds"] for t in tasks]
    pds_p = [d5f_budget["tasks"][t]["summary_3seed"]["pertrake_mean"]["drug_pds"] for t in tasks]
    pds_o = [d5f_budget["tasks"][t]["summary_3seed"]["oracle_anchor_ipf"]["drug_pds"] for t in tasks]
    bw = 0.27
    ax_f2.axhline(0.50, color=C_AXIS, linestyle="--", linewidth=0.8, zorder=1)
    ax_f2.bar(xf - bw, pds_d, width=bw * 0.88, color="#CBD5E1", edgecolor="white", linewidth=0.4, label="DMSO + IPF", zorder=2)
    ax_f2.bar(xf, pds_p, width=bw * 0.88, color=C_TEAL, edgecolor="white", linewidth=0.4, label="PertRake", zorder=2)
    ax_f2.bar(xf + bw, pds_o, width=bw * 0.88, color=C_AMBER, edgecolor="white", linewidth=0.4, label="Oracle + IPF", zorder=2)
    for i in range(len(tasks)):
        if pds_p[i] > 0.85:
            ax_f2.text(xf[i] - 0.04, pds_p[i] + 0.012, f"{pds_p[i]:.2f}", ha="center", va="bottom",
                       fontsize=6.5, fontweight="bold", color=C_TEAL_DK)
            ax_f2.text(xf[i] + bw + 0.05, pds_o[i] + 0.012, f"{pds_o[i]:.2f}", ha="center", va="bottom",
                       fontsize=6.5, fontweight="bold", color=C_AMBER_DK)
        else:
            ax_f2.text(xf[i], pds_p[i] + 0.014, f"{pds_p[i]:.2f}", ha="center", va="bottom",
                       fontsize=6.6, fontweight="bold", color=C_TEAL_DK)
            ax_f2.text(xf[i] + bw, pds_o[i] + 0.014, f"{pds_o[i]:.2f}", ha="center", va="bottom",
                       fontsize=6.6, fontweight="bold", color=C_AMBER_DK)
    ax_f2.set_xticks(xf)
    ax_f2.set_xticklabels(tlbls, color=C_INK, fontsize=7.8)
    ax_f2.set_ylabel("Drug PDS (↑)", color=C_INK)
    ax_f2.set_ylim(0.42, 1.09)
    ax_f2.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax_f2.grid(axis="y", color=C_GRID, linewidth=0.65, zorder=0)
    ax_f2.legend(loc="upper center", bbox_to_anchor=(0.48, 1.27), ncol=2, frameon=False,
                 fontsize=7.1, handlelength=1.0, columnspacing=0.65, handletextpad=0.3)

    out_p = OUT_DIR / "fig5_pertrake_raking.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[OK] Main Fig. 5 -> {out_p} (4+4 L1={l1_44_str}, SWD={swd_grid[4,4]:.4f}, Q5={n_pos}/50, clamp={n_below}/50)")


def build_ed_fig1():
    clean = load_json(SRC_DATA / "extended_data/ed1_latency_and_params_a800.json")
    bp = clean["comparators"]["pytorch_baselines"]
    bc = clean["comparators"]["cellflow"]
    lt_inv = load_json(SRC_DATA / "locked_test_summary_pertrake.json")
    pr_tasks = {t: float(lt_inv["pertrake"]["tasks"][t]["score"]) for t in ("combo", "new_line", "new_drug", "double_new")}

    p_anc = clean["params"]["anchor_stored"] / 1e6     # 14.958M
    p_vae = clean["params"]["vae_total"] / 1e6         # 7.401M
    pr_cached = clean["cached_q0"]["median_ms"]        # 2.562 ms
    pr_cold256 = clean["cold_256_e2e"]["median_ms"]    # 3.463 ms
    pr_cold1k = clean["cold_1000_e2e"]["median_ms"]    # 4.183 ms

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.05), gridspec_kw={"width_ratios": [1.14, 1.18, 1.12]}, facecolor="white")
    plt.subplots_adjust(left=0.135, right=0.985, top=0.79, bottom=0.17, wspace=0.35)

    canon_models = [
        ("PertRake", p_anc, p_vae, pr_cached, C_TEAL, C_TEAL_LT),
        ("CellFlow", bc["total_inference_params"] / 1e6, 0.0, bc["bs1"]["ms_per_cond_median"], C_BROWN, C_BROWN_LT),
        ("PRnet", bp["models"]["PRnet"]["total_inference_params"] / 1e6, 0.0, bp["models"]["PRnet"]["bs1"]["ms_per_cond_median"], C_AMBER, C_AMBER_LT),
        ("STATE-ST (6k)", bp["models"]["STATE-ST (6k)"]["total_inference_params"] / 1e6, 0.0, bp["models"]["STATE-ST (6k)"]["bs1"]["ms_per_cond_median"], C_STEEL_DK, C_STEEL_LT),
        ("PerturbNet–Morgan", bp["models"]["PerturbNet-Morgan"]["total_inference_params"] / 1e6, 0.0, bp["models"]["PerturbNet-Morgan"]["bs1"]["ms_per_cond_median"], C_PURPLE, C_PURPLE_LT),
        ("chemCPA", bp["models"]["chemCPA"]["total_inference_params"] / 1e6, 0.0, bp["models"]["chemCPA"]["bs1"]["ms_per_cond_median"], C_CRIMSON, C_CRIMSON_LT),
    ]
    y = np.arange(len(canon_models))[::-1]

    # Panel a: Parameters
    ax_a = axes[0]
    ax_a.axhspan(y[0] - 0.42, y[0] + 0.42, color=C_TEAL_BG, zorder=0)
    for yi, (name, p_train, p_frozen, _, edge, fill) in zip(y, canon_models):
        ax_a.barh(yi, p_train, height=0.50, color=fill, edgecolor=edge, linewidth=1.05, zorder=2,
                  label="Perturbation-trained" if name == "PertRake" else None)
        if p_frozen > 0:
            ax_a.barh(yi, p_frozen, left=p_train, height=0.50, color="#F2FAF8", edgecolor=edge,
                      linewidth=1.0, linestyle=(0, (3, 2)), zorder=2,
                      label="Frozen control VAE (0 IPF)")
        tot = p_train + p_frozen
        lbl = f"{p_train:.1f} + {p_frozen:.1f}M" if p_frozen > 0 else f"{tot:.1f}M"
        ax_a.text(tot + 1.1, yi, lbl, va="center", ha="left", fontsize=7.8,
                  fontweight="bold" if name == "PertRake" else "normal",
                  color=C_TEAL if name == "PertRake" else C_TEXT)
    ax_a.set_yticks(y)
    yt_a = ax_a.set_yticklabels([r[0] for r in canon_models], color=C_INK, fontsize=8.4)
    yt_a[0].set_fontweight("bold")
    yt_a[0].set_color(C_TEAL)
    ax_a.set_ylim(-0.6, len(canon_models) - 0.4)
    ax_a.set_xlim(0, 62)
    ax_a.set_xlabel("Parameters (millions)", color=C_INK)
    ax_a.grid(axis="x", color=C_GRID, linewidth=0.65, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, 1.25), ncol=1, frameon=False, fontsize=7.6, handlelength=1.4)
    panel_letter(ax_a, "a", x=-0.46, y=1.18)

    # Panel b: Synchronous Single-Call Latency (bs = 1)
    ax_b = axes[1]
    ax_b.axhspan(y[0] - 0.42, y[0] + 0.42, color=C_TEAL_BG, zorder=0)
    for yi, (name, _, _, ms, edge, fill) in zip(y, canon_models):
        if name == "PertRake":
            ax_b.barh(yi, ms, height=0.50, color=fill, edgecolor=edge, linewidth=1.05, zorder=2,
                      label=r"Cached $Q_0$ (bs = 1)")
            ax_b.barh(yi, pr_cold1k - ms, left=ms, height=0.50, color="#F0FDFA", edgecolor=edge,
                      linewidth=0.95, linestyle=(0, (3, 2)), zorder=2,
                      label="Cold raw 1,000 cells (bs = 1)")
            ax_b.plot([pr_cold256], [yi], marker="|", ms=8, mew=1.5, color=C_TEAL_DK, zorder=4)
            ax_b.text(pr_cold1k + 1.4, yi, f"{ms:.2f} / {pr_cold1k:.2f} ms",
                      va="center", ha="left", fontsize=7.8, fontweight="bold", color=C_TEAL)
        else:
            ax_b.barh(yi, ms, height=0.50, color=fill, edgecolor=edge, linewidth=1.05, zorder=2)
            ax_b.text(ms + 1.4, yi, f"{ms:.1f} ms", va="center", ha="left", fontsize=7.8, color=C_TEXT)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([])
    ax_b.tick_params(axis="y", length=0)
    ax_b.set_ylim(-0.6, len(canon_models) - 0.4)
    ax_b.set_xlim(0, 81)
    ax_b.set_xlabel("Single-call latency (ms / cond, bs = 1, ↓)", color=C_INK)
    ax_b.grid(axis="x", color=C_GRID, linewidth=0.65, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, 1.25), ncol=1, frameon=False, fontsize=7.5, handlelength=1.4)
    panel_letter(ax_b, "b", x=-0.12, y=1.18)

    # Panel c: STATE-ST 6k/96k sensitivity compared with Tiny_7M_BioC3 PertRake
    ax_c = axes[2]
    tasks = [("combo", "Combo"), ("new_line", "New\nline"), ("new_drug", "New\ndrug"), ("double_new", "Double\nnew")]
    xc = np.arange(len(tasks))
    st_models = [
        ("pertrake", "PertRake", C_TEAL, C_TEAL_LT),
        ("protocol_baseline", "Protocol Baseline", C_SLATE, "#E2E8F0"),
        ("state_st_6k", "STATE-ST (6k)", C_STEEL_DK, "#CBD5E1"),
        ("state_st_96k", "STATE-ST (96k)", C_INK, "#94A3B8"),
    ]
    bw = 0.175
    for mi, (mkey, mlbl, edge, fill) in enumerate(st_models):
        vals = [pr_tasks[tk] if mkey == "pertrake" else lt_inv[mkey]["tasks"][tk]["score"] for tk, _ in tasks]
        off = (mi - 1.5) * bw
        ax_c.bar(xc + off, vals, width=bw * 0.84, color=fill, edgecolor=edge, linewidth=0.95, label=mlbl, zorder=2)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([l for _, l in tasks], color=C_INK, fontsize=8.3)
    ax_c.set_ylabel("Composite score (0–100 ↑)", color=C_INK)
    ax_c.set_ylim(30, 80)
    ax_c.grid(axis="y", color=C_GRID, linewidth=0.65, zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, 1.25), ncol=2, frameon=False, fontsize=7.4, handlelength=1.1)
    panel_letter(ax_c, "c", x=-0.18, y=1.18)

    out_p = OUT_DIR / "Extended_Data_Fig1.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[OK] Extended Data Fig. 1 -> {out_p} (params={p_anc:.2f}+{p_vae:.2f}M, lat={pr_cached:.2f}/{pr_cold256:.2f}/{pr_cold1k:.2f}ms)")


def build_ed_fig2():
    lt_inv = load_json(SRC_DATA / "locked_test_summary_pertrake.json")
    ab = load_json(SRC_DATA / "extended_data/ed2ab_controlled_ablations.json")

    def _ab(key):
        d = ab[key]
        return float(d["overall_8metric"]), float(d["heldout_4metric"]), {t: float(d["tasks"][t]) for t in TASKS}

    pr_off, pr_h4, pr_t = _ab("PertRake_Full")
    b2_off, b2_h4, b2_t = _ab("Binary_1024_FCFP4")
    b1_off, b1_h4, b1_t = _ab("Binary_2048_ECFP4")
    re_off, re_h4, re_t = _ab("Raw_plus_eps_IPF")
    pd_off, pd_h4, pd_t = _ab("No_VAE_PCA_Anchor")
    pa_off, pa_h4, pa_t = _ab("Base_Loss_Only")
    rc_off, rc_h4, rc_t = _ab("Linear_Ridge_Q0_IPF")

    tz = ab["True_Zero_VAE"]["aggregate"]
    tz_off, tz_h4 = float(tz["overall_mean"]), float(tz["heldout4_mean"])

    p1c = load_json(SRC_DATA / "extended_data/ed2_linear_ridge_test_locked.json")
    r1m2 = load_json(SRC_DATA / "extended_data/ed2_n2048_variance_reduction.json")["r1m2_subset_scores"]

    B_map = {t: {mk: md.get("baseline_value") for mk, md in p1c["tasks"][t]["metrics"].items()} for t in TASKS}

    def lt_stats(mkey):
        off = float(np.mean([lt_inv[mkey]["tasks"][t]["score"] for t in TASKS]))
        h4_list = []
        for t in TASKS:
            ms = lt_inv[mkey]["tasks"][t]["metrics"]
            sc = {k: 100.0 * B_map[t][k] / (B_map[t][k] + ms[k]["model_value"]) for k in ("population_log1p_mae", "swd", "deg_log1p_rmse")}
            sc["deg_sign_acc"] = 100.0 * ms["deg_sign_acc"]["model_value"]
            h4_list.append(sum(sc[k] * w for k, w in W4.items()))
        return off, float(np.mean(h4_list))

    fn_off, fn_h4 = lt_stats("fingerprint_nn")
    cf_off, cf_h4 = lt_stats("cellflow")
    pb_off, pb_h4 = lt_stats("protocol_baseline")

    rows_a = [
        ("PertRake (Full)", pr_off, pr_h4, C_TEAL, C_TEAL_LT),
        (r"PertRake (Raw + $\varepsilon$ + IPF)", re_off, re_h4, C_TEAL, "#CBECE6"),
        ("PertRake (1,024-bit FCFP4)", b2_off, b2_h4, C_TEAL, "#CBECE6"),
        ("PertRake (2,048-bit ECFP4)", b1_off, b1_h4, C_TEAL, "#CBECE6"),
        ("PertRake (No-VAE PCA anchor)", pd_off, pd_h4, "#0F766E", "#D6F2EC"),
        ("PertRake (True Zero-VAE)", tz_off, tz_h4, "#0F766E", "#D6F2EC"),
        ("PertRake (Base loss only)", pa_off, pa_h4, "#0F766E", "#D6F2EC"),
        (r"Linear Ridge + $Q_0$ + IPF", rc_off, rc_h4, C_AMBER, C_AMBER_LT),
        ("Fingerprint-NN", fn_off, fn_h4, C_BLUE, C_BLUE_LT),
        ("CellFlow", cf_off, cf_h4, C_BROWN, C_BROWN_LT),
        ("Protocol Baseline", pb_off, pb_h4, C_SLATE, C_SLATE_LT),
    ]

    fig = plt.figure(figsize=(13.5, 9.35), facecolor="white")

    # Panel a: Official 8-metric & Held-out 4-metric Composite
    ax_a = fig.add_axes([0.205, 0.540, 0.345, 0.385])
    ya = np.arange(len(rows_a))[::-1]
    ax_a.axhspan(ya[0] - 0.42, ya[0] + 0.42, color=C_TEAL_BG, zorder=0)
    ax_a.axvline(cf_off, color=C_BROWN, linestyle=":", linewidth=0.9, alpha=0.65, zorder=1)
    for yi, (lbl, off, h4, edge, fill) in zip(ya, rows_a):
        ax_a.barh(yi, off, height=0.56, color=fill, edgecolor=edge, linewidth=0.95, zorder=2)
        ax_a.scatter([h4], [yi], s=30, marker="D", facecolor="white", edgecolor=C_INK, linewidth=1.1, zorder=4)
        ax_a.text(max(off, h4) + 0.65, yi, f"{off:.2f}  ({h4:.2f})", va="center", ha="left",
                  fontsize=7.2, fontweight="bold" if lbl in ("PertRake (Full)", r"Linear Ridge + $Q_0$ + IPF") else "normal",
                  color=C_TEAL_DK if "PertRake" in lbl else (C_AMBER if "Ridge" in lbl else C_TEXT))
    ax_a.set_yticks(ya)
    yta = ax_a.set_yticklabels([r[0] for r in rows_a], fontsize=7.9, color=C_INK)
    yta[0].set_fontweight("bold")
    yta[0].set_color(C_TEAL)
    yta[7].set_fontweight("bold")
    ax_a.set_xlim(45, 71.0)
    ax_a.set_xticks([45, 50, 55, 60, 65])
    ax_a.set_ylim(-0.6, len(rows_a) - 0.4)
    ax_a.set_xlabel("Overall score (0–100, ↑): bar = 8-metric, diamond = held-out 4-metric", color=C_INK, fontsize=8.1)
    ax_a.grid(axis="x", color=C_GRID, linewidth=0.65, zorder=0)
    ax_a.set_axisbelow(True)
    fig.text(0.014, 0.965, "a", fontsize=13.5, fontweight="bold", color=C_INK, va="top", ha="left")

    # Panel b: Per-task breakdown
    ax_b = fig.add_axes([0.625, 0.540, 0.355, 0.385])
    xb = np.arange(4)
    tlbls = ["Combo", "New\nline", "New\ndrug", "Double\nnew"]
    b_arms = [
        ("PertRake (Full)", [pr_t[t] for t in TASKS], C_TEAL, C_TEAL_LT),
        ("Base loss only", [pa_t[t] for t in TASKS], "#0F766E", "#CBECE6"),
        ("No-VAE PCA anchor", [pd_t[t] for t in TASKS], C_BLUE, C_BLUE_LT),
        (r"Linear Ridge + $Q_0$", [rc_t[t] for t in TASKS], C_AMBER, C_AMBER_LT),
        ("CellFlow", [lt_inv["cellflow"]["tasks"][t]["score"] for t in TASKS], C_BROWN, C_BROWN_LT),
    ]
    bw = 0.162
    for mi, (mlbl, vals, edge, fill) in enumerate(b_arms):
        off = (mi - 2.0) * bw
        ax_b.bar(xb + off, vals, width=bw * 0.86, color=fill, edgecolor=edge, linewidth=0.95, label=mlbl, zorder=3)
        if mi in (0, 2, 3):
            for xi, v in zip(xb + off, vals):
                ax_b.text(xi, v + 0.55, f"{v:.1f}", ha="center", va="bottom",
                          fontsize=6.4, fontweight="bold" if mi == 0 else "normal", color=edge, rotation=90)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(tlbls, color=C_INK, fontsize=8.2)
    ax_b.set_ylabel("Composite score (0–100, ↑)", color=C_INK, fontsize=8.3)
    ax_b.set_ylim(44, 79.5)
    ax_b.set_yticks([45, 50, 55, 60, 65, 70, 75])
    ax_b.grid(axis="y", color=C_GRID, linewidth=0.65, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=3, frameon=False,
                fontsize=7.5, handlelength=1.1, columnspacing=0.9)
    fig.text(0.578, 0.965, "b", fontsize=13.5, fontweight="bold", color=C_INK, va="top", ha="left")

    # Row 2 (Panels c-f): Large-sample N = 2,048 & Post-IPF fairness control
    fair_arms = [
        ("PertRake_N256_PostIPF", "PertRake (N = 256, Post-IPF)", C_TEAL, C_TEAL, "o", 5.6),
        ("PertRake_N2048_NoPostIPF", "PertRake (N = 2,048, No Post-IPF)", C_TEAL, "white", "^", 5.8),
        ("CellFlow_N256_native", "CellFlow (N = 256, native)", C_BROWN, "white", "s", 5.2),
        ("CellFlow_N2048_large", "CellFlow (N = 2,048 / Post-IPF)", C_BROWN, C_BROWN, "s", 5.4),
        ("PerturbNet_N2048_large", "PerturbNet–Morgan (N = 2,048)", C_PURPLE, C_PURPLE, "D", 5.0),
    ]
    leg_r2 = [
        Line2D([], [], ls="", marker=mk, ms=ms, mfc=mfc, mec=ec, mew=1.25, label=lbl)
        for _, lbl, ec, mfc, mk, ms in fair_arms
    ]
    fig.legend(handles=leg_r2, loc="upper center", bbox_to_anchor=(0.51, 0.452),
               ncol=3, frameon=False, fontsize=7.9, handletextpad=0.4, columnspacing=1.3)

    fair_specs = [
        ("c", "deg_rmse", "DEG RMSE (↓)", (0.12, 0.44), [0.15, 0.25, 0.35, 0.45], None),
        ("d", "dose_delta_rmse", "Dose Δ RMSE (↓)", (0.04, 0.125), [0.04, 0.06, 0.08, 0.10, 0.12], None),
        ("e", "drug_spec_r", "Drug Spec r (↑)", (-0.12, 0.72), [0.0, 0.2, 0.4, 0.6], 0.0),
        ("f", "line_spec_r", "Line Spec r (↑)", (-0.05, 0.68), [0.0, 0.2, 0.4, 0.6], 0.0),
    ]
    x_t = np.arange(4)
    offsets = [-0.24, -0.12, 0.0, 0.12, 0.24]
    lefts = [0.060, 0.298, 0.536, 0.774]
    w_sub = 0.200
    for idx, (let, mkey, hdr, ylim, yticks, refline) in enumerate(fair_specs):
        ax = fig.add_axes([lefts[idx], 0.075, w_sub, 0.290])
        for ti in (1, 3):
            ax.axvspan(ti - 0.45, ti + 0.45, color="#F6F8FB", zorder=0)
        ax.axvline(1.5, color="#94A3B8", linestyle="--", linewidth=0.85, zorder=1)
        if refline is not None:
            ax.axhline(refline, color=C_SLATE, linestyle="--", linewidth=0.8, zorder=1)
        for ti, tk in enumerate(TASKS):
            pr_p = r1m2["PertRake_N256_PostIPF"][tk][mkey]
            pr_np = r1m2["PertRake_N2048_NoPostIPF"][tk][mkey]
            ax.plot([ti + offsets[0], ti + offsets[1]], [pr_p, pr_np], color=C_TEAL, lw=0.95, alpha=0.55, zorder=2)
            v256 = r1m2["CellFlow_N256_native"][tk][mkey]
            v2048 = r1m2["CellFlow_N2048_large"][tk][mkey]
            ax.plot([ti + offsets[2], ti + offsets[3]], [v256, v2048], color=C_BROWN, lw=0.95, alpha=0.55, zorder=2)
            for ai, (akey, _, ec, mfc, mk, ms) in enumerate(fair_arms):
                if tk not in r1m2[akey]:
                    continue
                v = r1m2[akey][tk][mkey]
                ax.scatter([ti + offsets[ai]], [v], s=ms ** 2 * 1.15, marker=mk,
                           facecolor=mfc, edgecolor=ec, linewidth=1.25, zorder=4)
        ax.set_xticks(x_t)
        ax.set_xticklabels(tlbls, color=C_INK, fontsize=8.0)
        ax.set_xlim(-0.52, 3.52)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.grid(axis="y", color=C_GRID, linewidth=0.65, zorder=0)
        ax.set_axisbelow(True)
        ax.text(0.50, 1.04, hdr, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=8.8, fontweight="bold", color=C_INK)
        fig.text(lefts[idx] - 0.042, 0.412, let, fontsize=13.5, fontweight="bold", color=C_INK, va="top", ha="left")

    out_p = OUT_DIR / "Extended_Data_Fig2.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[OK] Extended Data Fig. 2 -> {out_p}")
    for r in rows_a:
        print(f"  {r[0]:34s}: overall={r[1]:.2f}, h4={r[2]:.2f}")


def build_ed_fig3():
    d = load_json(SRC_DATA / "extended_data/ed3_cellgemma_comparison.json")
    tasks = [("combo", "Combo"), ("new_line", "New\nline"), ("new_drug", "New\ndrug"), ("double_new", "Double\nnew")]
    models = [
        ("pertrake_tiny7m_3seed", "PertRake", C_TEAL, C_TEAL_LT, "-"),
        ("cellgemma_cached", "CellGemma* (8B/4.5B, Tahoe-tuned, pseudobulk)", C_PURPLE, "#E9DDFD", "--"),
        ("protocol_baseline_check", "Protocol Baseline", C_SLATE, C_SLATE_LT, "-"),
    ]
    metrics = [
        ("pop_mae", r"Population MAE ($\times 10^{-3}$, ↓)", 1e3, (0.0, 18.5), (0.0, 84.0), ".1f", ".1f"),
        ("deg_rmse", "DEG RMSE (↓)", 1.0, (0.0, 0.240), (0.0, 0.520), ".3f", ".3f"),
        ("deg_sign_acc", "DEG Sign Acc (% ↑)", 100.0, (66, 108), (66, 108), ".1f", ".1f"),
        ("pearson_delta_median", r"Median Pearson $r_\Delta$ (↑)", 1.0, (0.20, 0.98), (0.10, 0.94), ".2f", ".2f"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(13.8, 6.75), facecolor="white")
    plt.subplots_adjust(left=0.050, right=0.988, top=0.815, bottom=0.085, wspace=0.25, hspace=0.52)

    x = np.arange(len(tasks))
    bw = 0.250
    letters = [["a", "b", "c", "d"], ["e", "f", "g", "h"]]
    scales = [
        ("shared_8161_1543_native", "CellGemma native scale (target sum = 1,543; 8,161 shared genes)", 0.896),
        ("shared_8161_cp10k", "Matched CP10K scale (target sum = 10,000; 8,161 shared genes)", 0.448),
    ]

    handles = []
    for r_idx, (skey, row_tag, row_y) in enumerate(scales):
        fig.text(0.022, row_y, row_tag, va="center", ha="left", fontsize=8.6, fontweight="bold", color=C_TEXT)
        for c_idx, (mkey, ylabel, mult, ylim0, ylim1, fmt0, fmt1) in enumerate(metrics):
            ax = axes[r_idx, c_idx]
            ylim = ylim0 if r_idx == 0 else ylim1
            fmt = fmt0 if r_idx == 0 else fmt1
            span = ylim[1] - ylim[0]

            pr_vals = [d[skey][tk]["pertrake_tiny7m_3seed"][mkey] * mult for tk, _ in tasks]
            cg_vals = [d[skey][tk]["cellgemma_cached"][mkey] * mult for tk, _ in tasks]
            pb_vals = [d[skey][tk]["protocol_baseline_check"][mkey] * mult for tk, _ in tasks]

            for mi, (mod_key, mod_lbl, edge, fill, ls) in enumerate(models):
                vals = [d[skey][tk][mod_key][mkey] * mult for tk, _ in tasks]
                off = (mi - 1.0) * bw
                bars = ax.bar(x + off, vals, width=bw * 0.86, color=fill, edgecolor=edge,
                              linewidth=1.1 if mod_key != "protocol_baseline_check" else 0.85,
                              linestyle=ls, hatch="///" if mod_key == "cellgemma_cached" else None,
                              label=mod_lbl if (r_idx == 0 and c_idx == 0) else None, zorder=3)
                if r_idx == 0 and c_idx == 0:
                    handles.append(bars[0])
                if mod_key != "protocol_baseline_check":
                    for ti, (xi, v) in enumerate(zip(x + off, vals)):
                        close = abs(pr_vals[ti] - cg_vals[ti]) < span * 0.085
                        y_lift = span * 0.018
                        if mod_key == "pertrake_tiny7m_3seed":
                            x_shift = -0.05 if (cg_vals[ti] > v + span * 0.02) else -0.02
                            if close and v >= cg_vals[ti]:
                                y_lift = span * 0.072
                        else:
                            x_shift = -0.01 if (pb_vals[ti] > v + span * 0.01) else 0.0
                            if close and v > pr_vals[ti]:
                                y_lift = span * 0.072
                        ax.text(xi + x_shift, v + y_lift, format(v, fmt), ha="center", va="bottom",
                                fontsize=6.3, fontweight="bold" if mod_key == "pertrake_tiny7m_3seed" else "normal",
                                color=edge, bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.45), zorder=5)

            ax.set_xticks(x)
            ax.set_xticklabels([l for _, l in tasks], color=C_INK, fontsize=8.0)
            ax.set_ylim(*ylim)
            if c_idx == 2:
                ax.set_yticks([70, 80, 90, 100])
            ax.grid(axis="y", color=C_GRID, linewidth=0.65, zorder=0)
            ax.set_axisbelow(True)
            ax.text(0.50, 1.06, ylabel, transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=8.8, fontweight="bold", color=C_INK)
            ax.text(-0.15, 1.15, letters[r_idx][c_idx], transform=ax.transAxes,
                    fontsize=12.8, fontweight="bold", va="top", ha="left", color=C_INK)

    fig.legend(handles=handles, labels=[m[1] for m in models], loc="upper center", bbox_to_anchor=(0.51, 0.985),
               ncol=3, frameon=False, fontsize=8.4, handlelength=1.6, columnspacing=1.8)

    out_p = OUT_DIR / "Extended_Data_Fig3.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[OK] Extended Data Fig. 3 -> {out_p}")


def build_ed_fig4():
    p0 = load_json(SRC_DATA / "extended_data/ed4_ed7b_count_bins_and_paired_dmso.json")["p0_3_same_threshold_calibration"]
    cf = load_json(SRC_DATA / "extended_data/ed2_n2048_variance_reduction.json")["cellflow_381_calibration"]
    real = p0["Real"]["all"]
    ms = p0["models"]

    rows = [
        ("Real (100% L < 10k)", real["frac_ge1"] * 100, real["frac_0_to_1"] * 100, real["frac_eq0"] * 100, None, C_INK, "#CBD5E1"),
        ("No Post-IPF (N=256)", ms["PertRake_NoPostIPF_N256"]["frac_ge1"] * 100, ms["PertRake_NoPostIPF_N256"]["frac_0_to_1"] * 100, ms["PertRake_NoPostIPF_N256"]["frac_eq0"] * 100, ms["PertRake_NoPostIPF_N256"]["var_mae_all"], "#7C2D12", "#FED7AA"),
        ("PertRake (N=1,024)", ms["PertRake_N1024"]["frac_ge1"] * 100, ms["PertRake_N1024"]["frac_0_to_1"] * 100, ms["PertRake_N1024"]["frac_eq0"] * 100, ms["PertRake_N1024"]["var_mae_all"], C_TEAL_DK, "#80CBC4"),
        ("PertRake (N=256)", ms["PertRake_N256"]["frac_ge1"] * 100, ms["PertRake_N256"]["frac_0_to_1"] * 100, ms["PertRake_N256"]["frac_eq0"] * 100, ms["PertRake_N256"]["var_mae_all"], C_TEAL, C_TEAL_LT),
        ("PertRake (N=64)", ms["PertRake_N64"]["frac_ge1"] * 100, ms["PertRake_N64"]["frac_0_to_1"] * 100, ms["PertRake_N64"]["frac_eq0"] * 100, ms["PertRake_N64"]["var_mae_all"], "#2A9D8F", "#CBECE6"),
        ("STATE-ST (N=256)", ms["STATE_ST_6k_N256"]["frac_ge1"] * 100, ms["STATE_ST_6k_N256"]["frac_0_to_1"] * 100, ms["STATE_ST_6k_N256"]["frac_eq0"] * 100, ms["STATE_ST_6k_N256"]["var_mae_all"], C_STEEL_DK, C_STEEL_LT),
        ("PRnet (N=256)", ms["PRnet_N256"]["frac_ge1"] * 100, ms["PRnet_N256"]["frac_0_to_1"] * 100, ms["PRnet_N256"]["frac_eq0"] * 100, ms["PRnet_N256"]["var_mae_all"], C_AMBER, C_AMBER_LT),
        ("CellFlow (N=256)", cf["frac_ge1"] * 100, cf["frac_0_to_1"] * 100, cf["frac_eq0"] * 100, cf["var_mae_all"], C_BROWN, C_BROWN_LT),
        ("Smooth-IPF (No Pois.)", ms["PertRake_SmoothIPF_N256"]["frac_ge1"] * 100, ms["PertRake_SmoothIPF_N256"]["frac_0_to_1"] * 100, ms["PertRake_SmoothIPF_N256"]["frac_eq0"] * 100, ms["PertRake_SmoothIPF_N256"]["var_mae_all"], C_CRIMSON, C_CRIMSON_LT),
    ]

    y = np.arange(len(rows))[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.45), gridspec_kw={"width_ratios": [1.35, 0.92, 1.05]}, facecolor="white")
    plt.subplots_adjust(left=0.155, right=0.985, top=0.80, bottom=0.15, wspace=0.26)

    ax_a = axes[0]
    ax_a.axhspan(y[3] - 0.42, y[3] + 0.42, color=C_TEAL_BG, zorder=0)
    for idx, (yi, (name, ge1, sub1, eq0, _, edge, fill)) in enumerate(zip(y, rows)):
        ax_a.barh(yi, ge1, height=0.58, color=C_TEAL, edgecolor="white", linewidth=0.5,
                  label="CP10K ≥ 1" if idx == 0 else None, zorder=2)
        if sub1 > 0.05:
            ax_a.barh(yi, sub1, left=ge1, height=0.58, color="#FDE68A" if "PertRake" not in name else C_TEAL_LT,
                      edgecolor=C_AMBER if "PertRake" not in name else C_TEAL, linewidth=0.7,
                      linestyle=(0, (2.5, 1.5)) if "PertRake" in name else "-",
                      label="0 < CP10K < 1 (seeded)" if idx == 3 else ("0 < CP10K < 1 (other)" if idx == 7 else None), zorder=2)
        ax_a.barh(yi, eq0, left=ge1 + sub1, height=0.58, color="#E8EEF5", edgecolor=C_STEEL,
                  linewidth=0.6, label="Exact zero (= 0)" if idx == 0 else None, zorder=2)
        if sub1 >= 9.5:
            ax_a.text(ge1 + sub1 / 2, yi, f"{sub1:.1f}%", va="center", ha="center",
                      fontsize=7.0, fontweight="bold", color=C_TEAL_DK if "PertRake" in name else C_AMBER_DK)
        if eq0 >= 25.0:
            ax_a.text(ge1 + sub1 + eq0 / 2, yi, f"{eq0:.1f}%", va="center", ha="center",
                      fontsize=7.3, color=C_TEXT)
    ax_a.set_yticks(y)
    yt = ax_a.set_yticklabels([r[0] for r in rows], fontsize=8.0, color=C_INK)
    yt[0].set_fontweight("bold")
    yt[3].set_fontweight("bold")
    yt[3].set_color(C_TEAL)
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(-0.6, len(rows) - 0.4)
    ax_a.set_xlabel("Share of 14,000 gene entries (%, same CP10K)", color=C_INK)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, 1.24), ncol=2, frameon=False, fontsize=7.2, handlelength=1.1, columnspacing=0.8)
    panel_letter(ax_a, "a", x=-0.43, y=1.18)

    ax_b = axes[1]
    real_ge1 = real["frac_ge1"] * 100
    ax_b.axhspan(y[3] - 0.42, y[3] + 0.42, color=C_TEAL_BG, zorder=0)
    ax_b.axvline(real_ge1, color=C_SLATE, linestyle="--", linewidth=0.95, zorder=1)
    for yi, (name, ge1, _, _, _, edge, fill) in zip(y, rows):
        ax_b.barh(yi, ge1, height=0.54, color=fill, edgecolor=edge, linewidth=0.95, zorder=2)
        x_txt = max(ge1, real_ge1) + 0.38 if abs(ge1 - real_ge1) < 0.85 else ge1 + 0.35
        ax_b.text(x_txt, yi, f"{ge1:.2f}%", va="center", ha="left", fontsize=7.5,
                  fontweight="bold" if name in ("Real (100% L < 10k)", "PertRake (N=256)") else "normal",
                  color=C_TEAL if name == "PertRake (N=256)" else C_TEXT)
    ax_b.set_yticks(y)
    ax_b.set_yticklabels([])
    ax_b.tick_params(axis="y", length=0)
    ax_b.set_xlim(0, 17.8)
    ax_b.set_ylim(-0.6, len(rows) - 0.4)
    ax_b.set_xlabel("Effective detection (CP10K ≥ 1, %)", color=C_INK)
    ax_b.grid(axis="x", color=C_GRID, linewidth=0.65, zorder=0)
    ax_b.set_axisbelow(True)
    panel_letter(ax_b, "b", x=-0.10, y=1.18)

    ax_c = axes[2]
    ax_c.axhspan(y[3] - 0.42, y[3] + 0.42, color=C_TEAL_BG, zorder=0)
    for yi, (name, _, _, _, vmae, edge, fill) in zip(y, rows):
        if vmae is None:
            ax_c.text(0.005, yi, "Reference (0.000)", va="center", ha="left", fontsize=7.4, style="italic", color=C_SLATE)
            continue
        ax_c.barh(yi, vmae, height=0.54, color=fill, edgecolor=edge, linewidth=0.95, zorder=2)
        ax_c.text(vmae + 0.004, yi, f"{vmae:.4f}", va="center", ha="left", fontsize=7.5,
                  fontweight="bold" if name == "PertRake (N=256)" else "normal",
                  color=C_TEAL if name == "PertRake (N=256)" else C_TEXT)
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([])
    ax_c.tick_params(axis="y", length=0)
    ax_c.set_xlim(0, 0.215)
    ax_c.set_ylim(-0.6, len(rows) - 0.4)
    ax_c.set_xlabel("Gene-level variance MAE (log1p, ↓)", color=C_INK)
    ax_c.grid(axis="x", color=C_GRID, linewidth=0.65, zorder=0)
    ax_c.set_axisbelow(True)
    panel_letter(ax_c, "c", x=-0.10, y=1.18)

    out_p = OUT_DIR / "Extended_Data_Fig4.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[OK] Extended Data Fig. 4 -> {out_p} (N256 var_mae={ms['PertRake_N256']['var_mae_all']:.4f}, ge1={ms['PertRake_N256']['frac_ge1']*100:.2f}%)")


def build_ed_fig5():
    d = load_json(SRC_DATA / "pertrake_new_figs/exp2_vae_bio_referee_summary.json")
    vaes = d["per_vae"]
    arms = [
        ("bioc3", "PertRake VAE\n(n = 3)", C_TEAL),
        ("randc3", "Random VAE\n(5 × 2 = 10)", C_BLUE),
        ("dense", "Dense VAE\n(n = 3)", C_SLATE),
    ]
    metrics = [
        ("basal_cswd", "Basal DMSO cSWD (↓)", "a"),
        ("basal_nm_mae", "Basal NMF co-expr MAE (↓)", "b"),
        ("basal_hn_mae", "Non-Reactome HM MAE (↓)", "c"),
        ("down_cswd_q5", "Downstream Q5 cSWD (↓)", "d"),
        ("down_hm_w1", "Hallmark dispersion W1 (↓)", "e"),
        ("tirosh_avg_mae_pp", "Tirosh cycle MAE (pp ↓)", "f"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(10.4, 5.8), facecolor="white")
    plt.subplots_adjust(left=0.075, right=0.98, top=0.92, bottom=0.11, wspace=0.35, hspace=0.40)

    rng = np.random.default_rng(42)
    for ax, (mk, ylabel, let) in zip(axes.flat, metrics):
        all_v = [v[mk] for v in vaes]
        span = max(max(all_v) - min(all_v), 1e-6)
        for xi, (akey, albl, clr) in enumerate(arms):
            vals = [v[mk] for v in vaes if v["arm"] == akey]
            m = float(np.mean(vals))
            jit = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(np.full(len(vals), xi) + jit, vals, color=clr, alpha=0.82,
                       s=28, edgecolor="white", linewidth=0.5, zorder=4)
            ax.hlines(m, xi - 0.25, xi + 0.25, color=clr, linewidth=2.1, zorder=5)
            fmt = f"{m:.2f}" if mk == "tirosh_avg_mae_pp" else f"{m:.4f}"
            ax.text(xi, max(vals) + span * 0.10, fmt, ha="center", va="bottom",
                    fontsize=8.0, fontweight="bold", color=clr)
        ax.set_ylim(min(all_v) - span * 0.16, max(all_v) + span * 0.32)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([a[1] for a in arms], color=C_TEXT, fontsize=8.3)
        ax.set_ylabel(ylabel, color=C_INK)
        ax.grid(axis="y", color=C_GRID, linewidth=0.65, zorder=0)
        ax.set_axisbelow(True)
        panel_letter(ax, let, x=-0.22, y=1.12)

    out_p = OUT_DIR / "Extended_Data_Fig5.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[OK] Extended Data Fig. 5 -> {out_p} (n_vaes={len(vaes)})")


def build_ed_fig6():
    ed6a = load_json(SRC_DATA / "pertrake_new_figs/ed6a_plate12_trajectories.json")
    ed6b_new = load_json(SRC_DATA / "pertrake_new_figs/fig5b_ed6b_h4_umap.json")

    fig = plt.figure(figsize=(12.2, 10.6), facecolor="white")
    fig.text(0.012, 0.985, "a", fontsize=13.5, fontweight="bold", color=C_INK, va="top", ha="left")
    fig.text(0.012, 0.465, "b", fontsize=13.5, fontweight="bold", color=C_INK, va="top", ha="left")

    # Shared top legend for Panel a
    leg_a = [
        Line2D([], [], ls="", marker="o", ms=4.8, color=C_GREY, label="DMSO (156 cells)"),
        Line2D([], [], ls="", marker="o", ms=4.8, color=C_INK, label="Real (156 cells)"),
        Line2D([], [], ls="", marker="o", ms=4.8, color=C_TEAL, label="PertRake"),
        Line2D([], [], ls="--", lw=1.0, color=C_INK, label="Real 80% contour"),
    ]
    fig.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.54, 0.990),
               ncol=4, frameon=False, fontsize=8.1, handletextpad=0.35, columnspacing=1.2)

    stages_a = [("real", "Real"), ("0+0", "[0, 0]"), ("1+0", "[1, 0]"), ("4+4", "[4, 4]")]
    col_xs_a = [0.155, 0.365, 0.575, 0.785]
    row_ys_a = [0.805, 0.655, 0.505]
    w_a, h_a = 0.190, 0.118

    for ci, (_, st_lbl) in enumerate(stages_a):
        fig.text(col_xs_a[ci] + w_a / 2, 0.935, st_lbl, ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color=C_TEAL if st_lbl == "[4, 4]" else C_INK)

    for ri, rec in enumerate(ed6a):
        pts = {k: np.asarray(v, dtype=np.float32) for k, v in rec["points"].items()}
        all_p = np.vstack([pts[k] for k in ("dmso", "real", "0+0", "1+0", "4+4")])
        spn = np.maximum(np.ptp(all_p, axis=0), 1.0)
        lo, hi = all_p.min(0) - spn * 0.08, all_p.max(0) + spn * 0.08
        xx, yy = np.meshgrid(np.linspace(lo[0] - spn[0] * 0.2, hi[0] + spn[0] * 0.2, 120),
                             np.linspace(lo[1] - spn[1] * 0.2, hi[1] + spn[1] * 0.2, 100))
        kz = gaussian_kde(pts["real"].T)(np.stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
        rk = np.sort(kz.ravel())[::-1]
        lvl80 = rk[np.searchsorted(np.cumsum(rk), 0.80 * rk.sum())]

        dname = rec["drug"].replace(" (Octahydrate)", "")
        fig.text(0.142, row_ys_a[ri] + h_a * 0.58, dname, ha="right", va="center",
                 fontsize=8.8, fontweight="bold", color=C_INK)
        fig.text(0.142, row_ys_a[ri] + h_a * 0.34, "H4 · Plate 12 · 5 µM", ha="right", va="center",
                 fontsize=7.3, color=C_AXIS)

        for ci, (skey, _) in enumerate(stages_a):
            ax = fig.add_axes([col_xs_a[ci], row_ys_a[ri], w_a, h_a])
            ax.contour(xx, yy, kz, levels=[lvl80], colors=[C_INK], linestyles="--", linewidths=0.8, alpha=0.6, zorder=2)
            ax.scatter(*pts["dmso"].T, s=6.5, c=C_GREY, alpha=0.65, linewidths=0, zorder=1)
            ax.scatter(*pts[skey].T, s=8.0, c=C_INK if skey == "real" else C_TEAL, alpha=0.82, linewidths=0, zorder=3)
            ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xticks=[], yticks=[])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(C_TEAL if skey == "4+4" else "#CBD5E1")
                sp.set_linewidth(1.2 if skey == "4+4" else 0.7)
            if skey == "real":
                sub = f"Anchor–real L1: {rec['l1']['anchor_to_real']:.3f}"
            elif skey == "4+4":
                sub = f"L1: {rec['l1']['4+4']:.2e}".replace("e-0", "e-")
            else:
                sub = f"L1: {rec['l1'][skey]:.4f}" if rec["l1"][skey] < 0.05 else f"L1: {rec['l1'][skey]:.3f}"
            ax.text(0.50, -0.05, sub, transform=ax.transAxes, ha="center", va="top",
                    fontsize=7.0, color=C_TEAL_DK if skey == "4+4" else C_TEXT,
                    fontweight="bold" if skey == "4+4" else "normal")

    # Panel b: 3 H4 drugs x 5 models (Real, PertRake Tiny_7M 4+4, CellFlow, PRnet, STATE-ST)
    views_b = [
        ("Real", "real", C_INK),
        ("PertRake", "pertrake", C_TEAL),
        ("CellFlow", "cellflow", C_BROWN),
        ("PRnet", "prnet", C_AMBER),
        ("STATE-ST", "state_st_6k", C_STEEL_DK),
    ]
    all_b = []
    for rec in ed6b_new:
        all_b.extend([np.asarray(rec["points"]["dmso"]), np.asarray(rec["points"]["real"]), np.asarray(rec["points"]["4+4"])])
        for ck in ("cellflow", "prnet", "state_st_6k"):
            all_b.append(np.asarray(rec["points"][ck]))
    all_b_arr = np.vstack(all_b)
    spn_b = np.maximum(np.ptp(all_b_arr, axis=0), 1.0)
    lo_b, hi_b = all_b_arr.min(0) - spn_b * 0.05, all_b_arr.max(0) + spn_b * 0.05

    col_xs_b = [0.155, 0.322, 0.489, 0.656, 0.823]
    row_ys_b = [0.305, 0.165, 0.025]
    w_b, h_b = 0.155, 0.118

    for ci, (lbl, _, clr) in enumerate(views_b):
        fig.text(col_xs_b[ci] + w_b / 2, 0.435, lbl, ha="center", va="bottom",
                 fontsize=9.2, fontweight="bold", color=clr)

    for ri, rec in enumerate(ed6b_new):
        dname = rec["drug"][0].upper() + rec["drug"][1:]
        pl = rec["plate"].replace("plate", "Plate ")
        fig.text(0.142, row_ys_b[ri] + h_b * 0.58, dname, ha="right", va="center",
                 fontsize=8.8, fontweight="bold", color=C_INK)
        fig.text(0.142, row_ys_b[ri] + h_b * 0.34, f"H4 · {pl} · 5 µM", ha="right", va="center",
                 fontsize=7.3, color=C_AXIS)
        dmso_pts = np.asarray(rec["points"]["dmso"])
        for ci, (_, mkey, clr) in enumerate(views_b):
            ax = fig.add_axes([col_xs_b[ci], row_ys_b[ri], w_b, h_b])
            if mkey == "real":
                pts_m = np.asarray(rec["points"]["real"])
            elif mkey == "pertrake":
                pts_m = np.asarray(rec["points"]["4+4"])
            else:
                pts_m = np.asarray(rec["points"][mkey])
            ax.scatter(*dmso_pts.T, s=5.5, c=C_GREY, alpha=0.65, linewidths=0, zorder=1)
            ax.scatter(*pts_m.T, s=7.0, c=clr, alpha=0.80, linewidths=0, zorder=2)
            ax.set(xlim=(lo_b[0], hi_b[0]), ylim=(lo_b[1], hi_b[1]), xticks=[], yticks=[])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(C_TEAL if mkey == "pertrake" else "#CBD5E1")
                sp.set_linewidth(1.2 if mkey == "pertrake" else 0.7)

    out_p = OUT_DIR / "Extended_Data_Fig6.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[OK] Extended Data Fig. 6 -> {out_p} (all 3 plate-12 trajectories + 5-model H4 UMAPs)")


def build_ed_fig7():
    kl_d = json.loads((SRC_DATA / "extended_data/ed7a_raking_kl_381.json").read_text(encoding="utf-8-sig"))
    df = pd.DataFrame(kl_d["conditions"])
    p0 = json.loads((SRC_DATA / "extended_data/ed4_ed7b_count_bins_and_paired_dmso.json").read_text(encoding="utf-8-sig"))
    ov = p0["p0_1_r2m1_template_control"]["overall"]

    kl = df["kl_mean"].to_numpy(dtype=np.float64)
    nov = df["novel_state_frac"].to_numpy(dtype=np.float64) * 100.0
    is_hdac = (df["moa_family"] == "Epigenetic_HDAC").to_numpy()
    r_all = float(kl_d["r_all"])

    fig = plt.figure(figsize=(12.4, 4.75), facecolor="white")
    fig.text(0.012, 0.965, "a", fontsize=13.5, fontweight="bold", color=C_INK, va="top", ha="left")
    fig.text(0.515, 0.965, "b", fontsize=13.5, fontweight="bold", color=C_INK, va="top", ha="left")

    xmax = max(0.46, float(kl.max()) + 0.03)

    # Panel a1: All 381 conditions Raking KL vs Novel cells (%)
    ax_a1 = fig.add_axes([0.068, 0.145, 0.195, 0.70])
    ax_a1.scatter(kl[~is_hdac], nov[~is_hdac], s=18, color="#94A3B8", alpha=0.68, edgecolors="white", linewidths=0.3, label="Other MoAs", zorder=2)
    ax_a1.scatter(kl[is_hdac], nov[is_hdac], s=22, color=C_CRIMSON, alpha=0.88, edgecolors="white", linewidths=0.35, label="HDAC", zorder=3)
    ax_a1.text(0.05, 0.95, f"r = {r_all:.2f}", transform=ax_a1.transAxes, ha="left", va="top",
               fontsize=8.6, fontweight="bold", color=C_INK)
    ax_a1.set_xlim(-0.02, xmax)
    ax_a1.set_ylim(-4, 104)
    ax_a1.set_yticks([0, 25, 50, 75, 100])
    ax_a1.set_xlabel("Raking KL (nats)", color=C_INK)
    ax_a1.set_ylabel("Novel cells (%)", color=C_INK)
    ax_a1.grid(color=C_GRID, linewidth=0.6, zorder=0)
    ax_a1.legend(loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=2, frameon=False, fontsize=8.0, handletextpad=0.3, columnspacing=0.9)

    # Panel a2: Panobinostat & Belinostat dose trajectories
    ax_a2 = fig.add_axes([0.295, 0.145, 0.185, 0.70])
    for dname, clr, mk, ls, offsets in [
        ("Panobinostat", C_CRIMSON, "o", "-", {0.05: (-0.085, 7), 0.5: (-0.085, 4), 5.0: (0.055, 6)}),
        ("Belinostat", C_NAVY, "s", "--", {0.05: (-0.085, 5), 0.5: (0.075, -1), 5.0: (0.075, -3)}),
    ]:
        sub = df[df["drug"].str.lower().str.contains(dname.lower(), na=False)]
        grp = sub.groupby("dose")[["kl_mean", "novel_state_frac"]].mean().sort_index()
        xs = grp["kl_mean"].to_numpy()
        ys = grp["novel_state_frac"].to_numpy() * 100.0
        ax_a2.plot(xs, ys, linestyle=ls, marker=mk, color=clr, lw=1.7, ms=5.5, label=dname, zorder=3)
        for dv, xv, yv in zip(grp.index, xs, ys):
            dx, dy = offsets.get(float(dv), (0.04, 4))
            lbl = f"{dv:g} µM" if float(dv) == 5.0 else f"{dv:g}"
            ax_a2.annotate(lbl, xy=(xv, yv), xytext=(xv + dx, yv + dy),
                           fontsize=7.5, color=clr, fontweight="bold" if float(dv) == 5.0 else "normal",
                           arrowprops=dict(arrowstyle="-", color=clr, lw=0.7), ha="center", va="center")
    ax_a2.set_xlim(-0.02, xmax)
    ax_a2.set_ylim(-4, 104)
    ax_a2.set_yticks([0, 25, 50, 75, 100])
    ax_a2.set_yticklabels([])
    ax_a2.set_xlabel("Raking KL (nats)", color=C_INK)
    ax_a2.grid(color=C_GRID, linewidth=0.6, zorder=0)
    ax_a2.legend(loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=2, frameon=False, fontsize=8.0, handletextpad=0.3, columnspacing=0.8)

    # Panel b: 2 x 2 Fixed-Anchor Paired Template Control
    arms = [
        ("Real_SplitHalf", "Real split-half", C_INK, "o"),
        ("PertRake_Q0", r"PertRake ($Q_0$)", C_TEAL, "o"),
        ("GenePerm_Q0", r"Gene-perm $Q_0$", C_BLUE, "s"),
        ("Flat_Mean_Q", r"Flat-mean $Q$", C_AMBER, "D"),
    ]
    metrics_b = [
        ("swd", "Single-cell SWD (↓)", 1.0, ".3f", [0.605, 0.560, 0.165, 0.320]),
        ("cswd", "Centered cSWD (↓)", 1.0, ".3f", [0.820, 0.560, 0.165, 0.320]),
        ("hm_dsd_mae_50", r"50-Hallmark ΔSD MAE ($\times 10^{-3}$, ↓)", 1e3, ".1f", [0.605, 0.125, 0.165, 0.320]),
        ("tirosh_mean_mae", "Tirosh S/G2M MAE (pp, ↓)", 100.0, ".2f", [0.820, 0.125, 0.165, 0.320]),
    ]
    yb = np.arange(len(arms))[::-1]
    for idx, (mkey, xlabel, scale, fmt, rect) in enumerate(metrics_b):
        ax = fig.add_axes(rect)
        ax.axhspan(yb[1] - 0.38, yb[1] + 0.38, color=C_TEAL_BG, zorder=0)
        vals, lo_vals, hi_vals = [], [], []
        for yi, (akey, _, clr, mk) in zip(yb, arms):
            dd = ov[akey][mkey]
            m, lo_v, hi_v = dd["mean"] * scale, dd["ci_lo"] * scale, dd["ci_hi"] * scale
            vals.append(m); lo_vals.append(lo_v); hi_vals.append(hi_v)
            ax.errorbar(m, yi, xerr=[[m - lo_v], [hi_v - m]], fmt=mk, color=clr,
                        mfc=clr if akey in ("Real_SplitHalf", "PertRake_Q0") else "white",
                        mec=clr, mew=1.3, ms=5.4, elinewidth=1.4, capsize=2.4, zorder=4)
        span = max(hi_vals) - min(lo_vals)
        ax.set_xlim(max(0.0, min(lo_vals) - span * 0.14), max(hi_vals) + span * 0.44)
        for yi, (akey, _, clr, _), m, hi_v in zip(yb, arms, vals, hi_vals):
            ax.text(hi_v + span * 0.06, yi, format(m, fmt), va="center", ha="left",
                    fontsize=7.6, fontweight="bold" if akey == "PertRake_Q0" else "normal", color=clr)
        ax.set_yticks(yb)
        if idx in (0, 2):
            yt = ax.set_yticklabels([a[1] for a in arms], fontsize=8.0, color=C_INK)
            yt[1].set_fontweight("bold")
            yt[1].set_color(C_TEAL)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(arms) - 0.4)
        ax.set_xlabel(xlabel, color=C_INK, fontsize=8.0, labelpad=3)
        ax.grid(axis="x", color=C_GRID, linewidth=0.65, zorder=0)
        ax.set_axisbelow(True)

    fig.text(0.762, 0.945, r"Identical predicted anchor $\hat{\pi}_{\mathrm{pert}}$ and [4, 4] Poisson-IPF (New line, $n = 381$, 95% CI)",
             ha="center", va="top", fontsize=7.8, color=C_TEXT)

    out_p = OUT_DIR / "Extended_Data_Fig7.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[OK] Extended Data Fig. 7 FIXED -> {out_p} (r_all={r_all:.4f}, r_non_hdac={kl_d['r_non_hdac']:.4f})")


def build_ed_fig8():
    e3 = load_json(SRC_DATA / "extended_data/ed8ab_collectri_regulons.json")
    ad = load_json(SRC_DATA / "extended_data/ed8c_scaffold_disjoint_retrieval.json")

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.15), gridspec_kw={"width_ratios": [1.18, 1.02, 1.05]}, facecolor="white")
    plt.subplots_adjust(left=0.06, right=0.98, top=0.79, bottom=0.15, wspace=0.30)

    # Panel a: CollecTRI 347 TFs Top-10% sign-aware AUROC across 4 tasks
    ax_a = axes[0]
    tasks = [("combo", "Combo"), ("new_line", "New\nline"), ("new_drug", "New\ndrug"), ("double_new", "Double\nnew")]
    models_tf = [
        ("PertRake", "PertRake", C_TEAL, C_TEAL_LT),
        ("Fingerprint-NN", "Fingerprint-NN", C_BLUE, C_BLUE_LT),
        ("Protocol_Baseline", "Protocol Baseline", C_SLATE, C_SLATE_LT),
        ("CellFlow", "CellFlow", C_BROWN, C_BROWN_LT),
        ("PRnet", "PRnet", C_AMBER, C_AMBER_LT),
        ("STATE-ST", "STATE-ST", C_STEEL_DK, C_STEEL_LT),
    ]
    x = np.arange(len(tasks))
    bw = 0.125
    for mi, (mkey, mlbl, edge, fill) in enumerate(models_tf):
        vals = [e3["candidate_A_collectri_ulm"][tk].get(mkey, {}).get("auroc_avg", np.nan) for tk, _ in tasks]
        off = (mi - (len(models_tf) - 1) / 2.0) * bw
        ax_a.bar(x + off, vals, width=bw * 0.86, color=fill, edgecolor=edge, linewidth=0.95, label=mlbl)
        if mkey == "PertRake":
            for xi, v in zip(x + off, vals):
                ax_a.text(xi, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_TEAL)
    ax_a.axhline(0.50, color=C_STEEL, linestyle="--", linewidth=0.8)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels([l for _, l in tasks], color=C_INK, fontsize=8.3)
    ax_a.set_ylabel("CollecTRI TF AUROC (↑)", color=C_INK)
    ax_a.set_ylim(0.45, 1.02)
    ax_a.grid(axis="y", color=C_GRID, linewidth=0.65, zorder=0)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.50, 1.27), ncol=2, frameon=False, fontsize=7.4, handlelength=1.1, columnspacing=0.8)
    ax_a.text(-0.16, 1.22, "a", transform=ax_a.transAxes, fontsize=13, fontweight="bold", va="top", ha="left", color=C_INK)

    # Panel b: Curated target-TF cascades directional accuracy
    ax_b = axes[1]
    cascades = [
        ("MAPK_MEK_ERK", "MAPK/\nERK"),
        ("CDK_Tubulin_CellCycle", "CDK/\nTubulin"),
        ("Proteasome_Stress", "Protea-\nsome"),
        ("Glucocorticoid_NR3C1", "NR3C1"),
    ]
    xc = np.arange(len(cascades))
    cm_models = [
        ("Real", "Real", C_INK, "#CBD5E1"),
        ("PertRake", "PertRake", C_TEAL, C_TEAL_LT),
        ("CellFlow", "CellFlow", C_BROWN, C_BROWN_LT),
        ("PRnet", "PRnet", C_AMBER, C_AMBER_LT),
        ("Protocol_Baseline", "Protocol Baseline", C_SLATE, C_SLATE_LT),
    ]
    bw2 = 0.15
    for mi, (mkey, mlbl, edge, fill) in enumerate(cm_models):
        vals = [e3["candidate_A_curated_moa_tfs"][ck]["models"][mkey]["dir_acc"] * 100.0 for ck, _ in cascades]
        off = (mi - (len(cm_models) - 1) / 2.0) * bw2
        ax_b.bar(xc + off, vals, width=bw2 * 0.86, color=fill, edgecolor=edge, linewidth=0.95, label=mlbl)
    ax_b.axhline(50, color=C_STEEL, linestyle="--", linewidth=0.8)
    ax_b.set_xticks(xc)
    ax_b.set_xticklabels([l for _, l in cascades], color=C_INK, fontsize=8.1)
    ax_b.set_ylabel("TF sign accuracy (% ↑)", color=C_INK)
    ax_b.set_ylim(0, 108)
    ax_b.grid(axis="y", color=C_GRID, linewidth=0.65, zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.50, 1.27), ncol=2, frameon=False, fontsize=7.4, handlelength=1.1, columnspacing=0.8)
    ax_b.text(-0.18, 1.22, "b", transform=ax_b.transAxes, fontsize=13, fontweight="bold", va="top", ha="left", color=C_INK)

    # Panel c: MoA retrieval scaffold-disjoint sensitivity
    ax_c = axes[2]
    scaf = ad["exp3_scaffold"]
    regimes = [
        ("all_parents_min2", "All pairs\n(min 2)"),
        ("scaffold_disjoint_min2", "Scaffold-disjoint\n(min 2)"),
        ("scaffold_disjoint_min3", "Scaffold-disjoint\n(min 3)"),
    ]
    sc_models = [
        ("ECFP4_Tanimoto", "ECFP4 Tanimoto", C_CRIMSON, "--", "s"),
        ("Real_Ceiling", "Observed ceiling", C_INK, ":", "o"),
        ("PertRake", "PertRake", C_TEAL, "-", "o"),
        ("CellFlow", "CellFlow", C_BROWN, "-", "s"),
        ("PRnet", "PRnet", C_AMBER, "-", "^"),
        ("STATE-ST", "STATE-ST", C_STEEL_DK, "-", "D"),
    ]
    xs = np.arange(len(regimes))
    for mkey, mlbl, clr, ls, mk in sc_models:
        ys = [scaf[rk]["models"][mkey]["moa_macro_ap"] for rk, _ in regimes]
        ax_c.plot(xs, ys, linestyle=ls, marker=mk, color=clr, linewidth=1.8 if mkey in ("PertRake", "ECFP4_Tanimoto") else 1.25,
                  markersize=5.2, label=mlbl)
        if mkey == "ECFP4_Tanimoto":
            ax_c.text(xs[-1] + 0.08, ys[-1], f"{ys[-1]:.3f}", va="center", ha="left", fontsize=7.6, color=clr)
        elif mkey == "Real_Ceiling":
            ax_c.text(xs[-1] + 0.08, ys[-1] + 0.022, f"{ys[-1]:.3f}", va="center", ha="left", fontsize=7.4, color=clr)
        elif mkey == "PertRake":
            ax_c.text(xs[-1] + 0.08, ys[-1] - 0.022, f"{ys[-1]:.3f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color=clr)
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels([l for _, l in regimes], color=C_INK, fontsize=8.0)
    ax_c.set_xlim(-0.2, 2.55)
    ax_c.set_ylim(0.0, 0.56)
    ax_c.set_ylabel("MoA retrieval Macro-AP (↑)", color=C_INK)
    ax_c.grid(axis="y", color=C_GRID, linewidth=0.65, zorder=0)
    ax_c.set_axisbelow(True)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.50, 1.27), ncol=2, frameon=False, fontsize=7.2, handlelength=1.3, columnspacing=0.8)
    ax_c.text(-0.18, 1.22, "c", transform=ax_c.transAxes, fontsize=13, fontweight="bold", va="top", ha="left", color=C_INK)

    out_p = OUT_DIR / "Extended_Data_Fig8.png"
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"[OK] Extended Data Fig. 8 -> {out_p}")




BUILDERS = {
    "fig5": build_fig5,
    "ed1": build_ed_fig1,
    "ed2": build_ed_fig2,
    "ed3": build_ed_fig3,
    "ed4": build_ed_fig4,
    "ed5": build_ed_fig5,
    "ed6": build_ed_fig6,
    "ed7": build_ed_fig7,
    "ed8": build_ed_fig8,
}


def main(argv=None):
    global SRC_DATA, OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-data", type=Path, default=FIG_ROOT / "source_data")
    ap.add_argument("--out-dir", type=Path, default=FIG_ROOT / "rendered")
    ap.add_argument("--only", nargs="+", choices=["all", *BUILDERS.keys()], default=["all"])
    args = ap.parse_args(argv)
    SRC_DATA = args.source_data.resolve()
    OUT_DIR = args.out_dir.resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    targets = list(BUILDERS.keys()) if "all" in args.only else args.only
    for name in targets:
        BUILDERS[name]()


if __name__ == "__main__":
    main()
