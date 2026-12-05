"""Canonical real-data bins and within-run summaries for panel 4c."""

import numpy as np
from .paths import OLD, reference_file

F3 = OLD / "Runs/Fig3_analysis"
TASKS = ("new_drug", "combo")
Z_EDGES = np.linspace(0.30, 1.00, 71)
Z_CENTERS = np.round(0.5 * (Z_EDGES[:-1] + Z_EDGES[1:]), 4).tolist()
QS = np.linspace(0.01, 0.99, 99)

real = np.load(reference_file(F3 / "fig4c_real_dist_stats.npz"), allow_pickle=True)
task_ref = {}
for t in TASKS:
    rm = real[f"{t}_gene_mean"].astype(np.float64)
    rv = real[f"{t}_gene_var"].astype(np.float64)
    rz = real[f"{t}_zero_fracs"].ravel().astype(np.float64)
    n_t = int(real[f"{t}_n_conds"])
    edges = np.geomspace(2e-3, float(rm.max()) * 1.001, 25)
    bmasks = [
        mk
        for i in range(len(edges) - 1)
        for mk in [(rm >= edges[i]) & (rm < edges[i + 1])]
        if mk.sum() >= 10
    ]
    task_ref[t] = dict(
        n=n_t,
        rm=rm,
        rv=rv,
        rz=rz,
        rz_q=np.quantile(rz, QS),
        bmasks=bmasks,
        m01=(rm > 0.01),
        m001=(rm > 0.001),
    )


def summarize_mv(t, m_arr, v_arr):
    ref = task_ref[t]
    xs, ys, q25, q75 = [], [], [], []
    for mk in ref["bmasks"]:
        xs.append(float(np.median(m_arr[mk])))
        ys.append(float(np.median(v_arr[mk])))
        q25.append(float(np.percentile(v_arr[mk], 25)))
        q75.append(float(np.percentile(v_arr[mk], 75)))

    def metrics_on(mask):
        r_v = float(np.corrcoef(np.log1p(ref["rv"][mask]), np.log1p(v_arr[mask]))[0, 1])
        mae_v = float(np.mean(np.abs(v_arr[mask] - ref["rv"][mask])))
        return r_v, mae_v

    r01, mae01 = metrics_on(ref["m01"])
    r001, mae001 = metrics_on(ref["m001"])
    rall, maeall = metrics_on(np.ones(14000, dtype=bool))
    return dict(
        x=xs,
        y=ys,
        q25=q25,
        q75=q75,
        var_r=r01,
        var_mae=mae01,
        mask_001_coverage=float(ref["m01"].mean()),
        var_r_gt0001=r001,
        var_mae_gt0001=mae001,
        mask_gt0001_coverage=float(ref["m001"].mean()),
        var_r_all=rall,
        var_mae_all=maeall,
    )


def summarize_zeros(t, z_arr):
    ref = task_ref[t]
    hist, _ = np.histogram(z_arr, bins=Z_EDGES, density=True)
    w1 = float(np.mean(np.abs(np.quantile(z_arr, QS) - ref["rz_q"])))
    return dict(
        density=hist.tolist(),
        mean=float(z_arr.mean()),
        median=float(np.median(z_arr)),
        q10=float(np.quantile(z_arr, 0.10)),
        q90=float(np.quantile(z_arr, 0.90)),
        w1_vs_real=w1,
    )


def average_runs(run_list):
    """Average per-run summary dicts across the 9 (3 train x 3 eval) runs and compute 3-train-seed SD."""

    def avg_mv(runs):
        out = {}
        for k in ("x", "y", "q25", "q75"):
            out[k] = [round(float(v), 5) for v in np.mean([r["mv"][k] for r in runs], axis=0)]
        for k in (
            "var_r",
            "var_mae",
            "mask_001_coverage",
            "var_r_gt0001",
            "var_mae_gt0001",
            "mask_gt0001_coverage",
            "var_r_all",
            "var_mae_all",
        ):
            out[k] = round(float(np.mean([r["mv"][k] for r in runs])), 5)
        # 3-train-seed SD (after averaging across 3 eval seeds per train seed)
        by_ts = {}
        for r in runs:
            by_ts.setdefault(r["train_seed"], []).append(r)
        out["var_r_train_seed_sd"] = round(
            float(np.std([np.mean([x["mv"]["var_r"] for x in v]) for v in by_ts.values()], ddof=1)),
            6,
        )
        out["var_mae_train_seed_sd"] = round(
            float(
                np.std([np.mean([x["mv"]["var_mae"] for x in v]) for v in by_ts.values()], ddof=1)
            ),
            6,
        )
        return out

    def avg_z(runs):
        out = {
            "density": [
                round(float(v), 4) for v in np.mean([r["zeros"]["density"] for r in runs], axis=0)
            ]
        }
        for k in ("mean", "median", "q10", "q90", "w1_vs_real"):
            out[k] = round(float(np.mean([r["zeros"][k] for r in runs])), 4)
        by_ts = {}
        for r in runs:
            by_ts.setdefault(r["train_seed"], []).append(r)
        out["mean_train_seed_sd"] = round(
            float(
                np.std([np.mean([x["zeros"]["mean"] for x in v]) for v in by_ts.values()], ddof=1)
            ),
            6,
        )
        return out

    res = dict(mv=avg_mv(run_list), zeros=avg_z(run_list), n_runs=len(run_list))
    if "det_ge1_mean" in run_list[0]:
        res["det_ge1_mean"] = round(float(np.mean([r["det_ge1_mean"] for r in run_list])), 5)
    if "seeded_col_frac_mean" in run_list[0]:
        res["seeded_col_frac_mean"] = round(
            float(np.mean([r["seeded_col_frac_mean"] for r in run_list])), 5
        )
    return res
