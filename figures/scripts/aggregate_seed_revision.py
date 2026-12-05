"""Combine checkpoint/draw results for panels 4c, 6b and the reused Fig. 7 examples."""

import argparse
import json
import numpy as np
import pandas as pd

from seed_core.paths import ROOT, RUN, CC, reference_file

MODELS = (
    "pertrake",
    "pertrake_no_post_ipf",
    "pertrake_smooth_ipf",
    "fingerprint_nn",
    "cellflow",
    "prnet",
    "state_st_6k",
)
TRAIN = (42, 43, 44)
EVAL = (71042, 71043, 71044)


def write(name, data):
    tmp = RUN / (name + ".partial")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(RUN / name)


def fig4():
    from seed_core.distribution import summarize_mv, summarize_zeros, average_runs

    result = {}
    for name in ("prnet", "perturbnet", "chemcpa", "state_st_6k"):
        records = []
        for ts in TRAIN:
            for es in EVAL:
                with np.load(RUN / name / f"4c_{ts}_{es}.npz") as z:
                    assert int(z["n"]) == 5562
                    records.append(
                        dict(
                            train_seed=ts,
                            eval_seed=es,
                            mv=summarize_mv("new_drug", z["gene_mean"], z["gene_var"]),
                            zeros=summarize_zeros("new_drug", z["zeros"]),
                            det_ge1_mean=float(z["det"]),
                        )
                    )
        key = {"perturbnet": "perturbnet_morgan", "chemcpa": "chemcpa_v2"}.get(name, name)
        result[key] = average_runs(records)
        result[key]["per_run"] = records
    write(
        "fig4c_all_baselines.json",
        dict(train_seeds=TRAIN, eval_seeds=EVAL, tasks={"new_drug": result}),
    )


def metrics(df, weights_by_subset, subsets, *, score_correlation=True):
    # Each row of parent_weights gives one common, paired parent-cluster draw.
    result = {}
    for key, mask in subsets.items():
        parent_weights = weights_by_subset[key]
        a = df.loc[mask]
        idx = a.parent_group.cat.codes.to_numpy()
        n = parent_weights.shape[1]

        def sums(x):
            return np.bincount(idx, weights=np.asarray(x, dtype=float), minlength=n)

        counts = parent_weights @ sums(np.ones(len(a)))

        def divided(num, den):
            return np.divide(num, den, where=den > 0, out=np.full(num.shape, np.nan))

        result["mae_" + key + "_pp"] = divided(parent_weights @ sums(a.phase_mae_pp), counts)
        if not score_correlation:
            continue
        corr_specs = (
            [("r_delta_s", "s"), ("r_delta_g2m", "g2m")]
            if key == "all"
            else ([("r_delta_g2m_top25", "g2m")] if key == "top25" else [])
        )
        for label, phase in corr_specs:
            x = a["pred_delta_" + phase + "_pp"]
            y = a["real_delta_" + phase + "_pp"]
            sx, sy, sxx, syy, sxy = (parent_weights @ sums(v) for v in (x, y, x * x, y * y, x * y))
            den = np.sqrt(
                np.maximum(counts * sxx - sx * sx, 0) * np.maximum(counts * syy - sy * sy, 0)
            )
            result[label] = divided(counts * sxy - sx * sy, den)
    return result


def case_data(df):
    cols = ["pred_delta_s_pp", "pred_delta_g2m_pp", "real_delta_s_pp", "real_delta_g2m_pp"]
    d = df[df.drug.isin(["Trametinib", "Ixazomib citrate", "palbociclib"])]
    return d.groupby(["drug", "line", "dose"], observed=True)[cols].mean().sort_index()


def fig6():
    real = pd.read_parquet(reference_file(CC / "real_newline_cellcycle.parquet")).set_index(
        "cond_id"
    )
    labels = sorted(real.parent_group.unique())
    n = len(labels)
    subsets = {
        "all": np.ones(len(real), bool),
        "top25": real.real_mag_pp >= np.percentile(real.real_mag_pp, 75),
        "top10": real.real_mag_pp >= np.percentile(real.real_mag_pp, 90),
    }
    # Reproduce the parent-cluster bootstrap separately in each effect stratum.
    codes = pd.Categorical(real.parent_group, categories=labels).codes
    weights = {}
    for name, mask in subsets.items():
        present = np.unique(codes[np.asarray(mask)])
        rng = np.random.default_rng(20261203)
        selected = rng.choice(present, size=(2000, len(present)), replace=True)
        draws_for_subset = np.zeros((2001, n), dtype=float)
        draws_for_subset[0, present] = 1
        for j, row in enumerate(selected, start=1):
            draws_for_subset[j] = np.bincount(row, minlength=n)
        weights[name] = draws_for_subset
    out = {
        "n_conds": len(real),
        "training_seeds": {},
        "eval_seeds": EVAL,
        "models": {},
        "paired_diffs_vs_pertrake": {},
    }
    draws = {}
    cases = []
    for m in ["zero_change", *MODELS]:
        tseeds = TRAIN if m not in ("fingerprint_nn", "zero_change") else [42]
        out["training_seeds"][m] = (
            list(tseeds) if m not in ("fingerprint_nn", "zero_change") else None
        )
        records = []
        for ts in tseeds:
            run = []
            for es in [71042] if m == "zero_change" else EVAL:
                if m == "zero_change":
                    df = real.copy()
                    df["pred_delta_s_pp"] = 0.0
                    df["pred_delta_g2m_pp"] = 0.0
                    df["phase_mae_pp"] = df.real_mag_pp
                else:
                    df = (
                        pd.read_parquet(RUN / m / f"6b_{ts}_{es}.parquet")
                        .set_index("cond_id")
                        .loc[real.index]
                        .copy()
                    )
                df["parent_group"] = pd.Categorical(df.parent_group, categories=labels)
                run.append(metrics(df, weights, subsets, score_correlation=m != "zero_change"))
                if m in ("pertrake", "pertrake_smooth_ipf", "cellflow"):
                    cases.append(
                        case_data(df).reset_index().assign(model=m, train_seed=ts, eval_seed=es)
                    )
            records.append({k: np.nanmean([x[k] for x in run], axis=0) for k in run[0]})
        draws[m] = {k: np.nanmean([x[k] for x in records], axis=0) for k in records[0]}
        rec = {
            k: {
                "value": float(a[0]),
                "ci95": np.nanpercentile(a[1:], [2.5, 97.5]).tolist(),
                "training_seed_values": [float(x[k][0]) for x in records],
                "training_seed_sd": (
                    float(np.std([x[k][0] for x in records], ddof=1)) if len(records) > 1 else None
                ),
            }
            for k, a in draws[m].items()
            if m != "zero_change" or k.startswith("mae")
        }
        if m == "zero_change":
            out[m] = rec
        else:
            out["models"][m] = dict(training_seeds=out["training_seeds"][m], **rec)
    for m, d in draws.items():
        if m == "pertrake":
            continue
        pair = {}
        for k in ("mae_all_pp", "mae_top25_pp"):
            a = draws["pertrake"][k] - d[k]
            pair[k + "_diff"] = {
                "value": float(a[0]),
                "ci95": np.nanpercentile(a[1:], [2.5, 97.5]).tolist(),
            }
        out["paired_diffs_vs_pertrake"][m] = pair
    write("fig6b_seed_summary.json", out)
    c = pd.concat(cases)
    c.to_csv(RUN / "fig7_cases_by_seed.csv", index=False)
    fig7(c)


def fig7(c):
    from seed_core.paths import REFERENCE_BUNDLE

    base = ROOT / "Runs/Fig5_pertrake/fig6_pertrake_data.json"
    data = json.loads(
        (base if base.exists() else REFERENCE_BUNDLE / "fig7_case_context.json").read_text()
    )
    for dr, panel, key in [
        ("palbociclib", "panel_6b", "cell_cycle_palbociclib"),
        ("Ixazomib citrate", "panel_6b", "cell_cycle_ixazomib_citrate"),
        ("Trametinib", "panel_6c", "cell_cycle_trametinib"),
    ]:
        block = data[panel][key]
        df = c[c.drug == dr]
        means = df.groupby(["model", "line", "dose"], observed=True).mean(numeric_only=True)
        summ = {}
        for model, short in [("pertrake", "pr"), ("cellflow", "cf"), ("pertrake_smooth_ipf", "sm")]:
            for pt in block["points"]:
                v = means.loc[(model, pt["line"], pt["dose"])]
                pt.update(
                    {
                        short + "_ds": v.pred_delta_s_pp,
                        short + "_dg2m": v.pred_delta_g2m_pp,
                        short + "_dg1": -v.pred_delta_s_pp - v.pred_delta_g2m_pp,
                    }
                )
                cond = df[(df.model == model) & (df.line == pt["line"]) & (df.dose == pt["dose"])]
                pt["mae2_" + short] = float(
                    (
                        abs(cond.pred_delta_s_pp - cond.real_delta_s_pp)
                        + abs(cond.pred_delta_g2m_pp - cond.real_delta_g2m_pp)
                    ).mean()
                    / 2
                )
            for _, r in df[df.model == model].groupby(["train_seed", "eval_seed"]):
                s, g, rs, rg = (
                    r[k].to_numpy()
                    for k in [
                        "pred_delta_s_pp",
                        "pred_delta_g2m_pp",
                        "real_delta_s_pp",
                        "real_delta_g2m_pp",
                    ]
                )
                hi = r.dose.to_numpy() == 5
                pg1 = -s - g
                realg1 = -rs - rg
                d = {
                    "mae2_all": (abs(s - rs) + abs(g - rg)).mean() / 2,
                    "mae2_5uM": (abs(s[hi] - rs[hi]) + abs(g[hi] - rg[hi])).mean() / 2,
                    "r_dg1": np.corrcoef(pg1, realg1)[0, 1],
                    "r_dg1_5uM": np.corrcoef(pg1[hi], realg1[hi])[0, 1],
                    "r_s_g2m": np.corrcoef(np.r_[s, g], np.r_[rs, rg])[0, 1],
                    "mae_dg1_all": abs(pg1 - realg1).mean(),
                    "mae_dg1_5uM": abs(pg1[hi] - realg1[hi]).mean(),
                    "mae_ds_5uM": abs(s[hi] - rs[hi]).mean(),
                    "mae_dg2m_5uM": abs(g[hi] - rg[hi]).mean(),
                }
                for k, v in d.items():
                    summ.setdefault(k + "_" + short, []).append(v)
        block["summary"] = {k: float(np.mean(v)) for k, v in summ.items()}
    data["meta"][
        "single_cell_provenance"
    ] = "Fig. 6b condition-level phase exports, three training seeds by three matched draws. Case coordinates average phase shifts. Errors and correlations are calculated within each run before averaging."
    data["meta"]["aggregation"][
        "single_cell_phases_6b_6c_right"
    ] = "Equal plate weights within line, drug, dose and run, followed by equal evaluation and training seed weights."
    write("fig7_seed_cases.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=["4c", "6b"])
    arg = p.parse_args()
    (fig4 if arg.panel == "4c" else fig6)()
