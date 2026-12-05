"""Replay the original 381-condition Fig. 5 probes per checkpoint and sampling seed."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd

from seed_core.paths import RUN, TRAIN, EVAL


def score(ts, es):
    dest = RUN / f"fig5_{ts}_{es}"
    dest.mkdir(parents=True, exist_ok=True)
    for module, output in (
        ("seed_core.probe", "raking_bio_probe_summary.json"),
        ("seed_core.probe_analysis", "fig5_nonablation_audit_and_plotdata.json"),
    ):
        if (dest / output).is_file():
            continue
        env = dict(os.environ, PERTRAKE_TRAIN_SEED=str(ts), PERTRAKE_EVAL_SEED=str(es))
        subprocess.run(
            [sys.executable, "-u", "-m", module],
            cwd=Path(__file__).resolve().parent,
            env=env,
            check=True,
        )


def average(items):
    first = items[0]
    if isinstance(first, dict):
        return {k: average([i[k] for i in items]) for k in first}
    if isinstance(first, list):
        if any(len(i) != len(first) for i in items):
            raise ValueError("Unaligned arrays")
        return [average([i[k] for i in items]) for k in range(len(first))]
    if isinstance(first, (float, int)) and not isinstance(first, bool):
        return first if all(i == first for i in items) else float(np.mean(items))
    if any(i != first for i in items):
        raise ValueError(f"Unaligned labels: {first}")
    return first


def combine():
    from seed_core.probe_analysis import parent_boot_ci

    audits = []
    probes = []
    basal = []
    stats = []
    for ts in TRAIN:
        for es in EVAL:
            path = RUN / f"fig5_{ts}_{es}"
            a = json.loads((path / "fig5_nonablation_audit_and_plotdata.json").read_text())
            for key, idcol in [
                ("panel_b_hallmark_q5_points", "pathway"),
                ("panel_b_deg_per_cond", "cond_id"),
                ("panel_d_conditions", "cond_id"),
            ]:
                a[key].sort(key=lambda x: x[idcol])
            audits.append(a)
            probe = json.loads((path / "raking_bio_probe_summary.json").read_text())
            probes.append(probe["probe_a2_e2e_vary_kpre_kpost4"])
            basal.append(pd.read_parquet(path / "basal_by_condition.parquet"))
            cv = a["check3_kl_vs_displacement_cv"]["novel_ALL_381"]
            stats.append(
                dict(
                    train_seed=ts,
                    eval_seed=es,
                    **a["check12_dispersion_audit"],
                    kl_vs_novel_r=cv["raw_r_kl"],
                    displacement_cv_r2=cv["disp_only"]["cv_r2"],
                    displacement_plus_kl_cv_r2=cv["disp_plus_kl"]["cv_r2"],
                    swd_q5_at_four_steps=probes[-1]["Q5"]["4"]["swd"],
                    **{
                        "basal_g2m_" + k: v["r_g2m"]["mean"]
                        for k, v in a["panel_c_moa_basal_dependence"].items()
                    },
                )
            )
    keys = (
        "panel_a_pre_ipf_unrounded_l1",
        "panel_b_hallmark_q5_points",
        "panel_b_deg_per_cond",
        "panel_c_moa_basal_dependence",
        "panel_d_conditions",
        "check12_dispersion_audit",
    )
    data = {k: average([a[k] for a in audits]) for k in keys}
    b = (
        pd.concat(basal)
        .groupby(["moa_family", "parent_group", "cond_id"], observed=True)
        .mean(numeric_only=True)
        .reset_index()
    )
    for m, grp in b.groupby("moa_family"):
        for label, col in [("r_g2m", "r_basal_delta_g2m"), ("r_kras", "r_basal_delta_kras")]:
            mean, lo, hi = parent_boot_ci(grp[col], grp.parent_group)
            data["panel_c_moa_basal_dependence"][m][label] = dict(mean=mean, ci_lo=lo, ci_hi=hi)
    data["mean_kl_novel_r"] = float(np.mean([r["kl_vs_novel_r"] for r in stats]))
    data["seed_design"] = dict(training=TRAIN, evaluation=EVAL, n_conditions=381)
    (RUN / "fig5_3x3_plotdata.json").write_text(json.dumps(data, indent=2))
    (RUN / "fig5_3x3_probe.json").write_text(
        json.dumps(dict(probe_a2_e2e_vary_kpre_kpost4=average(probes)), indent=2)
    )
    pd.DataFrame(stats).to_csv(RUN / "fig5_mechanism_by_seed.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--train-seed", type=int, choices=TRAIN)
    parser.add_argument("--eval-seed", type=int, choices=EVAL)
    args = parser.parse_args()
    if args.combine:
        combine()
    else:
        for ts in [args.train_seed] if args.train_seed else TRAIN:
            for es in [args.eval_seed] if args.eval_seed else EVAL:
                score(ts, es)
