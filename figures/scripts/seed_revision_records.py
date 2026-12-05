"""Write the per-draw experiment ledger for the new Fig. 4c and 6b inference runs."""

import argparse
import csv
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from seed_core.paths import CC, EVAL, RUN, TRAIN, reference_file


def saved_at(path):
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")


def checkpoint(model, seed):
    if model.startswith("pertrake"):
        return "checkpoint", f"Runs/Fig4_ablation/pop_C3_fcfp4_only_seed{seed}/best.pt"
    if model == "cellflow":
        suffix = "" if seed == 42 else f"_s{seed}"
        return "data", f"Runs/Baselines_extra/cellflow/full_E_gene_w1024_ema{suffix}/last.cf"
    if model == "fingerprint_nn":
        return "", ""
    folders = {
        "prnet": ("prnet_full", "prnet"),
        "chemcpa_v2": ("chemcpa_v2_full", "chemcpa"),
        "perturbnet_morgan": ("perturbnet_full", "perturbnet"),
        "state_st_6k": ("state_st_full_6k", "state_st_6k"),
    }
    legacy, prefix = folders[model]
    return (
        ("checkpoint", f"Runs/Baselines_v2/{legacy}/best.pt")
        if seed == 42
        else ("data", f"Runs/Baselines_3seed/{prefix}_s{seed}/best.pt")
    )


def comparison():
    records = []
    distribution = json.loads((RUN / "fig4c_all_baselines.json").read_text())
    for model, result in distribution["tasks"]["new_drug"].items():
        folder = {"chemcpa_v2": "chemcpa", "perturbnet_morgan": "perturbnet"}.get(model, model)
        for item in result["per_run"]:
            ts, es = item["train_seed"], item["eval_seed"]
            path = RUN / folder / f"4c_{ts}_{es}.npz"
            with np.load(path) as summary:
                count = int(summary["n"])
            records.append(
                dict(
                    panel="4c",
                    model=model,
                    train_seed=ts,
                    eval_seed=es,
                    conditions=count,
                    cells_per_condition=256,
                    variance_mae=item["mv"]["var_mae"],
                    variance_r=item["mv"]["var_r"],
                    zero_fraction=item["zeros"]["mean"],
                    detection_fraction_ge1=item["det_ge1_mean"],
                    saved_at_utc=saved_at(path),
                    result=path.relative_to(RUN).as_posix(),
                )
            )
    real = pd.read_parquet(reference_file(CC / "real_newline_cellcycle.parquet")).set_index(
        "cond_id"
    )
    strong = real.real_mag_pp >= real.real_mag_pp.quantile(0.75)
    for model in (
        "pertrake",
        "pertrake_no_post_ipf",
        "pertrake_smooth_ipf",
        "cellflow",
        "prnet",
        "state_st_6k",
        "fingerprint_nn",
    ):
        for ts in (42,) if model == "fingerprint_nn" else TRAIN:
            for es in EVAL:
                path = RUN / model / f"6b_{ts}_{es}.parquet"
                data = pd.read_parquet(path).set_index("cond_id").loc[real.index]
                records.append(
                    dict(
                        panel="6b",
                        model=model,
                        train_seed="" if model == "fingerprint_nn" else ts,
                        eval_seed=es,
                        conditions=len(data),
                        cells_per_condition=256,
                        phase_mae_pp=data.phase_mae_pp.mean(),
                        top_quartile_phase_mae_pp=data.loc[strong, "phase_mae_pp"].mean(),
                        s_shift_r=data.pred_delta_s_pp.corr(data.real_delta_s_pp),
                        g2m_shift_r=data.pred_delta_g2m_pp.corr(data.real_delta_g2m_pp),
                        saved_at_utc=saved_at(path),
                        result=path.relative_to(RUN).as_posix(),
                    )
                )
    for row in records:
        row["checkpoint_root"], row["checkpoint_relpath"] = checkpoint(
            row["model"], row["train_seed"]
        )
    fields = list(dict.fromkeys(k for r in records for k in r))
    with (RUN / "comparison_metrics_by_draw.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def mechanism_times():
    with (RUN / "fig5_run_times.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "train_seed",
                "eval_seed",
                "conditions",
                "probe_seconds",
                "dispersion_analysis_seconds",
                "saved_at_utc",
                "result",
            ]
        )
        for ts in TRAIN:
            for es in EVAL:
                directory = RUN / f"fig5_{ts}_{es}"
                probe = json.loads((directory / "raking_bio_probe_summary.json").read_text())
                result = directory / "fig5_nonablation_audit_and_plotdata.json"
                analysis = json.loads(result.read_text())
                writer.writerow(
                    [
                        ts,
                        es,
                        len(analysis["panel_d_conditions"]),
                        probe["elapsed_sec"],
                        analysis["elapsed_sec"],
                        saved_at(result),
                        result.relative_to(RUN).as_posix(),
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["comparison", "mechanism"], default="comparison")
    args = parser.parse_args()
    (comparison if args.stage == "comparison" else mechanism_times)()
