"""Assemble the completed figure run record from the released numeric files."""

import csv
import json
from statistics import mean, stdev

from figure_data_paths import FIG


def rows(filename):
    with (FIG / "supplementary" / filename).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_record():
    samples = rows("comparison_metrics_by_draw.csv")
    mechanism = rows("fig5_mechanism_by_seed.csv")
    cases = rows("fig5e_model_comparison.csv")
    training = (42, 43, 44)
    evaluation = (71042, 71043, 71044)
    pairs = {(int(r["train_seed"]), int(r["eval_seed"])) for r in mechanism}
    if pairs != {(ts, es) for ts in training for es in evaluation} or len(mechanism) != 9:
        raise ValueError("Fig. 5 mechanism grid is incomplete")
    by_checkpoint = {}
    for key in (
        "hallmark_q5_50_indep_dmso_r",
        "hallmark_q5_50_partial_quad_r",
        "deg_top200_indep_dmso_mean_r",
        "kl_vs_novel_r",
        "swd_q5_at_four_steps",
    ):
        values = {
            str(ts): mean(float(r[key]) for r in mechanism if int(r["train_seed"]) == ts)
            for ts in training
        }
        by_checkpoint[key] = {
            "checkpoint_values": values,
            "mean": mean(values.values()),
            "checkpoint_sd": stdev(values.values()),
        }
    counts = {}
    for r in samples:
        model = counts.setdefault(r["panel"], {}).setdefault(
            r["model"], {"runs": 0, "conditions_per_run": int(r["conditions"])}
        )
        model["runs"] += 1
    record = {
        "dataset": "Tahoe-100M",
        "benchmark_inputs": "input-manifest.tsv",
        "external_code": "upstream-revisions.tsv",
        "comparison_figure_source_commit": "9aa63e5",
        "phase_bootstrap_source_commit": "fb24a0c",
        "mechanism_analysis_source_commit": "fe9e2f5",
        "vae_checkpoint": "Runs/vae/Dense2048_D512/best.pt",
        "neural_network_refits": 0,
        "split": "test_locked",
        "protocol": "v2-2a",
        "training_seeds": training,
        "evaluation_seeds": evaluation,
        "generated_cells_per_condition": 256,
        "comparison_new_runs": counts,
        "fig4c_reused": {"pertrake": 9, "no_post_ipf": 9},
        "fig7_phase_source": "same Fig. 6b condition-level predictions",
        "fig5_mechanism": {"conditions": 381, "runs": len(mechanism), "summary": by_checkpoint},
        "fig5e": {
            "cell_line": "H4",
            "dose_uM": 5.0,
            "display_seed": [42, 71042],
            "display_cells_per_group": 156,
            "drug_conditions": {
                "Trametinib": 10048,
                "Palbociclib": 10315,
                "Ixazomib citrate": 10023,
            },
            "supplementary_model_condition_rows": len(cases),
        },
        "tables": [
            "comparison_metrics_by_draw.csv",
            "fig7_cases_by_seed.csv",
            "fig5_mechanism_by_seed.csv",
            "fig5_run_times.csv",
            "fig5e_model_comparison.csv",
            "fig5e_model_draws.csv",
            "state_st_96k.csv",
        ],
    }
    (FIG / "reproduction/seed_run_record.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    write_record()
