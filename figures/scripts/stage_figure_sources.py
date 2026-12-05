"""Prepare specified figure panels' compact plotting inputs for a clean public checkout."""

import argparse
import json
import re

from figure_data_paths import FIG, DATA

FILES = {
    "2": ["cluster_bootstrap_pertrake.json", "locked_test_summary_pertrake.json"],
    "3": [
        "pertrake_fig3/" + n
        for n in [
            "fig3a_per_line_5models.json",
            "fig3b_dose_effect_strat.json",
            "fig3c_v4_4tasks_summary.json",
            "fig3c_v4_4tasks_scatters.json",
            "fig3d_v4_ecdf_pds.json",
        ]
    ],
    "4": [
        "fig4a_cluster_bootstrap.json",
        "fig4b_full_4task_summary.json",
        "pertrake_fig4c_3x3.json",
        "fig4c_all_baselines.json",
        "pertrake_new_figs/exp2_vae_bio_referee_summary.json",
    ],
    "5": [
        "pertrake_new_figs/" + n
        for n in ["fig5_3x3_plotdata.json", "fig5_3x3_probe.json", "fig5e_three_drugs.json"]
    ],
    "6": [
        "pertrake_fig5/" + n
        for n in [
            "fig5_all4tasks_tf_hm_dose.json",
            "fig6b_seed_summary.json",
            "fig5e_opentargets_reactome.json",
            "fig5_upgraded_extras.json",
        ]
    ]
    + [
        "pertrake_new_figs/fig6a_moa_retrieval_ci.json",
        "pertrake_new_figs/addon_bundle_summary.json",
    ],
    "7": ["pertrake_fig6/fig7_seed_cases.json"],
}


def public_metadata(obj):
    if isinstance(obj, dict):
        return {k: public_metadata(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [public_metadata(v) for v in obj]
    if isinstance(obj, str):
        # Source fields point to the data bundle relative to its two supported roots.
        return re.sub(
            r"/home/[^/]+/CellDee/",
            "$CHECKPOINT_ROOT/",
            re.sub(r"/home/[^/]+/PertRake/", "$DATA_ROOT/", obj),
        )
    return obj


def stage(figures):
    for number in figures:
        for name in FILES[number]:
            source = DATA / name
            dest = FIG / "source_data" / name
            data = public_metadata(json.loads(source.read_text(encoding="utf-8-sig")))
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_text(
                json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                encoding="utf8",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figures", nargs="+", choices=FILES)
    stage(p.parse_args().figures)
