"""Assemble the release figure run record from the published mask and source_data JSONs."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from statistics import mean, stdev

from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from celldrifting.vae.hardmask_model import mask_edge_sha256
from figure_data_paths import DATA, FIG


def write_record() -> Path:
    boot = json.loads((DATA / "cluster_bootstrap_pertrake.json").read_text(encoding="utf-8-sig"))
    val5a = json.loads((DATA / "pertrake_new_figs/fig5a_validation_summary.json").read_text(encoding="utf-8-sig"))
    umap5b = json.loads((DATA / "pertrake_new_figs/fig5b_ed6b_h4_umap.json").read_text(encoding="utf-8-sig"))
    mask_path = REPO_ROOT / "Runs/pertrake_mask_768/mask.npz"
    mask_sha = mask_edge_sha256(sparse.load_npz(mask_path).toarray())

    h4_lines = sorted({str(item["line"]) for item in umap5b})
    h4_doses = sorted({float(item["dose"]) for item in umap5b})
    h4_counts = {len(pts) for item in umap5b for pts in item["points"].values()}
    h4_conds = {str(item["drug"]): int(item["cond_id"]) for item in umap5b}

    tasks = ("combo", "new_line", "new_drug", "double_new")
    task_scores = {t: float(boot["tasks"][t]["models"]["pertrake"]["score"]) for t in tasks}
    seed_overall = [
        mean(float(boot["tasks"][t]["models"]["pertrake"]["seed_scores"][f"pertrake_s{s}"]) for t in tasks)
        for s in (42, 43, 44)
    ]
    record = {
        "dataset": "Tahoe-100M",
        "benchmark_inputs": "input-manifest.tsv",
        "external_code": "upstream-revisions.tsv",
        "vae_architecture": "HardMaskPathwayVAE (7,400,671 params)",
        "vae_mask_dir": "Runs/pertrake_mask_768",
        "vae_mask_sha256": mask_sha,
        "vae_checkpoint": "Runs/pertrake_vae/seed42/best.pt",
        "anchor_checkpoints": "Runs/pertrake_anchor/seed{42,43,44}/best.pt",
        "latent_store": "ProcessedData/tahoe_full_gen/latents_pertrake_vae",
        "raking_schedule": [4, 4],
        "raking_selection_split": f"validation ({int(val5a['n_conditions']):,} New line conditions, 3 seeds x 3 draws)",
        "split": "test_locked",
        "protocol": "v2-2a",
        "training_seeds": [42, 43, 44],
        "evaluation_seeds": [71042, 71043, 71044],
        "generated_cells_per_condition": 256,
        "pertrake_overall_score": {
            "mean": round(mean(seed_overall), 4),
            "seed_sd": round(stdev(seed_overall), 4),
            "tasks": {t: round(v, 4) for t, v in task_scores.items()},
        },
        "fig5a_validation_selection": {
            "n_conditions": int(val5a["n_conditions"]),
            "hierarchy": val5a["hierarchy"],
            "l1_44": float(val5a["hierarchical"]["l1"]["4_4"]),
            "swd_44": float(val5a["hierarchical"]["swd"]["4_4"]),
            "swd_66": float(val5a["hierarchical"]["swd"]["6_6"]),
            "delta_swd_44_to_66": float(val5a["hierarchical"]["delta_swd_44_to_66"]),
        },
        "fig5b_ed6b_h4_conditions": {
            "cell_line": h4_lines[0] if len(h4_lines) == 1 else h4_lines,
            "dose_uM": h4_doses[0] if len(h4_doses) == 1 else h4_doses,
            "display_seed": [42, 71042],
            "display_cells_per_group": next(iter(h4_counts)) if len(h4_counts) == 1 else sorted(h4_counts),
            "drug_conditions": h4_conds,
        },
        "tables": ["Supplementary_Table_1_Tahoe100M_Full_Benchmark.csv"],
    }
    dest = FIG / "reproduction/seed_run_record.json"
    dest.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return dest


if __name__ == "__main__":
    print(write_record())
