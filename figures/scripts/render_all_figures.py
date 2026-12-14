#!/usr/bin/env python3
"""Reproduce all 7 Main Figures and all 8 Extended Data Figures from figures/source_data/.

Usage:
  python figures/scripts/render_all_figures.py --out-dir figures/rendered
  python figures/scripts/render_all_figures.py --out-dir figures/rendered --export-png
  python figures/scripts/render_all_figures.py --verify-only

All inputs are read strictly read-only from --source-data (default: figures/source_data)
and audited for 3-training-seed ([42, 43, 44]) provenance across all multi-seed panels
prior to rendering. Outputs are written exclusively to --out-dir:
  - Main Figs. 1, 2, 3, 4, 6, 7: editable .pptx (and 3,200 px wide .png with --export-png on Windows PowerPoint)
  - Main Fig. 5 & Extended Data Figs. 1-8: 300-DPI .png via Matplotlib (cross-platform)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
FIG_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_fig5_and_ed_figs as mpl_figs
import render_main_fig1_2_3_4_6_7 as pptx_figs

REQUIRED_SEEDS = [42, 43, 44]
LEARNED_MODEL_KEYS = {
    "pertrake",
    "pertrake_3seed",
    "PertRake",
    "cellflow",
    "CellFlow",
    "prnet",
    "PRnet",
    "state_st",
    "state_st_6k",
    "STATE-ST",
    "perturbnet_morgan",
    "PerturbNet–Morgan",
    "chemcpa",
    "chemcpa_v2",
    "chemCPA",
}
SINGLE_SEED_EXEMPT_FILES = {
    "fig5e_three_drugs.json",
    "fig5b_ed6b_h4_umap.json",
    "ed6a_plate12_trajectories.json",
    "ed1_latency_and_params_a800.json",
    "ed2_linear_ridge_test_locked.json",
    "ed3_cellgemma_comparison.json",
    "ed7a_raking_kl_381.json",
}


def verify_three_seed_source_data(source_root: Path) -> int:
    """Fail fast if any learned model in a multi-seed figure JSON regresses to <3 seeds."""
    violations: list[str] = []
    checked = 0

    for json_path in sorted(source_root.rglob("*.json")):
        checked += 1
        if json_path.name in SINGLE_SEED_EXEMPT_FILES:
            continue
        rel = str(json_path.relative_to(source_root))
        obj = json.loads(json_path.read_text(encoding="utf-8-sig"))

        def walk(node, path: str = "") -> None:
            if isinstance(node, dict):
                ps = node.get("prediction_source")
                if isinstance(ps, str) and ("s0of1" in ps or "v4_missing_pseudobulks/state_st_6k.npz" in ps):
                    violations.append(f"{rel}:{path}.prediction_source={ps!r} (single-seed legacy cache)")
                for key, val in node.items():
                    sub = f"{path}.{key}" if path else key
                    if key == "model_training_seeds" and isinstance(val, dict):
                        for mk, seeds in val.items():
                            if mk in LEARNED_MODEL_KEYS and seeds != REQUIRED_SEEDS:
                                violations.append(f"{rel}:{sub}.{mk}={seeds!r} (expected {REQUIRED_SEEDS})")
                    elif key in LEARNED_MODEL_KEYS and isinstance(val, dict):
                        if "training_seeds" in val and val["training_seeds"] != REQUIRED_SEEDS:
                            violations.append(
                                f"{rel}:{sub}.training_seeds={val['training_seeds']!r} (expected {REQUIRED_SEEDS})"
                            )
                    if isinstance(val, dict):
                        walk(val, sub)

        walk(obj)

    if violations:
        raise ValueError("3-seed provenance check failed:\n  - " + "\n  - ".join(violations))
    return checked


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-data", type=Path, default=FIG_ROOT / "source_data")
    ap.add_argument("--out-dir", type=Path, default=FIG_ROOT / "rendered")
    ap.add_argument("--export-png", action="store_true", help="Also export PPTX decks to PNG via Windows desktop PowerPoint")
    ap.add_argument("--skip-pptx", action="store_true", help="Render only Matplotlib figures (Main Fig. 5 + ED Figs. 1-8)")
    ap.add_argument("--skip-mpl", action="store_true", help="Render only PPTX figures (Main Figs. 1, 2, 3, 4, 6, 7)")
    ap.add_argument("--verify-only", action="store_true", help="Run 3-seed provenance checks on --source-data and exit")
    args = ap.parse_args(argv)

    src = args.source_data.resolve()
    n_checked = verify_three_seed_source_data(src)
    print(f"[OK] Verified 3-seed provenance across {n_checked} JSON files in {src}")
    if args.verify_only:
        return

    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_mpl:
        mpl_figs.main(["--source-data", str(src), "--out-dir", str(out)])
    if not args.skip_pptx:
        pptx_args = ["--source-data", str(src), "--out-dir", str(out)]
        if args.export_png:
            pptx_args.append("--export-png")
        pptx_figs.main(pptx_args)
    print(f"All requested figures rendered cleanly into {out}")


if __name__ == "__main__":
    main()
