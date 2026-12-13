#!/usr/bin/env python3
"""Reproduce all 7 Main Figures and all 8 Extended Data Figures from figures/source_data/.

Usage:
  python figures/scripts/render_all_figures.py --out-dir figures/rendered
  python figures/scripts/render_all_figures.py --out-dir figures/rendered --export-png

All inputs are read strictly read-only from --source-data (default: figures/source_data).
Outputs are written exclusively to --out-dir:
  - Main Figs. 1, 2, 3, 4, 6, 7: editable .pptx (and 3,200 px wide .png with --export-png on Windows PowerPoint)
  - Main Fig. 5 & Extended Data Figs. 1-8: 300-DPI .png via Matplotlib (cross-platform)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
FIG_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import render_fig5_and_ed_figs as mpl_figs
import render_main_fig1_2_3_4_6_7 as pptx_figs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-data", type=Path, default=FIG_ROOT / "source_data")
    ap.add_argument("--out-dir", type=Path, default=FIG_ROOT / "rendered")
    ap.add_argument("--export-png", action="store_true", help="Also export PPTX decks to PNG via Windows desktop PowerPoint")
    ap.add_argument("--skip-pptx", action="store_true", help="Render only Matplotlib figures (Main Fig. 5 + ED Figs. 1-8)")
    ap.add_argument("--skip-mpl", action="store_true", help="Render only PPTX figures (Main Figs. 1, 2, 3, 4, 6, 7)")
    args = ap.parse_args(argv)

    src = args.source_data.resolve()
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
