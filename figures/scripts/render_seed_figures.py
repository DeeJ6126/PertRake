"""Rebuild manuscript plates from the compact, versioned figure source data."""

import argparse
import csv
import json
import re
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
FIG = SCRIPTS.parent
BUILDERS = {
    "2": "build_fig2_pertrake_pptx.py",
    "3": "build_fig3_pertrake_pptx.py",
    "4": "build_fig4_pertrake_v10_pptx.py",
    "5": "build_fig5_raking_v5_pptx.py",
    "6": "build_fig6_bio_v12_pptx.py",
    "7": "build_fig6_pertrake_pptx.py",
}


def fig2_png():
    import win32com.client

    app = win32com.client.DispatchEx("PowerPoint.Application")
    pres = None
    try:
        pres = app.Presentations.Open(
            str(FIG / "fig2_pertrake_benchmark_v7.pptx"), True, False, False
        )
        pres.Slides.Item(1).Export(str(FIG / "fig2_pertrake_v7.png"), "PNG", 2400, 2223)
    finally:
        if pres is not None:
            pres.Close()
        if not app.Presentations.Count:
            app.Quit()


def sensitivity_table(data):
    scores = json.loads((data / "locked_test_summary_pertrake.json").read_text(encoding="utf-8-sig"))
    dest = FIG / "supplementary"
    dest.mkdir(exist_ok=True)
    with (dest / "state_st_96k.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "training_seed", "evaluation_seeds", "task", "composite_score"])
        for task, entry in scores["state_st_96k"]["tasks"].items():
            writer.writerow(["STATE-ST 96k", 42, "71042/71043/71044", task, entry["score"]])


def update_correlation_table(data):
    caption = FIG / "fig3_pertrake_v10_legend.md"
    if not caption.is_file():
        return
    text = caption.read_text(encoding="utf8")
    summary = json.loads((data / "pertrake_fig3/fig3c_v4_4tasks_summary.json").read_text(encoding="utf8"))
    for task, entries in summary["tasks"].items():
        values = [entries["models"][key]["all_gene_r_delta"]["median"]
                  for key in ("pertrake", "cellflow", "prnet", "state_st_6k")]
        row = "| " + task + " | " + " | ".join(f"{v:.3f}" for v in values) + " |"
        text = re.sub(r"^\| " + task + r" \|.*$", row, text, flags=re.M)
    caption.write_text(text, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figures", nargs="+", choices=BUILDERS)
    parser.add_argument("--data", type=Path, default=FIG / "source_data")
    args = parser.parse_args()
    env = dict(os.environ, PERTRAKE_FIGURE_DATA=str(args.data.resolve()))
    for number in args.figures:
        subprocess.run(
            [sys.executable, "-X", "utf8", str(SCRIPTS / BUILDERS[number])], env=env, check=True
        )
        if number == "2":
            fig2_png()
            sensitivity_table(args.data)
        if number == "3":
            update_correlation_table(args.data)
        if number == "5":
            subprocess.run(
                [sys.executable, "-X", "utf8", str(SCRIPTS / "build_fig5e_supplement.py")],
                env=env,
                check=True,
            )


if __name__ == "__main__":
    main()
