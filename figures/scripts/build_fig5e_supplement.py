"""Offline supplementary table of the three H4 cases on the main figure's UMAP axes."""

import csv
import html
import json
import numpy as np

from figure_data_paths import FIG, DATA

TABLE = FIG / "supplementary"


def common_limits(panels):
    pts = np.concatenate(
        [np.asarray(p[k]) for p in panels for k in ("dmso", "real", "pertrake")]
        + [np.asarray(v) for p in panels for v in p["comparators"].values()]
    )
    low, high = pts.min(0), pts.max(0)
    centre = (low + high) / 2
    span = (high - low) * 1.10
    aspect = 3.30 / 1.88
    height = max(span[1], span[0] / aspect)
    half = np.array([aspect * height, height]) / 2
    return centre - half, centre + half


def build():
    panels = json.loads((DATA / "pertrake_new_figs/fig5e_three_drugs.json").read_text())["panels"]
    with (TABLE / "fig5e_model_comparison.csv").open(newline="") as f:
        metrics = {(r["drug"], r["model"]): r for r in csv.DictReader(f)}
    low, high = common_limits(panels)
    height = 220 * 1.88 / 3.30
    factor = 220 / (high[0] - low[0])

    def cloud(xy):
        return "".join(
            f'<circle cx="{110+(x-(low[0]+high[0])/2)*factor:.2f}" cy="{height/2-(y-(low[1]+high[1])/2)*factor:.2f}" r="1.65"/>'
            for x, y in xy
        )

    def cell(p, m, color):
        xy = p.get(m, p["comparators"].get(m))
        svg = f'<svg viewBox="0 0 220 {height:.6f}"><g fill="#b3bec9" opacity=".7">{cloud(p["dmso"])}</g><g fill="{color}" opacity=".76">{cloud(xy)}</g></svg>'
        if m == "real":
            return "<td>" + svg + "</td>"
        data = metrics[p["drug"], m]

        def measure(k):
            sd = data[k + "_std"]
            return f'{float(data[k+"_mean"]):.3f}' + (f" ± {float(sd):.3f}" if sd else "")

        return (
            "<td>"
            + svg
            + f'<p>cSWD {measure("centered_swd64")}<br>Novel fraction error {measure("abs_novel_fraction_error")}</p></td>'
        )

    head = "".join(
        f'<th>{html.escape(p["drug"].capitalize() if p["drug"]=="palbociclib" else p["drug"])}<small>{p["plate"]} · 5 µM</small></th>'
        for p in panels
    )
    rows = []
    for m, title, color in [
        ("real", "Observed", "#253852"),
        ("pertrake", "PertRake", "#1d7a6b"),
        ("cellflow", "CellFlow", "#8c4a27"),
        ("prnet", "PRnet", "#ca8015"),
        ("state_st_6k", "STATE-ST", "#465a72"),
        ("fingerprint_nn", "Fingerprint-NN", "#2768be"),
    ]:
        rows.append(
            "<tr><th>" + title + "</th>" + "".join(cell(p, m, color) for p in panels) + "</tr>"
        )
    markup = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><title>H4 single-cell case comparison</title><style>
body{margin:3rem auto;max-width:1080px;font:16px/1.45 system-ui;color:#213443}h1{font-size:1.85rem}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #cfd9de;padding:.6rem;text-align:left}td{width:27%}svg{width:100%;height:160px}small{display:block;color:#687780}td p{font:13px/1.45 system-ui;margin:.2rem 0}a{color:#17695e}</style><h1>Single-cell predictions on H4</h1>
<p>Gray points show matched DMSO. All panels share one real-reference UMAP fitted in PCA space. Each group shows 156 held-out or generated cells. Learned-model overlays use checkpoint 42 and evaluation draw 71042.</p>
<p>Numbers beneath each panel summarize centered SWD and absolute novel-cell fraction error in 64 dimensions. Smaller is better for both. Mean ± SD across three checkpoints follows averaging three draws per checkpoint. Fingerprint-NN averages three draws.</p><table><thead><tr><th>Model</th>"""
        + head
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table><p><a href='fig5e_model_comparison.csv'>Summary CSV</a> · <a href='fig5e_model_draws.csv'>Per-draw data</a></p></html>"
    )
    (TABLE / "fig5e_model_comparison.html").write_text(markup, encoding="utf8")


if __name__ == "__main__":
    build()
