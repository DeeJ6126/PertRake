#!/usr/bin/env python3
"""Render Main Figures 1, 2, 3, 4, 6, and 7 directly from figures/source_data/.

Cross-platform editable PowerPoint (.pptx) generator (read-only on source_data,
outputs strictly to --out-dir). Pass --export-png on Windows with desktop PowerPoint
to additionally export 3,200-pixel-wide PNGs and verify zero text overlaps.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

SCRIPTS_DIR = Path(__file__).resolve().parent
FIG_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_fig1_pertrake_pptx as art
import build_fig1_pertrake_v30_pptx as v30
import build_fig2_pertrake_pptx as f2
import build_fig3_pertrake_v12_pptx as f3
import build_fig4_pertrake_v10_pptx as f4
import build_fig6_bio_v12_pptx as f6
import build_fig6_pertrake_pptx as f7

SRC_DATA = FIG_ROOT / "source_data"
OUT_DIR = FIG_ROOT / "rendered"


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def assert_no_colloquial_vs(slide, label: str) -> None:
    for sh in slide.shapes:
        if sh.has_text_frame:
            txt = sh.text_frame.text
            if re.search(r"\bvs\.?\b", txt, re.IGNORECASE):
                raise ValueError(f"Forbidden colloquial 'vs' in {label}: {txt!r}")


def export_png_powerpoint(pptx_path: Path, png_path: Path, width: float, height: float, pixels: int = 3200) -> None:
    """Export slide 1 to PNG via Windows desktop PowerPoint COM and verify 0 text collisions."""
    def ps_path(p: Path) -> str:
        return "'" + str(p.resolve()).replace("'", "''") + "'"

    with tempfile.TemporaryDirectory(prefix="pertrake-pptx-") as work:
        bounds = Path(work) / "bounds.json"
        script = f"""
$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject PowerPoint.Application
$pres = $null
try {{
    $pres = $app.Presentations.Open({ps_path(pptx_path)}, -1, 0, 0)
    $slide = $pres.Slides.Item(1)
    $slide.Export({ps_path(png_path)}, 'PNG', {pixels}, {round(pixels * height / width)})
    $textBounds = foreach ($shape in $slide.Shapes) {{
        if ($shape.HasTextFrame -eq -1 -and $shape.TextFrame2.HasText -eq -1) {{
            $r = $shape.TextFrame2.TextRange
            [PSCustomObject]@{{
                label = $r.Text
                x = $r.BoundLeft
                y = $r.BoundTop
                w = $r.BoundWidth
                h = $r.BoundHeight
            }}
        }}
    }}
    $textBounds | ConvertTo-Json -Compress | Set-Content -Encoding UTF8 {ps_path(bounds)}
}} finally {{
    if ($null -ne $pres) {{ $pres.Close() }}
    if ($app.Presentations.Count -eq 0) {{ $app.Quit() }}
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($app)
}}
"""
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script], check=True)
        b_list = json.loads(bounds.read_text(encoding="utf-8-sig"))
        collisions = []
        for i, a in enumerate(b_list):
            for b in b_list[:i]:
                dx = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
                dy = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
                if dx > 0.25 and dy > 0.25:
                    collisions.append((a["label"], b["label"], round(dx, 2), round(dy, 2)))
        print(f"  PowerPoint check ({png_path.name}): {len(collisions)} overlaps across {len(b_list)} text boxes")


# =============================================================================
# Main Fig. 1 — Architecture schematic (7.40M VAE + 14.96M anchor + [4, 4] IPF)
# =============================================================================
def add_latent_bar_22(f, x, y, w, h):
    """2.2:1 split (11 pathway tiles : 5 residual tiles) so straight horizontal arrows hit exact block centers."""
    colors = (
        "3F78A3", "4780A9", "5189B0", "5993B3", "609DB6", "68A9B7",
        "70B0B1", "77B7B2", "7FBDB6", "87C3BA", "8FC9BC",
        "DC9E41", "E2AC55", "E8BA69", "EEC87E", "F4D696",
    )
    art.add_vec_bar(f, "Pathway and residual latent", x, y, w, h, colors, art.SLATE)
    pad, gap = 0.015, 0.008
    tile = (h - 2 * pad - 15 * gap) / 16
    split = y + pad + 11 * (tile + gap) - gap / 2
    bx = x + w + 0.095
    centers = {}
    for key, top, bottom, txt, color in (
        ("Pathway", y + pad, split - 0.018, "768 Pathway", art.BLUE),
        ("Residual", split + 0.018, y + h - pad, "256 Residual", art.OCHRE),
    ):
        art.line(f, (bx, top), (bx, bottom), color, 0.83)
        for yy in (top, bottom):
            art.line(f, (bx - 0.045, yy), (bx, yy), color, 0.83)
        mid = (top + bottom) / 2
        centers[key] = mid
        art.label(f, txt, bx + 0.045, mid - 0.12, 1.03, 0.24, txt, 10.5, color, True, PP_ALIGN.LEFT)
    return centers


def draw_panel_a_tiny7m(f):
    """Top-left panel a: Control-only Pathway-Residual VAE (Tiny_7M_BioC3: rank-256 -> 1024 -> 512, BioC3_768 + 256 res)."""
    px, py, pw, ph = 0.22, 0.22, 9.08, 2.22
    art.add_box(f, "Panel a frame", px, py, pw, ph, v30.BG_BLUE, v30.BD_BLUE, 1.0, 0.03)
    v30.panel_letter(f, px + 0.12, py + 0.09, "a")
    v30.panel_heading(f, px + 0.40, py + 0.11, 4.20, "Control-Only Pathway–Residual VAE", v30.INK_BLUE)

    cy = 1.40
    art.add_cell_cluster(f, 0.42, cy - 0.02, 0.94, perturbed=False)
    art.label(f, "DMSO cells lbl", 0.34, 1.94, 1.02, 0.22, "DMSO cells", 9.6, art.INK, True)
    art.add_expr_strip(f, 1.38, cy - 0.38, 0.16, 0.76, perturbed=False)
    art.arrow(f, "DMSO to encoder", (1.54, cy), (1.84, cy), art.SLATE, 1.15)

    enc_x, enc_y, enc_w, enc_h = 1.84, 0.78, 1.48, 1.24
    art.add_trapezoid(f, "VAE encoder", enc_x, enc_y, enc_w, enc_h, True, art.WHITE, art.BLUE)
    art.label(f, "VAE encoder lbl", enc_x, 2.06, enc_w, 0.22, "VAE Encoder", 9.8, art.INK, True)

    # Tiny_7M_BioC3 low-rank bottleneck encoder: 14k (5 nodes) -> rank-256 (2 nodes) -> 1024 (4 nodes) -> 512 (3 nodes)
    inputs = [(enc_x + 0.14, cy + dy) for dy in (-0.34, -0.17, 0.0, 0.17, 0.34)]
    bottleneck = [(enc_x + 0.40, cy + dy) for dy in (-0.11, 0.11)]
    hidden = [(enc_x + 0.66, cy + dy) for dy in (-0.255, -0.085, 0.085, 0.255)]
    shared = [(enc_x + 0.92, cy + dy) for dy in (-0.15, 0.0, 0.15)]
    for src, dst in ((inputs, bottleneck), (bottleneck, hidden), (hidden, shared)):
        art.connect_banks(f, src, dst, art.dense_edges(src, dst), "C7D2DE", 0.52)

    radius = 0.032
    for i, pts in enumerate((inputs, bottleneck, hidden, shared)):
        col = v30.INK_BLUE if i == 1 else art.BLUE
        art.node_bank(f, f"Enc layer {i+1}", pts, col, radius)

    lat_x, lat_y, lat_w, lat_h = 3.62, 0.84, 0.18, 1.06
    centers = add_latent_bar_22(f, lat_x, lat_y, lat_w, lat_h)
    m_z = art.Math(10.0, art.INK)
    art.add_omml_box(f, "z_DMSO math", lat_x - 0.26, 0.56, 0.70, 0.24,
                     m_z, m_z.sub("z", "DMSO"), "z_DMSO")

    dec_x, dec_y, dec_w, dec_h = 5.28, 0.78, 1.26, 1.24
    art.add_trapezoid(f, "VAE decoder", dec_x, dec_y, dec_w, dec_h, False, art.WHITE, art.BLUE)
    art.label(f, "VAE decoder lbl", dec_x - 0.06, 2.06, dec_w + 0.12, 0.22, "VAE Decoder", 9.8, art.INK, True)

    for name, ink, lat_port, dec_mid, gcols in (
        ("Pathway", art.BLUE, centers["Pathway"], cy - 0.21, ("EEF5FC", "DFEEFA", "CFE6F7", "BEDCF4")),
        ("Residual", art.OCHRE, centers["Residual"], cy + 0.21, ("FFF5EA", "FDECD6", "FADFC0", "F7D2A8")),
    ):
        enc_mid = lat_port
        head = [(enc_x + 1.22, enc_mid + dy) for dy in (-0.044, 0.044)]
        art.connect_banks(f, shared, head, art.dense_edges(shared, head), "C0CCD8", 0.60)
        art.node_bank(f, name + " enc head", head, ink, radius)
        for hx, hy in head:
            art.line(f, (hx + radius, hy), (enc_x + enc_w, enc_mid), ink, 0.95)
        art.arrow(f, name + " to latent", (enc_x + enc_w, lat_port), (lat_x, lat_port), ink, 1.05)
        art.arrow(f, name + " to decoder", (4.96, lat_port), (dec_x, lat_port), ink, 1.05)

        src = [(dec_x + 0.16, dec_mid + dy) for dy in (-0.09, 0.0, 0.09)]
        genes = [(dec_x + 1.08, dec_mid + dy) for dy in (-0.14, -0.047, 0.047, 0.14)]
        if name == "Pathway":
            art.connect_banks(f, src, genes, [(0, 0), (0, 2), (1, 1), (1, 2), (2, 3)], "8EB0CC", 0.75)
        else:
            # Tiny_7M_BioC3 compact 128-unit residual MLP (2 inner nodes visually compact)
            inner = [(dec_x + 0.60, dec_mid + dy) for dy in (-0.075, 0.075)]
            art.connect_banks(f, src, inner, art.dense_edges(src, inner), "C8D1DC", 0.58)
            art.connect_banks(f, inner, genes, art.dense_edges(inner, genes), "C8D1DC", 0.58)
            art.node_bank(f, "Residual dec hidden", inner, ink, radius)
        art.node_bank(f, name + " dec src", src, ink, radius)
        for j, ((gx, gy), gc) in enumerate(zip(genes, gcols)):
            art.oval(f, f"{name} out {j}", gx, gy, 2 * radius, 2 * radius, gc, ink, 0.80)
        art.line(f, (dec_x + dec_w, dec_mid), (6.84, dec_mid), ink, 1.05)
        art.line(f, (6.84, dec_mid), (6.84, cy), ink, 1.05)

    art.junction(f, "VAE logit sum", 6.84, cy, 0.11, "+", art.INDIGO, art.INDIGO)
    art.arrow(f, "Logits to Q0", (6.95, cy), (7.36, cy), art.INDIGO, 1.15)

    q_x, q_y, q_w, q_h = 7.36, cy - 0.38, 1.06, 0.76
    art.add_matrix_grid(f, "Support Q0 matrix", q_x, q_y, q_w, q_h, art.SUPPORT_COLORS)
    m_q = art.Math(12.2, v30.INK_BLUE)
    art.add_omml_box(f, "Q0 symbol", q_x - 0.06, 0.64, q_w + 0.12, 0.30,
                     m_q, m_q.sub("Q", "0") + m_q.op(" > 0"), "Q₀ > 0")
    return q_x + q_w, cy


def build_fig1(export_png: bool = False) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    art.PAGE_W, art.PAGE_H = v30.W, v30.H
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(v30.W), Inches(v30.H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = art.rgb(art.WHITE)

    f = art.Figure(slide)
    q0_port = draw_panel_a_tiny7m(f)
    pi_port = v30.draw_panel_b(f)
    v30.draw_panel_c(f, q0_port, pi_port)
    assert_no_colloquial_vs(slide, "Fig. 1")

    out_pptx = OUT_DIR / "fig1_pertrake_architecture.pptx"
    prs.save(str(out_pptx))
    if export_png:
        export_png_powerpoint(out_pptx, OUT_DIR / "fig1_pertrake_architecture.png", v30.W, v30.H)
    print(f"[OK] Main Fig. 1 -> {out_pptx} ({len(slide.shapes)} shapes)")
    return out_pptx


# =============================================================================
# Main Fig. 2 — Tahoe-100M benchmark overview & data scaling
# =============================================================================
_FIG2_TASK_MAP = {
    "combo": "Combo",
    "new_line": "New line",
    "new_drug": "New drug",
    "double_new": "Double new",
    "new\nline": "New\nline",
    "new\ndrug": "New\ndrug",
    "double\nnew": "Double\nnew",
    "Δ Composite score (relative to baseline; green = absolute score)": "Δ Composite score (relative to Protocol Baseline)",
}


def build_fig2(export_png: bool = False) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f2.BOOTSTRAP = SRC_DATA / "cluster_bootstrap_pertrake.json"
    f2.SUMMARY = SRC_DATA / "locked_test_summary_pertrake.json"
    f2.ROOT = SRC_DATA

    data = f2.load_results()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(f2.SLIDE_W), Inches(f2.SLIDE_H)
    prs.core_properties.title = "PertRake | Figure 2"
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = f2.rgb(f2.WHITE)

    f2.panel_a(slide)
    f2.panel_b(slide, data)
    f2.panel_c(slide, data)
    f2.panel_d(slide)

    pr_scores = {f"{data['pertrake', t, 'composite'].point:.1f}" for t in f2.TASKS}
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        raw = sh.text_frame.text.strip()
        if raw in _FIG2_TASK_MAP:
            sh.text_frame.paragraphs[0].runs[0].text = _FIG2_TASK_MAP[raw]
        elif raw in pr_scores and sh.top.inches < 4.5 and sh.left.inches > 6.5:
            sh.left = Inches(sh.left.inches + 0.075)
            sh.width = Inches(sh.width.inches + 0.10)

    assert_no_colloquial_vs(slide, "Fig. 2")
    f2.check_safe_area(slide)
    out_pptx = OUT_DIR / "fig2_pertrake_benchmark.pptx"
    prs.save(str(out_pptx))
    if export_png:
        export_png_powerpoint(out_pptx, OUT_DIR / "fig2_pertrake_benchmark.png", f2.SLIDE_W, f2.SLIDE_H)
    print(f"[OK] Main Fig. 2 -> {out_pptx} ({len(slide.shapes)} shapes)")
    return out_pptx


# =============================================================================
# Main Fig. 3 — Cross-line, dose-effect, residual & specificity analyses
# =============================================================================
def _build_fig3a_profiles_from_bootstrap(boot: dict, pr_lines: dict | None = None) -> dict:
    profiles = {}
    for task in ("new_line", "double_new"):
        profiles[task] = {"deg_log1p_rmse": {}, "swd": {}}
        models_block = boot["tasks"][task]["models"]
        for mkey, mval in models_block.items():
            per_line = mval.get("per_line", {})
            if not per_line:
                continue
            for met in ("deg_log1p_rmse", "swd"):
                profiles[task][met][mkey] = {
                    ln: float(per_line[ln]["metrics"][met])
                    for ln in f3.LINES
                    if ln in per_line and per_line[ln].get("metrics")
                }
        if pr_lines is not None and task in pr_lines:
            for met in ("deg_log1p_rmse", "swd"):
                if met in pr_lines[task]:
                    profiles[task][met]["pertrake"] = {
                        ln: float(pr_lines[task][met][ln]) for ln in f3.LINES
                    }
    return profiles


def build_fig3(export_png: bool = False) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    boot = load_json(SRC_DATA / "cluster_bootstrap_pertrake.json")
    pr_3a_path = SRC_DATA / "pertrake_fig3/fig3a_per_line_pertrake.json"
    pr_3a = load_json(pr_3a_path) if pr_3a_path.is_file() else None
    profiles = _build_fig3a_profiles_from_bootstrap(boot, pr_3a)
    strata = load_json(SRC_DATA / "pertrake_fig3/fig3b_dose_effect_strat.json")["by_regime"]
    summary = load_json(SRC_DATA / "pertrake_fig3/fig3c_v4_4tasks_summary.json")["tasks"]
    clouds = load_json(SRC_DATA / "pertrake_fig3/fig3c_v4_4tasks_scatters.json")["tasks"]
    drugs = load_json(SRC_DATA / "pertrake_fig3/fig3d_v4_ecdf_pds.json")["tasks"]

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(f3.WIDTH), Inches(f3.HEIGHT)
    prs.core_properties.title = "PertRake | Figure 3"
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = f3.rgb(f3.WHITE)
    slide.shapes.turbo_add_enabled = True

    f3.panel_a(slide, profiles)
    f3.panel_b(slide, strata)
    f3.panel_c(slide, summary, clouds)
    f3.panel_d(slide, drugs)
    assert_no_colloquial_vs(slide, "Fig. 3")
    f3.check_slide(slide)

    out_pptx = OUT_DIR / "fig3_pertrake_generalization.pptx"
    prs.save(str(out_pptx))
    if export_png:
        export_png_powerpoint(out_pptx, OUT_DIR / "fig3_pertrake_generalization.png", f3.WIDTH, f3.HEIGHT)
    print(f"[OK] Main Fig. 3 -> {out_pptx} ({len(slide.shapes)} shapes)")
    return out_pptx


# =============================================================================
# Main Fig. 4 — Ablations, count calibration & Stage-0 VAE comparison
# =============================================================================
def build_fig4(export_png: bool = False) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    a = load_json(SRC_DATA / "fig4a_cluster_bootstrap.json")
    b = load_json(SRC_DATA / "fig4b_full_4task_summary.json")
    c_base = load_json(SRC_DATA / "pertrake_fig4c_3x3.json")
    c_extra = load_json(SRC_DATA / "fig4c_all_baselines.json")
    d = load_json(SRC_DATA / "pertrake_new_figs/exp2_vae_bio_referee_summary.json")

    f4.ARMS_D = (
        f4.Style("bioc3", "PertRake VAE (n = 3)", f4.TEAL, f4.OVAL, f4.TEAL, bold=True),
        f4.Style("dense", "Dense VAE (n = 3)", f4.SLATE, f4.OVAL, f4.SLATE),
    )
    f4.TASK_LABELS = ("Combo", "New\nline", "New\ndrug", "Double\nnew")

    def _panel_d(c, data):
        c.start("d", 7.45, 7.24)
        f4.legend(c, f4.ARMS_D, 7.45, 13.17, 7.40, gap=0.40)
        rows = {}
        for style in f4.ARMS_D:
            arm_rows = [row for row in data["per_vae"] if row["arm"] == style.key]
            assert len(arm_rows) == 3, f"{style.key}: expected 3, got {len(arm_rows)}"
            rows[style.key] = arm_rows

        specs = (
            (7.45, 9.25, "Basal DMSO\ncSWD (↓)", ("basal_cswd",), (0.044, 0.052), (0.045, 0.048, 0.051)),
            (9.34, 11.14, "Basal NMF\nco-expr MAE (↓)", ("basal_nm_mae",), (0.041, 0.046), (0.042, 0.044, 0.046)),
            (11.23, 13.17, "Downstream\ncSWD (↓)", ("down_cswd_q1", "down_cswd_q5"), (0.058, 0.072), (0.060, 0.065, 0.070)),
        )
        for left, right, title, metrics, (lo, hi), ticks in specs:
            r = f4.Box(left + 0.47, 8.26, right - 0.02, 10.56)
            py = f4.scale(lo, hi, r.bottom, r.top)
            c.text(title, left, 7.72, right - left, 0.42, size=f4.HEADER, bold=True, color=f4.INK, align=f4.CENTER)
            f4.axes(c, r)
            for tick in ticks:
                c.strip_ticks.append(f4.ytick(c, r.left, py(tick), f4.number(tick, 3), 0.40, gap=0.070))
            paired = len(metrics) == 2
            gw = r.width / len(metrics)
            for gi, metric in enumerate(metrics):
                center = r.left + (gi + 0.5) * gw
                if paired:
                    c.text(("Q1", "Q5")[gi], center - 0.22, 10.63, 0.44, 0.22, align=f4.CENTER)
                for ai, style in enumerate(f4.ARMS_D):
                    xc = center + (ai - 0.5) * gw * (0.48 if paired else 0.52)
                    vals = [float(row[metric]) for row in rows[style.key]]
                    assert all(lo <= v <= hi for v in vals), f"{metric}|{style.key} outside [{lo},{hi}]: {vals}"
                    avg = mean(vals)
                    ym, ys = py(avg), [py(v) for v in vals]
                    hb = 0.128 if paired else 0.17
                    ident = f"{metric} | {style.key}"
                    c.line(xc - hb, ym, xc + hb, ym, style.color, 1.9, name=f"{ident} | mean {avg:.12g}")
                    for k, (row, value, y) in enumerate(zip(rows[style.key], vals, ys)):
                        x = xc + (k - 1) * 0.078
                        c.shape(x - 0.029, y - 0.029, 0.058, 0.058, f4.OVAL, style.color,
                                f"{ident} | {row.get('tag', k + 1)} | {value:.12g}", edge=f4.WHITE, edge_pt=0.45)
                    if not paired:
                        arm_name = ("PertRake\nVAE", "Dense\nVAE")[ai]
                        w = f4.text_width(arm_name, f4.BODY, style.bold) + 0.04
                        c.text(arm_name, xc - w / 2, 10.61, w, 0.38, bold=style.bold, color=style.color, align=f4.CENTER)
                        label = f4.number(avg, 4)
                        w = f4.text_width(label, f4.BODY, style.bold) + 0.035
                        h = 0.21
                        for top in (min(ys) - 0.10 - h, max(ys) + 0.10):
                            ink = c.ink(label, xc - w / 2, top, w, h, bold=style.bold, align=f4.CENTER)
                            if r.contains(ink) and not c.crowded_tick(ink):
                                c.text(label, xc - w / 2, top, w, h, bold=style.bold, color=style.color, align=f4.CENTER)
                                c.strip_means.append((label, ink))
                                break

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(f4.WIDTH), Inches(f4.HEIGHT)
    prs.core_properties.title = "PertRake | Figure 4"
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = f4.rgb(f4.WHITE)
    slide.shapes.turbo_add_enabled = True

    canvas = f4.Canvas(slide)
    _orig_text = canvas.text
    _tmap = {
        "combo (n = 1,322)": "Combo (n = 1,322)",
        "new_line (n = 5,762)": "New line (n = 5,762)",
        "new_drug (n = 5,562)": "New drug (n = 5,562)",
        "double_new (n = 984)": "Double new (n = 984)",
    }
    canvas.text = lambda val, *args, **kwargs: _orig_text(_tmap.get(str(val), val), *args, **kwargs)
    f4.panel_a(canvas, a)
    f4.panel_b(canvas, b)
    f4.panel_c(canvas, c_base, c_extra)
    _panel_d(canvas, d)
    canvas.verify()
    assert_no_colloquial_vs(slide, "Fig. 4")

    out_pptx = OUT_DIR / "fig4_pertrake_ablation.pptx"
    prs.save(str(out_pptx))
    if export_png:
        export_png_powerpoint(out_pptx, OUT_DIR / "fig4_pertrake_ablation.png", f4.WIDTH, f4.HEIGHT)
    print(f"[OK] Main Fig. 4 -> {out_pptx} ({len(slide.shapes)} shapes)")
    return out_pptx


# =============================================================================
# Main Fig. 6 — Biological fidelity & external dataset validation (read-only!)
# =============================================================================
def draw_panel_a_v19(slide, retrieval, scaffold):
    """Canonical model order (Protocol Baseline at row 3) + pastel tints + thin dark outlines + whiskers."""
    f6.letter(slide, "a", 0.20, 0.58)
    f6.title(slide, "MoA retrieval Macro-AP (↑)", 0.54, 6.12, 0.72, 10.5)

    records = retrieval["abs_ci"]
    null_ap = scaffold["scaffold_disjoint_min2"]["models"]["Permuted_Null"]["moa_macro_ap"]
    rows = (
        ("PertRake", "PertRake", f6.PERT, "A7DFD0", "1D7A6B"),
        ("Fingerprint-NN", "Fingerprint-NN", "fingerprint_nn", "BFDBFE", "2563EB"),
        ("Protocol Baseline", "Protocol_Baseline", f6.PB, "CBD5E1", "64748B"),
        ("CellFlow", "CellFlow", "cellflow", "E6C9B8", "8C4A27"),
        ("PRnet", "PRnet", "prnet", "FDE68A", "D97706"),
        ("STATE-ST", "STATE-ST", "state_st", "E2E8F0", "475569"),
        ("Permuted null", None, None, "CBD5E1", f6.SLATE),
    )

    left, right, top, bottom = 1.66, 5.53, 1.39, 3.37
    px = f6.scale(0.00, 0.195, left, right)
    step = (bottom - top) / len(rows)
    for tick in (0.00, 0.05, 0.10, 0.15):
        x = px(tick)
        f6.line(slide, x, top, x, bottom, f6.GRID, 0.50)
        f6.line(slide, x, bottom, x, bottom + 0.04, f6.SLATE, 0.65)
        f6.text(slide, f6.decimal(tick, 2), x - 0.23, bottom + 0.055, 0.46, 0.20,
                size=10, color=f6.SLATE, align=f6.CENTER)
    f6.line(slide, left, bottom, right, bottom, f6.SLATE, 0.65)

    measured = records["Real_Ceiling"]["macro_ap"]
    mx = px(measured)
    f6.text(slide, f"Measured ({measured:.3f})", mx - 0.77, 1.12, 1.54, 0.21,
            size=10, color=f6.TEXT, align=f6.CENTER)
    f6.line(slide, mx, 1.36, mx, bottom, f6.TEXT, 1.05, dashed=True)

    # Subtle separator dashed line above Permuted null
    sep_y = top + 6 * step
    f6.line(slide, left, sep_y, 5.62, sep_y, f6.GRID, 0.75, dashed=True)

    for i, (label, record_key, model_key, fill_hex, dark_hex) in enumerate(rows):
        y = top + (i + 0.5) * step
        is_pert = model_key == f6.PERT
        if record_key is None:
            value = null_ap
            f6.text(slide, label, 0.23, y - 0.105, 1.32, 0.21, size=10, bold=False, color=f6.TEXT, align=f6.RIGHT)
            f6.box(slide, left, y - 0.078, px(value) - left, 0.156, fill_hex, dark_hex, weight=0.60)
        else:
            rec = records[record_key]
            value = rec["macro_ap"]
            f6.text(slide, label, 0.23, y - 0.105, 1.32, 0.21, size=10,
                    bold=is_pert, color="1D7A6B" if is_pert else f6.TEXT, align=f6.RIGHT)
            f6.box(slide, left, y - 0.078, px(value) - left, 0.156, fill_hex, dark_hex, weight=0.65)
            lo, hi = px(rec["ci_lo"]), px(rec["ci_hi"])
            f6.line(slide, lo, y, hi, y, dark_hex, 1.0)
            for x_end in (lo, hi):
                f6.line(slide, x_end, y - 0.043, x_end, y + 0.043, dark_hex, 1.0)

        f6.text(slide, f6.decimal(value, 3), 5.65, y - 0.105, 0.47, 0.21,
                size=10, bold=is_pert, color="1D7A6B" if is_pert else f6.TEXT, align=f6.RIGHT)


def draw_panel_c_titlecase(slide, tasks):
    """Panel c with Title Case task labels (Combo, New line, New drug, Double new)."""
    f6.TASKS = {"combo": "Combo", "new_line": "New line", "new_drug": "New drug", "double_new": "Double new"}
    f6.panel_c(slide, tasks)


def draw_panel_e_with_unit(slide, kb):
    """Panel e with verified exact unit 'Target-pathway MAE (z-score ↓)'."""
    f6.letter(slide, "e", 9.02, 4.14)
    top, bottom = 4.90, 6.86
    keys = (
        (f6.PERT, "pertrake_3seed"),
        ("fingerprint_nn", "fingerprint_nn"),
        (f6.PB, "protocol_baseline"),
        ("cellflow", "cellflow"),
        ("prnet", "prnet"),
        ("state_st", "state_st_6k"),
    )
    facets = (
        ("drug_target_r", "Target-pathway r (↑)", 9.52, 11.08, (-0.05, 0.92), (0.0, 0.2, 0.4, 0.6, 0.8), 1),
        ("drug_target_mae", "Target-pathway MAE (z-score ↓)", 11.56, 13.06, (0.0, 4.65), (0, 1, 2, 3, 4), 0),
    )
    for field, flabel, left, right, domain, ticks, ydigits in facets:
        if field == "drug_target_mae":
            f6.title(slide, flabel, left - 0.46, right + 0.30, 4.50, 9.3)
        else:
            f6.title(slide, flabel, left - 0.18, right + 0.08, 4.50, 9.5)
        py = f6.y_axis(slide, left, right, top, bottom, domain, ticks, digits=ydigits, zero=(domain[0] < 0))
        zero = py(0)
        cx = (left + right) / 2
        for j, (mkey, dkey) in enumerate(keys):
            rec = kb["opentargets_target_reactome"][dkey][field]
            val = rec["mean"]
            lo, hi = rec["ci95"]
            x = cx + (j - 2.5) * 0.215
            y = py(val)
            f6.box(slide, x - 0.075, min(y, zero), 0.150, abs(y - zero), f6.MODELS[mkey].tint)
            col = "475569" if mkey == "state_st" else f6.MODELS[mkey].color
            f6.draw_ci_bar(slide, x, py(hi), py(lo), col, cap=0.028, weight=0.95)
            f6.model_mark(slide, mkey, x, y, 0.074 if mkey == f6.PERT else 0.060)
            if mkey == f6.PERT:
                f6.text(slide, f6.decimal(val, 2), x - 0.18, py(hi) - 0.21, 0.36, 0.18,
                        size=9, bold=True, color=f6.TEAL, align=f6.CENTER)

_FIG6_EXT_ORDER = ("pertrake", "fingerprint", "protocol", "cellflow", "prnet", "state_st", "perturbnet", "chemcpa")
_FIG6_EXT_KEYS = {
    "pertrake": f6.PERT,
    "fingerprint": "fingerprint_nn",
    "protocol": f6.PB,
    "cellflow": "cellflow",
    "prnet": "prnet",
    "state_st": "state_st",
    "perturbnet": "perturbnet_morgan",
    "chemcpa": "chemcpa",
}
_FIG6_EXT_HEX = {
    "pertrake": "1D7A6B",
    "fingerprint": "2563EB",
    "protocol": "64748B",
    "cellflow": "8C4A27",
    "prnet": "D97706",
    "state_st": "475569",
    "perturbnet": "7C3AED",
    "chemcpa": "E11D48",
}


def _draw_panels_fgh_readonly(slide, vals: pd.DataFrame) -> float:
    axis = {
        "swd": ((0.20, 0.70), np.array([0.20, 0.35, 0.50, 0.65])),
        "deg_rmse": ((0.40, 1.35), np.array([0.40, 0.70, 1.00, 1.30])),
        "spec_r": ((-0.20, 0.40), np.array([-0.20, 0.00, 0.20, 0.40])),
        "pds": ((0.40, 1.05), np.array([0.40, 0.60, 0.80, 1.00])),
    }
    dataset_info = [
        ("f", "sciplex", "sci-Plex3  (New drug)", 8),
        ("g", "op3", "OP3  (New drug)", 8),
        ("h", "mixseq", "MIX-Seq  (New line)", 6),
    ]
    pitch = 0.255
    y_cur = 8.02
    for label_ch, ds, heading, n_expected in dataset_info:
        present = set(vals.loc[vals.dataset.eq(ds), "model"])
        panel_order = [k for k in _FIG6_EXT_ORDER if k in present]
        assert len(panel_order) == n_expected, f"{ds}: expected {n_expected}, got {panel_order}"
        f6.letter(slide, label_ch, 0.20, y_cur)
        f6.text(slide, heading, 0.60, y_cur + 0.025, 3.8, 0.22, 12.0, True, f6.INK)
        f6.text(slide, "3 × 3 seeds", 10.0, y_cur + 0.025, 2.91, 0.22, 9.5, color=f6.SLATE, align=f6.RIGHT)

        top = y_cur + 0.64
        bottom = top + len(panel_order) * pitch
        for i, k in enumerate(panel_order):
            cy = top + (i + 0.5) * pitch
            s = f6.MODELS[_FIG6_EXT_KEYS[k]]
            if i % 2:
                f6.box(slide, 0.24, cy - pitch / 2, 12.85, pitch, f6.BAND)
            f6.text(slide, s.name, 0.16, cy - 0.095, 1.44, 0.19, 9.0, k == "pertrake", _FIG6_EXT_HEX[k], align=f6.RIGHT)

        target = "Line" if ds == "mixseq" else "Drug"
        for col, (metric, title) in enumerate(zip(
            ("swd", "deg_rmse", "spec_r", "pds"),
            ("Single-cell SWD (↓)", "DEG RMSE (↓)", f"{target} Spec r (↑)", f"{target} PDS (↑)"),
        )):
            left = 1.81 + col * 2.85
            right = left + 1.90
            f6.text(slide, title, left - 0.10, y_cur + 0.31, 2.59, 0.22, 10.0, True, f6.INK, align=f6.CENTER)
            domain, ticks = axis[metric]
            px = f6.x_axis(slide, left, right, top, bottom, domain, ticks, digits=2)
            for i, k in enumerate(panel_order):
                cy = top + (i + 0.5) * pitch
                rec = vals[(vals.dataset == ds) & (vals.model == k) & (vals.metric == metric)]
                val_txt = "—"
                if len(rec):
                    r = rec.iloc[0]
                    if np.isfinite(r.ci_low) and np.isfinite(r.ci_high):
                        f6.line(slide, px(max(domain[0], float(r.ci_low))), cy, px(min(domain[1], float(r.ci_high))), cy, "94A3B8", 0.90)
                    if np.isfinite(r.seed_sd) and float(r.seed_sd) > 0:
                        f6.line(slide, px(max(domain[0], float(r.value - r.seed_sd))), cy,
                                px(min(domain[1], float(r.value + r.seed_sd))), cy, _FIG6_EXT_HEX[k], 1.9)
                    f6.model_mark(slide, _FIG6_EXT_KEYS[k], px(float(r.value)), cy, 0.072)
                    val_txt = f"{r.value:.3f}"
                f6.text(slide, val_txt, right + 0.05, cy - 0.095, 0.57, 0.19, 8.8, k == "pertrake", align=f6.RIGHT)
        y_cur = bottom + 0.58
    return y_cur - 0.08


def build_fig6(export_png: bool = False) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all4 = load_json(SRC_DATA / "pertrake_fig5/fig5_all4tasks_tf_hm_dose.json")
    cc = load_json(SRC_DATA / "pertrake_fig5/fig6b_seed_summary.json")
    kb = load_json(SRC_DATA / "pertrake_fig5/fig5e_opentargets_reactome.json")
    crossline = load_json(SRC_DATA / "pertrake_fig5/fig6d_crossline_clustered.json")
    retrieval = load_json(SRC_DATA / "pertrake_new_figs/fig6a_moa_retrieval_ci.json")
    scaffold = load_json(SRC_DATA / "extended_data/ed8c_scaffold_disjoint_retrieval.json")["exp3_scaffold"]
    ext_vals = pd.read_csv(SRC_DATA / "fig6_external_3x3/fig6fgh_task_metrics.csv")

    prs = Presentation()
    prs.slide_width = Inches(f6.WIDTH)
    prs.core_properties.title = "PertRake | Figure 6"
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = f6.rgb(f6.WHITE)
    slide.shapes.turbo_add_enabled = True

    f6.legend(slide)
    draw_panel_a_v19(slide, retrieval, scaffold)
    f6.panel_b(slide, cc)
    draw_panel_c_titlecase(slide, all4["tasks"])
    f6.panel_d(slide, crossline)
    draw_panel_e_with_unit(slide, kb)
    total_h = _draw_panels_fgh_readonly(slide, ext_vals)
    prs.slide_height = Inches(total_h)
    assert_no_colloquial_vs(slide, "Fig. 6")

    out_pptx = OUT_DIR / "fig6_pertrake_bio.pptx"
    prs.save(str(out_pptx))
    if export_png:
        export_png_powerpoint(out_pptx, OUT_DIR / "fig6_pertrake_bio.png", f6.WIDTH, total_h)
    print(f"[OK] Main Fig. 6 -> {out_pptx} ({len(slide.shapes)} shapes, H={total_h:.2f} in)")
    return out_pptx


# =============================================================================
# Main Fig. 7 — Mechanistic cross-line case studies
# =============================================================================
def _fig7_draw_panel_a(slide, data_a):
    """Panel a: Unseen-line drug cohort with shared axes + marginal histograms (NO panel title)."""
    f7.letter(slide, "a", 0.18, 0.52)
    left, right, top, bottom = 0.90, 5.94, 1.38, 4.30

    x_dom = (0.82, 2.52)
    y_dom = (-0.08, 0.80)
    px = f7.scale(*x_dom, left, right)
    py = f7.scale(*y_dom, bottom, top)

    for t in (0.0, 0.2, 0.4, 0.6, 0.8):
        y = py(t)
        is_z = (t == 0.0)
        f7.line(slide, left, y, right, y, f7.SLATE if is_z else f7.GRID, 0.75 if is_z else 0.5, dashed=is_z)
        f7.line(slide, left - 0.04, y, left, y, f7.SLATE, 0.55)
        f7.text(slide, f7.dec(t, 1), left - 0.44, y - 0.10, 0.36, 0.20, size=8.8, color=f7.SLATE, align=f7.RIGHT)
    for t in (1.0, 1.4, 1.8, 2.2):
        x = px(t)
        f7.line(slide, x, top, x, bottom, f7.GRID, 0.5)
        f7.line(slide, x, bottom, x, bottom + 0.04, f7.SLATE, 0.55)
        f7.text(slide, f7.dec(t, 1), x - 0.18, bottom + 0.06, 0.36, 0.18, size=8.8, color=f7.SLATE, align=f7.CENTER)
    f7.line(slide, left, top, left, bottom, f7.SLATE, 0.7)
    f7.line(slide, left, bottom, right, bottom, f7.SLATE, 0.7)

    f7.text(slide, "Cross-line Hallmark divergence (SD)", left - 0.14, bottom + 0.27,
            right - left + 0.32, 0.20, size=9.1, bold=False, color=f7.INK, align=f7.CENTER)
    f7.text(slide, "Cross-line residual r (↑)", 0.18, top, 0.26, bottom - top,
            size=9.5, bold=False, color=f7.INK, align=f7.CENTER, vertical=True)

    import numpy as np
    drugs = data_a["ot_drugs"]
    xs = np.array([d["gt_div"] for d in drugs])
    ys = np.array([d["res_r_pr"] for d in drugs])

    h_counts, h_edges = np.histogram(xs, bins=18, range=x_dom)
    h_max = max(int(h_counts.max()), 1)
    m_top, m_bot = 0.88, 1.32
    for cnt, e0, e1 in zip(h_counts, h_edges[:-1], h_edges[1:]):
        if cnt == 0:
            continue
        bh = (cnt / h_max) * (m_bot - m_top)
        bx0, bx1 = px(e0), px(e1)
        f7.box(slide, bx0 + 0.012, m_bot - bh, max(bx1 - bx0 - 0.024, 0.018), bh, "CBD5E1", edge=None)

    v_counts, v_edges = np.histogram(ys, bins=16, range=y_dom)
    v_max = max(int(v_counts.max()), 1)
    m_left, m_right = right + 0.05, 6.40
    for cnt, e0, e1 in zip(v_counts, v_edges[:-1], v_edges[1:]):
        if cnt == 0:
            continue
        bw = (cnt / v_max) * (m_right - m_left)
        by0, by1 = py(e1), py(e0)
        f7.box(slide, m_left, by0 + 0.012, bw, max(by1 - by0 - 0.024, 0.02), "CBD5E1", edge=None)

    focus_spec = {
        "Idarubicin (hydrochloride)": (f7.NAVY_SLATE, "Idarubicin", (4.90, 1.46), 1.12, f7.CENTER, "bottom"),
        "Ixazomib citrate": (f7.AMBER, "Ixazomib citrate", (1.81, 1.48), 1.42, f7.RIGHT, "right"),
        "Trametinib": (f7.BLUE, "Trametinib", (1.57, 1.90), 1.16, f7.RIGHT, "right"),
        "palbociclib": (f7.PURPLE, "Palbociclib", (4.06, 1.91), 0.98, f7.LEFT, "left"),
    }
    focus_items = {}
    for d in drugs:
        dr = d["drug"]
        if dr in focus_spec:
            focus_items[dr] = d
            continue
        cx, cy = px(d["gt_div"]), py(d["res_r_pr"])
        if left <= cx <= right and top <= cy <= bottom:
            f7.mark(slide, cx, cy, f7.CIRCLE, "94A3B8", 0.064, edge=f7.WHITE, edge_pt=0.35, opacity=58)

    for dr, (clr, short_nm, (lx, ly), tw, aln, side) in focus_spec.items():
        d = focus_items[dr]
        lbl = f"#{d['div_rank']} {short_nm}"
        cx, cy = px(d["gt_div"]), py(d["res_r_pr"])
        is_ref = (dr == "Idarubicin (hydrochloride)")
        if is_ref:
            f7.mark(slide, cx, cy, f7.CIRCLE, f7.WHITE, 0.112, edge=clr, edge_pt=1.35)
        else:
            f7.mark(slide, cx, cy, f7.CIRCLE, clr, 0.122, edge=f7.WHITE, edge_pt=0.95)
        if side == "right":
            x_start, y_start = lx + tw + 0.02, ly + 0.10
            dx_end = -0.062 if cx > x_start else 0.062
            f7.line(slide, x_start, y_start, cx + dx_end, cy, clr, 0.80)
        elif side == "left":
            x_start, y_start = lx - 0.02, ly + 0.10
            dx_end = 0.062 if cx < x_start else -0.062
            f7.line(slide, x_start, y_start, cx + dx_end, cy, clr, 0.80)
        else:
            f7.line(slide, cx, ly + 0.21, cx, cy - 0.062, clr, 0.80)
        f7.text(slide, lbl, lx, ly, tw, 0.20, size=8.4, bold=(not is_ref), color=clr, align=aln)


def _fig7_draw_panel_b(slide, data_b):
    """Panel b: Palbociclib RB-E2F (5 uM) + 2D dG1/dG2M phase shift with pastel CellFlow background layer."""
    f7.letter(slide, "b", 6.62, 0.52)

    # b-Left: RB-E2F (5 uM) across 6 unseen cell lines
    l_left, l_right, top, bottom = 7.72, 9.74, 1.24, 4.30
    f7.title(slide, "RB–E2F program (5 µM)", l_left, l_right, 0.80, 9.6, color=f7.TEXT)

    rows = sorted(data_b["palbociclib_rbe2f"]["by_line"], key=lambda r: r["real"][2])
    x_dom = (-0.50, 0.08)
    px = f7.scale(*x_dom, l_left, l_right)
    row_h = (bottom - top) / len(rows)

    for i, r in enumerate(rows):
        y0 = top + i * row_h
        if i % 2:
            f7.box(slide, 6.72, y0, l_right - 6.72, row_h, f7.BAND)
        f7.text(slide, r["line"], 6.72, y0 + row_h / 2 - 0.10, 0.92, 0.20,
                size=9.2, bold=True, color=f7.INK, align=f7.RIGHT)

    for t in (-0.4, -0.2, 0.0):
        x = px(t)
        is_z = (t == 0.0)
        f7.line(slide, x, top, x, bottom, f7.SLATE if is_z else f7.GRID, 0.75 if is_z else 0.5, dashed=is_z)
        f7.line(slide, x, bottom, x, bottom + 0.04, f7.SLATE, 0.55)
        f7.text(slide, f7.dec(t, 1), x - 0.18, bottom + 0.06, 0.36, 0.18, size=8.8, color=f7.SLATE, align=f7.CENTER)
    f7.line(slide, l_left, bottom, l_right, bottom, f7.SLATE, 0.7)
    f7.text(slide, "RB–E2F Δ (log1p CP10K)", l_left - 0.16, bottom + 0.27,
            l_right - l_left + 0.34, 0.20, size=9.5, color=f7.INK, align=f7.CENTER)

    tdm_val = rows[0]["tdm"][2]
    tx = px(tdm_val)
    f7.line(slide, tx, top, tx, bottom, f7.SLATE, 1.15, dashed=True)
    f7.text(slide, f"TDM ({f7.dec(tdm_val, 2)})", tx - 0.44, top - 0.19, 0.88, 0.17,
            size=8.0, bold=True, color=f7.SLATE, align=f7.CENTER)

    for i, r in enumerate(rows):
        yc = top + (i + 0.5) * row_h
        xr, xp, xc = px(r["real"][2]), px(r["pr"][2]), px(r["cf"][2])
        f7.line(slide, xr, yc, xp, yc, f7.TEAL, 1.65)
        f7.mark(slide, xc, yc, f7.SQUARE, f7.CF_BROWN, 0.088, edge=f7.WHITE, edge_pt=0.55)
        f7.mark(slide, xr, yc, f7.CIRCLE, f7.INK, 0.098, edge=f7.WHITE, edge_pt=0.60)
        f7.mark(slide, xp, yc, f7.CIRCLE, f7.TEAL, 0.098, edge=f7.WHITE, edge_pt=0.60)

    # b-Right: 2D dG1 / dG2M Four-Quadrant Phase Enrichment (5 uM)
    r_left, r_right = 10.42, 13.06
    f7.title(slide, "Palbociclib & Ixazomib phase (5 µM)", r_left - 0.16, r_right + 0.18, 0.80, 9.5, color=f7.TEXT)

    gx_dom = (-34.0, 24.0)
    gy_dom = (-25.0, 44.0)
    gpx = f7.scale(*gx_dom, r_left, r_right)
    gpy = f7.scale(*gy_dom, bottom, top)

    for t in (-20, -10, 0, 10, 20, 30, 40):
        y = gpy(t)
        is_z = (t == 0)
        f7.line(slide, r_left, y, r_right, y, f7.SLATE if is_z else f7.GRID, 0.85 if is_z else 0.5, dashed=is_z)
        f7.line(slide, r_left - 0.04, y, r_left, y, f7.SLATE, 0.55)
        f7.text(slide, f7.dec(t, 0), r_left - 0.38, y - 0.10, 0.31, 0.20, size=8.6, color=f7.SLATE, align=f7.RIGHT)
    for t in (-30, -20, -10, 0, 10, 20):
        x = gpx(t)
        is_z = (t == 0)
        f7.line(slide, x, top, x, bottom, f7.SLATE if is_z else f7.GRID, 0.85 if is_z else 0.5, dashed=is_z)
        f7.line(slide, x, bottom, x, bottom + 0.04, f7.SLATE, 0.55)
        f7.text(slide, f7.dec(t, 0), x - 0.18, bottom + 0.06, 0.36, 0.18, size=8.6, color=f7.SLATE, align=f7.CENTER)
    f7.line(slide, r_left, top, r_left, bottom, f7.SLATE, 0.7)
    f7.line(slide, r_left, bottom, r_right, bottom, f7.SLATE, 0.7)

    f7.text(slide, "ΔG1 proportion (pp)", r_left, bottom + 0.27, r_right - r_left, 0.20, size=9.5, color=f7.INK, align=f7.CENTER)
    f7.text(slide, "ΔG2M proportion (pp)", 9.86, top, 0.24, bottom - top, size=9.5, color=f7.INK, align=f7.CENTER, vertical=True)

    # Layer 1 (background): Soft pastel CellFlow squares + light pastel connectors
    cf_styles = (
        ("cell_cycle_ixazomib_citrate", "FED7AA", "EA580C", "FDBA74"),
        ("cell_cycle_palbociclib", "DDD6FE", "8B5CF6", "C4B5FD"),
    )
    for dr_key, fill_hex, edge_hex, line_hex in cf_styles:
        for p in data_b[dr_key]["points"]:
            if abs(p["dose"] - 5.0) < 1e-6:
                ox, oy = gpx(p["real_dg1"]), gpy(p["real_dg2m"])
                cx, cy = gpx(p["cf_dg1"]), gpy(p["cf_dg2m"])
                f7.line(slide, ox, oy, cx, cy, line_hex, 0.75)
                f7.mark(slide, cx, cy, f7.SQUARE, fill_hex, 0.076, edge=edge_hex, edge_pt=0.80)

    # Layer 2 (foreground): Obs (filled) & PertRake (open) circles + connectors
    for dr_key, clr in (("cell_cycle_ixazomib_citrate", f7.AMBER), ("cell_cycle_palbociclib", f7.PURPLE)):
        pts = [p for p in data_b[dr_key]["points"] if abs(p["dose"] - 5.0) < 1e-6]
        for p in pts:
            ox, oy = gpx(p["real_dg1"]), gpy(p["real_dg2m"])
            px_, py_ = gpx(p["pr_dg1"]), gpy(p["pr_dg2m"])
            is_err = (dr_key == "cell_cycle_palbociclib" and p["line"] == "NCI-H1792")
            if is_err:
                f7.line(slide, ox, oy, px_, py_, f7.TEXT, 1.25, dashed=True)
                f7.mark(slide, ox, oy, f7.CIRCLE, f7.PURPLE, 0.104, edge=f7.INK, edge_pt=1.0)
                f7.mark(slide, px_, py_, f7.CIRCLE, f7.WHITE, 0.098, edge=f7.PURPLE, edge_pt=1.45)
                f7.text(slide, "Palbo · NCI-H1792", ox - 1.24, oy + 0.07, 1.22, 0.18,
                        size=7.9, bold=True, color=f7.INK, align=f7.RIGHT)
            else:
                f7.line(slide, ox, oy, px_, py_, clr, 1.05)
                f7.mark(slide, ox, oy, f7.CIRCLE, clr, 0.092, edge=f7.WHITE, edge_pt=0.55)
                f7.mark(slide, px_, py_, f7.CIRCLE, f7.WHITE, 0.088, edge=clr, edge_pt=1.25)

    # Quadrant labels (clean sky above Ixazomib cluster)
    f7.text(slide, "G2M enrichment", 11.05, 1.25, 1.18, 0.18, size=8.4, bold=True, color=f7.AMBER, align=f7.LEFT)
    f7.text(slide, "G1 enrichment", r_right - 1.10, bottom - 0.42, 1.06, 0.18, size=8.4, bold=True, color=f7.PURPLE, align=f7.RIGHT)

    # Clean 3-item legend above plot
    ly = 1.095
    f7.mark(slide, 10.50, ly, f7.CIRCLE, f7.INK, 0.084, edge=None)
    f7.text(slide, "Obs", 10.58, ly - 0.09, 0.36, 0.18, size=8.8, color=f7.INK)
    f7.mark(slide, 11.08, ly, f7.CIRCLE, f7.WHITE, 0.084, edge=f7.INK, edge_pt=1.15)
    f7.text(slide, "PertRake", 11.16, ly - 0.09, 0.68, 0.18, size=8.8, color=f7.INK)
    f7.mark(slide, 11.96, ly, f7.SQUARE, "E2E8F0", 0.078, edge=f7.SLATE, edge_pt=0.90)
    f7.text(slide, "CellFlow", 12.05, ly - 0.09, 0.68, 0.18, size=8.8, color="475569")


def _fig7_draw_panel_c(slide, data_c):
    """Panel c: Trametinib MAPK genes + dMAE bars + single-cell dG1 scatter (NO panel title/clutter)."""
    f7.letter(slide, "c", 0.18, 5.00)
    top, bottom = 5.64, 8.94

    g_left, g_right = 1.06, 3.06
    f7.title(slide, "MAPK genes (5 µM)", g_left, g_right, 5.32, 9.5, color=f7.TEXT)

    genes = sorted(data_c["trametinib_5uM_genes"], key=lambda g: g["line_r_pr"], reverse=True)
    row_h = (bottom - top) / len(genes)

    gx_dom = (-1.28, 0.04)
    gpx = f7.scale(*gx_dom, g_left, g_right)

    b_left, b_right = 3.22, 4.14
    for i, g in enumerate(genes):
        y0 = top + i * row_h
        if i % 2:
            f7.box(slide, 0.22, y0, b_right - 0.22, row_h, f7.BAND)
        f7.text(slide, g["gene"], 0.24, y0 + 0.09, 0.74, 0.18, size=9.2, bold=True, color=f7.INK, align=f7.RIGHT)
        f7.text(slide, f"r = {g['line_r_pr']:.2f}", 0.24, y0 + 0.27, 0.74, 0.16, size=8.0, color=f7.SLATE, align=f7.RIGHT)

    for t in (-1.2, -0.8, -0.4, 0.0):
        x = gpx(t)
        is_z = (t == 0.0)
        f7.line(slide, x, top, x, bottom, f7.SLATE if is_z else f7.GRID, 0.75 if is_z else 0.5, dashed=is_z)
        f7.line(slide, x, bottom, x, bottom + 0.04, f7.SLATE, 0.55)
        f7.text(slide, f7.dec(t, 1), x - 0.18, bottom + 0.06, 0.36, 0.18, size=8.6, color=f7.SLATE, align=f7.CENTER)
    f7.line(slide, g_left, bottom, g_right, bottom, f7.SLATE, 0.7)
    f7.text(slide, "Gene Δ (log1p CP10K)", g_left - 0.16, bottom + 0.27,
            g_right - g_left + 0.34, 0.20, size=9.4, color=f7.INK, align=f7.CENTER)

    for i, g in enumerate(genes):
        y0 = top + i * row_h
        tx = gpx(g["tdm_const"])
        f7.line(slide, tx, y0 + 0.05, tx, y0 + row_h - 0.05, f7.SLATE, 1.1, dashed=True)
        n_l = len(g["real"])
        for j in range(n_l):
            yj = y0 + 0.08 + (j + 0.5) * (row_h - 0.16) / n_l
            xr, xp = gpx(g["real"][j]), gpx(g["pr"][j])
            f7.line(slide, xr, yj, xp, yj, f7.TEAL, 1.05)
            f7.mark(slide, xr, yj, f7.CIRCLE, f7.INK, 0.058, edge=f7.WHITE, edge_pt=0.35)
            f7.mark(slide, xp, yj, f7.CIRCLE, f7.TEAL, 0.058, edge=f7.WHITE, edge_pt=0.35)

    # c-Mid: dMAE (TDM - PertRake)
    f7.title(slide, "ΔMAE (TDM−PertRake)", b_left - 0.14, b_right + 0.30, 5.32, 8.6, color=f7.TEXT)
    bx_dom = (-0.04, 0.23)
    bpx = f7.scale(*bx_dom, b_left, b_right)
    for t in (0.0, 0.1):
        x = bpx(t)
        is_z = (t == 0.0)
        f7.line(slide, x, top, x, bottom, f7.SLATE if is_z else f7.GRID, 0.8 if is_z else 0.5, dashed=is_z)
        f7.line(slide, x, bottom, x, bottom + 0.04, f7.SLATE, 0.55)
        f7.text(slide, f7.dec(t, 1), x - 0.14, bottom + 0.06, 0.28, 0.18, size=8.4, color=f7.SLATE, align=f7.CENTER)
    f7.line(slide, b_left, bottom, b_right, bottom, f7.SLATE, 0.7)
    f7.text(slide, "MAE drop (log1p)", b_left - 0.14, bottom + 0.27,
            b_right - b_left + 0.28, 0.20, size=8.8, color=f7.INK, align=f7.CENTER)

    zx = bpx(0.0)
    for i, g in enumerate(genes):
        yc = top + (i + 0.5) * row_h
        dm = g["delta_mae_tdm_minus_pr"]
        bh = 0.20
        if dm >= 0:
            x1 = bpx(dm)
            f7.box(slide, zx, yc - bh / 2, x1 - zx, bh, f7.TEAL, edge=None)
            f7.text(slide, f7.dec(dm, 2, signed=True), x1 + 0.03, yc - 0.09, 0.42, 0.18,
                    size=7.8, bold=True, color=f7.TEAL, align=f7.LEFT)
        else:
            x0 = bpx(dm)
            f7.box(slide, x0, yc - bh / 2, zx - x0, bh, f7.SLATE, edge=None, opacity=85)
            f7.text(slide, f7.dec(dm, 2, signed=True), zx + 0.04, yc - 0.09, 0.42, 0.18,
                    size=7.8, bold=False, color=f7.SLATE, align=f7.LEFT)

    # c-Right: Trametinib single-cell dG1
    s_left, s_right = 4.68, 6.32
    s_top, s_bot = 6.08, 8.94
    f7.title(slide, "Trametinib ΔG1", s_left - 0.06, s_right + 0.04, 5.30, 9.5, color=f7.TEXT)

    dose_colors = {0.05: f7.BLUE_LIGHT, 0.5: f7.BLUE_MID, 5.0: f7.BLUE}
    dx = s_left + 0.02
    for ds_val, ds_lbl in ((0.05, "0.05"), (0.5, "0.5"), (5.0, "5 µM")):
        f7.mark(slide, dx + 0.04, 5.66, f7.CIRCLE, dose_colors[ds_val], 0.075, edge=f7.WHITE, edge_pt=0.45)
        w_lbl = 0.46 if ds_val == 5.0 else 0.34
        f7.text(slide, ds_lbl, dx + 0.10, 5.57, w_lbl, 0.18, size=8.0, color=f7.SLATE)
        dx += w_lbl + 0.16

    s_dom = (-14.0, 22.0)
    spx = f7.scale(*s_dom, s_left, s_right)
    spy = f7.scale(*s_dom, s_bot, s_top)

    for t in (-10, 0, 10, 20):
        x = spx(t)
        y = spy(t)
        is_z = (t == 0)
        f7.line(slide, s_left, y, s_right, y, f7.SLATE if is_z else f7.GRID, 0.7 if is_z else 0.5, dashed=is_z)
        f7.line(slide, x, s_top, x, s_bot, f7.SLATE if is_z else f7.GRID, 0.7 if is_z else 0.5, dashed=is_z)
        f7.line(slide, s_left - 0.04, y, s_left, y, f7.SLATE, 0.55)
        f7.line(slide, x, s_bot, x, s_bot + 0.04, f7.SLATE, 0.55)
        f7.text(slide, f7.dec(t, 0), s_left - 0.36, y - 0.09, 0.29, 0.18, size=8.4, color=f7.SLATE, align=f7.RIGHT)
        f7.text(slide, f7.dec(t, 0), x - 0.15, s_bot + 0.06, 0.30, 0.18, size=8.4, color=f7.SLATE, align=f7.CENTER)
    f7.line(slide, spx(-13), spy(-13), spx(21), spy(21), f7.SLATE, 0.7, dashed=True)
    f7.line(slide, s_left, s_top, s_left, s_bot, f7.SLATE, 0.7)
    f7.line(slide, s_left, s_bot, s_right, s_bot, f7.SLATE, 0.7)

    f7.text(slide, "Pred ΔG1 (pp)", s_left, s_bot + 0.27, s_right - s_left, 0.20, size=9.2, color=f7.INK, align=f7.CENTER)
    f7.text(slide, "Obs ΔG1 (pp)", 4.18, s_top, 0.22, s_bot - s_top, size=9.2, color=f7.INK, align=f7.CENTER, vertical=True)

    pts_tr = data_c["cell_cycle_trametinib"]["points"]
    for p in pts_tr:
        cx, cy = spx(p["pr_dg1"]), spy(p["real_dg1"])
        is_err = (p["line"] == "NCI-H1792" and abs(p["dose"] - 5.0) < 1e-6)
        if is_err:
            f7.mark(slide, cx, cy, f7.CIRCLE, f7.BLUE, 0.102, edge=f7.INK, edge_pt=1.25)
        else:
            f7.mark(slide, cx, cy, f7.CIRCLE, dose_colors[p["dose"]], 0.090 if p["dose"] == 5.0 else 0.075,
                    edge=f7.WHITE, edge_pt=0.55)

    err_pt = next(p for p in pts_tr if p["line"] == "NCI-H1792" and abs(p["dose"] - 5.0) < 1e-6)
    f7.text(slide, "NCI-H1792", spx(err_pt["pr_dg1"]) - 0.24, spy(err_pt["real_dg1"]) + 0.10, 0.80, 0.16,
            size=7.9, bold=True, color=f7.INK, align=f7.CENTER)


def _fig7_draw_panel_d(slide, data_d):
    """Panel d: 3 drugs x 3 programs equal-axis orthogonal specificity grid (NO panel title/clutter)."""
    f7.letter(slide, "d", 6.62, 5.00)
    grid_left, cell, hgap, vgap = 8.46, 1.00, 0.24, 0.16
    grid_right = grid_left + 3 * cell + 2 * hgap
    grid_top = 5.62
    grid_bot = grid_top + 3 * cell + 2 * vgap

    drugs = [
        ("Trametinib", "Trametinib", f7.BLUE),
        ("palbociclib", "Palbociclib", f7.PURPLE),
        ("Ixazomib citrate", "Ixazomib\ncitrate", f7.AMBER),
    ]
    progs = [
        ("MAPK_output", "MAPK output"),
        ("RB_E2F_CC", "RB–E2F"),
        ("UPR_Proteotox", "UPR stress"),
    ]
    for j, (_, plbl) in enumerate(progs):
        cx0 = grid_left + j * (cell + hgap)
        f7.title(slide, plbl, cx0 - 0.08, cx0 + cell + 0.08, 5.34, 9.3, color=f7.INK)

    f7.text(slide, "Observed Δ (log1p CP10K)", 7.76, grid_top - 0.10, 0.22, grid_bot - grid_top + 0.20,
            size=9.4, color=f7.INK, align=f7.CENTER, vertical=True)
    f7.text(slide, "Predicted Δ (log1p CP10K)", grid_left - 0.15, grid_bot + 0.27,
            grid_right - grid_left + 0.30, 0.20, size=9.4, color=f7.INK, align=f7.CENTER)

    dom = (-0.78, 1.42)
    ticks = (-0.5, 0.0, 0.5, 1.0)
    orth = data_d["orthogonal_3x3"]
    dose_alpha = {0.05: 38, 0.5: 70, 5.0: 100}

    for i, (dkey, dlbl, dclr) in enumerate(drugs):
        ry0 = grid_top + i * (cell + vgap)
        f7.box(slide, 6.72, ry0 + 0.24, 0.055, cell - 0.48, dclr)
        f7.text(slide, dlbl, 6.82, ry0 + cell / 2 - 0.18, 0.90, 0.36, size=9.2, bold=True, color=dclr, align=f7.LEFT)

        for j, (pkey, _) in enumerate(progs):
            cx0 = grid_left + j * (cell + hgap)
            is_diag = (i == j)
            rec = orth[dkey][pkey]
            f7.box(slide, cx0, ry0, cell, cell, f7.BAND if is_diag else f7.WHITE,
                   edge=dclr if is_diag else f7.BORDER_LIGHT, weight=1.45 if is_diag else 0.65)
            cpx = f7.scale(*dom, cx0 + 0.04, cx0 + cell - 0.04)
            cpy = f7.scale(*dom, ry0 + cell - 0.04, ry0 + 0.04)

            f7.line(slide, cx0 + 0.02, cpy(0.0), cx0 + cell - 0.02, cpy(0.0), f7.GRID, 0.55)
            f7.line(slide, cpx(0.0), ry0 + 0.02, cpx(0.0), ry0 + cell - 0.02, f7.GRID, 0.55)
            f7.line(slide, cpx(-0.74), cpy(-0.74), cpx(1.38), cpy(1.38), f7.SLATE, 0.60, dashed=True)

            if j == 0:
                for t in ticks:
                    y = cpy(t)
                    f7.line(slide, cx0 - 0.035, y, cx0, y, f7.SLATE, 0.5)
                    f7.text(slide, f7.dec(t, 1), cx0 - 0.36, y - 0.08, 0.30, 0.16, size=7.8, color=f7.SLATE, align=f7.RIGHT)
            if i == 2:
                for t in ticks:
                    x = cpx(t)
                    f7.line(slide, x, ry0 + cell, x, ry0 + cell + 0.035, f7.SLATE, 0.5)
                    f7.text(slide, f7.dec(t, 1), x - 0.14, ry0 + cell + 0.05, 0.28, 0.16, size=7.4, color=f7.SLATE, align=f7.CENTER)

            for pt in rec["points"]:
                px_, py_ = cpx(pt["pr"]), cpy(pt["real"])
                f7.mark(slide, px_, py_, f7.CIRCLE, dclr if is_diag else f7.SLATE,
                        0.068 if pt["dose"] == 5.0 else 0.054,
                        edge=f7.WHITE, edge_pt=0.35, opacity=dose_alpha[pt["dose"]])

            m5 = rec["mean_5uM_real"]
            r_val = rec["r_pr"]
            amp_txt = f7.dec(m5, 2, signed=True)
            r_txt = f"r={r_val:.2f}"
            if i == 2 and j == 2:
                f7.text(slide, amp_txt, cx0 + 0.34, ry0 + cell - 0.32, 0.60, 0.15,
                        size=8.3, bold=True, color=dclr, align=f7.RIGHT)
                f7.text(slide, r_txt, cx0 + 0.34, ry0 + cell - 0.18, 0.60, 0.14,
                        size=7.4, color=f7.SLATE, align=f7.RIGHT)
            else:
                f7.text(slide, amp_txt, cx0 + 0.06, ry0 + 0.05, 0.60, 0.15,
                        size=8.3 if is_diag else 7.9, bold=is_diag, color=dclr if is_diag else f7.TEXT, align=f7.LEFT)
                f7.text(slide, r_txt, cx0 + 0.06, ry0 + 0.19, 0.60, 0.14,
                        size=7.4, color=f7.MUTED, align=f7.LEFT)

    kx = grid_right + 0.18
    f7.text(slide, "Dose", kx, grid_top + 0.06, 0.90, 0.18, size=8.4, bold=True, color=f7.INK)
    for idx, (ds_lbl, op) in enumerate((("0.05 µM", 38), ("0.5 µM", 70), ("5.0 µM", 100))):
        yc = grid_top + 0.36 + idx * 0.24
        f7.mark(slide, kx + 0.07, yc, f7.CIRCLE, f7.INK, 0.072 if op == 100 else 0.060,
                edge=f7.WHITE, edge_pt=0.4, opacity=op)
        f7.text(slide, ds_lbl, kx + 0.16, yc - 0.09, 0.78, 0.18, size=8.0, color=f7.TEXT)

    by = grid_top + 1.30
    f7.box(slide, kx + 0.02, by, 0.16, 0.16, f7.BAND, edge=f7.INK, weight=1.35)
    f7.text(slide, "Primary\npathway\nreadout", kx + 0.24, by - 0.14, 0.80, 0.48, size=7.8, bold=True, color=f7.INK)

    by2 = grid_top + 1.98
    f7.line(slide, kx + 0.02, by2 + 0.08, kx + 0.22, by2 + 0.08, f7.SLATE, 0.85, dashed=True)
    f7.text(slide, "y = x", kx + 0.27, by2 - 0.01, 0.60, 0.18, size=8.0, color=f7.SLATE)


def build_fig7(export_png: bool = False) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_json(SRC_DATA / "pertrake_fig6/fig7_seed_cases.json")
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(f7.WIDTH), Inches(f7.HEIGHT)
    prs.core_properties.title = "PertRake | Figure 7"
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = f7.rgb(f7.WHITE)
    slide.shapes.turbo_add_enabled = True

    f7.draw_legend(slide)
    _fig7_draw_panel_a(slide, data["panel_6a"])
    _fig7_draw_panel_b(slide, data["panel_6b"])
    _fig7_draw_panel_c(slide, data["panel_6c"])
    _fig7_draw_panel_d(slide, data["panel_6d"])
    assert_no_colloquial_vs(slide, "Fig. 7")

    out_pptx = OUT_DIR / "fig7_pertrake_cases.pptx"
    prs.save(str(out_pptx))
    if export_png:
        export_png_powerpoint(out_pptx, OUT_DIR / "fig7_pertrake_cases.png", f7.WIDTH, f7.HEIGHT)
    print(f"[OK] Main Fig. 7 -> {out_pptx} ({len(slide.shapes)} shapes)")
    return out_pptx


BUILDERS = {
    "fig1": build_fig1,
    "fig2": build_fig2,
    "fig3": build_fig3,
    "fig4": build_fig4,
    "fig6": build_fig6,
    "fig7": build_fig7,
}


def main(argv=None) -> None:
    global SRC_DATA, OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-data", type=Path, default=FIG_ROOT / "source_data")
    ap.add_argument("--out-dir", type=Path, default=FIG_ROOT / "rendered")
    ap.add_argument("--only", nargs="+", choices=["all", *BUILDERS.keys()], default=["all"])
    ap.add_argument("--export-png", action="store_true", help="Export PNGs via Windows desktop PowerPoint COM")
    args = ap.parse_args(argv)
    SRC_DATA = args.source_data.resolve()
    OUT_DIR = args.out_dir.resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    targets = list(BUILDERS.keys()) if "all" in args.only else args.only
    for name in targets:
        BUILDERS[name](export_png=args.export_png)


if __name__ == "__main__":
    main()
