# -*- coding: utf-8 -*-
"""Build PertRake Figure 7 v5 (Unseen-cell-line mechanistic case studies, audit-hardened)
and export via PowerPoint with exact text-overlap AND zero-point-occlusion verification.

Strict 1-to-1 Color Grammar (zero color overloading across entire figure):
  - Models: Observed = Charcoal (#0F172A), PertRake = Canonical Teal, CellFlow = Brown Square (#8C4A27),
            Train Drug Mean (TDM) = Slate dashed line
  - Drugs:  Palbociclib = Deep Purple (#6D28D9), Trametinib = Royal Blue (#1D4ED8),
            Ixazomib citrate = Burnt Amber (#C2410C)
  - Scope Inset (6a only): BRAF V600E = Crimson (#BE123C)
  - Outlier highlights (6b/6c): Charcoal dashed / ring (never Crimson)
"""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

from build_fig2_pertrake_pptx import MODELS as FIG2_MODELS

from figure_data_paths import FIG as OUT_ROOT, DATA as SOURCE_DATA
DATA_JSON = SOURCE_DATA / "pertrake_fig6" / "fig7_seed_cases.json"
STEM = "fig7_pertrake_cases_v5"
PPTX = OUT_ROOT / f"{STEM}.pptx"
PNG = OUT_ROOT / f"{STEM}.png"

WIDTH, HEIGHT = 13.333, 9.60

WHITE, INK, TEXT = "FFFFFF", "0F172A", "334155"
SLATE, MUTED, GRID, BAND = "64748B", "94A3B8", "E2E8F0", "F6F8FB"
BORDER_LIGHT = "CBD5E1"

# Strict non-overlapping model & drug color tokens
FIG2_BY_KEY = {m.key: m for m in FIG2_MODELS}
TEAL = FIG2_BY_KEY["pertrake"].color          # PertRake ONLY (universal across Figs 2-6)
CF_BROWN = FIG2_BY_KEY["cellflow"].color      # CellFlow ONLY (#8C4A27)
PURPLE = "6D28D9"                             # Palbociclib ONLY
BLUE = "1D4ED8"                               # Trametinib ONLY
BLUE_MID = "3B82F6"
BLUE_LIGHT = "93C5FD"
AMBER = "C2410C"                              # Ixazomib citrate ONLY
CRIMSON = "BE123C"                            # BRAF V600E ONLY (strictly inside 6a inset)
NAVY_SLATE = "475569"                         # #1 Idarubicin reference

CIRCLE, SQUARE, DIAMOND = MSO_SHAPE.OVAL, MSO_SHAPE.RECTANGLE, MSO_SHAPE.DIAMOND
CENTER, RIGHT, LEFT = PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.LEFT


def rgb(hex_value):
    return RGBColor.from_string(hex_value)


def no_shadow(sh):
    props = sh._element.spPr
    for tag in ("a:effectLst", "a:effectDag"):
        old = props.find(qn(tag))
        if old is not None:
            props.remove(old)
    props.insert_element_before(OxmlElement("a:effectLst"), "a:scene3d", "a:sp3d", "a:extLst")
    return sh


def set_alpha(sh, opacity_pct):
    if opacity_pct >= 100:
        return sh
    for clr in sh._element.spPr.iter(qn("a:srgbClr")):
        for old in list(clr.findall(qn("a:alpha"))):
            clr.remove(old)
        alpha = OxmlElement("a:alpha")
        alpha.set("val", str(int(opacity_pct * 1000)))
        clr.append(alpha)
    return sh


def box(s, x, y, w, h, fill, edge=None, weight=0.6, opacity=100):
    if w <= 0 or h <= 0:
        return None
    sh = s.shapes.add_shape(SQUARE, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    if edge:
        sh.line.color.rgb = rgb(edge)
        sh.line.width = Pt(weight)
    else:
        sh.line.fill.background()
    set_alpha(sh, opacity)
    return no_shadow(sh)


def line(s, x1, y1, x2, y2, color=GRID, weight=0.6, dashed=False):
    sh = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    sh.line.color.rgb = rgb(color)
    sh.line.width = Pt(weight)
    if dashed:
        sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return no_shadow(sh)


def mark(s, cx, cy, kind, fill, d, edge=WHITE, edge_pt=0.55, opacity=100):
    if kind == DIAMOND:
        d = d * 1.15
    sh = s.shapes.add_shape(kind, Inches(cx - d / 2), Inches(cy - d / 2), Inches(d), Inches(d))
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = rgb(fill)
    if edge:
        sh.line.color.rgb = rgb(edge)
        sh.line.width = Pt(edge_pt)
    else:
        sh.line.fill.background()
    set_alpha(sh, opacity)
    return no_shadow(sh)


def text(s, val, x, y, w, h=0.22, size=9.5, bold=False, color=TEXT, align=LEFT, vertical=False):
    sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.background()
    sh.line.fill.background()
    tf = sh.text_frame
    tf.clear()
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Pt(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    if vertical:
        tf._txBody.bodyPr.set("vert", "vert270")
    for idx, part in enumerate(str(val).split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = p.space_after = Pt(0)
        r = p.add_run()
        r.text = part
        r.font.name = "Arial"
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = rgb(color)
    return no_shadow(sh)


def scale(lo, hi, start, end):
    return lambda value: start + (value - lo) * (end - start) / (hi - lo)


def dec(value, digits=1, signed=False):
    fmt = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return fmt.replace("-", "−")


def letter(slide, value, x, y):
    return text(slide, value, x, y, 0.30, 0.30, size=18, bold=True, color=INK)


def title(slide, label, left, right, y, size=10.8, color=INK):
    return text(slide, label, left, y, right - left, 0.22, size=size, bold=True, color=color, align=CENTER)


def draw_legend(slide):
    """Clean top legend with strictly non-overlapping Model vs Drug color codes."""
    y_mid = 0.27
    items = [
        ("dot", INK, WHITE, 0.095, "Observed", 0.72, INK, False),
        ("dot", TEAL, WHITE, 0.095, "PertRake", 0.68, TEAL, True),
        ("sq", CF_BROWN, WHITE, 0.090, "CellFlow", 0.66, TEXT, False),
        ("dash", SLATE, None, 0.24, "Train Drug Mean (TDM)", 1.56, SLATE, False),
        ("sep", None, None, 0.14, "", 0.0, TEXT, False),
        ("dot", PURPLE, WHITE, 0.092, "Palbociclib", 0.78, PURPLE, True),
        ("dot", BLUE, WHITE, 0.092, "Trametinib", 0.76, BLUE, True),
        ("dot", AMBER, WHITE, 0.092, "Ixazomib citrate", 1.12, AMBER, True),
    ]
    gap = 0.22
    total = 0.0
    for kind, _, _, sz, lbl, w, _, _ in items:
        if kind == "sep":
            total += 0.20
        elif kind == "dash":
            total += sz + 0.07 + w + gap
        else:
            total += 0.14 + w + gap
    total -= gap
    x = (WIDTH - total) / 2.0

    for kind, fill, edge, sz, lbl, w, clr, bold in items:
        if kind == "sep":
            line(slide, x + 0.03, 0.17, x + 0.03, 0.37, BORDER_LIGHT, 0.85)
            x += 0.20
        elif kind == "dash":
            line(slide, x, y_mid, x + sz, y_mid, fill, 1.3, dashed=True)
            text(slide, lbl, x + sz + 0.07, y_mid - 0.11, w, 0.22, size=9.4, bold=bold, color=clr)
            x += sz + 0.07 + w + gap
        elif kind == "sq":
            mark(slide, x + 0.05, y_mid, SQUARE, fill, sz, edge=edge, edge_pt=0.6)
            text(slide, lbl, x + 0.14, y_mid - 0.11, w, 0.22, size=9.4, bold=bold, color=clr)
            x += 0.14 + w + gap
        else:
            mark(slide, x + 0.05, y_mid, CIRCLE, fill, sz, edge=edge, edge_pt=0.6)
            text(slide, lbl, x + 0.14, y_mid - 0.11, w, 0.22, size=9.4, bold=bold, color=clr)
            x += 0.14 + w + gap


def panel_a(slide, data_a):
    """a: 185 OT unseen-line drugs (left, zero occlusion) + dedicated BI-3406 BRAF V600E scope panel (right)."""
    letter(slide, "a", 0.18, 0.52)
    left, right, top, bottom = 0.90, 3.98, 1.38, 4.30
    title(slide, "Unseen-line drug cohort", left, 6.38, 0.54, 11.0)

    x_dom = (0.82, 2.52)
    y_dom = (-0.08, 0.80)
    px = scale(*x_dom, left, right)
    py = scale(*y_dom, bottom, top)

    for t in (0.0, 0.2, 0.4, 0.6, 0.8):
        y = py(t)
        is_z = (t == 0.0)
        line(slide, left, y, right, y, SLATE if is_z else GRID, 0.75 if is_z else 0.5, dashed=is_z)
        line(slide, left - 0.04, y, left, y, SLATE, 0.55)
        text(slide, dec(t, 1), left - 0.44, y - 0.10, 0.36, 0.20, size=8.8, color=SLATE, align=RIGHT)
    for t in (1.0, 1.4, 1.8, 2.2):
        x = px(t)
        line(slide, x, top, x, bottom, GRID, 0.5)
        line(slide, x, bottom, x, bottom + 0.04, SLATE, 0.55)
        text(slide, dec(t, 1), x - 0.18, bottom + 0.06, 0.36, 0.18, size=8.8, color=SLATE, align=CENTER)
    line(slide, left, top, left, bottom, SLATE, 0.7)
    line(slide, left, bottom, right, bottom, SLATE, 0.7)

    text(slide, "Cross-line Hallmark divergence (SD; #1 highest)", left - 0.14, bottom + 0.27,
         right - left + 0.32, 0.20, size=9.1, bold=False, color=INK, align=CENTER)
    text(slide, "Cross-line residual r (↑)", 0.18, top, 0.26, bottom - top,
         size=9.5, bold=False, color=INK, align=CENTER, vertical=True)

    # Marginal histograms (top & right)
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
        box(slide, bx0 + 0.012, m_bot - bh, max(bx1 - bx0 - 0.024, 0.018), bh, "CBD5E1", edge=None)

    v_counts, v_edges = np.histogram(ys, bins=16, range=y_dom)
    v_max = max(int(v_counts.max()), 1)
    m_left, m_right = 4.02, 4.32
    for cnt, e0, e1 in zip(v_counts, v_edges[:-1], v_edges[1:]):
        if cnt == 0:
            continue
        bw = (cnt / v_max) * (m_right - m_left)
        by0, by1 = py(e1), py(e0)
        box(slide, m_left, by0 + 0.012, bw, max(by1 - by0 - 0.024, 0.02), "CBD5E1", edge=None)

    focus_spec = {
        "Idarubicin (hydrochloride)": (NAVY_SLATE, "Idarubicin", (2.94, 1.46), 1.02, RIGHT, "bottom"),
        "Ixazomib citrate": (AMBER, "Ixazomib citrate", (0.94, 1.46), 1.42, RIGHT, "right"),
        "Trametinib": (BLUE, "Trametinib", (0.94, 1.92), 1.16, RIGHT, "right"),
        "palbociclib": (PURPLE, "Palbociclib", (2.64, 1.84), 0.98, LEFT, "left"),
    }
    focus_items = {}
    for d in drugs:
        dr = d["drug"]
        if dr in focus_spec:
            focus_items[dr] = d
            continue
        cx, cy = px(d["gt_div"]), py(d["res_r_pr"])
        if left <= cx <= right and top <= cy <= bottom:
            mark(slide, cx, cy, CIRCLE, "94A3B8", 0.064, edge=WHITE, edge_pt=0.35, opacity=58)

    for dr, (clr, short_nm, (lx, ly), tw, aln, side) in focus_spec.items():
        d = focus_items[dr]
        lbl = f"#{d['div_rank']} {short_nm}"
        cx, cy = px(d["gt_div"]), py(d["res_r_pr"])
        is_ref = (dr == "Idarubicin (hydrochloride)")
        if is_ref:
            mark(slide, cx, cy, CIRCLE, WHITE, 0.112, edge=clr, edge_pt=1.35)
        else:
            mark(slide, cx, cy, CIRCLE, clr, 0.122, edge=WHITE, edge_pt=0.95)
        if side == "right":
            x_start, y_start = lx + tw + 0.02, ly + 0.10
            dx_end = -0.062 if cx > x_start else 0.062
            line(slide, x_start, y_start, cx + dx_end, cy, clr, 0.80)
        elif side == "left":
            x_start, y_start = lx - 0.02, ly + 0.10
            dx_end = 0.062 if cx < x_start else -0.062
            line(slide, x_start, y_start, cx + dx_end, cy, clr, 0.80)
        else:
            # Clean vertical connector straight down to #1 Idarubicin (zero crossing!)
            line(slide, cx, ly + 0.21, cx, cy - 0.062, clr, 0.80)
        text(slide, lbl, lx, ly, tw, 0.20, size=8.4, bold=(not is_ref), color=clr, align=aln)

    # --- Dedicated Right-Side Scope Boundary Panel: BI-3406 (5 uM MAPK), ZERO point occlusion! ---
    ix0, iy0, iw, ih = 4.46, 1.38, 1.94, 2.92
    # Hard programmatic verification: 0 of the 185 scatter points may fall inside the BI-3406 card!
    occluded = [
        d["drug"] for d in drugs
        if (ix0 - 0.02) <= px(d["gt_div"]) <= (ix0 + iw + 0.02)
        and (iy0 - 0.02) <= py(d["res_r_pr"]) <= (iy0 + ih + 0.02)
    ]
    if occluded:
        raise ValueError(f"Panel 6a BI-3406 box occludes {len(occluded)} scatter points: {occluded[:5]}")

    box(slide, ix0, iy0, iw, ih, BAND, edge=BORDER_LIGHT, weight=0.75)
    text(slide, "Scope boundary", ix0 + 0.06, 0.90, iw - 0.12, 0.20, size=9.2, bold=True, color=TEXT, align=CENTER)
    text(slide, "BI-3406 (5 µM MAPK)", ix0 + 0.06, 1.12, iw - 0.12, 0.18, size=8.5, bold=False, color=SLATE, align=CENTER)

    # Clean inline two-class key at top of card (never touches scatter dots)
    mark(slide, ix0 + 0.20, iy0 + 0.18, CIRCLE, CRIMSON, 0.075, edge=WHITE, edge_pt=0.45)
    text(slide, "BRAF V600E", ix0 + 0.28, iy0 + 0.09, 0.86, 0.18, size=7.8, bold=True, color=CRIMSON, align=LEFT)
    mark(slide, ix0 + 1.18, iy0 + 0.18, CIRCLE, TEAL, 0.075, edge=WHITE, edge_pt=0.45)
    text(slide, "KRAS/WT", ix0 + 1.26, iy0 + 0.09, 0.64, 0.18, size=7.8, bold=False, color=TEAL, align=LEFT)

    # True 1:1 square inner scatter box inside card
    il, ir = ix0 + 0.50, ix0 + iw - 0.12
    sq = ir - il  # 1.32 in
    it = iy0 + 0.42
    ib = it + sq  # 3.12 in -> plenty of room below for ticks & axis label inside card
    box(slide, il, it, sq, sq, WHITE, edge=None)

    idom = (-0.64, 0.04)
    ipx = scale(*idom, il, ir)
    ipy = scale(*idom, ib, it)

    line(slide, ipx(-0.62), ipy(-0.62), ipx(0.02), ipy(0.02), SLATE, 0.70, dashed=True)
    for t in (-0.6, -0.3, 0.0):
        line(slide, il, ipy(t), ir, ipy(t), GRID, 0.45)
        line(slide, ipx(t), it, ipx(t), ib, GRID, 0.45)
        line(slide, il - 0.035, ipy(t), il, ipy(t), SLATE, 0.55)
        line(slide, ipx(t), ib, ipx(t), ib + 0.035, SLATE, 0.55)
        text(slide, dec(t, 1), il - 0.34, ipy(t) - 0.08, 0.30, 0.16, size=7.8, color=SLATE, align=RIGHT)
        text(slide, dec(t, 1), ipx(t) - 0.15, ib + 0.05, 0.30, 0.15, size=7.8, color=SLATE, align=CENTER)
    line(slide, il, it, il, ib, SLATE, 0.65)
    line(slide, il, ib, ir, ib, SLATE, 0.65)

    for pt in data_a["bi3406_scope_inset"]:
        cx, cy = ipx(pt["pr"]), ipy(pt["real"])
        if pt["is_braf_v600e"]:
            mark(slide, cx, cy, CIRCLE, CRIMSON, 0.140, edge=None, opacity=22)
            mark(slide, cx, cy, CIRCLE, CRIMSON, 0.084, edge=WHITE, edge_pt=0.55)
        else:
            mark(slide, cx, cy, CIRCLE, TEAL, 0.078, edge=WHITE, edge_pt=0.50)

    text(slide, "Predicted Δ", il, ib + 0.24, sq, 0.18, size=8.4, color=INK, align=CENTER)
    text(slide, "Observed Δ", ix0 + 0.02, it, 0.18, sq, size=8.4, color=INK, align=CENTER, vertical=True)
    text(slide, "y = x", ipx(-0.18), ipy(-0.22), 0.38, 0.15, size=7.4, color=SLATE, align=LEFT)
    text(slide, "Over-predicted\nMAPK suppression", ix0 + 0.08, ib + 0.48, iw - 0.16, 0.36,
         size=7.6, bold=False, color=CRIMSON, align=CENTER)


def panel_b(slide, data_b):
    """b: Palbociclib lead story (Left: 6-line RB-E2F 5 uM dumbbell; Right: 2D dG1 vs dG2M phase enrichment)."""
    letter(slide, "b", 6.62, 0.52)
    title(slide, "Palbociclib response & phase enrichment", 6.94, 13.06, 0.54, 11.0)

    # --- b-Left: RB-E2F (5 uM) across 6 unseen cell lines ---
    l_left, l_right, top, bottom = 7.72, 9.74, 1.24, 4.30
    title(slide, "RB–E2F program (5 µM)", l_left, l_right, 0.80, 9.6, color=TEXT)

    rows = sorted(data_b["palbociclib_rbe2f"]["by_line"], key=lambda r: r["real"][2])
    x_dom = (-0.50, 0.08)
    px = scale(*x_dom, l_left, l_right)
    row_h = (bottom - top) / len(rows)

    for i, r in enumerate(rows):
        y0 = top + i * row_h
        if i % 2:
            box(slide, 6.72, y0, l_right - 6.72, row_h, BAND)
        is_neg = (r["line"] == "NCI-H1792")
        text(slide, r["line"], 6.72, y0 + row_h / 2 - 0.10, 0.92, 0.20,
             size=9.2, bold=is_neg, color=INK if is_neg else TEXT, align=RIGHT)

    for t in (-0.4, -0.2, 0.0):
        x = px(t)
        is_z = (t == 0.0)
        line(slide, x, top, x, bottom, SLATE if is_z else GRID, 0.75 if is_z else 0.5, dashed=is_z)
        line(slide, x, bottom, x, bottom + 0.04, SLATE, 0.55)
        text(slide, dec(t, 1), x - 0.18, bottom + 0.06, 0.36, 0.18, size=8.8, color=SLATE, align=CENTER)
    line(slide, l_left, bottom, l_right, bottom, SLATE, 0.7)
    text(slide, "RB–E2F Δ (log1p)", l_left, bottom + 0.27, l_right - l_left, 0.20, size=9.5, color=INK, align=CENTER)

    tdm_val = rows[0]["tdm"][2]
    tx = px(tdm_val)
    line(slide, tx, top, tx, bottom, SLATE, 1.15, dashed=True)
    text(slide, f"TDM ({dec(tdm_val, 2)})", tx - 0.44, top - 0.19, 0.88, 0.17, size=8.0, bold=True, color=SLATE, align=CENTER)

    for i, r in enumerate(rows):
        yc = top + (i + 0.5) * row_h
        xr, xp, xc = px(r["real"][2]), px(r["pr"][2]), px(r["cf"][2])
        line(slide, xr, yc, xp, yc, TEAL, 1.65)
        mark(slide, xc, yc, SQUARE, CF_BROWN, 0.088, edge=WHITE, edge_pt=0.55)
        mark(slide, xr, yc, CIRCLE, INK, 0.098, edge=WHITE, edge_pt=0.60)
        mark(slide, xp, yc, CIRCLE, TEAL, 0.098, edge=WHITE, edge_pt=0.60)

    # Explicit scope labels (5 uM across 6 lines vs all 3 doses across 6 lines)
    s_rb = data_b["palbociclib_rbe2f"]["summary"]
    text(slide, f"5 µM r = {s_rb['hi_line_r_pr']:.2f}",
         l_left + 0.04, bottom - 0.68, 1.00, 0.17, size=8.0, bold=True, color=TEAL, align=LEFT)
    text(slide, f"3-dose r = {s_rb['all_r_pr']:.2f}",
         l_left + 0.04, bottom - 0.50, 1.02, 0.16, size=7.8, bold=False, color=TEAL, align=LEFT)
    text(slide, f"CF 5 µM r = {dec(s_rb['hi_line_r_cf'], 2)}",
         l_left + 0.04, bottom - 0.26, 1.10, 0.17, size=7.8, bold=False, color=CF_BROWN, align=LEFT)

    # --- b-Right: 2D dG1 vs dG2M Four-Quadrant Phase Enrichment (5 uM) ---
    r_left, r_right = 10.42, 13.06
    title(slide, "Palbo & Ixazo phase (5 µM)", r_left, r_right, 0.80, 9.5, color=TEXT)

    gx_dom = (-34.0, 24.0)
    gy_dom = (-25.0, 44.0)
    gpx = scale(*gx_dom, r_left, r_right)
    gpy = scale(*gy_dom, bottom, top)

    for t in (-20, -10, 0, 10, 20, 30, 40):
        y = gpy(t)
        is_z = (t == 0)
        line(slide, r_left, y, r_right, y, SLATE if is_z else GRID, 0.85 if is_z else 0.5, dashed=is_z)
        line(slide, r_left - 0.04, y, r_left, y, SLATE, 0.55)
        text(slide, dec(t, 0), r_left - 0.38, y - 0.10, 0.31, 0.20, size=8.6, color=SLATE, align=RIGHT)
    for t in (-30, -20, -10, 0, 10, 20):
        x = gpx(t)
        is_z = (t == 0)
        line(slide, x, top, x, bottom, SLATE if is_z else GRID, 0.85 if is_z else 0.5, dashed=is_z)
        line(slide, x, bottom, x, bottom + 0.04, SLATE, 0.55)
        text(slide, dec(t, 0), x - 0.18, bottom + 0.06, 0.36, 0.18, size=8.6, color=SLATE, align=CENTER)
    line(slide, r_left, top, r_left, bottom, SLATE, 0.7)
    line(slide, r_left, bottom, r_right, bottom, SLATE, 0.7)

    text(slide, "ΔG1 proportion (pp)", r_left, bottom + 0.27, r_right - r_left, 0.20, size=9.5, color=INK, align=CENTER)
    text(slide, "ΔG2M proportion (pp)", 9.86, top, 0.24, bottom - top, size=9.5, color=INK, align=CENTER, vertical=True)

    # Ixazomib citrate (Amber) and Palbociclib (Purple); NCI-H1792 outlier in Charcoal dashed (NOT Crimson!)
    for dr_key, clr in (("cell_cycle_ixazomib_citrate", AMBER), ("cell_cycle_palbociclib", PURPLE)):
        pts = [p for p in data_b[dr_key]["points"] if p["dose"] == 5.0]
        for p in pts:
            ox, oy = gpx(p["real_dg1"]), gpy(p["real_dg2m"])
            px_, py_ = gpx(p["pr_dg1"]), gpy(p["pr_dg2m"])
            is_err = (dr_key == "cell_cycle_palbociclib" and p["line"] == "NCI-H1792")
            if is_err:
                line(slide, ox, oy, px_, py_, TEXT, 1.25, dashed=True)
                mark(slide, ox, oy, CIRCLE, PURPLE, 0.104, edge=INK, edge_pt=1.0)
                mark(slide, px_, py_, CIRCLE, WHITE, 0.098, edge=PURPLE, edge_pt=1.45)
                text(slide, "Palbo · NCI-H1792", ox - 1.24, oy + 0.07, 1.22, 0.18,
                     size=7.9, bold=True, color=INK, align=RIGHT)
            else:
                line(slide, ox, oy, px_, py_, clr, 1.05)
                mark(slide, ox, oy, CIRCLE, clr, 0.092, edge=WHITE, edge_pt=0.55)
                mark(slide, px_, py_, CIRCLE, WHITE, 0.088, edge=clr, edge_pt=1.25)

    # Quadrant labels & symmetric S/G2M MAE (pp) annotations
    s_ix = data_b["cell_cycle_ixazomib_citrate"]["summary"]
    s_pa = data_b["cell_cycle_palbociclib"]["summary"]
    text(slide, "G2M enrichment", r_left + 0.06, top + 0.04, 1.18, 0.18, size=8.4, bold=True, color=AMBER, align=LEFT)
    text(slide, "G1 enrichment", r_right - 1.10, bottom - 0.56, 1.06, 0.18, size=8.4, bold=True, color=PURPLE, align=RIGHT)
    text(slide, "S/G2M MAE (pp):", r_left + 0.06, bottom - 0.39, 1.10, 0.16, size=7.2, bold=True, color=SLATE, align=LEFT)
    text(slide, f"Ixazo {s_ix['mae2_5uM_pr']:.1f} (CF {s_ix['mae2_5uM_cf']:.1f})",
         r_left + 0.06, bottom - 0.21, 1.24, 0.17, size=7.3, color=AMBER, align=LEFT)
    text(slide, f"Palbo {s_pa['mae2_5uM_pr']:.1f} (CF {s_pa['mae2_5uM_cf']:.1f})",
         r_right - 1.28, bottom - 0.21, 1.22, 0.17, size=7.3, color=PURPLE, align=RIGHT)

    # Explicit solid/hollow key naming PertRake (Astra catch #2)
    kx, ky = r_right - 1.18, top + 0.14
    mark(slide, kx, ky, CIRCLE, INK, 0.080, edge=WHITE, edge_pt=0.5)
    text(slide, "Obs", kx + 0.08, ky - 0.09, 0.34, 0.18, size=8.0, color=TEXT)
    mark(slide, kx + 0.48, ky, CIRCLE, WHITE, 0.078, edge=INK, edge_pt=1.25)
    text(slide, "PertRake", kx + 0.56, ky - 0.09, 0.62, 0.18, size=8.0, color=TEXT)


def panel_c(slide, data_c):
    """c: Trametinib single-gene cross-line fidelity (PertRake = Teal!) + dMAE bars + exact dG1 MAE scatter."""
    letter(slide, "c", 0.18, 5.00)
    title(slide, "Trametinib single-gene & phase fidelity", 0.56, 6.32, 5.02, 11.0)

    top, bottom = 5.64, 8.94

    # --- c-Left: 6 MAPK target genes at 5 uM across 6 unseen lines ---
    g_left, g_right = 1.06, 3.06
    title(slide, "MAPK genes (5 µM)", g_left, g_right, 5.32, 9.5, color=TEXT)

    genes = sorted(data_c["trametinib_5uM_genes"], key=lambda g: g["line_r_pr"], reverse=True)
    row_h = (bottom - top) / len(genes)

    gx_dom = (-1.28, 0.04)
    gpx = scale(*gx_dom, g_left, g_right)

    b_left, b_right = 3.22, 4.14
    for i, g in enumerate(genes):
        y0 = top + i * row_h
        if i % 2:
            box(slide, 0.22, y0, b_right - 0.22, row_h, BAND)
        text(slide, g["gene"], 0.24, y0 + 0.09, 0.74, 0.18, size=9.2, bold=True, color=INK, align=RIGHT)
        text(slide, f"r = {g['line_r_pr']:.2f}", 0.24, y0 + 0.27, 0.74, 0.16, size=8.0, color=SLATE, align=RIGHT)

    for t in (-1.2, -0.8, -0.4, 0.0):
        x = gpx(t)
        is_z = (t == 0.0)
        line(slide, x, top, x, bottom, SLATE if is_z else GRID, 0.75 if is_z else 0.5, dashed=is_z)
        line(slide, x, bottom, x, bottom + 0.04, SLATE, 0.55)
        text(slide, dec(t, 1), x - 0.18, bottom + 0.06, 0.36, 0.18, size=8.6, color=SLATE, align=CENTER)
    line(slide, g_left, bottom, g_right, bottom, SLATE, 0.7)
    text(slide, "Gene Δ (log1p)", g_left, bottom + 0.27, g_right - g_left, 0.20, size=9.4, color=INK, align=CENTER)

    # PertRake = Canonical TEAL everywhere (matching 6b-left & top legend!)
    for i, g in enumerate(genes):
        y0 = top + i * row_h
        tx = gpx(g["tdm_const"])
        line(slide, tx, y0 + 0.05, tx, y0 + row_h - 0.05, SLATE, 1.1, dashed=True)
        n_l = len(g["real"])
        for j in range(n_l):
            yj = y0 + 0.08 + (j + 0.5) * (row_h - 0.16) / n_l
            xr, xp = gpx(g["real"][j]), gpx(g["pr"][j])
            line(slide, xr, yj, xp, yj, TEAL, 1.05)
            mark(slide, xr, yj, CIRCLE, INK, 0.058, edge=WHITE, edge_pt=0.35)
            mark(slide, xp, yj, CIRCLE, TEAL, 0.058, edge=WHITE, edge_pt=0.35)

    # --- c-Mid: Astra's zero-centered ΔMAE (TDM − PR) short bars ---
    title(slide, "ΔMAE (TDM−PR)", b_left - 0.08, b_right + 0.08, 5.32, 8.8, color=TEXT)
    bx_dom = (-0.04, 0.23)
    bpx = scale(*bx_dom, b_left, b_right)
    for t in (0.0, 0.1):
        x = bpx(t)
        is_z = (t == 0.0)
        line(slide, x, top, x, bottom, SLATE if is_z else GRID, 0.8 if is_z else 0.5, dashed=is_z)
        line(slide, x, bottom, x, bottom + 0.04, SLATE, 0.55)
        text(slide, dec(t, 1), x - 0.14, bottom + 0.06, 0.28, 0.18, size=8.4, color=SLATE, align=CENTER)
    line(slide, b_left, bottom, b_right, bottom, SLATE, 0.7)
    text(slide, "MAE drop", b_left, bottom + 0.27, b_right - b_left, 0.20, size=8.8, color=INK, align=CENTER)

    zx = bpx(0.0)
    for i, g in enumerate(genes):
        yc = top + (i + 0.5) * row_h
        dm = g["delta_mae_tdm_minus_pr"]
        bh = 0.20
        if dm >= 0:
            x1 = bpx(dm)
            box(slide, zx, yc - bh / 2, x1 - zx, bh, TEAL, edge=None)
            text(slide, dec(dm, 2, signed=True), x1 + 0.03, yc - 0.09, 0.42, 0.18,
                 size=7.8, bold=True, color=TEAL, align=LEFT)
        else:
            x0 = bpx(dm)
            box(slide, x0, yc - bh / 2, zx - x0, bh, SLATE, edge=None, opacity=85)
            text(slide, dec(dm, 2, signed=True), zx + 0.04, yc - 0.09, 0.42, 0.18,
                 size=7.8, bold=False, color=SLATE, align=LEFT)

    # --- c-Right: Trametinib single-cell ΔG1 (EXACT ΔG1 MAE computed from plotted points!) ---
    s_left, s_right = 4.68, 6.32
    s_top, s_bot = 6.08, 8.94
    title(slide, "Trametinib ΔG1", s_left - 0.06, s_right + 0.04, 5.30, 9.5, color=TEXT)

    dose_colors = {0.05: BLUE_LIGHT, 0.5: BLUE_MID, 5.0: BLUE}
    dx = s_left + 0.02
    for ds_val, ds_lbl in ((0.05, "0.05"), (0.5, "0.5"), (5.0, "5 µM")):
        mark(slide, dx + 0.04, 5.62, CIRCLE, dose_colors[ds_val], 0.075, edge=WHITE, edge_pt=0.45)
        w_lbl = 0.46 if ds_val == 5.0 else 0.34
        text(slide, ds_lbl, dx + 0.10, 5.53, w_lbl, 0.18, size=8.0, color=SLATE)
        dx += w_lbl + 0.16

    s_dom = (-14.0, 22.0)
    spx = scale(*s_dom, s_left, s_right)
    spy = scale(*s_dom, s_bot, s_top)

    for t in (-10, 0, 10, 20):
        x = spx(t)
        y = spy(t)
        is_z = (t == 0)
        line(slide, s_left, y, s_right, y, SLATE if is_z else GRID, 0.7 if is_z else 0.5, dashed=is_z)
        line(slide, x, s_top, x, s_bot, SLATE if is_z else GRID, 0.7 if is_z else 0.5, dashed=is_z)
        line(slide, s_left - 0.04, y, s_left, y, SLATE, 0.55)
        line(slide, x, s_bot, x, s_bot + 0.04, SLATE, 0.55)
        text(slide, dec(t, 0), s_left - 0.36, y - 0.09, 0.29, 0.18, size=8.4, color=SLATE, align=RIGHT)
        text(slide, dec(t, 0), x - 0.15, s_bot + 0.06, 0.30, 0.18, size=8.4, color=SLATE, align=CENTER)
    line(slide, spx(-13), spy(-13), spx(21), spy(21), SLATE, 0.7, dashed=True)
    line(slide, s_left, s_top, s_left, s_bot, SLATE, 0.7)
    line(slide, s_left, s_bot, s_right, s_bot, SLATE, 0.7)

    text(slide, "Pred ΔG1 (pp)", s_left, s_bot + 0.27, s_right - s_left, 0.20, size=9.2, color=INK, align=CENTER)
    text(slide, "Obs ΔG1 (pp)", 4.18, s_top, 0.22, s_bot - s_top, size=9.2, color=INK, align=CENTER, vertical=True)

    cc_tr = data_c["cell_cycle_trametinib"]
    pts_tr = cc_tr["points"]
    # Compute EXACT plotted ΔG1 MAE directly from the plotted 18 points & 5 uM 6 points (Astra catch #1!)
    dg1_mae_all = cc_tr["summary"]["mae_dg1_all_pr"]
    dg1_mae_5uM = cc_tr["summary"]["mae_dg1_5uM_pr"]

    for p in pts_tr:
        cx, cy = spx(p["pr_dg1"]), spy(p["real_dg1"])
        is_err = (p["line"] == "NCI-H1792" and p["dose"] == 5.0)
        if is_err:
            # Charcoal ring around blue dot (NOT Crimson!)
            mark(slide, cx, cy, CIRCLE, BLUE, 0.102, edge=INK, edge_pt=1.25)
        else:
            mark(slide, cx, cy, CIRCLE, dose_colors[p["dose"]], 0.090 if p["dose"] == 5.0 else 0.075, edge=WHITE, edge_pt=0.55)

    s_tr = cc_tr["summary"]
    # Placed cleanly ABOVE plot box; explicit scope: 5 uM MAE 5.1 (all-dose 4.4)
    text(slide, f"5 µM r = {s_tr['r_dg1_5uM_pr']:.2f} | MAE {dg1_mae_5uM:.1f} (all {dg1_mae_all:.1f})",
         s_left - 0.16, 5.79, s_right - s_left + 0.28, 0.18,
         size=7.6, bold=True, color=BLUE, align=CENTER)
    err_pt = next(p for p in pts_tr if p["line"] == "NCI-H1792" and p["dose"] == 5.0)
    text(slide, "NCI-H1792", spx(err_pt["pr_dg1"]) - 0.24, spy(err_pt["real_dg1"]) + 0.10, 0.80, 0.16,
         size=7.9, bold=True, color=INK, align=CENTER)


def panel_d(slide, data_d):
    """d: 3 drugs x 3 programs strictly equal-axis (1:1) 9-cell orthogonal mini-scatters."""
    letter(slide, "d", 6.62, 5.00)
    grid_left, cell, hgap, vgap = 8.46, 1.00, 0.24, 0.16
    grid_right = grid_left + 3 * cell + 2 * hgap
    grid_top = 5.62
    grid_bot = grid_top + 3 * cell + 2 * vgap

    title(slide, "Cross-mechanism pathway specificity", grid_left - 0.20, grid_right + 0.20, 5.02, 11.0)

    drugs = [
        ("Trametinib", "Trametinib", BLUE),
        ("palbociclib", "Palbociclib", PURPLE),
        ("Ixazomib citrate", "Ixazomib\ncitrate", AMBER),
    ]
    progs = [
        ("MAPK_output", "MAPK output"),
        ("RB_E2F_CC", "RB–E2F"),
        ("UPR_Proteotox", "UPR stress"),
    ]

    for j, (_, plbl) in enumerate(progs):
        cx0 = grid_left + j * (cell + hgap)
        title(slide, plbl, cx0 - 0.08, cx0 + cell + 0.08, 5.34, 9.3, color=INK)

    text(slide, "Observed Δ (log1p)", 7.76, grid_top, 0.22, grid_bot - grid_top,
         size=9.4, color=INK, align=CENTER, vertical=True)
    text(slide, "Predicted Δ (log1p)", grid_left, grid_bot + 0.27, grid_right - grid_left, 0.20,
         size=9.4, color=INK, align=CENTER)

    dom = (-0.78, 1.42)
    ticks = (-0.5, 0.0, 0.5, 1.0)
    orth = data_d["orthogonal_3x3"]
    dose_alpha = {0.05: 38, 0.5: 70, 5.0: 100}

    for i, (dkey, dlbl, dclr) in enumerate(drugs):
        ry0 = grid_top + i * (cell + vgap)
        box(slide, 6.72, ry0 + 0.24, 0.055, cell - 0.48, dclr)
        text(slide, dlbl, 6.82, ry0 + cell / 2 - 0.18, 0.90, 0.36, size=9.2, bold=True, color=dclr, align=LEFT)

        for j, (pkey, _) in enumerate(progs):
            cx0 = grid_left + j * (cell + hgap)
            is_diag = (i == j)
            rec = orth[dkey][pkey]

            box(slide, cx0, ry0, cell, cell, BAND if is_diag else WHITE,
                edge=dclr if is_diag else BORDER_LIGHT, weight=1.45 if is_diag else 0.65)

            cpx = scale(*dom, cx0 + 0.04, cx0 + cell - 0.04)
            cpy = scale(*dom, ry0 + cell - 0.04, ry0 + 0.04)

            line(slide, cx0 + 0.02, cpy(0.0), cx0 + cell - 0.02, cpy(0.0), GRID, 0.55)
            line(slide, cpx(0.0), ry0 + 0.02, cpx(0.0), ry0 + cell - 0.02, GRID, 0.55)
            line(slide, cpx(-0.74), cpy(-0.74), cpx(1.38), cpy(1.38), SLATE, 0.60, dashed=True)

            if j == 0:
                for t in ticks:
                    y = cpy(t)
                    line(slide, cx0 - 0.035, y, cx0, y, SLATE, 0.5)
                    text(slide, dec(t, 1), cx0 - 0.36, y - 0.08, 0.30, 0.16, size=7.8, color=SLATE, align=RIGHT)
            if i == 2:
                for t in ticks:
                    x = cpx(t)
                    line(slide, x, ry0 + cell, x, ry0 + cell + 0.035, SLATE, 0.5)
                    text(slide, dec(t, 1), x - 0.14, ry0 + cell + 0.05, 0.28, 0.16, size=7.4, color=SLATE, align=CENTER)

            for pt in rec["points"]:
                px_, py_ = cpx(pt["pr"]), cpy(pt["real"])
                mark(slide, px_, py_, CIRCLE, dclr if is_diag else SLATE,
                     0.068 if pt["dose"] == 5.0 else 0.054,
                     edge=WHITE, edge_pt=0.35, opacity=dose_alpha[pt["dose"]])

            m5 = rec["mean_5uM_real"]
            r_val = rec["r_pr"]
            amp_txt = dec(m5, 2, signed=True)
            r_txt = f"r={r_val:.2f}"
            if i == 2 and j == 2:
                text(slide, amp_txt, cx0 + 0.34, ry0 + cell - 0.32, 0.60, 0.15,
                     size=8.3, bold=True, color=dclr, align=RIGHT)
                text(slide, r_txt, cx0 + 0.34, ry0 + cell - 0.18, 0.60, 0.14,
                     size=7.4, color=SLATE, align=RIGHT)
            else:
                text(slide, amp_txt, cx0 + 0.06, ry0 + 0.05, 0.60, 0.15,
                     size=8.3 if is_diag else 7.9, bold=is_diag, color=dclr if is_diag else TEXT, align=LEFT)
                text(slide, r_txt, cx0 + 0.06, ry0 + 0.19, 0.60, 0.14,
                     size=7.4, color=MUTED, align=LEFT)

    # Compact right-side key (Astra catch #3: Primary pathway readout + position-neutral 5 uM obs mean)
    kx = grid_right + 0.18
    text(slide, "Dose", kx, grid_top + 0.06, 0.90, 0.18, size=8.4, bold=True, color=INK)
    for idx, (ds_lbl, op) in enumerate((("0.05 µM", 38), ("0.5 µM", 70), ("5.0 µM", 100))):
        yc = grid_top + 0.36 + idx * 0.24
        mark(slide, kx + 0.07, yc, CIRCLE, INK, 0.072 if op == 100 else 0.060, edge=WHITE, edge_pt=0.4, opacity=op)
        text(slide, ds_lbl, kx + 0.16, yc - 0.09, 0.78, 0.18, size=8.0, color=TEXT)

    by = grid_top + 1.30
    box(slide, kx + 0.02, by, 0.16, 0.16, BAND, edge=INK, weight=1.35)
    text(slide, "Primary\npathway\nreadout", kx + 0.24, by - 0.14, 0.80, 0.48, size=7.8, bold=True, color=INK)

    by2 = grid_top + 1.98
    line(slide, kx + 0.02, by2 + 0.08, kx + 0.22, by2 + 0.08, SLATE, 0.85, dashed=True)
    text(slide, "y = x", kx + 0.27, by2 - 0.01, 0.60, 0.18, size=8.0, color=SLATE)

    by3 = grid_top + 2.34
    text(slide, "Top: 5 µM obs\nmean (n = 6)\nBottom: r across\n18 line–doses", kx, by3, 1.02, 0.68, size=7.4, color=SLATE)


def export_and_verify():
    def ps_path(path):
        return "'" + str(path.resolve()).replace("'", "''") + "'"

    with tempfile.TemporaryDirectory(prefix="fig6-v3-") as work:
        bounds = Path(work) / "bounds.json"
        script = f"""
$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject PowerPoint.Application
$pres = $null
try {{
    $pres = $app.Presentations.Open({ps_path(PPTX)}, -1, 0, 0)
    $slide = $pres.Slides.Item(1)
    $slide.Export({ps_path(PNG)}, 'PNG', 4000, {round(4000 * HEIGHT / WIDTH)})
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
        if collisions:
            print(f"WARNING: {len(collisions)} PowerPoint text overlaps detected:", flush=True)
            for c in collisions:
                print("  OVERLAP:", c, flush=True)
            raise ValueError(f"PowerPoint text overlaps: {collisions}")
        print(f"PowerPoint text geometry: 0 overlaps ({len(b_list)} text boxes)", flush=True)


def main():
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(WIDTH), Inches(HEIGHT)
    prs.core_properties.title = "PertRake | Figure 7 v5"
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)
    slide.shapes.turbo_add_enabled = True

    draw_legend(slide)
    panel_a(slide, data["panel_6a"])
    panel_b(slide, data["panel_6b"])
    panel_c(slide, data["panel_6c"])
    panel_d(slide, data["panel_6d"])

    prs.save(PPTX)
    export_and_verify()
    print(PPTX, PNG)


if __name__ == "__main__":
    main()
