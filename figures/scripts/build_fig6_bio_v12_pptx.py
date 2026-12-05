# -*- coding: utf-8 -*-
"""Build PertRake Figure 6 v14 and verify text geometry in PowerPoint."""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

from build_fig2_pertrake_pptx import MODELS as FIG2_MODELS, Model

from figure_data_paths import FIG as OUT_ROOT, DATA as SOURCE_DATA
ROOT = SOURCE_DATA / "pertrake_fig5"
NEW_FIGS = SOURCE_DATA / "pertrake_new_figs"
STEM = "fig6_pertrake_bio_v14"
PPTX = OUT_ROOT / f"{STEM}.pptx"
PNG = OUT_ROOT / f"{STEM}.png"
WIDTH, HEIGHT = 13.333, 11.6
ROW_CUTS = (0, 4.02, 7.90, HEIGHT)

WHITE, INK, TEXT = "FFFFFF", "0F172A", "334155"
SLATE, GRID, BAND = "64748B", "E2E8F0", "F6F8FB"
PLUM, SIENNA = "86198F", "8C3B24"
CIRCLE, SQUARE, DIAMOND = MSO_SHAPE.OVAL, MSO_SHAPE.RECTANGLE, MSO_SHAPE.DIAMOND
CENTER, RIGHT, LEFT = PP_ALIGN.CENTER, PP_ALIGN.RIGHT, PP_ALIGN.LEFT

PERT = "pertrake_3seed"
PB = "protocol_baseline"
FIG2_KEYS = {"pertrake": PERT, "chemcpa_v2": "chemcpa", "state_st_6k": "state_st"}
MODELS = {FIG2_KEYS.get(model.key, model.key): model for model in FIG2_MODELS}
MODELS["dmso"] = Model("dmso", "DMSO", None, WHITE, CIRCLE, "94A3B8")
# Fig. 4a-matched ablation styles for 5b reconstruction controls
NO_POISSON = Model("pertrake_smooth_ipf", "No Poisson", None, "E9D5FF", CIRCLE, PLUM)
NO_POST_IPF = Model("pertrake_no_post_ipf", "No Post-IPF", SIENNA, "FED7AA", DIAMOND, WHITE)
TEAL = MODELS[PERT].color

TASKS = {"combo": "combo", "new_line": "new line", "new_drug": "new drug", "double_new": "double new"}
EXT_ORDER = (
    (PERT, "PertRake"),
    ("fingerprint_nn", "Fingerprint-NN (count)"),
    (PB, "Protocol Baseline"),
    ("cellflow", "CellFlow"),
    ("prnet", "PRnet"),
    ("chemcpa", "chemCPA"),
    ("dmso", "DMSO Control"),
)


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


def box(s, x, y, w, h, fill, edge=None, weight=0.6):
    if w <= 0 or h <= 0:
        return None
    sh = s.shapes.add_shape(SQUARE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if edge:
        sh.line.color.rgb = rgb(edge)
        sh.line.width = Pt(weight)
    else:
        sh.line.fill.background()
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
    if opacity != 100:
        for color in sh._element.spPr.iter(qn("a:srgbClr")):
            alpha = OxmlElement("a:alpha")
            alpha.set("val", str(opacity * 1000))
            color.append(alpha)
    return no_shadow(sh)


def text(s, val, x, y, w, h=0.22, size=10.0, bold=False, color=TEXT, align=LEFT, vertical=False):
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


def decimal(value, digits):
    return f"{value:.{digits}f}".replace("-", "−")


def model_mark(slide, model_or_key, cx, cy, d, edge_pt=0.55, opacity=100):
    model = MODELS[model_or_key] if isinstance(model_or_key, str) else model_or_key
    is_hollow = model.color is None
    is_state = model.key == "state_st_6k"
    return mark(
        slide, cx, cy, model.shape, model.color, d,
        edge=model.edge,
        edge_pt=max(edge_pt, 1.05) if is_hollow else (max(edge_pt, 0.85) if is_state else edge_pt),
        opacity=opacity,
    )


def letter(slide, value, x, y):
    return text(slide, value, x, y, 0.30, 0.30, size=18, bold=True, color=INK)


def title(slide, label, left, right, y, size=10.5):
    return text(slide, label, left, y, right - left, 0.22, size=size, bold=True, color=INK, align=CENTER)


def y_axis(slide, left, right, top, bottom, domain, ticks, digits=1, zero=False):
    py = scale(*domain, bottom, top)
    for tick in ticks:
        y = py(tick)
        is_zero = zero and tick == 0
        line(slide, left, y, right, y, SLATE if is_zero else GRID,
             0.75 if is_zero else 0.5, dashed=is_zero)
        line(slide, left - 0.037, y, left, y, SLATE, 0.55)
        text(slide, decimal(tick, digits), left - 0.45, y - 0.10, 0.36, 0.20,
             size=9, color=SLATE, align=RIGHT)
    line(slide, left, top, left, bottom, SLATE, 0.65)
    line(slide, left, bottom, right, bottom, SLATE, 0.65)
    return py


def x_axis(slide, left, right, top, bottom, domain, ticks, digits=1, zero=False):
    px = scale(*domain, left, right)
    for tick in ticks:
        x = px(tick)
        is_zero = zero and tick == 0
        line(slide, x, top, x, bottom, SLATE if is_zero else GRID,
             0.75 if is_zero else 0.5, dashed=is_zero)
        line(slide, x, bottom, x, bottom + 0.04, SLATE, 0.55)
        text(slide, decimal(tick, digits), x - 0.20, bottom + 0.06, 0.40, 0.18,
             size=9, color=SLATE, align=CENTER)
    line(slide, left, bottom, right, bottom, SLATE, 0.65)
    return px


def legend(slide):
    widths = (0.57, 1.06, 1.14, 0.62, 0.46, 0.68, 1.28, 0.64, 0.46)
    gap, inset = 0.19, 0.16
    total = sum(widths) + inset * len(widths) + gap * (len(widths) - 1)
    x = (WIDTH - total) / 2
    for key, width in zip(MODELS, widths):
        model_mark(slide, key, x + 0.047, 0.30, 0.098)
        text(slide, MODELS[key].name, x + inset, 0.19, width,
             size=9.5, bold=key == PERT, color=TEAL if key == PERT else TEXT)
        x += width + inset + gap


def panel_a(slide, retrieval, scaffold):
    letter(slide, "a", 0.20, 0.58)
    title(slide, "MoA retrieval Macro-AP (↑)", 0.54, 6.12, 0.72, 10.5)

    records = retrieval["abs_ci"]
    null_ap = scaffold["scaffold_disjoint_min2"]["models"]["Permuted_Null"]["moa_macro_ap"]
    rows = (
        ("PertRake", "PertRake", PERT),
        ("Fingerprint-NN", "Fingerprint-NN", "fingerprint_nn"),
        ("CellFlow", "CellFlow", "cellflow"),
        ("PRnet", "PRnet", "prnet"),
        ("STATE-ST", "STATE-ST", "state_st"),
        ("Protocol Baseline", "Protocol_Baseline", PB),
        ("Permuted null", None, None),
    )

    left, right, top, bottom = 1.66, 5.53, 1.39, 3.37
    px = scale(0.00, 0.195, left, right)
    step = (bottom - top) / len(rows)
    for tick in (0.00, 0.05, 0.10, 0.15):
        x = px(tick)
        line(slide, x, top, x, bottom, GRID, 0.50)
        line(slide, x, bottom, x, bottom + 0.04, SLATE, 0.65)
        text(slide, decimal(tick, 2), x - 0.23, bottom + 0.055, 0.46, 0.20,
             size=10, color=SLATE, align=CENTER)
    line(slide, left, bottom, right, bottom, SLATE, 0.65)

    measured = records["Real_Ceiling"]["macro_ap"]
    mx = px(measured)
    text(slide, f"Measured ({measured:.3f})", mx - 0.77, 1.12, 1.54, 0.21,
         size=10, color=TEXT, align=CENTER)
    line(slide, mx, 1.36, mx, bottom, TEXT, 1.05, dashed=True)

    for i, (label, record_key, model_key) in enumerate(rows):
        y = top + (i + 0.5) * step
        is_pert = model_key == PERT
        if record_key is None:
            value, fill, edge = null_ap, "CBD5E1", SLATE
        else:
            rec = records[record_key]
            model = MODELS[model_key]
            value = rec["macro_ap"]
            fill = "1D7A6B" if is_pert else model.color
            edge = (model.edge or SLATE) if fill in (None, WHITE) else None

        text(slide, label, 0.23, y - 0.105, 1.32, 0.21, size=10,
             bold=is_pert, color="1D7A6B" if is_pert else TEXT, align=RIGHT)
        box(slide, left, y - 0.078, px(value) - left, 0.156, fill or WHITE, edge)

        if record_key is not None:
            lo, hi = px(rec["ci_lo"]), px(rec["ci_hi"])
            # A narrow white casing keeps each whisker legible across the bar end.
            for color, weight in ((WHITE, 2.35), (INK, 1.10)):
                line(slide, lo, y, hi, y, color, weight)
                for x in (lo, hi):
                    line(slide, x, y - 0.043, x, y + 0.043, color, weight)

        text(slide, decimal(value, 3), 5.65, y - 0.105, 0.47, 0.21,
             size=10, bold=is_pert, color="1D7A6B" if is_pert else TEXT, align=RIGHT)


def draw_ci_bar(slide, x, lo, hi, color, cap=0.025, weight=1.0):
    line(slide, x, lo, x, hi, color, weight)
    for end in (lo, hi):
        line(slide, x - cap, end, x + cap, end, color, weight * 0.85)


def panel_b(slide, cc):
    letter(slide, "b", 6.40, 0.58)
    top, bottom = 1.24, 3.45

    # Compact legend for the 2 reconstruction controls + zero-change line
    line(slide, 7.05, 3.82, 7.30, 3.82, INK, 1.0, dashed=True)
    text(slide, "Zero-change", 7.36, 3.72, 0.85, 0.20, size=9, color=INK)
    model_mark(slide, NO_POST_IPF, 8.38, 3.82, 0.078)
    text(slide, "No Post-IPF", 8.48, 3.72, 0.85, 0.20, size=9, color=SIENNA)
    model_mark(slide, NO_POISSON, 9.48, 3.82, 0.078)
    text(slide, "No Poisson", 9.58, 3.72, 0.85, 0.20, size=9, color=PLUM)

    # Order for 5b: PertRake, No Post-IPF, No Poisson, Fingerprint-NN, CellFlow, PRnet, STATE-ST
    entries = (
        ("pertrake", MODELS[PERT], TEAL, MODELS[PERT].tint),
        ("pertrake_no_post_ipf", NO_POST_IPF, SIENNA, NO_POST_IPF.tint),
        ("pertrake_smooth_ipf", NO_POISSON, PLUM, NO_POISSON.tint),
        ("fingerprint_nn", MODELS["fingerprint_nn"], MODELS["fingerprint_nn"].color, MODELS["fingerprint_nn"].tint),
        ("cellflow", MODELS["cellflow"], MODELS["cellflow"].color, MODELS["cellflow"].tint),
        ("prnet", MODELS["prnet"], MODELS["prnet"].color, MODELS["prnet"].tint),
        ("state_st_6k", MODELS["state_st"], "475569", MODELS["state_st"].tint),
    )

    # Left sub-facet: Phase-proportion shift MAE (pp ↓) with broken y-axis (0–11.2 / 17.2–20.4)
    l1, r1 = 7.12, 9.92
    title(slide, "Phase-proportion shift MAE (pp ↓)", l1 - 0.14, r1 + 0.14, 0.87, 9.5)
    brk_top, brk_bot = 1.66, 1.79
    lo_dom, hi_dom = (0.0, 11.2), (17.2, 20.4)
    py_lo = scale(*lo_dom, bottom, brk_bot)
    py_hi = scale(*hi_dom, brk_top, top)

    def py1(v):
        return py_lo(v) if v <= lo_dom[1] else py_hi(v)

    for tick in (0, 2, 4, 6, 8, 10):
        y = py_lo(tick)
        line(slide, l1, y, r1, y, GRID, 0.5)
        line(slide, l1 - 0.037, y, l1, y, SLATE, 0.55)
        text(slide, str(tick), l1 - 0.45, y - 0.10, 0.36, 0.20, size=9, color=SLATE, align=RIGHT)
    for tick in (18, 20):
        y = py_hi(tick)
        line(slide, l1, y, r1, y, GRID, 0.5)
        line(slide, l1 - 0.037, y, l1, y, SLATE, 0.55)
        text(slide, str(tick), l1 - 0.45, y - 0.10, 0.36, 0.20, size=9, color=SLATE, align=RIGHT)
    # Broken y-axis spine + crisp diagonal break slashes (//)
    line(slide, l1, brk_bot, l1, bottom, SLATE, 0.65)
    line(slide, l1, top, l1, brk_top, SLATE, 0.65)
    line(slide, l1, bottom, r1, bottom, SLATE, 0.65)
    for by in (brk_top, brk_bot):
        line(slide, l1 - 0.045, by + 0.025, l1 + 0.045, by - 0.025, SLATE, 0.85)

    groups1 = (("mae_all_pp", "All", 0.26), ("mae_top25_pp", "Top-25% strong", 0.74))
    for field, glabel, frac in groups1:
        cx = l1 + (r1 - l1) * frac
        # Zero-change dashed reference across group
        zval = cc["zero_change"][field]["value"]
        zy = py1(zval)
        line(slide, cx - 0.56, zy, cx + 0.56, zy, INK, 1.0, dashed=True)
        for j, (mkey, mobj, col, tint) in enumerate(entries):
            rec = cc["models"][mkey][field]
            val = rec["value"]
            x = cx + (j - 3) * 0.150
            y = py1(val)
            if val <= lo_dom[1]:
                box(slide, x - 0.048, y, 0.096, bottom - y, tint)
            else:
                # Broken bar: lower segment + upper segment with clean gap & break slashes
                box(slide, x - 0.048, brk_bot, 0.096, bottom - brk_bot, tint)
                box(slide, x - 0.048, y, 0.096, brk_top - y, tint)
                for by in (brk_top, brk_bot):
                    line(slide, x - 0.055, by + 0.022, x + 0.055, by - 0.022, SLATE, 0.70)
            draw_ci_bar(slide, x, py1(rec["ci95"][1]), py1(rec["ci95"][0]), col, cap=0.022, weight=0.95)
            model_mark(slide, mobj, x, y, 0.072 if mkey == "pertrake" else 0.058)
            if mkey == "pertrake":
                lbl_y = (min(y, zy) - 0.22) if field == "mae_all_pp" else (y - 0.24)
                text(slide, f"{val:.2f}", x - 0.17, lbl_y, 0.34, 0.18, size=8.8, bold=True, color=TEAL, align=CENTER)
        text(slide, glabel, cx - 0.56, bottom + 0.06, 1.12, 0.20, size=9, align=CENTER)

    # Right sub-facet: Phase shift correlation r (↑) for ΔS% & ΔG2M%
    l2, r2 = 10.52, 13.06
    title(slide, "Phase shift r (↑)", l2, r2, 0.87, 9.5)
    min_r = min(min(cc["models"][k]["r_delta_s"]["ci95"][0], cc["models"][k]["r_delta_g2m"]["ci95"][0]) for k, *_ in entries)
    lo2 = -0.15 if min_r < -0.02 else -0.05
    py2 = y_axis(slide, l2, r2, top, bottom, (lo2, 0.82), (0.0, 0.2, 0.4, 0.6, 0.8), digits=1, zero=True)
    zero2 = py2(0)
    groups2 = (("r_delta_s", "ΔS%", 0.26), ("r_delta_g2m", "ΔG2M%", 0.74))
    for field, glabel, frac in groups2:
        cx = l2 + (r2 - l2) * frac
        for j, (mkey, mobj, col, tint) in enumerate(entries):
            rec = cc["models"][mkey][field]
            x = cx + (j - 3) * 0.136
            y = py2(rec["value"])
            box(slide, x - 0.044, min(y, zero2), 0.088, abs(y - zero2), tint)
            draw_ci_bar(slide, x, py2(rec["ci95"][1]), py2(rec["ci95"][0]), col, cap=0.020, weight=0.95)
            model_mark(slide, mobj, x, y, 0.072 if mkey == "pertrake" else 0.058)
            if mkey == "pertrake":
                text(slide, f"{rec['value']:.2f}", x - 0.17, py2(rec["ci95"][1]) - 0.20, 0.34, 0.18,
                     size=8.8, bold=True, color=TEAL, align=CENTER)
        text(slide, glabel, cx - 0.50, bottom + 0.06, 1.00, 0.20, size=9, align=CENTER)


def panel_c(slide, tasks):
    letter(slide, "c", 0.20, 4.14)
    top, bottom = 4.90, 6.86
    facets = (
        ("mean_triplet_slope_r", "All triplets (r ↑)", 0.67, 2.55),
        ("strong_top25_mean_slope_r", "Top-25% strong (r ↑)", 3.04, 4.92),
    )
    for field, flabel, left, right in facets:
        title(slide, flabel, left - 0.16, right + 0.06, 4.50, 9.5)
        py = y_axis(slide, left, right, top, bottom, (-0.14, 1.06), (0, 0.25, 0.5, 0.75, 1), digits=2, zero=True)
        zero = py(0)
        step = (right - left) / len(TASKS)
        for i, (task, tlabel) in enumerate(TASKS.items()):
            center = left + (i + 0.5) * step
            records = tasks[task]["dose_hallmark_50"]["models"]
            keys = [key for key in MODELS if key in records]
            for j, key in enumerate(keys):
                x = center + (j - (len(keys) - 1) / 2) * 0.044
                val = records[key][field]
                line(slide, x, py(val), x, zero, "A7CEC6" if key == PERT else "D8E0EA", 0.80 if key == PERT else 0.5)
                model_mark(slide, key, x, py(val), 0.074 if key == PERT else 0.058)
                if key == PERT:
                    text(slide, decimal(val, 2), center - 0.23, py(val) - 0.23, 0.32, 0.18,
                         size=9, bold=True, color=TEAL, align=CENTER)
            text(slide, tlabel.replace(" ", "\n"), left + i * step, bottom + 0.07, step, 0.34, size=9, align=CENTER)
        for i, grp in enumerate(("Seen drug", "Unseen drug")):
            x = left + 2 * i * step
            line(slide, x + 0.04, 7.34, x + 2 * step - 0.04, 7.34, "CBD5E1", 0.55)
            text(slide, grp, x, 7.38, 2 * step, 0.19, size=9, bold=True, align=CENTER)


def panel_d(slide, crossline):
    letter(slide, "d", 5.14, 4.14)
    left, right, top, bottom = 5.72, 8.80, 4.90, 6.86
    title(slide, "Cross-line Spearman ρ (↑)", left, right, 4.50, 9.5)
    py = y_axis(slide, left, right, top, bottom, (-0.22, 0.62), (-0.2, 0.0, 0.2, 0.4, 0.6), digits=1, zero=True)
    zero = py(0)
    keys = (
        (PERT, "pertrake_3seed"),
        ("fingerprint_nn", "fingerprint_nn"),
        (PB, "protocol_baseline"),
        ("cellflow", "cellflow"),
        ("prnet", "prnet"),
        ("state_st", "state_st_6k"),
    )
    groups = (("all_pairs", "All drug–pathway", 0.26), ("top500_gt_divergent", "Top-500 divergent", 0.74))
    for gkey, glabel, frac in groups:
        cx = left + (right - left) * frac
        for j, (mkey, dkey) in enumerate(keys):
            rec = crossline["models"][dkey][gkey]
            val = rec["mean_rho"]
            lo, hi = rec["rho_ci95"]
            x = cx + (j - 2.5) * 0.185
            y = py(val)
            box(slide, x - 0.068, min(y, zero), 0.136, abs(y - zero), MODELS[mkey].tint)
            col = "475569" if mkey == "state_st" else MODELS[mkey].color
            draw_ci_bar(slide, x, py(hi), py(lo), col, cap=0.026, weight=0.95)
            model_mark(slide, mkey, x, y, 0.074 if mkey == PERT else 0.060)
            if mkey == PERT:
                text(slide, decimal(val, 2), x - 0.18, py(hi) - 0.21, 0.36, 0.18,
                     size=9, bold=True, color=TEAL, align=CENTER)
        text(slide, glabel, cx - 0.65, bottom + 0.08, 1.30, 0.21, size=9.5, align=CENTER)


def panel_e(slide, kb):
    letter(slide, "e", 9.02, 4.14)
    top, bottom = 4.90, 6.86
    keys = (
        (PERT, "pertrake_3seed"),
        ("fingerprint_nn", "fingerprint_nn"),
        (PB, "protocol_baseline"),
        ("cellflow", "cellflow"),
        ("prnet", "prnet"),
        ("state_st", "state_st_6k"),
    )
    facets = (
        ("drug_target_r", "Target-pathway r (↑)", 9.52, 11.08, (-0.05, 0.92), (0.0, 0.2, 0.4, 0.6, 0.8), 1),
        ("drug_target_mae", "Target-pathway MAE (↓)", 11.56, 13.06, (0.0, 4.65), (0, 1, 2, 3, 4), 0),
    )
    for field, flabel, left, right, domain, ticks, ydigits in facets:
        title(slide, flabel, left - 0.18, right + 0.08, 4.50, 9.5)
        py = y_axis(slide, left, right, top, bottom, domain, ticks, digits=ydigits, zero=(domain[0] < 0))
        zero = py(0)
        cx = (left + right) / 2
        for j, (mkey, dkey) in enumerate(keys):
            rec = kb["opentargets_target_reactome"][dkey][field]
            val = rec["mean"]
            lo, hi = rec["ci95"]
            x = cx + (j - 2.5) * 0.215
            y = py(val)
            box(slide, x - 0.075, min(y, zero), 0.150, abs(y - zero), MODELS[mkey].tint)
            col = "475569" if mkey == "state_st" else MODELS[mkey].color
            draw_ci_bar(slide, x, py(hi), py(lo), col, cap=0.028, weight=0.95)
            model_mark(slide, mkey, x, y, 0.074 if mkey == PERT else 0.060)
            if mkey == PERT:
                text(slide, decimal(val, 2), x - 0.18, py(hi) - 0.21, 0.36, 0.18,
                     size=9, bold=True, color=TEAL, align=CENTER)


def panel_f(slide, sciplex):
    letter(slide, "f", 0.20, 8.04)
    top, bottom = 8.76, 10.95
    row_step = (bottom - top) / len(EXT_ORDER)

    # Shared left model label column + subtle alternating bands across all 4 metrics
    for i, (mkey, alias) in enumerate(EXT_ORDER):
        y = top + i * row_step
        if i % 2:
            box(slide, 0.24, y, 12.86, row_step, BAND)
        text(slide, MODELS[mkey].name, 0.26, y + row_step / 2 - 0.10, 1.38, 0.20,
             size=9.5, bold=(mkey == PERT), color=TEAL if mkey == PERT else TEXT, align=RIGHT)

    facets = (
        ("swd_mean", "Single-cell SWD (↓)", 1.78, 3.58, (0.28, 0.43), (0.30, 0.35, 0.40), 3, 0.90),
        ("r2_de50_median", "Median DE50 R² (↑)", 4.70, 6.50, (0.30, 0.90), (0.40, 0.60, 0.80), 3, 0.90),
        ("r2_de50_mean", "Mean DE50 R² (↑)", 7.62, 9.42, (-5.2, 0.4), (-4.0, -2.0, 0.0), 2, 0.84),
        ("deg_rmse_mean", "DEG RMSE (↓)", 10.48, 12.14, (0.22, 0.42), (0.25, 0.30, 0.35, 0.40), 3, 0.92),
    )
    for field, flabel, left, right, domain, ticks, digits, val_w in facets:
        title(slide, flabel, left, right + val_w, 8.38, 9.5)
        px = x_axis(slide, left, right, top, bottom, domain, ticks, digits=2 if field != "r2_de50_mean" else 1, zero=(field == "r2_de50_mean"))
        for i, (mkey, alias) in enumerate(EXT_ORDER):
            y = top + (i + 0.5) * row_step
            rec = sciplex["models"][alias][field]
            val = rec["value"]
            sd = rec["seed_sd"]
            lo_c, hi_c = rec["cond_ci95"]
            if lo_c < domain[0] or hi_c > domain[1]:
                raise ValueError(f"5f CI out of axis domain for {alias} {field}: [{lo_c:.4f}, {hi_c:.4f}] vs {domain}")
            lo_x = px(lo_c)
            hi_x = px(hi_c)
            col = MODELS[mkey].edge if MODELS[mkey].color is None else ("475569" if mkey == "state_st" else MODELS[mkey].color)
            # Outer condition-level 95% bootstrap CI (light thin bar)
            line(slide, lo_x, y, hi_x, y, "94A3B8", 0.95)
            for ex in (lo_x, hi_x):
                line(slide, ex, y - 0.036, ex, y + 0.036, "94A3B8", 0.75)
            # Inner 3-seed SD bar for learned models (thick colored bar)
            if sd is not None:
                s_lo = px(max(domain[0], val - sd))
                s_hi = px(min(domain[1], val + sd))
                line(slide, s_lo, y, s_hi, y, col, 2.0)
            model_mark(slide, mkey, px(val), y, 0.074 if mkey == PERT else 0.064)
            lbl = decimal(val, digits)
            if sd is not None and field != "r2_de50_mean":
                sd_digits = 4 if (digits == 3 and sd < 0.0005) else digits
                lbl += f" ± {sd:.{sd_digits}f}"
            elif sd is not None:
                lbl += f" ± {sd:.2f}"
            text(slide, lbl, right + 0.06, y - 0.10, val_w, 0.20, size=8.6,
                 bold=(mkey == PERT), color=TEAL if mkey == PERT else TEXT)

    # Subtle bottom-right key for outer CI vs inner SD bar
    line(slide, 9.25, 11.34, 9.62, 11.34, "94A3B8", 1.0)
    text(slide, "Condition 95% CI", 9.68, 11.24, 1.35, 0.20, size=9, color=SLATE)
    line(slide, 11.15, 11.34, 11.45, 11.34, TEAL, 2.1)
    text(slide, "3-seed SD", 11.51, 11.24, 1.00, 0.20, size=9, color=TEAL)


def export_and_verify():
    def ps_path(path):
        return "'" + str(path.resolve()).replace("'", "''") + "'"

    with tempfile.TemporaryDirectory(prefix="fig5-v9-") as work:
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
            raise ValueError(f"PowerPoint text overlaps: {collisions}")
        print(f"PowerPoint text geometry: 0 overlaps ({len(b_list)} text boxes)", flush=True)


def main():
    all4 = json.loads((ROOT / "fig5_all4tasks_tf_hm_dose.json").read_text(encoding="utf-8"))
    if all4.get("cellflow_training_seeds") != [42, 43, 44]:
        raise ValueError(f"Expected 3-seed CellFlow provenance in fig5_all4tasks_tf_hm_dose.json, got {all4.get('cellflow_training_seeds')}")
    cc = json.loads((ROOT / "fig6b_seed_summary.json").read_text(encoding="utf-8"))
    kb = json.loads((ROOT / "fig5e_opentargets_reactome.json").read_text(encoding="utf-8"))
    extras = json.loads((ROOT / "fig5_upgraded_extras.json").read_text(encoding="utf-8"))
    retrieval = json.loads((NEW_FIGS / "fig6a_moa_retrieval_ci.json").read_text(encoding="utf-8-sig"))
    addon = json.loads((NEW_FIGS / "addon_bundle_summary.json").read_text(encoding="utf-8-sig"))

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(WIDTH), Inches(HEIGHT)
    prs.core_properties.title = "PertRake | Figure 6 v14"
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)
    slide.shapes.turbo_add_enabled = True

    legend(slide)
    panel_a(slide, retrieval, addon["exp3_scaffold"])
    panel_b(slide, cc)
    panel_c(slide, all4["tasks"])
    panel_d(slide, extras["crossline_clustered"])
    panel_e(slide, kb)
    panel_f(slide, extras["sciplex3_4metrics_boot"])

    prs.save(PPTX)
    export_and_verify()
    print(PPTX, PNG)


if __name__ == "__main__":
    main()
