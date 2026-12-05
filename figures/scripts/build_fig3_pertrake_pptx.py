"""Build the editable PertRake Fig. 3 v4 slide and export it with PowerPoint."""
import json
import math
import shutil
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


from figure_data_paths import FIG as OUT_ROOT, DATA as SOURCE_DATA
ROOT = SOURCE_DATA / "pertrake_fig3"
STEM = "fig3_pertrake_v10"
PPTX, PNG = (OUT_ROOT / f"{STEM}.{ext}" for ext in ("pptx", "png"))
WIDTH, HEIGHT = 13.333, 11.2
ROW_CUTS = (0, 3.29, 8.29, HEIGHT)
MIN_FONT = 9.5
TOP_AXES = ((0.69, 1.64), (1.91, 2.86))

WHITE, INK, TEXT = "FFFFFF", "0F172A", "334155"
SLATE, GRID, STRIP = "64748B", "DFE5EC", "F1F5F9"
TEAL, CRIMSON, GRAY = "1D7A6B", "BE123C", "B9BDC3"
DOSES = ("0.05", "0.5", "5.0")
TERTILES = {"low": "75C9BF", "mid": "268D81", "high": "124E47"}
LINES = ("SW1417", "PANC-1", "HEC-1-A", "NCI-H1792", "LOX-IMVI", "H4")
TASKS = ("combo", "new_line", "new_drug", "double_new")
DRUG_TASKS = ("new_drug", "double_new")
PB = "protocol_baseline"
PERT = "pertrake"

CIRCLE, SQUARE, DIAMOND = MSO_SHAPE.OVAL, MSO_SHAPE.RECTANGLE, MSO_SHAPE.DIAMOND
TRIANGLE, HEXAGON, PENTAGON = MSO_SHAPE.ISOSCELES_TRIANGLE, MSO_SHAPE.HEXAGON, MSO_SHAPE.PENTAGON
CENTER, RIGHT = PP_ALIGN.CENTER, PP_ALIGN.RIGHT


@dataclass(frozen=True)
class Model:
    label: str
    color: str
    marker: MSO_SHAPE
    key_width: float
    dashed: bool = False


# Add a model here once its ID is present in the corresponding exports.
MODELS = {
    PERT: Model("PertRake", TEAL, CIRCLE, 0.66),
    "fingerprint_nn": Model("Fingerprint-NN", "2563EB", DIAMOND, 1.08),
    PB: Model("Protocol Baseline", SLATE, CIRCLE, 1.24),
    "cellflow": Model("CellFlow", "8C4A27", SQUARE, 0.64),
    "prnet": Model("PRnet", "D97706", TRIANGLE, 0.47),
    "state_st_6k": Model("STATE-ST", "475569", CIRCLE, 0.74, True),
    "perturbnet_morgan": Model("PerturbNet–Morgan", "7C3AED", HEXAGON, 1.35, True),
    "chemcpa_v2": Model("chemCPA", "E11D48", PENTAGON, 0.70, True),
}


def read_json(name):
    with (ROOT / name).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def fmt(value):
    return f"{value:.3g}".replace("-", "−")


def scale(lo, hi, start, end):
    return lambda value: start + (value - lo) * (end - start) / (hi - lo)


def dose_label(value, unit):
    dose = f"{value:g}" if value < 1 else f"{value:.1f}"
    return f"{dose} {unit}"



def rgb(hex_value):
    return RGBColor.from_string(hex_value)


def no_shadow(sh):
    props = sh._element.spPr
    for tag in ("a:effectLst", "a:effectDag"):
        old = props.find(qn(tag))
        if old is not None:
            props.remove(old)
    props.insert_element_before(OxmlElement("a:effectLst"),
                                "a:scene3d", "a:sp3d", "a:extLst")
    return sh


def text(slide, value, x, y, w, h=0.19, *, size=MIN_FONT, color=TEXT,
         bold=False, align=PP_ALIGN.LEFT, vertical=False):
    sh = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    sh.name = str(value)
    sh.fill.background()
    sh.line.fill.background()
    tf = sh.text_frame
    tf.clear()
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.word_wrap = False
    tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = Pt(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    if vertical:
        tf._txBody.bodyPr.set("vert", "vert270")
    for idx_ln, ln in enumerate(str(value).split("\n")):
        p = tf.paragraphs[0] if idx_ln == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = p.space_after = Pt(0)
        run = p.add_run()
        run.text = ln
        run.font.name = "Arial"
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = rgb(color)
    return no_shadow(sh)


def line(s, x1, y1, x2, y2, color=GRID, weight=0.55, dash=False):
    sh = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                Inches(x2), Inches(y2))
    sh.line.color.rgb = rgb(color)
    sh.line.width = Pt(weight)
    if dash:
        sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return no_shadow(sh)


def mark(s, x, y, kind, fill, d=0.077, edge=None, weight=0.65, name=None):
    sh = s.shapes.add_shape(kind, Inches(x-d/2), Inches(y-d/2), Inches(d), Inches(d))
    if name:
        sh.name = name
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
    return no_shadow(sh)


def letter(s, value, x, y):
    text(s, value, x, y, 0.31, 0.32, size=18, bold=True, color=INK)



def model_mark(slide, x, y, model_id, *, hollow=False, diameter=0.082):
    model = MODELS[model_id]
    outlined = hollow or model_id == "state_st_6k"
    fill = WHITE if hollow else ("A7B4C5" if outlined else model.color)
    mark(slide, x, y, model.marker, fill, diameter, model.color if outlined else WHITE,
         0.90 if outlined else 0.48)


def model_legend(slide, model_ids, left, right, y, *, curves=False):
    symbol_width = 0.23 if curves else 0.16
    gap = 0.09 if curves else 0.11
    widths = [MODELS[m].key_width + symbol_width for m in model_ids]
    x = (left + right - sum(widths) - gap * (len(widths) - 1)) / 2
    for model_id, width in zip(model_ids, widths):
        model = MODELS[model_id]
        if curves:
            line(slide, x, y + 0.095, x + 0.21, y + 0.095, model.color,
                 2.0 if model_id == PERT else 1.25, model.dashed)
        else:
            model_mark(slide, x + 0.05, y + 0.095, model_id, diameter=0.09)
        text(slide, model.label, x + symbol_width, y, model.key_width,
             bold=model_id == PERT, color=model.color if model_id == PERT else TEXT)
        x += width + gap


def y_axis(slide, left, right, top, bottom, domain, ticks, *, zero=False):
    py = scale(*domain, bottom, top)
    for tick in ticks:
        y = py(tick)
        line(slide, left, y, right, y, SLATE if zero and tick == 0 else GRID,
             0.8 if zero and tick == 0 else 0.55, zero and tick == 0)
        text(slide, fmt(tick), left - 0.34, y - 0.081, 0.27, 0.162, align=RIGHT)
    line(slide, left, top, left, bottom, SLATE, 0.7)
    line(slide, left, bottom, right, bottom, SLATE, 0.7)
    return py


def x_ticks(slide, px, y, ticks, *, width=0.42):
    for tick in ticks:
        x = px(tick)
        line(slide, x, y, x, y + 0.037, SLATE, 0.65)
        text(slide, fmt(tick), x - width / 2, y + 0.046, width, 0.18, align=CENTER)


def panel_a(slide, profiles):
    letter(slide, "a", 0.18, 0.12)
    tasks = ("new_line", "double_new")
    metrics = (
        ("deg_log1p_rmse", "DEG RMSE (↓)", (0.12, 0.98), (0.2, 0.4, 0.6, 0.8)),
        ("swd", "SWD (↓)", (0.08, 0.64), (0.1, 0.2, 0.4, 0.6)),
    )
    model_ids = [m for m in MODELS if any(m in profiles[t][k] for t in tasks for k, *_ in metrics)]
    model_legend(slide, model_ids, 0.74, 8.04, 0.192)

    for task, left in zip(tasks, (0.74, 4.60)):
        right = left + 3.44
        text(slide, task, left, 0.427, right - left, 0.20,
             bold=True, size=10.5, color=INK, align=CENTER)
        xs = [left + 0.045 + i * (right - left - 0.09) / (len(LINES) - 1)
              for i in range(len(LINES))]
        for (metric, ylabel, domain, ticks), (top, bottom) in zip(metrics, TOP_AXES):
            values = profiles[task][metric]
            limits = [values[m][cell] for m in model_ids if m in values for cell in LINES]
            domain = (min(domain[0], min(limits) - 0.01), max(domain[1], max(limits) + 0.01))
            py = y_axis(slide, left, right, top, bottom, domain, ticks)
            if task == tasks[0]:
                text(slide, ylabel, 0.18, top - 0.08, 0.20, bottom - top + 0.16,
                     bold=True, align=CENTER, vertical=True)
            for m in reversed(model_ids):
                if m not in values:
                    continue
                model = MODELS[m]
                ys = [py(values[m][cell]) for cell in LINES]
                for x1, y1, x2, y2 in zip(xs, ys, xs[1:], ys[1:]):
                    line(slide, x1, y1, x2, y2, model.color, 1.65 if m == PERT else 1.02)
                for x, y in zip(xs, ys):
                    model_mark(slide, x, y, m, diameter=0.078 if m == PERT else 0.068)
        for cell, x, width in zip(LINES, xs, (0.52, 0.50, 0.54, 0.67, 0.59, 0.21)):
            line(slide, x, bottom, x, bottom + 0.037, SLATE, 0.65)
            label_x = x + 0.025 if cell == "LOX-IMVI" else x
            text(slide, cell, label_x - width / 2, bottom + 0.063, width, 0.18, align=CENTER)
    text(slide, "Unseen cell lines", 0.74, 3.106, 7.30, align=CENTER)


def panel_b(slide, strata):
    letter(slide, "b", 8.18, 0.12)
    text(slide, "Effect tertile", 9.64, 0.192, 0.91)
    for j, (level, color) in enumerate(TERTILES.items()):
        x = 10.70 + j * 0.62
        mark(slide, x, 0.287, CIRCLE, color, 0.085, "124E47")
        text(slide, level.title(), x + 0.085, 0.192, 0.37)

    metric_specs = (
        ("deg_rel_pct", "DEG RMSE", (-4, 76), (0, 25, 50, 75)),
        ("swd_rel_pct", "SWD", (-13, 52), (0, 25, 50)),
    )
    for (regime, title), left in zip((("seen_drug", "Seen drug"), ("unseen_drug", "Unseen drug")),
                                     (8.88, 11.19)):
        right = left + 1.89
        text(slide, title, left, 0.427, right - left, 0.20,
             bold=True, size=10.5, color=INK, align=CENTER)
        for row, ((metric, ylabel, domain, ticks), (top, bottom)) in enumerate(zip(metric_specs, TOP_AXES)):
            py = y_axis(slide, left, right, top, bottom, domain, ticks, zero=True)
            if regime == "seen_drug":
                for x, label in ((8.08, ylabel), (8.27, "rel. reduction (%)")):
                    text(slide, label, x, top, 0.18, bottom - top,
                         bold=True, align=CENTER, vertical=True)
            for k, dose in enumerate(DOSES):
                center = left + (k + 0.5) * (right - left) / len(DOSES)
                if row == 1:
                    line(slide, center, bottom, center, bottom + 0.037, SLATE, 0.65)
                    text(slide, dose, center - 0.23, bottom + 0.046, 0.46, 0.18, align=CENTER)
                for i, (level, color) in enumerate(TERTILES.items()):
                    x = center + (i - 1) * 0.14
                    rec = strata[regime][dose]["tertiles"][level][metric]
                    lo, hi = py(rec["ci_lo"]), py(rec["ci_hi"])
                    line(slide, x, lo, x, hi, "124E47", 0.95)
                    for end in (lo, hi):
                        line(slide, x - 0.03, end, x + 0.03, end, "124E47", 0.95)
                    mark(slide, x, py(rec["point"]), CIRCLE, color, 0.073, "124E47")
    text(slide, "Dose (µM)", 8.88, 3.106, 4.20, align=CENTER)


def render_cloud(record, bound, side):
    true, pred, mask = (record[k] for k in ("true_delta", "pred_delta", "top50_mask"))
    if len(true) != len(pred) or len(true) != len(mask) or len(mask) != 14_000 or sum(mask) != 50:
        raise ValueError(f"Expected 14,000 genes and 50 top DEGs for condition {record['cond_id']}")
    size = round(side * 600)
    px, py = scale(-bound, bound, 0, size - 1), scale(-bound, bound, size - 1, 0)
    canvas = Image.new("RGBA", (size, size))
    draw = ImageDraw.Draw(canvas)
    points = [(px(x), py(y), deg) for x, y, deg in zip(true, pred, mask)]
    for selected, radius, color in (
        (False, 2.15, (151, 157, 166, 106)),
        (True, 7.20, (190, 18, 60, 245)),
    ):
        for x, y, deg in points:
            if deg == selected:
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    image = BytesIO()
    canvas.save(image, format="PNG", dpi=(600, 600))
    image.seek(0)
    return image


def scatter(slide, record, left, top, side, bound):
    right, bottom = left + side, top + side
    px, py = scale(-bound, bound, left, right), scale(-bound, bound, bottom, top)
    line(slide, left, bottom, right, top, SLATE, 0.7, True)
    picture = slide.shapes.add_picture(render_cloud(record, bound, side), Inches(left), Inches(top),
                                       width=Inches(side), height=Inches(side))
    picture.name = f"14,000 genes · {record['cond_id']}"
    line(slide, left, top, left, bottom, SLATE, 0.75)
    line(slide, left, bottom, right, bottom, SLATE, 0.75)
    x_ticks(slide, px, bottom, (-1, 0, 1), width=0.24)
    for tick in (-1, 0, 1):
        y = py(tick)
        line(slide, left - 0.036, y, left, y, SLATE)
        text(slide, fmt(tick), left - 0.28, y - 0.09, 0.20, 0.18, align=RIGHT)
    text(slide, f"r = {record['r_delta']:.2f}", left + 0.065, top + 0.037, 0.58,
         bold=True, color=TEAL)
    text(slide, "True Δ", left, bottom + 0.245, side, align=CENTER)
    text(slide, "PertRake pred Δ", left - 0.49, top, 0.19, side, align=CENTER, vertical=True)


def interval(slide, px, y, stats, model_id, *, hollow=False, minimum=None, diameter=0.08):
    model = MODELS[model_id]
    lo, median, hi = (stats[k] for k in ("q25", "median", "q75"))
    if minimum is not None and hi < minimum:
        hi = minimum
    left = px(max(lo, minimum)) if minimum is not None else px(lo)
    right = px(hi)
    line(slide, left, y, right, y, model.color, 1.35)
    if minimum is not None and lo < minimum:
        # An open arrow at the boundary denotes the off-scale part of the IQR.
        tip = left - 0.046
        line(slide, tip, y, left, y, model.color, 0.85)
        line(slide, tip, y, left - 0.007, y - 0.032, model.color, 0.85)
        line(slide, tip, y, left - 0.007, y + 0.032, model.color, 0.85)
    if minimum is None or median >= minimum:
        model_mark(slide, px(median), y, model_id, hollow=hollow, diameter=diameter)


def box(slide, x, y, w, h, color):
    shape = slide.shapes.add_shape(SQUARE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(color)
    shape.line.fill.background()
    return no_shadow(shape)


def panel_c(slide, summary, clouds):
    letter(slide, "c", 0.18, 3.33)
    for x, label, color, width, hollow in (
        (1.95, "13,950 other genes", GRAY, 1.29, False),
        (3.60, "Top-50 DEGs", CRIMSON, 0.98, False),
        (5.09, "All-gene rΔ", TEXT, 0.84, False),
        (6.26, "Residual rΔ", TEXT, 0.89, True),
    ):
        mark(slide, x, 3.497, CIRCLE, WHITE if hollow else color, 0.081, color if hollow else None)
        text(slide, label, x + 0.097, 3.402, width)
    text(slide, "Median and IQR", 7.48, 3.402, 1.09, color=SLATE)
    text(slide, "Shared x-axis: −0.1 to 1.0", 8.84, 3.402, 2.20, color=SLATE)

    box(slide, 0.26, 7.52, 12.80, 0.44, STRIP)
    text(slide, "Protocol Baseline · all-gene rΔ", 0.30, 7.535, 12.72, 0.17,
         color=SLATE, bold=True, align=CENTER)
    bound = max(1.20, max(abs(value) for data in clouds.values()
                          for key in ("true_delta", "pred_delta") for value in data[key]) + 0.025)
    side, top = 1.68, 4.10
    for i, task in enumerate(TASKS):
        x = 0.26 + 3.19 * i
        cx = x + 2.04
        data = summary[task]
        rec = clouds[task]
        text(slide, f"{task} (n = {data['n_conds']:,})", cx - 0.95, 3.652, 1.90, 0.20,
             bold=True, size=10.5, color=INK, align=CENTER)
        condition = f"{rec['drug']} · {rec['cell_line']} · {dose_label(rec['dose'], rec['dose_unit'])}"
        width = min(3.08, 2 * (WIDTH - 0.12 - cx))
        text(slide, condition, cx - width / 2, 3.886, width, 0.19, align=CENTER)
        scatter(slide, rec, cx - side / 2, top, side, bound)

        left, right = cx - 0.80, cx + 0.80
        px = scale(-0.10, 1.0, left, right)
        for tick in (0, 0.5, 1):
            line(slide, px(tick), 6.26, px(tick), 7.49, SLATE if tick == 0 else GRID, 0.72 if tick == 0 else 0.65, tick == 0)
            line(slide, px(tick), 7.72, px(tick), 7.95, SLATE if tick == 0 else "D4DDE7", 0.72 if tick == 0 else 0.65, tick == 0)
        models = data["models"]
        paired = [m for m in MODELS if m in models and models[m].get("residual_r_delta")]
        for j, model_id in enumerate(paired):
            y = 6.35 + 0.168 * j
            model = MODELS[model_id]
            text(slide, model.label, x, y - 0.080, left - x - 0.065, 0.160, align=RIGHT,
                 color=model.color, bold=model_id == PERT)
            for field, offset in (("all_gene_r_delta", -0.039), ("residual_r_delta", 0.039)):
                interval(slide, px, y + offset, models[model_id][field], model_id,
                         hollow=offset > 0, minimum=-0.10, diameter=0.068)
        interval(slide, px, 7.805, models[PB]["all_gene_r_delta"], PB, minimum=-0.10)
        line(slide, left, 7.96, right, 7.96, SLATE, 0.70)
        x_ticks(slide, px, 7.96, (0, 0.5, 1), width=0.28)


def survival(slide, px, py, values, domain, model_id):
    lo, hi = domain
    counts = Counter(values)
    n = len(values)
    steps = [(lo, 1.0)]
    remaining = n
    for value, count in sorted(counts.items()):
        steps.append((value, remaining / n))
        remaining -= count
        steps.append((value, remaining / n))
    steps.append((hi, 0))
    origin = px(lo), py(1)
    path = slide.shapes.build_freeform(*[Inches(v) for v in origin])
    path.add_line_segments([(Inches(px(x)), Inches(py(y))) for x, y in steps[1:]], close=False)
    shape = path.convert_to_shape()
    model = MODELS[model_id]
    shape.name = f"{model.label} · gain survival"
    shape.fill.background()
    shape.line.color.rgb = rgb(model.color)
    shape.line.width = Pt(1.85 if model_id == PERT else 1.12)
    if model.dashed:
        shape.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    no_shadow(shape)


def panel_d(slide, drugs):
    letter(slide, "d", 0.18, 8.34)
    top, bottom = 9.00, 10.65
    model_ids = [
        m for m in MODELS
        if any("deg_rmse_gain" in drugs[task]["models"].get(m, {}) for task in DRUG_TASKS)
    ]
    model_legend(slide, model_ids, 0.74, 8.85, 8.422, curves=True)
    values = [v for task in DRUG_TASKS for m in model_ids
              for v in drugs[task]["models"].get(m, {}).get("deg_rmse_gain", {}).get("values", ())]
    domain = min(-0.56, min(values) - 0.02), max(0.26, max(values) + 0.02)

    for task, left, right in (("new_drug", 0.94, 4.57), ("double_new", 5.15, 8.80)):
        data = drugs[task]
        n = len(data["parent_groups"])
        if n != 44 or len(set(data["parent_groups"])) != n:
            raise ValueError(f"{task} must have 44 distinct, matched parent groups")
        pert_values = data["models"][PERT]["deg_rmse_gain"]["values"]
        wins = sum(v > 0 for v in pert_values)
        text(slide, f"{task} (44 drug parents)", left, 8.705, 2.06, 0.20,
             bold=True, size=10.5, color=INK)
        text(slide, f"{wins}/{n} (Δ > 0)", right - 1.35, 8.705, 1.35, 0.20,
             bold=True, color=TEAL, align=RIGHT)
        px = scale(*domain, left, right)
        py = y_axis(slide, left, right, top, bottom, (0, 1), (0, 0.25, 0.5, 0.75, 1))
        line(slide, px(0), top, px(0), bottom, SLATE, 0.9, True)
        for model_id in reversed(model_ids):
            rec = data["models"].get(model_id, {}).get("deg_rmse_gain")
            if rec is not None:
                if len(rec["values"]) != n:
                    raise ValueError(f"{task}/{model_id} has an incomplete paired gain series")
                survival(slide, px, py, rec["values"], domain, model_id)
        model_mark(slide, px(0), py(sum(v >= 0 for v in pert_values) / n), PERT, diameter=0.09)
        x_ticks(slide, px, bottom, (-0.5, -0.25, 0, 0.25))
        text(slide, "Δ DEG RMSE (Baseline − Model)", left, 10.927, right - left, align=CENTER)
    text(slide, "Fraction of 44 unseen drug parents", 0.18, top - 0.14, 0.19, bottom - top + 0.28,
         align=CENTER, vertical=True)
    text(slide, "with Δ ≥ x", 0.37, top - 0.06, 0.19, bottom - top + 0.12,
         align=CENTER, vertical=True)

    left, right = 10.65, 13.02
    text(slide, "Drug PDS (↑)", 9.23, 8.705, 1.13, 0.20, bold=True, size=10.5, color=INK)
    for (task, hollow), x in zip(zip(DRUG_TASKS, (False, True)), (10.75, 11.89)):
        mark(slide, x, 8.805, CIRCLE, WHITE if hollow else TEXT, 0.077, TEXT)
        text(slide, task, x + 0.093, 8.710, 0.87)
    pds_stats = [drugs[task]["models"][m]["drug_pds"] for task in DRUG_TASKS for m in model_ids
                 if m in drugs[task]["models"]]
    pds_domain = (min(0.32, min(rec["q25"] for rec in pds_stats) - 0.01),
                  max(0.72, max(rec["q75"] for rec in pds_stats) + 0.01))
    px = scale(*pds_domain, left, right)
    for tick in (0.35, 0.5, 0.65):
        line(slide, px(tick), top, px(tick), bottom, SLATE if tick == 0.5 else GRID,
             0.9 if tick == 0.5 else 0.6, tick == 0.5)
    row_gap = (bottom - top - 0.22) / len(model_ids)
    for j, model_id in enumerate(model_ids):
        y = top + 0.10 + (j + 0.5) * row_gap
        model = MODELS[model_id]
        text(slide, model.label, 9.22, y - 0.09, 1.36, 0.18, color=model.color,
             align=RIGHT, bold=model_id == PERT)
        for task, offset in zip(DRUG_TASKS, (-0.049, 0.049)):
            rec = drugs[task]["models"].get(model_id)
            if rec:
                if len(rec["drug_pds"]["values"]) != 44:
                    raise ValueError(f"{task}/{model_id} has an incomplete Drug PDS series")
                interval(slide, px, y + offset, rec["drug_pds"], model_id, hollow=offset > 0)
    line(slide, left, bottom, right, bottom, SLATE, 0.7)
    x_ticks(slide, px, bottom, (0.35, 0.5, 0.65))
    text(slide, "chance = 0.5", px(0.5) - 0.55, 10.927, 1.10, align=CENTER)


def check_slide(slide):
    fonts = [run for shape in slide.shapes if shape.has_text_frame
             for p in shape.text_frame.paragraphs for run in p.runs if run.text]
    minimum = min(run.font.size.pt for run in fonts)
    if minimum < MIN_FONT or any("N/A" in run.text for run in fonts):
        raise ValueError(f"Figure text validation failed with min_font = {minimum:g} pt")
    print(f"min_font = {minimum:g} pt; text runs = {len(fonts)}", flush=True)


def export_pngs():
    def ps_path(path):
        return "'" + str(path.resolve()).replace("'", "''") + "'"

    with tempfile.TemporaryDirectory(prefix="fig3-v4-") as work:
        hires = Path(work) / "zoom-source.png"
        bounds = Path(work) / "text-bounds.json"
        script = f"""
$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject PowerPoint.Application
$presentation = $null
try {{
    $presentation = $app.Presentations.Open({ps_path(PPTX)}, -1, 0, 0)
    $slide = $presentation.Slides.Item(1)
    $slide.Export({ps_path(PNG)}, 'PNG', 4000, {round(4000 * HEIGHT / WIDTH)})
    $slide.Export({ps_path(hires)}, 'PNG', 6000, {round(6000 * HEIGHT / WIDTH)})
    $bounds = foreach ($shape in $slide.Shapes) {{
        if ($shape.HasTextFrame -and $shape.TextFrame2.HasText) {{
            $t = $shape.TextFrame2.TextRange
            [PSCustomObject]@{{
                text = $t.Text
                x = $t.BoundLeft
                y = $t.BoundTop
                w = $t.BoundWidth
                h = $t.BoundHeight
            }}
        }}
    }}
    $bounds | ConvertTo-Json -Compress | Set-Content -Encoding UTF8 {ps_path(bounds)}
}} finally {{
    if ($null -ne $presentation) {{ $presentation.Close() }}
    if ($app.Presentations.Count -eq 0) {{ $app.Quit() }}
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($app)
}}
"""
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                       check=True)
        with Image.open(hires) as im:
            cuts = [round(im.height * y / HEIGHT) for y in ROW_CUTS]
            for row, (top, bottom) in enumerate(zip(cuts, cuts[1:]), 1):
                im.crop((0, top, im.width, bottom)).save(OUT_ROOT / f"{STEM}_zoom_row{row}.png")
        check_rendered_text(json.loads(bounds.read_text(encoding="utf-8-sig")))


def check_rendered_text(bounds):
    collisions = []
    for i, a in enumerate(bounds):
        for b in bounds[:i]:
            dx = min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"])
            dy = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
            if dx > 0.10 and dy > 0.10:
                collisions.append((a["text"], b["text"], round(dx, 2), round(dy, 2)))
    if collisions:
        raise ValueError(f"PowerPoint text overlaps (width and height in pt): {collisions}")
    print(f"PowerPoint text overlaps: 0 ({len(bounds)} text boxes)", flush=True)


def main():
    profiles = read_json("fig3a_per_line_5models.json")
    strata = read_json("fig3b_dose_effect_strat.json")["by_regime"]
    summary = read_json("fig3c_v4_4tasks_summary.json")["tasks"]
    clouds = read_json("fig3c_v4_4tasks_scatters.json")["tasks"]
    drugs = read_json("fig3d_v4_ecdf_pds.json")["tasks"]

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(WIDTH), Inches(HEIGHT)
    prs.core_properties.title = "PertRake | Figure 3 v10"
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)
    slide.shapes.turbo_add_enabled = True
    panel_a(slide, profiles)
    panel_b(slide, strata)
    panel_c(slide, summary, clouds)
    panel_d(slide, drugs)
    check_slide(slide)
    prs.save(PPTX)
    export_pngs()


if __name__ == "__main__":
    main()
