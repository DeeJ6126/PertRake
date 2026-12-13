# -*- coding: utf-8 -*-
"""Build PertRake Figure 2 from the two locked benchmark JSONs using python-pptx."""

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls, qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


from figure_data_paths import FIG as OUT_ROOT, DATA as SOURCE_DATA
ROOT = SOURCE_DATA
BOOTSTRAP = ROOT / "cluster_bootstrap_pertrake.json"
SUMMARY = ROOT / "locked_test_summary_pertrake.json"
OUTPUT = OUT_ROOT / "fig2_pertrake_benchmark_v8.pptx"

SLIDE_W, SLIDE_H = 13.333, 16.43
WHITE, INK, TEXT = "FFFFFF", "0F172A", "334155"
SLATE, AXIS, GRID = "64748B", "475569", "E2E8F0"

TASKS = ("combo", "new_line", "new_drug", "double_new")
SPLITS = {
    "Train": ("EFF6FF", "60A5FA"),
    "combo": ("FFF7ED", "D97706"),
    "new_line": ("ECFDF5", "1D7A6B"),
    "new_drug": ("F3E8FF", "7C3AED"),
    "double_new": ("FEF2F2", "C9563C"),
}
CIRCLE = MSO_SHAPE.OVAL
DIAMOND = MSO_SHAPE.DIAMOND
SQUARE = MSO_SHAPE.RECTANGLE


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    color: str
    tint: str
    shape: object = CIRCLE
    edge: str = WHITE


MODELS = (
    Model("pertrake", "PertRake", "1D7A6B", "A7DFD0"),
    Model("fingerprint_nn", "Fingerprint-NN", "2563EB", "BFDBFE", DIAMOND),
    Model("protocol_baseline", "Protocol Baseline", "64748B", "CBD5E1"),
    Model("cellflow", "CellFlow", "8C4A27", "E6C9B8", SQUARE),
    Model("prnet", "PRnet", "D97706", "FDE68A"),
    Model("state_st_6k", "STATE-ST", "94A3B8", "E2E8F0", CIRCLE, "475569"),
    Model("perturbnet_morgan", "PerturbNet–Morgan", "7C3AED", "DDD6FE"),
    Model("chemcpa_v2", "chemCPA", "E11D48", "FECDD3"),
)
PB = "protocol_baseline"

# Row-major order in the 2 × 4 raw-metric panel.
METRICS = (
    ("swd", "SWD (↓)", 0.08, 0.55, (0.1, 0.2, 0.3, 0.4, 0.5)),
    ("deg_log1p_rmse", "DEG RMSE (↓)", 0.10, 0.90, (0.2, 0.4, 0.6, 0.8)),
    ("population_log1p_mae", "Pop. MAE (↓)", 0.01, 0.21, (0.04, 0.08, 0.12, 0.16, 0.20)),
    ("dose_delta_log1p_rmse", "Dose Δ RMSE (↓)", 0.04, 0.16, (0.06, 0.09, 0.12, 0.15)),
    ("deg_sign_acc", "DEG Sign Acc (↑)", 0.55, 1.03, (0.6, 0.7, 0.8, 0.9, 1.0)),
    ("drug_spec_pearson", "Drug Spec r (↑)", -0.06, 0.78, (0.0, 0.2, 0.4, 0.6)),
    ("line_spec_pearson", "Line Spec r (↑)", -0.15, 0.70, (-0.1, 0.0, 0.2, 0.4, 0.6)),
    ("drug_pds", "Drug PDS (↑)", 0.41, 1.03, (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)),
)
TWO_DECIMAL_METRICS = {"population_log1p_mae", "dose_delta_log1p_rmse"}
REFERENCE_LEVELS = {"drug_spec_pearson": 0.0, "line_spec_pearson": 0.0, "drug_pds": 0.5}


def model_key(value):
    def norm(text):
        return re.sub("[^a-z0-9]", "", text.lower())

    token = norm(value)
    for model in MODELS:
        if token in (norm(model.key), norm(model.name)):
            return model.key
    return None


def active_models(task):
    if task in ("new_line", "double_new"):
        return [m for m in MODELS if m.key not in ("perturbnet_morgan", "chemcpa_v2")]
    return list(MODELS)


@dataclass(frozen=True)
class Estimate:
    point: float
    low: float
    high: float

    def __post_init__(self):
        if not all(map(math.isfinite, (self.point, self.low, self.high))) or self.low > self.high:
            raise ValueError(f"Invalid estimate {self}")

    @classmethod
    def read(cls, entry, field):
        return cls(float(entry[field]), *map(float, entry["ci95"]))


def load_results():
    boot = json.loads(BOOTSTRAP.read_text(encoding="utf-8-sig"))
    summary = json.loads(SUMMARY.read_text(encoding="utf-8-sig"))
    data = {}
    for task in TASKS:
        block = boot["tasks"][task]
        for model in active_models(task):
            key = model_key(model.key)
            entry = block["models"][key]
            data[key, task, "composite"] = Estimate.read(entry, "score")
            if key == PB:
                data[key, task, "diff_pb"] = Estimate(0.0, 0.0, 0.0)
            else:
                diff = block["paired_diffs"][f"{key}_minus_{PB}"]
                data[key, task, "diff_pb"] = Estimate.read(diff, "diff")

            for metric, *_ in METRICS:
                raw = entry["metrics"][metric]
                data[key, task, metric] = Estimate.read(raw, "value")

    return data


def limits(data, field, low, high, guard):
    """Expand the supplied scale to include all points and CI ends with clearance."""
    values = [v for (_, _, key), v in data.items() if key == field]
    a = min(min(v.point, v.low) for v in values)
    b = max(max(v.point, v.high) for v in values)
    span = max(high-low, b-a, high-a, b-low) / (1-2*guard)
    return min(low, a-guard*span), max(high, b+guard*span)


def rgb(code):
    return RGBColor.from_string(code)


def no_shadow(sh):
    props = sh._element.spPr
    for tag in ("a:effectLst", "a:effectDag"):
        old = props.find(qn(tag))
        if old is not None:
            props.remove(old)
    props.insert_element_before(OxmlElement("a:effectLst"), "a:scene3d", "a:sp3d", "a:extLst")
    return sh


def label(s, text, x, y, w, h, size, *, color=TEXT, bold=False,
          align=PP_ALIGN.LEFT, vertical=False):
    sh = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    sh.name = text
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
    p = tf.paragraphs[0]
    p.alignment = align
    p.space_before = p.space_after = Pt(0)
    r = p.add_run()
    r.text = text
    r.font.name, r.font.size, r.font.bold = "Arial", Pt(size), bold
    r.font.color.rgb = rgb(color)
    return no_shadow(sh)


def shape(s, name, kind, x, y, w, h, fill, edge=None, weight=0.6):
    sh = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.name = name
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(fill)
    if edge:
        sh.line.color.rgb = rgb(edge)
        sh.line.width = Pt(weight)
    else:
        sh.line.fill.background()
    return no_shadow(sh)


def line(s, name, x1, y1, x2, y2, color=GRID, width=0.5, dashed=False, arrow=False):
    sh = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                Inches(x2), Inches(y2))
    sh.name = name
    sh.line.color.rgb = rgb(color)
    sh.line.width = Pt(width)
    if dashed:
        sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if arrow:
        tip = OxmlElement("a:tailEnd")
        for attr, value in (("type", "triangle"), ("w", "med"), ("len", "med")):
            tip.set(attr, value)
        sh._element.spPr.get_or_add_ln().append(tip)
    return no_shadow(sh)


def marker(s, model, x, y, d):
    if model.shape == DIAMOND:
        d *= 1.15
    return shape(s, model.name, model.shape, x-d/2, y-d/2, d, d, model.color,
                 model.edge, 0.70)


def panel_letter(s, text, x, y):
    label(s, text, x, y, 0.28, 0.32, 18, bold=True, color=INK)


def panel_a(s):
    k, ox, oy = 0.725, 0.19, 0.42

    def X(x):
        return ox + k*x

    def Y(y):
        return oy + k*y

    def txt(text, x, y, w, h, size, bold=False, vertical=False):
        label(s, text, X(x), Y(y), k*w, k*h, max(9.5, size), bold=bold,
              vertical=vertical, align=PP_ALIGN.CENTER)

    def rule(x1, y1, x2, y2, dark=False, dashed=False, arrow=False):
        line(s, "Matrix axis" if arrow else "Split boundary", X(x1), Y(y1),
             X(x2), Y(y2), TEXT if dark else SLATE, k*(1.5 if arrow else 0.85),
             dashed, arrow)

    panel_letter(s, "a", 0.20, 0.16)
    cols = [1.06+i*1.25 for i in range(4)]
    rows = [1.06+i*0.91 for i in range(4)]
    right, bottom = cols[-1]+1.17, rows[-1]+0.83
    txt("Cell lines (48)", 1.06, 0.16, right-1.06, 0.28, 11.2, True)
    txt("Drug parent groups (353)", 0.10, rows[0], 0.30, bottom-rows[0], 10.6, True, True)
    rule(0.50, 0.525, right, 0.525, True, arrow=True)
    rule(0.50, 0.525, 0.50, bottom, True, arrow=True)
    for title, a, b in (("Seen (36)", cols[0], cols[2]+1.17), ("6 val + 6 test", cols[3]-0.06, right+0.06)):
        txt(title, a, 0.61, b-a, 0.24, 9.5)
        rule(a if title.startswith("Seen") else cols[3], 0.935, b if title.startswith("Seen") else right, 0.935)
        for x in ((a, b) if title.startswith("Seen") else (cols[3], right)):
            rule(x, 0.935, x, 0.985)
    for title, a, b in (("Seen (265)", rows[0], rows[2]+0.83), ("44 val + 44 test", rows[3]-0.18, bottom+0.18)):
        txt(title, 0.565, a, 0.25, b-a, 9.5, vertical=True)
        ra, rb = (a, b) if title.startswith("Seen") else (rows[3], bottom)
        rule(0.915, ra, 0.915, rb)
        for y in (ra, rb):
            rule(0.915, y, 0.965, y)

    cells = (("60A5FA", "2563EB"), ("D4A74A", "926C15"),
             ("5FA896", "1D7A6B"), ("C08497", "883652"))
    drugs = ("5B7DB1", "E06352", "E29B38", "7C6BB0")
    capsule = (
        f'<a:custGeom {nsdecls("a")}><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/>'
        '<a:rect l="l" t="t" r="r" b="b"/><a:pathLst><a:path w="100" h="100">'
        '<a:moveTo><a:pt x="0" y="100"/></a:moveTo><a:lnTo><a:pt x="0" y="50"/></a:lnTo>'
        '<a:cubicBezTo><a:pt x="0" y="22"/><a:pt x="22" y="0"/><a:pt x="50" y="0"/>'
        '</a:cubicBezTo><a:cubicBezTo><a:pt x="78" y="0"/><a:pt x="100" y="22"/>'
        '<a:pt x="100" y="50"/></a:cubicBezTo><a:lnTo><a:pt x="100" y="100"/></a:lnTo>'
        '<a:close/></a:path></a:pathLst></a:custGeom>'
    )
    for r, y in enumerate(rows):
        for c, x in enumerate(cols):
            if r == 3:
                role = "double_new" if c == 3 else "new_drug"
            elif c == 3:
                role = "new_line"
            else:
                role = "combo" if r == c else "Train"
            fill, edge = SPLITS[role]
            box = shape(s, role, MSO_SHAPE.ROUNDED_RECTANGLE, X(x), Y(y), k*1.17,
                        k*0.83, fill, edge, k*(1.35 if role == "combo" else 1.0))
            box.adjustments[0] = 0.079/0.83
            cx, cy = x+0.415, y+0.415
            fill, nucleus = cells[c]
            body = shape(s, "Cytoplasm", CIRCLE, X(cx-0.255), Y(cy-0.161), k*0.510,
                         k*0.322, fill, nucleus, k*0.85)
            body.rotation = -17
            shape(s, "Nucleus", CIRCLE, X(cx-0.120), Y(cy-0.051), k*0.146, k*0.146, nucleus)
            for lower in (False, True):
                d = 0.214
                sh = shape(s, "Capsule half", SQUARE, X(x+0.905-d/2), Y(cy if lower else cy-d),
                           k*d, k*d, WHITE if lower else drugs[r], AXIS, k*0.9)
                props = sh._element.spPr
                props.replace(props.find(qn("a:prstGeom")), parse_xml(capsule))
                if lower:
                    sh.rotation = 180

    rule(cols[3]-0.04, rows[0], cols[3]-0.04, bottom, dashed=True)
    rule(cols[0], rows[3]-0.04, right, rows[3]-0.04, dashed=True)
    leg_rows = ((("Train", 0.45), ("combo", 0.56), ("new_line", 0.72)),
                (("new_drug", 0.78), ("double_new", 0.94)))
    sw, sg, ig = 0.145, 0.075, 0.24
    for r, items in enumerate(leg_rows):
        total = sum(sw+sg+w for _, w in items) + ig*(len(items)-1)
        x = X(cols[0]) + (X(right)-X(cols[0])-total)/2
        y = Y(bottom)+0.22+r*0.27
        for role, w in items:
            fill, edge = SPLITS[role]
            sh = shape(s, role+" swatch", MSO_SHAPE.ROUNDED_RECTANGLE, x, y-sw/2,
                       sw, sw, fill, edge, 0.95)
            sh.adjustments[0] = 0.18
            label(s, role, x+sw+sg, y-0.11, w, 0.22, 9.6, color=INK)
            x += sw+sg+w+ig


def panel_b(s, data):
    panel_letter(s, "b", 4.84, 0.16)
    plot_w, step, bar_h = 3.04, 0.214, 0.112
    xmin, xmax = limits(data, "diff_pb", -17.0, 27.5, 0.052/plot_w)
    rows = ((("combo", "new_drug"), 0.20), (("new_line", "double_new"), 2.68))
    for tasks, title_y in rows:
        for col, task in enumerate(tasks):
            models = active_models(task)
            x = (6.68, 10.06)[col]
            y0 = title_y+0.28
            y1 = y0+len(models)*step

            def px(value):
                return x+(value-xmin)*plot_w/(xmax-xmin)

            label(s, task, x, title_y, 2.2, 0.23, 11, color=INK, bold=True)
            shape(s, "PertRake row", SQUARE, x, y0, plot_w, step, "F0FAF7")
            for tick in (-10, 0, 10, 20):
                tx = px(tick)
                line(s, "Score grid", tx, y0, tx, y1)
                text = f"{tick:+d}".replace("-", "−") if tick else "0"
                label(s, text, tx-0.26, y1+0.03, 0.52, 0.20, 9.5,
                      color=SLATE, align=PP_ALIGN.CENTER)
            base = px(0)
            for i, model in enumerate(models):
                y = y0+(i+0.5)*step
                if i:
                    line(s, "Row guide", x, y, x+plot_w, y, "F1F5F9", 0.50)
                if col == 0:
                    label(s, model.name, 4.84, y-0.105, 1.74, 0.21, 9.8, bold=(i == 0),
                          color="475569" if model.key == "state_st_6k" else model.color,
                          align=PP_ALIGN.RIGHT)
                end = px(data[model.key, task, "diff_pb"].point)
                if model.key != PB and abs(end-base) > 0.015:
                    shape(s, model.name+" bar", SQUARE, min(base, end), y-bar_h/2,
                          abs(end-base), bar_h, model.tint)
            line(s, "Protocol baseline", base, y0, base, y1, SLATE, 0.95, True)
            line(s, "Score axis", x, y1, x+plot_w, y1, AXIS, 0.72)
            for i, model in enumerate(models):
                y = y0+(i+0.5)*step
                d = data[model.key, task, "diff_pb"]
                lo, hi, end = px(d.low), px(d.high), px(d.point)
                if model.key != PB:
                    line(s, "Paired diff 95% CI", lo, y, hi, y, model.color, 1.15)
                    for tx in (lo, hi):
                        line(s, "Paired CI cap", tx, y-0.032, tx, y+0.032, model.color, 0.88)
                marker(s, model, end, y, 0.076 if i == 0 else 0.064)
                if i == 0:
                    right, width = max(hi+0.05, end+0.06), 0.44
                    tx = right if right+width <= x+plot_w+0.04 else min(lo, end)-width-0.06
                    ly = y-0.10
                    if tx < x:
                        tx, ly = x+plot_w-width, title_y
                    score = data[model.key, task, "composite"].point
                    label(s, f"{score:.1f}", tx, ly, width, 0.20, 9.8, bold=True, color=model.color)
    label(s, "Δ Composite score (relative to baseline; green = absolute score)", 6.40, 4.54, 6.72, 0.22, 10.0,
          align=PP_ALIGN.CENTER)


def model_legend(s):
    widths = (0.76, 1.08, 1.18, 0.68, 0.46, 0.72, 1.32, 0.68)
    mark_space, gap = 0.135, 0.18
    total = sum(widths)+len(widths)*mark_space+(len(widths)-1)*gap
    x = 0.56+(13.12-0.56-total)/2
    for model, w in zip(MODELS, widths):
        marker(s, model, x+0.044, 5.06, 0.088)
        label(s, model.name,
              x+mark_space, 4.94, w, 0.24, 9.6, color=INK, bold=(model.key == "pertrake"))
        x += mark_space+w+gap


def panel_c(s, data):
    panel_letter(s, "c", 0.20, 4.90)
    model_legend(s)

    gap = 0.16
    panel_w = (13.14-0.20-3*gap)/4
    plot_h = 2.18
    row_pitch = 3.55

    for index, (key, title, low, high, ticks) in enumerate(METRICS):
        row, col = divmod(index, 4)
        panel_x = 0.20+col*(panel_w+gap)
        title_y = 5.36+row*row_pitch
        header_y = title_y+0.36
        top = title_y+0.72
        bottom = top+plot_h
        x0, x1 = panel_x+0.44, panel_x+panel_w-0.04
        slot = (x1-x0)/4

        ymin, ymax = limits(data, key, low, high, 0.042/plot_h)
        decimals = 2 if key in TWO_DECIMAL_METRICS else 1
        reference = REFERENCE_LEVELS.get(key)

        def py(value):
            return bottom-(value-ymin)*plot_h/(ymax-ymin)

        label(s, title, panel_x+0.18, title_y, panel_w-0.18, 0.26, 11.5,
              color=INK, bold=True, align=PP_ALIGN.CENTER)
        for j, text in enumerate(("Seen Drug", "Unseen Drug")):
            label(s, text, x0+2*j*slot, header_y, 2*slot, 0.22, 9.6,
                  color=SLATE, bold=True, align=PP_ALIGN.CENTER)

        for j in (1, 3):
            shape(s, "Task band", SQUARE, x0+j*slot, top, slot, plot_h, "F6F8FB")
        for tick in ticks:
            y = py(tick)
            is_reference = tick == reference
            line(s, title+" grid", x0, y, x1, y, SLATE if is_reference else GRID,
                 0.85 if is_reference else 0.52, is_reference)
            tick_text = f"{tick:.{decimals}f}".replace("-", "−")
            label(s, tick_text, panel_x, y-0.105, 0.37, 0.21, 9.5,
                  color=SLATE, align=PP_ALIGN.RIGHT)

        line(s, "Drug regime divider", x0+2*slot, top-0.06, x0+2*slot, bottom,
             "94A3B8", 0.85, True)
        line(s, "Metric axis", x0, top, x0, bottom, AXIS, 0.80)
        line(s, "Task axis", x0, bottom, x1, bottom, AXIS, 0.80)
        if key == "drug_pds":
            label(s, "chance = 0.5", x0+0.05, py(reference)+0.045,
                  1.22, 0.21, 9.5, color=SLATE)

        task_short = {"combo": "combo", "new_line": "new\nline", "new_drug": "new\ndrug", "double_new": "double\nnew"}
        for j, task in enumerate(TASKS):
            center = x0+(j+0.5)*slot
            lbl_sh = label(s, task_short[task], x0+j*slot, bottom+0.04, slot, 0.34, 9.5, align=PP_ALIGN.CENTER)
            lbl_sh.text_frame.word_wrap = True
            models = active_models(task)
            positions = {
                model.key: center+(n-(len(models)-1)/2)*slot*0.098
                for n, model in enumerate(models)
            }
            for model in models[1:]+models[:1]:
                estimate = data[model.key, task, key]
                x = positions[model.key]
                upper, lower = py(estimate.high), py(estimate.low)
                line(s, "Hierarchical 95% CI", x, upper, x, lower, model.color, 1.10)
                for y in (upper, lower):
                    line(s, "CI cap", x-0.024, y, x+0.024, y, model.color, 0.85)
                marker(s, model, x, py(estimate.point),
                       0.068 if model.key == "pertrake" else 0.062)


def panel_d(s):
    with (ROOT / "fig2d_scaling_1x3.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    lookup = {m.key: m for m in MODELS}
    methods = [("pertrake","pertrake"), ("fingerprint","fingerprint_nn"),
               ("protocol","protocol_baseline"), ("cellflow","cellflow")]
    panel_letter(s, "d", .20, 12.42)
    for (tag, key), x in zip(methods, (3.36,5.03,7.09,9.35)):
        model = lookup[key]
        marker(s, model, x, 12.69, .105)
        label(s,model.name,x+.12,12.57,1.68,.24,10.5,color=model.color,bold=(tag=="pertrake"))
    configs = [
        ("drug","New-drug composite score (↑)","Training drug parents included (%)",2),
        ("line","New-cell-line composite score (↑)","Training cell lines included (%)",5),
        ("combo","New-combination composite score (↑)","Training drug–cell-line pairs included (%)",5)]
    for col,(axis,ylabel,xlabel,step) in enumerate(configs):
        points = [r for r in rows if r["axis"]==axis]
        levels = sorted({float(r["actual_pct"]) for r in points})
        scores = [float(r["score"]) for r in points if r["score"]]
        low = step*math.floor((min(scores)-.35)/step)
        high = step*math.ceil((max(scores)+.45)/step)
        left, right = .88+col*4.40, 4.25+col*4.40
        top, bottom = 13.04, 15.50
        def px(v):
            return left+.075+(right-left-.15)*math.log(v/levels[0])/math.log(100/levels[0])
        def py(v):
            return bottom-(bottom-top)*(v-low)/(high-low)
        label(s,ylabel,left-.73,top,.28,bottom-top,10.5,color=INK,vertical=True,align=PP_ALIGN.CENTER)
        for tick in range(low,high+1,step):
            y=py(tick)
            line(s,"Score guide",left,y,right,y,GRID,.50)
            label(s,str(tick),left-.46,y-.12,.35,.24,10,color=SLATE,align=PP_ALIGN.RIGHT)
        line(s,"Coverage",left,bottom,right,bottom,AXIS,.8)
        line(s,"Composite score",left,top,left,bottom,AXIS,.8)
        for pct in levels:
            x=px(pct)
            line(s,"Tick",x,bottom,x,bottom+.04,AXIS,.72)
            label(s,f"{pct:.1f}".removesuffix(".0"),x-.19,bottom+.08,.38,.21,9.5,color=SLATE,align=PP_ALIGN.CENTER)
        label(s,xlabel,left-.30,bottom+.41,right-left+.46,.26,10.5,color=INK,align=PP_ALIGN.CENTER)
        for tag,key in reversed(methods):
            model=lookup[key]
            previous=None
            for row in sorted((r for r in points if r["model"]==tag),key=lambda r:float(r["actual_pct"])):
                if row["state"]!="done" or not row["score"]:
                    previous=None
                    continue
                point=(px(float(row["actual_pct"])),py(float(row["score"])))
                if previous:
                    line(s,model.name,*previous,*point,model.color,1.8 if tag=="pertrake" else 1.25)
                previous=point
            for row in points:
                if row["model"]==tag and row["state"]=="done" and row["score"]:
                    marker(s,model,px(float(row["actual_pct"])),py(float(row["score"])),.099)


def check_safe_area(slide):
    for sh in slide.shapes:
        w, h = sh.width.inches, sh.height.inches
        cx, cy = sh.left.inches+w/2, sh.top.inches+h/2
        angle = math.radians(sh.rotation)
        co, si = abs(math.cos(angle)), abs(math.sin(angle))
        stroke = sh.line.width
        pad = stroke.inches/2 if stroke is not None else 0
        dx, dy = (w*co+h*si)/2+pad, (h*co+w*si)/2+pad
        if min(cx-dx, SLIDE_W-cx-dx, cy-dy, SLIDE_H-cy-dy) < 0.12:
            raise ValueError(f"Outside slide safe area: {sh.name}")
        if sh.has_text_frame:
            for paragraph in sh.text_frame.paragraphs:
                for run in paragraph.runs:
                    if run.font.size is not None and run.font.size.pt < 9.45:
                        raise ValueError(f"Undersized type: {sh.name}")


def main():
    data = load_results()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(SLIDE_W), Inches(SLIDE_H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)
    panel_a(slide)
    panel_b(slide, data)
    panel_c(slide, data)
    panel_d(slide)
    check_safe_area(slide)
    prs.save(str(OUTPUT))
    print(f"Saved {OUTPUT} ({len(slide.shapes)} editable shapes)")


if __name__ == "__main__":
    main()