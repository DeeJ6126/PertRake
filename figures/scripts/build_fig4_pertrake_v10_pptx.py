# -*- coding: utf-8 -*-
"""Build and export the editable PertRake Figure 4 v10.

Run on Windows with desktop PowerPoint, Arial, Pillow, python-pptx and pywin32.
Place this script alongside build_fig4_pertrake_pptx.py and run it with Python.
"""

import json
import math
import os
import shutil
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import pythoncom
import win32com.client
from PIL import ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


from figure_data_paths import FIG as OUT_ROOT, DATA as SOURCE_DATA
ROOT = SOURCE_DATA
OUTPUT = OUT_ROOT / "fig4_pertrake_ablation_v11.pptx"
PNG = OUT_ROOT / "fig4_pertrake_v11.png"

WIDTH, HEIGHT = 13.333, 11.200
MIN_PT, BODY = 10.2, 10.5
TICK, LEGEND, HEADER = 10.5, 10.8, 11.2

WHITE, INK, TEXT = "FFFFFF", "0F172A", "334155"
TEAL, NAVY, MOSS = "1D7A6B", "1E3A5F", "5F7E1E"
PLUM, SIENNA, PURPLE = "86198F", "8C3B24", "7C3AED"
AMBER, ROSE, SLATE = "D97706", "E11D48", "64748B"
RAW, STEEL, BLUE = "475569", "0369A1", "2563EB"
GRID, STRIP, GUIDE = "E2E8F0", "F1F5F9", "94A3B8"

TASKS = ("combo", "new_line", "new_drug", "double_new")
TASK_LABELS = ("combo", "new\nline", "new\ndrug", "double\nnew")
COUNTS = (1322, 5762, 5562, 984)
QUINTILES = ("Q1", "Q2", "Q3", "Q4", "Q5")

LEFT, CENTER, RIGHT = PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.RIGHT
OVAL, RECT = MSO_SHAPE.OVAL, MSO_SHAPE.RECTANGLE
TRIANGLE, DIAMOND = MSO_SHAPE.ISOSCELES_TRIANGLE, MSO_SHAPE.DIAMOND


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def rgb(color):
    return RGBColor.from_string(color)


def number(value, digits):
    return f"{value:.{digits}f}".replace("-", "−")


def scale(lo, hi, start, end):
    if hi <= lo:
        raise ValueError(f"Empty axis domain [{lo}, {hi}]")
    return lambda v: start + (v - lo) * (end - start) / (hi - lo)


@lru_cache(None)
def face(size, bold):
    filename = "arialbd.ttf" if bold else "arial.ttf"
    directory = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    return ImageFont.truetype(str(directory / filename), round(size * 32))


def text_width(value, size=BODY, bold=False):
    font = face(size, bold)
    return max(font.getlength(s) for s in value.split("\n")) / (32 * 72)


@dataclass(frozen=True)
class Box:
    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top

    def expand(self, pad):
        return Box(self.left - pad, self.top - pad,
                   self.right + pad, self.bottom + pad)

    def contains(self, other):
        eps = 1e-6
        return (self.left - eps <= other.left and self.top - eps <= other.top
                and self.right + eps >= other.right
                and self.bottom + eps >= other.bottom)

    def overlaps(self, other):
        return (max(self.left, other.left) < min(self.right, other.right)
                and max(self.top, other.top) < min(self.bottom, other.bottom))


def box(x, y, w, h):
    return Box(x, y, x + w, y + h)


def clip_segment(p, q, area):
    first, last = 0., 1.
    for a, b, lower, upper in (
        (p[0], q[0], area.left, area.right),
        (p[1], q[1], area.top, area.bottom),
    ):
        delta = b - a
        if abs(delta) < 1e-14:
            if not lower <= a <= upper:
                return None
            continue
        entry, exit_ = sorted(((lower - a) / delta, (upper - a) / delta))
        first, last = max(first, entry), min(last, exit_)
        if first > last:
            return None

    def at(t):
        return p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])

    return at(first), at(last)


@dataclass(frozen=True)
class Style:
    key: str
    label: str
    color: str
    marker: object = None
    fill: object = None
    edge: object = None
    edge_pt: float = 0.
    diameter: float = .074
    weight: float = 0.
    dashed: bool = False
    bold: bool = False


ARMS_A = (
    Style("pertrake", "PertRake", TEAL, OVAL, TEAL, bold=True),
    Style("ko_basal_gate", "No Basal Gate", NAVY, RECT, NAVY),
    Style("no_gene_anchor", "Baseline anchor", MOSS, TRIANGLE, MOSS, diameter=.085),
    Style("ko_poisson_smooth", "No Poisson", PLUM, OVAL, None, PLUM, 1.5),
    Style("ko_post_ipf", "No Post-IPF", SIENNA, DIAMOND, SIENNA, diameter=.086),
)

REFERENCE = Style("pertrake", "PertRake (0)", TEAL, weight=1.45,
                  dashed=True, bold=True)
ARMS_B = (
    Style("delta_no_vae_raw_ipf", "Raw + IPF", RAW,
          OVAL, RAW, diameter=.066, weight=1.45),
    Style("delta_no_vae_eps1e6_ipf", "Raw + ε + IPF", STEEL,
          RECT, WHITE, STEEL, 1.2, .064, 1.45, True),
)

MODELS_C = (
    Style("real", "Real", INK, weight=2.3),
    Style("pertrake", "PertRake", TEAL, weight=1.9, bold=True),
    Style("no_post_ipf", "No Post-IPF", SIENNA, weight=1.6, dashed=True),
    Style("prnet", "PRnet", AMBER, weight=1.4),
    Style("state_st_6k", "STATE-ST", SLATE, weight=1.5),
    Style("perturbnet_morgan", "PerturbNet–Morgan", PURPLE, weight=1.6, dashed=True),
    Style("chemcpa_v2", "chemCPA", ROSE, weight=1.4, dashed=True),
)
C_DRAW_ORDER = ("real", "state_st_6k", "prnet", "pertrake",
                "chemcpa_v2", "perturbnet_morgan", "no_post_ipf")

ARMS_D = (
    Style("hardmask", "HardMask (n = 3)", TEAL, OVAL, TEAL, bold=True),
    Style("dense", "Dense (n = 3)", SLATE, OVAL, SLATE),
)


class Canvas:
    """Native PowerPoint primitives measured in slide-space inches."""

    def __init__(self, slide):
        self.slide = slide
        self.panel = "a"
        self.safe = {
            "a": Box(.025, .025, WIDTH - .025, 3.69),
            "b": Box(.025, 3.76, WIDTH - .025, 7.10),
            "c": Box(.025, 7.16, 7.34, HEIGHT - .025),
            "d": Box(7.36, 7.16, WIDTH - .025, HEIGHT - .025),
        }
        self.objects = []
        self.labels = []
        self.marks = []
        self.strokes = []
        self.intervals = []
        self.strip_ticks = []
        self.strip_means = []

    def finish(self, shape, region, name):
        shape.name = f"{self.panel} | {name}"
        self.objects.append((self.panel, shape.name, region))
        props = shape._element.spPr
        for tag in ("a:effectLst", "a:effectDag"):
            for old in props.findall(qn(tag)):
                props.remove(old)
        props.insert_element_before(
            OxmlElement("a:effectLst"), "a:scene3d", "a:sp3d", "a:extLst"
        )
        return shape

    def start(self, panel, x, y):
        self.panel = panel
        self.text(panel, x, y, .27, .29, size=15., bold=True, color=INK)

    @staticmethod
    def ink(value, x, y, w, h, size=BODY, bold=False, align=LEFT, vertical=False):
        if size < MIN_PT:
            raise ValueError(f"Undersized label {value!r}")
        iw = text_width(value, size, bold)
        ih = len(value.split("\n")) * size * 1.14 / 72
        if vertical:
            iw, ih = ih, iw
        if iw + .003 > w or ih > h + 1e-6:
            raise ValueError(f"{value!r} requires {iw:.3f} × {ih:.3f} in, "
                             f"allocated {w:.3f} × {h:.3f} in")
        offset = {LEFT: 0., CENTER: (w - iw) / 2, RIGHT: w - iw}[align]
        return box(x + offset, y + (h - ih) / 2, iw, ih).expand(.007)

    def text(self, value, x, y, w, h=.21, *, size=BODY, bold=False,
             color=TEXT, align=LEFT, vertical=False):
        area = self.ink(value, x, y, w, h, size, bold, align, vertical)
        sh = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.background()
        sh.line.fill.background()
        tf = sh.text_frame
        tf.clear()
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.word_wrap = False
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = Pt(0)
        if vertical:
            tf._txBody.bodyPr.set("vert", "vert270")
        for i, content in enumerate(value.split("\n")):
            p = tf.add_paragraph() if i else tf.paragraphs[0]
            p.alignment = align
            p.space_before = p.space_after = Pt(0)
            p.line_spacing = Pt(size * 1.14)
            run = p.add_run()
            run.text = content
            run.font.name = "Arial"
            run.font.size = Pt(size)
            run.font.bold = bold
            run.font.color.rgb = rgb(color)
        self.finish(sh, box(x, y, w, h), value.replace("\n", " "))
        self.labels.append((sh.name, area))
        return area

    def shape(self, x, y, w, h, kind, fill, name, *, edge=None, edge_pt=0.,
              group=None, background=False):
        sh = self.slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
        if fill is None:
            sh.fill.background()
        else:
            sh.fill.solid()
            sh.fill.fore_color.rgb = rgb(fill)
        if edge is None:
            sh.line.fill.background()
        else:
            sh.line.color.rgb = rgb(edge)
            sh.line.width = Pt(edge_pt)
        area = box(x, y, w, h).expand(edge_pt / 144 if edge else 0.)
        self.finish(sh, area, name)
        if not background:
            self.marks.append((sh.name, area, group))
        return sh

    def marker(self, style, x, y, name, group=None):
        d = style.diameter
        return self.shape(x - d / 2, y - d / 2, d, d, style.marker, style.fill,
                          name, edge=style.edge, edge_pt=style.edge_pt, group=group)

    def path(self, points, color, weight, dashed=False, *, name):
        points = list(points)
        if len(points) < 2:
            return None
        if len(points) == 2:
            (x, y), (u, v) = points
            sh = self.slide.shapes.add_connector(
                MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y), Inches(u), Inches(v)
            )
        else:
            x, y = points[0]
            builder = self.slide.shapes.build_freeform(Inches(x), Inches(y))
            builder.add_line_segments(
                [(Inches(u), Inches(v)) for u, v in points[1:]], close=False
            )
            sh = builder.convert_to_shape()
            sh.fill.background()
        sh.line.color.rgb = rgb(color)
        sh.line.width = Pt(weight)
        if dashed:
            sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        xs, ys = zip(*points)
        pad = weight / 144
        self.finish(sh, Box(min(xs), min(ys), max(xs), max(ys)).expand(pad), name)
        self.strokes.extend((sh.name, p, q, pad) for p, q in zip(points, points[1:]))
        return sh

    def line(self, x, y, u, v, color=GRID, weight=.55, dashed=False, name="axis"):
        return self.path(((x, y), (u, v)), color, weight, dashed, name=name)

    def estimate(self, style, x, py, record, ident, cap):
        value = record["value"]
        lo, hi = record["ci95"]
        if not all(map(math.isfinite, (value, lo, hi))) or hi < lo:
            raise ValueError(f"Invalid estimate for {ident}: {record}")
        y0, y1 = py(lo), py(hi)
        shapes = [self.line(x, y0, x, y1, style.color, 1.05,
                            name=f"{ident} | CI [{lo:.12g}, {hi:.12g}]")]
        for label, y in (("lower", y0), ("upper", y1)):
            shapes.append(self.line(x - cap, y, x + cap, y, style.color, 1.05,
                                    name=f"{ident} | {label} cap"))
        shapes.append(self.marker(style, x, py(value), f"{ident} | {value:.12g}", ident))
        group = self.slide.shapes.add_group_shape(shapes)
        group.name = f"{self.panel} | {ident} | estimate and 95% CI"
        group._element.grpSpPr.append(OxmlElement("a:effectLst"))
        self.intervals.append((
            ident, Box(x - cap, min(y0, y1), x + cap, max(y0, y1)).expand(1.05 / 144)
        ))

    def collision(self, area, labels):
        for name, region in labels:
            if area.overlaps(region):
                return name
        for name, region, _ in self.marks:
            if area.overlaps(region):
                return name
        for name, p, q, pad in self.strokes:
            if clip_segment(p, q, area.expand(pad)) is not None:
                return name
        return None

    def crowded_tick(self, area):
        for tick in self.strip_ticks:
            exclusion = Box(tick.left - .14, tick.top - .025,
                            tick.right + .14, tick.bottom + .025)
            if area.overlaps(exclusion):
                return True
        return False

    def verify(self):
        for panel, name, area in self.objects:
            if not self.safe[panel].contains(area):
                raise ValueError(f"Outside panel {panel}: {name} {area}")
        for i, (name, area) in enumerate(self.labels):
            other = self.collision(area, self.labels[:i])
            if other is not None:
                raise ValueError(f"Label collision: {name!r} with {other!r}")
        for i, (name, area, _) in enumerate(self.marks):
            for other, region, _ in self.marks[:i]:
                if area.overlaps(region):
                    raise ValueError(f"Mark collision: {name!r} with {other!r}")
        for i, (group, area) in enumerate(self.intervals):
            for other, region in self.intervals[:i]:
                if area.overlaps(region):
                    raise ValueError(f"CI collision: {group!r} with {other!r}")
            for name, region, owner in self.marks:
                if owner != group and area.overlaps(region):
                    raise ValueError(f"CI collision: {group!r} with {name!r}")
        for label, area in self.strip_means:
            if self.crowded_tick(area):
                raise ValueError(f"Strip mean too close to a y-tick: {label}")


def legend(c, styles, left, right, y, gap=.28):
    widths = [text_width(s.label, LEGEND, s.bold) + .032 for s in styles]
    symbols = [.39 if s.weight else .16 for s in styles]
    total = sum(widths) + sum(symbols) + gap * (len(styles) - 1)
    if total > right - left:
        raise ValueError(f"Legend requires {total:.3f} inches")
    x = (left + right - total) / 2
    for s, w, symbol in zip(styles, widths, symbols):
        cy = y + .105
        if s.weight:
            c.line(x, cy, x + .31, cy, s.color, s.weight, s.dashed,
                   name=s.label + " legend line")
        if s.marker is not None:
            c.marker(s, x + (.155 if s.weight else .055), cy, s.label + " legend marker")
        c.text(s.label, x + symbol, y, w, .21, size=LEGEND, bold=s.bold,
               color=s.color if s.bold else TEXT)
        x += symbol + w + gap


def ytick(c, x, y, label, width, gap=.068):
    c.line(x - .036, y, x, y, SLATE, .65)
    return c.text(label, x - width - gap, y - .105, width, .21,
                  size=TICK, align=RIGHT)


def axes(c, r):
    c.line(r.left, r.top, r.left, r.bottom, SLATE, .72)
    c.line(r.left, r.bottom, r.right, r.bottom, SLATE, .72)


def panel_a(c, data):
    c.start("a", .17, .13)
    legend(c, ARMS_A, .20, WIDTH - .20, .17, gap=.42)
    specs = (
        ("deg_log1p_rmse", "DEG RMSE (↓)", (.1507, .4949), (.20, .30, .40, .50), 2),
        ("dose_delta_log1p_rmse", "Dose Δ RMSE (↓)", (.0532, .1252),
         (.06, .08, .10, .12), 2),
        ("line_spec_pearson", "Line Spec r (↑)", (-.1091, .6251),
         (-.1, 0., .2, .4, .6), 1),
        ("swd", "SWD (↓)", (.1159, .5037), (.2, .3, .4, .5), 2),
    )
    for j, (key, title, limits, ticks, digits) in enumerate(specs):
        x0 = .62 + 3.265 * j
        r = Box(x0, .96, x0 + 2.74, 3.105)
        records = {(task, s.key): data["tasks"][task]["arms"][s.key]["metrics"][key]
                   for task in TASKS for s in ARMS_A}
        values = [v for rec in records.values() for v in (*rec["ci95"], rec["value"])]
        lo, hi = min(limits[0], min(values)), max(limits[1], max(values))
        pad = 0.055 * (hi - lo)
        py = scale(lo - pad, hi + pad, r.bottom, r.top)
        cw = r.width / 4
        divider = r.left + 2 * cw
        c.text(title, r.left, .45, r.width, .23, size=HEADER, bold=True,
               color=INK, align=CENTER)
        c.text("Seen Drug", r.left, .705, 2 * cw, .19, color=SLATE, bold=True, align=CENTER)
        c.text("Unseen Drug", divider, .705, 2 * cw, .19, color=SLATE, bold=True, align=CENTER)
        for band_i in (1, 3):
            c.shape(r.left + band_i * cw, r.top, cw, r.height, RECT, "F6F8FB",
                    f"{title} task band {band_i}", background=True)
        for tick in ticks:
            y = py(tick)
            zero = key == "line_spec_pearson" and tick == 0.
            c.line(r.left, y, r.right, y, GUIDE if zero else GRID,
                   .85 if zero else .55, zero, name=title + " reference/grid")
            ytick(c, r.left, y, number(tick, digits), .40)
        c.line(divider, r.top, divider, r.bottom, GUIDE, .75, True,
               name=title + " drug divider")
        axes(c, r)
        for i, (task, label) in enumerate(zip(TASKS, TASK_LABELS)):
            xc = r.left + (i + .5) * cw
            c.line(xc, r.bottom, xc, r.bottom + .035, SLATE, .65)
            c.text(label, xc - cw / 2, r.bottom + .070, cw,
                   .355 if "\n" in label else .19, align=CENTER)
            for slot, s in zip((-2, -1, 0, 1, 2), ARMS_A):
                c.estimate(s, xc + slot * .123, py, records[task, s.key],
                           f"{key} | {task} | {s.key}", .026)


def panel_b(c, data):
    c.start("b", .17, 3.86)
    legend(c, (REFERENCE, *ARMS_B), .20, WIDTH - .20, 3.90, gap=.52)
    top, bottom = 4.61, 6.36
    py = scale(-.020, .046, bottom, top)
    c.text("Δ SWD\n(Ablated − Full)", .10, top - .02,
           .37, bottom - top + .04, color=INK, bold=True, align=CENTER, vertical=True)
    for j, (task, expected_n) in enumerate(zip(TASKS, COUNTS)):
        x0 = 1.08 + j * 3.075
        r = Box(x0, top, x0 + 2.865, bottom)
        n = data["tasks"][task]["n"]
        if n != expected_n:
            raise ValueError(f"{task}: expected {expected_n} conditions, found {n}")
        quintiles = data["tasks"][task]["quintiles_e_cv"]
        c.shape(r.left, 4.225, r.width, .285, RECT, STRIP, task + " header",
                background=True)
        c.text(f"{task} (n = {n:,})", r.left, 4.247, r.width, .24,
               size=HEADER, color=INK, bold=True, align=CENTER)
        for tick in (-.02, -.01, 0., .01, .02, .03, .04):
            y = py(tick)
            if tick == 0.:
                c.line(r.left, y, r.right, y, TEAL, REFERENCE.weight, True,
                       name=task + " PertRake zero reference")
            elif tick != -.02:
                c.line(r.left, y, r.right, y, name=task + " grid")
            if j == 0:
                ytick(c, r.left, y, number(tick, 2), .43)
        axes(c, r)
        px = scale(.68, 5.32, r.left, r.right)
        for i, q in enumerate(QUINTILES, 1):
            x = px(i)
            c.line(x, bottom, x, bottom + .035, SLATE, .65)
            c.text(q, x - .19, bottom + .075, .38, .21, align=CENTER)
        for s, dodge in zip(ARMS_B, (-.08, .08)):
            points = [(px(i + dodge), py(quintiles[q][s.key]["value"]))
                      for i, q in enumerate(QUINTILES, 1)]
            c.path(points, s.color, s.weight, s.dashed, name=f"{task} | {s.label}")
        for s, dodge in zip(ARMS_B, (-.08, .08)):
            for i, q in enumerate(QUINTILES, 1):
                c.estimate(s, px(i + dodge), py, quintiles[q][s.key],
                           f"{task} | {q} | {s.key}", .022)
    c.text("Observed perturbation strength (split-half quintiles)", .52, 6.75,
           WIDTH - 1.04, .235, size=10.8, color=INK, align=CENTER)


def clipped_curve(c, points, region, style, suffix):
    run = []

    def flush():
        if len(run) >= 2:
            c.path(run, style.color, style.weight, style.dashed,
                   name=f"{style.label} | {suffix}")
        run.clear()

    for p, q in zip(points, points[1:]):
        visible = clip_segment(p, q, region)
        if visible is None:
            flush()
            continue
        a, b = visible
        if run and math.dist(run[-1], a) > 1e-8:
            flush()
        if not run:
            run.append(a)
        if math.dist(run[-1], b) > 1e-10:
            run.append(b)
    flush()


def curve_axes(c, r, px, py, xticks, yticks):
    axes(c, r)
    for value, label in xticks:
        x = px(value)
        c.line(x, r.bottom, x, r.bottom, r.bottom, SLATE) if False else c.line(
            x, r.bottom, x, r.bottom + .04, SLATE, .65)
        w = text_width(label, TICK) + .03
        c.text(label, x - w / 2, r.bottom + .065, w, .21, size=TICK, align=CENTER)
    for value, label in yticks:
        ytick(c, r.left, py(value), label, .34)


def panel_c(c, base, extra):
    c.start("c", .17, 7.24)
    legend(c, MODELS_C[:4], .20, 7.23, 7.36, gap=.22)
    legend(c, MODELS_C[4:], .20, 7.23, 7.64, gap=.32)

    task = base["tasks"]["new_drug"]
    models = dict(task["models"])
    supplement = extra["tasks"]["new_drug"]
    extra_models = supplement.get("models", supplement)
    for key in ("prnet", "perturbnet_morgan", "chemcpa_v2", "state_st_6k"):
        models[key] = extra_models[key]
    centers = task.get("z_centers", base.get("z_centers"))
    styles = {s.key: s for s in MODELS_C}
    mv = Box(.88, 8.60, 3.50, 10.48)
    zero = Box(4.40, 8.65, 7.14, 10.48)
    px = scale(-2.7, .35, mv.left, mv.right)
    py = scale(-2.8, .40, mv.bottom, mv.top)
    zx = scale(.35, 1., zero.left, zero.right)
    zy = scale(0., 1.18, zero.bottom, zero.top)

    for title, r in (("Gene-level mean–variance", mv),
                     ("Exact zero fraction per cell", zero)):
        c.text(title, r.left - .03, 8.10, r.width + .06, .25,
               size=HEADER, bold=True, color=INK, align=CENTER)
    logs = ((-2., "10⁻²"), (-1., "10⁻¹"), (0., "10⁰"))
    curve_axes(c, mv, px, py, logs, logs)
    curve_axes(c, zero, zx, zy, [(t, number(t, 1)) for t in (.4, .6, .8, 1.)],
               [(t, number(t, 1)) for t in (0., .5, 1.)])

    for key in C_DRAW_ORDER:
        s, model = styles[key], models[key]
        xs, ys = model["mv"]["x"], model["mv"]["y"]
        if len(xs) != len(ys):
            raise ValueError(f"{key}: mean–variance coordinate lengths differ")
        points = [(px(math.log10(x)), py(math.log10(y))) for x, y in zip(xs, ys)]
        clipped_curve(c, points, mv, s, "mean–variance")

        bins = centers
        if key in ("chemcpa_v2", "state_st_6k"):
            bins = supplement.get("z_centers", extra.get("z_centers", bins))
        bins = model["zeros"].get("z_centers", bins)
        density = model["zeros"]["density"]
        if bins is None or len(bins) != len(density):
            raise ValueError(f"{key}: density and zero-fraction bin counts differ")
        peak = max(density)
        if peak <= 0:
            raise ValueError(f"{key}: density must have a positive peak")
        points = [(zx(x), zy(y / peak)) for x, y in zip(bins, density)]
        clipped_curve(c, points, zero, s, "exact zero fraction")

    c.text("Gene variance\n(log1p CP10K)", .085, mv.top, .36, mv.height,
           bold=True, color=INK, align=CENTER, vertical=True)
    c.text("Density (peak = 1)", 3.67, zero.top, .20, zero.height,
           bold=True, color=INK, align=CENTER, vertical=True)
    c.text("Gene mean (log1p CP10K)", mv.left, 10.83, mv.width, .23,
           color=INK, align=CENTER)
    c.text("Fraction of genes with zero expression", zero.left - .14, 10.83,
           zero.width + .28, .23, color=INK, align=CENTER)


def panel_d(c, data):
    c.start("d", 7.45, 7.24)
    legend(c, ARMS_D, 7.45, 13.17, 7.40, gap=.40)

    rows = {}
    for style in ARMS_D:
        arm_rows = [row for row in data["per_vae"] if row["arm"] == style.key]
        if len(arm_rows) != 3:
            raise ValueError(f"{style.key}: expected 3 per_vae records, found {len(arm_rows)}")
        rows[style.key] = arm_rows

    specs = (
        (7.45, 9.25, "Basal DMSO\ncSWD (↓)", ("basal_cswd",),
         (.030, .048), (.032, .038, .044)),
        (9.34, 11.14, "Basal NMF\nco-expr MAE (↓)", ("basal_nm_mae",),
         (.040, .045), (.041, .043, .045)),
        (11.23, 13.17, "Downstream\ncSWD (↓)", ("down_cswd_q1", "down_cswd_q5"),
         (.055, .072), (.056, .064, .072)),
    )

    for left, right, title, metrics, (lo, hi), ticks in specs:
        r = Box(left + .47, 8.26, right - .02, 10.56)
        py = scale(lo, hi, r.bottom, r.top)
        c.text(title, left, 7.72, right - left, .42, size=HEADER,
               bold=True, color=INK, align=CENTER)
        axes(c, r)
        for tick in ticks:
            area = ytick(c, r.left, py(tick), number(tick, 3), .40, gap=.070)
            c.strip_ticks.append(area)

        paired = len(metrics) == 2
        group_width = r.width / len(metrics)
        for group_index, metric in enumerate(metrics):
            center = r.left + (group_index + .5) * group_width
            if paired:
                c.text(("Q1", "Q5")[group_index], center - .22, 10.63, .44, .22,
                       align=CENTER)
            for arm_index, style in enumerate(ARMS_D):
                xc = center + (arm_index - .5) * group_width * (.48 if paired else .52)
                values = [float(row[metric]) for row in rows[style.key]]
                if not all(lo <= v <= hi for v in values):
                    raise ValueError(f"{metric} | {style.key}: outside [{lo}, {hi}]: {values}")
                avg = mean(values)
                ym = py(avg)
                ys = [py(v) for v in values]
                half_bar = .128 if paired else .17
                ident = f"{metric} | {style.key}"
                c.line(xc - half_bar, ym, xc + half_bar, ym, style.color, 1.9,
                       name=f"{ident} | mean {avg:.12g}")
                for k, (row, value, y) in enumerate(zip(rows[style.key], values, ys)):
                    x = xc + (k - 1) * .078
                    c.shape(x - .029, y - .029, .058, .058, OVAL, style.color,
                            f"{ident} | {row.get('tag', k + 1)} | {value:.12g}",
                            edge=WHITE, edge_pt=.45)
                if not paired:
                    arm_name = ("HardMask", "Dense")[arm_index]
                    w = text_width(arm_name, BODY, style.bold) + .035
                    c.text(arm_name, xc - w / 2, 10.63, w, .22, bold=style.bold,
                           color=style.color, align=CENTER)
                    label = number(avg, 4)
                    w = text_width(label, BODY, style.bold) + .035
                    h = .21
                    for top in (min(ys) - .10 - h, max(ys) + .10):
                        ink = c.ink(label, xc - w / 2, top, w, h,
                                    bold=style.bold, align=CENTER)
                        if r.contains(ink) and not c.crowded_tick(ink):
                            c.text(label, xc - w / 2, top, w, h, bold=style.bold,
                                   color=style.color, align=CENTER)
                            c.strip_means.append((label, ink))
                            break
                    else:
                        raise ValueError(f"No clear numeric label position for {ident}")


def powerpoint_labels(shapes):
    for index in range(1, shapes.Count + 1):
        shape = shapes.Item(index)
        if shape.Type == 6:  # msoGroup
            yield from powerpoint_labels(shape.GroupItems)
        elif shape.HasTextFrame and shape.TextFrame.HasText:
            tr = shape.TextFrame.TextRange
            if tr.Text.strip():
                bounds = box(float(tr.BoundLeft), float(tr.BoundTop),
                             float(tr.BoundWidth), float(tr.BoundHeight))
                if bounds.width <= 0 or bounds.height <= 0:
                    raise ValueError(f"PowerPoint returned empty text bounds for {shape.Name!r}")
                yield shape.Name, bounds


def export_and_verify(pptx_path, png_path, expected_labels):
    pythoncom.CoInitialize()
    app = presentation = None
    owned_app = False
    try:
        app = win32com.client.DispatchEx("PowerPoint.Application")
        owned_app = app.Presentations.Count == 0
        presentation = app.Presentations.Open(str(pptx_path), -1, 0, 0)
        slide = presentation.Slides.Item(1)
        with TemporaryDirectory(dir=png_path.parent) as temporary:
            staged_png = Path(temporary) / png_path.name
            slide.Export(str(staged_png), "PNG", round(WIDTH * 300), round(HEIGHT * 300))
            labels = list(powerpoint_labels(slide.Shapes))
            if len(labels) != expected_labels:
                raise ValueError(f"PowerPoint measured {len(labels)} of {expected_labels} labels")
            overlaps = [
                f"{first!r} with {second!r}"
                for (first, a), (second, b) in combinations(labels, 2)
                if a.overlaps(b)
            ]
            if overlaps:
                raise ValueError(f"{len(overlaps)} PowerPoint text overlaps:\n" +
                                 "\n".join(overlaps))
            staged_png.replace(png_path)
        print(f"PowerPoint verified {len(labels)} text labels: 0 overlaps")
    finally:
        try:
            if presentation is not None:
                presentation.Close()
        finally:
            try:
                if owned_app and app.Presentations.Count == 0:
                    app.Quit()
            finally:
                pythoncom.CoUninitialize()


def main():
    a = load("fig4a_cluster_bootstrap.json")
    b = load("fig4b_full_4task_summary.json")
    c_base = load("pertrake_fig4c_3x3.json")
    c_extra = load("fig4c_all_baselines.json")
    d = load(Path("pertrake_new_figs") / "exp2_vae_bio_referee_summary.json")

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(WIDTH), Inches(HEIGHT)
    prs.core_properties.title = "PertRake | Figure 4 v10"
    prs.core_properties.subject = "Ablations, distribution fidelity and Stage-0 VAE comparison"
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)
    slide.shapes.turbo_add_enabled = True

    canvas = Canvas(slide)
    panel_a(canvas, a)
    panel_b(canvas, b)
    panel_c(canvas, c_base, c_extra)
    panel_d(canvas, d)
    canvas.verify()
    prs.save(str(OUTPUT))
    export_and_verify(OUTPUT, PNG, len(canvas.labels))
    print(OUTPUT, PNG)


if __name__ == "__main__":
    main()
