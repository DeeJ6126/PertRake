"""Generate the editable PertRake Figure 1 with the pathway–residual VAE expanded."""

from math import cos, exp, pi, sin
from pathlib import Path
from xml.sax.saxutils import escape

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt


OUTPUT = Path(__file__).resolve().parents[1] / "fig1_pertrake_architecture_v16.pptx"
PAGE_W, PAGE_H = 13.333, 7.140

WHITE = "FFFFFF"
INK = "0F172A"
TEXT = "334155"
SLATE = "475569"
BORDER = "CBD5E1"
TEAL = "1D7A6B"
DARK = "12403C"
TEAL_LIGHT = "F0FAF7"
TEAL_MID = "D6EFE7"
AMBER = "D97706"
OCHRE = "9A4E08"
AMBER_MID = "FDECD6"
AMBER_LIGHT = "FFFBF5"
BLUE = "2B6CB0"
BLUE_MID = "DCEBFA"
CORAL = "C9563C"
INDIGO = "4F5685"
INDIGO_LIGHT = "EEF1FA"
WARM_EDGE = "D99A55"

SANS_FONT = "Arial"
MATH_FONT = "Cambria Math"

NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_A14 = "http://schemas.microsoft.com/office/drawing/2010/main"
NS_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
NS_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"

DRUG_COLORS = ("B45309", "D97706", "E69138", "F1B263", "F7CE96")
CELL_COLORS = ("2B6CB0", "4685B8", "68A4C8", "5FA896", "94C9BC")
FUSED_COLORS = ("C76818", "DF943E", "A3AB7D", "539A8B", "377BA6")
DOSED_COLORS = ("B35710", "D4802A", "7D9E7A", "398B82", "276A9B")
SUPPORT_COLORS = ("B8D9EA", "85B9D6", "5A97BE", "3B7EA8", "9AC7DF")
RAKED_COLORS = ("D6EFE7", "8EC9BC", "67A8A0", "438F82", "AEDBCF")
COUNT_COLORS = (WHITE, "D6EFE7", "ACD7CB", "65A99A", TEAL)
OUTPUT_COLORS = ("DF9E45", "96B47C", "D8B979", "4D8A76", "BC863C")

TAG_X = .52
TEAL_BOTTOM = 4.31
AMBER_TOP = 4.69
RETURN_Y = (TEAL_BOTTOM + AMBER_TOP) / 2

COL_TOP, COL_BOT = 5.02, 6.86
COL_H = COL_BOT - COL_TOP
ENCODER_H = .84
FUSION_X, FUSION_RIGHT = 3.62, 6.75
GENE_X, GENE_RIGHT = 6.96, 12.78
FLOW_Y = 6.055
RAKING_Y = 3.46
EPS = 1e-6


def check_bounds(name, x, y, w, h):
    if min(w, h) < 0 or min(x, y) < -EPS:
        raise ValueError(f"Invalid bounds for {name}: {(x, y, w, h)}")
    if x + w > PAGE_W + EPS or y + h > PAGE_H + EPS:
        raise ValueError(f"Off-slide object {name}: {(x, y, w, h)}")


def overlap(r, s):
    x, y, w, h = r
    u, v, a, b = s
    return (min(x + w, u + a) - max(x, u) > EPS and
            min(y + h, v + b) - max(y, v) > EPS)


def enters_rect(a, b, rect):
    """Clip a segment to a rectangle's interior, allowing contact at a port."""
    x, y, w, h = rect
    lo, hi = 0.0, 1.0
    for start, end, low, high in (
        (a[0], b[0], x + EPS, x + w - EPS),
        (a[1], b[1], y + EPS, y + h - EPS),
    ):
        delta = end - start
        if abs(delta) < EPS:
            if not low <= start <= high:
                return False
        else:
            t0, t1 = sorted(((low - start) / delta, (high - start) / delta))
            lo, hi = max(lo, t0), min(hi, t1)
            if lo > hi:
                return False
    return True


def crosses(a, b, c, d):
    ax, ay = b[0] - a[0], b[1] - a[1]
    bx, by = d[0] - c[0], d[1] - c[1]
    dx, dy = c[0] - a[0], c[1] - a[1]
    det = ax * by - ay * bx
    if abs(det) > EPS:
        t = (dx * by - dy * bx) / det
        u = (dx * ay - dy * ax) / det
        return EPS < t < 1 - EPS and EPS < u < 1 - EPS
    if abs(dx * ay - dy * ax) > EPS:
        return False
    axis = 0 if abs(ax) >= abs(ay) else 1
    p, q = sorted((a[axis], b[axis]))
    r, s = sorted((c[axis], d[axis]))
    return min(q, s) - max(p, r) > EPS


class Figure:
    def __init__(self, slide):
        self.slide = slide
        self.labels = []
        self.icons = []
        self.barriers = []
        self.routes = []
        self.columns = {}

    def icon(self, name, x, y, w, h):
        self.icons.append((name, (x, y, w, h)))

    def barrier(self, name, x, y, w, h):
        # A compound node may contain its own text and icons.
        self.barriers.append((name, (x, y, w, h)))

    def verify(self):
        for name, (top, bottom) in self.columns.items():
            if abs(top - COL_TOP) > EPS or abs(bottom - COL_BOT) > EPS:
                raise ValueError(f"Misaligned amber column: {name}")

        foreground = self.labels + self.icons
        for i, (name, rect) in enumerate(foreground):
            check_bounds(name, *rect)
            for other, bounds in foreground[i + 1:]:
                if overlap(rect, bounds):
                    raise ValueError(f"Overlapping foreground: {name} / {other}")

        obstacles = foreground + self.barriers
        segments = []
        for name, pts in self.routes:
            for a, b in zip(pts, pts[1:]):
                if a == b:
                    raise ValueError(f"Empty segment in {name}")
                for other, rect in obstacles:
                    if enters_rect(a, b, rect):
                        raise ValueError(f"{name} enters {other}")
                for other, c, d in segments:
                    if crosses(a, b, c, d):
                        raise ValueError(f"Crossing connectors: {name} / {other}")
                segments.append((name, a, b))


def rgb(value):
    return RGBColor.from_string(value)


def no_shadow(shape):
    shape.shadow.inherit = False
    props = shape._element.spPr
    for old in list(props.findall(f"{{{NS_A}}}effectLst")):
        props.remove(old)
    props.append(OxmlElement("a:effectLst"))
    return shape


def paint(shape, fill, stroke=None, width=1.0):
    if fill is None:
        shape.fill.background()
    else:
        shape.fill.solid()
        shape.fill.fore_color.rgb = rgb(fill)
    if stroke is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = rgb(stroke)
        shape.line.width = Pt(width)
    return no_shadow(shape)


def primitive(f, kind, name, x, y, w, h, fill, stroke=None, width=1.0):
    check_bounds(name, x, y, w, h)
    sh = f.slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.name = name
    return paint(sh, fill, stroke, width)


def add_box(f, name, x, y, w, h, fill, stroke=None, width=1.0, radius=.09):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = primitive(f, kind, name, x, y, w, h, fill, stroke, width)
    if radius:
        sh.adjustments[0] = radius
    return sh


def oval(f, name, cx, cy, w, h, fill, stroke=None, width=1.0):
    return primitive(f, MSO_SHAPE.OVAL, name, cx - w / 2, cy - h / 2,
                     w, h, fill, stroke, width)


def text_frame(f, name, x, y, w, h):
    check_bounds(name, x, y, w, h)
    f.labels.append((name, (x, y, w, h)))
    box = f.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    box.name = name
    no_shadow(box)
    frame = box.text_frame
    frame.clear()
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.word_wrap = False
    frame.margin_left = frame.margin_right = Inches(.012)
    frame.margin_top = frame.margin_bottom = 0
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    return frame


def label(f, name, x, y, w, h, value, size=9.5, color=TEXT,
          bold=False, align=PP_ALIGN.CENTER):
    lines = value.split("\n")
    if size < 7.5 or len(lines) * size * 1.13 > h * 72 + EPS:
        raise ValueError(f"Text height or font size invalid for {name}")
    frame = text_frame(f, name, x, y, w, h)
    for i, content in enumerate(lines):
        p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        p.alignment = align
        p.space_before = p.space_after = Pt(0)
        p.line_spacing = Pt(size * 1.13)
        p.font.name = SANS_FONT
        p.font.size = Pt(size)
        run = p.add_run()
        run.text = content
        run.font.name = SANS_FONT
        run.font.size = Pt(size)
        run.font.color.rgb = rgb(color)
        run.font.bold = bold


def math_props(size, color):
    return (
        f'<a:rPr lang="en-US" sz="{round(size * 100)}">'
        f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
        f'<a:latin typeface="{MATH_FONT}"/></a:rPr>'
    )


def accent(body, mark):
    return (
        f'<m:acc><m:accPr><m:chr m:val="{mark}"/></m:accPr>'
        f'<m:e>{body}</m:e></m:acc>'
    )


def subscript(base, suffix):
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{suffix}</m:sub></m:sSub>"


class Math:
    def __init__(self, size=10.0, color=INK):
        self.size, self.color = size, color

    def run(self, text, style="i"):
        return (
            f'<m:r><m:rPr><m:sty m:val="{style}"/></m:rPr>'
            f'{math_props(self.size, self.color)}'
            f'<m:t xml:space="preserve">{escape(text)}</m:t></m:r>'
        )

    def op(self, text):
        return self.run(text, "p")

    def hat(self, base):
        return accent(self.run(base), "&#x0302;")

    def tilde(self, base):
        return accent(self.run(base), "&#x0303;")

    def sub(self, base, index, italic=False):
        suffix = self.run(index) if italic else self.op(index)
        return subscript(self.run(base), suffix)

    def target(self, gene=False):
        suffix = self.op("pert,") + self.run("j") if gene else self.op("pert")
        return subscript(self.hat("π"), suffix)

    def shift(self):
        return self.op("Δ") + subscript(self.hat("μ"), self.run("g"))

    def fraction(self, numerator, denominator):
        return (
            "<m:f><m:fPr><m:type m:val=\"bar\"/></m:fPr>"
            f"<m:num>{numerator}</m:num><m:den>{denominator}</m:den></m:f>"
        )


def add_omml_box(f, name, x, y, w, h, m, body, fallback):
    if m.size < 7.5:
        raise ValueError(f"Undersized math in {name}")
    frame = text_frame(f, name, x, y, w, h)
    p = frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.space_before = p.space_after = Pt(0)
    p.font.name = MATH_FONT
    p.font.size = Pt(m.size)
    p._p.append(parse_xml(
        f'<mc:AlternateContent xmlns:mc="{NS_MC}" xmlns:a="{NS_A}" '
        f'xmlns:a14="{NS_A14}" xmlns:m="{NS_M}">'
        '<mc:Choice Requires="a14"><a14:m><m:oMathPara>'
        '<m:oMathParaPr><m:jc m:val="center"/></m:oMathParaPr>'
        f'<m:oMath>{body}</m:oMath></m:oMathPara></a14:m></mc:Choice>'
        f'<mc:Fallback><a:r>{math_props(m.size, m.color)}'
        f'<a:t>{escape(fallback)}</a:t></a:r></mc:Fallback>'
        '</mc:AlternateContent>'
    ))


def line(f, a, b, color, width=1.1, head=False, dashed=False, name="Line"):
    for x, y in (a, b):
        check_bounds(name, x, y, 0, 0)
    sh = f.slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(a[0]), Inches(a[1]), Inches(b[0]), Inches(b[1])
    )
    sh.name = name
    sh.line.color.rgb = rgb(color)
    sh.line.width = Pt(width)
    if dashed:
        sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    if head:
        end = OxmlElement("a:tailEnd")
        end.set("type", "triangle")
        end.set("w", "med")
        end.set("len", "sm")
        sh._element.spPr.get_or_add_ln().append(end)
    return no_shadow(sh)


def route(f, name, pts, color, width=1.25, head=True, dashed=False):
    f.routes.append((name, pts))
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        line(f, a, b, color, width, head and i == len(pts) - 2, dashed, name)


def arrow(f, name, a, b, color, width=1.25):
    route(f, name, (a, b), color, width)


def freeform(f, name, pts, fill, stroke, width, closed=False):
    units = 100000
    for x, y in pts:
        check_bounds(name, x, y, 0, 0)
    points = [(round(x * units), round(y * units)) for x, y in pts]
    builder = f.slide.shapes.build_freeform(*points[0], scale=Inches(1) / units)
    builder.add_line_segments(points[1:], close=closed)
    sh = builder.convert_to_shape()
    sh.name = name
    return paint(sh, fill, stroke, width)


def add_smooth_curve(f, name, pts, color, width=1.6):
    return freeform(f, name, pts, None, color, width)


def section_tag(f, y, w, value, color):
    add_box(f, value + " tab", TAG_X, y, w, .30, color, radius=.18)
    label(f, value, TAG_X + .04, y, w - .08, .30, value, 10.65, WHITE, True)
    f.barrier(value + " tab", TAG_X, y, w, .30)


def add_trapezoid(f, name, x, y, w, h, encoder, fill, edge):
    inset = .17 * h
    if encoder:
        pts = [(x, y), (x + w, y + inset), (x + w, y + h - inset), (x, y + h)]
    else:
        pts = [(x, y + inset), (x + w, y), (x + w, y + h), (x, y + h - inset)]
    freeform(f, name, pts, fill, edge, 1.30, True)
    f.barrier(name, x, y, w, h)


def add_vec_bar(f, name, x, y, w, h, colors, edge):
    add_box(f, name, x, y, w, h, WHITE, edge, .80, .07)
    pad, gap = .015, .008
    tile = (h - 2 * pad - (len(colors) - 1) * gap) / len(colors)
    for i, color in enumerate(colors):
        add_box(f, f"{name} tile {i + 1}", x + pad, y + pad + i * (tile + gap),
                w - 2 * pad, tile, color, radius=0)
    f.icon(name, x, y, w, h)


def add_expr_strip(f, x, y, w, h, perturbed=False):
    if perturbed:
        colors = ("C98B38", "6E9E7A", "DF9E45", "D8B979",
                  "4D8A76", "BC863C", "96B47C", "A97A3E")
    else:
        colors = ("3B7EA8", "5A97BE", "85B9D6", "B8D9EA",
                  "64A9C7", "3D84AE", "9AC7DF", "5292B9")
    add_vec_bar(f, "Perturbed expression" if perturbed else "Control expression",
                x, y, w, h, colors, "7D6B44" if perturbed else "517896")


def add_latent_bar(f, x, y, w, h):
    colors = ("3F78A3", "4881A9", "538AB0", "5994B3", "5F9CB6", "67A8B7",
              "6EAEB1", "73B3B2", "79B9B2", "7FBCB6", "86C2BA", "8EC9BC",
              "E0A64C", "E7B465", "ECBC74", "F3CF98")
    add_vec_bar(f, "Pathway and residual latent", x, y, w, h, colors, SLATE)
    pad, gap = .015, .008
    tile = (h - 2 * pad - 15 * gap) / 16
    split = y + pad + 12 * (tile + gap) - gap / 2
    bx = x + w + .095
    for top, bottom, text, color in (
        (y + pad, split - .020, "768 Pathway", BLUE),
        (split + .020, y + h - pad, "256 Residual", OCHRE),
    ):
        line(f, (bx, top), (bx, bottom), color, .83)
        for yy in (top, bottom):
            line(f, (bx - .045, yy), (bx, yy), color, .83)
        label(f, text, bx + .045, (top + bottom) / 2 - .12, 1.03, .24,
              text, 10.5, color, True, PP_ALIGN.LEFT)


def add_cell_cluster(f, x, cy, scale=1.0, perturbed=False):
    cells = ((.24, -.15, .34), (.54, -.17, .32), (.70, .04, .34),
             (.22, .09, .33), (.46, .03, .39))
    if perturbed:
        fills = ("F6E5C5", "D9E6CA", "EFE0BE", "E6E5C4", "E3DFB9")
        edges = ("B88B4A", "7E9B63", "AE8244", "959254", "8D8B4C")
        nuclei = ("876026", "516C3A", "7E5822", "676531", "5D5B2B")
    else:
        fills = ("D7EFEA", "C3E5DC", "DDF2EC", "CAE9E1", "B5DDD2")
        edges = ("5D998D",) * 4 + ("498276",)
        nuclei = ("447D71",) * 4 + ("2F6459",)
    for i, (dx, dy, d) in enumerate(cells):
        u, v, d = x + dx * scale, cy + dy * scale, d * scale
        oval(f, "Cell body", u, v, d, .93 * d, fills[i], edges[i], .85)
        oval(f, "Nucleus", u + .03 * d, v - .04 * d, .36 * d, .32 * d, nuclei[i])
    f.icon("Cell cluster", x + .05 * scale, cy - .325 * scale,
           .825 * scale, .575 * scale)


def add_matrix_grid(f, name, x, y, w, h, colors, pattern=None):
    if pattern is None:
        pattern = ((1, 3, 0, 2, 4, 1), (2, 0, 4, 1, 2, 3),
                   (0, 2, 1, 4, 3, 0), (3, 1, 2, 0, 1, 4))
    add_box(f, name, x, y, w, h, WHITE, colors[3], .78, .06)
    rows, cols = len(pattern), len(pattern[0])
    pad, gap = .055 * min(w, h), min(.012, .13 * min(w / cols, h / rows))
    cw = (w - 2 * pad - (cols - 1) * gap) / cols
    ch = (h - 2 * pad - (rows - 1) * gap) / rows
    for i, row in enumerate(pattern):
        for j, idx in enumerate(row):
            add_box(f, f"{name} {i + 1},{j + 1}",
                    x + pad + j * (cw + gap), y + pad + i * (ch + gap),
                    cw, ch, colors[idx], radius=0)
    f.icon(name, x, y, w, h)


def add_bars(f, name, x, y, w, h, values, colors):
    add_box(f, name, x, y, w, h, WHITE, BORDER, .78, .08)
    pad, gap = .034, .016
    bw = (w - 2 * pad - (len(values) - 1) * gap) / len(values)
    bottom = y + h - pad
    line(f, (x + pad, bottom), (x + w - pad, bottom), BORDER, .55)
    for i, value in enumerate(values):
        if value:
            bh = value * (h - 2 * pad)
            add_box(f, name + " bin", x + pad + i * (bw + gap), bottom - bh,
                    bw, bh, colors[i % len(colors)], radius=0)
    f.icon(name, x, y, w, h)


def add_mlp_icon(f, name, x, y, w, h, input_colors, output_colors, fusion=False):
    add_box(f, name, x, y, w, h, WHITE, BORDER, .90, .08)
    if fusion:
        # Both colored input nodes sit cleanly inside the MLP frame so arrows enter inside.
        inputs = [(x + w * .27, y + .25 * h), (x + w * .27, y + .75 * h)]
    else:
        inputs = [(x + w * .24, y + h * k) for k in (.22, .50, .78)]
    outputs = [(x + w * .76, y + h * k) for k in (.16, .39, .61, .84)]
    for a in inputs:
        for b in outputs:
            line(f, a, b, "C0C8D2", .53, name="MLP weight")

    d = min(.085, .16 * h)
    for i, (cx, cy) in enumerate(inputs):
        fill, edge = input_colors[i]
        oval(f, name + " input", cx, cy, d, d, fill, edge, .82)
    for cx, cy in outputs:
        oval(f, name + " output", cx, cy, d, d, *output_colors, .74)

    if fusion:
        f.icon(name, x + w * .27 - d / 2, y, w - (w * .27 - d / 2), h)
        return [(cx - d / 2 - .010, cy) for cx, cy in inputs]
    f.icon(name, x, y, w, h)
    return []


def add_aspirin_icon(f, cx, cy):
    length, bx, by = .092, cx - .075, cy - .015

    def step(p, deg, scale=1.0):
        a = deg * pi / 180
        return p[0] + length * scale * cos(a), p[1] + length * scale * sin(a)

    def bond(a, b, double=False):
        if not double:
            line(f, a, b, OCHRE, 1.0, name="Molecular bond")
            return
        dx, dy = b[0] - a[0], b[1] - a[1]
        k = .010 / (dx * dx + dy * dy) ** .5
        for sign in (-1, 1):
            ox, oy = -sign * dy * k, sign * dx * k
            line(f, (a[0] + ox, a[1] + oy), (b[0] + ox, b[1] + oy),
                 OCHRE, .73, name="Carbonyl bond")

    ring = [step((bx, by), a) for a in (-90, -30, 30, 90, 150, 210)]
    for i, a in enumerate(ring):
        b = ring[(i + 1) % 6]
        bond(a, b)
        if i % 2 == 0:
            bond((bx + .72 * (a[0] - bx), by + .72 * (a[1] - by)),
                 (bx + .72 * (b[0] - bx), by + .72 * (b[1] - by)))
    acid = step(ring[1], -30, .92)
    acid_o, hydroxyl = step(acid, -90, .85), step(acid, 30, .85)
    ester = step(ring[2], 30, .88)
    acetyl = step(ester, 90, .85)
    ester_o, methyl = step(acetyl, 150, .82), step(acetyl, 30, .82)
    for a, b, double in ((ring[1], acid, False), (acid, acid_o, True),
                         (acid, hydroxyl, False), (ring[2], ester, False),
                         (ester, acetyl, False), (acetyl, ester_o, True),
                         (acetyl, methyl, False)):
        bond(a, b, double)
    for p in (acid_o, hydroxyl, ester, ester_o):
        oval(f, "Oxygen atom", *p, .038, .038, CORAL)
    f.icon("Aspirin", cx - .17, cy - .19, .37, .37)


def add_pill_icon(f, cx, cy):
    angle, radius, half = -pi / 5, .052, .075

    def xy(u, v):
        return cx + u * cos(angle) - v * sin(angle), cy + u * sin(angle) + v * cos(angle)

    for side, start, color in ((1, -pi / 2, "E6A353"), (-1, pi / 2, "FFF0D9")):
        arc = [xy(side * half + radius * cos(start + pi * i / 18),
                  radius * sin(start + pi * i / 18)) for i in range(19)]
        freeform(f, "Dose capsule half", [xy(0, -side * radius), *arc,
                 xy(0, side * radius)], color, OCHRE, .78, True)
    f.icon("Dose capsule", cx - .12, cy - .10, .24, .20)


def junction(f, name, cx, cy, r, symbol, edge, ink):
    oval(f, name, cx, cy, 2 * r, 2 * r, WHITE, edge, 1.15)
    k = r * .47
    if symbol == "×":
        line(f, (cx - k, cy - k), (cx + k, cy + k), ink, 1.15)
        line(f, (cx - k, cy + k), (cx + k, cy - k), ink, 1.15)
    else:
        line(f, (cx - k, cy), (cx + k, cy), ink, 1.15)
        line(f, (cx, cy - k), (cx, cy + k), ink, 1.15)
    f.icon(name, cx - r, cy - r, 2 * r, 2 * r)


def add_scaling_icon(f, name, cx, cy):
    x, y = cx - .39, cy - .205
    add_matrix_grid(f, name, x, y, .70, .43, RAKED_COLORS)
    arrow(f, name + " row direction", (x + .035, y - .075),
          (x + .665, y - .075), TEAL, 1.02)
    arrow(f, name + " column direction", (x + .78, y + .015),
          (x + .78, y + .415), INDIGO, 1.02)


def draw_hero(f):
    hx, hy, hw, hh = 8.08, .48, 2.64, 1.06
    center = hx + hw / 2
    add_box(f, "Calibrated Poisson-IPF hero", hx, hy, hw, hh,
            "E6F4F1", TEAL, 1.65, .09)
    add_box(f, "Zero-parameter tag", center - .50, .32, 1.00, .28, TEAL, radius=.18)
    label(f, "Zero-parameter label", center - .48, .32, .96, .28,
          "0 Params", 10.0, WHITE, True)
    label(f, "Hero title", hx + .07, .635, hw - .14, .25,
          "Calibrated Poisson-IPF", 11.5, DARK, True)

    pattern = ((1, 3, 0, 2), (2, 0, 4, 1), (0, 2, 1, 4))
    matrix_w, matrix_h = .43, .25
    left_x, right_x, top = 8.45, 9.92, 1.035
    shaft_y = top + matrix_h / 2
    cool = ("B8D9EA", "85B9D6", "8EC9BC", "438F82", "68A4C8")
    add_matrix_grid(f, "Hero positive support", left_x, top, matrix_w, matrix_h,
                    cool, pattern)
    add_matrix_grid(f, "Hero raked matrix", right_x, top, matrix_w, matrix_h,
                    OUTPUT_COLORS, pattern)

    start, end = left_x + matrix_w + .055, right_x - .055
    arrow(f, "Hero matrix raking", (start, shaft_y), (end, shaft_y), TEAL, 1.42)
    m = Math(9.1, OCHRE)
    add_omml_box(f, "Hero simplex target", (start + end) / 2 - .32,
                 .905, .64, .205, m, m.target(), "π̂_pert")
    arrow(f, "Hero row constraint", (right_x + .025, top - .055),
          (right_x + matrix_w - .025, top - .055), TEAL, .72)
    arrow(f, "Hero column constraint", (right_x + matrix_w + .055, top + .012),
          (right_x + matrix_w + .055, top + matrix_h - .012), TEAL, .72)
    label(f, "Hero readout caption", hx + .10, 1.335, hw - .20, .16,
          "Matrix Raking Readout", 8.2, TEAL, True)


def node_bank(f, name, points, color, radius=.045):
    for index, (x, y) in enumerate(points):
        oval(f, f"{name} {index + 1}", x, y, 2*radius, 2*radius, AMBER_MID if color == OCHRE else BLUE_MID, color, .84)


def connect_banks(f, sources, outputs, pairs, color, weight=.75):
    for i, j in pairs:
        line(f, sources[i], outputs[j], color, weight)


def dense_edges(sources, outputs):
    return [(i,j) for i in range(len(sources)) for j in range(len(outputs))]


def copy_original_latent(f):
    """Draw the 768:256 pathway/residual latent bar directly as native vector shapes."""
    colors = (
        "3F78A3", "4780A9", "5189B0", "5993B3", "609DB6", "68A9B7",
        "70B0B1", "77B7B2", "7FBDB6", "87C3BA", "8FC9BC",
        "DC9E41", "E2AC55", "E8BA69", "EEC87E", "F4D696",
    )
    add_vec_bar(f, "Pathway and residual latent", 3.55, 0.44, 0.20, 1.12, colors, SLATE)
    label(f, "z_DMSO", 3.28, 0.14, 0.74, 0.24, "z_DMSO", 10.5, INK, True)
    label(f, "768 Pathway", 3.85, 0.60, 1.05, 0.24, "768 Pathway", 10.5, BLUE, True, PP_ALIGN.LEFT)
    label(f, "256 Residual", 3.85, 1.20, 1.05, 0.24, "256 Residual", 10.5, OCHRE, True, PP_ALIGN.LEFT)


def draw_macro(f):
    cy = 1.00
    add_cell_cluster(f, .24, cy)
    add_expr_strip(f, 1.19, .60, .18, .80)
    label(f, "DMSO input", .16, 1.50, 1.38, .22, "DMSO cells", 12, INK, True)
    arrow(f, "Gene input", (1.37,cy), (1.63,cy), SLATE)

    blue, amber = BLUE, OCHRE
    add_trapezoid(f,"VAE encoder",1.63,.32,1.62,1.36,True,"F1F7FC",blue)
    label(f,"VAE encoder title",1.64,1.72,1.60,.24,"VAE Encoder",13,INK,True)
    inputs=[(1.78,y) for y in (.63,.81,1.,1.19,1.37)]
    hidden=[(2.04,y) for y in (.74,1.00,1.26)]
    shared=[(2.34,y) for y in (.83,1.0,1.17)]
    for src,dst in ((inputs,hidden),(hidden,shared)):
        connect_banks(f,src,dst,dense_edges(src,dst),"C0C8D2",.63)

    copy_original_latent(f)
    add_trapezoid(f,"VAE decoder",5.00,.32,1.25,1.36,False,"F1F7FC",blue)
    label(f,"VAE decoder title",4.84,1.72,1.57,.24,"VAE Decoder",13,INK,True)
    radius = .036
    for name,ink,mid,port,gene_colors in (
        ("Pathway",blue,.785,.70,("F0F6FC","E5F0FA","D9EAF8","CBE3F4")),
        ("Residual",amber,1.215,1.30,("FFF5EA","FCEEDB","F9E5CB","F8DDBB")),
    ):
        head=[(3.00,mid+dy) for dy in (-.058,.058)]
        connect_banks(f,shared,head,dense_edges(shared,head),"BBC6D1",.68)
        node_bank(f,name+" head",head,ink,radius)
        for x,y in head:
            line(f,(x+radius,y),(3.25,port),ink,1.1)
        arrow(f,name+" means",(3.25,port),(3.40,port),ink)
        arrow(f,name+" latent to decoder",(4.74,port),(5.0,port),ink)
        src=[(5.16,mid+dy) for dy in (-.094,0,.094)]
        genes=[(6.07,mid+dy) for dy in (-.15,-.05,.05,.15)]
        if name=="Pathway":
            connect_banks(f,src,genes,[(0,0),(0,2),(1,1),(1,2),(2,3)],"96B4CA",.75)
        else:
            inner=[(5.58,mid+dy) for dy in (-.12,0,.12)]
            connect_banks(f,src,inner,dense_edges(src,inner),"C0C8D2",.62)
            connect_banks(f,inner,genes,dense_edges(inner,genes),"C0C8D2",.62)
            node_bank(f,"Residual hidden",inner,ink,radius)
        node_bank(f,name+" decoder input",src,ink,radius)
        for j,((x,y),gene_color) in enumerate(zip(genes,gene_colors)):
            oval(f,f"{name} gene {j+1}",x,y,2*radius,2*radius,gene_color,ink,.84)
        line(f,(6.25,mid),(6.49,mid),ink,1.2)
        line(f,(6.49,mid),(6.49,cy),ink,1.2)
    for i,points in enumerate((inputs,hidden,shared)):
        node_bank(f,f"Encoder feature layer {i+1}",points,blue,radius)
    oval(f,"Gene-wise addition",6.49,cy,.23,.23,WHITE,INDIGO,1.2)
    label(f,"Gene sum symbol",6.39,.90,.20,.20,"+",11.5,INDIGO,True)
    arrow(f,"Combined logits to proportions",(6.61,cy),(6.86,cy),INDIGO)
    add_matrix_grid(f,"Decoded gene proportions",6.86,.66,.92,.68,SUPPORT_COLORS)
    m=Math(13.0,INDIGO)
    add_omml_box(f,"Decoded support symbol",6.77,.31,1.10,.29,m,m.sub("Q","0")+m.op(" > 0"),"Q₀ > 0")
    draw_hero(f)
    add_expr_strip(f, 11.15, .60, .18, .80, True)
    add_cell_cluster(f, 11.54, cy, 1.10, True)
    label(f, "Perturbed cells label", 11.02, 1.50, 1.76, .23,
          "Perturbed Cells", 10.0, INK, True)
    m = Math(10.65)
    add_omml_box(f, "Perturbed profiles", 11.41, 1.74, .98, .24,
                 m, subscript(m.hat("X"), m.op("pert")), "X̂_pert")

    arrow(f, "Support to raking", (7.78,cy),(8.08,cy), SLATE)
    arrow(f, "Raking to profiles", (10.72,cy),(11.15,cy), SLATE)


def add_raking_inset(f):
    x, y, w, h = 9.61, 2.46, 3.15, 1.62
    sh = add_box(f, "Raking geometry inset", x, y, w, h, WHITE, TEAL, 1.05, .065)
    sh.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    label(f, "Raking geometry title", x + .08, y + .08, w - .16, .24,
          "Raking Geometry (schematic)", 9.7, DARK, True)

    ux, uy, span, slope = 9.78, 3.71, 1.14, .61
    line(f, (ux, uy), (ux + span, uy), BLUE, 1.15, name="Row constraint")
    line(f, (ux, uy - slope * span), (ux + span, uy), TEAL, 1.15,
         name="Column constraint")
    u = .10
    for i in range(3):
        next_u = (u + slope * slope * span) / (1 + slope * slope)
        v = uy - slope * (span - next_u)
        a, b, c = (ux + u, uy), (ux + next_u, v), (ux + next_u, uy)
        line(f, a, b, SLATE, .87, head=True, name=f"Column projection {i + 1}")
        line(f, b, c, SLATE, .87, head=True, name=f"Row projection {i + 1}")
        u = next_u
    oval(f, "Constraint intersection", ux + span, uy, .066, .066, DARK)
    f.icon("Projection geometry", ux - .01, uy - slope * span - .01,
           span + .045, slope * span + .05)

    label(f, "Row constraint label", 11.05, 2.875, 1.54, .19,
          "Row simplex", 8.9, BLUE, True)
    m = Math(10.0, BLUE)
    row = subscript(m.op("∑"), m.run("j")) + m.sub("Q", "ij", True) + m.op(" = 1")
    add_omml_box(f, "Row simplex equation", 11.00, 3.075, 1.65, .26,
                 m, row, "∑ⱼ Qᵢⱼ = 1")

    label(f, "Column constraint label", 11.05, 3.375, 1.54, .19,
          "Col mean", 8.9, TEAL, True)
    m = Math(9.7, DARK)
    col = (m.fraction(m.op("1"), m.run("N")) + subscript(m.op("∑"), m.run("i"))
           + m.sub("Q", "ij", True) + m.op(" ≈ ") + m.target(gene=True))
    add_omml_box(f, "Finite-step column mean", 10.975, 3.585, 1.73, .435,
                 m, col, "(1/N) ∑ᵢ Qᵢⱼ ≈ π̂_pert,j")


def draw_poisson_sampling(f):
    cy = RAKING_Y
    jx, jr = 5.04, .095
    bars_w, bars_h = .44, .25
    bars_y = 2.99

    add_bars(f, "Matched DMSO library sizes", jx - bars_w / 2, bars_y,
             bars_w, bars_h, (.20, .57, .96, .70, .34),
             ("B8D9EA", "85B9D6", BLUE, "5A97BE", "9AC7DF"))
    m = Math(9.0, BLUE)
    law = (m.sub("L", "i", True) + m.op(" ∼ ") + subscript(m.hat("P"), m.run("L"))
           + m.op("(DMSO)"))
    add_omml_box(f, "Matched library-size law", 5.29, 2.985, .99, .265,
                 m, law, "Lᵢ ∼ P̂_L(DMSO)")

    junction(f, "Library size times pre-raked proportions", jx, cy, jr,
             "×", TEAL, DARK)
    m = Math(10.4, TEAL)
    add_omml_box(f, "Pre-raked proportions", 4.17, cy - .30, .37, .23,
                 m, m.tilde("Q"), "Q̃")
    arrow(f, "Pre-IPF proportions to multiplication",
          (4.02, cy), (jx - jr, cy), TEAL)
    arrow(f, "Library size to multiplication",
          (jx, bars_y + bars_h), (jx, cy - jr), BLUE, 1.10)

    grid_x, grid_w, grid_h = 5.66, .48, .34
    counts_pattern = ((0, 2, 0, 3, 0), (1, 0, 4, 0, 2), (0, 2, 0, 1, 0))
    add_matrix_grid(f, "Sampled Poisson counts", grid_x, cy - grid_h / 2,
                    grid_w, grid_h, COUNT_COLORS, counts_pattern)
    arrow(f, "Poisson rate to sampled counts", (jx + jr, cy), (grid_x, cy), TEAL)
    arrow(f, "Sampled counts to post-IPF", (grid_x + grid_w, cy), (6.59, cy), TEAL)

    m = Math(9.6, DARK)
    counts = (m.sub("C", "ij", True) + m.op(" ∼ Poisson(") + m.sub("L", "i", True)
              + m.op(" · ") + subscript(m.tilde("Q"), m.run("ij")) + m.op(")"))
    add_omml_box(f, "Conditional Poisson equation", 4.47, 3.715, 1.83, .25,
                 m, counts, "Cᵢⱼ ∼ Poisson(Lᵢ · Q̃ᵢⱼ)")


def draw_readout(f):
    add_box(f, "Raking detail panel", .32, 2.23, 12.65, TEAL_BOTTOM - 2.23,
            TEAL_LIGHT, TEAL, 1.22, .05)
    section_tag(f, 2.08, 3.12, "Calibrated Poisson-IPF Raking", TEAL)

    add_box(f, "Support inlet", .53, 2.54, 1.47, .76,
            INDIGO_LIGHT, INDIGO, .96, .08)
    f.barrier("Support inlet", .53, 2.54, 1.47, .76)
    add_matrix_grid(f, "Detail support matrix", .99, 2.65, .55, .31, SUPPORT_COLORS)
    m = Math(10.05, INDIGO)
    add_omml_box(f, "Support inlet symbol", .70, 3.00, 1.13, .23,
                 m, m.sub("Q", "0") + m.op(" > 0"), "Q₀ > 0")

    add_box(f, "Simplex target inlet", .53, 3.55, 1.47, .43,
            AMBER_LIGHT, WARM_EDGE, .98, .09)
    f.barrier("Simplex target inlet", .53, 3.55, 1.47, .43)
    m = Math(10.7, OCHRE)
    add_omml_box(f, "Raking target proportion", .72, 3.60, 1.09, .31,
                 m, m.target(), "π̂_pert")

    for x, w, name in ((2.30, 1.72, "Pre-Poisson IPF"),
                       (4.43, 1.91, "Poisson Sampling"),
                       (6.59, 1.77, "Post-Poisson IPF")):
        add_box(f, name + " card", x, 2.53, w, 1.48, WHITE, "8CBDAF", 1.04, .08)
        label(f, name + " title", x + .045, 2.63, w - .09, .24,
              name, 10.1, DARK, True)
        if name != "Poisson Sampling":
            label(f, name + " steps", x + .08, 2.90, w - .16, .20,
                  "(4 Steps)", 9.0, TEAL)
            add_scaling_icon(f, name + " scaling", x + w / 2, RAKING_Y)

    draw_poisson_sampling(f)
    add_matrix_grid(f, "Detail calibrated output", 8.71, RAKING_Y - .21,
                    .62, .42, OUTPUT_COLORS)
    m = Math(11.0, DARK)
    add_omml_box(f, "Detail output symbol", 8.54, 3.74, .96, .28,
                 m, subscript(m.hat("X"), m.op("pert")), "X̂_pert")

    arrow(f, "Support to pre-IPF", (2.00, 2.94), (2.30, 2.94), INDIGO)
    arrow(f, "Simplex target to pre-IPF", (2.00, 3.765), (2.30, 3.765), AMBER)
    arrow(f, "Post-IPF to calibrated matrix", (8.36, RAKING_Y), (8.71, RAKING_Y), TEAL)
    # Post-Poisson IPF also receives the identical simplex target pi_hat_pert
    route(f, "Simplex target to post-IPF", [(7.475, RETURN_Y), (7.475, 4.01)], AMBER, 1.15)
    m_post = Math(8.9, OCHRE)
    add_omml_box(f, "Post-IPF target symbol", 7.515, 4.015, .52, .195,
                 m_post, m_post.target(), "π̂_pert")
    add_raking_inset(f)


def draw_encoder_card(f, y, drug):
    title = "Drug Encoder (ECFP4-count)" if drug else "Control Pool Encoder"
    color = OCHRE if drug else BLUE
    wire = AMBER if drug else BLUE
    card = add_box(f, title + " card", .50, y, 2.83, ENCODER_H,
                   AMBER_MID if drug else WHITE, "DBA166", 1.04, .09)
    label(f, title, .59, y + .035, 2.65, .205,
          title, 9.75, INK, True, PP_ALIGN.LEFT)

    cy = y + .445
    feature_x, feature_w = 1.18, .45
    mlp_x, mlp_w = 1.86, .54
    vector_x, vector_w = 2.87, .17
    if drug:
        add_aspirin_icon(f, .735, cy)
        add_bars(f, "RDKit fingerprint counts", feature_x, cy - .145, feature_w, .29,
                 (.25, .75, 0, .50, .25, 1, 0, .50), DRUG_COLORS)
    else:
        add_cell_cluster(f, .54, cy + .018, .45)
        add_bars(f, "DMSO pool statistics", feature_x, cy - .145, feature_w, .29,
                 (.48, .94, .66, .78), CELL_COLORS)

    add_mlp_icon(f, title + " MLP", mlp_x, cy - .156, mlp_w, .312,
                 [(WHITE, color)] * 3, (AMBER_MID, OCHRE) if drug else (TEAL_MID, TEAL))
    add_vec_bar(f, title + " vector", vector_x, cy - .157, vector_w, .314,
                DRUG_COLORS if drug else CELL_COLORS, color)
    for a, b, name in (
        (.95, feature_x, "input to features"),
        (feature_x + feature_w, mlp_x, "features to MLP"),
        (mlp_x + mlp_w, vector_x, "MLP to vector"),
    ):
        arrow(f, title + " " + name, (a, cy), (b, cy), wire, 1.04)

    label(f, title + " feature label", feature_x + feature_w / 2 - .44,
          y + .63, .88, .17, "RDKit" if drug else "DMSO Stats", 8.45, SLATE)
    label(f, title + " projection label", mlp_x + mlp_w / 2 - .28,
          y + .63, .56, .17, "MLP" if drug else "ResMLP", 8.45, SLATE)
    m = Math(9.0, color)
    idx = "drug" if drug else "cell"
    add_omml_box(f, title + " state", vector_x + vector_w / 2 - .275,
                 y + .615, .55, .20, m, m.sub("h", idx), "h_" + idx)
    return card, (vector_x + vector_w, cy)


def draw_fusion(f, drug_port, cell_port):
    cy = FLOW_Y
    w = FUSION_RIGHT - FUSION_X
    card = add_box(f, "Context and dose card", FUSION_X, COL_TOP, w, COL_H,
                   WHITE, "DBA166", 1.06, .09)
    f.columns["Context fusion"] = (card.top.inches, (card.top + card.height) / Inches(1))
    label(f, "Context and dose title", FUSION_X + .06, COL_TOP + .09, w - .12, .24,
          "Context Fusion & Dose Gate", 10.05, INK, True)

    mx, mw, mh = 4.01, .68, .46
    label(f, "Fusion MLP label", mx - .15, cy - .515, mw + .30, .20,
          "Fusion MLP", 8.8, TEXT)
    upper, lower = add_mlp_icon(
        f, "Fusion MLP", mx, cy - mh / 2, mw, mh,
        [(AMBER_MID, AMBER), (BLUE_MID, BLUE)], (TEAL_MID, TEAL), fusion=True
    )

    # Each state has a separate elbow and terminates at its colored input node.
    for name, source, target, elbow, color in (
        ("Drug state into fusion", drug_port, upper, 3.78, AMBER),
        ("Cell state into fusion", cell_port, lower, 3.78, BLUE),
    ):
        route(f, name, [source, (elbow, source[1]), (elbow, target[1]), target],
              color, 1.18)

    fused_x, fused_w = 4.93, .17
    add_vec_bar(f, "Fused drug–cell context", fused_x, cy - .20,
                fused_w, .40, FUSED_COLORS, OCHRE)
    arrow(f, "Fusion MLP to fused context", (mx + mw, cy), (fused_x, cy), AMBER, 1.12)

    gx, gw, gh = 5.38, .80, .44
    gy = cy - gh / 2
    center = gx + gw / 2
    label(f, "Dose gate label", center - .49, cy - .515, .98, .20,
          "Dose Gate", 8.8, TEXT)
    add_box(f, "Dose response plot", gx, gy, gw, gh, AMBER_LIGHT, WARM_EDGE, .87, .08)
    f.icon("Dose response plot", gx, gy, gw, gh)
    ax, ay = gx + .075, gy + gh - .063
    line(f, (ax, ay), (gx + gw - .055, ay), BORDER, .62)
    line(f, (ax, ay), (ax, gy + .045), BORDER, .62)

    def logistic(t):
        return ax + .023 + .61 * t, ay - .012 - .295 / (1 + exp(-8 * (t - .5)))

    add_smooth_curve(f, "Monotonic dose gate",
                     [logistic(i / 48) for i in range(49)], AMBER, 1.52)
    for t in (.12, .50, .88):
        oval(f, "Dose level", *logistic(t), .043, .043, OCHRE)

    arrow(f, "Fused context into dose gate", (fused_x + fused_w, cy), (gx, cy), AMBER, 1.12)
    gated_x, gated_w = 6.45, .17
    add_vec_bar(f, "Dose-gated context", gated_x, cy - .20, gated_w, .40,
                DOSED_COLORS, OCHRE)
    arrow(f, "Dose gate to gated context", (gx + gw, cy), (gated_x, cy), AMBER, 1.12)

    dose_top, dose_h = COL_BOT - .41, .31
    add_box(f, "Dose chip", center - .53, dose_top, 1.06, dose_h,
            WHITE, "E5C9AE", .90, .14)
    add_pill_icon(f, center - .275, dose_top + dose_h / 2)
    label(f, "Dose input", center - .10, dose_top + .02, .54, dose_h - .04,
          "Dose", 9.4, INK, True)
    arrow(f, "Dose to logistic gate", (center, dose_top), (center, gy + gh), AMBER, 1.12)
    return gated_x + gated_w, cy


def add_basal_gate(f, x, right, top, bottom):
    w = right - x
    add_box(f, "Asymmetric basal gate card", x, top, w, bottom - top,
            WHITE, WARM_EDGE, 1.0, .08)
    f.barrier("Asymmetric basal gate card", x, top, w, bottom - top)
    title_y, title_h = top + .06, .21
    label(f, "Asymmetric basal gate title", x + .05, title_y, w - .10, title_h,
          "Asymmetric Basal Gate (schematic)", 8.75, INK, True)

    # Keep the entire unit-tick label below the heading with a dedicated gutter.
    unit_label_y = title_y + title_h + .115
    ah, aw = .635, 1.08
    ax = x + .31
    axis_top = unit_label_y + .085
    ay = axis_top + ah
    floor = .32

    line(f, (ax, ay), (ax + aw + .035, ay), BORDER, .73)
    line(f, (ax, ay), (ax, axis_top), BORDER, .73)
    line(f, (ax - .026, axis_top), (ax, axis_top), BORDER, .73)

    def response(t, intercept, half_saturation):
        basal = 1.4 * t
        gain = intercept + (1 - intercept) * basal / (basal + half_saturation)
        return ax + aw * t, ay - ah * gain

    for intercept, half_sat, col, name in ((floor, .24, TEAL, "Up"),
                                           (0.0, .46, AMBER, "Down")):
        pts = [response(i / 64, intercept, half_sat) for i in range(65)]
        add_smooth_curve(f, name + " basal response", pts, col, 1.65)
        oval(f, name + " intercept", *pts[0], .050, .050, col)
    f.icon("Basal response plot", ax - .029, axis_top - .005,
           aw + .069, ah + .032)

    m = Math(8.45, SLATE)
    add_omml_box(f, "Unit gate response", ax - .245, unit_label_y,
                 .18, .17, m, m.op("1"), "1")
    m = Math(8.55, TEAL)
    add_omml_box(f, "Up-gate floor", ax - .28, ay - floor * ah - .10,
                 .235, .20, m, m.sub("s", "0"), "s₀")
    m = Math(8.65, SLATE)
    add_omml_box(f, "Basal expression axis", ax + aw + .055, ay - .07,
                 .17, .17, m, m.run("b"), "b")

    for intercept, half_sat, col, text, offset in (
        (floor, .24, TEAL, "Up (+)", -.050),
        (0.0, .46, OCHRE, "Down (−)", .060),
    ):
        end_y = response(1.0, intercept, half_sat)[1]
        label(f, text + " curve label", ax + aw + .09, end_y - .085 + offset,
              .72, .17, text, 8.5, col, True, PP_ALIGN.LEFT)


def draw_gene_head(f, context_port):
    cy = FLOW_Y
    card = add_box(f, "Gene anchor head card", GENE_X, COL_TOP,
                   GENE_RIGHT - GENE_X, COL_H, AMBER_MID, "D48C42", 1.12, .07)
    f.columns["Gene head"] = (card.top.inches, (card.top + card.height) / Inches(1))
    label(f, "Gene anchor head title", GENE_X + .14, COL_TOP + .09, 2.02, .24,
          "Gene Anchor Head (14k)", 10.4, INK, True, PP_ALIGN.LEFT)

    px, pw, ph = 7.03, 1.00, .60
    add_trapezoid(f, "Low-rank gene projection", px, cy - ph / 2, pw, ph,
                  False, WHITE, "D48C42")
    label(f, "Low-rank projection label", px + .02, cy - .26, pw - .04, .52,
          "Gated Main +\n3 Branches\n+ Bias", 7.8, INK, True)
    arrow(f, "Gated context to low-rank projection", context_port, (px, cy), AMBER)

    gate_x, gate_right, gate_top = 8.16, 10.38, 5.455
    add_basal_gate(f, gate_x, gate_right, gate_top, 6.735)
    arrow(f, "Projection to asymmetric gate", (px + pw, cy), (gate_x, cy), AMBER)

    jx, jr = 11.04, .10
    junction(f, "Baseline addition", jx, cy, jr, "+", AMBER, OCHRE)
    arrow(f, "Gated shift to addition", (gate_right, cy), (jx - jr, cy), AMBER)
    m = Math(9.2, OCHRE)
    shift_center = (gate_right + jx - jr) / 2
    add_omml_box(f, "Gated shift", shift_center - .22, cy - .31, .44, .21,
                 m, m.shift(), "Δμ̂_g")

    bx, by, bw, bh = jx - .58, 5.155, 1.16, .27
    add_box(f, "Warm DMSO baseline chip", bx, by, bw, bh,
            WHITE, WARM_EDGE, .96, .11)
    f.barrier("DMSO baseline chip", bx, by, bw, bh)
    m = Math(8.45, OCHRE)
    b_eq = m.run("b") + m.op(" = log1p(") + m.sub("μ", "DMSO") + m.op(")")
    add_omml_box(f, "DMSO baseline mean", bx + .02, by, bw - .04, bh,
                 m, b_eq, "b = log1p(μ_DMSO)")
    arrow(f, "Baseline to addition", (jx, by + bh), (jx, cy - jr), AMBER, 1.13)

    branch_y = by + bh / 2
    branch_x = (gate_x + gate_right) / 2
    route(f, "Basal expression into asymmetric gate",
          [(bx, branch_y), (branch_x, branch_y), (branch_x, gate_top)], AMBER, 1.10)
    m = Math(9.0, OCHRE)
    add_omml_box(f, "Basal branch symbol", (bx + branch_x) / 2 - .11,
                 branch_y - .225, .22, .19, m, m.run("b"), "b")

    tx, tw, th = 11.88, .86, .62
    ty = cy - th / 2
    add_box(f, "Target mean chip", tx, ty, tw, th, WHITE, WARM_EDGE, 1.05, .10)
    f.barrier("Target mean chip", tx, ty, tw, th)
    label(f, "Target mean label", tx + .02, ty + .055, tw - .04, .21,
          "Target Mean", 8.8, OCHRE, True)
    m = Math(10.4, OCHRE)
    add_omml_box(f, "Normalized target proportion", tx + .04, ty + .29,
                 tw - .08, .26, m, m.target(), "π̂_pert")
    arrow(f, "Anchored effect to simplex target", (jx + jr, cy), (tx, cy), AMBER)
    label(f, "Inverse transform label", jx + jr + .04, cy - .38, tx - (jx + jr) - .08, .30,
          "clamp≥0\nexpm1, norm", 7.6, OCHRE, False)
    return tx + tw, cy


def draw_anchor(f):
    add_box(f, "Population anchor panel", .32, AMBER_TOP, 12.65, 7.01 - AMBER_TOP,
            AMBER_LIGHT, "E08A2E", 1.22, .05)
    section_tag(f, AMBER_TOP - .15, 3.23, "Basal-Gated Population Anchor", OCHRE)

    drug_card, drug_port = draw_encoder_card(f, COL_TOP, True)
    cell_card, cell_port = draw_encoder_card(f, COL_BOT - ENCODER_H, False)
    f.columns["Encoders"] = (
        drug_card.top.inches, (cell_card.top + cell_card.height) / Inches(1)
    )
    gated_port = draw_fusion(f, drug_port, cell_port)
    return draw_gene_head(f, gated_port)


def draw_cross_tier_connections(f, target_port):
    route(f, "Simplex target return",
          [target_port, (13.105, target_port[1]), (13.105, RETURN_Y),
           (1.265, RETURN_Y), (1.265, 3.98)], AMBER, 1.25)


def main():
    prs = Presentation()
    prs.slide_width = Inches(PAGE_W)
    prs.slide_height = Inches(PAGE_H)
    prs.core_properties.title = "PertRake Architecture"
    prs.core_properties.subject = "PertRake Frozen Simplified Architecture (ECFP4-count Option 0)"

    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = rgb(WHITE)
    f = Figure(slide)

    draw_macro(f)
    route(f,"Baseline profiles to raking",[(7.32,1.34),(7.32,2.025),(.16,2.025),(.16,2.94),(.53,2.94)],INDIGO,1.2)
    route(f, "Left detail expansion", [(8.16, 1.54), (7.95, 2.23)],
          "89AEA7", 1.0, head=False, dashed=True)
    route(f, "Right detail expansion", [(10.64, 1.54), (11.10, 2.23)],
          "89AEA7", 1.0, head=False, dashed=True)
    draw_readout(f)
    target_port = draw_anchor(f)
    draw_cross_tier_connections(f, target_port)
    f.verify()

    legend = OUTPUT.with_name(OUTPUT.stem + "_legend.md").read_text(encoding="utf-8")
    slide.notes_slide.notes_text_frame.text = legend.replace("**", "").replace("# ", "")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT))
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
