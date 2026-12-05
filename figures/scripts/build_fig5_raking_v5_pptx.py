# -*- coding: utf-8 -*-
"""build_fig5_raking_v5_pptx.py

Run on Windows with desktop PowerPoint and Python packages
numpy, matplotlib, Pillow, and pywin32 installed.
"""

import io
import itertools
import json
import math
import re
import shutil
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pythoncom
import win32com.client
from PIL import Image


from figure_data_paths import FIG as OUT_ROOT, DATA as SOURCE_DATA
DATA_DIR = SOURCE_DATA / "pertrake_new_figs"
FIG_DIR = OUT_ROOT
STEM = "fig5_pertrake_raking_v6"
PPTX = FIG_DIR / f"{STEM}.pptx"
PNG = FIG_DIR / f"{STEM}.png"

WIDTH, HEIGHT = 13.333, 13.80
TEAL, NAVY, ROSE, AMBER = "1D7A6B", "1E3A5F", "E11D48", "D97706"
SLATE, INK, TEXT = "64748B", "0F172A", "334155"
GRID, BAND, WHITE = "E2E8F0", "F8FAFC", "FFFFFF"
DMSO_GRAY, TREATED_SLATE, BLUE = "CBD5E1", "1E293B", "2563EB"
OTHER = "94A3B8"
LEFT, CENTER, RIGHT = 1, 2, 3
DPI = 400
PT = 72.0

FAMILIES = {
    "Epigenetic_HDAC": "HDAC",
    "Microtubule_Mitosis": "Microtubule",
    "Nuclear_Receptor": "Nuclear rec.",
    "DNA_Damage_Synthesis": "DNA damage",
    "PI3K_AKT_mTOR": "PI3K / mTOR",
    "RTK_Kinase": "RTK kinase",
    "MAPK_MEK_ERK": "MAPK / ERK",
    "Proteasome_HSP90": "Proteasome",
    "CDK_CellCycle": "CDK",
}
DRUGS = (
    ("Panobinostat", "FPOHNWQLNRZRFC-ZHACJKMWSA-N", ROSE, False),
    ("Belinostat", "NCNRHFGMJRPRSK-MDZDMXLPSA-N", NAVY, True),
)
PATHWAYS = {
    "HALLMARK_INTERFERON_ALPHA_RESPONSE": ("IFN-α", 0.12, 0.65),
    "HALLMARK_NOTCH_SIGNALING": ("Notch", 0.36, 0.91),
    "HALLMARK_OXIDATIVE_PHOSPHORYLATION": ("OxPhos", 0.85, 0.47),
    "HALLMARK_MYC_TARGETS_V2": ("MYC V2", 0.65, 0.09),
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def rgb(value):
    return int.from_bytes(bytes.fromhex(value), "little")


def read_json(name):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8-sig"))


def number(value, digits=1, signed=False):
    if abs(value) < 0.5 * 10 ** -digits:
        return "0"
    return format(value, f"{'+' if signed else ''}.{digits}f").replace("-", "−")


class Canvas:
    def __init__(self, slide, folder):
        self.slide = slide
        self.folder = folder

    def text(self, value, x, y, w, *, size=11.5, color=TEXT,
             bold=False, align=CENTER, h=0.25):
        shape = self.slide.Shapes.AddTextbox(1, x * PT, y * PT, w * PT, h * PT)
        frame = shape.TextFrame
        frame.AutoSize = 0
        frame.WordWrap = 0
        frame.MarginLeft = frame.MarginRight = 0
        frame.MarginTop = frame.MarginBottom = 0
        frame.VerticalAnchor = 3
        run = frame.TextRange
        run.Text = str(value)
        run.ParagraphFormat.Alignment = align
        run.ParagraphFormat.SpaceBefore = 0
        run.ParagraphFormat.SpaceAfter = 0
        run.Font.Name = "Arial"
        run.Font.Size = size
        run.Font.Bold = -1 if bold else 0
        run.Font.Color.RGB = rgb(color)
        shape.Line.Visible = shape.Fill.Visible = 0
        return shape

    def letter(self, value, x, y):
        self.text(value, x, y, 0.30, size=18, color=INK,
                  bold=True, align=LEFT, h=0.34)

    def line(self, x1, y1, x2, y2, color=SLATE, weight=0.85, dashed=False):
        shape = self.slide.Shapes.AddLine(x1 * PT, y1 * PT, x2 * PT, y2 * PT)
        shape.Line.ForeColor.RGB = rgb(color)
        shape.Line.Weight = weight
        if dashed:
            shape.Line.DashStyle = 4
        return shape

    def marker(self, x, y, color, radius=0.035, square=False, edge=None):
        shape = self.slide.Shapes.AddShape(
            1 if square else 9, (x - radius) * PT, (y - radius) * PT,
            2 * radius * PT, 2 * radius * PT
        )
        shape.Fill.Solid()
        shape.Fill.ForeColor.RGB = rgb(color)
        shape.Line.Visible = -1 if edge else 0
        if edge:
            shape.Line.ForeColor.RGB = rgb(edge)
            shape.Line.Weight = 0.65

    def box(self, x, y, w, h, color, edge):
        shape = self.slide.Shapes.AddShape(1, PT*x, PT*y, PT*w, PT*h)
        shape.Fill.Solid()
        shape.Fill.ForeColor.RGB = rgb(color)
        shape.Fill.Transparency = 0.75
        shape.Line.ForeColor.RGB = rgb(edge)
        shape.Line.Weight = 1.6

    def key(self, label, x, y, width, color, square=False):
        self.marker(x + 0.045, y + 0.125, color, 0.042, square)
        self.text(label, x + 0.14, y, width, color=color, align=LEFT)

    def overlay(self, plot, name, paint):
        # A narrow transparent gutter preserves markers centred on an axis.
        pad = 0.055
        w, h = plot.w + 2 * pad, plot.h + 2 * pad
        fig = plt.figure(figsize=(w, h), dpi=DPI, facecolor="none")
        try:
            ax = fig.add_axes([pad/w, pad/h, plot.w/w, plot.h/h])
            ax.set(xlim=plot.xlim, ylim=plot.ylim)
            ax.set_axis_off()
            paint(ax)
            path = self.folder / f"{name}.png"
            fig.savefig(path, dpi=DPI, transparent=True, bbox_inches=None, pad_inches=0)
        finally:
            plt.close(fig)
        self.slide.Shapes.AddPicture(
            str(path), 0, -1, (plot.l-pad)*PT, (plot.t-pad)*PT, w*PT, h*PT
        )


class Plot:
    def __init__(self, c, l, t, r, b, xlim, ylim):
        self.c, self.l, self.t, self.r, self.b = c, l, t, r, b
        self.w, self.h = r-l, b-t
        self.xlim, self.ylim = xlim, ylim

    def x(self, value):
        lo, hi = self.xlim
        return self.l + self.w * (value-lo) / (hi-lo)

    def y(self, value):
        lo, hi = self.ylim
        return self.b - self.h * (value-lo) / (hi-lo)

    def axes(self):
        self.c.line(self.l, self.t, self.l, self.b)
        self.c.line(self.l, self.b, self.r, self.b)

    def xticks(self, pairs, width=0.52):
        for value, label in pairs:
            x = self.x(value)
            self.c.line(x, self.b, x, self.b+0.045)
            self.c.text(label, x-width/2, self.b+0.065, width)

    def yticks(self, pairs, width=0.70):
        for value, label in pairs:
            y = self.y(value)
            self.c.line(self.l-0.045, y, self.l, y)
            self.c.text(label, self.l-width-0.08, y-0.125, width, align=RIGHT)

    def xlabel(self, label, width=None):
        width = self.w if width is None else width
        self.c.text(label, (self.l+self.r-width)/2, self.b+0.36, width, color=INK)

    def series(self, xs, ys, color, *, square=False, dashed=False, weight=1.55,
               radius=0.037):
        points = [(self.x(x), self.y(y)) for x, y in zip(xs, ys)]
        for start, end in zip(points, points[1:]):
            self.c.line(*start, *end, color, weight, dashed)
        for x, y in points:
            self.c.marker(x, y, color, radius, square)


def panel_a(c, audit, probe):
    c.letter("a", 0.30, 0.32)
    p = Plot(c, 1.15, 0.95, 3.50, 3.60, (-0.45, 6.25), (-8, 0))
    q = Plot(c, 4.35, 0.95, 6.25, 3.60, (-0.45, 6.35), (0.12, 0.26))
    c.text("Gene-marginal L1 (↓)", p.l-0.08, 0.32, p.w+0.16, bold=True)
    c.text("Single-cell SWD (↓)", q.l-0.16, 0.32, q.w+0.32, bold=True)
    steps = [0, 1, 2, 3, 4, 6]
    pre = audit["panel_a_pre_ipf_unrounded_l1"]
    for i, (key, color) in enumerate(
        [("Q1", SLATE), ("Q3", AMBER), ("Q5", ROSE), ("ALL", TEAL)]
    ):
        c.key("All" if key == "ALL" else key, 1.17+i*0.58, 0.62, 0.36, color)
        vals = np.log10([pre[key][str(k)] for k in steps])
        require(np.all((vals >= -8) & (vals <= 0)), f"Residual outside axis: {key}")
        p.series(steps, vals, color, weight=2.05 if key == "ALL" else 1.05,
                 radius=0.028 if key == "ALL" else 0.033)
    p.axes()
    p.xticks(zip(steps, map(str, steps)), 0.29)
    p.yticks(zip([0, -2, -4, -6, -8], ["10⁰", "10⁻²", "10⁻⁴", "10⁻⁶", "10⁻⁸"]))
    p.xlabel("Pre-Poisson IPF step")
    q.axes()
    q.line = c.line
    c.line(q.x(4), q.t, q.x(4), q.b, OTHER, 0.8, True)
    ks = [0, 1, 2, 3, 4, 8, 16]
    sweep = probe["probe_a2_e2e_vary_kpre_kpost4"]
    for i, (key, label, color) in enumerate([("ALL", "All", TEAL), ("Q5", "Q5", ROSE)]):
        ys = [sweep[key][str(k)]["swd"] for k in ks]
        require(all(0.12 <= v <= 0.26 for v in ys), "SWD outside axis")
        c.key(label, 4.69+i*0.68, 0.62, 0.39, color, bool(i))
        q.series(range(7), ys, color, square=bool(i))
    q.xticks(zip(range(7), map(str, ks)), 0.31)
    q.yticks((v, f"{v:.2f}") for v in [0.12, 0.16, 0.20, 0.24])
    q.xlabel("Pre-Poisson steps", 2.25)


def panel_b(c, data):
    c.letter("b", 6.65, 0.32)
    pts = data["panel_b_hallmark_q5_points"]
    require(len(pts) == 50, "Expected 50 Hallmark pathways")
    obs, pred = np.array([(p["obs_dsd_q5_indep"], p["pr_dsd_q5_indep"])
                          for p in pts], dtype=float).T
    limits = (min(-0.032, min(obs.min(), pred.min())-0.001),
              max(0.022, max(obs.max(), pred.max())+0.001))
    require(np.all((np.array([obs, pred]) >= limits[0]) &
                   (np.array([obs, pred]) <= limits[1])), "Hallmark limits")
    p = Plot(c, 7.55, 0.95, 10.35, 3.60, limits, limits)
    c.text("PertRake ΔSD (Q5)", p.l, 0.32, p.w, bold=True)
    c.key("Compression", 7.56, 0.62, 1.20, BLUE)
    c.key("Expansion", 9.06, 0.62, 1.03, ROSE)
    c.line(p.l, p.y(0), p.r, p.y(0), GRID)
    c.line(p.x(0), p.t, p.x(0), p.b, GRID)
    c.line(p.l, p.b, p.r, p.t, OTHER, 0.9, True)
    found = set()
    for row, x, y in zip(pts, obs, pred):
        color = BLUE if x < 0 else ROSE
        key = row["pathway"]
        if key in PATHWAYS:
            c.marker(p.x(x), p.y(y), WHITE, 0.067, edge=color)
            found.add(key)
        c.marker(p.x(x), p.y(y), color, 0.043, edge=WHITE)
    require(found == set(PATHWAYS), "Missing highlighted Hallmark pathway")
    for row, x, y in zip(pts, obs, pred):
        if row["pathway"] not in PATHWAYS:
            continue
        label, fx, fy = PATHWAYS[row["pathway"]]
        cx, cy = p.l+fx*p.w, p.t+fy*p.h
        c.line(p.x(x), p.y(y), cx, cy + (0.105 if p.y(y) > cy else -0.105),
               SLATE, 0.65)
        c.text(label, cx-0.36, cy-0.125, 0.72, color=INK)
    stats = data["check12_dispersion_audit"]
    c.text(f"r = {stats['hallmark_q5_50_indep_dmso_r']:.2f}",
           p.l+0.08, p.t+0.05, 0.82, align=LEFT)
    ticks = [-0.02, 0, 0.02]
    p.axes()
    p.xticks([(v, number(v, 2)) for v in ticks], 0.55)
    p.yticks([(v, number(v, 2)) for v in ticks], 0.61)
    p.xlabel("Observed ΔSD (Q5)")

    rows = data["panel_b_deg_per_cond"]
    require(len(rows) == 381, "Expected 381 DEG conditions")
    vals = np.array([[r[k] for r in rows] for k in ("r_pr_indep", "r_ceil_indep")])
    require(np.isfinite(vals).all() and (np.abs(vals) <= 1.000001).all(),
            "Invalid DEG correlation")
    lower = min(0, math.floor(vals.min()*5)/5)
    q = Plot(c, 11.15, 0.95, 12.95, 3.60, (-0.5, 1.5), (lower, 1))
    c.text("Top-200 DEG ΔSD r (↑)", q.l-0.25, 0.32, q.w+0.50, bold=True)
    colors = [TEAL, SLATE]
    rng = np.random.default_rng(501)

    def draw(ax):
        for i, values in enumerate(vals):
            ax.scatter(i+rng.uniform(-0.28, 0.28, len(values)), values, s=5.3,
                       c="#"+colors[i], alpha=0.25, linewidths=0, clip_on=False)

    c.overlay(q, "deg", draw)
    for i, values in enumerate(vals):
        low, med, high = np.quantile(values, [0.25, 0.5, 0.75])
        x = q.x(i)
        c.box(x-0.11, q.y(high), 0.22, q.y(low)-q.y(high), WHITE, colors[i])
        c.line(x-0.11, q.y(med), x+0.11, q.y(med), colors[i], 2.1)
        c.text(f"{values.mean():.2f}", x-0.28, 0.65, 0.56, bold=True, color=colors[i])
    q.axes()
    q.xticks([(0, "PertRake"), (1, "Split-half")], 0.90)
    q.yticks([(v, number(v)) for v in np.arange(5*lower, 6)/5], 0.43)


def panel_c(c, data):
    c.letter("c", 0.30, 4.65)
    c.key("Amplification (>0)", 1.87, 4.82, 1.52, ROSE)
    c.key("Compression (<0)", 3.83, 4.82, 1.59, TEAL)
    p = Plot(c, 1.85, 5.15, 6.15, 7.95, (-0.65, 0.70), (-0.5, 8.5))
    info = data["panel_c_moa_basal_dependence"]
    order = sorted(FAMILIES, key=lambda k: -info[k]["r_g2m"]["mean"])
    c.line(p.x(0), p.t, p.x(0), p.b, OTHER, 0.85, True)
    c.line(p.l, p.b, p.r, p.b)
    legend_rows = []
    for i, k in enumerate(order):
        y = p.y(8-i)
        item = info[k]
        r = item["r_g2m"]
        mu, lo, hi = (r[j] for j in ("mean", "ci_lo", "ci_hi"))
        require(-0.65 <= lo <= mu <= hi <= 0.70, f"Forest interval: {k}")
        color = ROSE if mu > 0.1 else TEAL if mu < -0.1 else SLATE
        c.text(FAMILIES[k], 0.40, y-0.125, 1.32, align=RIGHT)
        c.line(p.x(0), y, p.x(mu), y, DMSO_GRAY, 3.3)
        c.line(p.x(lo), y, p.x(hi), y, color, 1.35)
        for x in (lo, hi):
            c.line(p.x(x), y-0.048, p.x(x), y+0.048, color, 1.2)
        c.marker(p.x(mu), y, color, 0.058, edge=WHITE)
        legend_rows.append(f"{FAMILIES[k]} {mu:+.3f} [{lo:+.3f}, {hi:+.3f}] "
                           f"({item['n']} conditions, {item['n_parents']} parents)")
    p.xticks([(v, number(v, signed=True)) for v in [-0.6, -0.3, 0, 0.3, 0.6]])
    p.xlabel("Basal-to-shift coupling r(G2M₀, ΔG2M)")
    return ", ".join(legend_rows)


def panel_d(c, data):
    rows = data["panel_d_conditions"]
    require(len(rows) == 381, "Expected 381 KL conditions")
    kl = np.array([r["kl_mean"] for r in rows])
    pct = 100*np.array([r["novel_state_frac"] for r in rows])
    hdac = np.array([r["moa_family"] == "Epigenetic_HDAC" for r in rows])
    require(np.isfinite(kl).all() and kl.min() >= 0 and
            np.all((pct >= 0) & (pct <= 100)), "Invalid KL or novel-cell fraction")
    upper = max(0.45, math.ceil(kl.max()*20)/20)
    p = Plot(c, 7.50, 5.15, 10.15, 7.95, (-0.035, upper), (-5, 104))
    q = Plot(c, 10.65, 5.15, 12.95, 7.95, (-0.035, upper), (-5, 104))
    c.letter("d", 6.65, 4.65)
    c.text("Novel cells (%)", p.l, 4.53, p.w, bold=True)
    c.key("Other MoAs", 7.60, 4.82, 1.03, OTHER)
    c.key("HDAC", 9.04, 4.82, 0.66, ROSE)

    def draw(ax):
        for mask, color, alpha, edge in (
            (~hdac, OTHER, 0.55, "none"), (hdac, ROSE, 0.85, "white")
        ):
            ax.scatter(kl[mask], pct[mask], s=9 if edge == "none" else 14,
                       c="#"+color, alpha=alpha, edgecolors=edge,
                       linewidths=0.38, clip_on=False)

    c.overlay(p, "kl", draw)
    c.text(f"r = {data['mean_kl_novel_r']:.2f}", p.l+0.08, p.t+0.05,
           0.85, align=LEFT)
    for idx_ax, ax in enumerate((p, q)):
        ax.axes()
        ax.xticks([(v/10, f"{v/10:.1f}") for v in range(math.floor(upper*10)+1)],
                  0.36)
        if idx_ax == 0:
            ax.yticks([(v, str(v)) for v in [0, 25, 50, 75, 100]], 0.41)
        else:
            for v in [0, 25, 50, 75, 100]:
                yy = ax.y(v)
                c.line(ax.l-0.045, yy, ax.l, yy)
        ax.xlabel("Raking KL (nats)")

    # Callout positions in fractional plot coordinates, measured from the top.
    placements = [
        [(0.19, 0.76), (0.42, 0.34), (0.86, 0.11)],
        [(0.12, 0.91), (0.43, 0.92), (0.72, 0.48)],
    ]
    for j, (name, parent, color, square) in enumerate(DRUGS):
        xs, ys = [], []
        for dose in (0.05, 0.5, 5.0):
            subset = [r for r in rows if r["parent_group"] == parent
                      and math.isclose(float(r["dose"]), dose)]
            require(len(subset) == len({r["line"] for r in subset}) == 6,
                    f"Expected six cell lines for {name}, {dose} µM")
            xs.append(np.mean([r["kl_mean"] for r in subset]))
            ys.append(100*np.mean([r["novel_state_frac"] for r in subset]))
        q.series(xs, ys, color, square=square, dashed=square, weight=1.8, radius=0.047)
        for x, y, label, (fx, fy) in zip(xs, ys, ("0.05", "0.5", "5 µM"), placements[j]):
            cx, cy = q.l+fx*q.w, q.t+fy*q.h
            c.line(q.x(x), q.y(y), cx, cy+(0.095 if q.y(y)>cy else -0.095),
                   color, 0.65)
            c.text(label, cx-0.25, cy-0.125, 0.50, color=color)
        # Direct labels sit over each trajectory, keyed by marker as well as colour.
        c.key(name, 10.91, 4.56+0.27*j, 1.69, color, square)
    return int(hdac.sum())


def panel_e(c, umap):
    panels = umap["panels"]
    cells = np.concatenate([np.asarray(rec[key]) for rec in panels for key in ("dmso","real","pertrake")])
    low, high = cells.min(axis=0), cells.max(axis=0)
    pad = (high-low)*0.05
    low, high = low-pad, high+pad
    c.letter("e", 0.30, 8.92)
    c.text("H4 · 5 µM", 0.41, 9.00, 1.45, color=INK, bold=True)
    cols = [2.15, 5.80, 9.45]
    for j, (rec, x) in enumerate(zip(panels, cols)):
        drug = rec["drug"].replace("palbociclib","Palbociclib")
        plate = rec["plate"].replace("plate", "plate ")
        c.text(f"{drug} · {plate}", x, 8.995, 3.30, size=12, color=INK, bold=True)
        bg = np.asarray(rec["dmso"])
        for i, (key, label, color, y) in enumerate([
            ("real","Real",TREATED_SLATE,9.25),("pertrake","PertRake",TEAL,11.35)]):
            p = Plot(c,x,y,x+3.30,y+1.88,(low[0],high[0]),(low[1],high[1]))
            pts = np.asarray(rec[key])
            if j == 0:
                c.text(label, 0.32,y+0.73,1.62,size=12,bold=True,color=color)
                c.text("+ DMSO",0.32,y+1.00,1.62,size=11,color=SLATE)
            def draw(ax):
                ax.scatter(*bg.T,s=7.5,c="#AEBAC8",alpha=.75,linewidths=0)
                ax.scatter(*pts.T,s=7.5,c="#"+color,alpha=.70,linewidths=0)
            c.overlay(p,f"umap_{i}_{j}",draw)
            p.axes()
    c.text("UMAP 2", 1.05,12.97,.97,align=RIGHT)
    c.text("UMAP 1", 5.80,13.48,3.30)
    return umap["n_cells"]


def export_and_verify(pres, slide, folder):
    bounds = []
    for shape in slide.Shapes:
        if not shape.HasTextFrame or not shape.TextFrame.HasText:
            continue
        frame = shape.TextFrame
        run = frame.TextRange
        label = run.Text
        if re.search(r"\bvs\.?\b", run.Text, flags=re.IGNORECASE):
            raise AssertionError(f"Forbidden comparison wording: {label!r}")
        size = float(run.Font.Size)
        require(size >= 11.5 and run.Font.Name == "Arial", f"Font: {label!r}")
        x, y, w, h = map(float, (run.BoundLeft, run.BoundTop,
                                  run.BoundWidth, run.BoundHeight))
        require(not any(ch in label for ch in "\r\v\n") and frame.WordWrap == 0
                and h <= size*1.9, f"Wrapped text: {label!r}")
        l, t, r, b = (float(shape.Left), float(shape.Top),
                      float(shape.Left+shape.Width), float(shape.Top+shape.Height))
        sw, sh = float(pres.PageSetup.SlideWidth), float(pres.PageSetup.SlideHeight)
        require(min(l, t, x, y) >= 0 and max(r, x+w) <= sw and max(b, y+h) <= sh,
                f"Outside slide: {label!r}")
        if run.ParagraphFormat.Alignment != RIGHT:
            tol = 0.15  # COM bounds are reported in fractional points.
            require(x >= l-tol and y >= t-tol and x+w <= r+tol and y+h <= b+tol,
                    f"Text exceeds its box: {label!r} ({w:.2f} × {h:.2f} pt)")
        bounds.append((label, x, y, x+w, y+h))
    for a, b in itertools.combinations(bounds, 2):
        if min(a[3], b[3]) > max(a[1], b[1]) and min(a[4], b[4]) > max(a[2], b[2]):
            raise AssertionError(f"Text overlap: {a[0]!r} and {b[0]!r}")
    width, height = 4000, round(4000*HEIGHT/WIDTH)
    staged = folder / PNG.name
    slide.Export(str(staged), "PNG", width, height)
    with Image.open(io.BytesIO(staged.read_bytes())) as image:
        require(image.size == (width, height), f"Unexpected PNG size: {image.size}")
    pres.SaveAs(str(PPTX), 24)
    shutil.copyfile(staged, PNG)

    print(PNG)
    print(f"{len(bounds)} text boxes, 0 overlaps, 0 vs")


def main():
    audit = read_json("fig5_3x3_plotdata.json")
    probe = read_json("fig5_3x3_probe.json")
    umap = read_json("fig5e_three_drugs.json")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pythoncom.CoInitialize()
    app = pres = None
    try:
        with tempfile.TemporaryDirectory(prefix="pertrake_fig5_") as tmp:
            folder = Path(tmp)
            app = win32com.client.DispatchEx("PowerPoint.Application")
            app.DisplayAlerts = 1
            pres = app.Presentations.Add(0)
            pres.PageSetup.SlideWidth = WIDTH*PT
            pres.PageSetup.SlideHeight = HEIGHT*PT
            slide = pres.Slides.Add(1, 12)
            slide.FollowMasterBackground = 0
            slide.Background.Fill.Solid()
            slide.Background.Fill.ForeColor.RGB = rgb(WHITE)
            c = Canvas(slide, folder)
            panel_a(c, audit, probe)
            panel_b(c, audit)
            families = panel_c(c, audit)
            n_hdac = panel_d(c, audit)
            counts = panel_e(c, umap)
            legend = [
                "Figure 5. Zero-parameter Poisson-IPF raking and single-cell responses.",
                "Quantitative panels average three evaluation draws within each of three training checkpoints. " "a, Unrounded gene-marginal L1 residual across pre-Poisson IPF steps "
                "for all conditions and effect quintiles Q1, Q3 and Q5. End-to-end "
                "single-cell SWD is shown for all conditions and Q5 with four "
                "post-Poisson steps. The dashed line marks four pre-Poisson steps.",
                "b, Observed and predicted changes in dispersion (ΔSD) for 50 Q5 "
                "Hallmark pathways relative to independent DMSO cells. The diagonal "
                "marks equality. For the top 200 DEGs, dots show condition-level "
                "correlations across 381 conditions. Split-half gives the empirical "
                "reference. Boxes span the interquartile range, bars mark medians "
                "and numbers above the strips give means.",
                "c, Basal G2M score and G2M shift coupling by clinical MoA family. "
                "Dots give family means and whiskers give parent-clustered 95% "
                f"confidence intervals. Means [95% CI] and sample sizes: {families}. "
                "Rose and teal highlight mean correlations above +0.1 and below −0.1, "
                "respectively.",
                f"d, Mean raking KL and novel-cell fraction across 381 conditions "
                f"({n_hdac} HDAC, {381-n_hdac} other). Points in each dose trajectory "
                "give six-cell-line means at 0.05, 0.5 and 5 µM.",
                f"e, H4 at 5 µM; {counts} cells per overlay group. Each column shares its matched "
                "DMSO sample and coordinates across the two rows. The common embedding was fitted on "
                "disjoint real reference cells. Seed 42, evaluation draw 71042.",
            ]
            slide.NotesPage.Shapes.Placeholders(2).TextFrame.TextRange.Text = "\r".join(legend)
            export_and_verify(pres, slide, folder)
    finally:
        try:
            if pres is not None:
                pres.Saved = -1
                pres.Close()
        finally:
            try:
                if app is not None:
                    app.Quit()
            finally:
                pythoncom.CoUninitialize()


if __name__ == "__main__":
    main()