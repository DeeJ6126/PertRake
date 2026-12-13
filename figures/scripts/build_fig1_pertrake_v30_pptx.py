"""Build PertRake Fig. 1 beautified v3 addressing all 10 PI visual review comments:

1. Deleted clutter small labels: 'softmax', 'Positive baseline support', '0 Learned Params',
   'expm1 / norm', 'Discrete sparse counts', 'Alternating projection', 'CP10K profiles'.
2. Fixed Q̃ arrow crossing 'Sampling' -> 2-line left-aligned 'Poisson\nSampling' well clear of arrow.
3. Eliminated duplicate 'b' chip -> ONE single 'b = log1p(μ_DMSO)' chip at top of Col 3 drops
   cleanly into BOTH Asymmetric Basal Gate AND the '+' junction to its right, then straight down
   into Target Mean π̂_pert!
4. Color-coded each individual token inside [h_cd, h_ρ], [h_cell, h_ρ], [h_drug, h_ρ], [ρ index]
   to match its source encoder vector bar color (crystal-clear provenance with ZERO crossing wires).
"""

from math import exp
from pathlib import Path
import subprocess
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from pptx import Presentation
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

import build_fig1_pertrake_pptx as art

OUT_DIR = SCRIPTS_DIR.parent / "rendered"
PPTX = OUT_DIR / "fig1_pertrake_architecture.pptx"
PNG = OUT_DIR / "fig1_pertrake_architecture.png"

W, H = 13.80, 7.60
art.PAGE_W, art.PAGE_H = W, H

BG_BLUE = "F5F9FD"
BD_BLUE = "B8CFE3"
INK_BLUE = "1D4E7B"

BG_AMBER = "FDF9F3"
BD_AMBER = "E4C59E"
INK_AMBER = "8A450A"

BG_TEAL = "F2FAF8"
BD_TEAL = "A5D1C7"
INK_TEAL = "124E45"

# Distinct, Nature-editorial colorblind-safe Muted Plum for Dose (ρ / h_ρ)
PLUM = "7C4D8B"
INK_PLUM = "5E366D"
BG_PLUM = "F8F3FA"
BD_PLUM = "CCB4D6"
PLUM_MID = "EBDDF1"
DOSE_TILES = ("5E366D", "7C4D8B", "9B6FA9", "BC9BC7")
DOSE_GRID = ("F3EBF7", "D8C0E2", "A97DBB", "6C3F7D", "FAF7FC")

MAIN_GRAY = "5B6472"
GRAY_TILES = ("4B5360", "646D7A", "818A96", "A2AAB4", "C7CDD4")
HCD_TILES = ("1A5F56", "348075", "69ABA0", "4F8696", "9AC7BE")
TEAL_TILES = ("2E8271", "489A89", "68B3A3", "8ECAC0", "BCE1D9")
BLUE_TILES = ("255B96", "3B77B2", "5D93C5", "85AFD4", "B4CFE6")
HDRUG_TILES = ("9E420E", "C46118", "DC8335", "C87447", "EEB882")
AMBER_TILES = ("C97016", "DF8E33", "ECAD58", "F4C984", "FAE2B8")


def panel_letter(f, x, y, ch):
    art.label(f, f"Panel {ch}", x, y, 0.28, 0.28, ch, 14.0, art.INK, True, PP_ALIGN.LEFT)


def panel_heading(f, x, y, w, text, color):
    art.label(f, f"Heading {text}", x, y, w, 0.25, text, 10.6, color, True, PP_ALIGN.LEFT)


def rich_label(f, name, x, y, w, h, segments, size=8.2, default_color=art.TEXT, bold=False, align=PP_ALIGN.CENTER):
    """Render mixed normal/italic/subscript/colored runs in native PowerPoint.
    segments: list of tuples (text, style) or (text, style, hex_color).
    """
    frame = art.text_frame(f, name, x, y, w, h)
    p = frame.paragraphs[0]
    p.alignment = align
    p.space_before = p.space_after = Pt(0)
    for seg in segments:
        txt, sty = seg[0], seg[1]
        col = seg[2] if len(seg) > 2 else default_color
        run = p.add_run()
        run.text = txt
        run.font.name = art.SANS_FONT
        run.font.size = Pt(size)
        run.font.color.rgb = art.rgb(col)
        run.font.bold = bold
        if "i" in sty:
            run.font.italic = True
        if "sub" in sty:
            run._r.get_or_add_rPr().set("baseline", "-25000")


def token_pill_rich(f, name, x, y, w, h, fill, edge, segments, default_color, size=8.0):
    art.add_box(f, name, x, y, w, h, fill, edge, 0.80, 0.22)
    rich_label(f, name + " lbl", x + 0.02, y, w - 0.04, h, segments, size, default_color, True)
    f.barrier(name, x, y, w, h)


def draw_panel_a(f):
    """Top-left panel a: Control-only Pathway-Residual VAE -> Q0 > 0."""
    px, py, pw, ph = 0.22, 0.22, 9.08, 2.22
    art.add_box(f, "Panel a frame", px, py, pw, ph, BG_BLUE, BD_BLUE, 1.0, 0.03)
    panel_letter(f, px + 0.12, py + 0.09, "a")
    panel_heading(f, px + 0.40, py + 0.11, 4.20, "Control-Only Pathway–Residual VAE", INK_BLUE)

    cy = 1.40
    art.add_cell_cluster(f, 0.42, cy - 0.02, 0.94, perturbed=False)
    art.label(f, "DMSO cells lbl", 0.34, 1.94, 1.02, 0.22, "DMSO cells", 9.6, art.INK, True)
    art.add_expr_strip(f, 1.38, cy - 0.38, 0.16, 0.76, perturbed=False)
    art.arrow(f, "DMSO to encoder", (1.54, cy), (1.84, cy), art.SLATE, 1.15)

    enc_x, enc_y, enc_w, enc_h = 1.84, 0.78, 1.48, 1.24
    art.add_trapezoid(f, "VAE encoder", enc_x, enc_y, enc_w, enc_h, True, art.WHITE, art.BLUE)
    art.label(f, "VAE encoder lbl", enc_x, 2.06, enc_w, 0.22, "VAE Encoder", 9.8, art.INK, True)

    inputs = [(enc_x + 0.16, cy + dy) for dy in (-0.34, -0.17, 0.0, 0.17, 0.34)]
    hidden = [(enc_x + 0.46, cy + dy) for dy in (-0.23, 0.0, 0.23)]
    shared = [(enc_x + 0.78, cy + dy) for dy in (-0.15, 0.0, 0.15)]
    for src, dst in ((inputs, hidden), (hidden, shared)):
        art.connect_banks(f, src, dst, art.dense_edges(src, dst), "C7D2DE", 0.58)

    radius = 0.034
    for i, pts in enumerate((inputs, hidden, shared)):
        art.node_bank(f, f"Enc layer {i+1}", pts, art.BLUE, radius)

    lat_x, lat_y, lat_w, lat_h = 3.62, 0.80, 0.18, 1.20
    art.add_latent_bar(f, lat_x, lat_y, lat_w, lat_h)
    m_z = art.Math(10.0, art.INK)
    art.add_omml_box(f, "z_DMSO math", lat_x - 0.26, 0.52, 0.70, 0.24,
                     m_z, m_z.sub("z", "DMSO"), "z_DMSO")

    dec_x, dec_y, dec_w, dec_h = 5.28, 0.78, 1.26, 1.24
    art.add_trapezoid(f, "VAE decoder", dec_x, dec_y, dec_w, dec_h, False, art.WHITE, art.BLUE)
    art.label(f, "VAE decoder lbl", dec_x - 0.06, 2.06, dec_w + 0.12, 0.22, "VAE Decoder", 9.8, art.INK, True)

    for name, ink, enc_mid, lat_port, dec_mid, gcols in (
        ("Pathway", art.BLUE, cy - 0.20, 1.14, cy - 0.21, ("EEF5FC", "DFEEFA", "CFE6F7", "BEDCF4")),
        ("Residual", art.OCHRE, cy + 0.22, 1.72, cy + 0.21, ("FFF5EA", "FDECD6", "FADFC0", "F7D2A8")),
    ):
        head = [(enc_x + 1.20, enc_mid + dy) for dy in (-0.052, 0.052)]
        art.connect_banks(f, shared, head, art.dense_edges(shared, head), "C0CCD8", 0.62)
        art.node_bank(f, name + " enc head", head, ink, radius)
        for hx, hy in head:
            art.line(f, (hx + radius, hy), (enc_x + enc_w, enc_mid), ink, 0.95)
        art.route(f, name + " to latent",
                  [(enc_x + enc_w, enc_mid), (enc_x + enc_w + 0.14, enc_mid),
                   (enc_x + enc_w + 0.14, lat_port), (lat_x, lat_port)], ink, 1.05)
        art.arrow(f, name + " to decoder", (4.96, lat_port), (dec_x, lat_port), ink, 1.05)

        src = [(dec_x + 0.16, dec_mid + dy) for dy in (-0.09, 0.0, 0.09)]
        genes = [(dec_x + 1.08, dec_mid + dy) for dy in (-0.14, -0.047, 0.047, 0.14)]
        if name == "Pathway":
            art.connect_banks(f, src, genes, [(0, 0), (0, 2), (1, 1), (1, 2), (2, 3)], "8EB0CC", 0.75)
        else:
            inner = [(dec_x + 0.60, dec_mid + dy) for dy in (-0.11, 0.0, 0.11)]
            art.connect_banks(f, src, inner, art.dense_edges(src, inner), "C8D1DC", 0.58)
            art.connect_banks(f, inner, genes, art.dense_edges(inner, genes), "C8D1DC", 0.58)
            art.node_bank(f, "Residual dec hidden", inner, ink, radius)
        art.node_bank(f, name + " dec src", src, ink, radius)
        for j, ((gx, gy), gc) in enumerate(zip(genes, gcols)):
            art.oval(f, f"{name} out {j}", gx, gy, 2 * radius, 2 * radius, gc, ink, 0.80)
        art.line(f, (dec_x + dec_w, dec_mid), (6.84, dec_mid), ink, 1.05)
        art.line(f, (6.84, dec_mid), (6.84, cy), ink, 1.05)

    # Clean + junction -> Q0 > 0 (removed 'softmax' & 'Positive baseline support' small labels!)
    art.junction(f, "VAE logit sum", 6.84, cy, 0.11, "+", art.INDIGO, art.INDIGO)
    art.arrow(f, "Logits to Q0", (6.95, cy), (7.36, cy), art.INDIGO, 1.15)

    q_x, q_y, q_w, q_h = 7.36, cy - 0.38, 1.06, 0.76
    art.add_matrix_grid(f, "Support Q0 matrix", q_x, q_y, q_w, q_h, art.SUPPORT_COLORS)
    m_q = art.Math(12.2, INK_BLUE)
    art.add_omml_box(f, "Q0 symbol", q_x - 0.06, 0.64, q_w + 0.12, 0.30,
                     m_q, m_q.sub("Q", "0") + m_q.op(" > 0"), "Q₀ > 0")
    return q_x + q_w, cy


def add_plum_pill_icon(f, cx, cy):
    from math import cos, pi, sin
    angle, radius, half = -pi / 5, 0.052, 0.075
    def xy(u, v):
        return cx + u * cos(angle) - v * sin(angle), cy + u * sin(angle) + v * cos(angle)
    for side, start, color in ((1, -pi / 2, "A47AB4"), (-1, pi / 2, "F3EAF7")):
        arc = [xy(side * half + radius * cos(start + pi * i / 18),
                  radius * sin(start + pi * i / 18)) for i in range(19)]
        art.freeform(f, "Dose capsule half", [xy(0, -side * radius), *arc,
                     xy(0, side * radius)], color, INK_PLUM, 0.80, True)


def draw_panel_b(f):
    """Bottom-left panel b: Basal-Gated Population Anchor -> pi_hat_pert (single b chip, zero duplicate!)."""
    px, py, pw, ph = 0.22, 2.66, 9.08, 4.72
    art.add_box(f, "Panel b frame", px, py, pw, ph, BG_AMBER, BD_AMBER, 1.0, 0.025)
    panel_letter(f, px + 0.12, py + 0.09, "b")
    panel_heading(f, px + 0.40, py + 0.11, 3.80, "Basal-Gated Population Anchor", INK_AMBER)

    # --- Column 1: Three aligned Input Encoders (x = 0.40 .. 2.46) ---
    enc_x, enc_w, enc_h = 0.40, 2.06, 1.14
    ys = (3.16, 4.54, 5.92)

    # 1a. Drug Encoder
    y0, cy_drug = ys[0], ys[0] + 0.62
    art.add_box(f, "Drug enc card", enc_x, y0, enc_w, enc_h, art.WHITE, "E2B57E", 0.92, 0.08)
    art.label(f, "Drug enc title", enc_x + 0.08, y0 + 0.05, enc_w - 0.16, 0.22,
              "Drug (ECFP4-count)", 8.9, art.INK, True, PP_ALIGN.LEFT)
    art.add_aspirin_icon(f, enc_x + 0.24, cy_drug)
    art.add_bars(f, "RDKit bars", enc_x + 0.54, cy_drug - 0.15, 0.39, 0.30,
                 (0.25, 0.78, 0.0, 0.52, 0.28, 1.0, 0.0, 0.48), AMBER_TILES)
    art.add_mlp_icon(f, "Drug MLP", enc_x + 1.09, cy_drug - 0.16, 0.44, 0.32,
                     [(art.WHITE, art.OCHRE)] * 3, (art.AMBER_MID, art.OCHRE))
    art.add_vec_bar(f, "h_drug bar", enc_x + 1.72, cy_drug - 0.17, 0.16, 0.34, HDRUG_TILES, art.OCHRE)
    for a, b, nm in ((enc_x + 0.41, enc_x + 0.54, "d1"), (enc_x + 0.93, enc_x + 1.09, "d2"), (enc_x + 1.53, enc_x + 1.72, "d3")):
        art.arrow(f, "Drug " + nm, (a, cy_drug), (b, cy_drug), art.AMBER, 0.95)
    art.label(f, "RDKit lbl", enc_x + 0.48, y0 + 0.90, 0.52, 0.18, "RDKit", 7.8, art.SLATE)
    art.label(f, "Drug MLP lbl", enc_x + 1.05, y0 + 0.90, 0.52, 0.18, "MLP", 7.8, art.SLATE)
    m = art.Math(8.8, art.OCHRE)
    art.add_omml_box(f, "h_drug math", enc_x + 1.56, y0 + 0.89, 0.48, 0.20, m, m.sub("h", "drug"), "h_drug")

    # 1b. Control Pool Encoder
    y1, cy_cell = ys[1], ys[1] + 0.62
    art.add_box(f, "Cell enc card", enc_x, y1, enc_w, enc_h, art.WHITE, BD_BLUE, 0.92, 0.08)
    art.label(f, "Cell enc title", enc_x + 0.08, y1 + 0.05, enc_w - 0.16, 0.22,
              "Control Pool (DMSO)", 8.9, art.INK, True, PP_ALIGN.LEFT)
    art.add_cell_cluster(f, enc_x + 0.05, cy_cell + 0.02, 0.42, perturbed=False)
    art.add_bars(f, "DMSO stats bars", enc_x + 0.54, cy_cell - 0.15, 0.39, 0.30,
                 (0.45, 0.95, 0.65, 0.78), art.CELL_COLORS)
    art.add_mlp_icon(f, "Cell ResMLP", enc_x + 1.09, cy_cell - 0.16, 0.44, 0.32,
                     [(art.WHITE, art.BLUE)] * 3, (art.BLUE_MID, art.BLUE))
    art.add_vec_bar(f, "h_cell bar", enc_x + 1.72, cy_cell - 0.17, 0.16, 0.34, art.CELL_COLORS, art.BLUE)
    for a, b, nm in ((enc_x + 0.42, enc_x + 0.54, "c1"), (enc_x + 0.93, enc_x + 1.09, "c2"), (enc_x + 1.53, enc_x + 1.72, "c3")):
        art.arrow(f, "Cell " + nm, (a, cy_cell), (b, cy_cell), art.BLUE, 0.95)
    art.label(f, "Stats lbl", enc_x + 0.44, y1 + 0.90, 0.60, 0.18, "Moments", 7.8, art.SLATE)
    art.label(f, "ResMLP lbl", enc_x + 1.01, y1 + 0.90, 0.60, 0.18, "ResMLP", 7.8, art.SLATE)
    m = art.Math(8.8, art.BLUE)
    art.add_omml_box(f, "h_cell math", enc_x + 1.56, y1 + 0.89, 0.48, 0.20, m, m.sub("h", "cell"), "h_cell")

    # 1c. Dose Encoder (Muted Plum palette — distinct from Drug amber, harmonious on warm cream!)
    y2, cy_dose = ys[2], ys[2] + 0.62
    art.add_box(f, "Dose enc card", enc_x, y2, enc_w, enc_h, art.WHITE, BD_PLUM, 0.95, 0.08)
    art.label(f, "Dose enc title", enc_x + 0.08, y2 + 0.05, enc_w - 0.16, 0.22,
              "Dose (0.05–5.0 µM)", 8.9, art.INK, True, PP_ALIGN.LEFT)
    add_plum_pill_icon(f, enc_x + 0.24, cy_dose)
    art.add_matrix_grid(f, "Dose code grid", enc_x + 0.54, cy_dose - 0.15, 0.39, 0.30,
                        DOSE_GRID, ((1, 3, 0, 0), (2, 0, 3, 0), (3, 0, 0, 3)))
    art.add_mlp_icon(f, "Dose MLP", enc_x + 1.09, cy_dose - 0.16, 0.44, 0.32,
                     [(art.WHITE, PLUM)] * 3, (PLUM_MID, INK_PLUM))
    art.add_vec_bar(f, "h_rho bar", enc_x + 1.72, cy_dose - 0.17, 0.16, 0.34, DOSE_TILES, INK_PLUM)
    for a, b, nm in ((enc_x + 0.41, enc_x + 0.54, "r1"), (enc_x + 0.93, enc_x + 1.09, "r2"), (enc_x + 1.53, enc_x + 1.72, "r3")):
        art.arrow(f, "Dose " + nm, (a, cy_dose), (b, cy_dose), PLUM, 0.95)
    art.label(f, "Dose code lbl", enc_x + 0.43, y2 + 0.90, 0.62, 0.18, "Log + 1-hot", 7.6, art.SLATE)
    art.label(f, "Dose MLP lbl", enc_x + 1.05, y2 + 0.90, 0.52, 0.18, "MLP", 7.8, art.SLATE)
    m = art.Math(8.8, INK_PLUM)
    art.add_omml_box(f, "h_rho math", enc_x + 1.56, y2 + 0.89, 0.48, 0.20, m, m.sub("h", "ρ", True), "h_ρ")

    # --- Column 2: Context Fusion & Dose Gate + 4-Branch Gene Head (x = 2.76 .. 6.32) ---
    fus_x, fus_y, fus_w, fus_h = 2.76, 3.16, 3.56, 1.14
    cy_fus = fus_y + 0.64
    art.add_box(f, "Fusion gate card", fus_x, fus_y, fus_w, fus_h, art.WHITE, "E2B57E", 0.92, 0.08)
    art.label(f, "Fusion gate title", fus_x + 0.10, fus_y + 0.05, 3.36, 0.22,
              "Context Fusion & Monotonic–Biphasic Dose Gate", 8.7, art.INK, True, PP_ALIGN.LEFT)

    fm_x, fm_w, fm_h = 2.92, 0.50, 0.40
    up_in, lo_in = art.add_mlp_icon(
        f, "Fusion MLP", fm_x, cy_fus - fm_h / 2, fm_w, fm_h,
        [(art.AMBER_MID, art.AMBER), (art.BLUE_MID, art.BLUE)], (art.TEAL_MID, art.TEAL), fusion=True
    )
    art.route(f, "h_drug to fusion", [(enc_x + enc_w, cy_drug), (2.58, cy_drug), (2.58, up_in[1]), up_in], art.AMBER, 1.05)
    art.route(f, "h_cell to fusion", [(enc_x + enc_w, cy_cell), (2.66, cy_cell), (2.66, lo_in[1]), lo_in], art.BLUE, 1.05)

    plus_x = 3.64
    art.route(f, "Residual identity skip",
              [(2.84, up_in[1]), (2.84, cy_fus - 0.30), (plus_x, cy_fus - 0.30), (plus_x, cy_fus - 0.085)],
              "A8B3C0", 0.85, head=True)
    art.junction(f, "Fusion residual plus", plus_x, cy_fus, 0.085, "+", art.TEAL, INK_TEAL)
    art.arrow(f, "Fusion MLP to plus", (fm_x + fm_w, cy_fus), (plus_x - 0.085, cy_fus), art.TEAL, 1.0)
    art.add_vec_bar(f, "h_cd bar", 3.86, cy_fus - 0.16, 0.15, 0.32, HCD_TILES, art.TEAL)
    art.arrow(f, "Plus to h_cd", (plus_x + 0.085, cy_fus), (3.86, cy_fus), art.TEAL, 1.0)
    m = art.Math(8.7, art.TEAL)
    art.add_omml_box(f, "h_cd math", 3.72, fus_y + 0.90, 0.44, 0.20, m, m.sub("h", "cd"), "h_cd")

    dg_x, dg_w, dg_h = 4.18, 0.70, 0.42
    dg_y = cy_fus - dg_h / 2
    art.add_box(f, "Dose gate plot", dg_x, dg_y, dg_w, dg_h, BG_PLUM, BD_PLUM, 0.90, 0.08)
    ax, ay = dg_x + 0.07, dg_y + dg_h - 0.055
    art.line(f, (ax, ay), (dg_x + dg_w - 0.055, ay), art.BORDER, 0.60)
    art.line(f, (ax, ay), (ax, dg_y + 0.045), art.BORDER, 0.60)
    def logistic(t):
        return ax + 0.025 + 0.50 * t, ay - 0.015 - 0.27 / (1 + exp(-8 * (t - 0.5)))
    art.add_smooth_curve(f, "Dose gate curve", [logistic(i / 40) for i in range(41)], PLUM, 1.60)
    for t in (0.12, 0.50, 0.88):
        art.oval(f, "Dose dot", *logistic(t), 0.044, 0.044, INK_PLUM)
    art.arrow(f, "h_cd to dose gate", (4.01, cy_fus), (dg_x, cy_fus), art.TEAL, 1.0)
    rich_label(f, "Dose gate sublbl", dg_x - 0.12, fus_y + 0.91, dg_w + 0.24, 0.19,
               [("Dose Gate (", "", INK_PLUM), ("h", "i", INK_PLUM), ("ρ", "isub", INK_PLUM), (")", "", INK_PLUM)],
               7.7, INK_PLUM, True)

    gm_x, gm_w, gm_h = 5.06, 0.80, 0.30
    strip_x = 6.02
    collect_x = 6.46
    art.arrow(f, "Gate to main", (dg_x + dg_w, cy_fus), (gm_x, cy_fus), MAIN_GRAY, 1.0)
    art.add_trapezoid(f, "Gated main trap", gm_x, cy_fus - gm_h / 2, gm_w, gm_h, False, art.WHITE, MAIN_GRAY)
    art.label(f, "Gated main lbl", gm_x + 0.02, cy_fus - 0.11, gm_w - 0.04, 0.22, "Gated main", 7.9, MAIN_GRAY, True)
    art.arrow(f, "Gated main vec arr", (gm_x + gm_w, cy_fus), (strip_x, cy_fus), MAIN_GRAY, 0.95)
    art.add_vec_bar(f, "Gated main vec", strip_x, cy_fus - 0.13, 0.14, 0.26, GRAY_TILES, MAIN_GRAY)
    art.line(f, (strip_x + 0.14, cy_fus), (collect_x, cy_fus), MAIN_GRAY, 1.0)

    # 2b. Auxiliary Gene Anchor Head (y = 4.54 .. 7.14) — token-colored provenance pills (ZERO wire crossings!)
    gh_x, gh_y, gh_w, gh_h = 2.76, 4.54, 3.56, 2.60
    art.add_box(f, "Aux branches card", gh_x, gh_y, gh_w, gh_h, art.WHITE, "E2B57E", 0.92, 0.06)
    art.label(f, "Gene head title", gh_x + 0.10, gh_y + 0.06, 3.36, 0.22,
              "Low-Rank Gene Branches & Dose Bias (14k genes)", 8.7, art.INK, True, PP_ALIGN.LEFT)

    # Each token inside the pill inherits its exact source color: h_cd teal, h_cell blue, h_drug amber, h_ρ / ρ muted plum!
    rows = [
        ("Residual",
         [("[", "", art.SLATE), ("h", "i", art.TEAL), ("cd", "sub", art.TEAL), (", ", "", art.SLATE),
          ("h", "i", INK_PLUM), ("ρ", "isub", INK_PLUM), ("]", "", art.SLATE)],
         BG_TEAL, art.TEAL, art.TEAL, TEAL_TILES, 5.02),
        ("Cell × dose",
         [("[", "", art.SLATE), ("h", "i", art.BLUE), ("cell", "sub", art.BLUE), (", ", "", art.SLATE),
          ("h", "i", INK_PLUM), ("ρ", "isub", INK_PLUM), ("]", "", art.SLATE)],
         BG_BLUE, art.BLUE, art.BLUE, BLUE_TILES, 5.58),
        ("Drug × dose",
         [("[", "", art.SLATE), ("h", "i", art.OCHRE), ("drug", "sub", art.OCHRE), (", ", "", art.SLATE),
          ("h", "i", INK_PLUM), ("ρ", "isub", INK_PLUM), ("]", "", art.SLATE)],
         BG_AMBER, art.AMBER, art.OCHRE, AMBER_TILES, 6.14),
        ("Dose bias",
         [("[", "", art.SLATE), ("ρ", "i", INK_PLUM), (" index", "", INK_PLUM), ("]", "", art.SLATE)],
         BG_PLUM, PLUM, INK_PLUM, None, 6.72),
    ]
    for name, segs, bg, edge, tc, tiles, ry in rows:
        token_pill_rich(f, f"{name} in", 2.90, ry - 0.135, 1.06, 0.27, bg, edge, segs, tc, 7.9)
        art.arrow(f, f"{name} arr1", (3.96, ry), (4.26, ry), edge, 0.95)
        if tiles is not None:
            art.add_trapezoid(f, f"{name} trap", 4.26, ry - 0.15, 1.34, 0.30, False, art.WHITE, edge)
            art.label(f, f"{name} lbl", 4.28, ry - 0.11, 1.30, 0.22, name, 8.5, tc, True)
            art.arrow(f, f"{name} arr2", (5.60, ry), (strip_x, ry), edge, 0.95)
            art.add_vec_bar(f, f"{name} vec", strip_x, ry - 0.13, 0.14, 0.26, tiles, edge)
            art.line(f, (strip_x + 0.14, ry), (collect_x, ry), edge, 0.95)
        else:
            art.add_box(f, "Dose bias chip", 4.26, ry - 0.14, 1.34, 0.28, BG_PLUM, edge, 0.95, 0.16)
            art.label(f, "Dose bias lbl", 4.28, ry - 0.11, 1.30, 0.22, "Dose bias", 8.5, tc, True)
            art.line(f, (5.60, ry), (collect_x, ry), edge, 0.95)

    art.line(f, (collect_x, cy_fus), (collect_x, 6.72), art.SLATE, 1.05)

    # --- Column 3: ONE single b chip feeding BOTH Asymmetric Basal Gate AND '+' -> Target Mean π̂_pert! ---
    cy_gate = 5.02
    art.junction(f, "Branch sum plus", 6.66, cy_gate, 0.095, "+", art.AMBER, art.OCHRE)
    art.line(f, (collect_x, cy_gate), (6.565, cy_gate), art.SLATE, 1.05)

    # Asymmetric Basal Gate card: x = 6.96 .. 8.54 (width 1.58"), y = 4.16 .. 5.88
    bg_x, bg_y, bg_w, bg_h = 6.96, 4.16, 1.58, 1.72
    art.add_box(f, "Basal gate card", bg_x, bg_y, bg_w, bg_h, art.WHITE, art.WARM_EDGE, 1.0, 0.07)
    art.label(f, "Basal gate title", bg_x + 0.04, bg_y + 0.06, bg_w - 0.08, 0.22,
              "Asymmetric Basal Gate", 8.6, art.INK, True)

    ax, ay, aw, ah = bg_x + 0.30, bg_y + 1.48, 0.72, 0.86
    floor = 0.30
    art.line(f, (ax, ay), (ax + aw + 0.04, ay), art.BORDER, 0.78)
    art.line(f, (ax, ay), (ax, ay - ah), art.BORDER, 0.78)
    art.line(f, (ax - 0.03, ay - ah), (ax, ay - ah), art.BORDER, 0.78)

    def bcurve(t, intercept, k):
        bval = 1.4 * t
        g = intercept + (1 - intercept) * bval / (bval + k)
        return ax + aw * t, ay - ah * g

    for intercept, k, col, nm in ((floor, 0.24, art.TEAL, "Up"), (0.0, 0.46, art.AMBER, "Down")):
        pts = [bcurve(i / 50, intercept, k) for i in range(51)]
        art.add_smooth_curve(f, nm + " basal curve", pts, col, 1.75)
        art.oval(f, nm + " start", *pts[0], 0.050, 0.050, col)

    m1 = art.Math(8.0, art.SLATE)
    art.add_omml_box(f, "Gate 1", ax - 0.24, ay - ah - 0.09, 0.18, 0.18, m1, m1.op("1"), "1")
    ms = art.Math(8.2, art.TEAL)
    art.add_omml_box(f, "Gate s0", ax - 0.28, ay - floor * ah - 0.10, 0.24, 0.20, ms, ms.sub("s", "0"), "s₀")
    mb = art.Math(8.2, art.SLATE)
    art.add_omml_box(f, "Gate b", ax + aw + 0.04, ay - 0.09, 0.17, 0.18, mb, mb.run("b"), "b")
    art.label(f, "Up lbl", ax + aw + 0.02, bcurve(1.0, floor, 0.24)[1] - 0.14, 0.52, 0.18, "Up (+)", 7.7, art.TEAL, True, PP_ALIGN.LEFT)
    art.label(f, "Down lbl", ax + aw + 0.02, bcurve(1.0, 0.0, 0.46)[1] - 0.01, 0.54, 0.18, "Down (−)", 7.7, art.OCHRE, True, PP_ALIGN.LEFT)

    art.arrow(f, "Sum to basal gate", (6.755, cy_gate), (bg_x, cy_gate), art.AMBER, 1.1)

    # ONE SINGLE b = log1p(μ_DMSO) chip spanning top of Basal Gate + '+' junction!
    add_cx, add_cy = 8.94, cy_gate  # 8.94, 5.02 — cleanly to the right of Basal Gate!
    b_x, b_y, b_w, b_h = 7.40, 3.16, 1.74, 0.36
    art.add_box(f, "Basal chip", b_x, b_y, b_w, b_h, art.WHITE, art.WARM_EDGE, 0.95, 0.12)
    m_b = art.Math(8.9, art.OCHRE)
    art.add_omml_box(f, "Basal eq", b_x + 0.04, b_y + 0.02, b_w - 0.08, b_h - 0.04,
                     m_b, m_b.run("b") + m_b.op(" = log1p(") + m_b.sub("μ", "DMSO") + m_b.op(")"),
                     "b = log1p(μ_DMSO)")

    # Clean fork directly under the single b chip -> straight down into Basal Gate (7.75) AND straight down into + (8.94)!
    gate_cx = bg_x + bg_w / 2  # 7.75
    fork_y = 3.74
    art.line(f, (b_x + b_w / 2, b_y + b_h), (b_x + b_w / 2, fork_y), art.AMBER, 1.05, name="b stem")
    art.line(f, (gate_cx, fork_y), (add_cx, fork_y), art.AMBER, 1.05, name="b fork bar")
    art.oval(f, "b fork dot", b_x + b_w / 2, fork_y, 0.056, 0.056, art.AMBER)
    art.arrow(f, "b into basal gate", (gate_cx, fork_y), (gate_cx, bg_y), art.AMBER, 1.05)
    art.arrow(f, "b into add", (add_cx, fork_y), (add_cx, add_cy - 0.10), art.AMBER, 1.05)

    # Δμ̂_g exits Basal Gate horizontally right into '+' at (8.94, 5.02)!
    art.junction(f, "Add basal mean", add_cx, add_cy, 0.10, "+", art.AMBER, art.OCHRE)
    art.arrow(f, "Basal gate to add", (bg_x + bg_w, cy_gate), (add_cx - 0.10, cy_gate), art.AMBER, 1.1)
    m_d = art.Math(8.8, art.OCHRE)
    art.add_omml_box(f, "Delta mu math", 8.53, cy_gate + 0.11, 0.36, 0.22, m_d, m_d.shift(), "Δμ̂_g")

    # Clean vertical drop from '+' straight into Target Mean π̂_pert! (Removed 'expm1 / norm' small text!)
    tx, ty, tw, th = 7.98, 6.22, 1.16, 0.80
    art.add_box(f, "Target mean card", tx, ty, tw, th, "FFF3E3", art.AMBER, 1.35, 0.10)
    art.label(f, "Target mean lbl", tx + 0.02, ty + 0.08, tw - 0.04, 0.22, "Target Mean", 8.8, INK_AMBER, True)
    m_pi = art.Math(11.6, INK_AMBER)
    art.add_omml_box(f, "pi_pert math", tx + 0.04, ty + 0.34, tw - 0.08, 0.34, m_pi, m_pi.target(), "π̂_pert")
    art.arrow(f, "Add to target", (add_cx, add_cy + 0.10), (add_cx, ty), art.AMBER, 1.15)

    return tx + tw, ty + th / 2


def draw_panel_c(f, q0_port, pi_port):
    """Right-hand panel c: Calibrated Poisson-IPF Readout -> Perturbed Cells X̂_pert (ultra clean!)."""
    px, py, pw, ph = 9.56, 0.22, 4.02, 7.16
    art.add_box(f, "Panel c frame", px, py, pw, ph, BG_TEAL, BD_TEAL, 1.05, 0.025)
    panel_letter(f, px + 0.12, py + 0.09, "c")
    panel_heading(f, px + 0.40, py + 0.11, 2.95, "Calibrated Poisson-IPF", INK_TEAL)
    # Removed '0 Learned Params' badge per PI comment!

    card_x, card_w = 10.12, 3.26
    cx = card_x + 1.46  # 11.58 — ample clearance right of 2-line 'Poisson\nSampling' title!

    # --- Step 1: Pre-Poisson IPF (4 steps) ---
    s1_y, s1_h = 0.72, 1.34
    art.add_box(f, "Pre-IPF card", card_x, s1_y, card_w, s1_h, art.WHITE, "8CBDAF", 1.0, 0.06)
    art.label(f, "Pre-IPF title", card_x + 0.10, s1_y + 0.07, 2.20, 0.22,
              "Pre-Poisson IPF", 9.6, INK_TEAL, True, PP_ALIGN.LEFT)
    art.label(f, "Pre-IPF steps", card_x + 2.22, s1_y + 0.07, 0.94, 0.22,
              "4 steps", 8.5, art.TEAL, True, PP_ALIGN.RIGHT)
    art.add_scaling_icon(f, "Pre-IPF scaling", card_x + 1.02, s1_y + 0.78)

    art.label(f, "Pre row cap", card_x + 1.80, s1_y + 0.34, 1.36, 0.17, "Row simplex", 7.7, art.BLUE, True)
    m_row = art.Math(8.7, art.BLUE)
    art.add_omml_box(f, "Pre row eq", card_x + 1.80, s1_y + 0.50, 1.36, 0.22,
                     m_row, art.subscript(m_row.op("∑"), m_row.run("j")) + m_row.sub("Q", "ij", True) + m_row.op(" = 1"), "∑ⱼ Qᵢⱼ = 1")
    art.label(f, "Pre col cap", card_x + 1.80, s1_y + 0.76, 1.36, 0.17, "Column mean", 7.7, art.TEAL, True)
    m_col = art.Math(8.4, INK_TEAL)
    art.add_omml_box(f, "Pre col eq", card_x + 1.78, s1_y + 0.92, 1.40, 0.36,
                     m_col, m_col.fraction(m_col.op("1"), m_col.run("N")) + art.subscript(m_col.op("∑"), m_col.run("i")) + m_col.sub("Q", "ij", True) + m_col.op(" ≈ ") + m_col.target(gene=True),
                     "(1/N)∑ᵢ Qᵢⱼ ≈ π̂_pert,j")

    art.arrow(f, "Q0 into Pre-IPF", q0_port, (card_x, q0_port[1]), art.INDIGO, 1.30)

    # --- Step 2: Poisson Sampling (single horizontal line left of Q̃ arrow -> ZERO overlap!) ---
    s2_y, s2_h = 2.36, 1.52
    art.add_box(f, "Poisson card", card_x, s2_y, card_w, s2_h, art.WHITE, "8CBDAF", 1.0, 0.06)
    art.label(f, "Poisson title", card_x + 0.10, s2_y + 0.07, 1.32, 0.22,
              "Poisson Sampling", 9.6, INK_TEAL, True, PP_ALIGN.LEFT)

    py_mid = s2_y + 0.78
    art.add_bars(f, "Lib size hist", card_x + 0.26, py_mid - 0.16, 0.56, 0.32,
                 (0.20, 0.58, 0.96, 0.72, 0.34), ("B8D9EA", "85B9D6", art.BLUE, "5A97BE", "9AC7DF"))
    m_lib = art.Math(8.4, art.BLUE)
    art.add_omml_box(f, "Lib law math", card_x + 0.10, py_mid + 0.17, 0.92, 0.22,
                     m_lib, m_lib.sub("L", "i", True) + m_lib.op(" ∼ ") + art.subscript(m_lib.hat("P"), m_lib.run("L")) + m_lib.op("(DMSO)"),
                     "Lᵢ ∼ P̂_L(DMSO)")

    # × node sits cleanly at cx = 11.58 (0.34" to the right of 'Poisson\nSampling'!)
    art.junction(f, "Poisson mult", cx, py_mid, 0.10, "×", art.TEAL, INK_TEAL)
    art.arrow(f, "Pre-IPF Qtilde into mult", (cx, s1_y + s1_h), (cx, py_mid - 0.10), art.TEAL, 1.20)
    m_qt = art.Math(9.8, art.TEAL)
    art.add_omml_box(f, "Q tilde math", cx + 0.09, s1_y + s1_h + 0.03, 0.32, 0.22, m_qt, m_qt.tilde("Q"), "Q̃")

    art.arrow(f, "Lib to mult", (card_x + 0.82, py_mid), (cx - 0.10, py_mid), art.BLUE, 1.05)

    # Larger, cleaner sparse count matrix (removed 'Discrete sparse counts' small text!)
    counts_x = cx + 0.44
    counts_pattern = ((0, 2, 0, 3, 0), (1, 0, 4, 0, 2), (0, 2, 0, 1, 0))
    art.add_matrix_grid(f, "Poisson count grid", counts_x, py_mid - 0.26, 0.84, 0.52,
                        art.COUNT_COLORS, counts_pattern)
    art.arrow(f, "Mult to counts", (cx + 0.10, py_mid), (counts_x, py_mid), art.TEAL, 1.05)

    m_poi = art.Math(9.1, INK_TEAL)
    art.add_omml_box(f, "Poisson eq", card_x + 0.58, s2_y + 1.22, 2.24, 0.24,
                     m_poi,
                     m_poi.sub("C", "ij", True) + m_poi.op(" ∼ Poisson(") + m_poi.sub("L", "i", True) + m_poi.op(" · ") + art.subscript(m_poi.tilde("Q"), m_poi.run("ij")) + m_poi.op(")"),
                     "Cᵢⱼ ∼ Poisson(Lᵢ · Q̃ᵢⱼ)")

    # --- Step 3: Post-Poisson IPF (4 steps) + clean Alternating Projection geometry (removed small text!) ---
    s3_y, s3_h = 4.18, 1.34
    art.arrow(f, "Poisson to Post-IPF", (cx, s2_y + s2_h), (cx, s3_y), art.TEAL, 1.20)

    art.add_box(f, "Post-IPF card", card_x, s3_y, card_w, s3_h, art.WHITE, "8CBDAF", 1.0, 0.06)
    art.label(f, "Post-IPF title", card_x + 0.10, s3_y + 0.07, 2.20, 0.22,
              "Post-Poisson IPF", 9.6, INK_TEAL, True, PP_ALIGN.LEFT)
    art.label(f, "Post-IPF steps", card_x + 2.22, s3_y + 0.07, 0.94, 0.22,
              "4 steps", 8.5, art.TEAL, True, PP_ALIGN.RIGHT)
    art.add_scaling_icon(f, "Post-IPF scaling", card_x + 1.02, s3_y + 0.78)

    art.label(f, "Raking geom title", card_x + 1.56, s3_y + 0.34, 1.66, 0.20,
              "Raking Geometry (schematic)", 7.8, INK_TEAL, True)
    ux, uy, span, slope = card_x + 1.88, s3_y + 1.18, 1.12, 0.50
    art.line(f, (ux, uy), (ux + span, uy), art.BLUE, 1.20, name="Row manifold")
    art.line(f, (ux, uy - slope * span), (ux + span, uy), art.TEAL, 1.20, name="Col manifold")
    u = 0.09
    for i in range(3):
        nu = (u + slope * slope * span) / (1 + slope * slope)
        v = uy - slope * (span - nu)
        art.line(f, (ux + u, uy), (ux + nu, v), art.SLATE, 0.88, head=True, name=f"Proj c{i}")
        art.line(f, (ux + nu, v), (ux + nu, uy), art.SLATE, 0.88, head=True, name=f"Proj r{i}")
        u = nu
    art.oval(f, "Raking fixed pt", ux + span, uy, 0.068, 0.068, INK_TEAL)

    # Vertical amber target rail inside Panel c's left gutter
    rail_x = 9.84
    pre_tap_y = s1_y + 1.02
    post_tap_y = s3_y + 0.74
    art.line(f, pi_port, (rail_x, pi_port[1]), art.AMBER, 1.30, name="pi_pert bridge")
    art.line(f, (rail_x, pi_port[1]), (rail_x, pre_tap_y), art.AMBER, 1.30, name="pi_pert vertical rail")
    art.arrow(f, "pi_pert into Pre-IPF", (rail_x, pre_tap_y), (card_x, pre_tap_y), art.AMBER, 1.25)
    art.arrow(f, "pi_pert into Post-IPF", (rail_x, post_tap_y), (card_x, post_tap_y), art.AMBER, 1.25)
    art.oval(f, "pi_pert junction dot", rail_x, post_tap_y, 0.065, 0.065, art.AMBER)
    art.add_box(f, "Rail pi mask", rail_x - 0.22, 2.98, 0.44, 0.28, BG_TEAL, None, 0, 0.15)
    m_rail = art.Math(9.0, INK_AMBER)
    art.add_omml_box(f, "Rail pi lbl", rail_x - 0.22, 3.00, 0.44, 0.24, m_rail, m_rail.target(), "π̂_pert")

    # --- Output Hero Card: Perturbed Cells X̂_pert (removed 'CP10K profiles' small text!) ---
    s4_y, s4_h = 5.84, 1.34
    art.arrow(f, "Post-IPF to output", (cx, s3_y + s3_h), (cx, s4_y), art.TEAL, 1.25)

    art.add_box(f, "Output card", card_x, s4_y, card_w, s4_h, "E8F5F1", art.TEAL, 1.25, 0.07)
    oy = s4_y + 0.67
    art.add_matrix_grid(f, "Output X matrix", card_x + 0.20, oy - 0.30, 0.78, 0.60, art.OUTPUT_COLORS)
    art.arrow(f, "Matrix to strip", (card_x + 0.98, oy), (card_x + 1.22, oy), art.TEAL, 1.15)
    art.add_expr_strip(f, card_x + 1.22, oy - 0.38, 0.16, 0.76, perturbed=True)
    art.add_cell_cluster(f, card_x + 1.48, oy, 0.94, perturbed=True)
    art.label(f, "Perturbed lbl", card_x + 2.34, s4_y + 0.28, 0.88, 0.36,
              "Perturbed\nCells", 9.4, art.INK, True)
    m_x = art.Math(11.6, INK_TEAL)
    art.add_omml_box(f, "X_pert math", card_x + 2.34, s4_y + 0.70, 0.88, 0.32,
                     m_x, art.subscript(m_x.hat("X"), m_x.op("pert")), "X̂_pert")


def export_png(pptx_path: Path, png_path: Path):
    def ps_path(p):
        return "'" + str(p.resolve()).replace("'", "''") + "'"
    w_px = 4000
    h_px = round(w_px * H / W)
    ps = f"""
$ErrorActionPreference = 'Stop'
$app = New-Object -ComObject PowerPoint.Application
$pres = $null
try {{
    $pres = $app.Presentations.Open({ps_path(pptx_path)}, -1, 0, 0)
    $slide = $pres.Slides.Item(1)
    $slide.Export({ps_path(png_path)}, 'PNG', {w_px}, {h_px})
}} finally {{
    if ($null -ne $pres) {{
        $pres.Saved = -1
        $pres.Close()
    }}
    if ($app.Presentations.Count -eq 0) {{ $app.Quit() }}
    [void][Runtime.InteropServices.Marshal]::ReleaseComObject($app)
}}
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def main():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = art.rgb(art.WHITE)

    f = art.Figure(slide)
    q0_port = draw_panel_a(f)
    pi_port = draw_panel_b(f)
    draw_panel_c(f, q0_port, pi_port)

    prs.save(str(PPTX))
    print(f"Saved PPTX: {PPTX}")
    export_png(PPTX, PNG)
    print(f"Exported PNG: {PNG}")


if __name__ == "__main__":
    main()
