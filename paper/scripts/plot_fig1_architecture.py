"""Generate publication-grade Figure 1 for DeBoil-EDL (ESWA / DSS two-column vector figure).

Left panel (a): May 1 Point-in-Time Firewall & DeBoil-EDL Three-View Evidential Pipeline
  (both MD&A and KAM narratives pass through frozen BGE-M3 + train-only centering first;
  centered MD&A routes to Shared Siamese Risk Adapter while centered KAMs + prior-year
  t-1 corpus pass through 2-Stage EB Shrinkage -> Cone Gram-Schmidt -> Adapter).
Right panel (b): Non-Negative Cone Second-Order Gram-Schmidt Orthogonal Decoupling Geometry
  with clean 3D perspective separation and true perspective orthogonality markers.
Right panel (c): Exact Subjective Logic Simplex contrasting Simultaneous Symmetric Yager
  conflict preservation against classical Dempster uncertainty collapse (Zadeh paradox).

Outputs:
  - results/figures/fig1_architecture_geometry.pdf (vector)
  - results/figures/fig1_architecture_geometry.png (300 DPI raster)
"""

from __future__ import annotations

import atexit
import os
import tempfile
from pathlib import Path
from typing import Sequence, Tuple

if not os.environ.get("MPLCONFIGDIR"):
    _MPL_TMPDIR = tempfile.TemporaryDirectory(prefix="mpl_fig1_")
    os.environ["MPLCONFIGDIR"] = _MPL_TMPDIR.name
    atexit.register(_MPL_TMPDIR.cleanup)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon
import numpy as np


# Colorblind-safe publication palette consistent with Figures 2-4
C_CRIMSON = "#B83227"
C_CRIMSON_BG = "#FDEDEC"
C_NAVY = "#1F4E79"
C_NAVY_BG = "#EBF3FA"
C_TEAL = "#147D73"
C_TEAL_BG = "#E8F6F3"
C_AMBER = "#C87D14"
C_AMBER_BG = "#FEF5E7"
C_SLATE = "#2C3E50"
C_LIGHT_GRAY = "#F4F6F7"
C_BORDER_GRAY = "#95A5A6"
C_FIREWALL = "#C0392B"
C_PURPLE = "#6C3483"
C_PURPLE_BG = "#F4ECF7"


def _exact_yager_3view(
    opinions: Tuple[Tuple[float, float, float], ...]
) -> Tuple[float, float, float, float]:
    """Exact 3-view Simultaneous Symmetric Yager fusion (mirrors src/models/deboil_edl.py)."""
    p_b0u = 1.0
    p_b1u = 1.0
    p_u = 1.0
    for b0, b1, u in opinions:
        p_b0u *= (b0 + u)
        p_b1u *= (b1 + u)
        p_u *= u
    b0_f = max(0.0, p_b0u - p_u)
    b1_f = max(0.0, p_b1u - p_u)
    k_tot = max(0.0, 1.0 - (p_b0u + p_b1u) + p_u)
    u_f = max(0.0, 1.0 - b0_f - b1_f)
    return b0_f, b1_f, u_f, k_tot


def _exact_dempster_3view(
    opinions: Tuple[Tuple[float, float, float], ...]
) -> Tuple[float, float, float, float]:
    """Exact sequential classical Dempster fusion (mirrors src/models/deboil_edl.py)."""
    b0_c, b1_c, u_c = opinions[0]
    k_acc = 0.0
    for b0_n, b1_n, u_n in opinions[1:]:
        k = b0_c * b1_n + b1_c * b0_n
        denom = max(1.0 - k, 1e-8)
        b0_c = (b0_c * b0_n + b0_c * u_n + u_c * b0_n) / denom
        b1_c = (b1_c * b1_n + b1_c * u_n + u_c * b1_n) / denom
        u_c = (u_c * u_n) / denom
        k_acc = min(1.0, k_acc + k)
    return b0_c, b1_c, u_c, k_acc


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    facecolor: str = "#FFFFFF",
    edgecolor: str = C_NAVY,
    lw: float = 1.15,
    title_color: str = "#1B2631",
    subtitle_color: str = "#424949",
    title_size: float = 8.0,
    subtitle_size: float = 6.8,
    title_frac: float = 0.70,
    sub_frac: float = 0.30,
    rounding: float = 0.012,
    linestyle: str = "-",
    zorder: int = 3,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.003,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2.0,
            y + h * title_frac,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.12,
            zorder=zorder + 1,
        )
        ax.text(
            x + w / 2.0,
            y + h * sub_frac,
            subtitle,
            ha="center",
            va="center",
            fontsize=subtitle_size,
            color=subtitle_color,
            linespacing=1.18,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.18,
            zorder=zorder + 1,
        )


def _draw_arrow(
    ax: plt.Axes,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: str = C_SLATE,
    lw: float = 1.35,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
    ms: float = 11.0,
) -> None:
    """Crisp vector arrow."""
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=0.52,head_width=0.26",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=ms,
        shrinkA=1.0,
        shrinkB=1.5,
        zorder=zorder,
    )
    ax.add_patch(arr)


def _draw_polyline_arrow(
    ax: plt.Axes,
    pts: Sequence[Tuple[float, float]],
    color: str = C_SLATE,
    lw: float = 1.35,
    ls: str = "-",
    zorder: int = 4,
    ms: float = 11.0,
) -> None:
    """Orthogonal routed connector with a clean terminal arrowhead."""
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=zorder)
    _draw_arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, rad=0.0, zorder=zorder, ms=ms)


def draw_panel_a(ax: plt.Axes) -> None:
    """Left panel: Point-in-Time Firewall & DeBoil-EDL Three-View Evidential Architecture."""
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    ax.text(
        0.50,
        0.992,
        "(a) May 1 Point-in-Time Firewall & DeBoil-EDL Three-View Evidential Architecture",
        ha="center",
        va="top",
        fontsize=10.8,
        fontweight="bold",
        color="#1B2631",
    )

    # 4 vertical stage containers with dedicated routing gutters between columns
    stages = [
        (0.008, 0.025, 0.214, 0.892, "1. Point-in-Time Inputs\n" + r"(Filed $\leq$ $t{+}1$ Apr 30)", C_NAVY_BG, C_NAVY),
        (0.268, 0.428, 0.194, 0.489, "2. Offline Decoupling\n(Frozen BGE-M3)", C_TEAL_BG, C_TEAL),
        (0.502, 0.025, 0.246, 0.892, "3. Trainable DeBoil-EDL\n(1.59M Train / 1.56M Infer)", C_LIGHT_GRAY, C_SLATE),
        (0.794, 0.025, 0.198, 0.892, "4. Evidential Fusion &\nCPA Decision Output", C_CRIMSON_BG, C_CRIMSON),
    ]
    for sx, sy, sw, sh, stitle, sbg, sedge in stages:
        bg = FancyBboxPatch(
            (sx, sy),
            sw,
            sh,
            boxstyle="round,pad=0.004,rounding_size=0.014",
            facecolor=sbg,
            edgecolor=sedge,
            linewidth=0.95,
            alpha=0.58,
            zorder=1,
        )
        ax.add_patch(bg)
        ax.text(
            sx + sw / 2.0,
            sy + sh - 0.032,
            stitle,
            ha="center",
            va="center",
            fontsize=7.7,
            fontweight="bold",
            color=sedge,
            linespacing=1.16,
            zorder=2,
        )

    # Vertical May 1 Zero-Leakage Firewall line at x = 0.245
    ax.plot(
        [0.245, 0.245],
        [0.028, 0.930],
        color=C_FIREWALL,
        linestyle="--",
        linewidth=1.65,
        zorder=5,
    )
    ax.text(
        0.245,
        0.947,
        "May 1 Cutoff Firewall",
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color="#FFFFFF",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=C_FIREWALL, edgecolor=C_FIREWALL, lw=0.6),
        zorder=7,
    )
    ax.text(
        0.245,
        0.395,
        "Zero Look-Ahead",
        ha="center",
        va="center",
        rotation=90,
        fontsize=6.4,
        fontweight="bold",
        color=C_FIREWALL,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor=C_FIREWALL, lw=0.7),
        zorder=7,
    )

    # --- Column 1: Point-in-Time Inputs ---
    _draw_box(
        ax, 0.018, 0.722, 0.194, 0.124,
        "View 1a: MD&A Narratives",
        r"Risk & Ops Segments ($L_m \leq 32$)" + "\nCNRDS CMDA (1,093,778 segs)",
        facecolor="#FFFFFF", edgecolor=C_NAVY, title_size=7.7, subtitle_size=6.5,
    )
    _draw_box(
        ax, 0.018, 0.562, 0.194, 0.124,
        "View 1b: KAM Disclosures",
        r"Item-Level KAMs ($0 \leq L_k \leq 6$)" + "\n12 Topics (67,869; $L_k{=}0$ native)",
        facecolor="#FFFFFF", edgecolor=C_NAVY, title_size=7.7, subtitle_size=6.5,
    )
    _draw_box(
        ax, 0.018, 0.438, 0.194, 0.092,
        r"Prior-Year ($t{-}1$) Corpus",
        "Complete prior-year KAMs\n(2017 base; no intra-year leak)",
        facecolor="#FDFEFE", edgecolor=C_TEAL, linestyle="--", title_size=7.4, subtitle_size=6.3,
        title_frac=0.72, sub_frac=0.28,
    )
    _draw_box(
        ax, 0.018, 0.264, 0.194, 0.124,
        "View 2: Original Financials",
        r"28-d Ratios ($\mathbf{x}^{\mathrm{fin}}$)" + "\nAs-First-Reported (no backfill)",
        facecolor="#FFFFFF", edgecolor=C_NAVY, title_size=7.7, subtitle_size=6.5,
    )
    _draw_box(
        ax, 0.018, 0.104, 0.194, 0.124,
        "View 3: Governance & Hist.",
        r"10-d Controls ($\mathbf{x}^{\mathrm{gov}}$)" + "\nOpinion, Fee, CPA, $t{-}1/t{-}2$ Inq.",
        facecolor="#FFFFFF", edgecolor=C_NAVY, title_size=7.7, subtitle_size=6.5,
    )
    ax.text(
        0.115, 0.058,
        r"Labels: Point-in-Time Masked ($T_{\mathrm{mask}}$)",
        ha="center", va="center", fontsize=6.5, style="italic", color=C_FIREWALL, fontweight="bold",
    )

    # --- Column 2: Offline Decoupling & Train-Fitted Scaling ---
    _draw_box(
        ax, 0.278, 0.722, 0.174, 0.124,
        "BGE-M3 + Centering",
        r"Frozen FP16 (1024-d) for MD&A+KAM" + "\n" + r"Train-only $\boldsymbol{\mu}_{\mathrm{train}}$ norm",
        facecolor="#FFFFFF", edgecolor=C_TEAL, title_size=7.7, subtitle_size=6.3,
    )
    _draw_box(
        ax, 0.278, 0.562, 0.174, 0.124,
        "2-Stage EB Shrinkage",
        r"$t{-}1$ Firm$\times$Ind.$\times$Topic" + "\n" + r"Prior anchor $\bar{\mathbf{e}}^{\mathrm{peer}}$",
        facecolor="#FFFFFF", edgecolor=C_TEAL, title_size=7.7, subtitle_size=6.5,
    )
    _draw_box(
        ax, 0.278, 0.442, 0.174, 0.088,
        "Cone Gram-Schmidt",
        r"$\mathbf{e}^{\mathrm{spec}},\,\bar{\rho}^{\mathrm{self}},\,\bar{\rho}^{\mathrm{peer}}$ (Energy = 1)",
        facecolor="#FFFFFF", edgecolor=C_TEAL, title_size=7.6, subtitle_size=6.4,
        title_frac=0.69, sub_frac=0.29,
    )
    _draw_box(
        ax, 0.278, 0.140, 0.174, 0.208,
        "Train-Fitted Tabular\nPreprocessing",
        "1% / 99% Winsorize\n& StandardScaler\nfitted strictly on\n2018-2021 Train",
        facecolor="#FFFFFF", edgecolor=C_BORDER_GRAY, linestyle=":", title_size=7.5, subtitle_size=6.6,
        title_frac=0.77, sub_frac=0.33,
    )

    # --- Column 3: Trainable DeBoil-EDL ---
    _draw_box(
        ax, 0.514, 0.742, 0.222, 0.104,
        "Shared Siamese Risk Adapter",
        r"$1024{\to}256$ + Modality LN" + "\n+ Parameter-Free Geom. Stats",
        facecolor="#FFFFFF", edgecolor=C_TEAL, title_size=7.7, subtitle_size=6.5,
        title_frac=0.72, sub_frac=0.29,
    )
    _draw_box(
        ax, 0.514, 0.596, 0.222, 0.114,
        "4-Head Null-Sink Cross-Attn",
        r"Learnable $\mathbf{k}_\emptyset,\,\mathbf{v}_\emptyset{=}\mathbf{0}\;\Rightarrow\;a_{m,\emptyset}$" + "\nGated Residual + Evidence " + r"$(\mathbf{b}^{\mathrm{mis}}, u^{\mathrm{mis}})$",
        facecolor="#FFFFFF", edgecolor=C_TEAL, title_size=7.6, subtitle_size=6.4,
        title_frac=0.72, sub_frac=0.30,
    )
    _draw_box(
        ax, 0.514, 0.460, 0.222, 0.098,
        "Train-Only CRID 6-Topic Aux Head",
        "2018-2021 inquiry supervision only\n[Physically Stripped at Val / Test]",
        facecolor=C_CRIMSON_BG, edgecolor=C_FIREWALL, linestyle="--", lw=1.25,
        title_color=C_FIREWALL, title_size=7.3, subtitle_size=6.3,
        title_frac=0.72, sub_frac=0.29,
    )
    _draw_box(
        ax, 0.514, 0.296, 0.222, 0.116,
        "Financial PLR-CrossNet (192-d)",
        r"Fourier PLR + $2\times$ DCN-v2 + SwiGLU" + "\n" + r"Evidence Head $\Rightarrow (\mathbf{b}^{\mathrm{fin}}, u^{\mathrm{fin}})$",
        facecolor="#FFFFFF", edgecolor=C_NAVY, title_size=7.6, subtitle_size=6.4,
        title_frac=0.71, sub_frac=0.30,
    )
    _draw_box(
        ax, 0.514, 0.150, 0.222, 0.116,
        "Governance PLR-CrossNet (96-d)",
        r"Fourier PLR + $2\times$ DCN-v2 + SwiGLU" + "\n" + r"Evidence Head $\Rightarrow (\mathbf{b}^{\mathrm{gov}}, u^{\mathrm{gov}})$",
        facecolor="#FFFFFF", edgecolor=C_AMBER, title_size=7.6, subtitle_size=6.4,
        title_frac=0.71, sub_frac=0.30,
    )
    _draw_box(
        ax, 0.514, 0.044, 0.222, 0.072,
        r"Cross-Tabular Joint Residual ($0.35\,g_{\mathrm{tab}}$)",
        r"Concat($\mathbf{z}^{\mathrm{fin}},\mathbf{z}^{\mathrm{gov}}$) $\to$ log-odds; reliability $\tau_v$",
        facecolor="#FFFFFF", edgecolor=C_SLATE, linestyle=":", lw=0.95,
        title_size=6.4, subtitle_size=5.9, title_frac=0.68, sub_frac=0.27,
    )

    # --- Column 4: Evidential Fusion & CPA Output ---
    _draw_box(
        ax, 0.804, 0.642, 0.178, 0.204,
        "Simultaneous\nSymmetric Yager",
        "Permutation-invariant\nDenominator-free\n" + r"$K_{\mathrm{total}}\!\to\!u^{\mathrm{fused}}$" + "\n" + r"Base-rate $b_1^{\mathrm{fused}}{+}a\,u^{\mathrm{fused}}$",
        facecolor="#FFFFFF", edgecolor=C_CRIMSON, lw=1.35, title_size=7.8, subtitle_size=6.5,
        title_frac=0.80, sub_frac=0.33,
    )
    _draw_box(
        ax, 0.804, 0.440, 0.178, 0.160,
        "Directed Audit\nConflict Gate",
        r"$\mathbf{c}=[b_1^m b_0^g,\,b_1^m b_0^f,\,b_1^f b_0^g]$" + "\n" + r"Monotonic $\mathbf{w}_c \geq \mathbf{0}$" + "\n+ Val-Only Platt Calib.",
        facecolor="#FFFFFF", edgecolor=C_CRIMSON, lw=1.25, title_size=7.7, subtitle_size=6.4,
        title_frac=0.78, sub_frac=0.31,
    )
    _draw_box(
        ax, 0.804, 0.248, 0.178, 0.148,
        "Calibrated Risk &\nEpistemic Triage",
        r"$\hat{p}_{i,t}$ (Test ECE = 0.0092)" + "\nQ1-Q4 Triage by\n" + r"$(u^{\mathrm{fused}}, \|\mathbf{c}\|_1)$",
        facecolor="#FEF9E7", edgecolor=C_AMBER, lw=1.15, title_size=7.6, subtitle_size=6.5,
        title_frac=0.77, sub_frac=0.30,
    )
    _draw_box(
        ax, 0.804, 0.060, 0.178, 0.145,
        "CPA Workpaper\nAudit Evidence",
        "4-Cluster Group SHAP\n" + r"Top $a_{m,\emptyset}$ MD&A Segs" + "\nCSA 1504 / 1521 Cards",
        facecolor=C_PURPLE_BG, edgecolor=C_PURPLE, lw=1.15, title_size=7.6, subtitle_size=6.5,
        title_frac=0.77, sub_frac=0.30,
    )

    # --- Arrows (logically faithful & cleanly routed in open gutters) ---
    # Col 1 Narratives -> BOTH MD&A and KAM feed BGE-M3 + Centering first!
    _draw_arrow(ax, (0.212, 0.796), (0.278, 0.796), C_TEAL)
    _draw_polyline_arrow(ax, [(0.212, 0.624), (0.256, 0.624), (0.256, 0.758), (0.278, 0.758)], C_TEAL)
    # Prior-year (t-1) centered KAM corpus feeds 2-Stage EB Shrinkage (distinct track)
    _draw_polyline_arrow(ax, [(0.212, 0.484), (0.263, 0.484), (0.263, 0.606), (0.278, 0.606)], C_TEAL, ls="--")

    # Internal Col 2: centered KAM -> 2-Stage EB -> Cone Gram-Schmidt
    _draw_arrow(ax, (0.365, 0.722), (0.365, 0.686), C_TEAL)
    _draw_arrow(ax, (0.365, 0.562), (0.365, 0.530), C_TEAL)

    # Col 2 Text -> Col 3 Siamese Adapter (routed cleanly in open gutter x = 0.484)
    _draw_arrow(ax, (0.452, 0.802), (0.514, 0.802), C_TEAL)
    ax.text(0.484, 0.816, r"$\tilde{\mathbf{E}}^M$", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=C_TEAL)
    _draw_polyline_arrow(ax, [(0.452, 0.486), (0.484, 0.486), (0.484, 0.768), (0.514, 0.768)], C_TEAL)
    ax.text(0.484, 0.622, r"$\mathbf{E}^{\mathrm{spec}}$", ha="center", va="center", fontsize=6.1, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none"), zorder=6)

    # Col 1 Tabular -> Col 2 Preproc -> Col 3 Fin/Gov
    _draw_arrow(ax, (0.212, 0.326), (0.278, 0.286), C_NAVY)
    _draw_arrow(ax, (0.212, 0.166), (0.278, 0.200), C_NAVY)
    _draw_arrow(ax, (0.452, 0.286), (0.514, 0.354), C_NAVY)
    _draw_arrow(ax, (0.452, 0.200), (0.514, 0.208), C_AMBER)

    # Internal Col 3 Text & Aux
    _draw_arrow(ax, (0.625, 0.742), (0.625, 0.710), C_TEAL)
    _draw_arrow(ax, (0.625, 0.596), (0.625, 0.558), C_FIREWALL, ls="--")
    ax.text(0.668, 0.577, "Train only", ha="left", va="center", fontsize=5.9, style="italic", fontweight="bold", color=C_FIREWALL)

    # Internal Col 3: Fin & Gov feed Cross-Tabular Joint Residual on left gutter of Col 3
    _draw_polyline_arrow(ax, [(0.514, 0.322), (0.506, 0.322), (0.506, 0.088), (0.514, 0.088)], C_SLATE, lw=0.95, ls=":", ms=8.5)
    _draw_polyline_arrow(ax, [(0.514, 0.180), (0.506, 0.180), (0.506, 0.072), (0.514, 0.072)], C_SLATE, lw=0.95, ls=":", ms=8.5)

    # Col 3 Three Views -> Col 4 Yager Fusion (routed in open gutter x in [0.752, 0.790])
    _draw_polyline_arrow(ax, [(0.736, 0.654), (0.760, 0.654), (0.760, 0.780), (0.804, 0.780)], C_TEAL, lw=1.40)
    _draw_polyline_arrow(ax, [(0.736, 0.354), (0.770, 0.354), (0.770, 0.742), (0.804, 0.742)], C_NAVY, lw=1.40)
    _draw_polyline_arrow(ax, [(0.736, 0.208), (0.780, 0.208), (0.780, 0.704), (0.804, 0.704)], C_AMBER, lw=1.40)
    # Cross-tabular joint residual feeds Directed Conflict / Logit Gate
    _draw_polyline_arrow(ax, [(0.736, 0.080), (0.788, 0.080), (0.788, 0.520), (0.804, 0.520)], C_SLATE, lw=1.05, ls=":", ms=9.5)

    # Internal Col 4 chain
    _draw_arrow(ax, (0.893, 0.642), (0.893, 0.600), C_CRIMSON, lw=1.45)
    _draw_arrow(ax, (0.893, 0.440), (0.893, 0.396), C_CRIMSON, lw=1.45)
    _draw_arrow(ax, (0.893, 0.248), (0.893, 0.205), C_PURPLE, lw=1.45)


def draw_panel_b1_cone(ax: plt.Axes) -> None:
    """Top-right panel (b): Non-Negative Cone Second-Order Gram-Schmidt Geometry."""
    ax.set_xlim(-0.18, 1.66)
    ax.set_ylim(-0.42, 1.06)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    ax.text(
        0.69,
        1.04,
        "(b) Non-Negative Cone Orthogonal Decoupling",
        ha="center",
        va="top",
        fontsize=10.3,
        fontweight="bold",
        color="#1B2631",
    )

    # Well-separated 3D perspective basis (u1 at -20 deg, u2 at +13 deg, spec at +90 deg)
    # Ensures >= 32 deg visual separation between u2 (Peer EB) and e_tilde^KAM!
    O = np.array([0.14, 0.14])
    u1_dir = np.array([0.76, -0.28])   # forward-right (-20.2 deg)
    u2_dir = np.array([0.70, 0.16])    # back-right (+12.9 deg)
    spec_dir = np.array([0.0, 0.92])   # vertical (+90 deg)

    # Shaded non-negative boilerplate cone quadrant on the floor plane
    cone_pts = np.array([
        O,
        O + 0.98 * u1_dir,
        O + 0.98 * u1_dir + 1.00 * u2_dir,
        O + 1.00 * u2_dir,
    ])
    cone_poly = Polygon(
        cone_pts,
        closed=True,
        facecolor=C_AMBER_BG,
        edgecolor=C_AMBER,
        linewidth=0.95,
        linestyle="--",
        alpha=0.62,
        zorder=1,
    )
    ax.add_patch(cone_poly)

    # Basis axes
    _draw_arrow(ax, tuple(O), tuple(O + 1.04 * u1_dir), C_SLATE, lw=1.15, ms=10.5, zorder=2)
    _draw_arrow(ax, tuple(O), tuple(O + 0.86 * u2_dir), C_SLATE, lw=1.15, ms=10.5, zorder=2)
    _draw_arrow(ax, tuple(O), tuple(O + 0.84 * spec_dir), C_SLATE, lw=1.0, ls=":", ms=9.5, zorder=2)

    ax.text(
        O[0] + 1.04 * u1_dir[0], O[1] + 1.04 * u1_dir[1] - 0.035,
        r"$\hat{\mathbf{u}}_1$ (Self)",
        fontsize=7.8, fontweight="bold", color=C_SLATE, va="top", ha="center",
    )
    ax.text(
        0.54, 0.268,
        r"$\hat{\mathbf{u}}_2$ (Peer EB)",
        fontsize=7.2, fontweight="bold", color=C_SLATE, va="bottom", ha="center",
    )

    # Vector decomposition geometry: c1=0.56, c2=0.46, ||e_spec||=sqrt(1 - 0.3136 - 0.2116)=0.689
    c1 = 0.56
    c2 = 0.46
    c_spec = np.sqrt(max(0.0, 1.0 - c1**2 - c2**2))

    P_self = O + c1 * u1_dir
    P_boil = P_self + c2 * u2_dir
    P_kam = P_boil + c_spec * spec_dir

    # True 3D perspective right-angle marker 1: between -u1_dir and +u2_dir at P_self
    ra1 = np.array([
        P_self - 0.09 * u1_dir,
        P_self - 0.09 * u1_dir + 0.09 * u2_dir,
        P_self + 0.09 * u2_dir,
    ])
    ax.plot(ra1[:, 0], ra1[:, 1], color=C_SLATE, lw=0.95, zorder=3)

    # True 3D perspective right-angle marker 2: between -u2_dir and +spec_dir at P_boil
    ra2 = np.array([
        P_boil - 0.09 * u2_dir,
        P_boil - 0.09 * u2_dir + 0.08 * spec_dir,
        P_boil + 0.08 * spec_dir,
    ])
    ax.plot(ra2[:, 0], ra2[:, 1], color=C_TEAL, lw=1.05, zorder=4)

    # Dotted intermediate residual r = e_kam - e_self
    ax.plot([P_self[0], P_kam[0]], [P_self[1], P_kam[1]], color="#7F8C8D", linestyle=":", lw=1.15, zorder=3)
    ax.text(
        0.5 * (P_self[0] + P_kam[0]) + 0.04,
        0.5 * (P_self[1] + P_kam[1]) + 0.02,
        r"$\mathbf{r}_{i,t,l}$",
        fontsize=7.6, color="#566573", style="italic", ha="left", va="center",
    )

    # Colored vectors
    _draw_arrow(ax, tuple(O), tuple(P_self), C_AMBER, lw=2.3, ms=12.0, zorder=5)
    _draw_arrow(ax, tuple(P_self), tuple(P_boil), C_CRIMSON, lw=2.3, ms=12.0, zorder=5)
    _draw_arrow(ax, tuple(P_boil), tuple(P_kam), C_TEAL, lw=2.5, ms=12.5, zorder=6)
    _draw_arrow(ax, tuple(O), tuple(P_kam), C_NAVY, lw=2.5, ms=13.0, zorder=6)

    # Clean, non-overlapping annotations
    ax.text(
        0.5 * (O[0] + P_self[0]) - 0.06, 0.5 * (O[1] + P_self[1]) - 0.075,
        r"$\mathbf{e}^{\mathrm{self}} = c_1 \hat{\mathbf{u}}_1$",
        ha="center", va="top", fontsize=7.8, fontweight="bold", color=C_AMBER,
    )
    ax.annotate(
        r"$\mathbf{e}^{\mathrm{peer}} = c_2 \hat{\mathbf{u}}_2$",
        xy=(0.5 * (P_self[0] + P_boil[0]) + 0.02, 0.5 * (P_self[1] + P_boil[1]) + 0.01),
        xytext=(1.18, 0.22),
        ha="left",
        va="center",
        fontsize=7.7,
        fontweight="bold",
        color=C_CRIMSON,
        arrowprops=dict(arrowstyle="-|>,head_length=0.42,head_width=0.20", color=C_CRIMSON, lw=0.85, shrinkA=2, shrinkB=3),
        zorder=7,
    )
    ax.text(
        P_boil[0] + 0.055, 0.5 * (P_boil[1] + P_kam[1]) + 0.05,
        r"$\mathbf{e}^{\mathrm{spec}}$" + "\n(Idiosyncratic\nAudit Signal)",
        ha="left", va="center", fontsize=7.8, fontweight="bold", color=C_TEAL, linespacing=1.15,
    )
    ax.text(
        0.5 * (O[0] + P_kam[0]) - 0.08, 0.5 * (O[1] + P_kam[1]) + 0.14,
        r"$\tilde{\mathbf{e}}^{\mathrm{KAM}}$" + "\n" + r"($\|\tilde{\mathbf{e}}\|_2{=}1$)",
        ha="right", va="center", fontsize=8.1, fontweight="bold", color=C_NAVY,
    )

    # Cone label placed completely inside wide eastern region of cone floor (zero overlap)
    ax.text(
        1.24, 0.025,
        "Non-Negative\nBoilerplate Cone\n" + r"$\mathcal{C}_+=\mathrm{cone}\{\hat{\mathbf{u}}_1,\hat{\mathbf{u}}_2\}$",
        ha="center", va="center", fontsize=6.1, color=C_AMBER, fontweight="bold", linespacing=1.10, zorder=2,
    )

    # Exact Pythagorean Energy Conservation Box
    ax.text(
        0.69,
        -0.32,
        r"Exact Energy Conservation: $\rho^{\mathrm{self}} + \rho^{\mathrm{peer}} + \|\mathbf{e}^{\mathrm{spec}}\|_2^2 \equiv 1$   ($c_1, c_2 \geq 0$)",
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        color="#1B2631",
        bbox=dict(boxstyle="round,pad=0.30", facecolor=C_TEAL_BG, edgecolor=C_TEAL, lw=1.0),
    )


def _bary_to_xy(b0: float, b1: float, u: float) -> Tuple[float, float]:
    if min(b0, b1, u) < -1e-6:
        raise ValueError(f"Simplex coordinates must be non-negative, got ({b0}, {b1}, {u})")
    total = b0 + b1 + u
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Simplex coordinates must sum to 1, got {total:.6f}")
    h = np.sqrt(3.0) / 2.0
    return float(b1 + 0.5 * u), float(h * u)


def draw_panel_b2_simplex(ax: plt.Axes) -> None:
    """Bottom-right panel (c): Subjective Logic Simplex — Symmetric Yager vs. Dempster."""
    h = np.sqrt(3.0) / 2.0
    ax.set_xlim(-0.30, 1.44)
    ax.set_ylim(-0.39, h + 0.22)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    ax.text(
        0.57,
        h + 0.20,
        "(c) Subjective Logic Simplex: Conflict Preservation",
        ha="center",
        va="top",
        fontsize=10.3,
        fontweight="bold",
        color="#1B2631",
    )

    v_b0 = (0.0, 0.0)
    v_b1 = (1.0, 0.0)
    v_u = (0.5, h)
    tri = Polygon([v_b0, v_b1, v_u], closed=True, facecolor="#FBFCFC", edgecolor=C_SLATE, lw=1.4, zorder=1)
    ax.add_patch(tri)

    # Iso-uncertainty lines
    for u_lvl in (0.25, 0.50, 0.75):
        pL = _bary_to_xy(1.0 - u_lvl, 0.0, u_lvl)
        pR = _bary_to_xy(0.0, 1.0 - u_lvl, u_lvl)
        ax.plot([pL[0], pR[0]], [pL[1], pR[1]], color="#D5DBDB", linestyle=":", lw=0.85, zorder=1)
        ax.text(pL[0] - 0.025, pL[1], f"u={u_lvl:.2f}", ha="right", va="center", fontsize=6.5, color="#7F8C8D")

    # High-uncertainty CPA escalation zone (u >= 0.45)
    pL_esc = _bary_to_xy(0.55, 0.0, 0.45)
    pR_esc = _bary_to_xy(0.0, 0.55, 0.45)
    esc_zone = Polygon([pL_esc, pR_esc, v_u], closed=True, facecolor=C_CRIMSON_BG, edgecolor="none", alpha=0.52, zorder=1)
    ax.add_patch(esc_zone)
    ax.text(
        0.50, h * 0.865,
        "CPA\nEscalation",
        ha="center", va="center", fontsize=5.6, color=C_CRIMSON, fontweight="bold", linespacing=1.02, zorder=2,
    )

    # Vertex labels
    ax.text(0.50, h + 0.035, r"Epistemic Uncertainty ($u = 1$)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_SLATE)
    ax.text(-0.02, -0.035, r"$b_0 = 1$" + "\n(Benign / Clean)", ha="center", va="top", fontsize=7.5, fontweight="bold", color=C_NAVY)
    ax.text(1.02, -0.035, r"$b_1 = 1$" + "\n(Restatement Risk)", ha="center", va="top", fontsize=7.5, fontweight="bold", color=C_CRIMSON)

    # Exact 3-view conflicting audit scenario
    op_mis = (0.06, 0.78, 0.16)
    op_fin = (0.14, 0.58, 0.28)
    op_gov = (0.78, 0.06, 0.16)
    ops = (op_mis, op_fin, op_gov)

    yag_b0, yag_b1, yag_u, yag_k = _exact_yager_3view(ops)
    dmp_b0, dmp_b1, dmp_u, _ = _exact_dempster_3view(ops)

    view_specs = [
        (op_mis, "mis (Omission)", C_TEAL, (0.12, -0.005), "left"),
        (op_fin, "fin (Ratios)", C_NAVY, (0.18, 0.045), "left"),
        (op_gov, "gov (Clean)", C_AMBER, (-0.16, 0.00), "right"),
    ]
    pts_views = {}
    for op, lbl, col, (dx, dy), ha in view_specs:
        px, py = _bary_to_xy(*op)
        pts_views[lbl] = (px, py)
        ax.scatter([px], [py], s=48, color=col, edgecolor="#FFFFFF", linewidth=0.9, zorder=5)
        ax.annotate(
            lbl,
            xy=(px, py),
            xytext=(px + dx, py + dy),
            fontsize=7.2,
            fontweight="bold",
            color=col,
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, shrinkA=1, shrinkB=4),
            zorder=6,
        )

    cx = float(np.mean([p[0] for p in pts_views.values()]))
    cy = float(np.mean([p[1] for p in pts_views.values()]))

    v_coords = list(pts_views.values())
    ax.plot(
        [v_coords[0][0], v_coords[1][0], v_coords[2][0], v_coords[0][0]],
        [v_coords[0][1], v_coords[1][1], v_coords[2][1], v_coords[0][1]],
        color="#ABB2B9", linestyle=":", lw=0.9, zorder=2,
    )

    yx, yy = _bary_to_xy(yag_b0, yag_b1, yag_u)
    dx_pt, dy_pt = _bary_to_xy(dmp_b0, dmp_b1, dmp_u)

    _draw_arrow(ax, (cx, cy), (yx, yy), C_CRIMSON, lw=2.0, ms=12.0, zorder=5)
    _draw_arrow(ax, (cx, cy), (dx_pt, dy_pt), "#566573", lw=1.6, ls="--", ms=11.0, zorder=5)

    ax.scatter([yx], [yy], s=92, marker="*", color=C_CRIMSON, edgecolor="#1B2631", linewidth=0.6, zorder=7)
    ax.scatter([dx_pt], [dy_pt], s=58, marker="X", color="#566573", edgecolor="#FFFFFF", linewidth=0.6, zorder=7)

    # Clean non-overlapping callouts
    ax.annotate(
        f"Symmetric Yager\n($u^{{\\mathrm{{fused}}}}={yag_u:.2f},\\; K_{{\\mathrm{{tot}}}}={yag_k:.2f}$)",
        xy=(yx, yy),
        xytext=(0.79, h * 0.68),
        ha="left",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=C_CRIMSON,
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color=C_CRIMSON, lw=1.0, shrinkA=2, shrinkB=5),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFFFFF", edgecolor=C_CRIMSON, lw=0.9),
        zorder=8,
    )
    ax.annotate(
        f"Dempster Collapse\n($u^{{\\mathrm{{Demp}}}}={dmp_u:.2f} \\to 0$)",
        xy=(dx_pt, dy_pt),
        xytext=(0.50, -0.145),
        ha="center",
        va="top",
        fontsize=7.1,
        fontweight="bold",
        color="#424949",
        arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", color="#566573", lw=1.0, ls="--", shrinkA=2, shrinkB=4),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F6F7", edgecolor="#7F8C8D", lw=0.85),
        zorder=8,
    )

    # Formula matching Eq. (20) in 03_methodology.tex (raw logit -> Val-Platt calibrated p_hat)
    ax.text(
        0.55,
        -0.375,
        r"$\hat{p}_{i,t}^{\mathrm{raw}} = \sigma\!\left(\mathrm{logit}(b_1^{\mathrm{fused}} + a\,u^{\mathrm{fused}}) + 0.35\,g_{\mathrm{tab}} + \mathbf{w}_c^\top \mathbf{c}_{i,t}\right)\;\rightarrow\;\hat{p}_{i,t}$ (Val Platt)",
        ha="center",
        va="bottom",
        fontsize=6.7,
        color=C_SLATE,
        fontweight="bold",
    )


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(16.4, 7.9), dpi=300)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[1.62, 1.0],
        height_ratios=[1.0, 1.04],
        wspace=0.05,
        hspace=0.14,
        left=0.012,
        right=0.988,
        top=0.975,
        bottom=0.03,
    )

    ax_left = fig.add_subplot(gs[:, 0])
    ax_b1 = fig.add_subplot(gs[0, 1])
    ax_b2 = fig.add_subplot(gs[1, 1])

    draw_panel_a(ax_left)
    draw_panel_b1_cone(ax_b1)
    draw_panel_b2_simplex(ax_b2)

    repo_root = Path(__file__).resolve().parents[2]
    out_base = repo_root / "results" / "figures" / "fig1_architecture_geometry"
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved Figure 1 -> {out_base.with_suffix('.pdf')} & .png")


if __name__ == "__main__":
    main()
