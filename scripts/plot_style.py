"""Publication-grade figure styling and builders for JAMIA and PLOS Digital Health.

Enforces 300 DPI PNG/TIFF + vector PDF export, colorblind-safe Okabe-Ito / Tol
palettes, readable >=10 pt typography, clean panel labels, and zero box clipping.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np
import pandas as pd

# Colorblind-safe Okabe-Ito / Tol palette (no red-green conflict)
Q_COLOURS: Dict[str, str] = {
    "Q1": "#0072B2",  # strong blue
    "Q2": "#56B4E9",  # sky blue
    "Q3": "#E69F00",  # amber
    "Q4": "#D55E00",  # vermilion
}

RACE_COLOURS: Dict[str, str] = {
    "White": "#0072B2",
    "Black": "#D55E00",
    "Hispanic/Latino": "#E69F00",
    "Asian": "#CC79A7",  # reddish-purple (colorblind-safe vs blue/orange)
}

MODEL_COLOURS: Dict[str, str] = {
    "Reference": "#0072B2",
    "Conventional": "#555555",
}


def apply_publication_style() -> None:
    """Apply unified JAMIA / PLOS Digital Health Matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_pub_figure(
    fig: plt.Figure,
    out_dir: str,
    stem: str,
    dpi: int = 300,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """Save figure in publication formats (default: 300 DPI PNG + vector PDF)."""
    os.makedirs(out_dir, exist_ok=True)
    saved: List[str] = []
    for ext in formats:
        path = os.path.join(out_dir, f"{stem}.{ext}")
        save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.08}
        if ext.lower() in {"png", "tif", "tiff"}:
            save_kwargs["dpi"] = dpi
        if ext.lower() in {"tif", "tiff"}:
            save_kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(path, **save_kwargs)
        saved.append(path)
    return saved


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body_lines: Sequence[str],
    facecolor: str,
    edgecolor: str,
    title_size: float = 10.5,
    body_size: float = 9.2,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.010,rounding_size=0.016",
        linewidth=1.35,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if title and body_lines:
        # Position title cleanly near top of box, body centered in remaining space
        top_offset = min(0.022, h * 0.16)
        top_y = y + h - top_offset
        ax.text(
            cx,
            top_y,
            title,
            ha="center",
            va="top",
            fontsize=title_size,
            fontweight="bold",
            color="#1A252F",
            zorder=3,
        )
        title_band = max(0.036, min(0.046, h * 0.30))
        body_center_y = y + (h - title_band) / 2.0
        ax.text(
            cx,
            body_center_y,
            "\n".join(body_lines),
            ha="center",
            va="center",
            fontsize=body_size,
            color="#222222",
            linespacing=1.38,
            zorder=3,
        )
    else:
        ax.text(
            cx,
            y + h / 2.0,
            title or "\n".join(body_lines),
            ha="center",
            va="center",
            fontsize=title_size if title else body_size,
            fontweight="bold" if title else "normal",
            color="#1A252F",
            linespacing=1.38,
            zorder=3,
        )


def _arrow(ax: plt.Axes, xy0: Tuple[float, float], xy1: Tuple[float, float]) -> None:
    arr = FancyArrowPatch(
        xy0,
        xy1,
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        color="#3D4F61",
        linewidth=1.35,
        mutation_scale=1.0,
        zorder=4,
    )
    ax.add_patch(arr)


def plot_study_design_fig1(
    out_dir: str,
    stem: str = "fig1_study_design",
    formats: Sequence[str] = ("png", "pdf", "tiff"),
) -> List[str]:
    """Rebuild Figure 1 (Study Design) cleanly with zero text overflow and connected arrows."""
    apply_publication_style()
    fig, ax = plt.subplots(figsize=(11.8, 7.5))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    blue_bg, blue_ed = "#EAF1F8", "#3B5B78"
    sand_bg, sand_ed = "#F7F2E3", "#8A7340"
    slate_bg, slate_ed = "#F1F4F8", "#4A5A6A"
    green_bg, green_ed = "#E9F4EC", "#2E6B3E"

    # Row 1: Cohorts (outer y: 0.78..0.97)
    _draw_box(
        ax,
        0.03,
        0.79,
        0.44,
        0.17,
        "MIMIC-IV v3.1 (1 hospital, 2008-2019)",
        [
            "Adults, mechanically ventilated \u226524 h",
            "First eligible ICU stay per patient",
            "Mouthcare n = 7,771  |  Turning n = 7,943",
        ],
        blue_bg,
        blue_ed,
    )
    _draw_box(
        ax,
        0.53,
        0.79,
        0.44,
        0.17,
        "eICU-CRD v2.0 (2014-2015)",
        [
            "Adults, first eligible ICU stay, APACHE IVa window",
            "Glycemic monitoring: n = 49,893 (188 hospitals)",
            "Pain reassessment: n = 18,428 (94 hospitals)",
        ],
        blue_bg,
        blue_ed,
    )

    # Row 2: Quartiles (outer y: 0.52..0.71)
    _draw_box(
        ax,
        0.03,
        0.53,
        0.44,
        0.17,
        "Care Process Quartiles (MIMIC-IV)",
        [
            "Q1 (most frequent) to Q4 by SOFA (0-6, 7-11, \u226512)",
            "Primary: formed within calendar era",
            "Sensitivity: within ICU unit and unit \u00d7 era",
        ],
        sand_bg,
        sand_ed,
    )
    _draw_box(
        ax,
        0.53,
        0.53,
        0.44,
        0.17,
        "Care Process Quartiles (eICU-CRD)",
        [
            "Q1 (most frequent) to Q4 in 10-pt APACHE IVa bands",
            "Primary: formed within hospital",
            "Sensitivity: full APACHE IVa range tertiles",
        ],
        sand_bg,
        sand_ed,
    )

    # Row 3: Models, Evaluation, Checks (outer x gaps = 0.03, outer y: 0.22..0.43)
    _draw_box(
        ax,
        0.03,
        0.23,
        0.28,
        0.19,
        "Models",
        [
            "XGBoost; held-out 15% Platt",
            "Conventional: all quartiles",
            "Reference: Q1 only",
            "Controls: Q4 only; random 25%",
        ],
        slate_bg,
        slate_ed,
    )
    _draw_box(
        ax,
        0.36,
        0.23,
        0.28,
        0.19,
        "Evaluation",
        [
            "5-fold CV \u00d7 20 seeds (OOF)",
            "AUROC per quartile & Q1-Q4 gap",
            "Reference vs conventional slope",
            "2,000 patient-level bootstraps",
        ],
        slate_bg,
        slate_ed,
    )
    _draw_box(
        ax,
        0.69,
        0.23,
        0.28,
        0.19,
        "Mechanism & Robustness",
        [
            "Model-based concordance",
            "Calibration intercept, slope, ECE",
            "Missingness & post-ICU deaths",
            "Top-20% alert; hospital split-half",
        ],
        slate_bg,
        slate_ed,
    )

    # Row 4: Audits compared (outer y: 0.02..0.14)
    _draw_box(
        ax,
        0.09,
        0.03,
        0.82,
        0.10,
        "Audits Compared: Care-Quartile Axis vs Demographic Axes (Race, Sex)",
        [
            "Subgroup AUROC differences with 95% bootstrap CI and TOST equivalence (\u00b10.05 AUROC margin)"
        ],
        green_bg,
        green_ed,
    )

    # Connectors: Row 1 -> Row 2
    _arrow(ax, (0.25, 0.779), (0.25, 0.712))
    _arrow(ax, (0.75, 0.779), (0.75, 0.712))

    # Connectors: Row 2 -> bus line -> Row 3 (all boxes connected cleanly)
    bus_top = 0.478
    ax.plot([0.25, 0.25], [0.519, bus_top], color="#3D4F61", lw=1.35, zorder=3)
    ax.plot([0.75, 0.75], [0.519, bus_top], color="#3D4F61", lw=1.35, zorder=3)
    ax.plot([0.17, 0.83], [bus_top, bus_top], color="#3D4F61", lw=1.35, zorder=3)
    _arrow(ax, (0.17, bus_top), (0.17, 0.432))
    _arrow(ax, (0.50, bus_top), (0.50, 0.432))
    _arrow(ax, (0.83, bus_top), (0.83, 0.432))

    # Connectors: Row 3 -> bus line -> Row 4
    bus_bot = 0.184
    for cx in (0.17, 0.50, 0.83):
        ax.plot([cx, cx], [0.219, bus_bot], color="#3D4F61", lw=1.35, zorder=3)
    ax.plot([0.17, 0.83], [bus_bot, bus_bot], color="#3D4F61", lw=1.35, zorder=3)
    _arrow(ax, (0.50, bus_bot), (0.50, 0.142))

    paths = save_pub_figure(fig, out_dir, stem, dpi=300, formats=formats)
    plt.close(fig)
    return paths


def plot_spec_forest(
    panels: Sequence[Tuple[str, str, pd.DataFrame]],
    out_dir: str,
    stem: str,
    primary_label: str,
    xlim: Optional[Tuple[float, float]] = None,
    suptitle: Optional[str] = None,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """Publication forest plot across analysis specifications with highlighted primary row.

    Each panel tuple is ``(panel_letter, panel_title, df)`` where ``df`` has
    columns: ``spec``, ``group``, ``ref_gap``, ``ref_lo``, ``ref_hi``,
    ``conv_gap``, ``conv_lo``, ``conv_hi``, and optional ``slope_p``.
    """
    apply_publication_style()
    n_panels = len(panels)
    n_rows = len(panels[0][2])
    fig_h = max(3.8, 0.56 * n_rows + 1.9)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.4 * n_panels + 2.8, fig_h), sharey=True)
    if n_panels == 1:
        axes = [axes]

    y_pos = np.arange(n_rows)[::-1]
    offset = 0.16
    added_ref = False
    added_conv = False

    for idx, (letter, title, df) in enumerate(panels):
        ax = axes[idx]
        groups = df["group"].tolist() if "group" in df.columns else [""] * n_rows
        seen_groups: List[str] = []
        for g in groups:
            if g not in seen_groups:
                seen_groups.append(g)
        group_parity = {g: (i % 2 == 1) for i, g in enumerate(seen_groups)}

        for r_i, row in enumerate(df.itertuples(index=False)):
            y = y_pos[r_i]
            if row.spec == primary_label:
                ax.axhspan(y - 0.45, y + 0.45, color="#E8F1FA", alpha=0.9, zorder=0)
            elif group_parity.get(groups[r_i], False):
                ax.axhspan(y - 0.45, y + 0.45, color="#F3F4F6", alpha=0.85, zorder=0)

        ax.axvline(0.0, color="#222222", lw=1.1, zorder=1)
        ax.xaxis.grid(True, linestyle=":", alpha=0.45, color="#999999", zorder=0)

        has_p = "slope_p" in df.columns
        for r_i, row in enumerate(df.itertuples(index=False)):
            y = y_pos[r_i]
            has_ref = pd.notna(row.ref_gap)
            has_conv = pd.notna(row.conv_gap)
            if has_ref:
                ax.errorbar(
                    row.ref_gap,
                    y + (offset if has_conv else 0.0),
                    xerr=[[row.ref_gap - row.ref_lo], [row.ref_hi - row.ref_gap]],
                    fmt="o",
                    color=MODEL_COLOURS["Reference"],
                    markersize=6.0,
                    lw=2.1,
                    capsize=0,
                    label="Reference model (Q1-trained, unless control)" if not added_ref else None,
                    zorder=3,
                )
                added_ref = True
            if has_conv:
                ax.errorbar(
                    row.conv_gap,
                    y - (offset if has_ref else 0.0),
                    xerr=[[row.conv_gap - row.conv_lo], [row.conv_hi - row.conv_gap]],
                    fmt="o",
                    color=MODEL_COLOURS["Conventional"],
                    markerfacecolor="white",
                    markeredgewidth=1.6,
                    markersize=5.8,
                    lw=1.8,
                    capsize=0,
                    label="Conventional model (all quartiles)" if not added_conv else None,
                    zorder=3,
                )
                added_conv = True
            if not has_ref and not has_conv:
                ax.text(0.05, y, "n.a.", ha="center", va="center", color="#777777", fontsize=9.5)

        if xlim is not None:
            ax.set_xlim(*xlim)

        if has_p:
            lo_x, hi_x = ax.get_xlim()
            span = hi_x - lo_x
            ax.set_xlim(lo_x, hi_x + 0.28 * span)
            text_x = hi_x + 0.25 * span
            for r_i, row in enumerate(df.itertuples(index=False)):
                p_val = getattr(row, "slope_p", None)
                if pd.notna(p_val) and str(p_val).strip():
                    ax.text(
                        text_x,
                        y_pos[r_i],
                        f"P {p_val}" if str(p_val).startswith("<") else f"P = {p_val}",
                        ha="right",
                        va="center",
                        fontsize=8.8,
                        color="#333333",
                    )

        ax.set_ylim(-0.60, n_rows - 0.40)
        ax.set_title(f"{letter}. {title}", loc="left", fontweight="bold", pad=8)
        ax.set_xlabel("AUROC gap, Q1 minus Q4\n(\u2190 Q4 higher  |  Q1 higher \u2192)")

    labels = panels[0][2]["spec"].tolist()
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels)
    for tick, lab in zip(axes[0].get_yticklabels(), labels):
        if lab == primary_label:
            tick.set_fontweight("bold")
            tick.set_color("#005282")

    handles, leg_labels = axes[0].get_legend_handles_labels()
    if suptitle:
        fig.suptitle(suptitle, fontweight="bold", fontsize=12.0, y=0.985)
        fig.legend(
            handles,
            leg_labels,
            loc="upper center",
            bbox_to_anchor=(0.55, 0.935),
            ncol=2,
            frameon=False,
        )
        top_rect = 0.875
    else:
        fig.legend(
            handles,
            leg_labels,
            loc="upper center",
            bbox_to_anchor=(0.55, 1.01),
            ncol=2,
            frameon=False,
        )
        top_rect = 0.92

    fig.tight_layout(rect=[0, 0, 1, top_rect])
    paths = save_pub_figure(fig, out_dir, stem, dpi=300, formats=formats)
    plt.close(fig)
    return paths


def plot_tost_comparison(
    rows: pd.DataFrame,
    out_dir: str,
    stem: str = "fig4_tost_comparison",
    margin: float = 0.05,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """Dot-and-whisker TOST equivalence plot comparing care-quartile and demographic contrasts.

    Expects columns: ``label``, ``axis`` ('Care' or 'Demographic'), ``diff``,
    ``ci95_lo``, ``ci95_hi``, ``ci90_lo``, ``ci90_hi``.
    """
    apply_publication_style()
    n = len(rows)
    fig, ax = plt.subplots(figsize=(8.2, max(4.2, 0.42 * n + 1.4)))
    y = np.arange(n)[::-1]

    ax.axvspan(-margin, margin, color="#E8F5E9", alpha=0.85, zorder=0, label=f"Equivalence margin (\u00b1{margin:.2f} AUROC)")
    ax.axvline(0.0, color="#333333", lw=1.0, ls="-", zorder=1)
    ax.axvline(-margin, color="#2E7D32", lw=0.9, ls="--", zorder=1)
    ax.axvline(margin, color="#2E7D32", lw=0.9, ls="--", zorder=1)
    ax.xaxis.grid(True, linestyle=":", alpha=0.4, color="#999999")

    palette = {"Care": "#D55E00", "Demographic": "#0072B2"}
    for i, row in enumerate(rows.itertuples(index=False)):
        col = palette.get(row.axis, "#555555")
        # 95% CI thin line, 90% CI thick line (TOST interval)
        ax.plot([row.ci95_lo, row.ci95_hi], [y[i], y[i]], color=col, lw=1.4, alpha=0.75, zorder=2)
        ax.plot([row.ci90_lo, row.ci90_hi], [y[i], y[i]], color=col, lw=3.6, alpha=0.95, zorder=3)
        ax.scatter([row.diff], [y[i]], color=col, s=36, zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels(rows["label"].tolist())
    ax.set_xlabel("Subgroup AUROC difference (thick bar = 90% TOST CI, thin bar = 95% CI)")
    ax.set_title(
        "Care-process vs demographic audits on a common \u00b10.05 equivalence margin",
        loc="left",
        fontweight="bold",
        pad=26,
    )
    legend_handles = [
        Line2D([0], [0], color=palette["Care"], marker="o", lw=3.0, ms=6, label="Care-quartile axis"),
        Line2D([0], [0], color=palette["Demographic"], marker="o", lw=3.0, ms=6, label="Demographic axis"),
        Patch(facecolor="#E8F5E9", edgecolor="#2E7D32", linestyle="--", label=f"Equivalence (\u00b1{margin:.2f})"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout()
    paths = save_pub_figure(fig, out_dir, stem, dpi=300, formats=formats)
    plt.close(fig)
    return paths
