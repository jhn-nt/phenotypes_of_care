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
    mimic_mouthcare_n: int = 7771,
    mimic_turning_n: int = 7943,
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
            f"Mouthcare n = {mimic_mouthcare_n:,}  |  Turning n = {mimic_turning_n:,}",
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
    has_controls = any(
        "control" in str(s).lower()
        for _, _, df in panels
        for s in df["spec"].tolist()
    )
    ref_label = "Reference model (Q1-trained, unless control)" if has_controls else "Reference model (Q1-trained)"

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
                    label=ref_label if not added_ref else None,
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
            ax.set_xlim(lo_x, hi_x + 0.30 * span)
            text_x = hi_x + 0.27 * span
            ax.text(
                text_x,
                n_rows - 0.50,
                "P (ref vs conv)",
                ha="right",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#444444",
            )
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

        ax.set_ylim(-0.60, n_rows - 0.25)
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
        leg_y = 0.955 if n_rows >= 8 else 0.935
        top_rect = 0.915 if n_rows >= 8 else 0.875
        fig.suptitle(suptitle, fontweight="bold", fontsize=12.0, y=0.985)
        fig.legend(
            handles,
            leg_labels,
            loc="upper center",
            bbox_to_anchor=(0.55, leg_y),
            ncol=2,
            frameon=False,
        )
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


DEFAULT_HEATMAP_FEATURES: Tuple[Tuple[str, str], ...] = (
    ("hospital_expire_flag", "Mortality %"),
    ("SOFA", "SOFA (mean)"),
    ("average_item_interval", "Interval (h)"),
    ("gcs_min", "GCS min"),
    ("mbp_mean", "MAP mean"),
    ("creatinine_max", "Creatinine max"),
    ("respiration", "SOFA resp."),
    ("heart_rate_mean", "Heart rate mean"),
    ("temperature_mean", "Temp. mean"),
)


def plot_cohort_feature_heatmaps(
    df: pd.DataFrame,
    care: str,
    out_dir: str,
    stem: str,
    severity_col: str = "severity",
    quartile_col: str = "quartile",
    features: Sequence[Tuple[str, str]] = DEFAULT_HEATMAP_FEATURES,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """3-panel Low/Medium/High SOFA x Q1-Q4 feature & mortality heatmap (Extended Data Fig 1A)."""
    apply_publication_style()
    quartiles = ["Q1", "Q2", "Q3", "Q4"]
    sev_specs = [
        ("Low", "Low Severity (SOFA 0-6)", "Greens", "#1E7D4B"),
        ("Medium", "Medium Severity (SOFA 7-11)", "Oranges", "#B96B00"),
        ("High", "High Severity (SOFA \u226512)", "Reds", "#9E2A2B"),
    ]
    avail = [(col, lab) for col, lab in features if col in df.columns]
    if not avail:
        return []

    # Compute raw matrices across all three strata first so row normalization is
    # faithful across severity regimes (no artificial stretching of flat features)
    raw_by_sev: Dict[str, np.ndarray] = {}
    for sev, _, _, _ in sev_specs:
        sub = df[df[severity_col] == sev]
        mat = np.full((len(avail), 4), np.nan, dtype=float)
        for r_i, (col, _) in enumerate(avail):
            for c_i, q in enumerate(quartiles):
                qs = pd.to_numeric(sub[sub[quartile_col] == q][col], errors="coerce").dropna()
                if len(qs):
                    mat[r_i, c_i] = float(qs.mean()) * (100.0 if col == "hospital_expire_flag" else 1.0)
        raw_by_sev[sev] = mat

    row_bounds: List[Tuple[float, float]] = []
    for r_i in range(len(avail)):
        all_vals = np.concatenate([raw_by_sev[sev][r_i] for sev, _, _, _ in sev_specs])
        finite = all_vals[np.isfinite(all_vals)]
        if len(finite) and (float(finite.max()) - float(finite.min())) > 1e-9:
            row_bounds.append((float(finite.min()), float(finite.max())))
        else:
            row_bounds.append((0.0, 1.0))

    fig, axes = plt.subplots(1, 3, figsize=(14.8, max(5.0, 0.56 * len(avail) + 1.5)))
    for ax, (sev, title, cmap, badge_col) in zip(axes, sev_specs):
        raw_mat = raw_by_sev[sev]
        norm_mat = np.full((len(avail), 4), 0.12, dtype=float)
        for r_i, (lo_v, hi_v) in enumerate(row_bounds):
            span = max(hi_v - lo_v, 1e-9)
            for c_i in range(4):
                v = raw_mat[r_i, c_i]
                if np.isfinite(v):
                    norm_mat[r_i, c_i] = 0.08 + 0.84 * (v - lo_v) / span

        ax.imshow(norm_mat, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(avail), 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for r_i in range(len(avail)):
            for c_i in range(4):
                v = raw_mat[r_i, c_i]
                if not np.isfinite(v):
                    txt = "-"
                elif avail[r_i][0] == "hospital_expire_flag":
                    txt = f"{v:.1f}"
                else:
                    txt = f"{v:.2f}"
                txt_col = "white" if norm_mat[r_i, c_i] > 0.65 else "#111111"
                ax.text(c_i, r_i, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_col)

        ax.set_xticks(range(4))
        ax.set_xticklabels(quartiles)
        ax.set_xlabel("Quartile (Q1 = most frequent care)")
        ax.set_yticks(range(len(avail)))
        ax.set_yticklabels([lab for _, lab in avail], fontsize=9.0)
        ax.set_title(
            title,
            fontsize=10.0,
            fontweight="bold",
            color="white",
            pad=10,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_col, edgecolor="#222222", lw=0.8),
        )
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    fig.suptitle(f"{care}: cohort clinical characteristics across SOFA strata and care quartiles", fontweight="bold", y=1.02)
    fig.tight_layout()
    paths = save_pub_figure(fig, out_dir, stem, dpi=300, formats=formats)
    plt.close(fig)
    return paths


def plot_care_interval_distributions(
    df: pd.DataFrame,
    care: str,
    out_dir: str,
    stem: str,
    severity_col: str = "severity",
    freq_col: str = "average_item_interval",
    log_x: bool = False,
    formats: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """3-panel Low/Medium/High care-interval histograms with quartile cutoffs (Extended Data Fig 1B)."""
    apply_publication_style()
    sev_specs = [
        ("Low", "Low Severity", "#2A9D8F", "#1E7D4B"),
        ("Medium", "Medium Severity", "#E69F00", "#B96B00"),
        ("High", "High Severity", "#D55E00", "#9E2A2B"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.5))
    cut_cols = ("#0072B2", "#7B2CBF", "#D55E00")
    cut_names = ("Q1|Q2", "Q2|Q3", "Q3|Q4")

    for ax, (sev, label, bar_col, badge_col) in zip(axes, sev_specs):
        ax.set_facecolor("#FAFAFA")
        vals = pd.to_numeric(df[df[severity_col] == sev][freq_col], errors="coerce").dropna().values
        if len(vals) == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue
        if log_x:
            pos = vals[vals > 0]
            bins = np.geomspace(max(pos.min(), 0.2), max(pos.max(), 1.0), 30)
            ax.hist(pos, bins=bins, color=bar_col, alpha=0.72, edgecolor="white", lw=0.45)
            ax.set_xscale("log")
        else:
            ax.hist(vals, bins=36, color=bar_col, alpha=0.72, edgecolor="white", lw=0.45)

        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ymax = ax.get_ylim()[1]
        ax.set_ylim(0, ymax * 1.22)
        ymax_adj = ax.get_ylim()[1]
        narrow_log = bool(log_x and q25 > 0 and (q75 / q25) < 1.6)
        for idx_q, (qv, cname, ccol) in enumerate(zip((q25, q50, q75), cut_names, cut_cols)):
            ax.axvline(qv, color=ccol, ls="--", lw=1.45, zorder=3)
            y_lab = ymax_adj * (0.91 - 0.14 * idx_q)
            if narrow_log:
                x_pos = q75 * 1.22
                ha_mode = "left"
                badge_txt = f"{cname} {qv:.2f}h"
            else:
                x_pos = qv
                ha_mode = "center"
                badge_txt = f"{cname}\n{qv:.2f}h"
            ax.text(
                x_pos,
                y_lab,
                badge_txt,
                ha=ha_mode,
                va="center",
                fontsize=7.6,
                fontweight="bold",
                color=ccol,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=ccol, alpha=0.95, lw=0.85),
                zorder=4,
            )

        stats_lines = [
            f"Mean = {vals.mean():.2f}h",
            f"Median = {q50:.2f}h",
            f"IQR = {q25:.2f}-{q75:.2f}h",
        ]
        if narrow_log:
            stats_lines.append("Log x-axis (narrow IQR)")
        stats_txt = "\n".join(stats_lines)
        ax.text(
            0.98,
            0.97,
            stats_txt,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#BBBBBB", alpha=0.95),
            zorder=5,
        )
        ax.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
        ax.set_xlabel("Mean inter-event interval (hours)")
        ax.set_ylabel("Patient count")
        ax.set_title(
            f"{label} (n={len(vals):,})",
            fontsize=10.0,
            fontweight="bold",
            color="white",
            pad=10,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_col, edgecolor="#222222", lw=0.8),
        )

    fig.suptitle(f"{care}: care-interval distributions and quartile cutoffs by SOFA stratum", fontweight="bold", y=1.03)
    fig.tight_layout()
    paths = save_pub_figure(fig, out_dir, stem, dpi=300, formats=formats)
    plt.close(fig)
    return paths


def plot_cohort_counts_mortality_heatmaps(
    df: pd.DataFrame,
    care: str,
    out_dir: str,
    stem: str,
    severity_col: str = "severity",
    quartile_col: str = "quartile",
    mortality_col: str = "hospital_expire_flag",
    formats: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """2-panel Patient Count (N) and In-Hospital Mortality Rate heatmaps (Extended Data Fig 1C)."""
    apply_publication_style()
    sevs = ["Low", "Medium", "High"]
    quartiles = ["Q1", "Q2", "Q3", "Q4"]
    counts = np.zeros((3, 4), dtype=int)
    morts = np.full((3, 4), np.nan, dtype=float)

    for r_i, sev in enumerate(sevs):
        for c_i, q in enumerate(quartiles):
            sub = df[(df[severity_col] == sev) & (df[quartile_col] == q)]
            counts[r_i, c_i] = len(sub)
            if len(sub):
                morts[r_i, c_i] = float(sub[mortality_col].mean())

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.2, 4.3))
    imL = axL.imshow(counts, cmap="Blues", aspect="auto", vmin=0, vmax=max(int(counts.max()), 1))
    axL.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    axL.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    axL.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    axL.tick_params(which="minor", bottom=False, left=False)
    cbL = fig.colorbar(imL, ax=axL, fraction=0.046, pad=0.04)
    cbL.set_label("Patients (N)")
    for r_i in range(3):
        for c_i in range(4):
            v = counts[r_i, c_i]
            txt_col = "white" if v > 0.55 * max(int(counts.max()), 1) else "#111111"
            axL.text(c_i, r_i, f"{v:,}", ha="center", va="center", fontsize=10.0, fontweight="bold", color=txt_col)
    axL.set_xticks(range(4))
    axL.set_xticklabels(["Q1\n(most freq)", "Q2", "Q3", "Q4\n(least freq)"])
    axL.set_yticks(range(3))
    axL.set_yticklabels(sevs)
    axL.set_xlabel("Care frequency quartile")
    axL.set_title("A. Patient Count (N)", loc="left", fontweight="bold")

    imR = axR.imshow(morts, cmap="Reds", aspect="auto", vmin=0.0, vmax=0.65)
    axR.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    axR.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    axR.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    axR.tick_params(which="minor", bottom=False, left=False)
    cbR = fig.colorbar(imR, ax=axR, fraction=0.046, pad=0.04)
    cbR.set_label("In-hospital mortality rate")
    for r_i in range(3):
        for c_i in range(4):
            v = morts[r_i, c_i]
            txt = f"{v*100:.1f}%" if np.isfinite(v) else "-"
            txt_col = "white" if (np.isfinite(v) and v > 0.36) else "#111111"
            axR.text(c_i, r_i, txt, ha="center", va="center", fontsize=10.0, fontweight="bold", color=txt_col)
    axR.set_xticks(range(4))
    axR.set_xticklabels(["Q1\n(most freq)", "Q2", "Q3", "Q4\n(least freq)"])
    axR.set_yticks(range(3))
    axR.set_yticklabels(sevs)
    axR.set_xlabel("Care frequency quartile")
    axR.set_title("B. In-Hospital Mortality Rate", loc="left", fontweight="bold")

    fig.suptitle(f"{care}: sample size and mortality balance across SOFA strata and quartiles", fontweight="bold", y=1.02)
    fig.tight_layout()
    paths = save_pub_figure(fig, out_dir, stem, dpi=300, formats=formats)
    plt.close(fig)
    return paths


def plot_v2_cohort_overview(
    out_dir: str,
    stem: str = "fig_s1_cohort_overview",
    formats: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """2-panel visual overview of the four deduplicated Table 1 analytic cohorts (zero patient data)."""
    apply_publication_style()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Panel A: MIMIC-IV v3.1 SOFA stratum breakdown (Table 1 exact counts)
    strata = ["Low\n(SOFA 0-6)", "Medium\n(SOFA 7-11)", "High\n(SOFA \u226512)"]
    mc_counts = [3556, 2947, 1268]
    turn_counts = [3631, 3006, 1306]
    x = np.arange(len(strata))
    w = 0.35
    b1 = axL.bar(x - w / 2, mc_counts, width=w, color="#0072B2", label="Mouthcare (n = 7,771)")
    b2 = axL.bar(x + w / 2, turn_counts, width=w, color="#56B4E9", label="Turning (n = 7,943)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axL.text(bar.get_x() + bar.get_width() / 2, h + 65, f"{int(h):,}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    axL.set_xticks(x)
    axL.set_xticklabels(strata)
    axL.set_ylabel("Unique patients (first eligible stay)")
    axL.set_ylim(0, 4250)
    axL.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    axL.set_title("A. MIMIC-IV v3.1 severity strata (2008-2019)", loc="left", fontweight="bold")
    axL.legend(frameon=False, loc="upper right")

    # Panel B: All four cohorts sample size and in-hospital mortality (Table 1 exact values)
    cohorts = [
        "MIMIC-IV\nMouthcare\n(1 hosp.)",
        "MIMIC-IV\nTurning\n(1 hosp.)",
        "eICU-CRD\nGlycemic\n(188 hosp.)",
        "eICU-CRD\nPain\n(94 hosp.)",
    ]
    morts = [28.5, 28.7, 13.2, 8.9]
    totals = [7771, 7943, 49893, 18428]
    cols = ["#0072B2", "#56B4E9", "#E69F00", "#D55E00"]
    xr = np.arange(len(cohorts))
    bars_r = axR.bar(xr, morts, width=0.55, color=cols)
    for bar, m_pct, n_tot in zip(bars_r, morts, totals):
        axR.text(
            bar.get_x() + bar.get_width() / 2,
            m_pct + 0.7,
            f"{m_pct:.1f}%\n(n={n_tot:,})",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
        )
    axR.set_xticks(xr)
    axR.set_xticklabels(cohorts)
    axR.set_ylabel("In-hospital mortality (%)")
    axR.set_ylim(0, 35.5)
    axR.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
    axR.set_title("B. Analytic cohorts and mortality rates", loc="left", fontweight="bold")

    fig.suptitle("Analytic cohorts across MIMIC-IV v3.1 and eICU-CRD v2.0 (first eligible stay per patient)", fontweight="bold", y=1.02)
    fig.tight_layout()
    paths = save_pub_figure(fig, out_dir, stem, dpi=300, formats=formats)
    plt.close(fig)
    return paths


def plot_ece_by_quartile(
    ece_df: pd.DataFrame,
    out_dir: str,
    stem: str = "ece_by_quartile",
    group_col: str = "Care",
    stratum_col: Optional[str] = "Severity",
    quartile_col: str = "Quartile",
    ece_col: str = "ECE",
    title: str = "Expected Calibration Error (ECE) across care quartiles (held-out Platt)",
    formats: Sequence[str] = ("png", "pdf"),
) -> List[str]:
    """Bar + trend line ECE summary across care quartiles (mirrors diagnostic ECE panels)."""
    apply_publication_style()
    if ece_df.empty or ece_col not in ece_df.columns:
        return []
    df = ece_df.dropna(subset=[ece_col]).copy()
    if df.empty:
        return []

    quartiles = ["Q1", "Q2", "Q3", "Q4"]
    groups = list(dict.fromkeys(df[group_col].astype(str).tolist()))
    use_stratum = bool(stratum_col and stratum_col in df.columns)
    strata = (
        [s for s in ["Low", "Medium", "High"] if s in set(df[stratum_col].astype(str))]
        if use_stratum
        else ["All"]
    )
    if not strata:
        strata = list(dict.fromkeys(df[stratum_col].astype(str).tolist())) if use_stratum else ["All"]

    sev_palette = {
        "Low": ("#2A9D8F", "#1E7D4B"),
        "Medium": ("#E69F00", "#B96B00"),
        "High": ("#D55E00", "#9E2A2B"),
        "All": ("#0072B2", "#005282"),
    }

    nrows = len(groups)
    ncols = len(strata)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.4 * ncols + 0.8, 3.8 * nrows + 0.6),
        squeeze=False,
        sharey=True,
    )
    max_ece = float(df[ece_col].max()) if not df[ece_col].empty else 0.10
    y_top = max(0.11, max_ece * 1.28)

    for r_i, grp in enumerate(groups):
        for c_i, sev in enumerate(strata):
            ax = axes[r_i, c_i]
            ax.set_facecolor("#FAFAFA")
            sub = df[df[group_col].astype(str) == grp]
            if use_stratum:
                sub = sub[sub[stratum_col].astype(str) == sev]
            vals = []
            for q in quartiles:
                qs = sub[sub[quartile_col].astype(str) == q][ece_col]
                vals.append(float(qs.iloc[0]) if len(qs) else np.nan)
            x = np.arange(4)
            bar_col, line_col = sev_palette.get(sev, ("#0072B2", "#005282"))
            valid = [i for i, v in enumerate(vals) if np.isfinite(v)]
            if valid:
                vx = np.array(valid, dtype=float)
                vy = np.array([vals[i] for i in valid], dtype=float)
                ax.bar(vx, vy, width=0.48, color=bar_col, alpha=0.62, edgecolor=line_col, lw=0.9, zorder=2)
                ax.plot(vx, vy, "-o", color=line_col, lw=2.2, ms=6.5, zorder=3)
                for xi, yi in zip(vx, vy):
                    ax.text(
                        xi,
                        yi + y_top * 0.03,
                        f"{yi:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=8.6,
                        fontweight="bold",
                        color=line_col,
                        zorder=4,
                    )
            ax.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999", zorder=0)
            ax.set_xticks(x)
            ax.set_xticklabels(["Q1\n(most freq)", "Q2", "Q3", "Q4\n(least freq)"])
            ax.set_ylim(0.0, y_top)
            if r_i == nrows - 1:
                ax.set_xlabel("Care frequency quartile")
            if c_i == 0:
                ax.set_ylabel(f"{grp}\nExpected Calibration Error (ECE)", fontweight="bold")
            if r_i == 0:
                badge_title = f"{sev} Severity" if use_stratum else grp
                ax.set_title(
                    badge_title,
                    fontsize=9.8,
                    fontweight="bold",
                    color="white",
                    pad=10,
                    bbox=dict(boxstyle="round,pad=0.32", facecolor=line_col, edgecolor="#222222", lw=0.8),
                )

    fig.suptitle(title, fontweight="bold", y=1.02)
    fig.tight_layout()
    paths = save_pub_figure(fig, out_dir, stem, dpi=300, formats=formats)
    plt.close(fig)
    return paths
