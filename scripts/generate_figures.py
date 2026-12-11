#!/usr/bin/env python3
"""Standalone CLI script to regenerate publication-grade figures into figures/.

Default invocation requires zero patient data and reproduces:
- fig1_study_design.{png,pdf,tiff}: Study design flowchart (MIMIC-IV + eICU-CRD).
- fig2_mimic_confounding_summary.{png,pdf}: MIMIC-IV Table 2 Q1-Q4 AUROC gaps
  before and after calendar-era stratification.
- fig3_eicu_confounding_summary.{png,pdf}: eICU-CRD Table 2 Q1-Q4 AUROC gaps
  before and after hospital stratification.
- fig_s1_cohort_overview.{png,pdf}: Supplementary Figure S1 overview of the
  four deduplicated Table 1 analytic cohorts and mortality rates.

Optional CSV inputs render the full multi-specification and TOST figures:
- --mimic-spec-csv: full MIMIC-IV specification forest (fig2_mimic_specifications).
- --eicu-spec-csv: full eICU-CRD specification forest (fig3_eicu_specifications).
- --tost-csv: care-process vs demographic TOST comparison (fig4_tost_comparison).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import pandas as pd

if "ipykernel" not in sys.modules and "MPLBACKEND" not in os.environ:
    matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_style import (  # noqa: E402
    plot_ece_by_quartile,
    plot_spec_forest,
    plot_study_design_fig1,
    plot_tost_comparison,
    plot_v2_cohort_overview,
)

# Exact aggregate summary values from Manuscript Table 2 (first stay per patient, 20 CV seeds)
TABLE2_MIMIC_PRIMARY_LABEL = "Within calendar era (primary)"
TABLE2_EICU_PRIMARY_LABEL = "Within hospital (primary)"

TABLE2_MIMIC: Dict[str, List[Dict[str, object]]] = {
    "Mouthcare": [
        {
            "spec": "Across stratum (unadjusted)",
            "group": "Unadjusted",
            "conv_gap": 0.068,
            "conv_lo": 0.012,
            "conv_hi": 0.126,
            "ref_gap": 0.158,
            "ref_lo": 0.098,
            "ref_hi": 0.216,
            "slope_p": "<0.001",
        },
        {
            "spec": TABLE2_MIMIC_PRIMARY_LABEL,
            "group": "Primary",
            "conv_gap": 0.076,
            "conv_lo": 0.019,
            "conv_hi": 0.134,
            "ref_gap": 0.097,
            "ref_lo": 0.038,
            "ref_hi": 0.157,
            "slope_p": "0.43",
        },
    ],
    "Turning": [
        {
            "spec": "Across stratum (unadjusted)",
            "group": "Unadjusted",
            "conv_gap": 0.042,
            "conv_lo": -0.015,
            "conv_hi": 0.103,
            "ref_gap": 0.039,
            "ref_lo": -0.024,
            "ref_hi": 0.099,
            "slope_p": "0.98",
        },
        {
            "spec": TABLE2_MIMIC_PRIMARY_LABEL,
            "group": "Primary",
            "conv_gap": 0.055,
            "conv_lo": -0.007,
            "conv_hi": 0.113,
            "ref_gap": 0.042,
            "ref_lo": -0.021,
            "ref_hi": 0.102,
            "slope_p": "0.56",
        },
    ],
}

TABLE2_EICU: Dict[str, List[Dict[str, object]]] = {
    "Glycemic monitoring": [
        {
            "spec": "Across APACHE band (unadjusted)",
            "group": "Unadjusted",
            "conv_gap": 0.010,
            "conv_lo": -0.008,
            "conv_hi": 0.028,
            "ref_gap": 0.017,
            "ref_lo": -0.001,
            "ref_hi": 0.035,
            "slope_p": "0.028",
        },
        {
            "spec": TABLE2_EICU_PRIMARY_LABEL,
            "group": "Primary",
            "conv_gap": 0.006,
            "conv_lo": -0.012,
            "conv_hi": 0.025,
            "ref_gap": 0.018,
            "ref_lo": 0.000,
            "ref_hi": 0.038,
            "slope_p": "<0.001",
        },
    ],
    "Pain reassessment": [
        {
            "spec": "Across APACHE band (unadjusted)",
            "group": "Unadjusted",
            "conv_gap": 0.059,
            "conv_lo": 0.021,
            "conv_hi": 0.095,
            "ref_gap": 0.085,
            "ref_lo": 0.046,
            "ref_hi": 0.125,
            "slope_p": "0.020",
        },
        {
            "spec": TABLE2_EICU_PRIMARY_LABEL,
            "group": "Primary",
            "conv_gap": 0.040,
            "conv_lo": 0.004,
            "conv_hi": 0.076,
            "ref_gap": 0.049,
            "ref_lo": 0.012,
            "ref_hi": 0.087,
            "slope_p": "0.38",
        },
    ],
}


def _load_spec_panels(
    csv_path: str,
    process_col: str = "process",
) -> Tuple[List[Tuple[str, str, pd.DataFrame]], str]:
    """Load multi-specification forest CSV into panel tuples for plot_spec_forest."""
    df = pd.read_csv(csv_path)
    required = {"spec", "ref_gap", "ref_lo", "ref_hi", "conv_gap", "conv_lo", "conv_hi"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Spec CSV {csv_path} missing required columns: {sorted(missing)}")
    if "group" not in df.columns:
        df["group"] = "Specification"

    if process_col in df.columns:
        processes = list(dict.fromkeys(df[process_col].astype(str).tolist()))
    else:
        processes = ["Cohort"]
        df[process_col] = "Cohort"

    panels: List[Tuple[str, str, pd.DataFrame]] = []
    for idx, proc in enumerate(processes):
        letter = chr(ord("A") + idx)
        sub = df[df[process_col].astype(str) == proc].reset_index(drop=True)
        panels.append((letter, proc, sub))

    primary_matches = [s for s in panels[0][2]["spec"].astype(str) if "primary" in s.lower()]
    primary_label = primary_matches[0] if primary_matches else str(panels[0][2]["spec"].iloc[0])
    return panels, primary_label


def generate_all_figures(
    out_dir: str = "figures",
    formats: Sequence[str] = ("png", "pdf"),
    fig1_formats: Sequence[str] = ("png", "pdf", "tiff"),
    mimic_spec_csv: Optional[str] = None,
    eicu_spec_csv: Optional[str] = None,
    tost_csv: Optional[str] = None,
    ece_csv: Optional[str] = None,
    tost_margin: float = 0.05,
    only: Sequence[str] = ("all",),
) -> List[str]:
    """Generate publication figures into out_dir and return list of created file paths."""
    os.makedirs(out_dir, exist_ok=True)
    selected = {item.lower() for item in only}
    run_all = "all" in selected
    saved: List[str] = []

    if run_all or "fig1" in selected:
        saved.extend(
            plot_study_design_fig1(
                out_dir=out_dir,
                stem="fig1_study_design",
                formats=fig1_formats,
            )
        )

    if run_all or "fig2" in selected:
        if mimic_spec_csv:
            panels, primary_label = _load_spec_panels(mimic_spec_csv)
            saved.extend(
                plot_spec_forest(
                    panels=panels,
                    out_dir=out_dir,
                    stem="fig2_mimic_specifications",
                    primary_label=primary_label,
                    suptitle="MIMIC-IV: Q1-minus-Q4 AUROC gap across specifications",
                    formats=formats,
                )
            )
        else:
            mimic_panels = [
                ("A", "MIMIC-IV: Mouthcare (low SOFA)", pd.DataFrame(TABLE2_MIMIC["Mouthcare"])),
                ("B", "MIMIC-IV: Turning (low SOFA)", pd.DataFrame(TABLE2_MIMIC["Turning"])),
            ]
            saved.extend(
                plot_spec_forest(
                    panels=mimic_panels,
                    out_dir=out_dir,
                    stem="fig2_mimic_confounding_summary",
                    primary_label=TABLE2_MIMIC_PRIMARY_LABEL,
                    xlim=(-0.05, 0.24),
                    suptitle="MIMIC-IV: Q1-minus-Q4 AUROC gap before and after calendar-era adjustment",
                    formats=formats,
                )
            )

    if run_all or "fig3" in selected:
        if eicu_spec_csv:
            panels, primary_label = _load_spec_panels(eicu_spec_csv)
            saved.extend(
                plot_spec_forest(
                    panels=panels,
                    out_dir=out_dir,
                    stem="fig3_eicu_specifications",
                    primary_label=primary_label,
                    suptitle="eICU-CRD: Q1-minus-Q4 AUROC gap across specifications",
                    formats=formats,
                )
            )
        else:
            eicu_panels = [
                ("A", "eICU-CRD: Glycemic monitoring", pd.DataFrame(TABLE2_EICU["Glycemic monitoring"])),
                ("B", "eICU-CRD: Pain reassessment", pd.DataFrame(TABLE2_EICU["Pain reassessment"])),
            ]
            saved.extend(
                plot_spec_forest(
                    panels=eicu_panels,
                    out_dir=out_dir,
                    stem="fig3_eicu_confounding_summary",
                    primary_label=TABLE2_EICU_PRIMARY_LABEL,
                    xlim=(-0.03, 0.15),
                    suptitle="eICU-CRD: Q1-minus-Q4 AUROC gap before and after hospital adjustment",
                    formats=formats,
                )
            )

    if run_all or "figs1" in selected:
        saved.extend(
            plot_v2_cohort_overview(
                out_dir=out_dir,
                stem="fig_s1_cohort_overview",
                formats=formats,
            )
        )

    if (run_all or "fig4" in selected) and tost_csv:
        tost_df = pd.read_csv(tost_csv)
        required = {"label", "axis", "diff", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi"}
        missing = required.difference(tost_df.columns)
        if missing:
            raise ValueError(f"TOST CSV {tost_csv} missing required columns: {sorted(missing)}")
        saved.extend(
            plot_tost_comparison(
                rows=tost_df,
                out_dir=out_dir,
                stem="fig4_tost_comparison",
                margin=tost_margin,
                formats=formats,
            )
        )

    if (run_all or "figs2" in selected) and ece_csv:
        ece_df = pd.read_csv(ece_csv)
        grp_col = "Care" if "Care" in ece_df.columns else ("process" if "process" in ece_df.columns else "phenotype")
        sev_col = "Severity" if "Severity" in ece_df.columns else ("severity" if "severity" in ece_df.columns else None)
        q_col = "Quartile" if "Quartile" in ece_df.columns else "quartile"
        val_col = "ECE" if "ECE" in ece_df.columns else ("ece" if "ece" in ece_df.columns else "ece_platt")
        saved.extend(
            plot_ece_by_quartile(
                ece_df=ece_df,
                out_dir=out_dir,
                stem="fig_s2_ece_by_quartile",
                group_col=grp_col,
                stratum_col=sev_col,
                quartile_col=q_col,
                ece_col=val_col,
                formats=formats,
            )
        )

    return saved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Regenerate publication figures for phenotypes_of_care into figures/."
    )
    parser.add_argument(
        "--out-dir",
        default="figures",
        help="Destination directory for generated figures (default: figures).",
    )
    parser.add_argument(
        "--formats",
        default="png,pdf",
        help="Comma-separated output formats for Figures 2-4 (default: png,pdf).",
    )
    parser.add_argument(
        "--fig1-formats",
        default="png,pdf,tiff",
        help="Comma-separated output formats for Figure 1 (default: png,pdf,tiff).",
    )
    parser.add_argument(
        "--mimic-spec-csv",
        default=None,
        help="Optional CSV of full MIMIC-IV specification results (replaces Table 2 summary).",
    )
    parser.add_argument(
        "--eicu-spec-csv",
        default=None,
        help="Optional CSV of full eICU-CRD specification results (replaces Table 2 summary).",
    )
    parser.add_argument(
        "--tost-csv",
        default=None,
        help="Optional CSV of pairwise TOST equivalence results for Figure 4.",
    )
    parser.add_argument(
        "--ece-csv",
        default=None,
        help="Optional CSV of per-quartile calibration ECE results for Supplementary Figure S2.",
    )
    parser.add_argument(
        "--tost-margin",
        type=float,
        default=0.05,
        help="Equivalence margin in AUROC units for Figure 4 (default: 0.05).",
    )
    parser.add_argument(
        "--only",
        default="all",
        help="Comma-separated subset of figures to build: all, fig1, fig2, fig3, figs1, figs2, fig4.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    fig1_formats = [f.strip() for f in args.fig1_formats.split(",") if f.strip()]
    only = [item.strip() for item in args.only.split(",") if item.strip()]

    saved = generate_all_figures(
        out_dir=args.out_dir,
        formats=formats,
        fig1_formats=fig1_formats,
        mimic_spec_csv=args.mimic_spec_csv,
        eicu_spec_csv=args.eicu_spec_csv,
        tost_csv=args.tost_csv,
        ece_csv=args.ece_csv,
        tost_margin=args.tost_margin,
        only=only,
    )
    print(f"Generated {len(saved)} figure files in {args.out_dir}:")
    for p in saved:
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
