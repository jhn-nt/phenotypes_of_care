"""Offline smoke and contract tests for phenotypes_of_care.

Runs with zero patient data and without requiring xgboost:
1. ast.parse-validates every code cell in both MIMIC-IV and eICU-CRD notebooks.
2. Tests all shared statistical helpers in scripts/audit_utils.py.
3. Renders Figure 1 (PNG+PDF+TIFF), a sample specification forest plot, and a
   sample TOST comparison plot via scripts/plot_style.py and verifies output
   files and 300 DPI PNG dimensions.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.metrics import roc_auc_score

from scripts.audit_utils import (
    assign_care_quartiles,
    bootstrap_auroc_diff_and_tost,
    bootstrap_delta_vs_cohort,
    compute_ece,
    deduplicate_first_stay,
    directional_jt,
    perm_max_jt,
    split_train_cal,
)
from scripts.plot_style import (
    plot_spec_forest,
    plot_study_design_fig1,
    plot_tost_comparison,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = [
    REPO_ROOT / "main" / "care_phenotypes_mimic.ipynb",
    REPO_ROOT / "main" / "eicu_validation.ipynb",
]


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_code_cells_ast_parse(nb_path: Path) -> None:
    """Every code cell in both notebooks must parse cleanly with ast.parse."""
    assert nb_path.exists(), f"Missing notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [
        (idx, "".join(cell.get("source", [])))
        for idx, cell in enumerate(nb.get("cells", []))
        if cell.get("cell_type") == "code"
    ]
    assert len(code_cells) > 0, f"No code cells found in {nb_path.name}"
    for idx, src in code_cells:
        try:
            ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")
        except SyntaxError as exc:
            pytest.fail(f"SyntaxError in {nb_path.name} cell {idx}: {exc}")


def test_deduplicate_first_stay_orders_by_time_and_stay_id() -> None:
    df = pd.DataFrame(
        {
            "subject_id": [1, 1, 2, 2, 3],
            "intime": [
                "2018-05-02 10:00:00",
                "2017-01-01 08:00:00",
                "2019-03-01 09:00:00",
                "2019-03-01 09:00:00",
                "2016-07-04 12:00:00",
            ],
            "stay_id": [102, 101, 205, 201, 301],
        }
    )
    out = deduplicate_first_stay(df, subject_col="subject_id", time_col="intime", stay_col="stay_id")
    assert len(out) == 3
    kept = dict(zip(out["subject_id"], out["stay_id"]))
    assert kept == {1: 101, 2: 201, 3: 301}

    # Missing time column falls back to stay_id ordering
    no_time = df.drop(columns=["intime"])
    out_nt = deduplicate_first_stay(no_time, subject_col="subject_id", time_col="intime", stay_col="stay_id")
    assert dict(zip(out_nt["subject_id"], out_nt["stay_id"])) == {1: 101, 2: 201, 3: 301}

    # Missing subject_col returns unchanged copy
    no_subj = df.drop(columns=["subject_id"])
    out_ns = deduplicate_first_stay(no_subj, subject_col="subject_id")
    assert len(out_ns) == len(no_subj)


def test_assign_care_quartiles_row_order_invariant_with_ties() -> None:
    # Heavy ties in average_item_interval across two strata
    rows = []
    for stratum in ["Low", "Medium"]:
        for i in range(20):
            rows.append(
                {
                    "stay_id": (1000 if stratum == "Low" else 2000) + i,
                    "severity": stratum,
                    "average_item_interval": float((i // 4) * 2 + 2),  # 5 tied values x 4 rows each
                }
            )
    # Add a tiny stratum below min_group_size to verify NaN handling
    for i in range(4):
        rows.append({"stay_id": 3000 + i, "severity": "Tiny", "average_item_interval": float(i + 1)})

    base_df = pd.DataFrame(rows)
    ref = assign_care_quartiles(
        base_df,
        freq_col="average_item_interval",
        group_cols=["severity"],
        id_col="stay_id",
        min_group_size=8,
    )
    ref_map = ref.set_index("stay_id")["quartile"]
    assert ref_map.loc[[3000, 3001, 3002, 3003]].isna().all()
    assert set(ref_map.dropna().unique()) == {"Q1", "Q2", "Q3", "Q4"}

    rng = np.random.default_rng(123)
    for _ in range(5):
        perm = base_df.iloc[rng.permutation(len(base_df))].reset_index(drop=True)
        got = assign_care_quartiles(
            perm,
            freq_col="average_item_interval",
            group_cols=["severity"],
            id_col="stay_id",
            min_group_size=8,
        )
        got_map = got.set_index("stay_id")["quartile"].reindex(ref_map.index)
        pd.testing.assert_series_equal(ref_map, got_map)

    with pytest.raises(ValueError):
        assign_care_quartiles(base_df, freq_col="average_item_interval", group_cols=["missing"], id_col="stay_id")


def test_split_train_cal_zero_overlap_and_stratified() -> None:
    rng = np.random.default_rng(42)
    n = 200
    X = pd.DataFrame({"f1": rng.normal(size=n), "f2": rng.normal(size=n)}, index=np.arange(1000, 1000 + n))
    y = pd.Series(([0] * 150) + ([1] * 50), index=X.index)

    X_tr, X_cal, y_tr, y_cal = split_train_cal(X, y, cal_fraction=0.15, random_state=42)
    assert len(set(X_tr.index).intersection(set(X_cal.index))) == 0
    assert set(X_tr.index).union(set(X_cal.index)) == set(X.index)
    assert len(X_cal) == 30
    assert abs(y_tr.mean() - 0.25) < 0.03
    assert abs(y_cal.mean() - 0.25) < 0.05

    # Fallback when stratification is impossible (singleton class)
    y_single = pd.Series(([0] * 19) + [1])
    X_small = pd.DataFrame({"f1": np.arange(20)})
    Xtr_s, Xcal_s, _, _ = split_train_cal(X_small, y_single, cal_fraction=0.2, random_state=42)
    assert len(set(Xtr_s.index).intersection(set(Xcal_s.index))) == 0
    assert len(Xtr_s) + len(Xcal_s) == 20


def test_compute_ece_includes_prob_one_boundary() -> None:
    # 5 samples at p=0.05 (y=0 -> err=0.05) and 5 samples at p=1.0 (y=0 -> err=1.0, y=1 -> err=0.0)
    # Specifically: 4 samples (y=0, p=0.0), 4 samples (y=1, p=1.0), 2 samples (y=0, p=1.0)
    # Bin 0 [0.0, 0.1): 4 samples, mean_y=0.0, mean_p=0.0 -> contribution 0.0
    # Final bin [0.9, 1.0]: 6 samples, mean_y=4/6, mean_p=1.0 -> |4/6 - 1.0| = 1/3
    # Weighted ECE = (6/10) * (1/3) = 0.20 (would be 0.0 if p==1.0 were dropped!)
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    y_prob = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    ece_uniform = compute_ece(y_true, y_prob, n_bins=10, strategy="uniform")
    assert ece_uniform == pytest.approx(0.20, abs=1e-12)

    # Quantile strategy also returns finite bounded ECE
    rng = np.random.default_rng(7)
    p_rand = rng.uniform(0.0, 1.0, size=100)
    p_rand[0] = 1.0
    y_rand = (rng.uniform(size=100) < p_rand).astype(int)
    ece_q = compute_ece(y_rand, p_rand, n_bins=5, strategy="quantile")
    assert 0.0 <= ece_q <= 1.0

    # Degenerate inputs
    assert math.isnan(compute_ece([], []))
    assert math.isnan(compute_ece([1, 1, 1], [0.8, 0.9, 1.0]))
    with pytest.raises(ValueError):
        compute_ece(y_true, y_prob, strategy="invalid")


def test_perm_max_jt_and_directional_jt_phipson_smyth_bound() -> None:
    # Perfectly ordered groups: Q1 > Q2 > Q3 > Q4
    groups = [
        [0.91, 0.92, 0.93, 0.94, 0.95],
        [0.81, 0.82, 0.83, 0.84, 0.85],
        [0.71, 0.72, 0.73, 0.74, 0.75],
        [0.61, 0.62, 0.63, 0.64, 0.65],
    ]
    n_perm = 99
    min_p = 1.0 / (n_perm + 1)

    obs_max, p_max = perm_max_jt(groups, n_perm=n_perm, seed=42)
    assert obs_max > 0
    assert min_p <= p_max <= 1.0
    assert p_max <= 0.05

    obs_dir, p_dir = directional_jt(groups, n_perm=n_perm, seed=42)
    assert obs_dir == pytest.approx(obs_max)
    assert p_dir == pytest.approx(min_p)  # exact Phipson-Smyth lower bound (0 + 1)/(99 + 1)

    # Fewer than 3 groups -> (nan, nan)
    s_nan, p_nan = perm_max_jt(groups[:2], n_perm=50, seed=42)
    assert math.isnan(s_nan) and math.isnan(p_nan)
    s_nan2, p_nan2 = directional_jt(groups[:2], n_perm=50, seed=42)
    assert math.isnan(s_nan2) and math.isnan(p_nan2)


def test_bootstrap_auroc_diff_and_tost() -> None:
    rng = np.random.default_rng(42)
    n = 400
    y_a = rng.integers(0, 2, size=n)
    p_a = np.clip(0.3 + 0.4 * y_a + rng.normal(0, 0.20, size=n), 0.01, 0.99)

    # Identical distribution -> equivalent within +-0.05 margin
    y_b_eq = rng.integers(0, 2, size=n)
    p_b_eq = np.clip(0.3 + 0.4 * y_b_eq + rng.normal(0, 0.20, size=n), 0.01, 0.99)
    res_eq = bootstrap_auroc_diff_and_tost(y_a, p_a, y_b_eq, p_b_eq, margin=0.05, n_boot=300, seed=42)
    assert res_eq["ci95_lo"] <= res_eq["ci90_lo"] <= res_eq["ci90_hi"] <= res_eq["ci95_hi"]
    assert res_eq["equivalent"] is True
    assert res_eq["ci90_lo"] > -0.05 and res_eq["ci90_hi"] < 0.05

    # Strongly worse model B -> not equivalent and statistically significant
    y_b_bad = rng.integers(0, 2, size=n)
    p_b_bad = rng.uniform(0.0, 1.0, size=n)
    res_bad = bootstrap_auroc_diff_and_tost(y_a, p_a, y_b_bad, p_b_bad, margin=0.05, n_boot=300, seed=42)
    assert res_bad["diff"] > 0.20
    assert res_bad["equivalent"] is False
    assert res_bad["p_two_sided"] < 0.05

    # Single-class degenerate input
    res_deg = bootstrap_auroc_diff_and_tost([1, 1, 1], [0.2, 0.5, 0.8], y_a, p_a, n_boot=50, seed=42)
    assert math.isnan(res_deg["diff"]) and res_deg["equivalent"] is False


def test_bootstrap_delta_vs_cohort() -> None:
    rng = np.random.default_rng(99)
    n = 300
    y = rng.integers(0, 2, size=n)
    mask = np.zeros(n, dtype=bool)
    mask[:100] = True
    # Stronger signal inside subgroup mask than outside
    p = np.where(
        mask,
        np.clip(0.25 + 0.5 * y + rng.normal(0, 0.15, size=n), 0.01, 0.99),
        np.clip(0.40 + 0.15 * y + rng.normal(0, 0.25, size=n), 0.01, 0.99),
    )

    pt, lo, hi = bootstrap_delta_vs_cohort(mask, y, p, n_boot=300, seed=42)
    expected = float(roc_auc_score(y[mask], p[mask]) - roc_auc_score(y, p))
    assert pt == pytest.approx(expected, abs=1e-12)
    assert lo < pt < hi
    assert lo > 0.0

    # Full-cohort mask -> zero delta and zero width CI
    pt_all, lo_all, hi_all = bootstrap_delta_vs_cohort(np.ones(n, dtype=bool), y, p, n_boot=100, seed=42)
    assert pt_all == pytest.approx(0.0, abs=1e-12)
    assert lo_all == pytest.approx(0.0, abs=1e-12)
    assert hi_all == pytest.approx(0.0, abs=1e-12)

    # Too few samples in group -> NaNs
    tiny_mask = np.zeros(n, dtype=bool)
    tiny_mask[:3] = True
    pt_t, lo_t, hi_t = bootstrap_delta_vs_cohort(tiny_mask, y, p, n_boot=50, seed=42)
    assert math.isnan(pt_t) and math.isnan(lo_t) and math.isnan(hi_t)


def test_render_publication_figures_to_temp_dir(tmp_path: Path) -> None:
    # 1. Figure 1: Study Design (PNG + PDF + TIFF)
    fig1_paths = plot_study_design_fig1(
        out_dir=str(tmp_path),
        stem="fig1_study_design",
        formats=("png", "pdf", "tiff"),
    )
    assert len(fig1_paths) == 3
    for p_str in fig1_paths:
        p = Path(p_str)
        assert p.exists() and p.stat().st_size > 1000
    with Image.open(tmp_path / "fig1_study_design.png") as im:
        w, h = im.size
        assert w >= 2000 and h >= 1200

    # 2. Sample specification forest plot
    df_spec = pd.DataFrame(
        [
            {
                "spec": "Primary: within era",
                "group": "Primary",
                "ref_gap": 0.072,
                "ref_lo": 0.015,
                "ref_hi": 0.129,
                "conv_gap": 0.076,
                "conv_lo": 0.019,
                "conv_hi": 0.134,
            },
            {
                "spec": "Unadjusted stratum",
                "group": "Confounder",
                "ref_gap": 0.121,
                "ref_lo": 0.068,
                "ref_hi": 0.174,
                "conv_gap": 0.095,
                "conv_lo": 0.041,
                "conv_hi": 0.149,
            },
            {
                "spec": "Sensitivity n.a. row",
                "group": "Sensitivity",
                "ref_gap": np.nan,
                "ref_lo": np.nan,
                "ref_hi": np.nan,
                "conv_gap": np.nan,
                "conv_lo": np.nan,
                "conv_hi": np.nan,
            },
        ]
    )
    forest_paths = plot_spec_forest(
        panels=[("A", "Mouthcare", df_spec), ("B", "Turning", df_spec)],
        out_dir=str(tmp_path),
        stem="sample_spec_forest",
        primary_label="Primary: within era",
        formats=("png", "pdf"),
    )
    assert len(forest_paths) == 2
    for p_str in forest_paths:
        p = Path(p_str)
        assert p.exists() and p.stat().st_size > 1000
    with Image.open(tmp_path / "sample_spec_forest.png") as im:
        w, h = im.size
        assert w >= 2000 and h >= 1000

    # 3. Sample TOST equivalence comparison plot
    df_tost = pd.DataFrame(
        [
            {
                "label": "MIMIC mouthcare (Q1 - Q4)",
                "axis": "Care",
                "diff": 0.076,
                "ci95_lo": 0.019,
                "ci95_hi": 0.134,
                "ci90_lo": 0.028,
                "ci90_hi": 0.124,
            },
            {
                "label": "eICU sex (Female - Male)",
                "axis": "Demographic",
                "diff": 0.005,
                "ci95_lo": -0.018,
                "ci95_hi": 0.028,
                "ci90_lo": -0.014,
                "ci90_hi": 0.024,
            },
        ]
    )
    tost_paths = plot_tost_comparison(
        rows=df_tost,
        out_dir=str(tmp_path),
        stem="sample_tost_comparison",
        margin=0.05,
        formats=("png", "pdf"),
    )
    assert len(tost_paths) == 2
    for p_str in tost_paths:
        p = Path(p_str)
        assert p.exists() and p.stat().st_size > 1000
    with Image.open(tmp_path / "sample_tost_comparison.png") as im:
        w, h = im.size
        assert w >= 1800 and h >= 900
