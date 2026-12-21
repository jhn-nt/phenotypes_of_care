"""Offline smoke and end-to-end CLI contract tests for phenotypes_of_care.

Runs with zero patient data and without requiring xgboost:
1. ast.parse-validates every code cell in both thin quickstart notebooks and
   verifies they delegate to scripts/ without duplicating business logic.
2. Tests all shared statistical helpers in scripts/audit_utils.py.
3. Exercises scripts/run_mimic_analysis.py end-to-end via CLI on synthetic
   pickled MIMIC-IV cohorts using --model logistic.
4. Exercises scripts/run_eicu_validation.py end-to-end via CLI on synthetic
   eICU CSVs (testing both feats_*.csv and *_combined.csv naming) using
   --model logistic.
5. Exercises scripts/generate_figures.py end-to-end via CLI for default
   Table 2 / Figure 1 outputs and CSV-driven Figures 2, 3, and 4, verifying
   files exist and 300 DPI PNG dimensions.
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

from scripts import generate_figures, run_eicu_validation, run_mimic_analysis, run_robustness_suite
from scripts.audit_utils import (
    assign_care_quartiles,
    bootstrap_auroc_diff_and_tost,
    bootstrap_delta_vs_cohort,
    compute_ece,
    deduplicate_first_stay,
    delong_independent,
    directional_jt,
    parse_seed_spec,
    perm_max_jt,
    split_train_cal,
)
from scripts.plot_style import (
    plot_care_interval_distributions,
    plot_cohort_counts_mortality_heatmaps,
    plot_cohort_feature_heatmaps,
    plot_ece_by_quartile,
    plot_spec_forest,
    plot_study_design_fig1,
    plot_tost_comparison,
    plot_v2_cohort_overview,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = [
    REPO_ROOT / "main" / "care_phenotypes_mimic.ipynb",
    REPO_ROOT / "main" / "eicu_validation.ipynb",
]


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_code_cells_ast_parse_and_thin_contract(nb_path: Path) -> None:
    """Every code cell parses cleanly and delegates to scripts/ with zero duplicated logic."""
    assert nb_path.exists(), f"Missing notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [
        (idx, "".join(cell.get("source", [])))
        for idx, cell in enumerate(nb.get("cells", []))
        if cell.get("cell_type") == "code"
    ]
    assert len(code_cells) > 0, f"No code cells found in {nb_path.name}"
    joined = "\n".join(src for _, src in code_cells)
    for idx, src in code_cells:
        try:
            ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")
        except SyntaxError as exc:
            pytest.fail(f"SyntaxError in {nb_path.name} cell {idx}: {exc}")

    if nb_path.name == "care_phenotypes_mimic.ipynb":
        assert "from scripts.run_mimic_analysis import" in joined
    else:
        assert "from scripts.run_eicu_validation import" in joined

    # Confirm thin-notebook rule: no inline modeling/stats function definitions
    tree = ast.parse(joined)
    func_defs = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    assert func_defs == [], f"Thin notebook {nb_path.name} should not define functions: {func_defs}"


def test_parse_seed_spec() -> None:
    assert parse_seed_spec(3) == [42, 43, 44]
    assert parse_seed_spec("2") == [42, 43]
    assert parse_seed_spec("7, 11, 19") == [7, 11, 19]
    with pytest.raises(ValueError):
        parse_seed_spec(0)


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
    assert dict(zip(out["subject_id"], out["stay_id"])) == {1: 101, 2: 201, 3: 301}

    no_time = df.drop(columns=["intime"])
    out_nt = deduplicate_first_stay(no_time, subject_col="subject_id", time_col="intime", stay_col="stay_id")
    assert dict(zip(out_nt["subject_id"], out_nt["stay_id"])) == {1: 101, 2: 201, 3: 301}

    no_subj = df.drop(columns=["subject_id"])
    out_ns = deduplicate_first_stay(no_subj, subject_col="subject_id")
    assert len(out_ns) == len(no_subj)


def test_assign_care_quartiles_row_order_invariant_with_ties() -> None:
    rows = []
    for stratum in ["Low", "Medium"]:
        for i in range(20):
            rows.append(
                {
                    "stay_id": (1000 if stratum == "Low" else 2000) + i,
                    "severity": stratum,
                    "average_item_interval": float((i // 4) * 2 + 2),
                }
            )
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

    y_single = pd.Series(([0] * 19) + [1])
    X_small = pd.DataFrame({"f1": np.arange(20)})
    Xtr_s, Xcal_s, _, _ = split_train_cal(X_small, y_single, cal_fraction=0.2, random_state=42)
    assert len(set(Xtr_s.index).intersection(set(Xcal_s.index))) == 0
    assert len(Xtr_s) + len(Xcal_s) == 20


def test_compute_ece_includes_prob_one_boundary() -> None:
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    y_prob = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    ece_uniform = compute_ece(y_true, y_prob, n_bins=10, strategy="uniform")
    assert ece_uniform == pytest.approx(0.20, abs=1e-12)

    rng = np.random.default_rng(7)
    p_rand = rng.uniform(0.0, 1.0, size=100)
    p_rand[0] = 1.0
    y_rand = (rng.uniform(size=100) < p_rand).astype(int)
    ece_q = compute_ece(y_rand, p_rand, n_bins=5, strategy="quantile")
    assert 0.0 <= ece_q <= 1.0

    assert math.isnan(compute_ece([], []))
    assert math.isnan(compute_ece([1, 1, 1], [0.8, 0.9, 1.0]))
    with pytest.raises(ValueError):
        compute_ece(y_true, y_prob, strategy="invalid")


def test_perm_max_jt_and_directional_jt_phipson_smyth_bound() -> None:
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
    assert p_dir == pytest.approx(min_p)

    s_nan, p_nan = perm_max_jt(groups[:2], n_perm=50, seed=42)
    assert math.isnan(s_nan) and math.isnan(p_nan)
    s_nan2, p_nan2 = directional_jt(groups[:2], n_perm=50, seed=42)
    assert math.isnan(s_nan2) and math.isnan(p_nan2)


def test_bootstrap_auroc_diff_tost_and_delong() -> None:
    rng = np.random.default_rng(42)
    n = 400
    y_a = rng.integers(0, 2, size=n)
    p_a = np.clip(0.3 + 0.4 * y_a + rng.normal(0, 0.20, size=n), 0.01, 0.99)

    y_b_eq = rng.integers(0, 2, size=n)
    p_b_eq = np.clip(0.3 + 0.4 * y_b_eq + rng.normal(0, 0.20, size=n), 0.01, 0.99)
    res_eq = bootstrap_auroc_diff_and_tost(y_a, p_a, y_b_eq, p_b_eq, margin=0.05, n_boot=300, seed=42)
    assert res_eq["ci95_lo"] <= res_eq["ci90_lo"] <= res_eq["ci90_hi"] <= res_eq["ci95_hi"]
    assert res_eq["equivalent"] is True

    y_b_bad = rng.integers(0, 2, size=n)
    p_b_bad = rng.uniform(0.0, 1.0, size=n)
    res_bad = bootstrap_auroc_diff_and_tost(y_a, p_a, y_b_bad, p_b_bad, margin=0.05, n_boot=300, seed=42)
    assert res_bad["diff"] > 0.20
    assert res_bad["equivalent"] is False
    assert res_bad["p_two_sided"] < 0.05

    a1, a2, z, pval = delong_independent(y_a, p_a, y_b_bad, p_b_bad)
    assert a1 > a2 and z > 3.0 and pval < 0.01

    res_deg = bootstrap_auroc_diff_and_tost([1, 1, 1], [0.2, 0.5, 0.8], y_a, p_a, n_boot=50, seed=42)
    assert math.isnan(res_deg["diff"]) and res_deg["equivalent"] is False


def test_bootstrap_delta_vs_cohort() -> None:
    rng = np.random.default_rng(99)
    n = 300
    y = rng.integers(0, 2, size=n)
    mask = np.zeros(n, dtype=bool)
    mask[:100] = True
    p = np.where(
        mask,
        np.clip(0.25 + 0.5 * y + rng.normal(0, 0.15, size=n), 0.01, 0.99),
        np.clip(0.40 + 0.15 * y + rng.normal(0, 0.25, size=n), 0.01, 0.99),
    )

    pt, lo, hi = bootstrap_delta_vs_cohort(mask, y, p, n_boot=300, seed=42)
    expected = float(roc_auc_score(y[mask], p[mask]) - roc_auc_score(y, p))
    assert pt == pytest.approx(expected, abs=1e-12)
    assert lo < pt < hi and lo > 0.0

    pt_all, lo_all, hi_all = bootstrap_delta_vs_cohort(np.ones(n, dtype=bool), y, p, n_boot=100, seed=42)
    assert pt_all == pytest.approx(0.0, abs=1e-12)
    assert lo_all == pytest.approx(0.0, abs=1e-12)
    assert hi_all == pytest.approx(0.0, abs=1e-12)

    tiny_mask = np.zeros(n, dtype=bool)
    tiny_mask[:3] = True
    pt_t, lo_t, hi_t = bootstrap_delta_vs_cohort(tiny_mask, y, p, n_boot=50, seed=42)
    assert math.isnan(pt_t) and math.isnan(lo_t) and math.isnan(hi_t)


def _make_synthetic_mimic_folder(folder: Path, seed: int = 42, n_patients: int = 240) -> None:
    """Create synthetic pickled MIMIC-IV tables matching the expected schema."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Include 10% repeat stays to exercise first-stay deduplication
    n_repeat = 24
    subj_ids = np.concatenate([np.arange(1, n_patients + 1), np.arange(1, n_repeat + 1)])
    n_total = len(subj_ids)
    stay_ids = np.arange(10000, 10000 + n_total)
    intimes = [
        f"2014-01-{(i % 28) + 1:02d} 08:00:00" if i < n_patients else f"2016-06-{(i % 28) + 1:02d} 09:00:00"
        for i in range(n_total)
    ]
    eras = rng.choice(["2008 - 2010", "2014 - 2016", "2020 - 2022"], size=n_total)
    races = rng.choice(["WHITE", "BLACK/AFRICAN AMERICAN", "HISPANIC OR LATINO", "ASIAN"], size=n_total, p=[0.45, 0.25, 0.15, 0.15])

    latent = rng.normal(0.0, 1.0, size=n_total)
    prob = 1.0 / (1.0 + np.exp(-(0.9 * latent - 0.5)))
    mort = (rng.uniform(size=n_total) < prob).astype(int)

    cohort = pd.DataFrame(
        {
            "stay_id": stay_ids,
            "subject_id": subj_ids,
            "intime": intimes,
            "anchor_year_group": eras,
            "first_careunit": rng.choice(["MICU", "SICU"], size=n_total),
            "admission_age": rng.integers(35, 85, size=n_total),
            "los_icu": rng.uniform(1.5, 14.0, size=n_total),
            "race": races,
            "hospital_expire_flag": mort,
        }
    )
    sofa_vals = rng.choice([2, 4, 5, 8, 10, 13], size=n_total, p=[0.25, 0.25, 0.15, 0.15, 0.10, 0.10])
    sofa = pd.DataFrame({"stay_id": stay_ids, "SOFA": sofa_vals})
    for col in run_mimic_analysis.LODS_COLS:
        sofa[col] = np.clip(np.round(latent + rng.normal(1.5, 0.9, size=n_total)), 0, 4)

    vitals = pd.DataFrame({"stay_id": stay_ids})
    for col in run_mimic_analysis.APSIII_COLS_BASE[:12]:
        vitals[col] = 80.0 + 10.0 * latent + rng.normal(0.0, 6.0, size=n_total)

    lab = pd.DataFrame({"stay_id": stay_ids})
    for col in run_mimic_analysis.APSIII_COLS_BASE[12:-1] + run_mimic_analysis.GLUCOSE_COLS:
        lab[col] = 50.0 + 6.0 * latent + rng.normal(0.0, 5.0, size=n_total)

    gcs = pd.DataFrame({"stay_id": stay_ids, "gcs_min": np.clip(np.round(11.0 - 2.0 * latent), 3, 15)})

    proxy_rows = []
    for sid in stay_ids:
        base_iv = float(rng.uniform(2.0, 20.0))
        for day in (1, 2):
            proxy_rows.append(
                {
                    "stay_id": int(sid),
                    "day": day,
                    "average_item_interval": base_iv + float(rng.normal(0.0, 0.4)),
                    "item_volume": int(rng.integers(1, 8)),
                    "n_caregivers": int(rng.integers(1, 4)),
                }
            )
    proxy = pd.DataFrame(proxy_rows)

    cohort.to_pickle(folder / "cohort.pkl")
    sofa.to_pickle(folder / "sofa.pkl")
    vitals.to_pickle(folder / "vitals.pkl")
    lab.to_pickle(folder / "lab.pkl")
    gcs.to_pickle(folder / "gcs.pkl")
    proxy.to_pickle(folder / "proxy.pkl")


def test_run_mimic_analysis_cli_end_to_end_synthetic(tmp_path: Path) -> None:
    mc_dir = tmp_path / "mouthcare"
    turn_dir = tmp_path / "turning"
    out_dir = tmp_path / "mimic_out"
    _make_synthetic_mimic_folder(mc_dir, seed=11, n_patients=240)
    _make_synthetic_mimic_folder(turn_dir, seed=22, n_patients=240)

    rc = run_mimic_analysis.main(
        [
            "--mouthcare-dir",
            str(mc_dir),
            "--turning-dir",
            str(turn_dir),
            "--out-dir",
            str(out_dir),
            "--first-stay",
            "--within-era",
            "--exclude-glucose",
            "--seeds",
            "2",
            "--cal-fraction",
            "0.15",
            "--n-folds",
            "3",
            "--n-boot",
            "40",
            "--n-perm",
            "25",
            "--model",
            "logistic",
        ]
    )
    assert rc == 0

    for fname in [
        "mimic_cohort_descriptives.csv",
        "mimic_race_results.csv",
        "mimic_quartile_results.csv",
        "mimic_tost_summary.csv",
        "mimic_ece_summary.csv",
    ]:
        fpath = out_dir / fname
        assert fpath.exists(), f"Missing output CSV: {fname}"
        df = pd.read_csv(fpath)
        assert not df.empty, f"Empty output CSV: {fname}"

    # Verify first-stay deduplication reduced 264 stays to <= 240 patients per cohort
    desc = pd.read_csv(out_dir / "mimic_cohort_descriptives.csv")
    mc_n = int(desc[desc["Care"] == "Mouthcare"]["N"].sum())
    assert mc_n <= 240

    fig_dir = out_dir / "figures"
    pngs = list(fig_dir.glob("*.png"))
    pdfs = list(fig_dir.glob("*.pdf"))
    assert len(pngs) >= 8 and len(pdfs) >= 8
    for care_slug in ("mouthcare", "turning"):
        for stem in (
            f"mimic_s1_feature_heatmaps_{care_slug}",
            f"mimic_s1_interval_dist_{care_slug}",
            f"mimic_s1_counts_mortality_{care_slug}",
        ):
            assert (fig_dir / f"{stem}.png").exists(), f"Missing {stem}.png"
            assert (fig_dir / f"{stem}.pdf").exists(), f"Missing {stem}.pdf"
    assert (fig_dir / "mimic_ece_by_quartile.png").exists()
    assert (fig_dir / "mimic_ece_by_quartile.pdf").exists()


def _make_synthetic_eicu_csv(
    path: Path,
    seed: int = 42,
    n_patients: int = 240,
    use_discharge_status: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    n_repeat = 20
    pids = [f"P{i:05d}" for i in range(n_patients)] + [f"P{i:05d}" for i in range(n_repeat)]
    n_total = len(pids)
    stay_ids = np.arange(50000, 50000 + n_total)
    admit_offsets = np.concatenate([np.zeros(n_patients), np.full(n_repeat, 500.0)])
    hosp_ids = rng.choice([101, 202], size=n_total)
    ethnicities = rng.choice(["Caucasian", "African American", "Hispanic", "Asian"], size=n_total, p=[0.45, 0.25, 0.15, 0.15])
    apache = rng.uniform(52.0, 92.0, size=n_total)

    latent = rng.normal(0.0, 1.0, size=n_total)
    prob = 1.0 / (1.0 + np.exp(-(0.95 * latent - 0.4)))
    mort = (rng.uniform(size=n_total) < prob).astype(int)

    data = {
        "patientunitstayid": stay_ids,
        "uniquepid": pids,
        "hospitaladmitoffset": admit_offsets,
        "hospitalid": hosp_ids,
        "apache_iva": apache,
        "average_item_interval": rng.uniform(90.0, 1100.0, size=n_total),  # minutes
        "ethnicity": ethnicities,
        "age_years": rng.integers(40, 85, size=n_total),
        "gender": rng.choice(["Female", "Male"], size=n_total),
    }
    if use_discharge_status:
        data["hospitaldischargestatus"] = np.where(mort == 1, "Expired", "Alive")
    else:
        data["hospital_expire_flag"] = mort

    for col in run_eicu_validation.APS_PRIMARY:
        vals = 15.0 + 4.0 * latent + rng.normal(0.0, 3.0, size=n_total)
        vals[0] = -1.0  # negative sentinel must become NaN and be median-imputed
        data[col] = vals

    pd.DataFrame(data).to_csv(path, index=False)


def test_run_eicu_validation_cli_end_to_end_synthetic(tmp_path: Path) -> None:
    eicu_dir = tmp_path / "eicu_csvs"
    eicu_dir.mkdir(parents=True, exist_ok=True)
    out_dir = tmp_path / "eicu_out"

    # Exercise BOTH supported filename conventions and BOTH outcome encodings
    _make_synthetic_eicu_csv(eicu_dir / "feats_glucose.csv", seed=33, n_patients=240, use_discharge_status=True)
    _make_synthetic_eicu_csv(eicu_dir / "pain_combined.csv", seed=44, n_patients=240, use_discharge_status=False)

    rc = run_eicu_validation.main(
        [
            "--eicu-dir",
            str(eicu_dir),
            "--out-dir",
            str(out_dir),
            "--first-stay",
            "--within-hospital",
            "--interval-unit",
            "minutes",
            "--seeds",
            "2",
            "--cal-fraction",
            "0.15",
            "--n-folds",
            "3",
            "--n-boot",
            "40",
            "--n-perm",
            "25",
            "--min-race-n",
            "10",
            "--min-race-deaths",
            "2",
            "--model",
            "logistic",
        ]
    )
    assert rc == 0

    for fname in [
        "eicu_cohort_descriptives.csv",
        "eicu_results_summary.csv",
        "eicu_tost_summary.csv",
        "eicu_ece_summary.csv",
    ]:
        fpath = out_dir / fname
        assert fpath.exists(), f"Missing output CSV: {fname}"
        df = pd.read_csv(fpath)
        assert not df.empty, f"Empty output CSV: {fname}"

    summary = pd.read_csv(out_dir / "eicu_results_summary.csv")
    assert set(summary["phenotype"].unique()) == {"Glucose", "Pain"}

    fig_dir = out_dir / "figures"
    for expected_fig in [
        "eicu_four_config_glucose.png",
        "eicu_four_config_pain.png",
        "eicu_calibration_glucose.png",
        "eicu_calibration_pain.png",
        "eicu_ece_by_quartile.png",
    ]:
        assert (fig_dir / expected_fig).exists()


def test_generate_figures_cli_and_plot_style_builders(tmp_path: Path) -> None:
    # 1. Default offline CLI invocation (Fig 1 + Table 2 MIMIC/eICU summaries)
    default_dir = tmp_path / "default_figs"
    rc = generate_figures.main(["--out-dir", str(default_dir)])
    assert rc == 0
    for name in [
        "fig1_study_design.png",
        "fig1_study_design.pdf",
        "fig1_study_design.tiff",
        "fig2_mimic_confounding_summary.png",
        "fig2_mimic_confounding_summary.pdf",
        "fig3_eicu_confounding_summary.png",
        "fig3_eicu_confounding_summary.pdf",
        "fig_s1_cohort_overview.png",
        "fig_s1_cohort_overview.pdf",
    ]:
        p = default_dir / name
        assert p.exists() and p.stat().st_size > 1000

    with Image.open(default_dir / "fig1_study_design.png") as im:
        assert im.size[0] >= 2000 and im.size[1] >= 1200

    # 2. CSV-driven CLI invocation for Figures 2, 3, and 4 (TOST)
    spec_csv = tmp_path / "spec_summary.csv"
    pd.DataFrame(
        [
            {"process": "Mouthcare", "spec": "Primary: within era", "group": "Primary", "ref_gap": 0.097, "ref_lo": 0.038, "ref_hi": 0.157, "conv_gap": 0.076, "conv_lo": 0.019, "conv_hi": 0.134, "slope_p": "0.43"},
            {"process": "Mouthcare", "spec": "Across stratum", "group": "Unadjusted", "ref_gap": 0.158, "ref_lo": 0.098, "ref_hi": 0.216, "conv_gap": 0.068, "conv_lo": 0.012, "conv_hi": 0.126, "slope_p": "<0.001"},
            {"process": "Turning", "spec": "Primary: within era", "group": "Primary", "ref_gap": 0.042, "ref_lo": -0.021, "ref_hi": 0.102, "conv_gap": 0.055, "conv_lo": -0.007, "conv_hi": 0.113, "slope_p": "0.56"},
            {"process": "Turning", "spec": "Across stratum", "group": "Unadjusted", "ref_gap": 0.039, "ref_lo": -0.024, "ref_hi": 0.099, "conv_gap": 0.042, "conv_lo": -0.015, "conv_hi": 0.103, "slope_p": "0.98"},
        ]
    ).to_csv(spec_csv, index=False)

    tost_csv = tmp_path / "tost_summary.csv"
    pd.DataFrame(
        [
            {"label": "MIMIC mouthcare (Q1 - Q4)", "axis": "Care", "diff": 0.076, "ci95_lo": 0.019, "ci95_hi": 0.134, "ci90_lo": 0.028, "ci90_hi": 0.124},
            {"label": "eICU sex (Female - Male)", "axis": "Demographic", "diff": 0.005, "ci95_lo": -0.018, "ci95_hi": 0.028, "ci90_lo": -0.014, "ci90_hi": 0.024},
        ]
    ).to_csv(tost_csv, index=False)

    csv_dir = tmp_path / "csv_figs"
    rc2 = generate_figures.main(
        [
            "--out-dir",
            str(csv_dir),
            "--mimic-spec-csv",
            str(spec_csv),
            "--eicu-spec-csv",
            str(spec_csv),
            "--tost-csv",
            str(tost_csv),
            "--only",
            "fig2,fig3,fig4",
        ]
    )
    assert rc2 == 0
    for name in [
        "fig2_mimic_specifications.png",
        "fig2_mimic_specifications.pdf",
        "fig3_eicu_specifications.png",
        "fig3_eicu_specifications.pdf",
        "fig4_tost_comparison.png",
        "fig4_tost_comparison.pdf",
    ]:
        p = csv_dir / name
        assert p.exists() and p.stat().st_size > 1000

    with Image.open(csv_dir / "fig4_tost_comparison.png") as im:
        assert im.size[0] >= 1800 and im.size[1] >= 900

    # 3. Direct plot_style builders sanity check
    direct_dir = tmp_path / "direct_figs"
    paths_f1 = plot_study_design_fig1(str(direct_dir), stem="direct_fig1", formats=("png",))
    assert Path(paths_f1[0]).exists()
    df_p = pd.DataFrame(
        [
            {"spec": "Primary: within era", "group": "Primary", "ref_gap": 0.07, "ref_lo": 0.01, "ref_hi": 0.13, "conv_gap": 0.08, "conv_lo": 0.02, "conv_hi": 0.14},
            {"spec": "Missing spec", "group": "Sensitivity", "ref_gap": np.nan, "ref_lo": np.nan, "ref_hi": np.nan, "conv_gap": np.nan, "conv_lo": np.nan, "conv_hi": np.nan},
        ]
    )
    paths_ff = plot_spec_forest([("A", "Mouthcare", df_p)], str(direct_dir), "direct_forest", primary_label="Primary: within era", formats=("png",))
    assert Path(paths_ff[0]).exists()
    paths_tt = plot_tost_comparison(pd.read_csv(tost_csv), str(direct_dir), stem="direct_tost", formats=("png",))
    assert Path(paths_tt[0]).exists()
    paths_s1 = plot_v2_cohort_overview(str(direct_dir), stem="direct_s1_overview", formats=("png",))
    assert Path(paths_s1[0]).exists()

    # 4. Extended Data Fig 1 cohort plot builders (linear and log-x)
    rng = np.random.default_rng(7)
    n_syn = 180
    syn_df = pd.DataFrame(
        {
            "severity": np.repeat(["Low", "Medium", "High"], n_syn // 3),
            "quartile": np.tile(["Q1", "Q2", "Q3", "Q4"], n_syn // 4),
            "hospital_expire_flag": rng.integers(0, 2, size=n_syn),
            "SOFA": np.concatenate([rng.uniform(1, 6, 60), rng.uniform(7, 11, 60), rng.uniform(12, 16, 60)]),
            "average_item_interval": rng.uniform(1.5, 22.0, size=n_syn),
            "gcs_min": rng.uniform(6, 15, size=n_syn),
            "mbp_mean": rng.uniform(65, 90, size=n_syn),
            "creatinine_max": rng.uniform(0.7, 3.5, size=n_syn),
            "respiration": rng.uniform(1, 4, size=n_syn),
            "heart_rate_mean": rng.uniform(70, 110, size=n_syn),
            "temperature_mean": rng.uniform(36.3, 37.8, size=n_syn),
        }
    )
    p_hm = plot_cohort_feature_heatmaps(syn_df, "Mouthcare", str(direct_dir), "direct_hm", formats=("png",))
    p_dist_lin = plot_care_interval_distributions(syn_df, "Mouthcare", str(direct_dir), "direct_dist_lin", log_x=False, formats=("png",))
    syn_turn = syn_df.copy()
    syn_turn["average_item_interval"] = np.clip(rng.normal(2.3, 0.35, size=n_syn), 1.2, 8.0)
    p_dist_log = plot_care_interval_distributions(syn_turn, "Turning", str(direct_dir), "direct_dist_log", log_x=True, formats=("png",))
    p_cm = plot_cohort_counts_mortality_heatmaps(syn_df, "Mouthcare", str(direct_dir), "direct_cm", formats=("png",))
    ece_df = pd.DataFrame(
        [
            {"Care": "Mouthcare", "Severity": "Low", "Quartile": q, "ECE": v}
            for q, v in zip(["Q1", "Q2", "Q3", "Q4"], [0.064, 0.052, 0.045, 0.037])
        ]
        + [
            {"Care": "Turning", "Severity": "Low", "Quartile": q, "ECE": v}
            for q, v in zip(["Q1", "Q2", "Q3", "Q4"], [0.055, 0.048, 0.044, 0.041])
        ]
    )
    p_ece = plot_ece_by_quartile(ece_df, str(direct_dir), "direct_ece", formats=("png",))
    ece_csv = tmp_path / "ece_summary.csv"
    ece_df.to_csv(ece_csv, index=False)
    rc_ece = generate_figures.main(["--out-dir", str(direct_dir), "--ece-csv", str(ece_csv), "--only", "figs2"])
    assert rc_ece == 0
    assert (direct_dir / "fig_s2_ece_by_quartile.png").exists()
    for p_list in (p_hm, p_dist_lin, p_dist_log, p_cm, p_ece):
        assert Path(p_list[0]).exists() and Path(p_list[0]).stat().st_size > 1000


def test_manuscript_table1_and_table2_number_parity() -> None:
    """Verify hardcoded Table 1 and Table 2 figure values match the manuscript digit-for-digit."""
    # Table 1 cohort stratum sums and mortality percentages
    assert 3556 + 2947 + 1268 == 7771
    assert 3631 + 3006 + 1306 == 7943
    assert round(2218 / 7771 * 100, 1) == 28.5
    assert round(2277 / 7943 * 100, 1) == 28.7
    assert round(6568 / 49893 * 100, 1) == 13.2
    assert round(1640 / 18428 * 100, 1) == 8.9

    # Table 2 exact Q1-Q4 AUROC gaps, 95% CIs, and slope-difference P values
    mc = generate_figures.TABLE2_MIMIC["Mouthcare"]
    assert (mc[0]["conv_gap"], mc[0]["conv_lo"], mc[0]["conv_hi"]) == (0.068, 0.012, 0.126)
    assert (mc[0]["ref_gap"], mc[0]["ref_lo"], mc[0]["ref_hi"], mc[0]["slope_p"]) == (0.158, 0.098, 0.216, "<0.001")
    assert (mc[1]["conv_gap"], mc[1]["conv_lo"], mc[1]["conv_hi"]) == (0.076, 0.019, 0.134)
    assert (mc[1]["ref_gap"], mc[1]["ref_lo"], mc[1]["ref_hi"], mc[1]["slope_p"]) == (0.097, 0.038, 0.157, "0.43")

    tn = generate_figures.TABLE2_MIMIC["Turning"]
    assert (tn[0]["conv_gap"], tn[0]["conv_lo"], tn[0]["conv_hi"]) == (0.042, -0.015, 0.103)
    assert (tn[0]["ref_gap"], tn[0]["ref_lo"], tn[0]["ref_hi"], tn[0]["slope_p"]) == (0.039, -0.024, 0.099, "0.98")
    assert (tn[1]["conv_gap"], tn[1]["conv_lo"], tn[1]["conv_hi"]) == (0.055, -0.007, 0.113)
    assert (tn[1]["ref_gap"], tn[1]["ref_lo"], tn[1]["ref_hi"], tn[1]["slope_p"]) == (0.042, -0.021, 0.102, "0.56")

    gl = generate_figures.TABLE2_EICU["Glycemic monitoring"]
    assert (gl[0]["conv_gap"], gl[0]["conv_lo"], gl[0]["conv_hi"]) == (0.010, -0.008, 0.028)
    assert (gl[0]["ref_gap"], gl[0]["ref_lo"], gl[0]["ref_hi"], gl[0]["slope_p"]) == (0.017, -0.001, 0.035, "0.028")
    assert (gl[1]["conv_gap"], gl[1]["conv_lo"], gl[1]["conv_hi"]) == (0.006, -0.012, 0.025)
    assert (gl[1]["ref_gap"], gl[1]["ref_lo"], gl[1]["ref_hi"], gl[1]["slope_p"]) == (0.018, 0.000, 0.038, "<0.001")

    pn = generate_figures.TABLE2_EICU["Pain reassessment"]
    assert (pn[0]["conv_gap"], pn[0]["conv_lo"], pn[0]["conv_hi"]) == (0.059, 0.021, 0.095)
    assert (pn[0]["ref_gap"], pn[0]["ref_lo"], pn[0]["ref_hi"], pn[0]["slope_p"]) == (0.085, 0.046, 0.125, "0.020")
    assert (pn[1]["conv_gap"], pn[1]["conv_lo"], pn[1]["conv_hi"]) == (0.040, 0.004, 0.076)
    assert (pn[1]["ref_gap"], pn[1]["ref_lo"], pn[1]["ref_hi"], pn[1]["slope_p"]) == (0.049, 0.012, 0.087, "0.38")


def test_run_robustness_suite_24_specs_and_sql_queries(tmp_path: Path) -> None:
    """Exercise all 15 MIMIC-IV and 9 eICU-CRD specifications, all CSV exports, SQL files, and full figures."""
    for sql_name in ("eicu_extraction.sql", "mimic_extraction.sql"):
        sql_path = REPO_ROOT / "sql" / sql_name
        assert sql_path.exists() and sql_path.stat().st_size > 500

    mc_dir = tmp_path / "mc"
    tn_dir = tmp_path / "tn"
    eicu_dir = tmp_path / "eicu"
    out_dir = tmp_path / "rob_out"
    eicu_dir.mkdir(parents=True, exist_ok=True)

    _make_synthetic_mimic_folder(mc_dir, seed=101, n_patients=220)
    _make_synthetic_mimic_folder(tn_dir, seed=102, n_patients=220)
    _make_synthetic_eicu_csv(eicu_dir / "feats_glucose.csv", seed=103, n_patients=220)
    _make_synthetic_eicu_csv(eicu_dir / "feats_pain.csv", seed=104, n_patients=220)

    rc = run_robustness_suite.main(
        [
            "--mouthcare-dir",
            str(mc_dir),
            "--turning-dir",
            str(tn_dir),
            "--eicu-dir",
            str(eicu_dir),
            "--out-dir",
            str(out_dir),
            "--seeds",
            "1",
            "--n-folds",
            "3",
            "--n-boot",
            "20",
            "--n-splits-half",
            "2",
            "--model",
            "logistic",
        ]
    )
    assert rc == 0

    for csv_name in [
        "robustness_summary.csv",
        "robustness_per_seed.csv",
        "eicu_robustness_summary.csv",
        "eicu_robustness_per_seed.csv",
        "quartile_characteristics.csv",
        "calibration_by_quartile.csv",
        "eicu_split_half_replication.csv",
        "audit_pairwise_tost.csv",
        "eicu_audit_pairwise_tost.csv",
        "mechanism_and_clinical.csv",
        "missingness_indicator_check.csv",
    ]:
        fpath = out_dir / csv_name
        assert fpath.exists(), f"Missing robustness CSV: {csv_name}"
        assert not pd.read_csv(fpath).empty, f"Empty robustness CSV: {csv_name}"

    mimic_rob = pd.read_csv(out_dir / "robustness_summary.csv")
    eicu_rob = pd.read_csv(out_dir / "eicu_robustness_summary.csv")
    assert mimic_rob[mimic_rob["process"] == "Mouthcare"].shape[0] == 15
    assert mimic_rob[mimic_rob["process"] == "Turning"].shape[0] == 15
    assert eicu_rob[eicu_rob["process"] == "Glucose"].shape[0] == 11
    assert eicu_rob[eicu_rob["process"] == "Pain"].shape[0] == 10
    assert {
        "Full-range APACHE IVa tertiles (Low)",
        "Full-range APACHE IVa tertiles (Medium)",
        "Full-range APACHE IVa tertiles (High)",
    }.issubset(set(eicu_rob["spec"]))

    fig_dir = out_dir / "figures"
    for fig_name in [
        "fig1_study_design.png",
        "fig2_mimic_specifications.png",
        "fig3_eicu_specifications.png",
        "fig4_tost_comparison.png",
        "fig_s1_cohort_overview.png",
        "fig_s2_ece_by_quartile.png",
    ]:
        assert (fig_dir / fig_name).exists(), f"Missing generated robustness figure: {fig_name}"


def test_src_modules_and_build_mimic_care_first_episode_guard(tmp_path: Path) -> None:
    """Verify src/ package imports without xgboost, multi-episode vent guard, and logreg CV."""
    from src import build_mimic_care, carepheno, robustness, stats as src_stats

    # Multi-episode vent bug guard: 2-hour tail of ep1 [0, 3000] & opening of ep2 [7320, 10000]
    vent = pd.DataFrame(
        [
            {"stay_id": 1, "itemid": 225792, "start_min": 0, "end_min": 3000},
            {"stay_id": 1, "itemid": 225792, "start_min": 7320, "end_min": 10000},
        ]
    )
    ev = pd.DataFrame(
        [
            {"stay_id": 1, "itemid": 226168, "offset_min": 60, "value": "Swab", "caregiver_id": 10},
            {"stay_id": 1, "itemid": 226168, "offset_min": 240, "value": "Brush", "caregiver_id": 11},
            {"stay_id": 1, "itemid": 226168, "offset_min": 1500, "value": "Swab", "caregiver_id": 10},
            # Incomplete 2-hour tail of ep1 (day 3: 2880..4320 exceeds vend=3000) -> must drop!
            {"stay_id": 1, "itemid": 226168, "offset_min": 2900, "value": "Swab", "caregiver_id": 12},
            # Re-intubation episode 2 -> must drop under first-episode rule!
            {"stay_id": 1, "itemid": 226168, "offset_min": 7500, "value": "Swab", "caregiver_id": 13},
        ]
    )
    proxy = build_mimic_care.build_proxy_table(ev, vent, itemid=226168)
    assert list(proxy["day"]) == [1, 2]
    assert list(proxy["item_volume"]) == [2, 1]
    assert list(proxy["n_caregivers"]) == [2, 1]

    # End-to-end src.carepheno + src.robustness synthetic smoke check (no xgboost needed)
    mc_dir = tmp_path / "src_mc"
    _make_synthetic_mimic_folder(mc_dir, seed=77, n_patients=200)
    # Add glucose to vitals.pkl to test 35 vs 37 feature handling in BOTH src/ and scripts/
    vit = pd.read_pickle(mc_dir / "vitals.pkl")
    vit["glucose_min"] = 90.0
    vit["glucose_max"] = 140.0
    vit.to_pickle(mc_dir / "vitals.pkl")

    df35 = carepheno.load_cohort(str(mc_dir), dedup=True, lab_glucose=False)
    df37 = carepheno.load_cohort(str(mc_dir), dedup=True, lab_glucose=True)
    assert "glucose_min" not in df35.columns
    assert {"glucose_min", "glucose_max"}.issubset(df37.columns)

    sc37 = run_mimic_analysis.load_mimic_folder(str(mc_dir), first_stay_only=True, lab_glucose=True)
    assert {"glucose_min", "glucose_max"}.issubset(sc37.columns)
    assert len([c for c in run_mimic_analysis.get_feature_cols(exclude_glucose=False) if c in sc37.columns]) == 37

    data = carepheno.assign_quartiles(df35, scheme="era")
    preds = carepheno.run_cv(data, seed=0, learner="logreg", n_folds=3, strata=["Low"])
    assert not preds.empty and {"p_conv", "p_ref"}.issubset(preds.columns)
    preds = preds.rename(columns={"p_conv": "p_conv_s0", "p_ref": "p_ref_s0"})
    row, ps = robustness.summarise_spec(preds, n_boot=30, boot_seed=0)
    assert len(ps) == 2 and np.isfinite(row["ref_Q1_minus_Q4"])
    assert np.isfinite(src_stats.model_based_concordance(preds["p_conv_s0"].values[:30]))


def test_eicu_four_csv_loader_and_privacy_hygiene_contracts(tmp_path: Path) -> None:
    """Verify scripts/ 4-CSV eICU loader, clean revision notebook, SQL columns, and <10 masking."""
    # 1. 4-CSV sql/eicu_extraction.sql layout in scripts/run_eicu_validation.py
    e4 = tmp_path / "eicu4"
    e4.mkdir()
    rng = np.random.default_rng(55)
    n = 120
    co = pd.DataFrame(
        {
            "patientunitstayid": np.arange(1, n + 1),
            "uniquepid": [f"P{i:04d}" for i in range(n)],
            "stay_rank": 1,
            "hospitalid": rng.choice([101, 102], size=n),
            "unittype": "Med-Surg ICU",
            "age_years": rng.integers(30, 85, size=n),
            "gender": rng.choice(["Female", "Male"], size=n),
            "ethnicity": rng.choice(["Caucasian", "African American"], size=n),
            "unitdischargeoffset": rng.integers(1500, 8000, size=n),
            "hospitaldischargeoffset": rng.integers(2000, 12000, size=n),
            "hospital_expire_flag": rng.integers(0, 2, size=n),
            "apache_iva": rng.integers(55, 115, size=n),
            "intubated": rng.integers(0, 2, size=n),
            "vent": rng.integers(0, 2, size=n),
        }
    )
    for col in run_eicu_validation.APS_PRIMARY:
        co[col] = rng.normal(50.0, 10.0, size=n)
    co.to_csv(e4 / "eicu_cohort.csv", index=False)
    daily = pd.DataFrame(
        {
            "patientunitstayid": np.repeat(np.arange(1, n + 1), 2),
            "day": np.tile([1, 2], n),
            "n_events": rng.integers(1, 8, size=2 * n),
        }
    )
    daily.to_csv(e4 / "eicu_glucose_daily.csv", index=False)
    pd.DataFrame({"patientunitstayid": [1, 2, 3]}).to_csv(e4 / "eicu_insulin.csv", index=False)

    df_e, det_unit = run_eicu_validation.load_eicu_phenotype(str(e4), "Glucose", first_stay_only=True)
    assert df_e is not None and det_unit == "hours" and len(df_e) == n
    assert int(df_e["insulin_infusion"].sum()) == 3

    # 2. SQL linkage columns contract
    mimic_sql = (REPO_ROOT / "sql" / "mimic_extraction.sql").read_text(encoding="utf-8")
    for col in ("icu.subject_id", "icu.hadm_id", "icustays.intime", "icustays.outtime", "admissions.deathtime", "anchor_year_group"):
        assert col in mimic_sql, f"Missing required linkage column {col} in sql/mimic_extraction.sql"

    # 3. Clean revision_analysis.ipynb (AST valid, no error outputs, no sandbox leaks, no em dashes)
    nb_raw = (REPO_ROOT / "main" / "revision_analysis.ipynb").read_text(encoding="utf-8")
    assert "/home/claude" not in nb_raw and "/mnt/user-data" not in nb_raw
    assert "\u2014" not in nb_raw
    nb = json.loads(nb_raw)
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell.get("source", [])))
            assert cell.get("outputs", []) == [], f"Unexpected stored output in cell {idx}"

    # 4. PhysioNet small-cell (<10) suppression check on quartile_characteristics.csv
    for folder in ("results/revision_2026-12-09", "results/revision_2026-12-11"):
        p = REPO_ROOT / folder / "quartile_characteristics.csv"
        df_q = pd.read_csv(p, dtype=str)
        n_map = {
            (r["Care"], r["Severity"], q): int(float(r[q]))
            for _, r in df_q[df_q["Variable"] == "N"].iterrows()
            for q in ("Q1", "Q2", "Q3", "Q4")
        }
        for _, r in df_q.iterrows():
            if str(r["Variable"]).endswith(", %"):
                for q in ("Q1", "Q2", "Q3", "Q4"):
                    val = str(r[q]).strip()
                    if val == "<10":
                        continue
                    try:
                        pct = float(val)
                    except ValueError:
                        continue
                    est = round(pct * n_map[(r["Care"], r["Severity"], q)] / 100.0)
                    assert est == 0 or est >= 10, f"Unsuppressed <10 cell in {folder}: {r['Care']} {r['Severity']} {r['Variable']} {q}={val} (est={est})"
