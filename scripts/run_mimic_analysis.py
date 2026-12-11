#!/usr/bin/env python3
"""Standalone CLI pipeline for MIMIC-IV care-process phenotype mortality audits.

Implements cohort loading, first-stay deduplication, deterministic quartile
assignment (within calendar era or across SOFA stratum), 35-vs-37 predictor
selection, multi-seed stratified CV with pre-fit held-out Platt and isotonic
calibration, four-configuration evaluation (DeLong, Phipson-Smyth JT, TOST
equivalence), Clinical-Regime Decomposition sweep, calibration/ECE summaries,
and 300 DPI PNG + PDF figure exports.
"""

from __future__ import annotations

import argparse
import os
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

if "ipykernel" not in sys.modules and "MPLBACKEND" not in os.environ:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_utils import (  # noqa: E402
    QUARTILES,
    apply_calibrator,
    assign_care_quartiles,
    bootstrap_auroc_diff_and_tost,
    bootstrap_delta_vs_cohort,
    compute_ece,
    deduplicate_first_stay,
    delong_independent,
    directional_jt,
    fit_calibrated_classifier,
    parse_seed_spec,
    perm_max_jt,
    pooled_auroc_ci,
)
from scripts.plot_style import (  # noqa: E402
    Q_COLOURS,
    RACE_COLOURS,
    apply_publication_style,
    plot_care_interval_distributions,
    plot_cohort_counts_mortality_heatmaps,
    plot_cohort_feature_heatmaps,
    plot_ece_by_quartile,
    plot_tost_comparison,
    save_pub_figure,
)

PATIENT_ID = "stay_id"
MORTALITY = "hospital_expire_flag"
FREQ_COL = "average_item_interval"
SOFA_COL = "SOFA"
RACE_COL = "race"

MODEL_A = "Conventional Model"
MODEL_B = "Reference Model"

SEVERITY_LABELS: List[str] = ["Low", "Medium", "High"]
SEVERITY_CUTS: List[int] = [-1, 6, 11, 999]

LODS_COLS: List[str] = ["respiration", "cardiovascular", "liver", "coagulation", "renal", "cns"]
APSIII_COLS_BASE: List[str] = [
    "heart_rate_min",
    "heart_rate_max",
    "heart_rate_mean",
    "mbp_min",
    "mbp_max",
    "mbp_mean",
    "temperature_min",
    "temperature_max",
    "temperature_mean",
    "resp_rate_min",
    "resp_rate_max",
    "resp_rate_mean",
    "hematocrit_min",
    "hematocrit_max",
    "wbc_min",
    "wbc_max",
    "creatinine_min",
    "creatinine_max",
    "bun_min",
    "bun_max",
    "sodium_min",
    "sodium_max",
    "albumin_min",
    "albumin_max",
    "bilirubin_total_min",
    "bilirubin_total_max",
    "bicarbonate_min",
    "bicarbonate_max",
    "gcs_min",
]
GLUCOSE_COLS: List[str] = ["glucose_min", "glucose_max"]

RACE_MAP: Dict[str, str] = {
    "WHITE": "White",
    "WHITE - OTHER EUROPEAN": "White",
    "WHITE - RUSSIAN": "White",
    "WHITE - BRAZILIAN": "White",
    "WHITE - EASTERN EUROPEAN": "White",
    "PORTUGUESE": "White",
    "BLACK/AFRICAN AMERICAN": "Black",
    "BLACK/AFRICAN": "Black",
    "BLACK/CAPE VERDEAN": "Black",
    "BLACK/CARIBBEAN ISLAND": "Black",
    "HISPANIC OR LATINO": "Hispanic/Latino",
    "HISPANIC/LATINO - PUERTO RICAN": "Hispanic/Latino",
    "HISPANIC/LATINO - DOMINICAN": "Hispanic/Latino",
    "HISPANIC/LATINO - GUATEMALAN": "Hispanic/Latino",
    "HISPANIC/LATINO - SALVADORAN": "Hispanic/Latino",
    "HISPANIC/LATINO - HONDURAN": "Hispanic/Latino",
    "HISPANIC/LATINO - CUBAN": "Hispanic/Latino",
    "HISPANIC/LATINO - COLUMBIAN": "Hispanic/Latino",
    "HISPANIC/LATINO - MEXICAN": "Hispanic/Latino",
    "HISPANIC/LATINO - CENTRAL AMERICAN": "Hispanic/Latino",
    "SOUTH AMERICAN": "Hispanic/Latino",
    "ASIAN": "Asian",
    "ASIAN - CHINESE": "Asian",
    "ASIAN - SOUTH EAST ASIAN": "Asian",
    "ASIAN - ASIAN INDIAN": "Asian",
    "ASIAN - KOREAN": "Asian",
    "AMERICAN INDIAN/ALASKA NATIVE": "Other",
    "NATIVE HAWAIIAN OR OTHER PACIFIC ISLANDER": "Other",
    "MULTIPLE RACE/ETHNICITY": "Other",
    "OTHER": "Other",
}
RACE_EXCLUDE = {"UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER"}
RACE_LABELS: List[str] = ["White", "Black", "Hispanic/Latino", "Asian"]
RACE_FOLD_MIN_N = 15


def get_feature_cols(exclude_glucose: bool = True) -> List[str]:
    """Return the 35 primary predictors (or 37 with laboratory glucose included)."""
    aps = APSIII_COLS_BASE if exclude_glucose else (APSIII_COLS_BASE + GLUCOSE_COLS)
    cols = LODS_COLS + aps
    expected = 35 if exclude_glucose else 37
    if len(cols) != expected:
        raise AssertionError(f"Expected {expected} predictors, got {len(cols)}")
    return cols


def load_mimic_folder(
    folder: str,
    first_stay_only: bool = True,
    exposure: str = "stay",
    lab_glucose: bool = False,
) -> pd.DataFrame:
    """Load and merge MIMIC-IV pickled tables from one phenotype directory."""
    if not folder or not os.path.exists(folder):
        raise FileNotFoundError(
            f"MIMIC-IV folder not found: {folder!r}. Pass --mouthcare-dir / --turning-dir "
            "or set MOUTHCARE_DIR / TURNING_DIR."
        )
    file_map = {
        name: os.path.join(folder, f"{name}.pkl")
        for name in ["cohort", "sofa", "vitals", "lab", "gcs", "proxy", "comorbidities"]
    }
    cohort_v2 = os.path.join(folder, "cohort_v2.pkl")
    if os.path.exists(cohort_v2):
        file_map["cohort"] = cohort_v2
    dfs: Dict[str, pd.DataFrame] = {}
    for name, path in file_map.items():
        if os.path.exists(path):
            dfs[name] = pd.read_pickle(path)
    for required in ("cohort", "proxy"):
        if required not in dfs:
            raise FileNotFoundError(f"Required table {required}.pkl not found in {folder}")

    proxy_full = dfs["proxy"]
    if exposure == "day1":
        proxy_use = proxy_full[proxy_full["day"] == 1]
    elif exposure == "day1_2":
        proxy_use = proxy_full[proxy_full["day"] <= 2]
    elif exposure == "stay":
        proxy_use = proxy_full
    else:
        raise ValueError(f"Unknown MIMIC exposure window: {exposure!r}")

    proxy_agg = (
        proxy_use.groupby(PATIENT_ID)
        .agg(
            average_item_interval=("average_item_interval", "mean"),
            item_volume=("item_volume", "sum"),
            n_caregivers=("n_caregivers", "mean"),
            icu_days=("day", "count"),
        )
        .reset_index()
    )

    optional_meta = [
        "subject_id",
        "hadm_id",
        "intime",
        "outtime",
        "deathtime",
        "anchor_year_group",
        "first_careunit",
        "admission_age",
        "gender",
        "los_icu",
        RACE_COL,
    ]
    cohort_cols = [c for c in [PATIENT_ID, MORTALITY] + optional_meta if c in dfs["cohort"].columns]
    merged = dfs["cohort"][cohort_cols].copy()
    for name in ["sofa", "vitals", "lab", "gcs", "comorbidities"]:
        if name in dfs:
            merged = merged.merge(
                dfs[name].drop(columns=["subject_id", "hadm_id"], errors="ignore"),
                on=PATIENT_ID,
                how="left",
            )
    # Retain analytic stays with >=1 care event in whole-stay proxy; exposure alters only care interval
    has_care = proxy_full.groupby(PATIENT_ID).size().rename("_has_care").reset_index()
    merged = merged.merge(has_care, on=PATIENT_ID, how="inner").drop(columns="_has_care")
    merged = merged.merge(proxy_agg, on=PATIENT_ID, how="left")

    if lab_glucose and "glucose_min_y" in merged.columns and "glucose_max_y" in merged.columns:
        merged = merged.rename(columns={"glucose_min_y": "glucose_min", "glucose_max_y": "glucose_max"})

    for col in ("intime", "outtime", "deathtime"):
        if col in merged.columns:
            merged[col] = pd.to_datetime(merged[col], errors="coerce")

    if first_stay_only:
        if "subject_id" not in merged.columns:
            import warnings

            warnings.warn(
                "first_stay_only=True requested, but cohort table lacks 'subject_id'; "
                "re-extract using updated sql/mimic_extraction.sql.",
                UserWarning,
                stacklevel=2,
            )
        else:
            merged = deduplicate_first_stay(
                merged,
                subject_col="subject_id",
                time_col="intime",
                stay_col=PATIENT_ID,
            )

    if {"deathtime", "intime"}.issubset(merged.columns):
        merged["hours_to_death"] = (merged["deathtime"] - merged["intime"]).dt.total_seconds() / 3600.0
    else:
        merged["hours_to_death"] = np.nan
    if {"outtime", "intime"}.issubset(merged.columns):
        merged["icu_hours"] = (merged["outtime"] - merged["intime"]).dt.total_seconds() / 3600.0
    elif "los_icu" in merged.columns:
        merged["icu_hours"] = pd.to_numeric(merged["los_icu"], errors="coerce") * 24.0
    else:
        merged["icu_hours"] = np.nan

    if RACE_COL in merged.columns:
        merged["race_group"] = merged[RACE_COL].map(RACE_MAP)
        merged.loc[merged[RACE_COL].isin(RACE_EXCLUDE), "race_group"] = np.nan
        merged.loc[~merged["race_group"].isin(RACE_LABELS), "race_group"] = np.nan
    else:
        merged["race_group"] = np.nan

    return merged


def assign_mimic_groups(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    within_era: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """Stratify MIMIC-IV cohort by SOFA severity and assign deterministic care quartiles."""
    avail = [c for c in feature_cols if c in df.columns]
    meta = [c for c in ["subject_id", "anchor_year_group", "first_careunit"] if c in df.columns]
    keep = [PATIENT_ID, MORTALITY, FREQ_COL, SOFA_COL, "race_group"] + meta + avail
    out = df[[c for c in keep if c in df.columns]].copy()
    out = out.dropna(subset=[MORTALITY, FREQ_COL]).copy()
    out[MORTALITY] = out[MORTALITY].astype(int)
    for col in avail + [FREQ_COL, SOFA_COL]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["severity"] = pd.cut(
        out[SOFA_COL],
        bins=SEVERITY_CUTS,
        labels=SEVERITY_LABELS,
        right=True,
    ).astype(str)
    out.loc[out[SOFA_COL].isna(), "severity"] = "Unknown"
    out = out[out["severity"] != "Unknown"].copy()

    group_cols = (
        ["severity", "anchor_year_group"]
        if (within_era and "anchor_year_group" in out.columns)
        else ["severity"]
    )
    out = assign_care_quartiles(
        out,
        freq_col=FREQ_COL,
        group_cols=group_cols,
        id_col=PATIENT_ID,
        min_group_size=8,
    )
    out = out.dropna(subset=["quartile"]).copy()
    out[MORTALITY] = out[MORTALITY].astype(int)
    out["quartile"] = out["quartile"].astype(str)
    return out.reset_index(drop=True), avail


def _safe_kruskal_p(groups: Sequence[np.ndarray]) -> float:
    """Kruskal-Wallis p-value returning 1.0 when all values are identical across groups."""
    valid = [np.asarray(g, dtype=float) for g in groups if len(g) > 0]
    if len(valid) < 2:
        return float("nan")
    if len(np.unique(np.concatenate(valid))) < 2:
        return 1.0
    return float(kruskal(*valid)[1])


def describe_mimic_cohort(data: pd.DataFrame, care_label: str) -> pd.DataFrame:
    """Summarize patient counts, mortality, care interval, and SOFA balance per stratum."""
    rows: List[Dict[str, Any]] = []
    for sev in SEVERITY_LABELS:
        sub = data[data["severity"] == sev]
        if sub.empty:
            continue
        sofa_grps = [sub[sub["quartile"] == q][SOFA_COL].dropna().values for q in QUARTILES]
        kw_p = _safe_kruskal_p(sofa_grps)
        for q in QUARTILES:
            qd = sub[sub["quartile"] == q]
            if qd.empty:
                continue
            rows.append(
                {
                    "Care": care_label,
                    "Severity": sev,
                    "Quartile": q,
                    "N": int(len(qd)),
                    "Deaths": int(qd[MORTALITY].sum()),
                    "Mortality_pct": round(float(qd[MORTALITY].mean() * 100.0), 1),
                    "Mean_interval_h": round(float(qd[FREQ_COL].mean()), 3),
                    "Mean_SOFA": round(float(qd[SOFA_COL].mean()), 2),
                    "SOFA_KW_P": round(kw_p, 4) if not np.isnan(kw_p) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def _safe_auroc(yt: Sequence[float], yp: Sequence[float]) -> Optional[float]:
    ya = np.asarray(yt, dtype=float)
    pa = np.asarray(yp, dtype=float)
    if len(ya) < 5 or len(np.unique(ya)) < 2:
        return None
    return float(roc_auc_score(ya, pa))


def run_mimic_cv(
    data: pd.DataFrame,
    feats: Sequence[str],
    care: str,
    seeds: Sequence[int],
    n_folds: int = 5,
    cal_fraction: float = 0.15,
    model_type: str = "xgboost",
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> Tuple[Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]], Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]], Dict[Tuple[Any, ...], np.ndarray]]:
    """Run multi-seed stratified CV with pre-fit held-out calibration across SOFA strata."""
    pooled_store: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}
    iso_store: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}
    perfold_store: Dict[Tuple[Any, ...], np.ndarray] = {}

    for sev in SEVERITY_LABELS:
        sub = data[data["severity"] == sev].reset_index(drop=True).copy()
        if len(sub) < max(40, n_folds * 8):
            continue
        sub[MORTALITY] = sub[MORTALITY].astype(int)
        for fc in feats:
            sub[fc] = sub[fc].astype(float)

        n = len(sub)
        oof_platt = {MODEL_A: np.zeros(n, dtype=float), MODEL_B: np.zeros(n, dtype=float)}
        oof_iso = {MODEL_A: np.zeros(n, dtype=float), MODEL_B: np.zeros(n, dtype=float)}
        oof_cnt = {MODEL_A: np.zeros(n, dtype=int), MODEL_B: np.zeros(n, dtype=int)}
        perf: Dict[Tuple[str, str, str], List[float]] = {
            (m, "quartile", q): [] for m in (MODEL_A, MODEL_B) for q in QUARTILES
        }
        perf.update({(m, "race", r): [] for m in (MODEL_A, MODEL_B) for r in RACE_LABELS})

        for seed in seeds:
            strat = sub["quartile"].astype(str) + "_" + sub[MORTALITY].astype(str)
            if strat.value_counts().min() < n_folds:
                strat = sub[MORTALITY].astype(str)
            if strat.value_counts().min() < n_folds:
                continue
            skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

            for tr, te in skf.split(sub, strat.values):
                train_fold = sub.iloc[tr]
                test_fold = sub.iloc[te]
                med = train_fold[list(feats)].median()

                XA = train_fold[list(feats)].fillna(med)
                yA = train_fold[MORTALITY]
                mA, pA, pAi = fit_calibrated_classifier(
                    XA,
                    yA,
                    model_type=model_type,
                    cal_fraction=cal_fraction,
                    random_state=seed,
                    estimator_factory=estimator_factory,
                )
                rawA_te = mA.predict_proba(test_fold[list(feats)].fillna(med))[:, 1]
                plA_te = apply_calibrator(pA, rawA_te)
                isoA_te = apply_calibrator(pAi, rawA_te)
                oof_platt[MODEL_A][te] += plA_te
                oof_iso[MODEL_A][te] += isoA_te
                oof_cnt[MODEL_A][te] += 1

                q1 = train_fold[train_fold["quartile"] == "Q1"]
                mB = pB = pBi = q1med = None
                plB_te = isoB_te = None
                if len(q1) >= 20 and q1[MORTALITY].nunique() >= 2:
                    q1med = q1[list(feats)].median()
                    XB = q1[list(feats)].fillna(q1med)
                    yB = q1[MORTALITY]
                    mB, pB, pBi = fit_calibrated_classifier(
                        XB,
                        yB,
                        model_type=model_type,
                        cal_fraction=cal_fraction,
                        random_state=seed,
                        estimator_factory=estimator_factory,
                    )
                    rawB_te = mB.predict_proba(test_fold[list(feats)].fillna(q1med))[:, 1]
                    plB_te = apply_calibrator(pB, rawB_te)
                    isoB_te = apply_calibrator(pBi, rawB_te)
                    oof_platt[MODEL_B][te] += plB_te
                    oof_iso[MODEL_B][te] += isoB_te
                    oof_cnt[MODEL_B][te] += 1

                for q in QUARTILES:
                    qmask = (test_fold["quartile"] == q).to_numpy()
                    yt_q = test_fold[MORTALITY].to_numpy()[qmask]
                    a = _safe_auroc(yt_q, plA_te[qmask])
                    if a is not None:
                        perf[(MODEL_A, "quartile", q)].append(a)
                    if plB_te is not None:
                        b = _safe_auroc(yt_q, plB_te[qmask])
                        if b is not None:
                            perf[(MODEL_B, "quartile", q)].append(b)

                for r in RACE_LABELS:
                    rmask = (test_fold["race_group"] == r).to_numpy()
                    if int(rmask.sum()) < RACE_FOLD_MIN_N:
                        continue
                    yt_r = test_fold[MORTALITY].to_numpy()[rmask]
                    a = _safe_auroc(yt_r, plA_te[rmask])
                    if a is not None:
                        perf[(MODEL_A, "race", r)].append(a)
                    if plB_te is not None:
                        b = _safe_auroc(yt_r, plB_te[rmask])
                        if b is not None:
                            perf[(MODEL_B, "race", r)].append(b)

        y_all = sub[MORTALITY].to_numpy(dtype=float)
        for model_name in (MODEL_A, MODEL_B):
            valid = oof_cnt[model_name] > 0
            if not valid.any():
                continue
            avg_platt = np.zeros(n, dtype=float)
            avg_iso = np.zeros(n, dtype=float)
            avg_platt[valid] = oof_platt[model_name][valid] / oof_cnt[model_name][valid]
            avg_iso[valid] = oof_iso[model_name][valid] / oof_cnt[model_name][valid]

            for q in QUARTILES:
                m = valid & (sub["quartile"] == q).to_numpy()
                if int(m.sum()) >= 5 and len(np.unique(y_all[m])) >= 2:
                    pooled_store[(care, sev, model_name, "quartile", q)] = (y_all[m], avg_platt[m])
                    iso_store[(care, sev, model_name, "quartile", q)] = (y_all[m], avg_iso[m])
            for r in RACE_LABELS:
                m = valid & (sub["race_group"] == r).to_numpy()
                if int(m.sum()) >= 5 and len(np.unique(y_all[m])) >= 2:
                    pooled_store[(care, sev, model_name, "race", r)] = (y_all[m], avg_platt[m])

        for key, vals in perf.items():
            if vals:
                perfold_store[(care, sev, *key)] = np.asarray(vals, dtype=float)

    return pooled_store, iso_store, perfold_store


def _bonferroni_sig_count(raw_pvals: Sequence[float], alpha: float = 0.05) -> int:
    m = len(raw_pvals)
    if m == 0:
        return 0
    return int(sum(1 for p in raw_pvals if not np.isnan(p) and min(1.0, p * m) < alpha))


def _fmt_ci(ci: Optional[Tuple[float, float, float]]) -> str:
    if ci is None or np.isnan(ci[0]):
        return "-"
    return f"{ci[0]:.3f} ({ci[1]:.3f}-{ci[2]:.3f})"


def _fmt_p(val: Optional[float]) -> str:
    if val is None or np.isnan(val):
        return "-"
    return "<0.001" if val < 0.001 else f"{val:.3f}"


def evaluate_mimic_configs(
    cohorts: Dict[str, pd.DataFrame],
    pooled_store: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]],
    perfold_store: Dict[Tuple[Any, ...], np.ndarray],
    n_boot: int = 2000,
    n_perm: int = 1000,
    tost_margin: float = 0.05,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute race, quartile, TOST equivalence, and calibration ECE summary tables."""
    race_rows: List[Dict[str, Any]] = []
    quartile_rows: List[Dict[str, Any]] = []
    tost_rows: List[Dict[str, Any]] = []
    ece_rows: List[Dict[str, Any]] = []

    for care, df in cohorts.items():
        for sev in SEVERITY_LABELS:
            sub = df[df["severity"] == sev]
            if sub.empty:
                continue
            sofa_grps = [sub[sub["quartile"] == q][SOFA_COL].dropna().values for q in QUARTILES]
            kw_p = _safe_kruskal_p(sofa_grps)

            # Race configs (1 = Conventional, 4 = Reference)
            for cfg, model in [(1, MODEL_A), (4, MODEL_B)]:
                aucs = {
                    r: pooled_auroc_ci(*pooled_store[(care, sev, model, "race", r)], n_boot=min(n_boot, 1000), seed=seed)
                    for r in RACE_LABELS
                    if (care, sev, model, "race", r) in pooled_store
                }
                avail = list(aucs.keys())
                raw_ps: List[float] = []
                for g1, g2 in combinations(avail, 2):
                    e1 = pooled_store[(care, sev, model, "race", g1)]
                    e2 = pooled_store[(care, sev, model, "race", g2)]
                    _, _, _, p = delong_independent(e1[0], e1[1], e2[0], e2[1])
                    raw_ps.append(p)
                    tost = bootstrap_auroc_diff_and_tost(
                        e1[0], e1[1], e2[0], e2[1], margin=tost_margin, n_boot=min(n_boot, 1000), seed=seed
                    )
                    tost_rows.append(
                        {
                            "care": care,
                            "severity": sev,
                            "model": model,
                            "axis": "Demographic",
                            "label": f"{care} {sev} ({g1} - {g2})",
                            "group_a": g1,
                            "group_b": g2,
                            **tost,
                        }
                    )
                pf = [perfold_store.get((care, sev, model, "race", r), np.array([])) for r in RACE_LABELS]
                _, pjt = perm_max_jt(pf, n_perm=n_perm, seed=seed)
                race_rows.append(
                    {
                        "Care": care,
                        "Severity": sev,
                        "Config": f"{cfg} - {model}",
                        "SOFA_KW_P": f"{kw_p:.3f}" if (cfg == 1 and not np.isnan(kw_p)) else "-",
                        "White": _fmt_ci(aucs.get("White")),
                        "Black": _fmt_ci(aucs.get("Black")),
                        "Hispanic/Latino": _fmt_ci(aucs.get("Hispanic/Latino")),
                        "Asian": _fmt_ci(aucs.get("Asian")),
                        "DeLong_sig_pairs": f"{_bonferroni_sig_count(raw_ps)}/{len(raw_ps)}",
                        "Perm_max_JT_P": _fmt_p(pjt),
                    }
                )

            # Care-quartile configs (2 = Conventional, 3 = Reference)
            for cfg, model in [(2, MODEL_A), (3, MODEL_B)]:
                aucs = {
                    q: pooled_auroc_ci(*pooled_store[(care, sev, model, "quartile", q)], n_boot=n_boot, seed=seed)
                    for q in QUARTILES
                    if (care, sev, model, "quartile", q) in pooled_store
                }
                avail = list(aucs.keys())
                raw_ps = []
                for g1, g2 in combinations(avail, 2):
                    e1 = pooled_store[(care, sev, model, "quartile", g1)]
                    e2 = pooled_store[(care, sev, model, "quartile", g2)]
                    _, _, _, p = delong_independent(e1[0], e1[1], e2[0], e2[1])
                    raw_ps.append(p)
                if "Q1" in aucs and "Q4" in aucs:
                    e1 = pooled_store[(care, sev, model, "quartile", "Q1")]
                    e4 = pooled_store[(care, sev, model, "quartile", "Q4")]
                    tost = bootstrap_auroc_diff_and_tost(
                        e1[0], e1[1], e4[0], e4[1], margin=tost_margin, n_boot=n_boot, seed=seed
                    )
                    tost_rows.append(
                        {
                            "care": care,
                            "severity": sev,
                            "model": model,
                            "axis": "Care",
                            "label": f"{care} {sev} (Q1 - Q4)",
                            "group_a": "Q1",
                            "group_b": "Q4",
                            **tost,
                        }
                    )
                pf = [perfold_store.get((care, sev, model, "quartile", q), np.array([])) for q in QUARTILES]
                _, pjt = perm_max_jt(pf, n_perm=n_perm, seed=seed)
                djt_p = float("nan")
                if cfg == 3:
                    _, djt_p = directional_jt(pf, n_perm=n_perm, seed=seed)
                pts = [aucs[q][0] for q in QUARTILES if q in aucs]
                rho = float(spearmanr(range(len(pts)), pts).correlation) if len(pts) == 4 else float("nan")
                delta = (aucs["Q1"][0] - aucs["Q4"][0]) if ("Q1" in aucs and "Q4" in aucs) else float("nan")
                quartile_rows.append(
                    {
                        "Care": care,
                        "Severity": sev,
                        "Config": f"{cfg} - {model}",
                        "Q1": _fmt_ci(aucs.get("Q1")),
                        "Q2": _fmt_ci(aucs.get("Q2")),
                        "Q3": _fmt_ci(aucs.get("Q3")),
                        "Q4": _fmt_ci(aucs.get("Q4")),
                        "Q1_Q4_delta": f"{delta:+.3f}" if not np.isnan(delta) else "-",
                        "DeLong_sig_pairs": f"{_bonferroni_sig_count(raw_ps)}/{len(raw_ps)}",
                        "Perm_max_JT_P": _fmt_p(pjt),
                        "Directional_JT_P": _fmt_p(djt_p) if cfg == 3 else "-",
                        "Spearman_rho": f"{rho:+.2f}" if (cfg == 3 and not np.isnan(rho)) else "-",
                    }
                )

                if model == MODEL_B:
                    for q in QUARTILES:
                        entry = pooled_store.get((care, sev, MODEL_B, "quartile", q))
                        if entry is None or len(entry[0]) < 10:
                            continue
                        ece = compute_ece(entry[0], entry[1], n_bins=10, strategy="uniform")
                        ece_rows.append(
                            {
                                "Care": care,
                                "Severity": sev,
                                "Quartile": q,
                                "N": int(len(entry[0])),
                                "Obs_mortality": round(float(np.mean(entry[0])), 4),
                                "Pred_mortality": round(float(np.mean(entry[1])), 4),
                                "ECE": round(float(ece), 4) if not np.isnan(ece) else np.nan,
                            }
                        )

    return (
        pd.DataFrame(race_rows),
        pd.DataFrame(quartile_rows),
        pd.DataFrame(tost_rows),
        pd.DataFrame(ece_rows),
    )


def run_mimic_cd_sweep(
    data: pd.DataFrame,
    feats: Sequence[str],
    care: str,
    bin_width: int = 4,
    min_patients: int = 80,
    min_events: int = 12,
    n_folds: int = 5,
    n_boot: int = 500,
    cal_fraction: float = 0.15,
    seed: int = 42,
    model_type: str = "xgboost",
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> pd.DataFrame:
    """Clinical-Regime Decomposition sweep of Reference model Q1 vs Q4 across SOFA bins."""
    avail = [c for c in feats if c in data.columns]
    max_sofa = int(np.nanmax(data[SOFA_COL].to_numpy(dtype=float)))
    edges = list(range(0, max_sofa + bin_width + 1, bin_width))
    rows: List[Dict[str, Any]] = []

    for lo, hi in zip(edges[:-1], edges[1:]):
        bd = data[(data[SOFA_COL] >= lo) & (data[SOFA_COL] < hi)].copy()
        if len(bd) < min_patients or int(bd[MORTALITY].sum()) < min_events:
            continue
        bd["_all"] = 1
        bd = assign_care_quartiles(bd, freq_col=FREQ_COL, group_cols=["_all"], id_col=PATIENT_ID, min_group_size=8)
        bd = bd.dropna(subset=["quartile"]).drop(columns="_all").reset_index(drop=True)
        if any(len(bd[bd["quartile"] == q]) < 10 or bd[bd["quartile"] == q][MORTALITY].nunique() < 2 for q in QUARTILES):
            continue
        strat = bd["quartile"].astype(str) + "_" + bd[MORTALITY].astype(str)
        if strat.value_counts().min() < n_folds:
            strat = bd[MORTALITY].astype(str)
        if strat.value_counts().min() < n_folds:
            continue
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        pool_b: Dict[str, Tuple[List[float], List[float]]] = {q: ([], []) for q in QUARTILES}
        for tr, te in skf.split(bd, strat.values):
            trn, tst = bd.iloc[tr], bd.iloc[te]
            q1 = trn[trn["quartile"] == "Q1"]
            if len(q1) < 16 or q1[MORTALITY].nunique() < 2:
                continue
            med = q1[avail].median()
            m_b, p_b, _ = fit_calibrated_classifier(
                q1[avail].fillna(med),
                q1[MORTALITY],
                model_type=model_type,
                cal_fraction=cal_fraction,
                random_state=seed,
                estimator_factory=estimator_factory,
            )
            for q in QUARTILES:
                tq = tst[tst["quartile"] == q]
                if len(tq) < 3:
                    continue
                yp = apply_calibrator(p_b, m_b.predict_proba(tq[avail].fillna(med))[:, 1])
                pool_b[q][0].extend(tq[MORTALITY].values)
                pool_b[q][1].extend(yp)
        row: Dict[str, Any] = {"care": care, "sofa_mid": lo + bin_width / 2.0, "bin": f"{lo}-{hi - 1}", "n": len(bd)}
        for q in QUARTILES:
            a, lo_ci, hi_ci = pooled_auroc_ci(pool_b[q][0], pool_b[q][1], n_boot=n_boot, seed=seed)
            row[q] = a
            row[f"{q}_lo"] = lo_ci
            row[f"{q}_hi"] = hi_ci
        rows.append(row)
    return pd.DataFrame(rows)


def plot_mimic_figures(
    cohorts: Dict[str, pd.DataFrame],
    pooled_store: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]],
    cd_results: Dict[str, pd.DataFrame],
    tost_df: pd.DataFrame,
    fig_dir: str,
    ece_df: Optional[pd.DataFrame] = None,
    n_boot: int = 1000,
    seed: int = 42,
    tost_margin: float = 0.05,
) -> List[str]:
    """Generate publication-grade MIMIC-IV figures (300 DPI PNG + vector PDF)."""
    apply_publication_style()
    saved_all: List[str] = []

    def _delta_joint(care: str, sev: str, model: str, axis: str, group: str) -> Tuple[float, float, float]:
        yt_all: List[float] = []
        yp_all: List[float] = []
        mask: List[bool] = []
        groups = QUARTILES if axis == "quartile" else RACE_LABELS
        for g in groups:
            e = pooled_store.get((care, sev, model, axis, g))
            if e is None:
                continue
            yt_all.extend(e[0])
            yp_all.extend(e[1])
            mask.extend([g == group] * len(e[0]))
        if not yt_all:
            return float("nan"), float("nan"), float("nan")
        return bootstrap_delta_vs_cohort(mask, yt_all, yp_all, n_boot=n_boot, seed=seed)

    # 1. Delta-AUROC panels per care process and severity
    for care in cohorts:
        for sev in SEVERITY_LABELS:
            if not any((care, sev, MODEL_A, "quartile", q) in pooled_store for q in QUARTILES):
                continue
            specs = [
                (0, 0, "A", MODEL_A, "race", RACE_LABELS, RACE_COLOURS, "Conventional Model: Race"),
                (0, 1, "B", MODEL_A, "quartile", QUARTILES, Q_COLOURS, "Conventional Model: Care quartile"),
                (1, 0, "C", MODEL_B, "race", RACE_LABELS, RACE_COLOURS, "Reference Model: Race"),
                (1, 1, "D", MODEL_B, "quartile", QUARTILES, Q_COLOURS, "Reference Model: Care quartile"),
            ]
            fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), sharey=True)
            all_bounds: List[float] = []
            for r, c, letter, model, axis, groups, cols, title in specs:
                ax = axes[r, c]
                ds, los, his, labs, cc = [], [], [], [], []
                for g in groups:
                    d, lo, hi = _delta_joint(care, sev, model, axis, g)
                    if np.isnan(d):
                        continue
                    ds.append(d)
                    los.append(lo)
                    his.append(hi)
                    labs.append(g.replace("/Latino", ""))
                    cc.append(cols.get(g, "#555555"))
                all_bounds.extend([v for v in los + his if not np.isnan(v)])
                x = np.arange(len(labs))
                ax.axhspan(-tost_margin, tost_margin, color="#E8F5E9", alpha=0.65, zorder=0)
                ax.axhline(0.0, color="#222222", lw=1.1, zorder=1)
                ax.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999", zorder=0)
                if axis == "quartile" and len(x) >= 2:
                    ax.plot(x, ds, color="#333333", lw=1.4, alpha=0.65, zorder=2)
                for xi, di, lo_i, hi_i, col_i in zip(x, ds, los, his, cc):
                    ax.bar(xi, di, width=0.38, color=col_i, alpha=0.18, zorder=1)
                    ax.errorbar(
                        xi,
                        di,
                        yerr=[[max(0.0, di - lo_i)], [max(0.0, hi_i - di)]],
                        fmt="o",
                        color=col_i,
                        markersize=7.0,
                        capsize=4.0,
                        lw=2.0,
                        zorder=3,
                    )
                    y_lbl = (hi_i + 0.012) if di >= 0 else (lo_i - 0.012)
                    ax.text(
                        xi,
                        y_lbl,
                        f"\u0394{di:+.3f}",
                        ha="center",
                        va="bottom" if di >= 0 else "top",
                        fontsize=7.6,
                        fontweight="bold",
                        color=col_i,
                        zorder=4,
                    )
                ax.set_xticks(x)
                ax.set_xticklabels(labs, fontsize=9.5)
                if c == 0:
                    ax.set_ylabel("Subgroup AUROC minus cohort AUROC")
                ax.set_title(f"{letter}. {title}", loc="left", fontweight="bold")
            lim = max(0.14, max((abs(v) for v in all_bounds), default=0.14) + 0.03)
            axes[0, 0].set_ylim(-lim, lim)
            fig.suptitle(f"{care} | {sev} severity: delta-AUROC with +-0.05 equivalence band", fontweight="bold", y=1.01)
            fig.tight_layout()
            saved_all.extend(
                save_pub_figure(fig, fig_dir, f"mimic_delta_auroc_{care.lower()}_{sev.lower()}", dpi=300)
            )
            plt.close(fig)

    # 2. Clinical-Regime Decomposition across SOFA
    non_empty_cd = [(care, df) for care, df in cd_results.items() if not df.empty]
    if non_empty_cd:
        fig, axes = plt.subplots(1, len(non_empty_cd), figsize=(6.2 * len(non_empty_cd), 5.0), sharey=True)
        if len(non_empty_cd) == 1:
            axes = [axes]
        for idx, (ax, (care, df)) in enumerate(zip(axes, non_empty_cd)):
            letter = chr(ord("A") + idx)
            x = df["sofa_mid"].values
            for q, ls, mk in [("Q1", "-", "o"), ("Q4", "--", "s")]:
                col = Q_COLOURS[q]
                m = ~df[q].isna()
                ax.plot(
                    x[m],
                    df[q].values[m],
                    color=col,
                    ls=ls,
                    lw=2.2,
                    marker=mk,
                    ms=6,
                    label=f"{q} ({'most' if q == 'Q1' else 'least'} frequent care)",
                )
                ax.fill_between(x[m], df[f"{q}_lo"].values[m], df[f"{q}_hi"].values[m], alpha=0.14, color=col)
            for b in (6.5, 11.5):
                ax.axvline(b, color="#777777", ls=":", lw=1.1, alpha=0.8)
            for bx, blab in [(3.2, "Low\n(SOFA 0-6)"), (9.0, "Medium\n(SOFA 7-11)"), (14.5, "High\n(SOFA \u226512)")]:
                ax.text(bx, 0.91, blab, ha="center", va="top", fontsize=8.2, style="italic", color="#555555")
            ax.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
            ax.set_xlabel("SOFA score (bin midpoint)")
            if idx == 0:
                ax.set_ylabel("Reference model AUROC (95% CI)")
            ax.set_ylim(0.40, 0.95)
            ax.set_title(f"{letter}. {care}", loc="left", fontweight="bold")
            ax.legend(frameon=False, loc="lower left")
        fig.suptitle("Severity-regime sweep: Reference model Q1 vs Q4 across SOFA", fontweight="bold", y=1.02)
        fig.tight_layout()
        saved_all.extend(save_pub_figure(fig, fig_dir, "mimic_clinical_regime_decomposition", dpi=300))
        plt.close(fig)

    # 3. Calibration curves and ECE
    cares = list(cohorts.keys())
    if cares:
        fig, axes = plt.subplots(len(cares), len(SEVERITY_LABELS), figsize=(13.5, 4.1 * len(cares)), sharex=True, sharey=True)
        axes_arr = np.atleast_2d(axes)
        for ri, care in enumerate(cares):
            for ci, sev in enumerate(SEVERITY_LABELS):
                ax = axes_arr[ri, ci]
                ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
                for q in QUARTILES:
                    e = pooled_store.get((care, sev, MODEL_B, "quartile", q))
                    if e is None or len(e[0]) < 15:
                        continue
                    fp, mp = calibration_curve(e[0], e[1], n_bins=min(8, max(3, len(e[0]) // 8)), strategy="quantile")
                    ax.plot(mp, fp, marker="o", ms=4.8, lw=1.9, color=Q_COLOURS[q], label=q)
                ax.grid(True, linestyle=":", alpha=0.45, color="#999999")
                ax.set_title(f"{care}: SOFA {sev}", loc="left", fontweight="bold")
                if ri == len(cares) - 1:
                    ax.set_xlabel("Mean predicted probability")
                if ci == 0:
                    ax.set_ylabel("Observed mortality rate")
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1)
                if ri == 0 and ci == 0:
                    ax.legend(title="Quartile", frameon=False, loc="upper left")
        fig.suptitle("Reference model calibration curves (held-out Platt scaling)", fontweight="bold", y=1.01)
        fig.tight_layout()
        saved_all.extend(save_pub_figure(fig, fig_dir, "mimic_calibration", dpi=300))
        plt.close(fig)

    # 4. TOST equivalence summary figure (conventional model, low severity)
    if not tost_df.empty:
        sub_tost = tost_df[(tost_df["model"] == MODEL_A) & tost_df["diff"].notna()].head(12)
        if not sub_tost.empty:
            saved_all.extend(
                plot_tost_comparison(
                    sub_tost[["label", "axis", "diff", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi"]],
                    out_dir=fig_dir,
                    stem="mimic_tost_comparison",
                    margin=tost_margin,
                    formats=("png", "pdf"),
                )
            )

    # 5. Extended Data Figure 1 cohort descriptive figures (feature heatmaps,
    #    care-interval distributions with quartile cutoffs, counts & mortality)
    for care, df_care in cohorts.items():
        if df_care.empty:
            continue
        care_slug = care.lower()
        saved_all.extend(
            plot_cohort_feature_heatmaps(
                df_care,
                care=care,
                out_dir=fig_dir,
                stem=f"mimic_s1_feature_heatmaps_{care_slug}",
                formats=("png", "pdf"),
            )
        )
        saved_all.extend(
            plot_care_interval_distributions(
                df_care,
                care=care,
                out_dir=fig_dir,
                stem=f"mimic_s1_interval_dist_{care_slug}",
                log_x=(care_slug == "turning"),
                formats=("png", "pdf"),
            )
        )
        saved_all.extend(
            plot_cohort_counts_mortality_heatmaps(
                df_care,
                care=care,
                out_dir=fig_dir,
                stem=f"mimic_s1_counts_mortality_{care_slug}",
                formats=("png", "pdf"),
            )
        )

    # 6. Per-quartile Expected Calibration Error (ECE) bar + trend plots
    if ece_df is not None and not ece_df.empty:
        saved_all.extend(
            plot_ece_by_quartile(
                ece_df,
                out_dir=fig_dir,
                stem="mimic_ece_by_quartile",
                group_col="Care",
                stratum_col="Severity",
                quartile_col="Quartile",
                ece_col="ECE",
                title="MIMIC-IV: Expected Calibration Error (ECE) across care quartiles (held-out Platt)",
                formats=("png", "pdf"),
            )
        )

    return saved_all


def run_mimic_analysis(
    mouthcare_dir: str = "",
    turning_dir: str = "",
    out_dir: str = "outputs/mimic",
    excel_out: Optional[str] = None,
    first_stay: bool = True,
    within_era: bool = True,
    exclude_glucose: bool = True,
    seeds: Sequence[int] = (42,),
    cal_fraction: float = 0.15,
    n_folds: int = 5,
    n_boot: int = 2000,
    n_perm: int = 1000,
    tost_margin: float = 0.05,
    model_type: str = "xgboost",
    skip_cd_sweep: bool = False,
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> Dict[str, Any]:
    """Run the full MIMIC-IV audit pipeline and export tables and figures."""
    inputs: List[Tuple[str, str]] = []
    if mouthcare_dir:
        inputs.append(("Mouthcare", mouthcare_dir))
    if turning_dir:
        inputs.append(("Turning", turning_dir))
    if not inputs:
        raise ValueError("Provide at least one of --mouthcare-dir or --turning-dir.")

    os.makedirs(out_dir, exist_ok=True)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    feature_cols = get_feature_cols(exclude_glucose=exclude_glucose)
    cohorts: Dict[str, pd.DataFrame] = {}
    avail_feats: Dict[str, List[str]] = {}
    desc_frames: List[pd.DataFrame] = []

    pooled_all: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}
    iso_all: Dict[Tuple[Any, ...], Tuple[np.ndarray, np.ndarray]] = {}
    perfold_all: Dict[Tuple[Any, ...], np.ndarray] = {}
    cd_results: Dict[str, pd.DataFrame] = {}

    for care, folder in inputs:
        raw_df = load_mimic_folder(
            folder,
            first_stay_only=first_stay,
            lab_glucose=not exclude_glucose,
        )
        data, feats = assign_mimic_groups(raw_df, feature_cols=feature_cols, within_era=within_era)
        cohorts[care] = data
        avail_feats[care] = feats
        desc_frames.append(describe_mimic_cohort(data, care))

        pooled, iso, perfold = run_mimic_cv(
            data,
            feats,
            care=care,
            seeds=seeds,
            n_folds=n_folds,
            cal_fraction=cal_fraction,
            model_type=model_type,
            estimator_factory=estimator_factory,
        )
        pooled_all.update(pooled)
        iso_all.update(iso)
        perfold_all.update(perfold)

        if not skip_cd_sweep:
            cd_results[care] = run_mimic_cd_sweep(
                data,
                feats,
                care=care,
                n_folds=n_folds,
                n_boot=min(n_boot, 1000),
                cal_fraction=cal_fraction,
                seed=seeds[0],
                model_type=model_type,
                estimator_factory=estimator_factory,
            )
            if not cd_results[care].empty:
                cd_results[care].to_csv(os.path.join(out_dir, f"mimic_cd_sweep_{care.lower()}.csv"), index=False)

    desc_df = pd.concat(desc_frames, ignore_index=True) if desc_frames else pd.DataFrame()
    race_df, quartile_df, tost_df, ece_df = evaluate_mimic_configs(
        cohorts=cohorts,
        pooled_store=pooled_all,
        perfold_store=perfold_all,
        n_boot=n_boot,
        n_perm=n_perm,
        tost_margin=tost_margin,
        seed=seeds[0],
    )

    desc_df.to_csv(os.path.join(out_dir, "mimic_cohort_descriptives.csv"), index=False)
    race_df.to_csv(os.path.join(out_dir, "mimic_race_results.csv"), index=False)
    quartile_df.to_csv(os.path.join(out_dir, "mimic_quartile_results.csv"), index=False)
    tost_df.to_csv(os.path.join(out_dir, "mimic_tost_summary.csv"), index=False)
    ece_df.to_csv(os.path.join(out_dir, "mimic_ece_summary.csv"), index=False)

    excel_path = excel_out or os.path.join(out_dir, "mortality_results.xlsx")
    try:
        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            race_df.to_excel(writer, sheet_name="Race_Configs", index=False)
            quartile_df.to_excel(writer, sheet_name="Quartile_Configs", index=False)
            tost_df.to_excel(writer, sheet_name="TOST_Equivalence", index=False)
            ece_df.to_excel(writer, sheet_name="Calibration_ECE", index=False)
    except ImportError:
        excel_path = ""

    saved_figs = plot_mimic_figures(
        cohorts=cohorts,
        pooled_store=pooled_all,
        cd_results=cd_results,
        tost_df=tost_df,
        fig_dir=fig_dir,
        ece_df=ece_df,
        n_boot=min(n_boot, 1000),
        seed=seeds[0],
        tost_margin=tost_margin,
    )

    return {
        "cohorts": cohorts,
        "descriptives": desc_df,
        "race_results": race_df,
        "quartile_results": quartile_df,
        "tost_results": tost_df,
        "ece_results": ece_df,
        "cd_results": cd_results,
        "excel_path": excel_path,
        "figures": saved_figs,
        "out_dir": out_dir,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the MIMIC-IV care-process phenotype mortality model audit."
    )
    parser.add_argument(
        "--mouthcare-dir",
        default=os.environ.get("MOUTHCARE_DIR", ""),
        help="Path to local MIMIC-IV mouthcare extract folder (or MOUTHCARE_DIR env var).",
    )
    parser.add_argument(
        "--turning-dir",
        default=os.environ.get("TURNING_DIR", ""),
        help="Path to local MIMIC-IV turning extract folder (or TURNING_DIR env var).",
    )
    parser.add_argument(
        "--out-dir",
        default=os.environ.get("OUTPUT_FOLDER", "outputs/mimic"),
        help="Output directory for CSV/Excel summaries and figures.",
    )
    parser.add_argument(
        "--excel-out",
        default=os.environ.get("OUTPUT_EXCEL", ""),
        help="Optional explicit path for mortality_results.xlsx.",
    )

    stay_grp = parser.add_mutually_exclusive_group()
    stay_grp.add_argument("--first-stay", dest="first_stay", action="store_true", help="Keep first eligible ICU stay per patient (default).")
    stay_grp.add_argument("--all-stays", dest="first_stay", action="store_false", help="Retain repeat ICU stays (ablation).")
    parser.set_defaults(first_stay=True)

    era_grp = parser.add_mutually_exclusive_group()
    era_grp.add_argument("--within-era", dest="within_era", action="store_true", help="Assign quartiles within anchor_year_group when present (default).")
    era_grp.add_argument("--across-stratum", dest="within_era", action="store_false", help="Assign quartiles across the entire SOFA stratum.")
    parser.set_defaults(within_era=True)

    glu_grp = parser.add_mutually_exclusive_group()
    glu_grp.add_argument("--exclude-glucose", dest="exclude_glucose", action="store_true", help="Use 35 primary physiology predictors (default).")
    glu_grp.add_argument("--include-glucose", dest="exclude_glucose", action="store_false", help="Use 37 predictors including glucose_min/max.")
    parser.set_defaults(exclude_glucose=True)

    parser.add_argument(
        "--seeds",
        default="1",
        help="Number of CV seeds (e.g., 20) or comma-separated list (e.g., 42,43).",
    )
    parser.add_argument("--cal-fraction", type=float, default=0.15, help="Pre-fit stratified holdout fraction for Platt/isotonic calibration.")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of stratified CV folds.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples for CIs and TOST.")
    parser.add_argument("--n-perm", type=int, default=1000, help="Permutations for Jonckheere-Terpstra tests.")
    parser.add_argument("--tost-margin", type=float, default=0.05, help="TOST equivalence margin in AUROC units.")
    parser.add_argument(
        "--model",
        choices=["xgboost", "logistic"],
        default="xgboost",
        help="Base binary classifier ('xgboost' for primary runs; 'logistic' for sensitivity or sklearn-only CI).",
    )
    parser.add_argument("--skip-cd-sweep", action="store_true", help="Skip the SOFA Clinical-Regime Decomposition sweep.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    seeds = parse_seed_spec(args.seeds)
    results = run_mimic_analysis(
        mouthcare_dir=args.mouthcare_dir,
        turning_dir=args.turning_dir,
        out_dir=args.out_dir,
        excel_out=args.excel_out or None,
        first_stay=args.first_stay,
        within_era=args.within_era,
        exclude_glucose=args.exclude_glucose,
        seeds=seeds,
        cal_fraction=args.cal_fraction,
        n_folds=args.n_folds,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        tost_margin=args.tost_margin,
        model_type=args.model,
        skip_cd_sweep=args.skip_cd_sweep,
    )
    print(f"MIMIC-IV analysis complete. Outputs written to: {results['out_dir']}")
    print(f"  Figures saved: {len(results['figures'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
