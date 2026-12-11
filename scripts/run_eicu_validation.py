#!/usr/bin/env python3
"""Standalone CLI pipeline for eICU-CRD external validation mortality audits.

Implements flexible CSV loading (feats_*.csv or *_combined.csv), first-stay
deduplication, APACHE IVa windowing with within-hospital or across-band
deterministic quartiles, Clinical-Regime Decomposition sweep, multi-seed CV
with pre-fit held-out Platt and isotonic calibration, four-configuration
evaluation (DeLong, Phipson-Smyth JT, TOST equivalence), CSV exports, and
300 DPI PNG + PDF figure exports.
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
from scipy import stats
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
    MODEL_COLOURS,
    Q_COLOURS,
    apply_publication_style,
    plot_ece_by_quartile,
    plot_tost_comparison,
    save_pub_figure,
)

MORTALITY = "hospital_expire_flag"
FREQ_COL = "average_item_interval"
RACE_LABELS: List[str] = ["White", "Black", "Hispanic/Latino", "Asian"]

APS_PRIMARY: List[str] = [
    "aps_eyes",
    "aps_motor",
    "aps_verbal",
    "aps_urine",
    "aps_wbc",
    "aps_temperature",
    "aps_respiratoryrate",
    "aps_sodium",
    "aps_heartrate",
    "aps_meanbp",
    "aps_ph",
    "aps_hematocrit",
    "aps_creatinine",
    "aps_albumin",
    "aps_pao2",
    "aps_pco2",
    "aps_bun",
    "aps_glucose",
    "aps_bilirubin",
    "aps_fio2",
]

PHENOTYPES: Dict[str, Tuple[str, str]] = {
    "Glucose": ("feats_glucose.csv", "glucose_combined.csv"),
    "Pain": ("feats_pain.csv", "pain_combined.csv"),
}
WINDOWS: Dict[str, Tuple[int, int]] = {"Glucose": (50, 125), "Pain": (50, 95)}


def map_eicu_race(ethnicity: Any) -> str:
    """Map eICU ethnicity strings to the four harmonized demographic groups."""
    text = str(ethnicity).lower()
    if "caucasian" in text or "white" in text:
        return "White"
    if "african" in text or "black" in text:
        return "Black"
    if "hispanic" in text or "latino" in text:
        return "Hispanic/Latino"
    if "asian" in text:
        return "Asian"
    return "Other"


def resolve_eicu_csv(eicu_dir: str, candidates: Sequence[str]) -> Optional[str]:
    """Return the first existing candidate CSV path in eicu_dir, or None."""
    if not eicu_dir or not os.path.exists(eicu_dir):
        return None
    for fname in candidates:
        path = os.path.join(eicu_dir, fname)
        if os.path.exists(path):
            return path
    return None


def load_eicu_csv(path: str, first_stay_only: bool = True) -> pd.DataFrame:
    """Load an eICU phenotype CSV, normalize mortality/race/sentinel values, and deduplicate."""
    df = pd.read_csv(path)
    if MORTALITY not in df.columns and "hospitaldischargestatus" in df.columns:
        df[MORTALITY] = (
            df["hospitaldischargestatus"].astype(str).str.lower().isin({"expired", "1", "true"})
        ).astype(int)
    df[MORTALITY] = pd.to_numeric(df[MORTALITY], errors="coerce")
    df = df.dropna(subset=[MORTALITY]).copy()
    df[MORTALITY] = df[MORTALITY].astype(int)

    if first_stay_only and "uniquepid" in df.columns:
        if "stay_rank" in df.columns:
            df = (
                df.sort_values(["uniquepid", "stay_rank"])
                .drop_duplicates("uniquepid", keep="first")
                .reset_index(drop=True)
            )
        else:
            time_col = "hospitaladmitoffset" if "hospitaladmitoffset" in df.columns else None
            stay_col = "patientunitstayid" if "patientunitstayid" in df.columns else df.columns[0]
            df = deduplicate_first_stay(df, subject_col="uniquepid", time_col=time_col, stay_col=stay_col)

    if "ethnicity" in df.columns:
        df["race"] = df["ethnicity"].map(map_eicu_race)
    else:
        df["race"] = "Other"

    for col in APS_PRIMARY:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df.loc[df[col] < 0, col] = np.nan

    return df.reset_index(drop=True)


def load_eicu_phenotype(
    eicu_dir: str,
    care: str,
    first_stay_only: bool = True,
    exposure: str = "stay",
) -> Tuple[Optional[pd.DataFrame], str]:
    """Load one eICU phenotype from either the 4-CSV sql/eicu_extraction.sql layout (hours)
    or a legacy single-CSV extract (feats_*.csv / *_combined.csv).

    Returns (dataframe_or_None, detected_interval_unit).
    """
    slug = care.lower()
    cohort_path = os.path.join(eicu_dir, "eicu_cohort.csv")
    daily_path = os.path.join(eicu_dir, f"eicu_{slug}_daily.csv")
    if os.path.exists(cohort_path) and os.path.exists(daily_path):
        co = pd.read_csv(cohort_path)
        ev_full = pd.read_csv(daily_path)
        if exposure == "day1":
            ev = ev_full[ev_full["day"] == 1].copy()
        elif exposure == "stay":
            ev = ev_full.copy()
        else:
            raise ValueError(f"Unknown eICU exposure window: {exposure!r}")
        ev["interval"] = 24.0 / ev["n_events"]
        agg = (
            ev.groupby("patientunitstayid")
            .agg(
                average_item_interval=("interval", "mean"),
                item_volume=("n_events", "sum"),
                icu_days_with_events=("day", "count"),
            )
            .reset_index()
        )
        has_any = ev_full["patientunitstayid"].unique()
        d = co[co["patientunitstayid"].isin(has_any)].copy()
        if first_stay_only and "uniquepid" in d.columns:
            sort_cols = (
                ["uniquepid", "stay_rank"]
                if "stay_rank" in d.columns
                else ["uniquepid", "patientunitstayid"]
            )
            d = d.sort_values(sort_cols).drop_duplicates("uniquepid", keep="first")
        d = d.merge(agg, on="patientunitstayid", how="left")
        ins_path = os.path.join(eicu_dir, "eicu_insulin.csv")
        if os.path.exists(ins_path):
            ins = pd.read_csv(ins_path)
            d["insulin_infusion"] = d["patientunitstayid"].isin(ins["patientunitstayid"]).astype(int)
        else:
            d["insulin_infusion"] = 0
        if {"intubated", "vent"}.issubset(d.columns):
            d["mechanically_ventilated"] = (
                d[["intubated", "vent"]].fillna(0).max(axis=1) > 0
            ).astype(int)
        if MORTALITY not in d.columns and "hospitaldischargestatus" in d.columns:
            d[MORTALITY] = (
                d["hospitaldischargestatus"].astype(str).str.lower().isin({"expired", "1", "true"})
            ).astype(int)
        d[MORTALITY] = pd.to_numeric(d[MORTALITY], errors="coerce")
        d = d.dropna(subset=[MORTALITY]).copy()
        d[MORTALITY] = d[MORTALITY].astype(int)
        if "hospitaldischargeoffset" in d.columns:
            d["hours_to_death"] = np.where(d[MORTALITY] == 1, d["hospitaldischargeoffset"] / 60.0, np.nan)
        d["race"] = d["ethnicity"].map(map_eicu_race) if "ethnicity" in d.columns else "Other"
        for col in APS_PRIMARY:
            if col in d.columns:
                d[col] = pd.to_numeric(d[col], errors="coerce")
                d.loc[d[col] < 0, col] = np.nan
        return d.reset_index(drop=True), "hours"

    candidates = PHENOTYPES.get(care, ())
    csv_path = resolve_eicu_csv(eicu_dir, candidates)
    if csv_path is None:
        return None, "minutes"
    return load_eicu_csv(csv_path, first_stay_only=first_stay_only), "minutes"


def prep_eicu_window(
    df: pd.DataFrame,
    lo: int,
    hi: int,
    sev_col: str = "apache_iva",
    band_width: int = 10,
    within_hospital: bool = True,
) -> pd.DataFrame:
    """Filter to an APACHE IVa window and assign deterministic care-frequency quartiles."""
    d = df.dropna(subset=[sev_col, FREQ_COL]).copy()
    d[sev_col] = pd.to_numeric(d[sev_col], errors="coerce")
    d = d[(d[sev_col] >= lo) & (d[sev_col] < hi)].copy()
    d["_band"] = ((d[sev_col] - lo) // band_width).astype(int)
    group_cols = ["_band", "hospitalid"] if (within_hospital and "hospitalid" in d.columns) else ["_band"]
    id_col = "patientunitstayid" if "patientunitstayid" in d.columns else d.columns[0]
    d = assign_care_quartiles(d, freq_col=FREQ_COL, group_cols=group_cols, id_col=id_col, min_group_size=8)
    d = d.dropna(subset=["quartile"]).copy()
    d["quartile"] = d["quartile"].astype(str)
    return d.drop(columns="_band").reset_index(drop=True)


def describe_eicu_cohort(
    care: str,
    d_win: pd.DataFrame,
    interval_unit: str = "minutes",
) -> pd.DataFrame:
    """Summarize eICU window counts, APACHE IVa balance, and interval hours per quartile."""
    divisor = 60.0 if interval_unit == "minutes" else 1.0
    apache_grps = [
        pd.to_numeric(d_win[d_win["quartile"] == q]["apache_iva"], errors="coerce").dropna().values
        for q in QUARTILES
    ]
    apache_grps = [g for g in apache_grps if len(g) > 0]
    if len(apache_grps) < 2:
        kw_p = float("nan")
    elif len(np.unique(np.concatenate(apache_grps))) < 2:
        kw_p = 1.0
    else:
        kw_p = float(stats.kruskal(*apache_grps).pvalue)
    rows: List[Dict[str, Any]] = []
    for q in QUARTILES:
        dq = d_win[d_win["quartile"] == q]
        if dq.empty:
            continue
        rows.append(
            {
                "Phenotype": care,
                "Quartile": q,
                "N": int(len(dq)),
                "Deaths": int(dq[MORTALITY].sum()),
                "Mortality_pct": round(float(dq[MORTALITY].mean() * 100.0), 1),
                "Mean_APACHE": round(float(pd.to_numeric(dq["apache_iva"], errors="coerce").mean()), 2),
                "Mean_interval_h": round(float(dq[FREQ_COL].mean() / divisor), 3),
                "APACHE_KW_P": round(kw_p, 4) if not np.isnan(kw_p) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _run_axis_cv(
    df: pd.DataFrame,
    model_kind: str,
    feature_cols: Sequence[str],
    group_col: str,
    groups: Sequence[str],
    seeds: Sequence[int],
    n_folds: int = 5,
    cal_fraction: float = 0.15,
    n_boot: int = 2000,
    min_group_n: int = 5,
    min_group_deaths: int = 1,
    model_type: str = "xgboost",
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> Dict[str, Any]:
    """Multi-seed stratified CV with pre-fit held-out Platt and isotonic calibration."""
    d = df.reset_index(drop=True).copy()
    avail = [c for c in feature_cols if c in d.columns]
    n = len(d)
    oof_platt = np.zeros(n, dtype=float)
    oof_iso = np.zeros(n, dtype=float)
    oof_cnt = np.zeros(n, dtype=int)
    perfold: Dict[str, List[float]] = {g: [] for g in groups}

    for seed in seeds:
        strat = d["quartile"].astype(str) + "_" + d[MORTALITY].astype(str)
        if strat.value_counts().min() < n_folds:
            strat = d[MORTALITY].astype(str)
        if strat.value_counts().min() < n_folds:
            continue
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for tr, te in skf.split(d, strat):
            trf = d.iloc[tr]
            tef = d.iloc[te]
            train_df = trf if model_kind == "A" else trf[trf["quartile"] == "Q1"]
            if train_df[MORTALITY].nunique() < 2 or len(train_df) < 20:
                continue
            med = train_df[avail].median()
            model, platt, iso = fit_calibrated_classifier(
                train_df[avail].fillna(med),
                train_df[MORTALITY],
                model_type=model_type,
                cal_fraction=cal_fraction,
                random_state=seed,
                estimator_factory=estimator_factory,
            )
            raw_te = model.predict_proba(tef[avail].fillna(med))[:, 1]
            pr_platt = apply_calibrator(platt, raw_te)
            pr_iso = apply_calibrator(iso, raw_te)
            oof_platt[te] += pr_platt
            oof_iso[te] += pr_iso
            oof_cnt[te] += 1

            for g in groups:
                gmask = (tef[group_col] == g).to_numpy()
                yt_g = tef[MORTALITY].to_numpy()[gmask]
                if len(yt_g) >= 5 and len(np.unique(yt_g)) >= 2:
                    perfold[g].append(float(roc_auc_score(yt_g, pr_platt[gmask])))

    valid = oof_cnt > 0
    avg_platt = np.zeros(n, dtype=float)
    avg_iso = np.zeros(n, dtype=float)
    if valid.any():
        avg_platt[valid] = oof_platt[valid] / oof_cnt[valid]
        avg_iso[valid] = oof_iso[valid] / oof_cnt[valid]

    y_all = d[MORTALITY].to_numpy(dtype=float)
    pool: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    pool_iso: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    kept_groups: List[str] = []
    for g in groups:
        m = valid & (d[group_col] == g).to_numpy()
        if (
            int(m.sum()) >= min_group_n
            and int(np.sum(y_all[m])) >= min_group_deaths
            and len(np.unique(y_all[m])) >= 2
        ):
            pool[g] = (y_all[m], avg_platt[m])
            pool_iso[g] = (y_all[m], avg_iso[m])
            kept_groups.append(g)

    aucs = {g: pooled_auroc_ci(*pool[g], n_boot=n_boot, seed=seeds[0]) for g in kept_groups}
    base_auc = float(roc_auc_score(y_all[valid], avg_platt[valid])) if (valid.any() and len(np.unique(y_all[valid])) >= 2) else float("nan")
    return {
        "aucs": aucs,
        "perfold": perfold,
        "pool": pool,
        "pool_iso": pool_iso,
        "groups": kept_groups,
        "base_auc": base_auc,
    }


def run_eicu_cd_sweep(
    df: pd.DataFrame,
    care: str,
    feature_cols: Sequence[str],
    width: int = 25,
    step: int = 10,
    lo0: int = 40,
    hi0: int = 160,
    min_n: int = 80,
    min_events: int = 12,
    n_folds: int = 5,
    cal_fraction: float = 0.15,
    n_perm: int = 500,
    seed: int = 42,
    model_type: str = "xgboost",
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> pd.DataFrame:
    """Clinical-Regime Decomposition sweep of Reference model Q1 vs Q4 across APACHE IVa."""
    avail = [c for c in feature_cols if c in df.columns]
    d = df.dropna(subset=["apache_iva", FREQ_COL]).copy()
    d["apache_iva"] = pd.to_numeric(d["apache_iva"], errors="coerce")
    id_col = "patientunitstayid" if "patientunitstayid" in d.columns else d.columns[0]
    rows: List[Dict[str, Any]] = []

    for lo in range(lo0, hi0 - width + 1, step):
        hi = lo + width
        b = d[(d["apache_iva"] >= lo) & (d["apache_iva"] < hi)].copy()
        if len(b) < min_n or int(b[MORTALITY].sum()) < min_events:
            continue
        b["_all"] = 1
        b = assign_care_quartiles(b, freq_col=FREQ_COL, group_cols=["_all"], id_col=id_col, min_group_size=8)
        b = b.dropna(subset=["quartile"]).drop(columns="_all").reset_index(drop=True)
        strat = b["quartile"].astype(str) + "_" + b[MORTALITY].astype(str)
        if strat.value_counts().min() < n_folds:
            strat = b[MORTALITY].astype(str)
        if strat.value_counts().min() < n_folds:
            continue
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        pool: Dict[str, Tuple[List[float], List[float]]] = {q: ([], []) for q in QUARTILES}
        perfold: Dict[str, List[float]] = {q: [] for q in QUARTILES}
        for tr, te in skf.split(b, strat):
            trf, tef = b.iloc[tr], b.iloc[te]
            q1 = trf[trf["quartile"] == "Q1"]
            if len(q1) < 16 or q1[MORTALITY].nunique() < 2:
                continue
            med = q1[avail].median()
            m, pl, _ = fit_calibrated_classifier(
                q1[avail].fillna(med),
                q1[MORTALITY],
                model_type=model_type,
                cal_fraction=cal_fraction,
                random_state=seed,
                estimator_factory=estimator_factory,
            )
            for q in QUARTILES:
                tq = tef[tef["quartile"] == q]
                if len(tq) < 3 or tq[MORTALITY].nunique() < 2:
                    continue
                pr = apply_calibrator(pl, m.predict_proba(tq[avail].fillna(med))[:, 1])
                pool[q][0].extend(tq[MORTALITY].values)
                pool[q][1].extend(pr)
                perfold[q].append(float(roc_auc_score(tq[MORTALITY].values, pr)))
        aucs = {
            q: (float(roc_auc_score(pool[q][0], pool[q][1])) if len(np.unique(pool[q][0])) > 1 else float("nan"))
            for q in QUARTILES
        }
        gap = aucs["Q1"] - aucs["Q4"]
        rho = float(stats.spearmanr([1, 2, 3, 4], [aucs[q] for q in QUARTILES]).correlation)
        _, djt = directional_jt([perfold[q] for q in QUARTILES], n_perm=n_perm, seed=seed)
        rows.append(
            {
                "phenotype": care,
                "lo": lo,
                "hi": hi,
                "mid": lo + width / 2.0,
                "n": int(len(b)),
                "Q1": aucs["Q1"],
                "Q4": aucs["Q4"],
                "gap": gap,
                "rho": rho,
                "dirJT": djt,
            }
        )
    return pd.DataFrame(rows)


def run_eicu_four_config(
    care: str,
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    lo: int,
    hi: int,
    within_hospital: bool = True,
    seeds: Sequence[int] = (42,),
    n_folds: int = 5,
    cal_fraction: float = 0.15,
    n_boot: int = 2000,
    min_race_n: int = 40,
    min_race_deaths: int = 10,
    model_type: str = "xgboost",
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> Dict[str, Any]:
    """Run all four audit configurations (race and care quartile x conventional and reference)."""
    d_win = prep_eicu_window(df, lo, hi, within_hospital=within_hospital)

    d_full = df.dropna(subset=["apache_iva", FREQ_COL]).copy()
    d_full["apache_iva"] = pd.to_numeric(d_full["apache_iva"], errors="coerce")
    d_full["_all"] = 1
    id_col = "patientunitstayid" if "patientunitstayid" in d_full.columns else d_full.columns[0]
    d_full = assign_care_quartiles(d_full, freq_col=FREQ_COL, group_cols=["_all"], id_col=id_col, min_group_size=8)
    d_full = d_full.dropna(subset=["quartile"]).drop(columns="_all").reset_index(drop=True)
    drace = d_full[d_full["race"] != "Other"].copy()

    c2 = _run_axis_cv(
        d_win,
        "A",
        feature_cols,
        group_col="quartile",
        groups=QUARTILES,
        seeds=seeds,
        n_folds=n_folds,
        cal_fraction=cal_fraction,
        n_boot=n_boot,
        model_type=model_type,
        estimator_factory=estimator_factory,
    )
    c3 = _run_axis_cv(
        d_win,
        "B",
        feature_cols,
        group_col="quartile",
        groups=QUARTILES,
        seeds=seeds,
        n_folds=n_folds,
        cal_fraction=cal_fraction,
        n_boot=n_boot,
        model_type=model_type,
        estimator_factory=estimator_factory,
    )
    c1 = _run_axis_cv(
        drace,
        "A",
        feature_cols,
        group_col="race",
        groups=RACE_LABELS,
        seeds=seeds,
        n_folds=n_folds,
        cal_fraction=cal_fraction,
        n_boot=min(n_boot, 1000),
        min_group_n=min_race_n,
        min_group_deaths=min_race_deaths,
        model_type=model_type,
        estimator_factory=estimator_factory,
    )
    c4 = _run_axis_cv(
        drace,
        "B",
        feature_cols,
        group_col="race",
        groups=RACE_LABELS,
        seeds=seeds,
        n_folds=n_folds,
        cal_fraction=cal_fraction,
        n_boot=min(n_boot, 1000),
        min_group_n=min_race_n,
        min_group_deaths=min_race_deaths,
        model_type=model_type,
        estimator_factory=estimator_factory,
    )
    return {"d_win": d_win, "c1": c1, "c2": c2, "c3": c3, "c4": c4}


def summarize_eicu_results(
    all_res: Dict[str, Dict[str, Any]],
    n_boot: int = 1000,
    n_perm: int = 1000,
    tost_margin: float = 0.05,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build four-configuration summary, TOST equivalence, and calibration ECE tables."""
    summary_rows: List[Dict[str, Any]] = []
    tost_rows: List[Dict[str, Any]] = []
    ece_rows: List[Dict[str, Any]] = []

    for care, res in all_res.items():
        for cfg_name, key, axis, keys, ordered in [
            ("C1", "c1", "Demographic", RACE_LABELS, False),
            ("C2", "c2", "Care", QUARTILES, True),
            ("C3", "c3", "Care", QUARTILES, True),
            ("C4", "c4", "Demographic", RACE_LABELS, False),
        ]:
            cfg = res[key]
            est = [k for k in keys if k in cfg["aucs"]]
            aucs_str = "; ".join(
                f"{k.split('/')[0]} {cfg['aucs'][k][0]:.3f} ({cfg['aucs'][k][1]:.3f}-{cfg['aucs'][k][2]:.3f})"
                for k in est
            )
            pairs = list(combinations(est, 2))
            nsig = 0
            tost_eq = 0
            for a, b in pairs:
                ya, pa = cfg["pool"][a]
                yb, pb = cfg["pool"][b]
                _, _, _, p = delong_independent(ya, pa, yb, pb)
                if not np.isnan(p) and p * max(len(pairs), 1) < 0.05:
                    nsig += 1
                tost = bootstrap_auroc_diff_and_tost(
                    ya, pa, yb, pb, margin=tost_margin, n_boot=min(n_boot, 1000), seed=seed
                )
                if tost["equivalent"]:
                    tost_eq += 1
                if (axis == "Demographic") or (a == "Q1" and b == "Q4"):
                    tost_rows.append(
                        {
                            "phenotype": care,
                            "config": cfg_name,
                            "axis": axis,
                            "label": f"{care} {cfg_name} ({a} - {b})",
                            "group_a": a,
                            "group_b": b,
                            **tost,
                        }
                    )
            _, pmax = perm_max_jt([cfg["perfold"].get(k, []) for k in est], n_perm=n_perm, seed=seed)
            row: Dict[str, Any] = {
                "phenotype": care,
                "config": cfg_name,
                "axis": axis,
                "aucs": aucs_str,
                "DeLong_sig": f"{nsig}/{len(pairs)}",
                "TOST_eq": f"{tost_eq}/{len(pairs)}",
                "permJT": round(pmax, 4) if not np.isnan(pmax) else np.nan,
            }
            if ordered and len(est) >= 3:
                means = [cfg["aucs"][k][0] for k in est]
                rho = float(stats.spearmanr(range(len(means)), means).correlation)
                _, djt = directional_jt([cfg["perfold"].get(k, []) for k in est], n_perm=n_perm, seed=seed)
                row["dirJT"] = round(djt, 4) if not np.isnan(djt) else np.nan
                row["rho"] = round(rho, 2) if not np.isnan(rho) else np.nan
                row["Q1_Q4"] = round(means[0] - means[-1], 3)
            summary_rows.append(row)

        # Reference model calibration ECE (Platt and Isotonic)
        c3 = res["c3"]
        for q in QUARTILES:
            if q not in c3["pool"]:
                continue
            yt, yp_platt = c3["pool"][q]
            _, yp_iso = c3["pool_iso"][q]
            ece_p = compute_ece(yt, yp_platt, n_bins=10, strategy="uniform")
            ece_i = compute_ece(yt, yp_iso, n_bins=10, strategy="uniform")
            ece_rows.append(
                {
                    "phenotype": care,
                    "quartile": q,
                    "n": int(len(yt)),
                    "obs_mortality": round(float(np.mean(yt)), 4),
                    "pred_mortality_platt": round(float(np.mean(yp_platt)), 4),
                    "ece_platt": round(float(ece_p), 4) if not np.isnan(ece_p) else np.nan,
                    "ece_isotonic": round(float(ece_i), 4) if not np.isnan(ece_i) else np.nan,
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(tost_rows), pd.DataFrame(ece_rows)


def _plot_err(
    ax: plt.Axes,
    xs: np.ndarray,
    cfg: Dict[str, Any],
    keys: Sequence[str],
    color: str,
    marker: str,
    label: str,
    connect: bool = True,
    offset: float = 0.0,
    filled: bool = True,
) -> None:
    m = np.array([cfg["aucs"][k][0] if k in cfg["aucs"] else np.nan for k in keys], dtype=float)
    lo = np.array([cfg["aucs"][k][1] if k in cfg["aucs"] else np.nan for k in keys], dtype=float)
    hi = np.array([cfg["aucs"][k][2] if k in cfg["aucs"] else np.nan for k in keys], dtype=float)
    valid = ~np.isnan(m)
    if not valid.any():
        return
    ax.errorbar(
        np.asarray(xs, dtype=float)[valid] + offset,
        m[valid],
        yerr=[np.maximum(0.0, (m - lo)[valid]), np.maximum(0.0, (hi - m)[valid])],
        fmt=marker if not connect else f"-{marker}",
        color=color,
        markerfacecolor=color if filled else "white",
        markeredgewidth=1.5,
        lw=2.0 if connect else 0.0,
        elinewidth=1.7,
        ms=6.5,
        capsize=3.5,
        label=label,
    )


def plot_eicu_figures(
    all_res: Dict[str, Dict[str, Any]],
    cd_results: Dict[str, pd.DataFrame],
    tost_df: pd.DataFrame,
    fig_dir: str,
    ece_df: Optional[pd.DataFrame] = None,
    tost_margin: float = 0.05,
) -> List[str]:
    """Generate publication-grade eICU-CRD figures (300 DPI PNG + vector PDF)."""
    apply_publication_style()
    saved_all: List[str] = []
    a_col = MODEL_COLOURS["Conventional"]
    b_col = MODEL_COLOURS["Reference"]

    for care, res in all_res.items():
        # 1. CD sweep plot
        cd_df = cd_results.get(care, pd.DataFrame())
        if not cd_df.empty:
            fig, ax = plt.subplots(figsize=(7.6, 4.8))
            ax.plot(cd_df["mid"], cd_df["Q1"], "-o", color=Q_COLOURS["Q1"], lw=2.2, ms=6, label="Q1 (most frequent care)")
            ax.plot(cd_df["mid"], cd_df["Q4"], "--s", color=Q_COLOURS["Q4"], lw=2.2, ms=6, label="Q4 (least frequent care)")
            ax.fill_between(
                cd_df["mid"],
                cd_df["Q1"],
                cd_df["Q4"],
                where=(cd_df["Q1"] >= cd_df["Q4"]),
                alpha=0.14,
                color=Q_COLOURS["Q1"],
            )
            lo, hi = WINDOWS[care]
            ax.axvspan(lo, hi, alpha=0.08, color="#2E7D32", label=f"Analysis window ({lo}-{hi})")
            ax.axhline(0.5, color="#888888", ls=":", lw=1.0)
            ax.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
            ax.set_xlabel("APACHE IVa (window midpoint)")
            ax.set_ylabel("Reference model AUROC")
            ax.set_title(f"{care}: severity-regime sweep", loc="left", fontweight="bold")
            ax.legend(frameon=False, loc="best")
            fig.tight_layout()
            saved_all.extend(save_pub_figure(fig, fig_dir, f"eicu_cd_sweep_{care.lower()}", dpi=300))
            plt.close(fig)

        # 2. Four-configuration plot
        c1, c2, c3, c4 = res["c1"], res["c2"], res["c3"], res["c4"]
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
        x = np.arange(4)
        _plot_err(ax_l, x, c2, QUARTILES, a_col, "o", "Conventional model (all quartiles)", connect=True, offset=-0.06, filled=False)
        _plot_err(ax_l, x, c3, QUARTILES, b_col, "o", "Reference model (Q1 only)", connect=True, offset=0.06, filled=True)
        ax_l.axhline(0.5, color="#888888", ls=":", lw=1.0)
        ax_l.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
        ax_l.set_xticks(x)
        ax_l.set_xticklabels(QUARTILES)
        ax_l.set_xlabel("Care quartile (Q1 most frequent -> Q4 least frequent)")
        ax_l.set_ylabel("AUROC (95% bootstrap CI)")
        ax_l.set_title("A. Care-process quartile axis", loc="left", fontweight="bold")
        ax_l.legend(frameon=False, loc="lower left")

        present = [g for g in RACE_LABELS if (g in c1["aucs"]) or (g in c4["aucs"])]
        xr = np.arange(len(present))
        if present:
            _plot_err(ax_r, xr, c1, present, a_col, "o", "Conventional model (all quartiles)", connect=False, offset=-0.09, filled=False)
            _plot_err(ax_r, xr, c4, present, b_col, "o", "Reference model (Q1 only)", connect=False, offset=0.09, filled=True)
        ax_r.axhline(0.5, color="#888888", ls=":", lw=1.0)
        ax_r.yaxis.grid(True, linestyle=":", alpha=0.45, color="#999999")
        ax_r.set_xticks(xr)
        ax_r.set_xticklabels([p.replace("/Latino", "") for p in present])
        ax_r.set_xlabel("Race / ethnicity group")
        ax_r.set_title("B. Demographic (race) axis", loc="left", fontweight="bold")
        ax_r.legend(frameon=False, loc="lower left")

        ax_l.set_ylim(0.40, 0.95)
        lo, hi = WINDOWS[care]
        fig.suptitle(f"{care}: APACHE IVa [{lo}, {hi}) (eICU-CRD)", fontweight="bold", y=1.02)
        fig.tight_layout()
        saved_all.extend(save_pub_figure(fig, fig_dir, f"eicu_four_config_{care.lower()}", dpi=300))
        plt.close(fig)

        # 3. Calibration curve
        fig, ax = plt.subplots(figsize=(6.2, 5.8))
        ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.65, label="Perfect calibration")
        for q in QUARTILES:
            if q not in c3["pool"] or len(c3["pool"][q][0]) < 15:
                continue
            yt, yp = c3["pool"][q]
            fp, mp = calibration_curve(yt, yp, n_bins=min(8, max(3, len(yt) // 8)), strategy="quantile")
            ece = compute_ece(yt, yp, n_bins=10, strategy="uniform")
            ax.plot(mp, fp, "-o", color=Q_COLOURS[q], lw=2.0, ms=5.5, label=f"{q} (ECE={ece:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(True, linestyle=":", alpha=0.45, color="#999999")
        ax.set_xlabel("Mean predicted mortality")
        ax.set_ylabel("Observed mortality")
        ax.set_title(f"{care}: Reference model calibration (held-out Platt)", loc="left", fontweight="bold")
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        saved_all.extend(save_pub_figure(fig, fig_dir, f"eicu_calibration_{care.lower()}", dpi=300))
        plt.close(fig)

    # 4. TOST comparison plot
    if not tost_df.empty:
        sub_tost = tost_df[tost_df["config"].isin(["C1", "C2"]) & tost_df["diff"].notna()].head(12)
        if not sub_tost.empty:
            saved_all.extend(
                plot_tost_comparison(
                    sub_tost[["label", "axis", "diff", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi"]],
                    out_dir=fig_dir,
                    stem="eicu_tost_comparison",
                    margin=tost_margin,
                    formats=("png", "pdf"),
                )
            )

    # 5. Per-quartile Expected Calibration Error (ECE) bar + trend plots
    if ece_df is not None and not ece_df.empty:
        saved_all.extend(
            plot_ece_by_quartile(
                ece_df,
                out_dir=fig_dir,
                stem="eicu_ece_by_quartile",
                group_col="phenotype",
                stratum_col=None,
                quartile_col="quartile",
                ece_col="ece_platt",
                title="eICU-CRD: Expected Calibration Error (ECE) across care quartiles (held-out Platt)",
                formats=("png", "pdf"),
            )
        )

    return saved_all


def run_eicu_validation(
    eicu_dir: str,
    out_dir: str = "outputs/eicu",
    first_stay: bool = True,
    within_hospital: bool = True,
    interval_unit: str = "minutes",
    seeds: Sequence[int] = (42,),
    cal_fraction: float = 0.15,
    n_folds: int = 5,
    n_boot: int = 2000,
    n_perm: int = 1000,
    tost_margin: float = 0.05,
    min_race_n: int = 40,
    min_race_deaths: int = 10,
    model_type: str = "xgboost",
    skip_cd_sweep: bool = False,
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> Dict[str, Any]:
    """Run the full eICU-CRD external validation pipeline and export tables and figures."""
    if not eicu_dir or not os.path.exists(eicu_dir):
        raise FileNotFoundError(
            f"eICU CSV directory not found: {eicu_dir!r}. Pass --eicu-dir or set EICU_DATA_DIR."
        )

    datasets: Dict[str, pd.DataFrame] = {}
    detected_units: Dict[str, str] = {}
    for care in PHENOTYPES:
        df_loaded, det_unit = load_eicu_phenotype(eicu_dir, care, first_stay_only=first_stay)
        if df_loaded is not None:
            datasets[care] = df_loaded
            detected_units[care] = det_unit
    if not datasets:
        raise FileNotFoundError(
            f"No eICU phenotype CSVs found in {eicu_dir}. Expected either the 4-CSV layout "
            "(eicu_cohort.csv + eicu_glucose_daily.csv / eicu_pain_daily.csv) or "
            "feats_glucose.csv/glucose_combined.csv and feats_pain.csv/pain_combined.csv."
        )

    os.makedirs(out_dir, exist_ok=True)
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    cd_results: Dict[str, pd.DataFrame] = {}
    all_res: Dict[str, Dict[str, Any]] = {}
    desc_frames: List[pd.DataFrame] = []

    for care, df in datasets.items():
        if not skip_cd_sweep:
            cd_df = run_eicu_cd_sweep(
                df,
                care=care,
                feature_cols=APS_PRIMARY,
                n_folds=n_folds,
                cal_fraction=cal_fraction,
                n_perm=min(n_perm, 1000),
                seed=seeds[0],
                model_type=model_type,
                estimator_factory=estimator_factory,
            )
            cd_results[care] = cd_df
            if not cd_df.empty:
                cd_df.to_csv(os.path.join(out_dir, f"eicu_cd_sweep_{care.lower()}.csv"), index=False)

        lo, hi = WINDOWS[care]
        res = run_eicu_four_config(
            care=care,
            df=df,
            feature_cols=APS_PRIMARY,
            lo=lo,
            hi=hi,
            within_hospital=within_hospital,
            seeds=seeds,
            n_folds=n_folds,
            cal_fraction=cal_fraction,
            n_boot=n_boot,
            min_race_n=min_race_n,
            min_race_deaths=min_race_deaths,
            model_type=model_type,
            estimator_factory=estimator_factory,
        )
        all_res[care] = res
        eff_unit = "hours" if detected_units.get(care) == "hours" else interval_unit
        desc_frames.append(describe_eicu_cohort(care, res["d_win"], interval_unit=eff_unit))

    desc_df = pd.concat(desc_frames, ignore_index=True) if desc_frames else pd.DataFrame()
    summary_df, tost_df, ece_df = summarize_eicu_results(
        all_res=all_res,
        n_boot=min(n_boot, 1000),
        n_perm=n_perm,
        tost_margin=tost_margin,
        seed=seeds[0],
    )

    desc_df.to_csv(os.path.join(out_dir, "eicu_cohort_descriptives.csv"), index=False)
    summary_df.to_csv(os.path.join(out_dir, "eicu_results_summary.csv"), index=False)
    tost_df.to_csv(os.path.join(out_dir, "eicu_tost_summary.csv"), index=False)
    ece_df.to_csv(os.path.join(out_dir, "eicu_ece_summary.csv"), index=False)

    saved_figs = plot_eicu_figures(
        all_res=all_res,
        cd_results=cd_results,
        tost_df=tost_df,
        fig_dir=fig_dir,
        ece_df=ece_df,
        tost_margin=tost_margin,
    )

    return {
        "descriptives": desc_df,
        "results_summary": summary_df,
        "tost_results": tost_df,
        "ece_results": ece_df,
        "cd_results": cd_results,
        "figures": saved_figs,
        "out_dir": out_dir,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the eICU-CRD external validation care-process phenotype audit."
    )
    parser.add_argument(
        "--eicu-dir",
        default=os.environ.get("EICU_DATA_DIR", ""),
        help="Path to eICU CSV folder (or EICU_DATA_DIR env var).",
    )
    parser.add_argument(
        "--out-dir",
        default=os.environ.get("OUTPUT_FOLDER", "outputs/eicu"),
        help="Output directory for CSV summaries and figures.",
    )

    stay_grp = parser.add_mutually_exclusive_group()
    stay_grp.add_argument("--first-stay", dest="first_stay", action="store_true", help="Keep first eligible ICU stay per uniquepid (default).")
    stay_grp.add_argument("--all-stays", dest="first_stay", action="store_false", help="Retain repeat ICU stays (ablation).")
    parser.set_defaults(first_stay=True)

    hosp_grp = parser.add_mutually_exclusive_group()
    hosp_grp.add_argument("--within-hospital", dest="within_hospital", action="store_true", help="Assign quartiles within (APACHE band, hospitalid) when present (default).")
    hosp_grp.add_argument("--across-band", dest="within_hospital", action="store_false", help="Assign quartiles across APACHE band only.")
    parser.set_defaults(within_hospital=True)

    parser.add_argument(
        "--interval-unit",
        choices=["minutes", "hours"],
        default="minutes",
        help="Units of average_item_interval in eICU CSVs ('minutes' divides by 60 for hour summaries).",
    )
    parser.add_argument(
        "--seeds",
        default="1",
        help="Number of CV seeds (e.g., 20) or comma-separated list (e.g., 42,43).",
    )
    parser.add_argument("--cal-fraction", type=float, default=0.15, help="Pre-fit stratified holdout fraction for calibration.")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of stratified CV folds.")
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples for CIs and TOST.")
    parser.add_argument("--n-perm", type=int, default=1000, help="Permutations for Jonckheere-Terpstra tests.")
    parser.add_argument("--tost-margin", type=float, default=0.05, help="TOST equivalence margin in AUROC units.")
    parser.add_argument("--min-race-n", type=int, default=40, help="Minimum patients per race subgroup.")
    parser.add_argument("--min-race-deaths", type=int, default=10, help="Minimum deaths per race subgroup.")
    parser.add_argument(
        "--model",
        choices=["xgboost", "logistic"],
        default="xgboost",
        help="Base binary classifier ('xgboost' for primary runs; 'logistic' for sensitivity or sklearn-only CI).",
    )
    parser.add_argument("--skip-cd-sweep", action="store_true", help="Skip the APACHE IVa Clinical-Regime Decomposition sweep.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    seeds = parse_seed_spec(args.seeds)
    results = run_eicu_validation(
        eicu_dir=args.eicu_dir,
        out_dir=args.out_dir,
        first_stay=args.first_stay,
        within_hospital=args.within_hospital,
        interval_unit=args.interval_unit,
        seeds=seeds,
        cal_fraction=args.cal_fraction,
        n_folds=args.n_folds,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        tost_margin=args.tost_margin,
        min_race_n=args.min_race_n,
        min_race_deaths=args.min_race_deaths,
        model_type=args.model,
        skip_cd_sweep=args.skip_cd_sweep,
    )
    print(f"eICU-CRD validation complete. Outputs written to: {results['out_dir']}")
    print(f"  Figures saved: {len(results['figures'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
