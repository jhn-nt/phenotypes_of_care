#!/usr/bin/env python3
"""Full 24-specification robustness, mechanism, calibration, TOST, and split-half CLI suite.

Implements all 15 MIMIC-IV v3.1 and 9 eICU-CRD v2.0 specifications described in
Materials and Methods, exporting every supplementary CSV (Tables S1-S7) and
generating full multi-specification Figures 2, 3, 4, and S2 via scripts/generate_figures.py.
"""

from __future__ import annotations

import argparse
import os
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_utils import (  # noqa: E402
    QUARTILES,
    apply_calibrator,
    assign_care_quartiles,
    bootstrap_auroc_diff_and_tost,
    compute_ece,
    fit_calibrated_classifier,
    fit_platt_scaler,
    parse_seed_spec,
    train_binary_classifier,
)
from scripts.generate_figures import generate_all_figures  # noqa: E402
from scripts.run_eicu_validation import (  # noqa: E402
    APS_PRIMARY,
    PHENOTYPES as EICU_PHENOTYPES,
    RACE_LABELS as EICU_RACE_LABELS,
    WINDOWS as EICU_WINDOWS,
    load_eicu_phenotype,
)
from scripts.run_mimic_analysis import (  # noqa: E402
    FREQ_COL,
    MORTALITY,
    PATIENT_ID,
    RACE_LABELS as MIMIC_RACE_LABELS,
    SOFA_COL,
    assign_mimic_groups,
    get_feature_cols,
    load_mimic_folder,
)


def compute_calibration_metrics(y_true: Sequence[float], y_prob: Sequence[float]) -> Dict[str, float]:
    """Compute observed/predicted mortality, logistic calibration intercept/slope, Brier, ECE, and m-concordance."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    if len(yt) < 10 or len(np.unique(yt)) < 2:
        return {
            "obs_mortality": float(np.mean(yt)) if len(yt) else float("nan"),
            "pred_mortality": float(np.mean(yp)) if len(yp) else float("nan"),
            "cal_intercept": float("nan"),
            "cal_slope": float("nan"),
            "brier": float("nan"),
            "ece": float("nan"),
            "model_based_concordance": float("nan"),
        }
    logit = np.log(yp / (1.0 - yp))
    try:
        import statsmodels.api as sm

        slope = float(sm.GLM(yt, sm.add_constant(logit), family=sm.families.Binomial()).fit().params[1])
        intercept = float(
            sm.GLM(yt, np.ones((len(yt), 1)), family=sm.families.Binomial(), offset=logit).fit().params[0]
        )
    except Exception:
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(logit.reshape(-1, 1), yt)
        slope = float(lr.coef_[0, 0])
        intercept = float(lr.intercept_[0])
    brier = float(brier_score_loss(yt, yp))
    ece = compute_ece(yt, yp, n_bins=10, strategy="quantile")

    # Model-based concordance (van Klaveren et al., 2016): expected AUROC under predicted risks alone
    rng = np.random.default_rng(42)
    idx_sim = np.arange(len(yp))
    if len(yp) > 2500:
        idx_sim = rng.choice(len(yp), size=2500, replace=False)
    ps = yp[idx_sim]
    # Exact pairwise expectation: sum_{i<j} (p_i(1-p_j) I[p_i>p_j] + p_j(1-p_i) I[p_j>p_i]) / sum p_i(1-p_j)
    order = np.argsort(ps)
    ps_s = ps[order]
    n_s = len(ps_s)
    cum_one_minus_p = np.cumsum(1.0 - ps_s)
    prev_one_minus_p = np.concatenate([[0.0], cum_one_minus_p[:-1]])
    num = float(np.sum(ps_s * prev_one_minus_p))
    total_pairs = float(np.sum(ps_s) * np.sum(1.0 - ps_s) - np.sum(ps_s * (1.0 - ps_s)))
    mbc = (num / total_pairs) if total_pairs > 0 else float("nan")
    if n_s < 5:
        mbc = float("nan")

    return {
        "obs_mortality": float(np.mean(yt)),
        "pred_mortality": float(np.mean(yp)),
        "cal_intercept": intercept,
        "cal_slope": slope,
        "brier": brier,
        "ece": ece,
        "model_based_concordance": mbc,
    }


def _fit_and_predict_spec(
    df: pd.DataFrame,
    feats: Sequence[str],
    group_labels: Sequence[str],
    seeds: Sequence[int],
    n_folds: int = 5,
    cal_fraction: float = 0.15,
    in_sample_cal: bool = False,
    ref_mode: str = "Q1",
    model_type: str = "xgboost",
    add_missing_indicators: bool = False,
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> Dict[str, Any]:
    """Run multi-seed CV for one specification returning OOF predictions and per-seed AUROCs."""
    work = df.reset_index(drop=True).copy()
    avail = [c for c in feats if c in work.columns]
    if add_missing_indicators:
        ind_cols = []
        for c in avail:
            if work[c].isna().any():
                ic = f"{c}__isna"
                work[ic] = work[c].isna().astype(float)
                ind_cols.append(ic)
        avail = avail + ind_cols

    n = len(work)
    y_all = work[MORTALITY].to_numpy(dtype=float)
    q_arr = work["quartile"].astype(str).to_numpy()
    oof_conv = np.zeros(n, dtype=float)
    oof_ref = np.zeros(n, dtype=float)
    cnt_conv = np.zeros(n, dtype=int)
    cnt_ref = np.zeros(n, dtype=int)
    per_seed_rows: List[Dict[str, Any]] = []

    for seed in seeds:
        s_conv = np.full(n, np.nan, dtype=float)
        s_ref = np.full(n, np.nan, dtype=float)
        strat = work["quartile"].astype(str) + "_" + work[MORTALITY].astype(str)
        if strat.value_counts().min() < n_folds:
            strat = work[MORTALITY].astype(str)
        if strat.value_counts().min() < n_folds:
            continue
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        rng_sub = np.random.default_rng(seed)

        for tr, te in skf.split(work, strat.values):
            trf = work.iloc[tr]
            tef = work.iloc[te]
            med_a = trf[avail].median().fillna(0.0)
            XA, yA = trf[avail].fillna(med_a), trf[MORTALITY]
            if yA.nunique() < 2:
                continue
            if in_sample_cal:
                mA = train_binary_classifier(XA, yA, model_type=model_type, random_state=seed, estimator_factory=estimator_factory)
                pA = fit_platt_scaler(yA, mA.predict_proba(XA)[:, 1])
            else:
                mA, pA, _ = fit_calibrated_classifier(
                    XA, yA, model_type=model_type, cal_fraction=cal_fraction, random_state=seed, estimator_factory=estimator_factory
                )
            prA = apply_calibrator(pA, mA.predict_proba(tef[avail].fillna(med_a))[:, 1])
            s_conv[te] = prA
            oof_conv[te] += prA
            cnt_conv[te] += 1

            # Reference or control model training subset
            if ref_mode == "Q1":
                ref_tr = trf[trf["quartile"] == group_labels[0]]
            elif ref_mode == "Q4":
                ref_tr = trf[trf["quartile"] == group_labels[-1]]
            elif ref_mode == "random25":
                keep_n = max(20, int(round(0.25 * len(trf))))
                keep_idx = rng_sub.choice(len(trf), size=min(keep_n, len(trf)), replace=False)
                ref_tr = trf.iloc[keep_idx]
            else:
                ref_tr = trf[trf["quartile"] == group_labels[0]]

            if len(ref_tr) >= 16 and ref_tr[MORTALITY].nunique() >= 2:
                med_b = ref_tr[avail].median().fillna(0.0)
                XB, yB = ref_tr[avail].fillna(med_b), ref_tr[MORTALITY]
                if in_sample_cal:
                    mB = train_binary_classifier(XB, yB, model_type=model_type, random_state=seed, estimator_factory=estimator_factory)
                    pB = fit_platt_scaler(yB, mB.predict_proba(XB)[:, 1])
                else:
                    mB, pB, _ = fit_calibrated_classifier(
                        XB, yB, model_type=model_type, cal_fraction=cal_fraction, random_state=seed, estimator_factory=estimator_factory
                    )
                prB = apply_calibrator(pB, mB.predict_proba(tef[avail].fillna(med_b))[:, 1])
                s_ref[te] = prB
                oof_ref[te] += prB
                cnt_ref[te] += 1

        row_seed: Dict[str, Any] = {"seed": int(seed)}
        for m_tag, arr in [("conv", s_conv), ("ref", s_ref)]:
            for q in group_labels:
                m = (~np.isnan(arr)) & (q_arr == q)
                row_seed[f"{m_tag}_{q}"] = (
                    float(roc_auc_score(y_all[m], arr[m])) if (m.sum() >= 5 and len(np.unique(y_all[m])) >= 2) else float("nan")
                )
        per_seed_rows.append(row_seed)

    avg_conv = np.where(cnt_conv > 0, oof_conv / np.maximum(cnt_conv, 1), np.nan)
    avg_ref = np.where(cnt_ref > 0, oof_ref / np.maximum(cnt_ref, 1), np.nan)
    return {
        "y": y_all,
        "quartile": q_arr,
        "oof_conv": avg_conv,
        "oof_ref": avg_ref,
        "per_seed": per_seed_rows,
        "df": work,
    }


def _bootstrap_gap_and_slope_p(
    y: np.ndarray,
    quartiles: np.ndarray,
    p_conv: np.ndarray,
    p_ref: np.ndarray,
    group_labels: Sequence[str],
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Patient-level bootstrap within quartile for Q1-Q4 gaps and reference-minus-conventional slope P."""
    valid = (~np.isnan(p_conv)) & (~np.isnan(p_ref))
    y, quartiles, p_conv, p_ref = y[valid], quartiles[valid], p_conv[valid], p_ref[valid]
    idx_by_q = {q: np.where(quartiles == q)[0] for q in group_labels}
    if any(len(idx_by_q[q]) < 5 or len(np.unique(y[idx_by_q[q]])) < 2 for q in group_labels):
        return {
            "conv_gap": float("nan"), "conv_lo": float("nan"), "conv_hi": float("nan"),
            "ref_gap": float("nan"), "ref_lo": float("nan"), "ref_hi": float("nan"),
            "slope_diff": float("nan"), "slope_p": "",
        }

    ranks = np.arange(len(group_labels), dtype=float)
    ranks_c = ranks - ranks.mean()
    denom = float(np.sum(ranks_c ** 2))

    def _eval(indices_map: Dict[str, np.ndarray]) -> Optional[Tuple[float, float, float]]:
        ac, ar = [], []
        for q in group_labels:
            ix = indices_map[q]
            if len(np.unique(y[ix])) < 2:
                return None
            ac.append(float(roc_auc_score(y[ix], p_conv[ix])))
            ar.append(float(roc_auc_score(y[ix], p_ref[ix])))
        slope_c = float(np.sum(ranks_c * np.asarray(ac)) / denom)
        slope_r = float(np.sum(ranks_c * np.asarray(ar)) / denom)
        return ac[0] - ac[-1], ar[0] - ar[-1], slope_r - slope_c

    pt = _eval(idx_by_q)
    if pt is None:
        return {
            "conv_gap": float("nan"), "conv_lo": float("nan"), "conv_hi": float("nan"),
            "ref_gap": float("nan"), "ref_lo": float("nan"), "ref_hi": float("nan"),
            "slope_diff": float("nan"), "slope_p": "",
        }

    rng = np.random.default_rng(seed)
    bc, br, bs = [], [], []
    for _ in range(n_boot):
        bmap = {q: rng.choice(idx_by_q[q], size=len(idx_by_q[q]), replace=True) for q in group_labels}
        ev = _eval(bmap)
        if ev is not None:
            bc.append(ev[0])
            br.append(ev[1])
            bs.append(ev[2])

    if not bc:
        return {
            "conv_gap": pt[0], "conv_lo": float("nan"), "conv_hi": float("nan"),
            "ref_gap": pt[1], "ref_lo": float("nan"), "ref_hi": float("nan"),
            "slope_diff": pt[2], "slope_p": "",
        }
    c_lo, c_hi = np.percentile(bc, [2.5, 97.5])
    r_lo, r_hi = np.percentile(br, [2.5, 97.5])
    bs_arr = np.asarray(bs)
    p_hi = (np.sum(bs_arr >= 0.0) + 1) / (len(bs_arr) + 1)
    p_lo = (np.sum(bs_arr <= 0.0) + 1) / (len(bs_arr) + 1)
    p_two = float(min(1.0, 2.0 * min(p_hi, p_lo)))
    p_str = "<0.001" if p_two < 0.001 else f"{p_two:.3f}"
    return {
        "conv_gap": round(pt[0], 4), "conv_lo": round(float(c_lo), 4), "conv_hi": round(float(c_hi), 4),
        "ref_gap": round(pt[1], 4), "ref_lo": round(float(r_lo), 4), "ref_hi": round(float(r_hi), 4),
        "slope_diff": round(pt[2], 4), "slope_p": p_str,
    }


def _collect_tost_rows(
    df: pd.DataFrame,
    y: np.ndarray,
    p_conv: np.ndarray,
    p_ref: np.ndarray,
    database: str,
    process: str,
    race_col: str,
    race_labels: Sequence[str],
    sex_col: Optional[str],
    n_boot: int,
    tost_margin: float,
    seed: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    valid = (~np.isnan(p_conv)) & (~np.isnan(p_ref))
    for model_name, preds in [("Conventional", p_conv), ("Reference", p_ref)]:
        # Care Q1 vs Q4 TOST on common margin
        m1 = valid & (df["quartile"].astype(str).to_numpy() == "Q1")
        m4 = valid & (df["quartile"].astype(str).to_numpy() == "Q4")
        if m1.sum() >= 5 and m4.sum() >= 5:
            tost = bootstrap_auroc_diff_and_tost(y[m1], preds[m1], y[m4], preds[m4], margin=tost_margin, n_boot=n_boot, seed=seed)
            rows.append({"database": database, "process": process, "model": model_name, "axis": "Care", "label": f"{process} {model_name} (Q1 - Q4)", **tost})
        # Race pairwise TOST
        if race_col in df.columns:
            for g1, g2 in combinations(race_labels, 2):
                ma = valid & (df[race_col].astype(str).to_numpy() == g1)
                mb = valid & (df[race_col].astype(str).to_numpy() == g2)
                if ma.sum() >= 10 and mb.sum() >= 10:
                    tost = bootstrap_auroc_diff_and_tost(y[ma], preds[ma], y[mb], preds[mb], margin=tost_margin, n_boot=n_boot, seed=seed)
                    rows.append({"database": database, "process": process, "model": model_name, "axis": "Demographic", "label": f"{process} {model_name} ({g1} - {g2})", **tost})
        # Sex TOST
        if sex_col and sex_col in df.columns:
            sexes = [s for s in df[sex_col].dropna().astype(str).unique() if s in {"F", "M", "Female", "Male"}]
            if len(sexes) == 2:
                ma = valid & (df[sex_col].astype(str).to_numpy() == sexes[0])
                mb = valid & (df[sex_col].astype(str).to_numpy() == sexes[1])
                if ma.sum() >= 10 and mb.sum() >= 10:
                    tost = bootstrap_auroc_diff_and_tost(y[ma], preds[ma], y[mb], preds[mb], margin=tost_margin, n_boot=n_boot, seed=seed)
                    rows.append({"database": database, "process": process, "model": model_name, "axis": "Demographic", "label": f"{process} {model_name} ({sexes[0]} - {sexes[1]})", **tost})
    return rows


def run_mimic_15_specs(
    mouthcare_dir: str,
    turning_dir: str,
    out_dir: str,
    seeds: Sequence[int],
    n_folds: int = 5,
    cal_fraction: float = 0.15,
    n_boot: int = 500,
    tost_margin: float = 0.05,
    model_type: str = "xgboost",
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> Dict[str, pd.DataFrame]:
    """Run all 15 MIMIC-IV specifications plus Table S3, S4, S6, S7 mechanism & calibration exports."""
    inputs = [(c, d) for c, d in [("Mouthcare", mouthcare_dir), ("Turning", turning_dir)] if d]
    summary_rows: List[Dict[str, Any]] = []
    per_seed_rows: List[Dict[str, Any]] = []
    char_rows: List[Dict[str, Any]] = []
    cal_rows: List[Dict[str, Any]] = []
    tost_rows: List[Dict[str, Any]] = []
    mech_rows: List[Dict[str, Any]] = []
    miss_rows: List[Dict[str, Any]] = []

    feats_35 = get_feature_cols(exclude_glucose=True)
    feats_37 = get_feature_cols(exclude_glucose=False)

    mimic_specs = [
        ("Unadjusted: first stay, held-out cal", "Unadjusted", True, False, ["severity"], False, "Q1", model_type, None),
        ("All stays, held-out calibration", "Data handling", False, False, ["severity"], False, "Q1", model_type, None),
        ("First stay, in-sample calibration", "Data handling", True, True, ["severity"], False, "Q1", model_type, None),
        ("All stays, in-sample calibration", "Data handling", False, True, ["severity"], False, "Q1", model_type, None),
        ("Primary: quartiles within calendar era", "Primary", True, False, ["severity", "anchor_year_group"], False, "Q1", model_type, None),
        ("Quartiles within ICU unit", "Quartile def", True, False, ["severity", "first_careunit"], False, "Q1", model_type, None),
        ("Quartiles within unit and era", "Quartile def", True, False, ["severity", "first_careunit", "anchor_year_group"], False, "Q1", model_type, None),
        ("Quartiles within exact SOFA", "Quartile def", True, False, [SOFA_COL], False, "Q1", model_type, None),
        ("Control: Q4-trained reference", "Controls", True, False, ["severity", "anchor_year_group"], False, "Q4", model_type, None),
        ("Control: random 25% training", "Controls", True, False, ["severity", "anchor_year_group"], False, "random25", model_type, None),
        ("Exposure: ICU day 1 only", "Exposure", True, False, ["severity"], False, "Q1", model_type, "day1"),
        ("Exposure: 48-h landmark", "Exposure", True, False, ["severity"], False, "Q1", model_type, "landmark48"),
        ("Exposure: exclude deaths <72 h", "Exposure", True, False, ["severity"], False, "Q1", model_type, "excl72"),
        ("Model: logistic regression", "Model/data", True, False, ["severity"], False, "Q1", "logistic", None),
        ("Glucose added (37 predictors)", "Model/data", True, False, ["severity"], True, "Q1", model_type, None),
    ]

    for care, folder in inputs:
        raw_cache: Dict[Tuple[bool, str, bool], pd.DataFrame] = {}

        def _get_raw(first_stay: bool, exposure: str, inc_glu: bool, _folder: str = folder) -> pd.DataFrame:
            key = (first_stay, exposure, inc_glu)
            if key not in raw_cache:
                raw_cache[key] = load_mimic_folder(
                    _folder,
                    first_stay_only=first_stay,
                    exposure=exposure,
                    lab_glucose=inc_glu,
                )
            return raw_cache[key].copy()

        for spec_name, grp_name, first_stay, insample, q_cols, inc_glu, ref_mode, m_type, filter_mode in mimic_specs:
            exposure = "day1" if filter_mode == "day1" else ("day1_2" if filter_mode == "landmark48" else "stay")
            base_raw = _get_raw(first_stay, exposure, inc_glu)
            feats = feats_37 if inc_glu else feats_35
            if filter_mode == "landmark48":
                if "hours_to_death" in base_raw.columns and base_raw["hours_to_death"].notna().any():
                    base_raw = base_raw[
                        (base_raw["hours_to_death"].isna() | (base_raw["hours_to_death"] >= 48.0))
                        & (base_raw["icu_hours"] >= 48.0)
                    ].copy()
                elif "los_icu" in base_raw.columns:
                    base_raw = base_raw[pd.to_numeric(base_raw["los_icu"], errors="coerce") >= 2.0].copy()
            elif filter_mode == "excl72":
                if "hours_to_death" in base_raw.columns and base_raw["hours_to_death"].notna().any():
                    base_raw = base_raw[
                        base_raw["hours_to_death"].isna() | (base_raw["hours_to_death"] >= 72.0)
                    ].copy()
                elif "los_icu" in base_raw.columns:
                    early_death = (base_raw[MORTALITY] == 1) & (pd.to_numeric(base_raw["los_icu"], errors="coerce") < 3.0)
                    base_raw = base_raw[~early_death].copy()

            data, avail = assign_mimic_groups(base_raw, feature_cols=feats, within_era=False)
            # Re-assign quartiles using exact spec grouping columns when available
            use_cols = [c for c in q_cols if c in data.columns] or ["severity"]
            data = assign_care_quartiles(data, freq_col=FREQ_COL, group_cols=use_cols, id_col=PATIENT_ID, min_group_size=8)
            data = data.dropna(subset=["quartile"]).reset_index(drop=True)
            low_df = data[data["severity"] == "Low"].reset_index(drop=True)
            if len(low_df) < max(32, n_folds * 6):
                summary_rows.append({"process": care, "spec": spec_name, "group": grp_name, "conv_gap": np.nan, "conv_lo": np.nan, "conv_hi": np.nan, "ref_gap": np.nan, "ref_lo": np.nan, "ref_hi": np.nan, "slope_diff": np.nan, "slope_p": ""})
                continue

            res = _fit_and_predict_spec(
                low_df, avail, QUARTILES, seeds=seeds, n_folds=n_folds, cal_fraction=cal_fraction,
                in_sample_cal=insample, ref_mode=ref_mode, model_type=m_type, estimator_factory=estimator_factory,
            )
            stats_d = _bootstrap_gap_and_slope_p(res["y"], res["quartile"], res["oof_conv"], res["oof_ref"], QUARTILES, n_boot=n_boot, seed=seeds[0])
            summary_rows.append({"process": care, "spec": spec_name, "group": grp_name, **stats_d})
            for sr in res["per_seed"]:
                per_seed_rows.append({"process": care, "spec": spec_name, **sr})

            # Primary specification extras: Table S3, S4, S6, S7
            if spec_name == "Primary: quartiles within calendar era":
                for q in QUARTILES:
                    qd = low_df[low_df["quartile"] == q]
                    miss_pct = float(qd[avail].isna().mean().mean() * 100.0) if len(qd) else float("nan")
                    char_rows.append({
                        "database": "MIMIC-IV", "process": care, "severity": "Low", "quartile": q,
                        "n": int(len(qd)), "mortality_pct": round(float(qd[MORTALITY].mean() * 100.0), 2) if len(qd) else np.nan,
                        "mean_sofa": round(float(qd[SOFA_COL].mean()), 2) if len(qd) else np.nan,
                        "mean_interval_h": round(float(qd[FREQ_COL].mean()), 2) if len(qd) else np.nan,
                        "missingness_pct": round(miss_pct, 2),
                    })
                    mq = (res["quartile"] == q) & (~np.isnan(res["oof_ref"]))
                    if mq.sum() >= 10:
                        cm = compute_calibration_metrics(res["y"][mq], res["oof_ref"][mq])
                        cal_rows.append({"database": "MIMIC-IV", "process": care, "model": "Reference", "quartile": q, **{k: round(v, 4) if np.isfinite(v) else np.nan for k, v in cm.items()}})

                tost_rows.extend(_collect_tost_rows(low_df, res["y"], res["oof_conv"], res["oof_ref"], "MIMIC-IV", care, "race_group", MIMIC_RACE_LABELS, "gender" if "gender" in low_df.columns else None, n_boot=n_boot, tost_margin=tost_margin, seed=seeds[0]))

                # Top-20% alert threshold sensitivity (Q1 vs Q4)
                valid_c = ~np.isnan(res["oof_conv"])
                if valid_c.any():
                    thr = float(np.quantile(res["oof_conv"][valid_c], 0.80))
                    sens = {}
                    for q in ("Q1", "Q4"):
                        mq = valid_c & (res["quartile"] == q) & (res["y"] == 1)
                        sens[q] = float(np.mean(res["oof_conv"][mq] >= thr) * 100.0) if mq.sum() else float("nan")
                    mech_rows.append({"database": "MIMIC-IV", "process": care, "check": "top20_alert_sensitivity_pct", "q1": round(sens["Q1"], 2), "q4": round(sens["Q4"], 2), "diff": round(sens["Q1"] - sens["Q4"], 2)})

                # Missingness-indicator refit delta
                res_miss = _fit_and_predict_spec(
                    low_df, avail, QUARTILES, seeds=seeds, n_folds=n_folds, cal_fraction=cal_fraction,
                    in_sample_cal=False, ref_mode="Q1", model_type=m_type, add_missing_indicators=True, estimator_factory=estimator_factory,
                )
                st_miss = _bootstrap_gap_and_slope_p(res_miss["y"], res_miss["quartile"], res_miss["oof_conv"], res_miss["oof_ref"], QUARTILES, n_boot=min(n_boot, 200), seed=seeds[0])
                miss_rows.append({
                    "database": "MIMIC-IV", "process": care,
                    "base_conv_gap": stats_d["conv_gap"], "miss_ind_conv_gap": st_miss["conv_gap"],
                    "delta_conv": round(float(st_miss["conv_gap"] - stats_d["conv_gap"]), 4) if np.isfinite(st_miss["conv_gap"]) and np.isfinite(stats_d["conv_gap"]) else np.nan,
                })

    os.makedirs(out_dir, exist_ok=True)
    out = {
        "robustness_summary": pd.DataFrame(summary_rows),
        "robustness_per_seed": pd.DataFrame(per_seed_rows),
        "quartile_characteristics": pd.DataFrame(char_rows),
        "calibration_by_quartile": pd.DataFrame(cal_rows),
        "audit_pairwise_tost": pd.DataFrame(tost_rows),
        "mechanism_and_clinical": pd.DataFrame(mech_rows),
        "missingness_indicator_check": pd.DataFrame(miss_rows),
    }
    for name, frame in out.items():
        frame.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    return out


def run_eicu_9_specs(
    eicu_dir: str,
    out_dir: str,
    seeds: Sequence[int],
    n_folds: int = 5,
    cal_fraction: float = 0.15,
    n_boot: int = 500,
    tost_margin: float = 0.05,
    n_splits_half: int = 5,
    model_type: str = "xgboost",
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> Dict[str, pd.DataFrame]:
    """Run all 9 eICU-CRD specifications plus hospital split-half replication and TOST exports."""
    summary_rows: List[Dict[str, Any]] = []
    per_seed_rows: List[Dict[str, Any]] = []
    split_rows: List[Dict[str, Any]] = []
    tost_rows: List[Dict[str, Any]] = []

    eicu_specs = [
        ("Unadjusted: across APACHE IVa band", "Unadjusted", True, False, False, "Q1", None, QUARTILES),
        ("All stays, held-out calibration", "Data handling", False, False, False, "Q1", None, QUARTILES),
        ("First stay, in-sample calibration", "Data handling", True, True, False, "Q1", None, QUARTILES),
        ("All stays, in-sample calibration", "Data handling", False, True, False, "Q1", None, QUARTILES),
        ("Primary: quartiles within hospital", "Primary", True, False, True, "Q1", None, QUARTILES),
        ("Control: Q4-trained reference", "Controls", True, False, False, "Q4", None, QUARTILES),
        ("Ventilated patients only", "Sensitivity", True, False, False, "Q1", "ventilated", QUARTILES),
        ("Without insulin infusion", "Sensitivity", True, False, False, "Q1", "no_insulin", QUARTILES),
        ("Full-range APACHE IVa tertiles", "Sensitivity", True, False, False, "Q1", "full_range", QUARTILES),
    ]

    for care in EICU_PHENOTYPES:
        raw_first, _ = load_eicu_phenotype(eicu_dir, care, first_stay_only=True)
        if raw_first is None:
            continue
        raw_all, _ = load_eicu_phenotype(eicu_dir, care, first_stay_only=False)
        lo, hi = EICU_WINDOWS[care]

        for spec_name, grp_name, first_stay, insample, within_hosp, ref_mode, filt, labels in eicu_specs:
            if filt == "no_insulin" and care.lower() != "glucose":
                continue
            base = raw_first.copy() if first_stay else raw_all.copy()
            base = base.dropna(subset=["apache_iva", FREQ_COL]).copy()
            base["apache_iva"] = pd.to_numeric(base["apache_iva"], errors="coerce")
            if filt == "ventilated" and "mechanically_ventilated" in base.columns:
                base = base[base["mechanically_ventilated"] == 1].copy()
            elif filt == "no_insulin" and "insulin_infusion" in base.columns:
                base = base[base["insulin_infusion"] == 0].copy()

            if filt == "full_range":
                cuts = base["apache_iva"].quantile([1.0 / 3.0, 2.0 / 3.0]).values
                tertile_bounds = [
                    ("Low", 0.0, float(cuts[0])),
                    ("Medium", float(cuts[0]), float(cuts[1])),
                    ("High", float(cuts[1]), 1000.0),
                ]
            else:
                tertile_bounds = [("Window", float(lo), float(hi))]

            for stratum_label, s_lo, s_hi in tertile_bounds:
                sub = base[(base["apache_iva"] >= s_lo) & (base["apache_iva"] < s_hi)].copy()
                sub["_band"] = ((sub["apache_iva"] - s_lo) // 10).astype(int)
                gcols = ["_band", "hospitalid"] if (within_hosp and "hospitalid" in sub.columns) else ["_band"]
                id_col = "patientunitstayid" if "patientunitstayid" in sub.columns else sub.columns[0]
                sub = assign_care_quartiles(
                    sub, freq_col=FREQ_COL, group_cols=gcols, id_col=id_col, min_group_size=8, labels=labels
                )
                sub = sub.dropna(subset=["quartile"]).reset_index(drop=True)
                avail = [c for c in APS_PRIMARY if c in sub.columns]
                row_spec = f"{spec_name} ({stratum_label})" if filt == "full_range" else spec_name
                if len(sub) < max(32, n_folds * 6):
                    summary_rows.append({
                        "process": care, "spec": row_spec, "severity": stratum_label, "group": grp_name,
                        "conv_gap": np.nan, "conv_lo": np.nan, "conv_hi": np.nan,
                        "ref_gap": np.nan, "ref_lo": np.nan, "ref_hi": np.nan,
                        "slope_diff": np.nan, "slope_p": "",
                    })
                    continue

                res = _fit_and_predict_spec(
                    sub, avail, labels, seeds=seeds, n_folds=n_folds, cal_fraction=cal_fraction,
                    in_sample_cal=insample, ref_mode=ref_mode, model_type=model_type, estimator_factory=estimator_factory,
                )
                stats_d = _bootstrap_gap_and_slope_p(
                    res["y"], res["quartile"], res["oof_conv"], res["oof_ref"], labels, n_boot=n_boot, seed=seeds[0]
                )
                summary_rows.append({"process": care, "spec": row_spec, "severity": stratum_label, "group": grp_name, **stats_d})
                for sr in res["per_seed"]:
                    per_seed_rows.append({"process": care, "spec": row_spec, "severity": stratum_label, **sr})

                if spec_name == "Primary: quartiles within hospital":
                    tost_rows.extend(_collect_tost_rows(sub, res["y"], res["oof_conv"], res["oof_ref"], "eICU-CRD", care, "race", EICU_RACE_LABELS, "gender" if "gender" in sub.columns else None, n_boot=n_boot, tost_margin=tost_margin, seed=seeds[0]))
                    # Hospital split-half replication
                    if "hospitalid" in sub.columns:
                        hosps = np.sort(sub["hospitalid"].dropna().unique())
                        if len(hosps) >= 2:
                            rng_h = np.random.default_rng(seeds[0])
                            for sp_i in range(1, n_splits_half + 1):
                                perm_h = rng_h.permutation(hosps)
                                mid = len(perm_h) // 2
                                for half_name, hset in [("A", set(perm_h[:mid])), ("B", set(perm_h[mid:]))]:
                                    sub_h = sub[sub["hospitalid"].isin(hset)].reset_index(drop=True)
                                    if len(sub_h) < max(24, n_folds * 5):
                                        continue
                                    rh = _fit_and_predict_spec(
                                        sub_h, avail, QUARTILES, seeds=[seeds[0]], n_folds=n_folds, cal_fraction=cal_fraction,
                                        in_sample_cal=False, ref_mode="Q1", model_type=model_type, estimator_factory=estimator_factory,
                                    )
                                    sth = _bootstrap_gap_and_slope_p(rh["y"], rh["quartile"], rh["oof_conv"], rh["oof_ref"], QUARTILES, n_boot=min(n_boot, 200), seed=seeds[0] + sp_i)
                                    split_rows.append({"process": care, "split": sp_i, "half": half_name, "n": len(sub_h), **sth})

    os.makedirs(out_dir, exist_ok=True)
    out = {
        "eicu_robustness_summary": pd.DataFrame(summary_rows),
        "eicu_robustness_per_seed": pd.DataFrame(per_seed_rows),
        "eicu_split_half_replication": pd.DataFrame(split_rows),
        "eicu_audit_pairwise_tost": pd.DataFrame(tost_rows),
    }
    for name, frame in out.items():
        frame.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the complete 24-specification robustness, mechanism, TOST, and split-half suite."
    )
    parser.add_argument("--mouthcare-dir", default=os.environ.get("MOUTHCARE_DIR", ""))
    parser.add_argument("--turning-dir", default=os.environ.get("TURNING_DIR", ""))
    parser.add_argument("--eicu-dir", default=os.environ.get("EICU_DATA_DIR", ""))
    parser.add_argument("--out-dir", default="outputs/robustness")
    parser.add_argument("--seeds", default="20", help="Number of CV seeds (default: 20) or comma list.")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--cal-fraction", type=float, default=0.15)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--tost-margin", type=float, default=0.05)
    parser.add_argument("--n-splits-half", type=int, default=5)
    parser.add_argument("--model", choices=["xgboost", "logistic"], default="xgboost")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    seeds = parse_seed_spec(args.seeds)
    os.makedirs(args.out_dir, exist_ok=True)
    fig_dir = os.path.join(args.out_dir, "figures")

    mimic_csv = eicu_csv = tost_csv = cal_csv = None
    if args.mouthcare_dir or args.turning_dir:
        run_mimic_15_specs(
            mouthcare_dir=args.mouthcare_dir, turning_dir=args.turning_dir, out_dir=args.out_dir,
            seeds=seeds, n_folds=args.n_folds, cal_fraction=args.cal_fraction,
            n_boot=args.n_boot, tost_margin=args.tost_margin, model_type=args.model,
        )
        mimic_csv = os.path.join(args.out_dir, "robustness_summary.csv")
        tost_csv = os.path.join(args.out_dir, "audit_pairwise_tost.csv")
        cal_csv = os.path.join(args.out_dir, "calibration_by_quartile.csv")

    if args.eicu_dir:
        run_eicu_9_specs(
            eicu_dir=args.eicu_dir, out_dir=args.out_dir, seeds=seeds,
            n_folds=args.n_folds, cal_fraction=args.cal_fraction, n_boot=args.n_boot,
            tost_margin=args.tost_margin, n_splits_half=args.n_splits_half, model_type=args.model,
        )
        eicu_csv = os.path.join(args.out_dir, "eicu_robustness_summary.csv")
        if tost_csv is None:
            tost_csv = os.path.join(args.out_dir, "eicu_audit_pairwise_tost.csv")

    if mimic_csv is None and eicu_csv is None:
        raise ValueError("Provide at least one of --mouthcare-dir, --turning-dir, or --eicu-dir.")

    # Render full 15-row Fig 2, 9-row Fig 3, Fig 4 TOST, and Fig S2 ECE directly from CSVs
    generate_all_figures(
        out_dir=fig_dir,
        mimic_spec_csv=mimic_csv,
        eicu_spec_csv=eicu_csv,
        tost_csv=tost_csv if (tost_csv and os.path.exists(tost_csv) and os.path.getsize(tost_csv) > 20) else None,
        ece_csv=cal_csv if (cal_csv and os.path.exists(cal_csv) and os.path.getsize(cal_csv) > 20) else None,
        tost_margin=args.tost_margin,
    )
    print(f"24-specification robustness suite complete. Outputs written to: {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
