"""Shared statistical, deduplication, calibration, and audit utilities.

Used by the standalone MIMIC-IV and eICU-CRD CLI pipelines to keep cohort
handling, held-out Platt calibration, ECE calculation, permutation tests,
and TOST equivalence testing consistent and reproducible across analyses.
"""

from __future__ import annotations

from itertools import permutations
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

QUARTILES: List[str] = ["Q1", "Q2", "Q3", "Q4"]


def deduplicate_first_stay(
    df: pd.DataFrame,
    subject_col: str = "subject_id",
    time_col: Optional[str] = "intime",
    stay_col: str = "stay_id",
) -> pd.DataFrame:
    """Keep the first eligible ICU stay per patient ordered by admission time.

    Falls back to ordering by ``stay_col`` when ``time_col`` is absent.
    If ``subject_col`` is not present, returns a copy unchanged.
    """
    out = df.copy()
    if subject_col not in out.columns:
        return out
    sort_cols: List[str] = [subject_col]
    if time_col and time_col in out.columns:
        sort_cols.append(time_col)
    if stay_col in out.columns:
        sort_cols.append(stay_col)
    return (
        out.sort_values(sort_cols, kind="mergesort")
        .drop_duplicates(subset=[subject_col], keep="first")
        .reset_index(drop=True)
    )


def assign_care_quartiles(
    df: pd.DataFrame,
    freq_col: str,
    group_cols: Sequence[str],
    id_col: str,
    min_group_size: int = 8,
    labels: Sequence[str] = QUARTILES,
) -> pd.DataFrame:
    """Assign care-frequency quartiles within strata with deterministic tie-breaking.

    Sorts by ``(freq_col, id_col)`` before ``rank(method='first')`` so ties do
    not depend on arbitrary input row ordering.
    """
    out = df.copy()
    valid_group_cols = [c for c in group_cols if c in out.columns]
    if not valid_group_cols:
        raise ValueError(f"None of group_cols={group_cols} found in DataFrame.")
    sort_cols = [c for c in [freq_col, id_col] if c in out.columns]

    work = out.reset_index(drop=True)
    quartiles = pd.Series(np.nan, index=work.index, dtype="object")
    for _, sub in work.groupby(valid_group_cols, observed=True):
        if len(sub) < min_group_size:
            continue
        ordered = sub.sort_values(sort_cols, kind="mergesort")
        ranks = ordered[freq_col].rank(method="first")
        q = pd.qcut(ranks, q=len(labels), labels=list(labels)).astype(str)
        quartiles.loc[ordered.index] = q.to_numpy()

    out["quartile"] = quartiles.to_numpy()
    return out


def split_train_cal(
    X: pd.DataFrame,
    y: pd.Series,
    cal_fraction: float = 0.15,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/calibration split performed BEFORE model fitting.

    Prevents in-sample Platt or isotonic calibration leakage.
    """
    try:
        return train_test_split(
            X,
            y,
            test_size=cal_fraction,
            stratify=y,
            random_state=random_state,
        )
    except ValueError:
        return train_test_split(
            X,
            y,
            test_size=cal_fraction,
            random_state=random_state,
        )


def compute_ece(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    n_bins: int = 10,
    strategy: str = "uniform",
) -> float:
    """Expected Calibration Error with closed upper boundary on the final bin.

    Fixes the half-open ``[lo, hi)`` bug that dropped predictions equal to 1.0.
    Supports ``strategy='uniform'`` (equal-width) and ``strategy='quantile'``.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    n = len(yt)
    if n == 0 or len(np.unique(yt)) < 2:
        return float("nan")
    if strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    elif strategy == "quantile":
        edges = np.quantile(yp, np.linspace(0.0, 1.0, n_bins + 1))
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    ece = 0.0
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(yt[mask].mean()) - float(yp[mask].mean()))
    return float(ece)


def _jt_stat(groups: Sequence[np.ndarray]) -> float:
    jt = 0.0
    for i in range(len(groups) - 1):
        for j in range(i + 1, len(groups)):
            jt += float(stats.mannwhitneyu(groups[i], groups[j], alternative="greater")[0])
    return jt


def perm_max_jt(
    groups_obs: Iterable[Sequence[float]],
    n_perm: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Max Jonckheere-Terpstra across all permutations with (ge + 1)/(n_perm + 1) P."""
    groups = [np.asarray(g, dtype=float) for g in groups_obs if len(np.asarray(g)) >= 2]
    k = len(groups)
    if k < 3:
        return float("nan"), float("nan")
    orders = list(permutations(range(k)))
    obs = max(_jt_stat([groups[i] for i in o]) for o in orders)
    pooled = np.concatenate(groups)
    ns = [len(g) for g in groups]
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        sh = rng.permutation(pooled)
        pg, idx = [], 0
        for n in ns:
            pg.append(sh[idx : idx + n])
            idx += n
        if max(_jt_stat([pg[j] for j in o]) for o in orders) >= obs:
            ge += 1
    return float(obs), float((ge + 1) / (n_perm + 1))


def directional_jt(
    groups_obs: Iterable[Sequence[float]],
    n_perm: int = 10000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Directional Jonckheere-Terpstra test with (ge + 1)/(n_perm + 1) P."""
    groups = [np.asarray(g, dtype=float) for g in groups_obs if len(np.asarray(g)) >= 2]
    if len(groups) < 3:
        return float("nan"), float("nan")
    obs = _jt_stat(groups)
    pooled = np.concatenate(groups)
    ns = [len(g) for g in groups]
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        sh = rng.permutation(pooled)
        pg, idx = [], 0
        for n in ns:
            pg.append(sh[idx : idx + n])
            idx += n
        if _jt_stat(pg) >= obs:
            ge += 1
    return float(obs), float((ge + 1) / (n_perm + 1))


def bootstrap_auroc_diff_and_tost(
    y_a: Sequence[float],
    p_a: Sequence[float],
    y_b: Sequence[float],
    p_b: Sequence[float],
    margin: float = 0.05,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Bootstrap AUROC difference (A minus B) with 95% CI, 90% CI, and TOST equivalence.

    Equivalence holds at alpha=0.05 when the 90% bootstrap CI lies strictly
    within [-margin, +margin]. Applies uniformly to both race/sex and
    care-quartile contrasts.
    """
    ya, pa = np.asarray(y_a, dtype=float), np.asarray(p_a, dtype=float)
    yb, pb = np.asarray(y_b, dtype=float), np.asarray(p_b, dtype=float)
    if len(np.unique(ya)) < 2 or len(np.unique(yb)) < 2:
        return {
            "diff": float("nan"),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "ci90_lo": float("nan"),
            "ci90_hi": float("nan"),
            "p_two_sided": float("nan"),
            "equivalent": False,
        }
    point = float(roc_auc_score(ya, pa) - roc_auc_score(yb, pb))
    rng = np.random.default_rng(seed)
    na, nb = len(ya), len(yb)
    diffs: List[float] = []
    for _ in range(n_boot):
        ia = rng.integers(0, na, na)
        ib = rng.integers(0, nb, nb)
        if len(np.unique(ya[ia])) < 2 or len(np.unique(yb[ib])) < 2:
            continue
        diffs.append(float(roc_auc_score(ya[ia], pa[ia]) - roc_auc_score(yb[ib], pb[ib])))
    if not diffs:
        return {
            "diff": point,
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "ci90_lo": float("nan"),
            "ci90_hi": float("nan"),
            "p_two_sided": float("nan"),
            "equivalent": False,
        }
    arr = np.asarray(diffs, dtype=float)
    ci95_lo, ci95_hi = np.percentile(arr, [2.5, 97.5])
    ci90_lo, ci90_hi = np.percentile(arr, [5.0, 95.0])
    p_hi = (np.sum(arr >= 0.0) + 1) / (len(arr) + 1)
    p_lo = (np.sum(arr <= 0.0) + 1) / (len(arr) + 1)
    p_two = float(min(1.0, 2.0 * min(p_hi, p_lo)))
    equivalent = bool((ci90_lo > -margin) and (ci90_hi < margin))
    return {
        "diff": point,
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
        "ci90_lo": float(ci90_lo),
        "ci90_hi": float(ci90_hi),
        "p_two_sided": p_two,
        "equivalent": equivalent,
    }


def bootstrap_delta_vs_cohort(
    group_mask: Sequence[bool],
    y_full: Sequence[float],
    p_full: Sequence[float],
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Joint bootstrap of (AUROC_group - AUROC_cohort) accounting for overlap variance."""
    mask = np.asarray(group_mask, dtype=bool)
    yf = np.asarray(y_full, dtype=float)
    pf = np.asarray(p_full, dtype=float)
    if len(np.unique(yf)) < 2 or mask.sum() < 5 or len(np.unique(yf[mask])) < 2:
        return float("nan"), float("nan"), float("nan")
    point = float(roc_auc_score(yf[mask], pf[mask]) - roc_auc_score(yf, pf))
    rng = np.random.default_rng(seed)
    n = len(yf)
    boots: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb, mb = yf[idx], pf[idx], mask[idx]
        if len(np.unique(yb)) < 2 or mb.sum() < 5 or len(np.unique(yb[mb])) < 2:
            continue
        boots.append(float(roc_auc_score(yb[mb], pb[mb]) - roc_auc_score(yb, pb)))
    if not boots:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def parse_seed_spec(spec: str | int | Sequence[int], base_seed: int = 42) -> List[int]:
    """Parse a seed count (e.g., ``20`` or ``'20'``) or comma list (``'42,43'``)."""
    if isinstance(spec, int):
        if spec < 1:
            raise ValueError("Seed count must be >= 1.")
        return [base_seed + i for i in range(spec)]
    if isinstance(spec, str):
        cleaned = spec.strip()
        if "," in cleaned:
            seeds = [int(tok.strip()) for tok in cleaned.split(",") if tok.strip()]
            if not seeds:
                raise ValueError(f"Empty seed list: {spec!r}")
            return seeds
        count = int(cleaned)
        if count < 1:
            raise ValueError("Seed count must be >= 1.")
        return [base_seed + i for i in range(count)]
    seeds = [int(s) for s in spec]
    if not seeds:
        raise ValueError("Seed sequence must be non-empty.")
    return seeds


def fit_platt_scaler(y_true: Sequence[float], raw: Sequence[float]) -> Optional[LogisticRegression]:
    """Fit Platt scaling (1D logistic regression) on held-out predicted probabilities."""
    yt = np.asarray(y_true, dtype=float)
    rp = np.asarray(raw, dtype=float).reshape(-1, 1)
    if len(yt) < 10 or len(np.unique(yt)) < 2:
        return None
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    lr.fit(rp, yt)
    return lr


def fit_isotonic_scaler(
    y_true: Sequence[float],
    raw: Sequence[float],
) -> Optional[IsotonicRegression]:
    """Fit isotonic regression calibrator on held-out predicted probabilities."""
    yt = np.asarray(y_true, dtype=float)
    rp = np.asarray(raw, dtype=float)
    if len(yt) < 10 or len(np.unique(yt)) < 2:
        return None
    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(rp, yt)
    return ir


def apply_calibrator(calibrator: Any, raw: Sequence[float]) -> np.ndarray:
    """Apply a Platt or isotonic calibrator (or pass through if None)."""
    rp = np.asarray(raw, dtype=float)
    if calibrator is None:
        return rp
    if isinstance(calibrator, LogisticRegression):
        return calibrator.predict_proba(rp.reshape(-1, 1))[:, 1]
    return np.asarray(calibrator.predict(rp), dtype=float)


def train_binary_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "xgboost",
    random_state: int = 42,
    val_fraction: float = 0.15,
    early_stop_rounds: int = 20,
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> Any:
    """Train the primary XGBoost model, logistic regression sensitivity model, or custom estimator.

    XGBoost is imported lazily so offline tests and logistic-regression runs do not require it.
    """
    if estimator_factory is not None:
        return estimator_factory(X_train, y_train, random_state)

    if model_type == "logistic":
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        solver="lbfgs",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        return pipe

    if model_type != "xgboost":
        raise ValueError(f"Unsupported model_type: {model_type!r}. Use 'xgboost' or 'logistic'.")

    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError(
            "xgboost is required for --model xgboost. Install via `pip install -e '.[modeling]'` "
            "or run with `--model logistic` for sklearn-only smoke checks."
        ) from exc

    neg = float((y_train == 0).sum())
    pos = float((y_train == 1).sum())
    spw = neg / max(pos, 1.0)
    params = dict(
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        gamma=1.0,
        reg_alpha=0.5,
        reg_lambda=2.0,
        n_estimators=500,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    X_tr, X_val, y_tr, y_val = split_train_cal(
        X_train,
        y_train,
        cal_fraction=val_fraction,
        random_state=random_state,
    )
    if len(np.unique(y_tr)) < 2 or len(np.unique(y_val)) < 2:
        final = XGBClassifier(**{**params, "n_estimators": 100})
        final.fit(X_train, y_train, verbose=False)
        return final

    probe = XGBClassifier(**{**params, "early_stopping_rounds": early_stop_rounds})
    probe.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    best_iter = getattr(probe, "best_iteration", None)
    best_n = (best_iter + 1) if best_iter is not None else params["n_estimators"]
    final = XGBClassifier(**{**params, "n_estimators": best_n})
    final.fit(X_train, y_train, verbose=False)
    return final


def fit_calibrated_classifier(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "xgboost",
    cal_fraction: float = 0.15,
    random_state: int = 42,
    estimator_factory: Optional[Callable[[pd.DataFrame, pd.Series, int], Any]] = None,
) -> Tuple[Any, Optional[LogisticRegression], Optional[IsotonicRegression]]:
    """Split train/calibration BEFORE model fitting, then fit Platt and isotonic calibrators."""
    X_fit, X_cal, y_fit, y_cal = split_train_cal(
        X_train,
        y_train,
        cal_fraction=cal_fraction,
        random_state=random_state,
    )
    if len(np.unique(y_fit)) < 2:
        model = train_binary_classifier(
            X_train,
            y_train,
            model_type=model_type,
            random_state=random_state,
            estimator_factory=estimator_factory,
        )
        return model, None, None
    model = train_binary_classifier(
        X_fit,
        y_fit,
        model_type=model_type,
        random_state=random_state,
        estimator_factory=estimator_factory,
    )
    raw_cal = model.predict_proba(X_cal)[:, 1]
    platt = fit_platt_scaler(y_cal, raw_cal)
    iso = fit_isotonic_scaler(y_cal, raw_cal)
    return model, platt, iso


def pooled_auroc_ci(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Point AUROC and 95% patient-level percentile bootstrap CI."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    if len(yt) < 5 or len(np.unique(yt)) < 2:
        return float("nan"), float("nan"), float("nan")
    auc = float(roc_auc_score(yt, yp))
    rng = np.random.default_rng(seed)
    n = len(yt)
    boots: List[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(yt[idx])) > 1:
            boots.append(float(roc_auc_score(yt[idx], yp[idx])))
    if not boots:
        return auc, float("nan"), float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, float(lo), float(hi)


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    ranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def _delong_auc_var(y_true: Sequence[float], y_prob: Sequence[float]) -> Tuple[float, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    pos = yp[yt == 1]
    neg = yp[yt == 0]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return float("nan"), float("nan")
    tx = _midrank(pos)
    ty = _midrank(neg)
    tz = _midrank(np.concatenate([pos, neg]))
    auc = float((tz[:m].sum() - m * (m + 1) / 2.0) / (m * n))
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    var = float(v01.var(ddof=1) / m + v10.var(ddof=1) / n)
    return auc, var


def delong_independent(
    y_a: Sequence[float],
    p_a: Sequence[float],
    y_b: Sequence[float],
    p_b: Sequence[float],
) -> Tuple[float, float, float, float]:
    """Two-sided DeLong z-test comparing AUROC between two independent cohorts."""
    auc_a, var_a = _delong_auc_var(y_a, p_a)
    auc_b, var_b = _delong_auc_var(y_b, p_b)
    if np.isnan(var_a) or np.isnan(var_b) or (var_a + var_b) <= 0.0:
        return auc_a, auc_b, float("nan"), float("nan")
    z = float((auc_a - auc_b) / np.sqrt(var_a + var_b))
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return auc_a, auc_b, z, pval
