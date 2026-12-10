"""Shared statistical, deduplication, calibration, and audit utilities.

Used by both MIMIC-IV and eICU-CRD notebooks to keep cohort handling,
held-out Platt calibration, ECE calculation, permutation tests, and TOST
equivalence testing consistent and reproducible across analyses.
"""

from __future__ import annotations

from itertools import permutations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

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
