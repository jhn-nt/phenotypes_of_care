"""Statistics on the per-patient out-of-fold predictions returned by carepheno.run_cv."""

import numpy as np
import pandas as pd

Y = 'hospital_expire_flag'
QUARTILES = ['Q1', 'Q2', 'Q3', 'Q4']


def fast_auc(y, p):
    """AUROC by the rank formula (ties averaged); NaN if one class is missing."""
    y = np.asarray(y)
    p = np.asarray(p, float)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = pd.Series(p).rank().values
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def group_auc(df, col, groups, model):
    return {g: fast_auc(df.loc[df[col] == g, Y], df.loc[df[col] == g, model]) for g in groups}


def _slope(aucs):
    """OLS slope of AUROC on quartile rank (1..4), per unit rank."""
    x = np.arange(1, 5) - 2.5
    return float(np.dot(x, aucs) / np.dot(x, x))


def bootstrap_quartile_trend(df, n_boot=2000, seed=0):
    """Patient-level bootstrap, resampling patients within each quartile.

    Returns point estimates and 95% percentile CIs for: AUROC per quartile (both models),
    slope of AUROC on quartile rank (both models), reference-minus-conventional slope difference,
    and Q1-Q4 AUROC difference (both models). Two-sided bootstrap P = 2*min(share<=0, share>=0).
    """
    rng = np.random.default_rng(seed)
    idx = {q: np.flatnonzero(df['quartile'].values == q) for q in QUARTILES}
    y = df[Y].values
    pc = df['p_conv'].values
    pr = df['p_ref'].values

    def stats_for(sel):
        ac = np.array([fast_auc(y[s], pc[s]) for s in sel])
        ar = np.array([fast_auc(y[s], pr[s]) for s in sel])
        return np.concatenate([
            ac,
            ar,
            [_slope(ac), _slope(ar), _slope(ar) - _slope(ac), ac[0] - ac[3], ar[0] - ar[3]],
        ])

    point = stats_for([idx[q] for q in QUARTILES])
    boots = np.array([
        stats_for([rng.choice(idx[q], len(idx[q])) for q in QUARTILES])
        for _ in range(n_boot)
    ])
    names = (
        [f'conv_{q}' for q in QUARTILES]
        + [f'ref_{q}' for q in QUARTILES]
        + ['slope_conv', 'slope_ref', 'slope_diff_ref_minus_conv', 'q1_q4_conv', 'q1_q4_ref']
    )
    out = {}
    for i, name in enumerate(names):
        b = boots[:, i]
        b = b[~np.isnan(b)]
        p = (
            2 * min((b <= 0).mean(), (b >= 0).mean())
            if name.startswith(('slope', 'q1_q4'))
            else np.nan
        )
        out[name] = dict(
            est=point[i],
            lo=np.percentile(b, 2.5),
            hi=np.percentile(b, 97.5),
            p_boot=min(p, 1.0),
        )
    return pd.DataFrame(out).T


def bootstrap_pairwise(df, col, groups, model, n_boot=2000, seed=0, margin=0.05):
    """AUROC difference for each pair of groups (independent resampling within group).
    Reports 95% CI and the TOST equivalence verdict (90% CI inside +/- margin)."""
    rng = np.random.default_rng(seed)
    idx = {g: np.flatnonzero(df[col].values == g) for g in groups}
    y = df[Y].values
    p = df[model].values
    boots = {
        g: np.array([
            fast_auc(y[s], p[s])
            for s in (rng.choice(idx[g], len(idx[g])) for _ in range(n_boot))
        ])
        for g in groups
    }
    rows = []
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            d = boots[a] - boots[b]
            d = d[~np.isnan(d)]
            est = fast_auc(y[idx[a]], p[idx[a]]) - fast_auc(y[idx[b]], p[idx[b]])
            lo90, hi90 = np.percentile(d, [5, 95])
            rows.append(
                dict(
                    group_a=a,
                    group_b=b,
                    n_a=len(idx[a]),
                    n_b=len(idx[b]),
                    delta=est,
                    ci95_lo=np.percentile(d, 2.5),
                    ci95_hi=np.percentile(d, 97.5),
                    ci90_lo=lo90,
                    ci90_hi=hi90,
                    p_boot=min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())),
                    equivalent=bool(lo90 > -margin and hi90 < margin),
                )
            )
    return pd.DataFrame(rows)


def calibration_metrics(y, p, n_bins=10):
    """Calibration intercept (calibration-in-the-large, slope fixed at 1), calibration slope,
    Brier score and ECE (equal-frequency bins)."""
    import statsmodels.api as sm

    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p))
    try:
        slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
        intercept = sm.GLM(
            y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp
        ).fit().params[0]
    except Exception:
        slope = intercept = np.nan
    bins = pd.qcut(p, n_bins, labels=False, duplicates='drop')
    ece = sum(
        abs(y[bins == b].mean() - p[bins == b].mean()) * (bins == b).mean()
        for b in np.unique(bins)
    )
    return dict(
        cal_intercept=intercept,
        cal_slope=slope,
        brier=float(np.mean((p - y) ** 2)),
        ece=float(ece),
    )


def model_based_concordance(p):
    """Expected AUROC if the model were perfectly calibrated in this group (van Klaveren et al.):
    the discrimination the case mix alone allows. Observed AUROC well below it means the
    predictor-outcome relation differs in this group, not just a narrower case mix."""
    p = np.asarray(p, float)
    pi, pj = p[:, None], p[None, :]
    num = np.where(pi > pj, pi * (1 - pj), 0) + np.where(pi < pj, pj * (1 - pi), 0)
    num += np.where(pi == pj, 0.5 * (pi * (1 - pj) + pj * (1 - pi)), 0)
    den = pi * (1 - pj) + pj * (1 - pi)
    iu = np.triu_indices(len(p), 1)
    return float(num[iu].sum() / den[iu].sum())
