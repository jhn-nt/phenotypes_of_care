"""Robustness summary helpers over multi-seed out-of-fold predictions."""

import numpy as np
import pandas as pd

try:
    from .stats import QUARTILES, Y, _slope, bootstrap_quartile_trend, fast_auc
except ImportError:  # pragma: no cover - script/notebook sys.path import
    from stats import QUARTILES, Y, _slope, bootstrap_quartile_trend, fast_auc


def seed_cols(df, model):
    return sorted(
        [c for c in df if c.startswith(f'p_{model}_s')],
        key=lambda c: int(c.split('_s')[-1]),
    )


def per_seed_table(df):
    """AUROC per quartile, Q1-Q4 difference and slope, for each seed and model."""
    rows = []
    for model in ['conv', 'ref']:
        for col in seed_cols(df, model):
            aucs = np.array([
                fast_auc(df.loc[df.quartile == q, Y], df.loc[df.quartile == q, col])
                for q in QUARTILES
            ])
            rows.append(
                dict(
                    model=model,
                    seed=int(col.split('_s')[-1]),
                    **dict(zip(QUARTILES, aucs)),
                    q1_q4=aucs[0] - aucs[3],
                    slope=_slope(aucs),
                )
            )
    return pd.DataFrame(rows)


def seed_average(df):
    out = df.copy()
    out['p_conv'] = df[seed_cols(df, 'conv')].mean(axis=1)
    out['p_ref'] = df[seed_cols(df, 'ref')].mean(axis=1)
    return out


def summarise_spec(df, n_boot=2000, boot_seed=0):
    """One row: seed-averaged predictions with patient-level bootstrap, plus spread across seeds."""
    ps = per_seed_table(df)
    sa = seed_average(df)
    bt = bootstrap_quartile_trend(sa, n_boot=n_boot, seed=boot_seed)
    ref = ps[ps.model == 'ref'].set_index('seed')
    conv = ps[ps.model == 'conv'].set_index('seed')
    diff = ref['slope'] - conv['slope']
    row = dict(n=len(df))
    for q in QUARTILES:
        row[f'ref_{q}'] = bt.loc[f'ref_{q}', 'est']
        row[f'conv_{q}'] = bt.loc[f'conv_{q}', 'est']
    for key, label in [
        ('q1_q4_ref', 'ref_Q1_minus_Q4'),
        ('q1_q4_conv', 'conv_Q1_minus_Q4'),
        ('slope_ref', 'ref_slope'),
        ('slope_conv', 'conv_slope'),
        ('slope_diff_ref_minus_conv', 'slope_diff'),
    ]:
        row[label] = bt.loc[key, 'est']
        row[f'{label}_lo'] = bt.loc[key, 'lo']
        row[f'{label}_hi'] = bt.loc[key, 'hi']
        row[f'{label}_p'] = bt.loc[key, 'p_boot']
    row['seeds_ref_slope_min'] = ref['slope'].min()
    row['seeds_ref_slope_max'] = ref['slope'].max()
    row['seeds_ref_q1q4_min'] = ref['q1_q4'].min()
    row['seeds_ref_q1q4_max'] = ref['q1_q4'].max()
    row['seeds_share_ref_slope_neg'] = (ref['slope'] < 0).mean()
    row['seeds_share_slope_diff_neg'] = (diff < 0).mean()
    return row, ps
