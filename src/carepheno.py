"""Care-phenotype analysis pipeline (MIMIC-IV and eICU-CRD).

Reproduces the model code of main/care_phenotypes_mimic.ipynb (configurations 1-4) as functions,
so that sensitivity analyses, controls, repeated seeds and new statistics are one call each.

Typical use
-----------
    from src.carepheno import load_cohort, assign_quartiles, run_cv
    df    = load_cohort('data/care_phenotypes_data/mouthcare')
    data  = assign_quartiles(df)
    preds = run_cv(data, seed=42)          # one row per patient, out-of-fold predictions

Metrics are computed from `preds` with the functions in src/stats.py.
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PATIENT_ID, MORTALITY, FREQ_COL, SOFA_COL, RACE_COL = (
    'stay_id',
    'hospital_expire_flag',
    'average_item_interval',
    'SOFA',
    'race',
)
QUARTILES = ['Q1', 'Q2', 'Q3', 'Q4']
SEVERITY_LABELS = ['Low', 'Medium', 'High']
SEVERITY_CUTS = [-1, 6, 11, 999]
LODS_COLS = ['respiration', 'cardiovascular', 'liver', 'coagulation', 'renal', 'cns']
APSIII_COLS = [
    'heart_rate_min', 'heart_rate_max', 'heart_rate_mean',
    'mbp_min', 'mbp_max', 'mbp_mean',
    'temperature_min', 'temperature_max', 'temperature_mean',
    'resp_rate_min', 'resp_rate_max', 'resp_rate_mean',
    'hematocrit_min', 'hematocrit_max', 'wbc_min', 'wbc_max',
    'creatinine_min', 'creatinine_max', 'bun_min', 'bun_max',
    'sodium_min', 'sodium_max', 'albumin_min', 'albumin_max',
    'bilirubin_total_min', 'bilirubin_total_max',
    'glucose_min', 'glucose_max', 'bicarbonate_min', 'bicarbonate_max', 'gcs_min',
]
FEATURE_COLS = LODS_COLS + APSIII_COLS
RACE_LABELS = ['White', 'Black', 'Hispanic/Latino', 'Asian']
RACE_EXCLUDE = {'UNKNOWN', 'UNABLE TO OBTAIN', 'PATIENT DECLINED TO ANSWER'}


def _race_group(r):
    if not isinstance(r, str) or r in RACE_EXCLUDE:
        return np.nan
    if r.startswith('WHITE') or r == 'PORTUGUESE':
        return 'White'
    if r.startswith('BLACK'):
        return 'Black'
    if r.startswith('HISPANIC') or r == 'SOUTH AMERICAN':
        return 'Hispanic/Latino'
    if r.startswith('ASIAN'):
        return 'Asian'
    return np.nan


def load_cohort(folder, dedup=True, exposure='stay', lab_glucose=False):
    """One row per analytic ICU stay (or per patient if dedup), as in notebook cell 5.

    exposure: 'stay' (all ICU days), 'day1', or 'day1_2' for the care-frequency measure.
    lab_glucose: glucose is in both vitals.pkl and lab.pkl, so the notebook merge renames it to
        glucose_*_x / glucose_*_y and the model silently runs without glucose (35 features).
    """
    def rd(name):
        return pd.read_pickle(os.path.join(folder, f'{name}.pkl'))

    v2 = os.path.join(folder, 'cohort_v2.pkl')
    cohort = pd.read_pickle(v2) if os.path.exists(v2) else rd('cohort')
    proxy_full = rd('proxy')
    if exposure == 'day1':
        proxy = proxy_full[proxy_full['day'] == 1]
    elif exposure == 'day1_2':
        proxy = proxy_full[proxy_full['day'] <= 2]
    elif exposure == 'stay':
        proxy = proxy_full
    else:
        raise ValueError(exposure)

    pagg = proxy.groupby(PATIENT_ID).agg(
        average_item_interval=('average_item_interval', 'mean'),
        item_volume=('item_volume', 'sum'),
        n_caregivers=('n_caregivers', 'mean'),
        icu_days=('day', 'count'),
    ).reset_index()

    keep = [
        c for c in [
            PATIENT_ID, 'subject_id', 'hadm_id', 'intime', 'outtime', 'deathtime',
            MORTALITY, 'admission_age', 'gender', 'los_icu', RACE_COL, 'first_careunit',
            'anchor_year_group', 'insurance', 'language', 'admission_location',
        ]
        if c in cohort.columns
    ]
    m = cohort[keep].copy()
    for name in ['sofa', 'vitals', 'lab', 'gcs', 'comorbidities']:
        path = os.path.join(folder, f'{name}.pkl')
        if os.path.exists(path):
            m = m.merge(
                pd.read_pickle(path).drop(columns=['subject_id', 'hadm_id'], errors='ignore'),
                on=PATIENT_ID,
                how='left',
            )

    # The analytic cohort is defined by the whole-stay proxy (stays with documented care events);
    # the exposure window only changes the value of the care-frequency measure.
    full = proxy_full.groupby(PATIENT_ID).size().rename('_has_care').reset_index()
    m = m.merge(full, on=PATIENT_ID, how='inner').drop(columns='_has_care')
    m = m.merge(pagg, on=PATIENT_ID, how='left')

    if lab_glucose:
        m = m.rename(columns={'glucose_min_y': 'glucose_min', 'glucose_max_y': 'glucose_max'})

    for col in ['intime', 'outtime', 'deathtime']:
        if col in m.columns:
            m[col] = pd.to_datetime(m[col], errors='coerce')

    if dedup:
        missing = [c for c in ('subject_id', 'intime') if c not in m.columns]
        if missing:
            raise KeyError(
                f"First-stay deduplication requires columns {missing} in cohort table "
                "(re-extract using updated sql/mimic_extraction.sql)."
            )
        m = m.sort_values(['subject_id', 'intime', PATIENT_ID]).drop_duplicates(
            'subject_id', keep='first'
        )

    m['race_group'] = m[RACE_COL].map(_race_group) if RACE_COL in m.columns else np.nan
    if {'deathtime', 'intime'}.issubset(m.columns):
        m['hours_to_death'] = (m['deathtime'] - m['intime']).dt.total_seconds() / 3600
    else:
        m['hours_to_death'] = np.nan
    if {'outtime', 'intime'}.issubset(m.columns):
        m['icu_hours'] = (m['outtime'] - m['intime']).dt.total_seconds() / 3600
    elif 'los_icu' in m.columns:
        m['icu_hours'] = pd.to_numeric(m['los_icu'], errors='coerce') * 24.0
    else:
        m['icu_hours'] = np.nan
    return m.reset_index(drop=True)


def assign_quartiles(df, scheme='stratum', min_cell=8):
    """Care-frequency quartiles within SOFA stratum (notebook cell 7).

    scheme: 'stratum' | 'sofa_point' (within each SOFA value) | 'unit' (within stratum x ICU unit) |
            'era' (within stratum x anchor_year_group) | 'unit_era' (within stratum x unit x era).
    Patients without a care-frequency value (e.g. no events in the exposure window) are dropped.
    """
    out = df.copy()
    out = out.dropna(subset=[MORTALITY, FREQ_COL]).copy()
    out[MORTALITY] = out[MORTALITY].astype(int)
    for col in [f for f in FEATURE_COLS if f in out.columns] + [FREQ_COL, SOFA_COL]:
        out[col] = pd.to_numeric(out[col], errors='coerce').astype(float)
    out['severity'] = pd.cut(out[SOFA_COL], bins=SEVERITY_CUTS, labels=SEVERITY_LABELS).astype(str)
    out = out[out[SOFA_COL].notna()].copy()
    keys = {
        'stratum': ['severity'],
        'sofa_point': ['severity', SOFA_COL],
        'unit': ['severity', 'first_careunit'],
        'era': ['severity', 'anchor_year_group'],
        'unit_era': ['severity', 'first_careunit', 'anchor_year_group'],
    }[scheme]

    def _rq(x):
        if len(x) < min_cell:
            return pd.Series(np.nan, index=x.index)
        return pd.qcut(x.rank(method='first'), q=4, labels=QUARTILES).astype(str)

    out['quartile'] = out.groupby(keys, group_keys=False)[FREQ_COL].transform(_rq)
    out = out.dropna(subset=['quartile']).reset_index(drop=True)
    return out


# models
def train_xgb(X, y, seed):
    """Notebook train_xgb: early-stopping probe on 15%, refit on all X with best n_estimators."""
    import xgboost as xgb

    neg, pos = (y == 0).sum(), (y == 1).sum()
    base = dict(
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        gamma=1.0,
        reg_alpha=0.5,
        reg_lambda=2.0,
        scale_pos_weight=neg / pos if pos else 1,
        eval_metric='logloss',
        random_state=seed,
        n_jobs=-1,
    )
    try:
        Xtr, Xv, ytr, yv = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
    except ValueError:
        Xtr, Xv, ytr, yv = train_test_split(X, y, test_size=0.15, random_state=seed)
    probe = xgb.XGBClassifier(n_estimators=500, early_stopping_rounds=20, **base)
    probe.fit(Xtr, ytr, eval_set=[(Xv, yv)], verbose=False)
    m = xgb.XGBClassifier(n_estimators=probe.best_iteration + 1, **base)
    m.fit(X, y)
    return m


def train_logreg(X, y, seed):
    m = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced', random_state=seed),
    )
    m.fit(X, y)
    return m


def _platt(y, raw):
    if len(np.unique(y)) < 2 or len(y) < 10:
        return None
    return LogisticRegression(C=1.0, max_iter=1000).fit(np.asarray(raw).reshape(-1, 1), y)


def _apply(cal, raw):
    return raw if cal is None else cal.predict_proba(np.asarray(raw).reshape(-1, 1))[:, 1]


def _fit_calibrated(X, y, seed, calib, learner):
    """calib='holdout': 15% removed before training (fixed); 'insample': submitted version."""
    fit = train_xgb if learner == 'xgb' else train_logreg
    if calib == 'holdout':
        try:
            Xf, Xc, yf, yc = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
        except ValueError:
            Xf, Xc, yf, yc = train_test_split(X, y, test_size=0.15, random_state=seed)
        m = fit(Xf, yf, seed)
    elif calib == 'insample':
        m = fit(X, y, seed)
        try:
            _, Xc, _, yc = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
        except ValueError:
            _, Xc, _, yc = train_test_split(X, y, test_size=0.15, random_state=seed)
    else:
        raise ValueError(calib)
    return m, _platt(np.asarray(yc), m.predict_proba(Xc)[:, 1])


def run_cv(
    data,
    seed=42,
    calib='holdout',
    ref_group='Q1',
    learner='xgb',
    n_folds=5,
    feats=None,
    strata=None,
):
    """5-fold CV within each severity stratum; returns one row per patient with out-of-fold
    calibrated predictions of the conventional model (p_conv, all quartiles) and of the
    reference model (p_ref, trained on `ref_group` only).

    ref_group: 'Q1' (TRM), 'Q4' (mirror control) or 'random' (random 25% of the training fold,
    same size as Q1: size control).
    """
    rows = []
    if feats is None:
        feats = [f for f in FEATURE_COLS if f in data.columns]
    for sev in (strata or SEVERITY_LABELS):
        d = data[data['severity'] == sev].reset_index(drop=True)
        if len(d) < 80:
            continue
        strat = d['quartile'] + '_' + d[MORTALITY].astype(str)
        if strat.value_counts().min() < n_folds:
            strat = d[MORTALITY].astype(str)
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(skf.split(d, strat.values)):
            trn, tst = d.iloc[tr], d.iloc[te]
            med = trn[feats].median()
            mA, cA = _fit_calibrated(
                trn[feats].fillna(med).fillna(0.0), trn[MORTALITY], seed, calib, learner
            )
            if ref_group in QUARTILES:
                ref = trn[trn['quartile'] == ref_group]
            elif ref_group == 'random':
                n_q1 = (trn['quartile'] == 'Q1').sum()
                ref = trn.sample(n=n_q1, random_state=seed * 100 + k)
            else:
                raise ValueError(ref_group)
            rmed = ref[feats].median()
            mB, cB = _fit_calibrated(
                ref[feats].fillna(rmed).fillna(0.0), ref[MORTALITY], seed, calib, learner
            )
            out = tst[[PATIENT_ID]].copy()
            out['p_conv'] = _apply(cA, mA.predict_proba(tst[feats].fillna(med).fillna(0.0))[:, 1])
            out['p_ref'] = _apply(cB, mB.predict_proba(tst[feats].fillna(rmed).fillna(0.0))[:, 1])
            out['fold'] = k
            out['in_ref_train_group'] = (
                (tst['quartile'] == ref_group).values if ref_group in QUARTILES else False
            )
            rows.append(out)
    preds = pd.concat(rows, ignore_index=True)
    meta = ['severity', 'quartile', MORTALITY, 'race_group', 'gender', 'insurance', 'first_careunit']
    return preds.merge(
        data[[PATIENT_ID] + [c for c in meta if c in data.columns]], on=PATIENT_ID, how='left'
    )


# eICU-CRD
APS_COLS = [
    'aps_eyes', 'aps_motor', 'aps_verbal', 'aps_urine', 'aps_wbc', 'aps_temperature',
    'aps_respiratoryrate', 'aps_sodium', 'aps_heartrate', 'aps_meanbp', 'aps_ph', 'aps_hematocrit',
    'aps_creatinine', 'aps_albumin', 'aps_pao2', 'aps_pco2', 'aps_bun', 'aps_glucose',
    'aps_bilirubin', 'aps_fio2',
]
EICU_RACE = {
    'Caucasian': 'White',
    'African American': 'Black',
    'Hispanic': 'Hispanic/Latino',
    'Asian': 'Asian',
}


def load_eicu(data_dir, phenotype, exposure='stay'):
    """One row per patient: first eligible ICU stay with >= 1 documented event of the phenotype
    (sql/eicu_extraction.sql). Care frequency = mean over ICU days of 24 / events that day, as in MIMIC.
    phenotype: 'glucose' | 'pain'.  exposure: 'stay' | 'day1'."""
    co = pd.read_csv(os.path.join(data_dir, 'eicu_cohort.csv'))
    ev_full = pd.read_csv(os.path.join(data_dir, f'eicu_{phenotype}_daily.csv'))
    if exposure == 'day1':
        ev = ev_full[ev_full['day'] == 1].copy()
    elif exposure == 'stay':
        ev = ev_full.copy()
    else:
        raise ValueError(exposure)
    ev['interval'] = 24.0 / ev['n_events']
    agg = ev.groupby('patientunitstayid').agg(
        average_item_interval=('interval', 'mean'),
        item_volume=('n_events', 'sum'),
        icu_days_with_events=('day', 'count'),
    ).reset_index()
    has_any = ev_full['patientunitstayid'].unique()
    d = co[co['patientunitstayid'].isin(has_any)].copy()
    d = d.sort_values(['uniquepid', 'stay_rank']).drop_duplicates('uniquepid', keep='first')
    d = d.merge(agg, on='patientunitstayid', how='left')
    ins_path = os.path.join(data_dir, 'eicu_insulin.csv')
    if os.path.exists(ins_path):
        ins = pd.read_csv(ins_path)
        d['insulin_infusion'] = d['patientunitstayid'].isin(ins['patientunitstayid'])
    else:
        d['insulin_infusion'] = False
    d['race_group'] = d['ethnicity'].map(EICU_RACE)
    d['ventilated'] = d[['intubated', 'vent']].fillna(0).max(axis=1) > 0
    # eICU has no death time; for decedents the hospital discharge offset is the time of death
    d['hours_to_death'] = np.where(d[MORTALITY] == 1, d['hospitaldischargeoffset'] / 60, np.nan)
    d[PATIENT_ID] = d['patientunitstayid']
    d['first_careunit'] = d['unittype']
    return d.reset_index(drop=True)


def assign_quartiles_eicu(df, lo, hi, scheme='band', band=10, min_cell=8, label='Window'):
    """Quartiles of care frequency within an APACHE IVa window, formed within 10-point APACHE bands
    (as in eicu_validation.ipynb). scheme: 'band' | 'band_hospital' (within band x hospital)."""
    d = df[(df['apache_iva'] >= lo) & (df['apache_iva'] < hi)].dropna(subset=[FREQ_COL]).copy()
    d[MORTALITY] = d[MORTALITY].astype(int)
    for col in APS_COLS + [FREQ_COL]:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors='coerce').astype(float)
    d['apache_band'] = ((d['apache_iva'] - lo) // band).astype(int)
    keys = {'band': ['apache_band'], 'band_hospital': ['apache_band', 'hospitalid']}[scheme]

    def _rq(x):
        if len(x) < min_cell:
            return pd.Series(np.nan, index=x.index)
        return pd.qcut(x.rank(method='first'), q=4, labels=QUARTILES).astype(str)

    d['quartile'] = d.groupby(keys, group_keys=False)[FREQ_COL].transform(_rq)
    d = d.dropna(subset=['quartile']).reset_index(drop=True)
    d['severity'] = label
    return d
