"""Alternative MIMIC-IV care measures for a sensitivity analysis (oral care including swabs).

The primary measures are those of the dpsdc package (https://github.com/jhn-nt/dpsdc), which count
Oral Care entries except "Swab". This script counts all oral-care entries; see
results/revision_2026-12-11/README.md.

Inputs (in data/, produced by the BigQuery queries in sql/mimic_care_extraction.sql):
  mimic_care_events.csv  stay_id, itemid, offset_min (minutes from ICU admission), value
                         (optional: caregiver_id)
  mimic_vent.csv         stay_id, itemid, start_min, end_min (procedureevents 225792/225794)
  care_phenotypes_data/{mouthcare,turningcare}/  original cohort extracts (cohort, sofa, vitals,
                         lab, gcs, ...)

Output: data/care_phenotypes_data_rebuilt/{mouthcare,turningcare}/ with a new proxy.pkl and the
other files copied unchanged. Point PH / DATA in main/revision_analysis.ipynb at that folder.

Definition
  events      Oral Care (itemid 226168) for mouthcare, Turn (224082) for turning; one event per
              charted minute; entries recorded as "Patient refused", "Deferred" or "Turns by Self"
              (or missing values) are not care.
  window      consecutive 24-hour periods from the start of the FIRST invasive ventilation episode
              (procedureevents 225792); only events charted during that episode count; any final
              incomplete period extending past episode end is dropped.
  interval    for each period with at least one event, 24 h / number of events; averaged per patient.
  cohort      original cohort stays from OLD/{ph}/proxy.pkl (note: stays whose only Oral Care
              records were "Swab" are absent from the non-swab primary extract).
"""

import os
import shutil
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.path.join(ROOT, 'data')
OLD = os.path.join(DATA, 'care_phenotypes_data')
NEW = os.path.join(DATA, 'care_phenotypes_data_rebuilt')
ITEM = {'mouthcare': 226168, 'turningcare': 224082}
NOT_CARE = {'Patient refused', 'Deferred', 'Turns by Self'}


def build_proxy_table(ev, vent, itemid, stays=None):
    """Build per-stay per-24h-period proxy table over the first invasive ventilation episode."""
    iv_all = vent[vent.itemid == 225792][['stay_id', 'start_min', 'end_min']].dropna()
    first_iv = (
        iv_all.sort_values(['stay_id', 'start_min', 'end_min'])
        .drop_duplicates('stay_id', keep='first')
        .rename(columns={'start_min': 'vstart', 'end_min': 'vend'})
    )
    mask = (ev.itemid == itemid) & ev.value.notna() & (~ev.value.isin(NOT_CARE))
    if stays is not None:
        mask = mask & ev.stay_id.isin(stays)
    e = ev.loc[mask].drop_duplicates(['stay_id', 'offset_min'])
    j = e.merge(first_iv, on='stay_id', how='inner')
    j = j[(j.offset_min >= j.vstart) & (j.offset_min <= j.vend)].copy()
    j['day'] = ((j.offset_min - j.vstart) // 1440 + 1).astype(int)
    # Retain only complete 24-hour periods wholly within the first ventilation episode.
    j = j[j.vstart + j.day * 1440 <= j.vend].copy()
    agg_dict = {'item_volume': ('offset_min', 'size')}
    if 'caregiver_id' in j.columns:
        agg_dict['n_caregivers'] = ('caregiver_id', 'nunique')
    p = j.groupby(['stay_id', 'day']).agg(**agg_dict).reset_index()
    p['average_item_interval'] = 24.0 / p['item_volume']
    if 'n_caregivers' not in p.columns:
        p['n_caregivers'] = np.nan
    return p[['stay_id', 'day', 'average_item_interval', 'item_volume', 'n_caregivers']]


def build(data_dir=DATA, old_dir=OLD, new_dir=NEW):
    ev = pd.read_csv(os.path.join(data_dir, 'mimic_care_events.csv'))
    vent = pd.read_csv(os.path.join(data_dir, 'mimic_vent.csv'))
    for ph, item in ITEM.items():
        stays = set(pd.read_pickle(os.path.join(old_dir, ph, 'proxy.pkl')).stay_id)
        p = build_proxy_table(ev, vent, item, stays=stays)
        out = os.path.join(new_dir, ph)
        os.makedirs(out, exist_ok=True)
        for fname in os.listdir(os.path.join(old_dir, ph)):
            if fname != 'proxy.pkl':
                shutil.copy2(os.path.join(old_dir, ph, fname), os.path.join(out, fname))
        p.to_pickle(os.path.join(out, 'proxy.pkl'))
        print(
            f'{ph}: {p.stay_id.nunique()} of {len(stays)} stays, median interval '
            f'{p.groupby("stay_id").average_item_interval.mean().median():.2f} h'
        )


if __name__ == '__main__':
    build()
