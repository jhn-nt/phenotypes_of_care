"""Alternative MIMIC-IV care measures for a sensitivity analysis (oral care including swabs).

The primary measures are those of the dpsdc package (https://github.com/jhn-nt/dpsdc), which count
Oral Care entries except "Swab". This script counts all oral-care entries; see
results/revision_2026-12-11/README.md.

Inputs (in data/, produced by the BigQuery queries in sql/mimic_care_extraction.sql):
  mimic_care_events.csv  stay_id, itemid, offset_min (minutes from ICU admission), value
  mimic_vent.csv         stay_id, itemid, start_min, end_min (procedureevents 225792/225794)
  care_phenotypes_data/{mouthcare,turningcare}/  original cohort extracts (cohort, sofa, vitals, lab, gcs, ...)

Output: data/care_phenotypes_data_rebuilt/{mouthcare,turningcare}/ with a new proxy.pkl and the
other files copied unchanged. Point PH / DATA in main/revision_analysis.ipynb at that folder.

Definition
  events      Oral Care (itemid 226168) for mouthcare, Turn (224082) for turning; one event per charted
              minute; entries recorded as "Patient refused", "Deferred" or "Turns by Self" are not care.
  window      consecutive 24-hour periods from the start of the first invasive ventilation episode
              (procedureevents 225792); only events charted during an invasive ventilation episode count;
              the final incomplete period is dropped.
  interval    for each period with at least one event, 24 h / number of events; averaged per patient.
  cohort      the original cohort stays; stays without any complete period with a charted event drop out.
"""
import os, shutil
import numpy as np, pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA = os.path.join(ROOT, 'data')
OLD = os.path.join(DATA, 'care_phenotypes_data')
NEW = os.path.join(DATA, 'care_phenotypes_data_rebuilt')
ITEM = {'mouthcare': 226168, 'turningcare': 224082}
NOT_CARE = {'Patient refused', 'Deferred', 'Turns by Self'}


def build():
    ev = pd.read_csv(os.path.join(DATA, 'mimic_care_events.csv'))
    vent = pd.read_csv(os.path.join(DATA, 'mimic_vent.csv'))
    iv = vent[vent.itemid == 225792][['stay_id', 'start_min', 'end_min']].dropna()
    vwin = iv.groupby('stay_id').agg(vstart=('start_min', 'min'), vend=('end_min', 'max'))
    for ph, item in ITEM.items():
        stays = set(pd.read_pickle(os.path.join(OLD, ph, 'proxy.pkl')).stay_id)
        e = ev[(ev.itemid == item) & ev.stay_id.isin(stays) & ~ev.value.isin(NOT_CARE)]
        e = e.drop_duplicates(['stay_id', 'offset_min'])
        j = e.merge(iv, on='stay_id')
        j = j[(j.offset_min >= j.start_min) & (j.offset_min <= j.end_min)].drop_duplicates(['stay_id', 'offset_min'])
        j = j.merge(vwin, on='stay_id')
        j['day'] = (j.offset_min - j.vstart) // 1440 + 1
        j = j[j.vstart + j.day * 1440 <= j.vend]
        p = j.groupby(['stay_id', 'day']).size().rename('item_volume').reset_index()
        p['average_item_interval'] = 24.0 / p.item_volume
        p['n_caregivers'] = np.nan
        out = os.path.join(NEW, ph); os.makedirs(out, exist_ok=True)
        for f in os.listdir(os.path.join(OLD, ph)):
            if f != 'proxy.pkl':
                shutil.copy2(os.path.join(OLD, ph, f), os.path.join(out, f))
        p[['stay_id', 'day', 'average_item_interval', 'item_volume', 'n_caregivers']].to_pickle(os.path.join(out, 'proxy.pkl'))
        print(f'{ph}: {p.stay_id.nunique()} of {len(stays)} stays, median interval '
              f'{p.groupby("stay_id").average_item_interval.mean().median():.2f} h')


if __name__ == '__main__':
    build()
