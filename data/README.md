# Data

No data files are included in this repository. MIMIC-IV and eICU-CRD are credentialed PhysioNet databases whose Data Use Agreements (DUAs) prohibit redistribution of patient-level records.

BigQuery extraction queries are provided in:
- [`sql/mimic_extraction.sql`](../sql/mimic_extraction.sql): primary MIMIC-IV v3.1 cohort, non-swab care-event proxy (upstream [`dpsdc`](https://github.com/jhn-nt/dpsdc) rules), and baseline predictor queries.
- [`sql/mimic_care_extraction.sql`](../sql/mimic_care_extraction.sql): raw charted Oral Care / Turn events and ventilation episodes consumed by `src/build_mimic_care.py` for the swab-inclusive sensitivity analysis (`results/revision_2026-12-11/`).
- [`sql/eicu_extraction.sql`](../sql/eicu_extraction.sql): eICU-CRD v2.0 cohort, daily glucose/pain counts, and insulin-infusion tables (`eicu_cohort.csv`, `eicu_glucose_daily.csv`, `eicu_pain_daily.csv`, `eicu_insulin.csv`).

This document describes the local `.pkl` and `.csv` schemas expected by `src/carepheno.py`, `main/revision_analysis.ipynb`, and the CLI pipelines in `scripts/`.

## Access

Both databases are hosted on PhysioNet and require a PhysioNet account, CITI "Data or Specimens Only Research" training, and a signed DUA per dataset:

- MIMIC-IV v3.1: https://physionet.org/content/mimiciv/3.1/ (`doi:10.13026/kpb9-mt58`)
- eICU Collaborative Research Database v2.0 (eICU-CRD): https://physionet.org/content/eicu-crd/2.0/ (`doi:10.13026/C2WM1R`)

---

## MIMIC-IV v3.1

**Source.** Beth Israel Deaconess Medical Center, all MIMIC-IV v3.1 admission-year groups (2008-2022: `2008 - 2010` through `2020 - 2022`), linked by `stay_id` (`mimiciv_3_1_hosp`, `mimiciv_3_1_icu`, `mimiciv_3_1_derived`). Note: the committed `results/revision_2026-12-*` outputs and the cohort counts below were produced with the earlier 2008-2019 window and have not yet been re-run on the full window.

**Inclusion.** Adult ICU stays with invasive mechanical ventilation (`>=24 h` / first invasive ventilation episode), first-day weight in `(10, 250)` kg, and at least one documented event of the target care process. Keeping the first eligible ICU stay per patient (ordered by `intime`) yields the primary cohorts of **7,771** patients (mouthcare) and **7,943** patients (turning); pre-deduplication extracts contained 8,675 and 8,893 stays (~10.5% repeat stays).

**Care definitions.**
- **Primary (`dpsdc` rules, `results/revision_2026-12-09/`):** `chartevents` Oral Care (`itemid = 226168`) **excluding `"Swab"`** (mouthcare) and Turn (`itemid = 224082`) (turning), charted during the first invasive ventilation episode on full calendar days (intubation and extubation calendar dates excluded). For each calendar day with `>=1` event, `average_item_interval = 24 / events` (hours), averaged across days with events.
- **Swab-inclusive sensitivity (`sql/mimic_care_extraction.sql` + `src/build_mimic_care.py`, `results/revision_2026-12-11/`):** all Oral Care entries **including `"Swab"`** (52% of records; excluding `"Patient refused"` and `"Deferred"`), and Turn entries excluding `"Turns by Self"`, over complete 24-hour periods from start of first invasive ventilation (`procedureevents 225792`), yielding 7,634 (mouthcare) and 7,806 (turning) patients.

**Severity and quartiles.** Total SOFA score stratified into Low (0-6), Medium (7-11), and High (>=12). Smaller `average_item_interval` denotes more frequent care (Q1 most frequent to Q4 least frequent). The primary specification forms quartiles within `(severity, anchor_year_group)`; sensitivity analyses evaluate across-stratum, within-SOFA-point, within-ICU-unit, and within-unit-by-era quartiles (`min_cell = 8`).

### Expected local directory layout

Place pickled tables keyed on `stay_id` under `data/care_phenotypes_data/{mouthcare,turningcare}/` (or pass via `MOUTHCARE_DIR` / `TURNING_DIR`):

```text
data/care_phenotypes_data/<mouthcare or turningcare>/
├── cohort.pkl          # (or cohort_v2.pkl if linked separately)
│                       # required: stay_id, subject_id, intime, hospital_expire_flag, race
│                       # recommended: hadm_id, outtime, deathtime, anchor_year_group,
│                       #   first_careunit, admission_age, gender, los_icu, insurance
├── sofa.pkl            # SOFA total + six organ-system subscores
├── vitals.pkl          # heart_rate, mbp, temperature, resp_rate (min/max/mean), glucose_min/max
├── lab.pkl             # hematocrit, wbc, creatinine, bun, sodium, albumin,
│                       #   bilirubin_total, bicarbonate, glucose (min/max)
├── gcs.pkl             # gcs_min
├── proxy.pkl           # stay_id, day, average_item_interval (hours), item_volume, n_caregivers
└── comorbidities.pkl   # charlson_comorbidity_index (optional)
```

### Predictors: 35 (primary) vs 37 (sensitivity)

- **Primary (35 predictors):** 6 SOFA organ subscores (`respiration`, `cardiovascular`, `liver`, `coagulation`, `renal`, `cns`), 12 vital-sign summaries (`heart_rate`, `mbp`, `temperature`, `resp_rate` min/max/mean), 16 laboratory summaries (`hematocrit`, `wbc`, `creatinine`, `bun`, `sodium`, `albumin`, `bilirubin_total`, `bicarbonate` min/max), and `gcs_min`. Because `glucose_min`/`glucose_max` appear in both `vitals.pkl` and `lab.pkl`, the un-renamed merge yields 35 predictors (`lab_glucose=False`).
- **Sensitivity (37 predictors):** renames `glucose_min_y`/`glucose_max_y` from `lab.pkl` (`lab_glucose=True` in `src/carepheno.py` or `--include-glucose` in `scripts/run_mimic_analysis.py`).

Composite total `SOFA`, care frequency (`average_item_interval`), and `race` never enter model predictors.

---

## eICU-CRD v2.0

**Source.** eICU Collaborative Research Database v2.0 (2014-2015, 208 US hospitals).

**Inclusion.** Adult ICU stays (`>=24 h`) with a positive APACHE IVa score (`apachescore > 0`), known hospital discharge status (`Alive` / `Expired`), and at least one documented event of the care process. Keeping the first eligible stay per `uniquepid` (ordered by `stay_rank`: `hospitaldischargeyear, patienthealthsystemstayid, unitvisitnumber, patientunitstayid`) within the pre-specified APACHE IVa windows yields **49,893** patients across **188** hospitals (glycemic monitoring, APACHE IVa 50-125) and **18,428** patients across **94** hospitals (pain reassessment, APACHE IVa 50-95). Within-hospital stratification (`min_cell = 8` per 10-point band x hospital) retains 48,373 patients (168 hospitals) and 18,045 patients (78 hospitals). Full-range APACHE IVa tertiles (`Low`, `Medium`, `High`) are evaluated across all eligible stays (`results/revision_2026-12-09/eicu_robustness_summary.csv`).

**Care definitions (`sql/eicu_extraction.sql`).**
- **Glycemic monitoring:** serum/bedside glucose from `lab` (`'glucose'`, `'bedside glucose'`) combined with `nursecharting` (`'Bedside Glucose'`), deduplicated to one event per stay-minute.
- **Pain reassessment:** exact `'Pain Score'` entries under `'Pain Score/Goal'` in `nursecharting` (pain goals excluded).
- Daily interval = `24.0 / n_events` (hours) over consecutive 24-hour periods from ICU admission (`0 <= offset < unitdischargeoffset`), averaged across days with `>=1` event.

### Expected local directory layout

Place the four CSVs produced by [`sql/eicu_extraction.sql`](../sql/eicu_extraction.sql) under `data/eicu/` (or pass via `EICU_DATA_DIR`):

```text
data/eicu/
├── eicu_cohort.csv          # Q1: stay/hospital/patient metadata, apache_iva, 20 aps_* predictors, intubated/vent
├── eicu_glucose_daily.csv   # Q2: patientunitstayid, day, n_events
├── eicu_pain_daily.csv      # Q3: patientunitstayid, day, n_events
└── eicu_insulin.csv         # Q4: patientunitstayid, first_insulin_offset, insulin_day1
```

Both `src/carepheno.py:load_eicu` and `scripts/run_eicu_validation.py:load_eicu_phenotype` consume this 4-CSV layout directly (intervals already in hours). For backward compatibility, `scripts/` also accepts legacy single-CSV extracts (`feats_glucose.csv` / `feats_pain.csv` or `glucose_combined.csv` / `pain_combined.csv`).

### Predictors (20)

The 20 day-one APACHE IVa Acute Physiology Score components (`aps_eyes`, `aps_motor`, `aps_verbal`, `aps_urine`, `aps_wbc`, `aps_temperature`, `aps_respiratoryrate`, `aps_sodium`, `aps_heartrate`, `aps_meanbp`, `aps_ph`, `aps_hematocrit`, `aps_creatinine`, `aps_albumin`, `aps_pao2`, `aps_pco2`, `aps_bun`, `aps_glucose`, `aps_bilirubin`, `aps_fio2`). Sentinel `-1` values are converted to `NULL`/`NaN` and median-imputed within training folds. Treatment variables (`intubated`, `vent`, `dialysis`, insulin) never enter predictors.

---

## Calibration, outcome, and privacy

- **Calibration:** Held-out 15% stratified split separated before XGBoost fitting, calibrated via Platt scaling (`LogisticRegression(C=1.0)` on predicted probabilities).
- **Outcome:** `hospital_expire_flag` (0/1).
- **Privacy:** Zero patient-level records are committed. Aggregate tables under `results/revision_2026-12-*/` suppress any subgroup cell with implied count `< 10` (`quartile_characteristics.csv`).
