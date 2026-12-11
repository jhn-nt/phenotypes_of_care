# Data

No data files are included in this repository. MIMIC-IV and eICU-CRD are credentialed PhysioNet databases whose Data Use Agreements (DUAs) prohibit redistribution of patient-level records.

Cohort SQL queries are provided in [`sql/mimic_extraction.sql`](../sql/mimic_extraction.sql) and [`sql/eicu_extraction.sql`](../sql/eicu_extraction.sql). MIMIC-IV `.pkl` extracts can also be built using the upstream [`dpsdc`](https://github.com/jhn-nt/dpsdc) package with MIMIC-IV v3.1 BigQuery dataset names (`mimiciv_3_1_hosp`, `mimiciv_3_1_icu`, `mimiciv_3_1_derived`). This document describes the local `.pkl` and `.csv` schemas expected by `scripts/run_mimic_analysis.py`, `scripts/run_eicu_validation.py`, and `scripts/run_robustness_suite.py`.

## Access

Both databases are hosted on PhysioNet and require a PhysioNet account, CITI "Data or Specimens Only Research" training, and a signed DUA per dataset:

- MIMIC-IV v3.1: https://physionet.org/content/mimiciv/3.1/ (`doi:10.13026/kpb9-mt58`)
- eICU Collaborative Research Database v2.0 (eICU-CRD): https://physionet.org/content/eicu-crd/2.0/ (`doi:10.13026/C2WM1R`)

---

## MIMIC-IV (`main/care_phenotypes_mimic.ipynb`)

**Source.** Beth Israel Deaconess Medical Center, linked to MIMIC-IV v3.1 (admissions 2008-2019 in the analytic cohorts; 2020-2022 admissions excluded).

**Inclusion.** Adult ICU stays with at least 24 hours of invasive mechanical ventilation, a valid recorded weight, and at least one documented event for the target care process. Keeping the first eligible ICU stay per patient (`FIRST_STAY_ONLY = True`, ordered by `intime` then `stay_id`) yields the manuscript primary cohorts of 7,771 patients (mouthcare) and 7,943 patients (turning). Earlier all-stay pickled extracts prior to first-stay deduplication contained 8,675 (mouthcare) and 8,919 (turning) eligible stays.

**Severity.** Total SOFA score, stratified into Low (0-6), Medium (7-11), and High (>=12).

**Care phenotypes and interval units.** Mouthcare and patient repositioning (turning), operationalised via `average_item_interval` (mean interval in **hours** between documented care events per ICU day, averaged across each patient's ICU days). Smaller intervals denote more frequent care: Q1 (most frequent) to Q4 (least frequent). Quartiles are assigned deterministically by sorting on `(average_item_interval, stay_id)` prior to rank-based `qcut`, within `(severity, anchor_year_group)` when `WITHIN_ERA = True` and `anchor_year_group` is present (falling back to `severity` otherwise).

### Environment variables and expected file layout

Set `MOUTHCARE_DIR` and `TURNING_DIR` to the local folders containing pickled DataFrames keyed on `stay_id`:

```text
<MOUTHCARE_DIR or TURNING_DIR>/
├── cohort.pkl          # required: stay_id, hospital_expire_flag, race
│                       # optional metadata: subject_id, intime, anchor_year_group,
│                       #   first_careunit, admission_age, los_icu
├── sofa.pkl            # SOFA total + six organ-system subscores
├── vitals.pkl          # heart_rate, mbp, temperature, resp_rate (min/max/mean)
├── lab.pkl             # hematocrit, wbc, creatinine, bun, sodium, albumin,
│                       #   bilirubin_total, bicarbonate (min/max);
│                       #   plus glucose_min, glucose_max for 37-predictor sensitivity
├── gcs.pkl             # gcs_min
├── proxy.pkl           # stay_id, day, average_item_interval (hours), item_volume, n_caregivers
└── comorbidities.pkl   # optional
```

`proxy.pkl` stores the care phenotype at patient-day level; `main/care_phenotypes_mimic.ipynb` aggregates `average_item_interval` (mean), `item_volume` (sum), `n_caregivers` (mean), and `icu_days` (count) per `stay_id`.

### Predictors: 35 (primary) vs 37 (sensitivity)

Controlled by `EXCLUDE_GLUCOSE` in Cell 2 of `main/care_phenotypes_mimic.ipynb`:

- **Primary (`EXCLUDE_GLUCOSE = True`, 35 predictors):**
  - 6 SOFA organ-system subscores (`respiration`, `cardiovascular`, `liver`, `coagulation`, `renal`, `cns`)
  - 12 vital-sign summaries: min, max, mean of `heart_rate`, `mbp`, `temperature`, `resp_rate`
  - 16 laboratory summaries: min and max of `hematocrit`, `wbc`, `creatinine`, `bun`, `sodium`, `albumin`, `bilirubin_total`, `bicarbonate`
  - 1 neurologic summary: `gcs_min`
- **Sensitivity (`EXCLUDE_GLUCOSE = False`, 37 predictors):** adds `glucose_min` and `glucose_max` (+2 features).

Composite totals (`SOFA`), care frequency (`average_item_interval`), and `race` are never model features: `SOFA` is used only for severity stratification, `average_item_interval` only for quartile assignment, and `race` only for post-hoc demographic audits.

### Calibration and outcome

- **Calibration:** Held-out 15% stratified split (`CAL_FRACTION = 0.15`) performed before XGBoost fitting (`scripts/audit_utils.py:split_train_cal`) for Platt scaling and isotonic regression.
- **Outcome:** `hospital_expire_flag` (0/1).
- **Race and ethnicity:** Consolidated into `White`, `Black`, `Hispanic/Latino`, and `Asian`. Records coded as unknown, declined, unable to obtain, or "Other" are set to `NaN` for race-stratified analyses only and remain in model training and care-quartile evaluations.

---

## eICU-CRD (`main/eicu_validation.ipynb`)

**Source.** eICU Collaborative Research Database v2.0 (2014-2015, multi-center US ICU database).

**Inclusion.** Adult ICU stays with a recorded APACHE IVa score, known hospital discharge status, and documented care events for glycemic monitoring or pain reassessment (no mechanical ventilation filter, because these processes apply broadly across ICU patients). Keeping the first eligible ICU stay per patient (`FIRST_STAY_ONLY = True` when `uniquepid` is present) within the APACHE IVa analysis windows yields the manuscript cohorts of 49,893 patients across 188 hospitals (glycemic monitoring, APACHE IVa 50-125) and 18,428 patients across 94 hospitals (pain reassessment, APACHE IVa 50-95). Full-range tertile checks over all APACHE IVa values are part of the upcoming `JAMIA_version` multi-specification push.

**Severity and quartiles.** Within the selected APACHE IVa window, stays are binned into 10-point APACHE IVa bands and split into deterministic care-frequency quartiles (Q1 most frequent to Q4 least frequent) sorted on `(average_item_interval, patientunitstayid)`. When `WITHIN_HOSPITAL = True` and `hospitalid` is present, quartiles are formed within `(APACHE band, hospitalid)`.

**Interval units.** Set `INTERVAL_IN_MINUTES = True` (default in Cell 1) if `average_item_interval` in your eICU CSV extract is stored in **minutes** (the notebook divides by 60 when reporting hours in cohort summary tables). Set `INTERVAL_IN_MINUTES = False` if your extract already stores `average_item_interval` in **hours**. Quartile ordering is invariant to positive unit scaling, so only printed hour summaries depend on this flag.

### Environment variables and expected file layout

Set `EICU_DATA_DIR` to the folder holding one CSV per phenotype. `main/eicu_validation.ipynb` automatically accepts either naming convention:

```text
<EICU_DATA_DIR>/
├── feats_glucose.csv   # or glucose_combined.csv
└── feats_pain.csv      # or pain_combined.csv
```

Required columns:

- `patientunitstayid`
- `hospital_expire_flag` (0/1) or `hospitaldischargestatus` (mapped automatically to `hospital_expire_flag`)
- `average_item_interval`
- `apache_iva`
- `ethnicity`
- The 20 APACHE IVa Acute Physiology Score (`aps_*`) predictors below

Optional columns (used automatically when present):

- `uniquepid` and `hospitaladmitoffset` (first-stay deduplication when `FIRST_STAY_ONLY = True`)
- `hospitalid` (within-hospital quartile formation when `WITHIN_HOSPITAL = True`)
- `age_years` and `gender` (cohort summary descriptives)

### Predictors (20)

The 20 day-one APACHE IVa Acute Physiology Score components: `aps_eyes`, `aps_motor`, `aps_verbal`, `aps_urine`, `aps_wbc`, `aps_temperature`, `aps_respiratoryrate`, `aps_sodium`, `aps_heartrate`, `aps_meanbp`, `aps_ph`, `aps_hematocrit`, `aps_creatinine`, `aps_albumin`, `aps_pao2`, `aps_pco2`, `aps_bun`, `aps_glucose`, `aps_bilirubin`, `aps_fio2`.

Negative sentinel values in `aps_*` columns are converted to `NaN` and imputed with training-fold medians. Treatment-related columns (intubation, ventilation, dialysis, medications) are excluded so care-intensity variables do not enter as predictors.

### Calibration and outcome

- **Calibration:** Held-out 15% stratified split (`CAL_FRACTION = 0.15`) performed before XGBoost fitting (`scripts/audit_utils.py:split_train_cal`).
- **Outcome:** `hospital_expire_flag` (derived from `hospitaldischargestatus` when not already binary).
