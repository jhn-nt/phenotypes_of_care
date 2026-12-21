-- MIMIC-IV care process phenotypes: cohort, care-event, and baseline predictor extraction (BigQuery)
--
-- These are the queries that produced the MIMIC-IV extracts analysed in the paper
-- (data/care_phenotypes_data/{mouthcare,turningcare}/). Sections 1-3 come from the dpsdc package
-- of the Care Phenotypes in Critical Care study: https://github.com/jhn-nt/dpsdc (commit a2dde19),
-- files dpsdc/experiments/{mouthcare,turnings}/{criteria,proxy}.sql and dpsdc/procedures/cohort.sql.
--
-- MIT License Notice (upstream dpsdc queries):
--   Copyright (c) 2023 Adrien Carrel
--   Permission is hereby granted, free of charge, to any person obtaining a copy of this software
--   and associated documentation files, to deal in the Software without restriction, including
--   without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
--   and/or sell copies of the Software, subject to the following condition: the above copyright
--   notice and this permission notice shall be included in all copies or substantial portions.
--
-- Notes on MIMIC-IV v3.1 linkage (see data/README.md):
--   * Original extracts covered admissions in 2008-2019 and were linked by stay_id to MIMIC-IV v3.1
--     (BigQuery datasets `physionet-data.mimiciv_3_1_hosp`, `mimiciv_3_1_icu`, `mimiciv_3_1_derived`)
--     to attach subject_id, hadm_id, intime, outtime, deathtime, and anchor_year_group.
--   * Section 2 below includes those 5 linkage columns directly so cohort.pkl works out of the box
--     with both src/carepheno.py and scripts/run_mimic_analysis.py (no separate cohort_v2.pkl needed).
--   * When running against MIMIC-IV v3.1, replace `mimiciv_hosp`/`mimiciv_icu`/`mimiciv_derived`
--     with `mimiciv_3_1_hosp`/`mimiciv_3_1_icu`/`mimiciv_3_1_derived`. The anchor_year_group
--     filter now includes all MIMIC-IV v3.1 admission-year groups (2008-2022). The committed
--     results/revision_2026-12-* outputs were produced with the earlier 2008-2019 window
--     (anchor_year_group <> '2020 - 2022') and must be re-run to reflect the full window.
--   * Applying the care-event rules below to MIMIC-IV v3.1 chartevents reproduces 97.5% (mouthcare)
--     and 96.5% (turning) of the extracted day-level counts.
--
-- Care-event rules (proxy queries):
--   * Mouthcare: chartevents itemid 226168 (Oral Care), excluding entries with value 'Swab'.
--   * Turning:   chartevents itemid 224082 (Turn).
--   * Only events charted during the FIRST invasive ventilation episode (mimiciv_derived.ventilation).
--   * Calendar days; events on the intubation date and on the extubation date are excluded.
--   * Days are numbered consecutively over days with at least one event (DENSE_RANK), so days
--     without events do not contribute.
--   * average_item_interval = 24 / events that day (hours); averaged per patient downstream.
--
-- An alternative definition that counts all oral care entries (including 'Swab') is in
-- sql/mimic_care_extraction.sql and src/build_mimic_care.py (sensitivity analysis,
-- results/revision_2026-12-11/).


-- ---------------------------------------------------------------------------------------------
-- 1. Inclusion criteria (same for mouthcare and turning): first invasive ventilation episode,
--    first-day weight recorded and between 10 and 250 kg.
-- ---------------------------------------------------------------------------------------------
SELECT DISTINCT
    FIRST_VALUE(ventilation.stay_id) OVER(PARTITION BY ventilation.stay_id, ventilation.ventilation_status ORDER BY ventilation.starttime) AS stay_id,
    FIRST_VALUE(ventilation.starttime) OVER(PARTITION BY ventilation.stay_id, ventilation.ventilation_status ORDER BY ventilation.starttime) AS starttime,
    FIRST_VALUE(ventilation.endtime) OVER(PARTITION BY ventilation.stay_id, ventilation.ventilation_status ORDER BY ventilation.starttime) AS endtime,
    FIRST_VALUE(ventilation.ventilation_status) OVER(PARTITION BY ventilation.stay_id, ventilation.ventilation_status ORDER BY ventilation.starttime) AS ventilation_status
FROM `physionet-data.mimiciv_3_1_derived.ventilation` ventilation
LEFT JOIN `physionet-data.mimiciv_3_1_derived.first_day_weight` weight ON weight.stay_id = ventilation.stay_id
WHERE ventilation.ventilation_status = 'InvasiveVent'
    AND weight.weight IS NOT NULL
    AND weight.weight > 10
    AND weight.weight < 250;


-- ---------------------------------------------------------------------------------------------
-- 2. Cohort table -> cohort.pkl (includes MIMIC-IV v3.1 linkage columns for first-stay dedup
--    and landmark/post-ICU death checks). {criteria} is the query of section 1.
-- ---------------------------------------------------------------------------------------------
SELECT
    icu.stay_id,
    icu.subject_id,
    icu.hadm_id,
    icustays.intime,
    icustays.outtime,
    admissions.deathtime,
    icu.gender,
    icu.admission_age,
    icu.hospital_expire_flag,
    icu.los_icu,
    icustays.first_careunit,
    admissions.race,
    admissions.insurance,
    admissions.language,
    admissions.admission_location,
    patients.anchor_year_group,
    height.height,
    weight.weight
FROM `physionet-data.mimiciv_3_1_derived.icustay_detail` icu
INNER JOIN `physionet-data.mimiciv_3_1_hosp.admissions` admissions ON admissions.hadm_id = icu.hadm_id
INNER JOIN `physionet-data.mimiciv_3_1_icu.icustays` icustays ON icustays.stay_id = icu.stay_id
INNER JOIN `physionet-data.mimiciv_3_1_hosp.patients` patients ON patients.subject_id = admissions.subject_id
LEFT JOIN `physionet-data.mimiciv_3_1_derived.first_day_height` height ON height.stay_id = icu.stay_id
LEFT JOIN `physionet-data.mimiciv_3_1_derived.first_day_weight` weight ON weight.stay_id = icu.stay_id
INNER JOIN ({criteria}) inclusion_criteria ON inclusion_criteria.stay_id = icu.stay_id
WHERE icu.admission_age >= 18
    AND patients.anchor_year_group IN ('2008 - 2010', '2011 - 2013', '2014 - 2016', '2017 - 2019', '2020 - 2022');


-- ---------------------------------------------------------------------------------------------
-- 3a. Mouthcare care events -> proxy.pkl (one row per stay and care day)
-- ---------------------------------------------------------------------------------------------
WITH intubation AS (
  SELECT DISTINCT
    stay_id,
    FIRST_VALUE(starttime) OVER(PARTITION BY stay_id ORDER BY starttime) AS intubation_time,
    FIRST_VALUE(endtime) OVER(PARTITION BY stay_id ORDER BY starttime) AS extubation_time,
    FIRST_VALUE(ventilation_status) OVER(PARTITION BY stay_id ORDER BY starttime) AS ventilation_status
  FROM `physionet-data.mimiciv_3_1_derived.ventilation`
  WHERE ventilation_status IN ('InvasiveVent')
)
SELECT
  stay_id,
  day,
  24 / COUNT(day) AS average_item_interval,
  COUNT(day) AS item_volume,
  COUNT(DISTINCT caregiver_id) AS n_caregivers
FROM (
  SELECT
    chartevents.stay_id,
    chartevents.caregiver_id,
    EXTRACT(DATE FROM intubation.intubation_time) AS intubation_date,
    EXTRACT(DATE FROM intubation.extubation_time) AS extubation_date,
    EXTRACT(DATE FROM chartevents.charttime) AS item_date,
    DENSE_RANK() OVER(PARTITION BY chartevents.stay_id ORDER BY EXTRACT(DATE FROM chartevents.charttime)) AS day
  FROM `physionet-data.mimiciv_3_1_icu.chartevents` chartevents
  INNER JOIN intubation ON chartevents.stay_id = intubation.stay_id
  WHERE itemid = 226168 AND value != 'Swab'
    AND chartevents.charttime BETWEEN intubation.intubation_time AND intubation.extubation_time
    AND EXTRACT(DATE FROM intubation.intubation_time) != EXTRACT(DATE FROM chartevents.charttime)
    AND EXTRACT(DATE FROM intubation.extubation_time) != EXTRACT(DATE FROM chartevents.charttime)
)
GROUP BY stay_id, day;


-- ---------------------------------------------------------------------------------------------
-- 3b. Turning care events -> proxy.pkl (identical except itemid 224082 and no value filter)
-- ---------------------------------------------------------------------------------------------
WITH intubation AS (
  SELECT DISTINCT
    stay_id,
    FIRST_VALUE(starttime) OVER(PARTITION BY stay_id ORDER BY starttime) AS intubation_time,
    FIRST_VALUE(endtime) OVER(PARTITION BY stay_id ORDER BY starttime) AS extubation_time,
    FIRST_VALUE(ventilation_status) OVER(PARTITION BY stay_id ORDER BY starttime) AS ventilation_status
  FROM `physionet-data.mimiciv_3_1_derived.ventilation`
  WHERE ventilation_status IN ('InvasiveVent')
)
SELECT
  stay_id,
  day,
  24 / COUNT(day) AS average_item_interval,
  COUNT(day) AS item_volume,
  COUNT(DISTINCT caregiver_id) AS n_caregivers
FROM (
  SELECT
    chartevents.stay_id,
    chartevents.caregiver_id,
    EXTRACT(DATE FROM intubation.intubation_time) AS intubation_date,
    EXTRACT(DATE FROM intubation.extubation_time) AS extubation_date,
    EXTRACT(DATE FROM chartevents.charttime) AS item_date,
    DENSE_RANK() OVER(PARTITION BY chartevents.stay_id ORDER BY EXTRACT(DATE FROM chartevents.charttime)) AS day
  FROM `physionet-data.mimiciv_3_1_icu.chartevents` chartevents
  INNER JOIN intubation ON chartevents.stay_id = intubation.stay_id
  WHERE itemid = 224082
    AND chartevents.charttime BETWEEN intubation.intubation_time AND intubation.extubation_time
    AND EXTRACT(DATE FROM intubation.intubation_time) != EXTRACT(DATE FROM chartevents.charttime)
    AND EXTRACT(DATE FROM intubation.extubation_time) != EXTRACT(DATE FROM chartevents.charttime)
)
GROUP BY stay_id, day;


-- ---------------------------------------------------------------------------------------------
-- 4. Baseline predictor tables (dpsdc/procedures/baselines/*.sql equivalents)
--    Join each table to ({criteria}) on stay_id and save as sofa.pkl, vitals.pkl, lab.pkl,
--    gcs.pkl, and comorbidities.pkl.
-- ---------------------------------------------------------------------------------------------
-- 4a. sofa.pkl
SELECT stay_id, sofa AS SOFA, respiration, cardiovascular, liver, coagulation, renal, cns
FROM `physionet-data.mimiciv_3_1_derived.first_day_sofa`;

-- 4b. vitals.pkl
SELECT
    stay_id,
    heart_rate_min, heart_rate_max, heart_rate_mean,
    mbp_min, mbp_max, mbp_mean,
    temperature_min, temperature_max, temperature_mean,
    resp_rate_min, resp_rate_max, resp_rate_mean,
    glucose_min, glucose_max
FROM `physionet-data.mimiciv_3_1_derived.first_day_vitalsign`;

-- 4c. lab.pkl
SELECT
    stay_id,
    hematocrit_min, hematocrit_max,
    wbc_min, wbc_max,
    creatinine_min, creatinine_max,
    bun_min, bun_max,
    sodium_min, sodium_max,
    albumin_min, albumin_max,
    bilirubin_total_min, bilirubin_total_max,
    glucose_min, glucose_max,
    bicarbonate_min, bicarbonate_max
FROM `physionet-data.mimiciv_3_1_derived.first_day_lab`;

-- 4d. gcs.pkl
SELECT stay_id, gcs_min
FROM `physionet-data.mimiciv_3_1_derived.first_day_gcs`;

-- 4e. comorbidities.pkl
SELECT icu.stay_id, ch.charlson_comorbidity_index
FROM `physionet-data.mimiciv_3_1_icu.icustays` icu
LEFT JOIN `physionet-data.mimiciv_3_1_derived.charlson` ch ON ch.hadm_id = icu.hadm_id;
