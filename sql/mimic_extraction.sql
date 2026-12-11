-- MIMIC-IV care process phenotypes: cohort and care-event extraction (BigQuery)
--
-- These are the queries that produced the MIMIC-IV extracts analysed in the paper
-- (data/care_phenotypes_data/{mouthcare,turningcare}/). They come from the dpsdc package of the
-- Care Phenotypes in Critical Care study: https://github.com/jhn-nt/dpsdc (commit a2dde19),
-- files dpsdc/experiments/{mouthcare,turnings}/{criteria,proxy}.sql and dpsdc/procedures/cohort.sql.
-- dpsdc is MIT-licensed, Copyright (c) 2023 Adrien Carrel. The queries are reproduced unchanged
-- apart from layout and comments.
--
-- The extracts were made with an earlier MIMIC-IV release (admissions 2008-2019) and linked by
-- stay_id to MIMIC-IV v3.1 (see data/README.md). Applying the care-event rules below to
-- MIMIC-IV v3.1 chartevents reproduces 97.5% (mouthcare) and 96.5% (turning) of the extracted
-- day-level counts.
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
FROM `physionet-data.mimiciv_derived.ventilation` ventilation
LEFT JOIN `physionet-data.mimiciv_derived.first_day_weight` weight ON weight.stay_id = ventilation.stay_id
WHERE ventilation.ventilation_status = 'InvasiveVent'
    AND weight.weight IS NOT NULL
    AND weight.weight > 10
    AND weight.weight < 250;


-- ---------------------------------------------------------------------------------------------
-- 2. Cohort table. {criteria} is the query of section 1.
-- ---------------------------------------------------------------------------------------------
SELECT
    icu.stay_id,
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
FROM `physionet-data.mimiciv_derived.icustay_detail` icu
INNER JOIN `physionet-data.mimiciv_hosp.admissions` admissions ON admissions.hadm_id = icu.hadm_id
INNER JOIN `physionet-data.mimiciv_icu.icustays` icustays ON icustays.stay_id = icu.stay_id
INNER JOIN `physionet-data.mimiciv_hosp.patients` patients ON patients.subject_id = admissions.subject_id
LEFT JOIN `physionet-data.mimiciv_derived.first_day_height` height ON height.stay_id = icu.stay_id
LEFT JOIN `physionet-data.mimiciv_derived.first_day_weight` weight ON weight.stay_id = icu.stay_id
INNER JOIN ({criteria}) inclusion_criteria ON inclusion_criteria.stay_id = icu.stay_id;


-- ---------------------------------------------------------------------------------------------
-- 3a. Mouthcare care events -> proxy.pkl (one row per stay and care day)
-- ---------------------------------------------------------------------------------------------
WITH intubation AS (
  SELECT DISTINCT
    stay_id,
    FIRST_VALUE(starttime) OVER(PARTITION BY stay_id ORDER BY starttime) AS intubation_time,
    FIRST_VALUE(endtime) OVER(PARTITION BY stay_id ORDER BY starttime) AS extubation_time,
    FIRST_VALUE(ventilation_status) OVER(PARTITION BY stay_id ORDER BY starttime) AS ventilation_status
  FROM `physionet-data.mimiciv_derived.ventilation`
  WHERE ventilation_status IN ('InvasiveVent')
)
SELECT
  stay_id,
  day,
  24/COUNT(day) AS average_item_interval,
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
  FROM `physionet-data.mimiciv_icu.chartevents` chartevents
  INNER JOIN intubation ON chartevents.stay_id = intubation.stay_id
  WHERE itemid = 226168 AND value != 'Swab'
    AND chartevents.charttime BETWEEN intubation.intubation_time AND intubation.extubation_time
    AND EXTRACT(DATE FROM intubation.intubation_time) != EXTRACT(DATE FROM chartevents.charttime)
    AND EXTRACT(DATE FROM intubation.extubation_time) != EXTRACT(DATE FROM chartevents.charttime))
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
  FROM `physionet-data.mimiciv_derived.ventilation`
  WHERE ventilation_status IN ('InvasiveVent')
)
SELECT
  stay_id,
  day,
  24/COUNT(day) AS average_item_interval,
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
  FROM `physionet-data.mimiciv_icu.chartevents` chartevents
  INNER JOIN intubation ON chartevents.stay_id = intubation.stay_id
  WHERE itemid = 224082
    AND chartevents.charttime BETWEEN intubation.intubation_time AND intubation.extubation_time
    AND EXTRACT(DATE FROM intubation.intubation_time) != EXTRACT(DATE FROM chartevents.charttime)
    AND EXTRACT(DATE FROM intubation.extubation_time) != EXTRACT(DATE FROM chartevents.charttime))
GROUP BY stay_id, day;

-- Predictor tables (SOFA, vitals, laboratory, GCS, comorbidities) were extracted with
-- dpsdc/procedures/baselines/*.sql of the same package.
