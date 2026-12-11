-- MIMIC-IV v3.1 Cohort Linkage and Care-Process Phenotype Extraction Queries
-- Target database: MIMIC-IV v3.1 (doi:10.13026/kpb9-mt58)
-- Care processes: oral hygiene / mouthcare and patient repositioning / turning
--
-- Inclusion criteria:
--   1. Adult ICU stays (admission_age >= 18) admitted in anchor_year_group 2008-2019
--      (linked by stay_id to mimiciv_icu.icustays and mimiciv_hosp.patients)
--   2. Invasive mechanical ventilation duration >= 24 hours
--   3. At least one documented nursing care event of the target phenotype
--   4. First eligible ICU stay per subject_id ordered by intime (deduplicated downstream)
--
-- Predictors (35 primary; 37 with glucose_min/glucose_max):
--   - 6 SOFA organ subscores (respiration, cardiovascular, liver, coagulation, renal, cns)
--   - 29 vital/laboratory extremes and means (heart_rate, mbp, temperature, resp_rate min/max/mean;
--     hematocrit, wbc, creatinine, bun, sodium, albumin, bilirubin_total, bicarbonate min/max; gcs_min)
--   - Composite total SOFA is used strictly for severity stratification (0-6, 7-11, >=12), not as a predictor.

WITH vent_stays AS (
    SELECT
        stay_id,
        SUM(EXTRACT(EPOCH FROM (endtime - starttime)) / 3600.0) AS vent_hours
    FROM mimiciv_derived.ventilation
    WHERE ventilation_status = 'InvasiveVent'
    GROUP BY stay_id
    HAVING SUM(EXTRACT(EPOCH FROM (endtime - starttime)) / 3600.0) >= 24.0
),
cohort AS (
    SELECT
        icu.stay_id,
        icu.subject_id,
        icu.hadm_id,
        icu.intime,
        icu.outtime,
        icu.los AS los_icu,
        icu.first_careunit,
        pat.anchor_year_group,
        pat.gender,
        age.age AS admission_age,
        adm.race,
        adm.hospital_expire_flag,
        adm.deathtime,
        CASE
            WHEN adm.deathtime IS NOT NULL AND adm.deathtime <= icu.outtime THEN 1
            ELSE 0
        END AS icu_expire_flag
    FROM mimiciv_icu.icustays icu
    INNER JOIN vent_stays vs
        ON icu.stay_id = vs.stay_id
    INNER JOIN mimiciv_hosp.patients pat
        ON icu.subject_id = pat.subject_id
    INNER JOIN mimiciv_hosp.admissions adm
        ON icu.hadm_id = adm.hadm_id
    INNER JOIN mimiciv_derived.age age
        ON icu.hadm_id = age.hadm_id
    WHERE age.age >= 18
      AND pat.anchor_year_group IN ('2008 - 2010', '2011 - 2013', '2014 - 2016', '2017 - 2019')
),
-- Care events by ICU day: adjust itemid filter for Mouthcare (e.g. 226168 / oral care)
-- vs Turning / Repositioning (e.g. 224082 / Turn)
care_events AS (
    SELECT
        ce.stay_id,
        FLOOR(EXTRACT(EPOCH FROM (ce.charttime - c.intime)) / 86400.0) + 1 AS day,
        ce.caregiver_id
    FROM mimiciv_icu.chartevents ce
    INNER JOIN cohort c
        ON ce.stay_id = c.stay_id
    INNER JOIN mimiciv_icu.d_items di
        ON ce.itemid = di.itemid
    WHERE ce.charttime >= c.intime
      AND ce.charttime <= c.outtime
      AND (
          LOWER(di.label) LIKE '%oral care%'
          OR LOWER(di.label) LIKE '%mouth care%'
      )
),
proxy_daily AS (
    SELECT
        stay_id,
        day,
        24.0 / COUNT(*) AS average_item_interval,
        COUNT(*) AS item_volume,
        COUNT(DISTINCT caregiver_id) AS n_caregivers
    FROM care_events
    WHERE day >= 1
    GROUP BY stay_id, day
),
code_status_cmo AS (
    SELECT
        stay_id,
        MAX(CASE WHEN LOWER(value) LIKE '%comfort%' THEN 1 ELSE 0 END) AS cmo_flag
    FROM mimiciv_icu.chartevents
    WHERE itemid = 223758
    GROUP BY stay_id
)
SELECT
    c.*,
    s.sofa_24hours AS "SOFA",
    s.respiration_24hours AS respiration,
    s.cardiovascular_24hours AS cardiovascular,
    s.liver_24hours AS liver,
    s.coagulation_24hours AS coagulation,
    s.renal_24hours AS renal,
    s.cns_24hours AS cns,
    COALESCE(cs.cmo_flag, 0) AS cmo_flag
FROM cohort c
INNER JOIN (SELECT DISTINCT stay_id FROM proxy_daily) pd
    ON c.stay_id = pd.stay_id
LEFT JOIN mimiciv_derived.first_day_sofa s
    ON c.stay_id = s.stay_id
LEFT JOIN code_status_cmo cs
    ON c.stay_id = cs.stay_id
ORDER BY c.subject_id, c.intime, c.stay_id;
