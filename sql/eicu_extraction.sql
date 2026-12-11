-- eICU-CRD v2.0 Cohort Extraction and Care-Process Phenotype Queries
-- Target database: eICU Collaborative Research Database v2.0 (doi:10.13026/C2WM1R)
-- Output tables: feats_glucose.csv (glycemic monitoring) and feats_pain.csv (pain reassessment)
--
-- Inclusion criteria:
--   1. Adult ICU admissions (age >= 18; '> 89' mapped to 90)
--   2. ICU length of stay >= 24 hours (unitdischargeoffset >= 1440 minutes)
--   3. Valid APACHE IVa score (apachescore >= 0) and known hospital discharge status
--   4. First eligible ICU stay per unique patient (uniquepid) ordered by hospitaladmitoffset
--   5. At least one documented event of the target care process phenotype
--
-- Care interval definition:
--   For each ICU day with >=1 documented event, daily_interval = 1440.0 / n_events (minutes)
--   (equivalently 24.0 / n_events in hours), averaged across ICU days per stay.
--   For glycemic monitoring, serum laboratory and bedside nurse-charted glucose timestamps
--   occurring at the exact same minute are deduplicated before counting.

WITH base_stays AS (
    SELECT
        p.patientunitstayid,
        p.uniquepid,
        p.hospitalid,
        p.hospitaladmitoffset,
        p.unitdischargeoffset,
        p.hospitaldischargeoffset,
        CASE
            WHEN p.age = '> 89' THEN 90
            WHEN p.age ~ '^[0-9]+$' THEN CAST(p.age AS INTEGER)
            ELSE NULL
        END AS age_years,
        p.gender,
        p.ethnicity,
        CASE
            WHEN LOWER(p.hospitaldischargestatus) = 'expired' THEN 1
            WHEN LOWER(p.hospitaldischargestatus) = 'alive' THEN 0
            ELSE NULL
        END AS hospital_expire_flag,
        CASE
            WHEN LOWER(p.unitdischargestatus) = 'expired' THEN 1
            ELSE 0
        END AS icu_expire_flag,
        apr.apachescore AS apache_iva,
        COALESCE(apv.intubated, 0) AS mechanically_ventilated,
        -- 20 APACHE IVa first-24h physiology variables (-1 sentinels cleaned downstream)
        aps.eyes AS aps_eyes,
        aps.motor AS aps_motor,
        aps.verbal AS aps_verbal,
        aps.urine AS aps_urine,
        aps.wbc AS aps_wbc,
        aps.temperature AS aps_temperature,
        aps.respiratoryrate AS aps_respiratoryrate,
        aps.sodium AS aps_sodium,
        aps.heartrate AS aps_heartrate,
        aps.meanbp AS aps_meanbp,
        aps.ph AS aps_ph,
        aps.hematocrit AS aps_hematocrit,
        aps.creatinine AS aps_creatinine,
        aps.albumin AS aps_albumin,
        aps.pao2 AS aps_pao2,
        aps.pco2 AS aps_pco2,
        aps.bun AS aps_bun,
        aps.glucose AS aps_glucose,
        aps.bilirubin AS aps_bilirubin,
        aps.fio2 AS aps_fio2
    FROM eicu_crd.patient p
    INNER JOIN eicu_crd.apachepatientresult apr
        ON p.patientunitstayid = apr.patientunitstayid
        AND apr.apacheversion = 'IVa'
    LEFT JOIN eicu_crd.apachepredvar apv
        ON p.patientunitstayid = apv.patientunitstayid
    LEFT JOIN eicu_crd.apacheapsvar aps
        ON p.patientunitstayid = aps.patientunitstayid
    WHERE p.unitdischargeoffset >= 1440
      AND apr.apachescore IS NOT NULL
      AND apr.apachescore >= 0
      AND LOWER(p.hospitaldischargestatus) IN ('alive', 'expired')
),
insulin_flags AS (
    SELECT DISTINCT
        patientunitstayid,
        1 AS insulin_infusion
    FROM eicu_crd.infusiondrug
    WHERE LOWER(drugname) LIKE '%insulin%'
),
-- 1. Glycemic monitoring events: deduplicate lab and bedside nurse-charted glucose at same minute
glucose_events AS (
    SELECT DISTINCT
        patientunitstayid,
        labresultoffset AS event_offset
    FROM eicu_crd.lab
    WHERE LOWER(labname) IN ('glucose', 'bedside glucose')
      AND labresultoffset >= 0
      AND labresult IS NOT NULL
    UNION
    SELECT DISTINCT
        patientunitstayid,
        nursingchartoffset AS event_offset
    FROM eicu_crd.nursecharting
    WHERE LOWER(nursingchartcelltypevallabel) IN ('glucose', 'bedside glucose')
      AND nursingchartoffset >= 0
),
glucose_daily AS (
    SELECT
        patientunitstayid,
        FLOOR(event_offset / 1440.0) AS icu_day,
        COUNT(*) AS n_events
    FROM glucose_events
    GROUP BY patientunitstayid, FLOOR(event_offset / 1440.0)
),
glucose_summary AS (
    SELECT
        patientunitstayid,
        AVG(1440.0 / n_events) AS average_item_interval,
        AVG(CASE WHEN icu_day = 0 THEN 1440.0 / n_events END) AS day1_interval,
        SUM(n_events) AS item_volume,
        COUNT(*) AS active_icu_days
    FROM glucose_daily
    GROUP BY patientunitstayid
),
-- 2. Pain reassessment events: nurse-charted pain scores
pain_events AS (
    SELECT DISTINCT
        patientunitstayid,
        nursingchartoffset AS event_offset
    FROM eicu_crd.nursecharting
    WHERE LOWER(nursingchartcelltypevallabel) LIKE '%pain%'
      AND nursingchartoffset >= 0
      AND nursingchartvalue IS NOT NULL
),
pain_daily AS (
    SELECT
        patientunitstayid,
        FLOOR(event_offset / 1440.0) AS icu_day,
        COUNT(*) AS n_events
    FROM pain_events
    GROUP BY patientunitstayid, FLOOR(event_offset / 1440.0)
),
pain_summary AS (
    SELECT
        patientunitstayid,
        AVG(1440.0 / n_events) AS average_item_interval,
        AVG(CASE WHEN icu_day = 0 THEN 1440.0 / n_events END) AS day1_interval,
        SUM(n_events) AS item_volume,
        COUNT(*) AS active_icu_days
    FROM pain_daily
    GROUP BY patientunitstayid
)
-- Export Query A: feats_glucose.csv (replace glucose_summary with pain_summary for feats_pain.csv)
SELECT
    b.*,
    COALESCE(ins.insulin_infusion, 0) AS insulin_infusion,
    g.average_item_interval,
    g.day1_interval,
    g.item_volume,
    g.active_icu_days
FROM base_stays b
INNER JOIN glucose_summary g
    ON b.patientunitstayid = g.patientunitstayid
LEFT JOIN insulin_flags ins
    ON b.patientunitstayid = ins.patientunitstayid
WHERE b.age_years >= 18
ORDER BY b.uniquepid, b.hospitaladmitoffset, b.patientunitstayid;
