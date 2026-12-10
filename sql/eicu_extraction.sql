-- eICU-CRD v2.0 extraction for the care-phenotype analysis


-- Q1  ->  eicu_cohort.csv   (one row per eligible ICU stay)
WITH apache AS (
  SELECT patientunitstayid, apachescore AS apache_iva
  FROM `physionet-data.eicu_crd.apachepatientresult`
  WHERE apacheversion = 'IVa' AND apachescore > 0
),
eligible AS (
  SELECT p.patientunitstayid,
         ROW_NUMBER() OVER (PARTITION BY p.uniquepid
           ORDER BY p.hospitaldischargeyear, p.patienthealthsystemstayid, p.unitvisitnumber,
                    p.patientunitstayid) AS stay_rank
  FROM `physionet-data.eicu_crd.patient` p
  JOIN apache a USING (patientunitstayid)
  WHERE p.hospitaldischargestatus IN ('Alive', 'Expired')
    AND p.unitdischargeoffset >= 1440
    AND (p.age = '> 89' OR SAFE_CAST(p.age AS INT64) >= 18)
)
SELECT
  p.patientunitstayid, p.uniquepid, p.patienthealthsystemstayid, p.unitvisitnumber, e.stay_rank,
  p.hospitalid, p.hospitaldischargeyear, p.unittype, p.unitadmitsource,
  p.age, CASE WHEN p.age = '> 89' THEN 90 ELSE SAFE_CAST(p.age AS INT64) END AS age_years,
  p.gender, p.ethnicity,
  p.unitdischargeoffset, p.hospitaldischargeoffset, p.unitdischargestatus, p.hospitaldischargestatus,
  CASE WHEN p.hospitaldischargestatus = 'Expired' THEN 1 ELSE 0 END AS hospital_expire_flag,
  a.apache_iva,
  NULLIF(v.eyes, -1)            AS aps_eyes,
  NULLIF(v.motor, -1)           AS aps_motor,
  NULLIF(v.verbal, -1)          AS aps_verbal,
  NULLIF(v.urine, -1)           AS aps_urine,
  NULLIF(v.wbc, -1)             AS aps_wbc,
  NULLIF(v.temperature, -1)     AS aps_temperature,
  NULLIF(v.respiratoryrate, -1) AS aps_respiratoryrate,
  NULLIF(v.sodium, -1)          AS aps_sodium,
  NULLIF(v.heartrate, -1)       AS aps_heartrate,
  NULLIF(v.meanbp, -1)          AS aps_meanbp,
  NULLIF(v.ph, -1)              AS aps_ph,
  NULLIF(v.hematocrit, -1)      AS aps_hematocrit,
  NULLIF(v.creatinine, -1)      AS aps_creatinine,
  NULLIF(v.albumin, -1)         AS aps_albumin,
  NULLIF(v.pao2, -1)            AS aps_pao2,
  NULLIF(v.pco2, -1)            AS aps_pco2,
  NULLIF(v.bun, -1)             AS aps_bun,
  NULLIF(v.glucose, -1)         AS aps_glucose,
  NULLIF(v.bilirubin, -1)       AS aps_bilirubin,
  NULLIF(v.fio2, -1)            AS aps_fio2,
  v.intubated, v.vent, v.dialysis
FROM eligible e
JOIN `physionet-data.eicu_crd.patient` p USING (patientunitstayid)
JOIN apache a USING (patientunitstayid)
LEFT JOIN `physionet-data.eicu_crd.apacheapsvar` v USING (patientunitstayid);


-- Q2  ->  eicu_glucose_daily.csv   (stay x ICU day: number of documented glucose values)
--   serum and bedside glucose (lab) + bedside glucose (nurse charting); the same minute in the
--   same stay counts once (bedside values can be charted in both tables). CSF glucose excluded.
WITH eligible AS (
  SELECT p.patientunitstayid, p.unitdischargeoffset
  FROM `physionet-data.eicu_crd.patient` p
  JOIN `physionet-data.eicu_crd.apachepatientresult` a
    ON a.patientunitstayid = p.patientunitstayid AND a.apacheversion = 'IVa' AND a.apachescore > 0
  WHERE p.hospitaldischargestatus IN ('Alive', 'Expired')
    AND p.unitdischargeoffset >= 1440
    AND (p.age = '> 89' OR SAFE_CAST(p.age AS INT64) >= 18)
),
events AS (
  SELECT patientunitstayid, labresultoffset AS t
  FROM `physionet-data.eicu_crd.lab`
  WHERE labname IN ('glucose', 'bedside glucose')
  UNION DISTINCT
  SELECT patientunitstayid, nursingchartoffset AS t
  FROM `physionet-data.eicu_crd.nursecharting`
  WHERE nursingchartcelltypevallabel = 'Bedside Glucose'
    AND nursingchartcelltypevalname = 'Bedside Glucose'
)
SELECT ev.patientunitstayid, DIV(ev.t, 1440) + 1 AS day, COUNT(DISTINCT ev.t) AS n_events
FROM events ev
JOIN eligible e USING (patientunitstayid)
WHERE ev.t >= 0 AND ev.t < e.unitdischargeoffset
GROUP BY 1, 2;


-- Q3  ->  eicu_pain_daily.csv   (stay x ICU day: number of documented pain scores)
--   nurse charting "Pain Score/Goal" -> "Pain Score" (pain goals excluded).
WITH eligible AS (
  SELECT p.patientunitstayid, p.unitdischargeoffset
  FROM `physionet-data.eicu_crd.patient` p
  JOIN `physionet-data.eicu_crd.apachepatientresult` a
    ON a.patientunitstayid = p.patientunitstayid AND a.apacheversion = 'IVa' AND a.apachescore > 0
  WHERE p.hospitaldischargestatus IN ('Alive', 'Expired')
    AND p.unitdischargeoffset >= 1440
    AND (p.age = '> 89' OR SAFE_CAST(p.age AS INT64) >= 18)
),
events AS (
  SELECT DISTINCT patientunitstayid, nursingchartoffset AS t
  FROM `physionet-data.eicu_crd.nursecharting`
  WHERE nursingchartcelltypevallabel = 'Pain Score/Goal'
    AND nursingchartcelltypevalname = 'Pain Score'
)
SELECT ev.patientunitstayid, DIV(ev.t, 1440) + 1 AS day, COUNT(DISTINCT ev.t) AS n_events
FROM events ev
JOIN eligible e USING (patientunitstayid)
WHERE ev.t >= 0 AND ev.t < e.unitdischargeoffset
GROUP BY 1, 2;


-- Q4  ->  eicu_insulin.csv   (eligible stays with any insulin infusion during the ICU stay)
WITH eligible AS (
  SELECT p.patientunitstayid, p.unitdischargeoffset
  FROM `physionet-data.eicu_crd.patient` p
  JOIN `physionet-data.eicu_crd.apachepatientresult` a
    ON a.patientunitstayid = p.patientunitstayid AND a.apacheversion = 'IVa' AND a.apachescore > 0
  WHERE p.hospitaldischargestatus IN ('Alive', 'Expired')
    AND p.unitdischargeoffset >= 1440
    AND (p.age = '> 89' OR SAFE_CAST(p.age AS INT64) >= 18)
)
SELECT i.patientunitstayid,
       MIN(i.infusionoffset) AS first_insulin_offset,
       COUNTIF(i.infusionoffset < 1440) > 0 AS insulin_day1
FROM `physionet-data.eicu_crd.infusiondrug` i
JOIN eligible e USING (patientunitstayid)
WHERE LOWER(i.drugname) LIKE '%insulin%'
  AND i.infusionoffset >= 0 AND i.infusionoffset < e.unitdischargeoffset
GROUP BY 1;
