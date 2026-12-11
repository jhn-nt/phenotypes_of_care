-- MIMIC-IV v3.1 (BigQuery): inputs for src/build_mimic_care.py
-- Save the results as data/mimic_care_events.csv and data/mimic_vent.csv.

-- Q1 -> mimic_care_events.csv : Oral Care (226168) and Turn (224082) events, minutes from ICU admission,
--        for ICU stays with invasive ventilation and an ICU stay of at least 24 hours
WITH vented AS (
  SELECT DISTINCT stay_id
  FROM `physionet-data.mimiciv_3_1_icu.procedureevents`
  WHERE itemid = 225792
)
SELECT ce.stay_id, ce.itemid,
       TIMESTAMP_DIFF(ce.charttime, ie.intime, MINUTE) AS offset_min,
       ce.value,
       ce.caregiver_id
FROM `physionet-data.mimiciv_3_1_icu.chartevents` ce
JOIN `physionet-data.mimiciv_3_1_icu.icustays` ie USING (stay_id)
JOIN vented USING (stay_id)
WHERE ce.itemid IN (226168, 224082)
  AND TIMESTAMP_DIFF(ie.outtime, ie.intime, HOUR) >= 24;

-- Q2 -> mimic_vent.csv : invasive (225792) and non-invasive (225794) ventilation episodes,
--        minutes from ICU admission
SELECT pe.stay_id, pe.itemid,
       TIMESTAMP_DIFF(pe.starttime, ie.intime, MINUTE) AS start_min,
       TIMESTAMP_DIFF(pe.endtime,   ie.intime, MINUTE) AS end_min
FROM `physionet-data.mimiciv_3_1_icu.procedureevents` pe
JOIN `physionet-data.mimiciv_3_1_icu.icustays` ie USING (stay_id)
WHERE pe.itemid IN (225792, 225794)
  AND TIMESTAMP_DIFF(ie.outtime, ie.intime, HOUR) >= 24;
