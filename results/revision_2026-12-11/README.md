# Sensitivity analysis: MIMIC-IV care measures including swab oral care (11 December 2026)

Same analyses as `results/revision_2026-12-09/` (run with `main/revision_analysis.ipynb`), with the MIMIC-IV care process phenotypes rebuilt from charted events by `src/build_mimic_care.py` (inputs from `sql/mimic_care_extraction.sql`) under an alternative definition that counts all oral-care entries including swabs.

**The primary definition** is the one used to build `data/care_phenotypes_data/*/proxy.pkl`: the `dpsdc` package of the Care Phenotypes study (https://github.com/jhn-nt/dpsdc, `experiments/{mouthcare,turnings}/proxy.sql`). Those queries:
- count Oral Care (itemid 226168) entries **except those recorded as "Swab"**, or Turn (224082) entries;
- count only entries charted during the first invasive ventilation episode (`mimiciv_derived.ventilation`);
- use calendar days, excluding the intubation and extubation dates;
- number the days with at least one event consecutively (days without events do not contribute);
- compute the care interval as 24 / events per day.

Applying these rules to MIMIC-IV v3.1 events reproduces the extract: 97.5% (mouthcare) and 96.5% (turning) of day-level counts are identical, and Spearman correlation of the patient-level interval is 0.96 and 0.94. Results under this definition are in `results/revision_2026-12-09/`.

**This folder** uses an alternative definition:
- all Oral Care entries, **including "Swab"** (52% of entries), excluding "Patient refused" and "Deferred"; all Turn entries except "Turns by Self";
- consecutive 24-hour periods from the start of the first invasive ventilation episode (`procedureevents` 225792), with only events during ventilation counting and the final incomplete period dropped.

Under this definition the mouthcare measure is unrelated to the primary one (Spearman -0.04; median interval shifts from 12.0 h to 4.1 h) and calendar-era confounding reverses (low-SOFA 2017-2019 share: 7.5% in Q1 vs 14.7% in Q4, compared with 37.2% vs 1.9% under the primary definition). The turning measure agrees with the primary one (Spearman 0.71). Cohorts: 7,634 (mouthcare) and 7,806 (turning) patients. eICU results are unchanged.

MIMIC-IV, low-severity stratum, Q1-minus-Q4 AUROC (95% CI), alternative definition:

| | Reference model | Conventional model |
|---|---|---|
| Mouthcare, quartiles across stratum | 0.010 (-0.055 to 0.079) | 0.010 (-0.053 to 0.072) |
| Mouthcare, quartiles within era | 0.037 (-0.029 to 0.098) | 0.028 (-0.035 to 0.089) |
| Turning, quartiles across stratum | 0.018 (-0.047 to 0.084) | 0.041 (-0.018 to 0.098) |
| Turning, quartiles within era | 0.035 (-0.028 to 0.101) | 0.025 (-0.037 to 0.092) |

The mouthcare gap seen under the primary definition is therefore not present when swab oral care is counted (0 of 15 mouthcare specifications significant).

Note: 6 High-SOFA race cells in `quartile_characteristics.csv` with implied counts below 10 are suppressed as `<10` for PhysioNet DUA compliance. Use the CSV files in this folder and this note as the authoritative summary for this sensitivity analysis.
