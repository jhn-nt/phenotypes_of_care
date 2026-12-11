# Robustness analysis of the care-phenotype mortality-model findings (MIMIC-IV v3.1 and eICU-CRD v2.0)

All numbers below come from the CSV files in this folder (`robustness_summary.csv`, `calibration_by_quartile.csv`, `audit_pairwise_tost.csv`, `quartile_characteristics.csv` for MIMIC-IV; `eicu_robustness_summary.csv`, `eicu_audit_pairwise_tost.csv` for eICU). Code: `src/carepheno.py`, `src/stats.py`, `src/robustness.py`.

## What was run

- Cohorts: MIMIC-IV v3.1, first ICU stay per patient (mouthcare n = 7,771; turning n = 7,943), the notebook's predictors and SOFA strata.
- Every analysis: 5-fold cross-validation repeated with 20 seeds (0-19). Out-of-fold predictions were averaged over seeds per patient, and 95% CIs come from 2,000 patient-level bootstrap resamples within quartile.
- Primary statistics: the Q1-minus-Q4 AUROC gap for each model, and the difference in slope of AUROC across quartiles between the reference model (trained on Q1) and the conventional model (trained on all quartiles). That difference is the paper's actual claim: a care-specific gap beyond what any model shows.
- 15 specifications: the main analysis, a 2 x 2 ablation (repeat stays x calibration method), two controls (reference model trained on Q4; on a random 25%), three exposure-timing analyses, four quartile definitions (within SOFA value, unit, calendar era, unit x era), and two model checks (glucose restored, logistic regression).
- Check: the module reproduces the notebook's seed-42 AUROCs exactly (12/12 rows).

## Findings (low-severity stratum unless stated)

![Q1-Q4 AUROC gap across analyses](fig_robustness_forest.png)

Figure: Q1-minus-Q4 AUROC gap for the reference model (filled) and the conventional model (open) in each analysis, with 95% bootstrap intervals. Low-severity stratum (SOFA 0-6), 20 cross-validation seeds per analysis.

1. **Turning: no care-specific signal.** In the main analysis the reference model's Q1-Q4 gap is 0.039 (95% CI -0.024 to 0.099), the same as the conventional model's (0.042); slope difference p = 0.982. The submitted turning result (0.073 (95% CI 0.015 to 0.129) in the submitted setup) depended on repeat ICU stays: with all stays and held-out calibration it is 0.073 (95% CI 0.015 to 0.130); with the first stay only it is not significant in any analysis.

2. **Mouthcare: a large reference-model gap that is explained by calendar time.** Main analysis: reference gap 0.158 (95% CI 0.098 to 0.216) vs conventional 0.068 (95% CI 0.012 to 0.126); slope difference -0.025 (95% CI -0.041 to -0.011), p <0.001, negative in 100% of seeds. It survives repeat-stay removal, calibration method, exposure timing, exclusion of early deaths and quartiles within unit or SOFA value. But mouthcare quartiles track calendar era almost perfectly (low severity: 37.2% of Q1 vs 1.9% of Q4 admitted 2017-2019; 16.2% vs 57.0% admitted 2008-2010), so a model trained on Q1 is a model of recent patients. With quartiles formed within era, the reference-specific excess disappears: reference gap 0.097 (95% CI 0.038 to 0.157) vs conventional 0.076; slope difference p = 0.430 (within unit x era: p = 0.243). The reference-specific mouthcare result is therefore most consistent with temporal dataset shift, not with care quality.

3. **What remains: all models discriminate worse in low-frequency mouthcare quartiles, within era.** Within era, the conventional model's gap is 0.076 (95% CI 0.019 to 0.134) (p = 0.008); within unit x era 0.082 (95% CI 0.020 to 0.142). A reference model trained on a random 25% shows a similar gap (0.077 (95% CI 0.016 to 0.137)). Case mix does not explain it: across-stratum (`MAIN`) model-based concordance is flat across quartiles (reference model 0.594 in Q1, 0.594 in Q4; conventional 0.601 in Q1, 0.596 in Q4), while observed per-seed median AUROC falls (reference 0.700 to 0.568; within-era conventional 0.693 to 0.624). This is a real but modest and model-agnostic finding about mouthcare at low severity only under the primary non-swab definition (see `results/revision_2026-12-11/` for the swab-inclusive sensitivity analysis). It does not hold for turning or for medium and high severity.

4. **Q4-trained control.** A reference model trained on Q4 shows no gap (-0.003 (95% CI -0.070 to 0.057)): it is no better in Q4 than in Q1. Q4 patients are harder to predict whichever group the model is trained on.

5. **Calibration.** Mean predicted risk matches observed mortality in every quartile (low-severity mouthcare, reference model: observed 0.226 vs predicted 0.226 in Q1; 0.233 vs 0.230 in Q4). ECE shows no Q1-to-Q4 gradient (0.064 in Q1, 0.037 in Q4). The calibration slope falls from 2.10 in Q1 to 0.73 in Q4, which is the discrimination change seen through another lens. The submitted ECE gradient came from fitting Platt scaling on the training data.

6. **Demographic audit.** Race differences are mostly not significant but also not shown to be equivalent: no race pair met the +/-0.05 equivalence margin in the low-severity strata (0 of 24 pairs across models and phenotypes), because the Black, Hispanic/Latino and Asian groups are small. "Demographic audits find uniformity" cannot be claimed; "demographic audits are inconclusive at this sample size" can.

7. **Model choice.** With logistic regression the mouthcare reference gap is 0.048 (95% CI -0.013 to 0.110), slope difference p = 0.933: the main-analysis effect is specific to XGBoost.

8. **Medium and high severity.** No analysis shows a reference-specific gap (see `robustness_summary.csv`).

## Problems found in the code along the way

- Glucose appears in both `vitals.pkl` and `lab.pkl`, so the notebook's merge renamed it and the models ran on 35 predictors, not the 37 described. Restoring laboratory glucose changes little (reference gap 0.147).
- Package versions used in this run (`xgboost==3.4.1`, `scikit-learn==1.9.1`, `pandas==3.0.5`) are pinned in `requirements.txt`; the notebook's seed-42 results were reproduced exactly with them.
- Privacy compliance: 5 High-SOFA `Race: Asian` cells in `quartile_characteristics.csv` with implied counts below 10 are suppressed as `<10`.

## Not done

- eICU: comfort-care status was not extracted; the submitted eICU files could not be compared with the new extraction.
- MIMIC comfort-care exclusion: code status was not extracted.
- Negative-control exposure: no second, non-care documentation item is in the extracts.


## eICU-CRD (new extraction)

The original eICU files and their extraction code were not available, so the eICU cohorts were re-extracted from eICU-CRD v2.0 (`sql/eicu_extraction.sql`) with explicit definitions: glycemic monitoring = serum and bedside glucose values (lab table and nurse charting, a value at the same minute counted once); pain reassessment = documented pain scores (nurse charting); adults, APACHE IVa available, ICU stay of at least 24 h, first eligible stay per patient with at least one documented event. Care frequency is computed as in MIMIC. The APACHE IVa windows of the submitted analysis (glucose 50-125, pain 50-95) were applied as fixed in advance; they were chosen on a different extraction, so they are not tuned to these data. Cohorts in the windows: glucose n = 49,893, pain n = 18,428. Severity is balanced across quartiles (APACHE IVa Kruskal-Wallis P = 0.78 and 0.999). Care quartiles depend strongly on the hospital (Cramer's V 0.32 glucose, 0.40 pain), the eICU counterpart of MIMIC's calendar-era problem.

![Q1-Q4 AUROC gap in eICU](fig_eicu_forest.png)

Figure: Q1-minus-Q4 AUROC gap in eICU for the reference model (filled) and the conventional model (open), with 95% bootstrap intervals, 20 cross-validation seeds per analysis.

1. **Glycemic monitoring: no meaningful gradient.** Reference gap 0.017 (95% CI -0.001 to 0.035), conventional 0.010 (95% CI -0.008 to 0.028); slope difference -0.002, p = 0.028, statistically detectable only because n is large and far smaller than the submitted 0.808 to 0.605 decline. Within hospital: reference 0.018 (95% CI -0.000 to 0.038; slope difference -0.005, p <0.001). Excluding insulin-infusion patients eliminates the Q1-Q4 gap (-0.004, p = 0.684; tiny residual slope difference -0.0025, p = 0.019).

2. **Pain reassessment: a modest, model-agnostic gradient.** Reference gap 0.085 (95% CI 0.046 to 0.125), conventional 0.059 (95% CI 0.021 to 0.095); slope difference p = 0.020. Within hospital the reference-specific excess is no longer significant (slope difference p = 0.381) but the conventional model still discriminates less well in Q4: 0.040 (95% CI 0.004 to 0.076). This mirrors low-severity mouthcare in MIMIC.

3. **Controls.** A reference model trained on Q4 is relatively better in Q4 (slope difference +0.005 glucose, +0.010 pain), about as large as the Q1 model's advantage in Q1. A model trained on any subgroup predicts that subgroup slightly better; there is no asymmetry that would point to care quality.

4. **Ventilated patients** show larger gaps for both models (glucose: conventional 0.042 (95% CI 0.019 to 0.065); pain: conventional 0.105 (95% CI 0.050 to 0.159)).

5. **Window dependence.** Across the full APACHE IVa range split into tertiles, the direction of the gap changes with severity (reversed at low APACHE for glucose, positive at high APACHE for both); see `eicu_robustness_summary.csv`.

6. **Demographic audit.** For glucose, White-Black and White-Hispanic AUROC differences are equivalent within +/-0.05 (TOST), so here the demographic audit passes properly; Asian comparisons are inconclusive. For pain no race pair is shown equivalent (0 of 6 for the conventional model), while the care-quartile Q1-Q4 difference is significant.

## Overall reading (MIMIC-IV and eICU)

- The submitted claim (a Q1-trained reference model degrades across care quartiles while demographic audits find uniformity, replicated in both databases) does not survive the corrections: in MIMIC it depended on repeat stays (turning) and calendar era (mouthcare); in eICU it is absent for glucose and small and hospital-dependent for pain.
- What does survive, in two of four phenotypes (MIMIC mouthcare at low severity, eICU pain), is a model-agnostic loss of discrimination in patients with less frequently documented care, within era or hospital and at balanced severity, of about 0.04-0.08 AUROC; in eICU pain the demographic audit cannot show equivalence while the care axis shows this gap.
- The care-referenced model adds little beyond ordinary in-distribution fitting (Q4-trained controls are symmetric).
