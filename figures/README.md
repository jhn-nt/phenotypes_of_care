# Publication Figures

All figures in this directory are generated reproducibly by `scripts/generate_figures.py` at 300 DPI (PNG / lossless LZW TIFF) and vector PDF using colorblind-safe Okabe-Ito / Tol palettes (`scripts/plot_style.py`). **No patient-level data are used or stored here.**

## Tracked figures

| File | Description | Source |
|---|---|---|
| `fig1_study_design.{png,pdf,tiff}` | **Figure 1:** Study design schematic across MIMIC-IV v3.1 and eICU-CRD v2.0 cohorts, quartile stratification, models, evaluation, and TOST audits. | `scripts/plot_style.py:plot_study_design_fig1` (Table 1 cohort sizes). |
| `fig2_mimic_forest.{png,pdf}` | **Figure 2 (full 15 specifications):** MIMIC-IV low-SOFA Q1-minus-Q4 AUROC gaps across all 15 specifications with `P (ref vs conv)` and highlighted primary calendar-era row. | `results/revision_2026-12-09/robustness_summary.csv`. |
| `fig3_eicu_forest.{png,pdf}` | **Figure 3 (full 11 rows):** eICU-CRD Q1-minus-Q4 AUROC gaps across all 8 APACHE IVa window specifications plus the 3 full-range APACHE IVa tertiles (`Low`, `Medium`, `High`), with highlighted primary within-hospital row. | `results/revision_2026-12-09/eicu_robustness_summary.csv`. |
| `fig2_mimic_confounding_summary.{png,pdf}` | Compact Table 2 summary for MIMIC-IV before (across stratum) and after (within calendar era) adjustment. | Manuscript Table 2 aggregate values. |
| `fig3_eicu_confounding_summary.{png,pdf}` | Compact Table 2 summary for eICU-CRD before (across APACHE band) and after (within hospital) adjustment. | Manuscript Table 2 aggregate values. |
| `fig_s1_cohort_overview.{png,pdf}` | **Supplementary Figure S1A:** Analytic cohort sizes, MIMIC-IV v3.1 SOFA stratum breakdown, and in-hospital mortality rates across all four first-stay cohorts. | Manuscript Table 1 aggregate values (`results/revision_2026-12-10/table1_cohorts.csv`). |

## Additional cohort-level figures generated from local data

Running `scripts/run_mimic_analysis.py` against local credentialed MIMIC-IV extracts generates the per-quartile supplementary cohort and diagnostic figures (Figures S1B-G and S2A-D) into `<out-dir>/figures/` at 300 DPI PNG and vector PDF:

- `mimic_s1_feature_heatmaps_{mouthcare,turning}.{png,pdf}` (`plot_cohort_feature_heatmaps`): 3-panel Low/Medium/High SOFA x Q1-Q4 clinical feature and mortality heatmaps.
- `mimic_s1_interval_dist_{mouthcare,turning}.{png,pdf}` (`plot_care_interval_distributions`): 3-panel care-interval histograms with quartile cutoff badges (log-x scale with narrow-IQR offset for turning).
- `mimic_s1_counts_mortality_{mouthcare,turning}.{png,pdf}` (`plot_cohort_counts_mortality_heatmaps`): 2-panel patient count (N) and in-hospital mortality rate heatmaps across SOFA strata and quartiles.
- `mimic_delta_auroc_{care}_{severity}.{png,pdf}`, `mimic_clinical_regime_decomposition.{png,pdf}`, `mimic_calibration.{png,pdf}`, and `mimic_ece_by_quartile.{png,pdf}` (`plot_ece_by_quartile`).

## Regenerate figures (offline)

```bash
python scripts/generate_figures.py --out-dir figures
```
