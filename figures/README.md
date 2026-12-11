# Publication Figures

All figures in this directory are generated reproducibly by `scripts/generate_figures.py` at 300 DPI (PNG / lossless LZW TIFF) and vector PDF using colorblind-safe Okabe-Ito / Tol palettes (`scripts/plot_style.py`). **No patient-level data are used or stored here.**

## Tracked figures

| File | Description | Source |
|---|---|---|
| `fig1_study_design.{png,pdf,tiff}` | Figure 1: Study design schematic across MIMIC-IV v3.1 and eICU-CRD v2.0 cohorts, quartile stratification, models, evaluation, and TOST audits. | Built purely from `scripts/plot_style.py:plot_study_design_fig1`. |
| `fig2_mimic_confounding_summary.{png,pdf}` | MIMIC-IV low-SOFA Q1-minus-Q4 AUROC gap before (across stratum) and after (within calendar era) structural adjustment for mouthcare and turning. | Manuscript Table 2 aggregate summary values (20-seed first-stay estimates). |
| `fig3_eicu_confounding_summary.{png,pdf}` | eICU-CRD APACHE IVa window Q1-minus-Q4 AUROC gap before (across APACHE band) and after (within hospital) structural adjustment for glycemic monitoring and pain reassessment. | Manuscript Table 2 aggregate summary values (20-seed first-stay estimates). |
| `fig_s1_cohort_overview.{png,pdf}` | Supplementary Figure S1: Analytic cohort sizes, MIMIC-IV v3.1 SOFA stratum breakdown, and in-hospital mortality rates across all four first-stay cohorts. | Manuscript Table 1 aggregate summary values. |

## Additional cohort-level figures generated from local data

Running `scripts/run_mimic_analysis.py` against local credentialed MIMIC-IV extracts automatically generates the per-quartile supplementary cohort figures (matching Extended Data Figure 1) into `<out-dir>/figures/` at 300 DPI PNG and vector PDF:

- `mimic_s1_feature_heatmaps_{mouthcare,turning}.{png,pdf}` (`plot_cohort_feature_heatmaps`): 3-panel Low/Medium/High SOFA x Q1-Q4 clinical feature and mortality heatmaps.
- `mimic_s1_interval_dist_{mouthcare,turning}.{png,pdf}` (`plot_care_interval_distributions`): 3-panel care-interval histograms with quartile cutoff badges (log-x scale with narrow-IQR offset for turning).
- `mimic_s1_counts_mortality_{mouthcare,turning}.{png,pdf}` (`plot_cohort_counts_mortality_heatmaps`): 2-panel patient count (N) and in-hospital mortality rate heatmaps across SOFA strata and quartiles.
- `mimic_delta_auroc_{care}_{severity}.{png,pdf}`, `mimic_clinical_regime_decomposition.{png,pdf}`, `mimic_calibration.{png,pdf}`, and `mimic_ece_by_quartile.{png,pdf}` (`plot_ece_by_quartile`, also available via `scripts/generate_figures.py --ece-csv`).

## Regenerate default figures (offline, no data required)

```bash
python scripts/generate_figures.py --out-dir figures
```

## Regenerate full multi-specification and TOST figures from result CSVs

Once full specification summary CSVs (`robustness_summary.csv`, `eicu_robustness_summary.csv`) or TOST pairwise CSVs (`mimic_tost_summary.csv`, `eicu_tost_summary.csv`, or `audit_pairwise_tost.csv`) are produced locally, render the full figures via:

```bash
python scripts/generate_figures.py \
  --out-dir figures \
  --mimic-spec-csv /path/to/robustness_summary.csv \
  --eicu-spec-csv /path/to/eicu_robustness_summary.csv \
  --tost-csv /path/to/audit_pairwise_tost.csv
```

To regenerate a single figure subset (for example Figure 1 only):

```bash
python scripts/generate_figures.py --out-dir figures --only fig1
```
