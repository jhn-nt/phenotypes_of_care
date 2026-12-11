# Reproducibility Guide

This guide covers offline verification, publication figure generation, and running the MIMIC-IV v3.1 and eICU-CRD v2.0 audit pipelines locally. No patient-level data are redistributed in this repository.

## 1. Environment setup

- Python 3.9+ (tested on Python 3.9 and 3.13)
- Standard CPU workstation (~8 GB RAM; no GPU required)

Offline testing and figure regeneration (no patient data and no `xgboost` required):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Full modeling environment (adds `xgboost`, `statsmodels`, `openpyxl`, and Jupyter):

```bash
pip install -e ".[modeling,notebooks,dev]"
# or exact pinned dependencies:
pip install -r requirements.txt
```

## 2. Regenerate publication figures (offline)

All tracked figures in [`figures/`](figures/) regenerate offline at 300 DPI PNG/TIFF and vector PDF:

```bash
python scripts/generate_figures.py --out-dir figures
```

To regenerate full multi-specification, TOST equivalence, and per-quartile ECE figures from locally produced summary CSVs:

```bash
python scripts/generate_figures.py \
  --out-dir figures \
  --mimic-spec-csv /path/to/robustness_summary.csv \
  --eicu-spec-csv /path/to/eicu_robustness_summary.csv \
  --tost-csv /path/to/audit_pairwise_tost.csv \
  --ece-csv /path/to/calibration_by_quartile.csv
```

See [`figures/README.md`](figures/README.md) for the complete figure inventory.

## 3. Run the analysis pipelines (credentialed PhysioNet data)

Access to MIMIC-IV v3.1 (`doi:10.13026/kpb9-mt58`) and eICU-CRD v2.0 (`doi:10.13026/C2WM1R`) requires PhysioNet credentialing and data use agreement sign-off. Expected local directory schemas and predictor definitions are documented in [`data/README.md`](data/README.md).

### MIMIC-IV v3.1 (mouthcare and turning)

```bash
export MOUTHCARE_DIR="/path/to/mimic_mouthcare_extract"
export TURNING_DIR="/path/to/mimic_turning_extract"

python scripts/run_mimic_analysis.py \
  --mouthcare-dir "$MOUTHCARE_DIR" \
  --turning-dir "$TURNING_DIR" \
  --out-dir outputs/mimic \
  --first-stay \
  --within-era \
  --exclude-glucose \
  --seeds 20 \
  --cal-fraction 0.15
```

Outputs include summary tables (`mimic_cohort_descriptives.csv`, `mimic_race_results.csv`, `mimic_quartile_results.csv`, `mimic_tost_summary.csv`, `mimic_ece_summary.csv`, `mortality_results.xlsx`) and all cohort and diagnostic figures (per-quartile feature heatmaps, care-interval distributions with quartile cutoffs, count/mortality heatmaps, Clinical-Regime Decomposition, four-configuration delta-AUROC panels, calibration reliability curves, ECE bar plots, and TOST comparison).

Key flags:
- `--first-stay` / `--all-stays`: keep first eligible ICU stay per `subject_id` (default) vs retain repeat stays.
- `--within-era` / `--across-stratum`: assign quartiles within `(severity, anchor_year_group)` (default) vs unadjusted across SOFA stratum.
- `--exclude-glucose` / `--include-glucose`: 35 primary predictors (default) vs 37 predictors adding `glucose_min` and `glucose_max`.
- `--model xgboost|logistic`: primary regularized XGBoost (`xgboost`, default) or logistic regression sensitivity (`logistic`).

### eICU-CRD v2.0 (glycemic monitoring and pain reassessment)

```bash
export EICU_DATA_DIR="/path/to/eicu_csv_extracts"

python scripts/run_eicu_validation.py \
  --eicu-dir "$EICU_DATA_DIR" \
  --out-dir outputs/eicu \
  --first-stay \
  --within-hospital \
  --interval-unit minutes \
  --seeds 20 \
  --cal-fraction 0.15
```

Key flags:
- `--eicu-dir`: automatically resolves `feats_glucose.csv` / `feats_pain.csv` or `glucose_combined.csv` / `pain_combined.csv`.
- `--first-stay` / `--all-stays`: keep first eligible ICU stay per `uniquepid` (default) vs retain repeat stays.
- `--within-hospital` / `--across-band`: assign quartiles within `(APACHE band, hospitalid)` (default) vs across APACHE band only.
- `--interval-unit minutes|hours`: divides `average_item_interval` by 60 when reporting hours (`minutes`, default) or keeps raw hours (`hours`).
- `--model xgboost|logistic`: primary XGBoost (`xgboost`, default) or logistic regression sensitivity (`logistic`).

### Full 24-specification robustness suite (Tables S1-S7 and Figures 2-4)

Run all 15 MIMIC-IV specifications, all 9 eICU-CRD specifications, hospital split-half replications, calibration metrics (intercept, slope, Brier, ECE, model-based concordance), mechanism checks, and TOST equivalence audits in one command:

```bash
python scripts/run_robustness_suite.py \
  --mouthcare-dir "$MOUTHCARE_DIR" \
  --turning-dir "$TURNING_DIR" \
  --eicu-dir "$EICU_DATA_DIR" \
  --out-dir outputs/robustness \
  --seeds 20 \
  --n-boot 2000
```

This writes all supplementary CSV tables (`robustness_summary.csv`, `robustness_per_seed.csv`, `eicu_robustness_summary.csv`, `eicu_robustness_per_seed.csv`, `quartile_characteristics.csv`, `calibration_by_quartile.csv`, `eicu_split_half_replication.csv`, `audit_pairwise_tost.csv`, `eicu_audit_pairwise_tost.csv`, `mechanism_and_clinical.csv`, `missingness_indicator_check.csv`) and renders full multi-specification Figures 2, 3, 4, and S2 into `outputs/robustness/figures/`.

SQL cohort extraction queries live in [`sql/mimic_extraction.sql`](sql/mimic_extraction.sql) and [`sql/eicu_extraction.sql`](sql/eicu_extraction.sql).

### Interactive walkthrough notebooks

For first-run interactive exploration, open `main/care_phenotypes_mimic.ipynb` or `main/eicu_validation.ipynb`. Both notebooks are thin wrappers that invoke the exact CLI functions in `scripts/` without duplicating analysis logic.

## 4. Repository layout

| Path | Role |
|---|---|
| `scripts/run_mimic_analysis.py` | MIMIC-IV v3.1 CLI pipeline, summary exports, and cohort/diagnostic figures. |
| `scripts/run_eicu_validation.py` | eICU-CRD v2.0 external validation CLI pipeline, exports, and figures. |
| `scripts/run_robustness_suite.py` | Full 24-specification robustness suite (15 MIMIC-IV, 9 eICU-CRD), mechanism checks, split-half replication, TOST, and CSV-driven Figures 2-4 & S2. |
| `scripts/generate_figures.py` | Offline and CSV-driven publication figure generator (`figures/`). |
| `sql/` | Cohort and care-process SQL extraction queries (`sql/mimic_extraction.sql`, `sql/eicu_extraction.sql`). |
| `scripts/audit_utils.py` | Shared deduplication, deterministic quartiles, pre-fit held-out calibration, closed-boundary ECE, Phipson-Smyth JT permutation tests, DeLong, and bootstrap TOST helpers. |
| `scripts/plot_style.py` | Unified colorblind-safe Okabe-Ito / Tol styling and 300 DPI PNG/TIFF + vector PDF builders. |
| `figures/` | Tracked publication figures (`fig1_study_design`, `fig2_mimic_confounding_summary`, `fig3_eicu_confounding_summary`, `fig_s1_cohort_overview`) and [`figures/README.md`](figures/README.md). |
| `main/` | Thin first-run walkthrough notebooks calling `scripts/`. |
| `tests/test_pipeline_smoke.py` | Offline pytest suite (thin-notebook AST checks, statistical unit tests, end-to-end synthetic CLI tests, and Table 1/Table 2 number-parity checks). |
| `data/README.md` | PhysioNet access instructions, cohort schemas, and predictor definitions. |
| `pyproject.toml`, `CITATION.cff`, `CONTRIBUTING.md`, `LICENSE` | Packaging, citation metadata, contribution guide, and MIT License. |
