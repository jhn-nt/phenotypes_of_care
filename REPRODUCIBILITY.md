# Reproducibility Guide

This guide covers offline verification, publication figure generation, and running both the reference notebook (`main/revision_analysis.ipynb` + `src/`) and standalone CLI pipelines (`scripts/`) on credentialed MIMIC-IV v3.1 and eICU-CRD v2.0 extracts. No patient-level data are redistributed in this repository.

## 1. Environment setup

- Python 3.9+ for offline tests, figure generation, and `scripts/` (`pyproject.toml`)
- Python 3.13 reference lockfile in `requirements.txt` (`xgboost==3.4.1`, `scikit-learn==1.9.1`, `pandas==3.0.5`, `statsmodels==0.15.0`) used for the committed `results/revision_2026-12-*/` runs
- Standard CPU workstation (~8 GB RAM; no GPU required)

Offline testing and figure regeneration (no patient data and no `xgboost` required):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Full modeling environment (adds `xgboost`, `statsmodels`, `openpyxl`, `pillow`, and Jupyter):

```bash
pip install -e ".[modeling,notebooks,dev]"
# or exact Python 3.13 reference versions:
pip install -r requirements.txt
```

## 2. Regenerate publication figures (offline)

All tracked figures in [`figures/`](figures/) regenerate offline at 300 DPI PNG/TIFF and vector PDF directly from the committed aggregate CSVs in `results/revision_2026-12-09/` and `results/revision_2026-12-10/`:

```bash
python scripts/generate_figures.py --out-dir figures
```

This builds `fig1_study_design.{png,pdf,tiff}`, `fig2_mimic_forest.{png,pdf}` (all 15 MIMIC-IV specifications), `fig3_eicu_forest.{png,pdf}` (all 8 eICU window specifications plus the 3 full-range APACHE IVa tertiles), `fig2_mimic_confounding_summary.{png,pdf}`, `fig3_eicu_confounding_summary.{png,pdf}`, and `fig_s1_cohort_overview.{png,pdf}`.

To render custom CSVs (including TOST and ECE plots):

```bash
python scripts/generate_figures.py \
  --out-dir figures \
  --mimic-spec-csv results/revision_2026-12-09/robustness_summary.csv \
  --eicu-spec-csv results/revision_2026-12-09/eicu_robustness_summary.csv \
  --tost-csv /path/to/tost_plot_table.csv \
  --ece-csv results/revision_2026-12-09/calibration_by_quartile.csv
```

See [`figures/README.md`](figures/README.md) for the complete figure inventory.

## 3. Run the reference analysis (`main/revision_analysis.ipynb` + `src/`)

Access to MIMIC-IV v3.1 (`doi:10.13026/kpb9-mt58`) and eICU-CRD v2.0 (`doi:10.13026/C2WM1R`) requires PhysioNet credentialing and data use agreement sign-off. Expected local directory schemas and SQL queries are documented in [`data/README.md`](data/README.md).

1. Run the BigQuery queries in [`sql/mimic_extraction.sql`](sql/mimic_extraction.sql) and save the MIMIC-IV pickled tables under `data/care_phenotypes_data/{mouthcare,turningcare}/`.
2. Run [`sql/eicu_extraction.sql`](sql/eicu_extraction.sql) and save the four CSVs under `data/eicu/` (`eicu_cohort.csv`, `eicu_glucose_daily.csv`, `eicu_pain_daily.csv`, `eicu_insulin.csv`).
3. Execute `main/revision_analysis.ipynb` top-to-bottom. All outputs write cleanly to `results/rerun/` without overwriting the committed `results/revision_2026-12-*/` directories.
4. For the swab-inclusive MIMIC-IV sensitivity analysis (`results/revision_2026-12-11/`), run [`sql/mimic_care_extraction.sql`](sql/mimic_care_extraction.sql) to save `data/mimic_care_events.csv` and `data/mimic_vent.csv`, run `python src/build_mimic_care.py`, and point `DATA` in `main/revision_analysis.ipynb` to `data/care_phenotypes_data_rebuilt`.

## 4. Run the standalone CLI pipelines (`scripts/`)

### MIMIC-IV v3.1 (mouthcare and turning)

```bash
export MOUTHCARE_DIR="data/care_phenotypes_data/mouthcare"
export TURNING_DIR="data/care_phenotypes_data/turningcare"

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

Outputs include summary tables (`mimic_cohort_descriptives.csv`, `mimic_race_results.csv`, `mimic_quartile_results.csv`, `mimic_tost_summary.csv`, `mimic_ece_summary.csv`, `mortality_results.xlsx`) and all supplementary cohort and diagnostic figures (per-quartile feature heatmaps, care-interval distributions with quartile cutoffs, count/mortality heatmaps, Clinical-Regime Decomposition, four-configuration delta-AUROC panels, calibration reliability curves, ECE bar plots, and TOST comparison).

### eICU-CRD v2.0 (glycemic monitoring and pain reassessment)

```bash
export EICU_DATA_DIR="data/eicu"

python scripts/run_eicu_validation.py \
  --eicu-dir "$EICU_DATA_DIR" \
  --out-dir outputs/eicu \
  --first-stay \
  --within-hospital \
  --seeds 20 \
  --cal-fraction 0.15
```

`scripts/run_eicu_validation.py` automatically detects the four-CSV `sql/eicu_extraction.sql` layout (`eicu_cohort.csv`, `eicu_glucose_daily.csv`, `eicu_pain_daily.csv`, `eicu_insulin.csv`, intervals in hours) as well as legacy single-CSV extracts (`feats_glucose.csv`/`feats_pain.csv`).

### Full 24-specification robustness suite

```bash
python scripts/run_robustness_suite.py \
  --mouthcare-dir "$MOUTHCARE_DIR" \
  --turning-dir "$TURNING_DIR" \
  --eicu-dir "$EICU_DATA_DIR" \
  --out-dir outputs/robustness \
  --seeds 20 \
  --n-boot 2000
```

### Interactive walkthrough notebooks

For interactive exploration, open `main/revision_analysis.ipynb` (complete reference analysis calling `src/`), or the thin walkthrough notebooks `main/care_phenotypes_mimic.ipynb` and `main/eicu_validation.ipynb` calling `scripts/`.

## 5. Repository layout

| Path | Role |
|---|---|
| `src/carepheno.py`, `src/stats.py`, `src/robustness.py` | Reference analysis modules backing `main/revision_analysis.ipynb` and all committed `results/revision_*/` CSVs. |
| `src/build_mimic_care.py` | Rebuilds MIMIC-IV `proxy.pkl` for the swab-inclusive oral-care sensitivity analysis (`results/revision_2026-12-11/`). |
| `main/revision_analysis.ipynb` | Reference end-to-end analysis notebook producing all manuscript tables and sensitivity checks. |
| `results/revision_2026-12-{09,10,11}/` | Committed aggregate CSV outputs, summary notes (`REPORT.md`, `README.md`), and figures (zero patient-level data; cells with implied `n < 10` suppressed). |
| `sql/` | BigQuery SQL extraction queries (`mimic_extraction.sql`, `mimic_care_extraction.sql`, `eicu_extraction.sql`). |
| `scripts/` | Standalone CLI pipelines (`run_mimic_analysis.py`, `run_eicu_validation.py`, `run_robustness_suite.py`, `generate_figures.py`), shared statistics (`audit_utils.py`), and publication plot builders (`plot_style.py`). |
| `figures/` | Tracked publication figures (`fig1_study_design`, `fig2_mimic_forest`, `fig3_eicu_forest`, `fig2_mimic_confounding_summary`, `fig3_eicu_confounding_summary`, `fig_s1_cohort_overview`) and [`figures/README.md`](figures/README.md). |
| `main/care_phenotypes_mimic.ipynb`, `main/eicu_validation.ipynb` | Thin first-run walkthrough notebooks calling `scripts/`. |
| `tests/test_pipeline_smoke.py` | Offline pytest suite covering `src/`, `scripts/`, SQL schemas, notebook AST/hygiene, privacy small-cell guards, and Table 1/Table 2 parity. |
| `data/README.md` | PhysioNet access instructions, SQL output contracts, cohort schemas, and predictor definitions. |
| `pyproject.toml`, `requirements.txt`, `CITATION.cff`, `CONTRIBUTING.md`, `LICENSE` | Packaging, pinned Python 3.13 lockfile, citation metadata, contribution guide, and MIT License. |
