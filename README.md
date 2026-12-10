# Phenotypes of Care: ICU Mortality Model Audits

Analysis code, shared audit utilities, and publication-grade figure builders for *Fairness audits of ICU mortality models by care process phenotype are confounded by repeat stays, calendar time and hospital* (MIT Critical Data).

This repository implements the core MIMIC-IV (mouthcare and turning) and eICU-CRD (glycemic monitoring and pain reassessment) mortality model audits comparing conventional all-quartile models against Q1-trained reference models across care-process quartiles and demographic axes, with held-out Platt calibration, deterministic quartile assignment, first-stay deduplication, TOST equivalence testing, and 300 DPI colorblind-safe figure exports.

> **Repository status note:** This branch updates the existing notebooks (`main/care_phenotypes_mimic.ipynb` and `main/eicu_validation.ipynb`) and adds shared utilities (`scripts/`), smoke tests (`tests/`), and packaging metadata. The full `JAMIA_version` 24-specification multi-specification analysis suite (15 MIMIC-IV and 9 eICU-CRD specifications across 20 random seeds, full-range tertiles, and hospital split-half replications) together with the SQL/CSV cohort extraction queries awaits Raffaele Giancotti's upcoming push.

## Contents

| Path | Description |
|---|---|
| `main/care_phenotypes_mimic.ipynb` | MIMIC-IV analysis (mouthcare and turning): first-stay deduplication, within-era deterministic quartiles, 35-vs-37 predictor toggle, held-out 15% Platt calibration, TOST equivalence, Clinical-Regime Decomposition, and 300 DPI PNG + PDF plots. |
| `main/eicu_validation.ipynb` | eICU-CRD external validation (glycemic monitoring and pain reassessment): flexible CSV naming (`feats_*.csv` or `*_combined.csv`), within-hospital quartiles, interval-unit toggle, held-out calibration, TOST equivalence, and 300 DPI PNG + PDF plots. |
| `scripts/audit_utils.py` | Shared statistical helpers: `deduplicate_first_stay`, `assign_care_quartiles`, `split_train_cal`, `compute_ece`, `perm_max_jt`, `directional_jt`, `bootstrap_auroc_diff_and_tost`, and `bootstrap_delta_vs_cohort`. |
| `scripts/plot_style.py` | Publication figure defaults (Okabe-Ito / Tol colorblind-safe palettes, 300 DPI PNG/TIFF + vector PDF export) and builders (`plot_study_design_fig1`, `plot_spec_forest`, `plot_tost_comparison`). |
| `tests/test_pipeline_smoke.py` | Offline pytest smoke suite (requires no patient data and no XGBoost): validates AST syntax of every notebook code cell, tests all statistical helpers, and renders sample publication figures. |
| `data/README.md` | PhysioNet data access instructions, cohort definitions, expected `.pkl` and `.csv` layouts, feature sets, and interval-unit conventions. |
| `pyproject.toml` | PEP 621 package metadata, optional extras (`modeling`, `notebooks`, `dev`), pytest, and ruff configuration. |
| `requirements.txt` | Legacy pinned dependency versions for exact reproduction of earlier runs. |
| `CONTRIBUTING.md` | Local setup, offline verification gate, PhysioNet data handling rules, and PR workflow. |
| `CITATION.cff` | Citation File Format (CFF 1.2.0) metadata for software and manuscript citation. |

The two notebooks are independent and can be executed in either order.

## System requirements

- Python 3.9+ (tested on Python 3.9 and 3.13)
- Standard CPU workstation; approximately 8 GB RAM is sufficient
- No GPU required

## Installation

For offline smoke tests and plotting utilities (no patient data required):

```bash
git clone https://github.com/jhn-nt/phenotypes_of_care.git
cd phenotypes_of_care
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

For full end-to-end notebook execution with XGBoost and statsmodels:

```bash
pip install -e ".[modeling,notebooks,dev]"
# or exact legacy pinned versions:
pip install -r requirements.txt
```

## Data access

Both analyses use credentialed PhysioNet databases that cannot be redistributed here. Access requires a PhysioNet account, CITI "Data or Specimens Only Research" training, and a signed Data Use Agreement (DUA) for each database:

- MIMIC-IV: https://physionet.org/content/mimiciv/
- eICU Collaborative Research Database (eICU-CRD): https://physionet.org/content/eicu-crd/

Expected file schemas, predictor lists, and metadata columns are documented in [`data/README.md`](data/README.md). Never commit `.pkl`, `.csv`, or `.xlsx` patient extracts.

## Running the analysis

Set input paths via environment variables before launching Jupyter:

```bash
export MOUTHCARE_DIR="/path/to/mimic_mouthcare_extract"
export TURNING_DIR="/path/to/mimic_turning_extract"
export EICU_DATA_DIR="/path/to/eicu_csv_extracts"
export OUTPUT_FOLDER="figures"
export OUTPUT_EXCEL="mortality_results.xlsx"
```

### Key configuration toggles

- **MIMIC-IV (`main/care_phenotypes_mimic.ipynb`, Cell 2):**
  - `FIRST_STAY_ONLY = True`: keeps the first eligible ICU stay per `subject_id` (ordered by `intime`, then `stay_id`) when `subject_id` is present.
  - `WITHIN_ERA = True`: assigns care quartiles within `(severity, anchor_year_group)` when `anchor_year_group` is present; falls back to `severity` otherwise.
  - `EXCLUDE_GLUCOSE = True`: uses 35 physiology predictors (primary specification, excluding `glucose_min` and `glucose_max`); set `False` for the 37-predictor sensitivity specification.
  - `CAL_FRACTION = 0.15`: stratified 15% holdout split from each training fold BEFORE XGBoost fitting so Platt and isotonic calibration are strictly out-of-sample.
- **eICU-CRD (`main/eicu_validation.ipynb`, Cell 1):**
  - `EICU_DATA_DIR`: folder containing either `feats_glucose.csv` / `feats_pain.csv` or `glucose_combined.csv` / `pain_combined.csv` (both naming conventions are resolved automatically).
  - `FIRST_STAY_ONLY = True`: keeps the first eligible ICU stay per `uniquepid` when present.
  - `WITHIN_HOSPITAL = True`: assigns care quartiles within `(APACHE band, hospitalid)` when `hospitalid` is present.
  - `INTERVAL_IN_MINUTES = True`: divides `average_item_interval` by 60 when reporting hours in cohort summary tables; set `False` if your extracted CSV already stores intervals in hours.
  - `CAL_FRACTION = 0.15`: stratified 15% pre-fit holdout for Platt and isotonic calibration.

### Outputs and methodological safeguards

- **Held-out calibration:** Platt scaling and isotonic regression are fitted on a stratified 15% holdout split before XGBoost training (`scripts/audit_utils.py:split_train_cal`), preventing in-sample calibration leakage.
- **Closed-boundary ECE:** `compute_ece` includes `y_prob == 1.0` in the final bin (`[lo, hi]`), preventing dropped extreme probabilities.
- **Deterministic quartiles:** `assign_care_quartiles` sorts by `(freq_col, id_col)` before rank-based `qcut`, making quartile labels invariant to input row order.
- **Equivalence testing:** `bootstrap_auroc_diff_and_tost` computes 95% and 90% patient-level bootstrap intervals and evaluates TOST equivalence on a `+-0.05` AUROC margin uniformly across demographic and care-quartile contrasts.
- **Publication figures:** Notebooks export 300 DPI PNG and vector PDF files to `OUTPUT_FOLDER` using colorblind-safe Okabe-Ito / Tol palettes (`scripts/plot_style.py`). Figure 1 can also be rendered offline directly via `scripts.plot_style.plot_study_design_fig1`.

### Runtime

On a standard desktop workstation, end to end:

- `main/care_phenotypes_mimic.ipynb`: approximately 60 minutes
- `main/eicu_validation.ipynb`: approximately 40 minutes
- `pytest -q` (offline smoke suite): under 5 seconds

## Reproducibility

Given the same cohort extracts and random seed `42`, preprocessing, deterministic quartile assignment, stratified splits, held-out calibration, and bootstrap/permutation resampling are fully reproducible. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for offline verification commands.

## License

MIT License. See [`LICENSE`](LICENSE).

## Citation

If you use this code, please cite the manuscript (see [`CITATION.cff`](CITATION.cff)):

```bibtex
@article{giancotti2026phenotypes,
  title   = {Fairness audits of ICU mortality models by care process phenotype
             are confounded by repeat stays, calendar time and hospital},
  author  = {Giancotti, Raffaele and Upariputtanggoon, Nachanon and
             Al Attrach, Rafi and AL-Louzi, Rawad M. and Angelotti, Giovanni and
             Cajas, Sebasti{\'a}n A. and Chaisutyakorn, Krittaphas and
             Ellen, Jacob G. and Hernandez-Boussard, Tina and
             Kleinlein, Ricardo and Lorenzi, Lucia M. and
             Nanyonjo, Josephine and Celi, Leo A.},
  year    = {2026},
  note    = {Manuscript prepared for submission (MIT Critical Data);
             code: \url{https://github.com/jhn-nt/phenotypes_of_care}}
}
```
