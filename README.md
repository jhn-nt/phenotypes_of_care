# Phenotypes of Care: ICU Mortality Model Audits

Scripts-first analysis pipelines, shared audit utilities, and reproducible publication-grade figure builders for *Fairness audits of ICU mortality models by care process phenotype are confounded by repeat stays, calendar time and hospital* (MIT Critical Data).

All core analysis logic lives in standalone, CLI-driven Python scripts under `scripts/`. The notebooks under `main/` are strictly thin first-run quickstart walkthroughs that import and invoke `scripts/` with zero duplicated business logic. Publication figures generated without patient-level data are tracked directly under [`figures/`](figures/).

> **Repository status note:** This branch converts the MIMIC-IV and eICU-CRD pipelines into standalone CLI scripts, adds shared statistical/plotting modules, tracked reproducible `figures/`, and end-to-end offline tests. The full `JAMIA_version` 24-specification multi-specification suite (all 15 MIMIC-IV and 9 eICU-CRD specifications, full-range tertiles, hospital split-half replications, and SQL/CSV cohort extraction queries) awaits Raffaele Giancotti's upcoming push.

## Repository layout

| Path | Description |
|---|---|
| `scripts/run_mimic_analysis.py` | Standalone CLI pipeline for MIMIC-IV (mouthcare and turning): first-stay deduplication, within-era deterministic quartiles, 35-vs-37 predictor toggle, multi-seed CV with pre-fit held-out Platt/isotonic calibration, TOST equivalence, SOFA sweep, CSV/Excel and figure export. |
| `scripts/run_eicu_validation.py` | Standalone CLI pipeline for eICU-CRD (glycemic monitoring and pain reassessment): flexible CSV naming (`feats_*.csv` or `*_combined.csv`), within-hospital quartiles, interval-unit toggle, APACHE IVa sweep, held-out calibration, TOST equivalence, CSV and figure export. |
| `scripts/generate_figures.py` | Standalone CLI figure generator populating `figures/` at 300 DPI PNG/TIFF + vector PDF (Figure 1 study design, Table 2 confounding summaries, Supplementary Figure S1 cohort overview, and optional CSV-driven Figures 2, 3, and 4). |
| `scripts/audit_utils.py` | Shared statistical helpers (`deduplicate_first_stay`, `assign_care_quartiles`, `split_train_cal`, `compute_ece`, `perm_max_jt`, `directional_jt`, `bootstrap_auroc_diff_and_tost`, `bootstrap_delta_vs_cohort`, `delong_independent`, and calibration/model factories). |
| `scripts/plot_style.py` | Publication figure defaults (Okabe-Ito / Tol colorblind-safe palettes, 300 DPI PNG + lossless LZW TIFF + vector PDF export) and reusable builders (`plot_study_design_fig1`, `plot_spec_forest`, `plot_tost_comparison`, `plot_v2_cohort_overview`, `plot_cohort_feature_heatmaps`, `plot_care_interval_distributions`, `plot_cohort_counts_mortality_heatmaps`, `plot_ece_by_quartile`). |
| `figures/` | Tracked publication figures (`fig1_study_design.{png,pdf,tiff}`, `fig2_mimic_confounding_summary.{png,pdf}`, `fig3_eicu_confounding_summary.{png,pdf}`, `fig_s1_cohort_overview.{png,pdf}`) and [`figures/README.md`](figures/README.md). Zero patient-level data. |
| `main/care_phenotypes_mimic.ipynb` | Thin first-run interactive walkthrough invoking `scripts/run_mimic_analysis.py` (no duplicated logic). |
| `main/eicu_validation.ipynb` | Thin first-run interactive walkthrough invoking `scripts/run_eicu_validation.py` (no duplicated logic). |
| `tests/test_pipeline_smoke.py` | Offline pytest suite (requires no patient data and no XGBoost): thin-notebook AST checks, statistical unit tests, and end-to-end CLI smoke tests of all three scripts. |
| `data/README.md` | PhysioNet access instructions, cohort definitions, expected `.pkl` and `.csv` schemas, predictor sets, and interval-unit conventions. |
| `pyproject.toml`, `CITATION.cff`, `CONTRIBUTING.md`, `LICENSE` | Packaging metadata, citation metadata (CFF 1.2.0), contributor guide, and MIT License. |

## System requirements & installation

- Python 3.9+ (tested on Python 3.9 and 3.13)
- Standard CPU workstation (~8 GB RAM; no GPU required)

Offline verification and figure regeneration (no patient data and no XGBoost required):

```bash
git clone https://github.com/jhn-nt/phenotypes_of_care.git
cd phenotypes_of_care
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Full modeling environment (adds `xgboost`, `statsmodels`, `openpyxl`, and Jupyter):

```bash
pip install -e ".[modeling,notebooks,dev]"
# or exact legacy pinned versions:
pip install -r requirements.txt
```

## Regenerating `figures/` (offline)

No patient-level data are needed to reproduce the tracked figures in [`figures/`](figures/):

```bash
python scripts/generate_figures.py --out-dir figures
```

To build full multi-specification Figures 2 and 3 and the TOST equivalence Figure 4 from local summary CSVs:

```bash
python scripts/generate_figures.py \
  --out-dir figures \
  --mimic-spec-csv /path/to/robustness_summary.csv \
  --eicu-spec-csv /path/to/eicu_robustness_summary.csv \
  --tost-csv /path/to/audit_pairwise_tost.csv
```

See [`figures/README.md`](figures/README.md) for the complete figure inventory and provenance.

## Running the analysis pipelines (CLI)

Both databases are credentialed PhysioNet datasets that cannot be redistributed here (see [`data/README.md`](data/README.md)):

- MIMIC-IV: https://physionet.org/content/mimiciv/
- eICU Collaborative Research Database (eICU-CRD): https://physionet.org/content/eicu-crd/

### 1. MIMIC-IV primary analysis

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

Key flags:
- `--first-stay` / `--all-stays`: keep first eligible ICU stay per `subject_id` (default) vs retain repeat stays.
- `--within-era` / `--across-stratum`: assign quartiles within `(severity, anchor_year_group)` (default) vs unadjusted across SOFA stratum.
- `--exclude-glucose` / `--include-glucose`: 35 primary predictors (default) vs 37 predictors adding `glucose_min`/`glucose_max`.
- `--model xgboost|logistic`: primary regularized XGBoost (`xgboost`, default) or logistic regression sensitivity / offline sklearn smoke mode (`logistic`).

### 2. eICU-CRD external validation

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
- `--eicu-dir`: automatically resolves either `feats_glucose.csv` / `feats_pain.csv` or `glucose_combined.csv` / `pain_combined.csv`.
- `--first-stay` / `--all-stays`: keep first eligible ICU stay per `uniquepid` (default) vs retain repeat stays.
- `--within-hospital` / `--across-band`: assign quartiles within `(APACHE band, hospitalid)` (default) vs across APACHE band only.
- `--interval-unit minutes|hours`: divides `average_item_interval` by 60 when reporting hours (`minutes`, default) or preserves raw hours (`hours`).
- `--model xgboost|logistic`: primary XGBoost (`xgboost`, default) or logistic regression (`logistic`).

### 3. First-run quickstart notebooks

For interactive exploration after setting `MOUTHCARE_DIR`, `TURNING_DIR`, or `EICU_DATA_DIR`, launch `main/care_phenotypes_mimic.ipynb` or `main/eicu_validation.ipynb`. Both notebooks call the exact CLI functions in `scripts/` and display summary tables and rendered figures inline.

## Methodological safeguards

- **Pre-fit held-out calibration:** Platt scaling and isotonic regression are fitted on a stratified 15% holdout separated BEFORE model training (`scripts/audit_utils.py:split_train_cal`), preventing in-sample calibration leakage.
- **Closed-boundary ECE:** `compute_ece` includes `y_prob == 1.0` in the final bin (`[lo, hi]`).
- **Deterministic tie-breaking quartiles:** `assign_care_quartiles` sorts by `(freq_col, id_col)` before rank-based `qcut`, making quartile labels invariant to row order.
- **Phipson-Smyth permutation bounds:** `perm_max_jt` and `directional_jt` report `(ge + 1) / (n_perm + 1)` so permutation P-values are strictly bounded below by `1 / (n_perm + 1)`.
- **Uniform TOST equivalence:** `bootstrap_auroc_diff_and_tost` computes 95% and 90% bootstrap intervals and tests equivalence within `+-0.05` AUROC across both care-quartile and demographic contrasts.

## License

MIT License. See [`LICENSE`](LICENSE).

## Citation

If you use this software or adapt these care-process phenotype audits, please cite the manuscript (see [`CITATION.cff`](CITATION.cff)):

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
