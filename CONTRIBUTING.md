# Contributing to phenotypes_of_care

Thanks for contributing to the reproducibility, statistical audit utilities, and figure pipelines for `phenotypes_of_care`. This guide covers local setup, offline verification, credentialed data safeguards, and PR workflow.

## 1. Run offline checks without patient data

No patient-level data or PhysioNet credentials are needed to verify the shared utilities, plotting builders, and notebook syntax.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

The smoke suite in `tests/test_pipeline_smoke.py` validates every code cell in `main/care_phenotypes_mimic.ipynb` and `main/eicu_validation.ipynb` with `ast.parse`, exercises all statistical helpers in `scripts/audit_utils.py` on small synthetic arrays, and renders publication figures from `scripts/plot_style.py` to a temporary directory.

## 2. Full modeling setup

To execute the notebooks end to end against local MIMIC-IV or eICU-CRD extracts, install the modeling and notebook extras (or pin exact versions from `requirements.txt`):

```bash
pip install -e ".[modeling,notebooks,dev]"
# or exact legacy pins:
pip install -r requirements.txt
```

Configure input directories through environment variables rather than hardcoding local filesystem paths inside notebooks:

```bash
export MOUTHCARE_DIR="/path/to/mimic_mouthcare_extract"
export TURNING_DIR="/path/to/mimic_turning_extract"
export EICU_DATA_DIR="/path/to/eicu_csv_extracts"
export OUTPUT_FOLDER="figures"
```

## 3. Local quality gate

Run these checks before opening or updating a pull request:

```bash
ruff check scripts/ tests/
pytest -q
```

Verify also that:

- Every notebook code cell parses cleanly (checked automatically by `tests/test_pipeline_smoke.py`).
- No patient-level data files, extracts, or spreadsheet outputs are staged (`git status`).
- Documentation and prose stay plain and clear (no em dashes).

## 4. Shared utilities and design rules

Keep reusable statistical and plotting logic inside `scripts/` instead of duplicating implementations across notebooks:

- `scripts/audit_utils.py`: first-stay deduplication (`deduplicate_first_stay`), deterministic tie-breaking quartiles (`assign_care_quartiles`), pre-fit stratified train/calibration splitting (`split_train_cal`), closed-upper-bin ECE (`compute_ece`), Phipson-Smyth permutation Jonckheere-Terpstra tests (`perm_max_jt`, `directional_jt`), paired bootstrap TOST equivalence (`bootstrap_auroc_diff_and_tost`), and joint subgroup-vs-cohort delta bootstrap (`bootstrap_delta_vs_cohort`).
- `scripts/plot_style.py`: Okabe-Ito / Tol colorblind-safe palettes, unified 300 DPI PNG/TIFF + vector PDF export (`save_pub_figure`), and builders for Figure 1, specification forest plots, and TOST equivalence plots.

If you add a statistical function or figure builder in `scripts/`, add a matching contract test in `tests/test_pipeline_smoke.py`.

## 5. Credentialed data policy (PhysioNet)

MIMIC-IV and eICU-CRD are credentialed datasets governed by PhysioNet Data Use Agreements (DUAs). Never commit:

- Raw or derived patient-level tables (`.csv`, `.pkl`, `.parquet`, `.xlsx`).
- Individual patient identifiers (`subject_id`, `hadm_id`, `stay_id`, `uniquepid`, `patientunitstayid`).
- Executed notebook cell outputs containing patient rows or site-identifying records.

`.gitignore` blocks `data/*` (except `data/README.md`), `*.csv`, `*.pkl`, `figures/`, and `*.xlsx`, but always inspect `git diff --cached` before committing.

## 6. Pull request workflow

```bash
git checkout main && git pull
git checkout -b fix/<short-topic>
# make scoped edits + tests
ruff check scripts/ tests/ && pytest -q
git commit -m "fix: concise summary of change"
git push -u origin fix/<short-topic>
```

Keep PRs focused on one concern, state clearly which checks ran offline vs on credentialed data, and request review from repository maintainers.
