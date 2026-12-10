# Care phenotypes and ICU mortality prediction

Analysis code for the manuscript on ICU mortality models, care phenotypes and the limits of demographic fairness audits.

The code implements the four-configuration design, the Therapeutic Reference Model (TRM), Clinical-Regime Decomposition, and the calibration analysis, in MIMIC-IV (primary) and eICU-CRD (external validation), together with the robustness, control, audit and replication analyses of the manuscript.

## Contents

| Path | Description |
|---|---|
| `main/care_phenotypes_mimic.ipynb` | MIMIC-IV analysis of the first submission (mouthcare and turning), with the corrections listed in the changelog. |
| `main/eicu_validation.ipynb` | eICU-CRD analysis of the first submission (glycemic monitoring and pain reassessment), with the corrections listed in the changelog. |
| `src/carepheno.py` | Cohort loading, care quartiles, cross-validated model fitting (MIMIC-IV and eICU). |
| `src/stats.py` | AUROC, bootstrap trend and pairwise tests (TOST), calibration metrics, model-based concordance. |
| `src/robustness.py` | Seed averaging and per-specification summaries. |
| `sql/eicu_extraction.sql` | BigQuery queries that produce the eICU input files in `data/eicu/`. |
| `requirements.txt` | Package versions used for the revised analyses. |
| `data/README.md` | Data access, cohort definitions, and expected file layout. |

## System requirements

- Python 3.13
- No non-standard hardware. Approximately 8 GB RAM is sufficient.

## Installation

```bash
git clone https://github.com/jhn-nt/phenotypes_of_care.git
cd phenotypes_of_care
pip install -r requirements.txt
```

## Data

Both analyses use credentialed public databases that cannot be redistributed here. Each requires a PhysioNet account, completion of the required training, and a signed data use agreement.

- MIMIC-IV v3.1 — https://physionet.org/content/mimiciv/3.1/
- eICU Collaborative Research Database v2.0 — https://physionet.org/content/eicu-crd/2.0/

Cohort definitions and the expected file layout are in [`data/README.md`](data/README.md). The eICU inputs for the revised analyses (`data/eicu/eicu_cohort.csv`, `eicu_glucose_daily.csv`, `eicu_pain_daily.csv`, `eicu_insulin.csv`) are produced by running `sql/eicu_extraction.sql` on the PhysioNet BigQuery copy of eICU-CRD.

No patient-level data are stored in this repository.

## Running the analysis

**Revised analyses.** Place the extracts under `data/` as described in `data/README.md`, then run `main/revision_analysis.ipynb` from top to bottom. Its setup cell finds the repository root, reads from `data/`, writes tables and figures to `results/rerun/`, and caches out-of-fold predictions in `.cache/`, so an interrupted run resumes where it stopped. Runtime: about 3-4 hours on a laptop.

**MIMIC-IV** In the configuration cell, set `MOUTHCARE_FOLDER` and `TURNING_FOLDER` to your local extract folders, then run all cells. Options in the constants cell:

- `DEDUPLICATE_PATIENTS` (default `True`): keep the first ICU stay per `subject_id`.
- `QUARTILE_SCHEME`: `'stratum'` (default; quartiles across the whole SOFA stratum, as in the first submission) or `'sofa_point'` (quartiles within each SOFA value).
- `CALIB_FRACTION` (default 0.15): held-out share of each training fold used only to fit Platt/isotonic calibration.

**eICU-CRD (first-submission notebook).** In the setup cell, set `MITFile` to the folder containing `feats_glucose.csv` and `feats_pain.csv` (the original extraction), then run all cells. Options:

- `DEDUPLICATE_PATIENTS` (default `True`): keep the first ICU stay per `uniquepid`.
- `SPLIT_HOSPITALS_FOR_WINDOW` (default `False`): if `True`, hospitals are split at random into a selection half, where Clinical-Regime Decomposition chooses the APACHE IVa window using the rule set by `WINDOW_MIN_GAP`, and a confirmation half, where the four-configuration analysis is run. If `False`, the hard-coded `WINDOWS` are used on all hospitals, as in the first submission.

### Runtime of the notebooks

- `care_phenotypes_mimic.ipynb`: approximately 60 minutes
- `eicu_validation.ipynb`: approximately 40 minutes

## License

MIT — see [`LICENSE`](LICENSE).

## Reproducibility

The revised analyses repeat 5-fold cross-validation with 20 seeds (0-19) and report seed-averaged out-of-fold predictions with 2,000 patient-level bootstrap resamples. Results are reproducible given the same data and the package versions in `requirements.txt`; small numerical differences can arise with other versions of XGBoost or scikit-learn.
