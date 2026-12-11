# Phenotypes of Care

<p align="center">
  <img src="figures/fig1_study_design.png" alt="Study design schematic across MIMIC-IV v3.1 and eICU-CRD v2.0 cohorts, care-frequency quartiles, models, evaluation, and subgroup audits." width="760">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT License"></a>
  <a href="REPRODUCIBILITY.md"><img src="https://img.shields.io/badge/reproducibility-guide-0f766e.svg" alt="Reproducibility Guide"></a>
  <a href="https://physionet.org/content/mimiciv/3.1/"><img src="https://img.shields.io/badge/data-MIMIC--IV%20v3.1-3b5b78.svg" alt="MIMIC-IV v3.1"></a>
  <a href="https://physionet.org/content/eicu-crd/2.0/"><img src="https://img.shields.io/badge/data-eICU--CRD%20v2.0-3b5b78.svg" alt="eICU-CRD v2.0"></a>
</p>

Code, SQL queries, aggregate result tables, and publication figures for *Fairness audits of ICU mortality models by care process phenotype are confounded by repeat stays, calendar time and hospital* (MIT Critical Data).

### What we found

- **Structural confounding:** Repeat ICU stays, calendar-era documentation drift in MIMIC-IV v3.1 (2008-2019), and hospital documentation practices across 188 eICU-CRD v2.0 hospitals create large apparent care-specific performance gaps in naive audits.
- **Residual shared gap and charting-definition sensitivity:** After removing repeat stays and stratifying care quartiles within calendar era or hospital, no meaningful care-specific reference-model excess remains, while a modest gap shared by both models persists for non-swab mouthcare (0.076 AUROC, 95% CI 0.019-0.134) and pain reassessment (0.040 AUROC, 95% CI 0.004-0.076). When swab entries (52% of oral-care records) are included in MIMIC-IV, calendar-era drift reverses and the mouthcare gap disappears (0.028, 95% CI -0.035 to 0.089; see `results/revision_2026-12-11/`).
- **Demographic audits and equivalence:** Race audits rarely established equivalence within +-0.05 AUROC because of subgroup sample sizes, highlighting the need for equivalence testing alongside confounding-controlled non-demographic audits.

### Reference code and results

Every reported number, table, and figure in the manuscript is backed by **`main/revision_analysis.ipynb`** and the modular functions in **`src/`** (`carepheno.py`, `stats.py`, `robustness.py`, `build_mimic_care.py`), with aggregate CSV outputs committed under:

| Folder | Content |
|---|---|
| `results/revision_2026-12-09/` | Primary results: all MIMIC-IV and eICU-CRD specifications (Tables 2 and S1-S7, Figures 2-3), with `REPORT.md`. |
| `results/revision_2026-12-10/` | Table 1 (`table1_cohorts.csv`), Figure 1, and Figure 2. |
| `results/revision_2026-12-11/` | Swab-inclusive MIMIC-IV sensitivity analysis counting all oral-care entries (`README.md` + aggregate CSVs). |
| `figures/` | Publication-ready 300 DPI PNG/TIFF and vector PDF figures regenerated directly from the committed CSVs via `scripts/generate_figures.py`. |

Extraction SQL:
- **MIMIC-IV v3.1:** [`sql/mimic_extraction.sql`](sql/mimic_extraction.sql) (primary `dpsdc` non-swab definition + v3.1 linkage columns and baseline predictors) and [`sql/mimic_care_extraction.sql`](sql/mimic_care_extraction.sql) + `src/build_mimic_care.py` (swab-inclusive sensitivity).
- **eICU-CRD v2.0:** [`sql/eicu_extraction.sql`](sql/eicu_extraction.sql) (BigQuery queries producing `eicu_cohort.csv`, `eicu_glucose_daily.csv`, `eicu_pain_daily.csv`, and `eicu_insulin.csv`).

Standalone CLI entry points in `scripts/` (`run_mimic_analysis.py`, `run_eicu_validation.py`, `run_robustness_suite.py`, `generate_figures.py`) provide offline-tested command-line workflows aligned with the same SQL schemas and `src/` specifications.

### Reproduce

Full environment setup, offline figure regeneration, CLI commands, and PhysioNet data access live in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). No patient-level data are redistributed here (see [`data/README.md`](data/README.md)).

```bash
git clone https://github.com/jhn-nt/phenotypes_of_care.git
cd phenotypes_of_care
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python scripts/generate_figures.py --out-dir figures
```

### Citation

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
  note    = {MIT Critical Data; code: \url{https://github.com/jhn-nt/phenotypes_of_care}}
}
```
