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

Code and publication figures for *Fairness audits of ICU mortality models by care process phenotype are confounded by repeat stays, calendar time and hospital* (MIT Critical Data).

### What we found

- **Structural confounding:** Repeat ICU stays, calendar-era documentation drift in MIMIC-IV v3.1 (2008-2019), and hospital documentation practices across 188 eICU-CRD v2.0 hospitals create large apparent care-specific performance gaps in naive audits.
- **Residual shared gap:** After removing repeat stays and stratifying care quartiles within calendar era or hospital, no meaningful care-specific reference-model excess remains, while a modest gap shared by both models persists for mouthcare (0.076 AUROC, 95% CI 0.019-0.134) and pain reassessment (0.040 AUROC, 95% CI 0.004-0.076).
- **Demographic audits and equivalence:** Race audits rarely established equivalence within +-0.05 AUROC because of subgroup sample sizes, highlighting the need for equivalence testing alongside confounding-controlled non-demographic audits.

### Code that produced the reported results

Every number, table and figure in the manuscript was produced by **`main/revision_analysis.ipynb`**, which uses the functions in `src/` (`carepheno.py`, `stats.py`, `robustness.py`). Its outputs, with the recorded cell outputs, are in:

| Folder | Content |
|---|---|
| `results/revision_2026-12-09/` | Primary results: all MIMIC-IV and eICU-CRD specifications (Tables 2 and S1-S7, Figures 2-3), with `REPORT.md`. |
| `results/revision_2026-12-10/` | Table 1, Figure 1 (study design) and the final Figure 2. |
| `results/revision_2026-12-11/` | Sensitivity analysis counting all oral care entries, including swabs (see its `README.md`). |

Data extraction:
- **MIMIC-IV:** `sql/mimic_extraction.sql`, the queries of the Care Phenotypes study package [dpsdc](https://github.com/jhn-nt/dpsdc) that produced the extracts (mouthcare: Oral Care entries other than swab; turning: Turn entries; first invasive ventilation episode, calendar days, intubation and extubation days excluded).
- **eICU-CRD:** `sql/eicu_extraction.sql` (BigQuery), which produces `data/eicu/eicu_cohort.csv`, `eicu_glucose_daily.csv`, `eicu_pain_daily.csv` and `eicu_insulin.csv`.

The command-line pipeline in `scripts/` re-implements the same analyses. It has not yet been checked against the results above; until it is, `main/revision_analysis.ipynb` is the reference.

### Reproduce

Full installation, offline figure regeneration, CLI pipeline commands, and PhysioNet dataset setup live in [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md). No patient-level data are redistributed here (see [`data/README.md`](data/README.md)).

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
