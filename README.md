# Aero Predict

Predictive maintenance for turbofan engines: estimating the RUL (Remaining Useful Life) of each engine on the NASA C-MAPSS dataset, from data preparation to a live demonstration dashboard.

## Context

The NASA **C-MAPSS** dataset simulates the degradation of aircraft turbofan engines under various operating conditions and failure modes, as multivariate time series from 21 sensors. The goal is to estimate each engine's RUL from its sensor readings, so that failures can be anticipated rather than suffered. It is an asymmetric-cost problem: underestimating the RUL costs a premature maintenance, overestimating it risks an in-flight failure. The project therefore reports both the RMSE and the asymmetric NASA score.

The data are simulated, not measured on real engines: every result below is valid for C-MAPSS only.

## What the software does

A Streamlit dashboard (`app/tableau_de_bord.py`) with three pages:

| Page | What it shows |
|---|---|
| Tester un moteur | Replays a test engine flight by flight and predicts its RUL at each cycle with up to 7 models, using only the cycles already received. Alert when the predicted RUL falls below a threshold. Import of a measurement file, refused with an explicit message when a value is missing, non-finite or outside the training range. « Preuve en direct »: sabotaging the future flights does not change the prediction. « Journal en direct »: the events written while the demo runs. |
| Comparer les modèles | Test and cross-validation metrics of the models on the four sub-datasets FD001 to FD004. |
| Explorer les signaux | Raw and prepared signal of any sensor of any training engine, and its capped RUL. Works on a fresh clone (reads `data/` only). |

## Results on the official test sets

One prediction per test engine, at its last observed cycle. RMSE against the raw RUL; « capped » = against the RUL capped at 125.

| Sub-dataset | Retained model | RMSE | RMSE (capped) | NASA score | Best tree model (RMSE) |
|---|---|---|---|---|---|
| FD001 | Ensemble of 5 LSTM | 11.16 | 10.09 | 227.2 | XGBoost 12.73 |
| FD002 | Ensemble of 5 LSTM | 22.38 | 10.62 | 3,432.5 | XGBoost 23.60 |
| FD003 | Ensemble of 5 LSTM | 13.30 | 12.05 | 353.9 | XGBoost 11.78 |
| FD004 | Ensemble of 5 LSTM | 23.75 | 10.63 | 3,529.2 | XGBoost 24.67 |

What these numbers do not say:
- On FD003 the tree model (XGBoost, 11.78) beats the retained ensemble (13.30) on the test set.
- On FD004 a single LSTM (seed 42) reaches 23.03, better than the ensemble of 5 (23.75).
- XGBoost on FD001 gives 12.73 on one machine and 12.78 on another, with the same code and one core ([ADR-0009](docs/decisions/0009-tolerance-xgboost-et-environnement-fige.md)).
- Reference points on FD001: a predictor that always answers the mean gives 43.07; published deep-learning results range from 11.43 to 18.45 (see `notebooks/resultats/_modele.ipynb`, section 4.4), with no guarantee that the protocols are identical.

Sources: `docs/resultats/04h/*_test.json` (versioned) and `sorties/predictions/` (regenerated, see below).

## Quick start

Python 3.13. Commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # exact versions of the reference machine: requirements-lock.txt
pre-commit install                   # local hook that cleans notebook outputs before each commit
```

The trained tree models (`models/*.joblib`) and the prediction files (`sorties/`) are not versioned: they are rebuilt from the code. The network weights (`models/04h/*.pt`) are versioned, nothing is retrained for them.

```bash
python scripts/preparer_demo.py                                        # trees, networks, artefacts: about 22 min
LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py           # cross-validation of the trees: about 8 min
LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py --complements   # train error, fresh splits: about 29 min
streamlit run app/tableau_de_bord.py
```

Durations measured on 2026-12-08 on an Apple M5 Pro, from a copy of the committed state without any artefact (about one hour in total; the full test suite then passed with no skipped test). On Windows, set the variable with `set LOKY_MAX_CPU_COUNT=4` before the command.

## Tests

```bash
python -m pytest
```

- After the three preparation commands above: 209 passed, 1 expected failure (`xfail`: the test that documents requirement EX-10, not satisfied yet).
- On a fresh clone, before them: 155 passed, 54 skipped, 1 expected failure, in about 20 s. Skipped tests name the command to run; they never fail for a missing file.
- `python scripts/generer_matrice_conformite.py` reruns the suite and rebuilds the compliance matrix.

## Scope: what is delivered and what is not

Every service promised at the first defence (54 services) and every requirement of the prototyping report (EX-01 to EX-24) is listed in [`docs/exigences/exigences.csv`](docs/exigences/exigences.csv), with its acceptance criterion and its proof. The generated matrix, [`docs/recette/matrice_conformite.md`](docs/recette/matrice_conformite.md), gives the status of each line, the tested commit and the compliance rate.

Not delivered at this date, by decision ([ADR-0010](docs/decisions/0010-perimetre-de-la-livraison-finale.md), proposed):
- sensor influence (SHAP) and the interval around the predicted RUL: planned before the final defence;
- authentication and roles, API, database, Docker Compose, MLflow, Transformer: not built (the platform is a bonus of the specification).

## Project status

| Phase | Content | Status |
|---|---|---|
| 0 | State of the art | Done: [docs/00_etat_de_l_art.md](docs/00_etat_de_l_art.md) |
| 1 | EDA and data preparation | Done: [docs/01_eda_preparation.md](docs/01_eda_preparation.md) |
| 2 | Target engineering (piecewise RUL) | Done: [docs/02_target_engineering.md](docs/02_target_engineering.md) |
| 3 | Modeling (classical ML + deep learning) | Done: [docs/03_modelisation.md](docs/03_modelisation.md) |
| 4 | Evaluation (metrics, baselines, Optuna, ablation, significance tests) | Done (validated by Matisse, 2026-11-07): [notebooks/02_choix_du_modele.ipynb](notebooks/02_choix_du_modele.ipynb), [docs/protocole_evaluation.md](docs/protocole_evaluation.md) |
| 5 | Explainability + dashboard | Dashboard done; explainability and RUL interval not done |
| 6 | MLOps platform (bonus) | Not built |

The dated log of every change, with its reasons and its open points, is [`docs/STATUS.md`](docs/STATUS.md).

## Repository layout

```
app/          Streamlit dashboard (three pages in app/vues/)
src/          reusable code: preparation, features, models, inference, alerts, evaluation, journal
scripts/      command-line recipes: build the demo artefacts, validate the trees, build the compliance matrix
tests/        unit, integration and application tests
notebooks/    data, model choice, results per sub-dataset, project evolution
docs/         specification, per-phase documentation, decisions (ADR), requirements, compliance matrix
data/         NASA C-MAPSS files
models/04h/   weights of the retained networks
```

## Documentation (in French)

- [`docs/cahier_des_charges.md`](docs/cahier_des_charges.md): the project's reference specification
- [`docs/00_brief_original.md`](docs/00_brief_original.md): original teaching brief (Digityser / P. Lemaistre)
- [`docs/decisions/`](docs/decisions/): architecture decision records
- [`AGENTS.md`](AGENTS.md): working process and conventions (`CLAUDE.md` is a pointer to this file, for Claude Code)
- [`CONTRIBUTING.md`](CONTRIBUTING.md): git workflow

## Reference benchmark

Before the process above was put in place, an exploratory notebook established a first reference point on FD001 (Random Forest, per-engine cross-validation, rolling statistical features over 5 cycles):

| Evaluation | RMSE | NASA Score |
|---|---|---|
| Cross-validation: mean | 18.22 | 56,672.12 |
| Official test: raw | 18.97 | 1,053.90 |
| Official test: conservative (bias of -11 cycles) | 20.27 | 721.91 |

This notebook did not follow the normalization, smoothing or per-phase documentation required by the specification: it serves as a **numerical reference to beat**, and the official pipeline restarts from Phase 0. The file itself has since been deleted (see [ADR-0006](docs/decisions/0006-suppression-baseline-exploratoire.md)); only these figures are kept.

**This notebook no longer exists and its code cannot be re-executed.** The 6 figures in the table above are the only ones kept, as they are: **no other statistic may be derived from them** (e.g. a count such as "X engines out of 100 in a given case") without re-coding and re-verifying the calculation from scratch, with a current notebook and a cited source. A figure derived from this benchmark without reproducible code almost got used unverified in a presentation (2026-09-27): this table must never again influence a decision or a claim that is not directly one of these 6 numbers.

## Tech stack

Python 3.13 · pandas, NumPy, SciPy · scikit-learn, XGBoost, LightGBM · PyTorch · Optuna · Streamlit, Plotly · pytest. Exact versions: [`requirements-lock.txt`](requirements-lock.txt).

## How the code was written

Most of the code and documentation was written with AI coding assistants (mainly Claude Code), directed by team members under the rules of [`AGENTS.md`](AGENTS.md). Each entry of [`docs/STATUS.md`](docs/STATUS.md) names who directed the change and says when an assistant was used. Third-party material: the NASA C-MAPSS dataset (`data/`, with the paper of Saxena et al., 2008) and the open-source libraries listed above.

## Organization

- **GitHub** (this repository) = technical source of truth and portfolio: code, `docs/`, README.
- **Notion** = team coordination only (board of the 5 steps per phase, plain-language summaries).
