# Aero Predict

Predictive maintenance for turbofan engines: estimating the RUL (Remaining Useful Life) of each engine on the NASA C-MAPSS dataset, from data preparation to a live demonstration dashboard and an HTTP API. **The API is ready but not online** (no hosting is decided, see « Using the API » below).

## Context

The NASA **C-MAPSS** dataset simulates the degradation of aircraft turbofan engines under various operating conditions and failure modes, as multivariate time series from 21 sensors. The goal is to estimate each engine's RUL from its sensor readings, so that failures can be anticipated rather than suffered. It is an asymmetric-cost problem: underestimating the RUL costs a premature maintenance, overestimating it risks an in-flight failure. The project therefore reports both the RMSE and the asymmetric NASA score.

The data are simulated, not measured on real engines: every result below is valid for C-MAPSS only.

## What the software does

A Streamlit dashboard (`app/tableau_de_bord.py`) with five pages, and a FastAPI service (`api/principal.py`) that does the same estimation behind web addresses:

| Page | What it shows |
|---|---|
| Tester un moteur | Replays a test engine flight by flight and predicts its RUL at each cycle with up to 7 models, using only the cycles already received. The tree models show an interval calibrated at 90 % and the LSTM ensemble the spread of its 5 networks, each with its coverage measured on the test set; the CNN 1D, the single LSTM and the naive reference have no interval. Alert when the predicted RUL falls below a threshold. Import of a measurement file, refused with an explicit message when a value is missing, non-finite or outside the training range. « Preuve en direct »: sabotaging the future flights does not change the prediction. « Journal en direct »: the events written while the demo runs. |
| Comparer les modèles | Test and cross-validation metrics of the models on the four sub-datasets FD001 to FD004. |
| Explorer les signaux | Raw and prepared signal of any sensor of any training engine, and its capped RUL. Works on a fresh clone (reads `data/` only). |
| Expliquer une prédiction | Which sensors weigh most in the tree models, and the decomposition of one prediction: base value plus the contribution of each sensor equals the model output. |
| Estimer un nouveau moteur | The RUL of **any** engine from a measurement file (C-MAPSS or CSV, one engine, 1,000 cycles at most), without knowing when its first flight was: see « Engines followed from an unknown age ». Same calculation and same refusals as the API. |

## Results on the official test sets

One prediction per test engine, at its last observed cycle. RMSE against the raw RUL; « capped » = against the RUL capped at 125.

| Sub-dataset | Retained model | RMSE | RMSE (capped) | NASA score | Best tree model (RMSE) |
|---|---|---|---|---|---|
| FD001 | Ensemble of 5 LSTM | 11.16 | 10.09 | 227.2 | LightGBM 12.76 (XGBoost 12.78 on the Mac, 12.73 on the original machine, 12.44 on Linux: see below) |
| FD002 | Ensemble of 5 LSTM | 22.38 | 10.62 | 3,432.5 | XGBoost 23.60 |
| FD003 | Ensemble of 5 LSTM | 13.30 | 12.05 | 353.9 | XGBoost 11.78 |
| FD004 | Ensemble of 5 LSTM | 23.75 | 10.63 | 3,529.2 | XGBoost 24.67 |

What these numbers do not say:
- On FD003 the tree model (XGBoost, 11.78) beats the retained ensemble (13.30) on the test set.
- On FD004 a single LSTM (seed 42) reaches 23.03, better than the ensemble of 5 (23.75).
- XGBoost on FD001 gives 12.73 on one machine, 12.78 on a Mac (arm64) and 12.44 on Linux (x86_64), with the same code and one core; the cause is not established. The check compares each platform to its own reference ([ADR-0011](docs/decisions/0011-reference-xgboost-par-plateforme.md), proposed; [ADR-0009](docs/decisions/0009-tolerance-xgboost-et-environnement-fige.md)'s tolerance was refuted by the Linux run).
- The test RMSE of the ensemble and of XGBoost on FD001 differ by -1.62 [-3.47; +0.15] (bootstrap over the engines, 95 %): not conclusive. The ensemble is better on FD002 and FD004, XGBoost on FD003 (not conclusive): [`docs/resultats/incertitude/`](docs/resultats/incertitude/README.md). This is another method than the corrected Wilcoxon tests of the notebooks, which find no significant gap.
- Reference points on FD001: a predictor that always answers the mean gives 43.07; published deep-learning results range from 11.43 to 18.45 (see `notebooks/resultats/_modele.ipynb`, section 4.4), with no guarantee that the protocols are identical.

Sources: `docs/resultats/04h/*_test.json` (versioned) and `sorties/predictions/` (regenerated, see below).

Other measurements, with their raw data in `docs/resultats/`:
- **Demonstration durations** (2026-12-09, no browser, one machine, 1-minute load average 6.5 at the start and 6.3 at the end): full replay of the FD001 test figures with `scripts/rejouer_pour_le_jury.py` 6.49 to 6.83 s (3 runs), FD002 17.75 s, FD004 engine 25 20.68 s; first opening of the page « Tester un moteur » 3.28 s; switching to FD002 in an open page 1.37 s. Raw data: [`docs/resultats/mesures/`](docs/resultats/mesures/README.md), section « Durées de la démonstration ».
- **Latency** of one prediction (preparation + model), 3 series of 240 calls per model: worst 95th percentile 27.2 ms (CNN 1D, FD003), for an objective of 200 ms set on 2026-11-04; spread of the 95th percentile between series 0.06 to 2.44 ms; first model load 0.88 to 1.52 s; memory after loading 1.06 to 1.93 GB. One machine (Apple M5 Pro, 1-minute load average 4.96 to 6.20), no concurrent users: [`docs/resultats/mesures/`](docs/resultats/mesures/README.md).
- **Interval around the RUL**: for the tree models, calibrated at 90 % on cross-validation errors; measured coverage on the test sets 66.5 % to 84 % (86 % to 93 % of the engines whose true RUL is at most 125, 12 % to 33 % above). For the LSTM ensemble, the spread of its 5 networks, not calibrated; measured coverage 19 % to 48 % (22 % to 61 % under the cap). The interval understates the real uncertainty and is displayed with its measured coverage: [`docs/resultats/intervalles/`](docs/resultats/intervalles/README.md).
- **Robustness and validity domain**, measured on the test sets, nothing tuned from it: a follow-up that starts 100 cycles after the beginning of life takes the LSTM ensemble from RMSE 6.09 to 18.04 on the same 56 engines of FD001 (16.88 to 33.02 on FD004); a frozen `sensor_11` over 30 cycles adds 3.1 to the RMSE on FD001; noise of one standard deviation makes the import refuse 120 of the 259 engines of FD002 (the global standard deviation of a six-regime sub-dataset is much larger than the one inside a regime). The evaluation models assume the engine was followed from commissioning (the « sans origine » models do not, see below): [`docs/resultats/robustesse/`](docs/resultats/robustesse/README.md).
- **Sensor influence** (XGBoost, mean absolute contribution on the test engines): `sensor_11` ranks first on the four sub-datasets; the cycle number ranks second to fourth, so the model also uses the age of the engine.

## Engines followed from an unknown age (« sans origine » mode)

The models above read the cycle number and a « gap to the initial state » computed on the first observed cycles: they assume the engine was followed from commissioning. In practice the first flight is often unknown. The « sans origine » models (XGBoost and LightGBM, `src/sans_origine.py`) only read the last smoothed value and the slope of each sensor over the last 30 flights. Their prediction is identical to 1e-9 if the cycles are renumbered or the beginning of the history is removed (`tests/test_sans_origine.py`).

- **When to use it**: the file does not start at cycle 1, or the age of the engine is unknown. It is the default of the page « Estimer un nouveau moteur » and of the API. When the first flight is known and the file starts at cycle 1, tick the box (page) or send `origine_connue=true` (API): the six evaluation models answer instead.
- **Gain**: on the official test sets, when the follow-up starts up to 100 cycles late, the RMSE of these models moves by at most 0.116 cycle on the same engines, against up to 21.63 for the current models.
- **Cost**: when the first flight is known, XGBoost without origin gives RMSE 13.82 instead of 12.78 (FD001), 25.88 instead of 23.60 (FD002), 15.90 instead of 11.78 (FD003), 27.23 instead of 24.67 (FD004).
- **Limits**: tree models only (no network without origin); window of 30 at the edge of the grid tried; no hyperparameter search; under « automatic » sub-dataset detection only FD003 (one flight regime) or FD004 (six) is proposed.
- Protocol, cross-validation, test and checks: [`docs/resultats/sans_origine/`](docs/resultats/sans_origine/README.md); decision: [ADR-0012](docs/decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), proposed, not validated by the team.

## Using the API

```bash
uvicorn api.principal:app --port 8000    # then http://localhost:8000/docs (interactive documentation, with a working example)
python scripts/verifier_api.py           # starts the API, queries it like a client, stops it: exit code 1 on any failure
docker compose up --build                # API on http://localhost:7860, dashboard on http://localhost:8501
```

- Routes: `GET /sante` (state, models actually present), `GET /modeles`, `POST /predire` (alias `POST /predict`; JSON body with `mesures` or `texte`, `sous_jeu` FD001 to FD004 or `auto`, `origine_connue`, `seuil_alerte`), `POST /predire/fichier` (file upload), `GET /moteurs-test/{sous_jeu}/{numero}` (raw measurements of a test engine; `cycle_debut=11` simulates a follow-up that starts late).
- Example on a test engine followed from cycle 11 (`awk '$1==34 && $2>=11' data/test_FD001.txt > engine.txt`): `curl -F fichier=@engine.txt -F sous_jeu=FD001 -F origine_connue=false http://localhost:8000/predire/fichier`. Engine 34 of FD001 from cycle 11 (193 cycles, true RUL 7) gives XGBoost without origin 3.01 and LightGBM without origin 3.85, the same values as the page « Estimer un nouveau moteur » (checked by an AI agent on 2026-12-09, not by a team member; not archived).
- **`docker compose up` has never been run**: the Docker engine was stopped on the team's machine. The image is built under Linux and queried in the three modes by the `image` job of the continuous integration (run 48198673518, green). In the image, only the LSTM ensemble, the CNN 1D and the « sans origine » models answer: the tree models of the evaluation (231 MB) are not versioned.
- No authentication, no rate limit, no CORS: do not open the API to the public as it is.
- **Not online.** The Hugging Face Space planned for the API was refused at creation on 2026-12-09 (Docker Spaces now require a PRO subscription). Hosting is yet to be decided; no public address exists. Steps and choices: [`docs/deploiement.md`](docs/deploiement.md) (written for a Hugging Face Space, refused without PRO; partly outdated).

## Quick start

Python 3.13. Commands from the repository root. **One install command**: the pinned versions (`pre-commit` and `nbstripout` included); `requirements.txt` is only the readable list.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
pre-commit install                   # local hook that cleans notebook outputs before each commit
```

On Linux, use the CPU index of PyTorch, as `.github/workflows/tests.yml` does: `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt`. The environment weighs 1.5 GB on macOS arm64 (measured before FastAPI, uvicorn, httpx and python-multipart were added); the Linux size is not measured.

The trained tree models (`models/*.joblib`) and the prediction files (`sorties/`) are not versioned: they are rebuilt from the code. The network weights (`models/04h/*.pt`) are versioned, nothing is retrained for them.

```bash
python scripts/preparer_demo.py                                        # trees, networks, artefacts: 14 min 2 s
LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py           # cross-validation of the trees: 7 min 0 s
LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py --complements   # train error, fresh splits: 32 min 23 s
streamlit run app/tableau_de_bord.py
python scripts/rejouer_pour_le_jury.py                                 # replays the FD001 test figures and a latency measure: 6.49 to 6.83 s (3 runs, archived)
```

Durations measured on 2026-12-08 by an AI agent, not by a team member, on an Apple M5 Pro in a new environment built from a clean copy of commit `a3bb43b` (53 min 25 s for the three preparation commands; installation 62 s). The full test suite then passed with no skipped test (248 tests at that commit). The current commit has not replayed the three preparation commands: only the tests, `rejouer_pour_le_jury.py` and `verifier_api.py` were rerun. The page « Estimer un nouveau moteur » and the API in « sans origine » mode need none of the three: the 8 « sans origine » models (1.5 MB) and the network weights are versioned (`verifier_api.py` passed on a clean `git archive` of `10ea5fc`, 3.3 s). Nobody else has followed these steps; the take-over guide is [`docs/livrables/313_kit_de_transmission.md`](docs/livrables/313_kit_de_transmission.md). On Windows, set the variable with `set LOKY_MAX_CPU_COUNT=4` before the command.

## Tests

```bash
python -m pytest
```

- After the three preparation commands above: 430 passed, none skipped (220 s, [compliance matrix](docs/recette/matrice_conformite.md), commit `a90d41f`).
- Without any artefact (no tree models, no `sorties/`): 327 passed, 102 skipped (counted at commit `3623b40`, 429 tests, before `a90d41f`; not redone at 430 tests). Skipped tests name the command to run; they never fail for a missing file.
- On Linux x86_64 (GitHub Actions, `.github/workflows/tests.yml`): three jobs, green at the last known run. The first installs the pinned versions, publishes the network predictions from the versioned weights (`scripts/publier_reseaux_04h.py`), then runs pytest; the second rebuilds the FD001 trees and replays the LSTM ensemble; the third (`image`) builds the Docker image and queries the API in three modes. None runs the three preparation commands. At commit `10ea5fc` (run 48201405097): three jobs green, 340 passed and 90 skipped in the tests job (89 need the tree models or `sorties/`, which the job does not build; 1 skips for lack of pandoc and pdfinfo, `tests/test_livrables.py`).
- `python scripts/generer_matrice_conformite.py` reruns the suite and rebuilds the compliance matrix.

## Scope: what is delivered and what is not

Every service promised at the first defence (54 services) and every requirement of the prototyping report (EX-01 to EX-24) is listed in [`docs/exigences/exigences.csv`](docs/exigences/exigences.csv), with its acceptance criterion and its proof. The generated matrix, [`docs/recette/matrice_conformite.md`](docs/recette/matrice_conformite.md), gives the status of each line, the tested commit and the compliance rate.

At commit `a90d41f` (430 tests passed): 57 requirements satisfied, 16 partially, 6 not satisfied, 1 not tested, out of 80. Strict rate 71 % on the initial scope and 75 % without the bonus; indicative rate (partial counts 0.5) 81 % and 85 %. « Without the bonus » is the only other scope computed; it is proposed by ADR-0010, not validated.

Delivered on 2026-12-09 ([ADR-0012](docs/decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), proposed, not validated): the API (EX-20 and CO-31 satisfied), the « sans origine » models, the page « Estimer un nouveau moteur », the Dockerfile and the continuous-integration job `image`. Partial: Docker Compose (EX-24: `docker compose up` never run). **Not delivered**: hosting of the API (nothing is online), authentication and roles, database, MLflow, Transformer (the platform is a bonus of the specification; [ADR-0010](docs/decisions/0010-perimetre-de-la-livraison-finale.md) proposes leaving them out, not validated by the team). Also not delivered, covered by no written decision: kept prepared sequences (DO-03).

Delivered with a declared limit: the interval (coverage below its target), sensor influence (tree models only, computed natively by XGBoost and LightGBM, without the `shap` package), and the rule « the test set never serves to choose » (structural in the code since 2026-12-08; two remaining gaps are written in the matrix).

## Project status

| Phase | Content | Status |
|---|---|---|
| 0 | State of the art | Done: [docs/00_etat_de_l_art.md](docs/00_etat_de_l_art.md) |
| 1 | EDA and data preparation | Done: [docs/01_eda_preparation.md](docs/01_eda_preparation.md) |
| 2 | Target engineering (piecewise RUL) | Done: [docs/02_target_engineering.md](docs/02_target_engineering.md) |
| 3 | Modeling (classical ML + deep learning) | Done: [docs/03_modelisation.md](docs/03_modelisation.md) |
| 4 | Evaluation (metrics, baselines, Optuna, ablation, significance tests) | Done (validated by Matisse, 2026-11-07): [notebooks/02_choix_du_modele.ipynb](notebooks/02_choix_du_modele.ipynb), [docs/protocole_evaluation.md](docs/protocole_evaluation.md) |
| 5 | Explainability + dashboard | Dashboard, sensor influence (tree models) and RUL interval delivered on 2026-12-08, with the limits above; not yet validated by the team |
| 6 | MLOps platform (bonus) | Partly built on 2026-12-09: API, « sans origine » models, Docker image, continuous-integration job. Not built: hosting (not online), authentication, database, MLflow, Transformer |

The dated log of every change, with its reasons and its open points, is [`docs/STATUS.md`](docs/STATUS.md).

## Repository layout

```
app/          Streamlit dashboard (five pages in app/vues/: prediction_en_direct, comparaison, exploration, influence, estimer)
api/          FastAPI service (api/principal.py)
src/          reusable code: preparation, features, models, inference, alerts, evaluation, journal
scripts/      command-line recipes: build the demo artefacts, validate the trees, calibrate the intervals, measure performance, replay for the jury, build the compliance matrix
tests/        unit, integration and application tests
notebooks/    data, model choice, results per sub-dataset, project evolution
docs/         specification, per-phase documentation, decisions (ADR), requirements, compliance matrix, deliverables, measurements
data/         NASA C-MAPSS files
models/04h/   weights of the retained networks
models/sans_origine/   the 8 « sans origine » models (versioned)
Dockerfile, docker-compose.yml, deploiement/   image of the API and Hugging Face Space card (nothing published)
```

## Documentation (in French)

Start here if you take the project over: [`docs/STATUS.md`](docs/STATUS.md) (dated log of every change, read first), then [`docs/livrables/313_kit_de_transmission.md`](docs/livrables/313_kit_de_transmission.md) (take-over kit: install, API, limits, priorities) and [`docs/retour_experience.md`](docs/retour_experience.md) (lessons learned). The 15 documents of the final defence are listed in [`docs/livrables/README.md`](docs/livrables/README.md); [`docs/livrables/314_scenarios_de_demonstration.md`](docs/livrables/314_scenarios_de_demonstration.md) describes the demonstration scenarios with the real status of each element.

- Measurement archives, each with its raw data: [latency and demonstration durations](docs/resultats/mesures/README.md), [interval coverage](docs/resultats/intervalles/README.md), [uncertainty of the test figures](docs/resultats/incertitude/README.md), [robustness](docs/resultats/robustesse/README.md), [models without origin](docs/resultats/sans_origine/README.md), [trial replacement of XGBoost by LightGBM](docs/resultats/remplacement/README.md); [compliance matrix](docs/recette/matrice_conformite.md)
- [`docs/deploiement.md`](docs/deploiement.md): run the API with Docker, and the steps to put it online (not done; written for a Hugging Face Space, refused without PRO; partly outdated)
- [`docs/cahier_des_charges.md`](docs/cahier_des_charges.md): the project's reference specification
- [`docs/00_brief_original.md`](docs/00_brief_original.md): original teaching brief (Digityser / P. Lemaistre)
- [`docs/decisions/`](docs/decisions/): architecture decision records (ADR-0009 to 0012 are still « proposed »: no team member has validated them)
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

Python 3.13 · pandas, NumPy, SciPy · scikit-learn, XGBoost, LightGBM · PyTorch · Optuna · Streamlit, Plotly · FastAPI, uvicorn · Docker · pytest. Exact versions: [`requirements-lock.txt`](requirements-lock.txt) (`pip install -r requirements-lock.txt`).

## How the code was written

Most of the code and documentation was written with AI coding assistants (mainly Claude Code), directed by team members under the rules of [`AGENTS.md`](AGENTS.md). Each entry of [`docs/STATUS.md`](docs/STATUS.md) names who directed the change and says when an assistant was used. Third-party material: the NASA C-MAPSS dataset (`data/`, with the paper of Saxena et al., 2008) and the open-source libraries listed above.

## Organization

- **GitHub** (this repository) = technical source of truth and portfolio: code, `docs/`, README.
- **Notion** = team coordination only (board of the 5 steps per phase, plain-language summaries).
