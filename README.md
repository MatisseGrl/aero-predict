# Aero Predict

**Predicting how many flights a jet engine has left before failure, from its sensor readings.**

[**Live application**](https://aero-predict-blush.vercel.app/) (in French) · [Run the platform](plateforme/README.md) · [API and deployment](plateforme/deploiement/README.md)

[![Aero Predict home page](docs/figures/web_app_home.jpg)](https://aero-predict-blush.vercel.app/)

## At a glance

- **Problem:** estimate the Remaining Useful Life (RUL) of turbofan engines, on NASA's simulated C-MAPSS dataset
- **Models:** XGBoost, LightGBM, Random Forest, LSTM and 1D CNN, compared on the official test sets
- **Result:** test RMSE of **11.16 cycles** on FD001 with an ensemble of 5 LSTMs
- **Product:** a web app with a 3D engine and a FastAPI service, deployed on Vercel and Azure
- **Rigour:** cross-validation grouped by engine to avoid leakage, with limits and negative results written down

A team project by ECE Paris students. The deployed application lives in [`plateforme/`](plateforme/); the research workflow is at the root of the repository. The sections below go into detail.

## Context

The NASA **C-MAPSS** dataset simulates the degradation of aircraft turbofan engines under various operating conditions and failure modes, as multivariate time series from 21 sensors. The goal is to estimate each engine's RUL from its sensor readings, so that failures can be anticipated rather than suffered. It is an asymmetric-cost problem: underestimating the RUL costs a premature maintenance, overestimating it risks an in-flight failure. The project therefore reports both the RMSE and the asymmetric NASA score.

The data are simulated, not measured on real engines: every result below is valid for C-MAPSS only.

## What the software does

A Streamlit dashboard (`app/tableau_de_bord.py`) with five pages, and a FastAPI service (`api/principal.py`) that does the same estimation behind web addresses:

| Page | What it shows |
|---|---|
| Tester un moteur | Replays a test engine flight by flight and predicts its RUL at each cycle with up to 7 models, using only the cycles already received. The tree models show an interval calibrated at 90 % and the LSTM ensemble the spread of its 5 networks, each with its coverage measured on the test set; the CNN 1D, the single LSTM and the naive reference have no interval. Alert when the predicted RUL falls below a threshold. Import of a measurement file, refused with an explicit message when a value is missing, non-finite or outside the training range. « Preuve en direct »: sabotaging the future flights does not change the prediction. « Journal en direct »: the events written while the demo runs. |
| Comparer les modèles | Results of each model on the test engines of the four sub-datasets FD001 to FD004 (RMSE, NASA score, missed alerts), plus a box on one LSTM against the ensemble of five. No cross-validation metric is shown. |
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
- On FD001, the rule that chose between 5 LSTM and 5 LSTM + 5 CNN 1D was written after the overnight computation; it discards the ensemble that scores better on the test set (10.97 against 11.16). Random Forest and LightGBM were tuned with Optuna (40 trials) by code that is not versioned, without a written rule or a confirmation ([`docs/04_evaluation.md`](docs/04_evaluation.md)).
- Reference points on FD001: a predictor that always answers the mean gives 43.07; published deep-learning results range from 11.43 to 18.45 (see `notebooks/resultats/_modele.ipynb`, section 4.4), with no guarantee that the protocols are identical.

Sources: `docs/resultats/04h/*_test.json` (versioned) and `sorties/predictions/` (regenerated, see below).

Other measurements, with their raw data in `docs/resultats/`:
- **Demonstration durations** (2026-12-09, no browser, one machine, 1-minute load average 7.6 at the start and 6.1 at the end): full replay of the FD001 test figures with `scripts/rejouer_pour_le_jury.py` 8.22 to 8.38 s (3 runs), FD002 19.39 s, FD004 engine 25 22.98 s; first opening of the page « Tester un moteur » 3.19 s; switching to FD002 in an open page 1.24 s. Raw data: [`docs/resultats/mesures/`](docs/resultats/mesures/README.md), section « Durées de la démonstration ».
- **Latency** of one prediction (preparation + model), 3 series of 240 calls per model: worst 95th percentile 27.2 ms (CNN 1D, FD003), for an objective of 200 ms set on 2026-11-04; spread of the 95th percentile between series 0.06 to 2.44 ms; first model load 0.88 to 1.52 s; memory after loading 1.06 to 1.93 GB. One machine (Apple M5 Pro, 1-minute load average 4.96 to 6.20), no concurrent users (EX-23 covers the 7 « origine connue » models); the same measurement (preparation + model) for the « sans origine » models is not done: [`docs/resultats/mesures/`](docs/resultats/mesures/README.md).
- **Latency of the API (HTTP)**, measured on 2026-12-09 with `python scripts/mesurer_performances.py --api` (code at commit `2457ce4`): one uvicorn process, one client on 127.0.0.1, 240 calls per case after 10 warm-up calls. 95th percentile: 68.4 ms for `/predire` with the origin known (engine of 31 cycles; 48.5 ms for an engine of 303 cycles), 11.3 and 18.8 ms in « sans origine » mode (same two engines; the models of FD003, chosen by the automatic detection), 59.4 ms for `/predire/fichier`, 35.5 ms for `/sante`; machine load 5.6 to 6.5. Given for information only against EX-23 (200 ms): EX-23 measures one prediction per model, not a whole HTTP call. Not measured: concurrent clients, a real network, Docker, engines of FD002 to FD004, the « origine connue » models of FD002 to FD004 and the « sans origine » models of FD001, FD002 and FD004. Raw data: [`docs/resultats/mesures/`](docs/resultats/mesures/README.md), section « Latence HTTP de l'API ».
- **Learning curve and alert threshold of the retained LSTM** (2026-12-09, commit `b48af1d`, clean tree, `python scripts/completer_protocole_reseaux.py --sous-jeu FD001 --graine-plis 2000 --processus 10`, one sub-dataset per run): out-of-fold RMSE of the ensemble of 5 LSTM on a fresh split (fold seed 2000) 7.782 / 9.528 / 7.602 / 10.767 for FD001 to FD004. Learning curve (one network of seed 42, rule written before the measurement: more engines would help if the validation RMSE still drops by 0.3 cycle between 3/4 and all engines): −0.351 on FD001 (no drop, within the standard deviation between folds: 7.808 ± 1.231 then 8.159 ± 0.886; on the folds of seed 42 FD001 gives +2.289, but the 100 % point there is the configuration chosen on those folds, hence optimistic), +0.666, +0.588, +0.183 on FD002 to FD004, so more engines would help on FD002; on FD003 the drop (8.818 ± 0.943 then 8.230 ± 0.741) stays within the standard deviation between folds. Alert « failure within N = 30 cycles », threshold chosen on validation only: 29.8 / 31.0 / 30.3 / 33.5 cycles; test precision / recall at that threshold 0.962 / 1.000, 0.968 / 1.000, 0.950 / 0.950, 0.879 / 0.962 (one point per engine, reported only; the validation figures are in-sample). Selection bias, compatible with the measure on FD001 but not proven by it: on the folds of seed 42 (those of the Optuna choice) the network of seed 42 gives 7.4976 against 8.25 to 8.51 for the four other seeds on the same folds, and 8.16 on the fresh split; the ensemble gives 7.670 on the folds of seed 42 against 7.782 on the fresh split (two different splits, so this gap does not measure the bias alone). The alert threshold of the product stays at 30 cycles. The engines are the same ones Optuna saw. Not done: learning curve and threshold of the CNN 1D, dedicated classifier for the networks, stability of the threshold on other splits. Details: [`docs/resultats/protocole_reseaux/`](docs/resultats/protocole_reseaux/README.md). The networks still do not have the full evaluation protocol.
- **Interval around the RUL**: for the tree models, calibrated at 90 % on cross-validation errors; measured coverage on the test sets 66.5 % to 84 % (86 % to 93 % of the engines whose true RUL is at most 125, 12 % to 33 % above). For the LSTM ensemble, the spread of its 5 networks, not calibrated; measured coverage 19 % to 48 % (22 % to 61 % under the cap). The interval understates the real uncertainty and is displayed with its measured coverage: [`docs/resultats/intervalles/`](docs/resultats/intervalles/README.md).
- **Robustness and validity domain**, measured on the test sets, nothing tuned from it: a follow-up that starts 100 cycles after the beginning of life takes the LSTM ensemble from RMSE 6.09 to 18.04 on the same 56 engines of FD001 (16.88 to 33.02 on FD004); a frozen `sensor_11` over 30 cycles adds 3.1 to the RMSE on FD001; noise of one standard deviation makes the import refuse 120 of the 259 engines of FD002 (the global standard deviation of a six-regime sub-dataset is much larger than the one inside a regime). The evaluation models assume the engine was followed from commissioning (the « sans origine » models do not, see below): [`docs/resultats/robustesse/`](docs/resultats/robustesse/README.md).
- **Sensor influence** (XGBoost, mean absolute contribution on the test engines): `sensor_11` ranks first on the four sub-datasets; the cycle number ranks second to fourth, so the model also uses the age of the engine (source: `docs/STATUS.md`, batch 3; no versioned file holds the ranking).

## Engines followed from an unknown age (« sans origine » mode)

The models above read the cycle number and a « gap to the initial state » computed on the first observed cycles: they assume the engine was followed from commissioning. In practice the first flight is often unknown. The « sans origine » models (XGBoost and LightGBM, `src/sans_origine.py`) only read the last smoothed value and the slope of each sensor over the last W flights (W = 50, 40 for FD003; Optuna settings adopted). Their prediction is identical to 1e-9 if the cycles are renumbered or the beginning of the history is removed (`tests/test_sans_origine.py`).

- **When to use it**: the file does not start at cycle 1, or the age of the engine is unknown. It is the default of the page « Estimer un nouveau moteur » and of the API. When the first flight is known and the file starts at cycle 1, tick the box (page) or send `origine_connue=true` (API): the six evaluation models answer instead.
- **Gain**: on the official test sets, when the follow-up starts up to 100 cycles late, the RMSE of these models moves by at most 1.884 cycles on the same engines, against up to 21.63 for the current models (0.116 with the window of 30 before batch 10).
- **Cost**: when the first flight is known, XGBoost without origin gives test RMSE 13.73 instead of 12.78 (FD001), 24.34 instead of 23.60 (FD002), 14.82 instead of 11.78 (FD003), 25.99 instead of 24.67 (FD004).
- **Short follow-up**: under 54 observed flights (`NB_VOLS_MIN_FIABLE`: the largest minimal length measured in cross-validation, on FD002 and FD004; it equals W + 4 by construction there, so it is not an independent measure of reliability; 44 for FD001 and FD003) the API (field `fiabilite`) and the page mark the estimate « peu fiable »; with the last 10 flights only, the recall of the alerts falls to 19.8 % against 88.5 % with the whole follow-up (FD001, cross-validation). **Open choice, for the team**: the rule that picked W aimed at the RMSE only, a longer window gains precision and loses robustness to a late or short follow-up (ADR-0012); nothing is decided.
- **Overfitting**: measured fold by fold, the validation error is 2.80 to 3.46 times the training error on FD001 (variance in 17 of the 20 folds for XGBoost, all 5 folds on FD001).
- **Protocol**: partial, step by step in the table « Protocole d'évaluation, étape par étape » of the results README. Done since 2026-12-09: a dedicated classifier compared with the alert on the predicted RUL, validation curves (XGBoost only) and importance per variable (permutation for XGBoost only), seven figures in [`docs/figures/sans_origine/`](docs/figures/sans_origine/). Still partial or not done: training metrics limited to RMSE, MAE and R², no MAPE on the test set, no network without origin, no comparison with a random or grid search, no nested cross-validation, no validation curve for LightGBM, no significance test between the two classification methods. Under rule 11 of `AGENTS.md` and ADR-0007 the model is measured but not « evaluated ». The test RMSEs do not change (13.73, 24.34, 14.82, 25.99).
- **Limits**: tree models only (no network without origin); W = 50 is at the edge of the grid tried (60 and 70 not tried); Optuna search without nested cross-validation; under « automatic » sub-dataset detection only FD003 (one flight regime) or FD004 (six) is proposed.
- Protocol, cross-validation, test and checks: [`docs/resultats/sans_origine/`](docs/resultats/sans_origine/README.md); decision: [ADR-0012](docs/decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), proposed, not validated by the team.

## Using the API

```bash
uvicorn api.principal:app --port 8000    # then http://localhost:8000/docs (interactive documentation, with a working example)
python scripts/verifier_api.py           # starts the API, queries it like a client, stops it: exit code 1 on any failure
python scripts/mesurer_performances.py --api   # latency of the API over HTTP: 240 calls per case; writes api_*.json, the raw file and a section of docs/resultats/mesures/README.md (versioned files)
docker compose up --build                # API on http://localhost:7860, dashboard on http://localhost:8501
```

- Routes: `GET /sante` (state, models actually present), `GET /modeles`, `POST /predire` (alias `POST /predict`; JSON body with `mesures` or `texte`, `sous_jeu` FD001 to FD004 or `auto`, `origine_connue`, `seuil_alerte`), `POST /predire/fichier` (file upload), `GET /moteurs-test/{sous_jeu}/{numero}` (raw measurements of a test engine; `cycle_debut=11` simulates a follow-up that starts late). `GET /sante` answers « degrade » if a model file is present but unreadable; a prediction then answers 200 with a warning naming the missing model (no file path).
- Example on a test engine followed from cycle 11 (`awk '$1==34 && $2>=11' data/test_FD001.txt > engine.txt`): `curl -F fichier=@engine.txt -F sous_jeu=FD001 -F origine_connue=false http://localhost:8000/predire/fichier`. Engine 34 of FD001 from cycle 11 (193 cycles, true RUL 7) gives XGBoost without origin 2.92 and LightGBM without origin 2.74 (from the batch-10 models; the 8 `.joblib` files were rewritten at batch 12, so these two values were not measured again on the new files), the same values as the page « Estimer un nouveau moteur » (checked by an AI agent on 2026-12-09, not by a team member; not archived).
- **`docker compose up` had never been run on 2026-12-09**: the Docker engine was stopped on the team's machine. Documents 310 and 312 report a launch from a clean copy on 2026-12-11; no log of it is archived in the repository. The image is built under Linux and queried in the three modes by the `image` job of the continuous integration (run 48198673518, green). In the image, only the LSTM ensemble, the CNN 1D and the « sans origine » models answer: the tree models of the evaluation (231 MB) are not versioned.
- The research API (`api/`) has no user accounts. In local use, CORS, rate limit and keys are off by default; environment variables turn them on, as on the Azure deployment: CORS limited to the Vercel interface, 600 calls per minute per address, a key for supervision; reading stays open (`api/securite.py`, `docs/deploiement.md`). The platform API (`plateforme/server/`) has user accounts, an origin check on write requests and, online, a rate limit on sign-in and demo routes.
- **Online since 2026-12-10** (commit `206e2c8`). Interface: <https://aero-predict-blush.vercel.app> (Vercel); since the redesign of 2026-12-13 this address serves the platform, whose API is described in [`plateforme/deploiement/README.md`](plateforme/deploiement/README.md). Research API: <https://aero-predict-api.wonderfulrock-8c7e92c5.spaincentral.azurecontainerapps.io> (Azure Container Apps, Azure for Students, one always-on replica; `/sante`, `/docs`). The SQLite database lives in the container and is emptied at every restart (demonstration database, [ADR-0014](docs/decisions/0014-base-sqlite-modele-entite-relation.md)). The Random Forest « origine connue » (241 MB, not versioned) is the only model absent online. The Hugging Face Space first planned was refused on 2026-12-09 (Docker Spaces now require a PRO subscription). How it was deployed, checks made and limits: [`docs/deploiement.md`](docs/deploiement.md).

## Quick start

**Step 0, get the code.** `git clone https://github.com/MatisseGrl/aero-predict.git`, then `cd aero-predict` and stay on `main` ([PR 15](https://github.com/MatisseGrl/aero-predict/pull/15) was merged on 2026-12-13). The version presented on 2026-12-17 is on branch `phase-06/retour-jury-14-12` until [PR 37](https://github.com/MatisseGrl/aero-predict/pull/37) is merged. Clone outside an iCloud-synchronised folder: iCloud creates « … 2 » copies of files that break the tests. To run the deployed platform instead of the research workflow, follow [`plateforme/README.md`](plateforme/README.md).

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
python scripts/rejouer_pour_le_jury.py                                 # replays the FD001 test figures and a latency measure: 8.22 to 8.38 s (3 runs, archived)
```

Durations measured on 2026-12-08 by an AI agent, not by a team member, on an Apple M5 Pro in a new environment built from a clean copy of commit `a3bb43b` (53 min 25 s for the three preparation commands; installation 62 s). The full test suite then passed with no skipped test (248 tests at that commit). The current commit has not replayed the three preparation commands: only the tests, `rejouer_pour_le_jury.py` and `verifier_api.py` were rerun. The page « Estimer un nouveau moteur » and the API in « sans origine » mode need none of the three: the 8 « sans origine » models (12.8 MB) and the network weights are versioned (`verifier_api.py` passed on a clean `git archive` of `10ea5fc`; its duration is not archived). Nobody else has followed these steps; the take-over guide is [`docs/livrables/313_kit_de_transmission.md`](docs/livrables/313_kit_de_transmission.md). On Windows, set the variable with `set LOKY_MAX_CPU_COUNT=4` before the command.

## Tests

```bash
python -m pytest tests            # research workflow: 866 tests
python -m pytest plateforme/tests # deployed platform: 86 tests
```

`python -m pytest` alone collects both suites (952 tests).

- **Last full run, on the presented version** (`b8426e5`, macOS arm64, Python 3.13, clean clone outside iCloud with the tree models and `sorties/` copied, 2026-12-16): 864 passed, 2 expected failures, 0 failed, 0 skipped, in 7 min 14 s. Raw log: [`docs/recette/suite_complete_2026-12-16.log`](docs/recette/suite_complete_2026-12-16.log). The platform (`plateforme/`) has its own suite: 86 passed the same day.
- After the three preparation commands above: 536 passed, none skipped (285 s, [compliance matrix](docs/recette/matrice_conformite.md), tested commit `22ee9cd`, generated 2026-12-09 14:16).
- Without any artefact (no tree models, no `sorties/`): 410 passed, 105 skipped, no expected failure, out of 515 tests (commit `2457ce4`, from the commit message; a skipped test proves nothing; the message of `15c7df1` gives 426 passed, 104 skipped out of 530; no count without artefact exists at 536 tests). Skipped tests name the command to run; they never fail for a missing file.
- On Linux x86_64 (GitHub Actions, `.github/workflows/tests.yml`): three jobs, green at run 48310617517 (head `cdc2b7f`, which contains `22ee9cd`; last finished run, read with `gh run view` on 2026-12-09): 443 passed and 93 skipped in the tests job (536 tests), no expected failure. The first installs the pinned versions, publishes the network predictions from the versioned weights (`scripts/publier_reseaux_04h.py`), then runs pytest; the second rebuilds the FD001 trees and replays the LSTM ensemble; the third (`image`) builds the Docker image and queries the API in three modes. None runs the three preparation commands. The 93 skipped tests need the tree models or `sorties/`, which the job does not build, or pandoc and pdfinfo (`tests/test_livrables.py`). Earlier runs are dated steps: 48255399564 (`ee91f5e`, 422 passed, 93 skipped), 48247747051 (`2457ce4`, 421 passed, 94 skipped), 48201405097 (`10ea5fc`, 340 passed, 90 skipped), 48224302337 (`c20998b`, 402 passed, 92 skipped, 1 expected failure) and 48231082961 (`72c0f27`, 403 passed, 92 skipped).
- `python scripts/generer_matrice_conformite.py` reruns the suite and rebuilds the compliance matrix.

## Scope: what is delivered and what is not

Every service promised at the first defence (54 services) and every requirement of the prototyping report (EX-01 to EX-24) is listed in [`docs/exigences/exigences.csv`](docs/exigences/exigences.csv), with its acceptance criterion and its proof. The generated matrix, [`docs/recette/matrice_conformite.md`](docs/recette/matrice_conformite.md), gives the status of each line, the tested commit and the compliance rate.

**Superseded by the deposited compliance matrix (document 310, 2026-12-11): 62 requirements satisfied out of 80, and 50 of the 58 essential ones (7 partial, 1 not tested, none unsatisfied).** Earlier state, tested on commit `22ee9cd` (536 tests passed): 57 requirements satisfied, 16 partially, 6 not satisfied, 1 not tested, out of 80. Strict rate 71 % on the initial scope and 75 % without the bonus; indicative rate (partial counts 0.5) 81 % and 85 %. EX-13 (a learning curve for each family of models) became satisfied on 2026-12-09 (revised down to partial in document 310), with the learning curve of one LSTM (seed 42): the CNN 1D has none. « Without the bonus » is the only other scope computed; it is proposed by ADR-0010, not validated. SE-03 (refusing a file from another sub-dataset) is partially satisfied: two single-regime sub-datasets cannot be told apart, and under 10 cycles the number of flight regimes is not reliable.

Delivered on 2026-12-09 ([ADR-0012](docs/decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), proposed, not validated): the API (EX-20 and CO-31 satisfied), the « sans origine » models, the page « Estimer un nouveau moteur », the Dockerfile and the continuous-integration job `image`. Partial at that date: Docker Compose (EX-24: `docker compose up` not yet run; satisfied in document 310 after a launch on 2026-12-11, no log archived in the repository). Delivered since: hosting (online since 2026-12-10, Vercel and Azure), the SQLite database ([ADR-0014](docs/decisions/0014-base-sqlite-modele-entite-relation.md)) and user accounts in the platform ([`plateforme/`](plateforme/README.md)). **Not delivered**: roles in the platform (the research API separates consultation and supervision by keys: SE-02 satisfied in document 310), MLflow, Transformer (withdrawn on 2026-12-09; the platform is a bonus of the specification, [ADR-0010](docs/decisions/0010-perimetre-de-la-livraison-finale.md)). Also not delivered, covered by no written decision: kept prepared sequences (DO-03).

Delivered with a declared limit: the interval (coverage below its target), sensor influence (tree models only, computed natively by XGBoost and LightGBM, without the `shap` package), and the rule « the test set never serves to choose » (structural in the code since 2026-12-08; two remaining gaps are written in the matrix).

## Project status

| Phase | Content | Status |
|---|---|---|
| 0 | State of the art | Done: [docs/00_etat_de_l_art.md](docs/00_etat_de_l_art.md) |
| 1 | EDA and data preparation | Done: [docs/01_eda_preparation.md](docs/01_eda_preparation.md) |
| 2 | Target engineering (piecewise RUL) | Done: [docs/02_target_engineering.md](docs/02_target_engineering.md) |
| 3 | Modeling (classical ML + deep learning) | Done: [docs/03_modelisation.md](docs/03_modelisation.md) |
| 4 | Evaluation (metrics, baselines, Optuna, ablation, significance tests) | Done (validated by Matisse, 2026-11-07): [docs/04_evaluation.md](docs/04_evaluation.md) (written on 2026-12-09, not reviewed by the team; says per model family what is done, partial or not done), [notebooks/02_choix_du_modele.ipynb](notebooks/02_choix_du_modele.ipynb), [docs/protocole_evaluation.md](docs/protocole_evaluation.md); learning curve and alert threshold of the retained LSTM, added on 2026-12-09: [docs/resultats/protocole_reseaux/](docs/resultats/protocole_reseaux/README.md) |
| 5 | Explainability + dashboard | Streamlit dashboard since 2026-11-05; sensor influence (tree models) and RUL interval delivered on 2026-12-08; five pages since 2026-12-09; with the limits above; not yet validated by the team. [docs/05_explicabilite_dashboard.md](docs/05_explicabilite_dashboard.md): first version written by Claude Code with Matisse and at his request, 2026-12-09 (commit `93dccd6`), phase in progress, not validated (written before the end of the phase by an exception to rule 4 of `AGENTS.md`); section 4 lists what is missing, first of all explainability for the retained 5-LSTM ensemble |
| 6 | MLOps platform (bonus) | Partly built on 2026-12-09: API, « sans origine » models, Docker image, continuous-integration job. Added since: SQLite database ([ADR-0014](docs/decisions/0014-base-sqlite-modele-entite-relation.md)), web interface served by the API, hosting (online since 2026-12-10, Azure and Vercel); V4 platform sources gathered in [`plateforme/`](plateforme/README.md) on 2026-12-13. Not built: user authentication, MLflow, Transformer |

The dated log of every change, with its reasons and its open points, is [`docs/STATUS.md`](docs/STATUS.md).

## Repository layout

```
plateforme/   deployed web platform: editable interface, 3D engine, FastAPI service, models, tests (see plateforme/README.md)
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

Start here if you take the project over: [`docs/STATUS.md`](docs/STATUS.md) (dated log of every change, read first), then [`docs/04_evaluation.md`](docs/04_evaluation.md) (Phase 4: what the evaluation protocol covers and what it does not, per family of models; completed for the retained LSTM by [`docs/resultats/protocole_reseaux/`](docs/resultats/protocole_reseaux/README.md)), [`docs/05_explicabilite_dashboard.md`](docs/05_explicabilite_dashboard.md) (Phase 5, first version, in progress: explainability, dashboard, interval, alerts, and what is missing), [`docs/livrables/313_kit_de_transmission.md`](docs/livrables/313_kit_de_transmission.md) (take-over kit: install, API, limits, priorities) and [`docs/retour_experience.md`](docs/retour_experience.md) (lessons learned). The 15 documents of the final defence are listed in [`docs/livrables/README.md`](docs/livrables/README.md); [`docs/livrables/314_scenarios_de_demonstration.md`](docs/livrables/314_scenarios_de_demonstration.md) describes the demonstration scenarios with the real status of each element.

- Measurement archives, each with its raw data: [latency of the models, of the API over HTTP, and demonstration durations](docs/resultats/mesures/README.md), [interval coverage](docs/resultats/intervalles/README.md), [uncertainty of the test figures](docs/resultats/incertitude/README.md), [robustness](docs/resultats/robustesse/README.md), [models without origin](docs/resultats/sans_origine/README.md), [learning curve and validation-chosen threshold of the retained LSTM](docs/resultats/protocole_reseaux/README.md) (`scripts/completer_protocole_reseaux.py`), [trial replacement of XGBoost by LightGBM](docs/resultats/remplacement/README.md); [compliance matrix](docs/recette/matrice_conformite.md)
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
