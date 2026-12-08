---
numero: 102
titre: Architecture technique et état de l'art composant
pages_max: 2
date_redaction: 2026-12-08
orientation: portrait
---

## 1. Architecture technique réelle au 2026-12-08

Numéros des composants : ceux du document 208 (1 à 22, 13b) ; les flux portent des lettres. Tout tourne sur un ordinateur : des scripts Python **hors ligne**, puis **un seul processus** Python **en ligne** (<code>streamlit run app/<wbr>tableau_<wbr>de_<wbr>bord.py</code>). Seul le navigateur parle à Streamlit, en local. Ni API ni base. Correspondance entre services et composants, et ce qui a changé depuis la phase 2 : document 208.

<div class="note"><strong>Hors ligne</strong> (`preparer_demo.py` 14 min 2 s, environnement neuf, Mac, copie propre de `a3bb43b` ([STATUS](../STATUS.md)) ; réseaux : 11 h 58 puis 16 h 12 de calcul de nuit, deux machines ([résumé](../resultats/04h/README.md))) :</div>
<div class="flux">
<div class="boite"><strong>1 Fichiers</strong>`data/` C-MAPSS <span class="st-tiers">fourni par un tiers</span></div>
<div class="fleche"></div>
<div class="boite"><strong>2 Préparation</strong>`src/sous_jeux.py`, `preprocessing.py`, `features.py` <span class="st-integre">implémenté et intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>3 Arbres</strong>`scripts/`, `src/evaluation.py` <span class="st-integre">implémenté et intégré</span><strong>4 Réseaux</strong>lancés à la main <span class="st-non-integre">implémenté, non intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>5 Artefacts</strong>`.joblib`, `.pt` <span class="st-integre">implémenté et intégré</span><strong>6 Prédictions de test</strong>`sorties/predictions/` <span class="st-preenregistre">préenregistré</span></div>
</div>
<div class="note"><strong>En ligne</strong> (démonstration, un seul processus ; une prédiction au plus 27,2 ms au 95e centile, [mesures](../resultats/mesures/README.md)) :</div>
<div class="flux">
<div class="boite"><strong>7 Mesures d'un moteur</strong>rejeu ou import <span class="st-simule">simulé</span><strong>8 Garde-fous</strong>`src/inference.py` <span class="st-integre">implémenté et intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>9 Inférence</strong>`predire_au_cycle` <span class="st-integre">implémenté et intégré</span><strong>10 Intervalle, alerte, influence</strong>`intervalle.py`, `alertes.py`, `explicabilite.py` <span class="st-integre">implémenté et intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>11 Application</strong>`app/`, 4 pages, ligne de statut réel sous chaque titre <span class="st-integre">implémenté et intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>12 Navigateur</strong><span class="st-tiers">fourni par un tiers</span></div>
</div>
<div class="flux">
<div class="boite"><strong>13 Journal</strong>`sorties/journal/*.jsonl` <span class="st-integre">implémenté et intégré</span><strong>13b GMAO</strong>`alertes_gmao.jsonl` <span class="st-simule">simulé</span></div>
<div class="boite"><strong>14 Bibliothèques</strong>pandas, scikit-learn, XGBoost, LightGBM, PyTorch, Optuna, Streamlit, Plotly <span class="st-tiers">fourni par un tiers</span></div>
<div class="boite"><strong>15 Outils de preuve</strong>rejeu, mesures, robustesse, incertitude, matrice, **intégration continue Linux** (`.github/workflows/tests.yml`) <span class="st-integre">implémenté et intégré</span> ; machine d'exécution <span class="st-tiers">fournie par un tiers</span> (GitHub)</div>
<div class="boite"><strong>16 à 22</strong>API, base SQL, Docker Compose, simulateur de flotte, MLflow, authentification, Transformer <span class="st-non-fonctionnel">non fonctionnel (non construits)</span></div>
</div>

| Flux | De vers | Ce qui circule (format, protocole) |
|---|---|---|
| a | 1 vers 2 ; 2 vers 3, 4 | Fichiers texte à 26 colonnes (moteur, cycle, 3 réglages, 21 capteurs) lus par pandas ; tableaux en mémoire, fenêtres glissantes pour les réseaux |
| b | 3, 4 vers 5, 6 | Fichiers : `.joblib` (modèle, empreinte de la préparation, colonnes, version de format 1), `.pt` (poids, colonnes, fenêtre, bornes), prédictions CSV gzip et JSON validées (contrat version 1) |
| c | 7 à 11 ; 12 et 11 | Appels Python, même processus, aucun réseau entre 7 et 11 ; HTTP et WebSocket entre 12 et 11, en local |
| d | 5 vers 9 ; 6 vers 11 et 10 | Lecture des modèles, des prédictions précalculées (page « Comparer ») et des JSON d'intervalles, jamais écrits en ligne, sauf `.joblib` (flux f). Un `.pt` illisible rend le réseau indisponible, avec le nom du fichier ; un `.joblib` illisible est réentraîné et réécrit par « Tester un moteur » (avec avertissement), déclaré indisponible par « Expliquer » (`tests/test_pannes.py`) ; une corruption silencieuse au milieu d'un `.pt` n'est pas détectée |
| e | 9, 10, 11 vers 13 ; 10 vers 13b ; 13 vers 11 | Une ligne JSON par événement (`logging`) : chargement (avec les fichiers de modèles lus et leur empreinte), prédiction, entrée refusée ; alertes aussi dans `alertes_gmao.jsonl` ; 15 derniers événements dans l'encadré « Journal en direct » |
| f | 1 vers 7, 9 ; 9 vers 5 | Lecture de `train_`, `test_` et `RUL_FD00X.txt` au chargement d'un sous-jeu ; préparation 2 réapprise sur le train en ligne. Un `.joblib` manquant ou périmé est réentraîné et écrit dans `models/` par « Tester un moteur », avec avertissement |
| g | 8 vers 11 | Import refusé avec message (virgule décimale, en-tête inconnu, valeur hors plage) ; avertissement seul pour une colonne constante aberrante ; fichier à un régime refusé sous un sous-jeu à six, sauf sous 10 cycles (limite testée) |
| h | dépôt vers 15 | À chaque pull request et à chaque push sur `main`, un runner GitHub (Linux x86_64, Python 3.13, requirements-lock.txt) publie les prédictions des 12 réseaux depuis les poids versionnés, lance les tests, régénère les arbres de FD001 et rejoue l'ensemble de 5 LSTM ; il n'écrit rien dans le dépôt |

**Promis à la soutenance 1 et non construit** (composants 16 à 21 ; slide 6 : API FastAPI, base SQLite puis PostgreSQL à 3 tables, Docker Compose, simulateur de flotte ; slide 2 : authentification, SE-01 ; MLflow, optionnel du cahier des charges, absent des supports), par choix proposé dans l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md) (« Proposée », non validée par l'équipe) ; le simulateur de flotte est remplacé par le rejeu d'un moteur (composant 7). SQLite n'est utilisé que par Optuna ; SHAP est remplacé par les valeurs de Shapley natives ; le dépôt n'importe ni `fastapi`, ni `sqlalchemy`, ni `mlflow`, ni `shap`, ni `dash`. Aucun autre client ne peut interroger le modèle. **Reproduction par plateforme** ([ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), « Proposée »), faute de Docker : XGBoost final de FD001 est contrôlé contre la référence de sa plateforme, deux seulement : Mac arm64 12,78 / 232,5 et Linux x86_64 12,44 / 210,1. Ailleurs, aucune régression n'est détectée : le chiffre historique 12,73 (machine de Matisse, plateforme non relevée) n'est plus contrôlé par aucun test. Les 13 096 prédictions de test de XGBoost final diffèrent entre Mac et Linux, jusqu'à 10,6 cycles (LightGBM identique, Random Forest à 4e-14 près) ; cause non établie.

## 2. État de l'art par composant

Les outils absents de « Retenu » ne sont pas utilisés ; les choix « confort » n'ont pas été comparés.

| Composant | Options du marché | Retenu et pourquoi | Preuve du dépôt |
|---|---|---|---|
| Préparation [2] | Standardisation, min-max global, min-max par régime de vol (K-Means), lissage glissant | K-Means, min-max par régime, lissage causal. Le min-max ne suppose aucune loi gaussienne (`sensor_9` est asymétrique, [doc](../01_eda_preparation.md)) ; le lissage causal ne lit pas le futur | Appris sur le train seul : <code>test_<wbr>preparation_<wbr>apprise_<wbr>sur_<wbr>le_<wbr>train</code> |
| Modèles classiques [3] | Régression linéaire, Random Forest, XGBoost, LightGBM | Trois arbres comparés, XGBoost en référence | RMSE de test FD001 : XGBoost 12,78 [10,61 ; 14,97] sur le Mac (12,44 sous Linux, 12,73 sur la machine de Matisse), LightGBM 12,76, Random Forest 13,14, moyenne 43,07 ([incertitude](../resultats/incertitude/README.md), [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md)) |
| Réseaux séquentiels [4] | LSTM, CNN 1D, Transformer, réseau de graphes ; PyTorch ou TensorFlow | Ensemble de 5 LSTM et CNN 1D, PyTorch (**confort**, aucun essai TensorFlow). Transformer non construit (CO-19). PyTorch et XGBoost bloquaient ensemble : 1 cœur | FD001, RMSE 11,16 [9,06 ; 13,47] contre 12,78 pour XGBoost : écart apparié par bootstrap −1,62 [−3,47 ; +0,15], non concluant ; Wilcoxon corrigé du notebook, p = 0,061 ([FD001.ipynb](../../notebooks/resultats/FD001.ipynb), §6) ; FD003 : XGBoost 11,78 contre 13,30, non concluant (+1,51 [−0,55 ; +3,77]) |
| Réglage [3, 4] | Grille, recherche aléatoire, TPE (Optuna, Hyperopt) | Optuna (TPE) ; réglage retenu si gain moyen d'au moins 0,3 cycle sur 3 découpages neufs, Wilcoxon p < 0,05, règle écrite avant les essais | <code>test_<wbr>decisions_<wbr>de_<wbr>confirmation_<wbr>optuna_<wbr>suivent_<wbr>la_<wbr>regle</code> ; arbres de FD002 à FD004 non réglés (CO-23 partiel) |
| Évaluation [3, 4] | RMSE, MAE, R², score asymétrique NASA, tests de significativité | RMSE, score NASA, surestimations de plus de 20 cycles, Wilcoxon apparié, bootstrap sur les moteurs, découpe par moteur (5 plis) | Critères de la soutenance 1 tenus : 11,16 < 18,91 et 227,2 < 1 082,6 ; fuite légère de la préparation en validation croisée (EX-03) |
| Explicabilité [10] | Paquet SHAP, LIME, permutation, valeurs de Shapley natives des arbres | Natives (`pred_contribs`), sans dépendance. **Limite : pas d'explication du LSTM retenu** | Écart maximal base + contributions contre prédiction : 1,15e-4 cycle sur 288 décompositions ([STATUS](../STATUS.md)), seuil de test 1e-3 |
| Incertitude [10] | Régression quantile, prédiction conforme, bootstrap, ensemble de réseaux | Arbres : quantile à 90 % des erreurs de validation croisée, par tranche de RUL. LSTM : enveloppe des 5 réseaux, non calibrée | Couverture mesurée sur le test, 90 % visé : arbres 66,5 % à 84 % (86 % à 93 % des moteurs de vraie RUL au plus 125, 12 % à 33 % au-dessus), LSTM 19 % à 48 % ([intervalles](../resultats/intervalles/README.md))  |
| Interface [11] | Streamlit, Dash, Flask ou FastAPI avec un front JavaScript | Streamlit, 4 pages en Python seul. **Confort** : Dash n'a pas été essayé | <code>tests/<wbr>test_<wbr>application.py</code> sans navigateur |
| Stockage et service [5] | `joblib`, ONNX, API FastAPI, PostgreSQL | `joblib` et `.pt` chargés dans le processus : suffisant pour un utilisateur local | Premier chargement 0,88 à 1,52 s, mémoire après chargement 1,06 à 1,93 Go : Mac Apple M5 Pro, 1 cœur, charge 4,96 à 6,20 (1 min), un seul utilisateur, 3 séries ([mesures](../resultats/mesures/README.md)) ; les `.joblib` ne sont pas versionnés (DO-04) |
| Journal [13] | `logging`, base SQL | `logging`, JSON par ligne | `tests/test_journal.py` |
| Intégration continue [15] | GitHub Actions, GitLab CI | GitHub Actions (**confort**) : machine hors équipe | Vertes depuis `2291fa0` (run 48158450930) : 279 réussis, 75 sautés ; arbres de base, ensemble de 5 LSTM et 12 réseaux redonnent les chiffres du Mac ([STATUS](../STATUS.md)) ; tests sautés : ils exigent les arbres, non versionnés (application, pannes, explicabilité), donc l'application n'est pas testée sur le runner ([workflow](../../.github/workflows/tests.yml)) |

<p class="petit">Écrit en grande partie avec Claude Code, dirigé par des membres de l'équipe ; aucune relecture par un membre n'est enregistrée. Tests : 354 réussis avec les modèles (commit 86e2b5c, [matrice](../recette/matrice_conformite.md)) ; 268 réussis et 86 sautés sans artefact ([STATUS](../STATUS.md)).</p>
