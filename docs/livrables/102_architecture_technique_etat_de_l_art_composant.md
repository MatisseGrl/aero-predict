---
numero: 102
titre: Architecture technique et état de l'art composant
pages_max: 2
date_redaction: 2026-12-09
orientation: portrait
---

<style>table{font-size:7.8pt} p{font-size:8.6pt} table:nth-of-type(1) th:nth-child(1){width:3%} table:nth-of-type(1) th:nth-child(2){width:15%}</style>

## 1. Architecture technique réelle au 2026-12-09

Numéros des composants : ceux du document 208 (1 à 24, 12b, 13b, 18b) ; les flux portent des lettres. Tout tourne sur un ordinateur : des scripts Python **hors ligne**, puis **en direct** deux points d'entrée qui appellent les mêmes fonctions : l'application (<code>streamlit run app/<wbr>tableau_<wbr>de_<wbr>bord.py</code>, 5 pages) et l'API (`uvicorn api.principal:app --port 8000` en local ; port 7860 dans l'image Docker). **Rien n'est en ligne sur Internet** : API prête, non mise en ligne, hébergement à décider. Pas de base de données.

<div class="note"><strong>Hors ligne</strong> (`preparer_demo.py` 14 min 2 s, Mac ; réseaux : 11 h 58 puis 16 h 12, deux machines ([résumé](../resultats/04h/README.md))) :</div>
<div class="flux">
<div class="boite"><strong>1 Fichiers</strong>`data/` <span class="st-tiers">fourni par un tiers</span></div>
<div class="fleche"></div>
<div class="boite"><strong>2 Préparation</strong>`src/` <span class="st-integre">implémenté et intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>3 Arbres</strong>`preparer_demo.py` <span class="st-integre">implémenté et intégré</span><strong>4 Réseaux, arbres sans origine</strong>à la main (`entrainer_sans_origine.py`) <span class="st-non-integre">implémenté, non intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>5 Artefacts</strong>`.joblib` (8 sans origine versionnés), `.pt` <span class="st-integre">implémenté et intégré</span><strong>6 Prédictions</strong>`sorties/` <span class="st-preenregistre">préenregistré</span></div>
</div>
<div class="note"><strong>En direct</strong> (en local ; application : 95e centile 27,2 ms au plus, chargement 0,88 à 1,52 s, mémoire 1,06 à 1,93 Go, Mac M5 Pro, un utilisateur, 3 séries, [mesures](../resultats/mesures/README.md) ; API, en HTTP local : p95 de 11,3 à 68,4 ms, même fichier) :</div>
<div class="flux">
<div class="boite"><strong>7 Mesures</strong>rejeu ou import <span class="st-simule">simulé</span><strong>8 Garde-fous</strong><span class="st-integre">implémenté et intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>9 Inférence, 23 Sans origine</strong>`sans_origine.py`, détection du sous-jeu ; <strong>10 Intervalle, alerte, influence</strong><span class="st-integre">implémenté et intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>11 Application</strong>5 pages, statut réel <span class="st-integre">implémenté et intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>12 Navigateur</strong><span class="st-tiers">fourni par un tiers</span></div>
</div>
<div class="flux">
<div class="boite"><strong>12b Client HTTP</strong>`verifier_api.py` <span class="st-integre">implémenté et intégré</span> ; curl <span class="st-tiers">fourni par un tiers</span></div>
<div class="fleche"></div>
<div class="boite"><strong>16 API FastAPI</strong>`api/principal.py`, HTTP, JSON <span class="st-integre">implémenté et intégré</span> ; <strong>pas en ligne</strong></div>
<div class="fleche"></div>
<div class="boite"><strong>8, 23, 9, 10, 13</strong>mêmes fonctions que l'application</div>
</div>
<div class="flux">
<div class="boite"><strong>13 Journal</strong><span class="st-integre">implémenté et intégré</span><strong>13b GMAO</strong><span class="st-simule">simulé</span></div>
<div class="boite"><strong>14 Bibliothèques</strong>dont FastAPI, httpx <span class="st-tiers">fourni par un tiers</span></div>
<div class="boite"><strong>15 Outils de preuve</strong>rejeu, mesures, **intégration continue Linux**, 3 jobs <span class="st-integre">implémenté et intégré</span> ; runner GitHub <span class="st-tiers">fourni par un tiers</span></div>
<div class="boite"><strong>18 Image Docker</strong><span class="st-integre">implémenté et intégré</span><strong>18b Compose</strong>jamais lancé <span class="st-non-integre">implémenté, non intégré</span></div>
<div class="boite"><strong>24 Hébergement</strong>refusé <span class="st-non-fonctionnel">non fonctionnel</span><strong>17, 19 à 22</strong>non construits <span class="st-non-fonctionnel">non fonctionnel</span></div>
</div>

| Flux | De vers | Ce qui circule (format, protocole) |
|--|-----------|---------------------------------------------------|
| a | 1 vers 2, 7, 9 ; 2 vers 3, 4 | Fichiers à 26 colonnes (moteur, cycle, 3 réglages, 21 capteurs) lus par pandas à chaque chargement d'un sous-jeu (préparation réapprise sur le train) ; tableaux en mémoire, fenêtres pour les réseaux |
| b | 3, 4 vers 5, 6 | `.joblib` (modèle, empreinte de la préparation, colonnes), `.pt` (poids, colonnes, fenêtre, bornes), prédictions CSV gzip et JSON (contrat 1) |
| c | 7 à 11 ; 12 et 11 | Appels Python, même processus ; HTTP et WebSocket entre 12 et 11, en local |
| d | 5 vers 9, 23 ; 9 vers 5 ; 6 vers 11, 10 | Lecture des modèles, prédictions précalculées, JSON d'intervalles. `.pt` illisible : réseau indisponible, fichier nommé. `.joblib` illisible, manquant ou périmé : page « Tester un moteur », arbre réentraîné et réécrit (avertissement) ; API et page « Estimer » (chargement sans réentraînement) : modèle retiré de la réponse, avec un avertissement depuis c20998b ; `/sante` répond `degrade` si un fichier présent est illisible ou périmé, et `ok` avec une remarque si un arbre « origine connue » manque (cas de l'image) (`test_pannes.py`, `test_api.py`, `test_page_estimer.py`, `test_application.py`) |
| e | 9, 10, 11, 16 vers 13 ; 10 vers 13b ; 13 vers 11 | Une ligne JSON par événement (chargement avec fichiers lus et empreinte, prédiction, entrée refusée) ; alertes aussi dans `alertes_gmao.jsonl` ; 15 derniers événements dans « Journal en direct » |
| f | 8 vers 11 | Import refusé avec message ; fichier à un régime refusé sous un sous-jeu à six, sauf sous 10 cycles |
| g | dépôt vers 15 | À chaque pull request et push sur `main`, un runner GitHub (Linux x86_64, Python 3.13, `requirements-lock.txt`) publie les prédictions des 12 réseaux depuis les poids versionnés, lance les tests, régénère les arbres de FD001, rejoue l'ensemble de 5 LSTM  |
| h | 12b, 11 vers 16 ; 16 vers 8, 23, 9, 10, 13 | HTTP, JSON ou fichier : `/sante`, `/modeles`, `POST /predire` (alias `/predict`), `/predire/fichier`, `/moteurs-test`, `/docs`. La page « Estimer » appelle `predire_contenu` en direct, ou par HTTP si `AERO_PREDICT_API_URL` est définie. Mêmes refus que l'application ; ni authentification ni limite de débit |
| i | dépôt vers 18 | Le job « image » construit le `Dockerfile`, lance le conteneur et l'interroge par `verifier_api.py` : origine connue (LSTM et CNN 1D), sans origine, détection automatique (run 48198673518) |

**Promis à la soutenance 1.** L'API (16) et l'image (18) existent depuis le 2026-12-09 ([ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), « Proposée ») ; `docker compose up` (18b) jamais lancé ; Space Hugging Face refusé le 2026-12-09 ; aucune adresse publique. **Non construits**, par choix proposé dans l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md) (« Proposée », non validée) : base SQL (17), simulateur de flotte (19, remplacé par le rejeu d'un moteur), MLflow (20), authentification (21), Transformer (22). **Reproduction** ([ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), « Proposée ») : XGBoost final de FD001 contrôlé contre la référence de sa plateforme, pas contre une image. Non relu ; 536 tests réussis avec les modèles (commit testé 22ee9cd, [matrice](../recette/matrice_conformite.md)).

## 2. État de l'art par composant

« Confort » : non comparé.

| Composant | Options du marché | Retenu et pourquoi | Preuve du dépôt |
|-------|----------|------------------------------------------|---------------------------------------|
| Préparation [2] | Standardisation, min-max (global ou par régime), lissage | K-Means, min-max par régime, lissage causal : pas de loi gaussienne supposée (`sensor_9` asymétrique, [doc](../01_eda_preparation.md)), pas de lecture du futur | Appris sur le train seul : <code>test_<wbr>preparation_<wbr>apprise_<wbr>sur_<wbr>le_<wbr>train</code> |
| Modèles classiques [3] | Régression linéaire, Random Forest, XGBoost, LightGBM | Trois arbres comparés, XGBoost en référence | RMSE de test FD001 : XGBoost 12,78 [10,61 ; 14,97] (Mac ; 12,44 Linux), LightGBM 12,76, Random Forest 13,14, moyenne 43,07 ([incertitude](../resultats/incertitude/README.md)) |
| Réseaux séquentiels [4] | LSTM, CNN 1D, Transformer ; PyTorch, TensorFlow | Ensemble de 5 LSTM et CNN 1D, PyTorch (**confort**, TensorFlow non essayé). Transformer non construit (CO-19) | FD001 : 11,16 [9,06 ; 13,47] contre 12,78, écart non concluant (Wilcoxon p = 0,061 [FD001.ipynb](../../notebooks/resultats/FD001.ipynb), §6) ; FD003 : XGBoost meilleur (11,78 contre 13,30) |
| Réglage, évaluation [3, 4] | Grille, Optuna ; RMSE, MAE, score NASA | Optuna (TPE). Réseaux [4] : gain d'au moins 0,3 cycle sur 3 découpages neufs, Wilcoxon p < 0,05, règle écrite avant. Arbres de FD001 [3] : XGBoost final adopté à +0,229 < 0,3 (exception après coup, sans ADR), Random Forest et LightGBM sans règle ([04_evaluation](../04_evaluation.md)). Bootstrap sur les moteurs. Réseaux (2026-12-09, plis de graine 2000) : courbe d'apprentissage, alerte N = 30 au seuil choisi en validation ; CNN 1D, classifieur dédié, stabilité du seuil non faits | <code>test_<wbr>decisions_<wbr>de_<wbr>confirmation_<wbr>optuna_<wbr>suivent_<wbr>la_<wbr>regle</code> ; arbres de FD002 à FD004 non réglés (CO-23) ; fuite légère de la préparation en validation croisée (EX-03). Biais de sélection (FD001) : sur les plis 42, la graine 42 fait 7,50 contre 8,25 à 8,51 pour les quatre autres graines ; 8,16 sur les plis 2000, qui reprennent les moteurs vus par Optuna ([protocole](../resultats/protocole_reseaux/README.md)) |
| Explicabilité, incertitude [10] | SHAP, LIME ; quantile, conforme, bootstrap | Phase 5 : [05](../05_explicabilite_dashboard.md), en cours, non validée. Shapley natifs (`pred_contribs`), **pas d'explication du LSTM retenu** ; arbres : quantile à 90 % des erreurs de validation croisée ; LSTM : enveloppe des 5 réseaux, non calibrée | Écart max contributions contre prédiction : 1,15e-4 cycle (STATUS, lot 3, non relisible). Couverture au test (90 % visés) : arbres 66,5 % à 84 % (86 à 93 % si vraie RUL ≤ 125), LSTM 19 % à 48 % ([intervalles](../resultats/intervalles/README.md)) |
| Interface [11] | Streamlit, Dash, Flask | Streamlit, 5 pages en Python seul. **Confort** : Dash non essayé | <code>test_<wbr>application.py</code>, <code>test_<wbr>page_<wbr>estimer.py</code>, sans navigateur |
| Artefacts, journal [5, 13] | `joblib`, ONNX ; `logging`, base SQL | `joblib`, `.pt`, une ligne JSON par événement ; ONNX et base non essayés | <code>test_<wbr>journal.py</code> ; 16 `.joblib` non versionnés (DO-04) |
| Service HTTP [16] | Flask, gRPC, FastAPI | FastAPI (annoncé dès la soutenance 1) : types validés, `/docs` généré. **Confort** : Flask non essayé | 29 tests (`test_api.py`) : mêmes prédictions et refus que l'application ; HTTP 200 dans les trois modes sur l'image ; latence HTTP : p95 de 11,3 à 68,4 ms selon le cas, 240 appels par cas, Mac, un client ([mesures](../resultats/mesures/README.md)) |
| Modèle sans premier vol [23] | Garder les modèles actuels ; historiques tronqués ; réseau sans origine | XGBoost et LightGBM sur les 50 derniers vols, 40 pour FD003 (dernière valeur lissée et pente par capteur), Optuna (30 essais), sans numéro de cycle ni état initial. Sous-jeu : FD003 ou FD004 selon le nombre de régimes ([ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md)). Limites : sur-apprentissage pli par pli (rapport 2,8 à 3,5, FD001) ; protocole partiel ([résultats](../resultats/sans_origine/README.md)) : réseau sans origine, validation croisée imbriquée, Optuna contre recherche aléatoire ou grille non faits ; pas de MAPE au test ; aucun contrôle de plausibilité ; FD001 et FD003 indiscernables. **Arbitrage précision contre suivi court : à l'équipe, non tranché.** | Invariance à 1e-9 par test ; suivi en retard de 100 cycles au plus : écart de RMSE 1,884 au plus (modèles actuels : 21,63). Coût, premier vol connu : +0,75 à +3,04 cycles contre XGBoost (FD001 : 13,73 contre 12,78). Suivi court, FD001, validation croisée : 10 vols, rappel des alertes 19,8 % (88,5 % avec tout le suivi) ; « peu fiable » sous 54 vols. |
| Conteneur, hébergement [18, 24] | Docker ; Hugging Face, Render, Vercel, Streamlit Cloud | Image Docker ; Space refusé ; hébergeur à décider (ADR-0012) ; rien en ligne | Job « image » vert ; Compose jamais lancé |
| Intégration continue [15] | GitHub Actions, GitLab CI | GitHub Actions (**confort**) | Dernier run terminé, vert : [48310617517](https://github.com/MatisseGrl/aero-predict/actions/runs/48310617517) (tête cdc2b7f), 3 jobs, 443 réussis, 93 sautés ([workflow](../../.github/workflows/tests.yml)) |
