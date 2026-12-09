---
numero: 102
titre: Architecture technique et état de l'art composant
pages_max: 2
date_redaction: 2026-12-09
orientation: portrait
---

<style>table{font-size:8pt} table:nth-of-type(1) th:nth-child(1){width:3%} table:nth-of-type(1) th:nth-child(2){width:15%} table:nth-of-type(2) th:nth-child(1){width:10%} table:nth-of-type(2) th:nth-child(2){width:16%} table:nth-of-type(2) th:nth-child(3){width:37%}</style>

## 1. Architecture technique réelle au 2026-12-09

Numéros des composants : ceux du document 208 (1 à 24, 12b, 13b, 18b) ; les flux portent des lettres. Tout tourne sur un ordinateur : des scripts Python **hors ligne**, puis **en ligne** deux points d'entrée qui appellent les mêmes fonctions : l'application (<code>streamlit run app/<wbr>tableau_<wbr>de_<wbr>bord.py</code>, 5 pages) et l'API (<code>uvicorn api.<wbr>principal:app --port 8000</code> en local ; port 7860 dans l'image Docker). **Rien n'est en ligne sur Internet** : « API prête, non mise en ligne à la date de rédaction (hébergeur à décider) ». Pas de base de données. Services, composants, changements : document 208.

<div class="note"><strong>Hors ligne</strong> (`preparer_demo.py` 14 min 2 s, Mac, copie propre de `a3bb43b` ([STATUS](../STATUS.md)) ; réseaux : 11 h 58 puis 16 h 12 de nuit, deux machines ([résumé](../resultats/04h/README.md))) :</div>
<div class="flux">
<div class="boite"><strong>1 Fichiers</strong>`data/` <span class="st-tiers">fourni par un tiers</span></div>
<div class="fleche"></div>
<div class="boite"><strong>2 Préparation</strong>`src/` <span class="st-integre">implémenté et intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>3 Arbres</strong>`preparer_demo.py` <span class="st-integre">implémenté et intégré</span><strong>4 Réseaux, arbres sans origine</strong>à la main (`entrainer_sans_origine.py`) <span class="st-non-integre">implémenté, non intégré</span></div>
<div class="fleche"></div>
<div class="boite"><strong>5 Artefacts</strong>`.joblib` (8 sans origine versionnés), `.pt` <span class="st-integre">implémenté et intégré</span><strong>6 Prédictions</strong>`sorties/` <span class="st-preenregistre">préenregistré</span></div>
</div>
<div class="note"><strong>En ligne</strong> (en local ; application : 95e centile 27,2 ms au plus, chargement 0,88 à 1,52 s, mémoire 1,06 à 1,93 Go, Mac M5 Pro, un utilisateur, 3 séries, [mesures](../resultats/mesures/README.md) ; latence de l'API non mesurée) :</div>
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
<div class="boite"><strong>15 Outils de preuve</strong>rejeu, mesures, **intégration continue Linux**, 3 jobs <span class="st-integre">implémenté et intégré</span> ; machine <span class="st-tiers">fournie par un tiers</span></div>
<div class="boite"><strong>18 Image Docker</strong><span class="st-integre">implémenté et intégré</span><strong>18b Compose</strong>jamais lancé <span class="st-non-integre">implémenté, non intégré</span></div>
<div class="boite"><strong>24 Hébergement</strong>refusé <span class="st-non-fonctionnel">non fonctionnel</span><strong>17, 19 à 22</strong>non construits <span class="st-non-fonctionnel">non fonctionnel</span></div>
</div>

| Flux | De vers | Ce qui circule (format, protocole) |
|--|-----------|---------------------------------------------------|
| a | 1 vers 2, 7, 9 ; 2 vers 3, 4 | Fichiers à 26 colonnes (moteur, cycle, 3 réglages, 21 capteurs) lus par pandas, relus au chargement d'un sous-jeu (préparation réapprise sur le train) ; tableaux en mémoire, fenêtres pour les réseaux |
| b | 3, 4 vers 5, 6 | `.joblib` (modèle, empreinte de la préparation, colonnes), `.pt` (poids, colonnes, fenêtre, bornes), prédictions CSV gzip et JSON (contrat 1) |
| c | 7 à 11 ; 12 et 11 | Appels Python, même processus ; HTTP et WebSocket entre 12 et 11, en local |
| d | 5 vers 9, 23 ; 9 vers 5 ; 6 vers 11, 10 | Lecture des modèles, des prédictions précalculées, des JSON d'intervalles. `.pt` illisible : réseau indisponible, fichier nommé ; `.joblib` illisible, manquant ou périmé : réentraîné et réécrit (avertissement) ou indisponible (`tests/test_pannes.py`) |
| e | 9, 10, 11, 16 vers 13 ; 10 vers 13b ; 13 vers 11 | Une ligne JSON par événement (chargement avec fichiers lus et empreinte, prédiction, entrée refusée) ; alertes aussi dans `alertes_gmao.jsonl` ; 15 derniers événements dans « Journal en direct » |
| f | 8 vers 11 | Import refusé avec message ; fichier à un régime refusé sous un sous-jeu à six, sauf sous 10 cycles |
| g | dépôt vers 15 | À chaque pull request et push sur `main`, un runner GitHub (Linux x86_64, Python 3.13, `requirements-lock.txt`) publie les prédictions des 12 réseaux depuis les poids versionnés, lance les tests, régénère les arbres de FD001, rejoue l'ensemble de 5 LSTM  |
| h | 12b, 11 vers 16 ; 16 vers 8, 23, 9, 10, 13 | HTTP, JSON ou fichier : `/sante`, `/modeles`, `POST /predire` (alias `/predict`), `/predire/fichier`, `/moteurs-test`, `/docs`. La page « Estimer » appelle `predire_contenu` en direct, ou par HTTP si `AERO_PREDICT_API_URL` est définie. Mêmes refus que l'application ; ni authentification ni limite de débit |
| i | dépôt vers 18 | Le job « image » construit le `Dockerfile`, lance le conteneur et l'interroge par `verifier_api.py` : origine connue (LSTM et CNN 1D seulement), sans origine, détection automatique ; run 48198673518 |

**Promis à la soutenance 1.** L'API (16) et l'image (18) existent depuis le 2026-12-09 ([ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), « Proposée ») ; `docker compose up` (18b) n'a jamais été lancé (moteur Docker arrêté sur la machine de l'équipe) ; le Space Hugging Face prévu a été refusé à la création le 2026-12-09 : les Spaces Docker demandent désormais un abonnement PRO ([STATUS](../STATUS.md)) ; aucune adresse publique. **Non construits**, par choix proposé dans l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md) (« Proposée », non validée) : base SQL (17), simulateur de flotte (19, remplacé par le rejeu d'un moteur), MLflow (20), authentification (21), Transformer (22). SQLite n'est utilisé que par Optuna ; SHAP est remplacé par les valeurs de Shapley natives. **Reproduction** ([ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), « Proposée ») : XGBoost final de FD001 est contrôlé contre la référence de sa plateforme (Mac arm64 12,78 ; Linux x86_64 12,44), pas contre une image, qui ne contient pas ces arbres (non versionnés).

## 2. État de l'art par composant

Outils absents de « Retenu » : non utilisés ; « confort » : non comparé.

| Composant | Options du marché | Retenu et pourquoi | Preuve du dépôt |
|-----------|-----------------|------------------------------------|------------------------------------|
| Préparation [2] | Standardisation, min-max (global ou par régime), lissage | K-Means, min-max par régime, lissage causal : pas de loi gaussienne supposée (`sensor_9` asymétrique, [doc](../01_eda_preparation.md)), pas de lecture du futur | Appris sur le train seul : <code>test_<wbr>preparation_<wbr>apprise_<wbr>sur_<wbr>le_<wbr>train</code> |
| Modèles classiques [3] | Régression linéaire, Random Forest, XGBoost, LightGBM | Trois arbres comparés, XGBoost en référence | RMSE de test FD001 : XGBoost 12,78 [10,61 ; 14,97] (Mac ; 12,44 Linux), LightGBM 12,76, Random Forest 13,14, moyenne 43,07 ([incertitude](../resultats/incertitude/README.md)) |
| Réseaux séquentiels [4] | LSTM, CNN 1D, Transformer ; PyTorch, TensorFlow | Ensemble de 5 LSTM et CNN 1D, PyTorch (**confort**, pas d'essai TensorFlow). Transformer non construit (CO-19) | FD001 : 11,16 [9,06 ; 13,47] contre 12,78, écart apparié −1,62 [−3,47 ; +0,15], non concluant ; Wilcoxon p = 0,061 ([FD001.ipynb](../../notebooks/resultats/FD001.ipynb), §6) ; FD003 : XGBoost meilleur (11,78 contre 13,30) |
| Réglage, évaluation [3, 4] | Grille, Optuna ; RMSE, MAE, score NASA | Optuna (TPE), gain d'au moins 0,3 cycle sur 3 découpages neufs, Wilcoxon p < 0,05, règle écrite avant ; RMSE, score NASA, surestimations de plus de 20 cycles, bootstrap sur les moteurs, 5 plis par moteur | <code>test_<wbr>decisions_<wbr>de_<wbr>confirmation_<wbr>optuna_<wbr>suivent_<wbr>la_<wbr>regle</code> ; arbres de FD002 à FD004 non réglés (CO-23) ; fuite légère de la préparation en validation croisée (EX-03) |
| Explicabilité, incertitude [10] | SHAP, LIME ; quantile, conforme, bootstrap | Shapley natifs (`pred_contribs`), **pas d'explication du LSTM retenu** ; arbres : quantile à 90 % des erreurs de validation croisée ; LSTM : enveloppe des 5 réseaux, non calibrée | Base + contributions contre prédiction : écart max 1,15e-4 cycle (288 décompositions). Couverture au test (90 % visés) : arbres 66,5 % à 84 % (86 % à 93 % si vraie RUL ≤ 125, 12 % à 33 % au-dessus), LSTM 19 % à 48 % ([intervalles](../resultats/intervalles/README.md)) |
| Interface [11] | Streamlit, Dash, Flask | Streamlit, 5 pages en Python seul. **Confort** : Dash non essayé | <code>test_<wbr>application.py</code>, <code>test_<wbr>page_<wbr>estimer.py</code>, sans navigateur |
| Artefacts, journal [5, 13] | `joblib`, ONNX ; `logging`, base SQL | `joblib` et `.pt`, une ligne JSON par événement : suffisant en local ; ONNX et base non essayés | <code>test_<wbr>journal.py</code> ; 16 `.joblib` non versionnés (DO-04) |
| Service HTTP [16] | Flask, gRPC, FastAPI | FastAPI, annoncé dès la soutenance 1 : types validés, documentation `/docs` générée du code. **Confort** : Flask et gRPC non essayés | 24 tests (`test_api.py`) : mêmes prédictions et refus que l'application ; HTTP 200 dans les trois modes sur l'image ; latence non mesurée |
| Modèle sans premier vol [23] | Garder les modèles actuels ; historiques tronqués ; réseau sans origine | XGBoost et LightGBM sur les 30 derniers vols (dernière valeur lissée, pente par capteur), sans numéro de cycle ni état initial. Tronquer : écarté (cycle et état initial resteraient faux). Réseau : non fait (coût). Sous-jeu : FD003 ou FD004 selon le nombre de régimes ([ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md)) | Invariance à 1e-9 par test ; suivi en retard jusqu'à 100 cycles, moteurs constants : écart de RMSE 0,116 au plus (modèles actuels : 21,63). Coût, XGBoost, premier vol connu : 13,82 contre 12,78 (FD001) ; FD002 à FD004 : [résultats](../resultats/sans_origine/README.md). Détection juste dès 10 cycles, FD001 et FD002 jamais proposés ; réglages non recherchés, W = 30 au bord de la grille {10, 20, 30}, pas de courbe d'apprentissage |
| Conteneur, hébergement [18, 24] | Docker ; Hugging Face, Render, Vercel, Streamlit Cloud | Image Docker ; Space Hugging Face prévu, refusé. Les trois autres écartés sur le papier, non essayés | Job « image » vert ; `docker compose up` jamais lancé ; Space refusé ([STATUS](../STATUS.md)) ; rien en ligne |
| Intégration continue [15] | GitHub Actions, GitLab CI | GitHub Actions (**confort**) : machine hors équipe | Run 48201405097 (10ea5fc), 3 jobs verts : 340 réussis, 90 sautés ; XGBoost final : 12,44, référence Linux ([ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md)), pas 12,78 ; autres modèles : chiffres du Mac retrouvés ; pages 1 à 4 non testées (sautées), « Estimer » : 6 tests sur 8 ([workflow](../../.github/workflows/tests.yml)) |

<p class="petit">Écrit avec Claude Code, dirigé par des membres ; aucune relecture par un membre. Tests : 430 réussis avec les modèles (a90d41f, [matrice](../recette/matrice_conformite.md)).</p>
