---
numero: 208
titre: Architecture technique consolidée (version finale)
pages_max: 2
date_redaction: 2026-12-09
orientation: paysage
---

## Schéma : chaque composant apparaît une fois, numéroté, avec son statut réel

Légende de la consigne de la finale pour l'architecture technique : <span class="st-integre">implémenté et intégré</span> <span class="st-non-integre">implémenté, non intégré</span> <span class="st-simule">simulé</span> <span class="st-preenregistre">préenregistré</span> <span class="st-tiers">fourni par un tiers</span> <span class="st-non-fonctionnel">non fonctionnel</span>. Flèches : du producteur au consommateur. L'application affiche cette échelle sous chaque titre de page ([`app/commun.py`](../../app/commun.py)) : réel = calculé en direct (8, 9, 10, 13, 16, 23) ; préenregistré = lu dans un fichier produit avant ; simulé = 7, 13b ; tiers = 1.

<div class="note"><strong>Échelle de maturité de la soutenance 2, appliquée à l'état du 2026-12-09</strong> (16, 18, 23 ajoutés le 2026-12-09) : intégré 2, 3, 5, 8, 9, 10, 11, 13, 15, 16, 18, 23 ; testé 4 ; prototypé 6, 7, 13b ; spécifié 17, 19, 21, 22 ; 24 sans exigence, refusé ; 18b écrit, jamais lancé ; 20 MLflow, optionnel, sans exigence ; tiers 1, 12, 14.</div>

### A. Frontière « hors ligne » : scripts lancés à la main, ou `preparer_demo.py` (14 min 2 s, essai d'un agent, Mac)

<div class="flux"><div class="boite"><strong>1 Données NASA C-MAPSS</strong>data/*.txt, 26 colonnes<br><span class="st-tiers">fourni par un tiers</span></div><div class="fleche"></div><div class="boite"><strong>2 Préparation</strong>régimes, min-max, lissage<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>3 Arbres</strong>entraînement<br><span class="st-integre">implémenté et intégré</span><br><strong>4 Réseaux, arbres sans origine</strong>lancés à la main<br><span class="st-non-integre">implémenté, non intégré</span></div><div class="fleche"></div><div class="boite"><strong>5 Artefacts de modèles</strong>.joblib (arbres), .pt (réseaux)<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>6 Prédictions de test</strong>csv.gz + json, contrat v1<br><span class="st-preenregistre">préenregistré</span></div></div>

### B. Frontière « en direct » : deux points d'entrée, `streamlit run` et `uvicorn api.principal:app` ; appels de fonctions entre composants

<div class="flux"><div class="boite"><strong>7 Mesures d'un moteur</strong>moteur de test rejoué, ou fichier importé<br><span class="st-simule">simulé</span></div><div class="fleche"></div><div class="boite"><strong>8 Garde-fous d'entrée</strong>format, plage, taille<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>9 Inférence en direct</strong>cycles 1 à t, 7 modèles ; <strong>23 Sans origine</strong>`sans_origine.py`, détection du sous-jeu<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>10 Intervalle, alerte, influence</strong>seuil 30<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>11 Application</strong>Streamlit, 5 pages dont « Estimer un nouveau moteur », statut affiché<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>12 Navigateur du jury</strong>HTTP et WebSocket, localhost<br><span class="st-tiers">fourni par un tiers</span></div></div>

<div class="flux"><div class="boite"><strong>12b Client HTTP</strong>`verifier_api.py` (CI) <span class="st-integre">implémenté et intégré</span><br>curl, autre programme <span class="st-tiers">fourni par un tiers</span></div><div class="fleche"></div><div class="boite"><strong>16 API FastAPI</strong>`api/principal.py`, HTTP, JSON ou fichier, port 8000 en local, 7860 dans l'image<br><span class="st-integre">implémenté et intégré</span> ; <strong>pas en ligne</strong></div><div class="fleche"></div><div class="boite"><strong>8, 23, 9, 10, 13</strong>mêmes fonctions que l'application</div></div>

Flux latéraux : 1, 5 vers 9 ; 9 vers 5 (`.joblib` réécrit) ; 13, 6, 1 vers 11 ; 9, 10, 16 vers 13 ; 10 vers 13b ; 11 vers 16 (direct, ou HTTP si `AERO_PREDICT_API_URL`) ; 8 vers 23.

### C. Autour : journal, preuves, tiers, et ce qui n'est pas construit

<div class="flux"><div class="boite"><strong>13 Journal</strong>evenements.jsonl <span class="st-integre">implémenté et intégré</span><br><strong>13b Boîte GMAO</strong>alertes_gmao.jsonl <span class="st-simule">simulé</span></div><div class="boite"><strong>14 Bibliothèques</strong>pandas, scikit-learn, XGBoost, LightGBM, PyTorch, Optuna, Streamlit, FastAPI, httpx<br><span class="st-tiers">fourni par un tiers</span></div><div class="boite"><strong>15 Outils de preuve</strong>rejeu, mesures, matrice, intégration continue (Linux, 3 jobs) <span class="st-integre">implémenté et intégré</span></div><div class="boite"><strong>18 Image Docker</strong>`Dockerfile`, interrogé par le job « image » <span class="st-integre">implémenté et intégré</span><br><strong>18b Compose</strong>`docker-compose.yml` : jamais lancé <span class="st-non-integre">implémenté, non intégré</span></div><div class="boite"><strong>24 Hébergement public</strong>Space refusé le 2026-12-09, rien en ligne, hébergeur à décider<br><strong>17 Base SQL, 19 Simulateur, 20 MLflow, 21 Authentification, 22 Transformer</strong><span class="st-non-fonctionnel">non fonctionnel</span> (non construits)</div></div>

## Composants : interface, preuve, démonstration (numéros repris par le [document 102](102_architecture_technique_etat_de_l_art_composant.md))

| N° | Interface et format | Preuve | Démonstration |
|---|---|---|---|
| 1 à 4 | Fichiers à 26 colonnes ; préparation apprise sur l'entraînement ; Optuna des réseaux (3, 4) non rejoué | [`test_preprocessing.py`](../../tests/test_preprocessing.py), [`04h/README.md`](../resultats/04h/README.md) | « Explorer » |
| 5, 6 | `.joblib` (16 non versionnés ; 8 « sans origine » versionnés) ; `.pt` (40, versionnés) ; 56 prédictions | [`inference.py`](../../src/inference.py), [`contrat_predictions.py`](../../src/contrat_predictions.py) | « Comparer » |
| 7, 8 | Rejeu ou fichier de l'appelant ; 1 Mo, 1 000 cycles ; valeurs non finies ou hors plage refusées | [`test_entrees_invalides.py`](../../tests/test_entrees_invalides.py) | « Tester » |
| 9 | `.pt` illisible : réseau indisponible ; `.joblib` illisible : réentraîné et réécrit ; corruption silencieuse non détectée | [`test_anti_triche.py`](../../tests/test_anti_triche.py), [`test_pannes.py`](../../tests/test_pannes.py) | Cartes par modèle |
| 23 | 30 derniers vols, ni numéro de cycle ni état initial ; sous-jeu choisi par le nombre de régimes. Suivi en retard de 100 cycles au plus : écart de RMSE 0,116 au plus (modèles actuels : 21,63) ; premier vol connu, FD001 : 13,82 contre 12,78 | [`sans_origine.py`](../../src/sans_origine.py), [`test_sans_origine.py`](../../tests/test_sans_origine.py) (invariance à 1e-9), [résultats](../resultats/sans_origine/README.md) | « Estimer » |
| 10 | Intervalle (couverture test : arbres 66,5 à 84 % pour 90 % visés, LSTM 19 à 48 %) ; alerte à RUL ≤ 30 | [`intervalles/README.md`](../resultats/intervalles/README.md), [`alertes.py`](../../src/alertes.py) | Badge ; « Expliquer » |
| 11, 12, 13, 13b | Quatre pages appellent `src/`, « Estimer » l'API (direct ou HTTP) ; chaque page affiche son statut. Journal : une ligne JSON par événement ou alerte ; la « GMAO » est un fichier local | [`test_application.py`](../../tests/test_application.py), [`test_page_estimer.py`](../../tests/test_page_estimer.py), [`journal.py`](../../src/journal.py) | 5 pages ; encadré « Journal » |
| 16 | /sante, /modeles, /predire (alias /predict), /predire/fichier, /moteurs-test, /docs ; 24 tests ; mêmes refus que l'application ; ni authentification ni limite de débit | [`principal.py`](../../api/principal.py), [`test_api.py`](../../tests/test_api.py) | `/docs` en local |
| 18, 18b, 24 | Job « image » : construite sous Linux, interrogée en origine connue (LSTM et CNN 1D seulement), sans origine, en détection automatique. `docker compose up` jamais lancé. Space Hugging Face refusé le 2026-12-09 (abonnement PRO) | [`Dockerfile`](../../Dockerfile), [`verifier_api.py`](../../scripts/verifier_api.py) | Non |
| 14, 15 | [`requirements-lock.txt`](../../requirements-lock.txt) (Python 3.13.9) ; [`rejouer_pour_le_jury.py`](../../scripts/rejouer_pour_le_jury.py) ; [`tests.yml`](../../.github/workflows/tests.yml) : 3 jobs verts, run 48201405097 (10ea5fc), 340 réussis, 90 sautés ; 430 réussis avec les modèles (a90d41f) | [STATUS](../STATUS.md) | Rejeu |

## Services et composants ([matrice](../recette/matrice_conformite.md), `a90d41f` : 57 satisfaites, 16 partielles, 6 non satisfaites, 1 non testée sur 80)

| Services : composants qui les réalisent | Statut dans la matrice |
|---|---|
| IH-01, 03, 04, 05, 07 ; CO-27, 29 : 7, 9, 10, 11 ; IH-02 : 1, 11 ; IH-06, CO-28 : 10 ; IH-08, CO-25, 26 : 10, 11 ; IH-09 : 6, 11 ; PA-01 : 1 ; PA-02 : 14 ; PA-03 : 13b ; SE-03 : 8 ; SE-04 : 13 | Satisfaites, sauf CO-25, CO-28, PA-02 : partielles |
| SE-01, 02, 05, DO-03 : aucun ; DO-01 : 1 ; DO-02 : 2 ; DO-04 : 5 ; DO-05 : 6, 13 ; DO-06 : `docs/resultats/` | SE-01, 02, DO-03 non satisfaites ; SE-05, DO-02, 04, 05, 06 partielles |
| CO-01 à 18, 20 à 22, 24 : 1 à 6 ; CO-19 : 22 ; CO-23 : 3, 4 ; CO-30 : 3 à 6 ; CO-31 : 11, 16 ; EX-01 à 18, 23 ; SC-01, 02 : 2 à 6, 9, 15 | CO-02 non testée ; CO-19 non satisfaite ; CO-23, 30, EX-03, 10, 13, 16 partielles ; CO-31 et le reste satisfaites |
| Services ajoutés : estimation sans premier vol : 8, 23, 11 (« Estimer »), 16 ; image : 18, 18b | Hors matrice ; couverts par CO-31 et EX-20 (satisfaites), EX-24 (partielle) |
| EX-19 : 22 ; EX-20 : 16 ; EX-21 : 17 ; EX-22 : 7, 11 (19 non construit) ; EX-24 : 18, 18b | EX-19, 21 non satisfaites ; EX-20 satisfaite ; EX-22, 24 partielles |

## Ce qui a changé depuis septembre et depuis la phase 2, et pourquoi

**Depuis septembre (slide 6).** L'API (16) et l'image (18) existent depuis le 2026-12-09 ; `docker compose up` (18b) n'a jamais été lancé, l'hébergement (24) a été refusé : rien n'est en ligne. Les composants 17, 19, 20, 21 et 22 n'ont aucun code ([ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), [ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), toutes deux « proposées »).

**Depuis la phase 2.** La démonstration du 2026-11-11 est committée le 2026-12-08 ([ADR-0009](../decisions/0009-tolerance-xgboost-et-environnement-fige.md), proposée), puis l'intégration continue (15) ([STATUS](../STATUS.md)) ; XGBoost final varie de 12,44 (Linux) à 12,78 (Mac) : [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), proposée. Le 2026-12-09, à la demande de Benjamin (une API en ligne, un produit fini, une estimation sans connaître le premier vol) : composants 16 et 18 ; composant 23 et page « Estimer », car un suivi en retard de 100 cycles faisait passer l'ensemble de 5 LSTM de 6,09 à 18,04 de RMSE sur les mêmes 56 moteurs de FD001 ([robustesse](../resultats/robustesse/README.md)). Écrit avec Claude Code, non relu.
