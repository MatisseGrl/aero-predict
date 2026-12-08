---
numero: 208
titre: Architecture technique consolidée (version finale)
pages_max: 2
date_redaction: 2026-12-08
orientation: paysage
---

## Schéma : chaque composant apparaît une fois, numéroté, avec son statut réel

Légende unique : <span class="st-integre">implémenté et intégré</span> <span class="st-non-integre">implémenté, non intégré</span> <span class="st-simule">simulé</span> <span class="st-preenregistre">préenregistré</span> <span class="st-tiers">fourni par un tiers</span> <span class="st-non-fonctionnel">non fonctionnel</span>. Les flèches vont du producteur au consommateur. Maturité de la soutenance 2 : implémenté et intégré = intégré ; implémenté, non intégré = testé (4) ; simulé, préenregistré = prototypé (6, 7, 13b) ; non fonctionnel = spécifié (16 à 21, matrice) ou ni spécifié ni commencé (22).

### A. Frontière « hors ligne » : scripts lancés à la main, ou `scripts/preparer_demo.py` (21 min 39 s sur une copie propre de l'état `c77bf83`)

<div class="flux"><div class="boite"><strong>1 Données NASA C-MAPSS</strong>data/*.txt, 26 colonnes<br><span class="st-tiers">fourni par un tiers</span></div><div class="fleche"></div><div class="boite"><strong>2 Préparation</strong>régimes, min-max, lissage, variables<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>3 Arbres</strong>entraînement, évaluation<br><span class="st-integre">implémenté et intégré</span><br><strong>4 Réseaux</strong>lancés à la main ; poids servis par 5<br><span class="st-non-integre">implémenté, non intégré</span></div><div class="fleche"></div><div class="boite"><strong>5 Artefacts de modèles</strong>.joblib (arbres), .pt (réseaux)<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>6 Prédictions de test</strong>csv.gz + json, contrat v1<br><span class="st-preenregistre">préenregistré</span></div></div>

### B. Frontière « en direct » : un seul processus Python (`streamlit run`), appels de fonctions, aucun réseau entre composants

<div class="flux"><div class="boite"><strong>7 Mesures d'un moteur</strong>moteur de test rejoué, ou fichier importé<br><span class="st-simule">simulé</span></div><div class="fleche"></div><div class="boite"><strong>8 Garde-fous d'entrée</strong>format, plage, taille<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>9 Inférence en direct</strong>cycles 1 à t, 7 modèles<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>10 Intervalle, alerte, influence</strong>seuil 30, contributions des arbres<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>11 Application</strong>Streamlit, 4 pages<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>12 Navigateur du jury</strong>HTTP et WebSocket, localhost<br><span class="st-tiers">fourni par un tiers</span></div></div>

Flux latéraux : 5 vers 9 ; 6 vers 11 (« Comparer ») ; 1 vers 11 (« Explorer ») ; 9 et 10 vers 13 (une ligne JSON par événement) ; alertes de 10 vers 13b.

### C. Autour : journal, tiers, preuves, et ce qui n'est pas construit

<div class="flux"><div class="boite"><strong>13 Journal</strong>evenements.jsonl <span class="st-integre">implémenté et intégré</span><br><strong>13b Boîte GMAO</strong>alertes_gmao.jsonl <span class="st-simule">simulé</span></div><div class="boite"><strong>14 Bibliothèques</strong>pandas, scikit-learn, XGBoost, LightGBM, PyTorch, Optuna, Streamlit, Plotly<br><span class="st-tiers">fourni par un tiers</span></div><div class="boite"><strong>15 Outils de preuve</strong>rejeu, mesures, matrice<br><span class="st-integre">implémenté et intégré</span></div><div class="boite"><strong>16 API, 17 Base SQL, 18 Docker Compose, 19 Simulateur de flotte, 20 MLflow, 21 Authentification, 22 Transformer</strong><span class="st-non-fonctionnel">non fonctionnel</span> (non construits)</div></div>

## Composants : interface, preuve, présence dans la démonstration

| N° | Interface et format | Preuve | Dans la démonstration |
|---|---|---|---|
| 1, 2 | Fichiers à 26 colonnes ; préparation apprise sur l'entraînement. Capteurs gardés : 15, 17, 16, 17 de FD001 à FD004 ; variables : 31, 35, 33, 35 | [`src/sous_jeux.py`](../../src/sous_jeux.py), [`tests/test_preprocessing.py`](../../tests/test_preprocessing.py) | Page « Explorer les signaux » |
| 3, 4 | Scripts ; Optuna des réseaux : 11 h (FD001, FD002), 16 h (FD003, FD004), non rejoué | [`04h/README.md`](../resultats/04h/README.md), [`preparer_demo.py`](../../scripts/preparer_demo.py) | Non : hors ligne |
| 5, 6 | `.joblib` (16, non versionnés, régénérés par `preparer_demo.py`) ; `.pt` (40, versionnés) ; prédictions : 56 fichiers du contrat v1, validés à l'écriture et à la lecture | [`src/inference.py`](../../src/inference.py), [`src/contrat_predictions.py`](../../src/contrat_predictions.py) | Chargement des modèles (0,84 à 1,49 s) ; page « Comparer » (valeurs préenregistrées) |
| 7, 8 | Rejeu d'un moteur, une image toutes les 0,5 s au mieux ; import au plus 1 Mo, 1 000 cycles ; refus des valeurs non finies ou hors plage élargie de 50 % | [`tests/test_entrees_invalides.py`](../../tests/test_entrees_invalides.py) | Page « Tester un moteur » ; import d'un fichier modifié |
| 9 | `charger_modeles`, `predire_au_cycle` : appel de fonction, RUL et ms par modèle. Latence p95 : 6,2 à 27,7 ms | [`mesures/README.md`](../resultats/mesures/README.md), [`tests/test_anti_triche.py`](../../tests/test_anti_triche.py) | Cartes par modèle, ms, « Preuve en direct » |
| 10 | Intervalle (couverture test : arbres 67 à 84 % pour 90 % visés, enveloppe LSTM 19 à 48 %) ; alerte si RUL prédite ≤ 30 (hypothèse) ; contributions de XGBoost et LightGBM seulement | [`intervalles/README.md`](../resultats/intervalles/README.md), [`src/alertes.py`](../../src/alertes.py) | Intervalle et badge sur chaque carte ; page « Expliquer » |
| 11, 12 | Appels directs aux modules `src/`, sans API ; navigateur sur le serveur Streamlit local | [`tests/test_application.py`](../../tests/test_application.py) | Les 4 pages |
| 13, 13b | JSON Lines, une ligne par événement et par alerte. La « GMAO » est un fichier local : aucun système externe appelé | [`src/journal.py`](../../src/journal.py) | Encadré « Journal en direct » |
| 14, 15 | [`requirements-lock.txt`](../../requirements-lock.txt) (Python 3.13.9, macOS arm64) ; rejeu pour le jury : moins de 10 s (FD001, [STATUS](../STATUS.md)), moins de 2 min avec la latence ([mesures](../resultats/mesures/README.md)) | [`rejouer_pour_le_jury.py`](../../scripts/rejouer_pour_le_jury.py) | Possible en direct |
| 16 à 22 | Aucun code ; annoncés en soutenance 1 (slides 2 et 6), non livrés ([ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), proposée) | [matrice](../recette/matrice_conformite.md) | Aucune |

## Services fonctionnels et composants qui les réalisent ([matrice](../recette/matrice_conformite.md), commit `121f712` : 51 satisfaites, 19 partielles, 8 non satisfaites, 2 non testées)

| Services | Composants | Statut dans la matrice |
|---|---|---|
| IH-01, 03, 04, 05, 07 ; CO-27, 29 | 7, 9, 10, 11 | IH-01, CO-27, 29 satisfaites ; IH-03, 05, 07 partielles ; IH-04 non testée |
| IH-02, 06, 08, 09 ; CO-25, 26, 28 | 1, 11 ; 10 ; 10, 11 ; 6, 11 | Satisfaites, sauf CO-25 (arbres seulement) et CO-28 (couverture) : partielles |
| PA-01 à 03 ; SE-03, 04 | 1 ; 14 ; 13 ; 8 ; 13 | Satisfaites, sauf PA-02 (SHAP non utilisé) : partielle |
| SE-01, 02, 05 ; DO-02 à 06 | aucun (SE-01, 02, 05, DO-03) ; DO-02 : 2 ; DO-04 : 5 ; DO-05 : 6, 13 ; DO-06 : `docs/resultats/` | SE-01, 02, DO-03 non satisfaites ; SE-05, DO-02, 04, 05, 06 partielles |
| CO-01 à 18, 20 à 22, 24 ; DO-01 | 1 à 6 | Satisfaites ; CO-02 non testée (notebook) |
| CO-19, 23, 30, 31 | 22 ; 3, 4 ; 3 à 6 ; 6, 11 | CO-19 non satisfaite ; CO-23, 30, 31 partielles (arbres réglés sur FD001 ; orchestrateur incomplet ; ni API ni base) |

## Ce qui a changé depuis la phase 2, et pourquoi

**Depuis septembre (slide 6).** La plateforme en ligne (Docker Compose, API FastAPI, base SQL, simulateur de flotte, MLflow) n'est pas construite : Phase 6, bonus du cahier des charges, environ 28 heures de travail à 9 jours de la soutenance ([ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md)). Elle est remplacée par un processus unique ; SHAP par les contributions natives de XGBoost et LightGBM (arbres seulement).

**Depuis la phase 2 (rapport du 2026-11-08).** La démonstration du 2026-11-11 est committée le 2026-12-08, avec garde-fous d'entrée, journal, page « Explorer », intervalle, influence, séparation entraînement et test, mesures, versions figées ([ADR-0009](../decisions/0009-tolerance-xgboost-et-environnement-fige.md), proposée). Raison : l'audit du jour ([`STATUS.md`](../STATUS.md)). Recette rejouée sur une copie propre de l'état `c77bf83` (21 min 39 s, puis 174 tests réussis). Au commit `121f712`, 248 tests réussis avec les artefacts existants ; recette non rejouée depuis la séparation entraînement / test.

**Erreurs des anciens supports.** « 21 vers 15 capteurs » n'est vrai que pour FD001 : 15, 17, 16 et 17 capteurs gardés de FD001 à FD004 (vérifié dans le code). La latence « 1 à 15 ms » devient 6,2 à 27,7 ms au 95e centile (mesures versionnées, une seule machine). La démonstration affiche 7 modèles, non 6. Rédigé avec un assistant IA (Claude Code), non relu par un membre de l'équipe.
