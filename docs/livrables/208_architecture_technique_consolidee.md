---
numero: 208
titre: Architecture technique consolidée (version finale)
pages_max: 2
date_redaction: 2026-12-08
orientation: paysage
---

## Schéma : chaque composant apparaît une fois, numéroté, avec son statut réel

Légende de la consigne de la finale pour l'architecture technique : <span class="st-integre">implémenté et intégré</span> <span class="st-non-integre">implémenté, non intégré</span> <span class="st-simule">simulé</span> <span class="st-preenregistre">préenregistré</span> <span class="st-tiers">fourni par un tiers</span> <span class="st-non-fonctionnel">non fonctionnel</span>. Flèches : du producteur au consommateur. Sous chaque titre de page, l'application affiche l'échelle de la démonstration ([`app/commun.py`](../../app/commun.py)) : réel = calculé en direct (8, 9, 10, 13) ; préenregistré = lu dans un fichier produit avant (modèles, demi-largeurs, vraie RUL) ; simulé = 7, 13b ; tiers = 1.

<div class="note"><strong>Légende de la finale et maturité de la soutenance 2.</strong> Implémenté et intégré = <strong>intégré</strong> (testé par <code>pytest</code>, appelé par l'application ou la préparation) : 2, 3, 5, 8, 9, 10, 11, 13, 15. Implémenté, non intégré = <strong>testé</strong> (lancé à la main, seuls les poids sont servis) : 4. Simulé ou préenregistré = <strong>prototypé</strong> (imite un système absent, ou affiche un fichier produit avant) : 7 et 13b ; 6. Non fonctionnel = <strong>spécifié</strong> (exigence écrite dans la <a href="../recette/matrice_conformite.md">matrice</a>, aucun code) : 16, 17, 18, 21, 22 ; 19 (EX-22 partielle par le rejeu d'un moteur, 7) ; 20 MLflow : optionnel du cahier des charges, absent de la slide 6, sans ligne d'exigence. Fourni par un tiers = hors échelle (non construit par l'équipe) : 1, 12, 14.</div>

### A. Frontière « hors ligne » : scripts lancés à la main, ou `scripts/preparer_demo.py` (14 min 2 s, essai d'un agent, Mac)

<div class="flux"><div class="boite"><strong>1 Données NASA C-MAPSS</strong>data/*.txt, 26 colonnes<br><span class="st-tiers">fourni par un tiers</span></div><div class="fleche"></div><div class="boite"><strong>2 Préparation</strong>régimes, min-max, lissage<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>3 Arbres</strong>entraînement<br><span class="st-integre">implémenté et intégré</span><br><strong>4 Réseaux</strong>lancés à la main<br><span class="st-non-integre">implémenté, non intégré</span></div><div class="fleche"></div><div class="boite"><strong>5 Artefacts de modèles</strong>.joblib (arbres), .pt (réseaux)<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>6 Prédictions de test</strong>csv.gz + json, contrat v1<br><span class="st-preenregistre">préenregistré</span></div></div>

### B. Frontière « en direct » : un seul processus Python (`streamlit run`), appels de fonctions, aucun réseau entre composants

<div class="flux"><div class="boite"><strong>7 Mesures d'un moteur</strong>moteur de test rejoué, ou fichier importé<br><span class="st-simule">simulé</span></div><div class="fleche"></div><div class="boite"><strong>8 Garde-fous d'entrée</strong>format, plage, taille<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>9 Inférence en direct</strong>cycles 1 à t, 7 modèles<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>10 Intervalle, alerte, influence</strong>seuil 30<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>11 Application</strong>Streamlit, 4 pages, statut affiché<br><span class="st-integre">implémenté et intégré</span></div><div class="fleche"></div><div class="boite"><strong>12 Navigateur du jury</strong>HTTP et WebSocket, localhost<br><span class="st-tiers">fourni par un tiers</span></div></div>

Flux latéraux : 1 vers 9 (train relu au chargement) ; 5 vers 9 ; 9 vers 5 (`.joblib` réentraîné et réécrit) ; 13 vers 11 (encadré « Journal ») ; 6 vers 11 (« Comparer ») ; 1 vers 11 (« Explorer ») ; 9 et 10 vers 13 (une ligne JSON par événement) ; alertes de 10 vers 13b.

### C. Autour : journal, intégration continue, tiers, preuves, et ce qui n'est pas construit

<div class="flux"><div class="boite"><strong>13 Journal</strong>evenements.jsonl, empreintes des artefacts lus <span class="st-integre">implémenté et intégré</span><br><strong>13b Boîte GMAO</strong>alertes_gmao.jsonl <span class="st-simule">simulé</span></div><div class="boite"><strong>14 Bibliothèques</strong>pandas, scikit-learn, XGBoost, LightGBM, PyTorch, Optuna, Streamlit, Plotly<br><span class="st-tiers">fourni par un tiers</span></div><div class="boite"><strong>15 Outils de preuve</strong>rejeu, mesures, robustesse, incertitude, matrice, intégration continue GitHub Actions (Linux x86_64) <span class="st-integre">implémenté et intégré</span></div><div class="boite"><strong>16 API, 17 Base SQL, 18 Docker Compose, 19 Simulateur de flotte, 20 MLflow, 21 Authentification, 22 Transformer</strong><span class="st-non-fonctionnel">non fonctionnel</span> (non construits)</div></div>

## Composants : interface, preuve, démonstration (numéros repris par le [document 102](102_architecture_technique_etat_de_l_art_composant.md))

| N° | Interface et format | Preuve | Démonstration |
|---|---|---|---|
| 1, 2 | Fichiers à 26 colonnes ; préparation apprise sur l'entraînement ; capteurs gardés 15, 17, 16, 17 ; variables 31, 35, 33, 35 (FD001 à FD004) | [`sous_jeux.py`](../../src/sous_jeux.py), [`test_preprocessing.py`](../../tests/test_preprocessing.py) | Page « Explorer » |
| 3, 4 | Scripts ; Optuna des réseaux, 11 h 58 et 16 h 12, non rejoué | [`04h/README.md`](../resultats/04h/README.md), [`preparer_demo.py`](../../scripts/preparer_demo.py) | Non : hors ligne |
| 5, 6 | `.joblib` (16, non versionnés, régénérés) ; `.pt` (40, versionnés) ; 56 fichiers de prédictions (contrat v1) | [`inference.py`](../../src/inference.py), [`contrat_predictions.py`](../../src/contrat_predictions.py) | Page « Comparer » |
| 7, 8 | Rejeu d'un moteur ; import de 1 Mo et 1 000 cycles au plus ; refus des valeurs non finies ou hors plage élargie de 50 % ; alerte si colonne constante aberrante | [`test_entrees_invalides.py`](../../tests/test_entrees_invalides.py) | Page « Tester un moteur » |
| 9 | Appels de fonction (`predire_au_cycle`). Un `.pt` illisible : réseau indisponible, nom du fichier affiché ; un `.joblib` illisible, absent ou périmé : réentraîné et réécrit dans `models/` (avertissement), indisponible sur « Expliquer » ; corruption silencieuse d'un `.pt` non détectée | [`test_anti_triche.py`](../../tests/test_anti_triche.py), [`test_pannes.py`](../../tests/test_pannes.py) | Cartes par modèle |
| 10 | Intervalle (couverture test : arbres 66,5 à 84 % pour 90 % visés, enveloppe LSTM 19 à 48 %) ; alerte si RUL prédite ≤ 30 (hypothèse) ; contributions de XGBoost et LightGBM seulement | [`intervalles/README.md`](../resultats/intervalles/README.md), [`src/alertes.py`](../../src/alertes.py) | Intervalle, badge ; page « Expliquer » |
| 11, 12 | Appels directs aux modules `src/`, sans API. Statut affiché : réel (prédictions, alerte, intervalle, journal, contributions), simulé (flux de vols, GMAO), préenregistré (modèles, demi-largeur et couverture de l'intervalle, vraie RUL, « Comparer »), tiers (données NASA) | [`test_application.py`](../../tests/test_application.py) (IH-01 à 05, 07, 09) | Les 4 pages |
| 13, 13b | JSON Lines : un événement ou une alerte par ligne, plus les fichiers lus avec leur empreinte. La « GMAO » est un fichier local, aucun système externe | [`src/journal.py`](../../src/journal.py) | Encadré « Journal », ouvert |
| 14, 15 | [`requirements-lock.txt`](../../requirements-lock.txt) (Python 3.13.9) ; [`rejouer_pour_le_jury.py`](../../scripts/rejouer_pour_le_jury.py) ; [`tests.yml`](../../.github/workflows/tests.yml) : Linux 279 réussis, 75 sautés ; Mac 354 réussis avec les modèles | [STATUS](../STATUS.md) | Rejeu possible |

Mesures ([source](../resultats/mesures/README.md), un Mac M5 Pro, 3 séries) : 95e centile 6,3 à 27,2 ms ; chargement 0,88 à 1,52 s ; mémoire 1,06 à 1,93 Go. Durée du rejeu pour le jury : document [314](314_scenarios_de_demonstration.md), une seule plage avec ses conditions de charge.

## Services et composants ([matrice](../recette/matrice_conformite.md), `86e2b5c` : 55 satisfaites, 16 partielles, 8 non satisfaites, 1 non testée sur 80)

| Services : composants qui les réalisent | Statut dans la matrice |
|---|---|
| IH-01, 03, 04, 05, 07 ; CO-27, 29 : 7, 9, 10, 11 ; IH-02 : 1, 11 ; IH-06, CO-28 : 10 ; IH-08, CO-25, 26 : 10, 11 ; IH-09 : 6, 11 ; PA-01 : 1 ; PA-02 : 14 ; PA-03 : 13b ; SE-03 : 8 ; SE-04 : 13 | Satisfaites, sauf CO-25, CO-28, PA-02 (SHAP non utilisé) : partielles |
| SE-01, 02, 05, DO-03 : aucun ; DO-01 : 1 ; DO-02 : 2 ; DO-04 : 5 ; DO-05 : 6, 13 ; DO-06 : `docs/resultats/` | SE-01, 02, DO-03 non satisfaites ; SE-05, DO-02, 04, 05, 06 partielles |
| CO-01 à 18, 20 à 22, 24 : 1 à 6 ; CO-19 : 22 ; CO-23 : 3, 4 ; CO-30 : 3 à 6 ; CO-31 : 6, 11 | Satisfaites, sauf CO-02 non testée ; CO-19 non satisfaite ; CO-23, 30, 31 partielles |
| EX-01 à 18, 23 ; SC-01, 02 : 2 à 6, 9, 15 | EX-03, 10, 13, 16 partielles, autres satisfaites |
| EX-19 : 22 ; EX-20 : 16 ; EX-21 : 17 ; EX-22 : 7 (19 non construit) ; EX-24 : 18 | EX-19, 20, 21, 24 non satisfaites ; EX-22 partielle |

## Ce qui a changé depuis septembre et depuis la phase 2, et pourquoi

**Depuis septembre (slide 6).** Les composants 16 à 22 annoncés n'ont aucun code. Un processus unique les remplace ([ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), proposée).

**Depuis la phase 2.** La démonstration du 2026-11-11 est committée le 2026-12-08, avec garde-fous, journal, « Explorer », intervalle, influence, mesures ([ADR-0009](../decisions/0009-tolerance-xgboost-et-environnement-fige.md), proposée). Ajoutés ensuite ([STATUS](../STATUS.md)) : intégration continue (15), ligne de statut, journal des artefacts, artefact illisible géré. « XGBoost final varie de moins de 0,10 entre machines » est infirmé (12,44 Linux, 12,78 Mac) : [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), proposée, une référence par plateforme. Rédigé avec Claude Code, non relu.
