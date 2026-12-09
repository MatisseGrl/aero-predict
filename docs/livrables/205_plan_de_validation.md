---
numero: 205
titre: Plan de validation / protocole de test
pages_max: 2
date_redaction: 2026-12-09
---

## Principe et niveaux de test

La validation repose sur **430 tests automatiques** (`pytest --collect-only -q` : 430 ; commit `a90d41f`, 430 réussis, 0 sauté avec les modèles, 220 s, [matrice](../recette/matrice_conformite.md)) et sur une démonstration devant le jury, **pas encore faite** (2026-12-17). Tests et code écrits en grande partie avec Claude Code, sous la conduite de membres, relus par des agents, **sans relecture par un membre** ([STATUS.md](../STATUS.md)). Un fichier, un niveau ; [test_livrables.py](../../tests/test_livrables.py) (11 tests, documents déposés) est compté à part.

| Niveau | Fichiers de `tests/` (tests) | Critère de succès | Statut honnête |
|---|---|---|---|
| **Unitaire** (168) | [preprocessing](../../tests/test_preprocessing.py) 23, [features](../../tests/test_features.py) 17, [evaluation](../../tests/test_evaluation.py) 16, [alertes](../../tests/test_alertes.py) 11, [contrat_predictions](../../tests/test_contrat_predictions.py) 46, [entrees_invalides](../../tests/test_entrees_invalides.py) 30, [lecture](../../tests/test_lecture.py) 4, [incertitude](../../tests/test_incertitude.py) 13, [reference_plateforme](../../tests/test_reference_plateforme.py) 8 | valeurs recalculées à la main (préparation, indicateurs, métriques, alertes, bootstrap) ; refus avec message ; plateforme simulée | réussis ; sans `models/` ni `sorties/` |
| **Intégration** (133) | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) 13, [journal](../../tests/test_journal.py) 16, [intervalle](../../tests/test_intervalle.py) 16, [explicabilite](../../tests/test_explicabilite.py) 15, [fenetres_paresseuses](../../tests/test_fenetres_paresseuses.py) 7, [mesures](../../tests/test_mesures.py) 24, [robustesse](../../tests/test_robustesse.py) 11, [sans_origine](../../tests/test_sans_origine.py) 24, [remplacement](../../tests/test_remplacement.py) 7 | base + contributions = prédiction à 1e-3 ; fenêtres identiques au bit près ; XGBoost FD001 à la référence de sa plateforme ; archives relues ; sans origine : prédiction identique à 1e-9 près si l'on renumérote ou retire les premiers cycles ; substitution du régresseur de la clé XGBoost, interface violée refusée | réussis ; une partie se saute sans modèles ni archives |
| **Système** (99) | [application](../../tests/test_application.py) 24, [anti_triche](../../tests/test_anti_triche.py) 34, [pannes](../../tests/test_pannes.py) 9, [api](../../tests/test_api.py) 24, [page_estimer](../../tests/test_page_estimer.py) 8 | pages sans serveur (AppTest) ; direct = précalculé à 1e-4 ; cycles futurs sabotés sans effet ; modèle illisible : indisponible, fichier nommé ; API sans serveur (`fastapi.testclient`) : même prédiction que l'application dans les deux modes, mêmes refus, aucune erreur brute, appels journalisés | réussis ; sans navigateur, le minuteur de lecture n'est jamais exercé (IH-03 : pas de lecture seul) ; corruption silencieuse d'un `.pt` non détectée |
| **Acceptation** (19) | [exigences](../../tests/test_exigences.py) 19 ; [rejouer_pour_le_jury.py](../../scripts/rejouer_pour_le_jury.py) ; démonstration | RMSE FD001 < 18,91 et < 18,97, score NASA < 1082,6 ; 100 % de docstrings ; aucune racine de sélection n'atteint un lecteur du test (EX-10 reste partielle) | réussis ; acceptation non prononcée par l'équipe |

## Comment chaque famille d'exigences est prouvée

S/P/N/T : satisfaites, partiellement, non satisfaites, non testées ([matrice](../recette/matrice_conformite.md) : 57/16/6/1 sur 80). Six fichiers (sans_origine, remplacement, incertitude, pannes, robustesse, livrables : 75 tests) comptent dans les 430 sans être cités par la matrice ; le mode sans origine n'a pas d'exigence écrite (demande du 2026-12-09, [ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), proposée).

| Famille (n) | S/P/N/T | Preuve |
|---|---|---|
| Données (7) | 4/2/1/0 | dimensions et 0 valeur manquante lus dans `data/` (acceptation) ; poids versionnés (revue) ; séquences conservées : non livré |
| Préparation (15) | 13/1/0/1 | règles recalculées à la main (unitaire) ; apprentissage sur le train seul (système) ; distributions : relecture de notebook, non testée |
| Modèles (9) | 6/1/2/0 | poids rechargés, prédictions à 1e-4 (système) ; XGBoost à la référence de sa plateforme (intégration) ; Transformer non livré |
| Évaluation (16) | 13/3/0/0 | métriques à la main (unitaire) ; chiffres de référence et Wilcoxon, 4 sous-jeux (intégration) ; seuils de RMSE et score NASA (acceptation) |
| Démonstration (12) | 12/0/0/0 | AppTest : page, courbe, vraie RUL révélée, badge d'alerte (système) ; alerte au seuil (unitaire) ; journal (intégration) ; lecture animée : démonstration seule |
| Robustesse (4) | 3/1/0/0 | entrées invalides (unitaire) ; cycles futurs sabotés (système) ; reproductibilité par plateforme (unitaire, CI) |
| Traçabilité (6) | 3/3/0/0 | contrat de prédictions (unitaire) ; journal (intégration) ; docstrings et lecteurs du test par analyse du code (acceptation) |
| Plateforme (11) | 3/5/3/0 | latence : 3 séries de 240 appels ; API : 24 tests sans serveur, image Docker interrogée sous Linux ; authentification, base : non livrées ; `docker compose up` jamais lancé |

Familles : Données = PA-01, DO-01 à DO-04, CO-01, EX-01 ; Préparation = CO-02 à CO-12, EX-02 à EX-05 ; Modèles = CO-13, CO-14, CO-16 à CO-20, CO-23, EX-19 ; Évaluation = CO-15, CO-21, CO-22, CO-24 à CO-26, CO-28, EX-06 à EX-09, EX-11 à EX-13, SC-01, SC-02 ; Démonstration = IH-01 à IH-09, PA-03, CO-27, CO-29 ; Robustesse = EX-14, EX-15, SE-03, EX-16 ; Traçabilité = DO-05, DO-06, EX-10, SE-04, EX-17, EX-18 ; Plateforme = PA-02, CO-30, CO-31, SE-01, SE-02, SE-05, EX-20 à EX-24.

**Méthodes** : test automatique (66 exigences, test par test dans la [matrice](../recette/matrice_conformite.md)) ; revue (7 : PA-02, DO-04, DO-06, CO-02, CO-30, EX-13, EX-21), **non relues**, ni date ni relecteur ; démonstration (6 : SE-01, SE-02, DO-03, CO-19, EX-19, EX-24), non livrées sauf EX-24, partielle ; mesure (1 : EX-23, [mesures](../resultats/mesures/README.md), commit `9781d44`).

## Protocole pour refaire les mesures

**Ni un membre ni un tiers ne l'a suivi** : seul un agent l'a essayé en environnement neuf, sur le Mac d'origine.

- **Version** : tests et matrice au commit `a90d41f` (tout autre commit donne sa propre matrice) ; latence sur `9781d44` ; intervalles sur `ac8a9b2` (FD002 à FD004 avec des modifications non committées) ; [robustesse](../resultats/robustesse/README.md) sur `bb3c992` ; [incertitude](../resultats/incertitude/README.md) sur `df06701`. Instruments : `time.perf_counter`, `numpy.percentile`, pytest 9.2.0.
- **Environnement** : Python 3.13.9, macOS 26.6.2 arm64, Apple M5 Pro, 15 cœurs logiques, 24 Go ; [requirements-lock.txt](../../requirements-lock.txt) (dépendances indirectes non figées). Latence sur 1 cœur (`OMP_NUM_THREADS=1`). Linux x86_64 : [tests.yml](../../.github/workflows/tests.yml).
- **Entrées** : `data/` (C-MAPSS, versionné) ; poids des réseaux `models/04h/` (40 `.pt`, jamais réentraînés) ; arbres et `sorties/` régénérés. **Paramètres** : validation croisée par moteur graine 42, LSTM 42 à 46 ; latence : 12 moteurs × 20 cycles, 3 séries ; bootstrap : graine 42, 2 000 tirages.

| # | Procédure, dans l'ordre | Durée mesurée | Contrôle |
|---|---|---|---|
| 1 | `pip install -r requirements-lock.txt` | 62 s, 1,5 Go (avant FastAPI) | environnement |
| 2 | `python scripts/preparer_demo.py` | 14 min 2 s | arbres, prédictions, artefacts |
| 3 | `LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py` | 7 min 0 s | validation croisée des arbres |
| 4 | idem avec `--complements` | 32 min 23 s | erreur d'entraînement, découpages neufs |
| 5 | `python -m pytest` | 220 s (430 tests, `a90d41f`) | 0 échec, 0 sauté |
| 6 | `python scripts/mesurer_performances.py` | 67 s (1 série) ; 3 séries non chronométrées | latence, chargement, mémoire |
| 7 | `python scripts/calibrer_intervalles.py` | 183 s ([intervalles](../resultats/intervalles/README.md)) | couverture des intervalles |
| 8 | `python scripts/rejouer_pour_le_jury.py` | 6,49 à 6,83 s ([archive](../resultats/mesures/README.md)) | rejeu FD001 et latence |
| 9 | `python scripts/generer_matrice_conformite.py` | 3 à 8 min (relance pytest) | matrice |
| 10 | `python scripts/entrainer_sans_origine.py` | 169 s, machine chargée ([README](../resultats/sans_origine/README.md)) | modèles sans origine, CV, test lu une fois |
| 11 | `python scripts/verifier_api.py` (API seule, ou `--url` d'un service lancé) | 3,3 s (agent, `10ea5fc`, non archivé) | tous les appels en 200, RUL finies |

Durées 1 à 4 : copie propre de `a3bb43b`, environnement neuf, Mac, 2026-12-08 ; l'étape 5 y a donné 248 réussis, 0 sauté ([STATUS.md](../STATUS.md)). Copie sans artefact, relevée sur 429 tests, donc avant `a90d41f` (qui ajoute `test_predict_est_un_alias_de_predire`) : 327 réussis, 102 sautés ([STATUS.md](../STATUS.md)) ; Linux : 340 réussis, 90 sautés (run [48201405097](https://github.com/MatisseGrl/aero-predict/actions/runs/48201405097), `10ea5fc`, même code que `a90d41f`). Rejeu pour le jury : `python -m pytest tests/test_exigences.py` (19 tests), l'étape 8, ou un test par `-k`.

- **Job « image »** (3 jobs verts sur `3623b40`, puis sur `10ea5fc`, même code que `a90d41f`) : construit l'image de l'API, la lance, la fait interroger par `verifier_api.py` dans les trois modes (runs [48198673518](https://github.com/MatisseGrl/aero-predict/actions/runs/48198673518) et [48201405097](https://github.com/MatisseGrl/aero-predict/actions/runs/48201405097)). Les arbres « origine connue » n'y sont pas : ce mode répond avec LSTM et CNN 1D. Jamais construite sur la machine de l'équipe.
- **Protocole du modèle sans origine** ([README](../resultats/sans_origine/README.md), étape par étape) : validation croisée par moteur, 5 plis, graine 42 ; règle de choix écrite avant la mesure ; test lu une seule fois, K = 0 à 100 premiers cycles retirés. Fait : erreur par tranche, ablation, Wilcoxon ; partiel : références (sans Ridge au test), métriques (ni R² ni erreur max au test), alertes à 15, 30, 50 cycles (sans classifieur dédié) ; écart : préparation apprise avant les plis. Code : `3623b40` avec modifications non committées ; entrées : `models/sans_origine/` (8 `.joblib` versionnés). **Non fait** : hyperparamètres, courbe d'apprentissage, importance par variable, figures, réseau sans origine.
- **Répétitions** : 3 séries de latence ; bootstrap sur les moteurs ([incertitude](../resultats/incertitude/README.md), FD001 : écart LSTM − XGBoost −1,62 [−3,47 ; +0,15], non concluant) ; rejeu sous Linux à chaque push sur main et chaque pull request.
- **Critères d'acceptation** : étape 5 : 0 échec, 0 sauté avec les modèles ; XGBoost FD001 final : référence de sa plateforme (arm64 12,78 / 232,5 ; Linux 12,44 / 210,1 ; à 0,005 de RMSE et 0,1 de score NASA près ; [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), proposée) ; étape 8 : LSTM 11,16 / 227,2 identique ; latence en direct (étape 8) : seul verdict, p95 ≤ 200 ms ; étape 6 : p95 ≤ 200 ms sur 28 lignes (4 sous-jeux × 7 modèles), pire 27,2 ms ; aucune plage de cohérence direct / archive fixée. Sans origine : écart de RMSE à moteurs constants 0,116 au plus (suivi en retard de 100 cycles) contre 21,63 pour les modèles actuels ; coût si le premier vol est connu (XGBoost sans origine contre actuel) : 13,82 contre 12,78 (FD001), 25,88 contre 23,60 (FD002), 15,90 contre 11,78 (FD003), 27,23 contre 24,67 (FD004) : publiés, **aucun seuil fixé d'avance**. [Couverture](../resultats/intervalles/README.md) publiée, non acceptée : visée 90 %, mesurée 66,5 % à 84 % (arbres) et 19 % à 48 % (LSTM).
- **Biais et traitement** : *Charge* (4,96 à 6,20) : relevée. *Plateforme* (XGBoost 12,73 / 12,78 / 12,44) : une référence par plateforme. *Une machine, latence sans Streamlit, tests sans relecture, test lu une fois* : non traité.
- **Non validé** : aucun essai sous Windows, sur une autre machine, par un tiers, à plusieurs, en navigateur ; API prête, non mise en ligne à la date de rédaction (hébergeur à décider), sans charge testée. Testeurs, référents : non confirmés.
