---
numero: 205
titre: Plan de validation / protocole de test
pages_max: 2
date_redaction: 2026-12-08
---

## Principe et niveaux de test

La validation repose sur **354 tests automatiques** (`pytest --collect-only -q` : 354 collectés ; commit `86e2b5c`, 354 réussis, 0 sauté avec les modèles, 201 s, [matrice](../recette/matrice_conformite.md)) et sur une démonstration devant le jury, **pas encore faite** (2026-12-17). La plus grande partie des tests et du code a été écrite avec Claude Code, sous la conduite de membres de l'équipe ; les lots du 2026-12-08 ont été relus par des agents, **sans relecture par un membre de l'équipe** ([STATUS.md](../STATUS.md)). Un fichier, un niveau (classement de ce document) ; [test_livrables.py](../../tests/test_livrables.py) (11 tests, contrôle des documents déposés) est compté à part.

| Niveau | Fichiers de `tests/` (tests) | Critère de succès | Statut honnête |
|---|---|---|---|
| **Unitaire** (168) | [preprocessing](../../tests/test_preprocessing.py) 23, [features](../../tests/test_features.py) 17, [evaluation](../../tests/test_evaluation.py) 16, [alertes](../../tests/test_alertes.py) 11, [contrat_predictions](../../tests/test_contrat_predictions.py) 46, [entrees_invalides](../../tests/test_entrees_invalides.py) 30, [lecture](../../tests/test_lecture.py) 4, [incertitude](../../tests/test_incertitude.py) 13, [reference_plateforme](../../tests/test_reference_plateforme.py) 8 | valeurs recalculées à la main (préparation, indicateurs, métriques, alertes, bootstrap) ; refus avec message (contrat, entrées) ; plateforme simulée (contrôle serré de XGBoost) | réussis ; sans `models/` ni `sorties/` (en-têtes des fichiers) |
| **Intégration** (94) | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) 13, [journal](../../tests/test_journal.py) 16, [intervalle](../../tests/test_intervalle.py) 16, [explicabilite](../../tests/test_explicabilite.py) 15, [fenetres_paresseuses](../../tests/test_fenetres_paresseuses.py) 7, [mesures](../../tests/test_mesures.py) 16, [robustesse](../../tests/test_robustesse.py) 11 | base + contributions = prédiction à 1e-3 ; fenêtres identiques au bit près ; XGBoost FD001 à la référence de sa plateforme ; mesures et couvertures relues dans les archives | réussis ; une partie se saute sans modèles ni archives |
| **Système** (62) | [application](../../tests/test_application.py) 19, [anti_triche](../../tests/test_anti_triche.py) 34, [pannes](../../tests/test_pannes.py) 9 | page entière sans serveur (AppTest) ; direct = précalculé à 1e-4 ; cycles futurs sabotés sans effet ; fichier de modèle illisible : modèle indisponible, fichier nommé, sans ouvrir la page | réussis ; sans navigateur, le minuteur de lecture n'est jamais exercé (IH-03 : pas de lecture seul) ; corruption silencieuse d'un `.pt` non détectée |
| **Acceptation** (19) | [exigences](../../tests/test_exigences.py) 19 ; [rejouer_pour_le_jury.py](../../scripts/rejouer_pour_le_jury.py) ; démonstration | RMSE FD001 < 18,91 et < 18,97, score NASA < 1082,6 ; 100 % de docstrings ; aucune racine de sélection n'atteint un lecteur du test (EX-10 reste partielle) | réussis ; pas de client externe : l'acceptation revient à l'équipe, qui ne l'a pas prononcée |

## Comment chaque famille d'exigences est prouvée

S/P/N/T : satisfaites, partiellement, non satisfaites, non testées ([matrice](../recette/matrice_conformite.md) : 55/16/8/1 sur 80).

| Famille (n) | S/P/N/T | Preuve |
|---|---|---|
| Données (7) | 4/2/1/0 | dimensions et 0 valeur manquante lus dans `data/` (acceptation) ; poids versionnés (revue) ; séquences conservées : non livré |
| Préparation (15) | 13/1/0/1 | règles recalculées à la main (unitaire) ; apprentissage sur le train seul (système) ; distributions : relecture de notebook, non testée |
| Modèles (9) | 6/1/2/0 | poids rechargés, prédictions à 1e-4 (système) ; XGBoost à la référence de sa plateforme (intégration) ; Transformer non livré |
| Évaluation (16) | 13/3/0/0 | métriques à la main (unitaire) ; chiffres de référence et Wilcoxon, 4 sous-jeux (intégration) ; seuils de RMSE et score NASA (acceptation) |
| Démonstration (12) | 12/0/0/0 | AppTest : page, courbe, vraie RUL révélée, badge d'alerte (système) ; alerte au seuil (unitaire) ; journal (intégration) ; lecture animée : démonstration seule |
| Robustesse (4) | 3/1/0/0 | entrées invalides (unitaire) ; cycles futurs sabotés (système) ; reproductibilité par plateforme (unitaire, CI) |
| Traçabilité (6) | 3/3/0/0 | contrat de prédictions (unitaire) ; journal (intégration) ; docstrings et lecteurs du test par analyse du code (acceptation) |
| Plateforme (11) | 1/5/5/0 | latence : 3 séries de 240 appels par modèle et sous-jeu ; authentification, API, base, Docker : non livrés ou partiels |

Familles : Données = PA-01, DO-01 à DO-04, CO-01, EX-01 ; Préparation = CO-02 à CO-12, EX-02 à EX-05 ; Modèles = CO-13, CO-14, CO-16 à CO-20, CO-23, EX-19 ; Évaluation = CO-15, CO-21, CO-22, CO-24 à CO-26, CO-28, EX-06 à EX-09, EX-11 à EX-13, SC-01, SC-02 ; Démonstration = IH-01 à IH-09, PA-03, CO-27, CO-29 ; Robustesse = EX-14, EX-15, SE-03, EX-16 ; Traçabilité = DO-05, DO-06, EX-10, SE-04, EX-17, EX-18 ; Plateforme = PA-02, CO-30, CO-31, SE-01, SE-02, SE-05, EX-20 à EX-24.

| Méthode (nombre) | Exigences |
|---|---|
| test automatique (66) | toutes les autres, test par test dans la [matrice](../recette/matrice_conformite.md) |
| revue (7) | PA-02, DO-04, DO-06, CO-02, CO-30, EX-13, EX-21 : **non relues**, ni date ni relecteur ; aucune revue n'est faite par un membre |
| démonstration (6) | SE-01, SE-02, DO-03, CO-19, EX-19, EX-24 : non livrés, rien à démontrer |
| mesure (1) | EX-23 (latence, [mesures](../resultats/mesures/README.md), 2026-12-08, commit `9781d44`) |

## Protocole pour refaire les mesures

**Ni un membre ni un tiers ne l'a suivi** : seul un agent l'a essayé en environnement neuf, sur le Mac d'origine.

- **Version** : tests et matrice au commit `86e2b5c` (tout autre commit donne sa propre matrice) ; latence sur `9781d44`, arbre propre ; intervalles sur `ac8a9b2` (FD002 à FD004 avec des modifications non committées) ; [robustesse](../resultats/robustesse/README.md) sur `bb3c992` ; [incertitude](../resultats/incertitude/README.md) sur `df06701`.
- **Environnement** : Python 3.13.9, macOS 26.6.2 arm64, Apple M5 Pro, 15 cœurs logiques, 24 Go ; [requirements-lock.txt](../../requirements-lock.txt) (xgboost 3.4.1, lightgbm 4.7.0, torch 2.15.0, scikit-learn 1.9.1, pytest 9.2.0 ; dépendances indirectes non figées). Latence sur 1 cœur (`OMP_NUM_THREADS=1`). Rejeu Linux x86_64, Python 3.13 : intégration continue ([tests.yml](../../.github/workflows/tests.yml)).
- **Entrées** : `data/` (C-MAPSS, versionné) ; poids des réseaux `models/04h/` (40 `.pt`, jamais réentraînés) ; arbres (`*.joblib`) et `sorties/` régénérés. **Paramètres** : validation croisée par moteur `random_state=42`, arbres 42, LSTM 42 à 46, CNN 1D 42 ; latence : 12 moteurs × 20 cycles, 3 séries, 3 chargements ; bootstrap : graine 42, 2 000 tirages.
- **Instruments** : `time.perf_counter` (latence, chargement), `numpy.percentile` à interpolation linéaire (p95), `os.getloadavg` (charge), `resource.getrusage` (pic mémoire), pytest 9.2.0 (tests, durées), `ast` (docstrings).

| # | Procédure, dans l'ordre | Durée mesurée | Contrôle |
|---|---|---|---|
| 1 | `pip install -r requirements-lock.txt` | 62 s, 1,5 Go | environnement |
| 2 | `python scripts/preparer_demo.py` | 14 min 2 s | arbres, prédictions, artefacts |
| 3 | `LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py` | 7 min 0 s | validation croisée des arbres |
| 4 | idem avec `--complements` | 32 min 23 s | erreur d'entraînement, découpages neufs |
| 5 | `python -m pytest` | 201 s (354 tests, `86e2b5c`) | 0 échec, 0 sauté |
| 6 | `python scripts/mesurer_performances.py` | 67 s (version à 1 série, lot 3) ; 3 séries non chronométrées | latence, chargement, mémoire |
| 7 | `python scripts/calibrer_intervalles.py` | 183 s (dernière exécution, [intervalles](../resultats/intervalles/README.md)) ; 220 s au lot 3 ([STATUS.md](../STATUS.md)) | couverture des intervalles |
| 8 | `python scripts/rejouer_pour_le_jury.py` | moins de 10 s (lot 3, [STATUS.md](../STATUS.md)) ; sans écart en environnement neuf (lot 5), durée de cet essai non versionnée | rejeu FD001 et latence |
| 9 | `python scripts/generer_matrice_conformite.py` | 3 à 8 min (relance pytest) | matrice |

Durées 1 à 4 : copie propre de `a3bb43b`, environnement neuf, Mac, 2026-12-08 ; l'étape 5 y a donné 248 réussis, 0 sauté ([STATUS.md](../STATUS.md)). Copie sans artefact au commit actuel : 268 réussis, 86 sautés ; Linux (intégration continue, verte depuis `2291fa0`) : 279 réussis, 75 sautés, run 48158450930. Rejeu à la demande du jury : `python -m pytest tests/test_exigences.py` (19 tests), l'étape 8, ou un test par `-k`. Aucune liste de rejeu par exigence avec sa durée n'existe : la durée par test n'est pas archivée (correction du jury blanc non traitée, la suite complète n'a pas été relancée pour ce document).

- **Répétitions** : 3 séries de latence (étendue du p95 entre séries : 0,06 à 2,44 ms) ; bootstrap sur les moteurs ([incertitude](../resultats/incertitude/README.md), FD001 : ensemble LSTM 11,16 [9,06 ; 13,47], XGBoost 12,78 [10,61 ; 14,97], écart −1,62 [−3,47 ; +0,15], non concluant ; autre méthode que le Wilcoxon de [FD001.ipynb](../../notebooks/resultats/FD001.ipynb), sans écart significatif après correction) ; rejeu sous Linux à chaque push sur main et chaque pull request.
- **Critères d'acceptation** : étape 5 : 0 échec, 0 sauté avec les modèles ; XGBoost FD001 final : référence de sa plateforme, Darwin arm64 12,78 / 232,5, Linux x86_64 12,44 / 210,1, à 0,005 (RMSE) et 0,1 (score NASA) près, 2 surestimés ([ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), proposée) ; étape 8 : LSTM 11,16 / 227,2 identique ; latence en direct (étape 8) : seul verdict, p95 ≤ 200 ms ; rapports direct / archive affichés pour information, aucune plage de cohérence fixée ; étape 6 : p95 ≤ 200 ms sur 28 lignes (4 sous-jeux × 7 modèles), pire 27,2 ms. La [couverture](../resultats/intervalles/README.md) est publiée, pas acceptée : visée 90 %, mesurée 66,5 % à 84 % (arbres) et 19 % à 48 % (LSTM).
- **Biais et traitement** : *charge de la machine* : relevée (moyenne 1 min de 4,96 à 6,20 pour 15 cœurs) et dispersion entre séries publiée ; non éliminée. *Dépendance à la plateforme* (XGBoost final 12,73 / 12,78 / 12,44) : traitée par la référence par plateforme ; cause non établie, plateforme de la machine de Matisse non relevée. *Une seule machine pour la latence* : non traité. *Latence sans Streamlit* : non traité. *Test officiel* : lu une fois pour les mesures, mais EX-10 est partielle (bornes de k fixées d'après le test, notebooks non contrôlés) : non traité. *Tests écrits avec des agents, sans relecture par un membre* : non traité.
- **Non validé** : aucun essai sous Windows, sur une autre machine, par un tiers, à plusieurs utilisateurs ni dans un navigateur réel. Aucun responsable ni échéance décidé. Testeurs et référents de la soutenance 1 : non confirmés.
