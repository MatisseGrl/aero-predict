---
numero: 205
titre: Plan de validation / protocole de test
pages_max: 2
date_redaction: 2026-12-08
---

## Principe et niveaux de test

La validation repose sur **248 tests automatiques** (`pytest --collect-only -q` au commit `121f712`, tous réussis le 2026-12-08, 178 s) et sur une démonstration devant le jury. Chaque exigence de la [matrice](../recette/matrice_conformite.md) est reliée à sa preuve (test, fichier ou mesure). La plus grande partie des tests et du code a été écrite avec Claude Code, sous la conduite de membres de l'équipe. Les lots du 2026-12-08 ont été relus par des agents, sans relecture par un membre de l'équipe ([STATUS.md](../STATUS.md)). Le classement ci-dessous (un fichier, un niveau) est celui de ce document. [test_livrables.py](../../tests/test_livrables.py) (6 tests, contrôle des documents déposés) est postérieur et hors décompte.

| Niveau | Ce qui est testé | Fichiers de `tests/` (tests) | Critère de succès | Statut honnête |
|---|---|---|---|---|
| **Unitaire** (120) | fonctions isolées sur de petits exemples calculés à la main : préparation, métriques, alertes, contrat de prédictions, entrées invalides | [preprocessing](../../tests/test_preprocessing.py) 16, [features](../../tests/test_features.py) 17, [evaluation](../../tests/test_evaluation.py) 16, [alertes](../../tests/test_alertes.py) 11, [contrat_predictions](../../tests/test_contrat_predictions.py) 46, [entrees_invalides](../../tests/test_entrees_invalides.py) 14 | 120 sur 120 ; valeurs attendues calculées à la main (préparation, indicateurs, métriques, alertes) ; refus attendus avec message (contrat, entrées invalides) | réussis ; sans `models/` ni `sorties/` (en-têtes des fichiers) |
| **Intégration** (67) | modules enchaînés : évaluation des 4 sous-jeux, journal, intervalle, contributions, fenêtres, mesures | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) 13, [journal](../../tests/test_journal.py) 10, [intervalle](../../tests/test_intervalle.py) 14, [explicabilite](../../tests/test_explicabilite.py) 15, [fenetres_paresseuses](../../tests/test_fenetres_paresseuses.py) 7, [mesures](../../tests/test_mesures.py) 8 | 67 sur 67 ; base + contributions = prédiction à 1e-3 ; fenêtres identiques au bit près ; écart de XGBoost FD001 à la référence ≤ 0,10 (RMSE) et ≤ 12,0 (score NASA) | réussis ; une partie se saute sans modèles |
| **Système** (43) | application Streamlit entière sans serveur (AppTest) ; preuves que le modèle ne triche pas | [application](../../tests/test_application.py) 9, [anti_triche](../../tests/test_anti_triche.py) 34 | 43 sur 43 ; prédiction en direct = précalculée à 1e-4 ; cycles futurs sabotés sans effet | réussis ; AppTest sans navigateur : lecture automatique (IH-03) et graphique (IH-04) non prouvés |
| **Acceptation** (18) | critères chiffrés de la table des exigences, rejouables par le jury | [exigences](../../tests/test_exigences.py) 18 ; [rejouer_pour_le_jury.py](../../scripts/rejouer_pour_le_jury.py) ; démonstration | 18 sur 18 ; RMSE FD001 < 18,91 et < 18,97, score NASA < 1082,6 ; 100 % de docstrings ; aucune racine de sélection n'atteint un lecteur du test (EX-10 reste partielle) | réussis ; pas de client externe : l'acceptation revient à l'équipe, qui ne l'a pas encore prononcée ; démonstration au jury le 2026-12-17, pas encore faite |

## Comment chaque famille d'exigences est prouvée

Colonne S/P/N/NT : satisfaites, partiellement satisfaites, non satisfaites, non testées ([matrice](../recette/matrice_conformite.md)).

| Famille (n) | S/P/N/NT | Preuve |
|---|---|---|
| Données (7) | 4/2/1/0 | dimensions et 0 valeur manquante lus dans `data/` (acceptation) ; poids versionnés (revue) ; séquences conservées : non livré |
| Préparation (15) | 13/1/0/1 | règles recalculées à la main (unitaire) ; apprentissage sur le train seul (système) ; distributions : relecture de notebook, non testée |
| Modèles (9) | 6/1/2/0 | poids rechargés et prédictions à 1e-4 (système) ; XGBoost à la tolérance (intégration) ; Transformer non livré |
| Évaluation (16) | 13/3/0/0 | métriques à la main (unitaire) ; chiffres de référence et Wilcoxon, 4 sous-jeux (intégration) ; seuils de RMSE et score NASA (acceptation) |
| Démonstration (12) | 8/3/0/1 | AppTest (système) ; alerte au seuil (unitaire) ; journal (intégration) ; lecture automatique et graphique : démonstration |
| Robustesse (4) | 3/1/0/0 | entrées invalides refusées (unitaire) ; cycles futurs sabotés (système) ; reproductibilité à tolérance près |
| Traçabilité (6) | 3/3/0/0 | contrat de prédictions (unitaire) ; journal (intégration) ; docstrings et lecteurs du test par analyse du code (acceptation) |
| Plateforme (11) | 1/5/5/0 | latence mesurée sur 240 appels par modèle et sous-jeu ; authentification, API, base, Docker : non livrés ou partiels |

Familles : Robustesse = EX-14, EX-15, SE-03, EX-16 ; Traçabilité = DO-05, DO-06, EX-10, SE-04, EX-17, EX-18 ; Plateforme = PA-02, CO-30, CO-31, SE-01, SE-02, SE-05, EX-20 à EX-24. Ce découpage n'est pas celui du [204](204_specifications_exigences_testables.md), qui met SE-01 à SE-05 et EX-16 à EX-18 dans un tableau à part.

| Méthode (nombre) | Exigences |
|---|---|
| test automatique (65) | toutes les autres, test par test dans la [matrice](../recette/matrice_conformite.md) |
| revue (7) | PA-02, DO-04, DO-06, CO-02, CO-30, EX-13, EX-21 |
| démonstration (7) | IH-04, SE-01, SE-02, DO-03, CO-19, EX-19, EX-24 |
| mesure (1) | EX-23 (latence, 240 appels par modèle et sous-jeu) |

## Protocole pour refaire les mesures

Écrit pour un tiers ; **aucun tiers ne l'a encore suivi**.

- **Version** : commit `121f712` (tout autre commit donne sa propre matrice) ; latence mesurée sur `7d2ad8b` (code identique à `121f712`) ; intervalles sur `6410380`, FD002 à FD004 avec des modifications non committées au moment de la mesure. **Environnement** : Python 3.13.9, macOS 26.6.2 arm64, Apple M5 Pro, 15 cœurs logiques, 24 Go ; paquets de [requirements-lock.txt](../../requirements-lock.txt) (xgboost 3.4.1, lightgbm 4.7.0, torch 2.15.0, scikit-learn 1.9.1, pytest 9.2.0 ; dépendances indirectes non figées). Latence sur 1 cœur (`OMP_NUM_THREADS=1`).
- **Données** : `data/` (C-MAPSS, versionné) ; poids des réseaux `models/04h/` (40 fichiers `.pt`, versionnés, jamais réentraînés) ; arbres (`*.joblib`) et `sorties/` régénérés. **Graines** : validation croisée par moteur `random_state=42`, arbres 42, LSTM 42 à 46, CNN 1D 42.

| # | Commande, dans l'ordre | Durée mesurée | Contrôle |
|---|---|---|---|
| 1 | `pip install -r requirements-lock.txt` | non mesurée | environnement |
| 2 | `python scripts/preparer_demo.py` | 21 min 39 s | arbres, prédictions, artefacts |
| 3 | `LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py` | 8 min 13 s | validation croisée des arbres |
| 4 | idem avec `--complements` | 28 min 56 s | erreur d'entraînement, découpages neufs |
| 5 | `python -m pytest` | 178 s | 248 réussis, 0 sauté |
| 6 | `python scripts/mesurer_performances.py` | 67 s | latence, chargement, mémoire |
| 7 | `python scripts/calibrer_intervalles.py` | 219 s | couverture des intervalles |
| 8 | `python scripts/rejouer_pour_le_jury.py` | moins de 10 s | rejeu FD001 et latence |
| 9 | `python scripts/generer_matrice_conformite.py` | 3 à 8 min | matrice (relance pytest) |

Durées 2 à 4 : copie de l'état `c77bf83` sans artefact, 2026-12-08 ([STATUS.md](../STATUS.md), [README.md](../../README.md)). Sur un clone neuf, avant l'étape 2 : 181 réussis, 67 sautés, environ 20 s.

- **Répétitions** : une seule série archivée par commande. La latence agrège 12 moteurs × 20 cycles = 240 appels par modèle et sous-jeu, 3 chargements par sous-jeu ([mesures](../resultats/mesures/README.md)). À faire par un tiers, non fait : 3 exécutions de l'étape 6, en gardant le pire p95.
- **Critères d'acceptation** : étape 5 : 0 échec, 0 sauté ; XGBoost FD001 final : écart à 12,73 / 223,5 d'au plus 0,10 (RMSE) et 12,0 (score NASA), 2 surestimés ([ADR-0009](../decisions/0009-tolerance-xgboost-et-environnement-fige.md), proposée) ; étape 8 : LSTM 11,16 / 227,2 identique ; étape 6 : p95 ≤ 200 ms sur 28 lignes (4 sous-jeux × 7 modèles). La [couverture des intervalles](../resultats/intervalles/README.md) est publiée, pas acceptée : visée 90 %, mesurée 67 % à 84 % (arbres) et 19 % à 48 % (LSTM).
- **Biais connus** : une seule machine ; charge moyenne sur 1 minute de 15 à 35 pour 15 cœurs pendant la mesure, donc temps pessimistes ; XGBoost dépend de la machine (12,73 et 12,78, tolérance fondée sur 4 mesures) ; latence = calcul seul, sans Streamlit ; test officiel lu seulement pour la mesure finale, mais EX-10 est partielle (bornes de k fixées d'après le test, notebooks non contrôlés) ; tests écrits pour l'essentiel avec des agents.
- **Non validé** : aucun essai sur une autre machine, sous Windows ou Linux, ni par un tiers ; aucun utilisateur simultané ; aucune relecture par un membre de l'équipe ; recette complète rejouée sur `c77bf83` (174 tests à l'époque), pas sur `121f712` ; boucle de `generer_predictions_arbres.py` non rejouée depuis la séparation entraînement / test. Testeurs désignés à la soutenance 1 (slide 3), non confirmés : données Cédric et Matisse ; cible RUL Benjamin et Cédric ; modèles classiques Matisse (premier nom vide sur la slide) ; séquentiels Cédric et Dorline ; évaluation Amine et Dorline ; tableau de bord Gabriel et Amine. Référents désignés à la même soutenance : données Benjamin ; cible RUL Matisse ; modèles classiques Gabriel ; séquentiels Matisse ; évaluation Amine ; tableau de bord Dorline.
