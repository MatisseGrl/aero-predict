---
numero: 205
titre: Plan de validation / protocole de test
pages_max: 2
date_redaction: 2026-12-09
---

<style>table{font-size:8pt} p,li{font-size:8.7pt} .petit{font-size:7.8pt}</style>

## Principe et niveaux de test

La validation repose sur **515 tests automatiques** (`pytest --collect-only -q` : 515 ; commit testé `6f02751`, 515 réussis, 0 sauté avec les modèles, 247 s, [matrice](../recette/matrice_conformite.md)) et sur une démonstration devant le jury, **pas encore faite** (2026-12-17). Code et tests écrits surtout avec Claude Code, relus par des agents, **sans relecture par un membre** ([STATUS.md](../STATUS.md)). Un fichier, un niveau ; [test_livrables.py](../../tests/test_livrables.py) (11 tests) à part.

| Niveau | Fichiers de `tests/` (tests) | Critère de succès | Statut honnête |
|---|---|---|---|
| **Unitaire** (168) | [preprocessing](../../tests/test_preprocessing.py) 23, [features](../../tests/test_features.py) 17, [evaluation](../../tests/test_evaluation.py) 16, [alertes](../../tests/test_alertes.py) 11, [contrat_predictions](../../tests/test_contrat_predictions.py) 46, [entrees_invalides](../../tests/test_entrees_invalides.py) 30, [lecture](../../tests/test_lecture.py) 4, [incertitude](../../tests/test_incertitude.py) 13, [reference_plateforme](../../tests/test_reference_plateforme.py) 8 | valeurs recalculées à la main ; refus avec message ; plateforme simulée | réussis ; sans `models/` ni `sorties/` |
| **Intégration** (210) | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) 13, [journal](../../tests/test_journal.py) 16, [intervalle](../../tests/test_intervalle.py) 16, [explicabilite](../../tests/test_explicabilite.py) 15, [fenetres_paresseuses](../../tests/test_fenetres_paresseuses.py) 7, [mesures](../../tests/test_mesures.py) 37, [robustesse](../../tests/test_robustesse.py) 11, [sans_origine](../../tests/test_sans_origine.py) 83, [remplacement](../../tests/test_remplacement.py) 12 | base + contributions = prédiction à 1e-3 ; fenêtres identiques au bit près ; XGBoost FD001 à la référence de sa plateforme ; archives de latence (dont celle de l'API) relues ; sans origine : invariance à 1e-9 près ; remplacement XGBoost par LightGBM essayé | réussis ; en partie sautés sans modèles ni archives |
| **Système** (107) | [application](../../tests/test_application.py) 24, [anti_triche](../../tests/test_anti_triche.py) 34, [pannes](../../tests/test_pannes.py) 9, [api](../../tests/test_api.py) 29, [page_estimer](../../tests/test_page_estimer.py) 11 | pages sans serveur (AppTest) ; direct = précalculé à 1e-4 ; cycles futurs sabotés sans effet ; modèle illisible : indisponible, fichier nommé ; API (`fastapi.testclient`) : mêmes prédictions et refus que l'application, appels journalisés, avertissement par modèle indisponible | réussis ; minuteur de lecture jamais exercé sans navigateur (IH-03) ; corruption silencieuse d'un `.pt` non détectée |
| **Acceptation** (19) | [exigences](../../tests/test_exigences.py) 19 ; [rejouer_pour_le_jury.py](../../scripts/rejouer_pour_le_jury.py) ; démonstration | RMSE FD001 < 18,91 et < 18,97, score NASA < 1082,6 ; 100 % de docstrings ; aucune racine de sélection n'atteint un lecteur du test (EX-10 reste partielle) | réussis ; acceptation non prononcée par l'équipe |

## Comment chaque famille d'exigences est prouvée

S/P/N/T : satisfaites, partiellement, non satisfaites, non testées ([matrice](../recette/matrice_conformite.md) : 56/17/6/1 sur 80). Six fichiers (sans_origine, remplacement, incertitude, pannes, robustesse, livrables : 139 tests) comptent dans les 515 sans être cités par la matrice ; le mode sans origine n'a pas d'exigence écrite (demande du 2026-12-09, [ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), proposée).

| Famille (n) | S/P/N/T | Preuve |
|---|---|---|
| Données (7) | 4/2/1/0 | dimensions et 0 valeur manquante lus dans `data/` (acceptation) ; poids versionnés (revue) ; séquences conservées : non livré |
| Préparation (15) | 13/1/0/1 | règles recalculées à la main (unitaire) ; apprentissage sur le train seul (système) ; distributions : relecture de notebook, non testée |
| Modèles (9) | 6/1/2/0 | poids rechargés, prédictions à 1e-4 (système) ; XGBoost à la référence de sa plateforme (intégration) ; Transformer non livré |
| Évaluation (16) | 13/3/0/0 | métriques à la main (unitaire) ; chiffres de référence et Wilcoxon, 4 sous-jeux (intégration) ; seuils de RMSE et score NASA (acceptation) |
| Démonstration (12) | 12/0/0/0 | AppTest : page, courbe, vraie RUL révélée, badge d'alerte (système) ; alerte au seuil (unitaire) ; journal (intégration) ; lecture animée : démonstration seule |
| Robustesse (4) | 2/2/0/0 | entrées invalides (unitaire ; SE-03 partielle : sous-jeux à un régime indiscernables) ; cycles futurs sabotés (système) ; reproductibilité par plateforme (unitaire, CI) |
| Traçabilité (6) | 3/3/0/0 | contrat de prédictions (unitaire) ; journal (intégration) ; docstrings et lecteurs du test par analyse du code (acceptation) |
| Plateforme (11) | 3/5/3/0 | latence : 3 séries de 240 appels, et 240 appels HTTP par cas pour l'API ; API : 29 tests sans serveur, image interrogée sous Linux ; authentification, base : non livrées ; `docker compose up` jamais lancé |

<p class="petit">Familles : Données = PA-01, DO-01 à DO-04, CO-01, EX-01 ; Préparation = CO-02 à CO-12, EX-02 à EX-05 ; Modèles = CO-13, CO-14, CO-16 à CO-20, CO-23, EX-19 ; Évaluation = CO-15, CO-21, CO-22, CO-24 à CO-26, CO-28, EX-06 à EX-09, EX-11 à EX-13, SC-01, SC-02 ; Démonstration = IH-01 à IH-09, PA-03, CO-27, CO-29 ; Robustesse = EX-14, EX-15, SE-03, EX-16 ; Traçabilité = DO-05, DO-06, EX-10, SE-04, EX-17, EX-18 ; Plateforme = PA-02, CO-30, CO-31, SE-01, SE-02, SE-05, EX-20 à EX-24.</p>

<p class="petit">**Méthodes** ([matrice](../recette/matrice_conformite.md)) : test automatique (66) ; revue (7 : PA-02, DO-04, DO-06, CO-02, CO-30, EX-13, EX-21), **non relues** ; démonstration (6 : SE-01, SE-02, DO-03, CO-19, EX-19, EX-24), non livrées sauf EX-24, partielle ; mesure (1 : EX-23, `9781d44`).</p>

## Protocole pour refaire les mesures

**Ni un membre ni un tiers ne l'a suivi** : seul un agent l'a essayé en environnement neuf, sur le Mac d'origine.

- **Version** : tests et matrice au commit `6f02751` ; latence sur `9781d44`, latence de l'API sur `2457ce4` ; intervalles sur `ac8a9b2` (FD002 à FD004 avec des modifications non commitées) ; [robustesse](../resultats/robustesse/README.md) sur `bb3c992` ; [incertitude](../resultats/incertitude/README.md) sur `df06701` ; sans origine : `aa2e9b8` (arbre propre au lancement).
- **Environnement** : Python 3.13.9, macOS 26.6.2 arm64, Apple M5 Pro, 15 cœurs logiques, 24 Go ; [requirements-lock.txt](../../requirements-lock.txt) (indirectes non figées). Latence : 1 cœur (`OMP_NUM_THREADS=1`). Linux : [tests.yml](../../.github/workflows/tests.yml). **Instruments** : `time.perf_counter`, `numpy.percentile` (p95), `os.getloadavg`, pytest 9.2.0.
- **Entrées** : `data/` (C-MAPSS, versionné) ; poids des réseaux `models/04h/` (40 `.pt`, jamais réentraînés) et `models/sans_origine/` (8 `.joblib`) ; arbres et `sorties/` régénérés. **Paramètres** : validation croisée par moteur graine 42, LSTM 42 à 46 ; latence : 12 moteurs × 20 cycles, 3 séries ; bootstrap : graine 42, 2 000 tirages.

| # | Procédure, dans l'ordre | Durée mesurée | Contrôle |
|---|---|---|---|
| 1 | `pip install -r requirements-lock.txt` | 62 s, 1,5 Go | environnement |
| 2 | `python scripts/preparer_demo.py` | 14 min 2 s | arbres, prédictions, artefacts |
| 3, 4 | `LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py`, puis avec `--complements` | 7 min 0 s ; 32 min 23 s | validation croisée des arbres |
| 5 | `python -m pytest` | 247 s (515 tests) | 0 échec, 0 sauté |
| 6 | `python scripts/mesurer_performances.py` | 67 s (1 série) | latence, chargement, mémoire |
| 7 | `python scripts/calibrer_intervalles.py` | 183 s ([intervalles](../resultats/intervalles/README.md)) | couverture des intervalles |
| 8 | `python scripts/rejouer_pour_le_jury.py` | 8,2 à 8,4 s ([archive](../resultats/mesures/README.md)) | rejeu FD001 et latence |
| 9 | `python scripts/generer_matrice_conformite.py` | 3 à 8 min | matrice |
| 10 | `python scripts/entrainer_sans_origine.py` | 2810 s, machine chargée ([README](../resultats/sans_origine/README.md)) | modèles sans origine, test lu une fois |
| 11 | `python scripts/verifier_api.py` (ou `--url` d'un service lancé) | non archivée | appels en 200, RUL finies |
| 12 | `python scripts/mesurer_performances.py --api` | non archivée | p95 par cas, 240 appels après 10 de chauffe ([mesures](../resultats/mesures/README.md)) |

Durées 1 à 4 : copie propre de `a3bb43b`, environnement neuf sur le Mac d'origine, 2026-12-08 (étape 5 : 248 réussis, 0 sauté). Un test : `pytest tests/test_exigences.py -k <nom>`.

- **Job « image »** (3 jobs verts sur huit têtes, dont `ee91f5e`, run 48255399564 : 422 réussis, 93 sautés, le dernier terminé ; jamais construite chez l'équipe) : construit l'image, la lance, l'interroge par `verifier_api.py` dans les trois modes (runs [48198673518](https://github.com/MatisseGrl/aero-predict/actions/runs/48198673518), [48201405097](https://github.com/MatisseGrl/aero-predict/actions/runs/48201405097) et [48224302337](https://github.com/MatisseGrl/aero-predict/actions/runs/48224302337)). Les trois images sont construites depuis le commit de fusion de la PR 15 avec main (`67a9dbf` pour la tête `10ea5fc`, `34276bf` pour `c20998b`). Sans les arbres « origine connue » : LSTM et CNN 1D seulement.
- **Protocole du modèle sans origine** ([README](../resultats/sans_origine/README.md), tableau fait / partiel / non fait, régénéré le 2026-12-09 sur `aa2e9b8`). **Fait** : validation croisée par moteur ; erreur par tranche ; diagnostic pli par pli (sur-apprentissage) ; courbes d'apprentissage (XGBoost et LightGBM) ; Optuna ; ablation ; classifieur dédié comparé à l'alerte sur la RUL prédite (§4) ; importance des variables (§7) ; sept figures (§9) ; Wilcoxon au test corrigé par Holm ; références (§2, test sans Ridge) ; alertes à 15, 30, 50 cycles (§4 « Fait », limites écrites : plis différents de la régression, pas de test entre méthodes, classifieur non écrit sur disque, seuil à rappel 0,95 non adopté). **Partiel** : métriques (§3 : RMSE, MAE, R² à l'entraînement, pas de MAPE au test) ; permutation (XGBoost seulement). **Non fait** : Optuna comparé à une recherche aléatoire ou en grille (§6) ; validation croisée imbriquée (§6, facultative) ; réseau sans origine (hors protocole, coût). **Écart** : préparation apprise avant les plis. **Non datable** : « règle écrite avant la mesure » ne se prouve pas par git. **Conclusion** : la règle 11 d'AGENTS.md ([ADR-0007](../decisions/0007-protocole-evaluation-obligatoire.md)) exige le protocole entier pour dire « évalué » : ce modèle **n'est pas « évalué »**, il est mesuré selon un protocole étendu mais partiel.
- **Répétitions** : 3 séries de latence ; bootstrap ([incertitude](../resultats/incertitude/README.md)) ; rejeu sous Linux à chaque push et PR.
- **Critères d'acceptation** : étape 5 : 0 échec, 0 sauté avec les modèles ; XGBoost FD001 final : référence de sa plateforme (arm64 12,78 / 232,5 ; Linux 12,44 / 210,1 ; à 0,005 de RMSE et 0,1 de score NASA près ; [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), proposée) ; étape 8 : LSTM 11,16 / 227,2 identique ; latence : p95 ≤ 200 ms en direct (étape 8, seul verdict) et sur 28 lignes (étape 6 : 4 sous-jeux × 7 modèles), pire 27,2 ms ; plage de cohérence direct / archive fixée dans le code (p95 direct ≤ 1,5 × p95 archivé ; convention, pas un verdict sur les 200 ms) : « cohérent » aux 3 rejeux de FD001 ([archive](../resultats/mesures/README.md)). Sans origine (W = 50, 40 pour FD003) : écart de RMSE à moteurs constants, K = 0 à 100 : 1,884 au plus contre 21,63 pour les modèles actuels ; coût si le premier vol est connu (XGBoost sans origine contre actuel) : FD001 13,73 contre 12,78, FD004 25,99 contre 24,67 ; « peu fiable » sous 54 vols (seuil tiré d'une règle de validation croisée dite écrite avant la mesure ; à 10 vols, rappel des alertes de 19,8 % contre 88,5 % en validation croisée, FD001) : écart et coût publiés sans critère fixé d'avance ; arbitrage précision contre suivi court : à l'équipe, non pris. **Latence HTTP de l'API** (240 appels par cas, `2457ce4`) : p95 de 68,4 ms (`/predire`, moteur de 31 cycles), 48,5 ms (303 cycles), 11,3 et 18,8 ms (sans origine), 59,4 ms (`/predire/fichier`), 35,5 ms (`/sante`) ; charge de la machine 5,6 à 6,5 ; donnée pour information face aux 200 ms d'EX-23, qui vise un autre geste (préparation et modèle, sans transport). [Couverture](../resultats/intervalles/README.md) publiée, non acceptée : visée 90 %, mesurée 66,5 % à 84 % (arbres) et 19 % à 48 % (LSTM).
- **Document de la Phase 4** ([`04_evaluation.md`](../04_evaluation.md) ; phase validée le 2026-11-07, document du 2026-12-09 **non relu**) : aucun modèle n'a le protocole complet. Il révèle : à FD001, règle de départage des ensembles écrite après le calcul de nuit, qui écarte l'ensemble meilleur au test (10,97 contre 11,16) ; XGBoost final de FD001 adopté à +0,229 cycle, sous le seuil de 0,3 (règle des arbres : 10 découpages), exception décidée après coup et sans ADR ; Random Forest et LightGBM réglés par Optuna (40 essais), code non versionné, sans règle ni confirmation. Sa section 6, antérieure à la régénération sur `aa2e9b8`, dit non faits classifieur, importance et figures : le README fait foi.
- **Biais** : *une machine, latence sans Streamlit, tests sans relecture, test lu une fois* : non traité. **Non validé** : aucun essai sous Windows, par un tiers, à plusieurs, en navigateur ; API non en ligne, sans charge. Testeurs non confirmés.
