---
numero: 313
titre: Kit de transmission finalisé
pages_max: 4
date_redaction: 2026-12-08
orientation: portrait
---

<div class="note"><strong>À lire d'abord.</strong> Ce kit décrit ce qui existe au 2026-12-08. <strong>Aucun humain n'a suivi cette prise en main.</strong> Deux essais existent, tous deux faits par des machines : (1) un agent (Claude Code) a installé et rejoué la recette depuis zéro dans un environnement neuf (copie propre du commit <code>a3bb43b</code>, <code>requirements-lock.txt</code>) sur le Mac d'origine (Apple M5 Pro, macOS arm64, Python 3.13.9) : installation 62 s, préparation 14 min 2 s, validation des arbres 7 min 0 s, compléments 32 min 23 s, puis 248 tests réussis sans saut ([STATUS](../STATUS.md)) ; (2) l'intégration continue GitHub, Linux x86_64, rejoue l'installation et la suite à chaque pull request et à chaque poussée sur main (run 48158450930 : 279 réussis, 75 sautés). Ni un membre de l'équipe, ni un tiers, ni Windows n'ont essayé. Le <a href="../../README.md">README</a> du dépôt complète ce kit ; le retour d'expérience est dans <a href="../retour_experience.md">retour_experience.md</a>.</div>

## 1. Présentation synthétique

**Problème.** Estimer la RUL (Remaining Useful Life, durée de vie restante en cycles de vol) de chaque moteur d'avion à partir de 21 capteurs. Sous-estimer provoque une maintenance trop tôt, surestimer risque une panne en vol : le projet publie le RMSE et le score NASA, asymétrique ([README](../../README.md)). **Données** : NASA C-MAPSS, FD001 à FD004, **simulées** ; aucun résultat ne vaut pour de vrais moteurs.

**Solution livrée.** Une chaîne Python (préparation, 7 modèles, évaluation) et une application locale Streamlit à quatre pages : tester un moteur vol par vol avec alerte et journal, comparer les modèles, explorer les signaux, expliquer une prédiction. Modèle retenu : ensemble de 5 LSTM, RMSE test 11,16 (FD001), 22,38 (FD002), 13,30 (FD003), 23,75 (FD004) ; une prédiction « toujours la moyenne » donne 43,07 sur FD001.

**Périmètre livré.** [Matrice](../recette/matrice_conformite.md) au commit `86e2b5c`, 354 tests réussis : 55 exigences satisfaites, 16 partiellement, 8 non satisfaites, 1 non testée, sur 80 ; strict 69 % (périmètre initial) et 74 % (hors bonus), indicatif 79 % et 84 %. « Hors bonus » est le seul périmètre calculé en plus de l'initial ; l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), qui le propose, n'est pas validée.

| Élément | Statut |
|---|---|
| Préparation, 7 modèles, évaluation (écarts au protocole : §5), application à 4 pages avec ligne de statut, journal | <span class="st-livre">livré</span> |
| Intervalle autour de la RUL, influence des capteurs (arbres seulement) | <span class="st-partiel">partiel</span> |
| Authentification et rôles, API, base de données, Docker Compose, MLflow, Transformer | <span class="st-non-livre">non livré</span> (ADR-0010 proposée) ; séquences conservées (DO-03) : non livré, aucune décision écrite |

## 2. Prise en main : une seule commande d'installation

Depuis la racine, Python 3.13. Durées mesurées dans l'environnement neuf de `a3bb43b` (agent, Mac, machine chargée par d'autres tâches), sauf mention.

| N° | Commande | Résultat attendu | Durée |
|---|---|---|---|
| 1 | `python -m venv .venv`, activer, **`pip install -r requirements-lock.txt`** (versions figées ; `requirements.txt` n'est que la liste lisible). Sous Linux : `pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-lock.txt`, comme `.github/workflows/tests.yml`. Puis `pre-commit install` (outils figés dans le lock) | environnement prêt | 62 s ; **1,5 Go** (macOS arm64) ; Linux : taille non mesurée |
| 2 | `python -m pytest` | **268 réussis, 86 sautés** sur une copie sans artefact (un test sauté nomme la commande à lancer) ; 279 et 75 sous Linux | 47 s (181 + 67 à `a3bb43b`) ; 97 s sous Linux (journal du run) |
| 3 | `python scripts/preparer_demo.py` | modèles à arbres, prédictions des réseaux, artefacts | **14 min 2 s** |
| 4 | `LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py` | validation croisée des arbres | **7 min 0 s** |
| 5 | idem avec `--complements` | erreur d'entraînement, découpages neufs | **32 min 23 s** |
| 6 | `python -m pytest` | **354 réussis, 0 sauté** (248 à `a3bb43b`) | 201 s (matrice) |
| 7 | `streamlit run app/tableau_de_bord.py` | application sur le port par défaut | non chronométré |
| 8 | `python scripts/rejouer_pour_le_jury.py` | rejoue les chiffres de test de FD001 et la latence : « Aucun écart » | « Aucun écart » dans l'environnement neuf ([STATUS](../STATUS.md)) ; 5,7 à 7,1 s observés le 2026-12-08 par l'agent, non versionnés |

Les commandes 3 à 5 prennent ensemble 53 min 25 s. L'application n'a besoin que de la commande 3. Sous Windows : `set LOKY_MAX_CPU_COUNT=4`. Sans la commande 3, `rejouer_pour_le_jury.py` s'arrête en nommant `preparer_demo.py`. **Non essayé** : Windows ; la préparation complète sous Linux (l'intégration continue publie les prédictions des réseaux depuis les poids, lance pytest, puis dans un second job régénère les arbres de FD001 et rejoue l'ensemble LSTM) ; un navigateur réel ; tout humain. L'état courant (`HEAD`) n'a pas rejoué les commandes 3 à 5 : seuls les tests et la commande 8 l'ont été. **À défaut d'essai par un membre** (à faire par l'équipe, non essayé) : prise en main en direct devant le jury, `git clone`, commande 1 (62 s), commande 2 (47 s), puis commande 8 sur une copie déjà préparée (la commande 3 dure 14 min 2 s).

## 3. Points d'entrée

| Je veux... | Je lis ou je lance | Contenu |
|---|---|---|
| comprendre le parcours | `notebooks/evolution.ipynb`, `02_choix_du_modele.ipynb`, `notebooks/resultats/FD00X.ipynb` | décisions sur FD001, résultats par sous-jeu |
| voir l'application | `app/tableau_de_bord.py`, `app/vues/` | 4 pages : prediction_en_direct, comparaison, exploration, influence |
| suivre une prédiction | `src/inference.py`, `src/features.py`, `src/preprocessing.py` | seuls les cycles 1 à t sont lus |
| lire les règles | `src/alertes.py`, `src/intervalle.py`, `src/explicabilite.py`, `src/journal.py` | alerte, intervalle, contributions, traces |
| refaire un résultat | `scripts/` : `preparer_demo.py`, `generer_predictions_arbres.py`, `publier_reseaux_04h.py`, `calibrer_intervalles.py`, `mesurer_performances.py`, `mesurer_robustesse.py`, `mesurer_incertitude.py` | un script par recette |
| savoir pourquoi | `docs/decisions/` (ADR 0001 à 0011), [STATUS](../STATUS.md), `docs/protocole_evaluation.md` | décisions, journal daté |
| vérifier la conformité | `docs/exigences/exigences.csv`, [matrice](../recette/matrice_conformite.md) | 80 exigences, preuve de chacune |

**Schémas.** Fichiers de prédictions : docstring de `src/contrat_predictions.py`. Événements du journal : `CHAMPS_OBLIGATOIRES` de `src/journal.py`. Données brutes : `data/readme.txt`. Anciens notebooks (01 à 05) : tag git `v1-avant-reorganisation`.

## 4. Dépendances et prérequis

Versions figées dans [requirements-lock.txt](../../requirements-lock.txt) : Python 3.13.9, numpy 2.5.3, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, torch 2.15.0, optuna 5.0.0, streamlit 1.66.1, plotly 7.1.0, joblib 1.6.0, pytest 9.2.0, pre-commit 4.7.0, nbstripout 0.9.1 (le hook tourne dans son propre environnement, à la révision 0.8.1). Les dépendances indirectes ne sont pas figées. Aucun GPU ; aucun compte, clé ni secret. Disque : environnement 1,5 Go, `data/` 43 Mo, `models/04h/` (40 poids versionnés) 7,1 Mo, 16 modèles à arbres générés 231 Mo, `sorties/` 44 Mo ; prévoir 3 Go. Mémoire après chargement des modèles (processus de mesure) : 1,06 Go (FD001) à 1,93 Go (FD002) ([mesures](../resultats/mesures/README.md)).

## 5. Limites connues et domaine de validité (mesurées)

| Limite | Fait mesuré | Source |
|---|---|---|
| Suivi supposé complet depuis la mise en service | suivi commencé 100 cycles après le début de vie, ensemble LSTM, mêmes moteurs : RMSE 6,09 à 18,04 (FD001, 56 moteurs), 8,44 à 30,07 (FD002, 134), 9,52 à 26,10 (FD003, 60), 16,88 à 33,02 (FD004, 151) ; alertes manquées de FD004 : 4 à 22 | [robustesse](../resultats/robustesse/README.md) |
| Capteur figé 30 cycles (sensor_11) | ensemble LSTM : RMSE +3,1 (FD001), +4,9 (FD003) ; FD002 et FD004 : RMSE 74,9 et 78,3 contre 22,4 et 23,8, mais la valeur figée vient d'un autre régime dans 82 % des cycles | idem |
| Bruit d'un écart-type | FD001 : +0,5 (sensor_11) ; FD002 : 120 moteurs sur 259 refusés à l'import (l'écart-type global de six régimes dépasse celui d'un régime) ; niveaux non comparables entre sous-jeux | idem |
| Intervalle sous sa cible de 90 % | couverture test, arbres 66,5 à 84 % : 86 à 93 % des moteurs à vraie RUL ≤ 125, 12 à 33 % au-dessus ; enveloppe LSTM (non calibrée) 19 à 48 % (22 à 61 % sous le plafond) | [intervalles](../resultats/intervalles/README.md) |
| Écarts entre modèles souvent non concluants | bootstrap sur les moteurs : FD001 ensemble contre XGBoost −1,62 [−3,47 ; +0,15] ; ensemble meilleur sur FD002 (−1,22 [−2,02 ; −0,44]) et FD004 (−0,92 [−1,72 ; −0,21]) ; FD003 XGBoost meilleur dans 92 % des tirages, non concluant. Autre méthode que les tests de Wilcoxon corrigés du notebook (aucun écart significatif) | [incertitude](../resultats/incertitude/README.md) |
| XGBoost dépend de la plateforme | FD001 : 12,73 (machine de Matisse), 12,78 (Mac arm64), 12,44 (Linux x86_64) ; prédictions différentes sur les 13 096 lignes, jusqu'à 10,6 cycles ; cause non établie (hypothèse : sous-échantillonnage). Tolérance de l'ADR-0009 infirmée, remplacée par une référence par plateforme (ADR-0011) | [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md) |
| Modèle retenu pas partout le meilleur | FD003 : XGBoost 11,78 contre 13,30 ; FD004 : un seul LSTM 23,03 contre 23,75 | [README](../../README.md) |
| Latence d'une seule machine | pire p95 27,2 ms (CNN 1D, FD003) pour 200 ms visés ; étendue entre 3 séries 0,06 à 2,44 ms ; premier chargement 0,88 à 1,52 s ; aucun utilisateur simultané | [mesures](../resultats/mesures/README.md) |
| Données simulées ; services non livrés ; influence limitée aux arbres | C-MAPSS seulement ; authentification, API, base, Docker, MLflow, Transformer ; XGBoost et LightGBM (CO-25) | [matrice](../recette/matrice_conformite.md) |
| Écarts au protocole | k fixé d'après le plus court moteur de test (EX-10) ; min-max et régimes appris avant la découpe des plis (EX-03) ; seuil de 30 non validé ; courbe d'apprentissage des réseaux absente (EX-13) | [matrice](../recette/matrice_conformite.md) |
| Corruption silencieuse d'un `.pt` non détectée | un fichier de poids illisible rend le modèle indisponible avec son nom ; des octets altérés au milieu passent | `tests/test_pannes.py` |
| Fichiers importés | FD001 sous FD003 non distingué ; moins de 10 cycles sous six régimes non détecté ; colonnes constantes : avertissement, pas de refus | [fiche 314](314_scenarios_de_demonstration.md) |

**Codé en dur** : seuil d'alerte de 30 cycles (`src/alertes.py`, hypothèse de travail), plafond de RUL 125, réglages des réseaux et longueur de fenêtre par sous-jeu (20, 20, 25, 30) dans `CONFIGS_RESEAUX_RETENUES` (`src/optimisation_reseaux.py` ; 30 par défaut dans `src/deep_learning.py`), chiffres attendus (`ATTENDU_FD001_FINAL`, `scripts/generer_predictions_arbres.py`), marge de 50 % sur la plage des entrées (`src/inference.py`), graines 42 à 46. **Fragile** : un moteur de 1 ou 8 cycles est prédit sans erreur mais autour de 125, pas une estimation fiable.

## 6. Précautions

- **Le jeu de test sert à mesurer, jamais à régler** ([protocole](../protocole_evaluation.md)).
- **Dossier synchronisé par iCloud (Bureau macOS) : Python peut se figer.** Cloner ailleurs. Sur la machine d'origine, `.venv` et `sorties` sont des liens vers des dossiers `.nosync`.
- **PyTorch et XGBoost dans le même processus** : leurs OpenMP peuvent se bloquer. Garder `OMP_NUM_THREADS=1` (réglé par `app/tableau_de_bord.py`), importer xgboost avant torch, laisser `preparer_demo.py` lancer un sous-processus par étape.
- Ne pas lancer `scripts/entrainer_deep_learning.py` sans le vouloir : il réentraîne les réseaux (long). Ne pas supprimer le tag `v1-avant-reorganisation` ; ne jamais contrôler XGBoost par égalité stricte. Un `.joblib` illisible est réentraîné et réécrit dans `models/`, avec un avertissement.

## 7. Modifier en direct (jury) et dette de maintenance

| Demande | Fichier et ligne | Ce qui réagit (copie sans artefact, essai du 2026-12-08 ; avec les artefacts : non essayé) |
|---|---|---|
| Seuil d'alerte par défaut | `src/alertes.py:15` ; deux scripts gardent 30 en dur : `scripts/generer_predictions_arbres.py:164`, `scripts/entrainer_deep_learning.py:128` | seuil à 25 : 1 test échoue, `test_seuil_par_defaut_est_30_cycles` ; le curseur de la page ne demande aucun code |
| Niveau de l'intervalle | `src/intervalle.py:48`, puis `python scripts/calibrer_intervalles.py` (183 s) | niveau à 0,8 : `test_fichiers_versionnes_coherents` échoue (`tests/test_intervalle.py:125`) tant que les fichiers ne sont pas recalibrés |
| Ajouter un modèle | `src/contrat_predictions.py:68`, `src/inference.py:97` ou `:124` et `:225`, `src/explicabilite.py:44`, `app/figures.py:23`, `src/figures_resultats.py:37`, `scripts/generer_predictions_arbres.py:104`, `app/vues/prediction_en_direct.py:36`, `tests/test_evaluation_sous_jeu.py:193` | neuf endroits à tenir d'accord (:97 ou :124 est un choix) ; échecs non rejoués |

**Dette.** Fichiers longs (`wc -l`) : `src/inference.py` 2 536, `scripts/entrainer_deep_learning.py` 2 162, `src/deep_learning.py` 1 811, `src/evaluation_sous_jeu.py` 1 697. `PLAFOND_RUL = 125` défini dans 7 fichiers ; `SOUS_JEUX` dans 8 fichiers Python au commit `2236a65` (un script ajouté depuis en définit un de plus) et un script shell ; les graines `[1000, 1001, 1002]` dans 3. `src` charge un script : `src/inference.py:533` exécute `scripts/generer_predictions_arbres.py` (importlib), et `src/evaluation_sous_jeu.py:51` importe `src/inference.py` (donc PyTorch). Deux chaînes de préparation (`src/features.py`, `src/sous_jeux.py`), `COULEURS_MODELES` défini deux fois. 5 fichiers (`scripts/entrainer_deep_learning.py`, `scripts/sauvegarder_poids_04h.py`, `src/config_modele.py`, `src/features.py`, `src/preprocessing.py`) nomment un notebook `.ipynb` supprimé, d'autres renvoient aux anciens numéros (« notebook 05 », « 04h ») ; la structure d'`AGENTS.md` ne cite ni `app/`, ni `scripts/`, ni `tests/`. Le code et la documentation ont été écrits en grande partie avec Claude Code et relus par des agents ; aucune relecture par un membre de l'équipe n'est enregistrée, et trois membres n'ont aucun commit.

## 8. Évolutions recommandées, par priorité

Recommandations de la rédaction (agent), à valider par l'équipe. Efforts estimés, non mesurés.

| P | Évolution | Pourquoi | Effort | Risque |
|---|---|---|---|---|
| 1 | Un membre suit ce kit depuis `git clone` (Windows ou son PC), chronomètre, note les blocages | aucun humain n'a essayé | faible | révèle des étapes cassées |
| 2 | Valider ou rejeter les ADR-0009, 0010, 0011 ; étudier la cause de l'écart XGBoost entre machines | trois décisions « Proposée » ; référence non fixée | faible | aucun |
| 3 | Entraîner et valider avec des historiques tronqués ; revoir la variable « écart à l'état initial » | RMSE multiplié par 2 à 3,6 sans les 100 premiers cycles (robustesse) | élevé | à valider sans toucher au test |
| 4 | Calibrer l'intervalle sur le dernier cycle de moteurs tronqués de validation ; donner un intervalle calibré à l'ensemble LSTM | couverture 19 à 84 % (arbres 66,5 à 84 %, enveloppe LSTM 19 à 48 %) pour 90 % visés | moyen | change des chiffres publiés |
| 5 | Fermer EX-10 et EX-03 : k fondé sur l'entraînement seul, min-max et régimes appris par pli | la règle « le test ne sert pas à choisir » est partielle | moyen | change des chiffres |
| 6 | Intégration continue : lancer `preparer_demo.py` (durée à mesurer) pour que les 75 tests sautés tournent | l'intégration ne couvre pas les tests d'intégration | moyen | durée de la CI |
| 7 | Regrouper les constantes ; sortir de `scripts/` ce que `src/` importe ; découper les 4 fichiers longs ; courbe d'apprentissage et classification des réseaux (EX-13) | maintenance, protocole incomplet | moyen | régressions : 354 tests protègent |
| 8 | Plateforme : schéma entité-association, puis API, base, Docker, authentification ; Transformer en option | services promis non livrés | élevé | périmètre |

## 9. Les cinq choses à savoir avant de toucher à quoi que ce soit

1. **Un clone ne contient ni modèles à arbres ni `sorties/`.** Seuls les 40 poids des réseaux sont versionnés. Lancer d'abord `python scripts/preparer_demo.py` (14 min) ; sans lui, 86 tests se sautent (268 réussis).
2. **Le jeu de test ne sert qu'à mesurer.** Tout réglage choisi avec lui invalide les résultats ; deux écarts sont écrits dans la matrice (EX-10).
3. **XGBoost n'est pas identique d'une machine à l'autre** (12,73 ; 12,78 ; 12,44 sur FD001). Ne jamais contrôler par égalité stricte ; `rejouer_pour_le_jury.py` compare à la référence de la plateforme.
4. **`tests/test_anti_triche.py` prouve qu'aucune prédiction ne lit les vols futurs.** C'est la preuve centrale de l'application ; ne pas le casser.
5. **Ce qui n'est pas livré n'existe pas dans le code** : authentification, API, base, Docker, MLflow, Transformer, séquences conservées (DO-03). La liste (8 non satisfaites : SE-01, SE-02, DO-03, CO-19, EX-19, EX-20, EX-21, EX-24) est dans la [matrice](../recette/matrice_conformite.md).
