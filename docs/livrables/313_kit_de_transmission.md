---
numero: 313
titre: Kit de transmission finalisé
pages_max: 4
date_redaction: 2026-12-08
orientation: portrait
---

<div class="note"><strong>À lire d'abord.</strong> Ce kit décrit ce qui existe au 2026-12-08, pas ce qui était prévu. La prise en main n'a été essayée que sur la machine d'origine (Apple M5 Pro, macOS arm64, Python 3.13.9), à partir d'une copie sans artefact de l'état <code>c77bf83</code>, antérieur au code livré. Sur une machine Linux neuve (intégration continue GitHub, 2026-12-08, commit <code>537a519</code>, run 48139892410), <code>pip install -r requirements-lock.txt</code> puis <code>pytest</code> donnent 181 réussis et 67 sautés en 32 s. Sur cette machine, la régénération des arbres de FD001 échoue : XGBoost donne 12,44 contre 12,73 de référence, hors de la tolérance de 0,10 de l'ADR-0009. Aucun tiers et aucune machine Windows n'ont essayé la prise en main. Le README du dépôt complète ce kit : <a href="../../README.md">README.md</a>.</div>

## 1. Présentation synthétique

**Problème.** Estimer la RUL (Remaining Useful Life, durée de vie restante en cycles de vol) de chaque moteur d'avion à partir de 21 capteurs. Se tromper ne coûte pas pareil : sous-estimer provoque une maintenance trop tôt, surestimer risque une panne en vol. Le projet publie donc le RMSE et le score NASA, asymétrique ([README](../../README.md)).

**Données.** NASA C-MAPSS, quatre sous-jeux FD001 à FD004, **simulées** : aucun résultat ne vaut pour de vrais moteurs.

**Solution livrée.** Une chaîne Python (préparation, 7 modèles, évaluation) et une application locale Streamlit à quatre pages : tester un moteur vol par vol avec alerte et journal, comparer les modèles, explorer les signaux, expliquer une prédiction. Le modèle retenu est un ensemble de 5 LSTM : RMSE test 11,16 (FD001), 22,38 (FD002), 13,30 (FD003), 23,75 (FD004) ; une prédiction « toujours la moyenne » donne 43,07 sur FD001 ([README](../../README.md), tableau des résultats).

**Périmètre réellement livré.** Matrice de conformité au commit `121f712` : 51 exigences satisfaites, 19 partiellement, 8 non satisfaites, 2 non testées, sur 80 ([matrice](../recette/matrice_conformite.md)).

| Élément | Statut |
|---|---|
| Préparation, 7 modèles, évaluation, application locale à 4 pages, journal des événements | <span class="st-livre">livré</span> |
| Intervalle autour de la RUL, influence des capteurs (arbres seulement) | <span class="st-partiel">partiel</span> |
| Authentification et rôles, API, base de données, Docker Compose, MLflow, Transformer | <span class="st-non-livre">non livré</span> |

Les services non livrés le sont par décision proposée, pas encore validée par l'équipe : [ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md).

## 2. Prise en main

Depuis la racine du dépôt, Python 3.13. Les durées viennent du [README](../../README.md) et de [STATUS](../STATUS.md) (copie de l'état committé `c77bf83` sans artefact, un Mac arm64). Cet état précède la séparation entraînement / test (commit `6410380`), qui modifie la préparation et la génération des arbres. Depuis, la préparation complète n'a pas été rejouée sur une copie neuve ; seuls pytest (lignes 2 et 6) et `rejouer_pour_le_jury.py` (ligne 8) l'ont été. Les lignes 2 et 8 ont été rejouées le 2026-12-08 (la 8 quatre fois).

| N° | Commande | Résultat attendu | Durée |
|---|---|---|---|
| 1 | `python -m venv .venv`, activer, puis `pip install -r requirements-lock.txt` | environnement prêt (1,3 Go mesuré) | non chronométrée |
| 2 | `python -m pytest` | **181 réussis, 67 sautés** ; un test sauté nomme la commande à lancer | 20 s (README) ; 27,8 s rejoué sur l'archive de HEAD |
| 3 | `python scripts/preparer_demo.py` | modèles à arbres, prédictions des réseaux, artefacts de la démo | 21 min 39 s |
| 4 | `LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py` | validation croisée des arbres | 8 min 13 s |
| 5 | idem avec `--complements` | erreur d'entraînement, découpages neufs | 28 min 56 s |
| 6 | `python -m pytest` | **248 réussis, 0 sauté** | 176 s |
| 7 | `streamlit run app/tableau_de_bord.py` | application sur le port Streamlit par défaut | démarrage non chronométré |
| 8 | `python scripts/rejouer_pour_le_jury.py` | rejoue les chiffres de test de FD001 et une mesure de latence | 9,5 à 12,1 s (5 essais ; le README annonce moins de 10 s) |

L'application n'a besoin que de la commande 3 (aucune lecture de `sorties/resultats/` dans `app/`) ; les commandes 4 et 5 alimentent les tests et les notebooks de résultats. Ensemble, les commandes 3 à 5 prennent environ une heure. Sous Windows, remplacer la variable par `set LOKY_MAX_CPU_COUNT=4`. Sans la commande 3, `rejouer_pour_le_jury.py` s'arrête en nommant `preparer_demo.py` (observé sur la copie neuve).

**Non essayé** : Windows, la préparation complète sous Linux (elle s'arrête aux arbres), un navigateur réel pour ce kit (les scénarios de la [fiche 314](314_scenarios_de_demonstration.md) ont été joués sans serveur, avec `streamlit.testing`), et toute prise en main par une personne extérieure à l'équipe.

## 3. Points d'entrée

| Je veux... | Je lis ou je lance | Contenu |
|---|---|---|
| comprendre le parcours | `notebooks/evolution.ipynb`, `02_choix_du_modele.ipynb`, puis `notebooks/resultats/FD00X.ipynb` | décisions prises sur FD001, résultats par sous-jeu |
| voir l'application | `app/tableau_de_bord.py`, pages dans `app/vues/` | 4 pages : prediction_en_direct, comparaison, exploration, influence |
| suivre une prédiction | `src/inference.py` (chargement, prédiction au cycle t), `src/features.py`, `src/preprocessing.py` | seuls les cycles 1 à t sont lus |
| lire les règles | `src/alertes.py`, `src/intervalle.py`, `src/explicabilite.py`, `src/journal.py` | alerte, intervalle, contributions, traces |
| refaire un résultat | `scripts/` : `preparer_demo.py`, `generer_predictions_arbres.py`, `publier_reseaux_04h.py`, `calibrer_intervalles.py`, `mesurer_performances.py` | un script par recette, docstring en tête |
| savoir pourquoi | `docs/decisions/` (ADR 0001 à 0010), `docs/STATUS.md`, `docs/protocole_evaluation.md` | décisions, journal daté |
| vérifier la conformité | `docs/exigences/exigences.csv`, `docs/recette/matrice_conformite.md` | 80 exigences, preuve de chacune |

<div class="flux"><div class="boite"><strong>data/</strong>fichiers C-MAPSS</div><div class="fleche"></div><div class="boite"><strong>src/preprocessing, features</strong>préparation</div><div class="fleche"></div><div class="boite"><strong>7 modèles</strong>arbres, LSTM, CNN 1D</div><div class="fleche"></div><div class="boite"><strong>sorties/predictions</strong>fichiers au format du contrat</div><div class="fleche"></div><div class="boite"><strong>app/</strong>application Streamlit, journal</div></div>

**Schémas.** Fichiers de prédictions (colonnes et métadonnées) : docstring de `src/contrat_predictions.py`. Événements du journal : `CHAMPS_OBLIGATOIRES` dans `src/journal.py`. Format des données brutes : `data/readme.txt`. Exigences : [docs/exigences/README.md](../exigences/README.md). Intervalles et mesures : fichiers JSON de `docs/resultats/intervalles/` et `docs/resultats/mesures/`. Les anciens notebooks (01 à 05) sont au tag git `v1-avant-reorganisation`.

## 4. Dépendances et prérequis

Versions exactes des paquets importés par le code, relevées le 2026-12-08 ([requirements-lock.txt](../../requirements-lock.txt)) : Python 3.13.9, numpy 2.5.3, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, torch 2.15.0, optuna 5.0.0, streamlit 1.66.1, plotly 7.1.0, joblib 1.6.0, pytest 9.2.0 (et matplotlib, cloudpickle, nbformat, nbconvert, ipython, ipykernel). Les dépendances indirectes ne sont pas figées.

- **Outils** : Python 3.13, git. Aucun GPU requis : calcul sur CPU par défaut, un cœur dans l'application.
- **Espace disque mesuré** : environnement 1,3 Go (dont torch 593 Mo), `data/` 43 Mo, `models/04h/` (40 fichiers de poids versionnés) 7,1 Mo, artefacts générés : 16 modèles à arbres 231 Mo et `sorties/` 44 Mo. Recommandation : 3 Go de libres.
- **Mémoire** : 1,07 Go (FD001) à 1,92 Go (FD002) pour le processus de l'application ([mesures](../resultats/mesures/README.md)).
- **Aucun compte, aucune clé, aucun secret** : le code n'en lit pas. Le réseau ne sert qu'à cloner et à installer.

## 5. Limites connues

| Limite | Fait mesuré | Source |
|---|---|---|
| Intervalle sous sa cible de 90 % | couverture sur le test : arbres 67 à 84 %, ensemble LSTM (dispersion non calibrée) 19 à 48 % | [intervalles](../resultats/intervalles/README.md) |
| XGBoost dépend de la machine | FD001 : 12,73 sur la machine de Matisse, 12,78 sur le Mac arm64, 12,44 sous Linux ; tolérance 0,10 de RMSE (ADR-0009, proposée) | [ADR-0009](../decisions/0009-tolerance-xgboost-et-environnement-fige.md) |
| Le modèle retenu n'est pas partout le meilleur | FD003 : XGBoost 11,78 contre 13,30 ; FD004 : un seul LSTM 23,03 contre 23,75 | [README](../../README.md) |
| Données simulées | C-MAPSS seulement ; aucune donnée réelle | [README](../../README.md) |
| Services non livrés | authentification, rôles, API, base, Docker, MLflow, Transformer | [matrice](../recette/matrice_conformite.md) |
| Influence des capteurs partielle | XGBoost et LightGBM seulement, pas l'ensemble LSTM retenu | [matrice](../recette/matrice_conformite.md) (CO-25) |
| Le test ne sert pas à régler : deux écarts | valeurs de k fixées d'après le plus court moteur de test ; notebooks qui chargent le test | [matrice](../recette/matrice_conformite.md) (EX-10) |
| Validation croisée avec fuite | min-max et régimes appris sur tout l'entraînement avant la découpe en plis | [matrice](../recette/matrice_conformite.md) (EX-03) |
| Alertes manquées | seuil de 30 non validé ; LSTM retenu : 5 alertes manquées sur FD004, 1 sur FD003 (test) | [matrice](../recette/matrice_conformite.md) (IH-07) |
| Latences d'une seule machine | mesurées sur un Mac, charge moyenne 34 sur 15 cœurs, sans utilisateurs simultanés | [STATUS](../STATUS.md) |
| Lecture automatique non testée | le minuteur de Lecture n'existe pas sous `AppTest` ; rendu sur vidéoprojecteur non vérifié | [matrice](../recette/matrice_conformite.md) (IH-03) |
| Recette des arbres cassée sous Linux | intégration continue (commit `537a519`, run 48139892410) : tests réussis, régénération XGBoost FD001 en échec (12,44, écart -0,29 pour une tolérance de 0,10) | `.github/workflows/tests.yml` |

**Codé en dur** : seuil d'alerte de 30 cycles (hypothèse de travail, `src/alertes.py`), plafond de RUL 125, réglages des réseaux (`CONFIGS_RESEAUX_RETENUES` dans `src/optimisation_reseaux.py`), chiffres attendus (`ATTENDU_FD001_FINAL` dans `scripts/generer_predictions_arbres.py`), marge de 50 % sur la plage des entrées (`src/inference.py`), fenêtre de 30 cycles (`src/deep_learning.py`), graines 42 à 46.

**Fragile** : un moteur de 1 ou de 8 cycles est prédit sans erreur, mais autour de 125 (125,3 et 125,2 observés pour XGBoost sur le moteur 34 de FD001 tronqué) : ce n'est pas une estimation fiable. Les ADR-0009 et 0010 restent « Proposée » : aucun membre de l'équipe ne les a validées.

## 6. Précautions particulières

- **Ne rien régler sur le jeu de test.** Il sert à mesurer une fois, jamais à choisir un réglage, une variable ou un seuil ([protocole](../protocole_evaluation.md)).
- **Dossier synchronisé par iCloud (Bureau macOS) : Python peut se figer.** Cloner ailleurs. Sur la machine d'origine, `.venv` et `sorties` sont des liens vers des dossiers `.nosync`, non versionnés.
- **PyTorch et XGBoost dans le même processus** : leurs bibliothèques OpenMP peuvent se bloquer (constaté le 2026-11-04). Garder `OMP_NUM_THREADS=1` (réglé par `app/tableau_de_bord.py`), importer xgboost avant torch (`src/inference.py`), et laisser `preparer_demo.py` lancer un sous-processus par étape.
- **Ne pas lancer `scripts/entrainer_deep_learning.py` sans le vouloir** : il réentraîne les réseaux (long) et écrit `models/<SOUS_JEU>__<réseau>.pt`. Les poids que publie la démo sont ceux, versionnés, de `models/04h/` ; la préparation ne réentraîne rien.
- Ne pas supprimer le tag `v1-avant-reorganisation` ; ne pas remplacer le contrôle de XGBoost par une égalité stricte.

## 7. Difficultés de maintenance

- **Fichiers longs** (lignes, `wc -l`, 2026-12-08) : `src/inference.py` 2 273, `scripts/entrainer_deep_learning.py` 2 162, `src/deep_learning.py` 1 810, `src/evaluation_sous_jeu.py` 1 697.
- **Constantes dupliquées** : `PLAFOND_RUL = 125` défini dans 7 fichiers de `src/` et `scripts/` ; la liste `SOUS_JEUX` dans 7 ; les graines `[1000, 1001, 1002]` dans 3 ; la tolérance 1e-4 des tests recopiée dans `tests/test_evaluation_sous_jeu.py`. Changer le plafond demande de tous les retrouver.
- **`src` charge un script** : `src/inference.py` importe `scripts/generer_predictions_arbres.py` par `importlib`. Déplacer ou renommer ce script casse l'inférence.
- **Documentation en retard** : 24 fichiers de `src/`, `scripts/`, `tests/` et `app/` citent des notebooks supprimés ; la section « Structure du repo » d'`AGENTS.md` ne cite ni `app/`, ni `scripts/`, ni `tests/`, et sa section « État actuel » écrit que le benchmark 18,97 n'est « pas encore battu sur le test », alors que le modèle retenu fait 11,16.
- Le code et la documentation ont été écrits en grande partie avec Claude Code, et relus par des agents ; aucune relecture par un membre de l'équipe n'est enregistrée.

## 8. Évolutions recommandées, par priorité

Recommandations de la rédaction, à valider par l'équipe. Efforts estimés, non mesurés.

| P | Évolution | Pourquoi | Effort | Risque |
|---|---|---|---|---|
| 1 | Trancher la référence ou la tolérance de XGBoost (ADR-0009) après l'échec sous Linux ; faire essayer la prise en main sous Windows et par un tiers | la recette s'arrête aux arbres sous Linux ; aucun tiers n'a essayé | faible | révèle des étapes cassées |
| 2 | Faire valider ou rejeter par l'équipe les ADR-0009 et 0010 | deux décisions restent « Proposée » | faible | aucun |
| 3 | Fermer EX-10 et EX-03 : charger le test après le choix des réglages, apprendre min-max et régimes dans chaque pli | la règle « le test ne sert pas à choisir » n'est que partielle | moyen | change des chiffres publiés |
| 4 | Améliorer la couverture des intervalles (mesurée sous 90 %), sans régler sur le test | l'intervalle sous-estime l'incertitude | moyen | à valider sur la validation croisée |
| 5 | Regrouper les constantes dans un module ; sortir de `scripts/` ce que `src/` importe ; découper les 4 fichiers longs | maintenance | moyen | régressions : la suite de 248 tests protège |
| 6 | Courbe d'apprentissage et métriques de classification des réseaux (EX-13) | protocole d'évaluation incomplet pour les réseaux | moyen | calcul long |
| 7 | Plateforme : schéma entité-association, puis API, base, Docker, authentification ; Transformer en option | services promis non livrés | élevé | périmètre |

## 9. Informations prioritaires : les cinq choses à savoir avant de toucher à quoi que ce soit

1. **Un clone ne contient ni modèles à arbres ni `sorties/`.** Seuls les 40 fichiers de poids des réseaux sont versionnés. Lancer d'abord `python scripts/preparer_demo.py` (environ 22 min) ; sans les commandes 3 à 5, 67 tests se sautent (181 réussis).
2. **Le jeu de test ne sert qu'à mesurer.** Tout réglage choisi avec lui invalide les résultats ; deux écarts sont déjà écrits dans la matrice (EX-10).
3. **XGBoost n'est pas identique d'une machine à l'autre** (12,73 Matisse, 12,78 Mac arm64, 12,44 Linux sur FD001). La tolérance de l'ADR-0009 (0,10) ne couvre pas Linux : sur cette machine, `preparer_demo.py` s'arrête aux arbres. Ne jamais contrôler par égalité stricte.
4. **`tests/test_anti_triche.py` prouve qu'aucune prédiction ne lit les vols futurs.** Ne pas le casser : c'est la preuve centrale de l'application.
5. **Ce qui n'est pas livré n'existe pas dans le code** : authentification, API, base, Docker, MLflow, Transformer. Ne pas le chercher ; la liste est dans la [matrice](../recette/matrice_conformite.md).
