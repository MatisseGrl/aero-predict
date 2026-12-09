---
numero: 313
titre: Kit de transmission finalisé
pages_max: 4
date_redaction: 2026-12-09
orientation: portrait
---

<div class="note"><strong>À lire d'abord.</strong> Ce kit décrit ce qui existe au 2026-12-09 (commit <code>10ea5fc</code>). <strong>Aucun humain n'a suivi cette prise en main.</strong> Trois essais existent, tous faits par des machines : (1) un agent (Claude Code) a rejoué la recette depuis zéro dans un environnement neuf (copie propre de <code>a3bb43b</code>, <code>requirements-lock.txt</code>) sur le Mac d'origine (Apple M5 Pro, Python 3.13.9) : 248 tests réussis sans saut à la fin ([STATUS](../STATUS.md)) ; (2) l'intégration continue GitHub (Linux x86_64) rejoue l'installation et la suite à chaque pull request et à chaque poussée sur main : trois jobs verts au commit <code>10ea5fc</code> (run 48201405097), dont « image » (aussi vert au run 48198673518) qui construit l'image Docker et l'interroge ; (3) le 2026-12-09, un agent (Claude Code) a lancé <code>scripts/verifier_api.py</code> et la page « Estimer un nouveau moteur » sur une copie propre de <code>10ea5fc</code> : « OK ». Ni un membre, ni un tiers, ni Windows n'ont essayé. <code>docker compose up</code> n'a jamais été lancé. <strong>L'API n'est pas en ligne.</strong> Voir aussi le [README](../../README.md) et le [retour d'expérience](../retour_experience.md).</div>

## 1. Présentation synthétique

**Problème.** Estimer la RUL (Remaining Useful Life, durée de vie restante en cycles de vol) de chaque moteur d'avion à partir de 21 capteurs. Sous-estimer provoque une maintenance trop tôt, surestimer risque une panne en vol : le projet publie le RMSE et le score NASA, asymétrique ([README](../../README.md)). **Données** : NASA C-MAPSS, FD001 à FD004, **simulées** ; aucun résultat ne vaut pour de vrais moteurs.

**Solution livrée.** Une chaîne Python (préparation, 7 modèles, évaluation), une application locale Streamlit à cinq pages (tester un moteur vol par vol, comparer les modèles, explorer les signaux, expliquer une prédiction, **estimer un nouveau moteur**) et une **API FastAPI**. Modèle retenu quand le premier vol est connu : ensemble de 5 LSTM, RMSE test 11,16 (FD001), 22,38 (FD002), 13,30 (FD003), 23,75 (FD004) ; « toujours la moyenne » donne 43,07 sur FD001. Sinon : modèles « sans origine » (§3).

**Périmètre livré.** [Matrice](../recette/matrice_conformite.md) au commit `a90d41f`, 430 tests réussis : 57 exigences satisfaites, 16 partiellement, 6 non satisfaites, 1 non testée, sur 80 ; strict 71 % (périmètre initial) et 75 % (hors bonus), indicatif 81 % et 85 %. Les ADR-0010 (périmètre) et 0012 (API, sans origine, mise en ligne) sont **proposées, non validées**.

| Élément | Statut |
|--------------------|-----|
| Préparation, 7 modèles, évaluation (écarts au protocole : §6), application à 5 pages avec ligne de statut, journal | <span class="st-livre">livré</span> |
| API FastAPI et mode « sans origine » (EX-20, CO-31 satisfaites) | <span class="st-livre">livré</span> |
| Image Docker (construite et interrogée par l'intégration continue) ; `docker compose up` (EX-24) | <span class="st-partiel">partiel</span> : compose jamais lancé |
| Intervalle autour de la RUL, influence des capteurs (arbres seulement) | <span class="st-partiel">partiel</span> |
| Mise en ligne de l'API | <span class="st-non-livre">non livré</span> : hébergeur à décider |
| Authentification et rôles, base de données, MLflow, Transformer ; séquences conservées (DO-03) | <span class="st-non-livre">non livré</span> (ADR-0010 proposée ; DO-03 : aucune décision écrite) |

## 2. Prise en main : une seule commande d'installation

Depuis la racine, Python 3.13. Durées : environnement neuf de `a3bb43b` (agent, Mac, machine chargée), sauf mention.

| N° | Commande | Résultat attendu | Durée |
|-|----------|------|-----|
| 1 | `python -m venv .venv`, activer, **`pip install -r requirements-lock.txt`** (versions figées ; Linux : ajouter `--extra-index-url https://download.pytorch.org/whl/cpu`). Puis `pre-commit install` | environnement prêt | 62 s ; **1,5 Go** (macOS, mesuré avant l'ajout de FastAPI) |
| 2 | `python -m pytest` | **327 réussis, 102 sautés** sur une copie sans artefact (429 tests, comptés au commit `3623b40`, avant `a90d41f` ; un test sauté nomme la commande à lancer) | non remesurée (47 s à `a3bb43b`) |
| 3 | `python scripts/preparer_demo.py` | modèles à arbres, prédictions des réseaux, artefacts | **14 min 2 s** |
| 4 | `LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py` | validation croisée des arbres | **7 min 0 s** |
| 5 | idem avec `--complements` | erreur d'entraînement, découpages neufs | **32 min 23 s** |
| 6 | `python -m pytest` | **430 réussis, 0 sauté** | 220 s ([matrice](../recette/matrice_conformite.md)) |
| 7 | `streamlit run app/tableau_de_bord.py` | application, port par défaut | ouverture de la page 3,28 s sans navigateur ([mesures](../resultats/mesures/README.md)) |
| 8 | `python scripts/rejouer_pour_le_jury.py` | chiffres de test de FD001 et latence : « Aucun écart » | 6,49 à 6,83 s (3 rejeux, [mesures](../resultats/mesures/README.md)) |
| 9 | `uvicorn api.principal:app --port 8000`, puis `/docs` ; `python scripts/verifier_api.py` (lance l'API, l'interroge, l'arrête) | API locale ; « OK » | `verifier_api.py` : 3,3 s (agent, copie propre de `10ea5fc`, non archivé) |
| 10 | `docker compose up --build` | API sur le port 7860, interface sur le 8501 | **jamais lancé** (moteur Docker arrêté) |

Les commandes 3 à 5 prennent 53 min 25 s. Les pages 1 à 4 n'ont besoin que de la commande 3 ; la page « Estimer » et l'API en mode « sans origine » n'en ont pas besoin (les 8 modèles sans origine, 1,5 Mo, et les poids des réseaux sont versionnés). **Non essayé** : Windows (`set LOKY_MAX_CPU_COUNT=4`) ; la préparation complète sous Linux ; un navigateur réel ; `docker compose up` ; tout humain ; les commandes 3 à 5 à `HEAD`.

## 3. Utiliser l'API, la page Estimer et le mode « sans origine »

**API** ([`api/principal.py`](../../api/principal.py), [déploiement](../deploiement.md)). `GET /sante` (modèles présents, commit), `GET /modeles`, `POST /predire` (alias `/predict` ; JSON : `mesures` ou `texte`, `sous_jeu` FD001 à FD004 ou `auto`, `origine_connue`, `seuil_alerte`), `POST /predire/fichier`, `GET /moteurs-test/{sous_jeu}/{numero}` (`cycle_debut` simule un suivi tardif), `GET /docs` (exemple de corps qui marche). Mêmes refus que l'application. Ni authentification ni limitation de débit : ne pas l'ouvrir au public.

**Page « Estimer un nouveau moteur »** (`app/vues/estimer.py`). Un fichier d'un seul moteur (C-MAPSS ou CSV, 1 000 cycles au plus), un sous-jeu ou la détection automatique, une question : le premier vol est-il connu ? Case décochée par défaut.

**Quand utiliser le mode « sans origine » ?** Quand on ignore depuis quand le moteur est suivi (le fichier commence au cycle 143, par exemple). Les modèles actuels lisent le numéro de cycle et l'« écart à l'état initial » : ils supposent d'avoir vu le moteur neuf. Les modèles sans origine (XGBoost et LightGBM, [`src/sans_origine.py`](../../src/sans_origine.py)) ne lisent que la dernière valeur lissée et la pente de chaque capteur sur les 30 derniers vols ; la prédiction est identique à 1e-9 près si l'on renumérote les cycles ou retire le début de l'historique (test). Suivi en retard jusqu'à 100 cycles, mêmes moteurs : écart de RMSE d'au plus 0,116 contre 21,63 ([résultats](../resultats/sans_origine/README.md)). **Coût** quand le premier vol est connu : XGBoost sans origine 13,82 contre 12,78 (FD001), 25,88 contre 23,60 (FD002), 15,90 contre 11,78 (FD003), 27,23 contre 24,67 (FD004) : si le fichier commence au cycle 1 et que le premier vol est connu, cocher la case. **Limites** : arbres seulement, fenêtre de 30 au bord de la grille, pas d'hyperparamètres optimisés ; sous « auto », seuls FD003 et FD004 sont proposés ; moins de 10 cycles : détection ambiguë.

**Mise en ligne : non faite.** API prête, non mise en ligne à la date de rédaction, hébergeur à décider. Le Space Hugging Face prévu a été refusé à la création le 2026-12-09 : les Spaces Docker demandent désormais un abonnement PRO ([STATUS](../STATUS.md)). [`docs/deploiement.md`](../deploiement.md) donne les étapes et les choix à faire (compte, nom, public ou privé, licence), aucun n'est fait ; ce fichier vise un Space Hugging Face (refusé) et est en partie périmé (image construite par l'intégration continue, modèles sans origine versionnés) : à adapter ; aucune adresse publique n'existe.

## 4. Points d'entrée

| Je veux... | Je lis ou je lance | Contenu |
|---|----------|------|
| comprendre le parcours | `notebooks/evolution.ipynb`, `02_choix_du_modele.ipynb`, `resultats/FD00X.ipynb` | décisions sur FD001, résultats par sous-jeu |
| voir l'application ou l'API | `app/tableau_de_bord.py`, `app/vues/` (5 pages), `api/principal.py`, `Dockerfile`, `docker-compose.yml` | pages, routes, image |
| suivre une prédiction | `src/inference.py`, `src/features.py`, `src/preprocessing.py`, `src/sans_origine.py` | seuls les cycles 1 à t sont lus |
| lire les règles | `src/alertes.py`, `src/intervalle.py`, `src/explicabilite.py`, `src/journal.py` | alerte, intervalle, contributions, traces |
| refaire un résultat | `scripts/` : `preparer_demo.py`, `generer_predictions_arbres.py`, `publier_reseaux_04h.py`, `entrainer_sans_origine.py`, `mesurer_*.py` | un script par recette |
| savoir pourquoi, vérifier | `docs/decisions/` (ADR 0001 à 0012), [STATUS](../STATUS.md), `docs/protocole_evaluation.md`, [matrice](../recette/matrice_conformite.md) | décisions, journal daté, 80 exigences et preuves |

**Schémas.** Prédictions : `src/contrat_predictions.py`. Journal : `src/journal.py`. Données : `data/readme.txt`. Anciens notebooks : tag `v1-avant-reorganisation`.

## 5. Dépendances et prérequis

Versions figées dans [requirements-lock.txt](../../requirements-lock.txt) : Python 3.13.9, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, torch 2.15.0, streamlit 1.66.1, fastapi 0.165.2, uvicorn 0.54.0. Les dépendances indirectes ne sont pas figées. Aucun GPU, compte, clé ni secret. Disque : environnement 1,5 Go (avant FastAPI), `data/` 43 Mo, poids versionnés 7,1 Mo, modèles sans origine 1,5 Mo, 16 modèles à arbres générés 231 Mo, `sorties/` 44 Mo ; prévoir 3 Go. Mémoire après chargement : 1,06 Go (FD001) à 1,93 Go (FD002) ([mesures](../resultats/mesures/README.md)).

## 6. Limites connues et domaine de validité (mesurées)

| Limite | Fait mesuré | Source |
|----|------------|---|
| Suivi supposé complet depuis la mise en service (modèles « origine connue ») | suivi commencé 100 cycles après le début de vie, ensemble LSTM, mêmes moteurs : RMSE 6,09 à 18,04 (FD001, 56 moteurs), 8,44 à 30,07 (FD002, 134), 9,52 à 26,10 (FD003, 60), 16,88 à 33,02 (FD004, 151) ; alertes manquées de FD004 : 4 à 22. Le mode sans origine lève cette limite (§3) | [robustesse](../resultats/robustesse/README.md) |
| Capteur figé, bruit | sensor_11 figé 30 cycles : RMSE +3,1 (FD001), +4,9 (FD003). Bruit : FD002, 120 moteurs sur 259 refusés | idem |
| Intervalle sous sa cible de 90 % | couverture test, arbres 66,5 à 84 % (86 à 93 % des moteurs à vraie RUL ≤ 125, 12 à 33 % au-dessus) ; enveloppe LSTM non calibrée 19 à 48 % | [intervalles](../resultats/intervalles/README.md) |
| Écarts entre modèles souvent non concluants | bootstrap : FD001 ensemble contre XGBoost −1,62 [−3,47 ; +0,15] ; ensemble meilleur sur FD002 (−1,22 [−2,02 ; −0,44]) et FD004 (−0,92 [−1,72 ; −0,21]) ; FD003 XGBoost meilleur dans 92 % des tirages, non concluant (11,78 contre 13,30) | [incertitude](../resultats/incertitude/README.md) |
| XGBoost dépend de la plateforme | FD001 : 12,73 (machine de Matisse), 12,78 (Mac), 12,44 (Linux) ; jusqu'à 10,6 cycles d'écart par prédiction ; cause non établie ; référence par plateforme (ADR-0011, proposée) | [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md) |
| Latence d'une seule machine | pire p95 27,2 ms (CNN 1D, FD003) pour 200 ms visés ; aucun utilisateur simultané ; API non éprouvée sous charge | [mesures](../resultats/mesures/README.md) |
| Données simulées | C-MAPSS seulement ; influence limitée à XGBoost et LightGBM (CO-25) | [matrice](../recette/matrice_conformite.md) |
| Écarts au protocole | k fixé d'après le plus court moteur de test (EX-10) ; min-max et régimes appris avant la découpe des plis (EX-03) ; seuil de 30 non validé ; courbe d'apprentissage des réseaux absente (EX-13) ; modèles sans origine sans Optuna | [matrice](../recette/matrice_conformite.md) |
| Poids `.pt` altéré, fichiers importés | un `.pt` illisible rend le modèle indisponible avec son nom, des octets altérés au milieu passent ; FD001 sous FD003 non distingué ; moins de 10 cycles sous six régimes non détecté ; colonne constante : avertissement | `tests/test_pannes.py`, [fiche 314](314_scenarios_de_demonstration.md) |

**Codé en dur** : seuil d'alerte de 30 cycles (hypothèse de travail), plafond de RUL 125, réglages des réseaux et fenêtre par sous-jeu (20, 20, 25, 30 : `CONFIGS_RESEAUX_RETENUES`, `src/optimisation_reseaux.py`), fenêtre de 30 du mode sans origine, chiffres attendus (`ATTENDU_FD001_FINAL`), marge de 50 % sur la plage des entrées, graines 42 à 46. **Fragile** : un moteur de 1 ou 8 cycles est prédit sans erreur mais autour de 125, pas une estimation fiable.

## 7. Précautions

- **Le jeu de test sert à mesurer, jamais à régler** ([protocole](../protocole_evaluation.md)).
- **Dossier synchronisé par iCloud (Bureau macOS) : Python peut se figer.** Cloner ailleurs. Sur la machine d'origine, `.venv` et `sorties` sont des liens vers des dossiers `.nosync`.
- **PyTorch et XGBoost dans le même processus** : leurs OpenMP peuvent se bloquer. Garder `OMP_NUM_THREADS=1` (réglé par l'application), importer xgboost avant torch.
- Ne pas lancer `scripts/entrainer_deep_learning.py` sans le vouloir (réentraîne les réseaux, long). Ne pas supprimer le tag `v1-avant-reorganisation`. Un `.joblib` illisible est réentraîné et réécrit dans `models/`, avec un avertissement.

## 8. Modifier en direct (jury) et dette de maintenance

| Demande | Fichier et ligne | Ce qui réagit (essais d'agents : seuil et intervalle le 2026-12-08, copie de `8c2d40f`, non versionnés ; remplacement le 2026-12-09, commit `3b41d92`, rapport versionné) |
|---|---------|---------|
| Seuil d'alerte par défaut | `src/alertes.py:15` (lu par `scripts/generer_predictions_arbres.py:166`, `scripts/entrainer_deep_learning.py:129`) | seuil à 25 : 1 test échoue sans artefact ; **avec `models/` et `sorties/`, 9** (`test_seuil_par_defaut_est_30_cycles` et 8 de `tests/test_evaluation_sous_jeu.py` : alertes archivées au seuil 30). Remise au vert impossible en direct ; le curseur de la page suffit |
| Niveau de l'intervalle | `src/intervalle.py:48`, puis `python scripts/calibrer_intervalles.py` (183 s) | niveau à 0,8 : `test_fichiers_versionnes_coherents` échoue (`tests/test_intervalle.py:125`) tant que les fichiers ne sont pas recalibrés |
| Remplacer XGBoost par LightGBM | `scripts/generer_predictions_arbres.py:108` et `:118` | **essayé** dans une copie ([rapport](../resultats/remplacement/README.md)) : l'entraînement s'arrête sur un chiffre figé (`ATTENDU_FD001`), 11 tests sur 429 échouent, le nom affiché reste « XGBoost » ; coût d'un état cohérent non mesuré |
| Ajouter un modèle | `src/contrat_predictions.py:68`, `src/inference.py:97` ou `:124` et `:225`, `src/explicabilite.py:44`, `app/figures.py:23`, `src/figures_resultats.py:37`, `scripts/generer_predictions_arbres.py:111`, `app/vues/prediction_en_direct.py:36`, `tests/test_evaluation_sous_jeu.py:193` | neuf endroits à tenir d'accord ; échecs non rejoués |

**Dette.** Fichiers longs (`wc -l`) : `src/inference.py` 2 541, `scripts/entrainer_deep_learning.py` 2 163, `src/deep_learning.py` 1 811, `src/evaluation_sous_jeu.py` 1 697. `PLAFOND_RUL = 125` défini dans 8 fichiers Python, `SOUS_JEUX` dans 8 fichiers Python (plus un test et un script shell), les graines `[1000, 1001, 1002]` dans 3. `src/inference.py:533` exécute `scripts/generer_predictions_arbres.py` (importlib) ; `src/evaluation_sous_jeu.py:51` importe `src/inference.py` (donc PyTorch). Deux chaînes de préparation (`src/features.py`, `src/sous_jeux.py`). 5 fichiers nomment un notebook supprimé ; `AGENTS.md` ne cite pas `api/` et dit « 4 pages ». Code et documents écrits en grande partie avec Claude Code, relus par des agents ; aucune relecture par un membre enregistrée ; trois membres sans commit.

## 9. Évolutions recommandées, par priorité

Recommandations de la rédaction (agent), à valider ; efforts estimés, non mesurés.

| P | Évolution | Pourquoi | Effort | Risque |
|-|---------|-------|--|----|
| 1 | Un membre suit ce kit depuis `git clone`, chronomètre, note les blocages, lance `docker compose up` | aucun humain n'a essayé | faible | révèle des étapes cassées |
| 2 | **Choisir l'hébergeur de l'API** (compte, nom, public ou privé, licence), puis suivre [`docs/deploiement.md`](../deploiement.md), à adapter (écrit pour un Space refusé, en partie périmé) | rien n'est en ligne ; Space Docker refusé sans abonnement PRO | faible | API publique sans authentification |
| 3 | Valider ou rejeter les ADR-0009 à 0012 ; étudier l'écart XGBoost entre machines | quatre décisions « Proposée » | faible | aucun |
| 4 | Réseau « sans origine », hyperparamètres, fenêtre au-delà de 30 | le mode perd 1 à 4 cycles de RMSE quand le premier vol est connu | élevé | à valider sans toucher au test |
| 5 | Calibrer l'intervalle (y compris pour l'ensemble LSTM) sur des moteurs tronqués ; fermer EX-10 et EX-03 ; regrouper les constantes ; découper les 4 fichiers longs ; courbe d'apprentissage (EX-13) ; `preparer_demo.py` en intégration continue | maintenance, protocole incomplet, tests sautés | moyen | régressions : 430 tests protègent |
| 6 | Authentification, limitation de débit, base de données (schéma entité-association d'abord) ; Transformer | services promis non livrés | élevé | périmètre |

## 10. Les cinq choses à savoir avant de toucher à quoi que ce soit

1. **Un clone ne contient ni arbres « origine connue » ni `sorties/`** (seuls 40 poids de réseaux et 8 modèles sans origine sont versionnés) : lancer d'abord `python scripts/preparer_demo.py` (14 min) ; sans lui, 102 tests se sautent.
2. **Le jeu de test ne sert qu'à mesurer.** Tout réglage choisi avec lui invalide les résultats ; deux écarts sont écrits dans la matrice (EX-10).
3. **XGBoost n'est pas identique d'une machine à l'autre** (12,73 ; 12,78 ; 12,44 sur FD001) : jamais d'égalité stricte ; `rejouer_pour_le_jury.py` compare à la référence de la plateforme.
4. **`tests/test_anti_triche.py` prouve qu'aucune prédiction ne lit les vols futurs, `tests/test_sans_origine.py` que le mode sans origine ignore l'âge du moteur** : ne pas les casser.
5. **Ce qui n'est pas livré n'existe pas dans le code** (authentification, base, MLflow, Transformer, DO-03, mise en ligne) : les 6 exigences non satisfaites (SE-01, SE-02, DO-03, CO-19, EX-19, EX-21) sont dans la [matrice](../recette/matrice_conformite.md).
