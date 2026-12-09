---
numero: 313
titre: Kit de transmission finalisé
pages_max: 4
date_redaction: 2026-12-09
orientation: portrait
---

<div class="note"><strong>À lire d'abord.</strong> Ce kit décrit le dépôt au « lot 13 » (commits <code>15c7df1</code> à <code>27eebae</code>, sans entrée dans STATUS ; matrice générée sur le commit <code>22ee9cd</code>, 2026-12-09 14:16 ; le dernier run d'intégration continue terminé, 48310617517, a pour tête <code>cdc2b7f</code>). <strong>Aucun humain n'a suivi cette prise en main.</strong> Essais, tous faits par des machines : (1) un agent (Claude Code) a rejoué la recette depuis zéro (copie propre de <code>a3bb43b</code>, <code>requirements-lock.txt</code>, Mac Apple M5 Pro, Python 3.13.9) : 248 tests réussis sans saut ([STATUS](../STATUS.md)) ; (2) l'intégration continue GitHub (Linux x86_64) rejoue l'installation et la suite à chaque pull request et poussée sur main : trois jobs verts au run 48310617517 (tête <code>cdc2b7f</code> ; 443 réussis, 93 sautés, soit 536 ; relu le 2026-12-09), dont « image » (construit l'image Docker et l'interroge) ; (3) le 2026-12-09, un agent a lancé <code>scripts/verifier_api.py</code> et la page « Estimer » sur une copie propre de <code>10ea5fc</code> : « OK » (durée non archivée) ; (4) un agent a rejoué la [fiche 314](314_scenarios_de_demonstration.md). Ni un membre, ni un tiers, ni Windows n'ont essayé ; <code>docker compose up</code> n'a jamais été lancé. <strong>L'API n'est pas en ligne.</strong> Voir le [README](../../README.md).</div>

## 1. Présentation synthétique

**Problème.** Estimer la RUL (Remaining Useful Life, durée de vie restante en cycles de vol) d'un moteur d'avion à partir de 21 capteurs. Surestimer est plus grave que sous-estimer : le projet publie le RMSE et le score NASA, asymétrique ([README](../../README.md)). **Données** : NASA C-MAPSS, FD001 à FD004, **simulées** ; aucun résultat ne vaut pour de vrais moteurs.

**Solution livrée.** Une chaîne Python (préparation, 7 modèles, évaluation), une application locale Streamlit à cinq pages (tester un moteur vol par vol, comparer les modèles, explorer les signaux, expliquer une prédiction, **estimer un nouveau moteur**) et une **API FastAPI**. Modèle retenu quand le premier vol est connu : ensemble de 5 LSTM, RMSE test 11,16 (FD001), 22,38 (FD002), 13,30 (FD003), 23,75 (FD004) ; « toujours la moyenne » donne 43,07 sur FD001. Sinon : modèles « sans origine », RMSE test XGBoost 13,73, 24,34, 14,82, 25,99 (§3).

**Périmètre livré.** [Matrice](../recette/matrice_conformite.md) générée sur le commit `22ee9cd`, 536 tests réussis : 57 exigences satisfaites, 16 partiellement, 6 non satisfaites, 1 non testée, sur 80 ; strict 71 % (périmètre initial) et 75 % (hors bonus), indicatif 81 % et 85 %. Les ADR-0010 et 0012 sont **proposées, non validées**.

| Élément | Statut |
|--------------------|-----|
| Préparation, 7 modèles, évaluation (écarts au protocole : §6), application à 5 pages avec ligne de statut, journal | <span class="st-livre">livré</span> |
| API FastAPI et mode « sans origine » (EX-20, CO-31 satisfaites) | <span class="st-livre">livré</span> |
| Image Docker (construite et interrogée par l'intégration continue) ; `docker compose up` (EX-24) | <span class="st-partiel">partiel</span> : compose jamais lancé |
| Intervalle autour de la RUL, influence des capteurs (arbres seulement) | <span class="st-partiel">partiel</span> |
| Mise en ligne de l'API | <span class="st-non-livre">non livré</span> : hébergeur à décider |
| Authentification et rôles, base de données, MLflow, Transformer ; séquences conservées (DO-03) | <span class="st-non-livre">non livré</span> (ADR-0010 proposée ; DO-03 : aucune décision écrite) |

## 2. Prise en main : une seule commande d'installation

Python 3.13. Durées : environnement neuf de `a3bb43b` (agent, Mac, machine chargée), sauf mention.

| N° | Commande | Résultat attendu | Durée |
|-|----------|------|-----|
| 0 | `git clone https://github.com/MatisseGrl/aero-predict.git`, `cd aero-predict`, puis `git checkout claude/aero-predict-review-docs-8e04a7` | le code de la finale. Tant que la [PR 15](https://github.com/MatisseGrl/aero-predict/pull/15) n'est pas fusionnée (ouverte au 2026-12-09), `main` montre l'état du 2026-11-08. Après la fusion : rester sur `main`. Cloner hors du Bureau iCloud | non mesurée |
| 1 | `python -m venv .venv`, activer, **`pip install -r requirements-lock.txt`** (versions figées ; Linux : ajouter `--extra-index-url https://download.pytorch.org/whl/cpu`). Puis `pre-commit install` | environnement prêt | 62 s ; **1,5 Go** (macOS, mesuré avant l'ajout de FastAPI) |
| 2 | `python -m pytest` | **410 réussis, 105 sautés** sans artefact, sur 515 tests (commit `2457ce4`, non rejoué à 536 tests ; un test sauté nomme la commande) | non archivée |
| 3 | `python scripts/preparer_demo.py` | modèles à arbres, prédictions des réseaux, artefacts | **14 min 2 s** |
| 4 | `LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py` | validation croisée des arbres | **7 min 0 s** |
| 5 | idem avec `--complements` | erreur d'entraînement, découpages neufs | **32 min 23 s** |
| 6 | `python -m pytest` | **536 réussis, 0 sauté** | 285 s ([matrice](../recette/matrice_conformite.md), `22ee9cd`) |
| 7 | `streamlit run app/tableau_de_bord.py` | application, port par défaut | première ouverture de la page 3,19 s sans navigateur ([mesures](../resultats/mesures/README.md)) |
| 8 | `python scripts/rejouer_pour_le_jury.py` | chiffres de test de FD001 et latence : « Aucun écart » | 8,22 à 8,38 s (3 rejeux de FD001, [mesures](../resultats/mesures/README.md)) |
| 9 | `python scripts/verifier_api.py` (lance l'API, l'interroge, l'arrête) ; ou `uvicorn api.principal:app --port 8000`, puis `/docs` | « OK » ; API locale | durée non archivée |
| 10 | `python scripts/mesurer_performances.py --api` (10 appels de chauffe puis 240 par cas ; écrit `api_*.json` et la section « Latence HTTP » du README des mesures) | latence HTTP de l'API, 6 cas (§6) | durée non archivée |
| 11 | `docker compose up --build` | API sur le port 7860, interface sur le 8501 | **jamais lancé** (moteur Docker arrêté) |
| 12 | `python scripts/completer_protocole_reseaux.py --sous-jeu FD001 --graine-plis 2000 --processus 10` | courbe d'apprentissage et seuil des LSTM ([résultats](../resultats/protocole_reseaux/README.md)) ; **écrase les archives et la figure du 315** (`--dossier-sortie <dossier temporaire>` pour les garder) | 1 min 53 s (FD001) à 10 min 30 s (FD004), commit `b48af1d`, 10 processus |

Les commandes 3 à 5 prennent 53 min 25 s. Les pages 1 à 4 n'ont besoin que de la 3 ; « Estimer » et l'API « sans origine » d'aucune (modèles versionnés). **Non essayé** : Windows (`set LOKY_MAX_CPU_COUNT=4`) ; préparation complète sous Linux ; navigateur réel ; `docker compose up` ; tout humain ; commandes 3 à 5 à `HEAD`.

## 3. Utiliser l'API, la page Estimer et le mode « sans origine »

**API** ([`api/principal.py`](../../api/principal.py), [déploiement](../deploiement.md)). `GET /sante` (modèles présents, « degrade » si un fichier présent est illisible, commit), `GET /modeles`, `POST /predire` (alias `/predict` ; JSON : `mesures` ou `texte`, `sous_jeu`, `origine_connue`, `seuil_alerte`), `POST /predire/fichier`, `GET /moteurs-test/{sous_jeu}/{numero}` (`cycle_debut` : suivi tardif), `GET /docs`. Mêmes refus que l'application ; modèle illisible : 200 et avertissement. Ni authentification ni limitation de débit.

**Page « Estimer un nouveau moteur »** (`app/vues/estimer.py`) : un moteur (C-MAPSS ou CSV, 1 000 cycles au plus), sous-jeu ou détection automatique, case « premier vol connu » décochée par défaut.

**Quand utiliser le mode « sans origine » ?** Quand on ignore depuis quand le moteur est suivi (le fichier commence au cycle 143, par exemple). Les modèles actuels lisent le numéro de cycle et l'« écart à l'état initial » : ils supposent d'avoir vu le moteur neuf. Les modèles sans origine (XGBoost et LightGBM, [`src/sans_origine.py`](../../src/sans_origine.py)) ne lisent que la dernière valeur lissée et la pente de chaque capteur sur les W derniers vols (W = 50 ; 40 pour FD003), réglages Optuna adoptés . Suivi en retard jusqu'à 100 cycles, mêmes moteurs : écart de RMSE d'au plus 1,884 contre 21,63 pour les modèles actuels ([résultats](../resultats/sans_origine/README.md)). **Coût** quand le premier vol est connu, RMSE test de XGBoost sans origine contre XGBoost actuel : 13,73 contre 12,78 (FD001), 24,34 contre 23,60 (FD002), 14,82 contre 11,78 (FD003), 25,99 contre 24,67 (FD004) : si le fichier commence au cycle 1 et que le premier vol est connu, cocher la case. **Suivi court** : sous 54 vols observés (`NB_VOLS_MIN_FIABLE` = W + 4 par construction ; minimum mesuré : 44 sur FD001 et FD003), l'API (champ `fiabilite`) et la page marquent l'estimation « peu fiable » ; avec 10 vols, le rappel des alertes tombe à 19,8 % contre 88,5 % avec tout le suivi (FD001, validation croisée). **Arbitrage précision contre suivi court : décision de l'équipe, non tranchée** ([ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), proposée). **Limites** : arbres seulement, W = 50 au bord de la grille, pas de validation croisée imbriquée ; protocole **partiel** ([tableau du README des résultats](../resultats/sans_origine/README.md)) ; sous « auto », seuls FD003 et FD004 sont proposés.

**Mise en ligne : non faite, hébergement à décider.** Le Space Hugging Face prévu a été refusé à la création le 2026-12-09 : les Spaces Docker demandent désormais un abonnement PRO ([STATUS](../STATUS.md)). Options gratuites à décider ([ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), complément) : Azure étudiant, Render ou Koyeb (512 Mo : sans réseaux), tunnel Cloudflare (adresse temporaire). [`docs/deploiement.md`](../deploiement.md) : ses étapes décrivent le Space refusé ; aucune adresse publique.

## 4. Points d'entrée

| Je veux... | Je lis ou je lance | Contenu |
|---|----------|------|
| comprendre le parcours | `notebooks/evolution.ipynb`, `02_choix_du_modele.ipynb`, `resultats/FD00X.ipynb` | décisions sur FD001, résultats par sous-jeu |
| voir l'application ou l'API | `app/tableau_de_bord.py`, `app/vues/` (5 pages), `api/principal.py`, `Dockerfile`, `docker-compose.yml` | pages, routes, image |
| suivre une prédiction, lire les règles | `src/inference.py`, `src/features.py`, `src/preprocessing.py`, `src/sans_origine.py` ; `src/alertes.py`, `src/intervalle.py`, `src/explicabilite.py`, `src/journal.py` | seuls les cycles 1 à t sont lus ; alerte, intervalle, contributions, traces |
| refaire un résultat | `scripts/` : `preparer_demo.py`, `generer_predictions_arbres.py`, `publier_reseaux_04h.py`, `entrainer_sans_origine.py`, `completer_protocole_reseaux.py`, `mesurer_*.py` | un script par recette |
| savoir pourquoi, vérifier | `docs/decisions/` (ADR 0001 à 0012), [STATUS](../STATUS.md), `docs/protocole_evaluation.md`, [Phase 4](../04_evaluation.md) (non relue ; §3.4 : seuil du LSTM retenu ; §6 : courbe d'apprentissage), [Phase 5](../05_explicabilite_dashboard.md) (rédigée par Claude Code avec Matisse, en cours), [retour d'expérience](../retour_experience.md), [matrice](../recette/matrice_conformite.md) | décisions, journal daté, 80 exigences et preuves |

## 5. Dépendances et prérequis

Versions figées dans [requirements-lock.txt](../../requirements-lock.txt) : Python 3.13.9, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0, torch 2.15.0, streamlit 1.66.1, fastapi 0.165.2, uvicorn 0.54.0. Dépendances indirectes non figées. Aucun GPU, compte, clé ni secret. Disque : environnement 1,5 Go (avant FastAPI), arbres générés 231 Mo, `sorties/` 44 Mo, `data/` 43 Mo ; prévoir 3 Go. Mémoire après chargement : 1,06 Go (FD001) à 1,93 Go (FD002) ([mesures](../resultats/mesures/README.md)).

## 6. Limites connues et domaine de validité (mesurées)

| Limite | Fait mesuré | Source |
|----|------------|---|
| Suivi supposé complet depuis la mise en service (modèles « origine connue ») | suivi commencé 100 cycles après le début de vie, ensemble LSTM, mêmes moteurs : RMSE 6,09 à 18,04 (FD001, 56 moteurs), 8,44 à 30,07 (FD002, 134), 9,52 à 26,10 (FD003, 60), 16,88 à 33,02 (FD004, 151) ; alertes manquées de FD004 : 4 à 22. Le mode sans origine la réduit (écart d'au plus 1,884, §3) | [robustesse](../resultats/robustesse/README.md) |
| Capteur figé, bruit | sensor_11 figé 30 cycles : RMSE +3,1 (FD001), +4,9 (FD003). Bruit : FD002, 120 moteurs sur 259 refusés | idem |
| Intervalle sous sa cible de 90 % | couverture test, arbres 66,5 à 84 % (12 à 33 % pour les moteurs à RUL > 125) ; enveloppe LSTM 19 à 48 % | [intervalles](../resultats/intervalles/README.md) |
| Écarts entre modèles souvent non concluants | bootstrap : FD001 ensemble contre XGBoost −1,62 [−3,47 ; +0,15] ; ensemble meilleur sur FD002 et FD004 ; FD003 XGBoost meilleur dans 92 % des tirages, non concluant (11,78 contre 13,30) | [incertitude](../resultats/incertitude/README.md) |
| XGBoost dépend de la plateforme | FD001 : 12,73 (machine de Matisse), 12,78 (Mac), 12,44 (Linux) ; jusqu'à 10,6 cycles d'écart par prédiction ; cause non établie ; référence par plateforme (ADR-0011, proposée) | [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md) |
| Latence d'une seule machine | modèles : pire p95 27,2 ms (CNN 1D, FD003) pour 200 ms visés (EX-23 : 7 modèles « origine connue »). API en HTTP (240 appels par cas, après 10 de chauffe) : p95 de 68,4 ms (`/predire`, moteur de 31 cycles), 48,5 ms (303 cycles), 11,3 et 18,8 ms (sans origine, modèles de FD003 choisis par « auto »), 59,4 ms (`/predire/fichier`), 35,5 ms (`/sante`), pour information face à EX-23 (autre geste). Un client local, hors Docker, moteurs de FD001 seulement ; pas de test de charge | [mesures](../resultats/mesures/README.md) |
| Sur-apprentissage du modèle sans origine | mesuré pli par pli : erreur de validation de 2,80 à 3,46 fois celle d'entraînement sur FD001 ; variance dans 17 plis sur 20 pour XGBoost | [sans origine](../resultats/sans_origine/README.md) |
| Données simulées | C-MAPSS seulement ; influence : XGBoost et LightGBM (CO-25) | [matrice](../recette/matrice_conformite.md) |
| Écarts au protocole | k fixé d'après le plus court moteur de test (EX-10) ; min-max et régimes appris avant la découpe des plis (EX-03) ; seuil de 30 non validé ; courbe et seuil du LSTM retenu faits le 2026-12-09 (EX-13 satisfaite ; mêmes moteurs que ceux vus par Optuna ; classifieur dédié, stabilité du seuil non faits ; produit : seuil 30), CNN 1D non fait ([réseaux](../resultats/protocole_reseaux/README.md)) ; sur FD001, règle de départage des ensembles écrite après le calcul de nuit (elle écarte l'ensemble meilleur au test : 10,97 contre 11,16) ; Random Forest et LightGBM réglés par Optuna (40 essais), code non versionné, sans règle ni confirmation ([Phase 4](../04_evaluation.md)) ; modèles sans origine : **partiel**, détail dans le tableau du [README des résultats](../resultats/sans_origine/README.md) (réseau non fait, ni test entre les deux méthodes de classification) | [matrice](../recette/matrice_conformite.md) |
| Poids `.pt` altéré, fichiers importés | un `.pt` illisible rend le modèle indisponible, des octets altérés au milieu passent ; FD001 sous FD003 non distingué ; moins de 10 cycles sous six régimes non détecté ; bruit plausible accepté sans avertissement ; RUL au-dessus de 125 rendue sans remarque (moteur figé : XGBoost 145,6, observation d'agent) | `tests/test_pannes.py`, [fiche 314](314_scenarios_de_demonstration.md) |

**Codé en dur** : seuil d'alerte de 30 cycles (hypothèse de travail), plafond de RUL 125, fenêtres des réseaux (20, 20, 25, 30 : `src/optimisation_reseaux.py`), fenêtre sans origine (50 ; 40 pour FD003), seuil de 54 vols, `ATTENDU_FD001_FINAL`, marge de 50 % sur la plage des entrées, graines 42 à 46. **Fragile** : un moteur de 1 ou 8 cycles est prédit autour de 125, sans erreur.

## 7. Précautions

- **Dossier synchronisé par iCloud (Bureau macOS) : Python peut se figer.** Cloner ailleurs (ici `.venv` et `sorties` sont des liens `.nosync`).
- **PyTorch et XGBoost dans le même processus** : leurs OpenMP peuvent se bloquer ; garder `OMP_NUM_THREADS=1`, importer xgboost avant torch.
- Ne pas lancer `scripts/entrainer_deep_learning.py` sans le vouloir (long). Ne pas supprimer le tag `v1-avant-reorganisation`. Un `.joblib` illisible : « Tester un moteur » réentraîne l'arbre et le réécrit ; l'API et « Estimer » retirent le modèle, avec avertissement (`/sante` : « degrade »).

## 8. Modifier en direct (jury) et dette de maintenance

| Demande | Fichier et ligne | Ce qui réagit (essais d'agents sur `8c2d40f` et `50cece8`, seul le remplacement est versionné) |
|---|---------|---------|
| Seuil d'alerte par défaut | `src/alertes.py:15` | seuil à 25 : 1 échec sans artefact, **9 avec `models/` et `sorties/`** ; utiliser plutôt le curseur de la page |
| Niveau de l'intervalle | `src/intervalle.py:48`, puis `python scripts/calibrer_intervalles.py` (183 s) | niveau à 0,8 : `test_fichiers_versionnes_coherents` échoue tant que les fichiers ne sont pas recalibrés |
| XGBoost par LightGBM | `scripts/generer_predictions_arbres.py:108` et `:118` | **essayé** dans une copie ([rapport](../resultats/remplacement/README.md)) : l'entraînement s'arrête sur un chiffre figé, 12 tests sur 495 échouent, le nom affiché reste « XGBoost » |
| Ajouter un modèle | `src/contrat_predictions.py:68`, `src/inference.py:97` et `:225`, `src/explicabilite.py:44`, `app/figures.py:23` et quatre autres | neuf endroits à tenir d'accord |

**Dette.** Fichiers longs : `src/inference.py` 2 541 lignes, `scripts/entrainer_deep_learning.py` 2 163. `PLAFOND_RUL` défini dans 9 fichiers Python, `SOUS_JEUX` dans 8. `src/inference.py` exécute `scripts/generer_predictions_arbres.py` (importlib) et `app/vues/estimer.py` importe `api/principal.py`. Deux chaînes de préparation (`src/features.py`, `src/sous_jeux.py`). Relu par des agents seulement ; trois membres sans commit.

## 9. Évolutions recommandées par un agent (à valider ; efforts non mesurés), par priorité

| P | Évolution | Pourquoi | Effort | Risque |
|-|---------|-------|--|----|
| 1 | Un membre suit ce kit depuis `git clone`, chronomètre, lance `docker compose up` | aucun humain n'a essayé | faible | étapes cassées |
| 2 | **Choisir l'hébergeur de l'API** (§3) | rien n'est en ligne | faible | API publique sans authentification |
| 3 | Valider ou rejeter les ADR-0009 à 0012 | quatre ADR « Proposée » | faible | aucun |
| 4 | Trancher l'arbitrage précision contre suivi court (ADR-0012) ; réseau « sans origine », fenêtre au-delà de 50 | le mode perd 0,75 à 3,04 cycles de RMSE quand le premier vol est connu | élevé | à valider sans toucher au test |
| 5 | Calibrer l'intervalle (ensemble LSTM compris) sur des moteurs tronqués ; fermer EX-10 et EX-03 ; regrouper les constantes ; découper les fichiers longs | maintenance, protocole incomplet | moyen | régressions : 536 tests protègent |
| 6 | Authentification, limitation de débit, base de données (schéma ER d'abord) ; Transformer | services promis non livrés | élevé | périmètre |

## 10. Les cinq choses à savoir avant de toucher à quoi que ce soit

1. **Un clone n'a ni arbres « origine connue » ni `sorties/`** (réseaux et modèles sans origine sont versionnés) : lancer d'abord `python scripts/preparer_demo.py` (14 min) ; sans lui, des tests se sautent (105 à `2457ce4`).
2. **Le jeu de test ne sert qu'à mesurer** ([protocole](../protocole_evaluation.md)) : deux écarts sont écrits dans la matrice (EX-10).
3. **XGBoost diffère d'une machine à l'autre** (12,73 ; 12,78 ; 12,44 sur FD001) : pas d'égalité stricte.
4. **Ne pas casser `tests/test_anti_triche.py` (pas de vols futurs lus) ni `tests/test_sans_origine.py`.**
5. **Ce qui n'est pas livré n'existe pas dans le code** (authentification, base, MLflow, Transformer, hébergement) : [matrice](../recette/matrice_conformite.md).
