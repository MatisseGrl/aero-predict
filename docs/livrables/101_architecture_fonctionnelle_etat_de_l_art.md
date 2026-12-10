---
numero: 101
titre: Architecture fonctionnelle et état de l'art global
pages_max: 2
date_redaction: 2026-12-09
orientation: portrait
---

<style>.zone{font-size:8pt} table{font-size:8pt} body{line-height:1.2} p,li{font-size:8.8pt} .zone p{font-size:inherit}</style>

## 1. Architecture fonctionnelle finale, état réel au 2026-12-09

Template à 5 zones de la soutenance 1, avec les 54 services de l'engagement initial. Bilan : <span class="st-livre">livré</span> 37, <span class="st-externe">externe</span> 1 (PA-01), <span class="st-partiel">partiel</span> 12 (dont PA-02 externe, SE-03 partiel depuis 935de3b, CO-02 non testé), <span class="st-non-livre">non livré</span> 4 ; total 54. Il reprend 38 satisfaites (dont PA-01), 11 partielles, 4 non satisfaites et 1 non testée parmi les lignes IH, PA, SE, DO, CO de la matrice (80 lignes en tout : 57, 16, 6, 1 ; 71 % en strict sur le périmètre initial, 75 % hors bonus ; EX-13, hors de ces 54 services, est devenue satisfaite). Sources : [exigences.csv](../exigences/exigences.csv), [matrice](../recette/matrice_conformite.md) (commit testé 22ee9cd, 536 tests réussis). **P1** page « Tester un moteur », **P2** « Comparer les modèles », **P3** « Explorer les signaux », **P4** « Expliquer une prédiction », **P5** « Estimer un nouveau moteur » ; **N1**, **N2** : `notebooks/01_donnees.ipynb`, `02_choix_du_modele.ipynb` ; **R** : `scripts/rejouer_pour_le_jury.py` ; **PD** : `scripts/preparer_demo.py` ; **VA** : `scripts/valider_arbres_finaux.py` ; **OR** : `scripts/optimiser_reseaux.py` ; **API** : `api/principal.py`.

<div class="zones">
<div class="zone"><strong>1. IHM : tableau de bord Streamlit (4 pages, plus P5 ajoutée)</strong>
<p><span class="st-livre">livré</span> IH-01 choisir un moteur et un sous-jeu (P1) ; IH-02 explorer les signaux (P3) ; IH-03 lecture cycle par cycle (P1) : boutons testés en fonctions pures, minuteur exercé seulement en démonstration, non répété en navigateur par un membre ; IH-04 courbe de dégradation (P1) ; IH-05 RUL prédite contre vraie (P1) ; IH-06 intervalle de la RUL et sa couverture mesurée, sur chaque carte (P1) ; IH-07 alerte (P1) : seuil de 30 cycles, hypothèse non validée ; IH-08 influence des capteurs (P4) ; IH-09 comparer RMSE et score NASA (P2, valeurs préenregistrées, non recalculées à l'écran).</p>
<p><span class="st-livre">livré</span> (ajouté) P5 : estimer la RUL d'un moteur à partir d'un fichier quelconque, sans connaître son premier vol.</p></div>
<div class="zone"><strong>2. Interface partenaire</strong>
<p><span class="st-externe">externe</span> PA-01 dataset NASA C-MAPSS (`data/`).</p>
<p><span class="st-externe">externe</span> <span class="st-partiel">partiel</span> PA-02 bibliothèques ML/DL (`requirements-lock.txt`) ; SHAP absent, remplacé par les valeurs natives de XGBoost et LightGBM.</p>
<p><span class="st-livre">livré</span> PA-03 alertes vers une GMAO simulée (fichier `alertes_gmao.jsonl` ; alertes visibles dans l'encadré « Journal en direct », P1).</p>
<p><span class="st-livre">livré</span> (ajouté ; CO-31, EX-20) API FastAPI : `/predire` (alias `/predict`), `/predire/fichier`, `/sante`, `/modeles`, `/moteurs-test`, `/docs` ; testée (29 tests), latence HTTP : p95 de 11,3 à 68,4 ms ([mesures](../resultats/mesures/README.md)), **prête, non mise en ligne à la date de rédaction (hébergeur à décider)**.</p></div>
<div class="zone"><strong>3. Sécurité</strong>
<p><span class="st-livre">livré</span> SE-04 traçabilité (P1, encadré « Journal en direct »).</p>
<p><span class="st-partiel">partiel</span> SE-03 validation des entrées (P1, import) : FD001 et FD003 (un régime) indiscernables ; fichier sous 10 cycles non fiable.</p>
<p><span class="st-partiel">partiel</span> SE-05 secrets : aucun secret manipulé, seul `.gitignore` agit.</p>
<p><span class="st-non-livre">non livré</span> SE-01 authentification, SE-02 rôles : démonstration locale, un seul utilisateur ; l'API n'a ni authentification ni limitation de débit.</p></div>
<div class="zone"><strong>4. Cœur de métier (préparation, modèles, évaluation, service)</strong>
<p><span class="st-livre">livré</span> CO-01 charger les 4 sous-jeux, CO-03 variance nulle, CO-04 capteurs retirés, CO-05 régimes, CO-06 normalisation par régime, CO-07 lissage (P3) ; CO-08 cible RUL, CO-09 plafond à 125, CO-10 cible associée aux moteurs (P1, P3) ; CO-11 découpe par moteur (N2, VA) ; CO-12 variables, CO-16 séquences (N2) ; CO-13 XGBoost de référence, CO-14 comparaison des modèles classiques, CO-15 évaluation en régression, CO-21 RMSE, CO-22 score NASA (P2) ; CO-17 LSTM, CO-18 CNN 1D (P1, P2) ; CO-20 prédiction sur le test (P2, R) ; CO-24 comparaison par tests de Wilcoxon (N2) ; CO-26 capteurs les plus influents (P4) ; CO-27 flux simulé par rejeu d'un moteur (P1) ; CO-29 alertes (P1) ; CO-31 mise à disposition des prédictions (API et P5 ; l'API n'est pas en ligne).</p>
<p><span class="st-partiel">partiel</span> CO-02, non testé : histogrammes de 2 capteurs sur FD001 seulement (N1, §3.4), notebook non rejoué. CO-23 : recherche Optuna des réseaux sur FD001 à FD004 ; candidat retenu sur FD001, FD002 et FD003, non retenu sur FD004 (gain 0,14, 1 découpage sur 3, p = 0,53 : réglages du 03b gardés) (N2, OR) ; mais les arbres de FD002 à FD004 gardent le réglage de FD001 (sauf les arbres « sans origine »). CO-25 influence mesurée pour XGBoost et LightGBM seulement (P4). CO-28 intervalle : arbres calibrés à 90 %, couverture au test de 66,5 % à 84 % ; enveloppe des 5 LSTM non calibrée, 19 % à 48 % ([intervalles](../resultats/intervalles/README.md), P1). CO-30 orchestration : PD enchaîne 3 sous-processus, réseaux et Optuna lancés à la main.</p>
<p><span class="st-non-livre">non livré</span> CO-19 Transformer (optionnel, jamais commencé).</p></div>
<div class="zone"><strong>5. Données</strong>
<p><span class="st-livre">livré</span> DO-01 données brutes (`data/`, versionnées).</p>
<p><span class="st-partiel">partiel</span> DO-02 données prétraitées : recalculées à chaque chargement, non stockées. DO-04 modèles : 40 poids `.pt` versionnés, 16 `.joblib` non versionnés (8 `.joblib` « sans origine » versionnés), pas de table de versions. DO-05 prédictions et alertes dans `sorties/`, non versionné. DO-06 métriques : JSON et CSV de `docs/resultats/`, sans MLflow.</p>
<p><span class="st-non-livre">non livré</span> DO-03 séquences conservées : fenêtres construites à la volée.</p></div>
</div>

**Services ajoutés en cours de projet** (hors des 54, ou réalisant un service promis). **Estimation sans connaître le premier vol** : XGBoost et LightGBM « sans origine » sur les 50 derniers vols (40 pour FD003), réglés par Optuna, sous-jeu FD003 ou FD004 choisi par le nombre de régimes ; protocole étendu mais partiel, pas de réseau sans origine (détail : 205) ([résultats](../resultats/sans_origine/README.md), [ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), « Proposée »). **API** (zone 2). **Page P5**. **Image Docker** et job « image », interrogée sous Linux dans les trois modes (run 48198673518) ; `docker compose up` jamais lancé, Space Hugging Face refusé, rien en ligne. Preuve anti-triche (P1). 7e modèle « LSTM (1 réseau) » (P2). Pannes gérées (`tests/test_pannes.py`). SE-01, SE-02 et CO-19 sont écartés par l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md) (« Proposée », non validée) ; DO-03 par aucune décision écrite. SE-05 : sans objet pour l'ADR-0010, partiel pour la matrice, qu'on suit.

**Référents et testeurs, désignés à la soutenance 1** (slide 3), repris tels quels, sans confirmation enregistrée depuis ; à confirmer par les personnes concernées. `git shortlog` (cdc2b7f) : 4 identités, aucune au nom de Dorline, d'Amine ni de Cédric ; [STATUS](../STATUS.md) ne les nomme pas : leur rôle n'est pas démontré par le dépôt.

| Groupe de services | Équipe de développement | Référent | Testeurs |
|---|---|---|---|
| Préparation des données | Matisse, Benjamin, Cédric | Benjamin | Cédric, Matisse |
| Construction de la cible RUL | Matisse, Gabriel | Matisse | Benjamin, Cédric |
| Modèles classiques | Gabriel, Matisse, Cédric | Gabriel | Matisse ; un second testeur manque sur le support |
| Modèles séquentiels | Matisse, Benjamin, Gabriel | Matisse | Cédric, Dorline |
| Validation, évaluation, comparaison | Amine, Dorline, Gabriel | Amine | Amine, Dorline |
| Tableau de bord et alertes | Dorline, Amine, Benjamin, Cédric | Dorline | Gabriel, Amine |
| Services ajoutés (API, sans origine, P5, image) | Benjamin, avec Claude Code (commits 3623b40 à ee91f5e, `git log`, 20 commits ; entrée du lot 12 dans STATUS, aucune pour le protocole des réseaux, 15c7df1 à 27eebae) | à désigner | à désigner |

Code et documentation : écrits en grande partie avec Claude Code ; aucune relecture par un membre ([STATUS](../STATUS.md)).

## 2. État de l'art global

**Trois familles de méthodes.**

1. **Maintenance préventive** : remplacer les pièces à échéance fixe, sans lire l'état réel du moteur. Elle gaspille de la vie utile ou arrive trop tard. Non mesurée ; plus proche référence, la RUL moyenne : RMSE 43,07 sur FD001 ([README](../../README.md)).
2. **Apprentissage classique** : modèles à arbres (Random Forest, XGBoost, LightGBM) sur des variables construites à la main (lissage, écart à l'état neuf). C-MAPSS et le score asymétrique viennent de Saxena et al. 2008 ; sur 9 dépôts publics observés, Random Forest et XGBoost servent presque toujours de référence ([cahier des charges](../cahier_des_charges.md), §3). Ici, sur FD001 : XGBoost 12,78 sur le Mac arm64 (12,44 sous Linux, 12,73 sur la machine de Matisse, [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), « Proposée »), Random Forest 13,14, LightGBM 12,76 ([incertitude](../resultats/incertitude/README.md)).
3. **Apprentissage profond séquentiel** : réseaux qui lisent une fenêtre de cycles consécutifs. Heimes 2008 (réseau récurrent) et Zheng et al. 2017 (LSTM) ouvrent la voie, sans chiffre ici ([cahier des charges](../cahier_des_charges.md)). Quatre articles donnent un RMSE sur FD001 (références : [`_modele.ipynb`](../../notebooks/resultats/_modele.ipynb) 4.4 ; valeurs : [`evaluation_sous_jeu.py`](../../src/evaluation_sous_jeu.py)).

| Source | Méthode | RMSE FD001 | Réserve de protocole |
|---|---|---|---|
| Babu 2016 | CNN, fenêtre de 15 cycles | 18,45 | nombre d'entraînements non précisé |
| Li 2018 | CNN profond, fenêtre de 30 | 12,61 | moyenne de 10 entraînements, plafond de RUL à 125 |
| Zhang 2022 | DAST, auto-attention (Transformer) | 11,43 | moyenne de 10, plafond à 125 |
| Huang 2023 | STAGNN, graphes et attention | 11,50 | moyenne de 10, plafond à 125 |
| **Ce projet** | ensemble de 5 LSTM | **11,16** [9,06 ; 13,47] contre la RUL brute, **10,09** contre la RUL plafonnée | moyenne des 5 réseaux seuls : 11,73 (écart-type 0,24, [04h_test.json](../resultats/04h/04h_test.json)) ; intervalle à 95 %, bootstrap sur 100 moteurs |

**Réserve sur la comparaison.** Aucun de ces articles ne dit si la vraie RUL du test est plafonnée avant le RMSE : nous donnons les deux. Sur FD001, notre valeur est du même ordre que DAST et STAGNN, sans protocole prouvé identique : pas de revendication de les battre (l'intervalle de 11,16 contient leurs valeurs). Sur FD002 et FD004, DAST et STAGNN publient des RMSE sous le plancher d'un modèle parfait contre la RUL brute (18,32 et 19,53) : ils mesurent sans doute contre une RUL plafonnée ; nos RMSE plafonnés : 10,62 et 10,63 (bruts : 22,38 et 23,75). Sur FD003, DAST (11,32) et STAGNN (11,05) font mieux que nous (13,30 brute, 12,05 plafonnée).

**Place du projet, chiffres de test officiels** (une prédiction par moteur, au dernier cycle observé) :

- FD001 : l'ensemble de 5 LSTM (11,16 [9,06 ; 13,47], score NASA 227,2) a un RMSE plus bas que XGBoost (12,78 [10,61 ; 14,97], Mac) et que la moyenne (43,07). Bootstrap sur les moteurs (2 000 tirages, [incertitude](../resultats/incertitude/README.md)) : écart apparié −1,62 [−3,47 ; +0,15], non concluant ; Wilcoxon : p = 0,061 ([FD001.ipynb](../../notebooks/resultats/FD001.ipynb), §6). Critères de la soutenance 1 tenus.
- Hors FD001, le gain n'est pas général (bootstrap, ensemble moins XGBoost) : FD002 −1,22 [−2,02 ; −0,44] et FD004 −0,92 [−1,72 ; −0,21], l'ensemble est meilleur ; FD003 +1,51 [−0,55 ; +3,77], XGBoost (11,78 contre 13,30) meilleur dans 92 % des tirages, non concluant.
- Sans connaître le premier vol ([résultats](../resultats/sans_origine/README.md) ; W = 50, 40 pour FD003) : suivi tardif de 100 cycles au plus : écart de RMSE 1,884 au plus (actuels : 21,63) ; premier vol connu : +0,75 à +3,04 cycles contre XGBoost (FD001 : 13,73 contre 12,78) ; 10 vols : rappel des alertes 19,8 % contre 88,5 % (FD001) ; « peu fiable » sous 54 vols. Arbitrage précision / suivi court : à l'équipe ([ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md)).
- Alerte des 5 LSTM, N = 30 : seuil choisi en validation (rappel ≥ 0,95) : 29,8 / 31,0 / 30,3 / 33,5 cycles (FD001 à FD004) ; test, précision 0,962 / 0,968 / 0,950 / 0,879, rappel 1,000 / 1,000 / 0,950 / 0,962 ([protocole](../resultats/protocole_reseaux/README.md)).
- Non faits : Transformer (CO-19), réseau sans origine ; pour l'alerte : courbe et seuil du CNN 1D, classifieur dédié, stabilité du seuil. Données simulées.
