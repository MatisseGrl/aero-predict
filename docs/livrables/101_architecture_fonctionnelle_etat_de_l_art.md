---
numero: 101
titre: Architecture fonctionnelle et état de l'art global
pages_max: 2
date_redaction: 2026-12-08
orientation: portrait
---

## 1. Architecture fonctionnelle finale, état réel au 2026-12-08

Template à 5 zones de la soutenance 1, avec les 54 services de l'engagement initial. Bilan : <span class="st-livre">livré</span> 37, <span class="st-externe">externe</span> 1 (PA-01), <span class="st-partiel">partiel</span> 12 (dont PA-02, externe, et CO-02, non testé), <span class="st-non-livre">non livré</span> 4 ; total 54. Il reprend 38 satisfaites (dont PA-01), 11 partiellement, 4 non satisfaites et 1 non testée parmi les lignes IH, PA, SE, DO, CO de la matrice (80 lignes en tout : 55, 16, 8, 1) ; IH-03, IH-04, IH-05, IH-07 : satisfaites au 86e2b5c, pas au 121f712. Sources : [exigences.csv](../exigences/exigences.csv), [matrice](../recette/matrice_conformite.md) (86e2b5c, 354 tests réussis). Où le voir : **P1** page « Tester un moteur », **P2** « Comparer les modèles », **P3** « Explorer les signaux », **P4** « Expliquer une prédiction » ; **N1**, **N2** : `notebooks/01_donnees.ipynb`, `02_choix_du_modele.ipynb` ; **R** : `scripts/rejouer_pour_le_jury.py` ; **PD** : `scripts/preparer_demo.py` ; **VA** : `scripts/valider_arbres_finaux.py` ; **OR** : `scripts/optimiser_reseaux.py`.

<div class="zones">
<div class="zone"><strong>1. IHM : tableau de bord Streamlit (4 pages)</strong>
<p><span class="st-livre">livré</span> IH-01 choisir un moteur et un sous-jeu (P1) ; IH-02 explorer les signaux (P3) ; IH-03 lecture cycle par cycle (P1) : boutons testés en fonctions pures, minuteur exercé seulement en démonstration, jamais répétée en navigateur ; IH-04 courbe de dégradation (P1) ; IH-05 RUL prédite contre vraie (P1) ; IH-06 intervalle de la RUL et sa couverture mesurée, sur chaque carte (P1) ; IH-07 alerte (P1) : seuil de 30 cycles, hypothèse non validée ; IH-08 influence des capteurs (P4) ; IH-09 comparer RMSE et score NASA (P2, valeurs préenregistrées, non recalculées à l'écran).</p></div>
<div class="zone"><strong>2. Interface partenaire</strong>
<p><span class="st-externe">externe</span> PA-01 dataset NASA C-MAPSS (`data/`).</p>
<p><span class="st-externe">externe</span> <span class="st-partiel">partiel</span> PA-02 bibliothèques ML/DL (`requirements-lock.txt`) ; SHAP absent, remplacé par les valeurs natives de XGBoost et LightGBM.</p>
<p><span class="st-livre">livré</span> PA-03 alertes vers une GMAO simulée (fichier `alertes_gmao.jsonl` ; alertes visibles dans l'encadré « Journal en direct », P1).</p></div>
<div class="zone"><strong>3. Sécurité</strong>
<p><span class="st-livre">livré</span> SE-03 validation des entrées (P1, import) ; SE-04 traçabilité (P1, encadré « Journal en direct »).</p>
<p><span class="st-partiel">partiel</span> SE-05 secrets : aucun secret manipulé, seul `.gitignore` agit.</p>
<p><span class="st-non-livre">non livré</span> SE-01 authentification, SE-02 rôles : démonstration locale, un seul utilisateur.</p></div>
<div class="zone"><strong>4. Cœur de métier (préparation, modèles, évaluation, service)</strong>
<p><span class="st-livre">livré</span> CO-01 charger les 4 sous-jeux, CO-03 variance nulle, CO-04 capteurs retirés, CO-05 régimes, CO-06 normalisation par régime, CO-07 lissage (P3) ; CO-08 cible RUL, CO-09 plafond à 125, CO-10 cible associée aux moteurs (P1, P3) ; CO-11 découpe par moteur (N2, VA) ; CO-12 variables, CO-16 séquences (N2) ; CO-13 XGBoost de référence, CO-14 comparaison des modèles classiques, CO-15 évaluation en régression, CO-21 RMSE, CO-22 score NASA (P2) ; CO-17 LSTM, CO-18 CNN 1D (P1, P2) ; CO-20 prédiction sur le test (P2, R) ; CO-24 comparaison par tests de Wilcoxon (N2) ; CO-26 capteurs les plus influents (P4) ; CO-27 flux simulé par rejeu d'un moteur (P1) ; CO-29 alertes (P1).</p>
<p><span class="st-partiel">partiel</span> CO-02, non testé : histogrammes de 2 capteurs sur FD001 seulement (N1, §3.4), notebook non rejoué. CO-23 Optuna règle les réseaux des 4 sous-jeux (N2, OR), mais les arbres de FD002 à FD004 gardent le réglage de FD001. CO-25 influence mesurée pour XGBoost et LightGBM seulement (P4). CO-28 intervalle : arbres calibrés à 90 %, couverture mesurée sur le test de 66,5 % à 84 % (86 % à 93 % pour les moteurs de vraie RUL au plus 125, 12 % à 33 % au-dessus) ; enveloppe des 5 LSTM non calibrée, 19 % à 48 % ([intervalles](../resultats/intervalles/README.md), P1). CO-30 orchestration : PD enchaîne 3 sous-processus, réseaux et Optuna lancés à la main. CO-31 mise à disposition : ni API ni base.</p>
<p><span class="st-non-livre">non livré</span> CO-19 Transformer (optionnel, jamais commencé).</p></div>
<div class="zone"><strong>5. Données</strong>
<p><span class="st-livre">livré</span> DO-01 données brutes (`data/`, versionnées).</p>
<p><span class="st-partiel">partiel</span> DO-02 données prétraitées : recalculées à chaque chargement, non stockées. DO-04 modèles : 40 poids `.pt` versionnés, 16 `.joblib` non versionnés, pas de table de versions. DO-05 prédictions et alertes dans `sorties/`, non versionné. DO-06 métriques : JSON et CSV de `docs/resultats/`, sans MLflow.</p>
<p><span class="st-non-livre">non livré</span> DO-03 séquences conservées : fenêtres construites à la volée.</p></div>
</div>

**Services ajoutés en cours de projet** (hors des 54, ou qui réalisent un service promis) : preuve anti-triche « Saboter les vols futurs » (P1, `tests/test_anti_triche.py`) ; 7e modèle « LSTM (1 réseau) » (P2) ; journal d'événements `src/journal.py` (réalise SE-04, DO-05 en partie, PA-03), qui liste aussi les fichiers de modèles lus et leur empreinte ; validation d'entrée renforcée (SE-03) : messages pour la virgule décimale et l'en-tête inconnu, avertissement pour une colonne constante aberrante, fichier d'un sous-jeu à un régime refusé sous un sous-jeu à six (aucun faux rejet sur 707 moteurs de test ; non détecté sous 10 cycles) ; ligne de statut réel sous le titre de chaque page ; pannes gérées (`tests/test_pannes.py`) : un `.pt` illisible rend le réseau indisponible, avec le nom du fichier ; un `.joblib` illisible est réentraîné et réécrit par « Tester un moteur » (avec avertissement), déclaré indisponible par « Expliquer » ; mais une corruption silencieuse au milieu d'un `.pt` n'est pas détectée ; rejeu `scripts/rejouer_pour_le_jury.py` ; mesures de latence, de chargement et de mémoire ; intégration continue Linux (document 102). SE-01, SE-02 et CO-19 sont écartés par l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md) (« Proposée », non validée par l'équipe) ; DO-03 par aucune décision écrite. L'ADR classe SE-05 et CO-31 en non livrés, la matrice en partiels : on suit la matrice.

**Référents et testeurs, désignés à la soutenance 1** (slide 3), repris tels quels, sans confirmation enregistrée depuis ; à confirmer par les personnes concernées. `git shortlog` montre 4 identités (75, 24, 12 et 1 commit) et aucun commit au nom de Dorline, d'Amine ni de Cédric, et [STATUS](../STATUS.md) ne les nomme pas : leur rôle n'est pas démontré par le dépôt.

| Groupe de services | Équipe de développement | Référent | Testeurs |
|---|---|---|---|
| Préparation des données | Matisse, Benjamin, Cédric | Benjamin | Cédric, Matisse |
| Construction de la cible RUL | Matisse, Gabriel | Matisse | Benjamin, Cédric |
| Modèles classiques | Gabriel, Matisse, Cédric | Gabriel | Matisse ; un second testeur manque sur le support |
| Modèles séquentiels | Matisse, Benjamin, Gabriel | Matisse | Cédric, Dorline |
| Validation, évaluation, comparaison | Amine, Dorline, Gabriel | Amine | Amine, Dorline |
| Tableau de bord et alertes | Dorline, Amine, Benjamin, Cédric | Dorline | Gabriel, Amine |

Code et documentation : écrits en grande partie avec Claude Code, dirigé par des membres de l'équipe ; relus par d'autres agents, sans relecture par un membre ([STATUS](../STATUS.md)).

## 2. État de l'art global

**Trois familles de méthodes.**

1. **Maintenance préventive** : remplacer les pièces à échéance fixe, sans lire l'état réel du moteur. Elle gaspille de la vie utile ou arrive trop tard. Non mesurée ici ; la référence la plus proche, la RUL moyenne : RMSE 43,07 sur FD001 ([README](../../README.md)).
2. **Apprentissage classique** : modèles à arbres (Random Forest, XGBoost, LightGBM) sur des variables construites à la main (lissage, écart à l'état neuf). C-MAPSS et le score asymétrique viennent de Saxena et al. 2008 ; dans 9 dépôts publics observés, Random Forest et XGBoost servent presque toujours de référence ([cahier des charges](../cahier_des_charges.md), §3). Ici, sur FD001 : XGBoost 12,78 sur le Mac arm64 (Apple M5 Pro) (12,44 sous Linux, 12,73 sur la machine de Matisse, [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), « Proposée »), Random Forest 13,14, LightGBM 12,76 ([incertitude](../resultats/incertitude/README.md)).
3. **Apprentissage profond séquentiel** : réseaux qui lisent une fenêtre de cycles consécutifs. Heimes 2008 (réseau récurrent) et Zheng et al. 2017 (LSTM) ouvrent la voie, sans chiffre ici ([cahier des charges](../cahier_des_charges.md)). Quatre articles donnent un RMSE sur FD001 ; références dans [`_modele.ipynb`](../../notebooks/resultats/_modele.ipynb) (4.4), valeurs dans [`src/evaluation_sous_jeu.py`](../../src/evaluation_sous_jeu.py).

| Source | Méthode | RMSE FD001 | Réserve de protocole |
|---|---|---|---|
| Babu 2016 | CNN, fenêtre de 15 cycles | 18,45 | nombre d'entraînements non précisé |
| Li 2018 | CNN profond, fenêtre de 30 | 12,61 | moyenne de 10 entraînements, plafond de RUL à 125 |
| Zhang 2022 | DAST, auto-attention (Transformer) | 11,43 | moyenne de 10, plafond à 125 |
| Huang 2023 | STAGNN, graphes et attention | 11,50 | moyenne de 10, plafond à 125 |
| **Ce projet** | ensemble de 5 LSTM | **11,16** [9,06 ; 13,47] contre la RUL brute, **10,09** contre la RUL plafonnée | moyenne des 5 réseaux seuls : 11,73, écart-type 0,24 ([04h_test.json](../resultats/04h/04h_test.json)) ; intervalle à 95 %, bootstrap sur 100 moteurs |

**Réserve sur la comparaison.** Aucun de ces articles ne dit si la vraie RUL du test est plafonnée avant le RMSE : nous donnons les deux. Sur FD001, notre valeur est du même ordre que DAST et STAGNN, sans protocole prouvé identique : nous ne revendiquons pas de les battre. L'intervalle de 11,16 contient leurs valeurs et celle de Li et al. : il décrit le choix des moteurs du test, non l'entraînement, et ne vaut pas test contre ces articles. Sur FD002 et FD004, DAST (15,25 ; 18,36) et STAGNN (13,81 ; 14,30) publient des RMSE sous le plancher d'un modèle parfait contre la RUL brute (18,32 et 19,53, `plancher_rmse_rul_brute`) : ils mesurent sans doute contre une RUL plafonnée. À comparer à nos RMSE plafonnés (10,62 ; 10,63 ; bruts : 22,38 ; 23,75). Sur FD003, DAST (11,32) et STAGNN (11,05) font mieux que nous (13,30 brute, 12,05 plafonnée).

**Place du projet, chiffres de test officiels** (une prédiction par moteur, au dernier cycle observé) :

- FD001 : l'ensemble de 5 LSTM (11,16 [9,06 ; 13,47], score NASA 227,2) a un RMSE plus bas que XGBoost (12,78 [10,61 ; 14,97], Mac) et que la moyenne (43,07). Deux méthodes distinctes. Bootstrap sur les moteurs (2 000 tirages, [incertitude](../resultats/incertitude/README.md)) : écart apparié −1,62 [−3,47 ; +0,15], contient 0, non concluant. Wilcoxon corrigé du notebook : p = 0,061 sur 21 paires, aucun écart significatif ([FD001.ipynb](../../notebooks/resultats/FD001.ipynb), §6). Critères de la soutenance 1 tenus (RMSE < 18,91, score < 1 082,6).
- Hors FD001, le gain n'est pas général (bootstrap, ensemble moins XGBoost) : FD002 −1,22 [−2,02 ; −0,44] et FD004 −0,92 [−1,72 ; −0,21], l'ensemble est meilleur ; FD003 +1,51 [−0,55 ; +3,77], XGBoost (11,78 contre 13,30) meilleur dans 92 % des tirages, non concluant ; FD004 : LSTM seul 23,03 contre 23,75 pour l'ensemble, +0,72 [+0,05 ; +1,37].
- Transformer non reproduit (CO-19 non livré) ; données simulées : valable pour C-MAPSS seulement.
