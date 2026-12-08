---
numero: 101
titre: Architecture fonctionnelle et état de l'art global
pages_max: 2
date_redaction: 2026-12-08
orientation: portrait
---

## 1. Architecture fonctionnelle finale, état réel au 2026-12-08

Le template à 5 zones de la soutenance 1 est repris avec les 54 services de l'engagement initial, aucun n'a disparu. Bilan : <span class="st-livre">livré</span> 34 (dont IH-04, sans test), <span class="st-externe">externe</span> 1 (PA-01), <span class="st-partiel">partiel</span> 15 (dont PA-02, externe, et CO-02, non testé), <span class="st-non-livre">non livré</span> 4. Ce total de 54 reprend les 34 satisfaites, 14 partiellement satisfaites, 4 non satisfaites et 2 non testées de la matrice. Source des états : [exigences.csv](../exigences/exigences.csv) et [matrice de conformité](../recette/matrice_conformite.md) (commit 121f712, 248 tests réussis). Où le voir : **P1** page « Tester un moteur », **P2** « Comparer les modèles », **P3** « Explorer les signaux », **P4** « Expliquer une prédiction » (lancement : `streamlit run app/tableau_de_bord.py`) ; **N1** et **N2** : `notebooks/01_donnees.ipynb` et `02_choix_du_modele.ipynb` ; **R** : `scripts/rejouer_pour_le_jury.py` ; **PD** : `scripts/preparer_demo.py` ; **VA** : `scripts/valider_arbres_finaux.py` ; **OR** : `scripts/optimiser_reseaux.py`.

<div class="zones">
<div class="zone"><strong>1. IHM : tableau de bord Streamlit (4 pages)</strong>
<p><span class="st-livre">livré</span> IH-01 choisir un moteur et un sous-jeu (P1) ; IH-02 explorer les signaux (P3) ; IH-04 courbe de dégradation (P1), visible, non testée ; IH-06 intervalle de la RUL et sa couverture mesurée, sur chaque carte (P1) ; IH-08 influence des capteurs (P4) ; IH-09 comparer RMSE et score NASA (P2, valeurs préenregistrées, non recalculées à l'écran).</p>
<p><span class="st-partiel">partiel</span> IH-03 lecture cycle par cycle (P1) : minuteur non testé, les tests tournent sans navigateur ; IH-05 RUL prédite contre vraie (P1) : vérité calculée testée, bouton « Révéler la vraie RUL » non testé ; IH-07 alerte (P1) : règle testée, badge non testé, seuil de 30 non validé.</p></div>
<div class="zone"><strong>2. Interface partenaire</strong>
<p><span class="st-externe">externe</span> PA-01 dataset NASA C-MAPSS (`data/`).</p>
<p><span class="st-externe">externe</span> <span class="st-partiel">partiel</span> PA-02 bibliothèques ML/DL, listées dans `requirements-lock.txt` ; SHAP n'est ni listé ni importé (valeurs de Shapley natives de XGBoost et LightGBM).</p>
<p><span class="st-livre">livré</span> PA-03 alertes vers une GMAO simulée : fichier `alertes_gmao.jsonl`, visible dans l'encadré « Journal en direct » de P1.</p></div>
<div class="zone"><strong>3. Sécurité</strong>
<p><span class="st-livre">livré</span> SE-03 validation des entrées (P1, import d'un fichier) ; SE-04 traçabilité (journal).</p>
<p><span class="st-partiel">partiel</span> SE-05 secrets : aucun secret manipulé, seul `.gitignore` agit.</p>
<p><span class="st-non-livre">non livré</span> SE-01 authentification, SE-02 rôles : démonstration locale, un seul utilisateur.</p></div>
<div class="zone"><strong>4. Cœur de métier (préparation, modèles, évaluation, service)</strong>
<p><span class="st-livre">livré</span> CO-01 charger les 4 sous-jeux, CO-03 variance nulle, CO-04 capteurs retirés, CO-05 régimes, CO-06 normalisation par régime, CO-07 lissage (P3) ; CO-08 cible RUL, CO-09 plafond à 125, CO-10 cible associée aux moteurs (P1, P3) ; CO-11 découpe par moteur (N2, VA) ; CO-12 variables, CO-16 séquences (N2) ; CO-13 XGBoost de référence, CO-14 comparaison des modèles classiques, CO-15 évaluation en régression, CO-21 RMSE, CO-22 score NASA (P2) ; CO-17 LSTM, CO-18 CNN 1D (P1, P2) ; CO-20 prédiction sur le test (P2, R) ; CO-24 comparaison par tests de Wilcoxon (N2) ; CO-26 capteurs les plus influents (P4) ; CO-27 flux simulé par rejeu d'un moteur (P1) ; CO-29 alertes (P1).</p>
<p><span class="st-partiel">partiel</span> CO-02, non testé : histogrammes de 2 capteurs sur FD001 seulement (N1, §3.4), notebook non rejoué. CO-23 Optuna règle les réseaux des 4 sous-jeux (hors ligne, N2, OR), mais les arbres de FD002 à FD004 gardent le réglage de FD001. CO-25 influence mesurée pour XGBoost et LightGBM, pas pour l'ensemble LSTM ni le Random Forest (P4). CO-28 intervalle : arbres calibrés à 90 %, couverture mesurée sur le test de 67 % à 84 % ; enveloppe des 5 LSTM non calibrée, 19 % à 48 % (P1). CO-30 orchestration : PD enchaîne 3 sous-processus, l'entraînement et Optuna des réseaux restent lancés à la main. CO-31 mise à disposition : fichiers et application, ni API ni base.</p>
<p><span class="st-non-livre">non livré</span> CO-19 Transformer (optionnel, jamais commencé).</p></div>
<div class="zone"><strong>5. Données</strong>
<p><span class="st-livre">livré</span> DO-01 données brutes (`data/`, versionnées).</p>
<p><span class="st-partiel">partiel</span> DO-02 données prétraitées : recalculées à chaque chargement, non stockées. DO-04 modèles : 40 poids `.pt` versionnés, 16 `.joblib` non versionnés, pas de table de versions. DO-05 prédictions et alertes : archivées dans `sorties/`, non versionné. DO-06 métriques : JSON et CSV de `docs/resultats/` et base Optuna, sans MLflow.</p>
<p><span class="st-non-livre">non livré</span> DO-03 séquences conservées : fenêtres construites à la volée.</p></div>
</div>

**Services ajoutés en cours de projet** (hors des 54, ou qui réalisent un service promis) : preuve anti-triche « Saboter les vols futurs » (P1, `tests/test_anti_triche.py`) ; 7e modèle « LSTM (1 réseau) » et encadré « LSTM : 1 réseau ou 5 ? » (P2) ; journal d'événements `src/journal.py` (réalise SE-04, DO-05 en partie, PA-03) ; page « Expliquer une prédiction » (réalise IH-08, CO-25, CO-26) ; script de rejeu `scripts/rejouer_pour_le_jury.py` (recalcule en moins de 10 s les chiffres de test de FD001 et une latence) ; mesures de latence, de chargement et de mémoire `scripts/mesurer_performances.py` ; matrice de conformité générée. SE-01, SE-02 et CO-19 sont écartés par l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md) (statut « Proposée », non validée par l'équipe). DO-03 n'est couvert par aucune décision écrite. L'ADR classe SE-05 et CO-31 en non livrés, la matrice en partiels : la matrice est suivie ici.

**Référents et testeurs, désignés à la soutenance 1** (slide 3), repris tels quels, sans confirmation enregistrée depuis ; ils restent à confirmer ou à mettre à jour par les personnes concernées :

| Groupe de services | Équipe de développement | Référent | Testeurs |
|---|---|---|---|
| Préparation des données | Matisse, Benjamin, Cédric | Benjamin | Cédric, Matisse |
| Construction de la cible RUL | Matisse, Gabriel | Matisse | Benjamin, Cédric |
| Modèles classiques | Gabriel, Matisse, Cédric | Gabriel | Matisse ; un second testeur manque sur le support |
| Modèles séquentiels | Matisse, Benjamin, Gabriel | Matisse | Cédric, Dorline |
| Validation, évaluation, comparaison | Amine, Dorline, Gabriel | Amine | Amine, Dorline |
| Tableau de bord et alertes | Dorline, Amine, Benjamin, Cédric | Dorline | Gabriel, Amine |

La plus grande partie du code et de la documentation a été écrite avec des assistants IA (Claude Code), dirigés par des membres de l'équipe. Les lots du 2026-12-08 ont été relus par d'autres agents, sans relecture par un membre de l'équipe ([STATUS](../STATUS.md)).

## 2. État de l'art global

**Trois familles de méthodes.**

1. **Maintenance préventive** : remplacer les pièces à échéance fixe, sans lire l'état réel du moteur. Elle gaspille de la vie utile ou arrive trop tard. Le projet ne l'a pas mesurée ; la référence la plus proche est un prédicteur qui ignore les capteurs et répond toujours la RUL moyenne : RMSE 43,07 sur FD001 ([README](../../README.md)).
2. **Apprentissage classique** : modèles à arbres (Random Forest, XGBoost, LightGBM) sur des variables construites à la main (lissage, écart à l'état neuf). C-MAPSS et le score asymétrique viennent de Saxena et al. 2008 ; dans les 9 dépôts publics observés, Random Forest et XGBoost servent presque toujours de référence ([cahier des charges](../cahier_des_charges.md), section 3). Dans le projet, sur FD001 : XGBoost 12,73, Random Forest 13,14, LightGBM 12,76 ([README](../../README.md), [STATUS](../STATUS.md), entrée du 2026-11-07).
3. **Apprentissage profond séquentiel** : réseaux qui lisent une fenêtre de cycles consécutifs. Heimes 2008 (réseau récurrent) et Zheng et al. 2017 (LSTM) ouvrent la voie, nommés ici sans chiffre ([cahier des charges](../cahier_des_charges.md), références). Les quatre articles ci-dessous donnent un RMSE sur FD001 ; leurs références complètes et DOI sont dans [`_modele.ipynb`](../../notebooks/resultats/_modele.ipynb) (section 4.4), les valeurs dans [`src/evaluation_sous_jeu.py`](../../src/evaluation_sous_jeu.py).

| Source | Méthode | RMSE FD001 | Réserve de protocole |
|---|---|---|---|
| Babu, Zhao, Li 2016 | CNN, premier sur C-MAPSS, fenêtre de 15 cycles | 18,45 | nombre d'entraînements non précisé |
| Li, Ding, Sun 2018 | CNN profond (DCNN), fenêtre de 30 | 12,61 | moyenne de 10 entraînements, plafond de RUL à 125 |
| Zhang, Song, Li 2022 | DAST, double auto-attention de type Transformer | 11,43 | moyenne de 10, plafond à 125 |
| Huang, He, Sick 2023 | STAGNN, réseau de graphes avec attention | 11,50 | moyenne de 10, plafond à 125 |
| **Ce projet** | ensemble de 5 LSTM | **11,16** contre la RUL brute, **10,09** contre la RUL plafonnée | un ensemble de 5 réseaux ; moyenne des 5 réseaux pris seuls : 11,73, écart-type 0,24 ([04h_test.json](../resultats/04h/04h_test.json)) |

**Réserve sur la comparaison.** Aucun de ces articles ne dit si la vraie RUL du test est plafonnée avant le calcul du RMSE. Nous donnons donc les deux RMSE. Sur FD001, notre valeur est du même ordre que DAST et STAGNN, sans que le protocole soit prouvé identique : nous ne revendiquons pas de les battre. Sur FD002 et FD004, DAST (15,25 ; 18,36) et STAGNN (13,81 ; 14,30) publient des RMSE inférieurs au plancher d'un modèle parfait contre la RUL brute (18,32 et 19,53, calculés par `plancher_rmse_rul_brute`) : indice qu'ils mesurent contre une RUL plafonnée. Nos RMSE plafonnés (10,62 ; 10,63) sont alors la comparaison à lire (bruts : 22,38 ; 23,75). Sur FD003, DAST (11,32) et STAGNN (11,05) font mieux que nous, contre la RUL brute (13,30) comme contre la RUL plafonnée (12,05).

**Place du projet, chiffres de test officiels** (une prédiction par moteur, au dernier cycle observé) :

- FD001 : l'ensemble de 5 LSTM (11,16, score NASA 227,2) a un RMSE plus bas que XGBoost (12,73) et que la référence « moyenne » (43,07). Contre XGBoost, l'écart par moteur n'est pas significatif après correction (Wilcoxon, p = 0,061 sur 21 paires, [FD001.ipynb](../../notebooks/resultats/FD001.ipynb), §6). Les critères de la soutenance 1 sont tenus : RMSE inférieur à 18,91, score inférieur à 1 082,6.
- Hors FD001, le gain n'est pas général. FD003 : XGBoost (11,78) fait mieux que l'ensemble LSTM (13,30). FD004 : le LSTM seul de la démonstration (graine 42, 23,03) fait mieux que l'ensemble (23,75), avec 7 alertes manquées contre 5 ; la moyenne des 5 réseaux pris seuls (24,43) reste moins bonne que l'ensemble ([README](../../README.md), tableau des résultats ; [04h_fd004_test.json](../resultats/04h/04h_fd004_test.json)).
- Le Transformer et les réseaux à attention (DAST, STAGNN) ne sont pas reproduits (CO-19 non livré) : le projet ne compare que des LSTM et des CNN 1D, sans mesure face à l'attention.
- Les données sont simulées : tout résultat vaut pour C-MAPSS seulement.

<p class="petit">Sources : exigences.csv, matrice_conformite.md, docs/resultats/04h/ (versionnés) ; XGBoost 12,73 : src/config_modele.py, 12,78 mesuré sur le Mac de démonstration (ADR-0009, statut « Proposée »).</p>
