---
numero: 315
titre: Support de soutenance finale
pages_max: 10
date_redaction: 2026-12-08
orientation: paysage
---

<style>
/* une diapositive = une page : le saut de page suit chaque .diapo sauf la dernière */
.diapo { break-after: page; font-size: 11.5pt; }
.diapo:last-child { break-after: auto; }
.diapo h2 { font-size: 17pt; margin: 0 0 5pt; }
.diapo table { font-size: 10pt; }
.diapo p, .diapo li { font-size: 11.5pt; }
.diapo p.petit { font-size: 8pt; margin-top: 4pt; }
.diapo .boite { font-size: 9.5pt; }
.diapo .boite strong { font-size: 10pt; }
.diapo [class^="st-"] { font-size: 8.5pt; }
.diapo img { display: block; margin: 2pt auto; }
.deux { display: flex; gap: 8pt; align-items: flex-start; }
.deux > div { flex: 1 1 0; }
</style>

<div class="diapo">

## 1. Le problème, les engagements, ce qui est livré

**Problème.** Estimer la durée de vie restante (RUL, en cycles de vol) d'un moteur d'avion à partir de ses capteurs. Surestimer est plus grave que sous-estimer : le score NASA le pénalise davantage. Données NASA C-MAPSS, simulées : aucun résultat ne vaut pour de vrais moteurs.

**Engagement.** Soutenance 1 (2026-10-01) : 54 services fonctionnels et deux critères de réussite (RMSE, score NASA) ; rapport de prototypage (2026-11-08) : 24 exigences. La [matrice de conformité](../recette/matrice_conformite.md) suit 80 exigences : 55 satisfaites, 16 partiellement, 8 non satisfaites, 1 non testée (commit 86e2b5c).

| Taux de conformité | Strict (satisfaites seules) | Indicatif (partielle = 0,5) |
|---|---|---|
| Périmètre initial, 80 exigences | **55 / 80 = 69 %** | 63 / 80 = 79 % |
| Hors bonus (Phase 6 et Transformer), 73 exigences | **54 / 73 = 74 %** | 61,5 / 73 = 84 % |

| Ce qui n'est pas livré | Pourquoi | Preuve |
|---|---|---|
| Authentification et rôles (SE-01, SE-02) | démonstration locale, un seul utilisateur | [ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md) |
| API, base de données, Docker Compose, simulateur de flotte, MLflow (EX-20, EX-21, EX-24) | Phase 6, bonus du cahier des charges ; environ 28 heures estimées à 9 jours de la soutenance | ADR-0010 |
| Transformer (CO-19, EX-19) | option du cahier des charges | ADR-0010 |
| Données préparées conservées (DO-03) | fenêtres construites à la volée ; écartée par aucune décision écrite | [matrice](../recette/matrice_conformite.md) seule |
| 16 partielles, dont : intervalle (couverture sous la cible), influence des capteurs (arbres seulement), EX-10 (borne de k lue dans le test), EX-16 (XGBoost dépend de la plateforme) ; SHAP remplacé par les contributions natives des arbres | voir diapositives 8 et 9 | [matrice](../recette/matrice_conformite.md) |

<p class="petit">L'ADR-0010 a le statut « Proposée » : l'équipe ne l'a pas validée. La grille parle d'un « périmètre modifié » : l'équipe n'en a décidé aucun, le seul périmètre calculé en plus de l'initial est « hors bonus ». Sources : matrice de conformité (86e2b5c), ADR-0010.</p>

</div>

<div class="diapo">

## 2. Architecture finale : ce qui existe, avec son statut réel

<span class="st-integre">implémenté et intégré</span> <span class="st-non-integre">implémenté, non intégré</span> <span class="st-simule">simulé</span> <span class="st-preenregistre">préenregistré</span> <span class="st-tiers">fourni par un tiers</span> <span class="st-non-fonctionnel">non fonctionnel</span>

**Hors ligne** (scripts lancés à la main) :

<div class="flux"><div class="boite"><strong>Données NASA</strong>`data/*.txt`<br><span class="st-tiers">tiers</span></div><div class="fleche"></div><div class="boite"><strong>Préparation</strong>régimes, lissage, variables<br><span class="st-integre">intégré</span></div><div class="fleche"></div><div class="boite"><strong>Arbres</strong>RF, XGBoost, LightGBM<br><span class="st-integre">intégré</span><br><strong>Réseaux</strong>LSTM, CNN 1D, lancés à la main<br><span class="st-non-integre">non intégré</span></div><div class="fleche"></div><div class="boite"><strong>Artefacts</strong>`.joblib` (non versionnés), `.pt` (40, versionnés)<br><span class="st-integre">intégré</span></div><div class="fleche"></div><div class="boite"><strong>Prédictions de test</strong>56 fichiers du contrat<br><span class="st-preenregistre">préenregistré</span></div></div>

**En direct** (un seul processus `streamlit run`, appels de fonctions, aucun réseau entre composants) :

<div class="flux"><div class="boite"><strong>Mesures d'un moteur</strong>rejeu ou fichier importé<br><span class="st-simule">simulé</span></div><div class="fleche"></div><div class="boite"><strong>Garde-fous d'entrée</strong>format, plage, régimes<br><span class="st-integre">intégré</span></div><div class="fleche"></div><div class="boite"><strong>Inférence</strong>7 modèles, cycles 1 à t<br><span class="st-integre">intégré</span></div><div class="fleche"></div><div class="boite"><strong>Intervalle, alerte, influence</strong>seuil 30 cycles<br><span class="st-integre">intégré</span></div><div class="fleche"></div><div class="boite"><strong>Application</strong>4 pages<br><span class="st-integre">intégré</span></div><div class="fleche"></div><div class="boite"><strong>Navigateur</strong>localhost<br><span class="st-tiers">tiers</span></div></div>

**Autour** :

<div class="flux"><div class="boite"><strong>Journal</strong>`evenements.jsonl`<br><span class="st-integre">intégré</span></div><div class="boite"><strong>Boîte GMAO</strong>`alertes_gmao.jsonl`, fichier local<br><span class="st-simule">simulé</span></div><div class="boite"><strong>Outils de preuve</strong>rejeu, mesures, robustesse, incertitude, matrice, intégration continue<br><span class="st-integre">intégré</span></div><div class="boite"><strong>API, base SQL, Docker Compose, simulateur de flotte, MLflow, authentification, Transformer</strong><span class="st-non-fonctionnel">non fonctionnel (aucun code)</span></div></div>

- **Changé depuis la phase 2** : un processus unique remplace la plateforme en ligne ; SHAP est remplacé par les contributions natives des arbres ; ajoutés : garde-fous d'entrée, journal, intervalle, page « Expliquer une prédiction », statut réel affiché sous le titre de chaque page.
- **Services fonctionnels et composants** : tableau complet dans l'[architecture technique (208)](208_architecture_technique_consolidee.md) et l'[architecture fonctionnelle (101)](101_architecture_fonctionnelle_etat_de_l_art.md).

<p class="petit">Sources : 208 et 101 (statuts), [matrice](../recette/matrice_conformite.md), [ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md).</p>

</div>

<div class="diapo">

## 3. La démonstration : sept scénarios, 28 minutes sur 45

Chaque page de l'application affiche sous son titre le statut réel de ce qu'elle montre. Les résultats ci-dessous ont été **observés le 2026-12-08 sans serveur** (`streamlit.testing`) : aucun scénario n'a été joué dans un navigateur réel, aucune capture de plan B n'est versionnée.

| Scénario | Ce que le jury voit | Statut des éléments | Résultat observé |
|---|---|---|---|
| **1. Nominal** (5 min) | FD001, moteur 34 (203 vols) : lecture vol par vol, alerte, journal | prédictions, alerte, journal : <span class="st-livre">réel</span> ; flux de vols, GMAO : <span class="st-simule">simulé</span> ; vraie RUL : <span class="st-preenregistre">préenregistré</span> | vol 203, vraie RUL 7 : XGBoost 3,2, LSTM 6,0, CNN 1D 5,5 ; alerte (seuil 30) au vol 181 pour XGBoost et LSTM ; dès le vol 178 pour le CNN 1D, vraie RUL 32 : fausse alerte |
| **2. Valeur ajoutée** (5 min) | 7 modèles comparés, intervalle et sa couverture, influence des capteurs | contributions, bornes de l'intervalle : <span class="st-livre">réel</span> ; demi-largeur, couverture, tableau de « Comparer » : <span class="st-preenregistre">préenregistré</span> | FD001 : référence moyenne 43,07, XGBoost 12,78, LSTM (5 réseaux) 11,16 ; FD003 : XGBoost 11,78 devant le LSTM 13,30, à dire |
| **3. Situation dégradée** (4 min) | fichier refusé, moteur très court, vols futurs sabotés | <span class="st-livre">réel</span> | refus avec la ligne et la colonne fautives ; prédictions identiques avec futur vrai, multiplié par 1 000 ou effacé |
| **4. Mesure devant le jury** (2 min) | `python scripts/rejouer_pour_le_jury.py` : recharge les modèles, prédit les 100 moteurs de FD001, recalcule RMSE et score NASA | calcul : <span class="st-livre">réel</span> ; chiffres publiés, latence archivée : <span class="st-preenregistre">préenregistré</span> | 5,7 à 7,1 s sur 4 rejeux (314) ; LSTM 11,16 / 227,2, identique au rapport ; XGBoost 12,78 contre 12,73 publié (plateforme, diapositive 8) |
| **5. À la demande** (5 min) | le jury choisit sous-jeu, moteur, seuil, ou importe un fichier | <span class="st-livre">réel</span> ; flux de vols : <span class="st-simule">simulé</span> | premier chargement des modèles d'un sous-jeu : 0,88 à 1,52 s ([mesures](../resultats/mesures/README.md)) ; 3,1 s vues de la page (observation d'agent, non versionnée) |
| **6. Panne d'un artefact** (3 min) | un poids `.pt` illisible dans une copie de `models/` ; page « Tester un moteur » | avertissement et modèles restants : <span class="st-livre">réel</span> | la page s'ouvre ; le CNN 1D est indisponible, fichier nommé ; XGBoost et LSTM prédisent encore ; un `.joblib` illisible serait réentraîné (avertissement) |
| **7. Cas limite** (4 min) | FD004, moteur 25 (486 vols), puis suivi sans les 100 premiers vols | <span class="st-livre">réel</span> ; vraie RUL : <span class="st-preenregistre">préenregistré</span> | vol 486, vraie RUL 39 : XGBoost 65,1 (+26), LSTM 19,7, CNN 1D 14,8 : surestimation dite, non cachée |

**Plan B** : `notebooks/resultats/FD001.ipynb` (section 7), ou `rejouer_pour_le_jury.py --moteur 34`. **Non montré** : API, base, authentification, Docker, MLflow, Transformer (non livrés).

<p class="petit">Sources : [314 scénarios de démonstration](314_scenarios_de_demonstration.md) ; durée du rejeu : 5,7 à 7,1 s sur 4 rejeux, non faits sur la machine de démonstration (314).</p>

</div>

<div class="diapo">

## 4. Intégration et qualité : tests, intégration continue, pannes

| Preuve | Résultat | Source |
|---|---|---|
| Tests avec les modèles (Mac arm64) | **354 réussis**, 0 échec, 0 sauté, 201 s | [matrice](../recette/matrice_conformite.md), commit 86e2b5c |
| Tests sur une copie sans artefact | **268 réussis, 86 sautés**, 0 échec : un test sauté ne prouve rien | [STATUS](../STATUS.md), lot 5 |
| Intégration continue, Linux x86_64 (GitHub Actions) | **279 réussis, 75 sautés** (run 48158450930), vertes depuis `2291fa0` | [tests.yml](../../.github/workflows/tests.yml), STATUS |

- **Pannes testées** : un `.pt` illisible rend le réseau indisponible, nom du fichier affiché ; un `.joblib` illisible est réentraîné et réécrit par « Tester un moteur » (avertissement), indisponible sur « Expliquer » ; le test appelle `charger_modeles` sans entraînement, aucun test n'ouvre la page avec un fichier corrompu ([tests/test_pannes.py](../../tests/test_pannes.py)) ; un fichier d'un sous-jeu à un régime sous un sous-jeu à six est refusé, **sauf sous 10 cycles** (STATUS, lot 5).
- **Non détecté** : la **corruption silencieuse d'un `.pt`** (octets altérés au milieu).
- **Remplacer un composant** : essai côte à côte d'un LSTM seul à côté de l'ensemble de 5 réseaux ; XGBoost par LightGBM non fait. Parties touchées et vérification : [dossier 312](312_qualite_technique_et_integration.md), §4 ; temps de modification non estimé.

<p class="petit">Sources : matrice de conformité, STATUS, dossier 312 (interfaces, dette).</p>

</div>

<div class="diapo">

## 5. Indicateurs et objectifs : d'où vient chaque objectif

Mesures sur les tests officiels C-MAPSS, une prédiction par moteur à son dernier cycle. « Aucun objectif antérieur » : la grandeur a été mesurée sans cible écrite avant.

| Indicateur | Objectif, source, date | Résultat | Fichier |
|---|---|---|---|
| RMSE (cycles) | FD001 < 18,97 (cb523ed, 2026-09-21), puis < 18,91 (SC-01) : 9d15fe0, 2026-09-27, repris slide 1 de la soutenance 1 (2026-10-01, hors dépôt) | Ensemble LSTM : FD001 **11,16** [9,06 ; 13,47] ; FD002 22,38 ; FD003 13,30 ; FD004 23,75 | [incertitude](../resultats/incertitude/README.md) |
| Score NASA | FD001 < 1 053,9 (cb523ed), puis < 1 082,6 (SC-02) : mêmes sources | FD001 **227** [114 ; 421] | incertitude |
| Latence p95 (ms) | ≤ 200 : commit `0bf69cd`, 2026-11-04, écrit pour un autre geste, appliqué tel quel | pire p95 **27,2** (CNN 1D, FD003) | [mesures](../resultats/mesures/README.md) |
| Couverture de l'intervalle | 90 % : fixé le 2026-12-08, avec la mesure | arbres **66,5 à 84 %** sur les 4 sous-jeux | [intervalles](../resultats/intervalles/README.md) |
| Surestimés de plus de 20 cycles, alertes manquées | aucun objectif antérieur ; 20 et 30 cycles sont des hypothèses de travail | FD001, ensemble LSTM : 4 surestimés sur 100 moteurs ; 0 alerte manquée sur 25 moteurs à vraie RUL au plus 30 | incertitude |
| Exigences satisfaites | aucun objectif antérieur | **69 %** strict (55 sur 80) | [matrice](../recette/matrice_conformite.md) |

<img src="figures/fig_e_latence_p95.png" alt="Latence p95 de chaque modèle, un point par sous-jeu, face à l'objectif de 200 ms" style="width:72%">

<p class="petit">Détail et limites de chaque indicateur : [311 indicateurs](311_indicateurs_de_performance.md). Latence : une seule machine, trois séries de 240 appels, étendue du p95 entre séries de 0,06 à 2,44 ms.</p>

</div>

<div class="diapo">

## 6. Résultats avec leur incertitude : le classement ne tient pas partout

<img src="figures/fig_b_rmse_incertitude.png" alt="RMSE de test par sous-jeu et par modèle, avec l'intervalle à 95 % par bootstrap sur les moteurs" style="width:92%">

- **FD001** : ensemble LSTM 11,16 [9,06 ; 13,47] contre XGBoost 12,78 [10,61 ; 14,97] ; écart apparié −1,62 [−3,47 ; +0,15], il contient 0 : **non concluant**.
- **FD002 et FD004** : l'ensemble est meilleur (−1,22 [−2,02 ; −0,44] et −0,92 [−1,72 ; −0,21]). **FD003** : XGBoost fait mieux dans 92 % des tirages, non concluant.
- **Deux méthodes, deux conclusions** : ces intervalles viennent d'un bootstrap sur les moteurs (2 000 tirages) ; le test de Wilcoxon sur l'erreur absolue par moteur, corrigé par Bonferroni sur 21 paires, ne trouve l'écart ensemble LSTM contre XGBoost significatif sur aucun sous-jeu (FD002 : p = 0,10, [notebook FD002](../../notebooks/resultats/FD002.ipynb) ; FD004 : p = 0,12, [notebook FD004](../../notebooks/resultats/FD004.ipynb), section 6).

<p class="petit">Sources : [incertitude](../resultats/incertitude/README.md) (mesure faite une fois sur le test, rien choisi d'après). XGBoost : valeur du Mac arm64, elle varie selon la plateforme (diapositive 8).</p>

</div>

<div class="diapo">

## 7. Le score NASA face à deux références

<img src="figures/fig_a_score_nasa_references.png" alt="RMSE et score NASA de FD001 pour chaque modèle, face à une prédiction constante et à une prédiction au hasard" style="width:92%">

- **Lecture** : le score somme, par moteur, exp(−d/13) − 1 si on sous-estime et exp(d/10) − 1 si on surestime (d = prédite − vraie) : une grosse surestimation domine tout.
- **FD001** : l'ensemble de 5 LSTM (227,2) est 148 fois sous la constante (33 629) et 492 fois sous le hasard (111 775). Entre modèles, les intervalles à 95 % du score se recouvrent ([incertitude](../resultats/incertitude/README.md)).
- **Hasard** : un seul tirage uniforme entre 0 et 125 (graine 42), calculé par la baseline « Aléatoire uniforme » du dépôt ; sans intervalle.

<p class="petit">Sources : [incertitude.json](../resultats/incertitude/incertitude.json) ; score « au hasard » (111 775) : sortie de [notebooks/resultats/FD001.ipynb](../../notebooks/resultats/FD001.ipynb) ; [src/evaluation_sous_jeu.py](../../src/evaluation_sous_jeu.py), [incertitude_FD001_brut.csv](../resultats/incertitude/incertitude_FD001_brut.csv) (vraie RUL) ; figure : [scripts/generer_figures_livrables.py](../../scripts/generer_figures_livrables.py).</p>

</div>

<div class="diapo">

## 8. Reproductibilité : ce qui se rejoue, ce qui change d'une machine à l'autre

| XGBoost final de FD001, test officiel | RMSE | Score NASA |
|---|---|---|
| Machine de Matisse (plateforme non relevée) | 12,73 | 223,5 |
| Mac arm64 (Apple M5 Pro) | 12,78 | 232,5 |
| Linux x86_64 (GitHub Actions) | 12,44 | 210,1 |

Cycle par cycle, les prédictions diffèrent sur les 13 096 lignes de FD001 (jusqu'à 10,6 cycles). **Cause non établie** ; hypothèse non vérifiée : le sous-échantillonnage des réglages finaux. La tolérance de 0,10 de l'ADR-0009 est **infirmée** et remplacée par une référence par plateforme ([ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), proposée). Sous Linux, la référence naïve, Random Forest, LightGBM, XGBoost de base, l'ensemble de 5 LSTM et les 12 réseaux republiés depuis les poids versionnés redonnent les chiffres du Mac.

| Recette dans un environnement neuf (copie propre de `a3bb43b`, `requirements-lock.txt`, Mac) | Durée |
|---|---|
| Installation (1,5 Go) | 62 s |
| `scripts/preparer_demo.py` | 14 min 2 s |
| `scripts/valider_arbres_finaux.py` | 7 min 0 s |
| Même script avec `--complements` | 32 min 23 s |
| `pytest` : 248 réussis, 0 sauté (nombre de tests à ce commit) | non chronométré |
| `scripts/rejouer_pour_le_jury.py` | aucun écart ([STATUS](../STATUS.md), lot 5) ; durée non versionnée |

**Non essayé** : Windows, toute prise en main par une personne extérieure à l'équipe, la recette complète sur l'état final du code (elle date de `a3bb43b`).

<p class="petit">Sources : [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md) et son complément daté, [STATUS](../STATUS.md) (lots 4 et 5), [313 kit de transmission](313_kit_de_transmission.md).</p>

</div>

<div class="diapo">

## 9. Limites et domaine de validité : mesurés, pas supposés

<div class="deux">
<div>

<img src="figures/fig_c_robustesse_troncature.png" alt="RMSE selon le nombre de cycles retirés au début de l'historique" style="width:100%">

</div>
<div>

<img src="figures/fig_d_couverture_intervalle.png" alt="Couverture de l'intervalle selon la vraie RUL du moteur" style="width:100%">

</div>
</div>

- **Suivi commencé en retard** : sur les mêmes 56 moteurs de FD001, le RMSE de l'ensemble LSTM passe de 6,09 à 18,04 avec 100 cycles retirés (la variable « écart à l'état initial » suppose d'avoir vu le moteur neuf).
- **Capteur figé** (`sensor_11`, 30 derniers cycles), ensemble LSTM : +3,1 de RMSE sur FD001 ; de 22,38 à 74,86 sur FD002 (82 % des cycles figés tombent dans un autre régime de vol).
- **Bruit d'un écart-type** sur `sensor_11` de FD002 : 120 moteurs sur 259 refusés à l'import (sur FD002, l'écart-type global de `sensor_11` vaut 13,5 fois son écart-type dans un régime).
- **Intervalle** : sous la cible de 90 % au total (66,5 à 84 %) ; au-dessus de 125, les arbres ne couvrent que 12 à 33 % des moteurs, l'enveloppe LSTM 0 à 1 %. **Données simulées** ; XGBoost dépend de la plateforme.

<p class="petit">Sources : [robustesse](../resultats/robustesse/README.md) (commit bb3c992), [intervalles](../resultats/intervalles/README.md) (commit ac8a9b2) ; mesures sur le test, faites une fois, rien réglé d'après.</p>

</div>

<div class="diapo">

## 10. Transmission et retour d'expérience

<div class="deux">
<div>

**Transmission** ([kit 313](313_kit_de_transmission.md), 4 pages et [README](../../README.md))

- **Essayée par des machines seulement** : un agent (Claude Code) a rejoué la recette dans une copie propre, sur le Mac de l'équipe (diapositive 8) ; l'intégration continue tourne sous Linux. Aucun membre ni aucun tiers ne l'a suivie, aucune machine Windows, aucun scénario répété dans un navigateur réel.
- **Où commencer** : README, [STATUS](../STATUS.md), [matrice](../recette/matrice_conformite.md).
- **Qui a fait quoi** : chaque membre présente sa part à l'oral ; ce support n'attribue aucune contribution. 3 membres sans commit ; référents et testeurs non confirmés depuis la soutenance 1.
- **Écrit avec Claude Code**, dirigé par des membres. **Aucun document de la finale (101 à 315) n'a été relu par un membre** ; un jury blanc d'agents a relevé 77 corrections, aucun niveau vert.

</div>
<div>

**Retour d'expérience** ([texte complet](../retour_experience.md), proposé, à valider par l'équipe)

| Hypothèse infirmée | Mesure |
|---|---|
| un réseau entraîné une fois représente le modèle | CNN 1D : 17,3 à 21,3 selon la graine |
| XGBoost redonne les mêmes arbres sur toute machine | 12,44 à 12,78 selon la plateforme |

| Erreur | Coût |
|---|---|
| protection de `main` affirmée, non appliquée | aucune relecture externe |
| EX-10 déclarée vérifiée sans trace | passée non satisfaite le 2026-12-08, partielle aujourd'hui |

**À faire différemment** (déduit, à confirmer par l'équipe) : tester sur une machine extérieure dès les premiers modèles ; faire relire par un membre avant de présenter.

</div>
</div>

<p class="petit">Sources : [retour_experience.md](../retour_experience.md), [312 qualité](312_qualite_technique_et_integration.md) (historique git), [STATUS](../STATUS.md).</p>

</div>
