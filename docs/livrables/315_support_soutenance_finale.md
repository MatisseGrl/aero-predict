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
/* diapositives allégées : texte plus gros, lisible à distance */
.diapo.grand h2 { font-size: 22pt; margin-bottom: 10pt; }
.diapo.grand p, .diapo.grand li { font-size: 15pt; }
.diapo.grand table, .diapo.grand th, .diapo.grand td { font-size: 14pt !important; }
.diapo.grand p.petit { font-size: 9pt; margin-top: 10pt; }
.deux { display: flex; gap: 8pt; align-items: flex-start; }
.deux > div { flex: 1 1 0; }
</style>

<div class="diapo grand">

## 1. Satisfaites : 55 exigences sur 80 ; 16 partielles, 8 non satisfaites, 1 non testée

**Problème.** Estimer la durée de vie restante (RUL, en cycles) d'un moteur d'avion à partir de ses capteurs ; surestimer est plus grave, le score NASA le pénalise davantage. Données NASA C-MAPSS **simulées** : aucun résultat ne vaut pour de vrais moteurs.

| Conformité aux 80 exigences | Strict | Indicatif (partielle = 0,5) |
|---|---|---|
| Périmètre initial | **55 / 80 = 69 %** | 79 % |
| Hors bonus (Phase 6, Transformer) | **54 / 73 = 74 %** | 84 % |

**Non livré** : authentification et rôles ; API, base SQL, Docker Compose, simulateur de flotte, MLflow (Phase 6, bonus) ; Transformer ; données préparées conservées (écartées sans décision écrite). **16 partielles, 8 non satisfaites, 1 non testée** : détail dans la matrice.

<p class="petit">80 exigences = 54 services (soutenance 1, 2026-10-01) + 24 exigences (rapport de prototypage, 2026-11-08) + 2 critères de réussite. Périmètre des autres lignes : ADR-0010, statut « Proposée », non validée par l'équipe ; il ne couvre pas les données préparées. Sources : [matrice de conformité](../recette/matrice_conformite.md) (commit 86e2b5c), [ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md).</p>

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

<div class="diapo grand">

## 3. Sept scénarios de démonstration, 28 minutes sur 45

Observés le 2026-12-08 **sans serveur** (`streamlit.testing`) : aucun scénario n'a été joué dans un navigateur réel, aucune capture de plan B n'est versionnée.

| Scénario | Ce que le jury voit |
|---|---|
| 1. Nominal | FD001, moteur 34 : prédictions vol par vol, alerte au seuil de 30 cycles, journal |
| 2. Valeur ajoutée | 7 modèles comparés, intervalle et sa couverture, influence des capteurs |
| 3. Situation dégradée | fichier refusé, moteur très court, vols futurs sabotés sans effet |
| 4. Mesure en direct | `rejouer_pour_le_jury.py` : recalcul des 100 moteurs de FD001 ; durée mesurée : `docs/resultats/mesures/` |
| 5. À la demande | le jury choisit sous-jeu, moteur, seuil ou fichier |
| 6. Panne d'un artefact | un poids illisible : le réseau est indisponible, les autres prédisent |
| 7. Cas limite | FD004, moteur 25 : XGBoost surestime de 26 cycles, dit et non caché |

<p class="petit">Préenregistrés : vraie RUL, tableau « Comparer », couvertures, chiffres publiés ; simulés : flux de vols, boîte GMAO ; non montré : API, base, authentification, Docker, MLflow, Transformer (non livrés). Plan B : `notebooks/resultats/FD001.ipynb`. Résultats chiffrés, statuts et durées : [314 scénarios](314_scenarios_de_demonstration.md).</p>

</div>
<div class="diapo grand">

## 4. Les tests passent, mais un test sauté ne prouve rien

| Preuve | Résultat |
|---|---|
| Avec les modèles (Mac arm64) | **354 réussis**, 0 échec, 0 sauté |
| Copie sans artefact | **268 réussis, 86 sautés**, 0 échec |
| Intégration continue (Linux x86_64) | **279 réussis, 75 sautés** |

- **Pannes testées** : un `.pt` illisible rend le réseau indisponible, fichier nommé ; un `.joblib` illisible est réentraîné, avec avertissement.
- **Non détecté** : corruption silencieuse d'un `.pt` ; mauvais sous-jeu sous 10 cycles. **Non testé** : la page ouverte avec un fichier corrompu.

<p class="petit">Remplacer un composant : LSTM seul ajouté à côté de l'ensemble (pas un remplacement en service) ; XGBoost par LightGBM non réalisé ; temps non estimé, voir [312](312_qualite_technique_et_integration.md) §4. Sources : [matrice](../recette/matrice_conformite.md) (86e2b5c), [STATUS](../STATUS.md) lot 5, [tests.yml](../../.github/workflows/tests.yml), [tests/test_pannes.py](../../tests/test_pannes.py).</p>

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

<div class="diapo grand">

## 8. XGBoost donne 12,44 à 12,78 selon la plateforme : référence par plateforme

| XGBoost final de FD001, test officiel | RMSE | Score NASA |
|---|---|---|
| Machine de Matisse (plateforme non relevée) | 12,73 | 223,5 |
| Mac arm64 (Apple M5 Pro) | 12,78 | 232,5 |
| Linux x86_64 (GitHub Actions) | 12,44 | 210,1 |

- **Cause non établie** ; hypothèse non vérifiée : le sous-échantillonnage. La tolérance de 0,10 (ADR-0009) est **infirmée** ; [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), proposée.
- **Rejoué à l'identique** sous Linux : référence naïve, Random Forest, LightGBM, ensemble de 5 LSTM.
- **Non essayé** : Windows, une personne extérieure à l'équipe, la recette complète sur l'état final du code (elle date de `a3bb43b`).

<p class="petit">Durées de la recette et du rejeu : [STATUS](../STATUS.md) lots 4 et 5, [313 kit](313_kit_de_transmission.md) ; durée mesurée : `docs/resultats/mesures/`. Sources : ADR-0011, STATUS.</p>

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

<div class="diapo grand">

## 10. Transmission essayée par des machines seulement ; aucun document de la finale relu par un membre

- **Essayée par un agent** (Claude Code) dans une copie propre, plus l'intégration continue sous Linux. Aucun membre ni tiers ne l'a suivie ; ni Windows, ni navigateur réel.
- **Aucun document de la finale (101 à 315) n'a été relu par un membre.** Écrit avec Claude Code, dirigé par des membres ; un jury blanc d'agents a relevé 77 corrections, aucun niveau vert.
- **Qui a fait quoi** : chaque membre présente sa part à l'oral ; ce support n'attribue aucune contribution.
- **Hypothèses infirmées** : « un réseau entraîné une fois représente le modèle » (CNN 1D : 17,3 à 21,3 selon la graine) ; « XGBoost redonne les mêmes arbres sur toute machine » (12,44 à 12,78).
- **Erreur** : protection de `main` affirmée, non appliquée ; coût : aucune relecture externe pendant la période solo.

<p class="petit">À faire différemment (à confirmer par l'équipe) : tester sur une machine extérieure dès les premiers modèles ; ne déclarer une exigence vérifiée qu'avec une preuve versionnée (EX-10). 3 membres sans commit ; référents et testeurs non confirmés. Retour d'expérience proposé, à valider par l'équipe : [texte complet](../retour_experience.md). Sources : [kit 313](313_kit_de_transmission.md), [312](312_qualite_technique_et_integration.md), [STATUS](../STATUS.md).</p>

</div>
