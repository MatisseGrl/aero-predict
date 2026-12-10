---
numero: 315
titre: Support de soutenance finale
pages_max: 10
date_redaction: 2026-12-09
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

## 1. Satisfaites : 57 exigences sur 80 ; 16 partielles, 6 non satisfaites, 1 non testée

**Problème.** Estimer la durée de vie restante (RUL, en cycles) d'un moteur d'avion à partir de ses capteurs ; surestimer est plus grave, le score NASA le pénalise davantage. Données NASA C-MAPSS **simulées** : aucun résultat ne vaut pour de vrais moteurs.

| Conformité aux 80 exigences | Strict | Indicatif (partielle = 0,5) |
|---|---|---|
| Périmètre initial | **57 / 80 = 71 %** | 81 % |
| Hors bonus (Phase 6, Transformer) | **55 / 73 = 75 %** | 85 % |

**Livré le 2026-12-09** : une API (EX-20 et CO-31 satisfaites). **Partiel** : image Docker construite en intégration continue, `docker compose up` jamais lancé (EX-24) ; rejeu sans appel de l'API ni base (EX-22) ; validation des entrées (SE-03), passée de satisfaite à partielle le 2026-12-09 : deux sous-jeux à un régime de vol sont indiscernables, et sous 10 cycles le nombre de régimes n'est pas fiable. **Non livré** : mise en ligne de l'API (Space refusé, hébergeur à décider), MLflow, authentification et rôles, base SQL, Transformer, séquences conservées (DO-03, écartées sans décision écrite ; les données prétraitées, DO-02, sont partielles). **Non satisfaites** : SE-01, SE-02, DO-03, CO-19, EX-19, EX-21. **Passée à satisfaite le 2026-12-09** : EX-13 (courbe d'apprentissage pour chaque famille), avec la courbe d'un LSTM de graine 42 ; le CNN 1D n'a ni courbe ni seuil (diapositive 8).

<p class="petit">80 exigences = 54 services (soutenance 1, 2026-10-01) + 24 exigences (rapport de prototypage, 2026-11-08) + 2 critères de réussite. Périmètre des autres lignes : ADR-0010, statut « Proposée », non validée par l'équipe. Sources : [matrice de conformité](../recette/matrice_conformite.md) (commit testé 22ee9cd, 536 tests réussis), [ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), [ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md) (proposée).</p>

</div>
<div class="diapo">

## 2. Architecture finale : ce qui existe, avec son statut réel

<span class="st-integre">implémenté et intégré</span> <span class="st-non-integre">implémenté, non intégré</span> <span class="st-simule">simulé</span> <span class="st-preenregistre">préenregistré</span> <span class="st-tiers">fourni par un tiers</span> <span class="st-non-fonctionnel">non fonctionnel</span>

**Hors ligne** (scripts lancés à la main) :

<div class="flux"><div class="boite"><strong>Données NASA</strong>`data/*.txt`<br><span class="st-tiers">tiers</span></div><div class="fleche"></div><div class="boite"><strong>Préparation</strong>régimes, lissage, variables<br><span class="st-integre">intégré</span></div><div class="fleche"></div><div class="boite"><strong>Arbres</strong>RF, XGBoost, LightGBM<br><span class="st-integre">intégré</span><br><strong>Réseaux, sans origine</strong>LSTM, CNN 1D, 8 modèles « sans origine », lancés à la main<br><span class="st-non-integre">non intégré</span></div><div class="fleche"></div><div class="boite"><strong>Artefacts</strong>`.joblib` (non versionnés), `.pt` (40) et `models/sans_origine/` (8), versionnés<br><span class="st-integre">intégré</span></div><div class="fleche"></div><div class="boite"><strong>Prédictions de test</strong>56 fichiers du contrat<br><span class="st-preenregistre">préenregistré</span></div></div>

**En direct** (mêmes fonctions d'inférence, appelées par l'application ou par l'API) :

<div class="flux"><div class="boite"><strong>Mesures d'un moteur</strong>rejeu, fichier importé, requête JSON<br><span class="st-simule">simulé</span></div><div class="fleche"></div><div class="boite"><strong>Garde-fous d'entrée</strong>format, plage, régimes<br><span class="st-integre">intégré</span></div><div class="fleche"></div><div class="boite"><strong>Inférence</strong>7 modèles « premier vol connu » ; 2 modèles « sans origine »<br><span class="st-integre">intégré</span></div><div class="fleche"></div><div class="boite"><strong>Intervalle, alerte, influence</strong>seuil 30 cycles<br><span class="st-integre">intégré</span></div><div class="fleche"></div><div class="boite"><strong>Application Streamlit</strong>5 pages, `localhost`<br><span class="st-integre">intégré</span></div><div class="boite"><strong>API FastAPI</strong>`/predire`, `/predict`, `/docs`<br><span class="st-integre">intégré</span></div></div>

**Autour** :

<div class="flux"><div class="boite"><strong>Journal</strong>`evenements.jsonl`<br><span class="st-integre">intégré</span></div><div class="boite"><strong>Boîte GMAO</strong>`alertes_gmao.jsonl`, fichier local<br><span class="st-simule">simulé</span></div><div class="boite"><strong>Image Docker</strong>construite et interrogée par le job « image »<br><span class="st-integre">intégré</span><br><strong>docker-compose.yml</strong>jamais lancé<br><span class="st-non-integre">non intégré</span></div><div class="boite"><strong>Outils de preuve</strong>rejeu, mesures, robustesse, incertitude, matrice, intégration continue<br><span class="st-integre">intégré</span></div><div class="boite"><strong>Base SQL, simulateur de flotte, MLflow, authentification, Transformer</strong><span class="st-non-fonctionnel">non fonctionnel (aucun code)</span></div></div>

- **Changé depuis la phase 2** : l'application et l'API sont deux processus indépendants, sans plateforme en ligne ; SHAP est remplacé par les contributions natives des arbres ; ajoutés : garde-fous d'entrée, journal, intervalle, page « Expliquer une prédiction », page « Estimer un nouveau moteur », API, modèles sans origine.
- **Services fonctionnels et composants** : tableau complet dans l'[architecture technique (208)](208_architecture_technique_consolidee.md) et l'[architecture fonctionnelle (101)](101_architecture_fonctionnelle_etat_de_l_art.md), à jour du 2026-12-09 (API, mode sans origine, image).

<p class="petit">Sources : 208 et 101 (statuts), [matrice](../recette/matrice_conformite.md), [ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), [ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), [api/principal.py](../../api/principal.py).</p>

</div>

<div class="diapo grand">

## 3. Produit : API et page « Estimer » prêtes, non mises en ligne

| Élément | État au 2026-12-09 | Preuve |
|---|---|---|
| API FastAPI : `/sante`, `/modeles`, `POST /predire`, `/predire/fichier`, `/moteurs-test/…`, `/docs` | **livrée** ; mêmes refus que l'application, chaque appel journalisé ; un avertissement par modèle indisponible, `/sante` « degrade » si un modèle présent est illisible, champ « fiabilité » (mode sans origine) | [tests/test_api.py](../../tests/test_api.py) |
| Page « Estimer un nouveau moteur » | **livrée** ; mode « sans origine » par défaut, son coût affiché à l'écran, estimation « peu fiable » sous 54 vols observés | [tests/test_page_estimer.py](../../tests/test_page_estimer.py) |
| Image Docker | **construite et interrogée** sous Linux, dans les 3 modes, par l'intégration continue (3 jobs verts, run 48310617517, tête cdc2b7f) | [tests.yml](../../.github/workflows/tests.yml) |
| Latence HTTP de l'API | **mesurée** en local, un processus, 240 appels par cas après 10 de chauffe : p95 de 68,4 ms (`/predire`, origine connue, moteur de 31 cycles), 48,5 ms (303 cycles), 11,3 et 18,8 ms (sans origine), 59,4 ms (`/predire/fichier`), 35,5 ms (`/sante`) ; **pour information** face à EX-23 (200 ms, autre geste), sans réseau réel ni appels simultanés | [mesures](../resultats/mesures/README.md) |
| `docker compose up` | **jamais lancé** : le moteur Docker est arrêté sur la machine de l'équipe | [déploiement](../deploiement.md) |
| Mise en ligne | **non faite** : le Space Hugging Face prévu a été refusé à la création le 2026-12-09 (les Spaces Docker demandent un abonnement PRO) ; **non mise en ligne, hébergement à décider** par l'équipe | [ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md) |

**Sécurité** : ni authentification ni limitation de débit ; corps de requête borné : refus 413 avant lecture quand sa taille est annoncée, 422 sinon ; aucune exception ni aucun chemin montré au client. À traiter avant d'ouvrir l'API à un public.

<p class="petit">Code de l'API et de l'image écrit avec Claude Code, relu par des agents ([ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md)), par aucun membre. L'image ne contient pas les arbres « premier vol connu » (231 Mo, non versionnés) : `/sante` liste les modèles présents. Sources : [déploiement](../deploiement.md), [api/principal.py](../../api/principal.py).</p>

</div>
<div class="diapo grand">

## 4. Neuf scénarios de démonstration, 36 minutes sur 45

Scénarios 1 à 3 et 6 observés le 2026-12-08, 7 à 9 le 2026-12-09 (durées des scénarios 4 à 6 mesurées le 2026-12-09), par un agent, sans navigateur sauf le scénario 1 (navigateur de l'outil de l'agent) : aucun n'a été joué dans un navigateur par un membre, aucune capture de plan B n'est versionnée.

| Scénario | Ce que le jury voit |
|---|---|
| 1. Nominal | FD001, moteur 34 : prédictions vol par vol, alerte au seuil de 30 cycles, journal |
| 2. Valeur ajoutée | 7 modèles comparés, intervalle et sa couverture, influence des capteurs |
| 3. Entrées refusées, sabotage, panne | fichier refusé, moteur très court, vols futurs sabotés sans effet, poids illisible |
| 4. Mesure en direct | `rejouer_pour_le_jury.py` : 100 moteurs de FD001 recalculés en 8,22 à 8,38 s (3 passages) |
| 5. À la demande | le jury choisit sous-jeu, moteur, seuil ou fichier |
| 6. Cas limite | FD004, moteur 25 : XGBoost surestime de 26 cycles, dit et non caché |
| 7. Moteur suivi en cours de vie | page « Estimer » : mêmes valeurs avec ou sans les premiers cycles en mode sans origine ; le mode « premier vol connu » refuse le fichier |
| 8. L'API | `uvicorn`, `/docs`, `POST /predire` : même réponse que la page ; calcul local, **non en ligne** |
| 9. Manipulations imprévues | réglage changé : résultat effacé ; bruit plausible accepté sans avertissement ; « Tester un moteur » refuse un suivi en cours de vie ; modèle illisible : réponse avec l'autre modèle, `/sante` « degrade » |

<p class="petit">Durées de la fiche 314 : 5, 5, 6, 2, 5, 4, 3, 3 et 3 minutes. Préenregistrés : vraie RUL, tableau « Comparer », couvertures, chiffres publiés ; simulés : flux de vols, boîte GMAO ; non montrés : image Docker (vérifiée en intégration continue seulement), base, authentification, MLflow, Transformer. Plan B : `notebooks/resultats/FD001.ipynb`. Résultats chiffrés, statuts et durées : [314 scénarios](314_scenarios_de_demonstration.md), [durées mesurées](../resultats/mesures/README.md).</p>

</div>
<div class="diapo">

## 5. Moteur suivi en cours de vie : « sans origine » varie d'au plus 1,88 de RMSE, au prix de 0,75 à 3,04 cycles et de 54 vols de suivi

<div class="deux">
<div style="flex: 1.3 1 0">

<img src="figures/fig_f_suivi_tardif_sans_origine.png" alt="Écart de RMSE à moteurs constants selon les cycles retirés au début, modèle sans origine et modèles actuels" style="width:100%">

</div>
<div>

- **Problème** : les modèles actuels supposent d'avoir vu le moteur neuf. L'usage visé (demande du 2026-12-09) ne connaît sûrement pas le premier vol ; aucun utilisateur ne l'a confirmé.
- **Solution** : dernière valeur lissée et pente de chaque capteur sur les W derniers vols : W = 50 (40 pour FD003), réglages Optuna en validation croisée. Invariance prouvée à 1e-9 près ([tests](../../tests/test_sans_origine.py)).
- **Ce que l'extension du protocole (lot 10, partielle) a changé** : le RMSE baisse (13,82 à 13,73 sur FD001) mais l'écart au suivi tardif passe de 0,116 à 1,884 cycle (21,63 pour les modèles actuels) ; diagnostic pli par pli : sur-apprentissage dans 17 plis sur 20 pour XGBoost ; avec les 10 derniers vols seulement, le rappel des alertes tombe à 19,8 % en validation croisée sur FD001 (88,5 % avec tout le suivi). Lot 12 : classifieur dédié, courbes, importance, 7 figures ; chiffres de test inchangés.
- **Arbitrage, décision de l'équipe, non tranchée** : précision avec un suivi long (W = 50) ou suivi plus court (W plus petit, moins précis) ; sous 54 vols, l'API et la page marquent l'estimation « peu fiable ».

| RMSE de test, XGBoost | K = 0, sans origine | K = 0, actuel | K = 100, sans origine | K = 100, actuel |
|---|---|---|---|---|
| FD001 | 13,73 | 12,78 | 13,08 | 19,98 |
| FD002 | 24,34 | 23,60 | 12,51 | 21,58 |
| FD003 | 14,82 | 11,78 | 11,11 | 19,75 |
| FD004 | 25,99 | 24,67 | 19,67 | 25,94 |

</div>
</div>

<p class="petit">K = cycles retirés au début (K = 0 : premier vol connu) ; à K = 100 il reste moins de moteurs : seule la figure compare à moteurs constants. Limites : pas de réseau sans origine ; protocole avancé, pas complet (entre autres : §3 partiel, ni recherche aléatoire ni validation croisée imbriquée, courbes de validation et permutation pour XGBoost seulement) ; 54 vols = W + 4, pas une mesure. Fichier inconnu : FD001 lu par le modèle de FD003, RMSE 11,10 contre 10,55 hors pli avec le modèle de FD001. Source : [résultats sans origine](../resultats/sans_origine/README.md) (commit aa2e9b8, arbre propre), [ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md) (proposée, complément du 2026-12-09).</p>

</div>
<div class="diapo grand">

## 6. Qualité technique : ce qui est prouvé par machine, et ce qui ne l'est pas

| Preuve | Résultat |
|---|---|
| Avec les modèles (Mac arm64) | **536 réussis**, 0 échec, 0 sauté, 285 s (commit testé `22ee9cd`) |
| Copie sans artefact | **410 réussis, 105 sautés** sur 515 (commit `2457ce4`, message du commit, non rejoué depuis ; un test sauté ne prouve rien) |
| Intégration continue (Linux x86_64) | **3 jobs verts** : tests (443 réussis, 93 sautés, soit 536), rejeu de FD001, image (run 48310617517, tête cdc2b7f, qui contient `22ee9cd` ; antérieurs : 48255399564 sur ee91f5e, 422 réussis, 93 sautés ; 48247747051) |
| XGBoost final de FD001, RMSE (score NASA) | Machine de Matisse **12,73** (223,5) ; Mac arm64 **12,78** (232,5) ; Linux **12,44** (210,1) |

- **XGBoost dépend de la plateforme** : cause non établie ; la tolérance de 0,10 (ADR-0009) est **infirmée** ; [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md), proposée. Rejoués à l'identique sous Linux : référence naïve, Random Forest, LightGBM, ensemble de 5 LSTM.
- **Remplacer un composant** : XGBoost par LightGBM, essayé dans une copie ; 2 lignes changées, l'entraînement s'arrête sur un chiffre figé, 12 tests échouent sur 495 ([rapport](../resultats/remplacement/README.md)). Un défaut de forme de sortie, corrigé au même commit (464fd11, [test](../../tests/test_remplacement.py)), n'apparaît pas dans le rapport.
- **Non détecté** : corruption silencieuse d'un `.pt`. **Non essayé** : Windows, une personne extérieure à l'équipe, `docker compose up`, la recette complète sur l'état final du code.

<p class="petit">Sources : [matrice](../recette/matrice_conformite.md) (22ee9cd), [STATUS](../STATUS.md), [tests.yml](../../.github/workflows/tests.yml), [tests/test_pannes.py](../../tests/test_pannes.py), [312](312_qualite_technique_et_integration.md) §4.</p>

</div>
<div class="diapo">

## 7. Indicateurs et objectifs : d'où vient chaque objectif

Mesures sur les tests officiels C-MAPSS, une prédiction par moteur à son dernier cycle. « Aucun objectif antérieur » : la grandeur a été mesurée sans cible écrite avant.

| Indicateur | Objectif, source, date | Résultat | Fichier |
|---|---|---|---|
| RMSE (cycles) | FD001 < 18,97 (cb523ed, 2026-09-21), puis < 18,91 (SC-01) : 9d15fe0, 2026-09-27, repris slide 1 de la soutenance 1 (2026-10-01, hors dépôt) | Ensemble LSTM : FD001 **11,16** [9,06 ; 13,47] ; FD002 22,38 ; FD003 13,30 ; FD004 23,75 | [incertitude](../resultats/incertitude/README.md) |
| Score NASA | FD001 < 1 053,9 (cb523ed), puis < 1 082,6 (SC-02) : mêmes sources | FD001 **227** [114 ; 421] | incertitude |
| Latence p95 (ms) | ≤ 200 : commit `0bf69cd`, 2026-11-04, écrit pour un autre geste, appliqué tel quel | pire p95 **27,2** (CNN 1D, FD003) ; appel HTTP de l'API, pour information : p95 de **11,3 à 68,4** (`/predire`) | [mesures](../resultats/mesures/README.md) |
| Couverture de l'intervalle | 90 % : fixé le 2026-12-08, avec la mesure | arbres **66,5 à 84 %** sur les 4 sous-jeux | [intervalles](../resultats/intervalles/README.md) |
| Surestimés de plus de 20 cycles, alertes manquées | aucun objectif antérieur ; 20 et 30 cycles sont des hypothèses de travail | FD001, ensemble LSTM : 4 surestimés sur 100 moteurs ; 0 alerte manquée sur 25 moteurs à vraie RUL au plus 30 | incertitude |
| Exigences satisfaites | aucun objectif antérieur | **71 %** strict (57 sur 80) | [matrice](../recette/matrice_conformite.md) |

<img src="figures/fig_a_score_nasa_references.png" alt="RMSE et score NASA de FD001 pour chaque modèle, face à une prédiction constante et à une prédiction au hasard" style="width:60%">

<p class="petit">Score NASA de FD001 : l'ensemble de 5 LSTM (227,2) est 148 fois sous la constante (33 629) et 492 fois sous le hasard (111 775, un seul tirage, graine 42, sans intervalle) ; entre modèles, les intervalles à 95 % se recouvrent. Latence : une seule machine, trois séries de 240 appels, étendue du p95 de 0,06 à 2,44 ms. Détail et limites : [311 indicateurs](311_indicateurs_de_performance.md).</p>

</div>

<div class="diapo">

## 8. Résultats avec leur incertitude, courbe d'apprentissage et seuil des LSTM

<div class="deux">
<div style="flex: 1 1 0">

<img src="figures/fig_b_rmse_incertitude.png" alt="RMSE de test par sous-jeu et par modèle, avec l'intervalle à 95 % par bootstrap sur les moteurs" style="width:100%">

</div>
<div style="flex: 1 1 0">

<img src="../figures/protocole_reseaux/FD001_plis2000/courbe_apprentissage_FD001.png" alt="Courbe d'apprentissage du LSTM retenu sur FD001 : RMSE, MAE et R2 d'entraînement et de validation selon le nombre de moteurs d'entraînement" style="width:100%">

</div>
</div>

- **FD001** : ensemble LSTM 11,16 [9,06 ; 13,47] contre XGBoost 12,78 [10,61 ; 14,97] ; écart apparié −1,62 [−3,47 ; +0,15], il contient 0 : **non concluant**. **FD002 et FD004** : l'ensemble est meilleur (−1,22 [−2,02 ; −0,44] et −0,92 [−1,72 ; −0,21]). **FD003** : XGBoost fait mieux dans 92 % des tirages, non concluant.
- **Deux méthodes, deux conclusions** : bootstrap sur les moteurs (2 000 tirages) ; Wilcoxon sur l'erreur absolue par moteur, corrigé par Bonferroni sur 21 paires : écart ensemble LSTM contre XGBoost significatif sur aucun sous-jeu (FD002 : p = 0,10, [notebook FD002](../../notebooks/resultats/FD002.ipynb) ; FD004 : p = 0,12, [notebook FD004](../../notebooks/resultats/FD004.ipynb), section 6).
- **Règle de départage de FD001 écrite après coup** : le choix entre 5 LSTM et 5 LSTM + 5 CNN 1D a été écrit après le calcul de nuit, sur la validation (écart de 0,02 cycle) ; elle écarte l'ensemble meilleur au test (10,97 contre 11,16). FD003 et FD004 : règle avant le calcul. FD002, calculé la même nuit que FD001 : écrite après, sans effet. La [Phase 4](../04_evaluation.md) §5 dit pour FD002 : même nuit que FD001, départage sans effet (version du 2026-12-09).
- **Courbe d'apprentissage (courbe en haut à droite : FD001, un LSTM de graine 42) et seuil d'alerte (ensemble de 5), découpage neuf de graine 2000** : baisse du RMSE de validation de 3/4 à tous les moteurs, pour un seuil de 0,3 écrit avant : −0,351 sur FD001 (aucune baisse, dans l'écart-type entre plis : 7,808 ± 1,231 puis 8,159 ± 0,886 ; sur les plis 42, +2,289, mais le point à 100 % y est celui du choix Optuna, optimiste), +0,666 (FD002), +0,588 (FD003), +0,183 (FD004) : plus de moteurs aideraient sur FD002 ; sur FD003, la baisse reste dans l'écart-type entre plis (8,818 ± 0,943 puis 8,230 ± 0,741). Seuil choisi en validation pour N = 30 : 29,8 / 31,0 / 30,3 / 33,5 cycles ; au test, précision / rappel 0,962 / 1,000, 0,968 / 1,000, 0,950 / 0,950 et 0,879 / 0,962 (FD001 à FD004). Seuil du produit inchangé : 30 ; le seuil choisi en validation n'est adopté par aucune décision écrite.

<p class="petit">Sources : [incertitude](../resultats/incertitude/README.md) (mesure faite une fois sur le test, rien choisi d'après) ; [protocole des réseaux](../resultats/protocole_reseaux/README.md) (commit b48af1d, arbre propre). Les précisions et rappels de validation sont en échantillon (le seuil est choisi sur ces prédictions) ; au test, un point par moteur. Les moteurs sont ceux que la recherche Optuna a vus : biais de sélection résiduel possible. Non fait : courbe et seuil du CNN 1D, classifieur dédié, stabilité du seuil sur d'autres découpages. XGBoost : valeur du Mac arm64, elle varie selon la plateforme (diapositive 6).</p>

</div>
<div class="diapo">

## 9. Limites et domaine de validité : mesurés, pas supposés

<div class="deux">
<div>

<img src="figures/fig_d_couverture_intervalle.png" alt="Couverture de l'intervalle selon la vraie RUL du moteur" style="width:100%">

</div>
<div>

- **Suivi commencé en retard** : les modèles « premier vol connu » perdent en précision (ensemble LSTM de 6,09 à 18,04 de RMSE sur les mêmes 56 moteurs de FD001 avec 100 cycles retirés). Le mode sans origine la réduit à 1,88 au plus, au prix de la diapositive 5.
- **Capteur figé** (`sensor_11`, 30 derniers cycles), ensemble LSTM : +3,1 de RMSE sur FD001 ; de 22,38 à 74,86 sur FD002 (82 % des cycles figés tombent dans un autre régime de vol).
- **Bruit d'un écart-type** sur `sensor_11` de FD002 : 120 moteurs sur 259 refusés à l'import.
- **Intervalle** : sous la cible de 90 % au total (66,5 à 84 %) ; au-dessus de 125, les arbres ne couvrent que 12 à 33 % des moteurs, l'enveloppe LSTM 0 à 1 %.
- **Sous-jeu détecté** : un fichier de FD001 est lu comme FD003 ; sous 10 cycles, le nombre de régimes n'est pas fiable.
- **Suivi court** (sans origine, FD001) : 10 vols, rappel des alertes 19,8 % en validation croisée (16 % au test, 25 moteurs à alerter) ; « peu fiable » sous 54 vols.
- **Données simulées** ; XGBoost dépend de la plateforme.

</div>
</div>

<p class="petit">Sources : [robustesse](../resultats/robustesse/README.md) (commit bb3c992), [intervalles](../resultats/intervalles/README.md) (commit ac8a9b2), [sans origine](../resultats/sans_origine/README.md) ; mesures sur le test, faites une fois, rien réglé d'après.</p>

</div>

<div class="diapo grand">

## 10. Transmission essayée par des machines seulement ; aucun document de la finale relu par un membre

- **Essayée par un agent** (Claude Code) dans une copie propre, plus l'intégration continue sous Linux. Aucun membre ni tiers ne l'a suivie ; ni Windows, ni navigateur réel.
- **Aucun document de la finale (101 à 315) n'a été relu par un membre.** Écrit avec Claude Code, dirigé par des membres ; deux jurys blancs d'agents : 77 corrections au premier, aucun critère au vert au second.
- **Document de Phase 4** ([04_evaluation](../04_evaluation.md)) : Phase validée le 2026-11-07, document écrit le 2026-12-09, non relu par l'équipe. Il révèle la règle de départage de FD001 écrite après coup et Random Forest et LightGBM réglés par Optuna sans code versionné, ni règle, ni confirmation. Il donne la courbe et le seuil du LSTM retenu (diapositive 8) ; CNN 1D non fait. Aucun modèle n'a le protocole complet.
- **Qui a fait quoi** : chaque membre présente sa part à l'oral ; ce support n'attribue aucune contribution.
- **Hypothèses infirmées** : « un réseau entraîné une fois représente le modèle » (CNN 1D du 03b : 17,3 à 21,3 selon la graine ; CNN 1D retenu, test FD001 : 11,68 à 15,78) ; « XGBoost redonne les mêmes arbres sur toute machine » (12,44 à 12,78) ; « le premier vol du moteur est connu » (infirmée par l'usage visé, non par un essai, demande de Benjamin du 2026-12-09 ; mesure : jusqu'à +21,63 de RMSE à moteurs constants).
- **Erreur et imprévu** : protection de `main` affirmée, non appliquée ; hébergement prévu refusé le 2026-12-09 (Space Docker payant) : API non mise en ligne, hébergement à décider.
- **Enseignement** : finir le protocole avant de proposer un modèle par défaut. Le protocole étendu, encore partiel, a changé la fenêtre (W de 30 à 50, 40 pour FD003) et révélé un sur-apprentissage. Un découpage déjà utilisé pour choisir rend la validation sans doute optimiste (FD001, mêmes plis : 7,50 contre 8,25 à 8,51 pour quatre autres graines) : compatible avec un biais de sélection, sans le prouver.

<p class="petit">À faire différemment (à confirmer par l'équipe) : tester sur une machine extérieure dès les premiers modèles ; ne déclarer une exigence vérifiée qu'avec une preuve versionnée (EX-10). 3 membres sans commit ; référents et testeurs non confirmés ; ADR-0009 à 0012 « Proposée ». Phase 5 : [05_explicabilite_dashboard](../05_explicabilite_dashboard.md), première version rédigée par Claude Code avec Matisse et à sa demande, phase en cours, non validée. Retour d'expérience proposé, à valider par l'équipe : [texte complet](../retour_experience.md). Sources : [kit 313](313_kit_de_transmission.md), [312](312_qualite_technique_et_integration.md), [STATUS](../STATUS.md).</p>

</div>
