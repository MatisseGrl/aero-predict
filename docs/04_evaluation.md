# Phase 4 — Évaluation (protocole d'évaluation, FD001 à FD004)

**Statut** : terminée. Marquée comme telle à la demande de Matisse le 2026-11-07 (entrée « Phase 4 marquée terminée » de [`STATUS.md`](STATUS.md)), avec des limites écrites, reprises en section 4.

**Rédaction** : ce document a été écrit le 2026-12-09, après cette validation, par un assistant IA, à partir des seules sources versionnées citées. Aucun membre de l'équipe ne l'a relu à cette date. Il n'écrit « évalué » pour aucun modèle : le protocole est partiel pour chacun (section 4). Les mots « mesuré » et « comparé » disent ce qui a été calculé.

**Termes utilisés** (explication courte) :
- **RUL** (*Remaining Useful Life*) : nombre de vols (cycles) qu'il reste à un moteur avant la panne.
- **RMSE** : erreur moyenne en cycles, qui pénalise davantage les grosses erreurs. **RMSE brut** : contre la vraie RUL du test. **RMSE plafonné** : contre cette RUL ramenée à 125 au plus, comme la cible d'entraînement ([Phase 2](02_target_engineering.md)).
- **Score NASA** : somme de pénalités asymétriques (Saxena et al., 2008) ; surestimer la RUL coûte plus cher que la sous-estimer.
- **Validation croisée par moteur** : les moteurs d'entraînement sont répartis en 5 groupes ; chaque groupe sert une fois de validation, et un moteur n'est jamais des deux côtés.
- **Test officiel** : `test_FD00X.txt` avec `RUL_FD00X.txt`, une prédiction par moteur, à son dernier cycle observé.
- **Prédictions hors-pli** : prédiction d'un moteur par un modèle qui ne l'a pas vu à l'entraînement.
- **Test de Wilcoxon apparié** : compare deux modèles moteur par moteur, sans supposer une loi normale. **Correction de Bonferroni** : la p-valeur est multipliée par le nombre de comparaisons faites.
- **AUC** (aire sous la courbe ROC) : probabilité de classer un moteur proche de la panne avant un moteur sain ; 0,5 correspond au hasard. **Précision moyenne** : résumé de la courbe précision-rappel.
- **MAE** : erreur absolue moyenne, en cycles. **R²** : part de la variation expliquée (0 = pas mieux que la moyenne).
- **Précision** : part des alertes qui sont justifiées. **Rappel** : part des moteurs proches de la panne qui sont détectés.
- **Ablation** : retirer ou ajouter une famille de variables pour mesurer ce qu'elle apporte.
- **LSTM** et **CNN 1D** : réseaux de neurones qui lisent une fenêtre de cycles. **Ensemble de 5 réseaux** : moyenne des prédictions de 5 réseaux (graines 42 à 46). **Graine** : nombre qui fixe le tirage aléatoire, pour rejouer le même calcul.
- **Courbe d'apprentissage** : erreur selon le nombre de moteurs d'entraînement. **Courbe de validation** : erreur selon un réglage (ex. profondeur). **Arrêt précoce** : on arrête l'entraînement quand la validation ne progresse plus.
- **Test t apparié** et **p-valeur** : le test compare deux modèles moteur par moteur ; la p-valeur est la probabilité d'un écart aussi grand si les deux modèles étaient équivalents (petite = écart peu dû au hasard).
- **Ridge** : régression linéaire avec pénalité sur les coefficients, utilisée comme baseline. **Quantile** / **95e centile** : valeur sous laquelle se trouve cette part des cas. **Kurtosis** : mesure du poids des valeurs extrêmes d'une série.
- **Bootstrap** : on retire au hasard, avec remise, des moteurs de test pour voir de combien le chiffre varie.
- **Optuna (TPE)** : bibliothèque de recherche d'hyperparamètres qui choisit chaque essai d'après les précédents. **Validation croisée imbriquée** : une recherche de réglages à l'intérieur de chaque pli, pour que la validation n'ait pas servi à choisir. **Biais d'optimisme** : un réglage choisi sur une validation y paraît meilleur qu'il ne l'est ailleurs.

## 1. Contexte

La Phase 3 avait présenté le XGBoost de FD001 presque seulement avec le RMSE et le score NASA. Le 2026-11-04, Matisse a relu le cours *Introduction to ML* et relevé les manques : pas de métrique de classification, pas de courbe d'apprentissage, pas d'optimisation des hyperparamètres, une seule famille de features, un seul modèle. Le tableau de ces constats est dans la section 0 de [`protocole_evaluation.md`](protocole_evaluation.md).

[ADR-0007](decisions/0007-protocole-evaluation-obligatoire.md) (statut « Acceptée », 2026-11-04) en tire une règle : tout modèle du projet est évalué selon [`protocole_evaluation.md`](protocole_evaluation.md), en entier, sur les quatre sous-jeux. La règle 11 d'[`AGENTS.md`](../AGENTS.md) rend ce protocole non négociable et demande de signaler soi-même chaque étape qui manque. Ce document applique cette règle : la section 4 dit, famille de modèles par famille de modèles, ce qui est fait, partiel ou non fait.

Parcours, daté dans [`STATUS.md`](STATUS.md) :
- 2026-11-04 : protocole écrit ; premier prototype de comparaison de modèles (Benjamin) ; extension à FD002-FD004 et au deep learning.
- 2026-11-05 : variable « écart à l'état initial » (`ecartinit_20`) testée sur les 6 modèles ; protocole appliqué à FD001 ; modèles à arbres finaux dans la démonstration.
- 2026-11-06 et 2026-11-07 : recherche Optuna des réseaux (LSTM, CNN 1D) sur FD001 et FD002 ; résultats figés ; poids sauvegardés.
- 2026-11-07 : Phase 4 marquée terminée.

## 2. Méthode

Le détail de chaque règle est dans [`protocole_evaluation.md`](protocole_evaluation.md) ; il n'est pas recopié ici. Ce qui a été appliqué, avec l'endroit où le relire :

| Point du protocole | Ce qui a été fait | Où le relire |
|---|---|---|
| §1 Cadre de validation | `GroupKFold(n_splits=5, shuffle=True, random_state=42)` par moteur, mêmes plis pour les modèles comparés, vérifié par `assert` à chaque pli. Test officiel réservé au rapport final. | [`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb), section 3 |
| §2 Références | Cinq baselines : moyenne, médiane, constante 125, tirage aléatoire, Ridge. | [`resultats/_modele.ipynb`](../notebooks/resultats/_modele.ipynb), sections 3 et 4 |
| §3 Métriques de régression | MAE, MSE, RMSE, R², erreur absolue médiane, erreur maximale, biais, score NASA (somme et moyenne), surestimations de plus de 20 cycles, MAPE ; erreur par tranche de vraie RUL. Chaque métrique est dite gardée ou écartée (la MAPE et le MSE sont écartés, avec la raison). | `_modele.ipynb`, sections 3.1, 3.2, 4.1, 4.2 |
| §4 Classification | « Panne dans les N prochains cycles ? » pour N = 15, 30 et 50 : matrice de confusion, accuracy, précision, rappel, F1, ROC et AUC, précision-rappel. Alerte dérivée de la régression (alerte si RUL prédite ≤ seuil). | `_modele.ipynb`, section 5 ; [`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb), section 13 |
| §5 Diagnostics | Erreur train contre validation pli par pli ; courbes de validation ; courbe d'apprentissage selon le nombre de moteurs. | `02_choix_du_modele.ipynb`, sections 11 et 12 ; courbes de validation `max_depth` et `n_estimators` : [`evolution.ipynb`](../notebooks/evolution.ipynb), étape 5, et [`03_modelisation.md`](03_modelisation.md), section 6 ; `_modele.ipynb`, section 3.1 |
| §6 Hyperparamètres | Optuna (TPE, graine 42) dans la validation croisée, règle de décision écrite avant les résultats, confirmation sur découpages par moteur neufs. | `02_choix_du_modele.ipynb`, sections 8, 9 et 10 |
| §7 Features | Ablation par famille, une à la fois, avec hypothèses écrites avant les tests. | `02_choix_du_modele.ipynb`, sections 6 et 7 |
| §8 Comparaison | Test de Wilcoxon apparié par moteur, avec correction de Bonferroni, sur le test et en validation. | `_modele.ipynb`, section 6 |

**Règle de décision d'un réglage des réseaux (04h)** (écrite avant les résultats, appliquée par `scripts/optimiser_reseaux.py` et testée par `test_decisions_de_confirmation_optuna_suivent_la_regle`, voir [`matrice_conformite.md`](recette/matrice_conformite.md), ligne CO-23) : un candidat remplace la référence si son gain moyen de RMSE de validation est d'au moins 0,3 cycle, s'il est meilleur sur 3 découpages neufs sur 3 (graines 1000 à 1002), et si le test de Wilcoxon apparié donne p < 0,05.

Les arbres (04d, 04f) avaient une autre règle : gain d'au moins 0,3 cycle sur 10 découpages neufs (graines 1000 à 1009), t apparié et Wilcoxon p < 0,05, score NASA non dégradé ([`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb), sections 9.1 et 9.2). Pour les variables (04e) : gain d'au moins 0,30, meilleur sur au moins 12 couples (graine, pli) sur 15, score NASA non dégradé de plus de 5 % (section 6 du même notebook).

**Trois protocoles de validation coexistent** (à ne pas confondre) :
- les arbres, et les réseaux du notebook 03b, sont validés sur les mêmes 5 plis (graine 42) ;
- les réseaux du notebook 04h sont validés sur 3 découpages par moteur neufs (graines 1000 à 1002), et leurs prédictions hors-pli n'ont pas été enregistrées ([`_modele.ipynb`](../notebooks/resultats/_modele.ipynb), section 3). Les arbres ont aussi été validés sur ces 3 découpages (`scripts/valider_arbres_finaux.py --complements`) pour que les moyennes se comparent, mais la comparaison statistique n'est pas appariée ;
- depuis le 2026-12-09, l'ensemble de 5 LSTM a des prédictions hors pli sur 5 plis par moteur de graine 2000 (4 sous-jeux) et, pour FD001, sur les plis de graine 42 ([`resultats/protocole_reseaux/`](resultats/protocole_reseaux/README.md), section 3.4).

**Validation et test ne mesurent pas la même chose** ([protocole §1](protocole_evaluation.md), point 5) : la validation porte sur tous les cycles des moteurs mis de côté, avec une cible plafonnée à 125 ; le test porte sur un point par moteur, contre la vraie RUL non plafonnée. Leurs chiffres ne se comparent pas directement.

## 3. Résultats

### 3.1 Chiffres de test par modèle et par sous-jeu

Test officiel, une prédiction par moteur. Chaque case : RMSE brut (en cycles) / score NASA (somme). Source unique des cases : [`resultats/incertitude/README.md`](resultats/incertitude/README.md), tableaux de chaque sous-jeu (mesure du 2026-12-08, valeurs ponctuelles ; le score NASA y est arrondi à l'entier). Les chiffres de l'ensemble de 5 LSTM sont aussi dans [`resultats/04h/`](resultats/04h/README.md) (`04h*_test.json`).

| Modèle | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Référence naïve (RUL moyenne) | 43,07 / 33 629 | 54,08 / 153 229 | 45,07 / 57 950 | 54,90 / 189 683 |
| Random Forest | 13,14 / 243 | 23,90 / 4 326 | 12,34 / 256 | 25,18 / 3 857 |
| XGBoost | 12,78 / 233 | 23,60 / 4 395 | 11,78 / 246 | 24,67 / 3 715 |
| LightGBM | 12,76 / 235 | 23,73 / 4 600 | 12,14 / 256 | 24,82 / 3 763 |
| LSTM, 1 réseau (graine 42) | 11,46 / 213 | 23,86 / 4 661 | 13,37 / 360 | 23,03 / 2 991 |
| **LSTM, ensemble de 5 réseaux (modèle retenu, voir la réserve sous le tableau)** | **11,16 / 227** | **22,38 / 3 433** | **13,30 / 354** | **23,75 / 3 529** |
| CNN 1D (graine 42) | 11,68 / 189 | 23,89 / 4 437 | 11,92 / 266 | 26,83 / 5 288 |

Réserve sur « modèle retenu » : retenu par la règle du 04h ; pour FD003 et FD004, décision de l'équipe attendue, voir section 5.

Lecture, avec les limites déjà écrites dans le [README](../README.md) :
- Tous les modèles appris ont un RMSE au moins deux fois plus petit que la référence naïve.
- L'ensemble de 5 LSTM a le plus petit RMSE de ce tableau sur FD001 et FD002. Sur FD004, le LSTM seul (23,03) fait mieux que l'ensemble (23,75), qui devance les arbres (24,67 à 25,18). Sur FD003, l'ensemble (13,30) est derrière les trois arbres (11,78 à 12,34) et le CNN 1D (11,92) ; seul le LSTM à 1 réseau (13,37) fait moins bien.
- XGBoost sur FD001 donne 12,78 sur le Mac de génération, 12,73 sur la machine d'origine et 12,44 sous Linux, avec le même code et un cœur. La cause n'est pas établie ([ADR-0011](decisions/0011-reference-xgboost-par-plateforme.md), « Proposée »).
- Le RMSE brut de FD002 et FD004 est tiré par les moteurs dont la vraie RUL dépasse 125, que les modèles ne prédisent pratiquement pas (la cible est plafonnée à 125) : 57 moteurs de test sur 259 (FD002) et 67 sur 248 (FD004), contre 11 sur 100 (FD001) et 15 sur 100 (FD003) ([`resultats/intervalles/README.md`](resultats/intervalles/README.md)).

RMSE contre la RUL plafonnée à 125, pour comparer sans cet effet : ensemble de 5 LSTM 10,09 (FD001), 10,62 (FD002), 12,05 (FD003), 10,63 (FD004), d'après [`04h*_test.json`](resultats/04h/README.md) ; XGBoost 11,30 (FD002), 9,96 (FD003), 12,35 (FD004), d'après l'entrée du 2026-11-07 de [`STATUS.md`](STATUS.md) (Réorganisation des notebooks). La valeur plafonnée de XGBoost sur FD001 n'est pas reprise ici.

Point de repère sur FD001 : le benchmark exploratoire (Random Forest, RMSE de test 18,97, [README](../README.md), section « Reference benchmark ») est battu par l'ensemble de 5 LSTM (11,16) et par les arbres finaux (12,76 à 13,14) ; il ne l'était pas par le XGBoost de la Phase 3 (19,70, [`03_modelisation.md`](03_modelisation.md), section 7). La matrice de conformité déclare EX-06 satisfaite ([`matrice_conformite.md`](recette/matrice_conformite.md)).

### 3.2 Validation croisée

**FD001, modèles à arbres** :

| Étape | RMSE de validation | Source |
|---|---|---|
| Référence naïve (RUL moyenne) | 41,69 | [`03_modelisation.md`](03_modelisation.md), section 7 |
| XGBoost de la Phase 3, 46 features | 16,86 (train 10,94) | [`03_modelisation.md`](03_modelisation.md), sections 3 et 6 |
| Avec `ecartinit_20`, réglages de base (31 features pour XGBoost) : Random Forest, XGBoost, LightGBM | 10,19 ; 9,36 ; 9,35 | [`STATUS.md`](STATUS.md), entrée du 2026-11-05 (`ecartinit_20`) |
| XGBoost final (réglages Optuna, 31 features) | 9,12 (train 5,45) | [`STATUS.md`](STATUS.md), entrée du 2026-11-07 (Réorganisation des notebooks) |

La baisse de 16,6 environ à 9,27 vient de la variable `ecartinit_20` (écart de chaque capteur à sa moyenne sur les 20 premiers cycles du moteur) : gain apparié de +7,38 ± 1,37 contre 16 features, meilleur sur 15 couples (graine, pli) sur 15. Les moyennes et écarts-types glissants de la Phase 3 n'apportent que +0,05 ± 0,17 ([`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb), section 6, cellule 6.9). Cette variable suppose d'avoir observé le moteur depuis son premier cycle (section 6 ci-dessous).

**Réseaux** : RMSE de validation moyen sur 3 découpages par moteur neufs (protocole du notebook 04h). Sources : fichiers `04h*_confirmation_*.json` et `04h*_ensemble.json` de [`resultats/04h/`](resultats/04h/README.md).

| Sous-jeu | LSTM du 03b (référence) | LSTM, meilleur essai Optuna | Verdict de la règle | Ensemble de 5 LSTM (retenu) |
|---|---|---|---|---|
| FD001 | 9,33 | 7,85 | retenu (gain 1,49, 3 découpages sur 3, p = 9,4e-7) | 7,38 |
| FD002 | 10,28 | 9,90 | retenu (gain 0,38, 3 sur 3, p = 1,6e-3) | 9,50 |
| FD003 | 8,54 | 8,09 | retenu (gain 0,45, 3 sur 3, p = 0,042) | 7,59 |
| FD004 | 11,11 | 10,97 | non retenu (gain 0,14, 1 sur 3, p = 0,53) ; réglages du 03b gardés | 10,74 |

Le CNN 1D : candidat Optuna retenu sur FD001 (9,60 vers 8,30) et FD003 (9,03 vers 7,77) ; non retenu sur FD002 (p = 0,25) et FD004 (p = 0,65). L'ensemble de 5 LSTM plus 5 CNN 1D n'est retenu sur aucun sous-jeu : face aux 5 LSTM seuls, il n'atteint le seuil de 0,3 cycle nulle part (7,35 contre 7,38 sur FD001 ; 9,72 contre 9,50, donc moins bon, sur FD002). Le gain au test de FD001 (12,29 vers 11,16, soit 1,13 cycle) est plus petit que le gain en validation (9,33 vers 7,38, soit 1,96 ; 9,34 dans l'entrée STATUS du 2026-11-07, 9,335 dans le JSON) : [`STATUS.md`](STATUS.md), entrée du 2026-11-07 (Résultats Optuna figés et notebook 04h).

**Comparaison réseaux et arbres à réglages de départ** (notebook 03b, mêmes 5 plis, XGBoost de la Phase 3 à 46 features) : LSTM 8,94 ± 0,92 contre 16,87 ± 1,25 ; plus petit sur 87 moteurs sur 100, significatif après correction de Bonferroni. Une grande partie de l'écart vient de `ecartinit_20`, que XGBoost n'avait pas encore ([`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb), section 5.6). Le temps d'entraînement des réseaux est environ 100 fois celui de XGBoost (même section).

**Validation des arbres sur FD002 à FD004** : calculée par `scripts/valider_arbres_finaux.py`, restituée dans [`notebooks/resultats/FD002.ipynb`](../notebooks/resultats/FD002.ipynb), `FD003.ipynb` et `FD004.ipynb`. Leurs chiffres viennent de `sorties/resultats/` (non versionné) ; ils sont recopiés dans les sorties versionnées de ces notebooks générés, mais ne sont pas repris dans ce document.

### 3.3 Diagnostics, hyperparamètres, variables

**Sur-apprentissage et quantité de données (XGBoost de la Phase 3, FD001, 46 features)** :
- RMSE train 10,94 contre 16,86 en validation, soit un écart de 5,9 cycles sur les 5 plis. Diagnostic : variance modérée ; le meilleur réglage de complexité (`max_depth=3`, 16,55) gagne 0,31 cycle, sous le bruit entre plis (écart-type 1,2) ([`03_modelisation.md`](03_modelisation.md), section 6).
- Courbe d'apprentissage ([`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb), section 12.7) :

| Moteurs d'entraînement | 10 | 20 | 40 | 60 | 80 |
|---|---|---|---|---|---|
| RMSE train | 1,99 | 4,74 | 8,27 | 9,87 | 10,94 |
| RMSE validation | 21,16 | 19,71 | 17,86 | 17,19 | 16,86 |

![Courbe d'apprentissage XGBoost, FD001](figures/04c_courbe_apprentissage_rmse.png)

De 60 à 80 moteurs, le RMSE de validation baisse de 0,33 cycle, dans le même sens sur les 5 plis, sous l'écart-type entre plis (1,25). Lecture du notebook : plus de moteurs du même type aideraient peu ; le plancher vient surtout des variables et du modèle. FD003 n'est pas « plus de FD001 » (deux modes de panne) : l'effet d'un mélange FD001 plus FD003 n'est pas mesuré.

**Hyperparamètres des arbres** :
- Sur 46 features (notebook 04d, repris en section 9.1 du notebook 02) : trois méthodes à 60 essais chacune trouvent des réglages à 0,034 de RMSE au plus l'un de l'autre (grille 16,522, aléatoire 16,529, Optuna 16,495 ; les notebooks 04d et 02 écrivent « moins de 0,02 », ce que leur propre sortie chiffrée contredit). Sur 10 découpages neufs, le gain n'est que de 0,226 cycle, sous le seuil de 0,3 : réglages de la Phase 3 conservés ([`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb), section 9.1).
- Sur 31 features (notebook 04f, section 9.2) : réglages Optuna adoptés (`CONFIG_XGBOOST_FINAL`) alors que le gain confirmé est de +0,229 cycle (10 découpages sur 10, p = 0,002), sous le seuil. Le notebook écrit « exception assumée, décidée après coup par l'équipe » (section 9.2) : la règle écrite avant les résultats n'a pas été suivie, et aucune ADR ne trace cette exception. Relancée, la recherche Optuna du 04f trouve d'autres réglages (6 hyperparamètres sur 7 différents) pour un gain équivalent (+0,205 contre +0,229) : elle n'est pas reproductible à l'identique (notebook 02, section 9.2).
- Random Forest et LightGBM : Optuna à 40 essais sur les plis de recherche, dont le code n'est pas versionné (ils ne peuvent pas être relancés). Aucune règle écrite ni confirmation contre leurs propres réglages de base : ils sont seulement comparés à XGBoost sur 5 découpages neufs (graines 1000 à 1004). LightGBM fait jeu égal (écart de −0,047 cycle), Random Forest est moins bon (+0,77) (notebook 02, section 9.3).
- Les réglages des arbres ont été cherchés sur FD001 et appliqués tels quels à FD002-FD004.

**Variables** : le jeu retenu a 31 variables (15 capteurs lissés, `time_cycles`, 15 écarts à l'état initial sur 20 cycles). L'asymétrie et le kurtosis, demandés par le cahier des charges, n'apportent rien (de +0,02 à +0,18 de RMSE selon la fenêtre de 5 ou de 20 cycles) ; la variance n'apporte rien sur 5 cycles (+0,10), mais +1,70 sur 20 cycles, exactement autant que l'écart-type sur 20 cycles (même information pour des arbres) ; ni l'une ni l'autre n'est retenue, `ecartinit_20` faisant mieux ([`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb), section 6.9). Combiner toutes les familles (121 variables) fait moins bien (9,58) que `ecartinit_20` seul (9,27). Pistes testées et écartées (plafond de la RUL à 130, 140, 150 ; fenêtre d'état initial k = 25) : [`04_pistes_non_retenues.md`](04_pistes_non_retenues.md).

**Réseaux, ablation des entrées** (LSTM retenu, `04h*_ablation_lstm.json` dans [`resultats/04h/`](resultats/04h/README.md)) : pente sur 30 et 50 cycles, et retrait des capteurs, ne passent la règle sur aucun des 4 sous-jeux (gain de −2,39 à +0,14 cycle).

### 3.4 Classification : l'alerte « panne dans les N prochains cycles »

- L'alerte est dérivée de la régression (alerte si RUL prédite ≤ seuil). Sur FD001, en validation, l'AUC de trois approches (régression XGBoost, `LogisticRegression`, `XGBClassifier`) va de 0,977 à 0,996 pour N = 15, 30 et 50 ; le tirage aléatoire donne 0,49 à 0,50 (ancien notebook 04b, au tag `v1-avant-reorganisation`, et figure ci-dessous ; la section 13 du notebook 02 écrit seulement « AUC ≈ 0,5 »). Les trois approches ne se départagent pas, sauf à N = 30 où la `LogisticRegression` a une précision moyenne un peu plus haute (0,961 contre 0,951, p = 0,003 au test t apparié sur 5 plis ; le Wilcoxon, plafonné à 0,0625 avec 5 plis, ne peut pas conclure).

![Courbes ROC, N = 15, 30 et 50, FD001](figures/04b_courbes_roc.png)

*Figure produite par l'ancien notebook 04b (XGBoost à 46 features), archivé au tag `v1-avant-reorganisation`.*

- Seuils choisis sur la validation (XGBoost de la Phase 3) : alerte si RUL prédite ≤ 26,6, 63,9 ou 91,0 cycles pour N = 15, 30 ou 50, avec un rappel minimal de 0,99 (même section).
- Alertes manquées au test (vraie RUL ≤ 30 cycles, prédite au-dessus ; seuil d'alerte de 30 cycles) ([`resultats/incertitude/README.md`](resultats/incertitude/README.md)) :

| Modèle | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|
| Référence naïve | 25 | 61 | 20 | 53 |
| Random Forest | 4 | 0 | 2 | 6 |
| XGBoost | 5 | 1 | 3 | 3 |
| LightGBM | 4 | 0 | 3 | 6 |
| LSTM, ensemble de 5 | 0 | 0 | 1 | 5 |

**Ensemble de 5 LSTM : classification avec un seuil choisi en validation** (calculé le 2026-12-09 sur le commit `b48af1d`, arbre propre, par `scripts/completer_protocole_reseaux.py` ; index : [`resultats/protocole_reseaux/README.md`](resultats/protocole_reseaux/README.md)). Les prédictions hors pli viennent d'une validation croisée à 5 plis par moteur, avec un découpage de graine 2000 qui n'a servi à aucun choix de configuration (la graine 42 a servi à la recherche Optuna, les graines 1000 à 1002 aux confirmations du 04h). Pour N = 30, le seuil est le seuil de précision maximale parmi ceux de rappel au moins 0,95, choisi sur les prédictions hors pli ; le test ne sert qu'à rapporter (un point par moteur, dernier cycle).

| Sous-jeu | RMSE hors pli de l'ensemble (cycles) | Seuil choisi (cycles) | Validation, précision / rappel (en échantillon) | Test, précision / rappel |
|---|---|---|---|---|
| FD001 | 7,782 | 29,8 | 0,973 / 0,952 | 0,962 / 1,000 |
| FD002 | 9,528 | 31,0 | 0,951 / 0,950 | 0,968 / 1,000 |
| FD003 | 7,602 | 30,3 | 0,959 / 0,950 | 0,950 / 0,950 |
| FD004 | 10,767 | 33,5 | 0,882 / 0,950 | 0,879 / 0,962 |

La précision et le rappel de validation sont mesurés sur les prédictions qui ont servi à choisir le seuil : ils sont optimistes. Seules les colonnes de test disent ce que donne le seuil sur des moteurs jamais vus. FD004 est le sous-jeu où l'alerte est la moins précise (0,879 au test). Ces RMSE ne se comparent pas à ceux de la section 3.2 (moyenne sur les découpages de graines 1000 à 1002) : le découpage est autre. Les chiffres de N = 15 et N = 50 (avec VN / FP / FN / VP) sont dans le README de chaque sous-dossier de [`resultats/protocole_reseaux/`](resultats/protocole_reseaux/README.md) ; la matrice de confusion et les courbes ROC de N = 30 sont dans [`figures/protocole_reseaux/`](figures/protocole_reseaux/FD002_plis2000/roc_precision_rappel_N30_FD002.png) (un dossier par sous-jeu). Le seuil de 30 cycles du produit reste une hypothèse de travail ; ces seuils choisis ne l'ont pas remplacé.

## 4. Ce que dit la checklist du protocole (§10)

Famille par famille. « Fait » veut dire fait et relisible dans les sources citées ; « partiel » et « non fait » portent leur raison. Sources de cette section : [`matrice_conformite.md`](recette/matrice_conformite.md) (lignes citées), [`resultats/_modele.ipynb`](../notebooks/resultats/_modele.ipynb) (section 6.2, liste « ce que le protocole demande et qui n'est pas fait ici », produite par `src/evaluation_sous_jeu.py`), [`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb) et l'entrée « Phase 4 marquée terminée » de [`STATUS.md`](STATUS.md).

| Point de la checklist (§10) | Références naïves et baselines | Arbres (Random Forest, XGBoost, LightGBM) | Réseaux (LSTM, CNN 1D) |
|---|---|---|---|
| Plis par moteur fixés une fois, identiques pour les modèles comparés | Fait | Fait (`calculer_plis`, vérifié pli par pli) | Partiel : 5 plis identiques aux arbres au 03b ; 3 découpages neufs au 04h, sans prédictions hors-pli ; depuis le 2026-12-09, 5 plis de graine 2000 (prédictions hors pli de l'ensemble de 5 LSTM enregistrées, 4 sous-jeux) et, pour FD001, les plis de graine 42 (ceux des arbres, et ceux du choix Optuna) ; sur FD002 à FD004, pas les plis des arbres |
| Baselines du §2 sur les mêmes plis | Fait : 5 baselines, FD001 à FD004 | Comparés à elles : fait (Ridge a un R² de 0,834 en validation sur FD001, EX-08) | Comparés à elles au test seulement ; en validation, les prédictions hors pli de l'ensemble existent depuis le 2026-12-09 (plis 2000), mais la comparaison aux baselines n'y a pas été faite |
| Métriques de régression, train, validation, test, moyenne ± écart-type | Fait | Fait : validation (moyenne ± écart-type entre plis), train (complément `--complements`), test | Partiel : test complet ; validation : RMSE du LSTM seulement (MAE, score NASA et surestimations vides), métriques du CNN 1D enregistrées ; train : non fait (réentraînement pli par pli interdit ici, calcul de nuit du 04h). Depuis le 2026-12-09 (plis de graine 2000, 4 sous-jeux) : validation hors pli de l'ensemble de 5 LSTM avec RMSE, MAE, R² et biais ; erreur d'entraînement par pli à 100 % des moteurs, pour une seule graine de réseau (courbe d'apprentissage). Score NASA et surestimations de validation non calculés ; CNN 1D inchangé |
| Erreur par tranche de vraie RUL | Fait | Fait (validation hors-pli et test) | Test : fait ; validation : non fait |
| Classification pour plusieurs N, seuil choisi en validation | Fait | Fait pour N = 15, 30 et 50 (seuil choisi sur la validation) ; classifieur dédié : fait sur FD001 seulement | Partiel : fait pour l'ensemble de 5 LSTM sur les 4 sous-jeux depuis le 2026-12-09 : N = 15, 30 et 50, seuil choisi sur les prédictions hors pli (plis de graine 2000), test rapporté (section 3.4) ; non fait : CNN 1D, classifieur dédié (2e méthode du §4), stabilité du seuil sur d'autres découpages |
| Diagnostic train contre validation, courbe de validation, courbe d'apprentissage | Fait (erreur d'entraînement contre validation des 5 baselines, `_modele.ipynb` section 3.1) | Partiel : train contre validation pli par pli (fait) ; courbes de validation et d'apprentissage faites sur XGBoost de la Phase 3 à 46 features, FD001 ; pas sur les arbres finaux ni sur FD002-FD004 | Partiel : courbes par époque et arrêt précoce (FD001) ; courbe d'apprentissage selon le nombre de moteurs : **faite pour le LSTM retenu le 2026-12-09, 4 sous-jeux, plis de graine 2000** (configuration de l'ensemble, une seule graine de réseau, 42, par point de la courbe) ; non fait pour le CNN 1D. EX-13 satisfaite au commit `22ee9cd` |
| Hyperparamètres dans la validation croisée (méthode, budget, gain, significativité) | Sans objet | **XGBoost, FD001 : fait** (Optuna 60 essais, règle écrite, confirmation sur 10 découpages neufs), avec une exception à la règle (réglages adoptés à +0,229 < 0,3, décidée après coup). **Random Forest et LightGBM, FD001 : partiel** : Optuna à 40 essais sur les plis de recherche, code non versionné donc non relançable ; ni règle écrite ni confirmation contre leurs propres réglages de base ; seulement comparés à XGBoost sur 5 découpages neufs (−0,047 et +0,77). **FD002 à FD004 : non fait** (CO-23 partielle) | Partiel : Optuna sur les 4 sous-jeux, **FD004 non confirmé** (réglages du 03b gardés) ; non faits : comparaison grid / random / Optuna, validation croisée imbriquée |
| Chaque famille de features justifiée par une ablation | Sans objet | Partiel : fait sur FD001 ; FD002-FD004 : non fait (choix de FD001 appliqué tel quel) | Ablation des entrées du LSTM sur les 4 sous-jeux (aucune variante retenue) ; variables choisies sur FD001 |
| Comparaison entre modèles avec test de significativité | Fait | Fait : Wilcoxon apparié, correction de Bonferroni, test et validation | Test : fait ; arbres contre réseaux en validation : non fait. Sur FD001, les prédictions hors pli de l'ensemble existent sur les plis des arbres (graine 42), mais ces plis ont servi à Optuna : la comparaison serait optimiste. Sur FD002 à FD004, les plis diffèrent |
| Test officiel utilisé une seule fois, pour le rapport final | Sans objet (rien n'est choisi) | Partiel (EX-10 partielle) | Partiel (EX-10 partielle) |
| Chaque métrique gardée ou écartée avec une phrase | Fait (`_modele.ipynb`, sections 4.1 et 5.4) | Fait | Fait |

**Limites connues au moment de la validation (2026-11-07)**, reprises de [`STATUS.md`](STATUS.md) :
1. La courbe d'apprentissage n'apparaît dans aucun notebook pour les réseaux (le 04c l'avait pour XGBoost seulement). *Mise à jour du 2026-12-09* : calculée pour le LSTM retenu (une graine de réseau) sur les 4 sous-jeux (section 6) ; toujours absente pour le CNN 1D.
2. Baselines, Ridge, métriques de classification et erreur par tranche de RUL existaient pour les 6 modèles ; leur couverture des réseaux du 04h n'avait pas été vérifiée. Depuis la réorganisation, la liste de `_modele.ipynb` (section 6.2) la détaille : voir les cellules « réseaux » ci-dessus.
3. FD003 et FD004 n'avaient pas de recherche Optuna des réseaux. Faite le 2026-11-08 (section 6 ci-dessous) à la demande de Benjamin, en écart à la règle du plan du 2026-11-07 ; décision de Matisse attendue, non enregistrée ; sur FD004, aucun candidat n'est confirmé.
4. `docs/04_evaluation.md` n'était pas rédigé : c'est ce document.

**Écarts relevés depuis, au protocole** (matrice de conformité, commit `935de3b`) :
- **EX-03, partielle** : en validation croisée, min-max et régimes sont appris sur tout l'entraînement avant la découpe en plis (écart à la règle §1.3 du protocole). Effet : fuite légère du pli de validation vers la préparation. Aucune information de la cible n'y entre.
- **EX-10, partielle** : depuis le 2026-12-08, aucune des 9 racines de sélection n'atteint un lecteur du test. Deux écarts restent : les valeurs autorisées de k (écart à l'état initial) ont été fixées d'après la longueur du plus court moteur de test, et trois cellules de [`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb) chargent le test hors du champ de l'analyse. Avant le 2026-12-08, le rapport de prototypage déclarait cette exigence vérifiée par une revue de PR dont GitHub ne garde aucune trace ([`STATUS.md`](STATUS.md), lot 2).
- **EX-13, partielle** à ce commit : courbe d'apprentissage pour XGBoost seulement. *Mise à jour* : satisfaite au commit `22ee9cd` (section 6).
- **CO-23, partielle** : les arbres de FD002 à FD004 gardent la configuration de FD001, sans recherche propre.
- **EX-16, partielle** : XGBoost final donne des arbres différents selon la plateforme (12,73 ; 12,78 ; 12,44 sur FD001) ; cause non établie ; référence par plateforme proposée par l'[ADR-0011](decisions/0011-reference-xgboost-par-plateforme.md).
- Exigences satisfaites en lien avec la phase : EX-08 (baselines), EX-09 (règle de confirmation Optuna), EX-11 (score NASA et surestimations rapportés), EX-12, CO-24 (comparaison par paires) et EX-17 (suite de tests).

Bilan de la matrice au commit `935de3b` (495 tests réussis) : 56 exigences satisfaites, 17 partiellement, 6 non satisfaites, 1 non testée, sur 80. Au commit `22ee9cd` (536 tests réussis, [`matrice_conformite.md`](recette/matrice_conformite.md)) : 57 satisfaites, 16 partiellement, 6 non satisfaites, 1 non testée, sur 80, soit 71 % en comptant seulement les satisfaites (75 % hors bonus).

## 5. Décisions et compromis

**Décisions de méthode, avec leur ADR** :
- [ADR-0007](decisions/0007-protocole-evaluation-obligatoire.md) (Acceptée, 2026-11-04) : protocole unique et obligatoire. Coût écrit dans l'ADR : évaluer prend plus de temps de calcul et de rédaction ; avec beaucoup de métriques, le risque est de ne garder que celles qui flattent le modèle (réduit par la règle de décision écrite avant les résultats, pas supprimé).
- [ADR-0008](decisions/0008-organisation-des-notebooks.md) (Acceptée, 2026-11-08) : quatre notebooks à la main et quatre générés (`resultats/FD00X.ipynb`) remplacent les 14 notebooks par phase. Coût écrit : l'historique cellule par cellule n'est plus lisible que par le tag `v1-avant-reorganisation` ; plusieurs figures n'ont pas d'équivalent exact.

**Décisions de modèle, sans ADR dédiée** (elles sont dans les notebooks et le README ; aucune ADR ne les porte) :
- **Modèle retenu** : l'ensemble de 5 LSTM (graines 42 à 46). Sur FD001 et FD002, il vient du 04h, avant la Phase 4 marquée terminée par Matisse le 2026-11-07. Sur FD003 et FD004, les réseaux ont été calculés le 2026-11-08 à la demande de Benjamin, en écart à la règle du plan du 2026-11-07 (« FD003 et FD004 sans réseau ») : la décision de Matisse est attendue et n'est pas enregistrée ([`STATUS.md`](STATUS.md), entrées du 2026-11-08 ; [ADR-0008](decisions/0008-organisation-des-notebooks.md), « Écarts encore ouverts »). Sur FD004, l'écart à l'état initial est calculé sur k = 20, alors que le plus court moteur de test a 19 cycles (repli non tranché). Les choix qui y mènent (réglages Optuna ou du 03b, 5 LSTM ou 5 LSTM plus 5 CNN 1D) se font sur la validation, pas sur le test. Réglages Optuna ou du 03b : règle écrite avant le calcul. Départage entre 5 LSTM et 5 LSTM plus 5 CNN 1D : sur FD001, écrit après le calcul de nuit, sur la validation (écart de 0,02 cycle, on garde le plus simple) ; il écarte l'ensemble qui fait 10,97 au test. Sur FD002 (même nuit de calcul que FD001), le départage n'a pas servi : seul l'ensemble de 5 LSTM passe la règle écrite avant (l'ensemble mixte n'y gagne que 0,17 cycle, sous 0,3) ([`04h_fd002_ensemble.json`](resultats/04h/04h_fd002_ensemble.json)). Sur FD003 et FD004, écrit avant leur calcul (lancé le 2026-11-07 à 17 h 57). Conséquence assumée : sur FD003, XGBoost (11,78) fait mieux au test que l'ensemble retenu (13,30) ; l'écarter après avoir vu le test reviendrait à choisir sur le test ([`_modele.ipynb`](../notebooks/resultats/_modele.ipynb), section 2). Sur FD004, une graine seule (23,03) fait mieux que l'ensemble (23,75).
- **Écarts entre modèles, non tranchés statistiquement sur FD001** : la matrice indique que la différence entre le LSTM à 5 graines et le XGBoost final de 12,73 n'est pas démontrée significative (Wilcoxon, p corrigée 0,061, EX-07). Le bootstrap de la section 6 donne −1,62 [−3,47 ; +0,15] : non concluant.
- **Cible plafonnée à 125** : coût accepté : la cible d'entraînement ne dépasse jamais 125, et les prédictions le dépassent peu pour le modèle retenu (au plus 126,6 pour l'ensemble de LSTM au dernier cycle du test, sur FD004 ; Random Forest jamais), davantage pour un CNN 1D seul (jusqu'à 152,4 pour une graine sur FD004) ([`04h_fd004_test_dernier_cycle.csv`](resultats/04h/04h_fd004_test_dernier_cycle.csv)). Les moteurs de test dont la vraie RUL dépasse 125 sont donc sous-estimés, à une exception près (CNN 1D, FD004) ([`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb), décision de la section 2).
- **Variable `ecartinit_20`** : gain de 4,76 à 7,51 cycles de RMSE de validation selon le modèle (p ≤ 2,2e-13 ; [`STATUS.md`](STATUS.md), entrée du 2026-11-05 sur `ecartinit_20`), mais elle suppose un suivi depuis le premier cycle : vrai dans C-MAPSS, pas forcément en exploitation.
- **Réglages XGBoost final adoptés sous le seuil de 0,3 cycle** : exception écrite dans le notebook (section 9.2), décidée après avoir vu le gain, sans ADR ; le gain est de +0,229 cycle.
- **Réseaux gardés malgré leur coût** : environ 100 fois plus de temps d'entraînement que XGBoost ([`02_choix_du_modele.ipynb`](../notebooks/02_choix_du_modele.ipynb), section 5.6).

**Seuil d'alerte : non choisi par l'équipe.** Le seuil de 30 cycles (`SEUIL_ALERTE_DEFAUT`, `src/alertes.py`) est une hypothèse de travail, comme l'écrit [`resultats/incertitude/README.md`](resultats/incertitude/README.md) ; le N de la lecture « classification » est le même chiffre, resté ouvert depuis la Soutenance 1 ([protocole §4](protocole_evaluation.md), [`STATUS.md`](STATUS.md) entrée du 2026-11-04 sur le protocole). Deux règles de rappel minimal coexistent : 0,99 (notebook 04b, section 13 du notebook 02) et 0,95 (notebook 05, `resultats/_modele.ipynb`, section 5). Le seuil de 20 cycles des « surestimations » est arbitraire aussi (pas dans le cahier des charges). Aucune de ces valeurs n'a été tranchée en équipe.

**Compromis de la validation** :
- La validation évalue tous les cycles, le test un seul point par moteur : les conclusions de l'une ne se transfèrent pas à l'identique à l'autre.
- Le test compte 100 moteurs (259 et 248 pour FD002 et FD004) : un écart de quelques dixièmes de RMSE n'y est pas concluant.
- Les décisions sur les variables et les arbres ont été prises sur FD001 puis appliquées aux autres sous-jeux ; les réseaux ont leur propre recherche par sous-jeu.
- Le biais d'optimisme des recherches Optuna sur la même validation n'est pas corrigé par une validation croisée imbriquée.

## 6. Ce qui a été ajouté après la validation de la Phase 4

Ces ajouts sont postérieurs au 2026-11-07. Seul le retrait des 14 anciens notebooks a été accepté, par Matisse le 2026-11-08 ([ADR-0008](decisions/0008-organisation-des-notebooks.md), « Acceptée »). Pour les autres ajouts, [`STATUS.md`](STATUS.md) n'enregistre aucune validation par un membre de l'équipe : les réseaux de FD003 et FD004 attendent une décision de Matisse, et les ADR-0009 à 0012 sont « Proposée ». Ils ne sont pas couverts par la validation du 2026-11-07.

| Date | Ajout | Chiffres, avec leur source |
|---|---|---|
| 2026-11-08 | Recherche Optuna des réseaux sur FD003 et FD004 ; retrait des 14 anciens notebooks (ADR-0008). | Réseaux de FD003 confirmés (gains 0,45 et 1,26) ; FD004 non confirmés (p = 0,53 et 0,65). [`resultats/04h/README.md`](resultats/04h/README.md), [`STATUS.md`](STATUS.md) (entrée « Réseaux Optuna sur FD003 et FD004 »). |
| 2026-11-11 | Septième modèle de la démonstration, « LSTM (1 réseau) », et preuve en direct que le modèle ne lit pas le futur. | LSTM seul : 11,46 (FD001), 23,86 (FD002), 13,37 (FD003), 23,03 (FD004). [`STATUS.md`](STATUS.md) (entrée du 2026-11-11). |
| 2026-12-08 | **Incertitude** des chiffres de test : bootstrap sur les moteurs, 2 000 tirages, graine 42. | FD001 : ensemble 11,16 [9,06 ; 13,47], XGBoost 12,78 [10,61 ; 14,97], écart apparié −1,62 [−3,47 ; +0,15], non concluant. FD002 : −1,22 [−2,02 ; −0,44]. FD004 : −0,92 [−1,72 ; −0,21]. FD003 : +1,51 [−0,55 ; +3,77] (XGBoost meilleur dans 92 % des tirages, non concluant). [`resultats/incertitude/README.md`](resultats/incertitude/README.md). Le bootstrap mesure l'effet du choix des moteurs de test, pas celui de l'entraînement. |
| 2026-12-08 | **Intervalles** autour de la RUL (arbres : quantile à 90 % de l'erreur en validation croisée ; LSTM : enveloppe des 5 réseaux, non calibrée). | Couverture mesurée sur le test, visée 90 % : XGBoost 81 / 72 / 84 / 68 % de FD001 à FD004 ; enveloppe LSTM 48 / 38 / 19 / 45 %. Les arbres couvrent 86 % à 93 % des moteurs dont la vraie RUL est au plus 125, 12 % à 33 % des autres. [`resultats/intervalles/README.md`](resultats/intervalles/README.md). |
| 2026-12-08 | **Robustesse** : suivi tardif, bruit, capteur figé, mesurés sur le test avec les modèles finaux, rien n'est choisi d'après. | Suivi commençant 100 cycles après la mise en service : RMSE de l'ensemble LSTM de 6,09 à 18,04 sur les mêmes 56 moteurs de FD001 (16,88 à 33,02 sur FD004, 151 moteurs). Capteur `sensor_11` figé 30 cycles : 11,16 à 14,25 sur FD001 ; 22,38 à 74,86 sur FD002, où 82,3 % des cycles figés appartiennent à un autre régime de vol. [`resultats/robustesse/README.md`](resultats/robustesse/README.md). |
| 2026-12-08 | **Latence** d'une prédiction (préparation plus modèle) : 3 séries de 240 appels par modèle, une machine. | Pire 95e centile 27,18 ms (CNN 1D, FD003), pour un objectif de 200 ms posé le 2026-11-04 (objectif écrit pour un autre geste, toute la trajectoire d'un moteur avec XGBoost seul : comparaison indicative, voir le README des mesures). [`resultats/mesures/README.md`](resultats/mesures/README.md). |
| 2026-12-08 | Séparation entraînement / test dans le code de sélection (EX-10) ; intégration continue sous Linux ; référence de XGBoost par plateforme. | XGBoost final sur FD001 : 12,44 sous Linux contre 12,78 sur le Mac ; [ADR-0011](decisions/0011-reference-xgboost-par-plateforme.md). [`STATUS.md`](STATUS.md) (lots 3 et 4). |
| 2026-12-09 | **Modèles « sans origine »** (XGBoost et LightGBM) : estimer la RUL sans connaître le premier vol ; fenêtre W = 50 (40 pour FD003), réglages Optuna. | RMSE de test de XGBoost sans origine, premier vol connu : 13,73 / 24,34 / 14,82 / 25,99, contre 12,78 / 23,60 / 11,78 / 24,67 pour les modèles actuels ; à suivi tardif, variation de RMSE d'au plus 1,884 cycle contre jusqu'à 21,63. [`resultats/sans_origine/README.md`](resultats/sans_origine/README.md), [ADR-0012](decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md) (« Proposée »). |
| 2026-12-09 | **Deux étapes du protocole ajoutées pour l'ensemble de 5 LSTM** (courbe d'apprentissage, seuil choisi en validation), sur les 4 sous-jeux (plis de graine 2000), plus FD001 sur les plis de graine 42 ; protocole toujours partiel. | RMSE hors pli 7,782 / 9,528 / 7,602 / 10,767 ; seuils 29,8 / 31,0 / 30,3 / 33,5 (section 3.4) ; baisse du RMSE de validation entre 3/4 et tous les moteurs : −0,351 (FD001) / +0,666 / +0,588 / +0,183 cycle. [`resultats/protocole_reseaux/README.md`](resultats/protocole_reseaux/README.md), commit `b48af1d`. |

**Courbe d'apprentissage du LSTM retenu** (configuration de l'ensemble, une seule graine de réseau, 42, par point ; règle de lecture écrite avant la mesure : une baisse du RMSE de validation d'au moins 0,3 cycle entre 3/4 et la totalité des moteurs veut dire que plus de moteurs aideraient). Baisses mesurées, avec l'écart-type entre plis des deux points : FD002 +0,666 (10,627 ± 0,312, puis 9,961 ± 0,210), au-dessus du seuil et des écarts-types ; FD003 +0,588 (8,818 ± 0,943, puis 8,230 ± 0,741), au-dessus du seuil mais dans l'écart-type entre plis ; FD004 +0,183 (11,098 ± 1,509, puis 10,915 ± 1,285), sous le seuil ; FD001 −0,351 (7,808 ± 1,231, puis 8,159 ± 0,886) : la source conclut que la courbe est plate à partir de 3/4 des moteurs. La lecture du dernier pas dépend du découpage : sur les plis de graine 42, FD001 donne +2,289 (9,776 ± 1,812, puis 7,487 ± 0,494), soit « plus de moteurs aideraient », contre −0,351 sur les plis 2000. Exemple, FD002 :

![Courbe d'apprentissage du LSTM, FD002, plis de graine 2000](figures/protocole_reseaux/FD002_plis2000/courbe_apprentissage_FD002.png)

**Biais de sélection, mesuré sur FD001** : sur les plis de graine 42, ceux du choix Optuna, la graine 42 du réseau donne 7,4976 (7,4895 dans l'archive du 04h) contre 8,25 à 8,51 pour les quatre autres graines ; sur le découpage neuf de graine 2000, la même graine donne 8,16. Le RMSE de la graine 42 est le plus bas sur les plis du choix, ce qui est compatible avec un biais de sélection, sans le prouver : les archives ne séparent pas l'optimisme dû au choix Optuna de la difficulté propre aux plis 42 (README des plis 42, « Limite »), et aucune source ne chiffre cet optimisme. Pour l'ensemble, 7,670 sur les plis 42 contre 7,782 sur les plis 2000 : cet écart de 0,11 compare deux découpages et ne mesure pas seul le biais. Réserve écrite dans les README : « neuf » veut dire que le découpage n'a servi à rien, pas que les moteurs sont inconnus de la recherche Optuna ; seul le test officiel y échappe.

**Ce qui reste partiel ou non fait pour les réseaux** : CNN 1D (ni courbe d'apprentissage ni seuil choisi) ; classifieur dédié, c'est-à-dire un réseau entraîné sur l'étiquette 0/1 (2e méthode du §4) ; stabilité du seuil d'un découpage à l'autre (un seul découpage de graine 2000 par sous-jeu) ; le seuil est choisi sur des réseaux avec arrêt précoce puis appliqué aux modèles finaux archivés, sans garantie que les deux donnent des RUL de même échelle. L'ensemble de 5 LSTM n'est pas pour autant « évalué » : le protocole reste partiel (section 4).

**Protocole des modèles sans origine : étendu le 2026-12-09 (lot 12), encore partiel, ils ne sont pas « évalués »** (tableau « Protocole d'évaluation, étape par étape » de [`resultats/sans_origine/README.md`](resultats/sans_origine/README.md), régénéré au commit `aa2e9b8`) :
- Fait : cadre de validation (avec l'écart §1.3 ci-dessus), baselines (les cinq en validation, Ridge absente au test), erreur par tranche, diagnostic train contre validation pli par pli (rapport validation sur entraînement de 2,80 à 3,46 sur FD001 : sur-apprentissage), Optuna en validation croisée (30 essais par modèle et sous-jeu), ablation de W et des familles de variables, comparaison appariée ; depuis le lot 12 : classification pour N = 15, 30 et 50 avec un classifieur dédié comparé à l'alerte dérivée de la régression ([`comparaison_methodes_classification.csv`](resultats/sans_origine/comparaison_methodes_classification.csv)), courbe d'apprentissage pour XGBoost et LightGBM, sept figures ([`figures/sans_origine/`](figures/sans_origine/)), section « métriques gardées ou écartées ».
- Partiel : métriques de régression (§3 : métriques d'entraînement réduites, pas de MAPE au test) ; courbes de validation (W, profondeur, nombre d'arbres) et importance par permutation pour XGBoost seulement (LightGBM : gain natif seulement) ([`importance_variables.csv`](resultats/sans_origine/importance_variables.csv)) ; seuil d'alerte choisi en validation calculé mais non adopté (le seuil du produit reste 30).
- Non fait : comparaison à une recherche aléatoire ou en grille et validation croisée imbriquée ; réseau sans origine.
- Coût mesuré du choix de W (50 au lieu de 30) : au suivi tardif, l'écart de RMSE à moteurs constants passe de 0,116 à 1,884 cycle. Suivi court, mesuré une seule fois et sans comparaison à W = 30 : avec les 10 derniers vols, le rappel des alertes tombe à 19,8 % contre 88,5 % (FD001, validation croisée). L'arbitrage entre précision et suivi court est soumis à l'équipe, il n'est pas tranché.

**API, application et conteneur** (Phase 6, bonus) : ils relèvent de [`STATUS.md`](STATUS.md), lots 7, 8 et 10, et de l'[ADR-0012](decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md). Rien n'est en ligne ; ils ne sont pas des résultats de la Phase 4.

## 7. Trade-offs et limites

- Ce document est lu avec les entrées de [`STATUS.md`](STATUS.md) : en cas de contradiction, l'entrée datée la plus récente corrige l'ancienne par une nouvelle entrée, jamais par réécriture.
- **Aucun modèle n'a le protocole complet** (section 4). Les manques qui comptent : courbe d'apprentissage et classification du CNN 1D non faites (faites pour le LSTM retenu et son ensemble le 2026-12-09), classifieur dédié et stabilité du seuil des réseaux non faits ; arbres de FD002 à FD004 non réglés ; recherche Optuna de FD004 non confirmée ; validation croisée imbriquée jamais faite.
- La recherche Optuna du 04f n'est pas reproductible à l'identique : relancée, elle trouve d'autres réglages (6 sur 7 différents) pour un gain équivalent (+0,205 contre +0,229) ; le code des recherches de Random Forest et de LightGBM n'est pas versionné.
- Les chiffres de validation des arbres sur FD002 à FD004 viennent de `sorties/resultats/` (non versionné). Ils sont recopiés dans les sorties versionnées des notebooks générés `resultats/FD00X.ipynb`, mais ne sont pas repris dans ce document.
- Le chiffre de test de XGBoost dépend de la plateforme (voir ci-dessus). Deux exécutions du notebook 03b ne donnent pas exactement les mêmes chiffres (CNN 1D de FD001 : 12,74 puis 13,09 au test) : [`resultats/03b/README.md`](resultats/03b/README.md).
- Les moteurs du test ne sont observés que jusqu'à un cycle choisi par les organisateurs. La robustesse mesurée (section 6) ne dit rien d'un autre moteur, d'une autre flotte ni d'un vrai capteur défaillant (perturbations synthétiques).
- Les données sont simulées : tout résultat vaut pour C-MAPSS seulement ([README](../README.md)).
- La Phase 5 (explicabilité, tableau de bord) n'est pas validée par l'équipe ; sa première version, [`05_explicabilite_dashboard.md`](05_explicabilite_dashboard.md), rédigée par un assistant IA avec Matisse et à sa demande le 2026-12-09, est en cours (phase non terminée, exception écrite à la règle 4 d'`AGENTS.md`).
