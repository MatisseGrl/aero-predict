# Estimer la RUL sans connaître le premier vol (modèles « sans origine »)

Fichier GÉNÉRÉ par `scripts/entrainer_sans_origine.py` : ne pas le modifier à la main.

**Règle : le test officiel ne sert jamais à choisir (EX-10).** W et les familles de variables sont choisis en validation croisée sur le train ; le test est lu une seule fois, à la fin, avec les modèles finaux déjà écrits.

- Date : 2026-12-09 ; code : commit aa2e9b8.
- Sous-jeux traités : FD001, FD002, FD003, FD004 ; durée totale : 2810 s (machine chargée, pas une référence de vitesse).
- Fichiers : `sans_origine.json` (tout, en valeurs agrégées), CSV bruts (une ligne par essai, par modèle, par moteur) ; modèles dans `models/sans_origine/<SOUS_JEU>__<modele>.joblib` (chemins et empreintes SHA-256 : section « Fichiers des modèles »).
- Versions : {'python': '3.13.9', 'numpy': '2.5.3', 'pandas': '3.0.6', 'scikit-learn': '1.9.1', 'xgboost': '3.4.1', 'lightgbm': '4.7.0'}.

## Méthode

Variables : seulement les W derniers cycles observés, après la préparation du projet (capteurs constants retirés, normalisation par régime apprise sur le train, lissage causal sur 5 cycles). Par capteur : dernière valeur lissée (toujours), puis moyenne, écart-type, pente (facultatifs). **Aucun numéro de cycle, aucun écart à l'état initial.** Invariance (renumérotation, retrait des K premiers cycles) et causalité sont prouvées par `tests/test_sans_origine.py` à 1e-9 près. Cible : RUL plafonnée à 125. Modèles : XGBoost et LightGBM. Réglages : ceux adoptés par la recherche Optuna pour les 8 modèles (sur 8), par la règle de la section « Optimisation des hyperparamètres » ; les réglages finaux du projet (`src/config_modele.py`) ne servent que de référence et de valeurs de départ.

**Règle de choix (écrite avant la mesure).** Un candidat remplace la variante courante si, sur les memes 5 plis par moteur, (a) le RMSE moyen de validation baisse d'au moins 0,3 cycle ET (b) le test de Wilcoxon apparie sur le RMSE par moteur (prediction hors pli) donne p < 0,05 en faveur du candidat (difference moyenne negative). Sinon on garde la variante la plus simple. Choix de W : on part de W = 10 (le plus simple : le moins de cycles exiges) avec les quatre familles de variables, puis on teste chaque W suivant de la grille (20, 30, 40, 50) contre le W retenu a ce stade (grille etendue le 2026-12-09 a 40 et 50 : W = 30 etait au bord de la premiere grille). Choix des familles : on part de la seule derniere valeur lissee, puis on ajoute, une a une, la famille (moyenne, ecart-type, pente) qui satisfait la regle avec le plus grand gain, jusqu'a ce qu'aucune ne la satisfasse. Le choix est fait par sous-jeu, avec XGBoost (reglages finaux du projet), et applique tel quel a LightGBM. Le jeu de test n'intervient jamais.

## Protocole d'évaluation, étape par étape

| Étape (docs/protocole_evaluation.md) | État | Détail |
|---|---|---|
| §1 Cadre : validation croisée par moteur, mêmes plis | Fait, avec un écart à §1.3 | GroupKFold 5 plis, mélange, graine 42 (`calculer_plis` vérifie qu'aucun moteur n'est des deux côtés) ; mêmes plis pour toutes les variantes, tous les modèles et toutes les références. **Écart** : la préparation (K-Means des régimes, normalisation, capteurs retirés) est apprise sur tout le train du sous-jeu AVANT la validation croisée, comme le reste du projet (voir `PROTOCOLE_VALIDATION` de `scripts/generer_predictions_arbres.py`), et non refaite dans chaque pli : la validation est très légèrement optimiste. |
| §1 Test officiel jamais utilisé pour choisir | Fait | Le test n'est lu qu'à l'étape E, après l'écriture des modèles. Le nombre minimal de vols fiable (`NB_VOLS_MIN_FIABLE`) est fixé en validation croisée par une règle écrite avant la mesure (voir « Suivi court ») ; le balayage du test n'en choisit rien. |
| §2 Références | Fait (validation croisée) ; test : sauf Ridge | Moyenne, médiane, constante 125, tirage uniforme (graine 42), Ridge sur les mêmes variables. Au test : les quatre premières seulement (Ridge n'est pas entraîné au-delà de la validation croisée). |
| §3 Métriques de régression | Partiel | Validation croisée (`cv_resume.csv`, moyenne ± écart-type entre plis) : RMSE, MAE, R², erreur absolue médiane, erreur max, biais, score NASA (somme et moyenne), surestimés de plus de 20 cycles, MAPE (publiée mais peu informative : la RUL vraie vaut 0 au dernier cycle d'un moteur d'entraînement). Entraînement (`diagnostic_sur_sous_apprentissage.csv`, `diagnostic_par_pli.csv`) : RMSE, MAE, R² seulement. Test (`test_resume.csv`, si lu) : RMSE, MAE, MSE, R², erreur absolue médiane, erreur max, score NASA (somme et moyenne), surestimés, alertes manquées, fausses alertes, biais ; **pas de MAPE au test**. |
| §3 Erreur par tranche de RUL | Fait | Hors pli (`cv_tranches.csv`) et au test à K = 0 (`test_tranches.csv`). |
| §4 Classification « panne dans N cycles » | Fait | N = 15, 30, 50. Méthode 1 (alerte si RUL prédite ≤ N) hors pli et au test à K = 0 : matrice de confusion, accuracy avec la proportion de positifs, précision, rappel, F1, AUC ROC, précision moyenne (`cv_classification.csv`, `test_classification.csv`). Méthode 2 : classifieur XGBoost dédié, réglages fixés dans le code (aucune recherche), StratifiedGroupKFold par moteur, seuil de probabilité choisi en validation (rappel minimal 0,95, précision maximale), test en rapport seulement (`cv_classifieur.csv`, `test_classifieur.csv`). Comparaison des deux méthodes : `comparaison_methodes_classification.csv`. Seuil choisi sur la validation **calculé et publié** (`cv_seuil_alerte.csv`), **non adopté** : le seuil d'alerte du produit reste 30 cycles (`SEUIL_ALERTE_DEFAUT`). **Limites** : plis du classifieur différents de ceux de la régression ; pas de test de significativité entre les deux méthodes ; classifieur non écrit sur disque (reconstruit à chaque exécution). |
| §5 Erreur d'entraînement contre validation | Fait, pli par pli | RMSE, MAE et R² d'entraînement et de validation de chacun des 5 plis, et diagnostic par une règle écrite avant la mesure (`diagnostic_par_pli.csv`) ; ainsi que le diagnostic global sur tout le train (`diagnostic_sur_sous_apprentissage.csv`). |
| §5 Courbe de validation | Fait (XGBoost) | Erreur d'entraînement et de validation (RMSE, MAE) selon W ∈ {10, 20, 30, 40, 50} (`courbe_validation_W.csv`), selon `max_depth` ∈ {2, 4, 6, 8, 10} puis `n_estimators` ∈ {100, 200, 400, 800} plus la valeur adoptée, un réglage à la fois, les autres réglages étant ceux adoptés (`courbes_validation_reglages.csv`). **Non fait** : courbes de validation de LightGBM ; raison : non demandé pour ce lot (coût : 5 plis × 9 valeurs d'entraînement par sous-jeu en plus). |
| §5 Courbe d'apprentissage | Fait (XGBoost et LightGBM) | Erreur selon la part des moteurs d'entraînement (1/8, 1/4, 1/2, 3/4, tous ; 3 tirages), validation sur les mêmes moteurs de chaque pli (`courbe_apprentissage.csv`, colonne `modele`). |
| §6 Optimisation des hyperparamètres | Fait (Optuna seulement) | Recherche TPE, graine 42, 30 essais par modèle et par sous-jeu, validation croisée seulement, réglages finaux du projet en essai 0 ; adoption par une règle écrite avant la mesure (voir « Optimisation des hyperparamètres »). **Non fait** : comparaison à une recherche aléatoire ou en grille au même budget ; validation croisée imbriquée (le gain du meilleur essai est donc optimiste) ; raison : coût de calcul, non demandé pour ce lot. |
| §7 Choix de variables par ablation | Fait | W ∈ {10, 20, 30, 40, 50} puis familles, en validation croisée (`ablation_choix.csv`). **Non essayé** : EWMA, autres lissages que 5 cycles. |
| §7 Importance des variables après sélection (gain, permutation) | Fait, permutation pour XGBoost seulement | Gain total natif du modèle final (XGBoost et LightGBM) et importance par permutation hors pli (XGBoost : un `permutation_importance` par pli de validation, modèle du pli, 5 répétitions, graine 42, score RMSE) dans `importance_variables.csv`. **Non fait** : permutation de LightGBM (coût) ; valeurs de Shapley (Phase 5). |
| §8 Comparaison significative | Fait, avec correction de Holm au test | Wilcoxon apparié par moteur en validation croisée pour chaque choix ; au test, test apparié (erreur absolue par moteur, K = 0) contre XGBoost et LSTM actuels si leurs prédictions sont présentes (`test_compare_actuels.csv`), avec la p-valeur corrigée de Holm sur toute la famille de comparaisons (`p_wilcoxon_holm`). |
| §9 Figures (prédite contre vraie, résidus, entraînement contre validation, courbes de validation et d'apprentissage, matrice de confusion, ROC, précision-rappel) | Fait | Sept figures, XGBoost sans origine, un panneau par sous-jeu traité (section « Figures »). La validation est « hors pli » ; le test est lu à K = 0. |
| §9 Chaque métrique gardée ou écartée | Fait | Section « Métriques gardées ou écartées » : verdict et raison pour chaque métrique ; chiffre de cette exécution pour celles qui sont écartées (MAPE, accuracy comme critère de choix). |
| Réseau sans origine (LSTM, CNN 1D) | **Non fait** | Raison : coût d'entraînement, limite assumée. Seuls les arbres sont « sans origine ». |
| Suivi court (hors protocole : mesure demandée par le second jeu blanc) | Fait | Erreur et rappel des alertes quand on ne garde que les L derniers vols, en validation croisée ; règle écrite avant la mesure ; balayage du test archivé tel quel si le test est lu (voir « Suivi court »). |

## Choix de W et des familles (validation croisée, XGBoost)

Grille de W : 10, 20, 30, 40, 50. La grille a été étendue à 40 et 50 le 2026-12-09, parce que W = 30, retenu partout, était au bord de la première grille.

| Sous-jeu | W retenu | W = 30 tient-il ? | Familles retenues | RMSE CV (XGBoost) |
|---|---|---|---|---|
| FD001 | 50 | non : la règle retient W = 50 | dernière valeur lissée + pente | 10,53 ± 0,57 |
| FD002 | 50 | non : la règle retient W = 50 | dernière valeur lissée + pente | 12,22 ± 0,48 |
| FD003 | 40 | non : la règle retient W = 40 | dernière valeur lissée + pente | 10,57 ± 0,52 |
| FD004 | 50 | non : la règle retient W = 50 | dernière valeur lissée + pente | 12,52 ± 1,84 |

Chaque essai (gain de RMSE, p de Wilcoxon, décision) est dans `ablation_choix.csv`.

- FD001 : W = 50 est le plus grand W essayé (bord de la grille) : un W plus grand n'a pas été essayé, le gain pourrait continuer ; la grille n'a pas été étendue davantage (un W grand exige un suivi long : voir « Suivi court » et « Limites »). Décision d'équipe à tracer dans une ADR : assumer ce W, ou étendre la grille (60, 70) par une règle écrite avant une nouvelle mesure, en tenant compte du coût en suivi court et en robustesse au suivi tardif.
- FD002 : W = 50 est le plus grand W essayé (bord de la grille) : un W plus grand n'a pas été essayé, le gain pourrait continuer ; la grille n'a pas été étendue davantage (un W grand exige un suivi long : voir « Suivi court » et « Limites »). Décision d'équipe à tracer dans une ADR : assumer ce W, ou étendre la grille (60, 70) par une règle écrite avant une nouvelle mesure, en tenant compte du coût en suivi court et en robustesse au suivi tardif.
- FD004 : W = 50 est le plus grand W essayé (bord de la grille) : un W plus grand n'a pas été essayé, le gain pourrait continuer ; la grille n'a pas été étendue davantage (un W grand exige un suivi long : voir « Suivi court » et « Limites »). Décision d'équipe à tracer dans une ADR : assumer ce W, ou étendre la grille (60, 70) par une règle écrite avant une nouvelle mesure, en tenant compte du coût en suivi court et en robustesse au suivi tardif.

### Courbe de validation sur W (les quatre familles de variables)

| Sous-jeu | W | Variables | RMSE entraînement | RMSE validation ± écart-type | Rapport validation / entraînement |
|---|---|---|---|---|---|
| FD001 | 10 | 60 | 10,90 | 17,69 ± 1,00 | 1,62 |
| FD001 | 20 | 60 | 7,64 | 14,87 ± 0,82 | 1,95 |
| FD001 | 30 | 60 | 5,91 | 12,81 ± 0,84 | 2,17 |
| FD001 | 40 | 60 | 4,81 | 11,61 ± 0,57 | 2,41 |
| FD001 | 50 | 60 | 4,28 | 11,26 ± 0,44 | 2,63 |
| FD002 | 10 | 68 | 14,85 | 18,51 ± 0,58 | 1,25 |
| FD002 | 20 | 68 | 12,49 | 16,90 ± 0,57 | 1,35 |
| FD002 | 30 | 68 | 10,41 | 15,02 ± 0,54 | 1,44 |
| FD002 | 40 | 68 | 8,98 | 13,64 ± 0,55 | 1,52 |
| FD002 | 50 | 68 | 8,04 | 12,86 ± 0,55 | 1,60 |
| FD003 | 10 | 64 | 9,49 | 15,53 ± 1,21 | 1,64 |
| FD003 | 20 | 64 | 6,74 | 13,15 ± 0,80 | 1,95 |
| FD003 | 30 | 64 | 5,22 | 11,64 ± 0,57 | 2,23 |
| FD003 | 40 | 64 | 4,39 | 10,77 ± 0,49 | 2,45 |
| FD003 | 50 | 64 | 3,95 | 10,51 ± 0,46 | 2,66 |
| FD004 | 10 | 68 | 13,79 | 17,11 ± 1,43 | 1,24 |
| FD004 | 20 | 68 | 11,77 | 15,88 ± 1,40 | 1,35 |
| FD004 | 30 | 68 | 10,02 | 14,57 ± 1,58 | 1,45 |
| FD004 | 40 | 68 | 8,87 | 13,64 ± 1,76 | 1,54 |
| FD004 | 50 | 68 | 8,14 | 13,20 ± 2,08 | 1,62 |

## Optimisation des hyperparamètres (Optuna, validation croisée seulement)

**Règle (écrite avant la mesure).** Recherche en validation croisee SEULEMENT (memes 5 plis que le reste, jamais le test), sampler TPE de graine 42, N essais par sous-jeu et par modele ; le premier essai est celui des reglages finaux du projet (la reference est donc dans la recherche). Les nouveaux reglages sont adoptes si, face aux reglages finaux du projet sur les memes plis, le RMSE moyen de validation baisse d'au moins 0,3 cycle ET le test de Wilcoxon apparie sur le RMSE par moteur (prediction hors pli) donne p < 0,05 en faveur des nouveaux reglages ; sinon on garde les reglages finaux du projet. Limite connue : le meilleur de N essais est choisi sur ces memes plis, son gain est optimiste (protocole section 6) ; la validation croisee imbriquee n'est pas faite.

Essais par modèle et par sous-jeu : 30 (le premier est la référence) ; graine 42. Détail de chaque essai : `optuna_essais.csv` ; résumé : `optuna_resume.csv`.

Espace de recherche (protocole §6, `ESPACE_OPTUNA`) :

- xgboost_sans_origine : max_depth ∈ [3 ; 8] (entier), learning_rate ∈ [0,01 ; 0,20] (échelle log), n_estimators ∈ [100 ; 800] (entier), subsample ∈ [0,50 ; 1,00], colsample_bytree ∈ [0,50 ; 1,00], min_child_weight ∈ [1,00 ; 20,00] (échelle log), reg_lambda ∈ [1,00 ; 100,00] (échelle log).
- lightgbm_sans_origine : num_leaves ∈ [4 ; 64] (entier), learning_rate ∈ [0,01 ; 0,20] (échelle log), n_estimators ∈ [100 ; 800] (entier), min_child_samples ∈ [10 ; 200] (entier), subsample ∈ [0,50 ; 1,00], colsample_bytree ∈ [0,50 ; 1,00], reg_lambda ∈ [0,10 ; 100,00] (échelle log).

| Sous-jeu | Modèle | RMSE réglages du projet | RMSE meilleur essai | Gain | p (Wilcoxon) | Adopté | Réglages adoptés |
|---|---|---|---|---|---|---|---|
| FD001 | xgboost_sans_origine | 10,911 | 10,527 | +0,383 | 4,09e-07 | oui | {"colsample_bytree": 0.6217285641704501, "learning_rate": 0.023077895038754487, "max_depth": 8, "min_child_weight": 2.20694368723803, "n_estimators": 467, "reg_lambda": 28.664765264099554, "subsample": 0.7587327030655495} |
| FD001 | lightgbm_sans_origine | 10,903 | 10,447 | +0,456 | 1,2e-06 | oui | {"colsample_bytree": 0.5341867478635923, "learning_rate": 0.02193844370138512, "min_child_samples": 12, "n_estimators": 615, "num_leaves": 40, "reg_lambda": 0.2674095272091674, "subsample": 0.7327483473312816} |
| FD002 | xgboost_sans_origine | 12,595 | 12,218 | +0,377 | 1,87e-16 | oui | {"colsample_bytree": 0.5013116672065652, "learning_rate": 0.011205584550874705, "max_depth": 8, "min_child_weight": 14.381993517226023, "n_estimators": 626, "reg_lambda": 6.027805932356095, "subsample": 0.7598194475886891} |
| FD002 | lightgbm_sans_origine | 12,641 | 12,221 | +0,419 | 2,67e-12 | oui | {"colsample_bytree": 0.5162910981027222, "learning_rate": 0.01113719937853353, "min_child_samples": 66, "n_estimators": 797, "num_leaves": 60, "reg_lambda": 2.1030440847449996, "subsample": 0.6842282115264319} |
| FD003 | xgboost_sans_origine | 10,910 | 10,568 | +0,342 | 5,04e-05 | oui | {"colsample_bytree": 0.7065592445181476, "learning_rate": 0.013653956546366535, "max_depth": 7, "min_child_weight": 1.6987005473299375, "n_estimators": 530, "reg_lambda": 9.59900143137948, "subsample": 0.5457466412061144} |
| FD003 | lightgbm_sans_origine | 10,946 | 10,518 | +0,428 | 0,000101 | oui | {"colsample_bytree": 0.6231046969677367, "learning_rate": 0.02291944804745049, "min_child_samples": 13, "n_estimators": 436, "num_leaves": 54, "reg_lambda": 0.6609106266037654, "subsample": 0.854345052905719} |
| FD004 | xgboost_sans_origine | 12,858 | 12,523 | +0,335 | 2,17e-18 | oui | {"colsample_bytree": 0.6172871777216232, "learning_rate": 0.018406822634459453, "max_depth": 8, "min_child_weight": 1.4828902831412516, "n_estimators": 430, "reg_lambda": 37.15573119827835, "subsample": 0.6226582610680356} |
| FD004 | lightgbm_sans_origine | 13,016 | 12,587 | +0,429 | 7,58e-18 | oui | {"colsample_bytree": 0.5315212390294397, "learning_rate": 0.01961521453700422, "min_child_samples": 146, "n_estimators": 270, "num_leaves": 49, "reg_lambda": 19.962204478189292, "subsample": 0.6782546215874985} |

## Sur ou sous-apprentissage, pli par pli

**Règle (écrite avant la mesure).** Par pli : biais (sous-apprentissage) si le R2 d'entrainement est inferieur a 0,80 ; sinon variance (sur-apprentissage) si RMSE de validation / RMSE d'entrainement >= 1,5 ; sinon bon ajustement. Les 5 plis de chaque modèle sont dans `diagnostic_par_pli.csv` ; résumé :

| Sous-jeu | Modèle | Rapport min – max entre plis | R² entraînement min – max | Plis : bon ajustement / variance / biais |
|---|---|---|---|---|
| FD001 | xgboost_sans_origine | 2,80 – 3,46 | 0,993 – 0,994 | 0 / 5 / 0 |
| FD001 | lightgbm_sans_origine | 2,79 – 3,35 | 0,993 – 0,994 | 0 / 5 / 0 |
| FD002 | xgboost_sans_origine | 1,51 – 1,74 | 0,968 – 0,970 | 0 / 5 / 0 |
| FD002 | lightgbm_sans_origine | 1,47 – 1,69 | 0,966 – 0,968 | 1 / 4 / 0 |
| FD003 | xgboost_sans_origine | 2,11 – 2,43 | 0,986 – 0,987 | 0 / 5 / 0 |
| FD003 | lightgbm_sans_origine | 3,08 – 3,56 | 0,994 – 0,994 | 0 / 5 / 0 |
| FD004 | xgboost_sans_origine | 1,27 – 1,99 | 0,958 – 0,966 | 3 / 2 / 0 |
| FD004 | lightgbm_sans_origine | 1,03 – 1,65 | 0,936 – 0,950 | 3 / 2 / 0 |

## Courbe d'apprentissage (XGBoost et LightGBM)

**Règle de lecture (écrite avant la mesure).** Pour chaque pli, le modele est entraine sur une part (1/8, 1/4, 1/2, 3/4, tout) des moteurs d'entrainement du pli (3 tirages par taille sauf a 100 %) et mesure sur les memes moteurs de validation. Lecture : si le RMSE de validation baisse encore d'au moins 0,3 cycle entre 3/4 et la totalite des moteurs, plus de moteurs aideraient ; sinon la courbe est plate et la limite vient des variables ou du modele.

| Sous-jeu | Modèle | Part des moteurs | Moteurs d'entraînement (moyenne) | RMSE entraînement | RMSE validation |
|---|---|---|---|---|---|
| FD001 | XGBoost | 0,125 | 10,0 | 1,23 | 14,71 |
| FD001 | XGBoost | 0,250 | 20,0 | 1,67 | 12,57 |
| FD001 | XGBoost | 0,500 | 40,0 | 2,40 | 11,26 |
| FD001 | XGBoost | 0,750 | 60,0 | 2,99 | 10,80 |
| FD001 | XGBoost | 1,000 | 80,0 | 3,49 | 10,53 |
| FD001 | LightGBM | 0,125 | 10,0 | 0,48 | 14,20 |
| FD001 | LightGBM | 0,250 | 20,0 | 0,90 | 12,22 |
| FD001 | LightGBM | 0,500 | 40,0 | 1,81 | 11,00 |
| FD001 | LightGBM | 0,750 | 60,0 | 2,72 | 10,60 |
| FD001 | LightGBM | 1,000 | 80,0 | 3,45 | 10,45 |
| FD002 | XGBoost | 0,125 | 26,0 | 2,74 | 13,97 |
| FD002 | XGBoost | 0,250 | 52,0 | 3,97 | 13,08 |
| FD002 | XGBoost | 0,500 | 104,0 | 5,61 | 12,64 |
| FD002 | XGBoost | 0,750 | 156,0 | 6,71 | 12,34 |
| FD002 | XGBoost | 1,000 | 208,0 | 7,34 | 12,22 |
| FD002 | LightGBM | 0,125 | 26,0 | 3,43 | 14,12 |
| FD002 | LightGBM | 0,250 | 52,0 | 3,80 | 13,13 |
| FD002 | LightGBM | 0,500 | 104,0 | 5,60 | 12,68 |
| FD002 | LightGBM | 0,750 | 156,0 | 6,83 | 12,34 |
| FD002 | LightGBM | 1,000 | 208,0 | 7,61 | 12,22 |
| FD003 | XGBoost | 0,125 | 10,0 | 1,70 | 15,50 |
| FD003 | XGBoost | 0,250 | 20,0 | 2,34 | 12,78 |
| FD003 | XGBoost | 0,500 | 40,0 | 3,49 | 11,80 |
| FD003 | XGBoost | 0,750 | 60,0 | 4,21 | 10,98 |
| FD003 | XGBoost | 1,000 | 80,0 | 4,76 | 10,57 |
| FD003 | LightGBM | 0,125 | 10,0 | 0,57 | 15,12 |
| FD003 | LightGBM | 0,250 | 20,0 | 0,90 | 12,61 |
| FD003 | LightGBM | 0,500 | 40,0 | 1,77 | 11,66 |
| FD003 | LightGBM | 0,750 | 60,0 | 2,53 | 10,90 |
| FD003 | LightGBM | 1,000 | 80,0 | 3,19 | 10,52 |
| FD004 | XGBoost | 0,125 | 25,0 | 3,84 | 14,50 |
| FD004 | XGBoost | 0,250 | 50,0 | 5,19 | 13,88 |
| FD004 | XGBoost | 0,500 | 100,0 | 6,56 | 13,07 |
| FD004 | XGBoost | 0,750 | 149,2 | 7,32 | 12,86 |
| FD004 | XGBoost | 1,000 | 199,2 | 7,99 | 12,52 |
| FD004 | LightGBM | 0,125 | 25,0 | 8,33 | 14,62 |
| FD004 | LightGBM | 0,250 | 50,0 | 8,48 | 13,84 |
| FD004 | LightGBM | 0,500 | 100,0 | 8,81 | 13,08 |
| FD004 | LightGBM | 0,750 | 149,2 | 9,33 | 12,88 |
| FD004 | LightGBM | 1,000 | 199,2 | 9,86 | 12,59 |

- FD001, XGBoost : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,27 cycle : plus de moteurs n'aideraient pas (courbe plate au sens de la règle).
- FD001, LightGBM : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,15 cycle : plus de moteurs n'aideraient pas (courbe plate au sens de la règle).
- FD002, XGBoost : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,12 cycle : plus de moteurs n'aideraient pas (courbe plate au sens de la règle).
- FD002, LightGBM : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,12 cycle : plus de moteurs n'aideraient pas (courbe plate au sens de la règle).
- FD003, XGBoost : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,41 cycle : plus de moteurs aideraient.
- FD003, LightGBM : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,38 cycle : plus de moteurs aideraient.
- FD004, XGBoost : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,34 cycle : plus de moteurs aideraient.
- FD004, LightGBM : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,29 cycle : plus de moteurs n'aideraient pas (courbe plate au sens de la règle).

Contrairement à l'ablation, la courbe d'apprentissage compare des tailles d'entraînement : elle ne choisit rien. Elle est dans `courbe_apprentissage.csv` (une ligne par pli, taille et tirage) et `courbe_apprentissage_resume.csv`.

## Seuil d'alerte choisi sur la validation (protocole §4), non adopté

Règle du protocole : parmi les seuils qui donnent un rappel d'au moins 0,95 en validation croisée (prédictions hors pli), prendre celui qui maximise la précision. Le produit garde 30 cycles (`SEUIL_ALERTE_DEFAUT`) : ce lot ne le change pas. Le tableau dit ce que donnerait le seuil choisi, face au seuil N du projet.

| Sous-jeu | Modèle | N (cycles) | Seuil choisi (RUL prédite ≤) | Précision au seuil choisi | Rappel au seuil choisi | Rappel avec seuil = N | Précision avec seuil = N |
|---|---|---|---|---|---|---|---|
| FD001 | xgboost_sans_origine | 15 | 17,3 | 86,1 % | 95,0 % | 88,9 % | 92,4 % |
| FD001 | xgboost_sans_origine | 30 | 34,7 | 87,2 % | 95,0 % | 88,5 % | 93,4 % |
| FD001 | xgboost_sans_origine | 50 | 54,3 | 92,5 % | 95,0 % | 90,7 % | 95,5 % |
| FD001 | lightgbm_sans_origine | 15 | 17,0 | 87,7 % | 95,1 % | 89,6 % | 92,3 % |
| FD001 | lightgbm_sans_origine | 30 | 33,6 | 89,1 % | 95,0 % | 88,8 % | 94,2 % |
| FD001 | lightgbm_sans_origine | 50 | 53,6 | 93,0 % | 95,0 % | 91,2 % | 95,5 % |
| FD002 | xgboost_sans_origine | 15 | 17,3 | 87,3 % | 95,0 % | 88,5 % | 92,8 % |
| FD002 | xgboost_sans_origine | 30 | 34,8 | 88,9 % | 95,0 % | 88,7 % | 95,3 % |
| FD002 | xgboost_sans_origine | 50 | 57,5 | 88,0 % | 95,0 % | 89,0 % | 94,5 % |
| FD002 | lightgbm_sans_origine | 15 | 17,4 | 86,3 % | 95,0 % | 88,5 % | 92,0 % |
| FD002 | lightgbm_sans_origine | 30 | 34,5 | 88,7 % | 95,0 % | 88,7 % | 94,7 % |
| FD002 | lightgbm_sans_origine | 50 | 57,6 | 87,8 % | 95,0 % | 89,2 % | 94,4 % |
| FD003 | xgboost_sans_origine | 15 | 17,2 | 88,1 % | 95,0 % | 88,5 % | 93,8 % |
| FD003 | xgboost_sans_origine | 30 | 34,1 | 89,9 % | 95,0 % | 89,4 % | 95,9 % |
| FD003 | xgboost_sans_origine | 50 | 56,0 | 90,4 % | 95,0 % | 89,3 % | 95,1 % |
| FD003 | lightgbm_sans_origine | 15 | 17,1 | 87,5 % | 95,0 % | 89,5 % | 93,9 % |
| FD003 | lightgbm_sans_origine | 30 | 32,9 | 91,7 % | 95,0 % | 90,3 % | 96,3 % |
| FD003 | lightgbm_sans_origine | 50 | 55,5 | 90,1 % | 95,0 % | 90,0 % | 94,8 % |
| FD004 | xgboost_sans_origine | 15 | 24,5 | 66,5 % | 95,0 % | 76,6 % | 89,0 % |
| FD004 | xgboost_sans_origine | 30 | 38,1 | 81,6 % | 95,0 % | 83,6 % | 92,0 % |
| FD004 | xgboost_sans_origine | 50 | 60,4 | 84,8 % | 95,0 % | 87,0 % | 92,6 % |
| FD004 | lightgbm_sans_origine | 15 | 23,8 | 69,0 % | 95,0 % | 75,4 % | 89,2 % |
| FD004 | lightgbm_sans_origine | 30 | 37,8 | 82,7 % | 95,0 % | 83,1 % | 92,4 % |
| FD004 | lightgbm_sans_origine | 50 | 60,2 | 84,7 % | 95,0 % | 87,0 % | 92,7 % |

## Courbes de validation selon la complexité (protocole §5)

XGBoost sans origine, W et familles retenus, réglages adoptés pour tout le reste ; un seul réglage varie à la fois (`max_depth` ∈ {2, 4, 6, 8, 10}, puis `n_estimators` ∈ {100, 200, 400, 800} plus la valeur adoptée). Mêmes 5 plis que le reste ; erreur d'entraînement et de validation (RMSE, MAE), moyennes entre plis. Pour `n_estimators`, un seul entraînement à 800 arbres par pli, puis arbres tronqués (`iteration_range`) : les n premiers arbres sont ceux d'un modèle à n arbres (vérifié par `tests/test_sans_origine.py`). Cette courbe décrit, elle ne choisit rien : les réglages viennent d'Optuna. Détail par pli : `courbes_validation_reglages.csv`. Marque ★ : valeur des réglages adoptés.

| Sous-jeu | Réglage | Valeur | RMSE entraînement | RMSE validation ± écart-type | MAE entraînement | MAE validation |
|---|---|---|---|---|---|---|
| FD001 | max_depth | 2 | 11,00 | 12,44 ± 0,53 | 8,32 | 9,48 |
| FD001 | max_depth | 4 | 7,96 | 10,93 ± 0,46 | 5,64 | 7,92 |
| FD001 | max_depth | 6 | 5,50 | 10,59 ± 0,54 | 3,72 | 7,50 |
| FD001 | max_depth | 8 ★ | 3,49 | 10,53 ± 0,57 | 2,28 | 7,41 |
| FD001 | max_depth | 10 | 2,30 | 10,52 ± 0,58 | 1,45 | 7,39 |
| FD001 | n_estimators | 100 | 8,99 | 12,21 ± 0,55 | 7,65 | 10,21 |
| FD001 | n_estimators | 200 | 5,90 | 10,67 ± 0,58 | 4,09 | 7,70 |
| FD001 | n_estimators | 400 | 4,01 | 10,52 ± 0,57 | 2,63 | 7,42 |
| FD001 | n_estimators | 467 ★ | 3,49 | 10,53 ± 0,57 | 2,28 | 7,41 |
| FD001 | n_estimators | 800 | 1,97 | 10,55 ± 0,57 | 1,29 | 7,41 |
| FD002 | max_depth | 2 | 13,86 | 14,40 ± 0,58 | 10,52 | 10,95 |
| FD002 | max_depth | 4 | 11,46 | 12,83 ± 0,52 | 8,28 | 9,31 |
| FD002 | max_depth | 6 | 9,50 | 12,33 ± 0,51 | 6,60 | 8,67 |
| FD002 | max_depth | 8 ★ | 7,34 | 12,22 ± 0,48 | 4,97 | 8,50 |
| FD002 | max_depth | 10 | 5,26 | 12,18 ± 0,48 | 3,51 | 8,45 |
| FD002 | n_estimators | 100 | 17,94 | 19,05 ± 0,20 | 16,29 | 17,28 |
| FD002 | n_estimators | 200 | 11,24 | 13,57 ± 0,40 | 9,34 | 11,09 |
| FD002 | n_estimators | 400 | 8,49 | 12,30 ± 0,49 | 5,92 | 8,68 |
| FD002 | n_estimators | 626 ★ | 7,34 | 12,22 ± 0,48 | 4,97 | 8,50 |
| FD002 | n_estimators | 800 | 6,66 | 12,22 ± 0,47 | 4,48 | 8,48 |
| FD003 | max_depth | 2 | 11,55 | 13,01 ± 0,69 | 8,06 | 9,07 |
| FD003 | max_depth | 4 | 8,28 | 11,13 ± 0,59 | 5,48 | 7,36 |
| FD003 | max_depth | 6 | 5,81 | 10,62 ± 0,55 | 3,69 | 6,78 |
| FD003 | max_depth | 8 | 3,81 | 10,57 ± 0,50 | 2,35 | 6,66 |
| FD003 | max_depth | 10 | 2,54 | 10,60 ± 0,53 | 1,52 | 6,67 |
| FD003 | n_estimators | 100 | 13,62 | 15,78 ± 0,57 | 12,04 | 13,83 |
| FD003 | n_estimators | 200 | 7,49 | 11,43 ± 0,62 | 5,77 | 8,39 |
| FD003 | n_estimators | 400 | 5,39 | 10,63 ± 0,57 | 3,39 | 6,76 |
| FD003 | n_estimators | 530 ★ | 4,76 | 10,57 ± 0,52 | 2,97 | 6,69 |
| FD003 | n_estimators | 800 | 3,58 | 10,56 ± 0,50 | 2,25 | 6,67 |
| FD004 | max_depth | 2 | 13,72 | 14,26 ± 1,68 | 9,25 | 9,66 |
| FD004 | max_depth | 4 | 11,73 | 13,02 ± 1,85 | 7,68 | 8,56 |
| FD004 | max_depth | 6 | 9,86 | 12,63 ± 1,87 | 6,28 | 8,07 |
| FD004 | max_depth | 8 ★ | 7,99 | 12,52 ± 1,84 | 5,00 | 7,88 |
| FD004 | max_depth | 10 | 6,39 | 12,51 ± 1,84 | 3,92 | 7,83 |
| FD004 | n_estimators | 100 | 13,09 | 14,78 ± 1,20 | 10,82 | 12,03 |
| FD004 | n_estimators | 200 | 9,76 | 12,74 ± 1,76 | 6,54 | 8,46 |
| FD004 | n_estimators | 400 | 8,18 | 12,52 ± 1,85 | 5,12 | 7,88 |
| FD004 | n_estimators | 430 ★ | 7,99 | 12,52 ± 1,84 | 5,00 | 7,88 |
| FD004 | n_estimators | 800 | 6,01 | 12,56 ± 1,82 | 3,72 | 7,90 |

- FD001, max_depth : RMSE de validation le plus bas à 10 (10,52) ; valeur adoptée 8 (10,53).
- FD001, n_estimators : RMSE de validation le plus bas à 400 (10,52) ; valeur adoptée 467 (10,53).
- FD002, max_depth : RMSE de validation le plus bas à 10 (12,18) ; valeur adoptée 8 (12,22).
- FD002, n_estimators : RMSE de validation le plus bas à 800 (12,22) ; valeur adoptée 626 (12,22).
- FD003, max_depth : RMSE de validation le plus bas à 8 (10,57) ; la valeur adoptée n'est pas dans la grille.
- FD003, n_estimators : RMSE de validation le plus bas à 800 (10,56) ; valeur adoptée 530 (10,57).
- FD004, max_depth : RMSE de validation le plus bas à 10 (12,51) ; valeur adoptée 8 (12,52).
- FD004, n_estimators : RMSE de validation le plus bas à 400 (12,52) ; valeur adoptée 430 (12,52).

## Classification « panne dans N cycles » (protocole §4)

Classe positive : RUL vraie ≤ N (validation : RUL plafonnée à 125 ; test : RUL vraie non plafonnée). N = 15, 30, 50. Matrices de confusion (lignes = vrai, colonnes = prédit : vn, fp, fn, vp), accuracy avec la proportion de positifs, précision, rappel, F1, AUC ROC et précision moyenne sont dans `cv_classification.csv` et `test_classification.csv` (méthode 1, seuil = N), `cv_classifieur.csv` et `test_classifieur.csv` (méthode 2). La comparaison des deux méthodes est dans `comparaison_methodes_classification.csv`.

**Méthode 2 (classifieur dédié).** Un XGBClassifier par horizon N (15, 30, 50), étiquette 1 si la RUL vraie plafonnée est ≤ N, sur les mêmes variables que la régression, réglages fixés dans le code (`REGLAGES_CLASSIFIEUR`), validation par StratifiedGroupKFold (5 plis, mélange, graine 42, groupes = moteurs : un moteur n'est jamais des deux côtés). Le seuil de probabilité est choisi sur les probabilités hors pli de la validation SEULEMENT : rappel minimal 0,95, précision maximale (même règle que `choisir_seuil_alerte`). Au test, le seuil est celui de la validation et le test est un rapport. La méthode 1 (régression, alerte si RUL prédite ≤ seuil) est lue de la même façon, avec son seuil choisi par la même règle sur les prédictions hors pli.

Réglages du classifieur (fixés dans le code, aucune recherche) : {"colsample_bytree": 0.8, "eval_metric": "logloss", "learning_rate": 0.05, "max_depth": 4, "min_child_weight": 5.0, "n_estimators": 300, "n_jobs": 4, "random_state": 42, "reg_lambda": 10.0, "subsample": 0.8}.

Limites. (1) Les plis du classifieur (StratifiedGroupKFold) ne sont pas ceux de la régression (GroupKFold) : les deux méthodes sont comparées sur les mêmes lignes d'entraînement, mais pas avec le même découpage. (2) En validation, le seuil est choisi et les métriques sont calculées sur les mêmes prédictions hors pli : précision et rappel au seuil choisi sont légèrement optimistes ; seul le test est indépendant du choix. (3) Le seuil d'alerte du produit reste 30 cycles : le seuil choisi est publié, pas adopté.

### Méthode 1 (alerte si RUL prédite ≤ N), XGBoost sans origine

| Sous-jeu | Partie | N | Positifs | vn | fp | fn | vp | Accuracy | Précision | Rappel | F1 | AUC ROC | Précision moyenne |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FD001 | validation | 15 | 7,8 % | 18914 | 117 | 177 | 1423 | 98,6 % | 92,4 % | 88,9 % | 0,906 | 0,997 | 0,974 |
| FD001 | validation | 30 | 15,0 % | 17337 | 194 | 356 | 2744 | 97,3 % | 93,4 % | 88,5 % | 0,909 | 0,996 | 0,980 |
| FD001 | validation | 50 | 24,7 % | 15315 | 216 | 475 | 4625 | 96,7 % | 95,5 % | 90,7 % | 0,930 | 0,996 | 0,987 |
| FD001 | test K = 0 | 15 | 10,0 % | 88 | 2 | 2 | 8 | 96,0 % | 80,0 % | 80,0 % | 0,800 | 0,991 | 0,923 |
| FD001 | test K = 0 | 30 | 25,0 % | 75 | 0 | 3 | 22 | 97,0 % | 100,0 % | 88,0 % | 0,936 | 0,996 | 0,990 |
| FD001 | test K = 0 | 50 | 33,0 % | 65 | 2 | 4 | 29 | 94,0 % | 93,5 % | 87,9 % | 0,906 | 0,990 | 0,981 |
| FD002 | validation | 15 | 7,7 % | 49313 | 286 | 479 | 3681 | 98,6 % | 92,8 % | 88,5 % | 0,906 | 0,998 | 0,976 |
| FD002 | validation | 30 | 15,0 % | 45345 | 354 | 911 | 7149 | 97,6 % | 95,3 % | 88,7 % | 0,919 | 0,997 | 0,983 |
| FD002 | validation | 50 | 24,7 % | 39813 | 686 | 1461 | 11799 | 96,0 % | 94,5 % | 89,0 % | 0,917 | 0,993 | 0,981 |
| FD002 | test K = 0 | 15 | 17,8 % | 211 | 2 | 9 | 37 | 95,8 % | 94,9 % | 80,4 % | 0,871 | 0,995 | 0,977 |
| FD002 | test K = 0 | 30 | 23,6 % | 196 | 2 | 1 | 60 | 98,8 % | 96,8 % | 98,4 % | 0,976 | 0,999 | 0,997 |
| FD002 | test K = 0 | 50 | 34,0 % | 169 | 2 | 4 | 84 | 97,7 % | 97,7 % | 95,5 % | 0,966 | 0,996 | 0,993 |
| FD003 | validation | 15 | 6,5 % | 23026 | 94 | 184 | 1416 | 98,9 % | 93,8 % | 88,5 % | 0,911 | 0,998 | 0,975 |
| FD003 | validation | 30 | 12,5 % | 21503 | 117 | 330 | 2770 | 98,2 % | 95,9 % | 89,4 % | 0,925 | 0,998 | 0,986 |
| FD003 | validation | 50 | 20,6 % | 19385 | 235 | 546 | 4554 | 96,8 % | 95,1 % | 89,3 % | 0,921 | 0,996 | 0,985 |
| FD003 | test K = 0 | 15 | 10,0 % | 90 | 0 | 2 | 8 | 98,0 % | 100,0 % | 80,0 % | 0,889 | 0,997 | 0,973 |
| FD003 | test K = 0 | 30 | 20,0 % | 78 | 2 | 1 | 19 | 97,0 % | 90,5 % | 95,0 % | 0,927 | 0,999 | 0,995 |
| FD003 | test K = 0 | 50 | 29,0 % | 68 | 3 | 2 | 27 | 95,0 % | 90,0 % | 93,1 % | 0,915 | 0,990 | 0,978 |
| FD004 | validation | 15 | 6,5 % | 56887 | 378 | 934 | 3050 | 97,9 % | 89,0 % | 76,6 % | 0,823 | 0,993 | 0,908 |
| FD004 | validation | 30 | 12,6 % | 52967 | 563 | 1264 | 6455 | 97,0 % | 92,0 % | 83,6 % | 0,876 | 0,993 | 0,944 |
| FD004 | validation | 50 | 20,7 % | 47664 | 886 | 1652 | 11047 | 95,9 % | 92,6 % | 87,0 % | 0,897 | 0,990 | 0,954 |
| FD004 | test K = 0 | 15 | 14,5 % | 211 | 1 | 16 | 20 | 93,1 % | 95,2 % | 55,6 % | 0,702 | 0,987 | 0,937 |
| FD004 | test K = 0 | 30 | 21,4 % | 191 | 4 | 7 | 46 | 95,6 % | 92,0 % | 86,8 % | 0,893 | 0,991 | 0,972 |
| FD004 | test K = 0 | 50 | 32,3 % | 167 | 1 | 7 | 73 | 96,8 % | 98,6 % | 91,2 % | 0,948 | 0,997 | 0,993 |

### Méthode 2 (classifieur dédié), seuil de probabilité choisi en validation

| Sous-jeu | Partie | N | Seuil de probabilité | Positifs | vn | fp | fn | vp | Accuracy | Précision | Rappel | F1 | AUC ROC | Précision moyenne |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FD001 | validation | 15 | 0,275 | 7,8 % | 18822 | 209 | 79 | 1521 | 98,6 % | 87,9 % | 95,1 % | 0,914 | 0,998 | 0,980 |
| FD001 | validation | 30 | 0,424 | 15,0 % | 17290 | 241 | 154 | 2946 | 98,1 % | 92,4 % | 95,0 % | 0,937 | 0,998 | 0,987 |
| FD001 | validation | 50 | 0,366 | 24,7 % | 15195 | 336 | 253 | 4847 | 97,1 % | 93,5 % | 95,0 % | 0,943 | 0,996 | 0,989 |
| FD001 | test K = 0 | 15 | 0,275 | 10,0 % | 88 | 2 | 1 | 9 | 97,0 % | 81,8 % | 90,0 % | 0,857 | 0,994 | 0,954 |
| FD001 | test K = 0 | 30 | 0,424 | 25,0 % | 74 | 1 | 5 | 20 | 94,0 % | 95,2 % | 80,0 % | 0,870 | 0,996 | 0,987 |
| FD001 | test K = 0 | 50 | 0,366 | 33,0 % | 63 | 4 | 4 | 29 | 92,0 % | 87,9 % | 87,9 % | 0,879 | 0,987 | 0,977 |
| FD002 | validation | 15 | 0,305 | 7,7 % | 49067 | 532 | 208 | 3952 | 98,6 % | 88,1 % | 95,0 % | 0,914 | 0,998 | 0,979 |
| FD002 | validation | 30 | 0,302 | 15,0 % | 44813 | 886 | 403 | 7657 | 97,6 % | 89,6 % | 95,0 % | 0,922 | 0,997 | 0,984 |
| FD002 | validation | 50 | 0,295 | 24,7 % | 38950 | 1549 | 663 | 12597 | 95,9 % | 89,0 % | 95,0 % | 0,919 | 0,994 | 0,982 |
| FD002 | test K = 0 | 15 | 0,305 | 17,8 % | 210 | 3 | 8 | 38 | 95,8 % | 92,7 % | 82,6 % | 0,874 | 0,996 | 0,979 |
| FD002 | test K = 0 | 30 | 0,302 | 23,6 % | 194 | 4 | 1 | 60 | 98,1 % | 93,8 % | 98,4 % | 0,960 | 0,999 | 0,998 |
| FD002 | test K = 0 | 50 | 0,295 | 34,0 % | 163 | 8 | 1 | 87 | 96,5 % | 91,6 % | 98,9 % | 0,951 | 0,996 | 0,994 |
| FD003 | validation | 15 | 0,330 | 6,5 % | 22956 | 164 | 80 | 1520 | 99,0 % | 90,3 % | 95,0 % | 0,926 | 0,999 | 0,984 |
| FD003 | validation | 30 | 0,456 | 12,5 % | 21398 | 222 | 155 | 2945 | 98,5 % | 93,0 % | 95,0 % | 0,940 | 0,998 | 0,989 |
| FD003 | validation | 50 | 0,344 | 20,6 % | 19217 | 403 | 255 | 4845 | 97,3 % | 92,3 % | 95,0 % | 0,936 | 0,997 | 0,988 |
| FD003 | test K = 0 | 15 | 0,330 | 10,0 % | 89 | 1 | 0 | 10 | 99,0 % | 90,9 % | 100,0 % | 0,952 | 0,998 | 0,981 |
| FD003 | test K = 0 | 30 | 0,456 | 20,0 % | 78 | 2 | 1 | 19 | 97,0 % | 90,5 % | 95,0 % | 0,927 | 0,998 | 0,993 |
| FD003 | test K = 0 | 50 | 0,344 | 29,0 % | 65 | 6 | 1 | 28 | 93,0 % | 82,4 % | 96,6 % | 0,889 | 0,991 | 0,980 |
| FD004 | validation | 15 | 0,240 | 6,5 % | 56427 | 838 | 199 | 3785 | 98,3 % | 81,9 % | 95,0 % | 0,880 | 0,997 | 0,946 |
| FD004 | validation | 30 | 0,291 | 12,6 % | 52406 | 1124 | 383 | 7336 | 97,5 % | 86,7 % | 95,0 % | 0,907 | 0,995 | 0,965 |
| FD004 | validation | 50 | 0,260 | 20,7 % | 46638 | 1912 | 634 | 12065 | 95,8 % | 86,3 % | 95,0 % | 0,905 | 0,991 | 0,967 |
| FD004 | test K = 0 | 15 | 0,240 | 14,5 % | 211 | 1 | 7 | 29 | 96,8 % | 96,7 % | 80,6 % | 0,879 | 0,997 | 0,982 |
| FD004 | test K = 0 | 30 | 0,291 | 21,4 % | 188 | 7 | 2 | 51 | 96,4 % | 87,9 % | 96,2 % | 0,919 | 0,996 | 0,986 |
| FD004 | test K = 0 | 50 | 0,260 | 32,3 % | 160 | 8 | 0 | 80 | 96,8 % | 90,9 % | 100,0 % | 0,952 | 0,996 | 0,992 |

### Méthode 1 contre méthode 2 (seuils choisis en validation : rappel minimal 0,95, précision maximale)

| Sous-jeu | Partie | N | AUC (1 / 2) | Précision moyenne (1 / 2) | Rappel au seuil (1 / 2) | Précision au seuil (1 / 2) | Seuil (1, cycles / 2, probabilité) |
|---|---|---|---|---|---|---|---|
| FD001 | validation | 15 | 0,997 / 0,998 | 0,974 / 0,980 | 95,0 % / 95,1 % | 86,1 % / 87,9 % | 17,3 / 0,275 |
| FD001 | validation | 30 | 0,996 / 0,998 | 0,980 / 0,987 | 95,0 % / 95,0 % | 87,2 % / 92,4 % | 34,7 / 0,424 |
| FD001 | validation | 50 | 0,996 / 0,996 | 0,987 / 0,989 | 95,0 % / 95,0 % | 92,5 % / 93,5 % | 54,3 / 0,366 |
| FD001 | test K = 0 | 15 | 0,991 / 0,994 | 0,923 / 0,954 | 100,0 % / 90,0 % | 83,3 % / 81,8 % | 17,3 / 0,275 |
| FD001 | test K = 0 | 30 | 0,996 / 0,996 | 0,990 / 0,987 | 92,0 % / 80,0 % | 88,5 % / 95,2 % | 34,7 / 0,424 |
| FD001 | test K = 0 | 50 | 0,990 / 0,987 | 0,981 / 0,977 | 90,9 % / 87,9 % | 90,9 % / 87,9 % | 54,3 / 0,366 |
| FD002 | validation | 15 | 0,998 / 0,998 | 0,976 / 0,979 | 95,0 % / 95,0 % | 87,3 % / 88,1 % | 17,3 / 0,305 |
| FD002 | validation | 30 | 0,997 / 0,997 | 0,983 / 0,984 | 95,0 % / 95,0 % | 88,9 % / 89,6 % | 34,8 / 0,302 |
| FD002 | validation | 50 | 0,993 / 0,994 | 0,981 / 0,982 | 95,0 % / 95,0 % | 88,0 % / 89,0 % | 57,5 / 0,295 |
| FD002 | test K = 0 | 15 | 0,995 / 0,996 | 0,977 / 0,979 | 89,1 % / 82,6 % | 91,1 % / 92,7 % | 17,3 / 0,305 |
| FD002 | test K = 0 | 30 | 0,999 / 0,999 | 0,997 / 0,998 | 98,4 % / 98,4 % | 96,8 % / 93,8 % | 34,8 / 0,302 |
| FD002 | test K = 0 | 50 | 0,996 / 0,996 | 0,993 / 0,994 | 96,6 % / 98,9 % | 91,4 % / 91,6 % | 57,5 / 0,295 |
| FD003 | validation | 15 | 0,998 / 0,999 | 0,975 / 0,984 | 95,0 % / 95,0 % | 88,1 % / 90,3 % | 17,2 / 0,330 |
| FD003 | validation | 30 | 0,998 / 0,998 | 0,986 / 0,989 | 95,0 % / 95,0 % | 89,9 % / 93,0 % | 34,1 / 0,456 |
| FD003 | validation | 50 | 0,996 / 0,997 | 0,985 / 0,988 | 95,0 % / 95,0 % | 90,4 % / 92,3 % | 56,0 / 0,344 |
| FD003 | test K = 0 | 15 | 0,997 / 0,998 | 0,973 / 0,981 | 90,0 % / 100,0 % | 90,0 % / 90,9 % | 17,2 / 0,330 |
| FD003 | test K = 0 | 30 | 0,999 / 0,998 | 0,995 / 0,993 | 100,0 % / 95,0 % | 90,9 % / 90,5 % | 34,1 / 0,456 |
| FD003 | test K = 0 | 50 | 0,990 / 0,991 | 0,978 / 0,980 | 96,6 % / 96,6 % | 77,8 % / 82,4 % | 56,0 / 0,344 |
| FD004 | validation | 15 | 0,993 / 0,997 | 0,908 / 0,946 | 95,0 % / 95,0 % | 66,5 % / 81,9 % | 24,5 / 0,240 |
| FD004 | validation | 30 | 0,993 / 0,995 | 0,944 / 0,965 | 95,0 % / 95,0 % | 81,6 % / 86,7 % | 38,1 / 0,291 |
| FD004 | validation | 50 | 0,990 / 0,991 | 0,954 / 0,967 | 95,0 % / 95,0 % | 84,8 % / 86,3 % | 60,4 / 0,260 |
| FD004 | test K = 0 | 15 | 0,987 / 0,997 | 0,937 / 0,982 | 94,4 % / 80,6 % | 77,3 % / 96,7 % | 24,5 / 0,240 |
| FD004 | test K = 0 | 30 | 0,991 / 0,996 | 0,972 / 0,986 | 94,3 % / 96,2 % | 79,4 % / 87,9 % | 38,1 / 0,291 |
| FD004 | test K = 0 | 50 | 0,997 / 0,996 | 0,993 / 0,992 | 100,0 % / 100,0 % | 90,9 % / 90,9 % | 60,4 / 0,260 |

Lecture, sur 24 comparaisons (sous-jeu, partie, N) : l'AUC de la méthode 2 est strictement supérieure à celle de la méthode 1 dans 20 cas, la précision moyenne dans 20 cas. Aucun test de significativité n'est fait entre les deux méthodes (les plis ne sont pas les mêmes) : ces comptes décrivent, ils ne concluent pas.

## Importance des variables après sélection (protocole §7)

Deux mesures, dans `importance_variables.csv` (toutes les variables). **Gain natif** du modèle final (celui qui est écrit) : gain total de chaque variable (XGBoost `total_gain`, LightGBM `gain`), en part du gain total. **Permutation hors pli** (XGBoost seulement) : sur chaque pli, `sklearn.inspection.permutation_importance` sur les moteurs de validation avec le modèle du pli, 5 répétitions, graine 42, score RMSE ; valeur = hausse du RMSE (cycles) quand la variable est mélangée, moyenne entre les 5 plis. Des variables corrélées (une même grandeur peut apparaître par plusieurs capteurs et par deux familles) se partagent l'information : mélanger l'une laisse les autres la porter, donc la permutation peut sous-estimer des variables redondantes. **Non fait** : permutation pour LightGBM (coût : une prédiction par variable, répétition et pli) ; valeurs de Shapley (Phase 5).

Dix premières variables de XGBoost sans origine, classées par permutation :

| Sous-jeu | Rang | Variable | Hausse du RMSE par permutation ± écart-type entre plis | Part du gain total | Rang par gain |
|---|---|---|---|---|---|
| FD001 | 1 | `sensor_12_pente50` | 1,830 ± 0,207 | 3,6 % | 7 |
| FD001 | 2 | `sensor_11_pente50` | 1,826 ± 0,222 | 5,9 % | 4 |
| FD001 | 3 | `sensor_4_derniere` | 1,712 ± 0,168 | 28,6 % | 1 |
| FD001 | 4 | `sensor_4_pente50` | 1,573 ± 0,332 | 3,3 % | 9 |
| FD001 | 5 | `sensor_11_derniere` | 1,557 ± 0,387 | 14,5 % | 2 |
| FD001 | 6 | `sensor_9_derniere` | 1,319 ± 0,098 | 4,3 % | 6 |
| FD001 | 7 | `sensor_7_pente50` | 1,251 ± 0,433 | 2,2 % | 11 |
| FD001 | 8 | `sensor_14_pente50` | 1,154 ± 0,396 | 1,2 % | 18 |
| FD001 | 9 | `sensor_2_pente50` | 1,097 ± 0,278 | 1,5 % | 15 |
| FD001 | 10 | `sensor_9_pente50` | 0,978 ± 0,377 | 1,0 % | 22 |
| FD002 | 1 | `sensor_11_derniere` | 3,740 ± 0,230 | 32,4 % | 1 |
| FD002 | 2 | `sensor_11_pente50` | 3,602 ± 0,424 | 8,6 % | 4 |
| FD002 | 3 | `sensor_15_pente50` | 1,674 ± 0,111 | 4,1 % | 6 |
| FD002 | 4 | `sensor_4_pente50` | 1,585 ± 0,155 | 4,0 % | 7 |
| FD002 | 5 | `sensor_4_derniere` | 1,541 ± 0,097 | 20,0 % | 2 |
| FD002 | 6 | `sensor_17_pente50` | 0,743 ± 0,128 | 1,6 % | 9 |
| FD002 | 7 | `sensor_15_derniere` | 0,738 ± 0,105 | 8,9 % | 3 |
| FD002 | 8 | `sensor_14_pente50` | 0,604 ± 0,184 | 1,1 % | 13 |
| FD002 | 9 | `sensor_9_pente50` | 0,497 ± 0,207 | 1,2 % | 11 |
| FD002 | 10 | `sensor_12_pente50` | 0,449 ± 0,071 | 1,1 % | 12 |
| FD003 | 1 | `sensor_11_derniere` | 4,038 ± 0,617 | 42,1 % | 1 |
| FD003 | 2 | `sensor_11_pente40` | 3,619 ± 0,642 | 9,0 % | 3 |
| FD003 | 3 | `sensor_12_pente40` | 2,244 ± 0,798 | 3,3 % | 6 |
| FD003 | 4 | `sensor_4_pente40` | 1,406 ± 0,120 | 2,4 % | 8 |
| FD003 | 5 | `sensor_9_pente40` | 1,190 ± 0,480 | 3,0 % | 7 |
| FD003 | 6 | `sensor_9_derniere` | 1,113 ± 0,204 | 7,1 % | 5 |
| FD003 | 7 | `sensor_7_pente40` | 1,042 ± 0,387 | 1,7 % | 11 |
| FD003 | 8 | `sensor_14_pente40` | 0,896 ± 0,394 | 1,7 % | 10 |
| FD003 | 9 | `sensor_17_derniere` | 0,701 ± 0,211 | 9,5 % | 2 |
| FD003 | 10 | `sensor_13_pente40` | 0,687 ± 0,262 | 1,1 % | 14 |
| FD004 | 1 | `sensor_11_derniere` | 5,255 ± 0,943 | 34,6 % | 1 |
| FD004 | 2 | `sensor_11_pente50` | 3,053 ± 0,642 | 8,4 % | 4 |
| FD004 | 3 | `sensor_4_pente50` | 1,711 ± 0,529 | 4,3 % | 7 |
| FD004 | 4 | `sensor_4_derniere` | 1,410 ± 0,383 | 10,4 % | 3 |
| FD004 | 5 | `sensor_14_pente50` | 1,057 ± 0,567 | 2,2 % | 10 |
| FD004 | 6 | `sensor_9_pente50` | 0,963 ± 0,505 | 2,4 % | 9 |
| FD004 | 7 | `sensor_17_derniere` | 0,798 ± 0,331 | 6,4 % | 6 |
| FD004 | 8 | `sensor_9_derniere` | 0,762 ± 0,283 | 7,0 % | 5 |
| FD004 | 9 | `sensor_2_pente50` | 0,622 ± 0,139 | 1,1 % | 11 |
| FD004 | 10 | `sensor_15_pente50` | 0,603 ± 0,192 | 1,0 % | 14 |

Cinq premières variables par gain natif de LightGBM sans origine :

| Sous-jeu | Rang | Variable | Part du gain total |
|---|---|---|---|
| FD001 | 1 | `sensor_4_derniere` | 24,3 % |
| FD001 | 2 | `sensor_11_derniere` | 15,3 % |
| FD001 | 3 | `sensor_15_derniere` | 10,4 % |
| FD001 | 4 | `sensor_11_pente50` | 5,6 % |
| FD001 | 5 | `sensor_21_derniere` | 4,8 % |
| FD002 | 1 | `sensor_11_derniere` | 31,3 % |
| FD002 | 2 | `sensor_4_derniere` | 24,2 % |
| FD002 | 3 | `sensor_11_pente50` | 9,8 % |
| FD002 | 4 | `sensor_15_derniere` | 7,9 % |
| FD002 | 5 | `sensor_15_pente50` | 4,4 % |
| FD003 | 1 | `sensor_11_derniere` | 38,8 % |
| FD003 | 2 | `sensor_17_derniere` | 12,8 % |
| FD003 | 3 | `sensor_3_derniere` | 8,8 % |
| FD003 | 4 | `sensor_11_pente40` | 8,0 % |
| FD003 | 5 | `sensor_9_derniere` | 6,8 % |
| FD004 | 1 | `sensor_11_derniere` | 30,7 % |
| FD004 | 2 | `sensor_3_derniere` | 15,8 % |
| FD004 | 3 | `sensor_4_derniere` | 10,6 % |
| FD004 | 4 | `sensor_11_pente50` | 9,5 % |
| FD004 | 5 | `sensor_9_derniere` | 6,8 % |

Variable en tête de XGBoost, par permutation puis par gain :

- FD001 : permutation `sensor_12_pente50`, gain `sensor_4_derniere` : les deux mesures désignent des variables différentes.
- FD002 : permutation `sensor_11_derniere`, gain `sensor_11_derniere` : les deux mesures désignent la même variable.
- FD003 : permutation `sensor_11_derniere`, gain `sensor_11_derniere` : les deux mesures désignent la même variable.
- FD004 : permutation `sensor_11_derniere`, gain `sensor_11_derniere` : les deux mesures désignent la même variable.

## Validation croisée (hors pli) et références

RMSE moyen ± écart-type entre les 5 plis ; score NASA moyen par prédiction ; alertes manquées et fausses alertes sur toutes les prédictions hors pli (seuil 30 cycles). Cible : RUL plafonnée à 125, tous les cycles.

| Sous-jeu | Modèle | RMSE | MAE | R² | Score NASA moyen | Surestimés > 20 (moy. par pli) | Alertes manquées | Fausses alertes |
|---|---|---|---|---|---|---|---|---|
| FD001 | reference_moyenne | 41,69 ± 0,12 | 36,98 | -0,00 | 308,9 | 1344 | 3100 | 0 |
| FD001 | reference_mediane | 44,67 ± 0,87 | 35,80 | -0,15 | 1495,9 | 1656 | 3100 | 0 |
| FD001 | reference_plafond | 56,54 ± 1,01 | 38,22 | -0,84 | 13684,4 | 2100 | 3100 | 0 |
| FD001 | reference_tirage | 60,68 ± 0,72 | 50,40 | -1,12 | 1800,4 | 893 | 2386 | 4299 |
| FD001 | reference_ridge | 20,39 ± 0,99 | 16,48 | 0,76 | 8,4 | 701 | 1234 | 40 |
| FD001 | xgboost_sans_origine | 10,53 ± 0,57 | 7,41 | 0,94 | 1,8 | 184 | 356 | 194 |
| FD001 | lightgbm_sans_origine | 10,45 ± 0,54 | 7,25 | 0,94 | 1,8 | 190 | 348 | 169 |
| FD002 | reference_moyenne | 41,67 ± 0,09 | 36,96 | -0,00 | 310,2 | 3494 | 8060 | 0 |
| FD002 | reference_mediane | 44,68 ± 0,62 | 35,74 | -0,15 | 1518,4 | 4316 | 8060 | 0 |
| FD002 | reference_plafond | 56,46 ± 0,67 | 38,11 | -0,84 | 13644,5 | 5460 | 8060 | 0 |
| FD002 | reference_tirage | 60,45 ± 0,27 | 50,13 | -1,11 | 1776,1 | 2315 | 6128 | 11081 |
| FD002 | reference_ridge | 20,29 ± 0,61 | 16,14 | 0,76 | 9,3 | 1810 | 2965 | 204 |
| FD002 | xgboost_sans_origine | 12,22 ± 0,48 | 8,50 | 0,91 | 2,8 | 729 | 911 | 354 |
| FD002 | lightgbm_sans_origine | 12,22 ± 0,47 | 8,49 | 0,91 | 2,8 | 729 | 910 | 398 |
| FD003 | reference_moyenne | 40,76 ± 0,74 | 35,57 | -0,01 | 485,5 | 1472 | 3100 | 0 |
| FD003 | reference_mediane | 50,62 ± 3,95 | 32,41 | -0,56 | 9792,8 | 2056 | 3100 | 0 |
| FD003 | reference_plafond | 51,81 ± 2,51 | 32,16 | -0,63 | 11515,0 | 2100 | 3100 | 0 |
| FD003 | reference_tirage | 62,52 ± 0,81 | 52,11 | -1,38 | 1778,3 | 881 | 2316 | 5281 |
| FD003 | reference_ridge | 18,40 ± 0,67 | 13,97 | 0,79 | 7,9 | 662 | 1252 | 110 |
| FD003 | xgboost_sans_origine | 10,57 ± 0,52 | 6,69 | 0,93 | 1,9 | 239 | 330 | 117 |
| FD003 | lightgbm_sans_origine | 10,52 ± 0,53 | 6,52 | 0,93 | 1,9 | 236 | 302 | 109 |
| FD004 | reference_moyenne | 40,67 ± 0,20 | 35,54 | -0,00 | 472,4 | 3665 | 7719 | 0 |
| FD004 | reference_mediane | 50,21 ± 1,09 | 32,03 | -0,52 | 8887,3 | 5100 | 7719 | 0 |
| FD004 | reference_plafond | 51,76 ± 0,67 | 32,03 | -0,62 | 11469,0 | 5229 | 7719 | 0 |
| FD004 | reference_tirage | 62,29 ± 0,25 | 51,84 | -1,35 | 1739,6 | 2187 | 5846 | 12982 |
| FD004 | reference_ridge | 19,47 ± 1,12 | 15,33 | 0,77 | 11,0 | 1858 | 3280 | 240 |
| FD004 | xgboost_sans_origine | 12,52 ± 1,84 | 7,88 | 0,90 | 8,7 | 784 | 1264 | 563 |
| FD004 | lightgbm_sans_origine | 12,59 ± 1,86 | 8,00 | 0,90 | 8,4 | 781 | 1304 | 529 |

### Sur ou sous-apprentissage (entraînement contre validation)

| Sous-jeu | Modèle | RMSE entraînement | RMSE validation | Rapport | R² entraînement | R² validation |
|---|---|---|---|---|---|---|
| FD001 | xgboost_sans_origine | 3,98 | 10,53 | 2,65 | 0,991 | 0,936 |
| FD001 | lightgbm_sans_origine | 4,09 | 10,45 | 2,55 | 0,990 | 0,937 |
| FD002 | xgboost_sans_origine | 7,86 | 12,22 | 1,56 | 0,964 | 0,914 |
| FD002 | lightgbm_sans_origine | 8,18 | 12,22 | 1,49 | 0,962 | 0,914 |
| FD003 | xgboost_sans_origine | 5,20 | 10,57 | 2,03 | 0,984 | 0,932 |
| FD003 | lightgbm_sans_origine | 3,75 | 10,52 | 2,80 | 0,991 | 0,933 |
| FD004 | xgboost_sans_origine | 8,44 | 12,52 | 1,48 | 0,957 | 0,903 |
| FD004 | lightgbm_sans_origine | 10,19 | 12,59 | 1,24 | 0,937 | 0,902 |

Lecture : un rapport proche de 1 = bon ajustement ; nettement au-dessus de 1 (par exemple 1,5 et plus) = écart entre entraînement et validation, signe de variance (sur-apprentissage). Le diagnostic pli par pli est dans la section « Sur ou sous-apprentissage, pli par pli ».

## Test officiel (une fois, dernier cycle observé), K premiers cycles retirés

K = nombre de premiers cycles retirés (suivi qui commence en cours de vie) ; les cycles restants sont renumérotés à partir de 1. Pour K > 0, seuls les moteurs qui gardent au moins 30 cycles sont mesurés, **les mêmes que dans `docs/resultats/robustesse/robustesse.json`** (nombre de moteurs vérifié égal). RMSE contre la RUL vraie NON plafonnée du fichier de vérité du test.

### FD001 : RMSE au test selon K

| K | Moteurs | XGBoost sans origine | LightGBM sans origine | XGBoost actuel | LightGBM actuel | Ensemble LSTM actuel |
|---|---|---|---|---|---|---|
| 0 | 100 | 13,73 | 13,47 | 12,78 | 12,76 | 11,16 |
| 10 | 96 | 13,92 | 13,61 | 12,55 | 12,69 | 11,60 |
| 25 | 90 | 13,39 | 13,03 | 13,44 | 13,21 | 12,12 |
| 50 | 77 | 12,67 | 12,42 | 15,76 | 15,70 | 15,54 |
| 100 | 56 | 13,08 | 12,75 | 19,98 | 20,42 | 18,04 |

### FD002 : RMSE au test selon K

| K | Moteurs | XGBoost sans origine | LightGBM sans origine | XGBoost actuel | LightGBM actuel | Ensemble LSTM actuel |
|---|---|---|---|---|---|---|
| 0 | 259 | 24,34 | 24,19 | 23,60 | 23,73 | 22,38 |
| 10 | 247 | 24,21 | 24,08 | 23,61 | 23,70 | 22,39 |
| 25 | 229 | 24,26 | 24,18 | 23,14 | 23,21 | 22,48 |
| 50 | 188 | 19,42 | 19,30 | 20,75 | 20,79 | 20,93 |
| 100 | 134 | 12,51 | 12,51 | 21,58 | 20,92 | 30,07 |

### FD003 : RMSE au test selon K

| K | Moteurs | XGBoost sans origine | LightGBM sans origine | XGBoost actuel | LightGBM actuel | Ensemble LSTM actuel |
|---|---|---|---|---|---|---|
| 0 | 100 | 14,82 | 14,60 | 11,78 | 12,14 | 13,30 |
| 10 | 99 | 14,81 | 14,59 | 11,90 | 12,29 | 12,62 |
| 25 | 96 | 14,17 | 13,87 | 12,60 | 12,80 | 12,73 |
| 50 | 86 | 14,41 | 14,11 | 16,36 | 16,31 | 18,15 |
| 100 | 60 | 11,11 | 11,19 | 19,75 | 19,58 | 26,10 |

### FD004 : RMSE au test selon K

| K | Moteurs | XGBoost sans origine | LightGBM sans origine | XGBoost actuel | LightGBM actuel | Ensemble LSTM actuel |
|---|---|---|---|---|---|---|
| 0 | 248 | 25,99 | 25,95 | 24,67 | 24,82 | 23,75 |
| 10 | 232 | 24,72 | 24,59 | 23,55 | 23,89 | 23,15 |
| 25 | 225 | 24,01 | 23,90 | 23,81 | 24,03 | 24,08 |
| 50 | 206 | 23,55 | 23,54 | 25,51 | 24,84 | 26,83 |
| 100 | 151 | 19,67 | 19,44 | 25,94 | 24,74 | 33,02 |

**Lecture.** Les RMSE d'une même colonne ne se comparent pas d'un K à l'autre : plus K est grand, moins il reste de moteurs (les plus longs), et ces moteurs sont plus faciles. La comparaison honnête est « à moteurs constants » : la colonne `rmse_k0_memes_moteurs` de `test_resume.csv` donne, pour chaque K, le RMSE du MÊME modèle à K = 0 sur les mêmes moteurs. Écart maximal entre les deux (tous sous-jeux, tous modèles de la famille), calculé à partir de `test_resume.csv` :


| K | Écart max, sans origine (cycles) | Écart max, modèles actuels (cycles) |
|---|---|---|
| 10 | 0,196 | 0,87 |
| 25 | 0,843 | 2,32 |
| 50 | 0,452 | 6,64 |
| 100 | 1,884 | 21,63 |

### Ce que le sans origine perd à K = 0 (dernier cycle, tous les moteurs)

| Sous-jeu | XGBoost sans origine | XGBoost actuel | Écart | Score NASA sans origine | Score NASA actuel |
|---|---|---|---|---|---|
| FD001 | 13,73 | 12,78 | +0,95 | 333,4 | 232,5 |
| FD002 | 24,34 | 23,60 | +0,75 | 4398,0 | 4394,7 |
| FD003 | 14,82 | 11,78 | +3,04 | 581,3 | 246,0 |
| FD004 | 25,99 | 24,67 | +1,32 | 4304,4 | 3715,2 |

### Test apparié, K = 0 (erreur absolue par moteur, Wilcoxon)

- FD001 : xgboost_sans_origine contre xgboost_phase3 : différence moyenne +0,66 cycle, p (Wilcoxon) = 0,411, corrigée de Holm (16 comparaisons) = 1.
- FD001 : lightgbm_sans_origine contre xgboost_phase3 : différence moyenne +0,73 cycle, p (Wilcoxon) = 0,306, corrigée de Holm (16 comparaisons) = 1.
- FD001 : xgboost_sans_origine contre lstm : différence moyenne +2,23 cycle, p (Wilcoxon) = 0,00466, corrigée de Holm (16 comparaisons) = 0,0419.
- FD001 : lightgbm_sans_origine contre lstm : différence moyenne +2,29 cycle, p (Wilcoxon) = 0,000459, corrigée de Holm (16 comparaisons) = 0,00551.
- FD002 : xgboost_sans_origine contre xgboost_phase3 : différence moyenne +1,18 cycle, p (Wilcoxon) = 0,0144, corrigée de Holm (16 comparaisons) = 0,101.
- FD002 : lightgbm_sans_origine contre xgboost_phase3 : différence moyenne +1,14 cycle, p (Wilcoxon) = 0,00647, corrigée de Holm (16 comparaisons) = 0,0517.
- FD002 : xgboost_sans_origine contre lstm : différence moyenne +2,17 cycle, p (Wilcoxon) = 3,17e-07, corrigée de Holm (16 comparaisons) = 4,76e-06.
- FD002 : lightgbm_sans_origine contre lstm : différence moyenne +2,13 cycle, p (Wilcoxon) = 9,38e-08, corrigée de Holm (16 comparaisons) = 1,5e-06.
- FD003 : xgboost_sans_origine contre xgboost_phase3 : différence moyenne +1,76 cycle, p (Wilcoxon) = 0,201, corrigée de Holm (16 comparaisons) = 1.
- FD003 : lightgbm_sans_origine contre xgboost_phase3 : différence moyenne +1,64 cycle, p (Wilcoxon) = 0,177, corrigée de Holm (16 comparaisons) = 1.
- FD003 : xgboost_sans_origine contre lstm : différence moyenne +0,99 cycle, p (Wilcoxon) = 0,829, corrigée de Holm (16 comparaisons) = 1.
- FD003 : lightgbm_sans_origine contre lstm : différence moyenne +0,87 cycle, p (Wilcoxon) = 0,901, corrigée de Holm (16 comparaisons) = 1.
- FD004 : xgboost_sans_origine contre xgboost_phase3 : différence moyenne +1,49 cycle, p (Wilcoxon) = 0,000737, corrigée de Holm (16 comparaisons) = 0,00811.
- FD004 : lightgbm_sans_origine contre xgboost_phase3 : différence moyenne +1,44 cycle, p (Wilcoxon) = 0,00165, corrigée de Holm (16 comparaisons) = 0,0165.
- FD004 : xgboost_sans_origine contre lstm : différence moyenne +2,64 cycle, p (Wilcoxon) = 3,45e-07, corrigée de Holm (16 comparaisons) = 4,83e-06.
- FD004 : lightgbm_sans_origine contre lstm : différence moyenne +2,59 cycle, p (Wilcoxon) = 5,92e-07, corrigée de Holm (16 comparaisons) = 7,7e-06.

### Intervalle (quantile à 90 % des erreurs hors pli, par tranche de RUL prédite), couverture mesurée au test

| Sous-jeu | K | Modèle | Couverture | Largeur moyenne | Couverture si RUL vraie ≤ 125 | Couverture si RUL vraie > 125 |
|---|---|---|---|---|---|---|
| FD001 | 0 | xgboost_sans_origine | 81,0 % | 32,6 | 83,1 % (n = 89) | 63,6 % (n = 11) |
| FD001 | 0 | lightgbm_sans_origine | 81,0 % | 32,7 | 83,1 % (n = 89) | 63,6 % (n = 11) |
| FD001 | 100 | xgboost_sans_origine | 83,9 % | 30,2 | 85,2 % (n = 54) | 50,0 % (n = 2) |
| FD001 | 100 | lightgbm_sans_origine | 82,1 % | 29,8 | 83,3 % (n = 54) | 50,0 % (n = 2) |
| FD002 | 0 | xgboost_sans_origine | 72,6 % | 36,2 | 89,1 % (n = 202) | 14,0 % (n = 57) |
| FD002 | 0 | lightgbm_sans_origine | 73,4 % | 36,3 | 89,6 % (n = 202) | 15,8 % (n = 57) |
| FD002 | 100 | xgboost_sans_origine | 89,6 % | 30,0 | 90,9 % (n = 132) | 0,0 % (n = 2) |
| FD002 | 100 | lightgbm_sans_origine | 90,3 % | 30,1 | 91,7 % (n = 132) | 0,0 % (n = 2) |
| FD003 | 0 | xgboost_sans_origine | 83,0 % | 33,0 | 88,2 % (n = 85) | 53,3 % (n = 15) |
| FD003 | 0 | lightgbm_sans_origine | 81,0 % | 33,0 | 85,9 % (n = 85) | 53,3 % (n = 15) |
| FD003 | 100 | xgboost_sans_origine | 90,0 % | 30,1 | 94,4 % (n = 54) | 50,0 % (n = 6) |
| FD003 | 100 | lightgbm_sans_origine | 88,3 % | 30,4 | 92,6 % (n = 54) | 50,0 % (n = 6) |
| FD004 | 0 | xgboost_sans_origine | 66,1 % | 37,5 | 86,2 % (n = 181) | 11,9 % (n = 67) |
| FD004 | 0 | lightgbm_sans_origine | 64,9 % | 37,8 | 85,1 % (n = 181) | 10,4 % (n = 67) |
| FD004 | 100 | xgboost_sans_origine | 77,5 % | 37,3 | 88,5 % (n = 131) | 5,0 % (n = 20) |
| FD004 | 100 | lightgbm_sans_origine | 79,5 % | 37,5 | 90,8 % (n = 131) | 5,0 % (n = 20) |

Visée : 90 %. La couverture au test est publiée telle quelle, rien n'a été réglé dessus ; la sous-couverture est attendue pour les moteurs dont la vraie RUL dépasse 125 (la cible d'entraînement est plafonnée).

## Suivi court : combien de vols faut-il observer ?

**Règle (écrite dans `src/sans_origine.py` avant la mesure).** Chaque moteur de validation est coupé à ses L derniers vols observés (L ∈ [3, 5, 10, 15, 20, 25, 30, 34, 40, 44, 54, 60]), pour chaque cycle t ≥ L, avec le modèle du pli qui n'a jamais vu ce moteur ; la prédiction est comparée à celle de la fenêtre complète sur les mêmes lignes. Une taille L convient si (a) le rappel des alertes au seuil par défaut (30 cycles) est au moins min(0,95, rappel de la fenêtre complète − 0,02) et (b) le RMSE dépasse celui de la fenêtre complète d'au plus 10 %. Rappel du modèle avec tout le suivi, à la plus grande taille testée : FD001 88,5 % (seuil de rappel appliqué : 86,5 %), FD002 88,7 % (seuil de rappel appliqué : 86,7 %), FD003 89,4 % (seuil de rappel appliqué : 87,4 %), FD004 83,6 % (seuil de rappel appliqué : 81,6 %). Dans cette mesure le plafond de 0,95 N'EST ACTIF POUR AUCUN sous-jeu : c'est « rappel de la fenêtre complète − 0,02 » qui s'applique, parce que le modèle n'atteint pas 0,95 même avec tout le suivi ; sans ce terme aucune taille ne pourrait convenir. Le L retenu pour un sous-jeu est le plus petit qui convient ainsi que toutes les tailles plus grandes de la grille (XGBoost) ; la constante globale est le plus grand des quatre.

**Portée de la règle.** À partir de W + 4 vols (W + 5 − 1, le lissage portant sur 5 cycles), la prédiction du suivi coupé est identique à celle de la fenêtre complète : rappel et RMSE y sont égaux à ceux de « tout le suivi », la règle est donc satisfaite PAR CONSTRUCTION pour tout L ≥ W + 4, et `NB_VOLS_MIN_FIABLE` ne peut pas dépasser W + 4 (FD001 : W + 4 = 54, L minimal mesuré 44 ; FD002 : W + 4 = 54, L minimal mesuré 54 ; FD003 : W + 4 = 44, L minimal mesuré 44 ; FD004 : W + 4 = 54, L minimal mesuré 54). Pour un sous-jeu dont le L minimal vaut W + 4, cette valeur n'est donc pas une mesure indépendante de fiabilité : elle découle du W retenu. **« Fiable » veut dire « proche de la fenêtre complète » (rappel et RMSE à la tolérance près), pas « rappel du protocole atteint »** : le rappel des alertes reste inférieur à 0,95 même avec tout le suivi (voir le tableau ci-dessous).

| Sous-jeu | L minimal (validation croisée, XGBoost) |
|---|---|
| FD001 | 44 |
| FD002 | 54 |
| FD003 | 44 |
| FD004 | 54 |

**Valeur mesurée de `NB_VOLS_MIN_FIABLE` : 54 vols.**

Constante de `src/sans_origine.py` : 54 : **identique** à la valeur mesurée.

Le rappel de la fenêtre complète (colonne « Rappel, tout le suivi ») est celui des mêmes lignes avec toute l'histoire du moteur. Mesure en validation croisée (`cv_suivi_court.csv`, XGBoost ici ; LightGBM dans le CSV) :

| Sous-jeu | L | Lignes | Positifs | Rappel | Rappel, tout le suivi | RMSE | RMSE, tout le suivi | Biais | Règle (a)+(b) |
|---|---|---|---|---|---|---|---|---|---|
| FD001 | 3 | 20431 | 3100 | 5,5 % | 88,5 % | 29,18 | 10,59 | 16,9 | non |
| FD001 | 5 | 20231 | 3100 | 6,6 % | 88,5 % | 29,29 | 10,62 | 17,7 | non |
| FD001 | 10 | 19731 | 3100 | 19,8 % | 88,5 % | 26,80 | 10,72 | 15,5 | non |
| FD001 | 15 | 19231 | 3100 | 37,0 % | 88,5 % | 23,61 | 10,81 | 12,4 | non |
| FD001 | 20 | 18731 | 3100 | 55,2 % | 88,5 % | 20,58 | 10,86 | 9,3 | non |
| FD001 | 25 | 18231 | 3100 | 67,1 % | 88,5 % | 17,73 | 10,94 | 6,5 | non |
| FD001 | 30 | 17731 | 3100 | 76,5 % | 88,5 % | 15,47 | 10,99 | 4,3 | non |
| FD001 | 34 | 17331 | 3100 | 81,3 % | 88,5 % | 14,16 | 11,05 | 3,0 | non |
| FD001 | 40 | 16731 | 3100 | 86,0 % | 88,5 % | 12,82 | 11,14 | 1,8 | non |
| FD001 | 44 | 16331 | 3100 | 86,9 % | 88,5 % | 12,28 | 11,20 | 1,4 | oui |
| FD001 | 54 | 15331 | 3100 | 88,5 % | 88,5 % | 11,32 | 11,32 | 0,7 | oui |
| FD001 | 60 | 14731 | 3100 | 88,5 % | 88,5 % | 11,32 | 11,32 | 0,7 | oui |
| FD002 | 3 | 53239 | 8060 | 15,7 % | 88,7 % | 29,11 | 12,28 | 17,6 | non |
| FD002 | 5 | 52719 | 8060 | 17,2 % | 88,7 % | 29,48 | 12,33 | 18,5 | non |
| FD002 | 10 | 51419 | 8060 | 29,0 % | 88,7 % | 27,89 | 12,48 | 16,8 | non |
| FD002 | 15 | 50119 | 8060 | 44,3 % | 88,7 % | 25,56 | 12,62 | 14,2 | non |
| FD002 | 20 | 48819 | 8060 | 58,5 % | 88,7 % | 22,87 | 12,75 | 11,2 | non |
| FD002 | 25 | 47519 | 8060 | 69,8 % | 88,7 % | 20,30 | 12,87 | 8,1 | non |
| FD002 | 30 | 46219 | 8060 | 77,2 % | 88,7 % | 18,12 | 12,97 | 5,4 | non |
| FD002 | 34 | 45179 | 8060 | 82,1 % | 88,7 % | 16,77 | 13,05 | 3,7 | non |
| FD002 | 40 | 43619 | 8060 | 85,5 % | 88,7 % | 15,30 | 13,15 | 2,1 | non |
| FD002 | 44 | 42579 | 8060 | 86,6 % | 88,7 % | 14,66 | 13,22 | 1,6 | non |
| FD002 | 54 | 39979 | 8060 | 88,7 % | 88,7 % | 13,35 | 13,35 | 0,9 | oui |
| FD002 | 60 | 38419 | 8060 | 88,7 % | 88,7 % | 13,41 | 13,41 | 1,0 | oui |
| FD003 | 3 | 24520 | 3100 | 15,2 % | 89,4 % | 26,41 | 10,59 | 10,9 | non |
| FD003 | 5 | 24320 | 3100 | 16,3 % | 89,4 % | 25,83 | 10,61 | 11,2 | non |
| FD003 | 10 | 23820 | 3100 | 32,2 % | 89,4 % | 22,24 | 10,65 | 8,2 | non |
| FD003 | 15 | 23320 | 3100 | 52,5 % | 89,4 % | 18,44 | 10,69 | 5,2 | non |
| FD003 | 20 | 22820 | 3100 | 68,4 % | 89,4 % | 15,65 | 10,74 | 3,0 | non |
| FD003 | 25 | 22320 | 3100 | 78,5 % | 89,4 % | 13,80 | 10,79 | 1,6 | non |
| FD003 | 30 | 21820 | 3100 | 83,8 % | 89,4 % | 12,61 | 10,85 | 0,8 | non |
| FD003 | 34 | 21420 | 3100 | 85,2 % | 89,4 % | 11,99 | 10,92 | 0,7 | non |
| FD003 | 40 | 20820 | 3100 | 86,6 % | 89,4 % | 11,48 | 11,03 | 1,0 | non |
| FD003 | 44 | 20420 | 3100 | 89,4 % | 89,4 % | 11,11 | 11,11 | 0,6 | oui |
| FD003 | 54 | 19420 | 3100 | 89,4 % | 89,4 % | 11,30 | 11,30 | 0,7 | oui |
| FD003 | 60 | 18820 | 3100 | 89,4 % | 89,4 % | 11,41 | 11,41 | 0,7 | oui |
| FD004 | 3 | 60751 | 7719 | 3,4 % | 83,6 % | 27,40 | 12,71 | 15,2 | non |
| FD004 | 5 | 60253 | 7719 | 4,3 % | 83,6 % | 27,58 | 12,76 | 15,7 | non |
| FD004 | 10 | 59008 | 7719 | 10,4 % | 83,6 % | 26,51 | 12,88 | 14,4 | non |
| FD004 | 15 | 57763 | 7719 | 21,5 % | 83,6 % | 24,33 | 13,00 | 12,0 | non |
| FD004 | 20 | 56518 | 7719 | 35,7 % | 83,6 % | 21,78 | 13,10 | 9,0 | non |
| FD004 | 25 | 55273 | 7719 | 49,4 % | 83,6 % | 19,31 | 13,20 | 6,1 | non |
| FD004 | 30 | 54028 | 7719 | 61,8 % | 83,6 % | 17,31 | 13,30 | 3,7 | non |
| FD004 | 34 | 53032 | 7719 | 68,9 % | 83,6 % | 16,17 | 13,38 | 2,3 | non |
| FD004 | 40 | 51538 | 7719 | 76,1 % | 83,6 % | 15,03 | 13,50 | 1,1 | non |
| FD004 | 44 | 50542 | 7719 | 79,3 % | 83,6 % | 14,55 | 13,59 | 0,8 | non |
| FD004 | 54 | 48052 | 7719 | 83,6 % | 83,6 % | 13,81 | 13,81 | 0,6 | oui |
| FD004 | 60 | 46558 | 7719 | 83,6 % | 83,6 % | 13,94 | 13,94 | 0,6 | oui |

### Balayage du test officiel (lu une fois, rien n'en est choisi)

Chaque moteur de test qui a au moins L vols est prédit, par `predire_sans_origine`, sur ses L derniers vols ; RMSE contre la RUL vraie non plafonnée. « Positifs » : moteurs dont la RUL vraie est ≤ 30 cycles. Brut : `test_suivi_court_brut.csv.gz` ; résumé : `test_suivi_court.csv` (XGBoost ici). Avec peu de moteurs et peu de positifs, ces rappels sont très incertains.

| Sous-jeu | L | Moteurs | RMSE | RMSE, tout le suivi (mêmes moteurs) | Biais | Positifs | Alertes manquées | Alertes manquées, tout le suivi | Rappel | Fiable (≥ constante) |
|---|---|---|---|---|---|---|---|---|---|---|
| FD001 | 3 | 100 | 33,21 | 13,73 | 24,0 | 25 | 25 | 3 | 0,0 % | non (estimation « peu fiable ») |
| FD001 | 5 | 100 | 32,03 | 13,73 | 23,0 | 25 | 25 | 3 | 0,0 % | non (estimation « peu fiable ») |
| FD001 | 10 | 100 | 29,80 | 13,73 | 20,3 | 25 | 21 | 3 | 16,0 % | non (estimation « peu fiable ») |
| FD001 | 15 | 100 | 26,40 | 13,73 | 17,2 | 25 | 18 | 3 | 28,0 % | non (estimation « peu fiable ») |
| FD001 | 20 | 100 | 22,02 | 13,73 | 11,5 | 25 | 14 | 3 | 44,0 % | non (estimation « peu fiable ») |
| FD001 | 25 | 100 | 17,97 | 13,73 | 8,5 | 25 | 11 | 3 | 56,0 % | non (estimation « peu fiable ») |
| FD001 | 30 | 100 | 17,74 | 13,73 | 7,1 | 25 | 9 | 3 | 64,0 % | non (estimation « peu fiable ») |
| FD001 | 34 | 99 | 15,09 | 13,77 | 4,4 | 25 | 7 | 3 | 72,0 % | non (estimation « peu fiable ») |
| FD001 | 40 | 96 | 15,78 | 13,76 | 3,1 | 25 | 5 | 3 | 80,0 % | non (estimation « peu fiable ») |
| FD001 | 44 | 96 | 14,66 | 13,76 | 3,1 | 25 | 4 | 3 | 84,0 % | non (estimation « peu fiable ») |
| FD001 | 54 | 92 | 13,60 | 13,60 | 0,0 | 25 | 3 | 3 | 88,0 % | oui |
| FD001 | 60 | 88 | 13,77 | 13,77 | -0,1 | 25 | 3 | 3 | 88,0 % | oui |
| FD002 | 3 | 259 | 36,41 | 24,34 | 15,0 | 61 | 51 | 1 | 16,4 % | non (estimation « peu fiable ») |
| FD002 | 5 | 259 | 35,50 | 24,34 | 14,9 | 61 | 47 | 1 | 23,0 % | non (estimation « peu fiable ») |
| FD002 | 10 | 259 | 33,50 | 24,34 | 11,7 | 61 | 43 | 1 | 29,5 % | non (estimation « peu fiable ») |
| FD002 | 15 | 259 | 31,52 | 24,34 | 8,5 | 61 | 31 | 1 | 49,2 % | non (estimation « peu fiable ») |
| FD002 | 20 | 259 | 29,23 | 24,34 | 3,5 | 61 | 16 | 1 | 73,8 % | non (estimation « peu fiable ») |
| FD002 | 25 | 256 | 27,78 | 24,09 | 0,3 | 61 | 10 | 1 | 83,6 % | non (estimation « peu fiable ») |
| FD002 | 30 | 253 | 26,49 | 24,09 | -2,0 | 61 | 10 | 1 | 83,6 % | non (estimation « peu fiable ») |
| FD002 | 34 | 251 | 26,44 | 24,03 | -3,4 | 61 | 6 | 1 | 90,2 % | non (estimation « peu fiable ») |
| FD002 | 40 | 247 | 25,10 | 24,08 | -5,1 | 61 | 4 | 1 | 93,4 % | non (estimation « peu fiable ») |
| FD002 | 44 | 242 | 24,43 | 23,97 | -5,8 | 61 | 4 | 1 | 93,4 % | non (estimation « peu fiable ») |
| FD002 | 54 | 231 | 23,38 | 23,38 | -5,6 | 61 | 1 | 1 | 98,4 % | oui |
| FD002 | 60 | 221 | 22,37 | 22,37 | -5,3 | 61 | 1 | 1 | 98,4 % | oui |
| FD003 | 3 | 100 | 34,49 | 14,82 | 23,5 | 20 | 19 | 1 | 5,0 % | non (estimation « peu fiable ») |
| FD003 | 5 | 100 | 34,54 | 14,82 | 23,7 | 20 | 20 | 1 | 0,0 % | non (estimation « peu fiable ») |
| FD003 | 10 | 100 | 30,14 | 14,82 | 17,5 | 20 | 14 | 1 | 30,0 % | non (estimation « peu fiable ») |
| FD003 | 15 | 100 | 21,66 | 14,82 | 9,7 | 20 | 7 | 1 | 65,0 % | non (estimation « peu fiable ») |
| FD003 | 20 | 100 | 19,45 | 14,82 | 7,5 | 20 | 8 | 1 | 60,0 % | non (estimation « peu fiable ») |
| FD003 | 25 | 100 | 17,07 | 14,82 | 3,7 | 20 | 3 | 1 | 85,0 % | non (estimation « peu fiable ») |
| FD003 | 30 | 100 | 15,95 | 14,82 | 2,3 | 20 | 2 | 1 | 90,0 % | non (estimation « peu fiable ») |
| FD003 | 34 | 100 | 15,55 | 14,82 | 2,2 | 20 | 2 | 1 | 90,0 % | non (estimation « peu fiable ») |
| FD003 | 40 | 99 | 15,21 | 14,89 | 2,9 | 20 | 1 | 1 | 95,0 % | non (estimation « peu fiable ») |
| FD003 | 44 | 98 | 14,82 | 14,82 | 1,8 | 20 | 1 | 1 | 95,0 % | non (estimation « peu fiable ») |
| FD003 | 54 | 96 | 14,52 | 14,52 | 1,8 | 20 | 1 | 1 | 95,0 % | oui |
| FD003 | 60 | 94 | 14,13 | 14,13 | 1,8 | 20 | 1 | 1 | 95,0 % | oui |
| FD004 | 3 | 248 | 38,51 | 25,99 | 13,2 | 53 | 51 | 7 | 3,8 % | non (estimation « peu fiable ») |
| FD004 | 5 | 248 | 38,84 | 25,99 | 14,4 | 53 | 53 | 7 | 0,0 % | non (estimation « peu fiable ») |
| FD004 | 10 | 248 | 37,27 | 25,99 | 12,1 | 53 | 49 | 7 | 7,5 % | non (estimation « peu fiable ») |
| FD004 | 15 | 248 | 34,23 | 25,99 | 7,8 | 53 | 42 | 7 | 20,8 % | non (estimation « peu fiable ») |
| FD004 | 20 | 246 | 31,97 | 26,05 | 4,2 | 53 | 38 | 7 | 28,3 % | non (estimation « peu fiable ») |
| FD004 | 25 | 241 | 30,60 | 25,52 | 0,9 | 53 | 26 | 7 | 50,9 % | non (estimation « peu fiable ») |
| FD004 | 30 | 237 | 28,59 | 24,88 | -1,1 | 53 | 22 | 7 | 58,5 % | non (estimation « peu fiable ») |
| FD004 | 34 | 237 | 26,54 | 24,88 | -3,7 | 53 | 15 | 7 | 71,7 % | non (estimation « peu fiable ») |
| FD004 | 40 | 232 | 26,06 | 24,53 | -4,3 | 53 | 13 | 7 | 75,5 % | non (estimation « peu fiable ») |
| FD004 | 44 | 231 | 25,06 | 24,20 | -5,4 | 53 | 9 | 7 | 83,0 % | non (estimation « peu fiable ») |
| FD004 | 54 | 226 | 23,97 | 23,97 | -5,2 | 53 | 7 | 7 | 86,8 % | oui |
| FD004 | 60 | 222 | 24,04 | 24,04 | -5,3 | 53 | 7 | 7 | 86,8 % | oui |

## Choix automatique du sous-jeu : vérification sans toucher au test

Règle (`src.sans_origine.detecter_sous_jeu`) : chaque ligne est rangée dans le régime de vol le plus proche (six centres appris par la préparation du projet sur FD004) ; au moins 2 régimes visités : **FD004** (six régimes, deux modes de panne) ; un seul régime et au moins 10 cycles : **FD003** (un régime, deux modes de panne) ; un seul régime et moins de 10 cycles, ou plus de 10 % de lignes loin de tout régime connu : **ambigu**, FD004 proposé (le plus général).

Modèle de FD003 sur les moteurs d'ENTRAÎNEMENT de FD001 (jamais vus), de FD004 sur ceux de FD002 (les deux choix automatiques), puis le repli « ambigu » : modèle de FD004 sur les moteurs de FD001 et de FD003 (un seul régime). Référence : le modèle du sous-jeu lui-même en validation croisée (hors pli). Toutes les lignes (tous les cycles), cible plafonnée à 125. La colonne « Prédictions » dit d'où viennent les prédictions (`modele_de_X_sur_Y` : le modèle de X appliqué aux moteurs de Y ; `modele_de_Y_hors_pli` : la référence) :

| Moteurs | Modèle | Prédictions | RMSE | MAE | Score NASA | Surestimés > 20 | RMSE si RUL ≤ 30 |
|---|---|---|---|---|---|---|---|
| FD001 | xgboost_sans_origine | modele_de_FD003_sur_FD001 | 11,10 | 7,78 | 40947 | 987 | 4,66 |
| FD001 | xgboost_sans_origine | modele_de_FD001_hors_pli | 10,55 | 7,42 | 36908 | 918 | 4,75 |
| FD001 | lightgbm_sans_origine | modele_de_FD003_sur_FD001 | 11,05 | 7,60 | 40773 | 995 | 4,33 |
| FD001 | lightgbm_sans_origine | modele_de_FD001_hors_pli | 10,47 | 7,26 | 36837 | 949 | 4,25 |
| FD002 | xgboost_sans_origine | modele_de_FD004_sur_FD002 | 12,40 | 8,58 | 163390 | 4252 | 5,25 |
| FD002 | xgboost_sans_origine | modele_de_FD002_hors_pli | 12,22 | 8,50 | 147454 | 3645 | 4,58 |
| FD002 | lightgbm_sans_origine | modele_de_FD004_sur_FD002 | 12,61 | 8,85 | 169444 | 4346 | 5,41 |
| FD002 | lightgbm_sans_origine | modele_de_FD002_hors_pli | 12,23 | 8,49 | 148481 | 3647 | 4,63 |
| FD001 | xgboost_sans_origine | modele_de_FD004_sur_FD001 | 11,89 | 8,43 | 51186 | 1197 | 4,90 |
| FD001 | lightgbm_sans_origine | modele_de_FD004_sur_FD001 | 12,07 | 8,44 | 54233 | 1265 | 5,12 |
| FD003 | xgboost_sans_origine | modele_de_FD004_sur_FD003 | 11,19 | 7,42 | 54312 | 1661 | 7,82 |
| FD003 | xgboost_sans_origine | modele_de_FD003_hors_pli | 10,57 | 6,67 | 45662 | 1193 | 4,48 |
| FD003 | lightgbm_sans_origine | modele_de_FD004_sur_FD003 | 10,77 | 7,01 | 48798 | 1318 | 5,69 |
| FD003 | lightgbm_sans_origine | modele_de_FD003_hors_pli | 10,52 | 6,50 | 46218 | 1181 | 4,15 |

### Détection du sous-jeu sur les moteurs d'entraînement, selon le nombre de premiers cycles vus

| Sous-jeu réel | Réponse attendue | Cycles vus | Moteurs | Bonne réponse | Ambigus | Fausses (non ambiguës) |
|---|---|---|---|---|---|---|
| FD001 | FD003 | 1 | 100 | 0 | 100 | 0 |
| FD001 | FD003 | 2 | 100 | 0 | 100 | 0 |
| FD001 | FD003 | 3 | 100 | 0 | 100 | 0 |
| FD001 | FD003 | 5 | 100 | 0 | 100 | 0 |
| FD001 | FD003 | 9 | 100 | 0 | 100 | 0 |
| FD001 | FD003 | 10 | 100 | 100 | 0 | 0 |
| FD001 | FD003 | 20 | 100 | 100 | 0 | 0 |
| FD001 | FD003 | 50 | 100 | 100 | 0 | 0 |
| FD001 | FD003 | tous | 100 | 100 | 0 | 0 |
| FD002 | FD004 | 1 | 260 | 260 | 260 | 0 |
| FD002 | FD004 | 2 | 260 | 260 | 39 | 0 |
| FD002 | FD004 | 3 | 260 | 260 | 6 | 0 |
| FD002 | FD004 | 5 | 260 | 260 | 0 | 0 |
| FD002 | FD004 | 9 | 260 | 260 | 0 | 0 |
| FD002 | FD004 | 10 | 260 | 260 | 0 | 0 |
| FD002 | FD004 | 20 | 260 | 260 | 0 | 0 |
| FD002 | FD004 | 50 | 260 | 260 | 0 | 0 |
| FD002 | FD004 | tous | 260 | 260 | 0 | 0 |
| FD003 | FD003 | 1 | 100 | 0 | 100 | 0 |
| FD003 | FD003 | 2 | 100 | 0 | 100 | 0 |
| FD003 | FD003 | 3 | 100 | 0 | 100 | 0 |
| FD003 | FD003 | 5 | 100 | 0 | 100 | 0 |
| FD003 | FD003 | 9 | 100 | 0 | 100 | 0 |
| FD003 | FD003 | 10 | 100 | 100 | 0 | 0 |
| FD003 | FD003 | 20 | 100 | 100 | 0 | 0 |
| FD003 | FD003 | 50 | 100 | 100 | 0 | 0 |
| FD003 | FD003 | tous | 100 | 100 | 0 | 0 |
| FD004 | FD004 | 1 | 249 | 249 | 249 | 0 |
| FD004 | FD004 | 2 | 249 | 249 | 48 | 0 |
| FD004 | FD004 | 3 | 249 | 249 | 7 | 0 |
| FD004 | FD004 | 5 | 249 | 249 | 0 | 0 |
| FD004 | FD004 | 9 | 249 | 249 | 0 | 0 |
| FD004 | FD004 | 10 | 249 | 249 | 0 | 0 |
| FD004 | FD004 | 20 | 249 | 249 | 0 | 0 |
| FD004 | FD004 | 50 | 249 | 249 | 0 | 0 |
| FD004 | FD004 | tous | 249 | 249 | 0 | 0 |

**Limites de la règle.** (1) Moins de 10 cycles : impossible de compter les régimes, la détection est ambiguë et FD004 est proposé. (2) Elle ne voit que les réglages de vol : le mode de panne (HPC ou ventilateur) n'est pas détectable, donc FD001 et FD002 (un seul mode de panne) ne sont jamais proposés, au profit de FD003 et FD004 qui contiennent les deux modes. (3) Un moteur de FD002 ou FD004 qui n'a visité qu'un régime sur plus de 10 cycles serait pris pour FD003 : la probabilité est négligeable avec des régimes tirés au hasard (6 × (1/6)^10), mais non nulle si un moteur reste longtemps dans un régime. (4) Les centres viennent de FD004 : des réglages d'un autre appareil sortent des six régimes (lignes « inconnues »). (5) La vérification porte sur les moteurs d'entraînement (cible plafonnée à 125, tous les cycles), pas sur le test officiel. (6) La comparaison n'est pas tout à fait équitable : le modèle de FD003 (ou de FD004) est entraîné sur tous les moteurs de son train (100 pour FD003), alors que la référence « modèle du sous-jeu hors pli » l'est sur environ 80 % des moteurs du sien : le coût du choix automatique est donc légèrement SOUS-estimé.

## Figures (protocole §9)

XGBoost sans origine, titres et axes en français, un panneau par sous-jeu traité, sans date dans l'image (le script les réécrit à l'identique à données égales).

- [`rul_predite_contre_vraie.png`](../../figures/sans_origine/rul_predite_contre_vraie.png) : RUL prédite contre RUL vraie, diagonale idéale : validation hors pli (ligne 1) et test à K = 0 (ligne 2).
- [`residus_selon_rul_vraie.png`](../../figures/sans_origine/residus_selon_rul_vraie.png) : résidus (prédite moins vraie) selon la RUL vraie : validation hors pli et test à K = 0, avec la moyenne par tranche de 10 cycles.
- [`entrainement_contre_validation_par_pli.png`](../../figures/sans_origine/entrainement_contre_validation_par_pli.png) : RMSE d'entraînement contre RMSE de validation, pli par pli.
- [`courbes_de_validation.png`](../../figures/sans_origine/courbes_de_validation.png) : courbes de validation : selon W, selon max_depth, selon n_estimators.
- [`courbe_d_apprentissage.png`](../../figures/sans_origine/courbe_d_apprentissage.png) : courbe d'apprentissage (nombre de moteurs d'entraînement), XGBoost et LightGBM.
- [`matrice_de_confusion_N30.png`](../../figures/sans_origine/matrice_de_confusion_N30.png) : matrice de confusion de l'alerte « RUL ≤ 30 » (seuil = 30) : validation hors pli et test à K = 0.
- [`courbes_roc_et_precision_rappel_N30.png`](../../figures/sans_origine/courbes_roc_et_precision_rappel_N30.png) : courbes ROC et précision-rappel de l'alerte « RUL ≤ 30 », méthodes 1 et 2, validation et test, avec la référence aléatoire.

## Métriques gardées ou écartées (protocole §9)

Toutes les métriques ci-dessous ont été calculées avant d'être gardées ou écartées. Les chiffres cités viennent de cette exécution.

| Métrique | Verdict | Pourquoi |
|---|---|---|
| RMSE | Gardée | Standard de la littérature C-MAPSS, critère de choix de toutes les règles de ce dossier. |
| MAE | Gardée | Erreur moyenne en cycles, lisible : « on se trompe de N vols en moyenne ». |
| MSE | Gardée comme étape du RMSE | Publiée au test (`test_resume.csv`), non publiée pli par pli en validation croisée : redondante avec le RMSE. |
| R² | Gardée | Part de variation expliquée ; 0 = aussi bon que prédire la moyenne (`cv_resume.csv`). |
| Erreur absolue médiane, erreur maximale | Gardées | La médiane montre l'erreur typique, le maximum le pire moteur (`cv_resume.csv`, `test_resume.csv`). |
| Biais moyen | Gardé | Positif = surestimation moyenne, le sens dangereux ; figure des résidus. |
| Score NASA | Gardé, en somme ET en moyenne par prédiction | La somme ne se compare pas entre validation (milliers de lignes) et test (un moteur par ligne) ; la moyenne par prédiction, oui. |
| Surestimations de plus de 20 cycles | Gardées | Nombre de cas dangereux, lisible par un non-spécialiste. |
| MAPE | **Écartée** | Divise par la RUL vraie, qui vaut 0 au dernier cycle d'un moteur d'entraînement : la valeur explose. MAPE de XGBoost sans origine en validation croisée (fraction, 1 = 100 %) : FD001 4,7e+13, FD002 6,65e+13, FD003 4,91e+13, FD004 9,21e+13. |
| Accuracy | Gardée à titre d'information, **écartée comme critère de choix** | Les positifs sont minoritaires : une règle qui ne déclenche jamais d'alerte aurait une accuracy de 1 moins la proportion de positifs. Validation, N = 30, XGBoost sans origine contre « jamais d'alerte » : FD001 97,3 % contre 85,0 %, FD002 97,6 % contre 85,0 %, FD003 98,2 % contre 87,5 %, FD004 97,0 % contre 87,4 %. La proportion de positifs est affichée à côté dans les tableaux. |
| Précision, rappel, F1 | Gardés ; le **rappel** est prioritaire | Le faux négatif (moteur laissé en vol alors qu'il allait tomber en panne) est le cas grave ; le seuil se choisit sous contrainte de rappel. |
| AUC ROC | Gardée | Classe les moteurs du plus au moins urgent, indépendamment du seuil ; avec des positifs rares, elle peut rester élevée alors que la précision est faible : à lire avec la précision moyenne. |
| Précision moyenne et courbe précision-rappel | Gardées | Plus informatives que la ROC quand les positifs sont rares ; la référence aléatoire est la proportion de positifs. |
| Matrice de confusion | Gardée | Donne les quatre cas, dont le faux négatif. |

## Fichiers des modèles

Cette exécution a écrit ses modèles directement dans `models/sans_origine/` : l'empreinte « écrite » et l'empreinte « versionnée » sont celles du même fichier.

Vérifier un modèle versionné : `shasum -a 256 models/sans_origine/<fichier>` et comparer à la colonne « versionnée ».

| Fichier (relatif au dépôt) | Taille écrite | SHA-256 écrit | SHA-256 versionné | Identiques |
|---|---|---|---|---|
| `models/sans_origine/FD001__xgboost_sans_origine.joblib` | 2,09 Mo | `6d954d1e3a8eb11f793442fe639fb835d797ec741c5eaa7d1bfcd304eaa6d1d4` | `6d954d1e3a8eb11f793442fe639fb835d797ec741c5eaa7d1bfcd304eaa6d1d4` | oui |
| `models/sans_origine/FD001__lightgbm_sans_origine.joblib` | 0,95 Mo | `5d9b4d323980199583febf83fca440b4773226284ba5eb2aee151235ea607e43` | `5d9b4d323980199583febf83fca440b4773226284ba5eb2aee151235ea607e43` | oui |
| `models/sans_origine/FD002__xgboost_sans_origine.joblib` | 2,97 Mo | `75a1370a4bb25b27151c72b97d16c26505ed37d930317867c1146faf5ddb9752` | `75a1370a4bb25b27151c72b97d16c26505ed37d930317867c1146faf5ddb9752` | oui |
| `models/sans_origine/FD002__lightgbm_sans_origine.joblib` | 1,86 Mo | `5015148cdf09b4de7e63dc4c0245bb6da4c52f3c5c3673398a0c0dad3d30f7e7` | `5015148cdf09b4de7e63dc4c0245bb6da4c52f3c5c3673398a0c0dad3d30f7e7` | oui |
| `models/sans_origine/FD003__xgboost_sans_origine.joblib` | 1,36 Mo | `6053da7615c3eb7abefdd5a0d12537557445ad5956c7d0a1918ac2dc4678645f` | `6053da7615c3eb7abefdd5a0d12537557445ad5956c7d0a1918ac2dc4678645f` | oui |
| `models/sans_origine/FD003__lightgbm_sans_origine.joblib` | 0,90 Mo | `fcf7a81d2e51a23b6cdb62ec610c74198413f34f763184735634c5fef0a820a4` | `fcf7a81d2e51a23b6cdb62ec610c74198413f34f763184735634c5fef0a820a4` | oui |
| `models/sans_origine/FD004__xgboost_sans_origine.joblib` | 2,09 Mo | `b3593fbd3030bf4728630ecd4015e6830ca6d52d5270c54dcc6f138762fe9b91` | `b3593fbd3030bf4728630ecd4015e6830ca6d52d5270c54dcc6f138762fe9b91` | oui |
| `models/sans_origine/FD004__lightgbm_sans_origine.joblib` | 0,55 Mo | `ee95d0a00d1d360f03015216cc927e692591d9c1feec8db91707bb87f0956387` | `ee95d0a00d1d360f03015216cc927e692591d9c1feec8db91707bb87f0956387` | oui |

État de l'arbre git au lancement du script, avant toute écriture (`git status --porcelain`) :

arbre propre (aucune modification, aucun fichier non suivi).

## Limites et ce qui n'est pas fait

- Un suivi de moins de W + 4 cycles donne des fenêtres incomplètes ; `predire_sans_origine` l'écrit dans `avertissements` et dans `fiabilite` (« peu fiable » sous `NB_VOLS_MIN_FIABLE` vols). À l'entraînement les fenêtres incomplètes n'existent qu'en début de vie : un moteur déjà usé observé depuis 3 cycles est hors de ce que le modèle a vu ; aucun entraînement sur des suivis coupés n'a été essayé.
- **Coût du W retenu en robustesse au suivi tardif.** Le choix de W en validation croisée (FD001 W = 50, FD002 W = 50, FD003 W = 40, FD004 W = 50) baisse le RMSE de validation, mais un W plus grand exige plus de vols : un suivi qui commence tard laisse des fenêtres incomplètes. Au test, à moteurs constants, le RMSE d'un même modèle à K > 0 s'écarte de son RMSE à K = 0 d'au plus 1,884 cycle (K = 100, FD001, xgboost_sans_origine) ; par K, écart maximal : K = 10 : 0,196, K = 25 : 0,843, K = 50 : 0,452, K = 100 : 1,884. Avec W = 30 (publication du commit 34155c4), cet écart maximal était 0,116 cycle : le gain de validation croisée se paie donc en robustesse au suivi tardif. Moteurs dont le suivi tombe sous W + 4 cycles après troncature (fenêtre incomplète) : FD001 (K = 0 : 8/100, K = 10 : 8/96, K = 25 : 13/90, K = 50 : 8/77, K = 100 : 22/56); FD002 (K = 0 : 28/259, K = 10 : 31/247, K = 25 : 40/229, K = 50 : 25/188, K = 100 : 36/134); FD003 (K = 0 : 2/100, K = 10 : 3/99, K = 25 : 6/96, K = 50 : 6/86, K = 100 : 6/60); FD004 (K = 0 : 22/248, K = 10 : 15/232, K = 25 : 19/225, K = 50 : 22/206, K = 100 : 27/151). Décision d'équipe à prendre : garder ce W, ou revenir à W = 30 en attendant ; la règle de choix de W n'est pas réécrite après coup.
- Le test à K > 0 ne couvre que les suivis d'au moins 30 cycles ; le suivi plus court est couvert par le balayage « suivi court » (si le test a été lu).
- Aucun réseau (LSTM, CNN 1D) sans origine ; pas de comparaison de l'optimisation à une recherche aléatoire ou en grille ; pas de validation croisée imbriquée ; pas de courbes de validation de LightGBM ; pas de permutation pour LightGBM ; pas de test de significativité entre la méthode 1 et la méthode 2 de classification.
- Le seuil d'alerte choisi en validation (régression comme classifieur) est calculé mais non adopté (le produit garde 30 cycles). Le classifieur dédié n'est pas écrit sur disque : il est entraîné à chaque exécution, avec des réglages fixés sans recherche.
- Le choix de W et des familles est fait avec XGBoost seul puis appliqué à LightGBM ; il est fait sous-jeu par sous-jeu, une seule fois, W avant les familles. L'optimisation des hyperparamètres vient après ce choix (variables d'abord, réglages ensuite).
- À K = 0 le sans origine perd face aux modèles actuels (voir le tableau « Ce que le sans origine perd ») : c'est le prix de ne pas connaître l'état neuf. La couverture de l'intervalle au test est inférieure à 90 % dans plusieurs sous-jeux (surtout quand la vraie RUL dépasse 125).
- Les modèles XGBoost peuvent donner des chiffres légèrement différents selon la machine et le nombre de coeurs (sous-échantillonnage ; voir le commentaire de `configuration_version_retenue` dans `scripts/generer_predictions_arbres.py`).
