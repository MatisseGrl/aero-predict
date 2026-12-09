# Estimer la RUL sans connaître le premier vol (modèles « sans origine »)

Fichier GÉNÉRÉ par `scripts/entrainer_sans_origine.py` : ne pas le modifier à la main.

**Règle : le test officiel ne sert jamais à choisir (EX-10).** W et les familles de variables sont choisis en validation croisée sur le train ; le test est lu une seule fois, à la fin, avec les modèles finaux déjà écrits.

- Date : 2026-12-09 ; code : commit c20998b (31 fichier(s) modifié(s) ou non suivi(s) : liste en bas de ce fichier).
- Sous-jeux traités : FD001, FD002, FD003, FD004 ; durée totale : 2119 s (machine chargée, pas une référence de vitesse).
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
| §4 Classification « panne dans N cycles » | Partiel | Méthode 1 (alerte si RUL prédite ≤ N) pour N = 15, 30, 50, hors pli et au test (`cv_classification.csv`, `test_classification.csv`). Seuil choisi sur la validation (rappel minimal 0,95, précision maximale, `choisir_seuil_alerte`) : **calculé et publié** (`cv_seuil_alerte.csv`), **non adopté** : le seuil d'alerte du produit reste 30 cycles (`SEUIL_ALERTE_DEFAUT`, hors du périmètre de ce lot). **Non fait** : classifieur dédié (méthode 2) ; raison : hors du périmètre demandé pour ce lot, pas une impossibilité technique. |
| §5 Erreur d'entraînement contre validation | Fait, pli par pli | RMSE, MAE et R² d'entraînement et de validation de chacun des 5 plis, et diagnostic par une règle écrite avant la mesure (`diagnostic_par_pli.csv`) ; ainsi que le diagnostic global sur tout le train (`diagnostic_sur_sous_apprentissage.csv`). |
| §5 Courbe de validation | Fait pour W seulement | Erreur d'entraînement et de validation selon W ∈ {10, 20, 30, 40, 50}, XGBoost, les quatre familles de variables (`courbe_validation_W.csv`). **Non fait** : courbe selon la profondeur ou le nombre d'arbres ; raison : hors du périmètre demandé pour ce lot (la recherche Optuna explore ces réglages, mais ne produit pas la courbe). |
| §5 Courbe d'apprentissage | Fait (XGBoost seulement) | Erreur selon la part des moteurs d'entraînement (1/8, 1/4, 1/2, 3/4, tous ; 3 tirages), validation sur les mêmes moteurs de chaque pli (`courbe_apprentissage.csv`). LightGBM n'est pas mesuré (coût). |
| §6 Optimisation des hyperparamètres | Fait (Optuna seulement) | Recherche TPE, graine 42, 30 essais par modèle et par sous-jeu, validation croisée seulement, réglages finaux du projet en essai 0 ; adoption par une règle écrite avant la mesure (voir « Optimisation des hyperparamètres »). **Non fait** : comparaison à une recherche aléatoire ou en grille au même budget ; validation croisée imbriquée (le gain du meilleur essai est donc optimiste) ; raison : coût de calcul, non demandé pour ce lot. |
| §7 Choix de variables par ablation | Fait | W ∈ {10, 20, 30, 40, 50} puis familles, en validation croisée (`ablation_choix.csv`). **Non essayé** : EWMA, autres lissages que 5 cycles. |
| §7 Importance des variables après sélection (gain, permutation) | **Non fait** | Seule l'ablation par famille et par W est faite ; aucune importance par variable n'est calculée. Raison : hors du périmètre demandé pour ce lot (pas une impossibilité technique : les arbres exposent leurs gains par variable). |
| §8 Comparaison significative | Fait, avec correction de Holm au test | Wilcoxon apparié par moteur en validation croisée pour chaque choix ; au test, test apparié (erreur absolue par moteur, K = 0) contre XGBoost et LSTM actuels si leurs prédictions sont présentes (`test_compare_actuels.csv`), avec la p-valeur corrigée de Holm sur toute la famille de comparaisons (`p_wilcoxon_holm`). |
| §9 Figures (prédite contre vraie, résidus, ROC, matrice de confusion) | **Non fait** | Aucune figure n'est produite par ce script ; seuls des tableaux (CSV, README). Raison : hors du périmètre demandé pour ce lot ; la présentation graphique relève d'un autre travail. |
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

## Courbe d'apprentissage (XGBoost)

**Règle de lecture (écrite avant la mesure).** Pour chaque pli, le modele est entraine sur une part (1/8, 1/4, 1/2, 3/4, tout) des moteurs d'entrainement du pli (3 tirages par taille sauf a 100 %) et mesure sur les memes moteurs de validation. Lecture : si le RMSE de validation baisse encore d'au moins 0,3 cycle entre 3/4 et la totalite des moteurs, plus de moteurs aideraient ; sinon la courbe est plate et la limite vient des variables ou du modele.

| Sous-jeu | Part des moteurs | Moteurs d'entraînement (moyenne) | RMSE entraînement | RMSE validation |
|---|---|---|---|---|
| FD001 | 0,125 | 10,0 | 1,23 | 14,71 |
| FD001 | 0,250 | 20,0 | 1,67 | 12,57 |
| FD001 | 0,500 | 40,0 | 2,40 | 11,26 |
| FD001 | 0,750 | 60,0 | 2,99 | 10,80 |
| FD001 | 1,000 | 80,0 | 3,49 | 10,53 |
| FD002 | 0,125 | 26,0 | 2,74 | 13,97 |
| FD002 | 0,250 | 52,0 | 3,97 | 13,08 |
| FD002 | 0,500 | 104,0 | 5,61 | 12,64 |
| FD002 | 0,750 | 156,0 | 6,71 | 12,34 |
| FD002 | 1,000 | 208,0 | 7,34 | 12,22 |
| FD003 | 0,125 | 10,0 | 1,70 | 15,50 |
| FD003 | 0,250 | 20,0 | 2,34 | 12,78 |
| FD003 | 0,500 | 40,0 | 3,49 | 11,80 |
| FD003 | 0,750 | 60,0 | 4,21 | 10,98 |
| FD003 | 1,000 | 80,0 | 4,76 | 10,57 |
| FD004 | 0,125 | 25,0 | 3,84 | 14,50 |
| FD004 | 0,250 | 50,0 | 5,19 | 13,88 |
| FD004 | 0,500 | 100,0 | 6,56 | 13,07 |
| FD004 | 0,750 | 149,2 | 7,32 | 12,86 |
| FD004 | 1,000 | 199,2 | 7,99 | 12,52 |

- FD001 : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,27 cycle : plus de moteurs n'aideraient pas (courbe plate au sens de la règle).
- FD002 : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,12 cycle : plus de moteurs n'aideraient pas (courbe plate au sens de la règle).
- FD003 : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,41 cycle : plus de moteurs aideraient.
- FD004 : baisse du RMSE de validation entre 3/4 et tous les moteurs = +0,34 cycle : plus de moteurs aideraient.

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

## Fichiers des modèles

Cette exécution a écrit ses modèles directement dans `models/sans_origine/` : l'empreinte « écrite » et l'empreinte « versionnée » sont celles du même fichier.

Vérifier un modèle versionné : `shasum -a 256 models/sans_origine/<fichier>` et comparer à la colonne « versionnée ».

| Fichier (relatif au dépôt) | Taille écrite | SHA-256 écrit | SHA-256 versionné | Identiques |
|---|---|---|---|---|
| `models/sans_origine/FD001__xgboost_sans_origine.joblib` | 2,09 Mo | `fa77a17d1fe1dcd9baa2254e3a4742e8873b8bb3f754458cf469c7bd5ce42737` | `fa77a17d1fe1dcd9baa2254e3a4742e8873b8bb3f754458cf469c7bd5ce42737` | oui |
| `models/sans_origine/FD001__lightgbm_sans_origine.joblib` | 0,95 Mo | `a6337a7f626fa12ff8d5bc4f6b25e61f1d5b80ca899bd9cbd3e65f19879ec018` | `a6337a7f626fa12ff8d5bc4f6b25e61f1d5b80ca899bd9cbd3e65f19879ec018` | oui |
| `models/sans_origine/FD002__xgboost_sans_origine.joblib` | 2,97 Mo | `235d7c687cc718b5caadea5855476af2c78e4f3cc369c5d9f5b03d6504964fe5` | `235d7c687cc718b5caadea5855476af2c78e4f3cc369c5d9f5b03d6504964fe5` | oui |
| `models/sans_origine/FD002__lightgbm_sans_origine.joblib` | 1,86 Mo | `214634db3c4d12610c3e1ded32c34f7dd9600fe8c723db0b151dbac40f932c10` | `214634db3c4d12610c3e1ded32c34f7dd9600fe8c723db0b151dbac40f932c10` | oui |
| `models/sans_origine/FD003__xgboost_sans_origine.joblib` | 1,36 Mo | `61a9b6e258c476ac7375ad0c2d3149db86ba0c8ea0586df5d7fefb8a784fbbe0` | `61a9b6e258c476ac7375ad0c2d3149db86ba0c8ea0586df5d7fefb8a784fbbe0` | oui |
| `models/sans_origine/FD003__lightgbm_sans_origine.joblib` | 0,90 Mo | `4ed6d27e8dd692888ca1f34ab83289af8d56446a5086bd0104085da3fdd06487` | `4ed6d27e8dd692888ca1f34ab83289af8d56446a5086bd0104085da3fdd06487` | oui |
| `models/sans_origine/FD004__xgboost_sans_origine.joblib` | 2,09 Mo | `6f2501b20655b50593e2cb5843c50e8a5204618a6d590084b802593324d7c78a` | `6f2501b20655b50593e2cb5843c50e8a5204618a6d590084b802593324d7c78a` | oui |
| `models/sans_origine/FD004__lightgbm_sans_origine.joblib` | 0,55 Mo | `e40f06c67698fef70ffa700df6f458920f26a38e67d6830fa2f331f856068097` | `e40f06c67698fef70ffa700df6f458920f26a38e67d6830fa2f331f856068097` | oui |

État de l'arbre git à la génération (`git status --porcelain`) :

```text
 M docs/resultats/sans_origine/ablation_choix.csv
 M docs/resultats/sans_origine/cv_classification.csv
 M docs/resultats/sans_origine/cv_resume.csv
 M docs/resultats/sans_origine/cv_tranches.csv
 M docs/resultats/sans_origine/diagnostic_sur_sous_apprentissage.csv
 M docs/resultats/sans_origine/test_brut.csv.gz
 M docs/resultats/sans_origine/test_classification.csv
 M docs/resultats/sans_origine/test_compare_actuels.csv
 M docs/resultats/sans_origine/test_intervalles.csv
 M docs/resultats/sans_origine/test_resume.csv
 M docs/resultats/sans_origine/test_tranches.csv
 M docs/resultats/sans_origine/verification_choix_sous_jeu.csv
 M models/sans_origine/FD001__lightgbm_sans_origine.joblib
 M models/sans_origine/FD001__xgboost_sans_origine.joblib
 M models/sans_origine/FD002__lightgbm_sans_origine.joblib
 M models/sans_origine/FD002__xgboost_sans_origine.joblib
 M models/sans_origine/FD003__lightgbm_sans_origine.joblib
 M models/sans_origine/FD003__xgboost_sans_origine.joblib
 M models/sans_origine/FD004__lightgbm_sans_origine.joblib
 M models/sans_origine/FD004__xgboost_sans_origine.joblib
?? docs/resultats/sans_origine/courbe_apprentissage.csv
?? docs/resultats/sans_origine/courbe_apprentissage_resume.csv
?? docs/resultats/sans_origine/courbe_validation_W.csv
?? docs/resultats/sans_origine/cv_seuil_alerte.csv
?? docs/resultats/sans_origine/cv_suivi_court.csv
?? docs/resultats/sans_origine/diagnostic_par_pli.csv
?? docs/resultats/sans_origine/empreintes_modeles.csv
?? docs/resultats/sans_origine/optuna_essais.csv
?? docs/resultats/sans_origine/optuna_resume.csv
?? docs/resultats/sans_origine/test_suivi_court.csv
?? docs/resultats/sans_origine/test_suivi_court_brut.csv.gz
```

## Limites et ce qui n'est pas fait

- Un suivi de moins de W + 4 cycles donne des fenêtres incomplètes ; `predire_sans_origine` l'écrit dans `avertissements` et dans `fiabilite` (« peu fiable » sous `NB_VOLS_MIN_FIABLE` vols). À l'entraînement les fenêtres incomplètes n'existent qu'en début de vie : un moteur déjà usé observé depuis 3 cycles est hors de ce que le modèle a vu ; aucun entraînement sur des suivis coupés n'a été essayé.
- **Coût du W retenu en robustesse au suivi tardif.** Le choix de W en validation croisée (FD001 W = 50, FD002 W = 50, FD003 W = 40, FD004 W = 50) baisse le RMSE de validation, mais un W plus grand exige plus de vols : un suivi qui commence tard laisse des fenêtres incomplètes. Au test, à moteurs constants, le RMSE d'un même modèle à K > 0 s'écarte de son RMSE à K = 0 d'au plus 1,884 cycle (K = 100, FD001, xgboost_sans_origine) ; par K, écart maximal : K = 10 : 0,196, K = 25 : 0,843, K = 50 : 0,452, K = 100 : 1,884. Avec W = 30 (publication du commit 34155c4), cet écart maximal était 0,116 cycle : le gain de validation croisée se paie donc en robustesse au suivi tardif. Moteurs dont le suivi tombe sous W + 4 cycles après troncature (fenêtre incomplète) : FD001 (K = 0 : 8/100, K = 10 : 8/96, K = 25 : 13/90, K = 50 : 8/77, K = 100 : 22/56); FD002 (K = 0 : 28/259, K = 10 : 31/247, K = 25 : 40/229, K = 50 : 25/188, K = 100 : 36/134); FD003 (K = 0 : 2/100, K = 10 : 3/99, K = 25 : 6/96, K = 50 : 6/86, K = 100 : 6/60); FD004 (K = 0 : 22/248, K = 10 : 15/232, K = 25 : 19/225, K = 50 : 22/206, K = 100 : 27/151). Décision d'équipe à prendre : garder ce W, ou revenir à W = 30 en attendant ; la règle de choix de W n'est pas réécrite après coup.
- Le test à K > 0 ne couvre que les suivis d'au moins 30 cycles ; le suivi plus court est couvert par le balayage « suivi court » (si le test a été lu).
- Aucun réseau (LSTM, CNN 1D) sans origine ; pas de comparaison de l'optimisation à une recherche aléatoire ou en grille ; pas de validation croisée imbriquée ; pas de courbe de validation selon la profondeur ou le nombre d'arbres ; pas de classifieur d'alerte dédié ; pas de figure ; pas d'importance des variables.
- La courbe d'apprentissage ne porte que sur XGBoost. Le seuil d'alerte choisi en validation est calculé mais non adopté (le produit garde 30 cycles).
- Le choix de W et des familles est fait avec XGBoost seul puis appliqué à LightGBM ; il est fait sous-jeu par sous-jeu, une seule fois, W avant les familles. L'optimisation des hyperparamètres vient après ce choix (variables d'abord, réglages ensuite).
- À K = 0 le sans origine perd face aux modèles actuels (voir le tableau « Ce que le sans origine perd ») : c'est le prix de ne pas connaître l'état neuf. La couverture de l'intervalle au test est inférieure à 90 % dans plusieurs sous-jeux (surtout quand la vraie RUL dépasse 125).
- Les modèles XGBoost peuvent donner des chiffres légèrement différents selon la machine et le nombre de coeurs (sous-échantillonnage ; voir le commentaire de `configuration_version_retenue` dans `scripts/generer_predictions_arbres.py`).
