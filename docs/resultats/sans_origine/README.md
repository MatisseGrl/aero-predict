# Estimer la RUL sans connaître le premier vol (modèles « sans origine »)

Fichier GÉNÉRÉ par `scripts/entrainer_sans_origine.py` : ne pas le modifier à la main.

**Règle : le test officiel ne sert jamais à choisir (EX-10).** W et les familles de variables sont choisis en validation croisée sur le train ; le test est lu une seule fois, à la fin, avec les modèles finaux déjà écrits.

- Date : 2026-12-09 ; code : commit 3623b40 (modifications locales non commitées).
- Sous-jeux traités : FD001, FD002, FD003, FD004 ; durée totale : 169 s (machine chargée, pas une référence de vitesse).
- Fichiers : `sans_origine.json` (tout, en valeurs agrégées), CSV bruts (une ligne par essai, par modèle, par moteur) ; modèles dans `models/sans_origine/<SOUS_JEU>__<modele>.joblib`.
- Versions : {'python': '3.13.9', 'numpy': '2.5.3', 'pandas': '3.0.6', 'scikit-learn': '1.9.1', 'xgboost': '3.4.1', 'lightgbm': '4.7.0'}.

## Méthode

Variables : seulement les W derniers cycles observés, après la préparation du projet (capteurs constants retirés, normalisation par régime apprise sur le train, lissage causal sur 5 cycles). Par capteur : dernière valeur lissée (toujours), puis moyenne, écart-type, pente (facultatifs). **Aucun numéro de cycle, aucun écart à l'état initial.** Invariance (renumérotation, retrait des K premiers cycles) et causalité sont prouvées par `tests/test_sans_origine.py` à 1e-9 près. Cible : RUL plafonnée à 125. Modèles : XGBoost et LightGBM, réglages finaux du projet (`src/config_modele.py`).

**Règle de choix (écrite avant la mesure).** Un candidat remplace la variante courante si, sur les memes 5 plis par moteur, (a) le RMSE moyen de validation baisse d'au moins 0,3 cycle ET (b) le test de Wilcoxon apparie sur le RMSE par moteur (prediction hors pli) donne p < 0,05 en faveur du candidat (difference moyenne negative). Sinon on garde la variante la plus simple. Choix de W : on part de W = 10 (le plus simple : le moins de cycles exiges) avec les quatre familles de variables, puis on teste W = 20 contre W = 10, puis W = 30 contre le W retenu. Choix des familles : on part de la seule derniere valeur lissee, puis on ajoute, une a une, la famille (moyenne, ecart-type, pente) qui satisfait la regle avec le plus grand gain, jusqu'a ce qu'aucune ne la satisfasse. Le choix est fait par sous-jeu, avec XGBoost (reglages finaux du projet), et applique tel quel a LightGBM. Le jeu de test n'intervient jamais.

## Protocole d'évaluation, étape par étape

| Étape (docs/protocole_evaluation.md) | État | Détail |
|---|---|---|
| §1 Cadre : validation croisée par moteur, mêmes plis | Fait, avec un écart à §1.3 | GroupKFold 5 plis, mélange, graine 42 (`calculer_plis` vérifie qu'aucun moteur n'est des deux côtés) ; mêmes plis pour toutes les variantes, tous les modèles et toutes les références. **Écart** : la préparation (K-Means des régimes, normalisation, capteurs retirés) est apprise sur tout le train du sous-jeu AVANT la validation croisée, comme le reste du projet (voir `PROTOCOLE_VALIDATION` de `scripts/generer_predictions_arbres.py`), et non refaite dans chaque pli : la validation est très légèrement optimiste. |
| §1 Test officiel jamais utilisé pour choisir | Fait | Le test n'est lu qu'à l'étape E, après l'écriture des modèles. |
| §2 Références | Fait (validation croisée) ; test : sauf Ridge | Moyenne, médiane, constante 125, tirage uniforme (graine 42), Ridge sur les mêmes variables. Au test : les quatre premières seulement (Ridge n'est pas entraîné au-delà de la validation croisée). |
| §3 Métriques de régression | Partiel | Validation croisée (`cv_resume.csv`, moyenne ± écart-type entre plis) : RMSE, MAE, R², erreur absolue médiane, erreur max, biais, score NASA (somme et moyenne), surestimés de plus de 20 cycles, MAPE (publiée mais peu informative : la RUL vraie vaut 0 au dernier cycle d'un moteur d'entraînement). Entraînement (`diagnostic_sur_sous_apprentissage.csv`) : RMSE, MAE, R² seulement. Test (`test_resume.csv`) : RMSE, MAE, score NASA, surestimés, alertes manquées, fausses alertes, biais ; **pas de R², d'erreur médiane, d'erreur max ni de MSE au test**. |
| §3 Erreur par tranche de RUL | Fait | Hors pli (`cv_tranches.csv`) et au test à K = 0 (`test_tranches.csv`). |
| §4 Classification « panne dans N cycles » | Partiel | Méthode 1 (alerte si RUL prédite ≤ N) pour N = 15, 30, 50, hors pli et au test (`cv_classification.csv`, `test_classification.csv`). **Non fait** : classifieur dédié (méthode 2) ; seuil d'alerte choisi sur la validation (on garde le seuil de 30 cycles du projet, hypothèse de travail). |
| §5 Erreur d'entraînement contre validation | Fait (global) | Modèle entraîné sur tout le train, erreur sur le train contre RMSE de validation croisée (`diagnostic_sur_sous_apprentissage.csv`) ; pas pli par pli. |
| §5 Courbe de validation, courbe d'apprentissage | **Non fait** | Aucune des deux pour ces modèles. |
| §6 Optimisation des hyperparamètres | **Non fait** | Réglages finaux du projet repris tels quels (Optuna de Matisse sur FD001, 31 variables « écart à l'état initial » : ce n'est pas le jeu de variables de ces modèles). Non fait dans ce lot (temps de calcul) ; Optuna est pourtant disponible dans l'environnement du projet (`requirements.txt`, `scripts/optimiser_reseaux.py`) : une recherche en validation croisée seulement reste à faire. Limite : les réglages ne sont pas optimaux pour ces variables. |
| §7 Choix de variables par ablation | Fait | W ∈ {10, 20, 30} puis familles, en validation croisée (`ablation_choix.csv`). **Non essayé** : EWMA, autres lissages que 5 cycles. |
| §7 Importance des variables après sélection (gain, permutation) | **Non fait** | Seule l'ablation par famille et par W est faite ; aucune importance par variable n'est calculée. |
| §8 Comparaison significative | Fait | Wilcoxon apparié par moteur en validation croisée pour chaque choix ; au test, test apparié (erreur absolue par moteur, K = 0) contre XGBoost et LSTM actuels si leurs prédictions sont présentes (`test_compare_actuels.csv`). |
| §9 Figures (prédite contre vraie, résidus, ROC, matrice de confusion) | **Non fait** | Aucune figure n'est produite par ce script ; seuls des tableaux (CSV, README). |
| Réseau sans origine (LSTM, CNN 1D) | **Non fait** | Coût d'entraînement : limite assumée. Seuls les arbres sont « sans origine ». |

## Choix de W et des familles (validation croisée, XGBoost)

| Sous-jeu | W retenu | Familles retenues | RMSE CV (XGBoost) |
|---|---|---|---|
| FD001 | 30 | dernière valeur lissée + pente | 12,51 ± 0,70 |
| FD002 | 30 | dernière valeur lissée + pente | 14,68 ± 0,48 |
| FD003 | 30 | dernière valeur lissée + pente | 11,49 ± 0,38 |
| FD004 | 30 | dernière valeur lissée + pente | 14,15 ± 1,42 |

Chaque essai (gain de RMSE, p de Wilcoxon, décision) est dans `ablation_choix.csv`.

## Validation croisée (hors pli) et références

RMSE moyen ± écart-type entre les 5 plis ; score NASA moyen par prédiction ; alertes manquées et fausses alertes sur toutes les prédictions hors pli (seuil 30 cycles). Cible : RUL plafonnée à 125, tous les cycles.

| Sous-jeu | Modèle | RMSE | MAE | R² | Score NASA moyen | Surestimés > 20 (moy. par pli) | Alertes manquées | Fausses alertes |
|---|---|---|---|---|---|---|---|---|
| FD001 | reference_moyenne | 41,69 ± 0,12 | 36,98 | -0,00 | 308,9 | 1344 | 3100 | 0 |
| FD001 | reference_mediane | 44,67 ± 0,87 | 35,80 | -0,15 | 1495,9 | 1656 | 3100 | 0 |
| FD001 | reference_plafond | 56,54 ± 1,01 | 38,22 | -0,84 | 13684,4 | 2100 | 3100 | 0 |
| FD001 | reference_tirage | 60,68 ± 0,72 | 50,40 | -1,12 | 1800,4 | 893 | 2386 | 4299 |
| FD001 | reference_ridge | 20,17 ± 0,99 | 16,29 | 0,76 | 8,2 | 690 | 1217 | 36 |
| FD001 | xgboost_sans_origine | 12,51 ± 0,70 | 9,01 | 0,91 | 2,7 | 275 | 312 | 230 |
| FD001 | lightgbm_sans_origine | 12,45 ± 0,72 | 8,95 | 0,91 | 2,7 | 283 | 301 | 242 |
| FD002 | reference_moyenne | 41,67 ± 0,09 | 36,96 | -0,00 | 310,2 | 3494 | 8060 | 0 |
| FD002 | reference_mediane | 44,68 ± 0,62 | 35,74 | -0,15 | 1518,4 | 4316 | 8060 | 0 |
| FD002 | reference_plafond | 56,46 ± 0,67 | 38,11 | -0,84 | 13644,5 | 5460 | 8060 | 0 |
| FD002 | reference_tirage | 60,45 ± 0,27 | 50,13 | -1,11 | 1776,1 | 2315 | 6128 | 11081 |
| FD002 | reference_ridge | 20,17 ± 0,60 | 16,05 | 0,77 | 9,5 | 1797 | 2938 | 199 |
| FD002 | xgboost_sans_origine | 14,68 ± 0,48 | 10,59 | 0,88 | 4,5 | 1018 | 971 | 591 |
| FD002 | lightgbm_sans_origine | 14,73 ± 0,48 | 10,60 | 0,87 | 4,6 | 1043 | 1024 | 571 |
| FD003 | reference_moyenne | 40,76 ± 0,74 | 35,57 | -0,01 | 485,5 | 1472 | 3100 | 0 |
| FD003 | reference_mediane | 50,62 ± 3,95 | 32,41 | -0,56 | 9792,8 | 2056 | 3100 | 0 |
| FD003 | reference_plafond | 51,81 ± 2,51 | 32,16 | -0,63 | 11515,0 | 2100 | 3100 | 0 |
| FD003 | reference_tirage | 62,52 ± 0,81 | 52,11 | -1,38 | 1778,3 | 881 | 2316 | 5281 |
| FD003 | reference_ridge | 18,35 ± 0,66 | 13,93 | 0,80 | 7,8 | 662 | 1253 | 106 |
| FD003 | xgboost_sans_origine | 11,49 ± 0,38 | 7,59 | 0,92 | 2,3 | 262 | 310 | 199 |
| FD003 | lightgbm_sans_origine | 11,62 ± 0,49 | 7,67 | 0,92 | 2,4 | 279 | 328 | 231 |
| FD004 | reference_moyenne | 40,67 ± 0,20 | 35,54 | -0,00 | 472,4 | 3665 | 7719 | 0 |
| FD004 | reference_mediane | 50,21 ± 1,09 | 32,03 | -0,52 | 8887,3 | 5100 | 7719 | 0 |
| FD004 | reference_plafond | 51,76 ± 0,67 | 32,03 | -0,62 | 11469,0 | 5229 | 7719 | 0 |
| FD004 | reference_tirage | 62,29 ± 0,25 | 51,84 | -1,35 | 1739,6 | 2187 | 5846 | 12982 |
| FD004 | reference_ridge | 19,43 ± 1,11 | 15,31 | 0,77 | 11,0 | 1857 | 3268 | 238 |
| FD004 | xgboost_sans_origine | 14,15 ± 1,42 | 9,40 | 0,88 | 9,0 | 983 | 1377 | 650 |
| FD004 | lightgbm_sans_origine | 14,28 ± 1,43 | 9,48 | 0,88 | 9,2 | 1016 | 1318 | 670 |

### Sur ou sous-apprentissage (entraînement contre validation)

| Sous-jeu | Modèle | RMSE entraînement | RMSE validation | Rapport | R² entraînement | R² validation |
|---|---|---|---|---|---|---|
| FD001 | xgboost_sans_origine | 8,48 | 12,51 | 1,47 | 0,959 | 0,909 |
| FD001 | lightgbm_sans_origine | 10,01 | 12,45 | 1,24 | 0,942 | 0,910 |
| FD002 | xgboost_sans_origine | 12,41 | 14,68 | 1,18 | 0,911 | 0,876 |
| FD002 | lightgbm_sans_origine | 13,47 | 14,73 | 1,09 | 0,896 | 0,875 |
| FD003 | xgboost_sans_origine | 7,35 | 11,49 | 1,56 | 0,967 | 0,920 |
| FD003 | lightgbm_sans_origine | 8,84 | 11,62 | 1,31 | 0,953 | 0,918 |
| FD004 | xgboost_sans_origine | 11,93 | 14,15 | 1,19 | 0,914 | 0,878 |
| FD004 | lightgbm_sans_origine | 13,05 | 14,28 | 1,09 | 0,897 | 0,876 |

Lecture : un rapport proche de 1 = bon ajustement ; nettement au-dessus de 1 (par exemple 1,5 et plus) = écart entre entraînement et validation, signe de variance (sur-apprentissage). Le diagnostic n'est pas fait pli par pli.

## Test officiel (une fois, dernier cycle observé), K premiers cycles retirés

K = nombre de premiers cycles retirés (suivi qui commence en cours de vie) ; les cycles restants sont renumérotés à partir de 1. Pour K > 0, seuls les moteurs qui gardent au moins 30 cycles sont mesurés, **les mêmes que dans `docs/resultats/robustesse/robustesse.json`** (nombre de moteurs vérifié égal). RMSE contre la RUL vraie NON plafonnée du fichier de vérité du test.

### FD001 : RMSE au test selon K

| K | Moteurs | XGBoost sans origine | LightGBM sans origine | XGBoost actuel | LightGBM actuel | Ensemble LSTM actuel |
|---|---|---|---|---|---|---|
| 0 | 100 | 13,82 | 13,92 | 12,78 | 12,76 | 11,16 |
| 10 | 96 | 13,92 | 14,05 | 12,55 | 12,69 | 11,60 |
| 25 | 90 | 13,85 | 14,01 | 13,44 | 13,21 | 12,12 |
| 50 | 77 | 13,38 | 13,12 | 15,76 | 15,70 | 15,54 |
| 100 | 56 | 12,01 | 11,60 | 19,98 | 20,42 | 18,04 |

### FD002 : RMSE au test selon K

| K | Moteurs | XGBoost sans origine | LightGBM sans origine | XGBoost actuel | LightGBM actuel | Ensemble LSTM actuel |
|---|---|---|---|---|---|---|
| 0 | 259 | 25,88 | 26,55 | 23,60 | 23,73 | 22,38 |
| 10 | 247 | 25,68 | 26,32 | 23,61 | 23,70 | 22,39 |
| 25 | 229 | 25,05 | 25,69 | 23,14 | 23,21 | 22,48 |
| 50 | 188 | 20,51 | 21,12 | 20,75 | 20,79 | 20,93 |
| 100 | 134 | 11,33 | 11,64 | 21,58 | 20,92 | 30,07 |

### FD003 : RMSE au test selon K

| K | Moteurs | XGBoost sans origine | LightGBM sans origine | XGBoost actuel | LightGBM actuel | Ensemble LSTM actuel |
|---|---|---|---|---|---|---|
| 0 | 100 | 15,90 | 15,75 | 11,78 | 12,14 | 13,30 |
| 10 | 99 | 15,99 | 15,84 | 11,90 | 12,29 | 12,62 |
| 25 | 96 | 15,64 | 15,41 | 12,60 | 12,80 | 12,73 |
| 50 | 86 | 15,92 | 15,83 | 16,36 | 16,31 | 18,15 |
| 100 | 60 | 13,13 | 13,02 | 19,75 | 19,58 | 26,10 |

### FD004 : RMSE au test selon K

| K | Moteurs | XGBoost sans origine | LightGBM sans origine | XGBoost actuel | LightGBM actuel | Ensemble LSTM actuel |
|---|---|---|---|---|---|---|
| 0 | 248 | 27,23 | 27,47 | 24,67 | 24,82 | 23,75 |
| 10 | 232 | 25,90 | 26,12 | 23,55 | 23,89 | 23,15 |
| 25 | 225 | 25,26 | 25,44 | 23,81 | 24,03 | 24,08 |
| 50 | 206 | 24,98 | 25,15 | 25,51 | 24,84 | 26,83 |
| 100 | 151 | 20,80 | 21,12 | 25,94 | 24,74 | 33,02 |

**Lecture.** Les RMSE d'une même colonne ne se comparent pas d'un K à l'autre : plus K est grand, moins il reste de moteurs (les plus longs), et ces moteurs sont plus faciles. La comparaison honnête est « à moteurs constants » : la colonne `rmse_k0_memes_moteurs` de `test_resume.csv` donne, pour chaque K, le RMSE du MÊME modèle à K = 0 sur les mêmes moteurs. Écart maximal entre les deux (tous sous-jeux, tous modèles de la famille), calculé à partir de `test_resume.csv` :


| K | Écart max, sans origine (cycles) | Écart max, modèles actuels (cycles) |
|---|---|---|
| 10 | 0,019 | 0,87 |
| 25 | 0,048 | 2,32 |
| 50 | 0,025 | 6,64 |
| 100 | 0,116 | 21,63 |

### Ce que le sans origine perd à K = 0 (dernier cycle, tous les moteurs)

| Sous-jeu | XGBoost sans origine | XGBoost actuel | Écart | Score NASA sans origine | Score NASA actuel |
|---|---|---|---|---|---|
| FD001 | 13,82 | 12,78 | +1.04 | 288,2 | 232,5 |
| FD002 | 25,88 | 23,60 | +2.29 | 7984,0 | 4394,7 |
| FD003 | 15,90 | 11,78 | +4.11 | 614,1 | 246,0 |
| FD004 | 27,23 | 24,67 | +2.55 | 5924,1 | 3715,2 |

### Test apparié, K = 0 (erreur absolue par moteur, Wilcoxon)

- FD001 : xgboost_sans_origine contre xgboost_phase3 : différence moyenne +1.13 cycle, p (Wilcoxon) = 0.168.
- FD001 : lightgbm_sans_origine contre xgboost_phase3 : différence moyenne +1.22 cycle, p (Wilcoxon) = 0.312.
- FD001 : xgboost_sans_origine contre lstm : différence moyenne +2.69 cycle, p (Wilcoxon) = 0.000624.
- FD001 : lightgbm_sans_origine contre lstm : différence moyenne +2.78 cycle, p (Wilcoxon) = 0.000578.
- FD002 : xgboost_sans_origine contre xgboost_phase3 : différence moyenne +1.97 cycle, p (Wilcoxon) = 1.79e-05.
- FD002 : lightgbm_sans_origine contre xgboost_phase3 : différence moyenne +2.75 cycle, p (Wilcoxon) = 4.46e-09.
- FD002 : xgboost_sans_origine contre lstm : différence moyenne +2.96 cycle, p (Wilcoxon) = 1.62e-10.
- FD002 : lightgbm_sans_origine contre lstm : différence moyenne +3.75 cycle, p (Wilcoxon) = 4.29e-14.
- FD003 : xgboost_sans_origine contre xgboost_phase3 : différence moyenne +2.70 cycle, p (Wilcoxon) = 0.0263.
- FD003 : lightgbm_sans_origine contre xgboost_phase3 : différence moyenne +2.82 cycle, p (Wilcoxon) = 0.00405.
- FD003 : xgboost_sans_origine contre lstm : différence moyenne +1.93 cycle, p (Wilcoxon) = 0.174.
- FD003 : lightgbm_sans_origine contre lstm : différence moyenne +2.05 cycle, p (Wilcoxon) = 0.0749.
- FD004 : xgboost_sans_origine contre xgboost_phase3 : différence moyenne +2.76 cycle, p (Wilcoxon) = 1.84e-06.
- FD004 : lightgbm_sans_origine contre xgboost_phase3 : différence moyenne +2.92 cycle, p (Wilcoxon) = 2.77e-06.
- FD004 : xgboost_sans_origine contre lstm : différence moyenne +3.91 cycle, p (Wilcoxon) = 2.73e-09.
- FD004 : lightgbm_sans_origine contre lstm : différence moyenne +4.07 cycle, p (Wilcoxon) = 3.98e-10.

### Intervalle (quantile à 90 % des erreurs hors pli, par tranche de RUL prédite), couverture mesurée au test

| Sous-jeu | K | Modèle | Couverture | Largeur moyenne | Couverture si RUL vraie ≤ 125 | Couverture si RUL vraie > 125 |
|---|---|---|---|---|---|---|
| FD001 | 0 | xgboost_sans_origine | 83,0 % | 37,5 | 85,4 % (n = 89) | 63,6 % (n = 11) |
| FD001 | 0 | lightgbm_sans_origine | 81,0 % | 36,3 | 84,3 % (n = 89) | 54,5 % (n = 11) |
| FD001 | 100 | xgboost_sans_origine | 83,9 % | 34,9 | 87,0 % (n = 54) | 0,0 % (n = 2) |
| FD001 | 100 | lightgbm_sans_origine | 87,5 % | 34,2 | 90,7 % (n = 54) | 0,0 % (n = 2) |
| FD002 | 0 | xgboost_sans_origine | 74,5 % | 42,3 | 92,1 % (n = 202) | 12,3 % (n = 57) |
| FD002 | 0 | lightgbm_sans_origine | 73,4 % | 42,5 | 89,6 % (n = 202) | 15,8 % (n = 57) |
| FD002 | 100 | xgboost_sans_origine | 95,5 % | 36,6 | 97,0 % (n = 132) | 0,0 % (n = 2) |
| FD002 | 100 | lightgbm_sans_origine | 93,3 % | 37,0 | 94,7 % (n = 132) | 0,0 % (n = 2) |
| FD003 | 0 | xgboost_sans_origine | 80,0 % | 36,7 | 87,1 % (n = 85) | 40,0 % (n = 15) |
| FD003 | 0 | lightgbm_sans_origine | 81,0 % | 37,0 | 85,9 % (n = 85) | 53,3 % (n = 15) |
| FD003 | 100 | xgboost_sans_origine | 88,3 % | 34,4 | 94,4 % (n = 54) | 33,3 % (n = 6) |
| FD003 | 100 | lightgbm_sans_origine | 86,7 % | 35,4 | 92,6 % (n = 54) | 33,3 % (n = 6) |
| FD004 | 0 | xgboost_sans_origine | 66,5 % | 42,4 | 86,2 % (n = 181) | 13,4 % (n = 67) |
| FD004 | 0 | lightgbm_sans_origine | 65,7 % | 42,6 | 85,1 % (n = 181) | 13,4 % (n = 67) |
| FD004 | 100 | xgboost_sans_origine | 82,8 % | 42,1 | 93,9 % (n = 131) | 10,0 % (n = 20) |
| FD004 | 100 | lightgbm_sans_origine | 80,1 % | 42,4 | 91,6 % (n = 131) | 5,0 % (n = 20) |

Visée : 90 %. La couverture au test est publiée telle quelle, rien n'a été réglé dessus ; la sous-couverture est attendue pour les moteurs dont la vraie RUL dépasse 125 (la cible d'entraînement est plafonnée).

## Choix automatique du sous-jeu : vérification sans toucher au test

Règle (`src.sans_origine.detecter_sous_jeu`) : chaque ligne est rangée dans le régime de vol le plus proche (six centres appris par la préparation du projet sur FD004) ; au moins 2 régimes visités : **FD004** (six régimes, deux modes de panne) ; un seul régime et au moins 10 cycles : **FD003** (un régime, deux modes de panne) ; un seul régime et moins de 10 cycles, ou plus de 10 % de lignes loin de tout régime connu : **ambigu**, FD004 proposé (le plus général).

Modèle de FD003 sur les moteurs d'ENTRAÎNEMENT de FD001 (jamais vus), de FD004 sur ceux de FD002 (les deux choix automatiques), puis le repli « ambigu » : modèle de FD004 sur les moteurs de FD001 et de FD003 (un seul régime). Référence : le modèle du sous-jeu lui-même en validation croisée (hors pli). Toutes les lignes (tous les cycles), cible plafonnée à 125. La colonne « Prédictions » dit d'où viennent les prédictions (`modele_de_X_sur_Y` : le modèle de X appliqué aux moteurs de Y ; `modele_de_Y_hors_pli` : la référence) :

| Moteurs | Modèle | Prédictions | RMSE | MAE | Score NASA | Surestimés > 20 | RMSE si RUL ≤ 30 |
|---|---|---|---|---|---|---|---|
| FD001 | xgboost_sans_origine | modele_de_FD003_sur_FD001 | 12,63 | 9,11 | 55908 | 1403 | 5,00 |
| FD001 | xgboost_sans_origine | modele_de_FD001_hors_pli | 12,54 | 9,02 | 55426 | 1375 | 4,79 |
| FD001 | lightgbm_sans_origine | modele_de_FD003_sur_FD001 | 12,72 | 9,20 | 58358 | 1507 | 5,23 |
| FD001 | lightgbm_sans_origine | modele_de_FD001_hors_pli | 12,48 | 8,96 | 56315 | 1415 | 4,70 |
| FD002 | xgboost_sans_origine | modele_de_FD004_sur_FD002 | 15,02 | 10,70 | 290496 | 6139 | 6,33 |
| FD002 | xgboost_sans_origine | modele_de_FD002_hors_pli | 14,68 | 10,59 | 239542 | 5088 | 5,84 |
| FD002 | lightgbm_sans_origine | modele_de_FD004_sur_FD002 | 15,37 | 10,95 | 312987 | 6357 | 6,56 |
| FD002 | lightgbm_sans_origine | modele_de_FD002_hors_pli | 14,73 | 10,60 | 245613 | 5216 | 5,97 |
| FD001 | xgboost_sans_origine | modele_de_FD004_sur_FD001 | 14,40 | 10,57 | 78651 | 1808 | 5,42 |
| FD001 | lightgbm_sans_origine | modele_de_FD004_sur_FD001 | 14,63 | 10,73 | 85445 | 1921 | 5,93 |
| FD003 | xgboost_sans_origine | modele_de_FD004_sur_FD003 | 12,42 | 8,49 | 68231 | 1706 | 6,92 |
| FD003 | xgboost_sans_origine | modele_de_FD003_hors_pli | 11,50 | 7,59 | 56579 | 1310 | 4,75 |
| FD003 | lightgbm_sans_origine | modele_de_FD004_sur_FD003 | 12,59 | 8,57 | 71112 | 1720 | 6,37 |
| FD003 | lightgbm_sans_origine | modele_de_FD003_hors_pli | 11,62 | 7,67 | 58257 | 1397 | 5,02 |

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

| Fichier | Taille |
|---|---|
| `/private/tmp/claude-501/s/933240140759/scratchpad/boucle/t8_modeles_regen/FD001__xgboost_sans_origine.joblib` | 0,18 Mo |
| `/private/tmp/claude-501/s/933240140759/scratchpad/boucle/t8_modeles_regen/FD001__lightgbm_sans_origine.joblib` | 0,17 Mo |
| `/private/tmp/claude-501/s/933240140759/scratchpad/boucle/t8_modeles_regen/FD002__xgboost_sans_origine.joblib` | 0,22 Mo |
| `/private/tmp/claude-501/s/933240140759/scratchpad/boucle/t8_modeles_regen/FD002__lightgbm_sans_origine.joblib` | 0,21 Mo |
| `/private/tmp/claude-501/s/933240140759/scratchpad/boucle/t8_modeles_regen/FD003__xgboost_sans_origine.joblib` | 0,18 Mo |
| `/private/tmp/claude-501/s/933240140759/scratchpad/boucle/t8_modeles_regen/FD003__lightgbm_sans_origine.joblib` | 0,17 Mo |
| `/private/tmp/claude-501/s/933240140759/scratchpad/boucle/t8_modeles_regen/FD004__xgboost_sans_origine.joblib` | 0,22 Mo |
| `/private/tmp/claude-501/s/933240140759/scratchpad/boucle/t8_modeles_regen/FD004__lightgbm_sans_origine.joblib` | 0,22 Mo |

## Limites et ce qui n'est pas fait

- Un suivi de moins de W + 4 cycles donne des fenêtres incomplètes ; `predire_sans_origine` l'écrit dans `avertissements`. À l'entraînement les fenêtres incomplètes n'existent qu'en début de vie : un moteur déjà usé observé depuis 3 cycles est hors de ce que le modèle a vu. Le test à K > 0 ne couvre que les suivis d'au moins 30 cycles.
- Aucun réseau (LSTM, CNN 1D) sans origine ; pas d'optimisation d'hyperparamètres ; pas de courbe d'apprentissage ni de validation ; pas de classifieur d'alerte dédié.
- W = 30, le plus grand candidat, est retenu dans les sous-jeux où l'ablation le préfère : un W plus grand n'a pas été essayé (la grille s'arrêtait à 30), le gain pourrait continuer.
- À K = 0 le sans origine perd face aux modèles actuels (voir le tableau « Ce que le sans origine perd ») : c'est le prix de ne pas connaître l'état neuf. La couverture de l'intervalle au test est inférieure à 90 % dans plusieurs sous-jeux (surtout quand la vraie RUL dépasse 125).
- Le choix de W et des familles est fait avec XGBoost seul puis appliqué à LightGBM ; il est fait sous-jeu par sous-jeu, une seule fois, W avant les familles.
- Les modèles XGBoost peuvent donner des chiffres légèrement différents selon la machine et le nombre de coeurs (sous-échantillonnage ; voir le commentaire de `configuration_version_retenue` dans `scripts/generer_predictions_arbres.py`).
