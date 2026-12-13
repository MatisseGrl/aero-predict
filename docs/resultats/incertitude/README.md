# Incertitude des chiffres de test (bootstrap sur les moteurs)

Fichier genere par `scripts/mesurer_incertitude.py`, ne pas modifier a la main.

- Date : 2026-12-08 21:56
- Version : df06701
- Plateforme : Darwin arm64, numpy 2.5.3, xgboost 3.4.1
- XGBoost depend de la plateforme (ADR-0011) : sa valeur ponctuelle est celle du fichier de contrat de CETTE machine, elle peut differer du chiffre publie ailleurs.
- Graine : 42, tirages : 2000
- Methode : Bootstrap sur les MOTEURS (pas sur les cycles) : a chaque tirage, autant de moteurs que dans le jeu de test sont tires avec remise, les metriques sont recalculees avec les fonctions de src/evaluation.py, et l'intervalle a 95 % est la methode des percentiles (2,5 % et 97,5 %). La comparaison de deux modeles est APPARIEE : memes moteurs tires pour les deux, intervalle de la difference (A moins B) ; une difference negative veut dire que A fait mieux.
- Statut : mesure sur le jeu de test officiel, faite une fois ; rien n'est choisi d'apres (EX-10).
- Donnees brutes : `incertitude_FD00X_brut.csv` (une ligne par moteur et par modele).

## FD001

Chaque case : valeur ponctuelle [intervalle a 95 %].

| Modele | Moteurs | RMSE | Score NASA | Surestimes > 20 cycles | Alertes manquees |
|---|---|---|---|---|---|
| Référence naïve (moyenne) | 100 | 43.07 [38.72 ; 47.51] | 33629 [21061 ; 48273] | 41 [32 ; 51] | 25 [17 ; 34] |
| Random Forest | 100 | 13.14 [10.90 ; 15.27] | 243 [155 ; 365] | 3 [0 ; 7] | 4 [1 ; 8] |
| XGBoost | 100 | 12.78 [10.61 ; 14.97] | 233 [149 ; 349] | 2 [0 ; 5] | 5 [1 ; 10] |
| LightGBM | 100 | 12.76 [10.62 ; 14.91] | 235 [150 ; 359] | 3 [0 ; 7] | 4 [1 ; 8] |
| LSTM (5 réseaux) | 100 | 11.16 [9.06 ; 13.47] | 227 [114 ; 421] | 4 [1 ; 8] | 0 [0 ; 0] |
| LSTM (1 réseau) | 100 | 11.46 [9.30 ; 13.71] | 213 [119 ; 376] | 1 [0 ; 3] | 0 [0 ; 0] |
| CNN 1D | 100 | 11.68 [9.77 ; 13.64] | 189 [134 ; 259] | 4 [1 ; 8] | 0 [0 ; 0] |

Comparaisons appariees (A moins B ; negatif = A meilleur) :

| A contre B | Difference de RMSE [95 %] | A meilleur (RMSE) | Difference de score NASA [95 %] | A meilleur (score) |
|---|---|---|---|---|
| LSTM (5 réseaux) contre XGBoost | -1.62 [-3.47 ; +0.15] | 96.6 % des tirages | -5 [-81 ; +105] | 55.4 % des tirages |
| LSTM (5 réseaux) contre LightGBM | -1.61 [-3.53 ; +0.25] | 95.8 % des tirages | -7 [-84 ; +94] | 57.6 % des tirages |
| LSTM (5 réseaux) contre LSTM (1 réseau) | -0.30 [-1.01 ; +0.36] | 80.8 % des tirages | +14 [-18 ; +59] | 25.2 % des tirages |

## FD002

Chaque case : valeur ponctuelle [intervalle a 95 %].

| Modele | Moteurs | RMSE | Score NASA | Surestimes > 20 cycles | Alertes manquees |
|---|---|---|---|---|---|
| Référence naïve (moyenne) | 259 | 54.08 [50.72 ; 57.24] | 153229 [124422 ; 183521] | 106 [91 ; 122] | 61 [49 ; 74] |
| Random Forest | 259 | 23.90 [20.70 ; 26.89] | 4326 [2737 ; 6112] | 13 [7 ; 20] | 0 [0 ; 0] |
| XGBoost | 259 | 23.60 [20.45 ; 26.59] | 4395 [2673 ; 6403] | 15 [8 ; 23] | 1 [0 ; 3] |
| LightGBM | 259 | 23.73 [20.55 ; 26.79] | 4600 [2801 ; 6749] | 15 [8 ; 23] | 0 [0 ; 0] |
| LSTM (5 réseaux) | 259 | 22.38 [19.36 ; 25.19] | 3433 [2228 ; 4802] | 17 [10 ; 25] | 0 [0 ; 0] |
| LSTM (1 réseau) | 259 | 23.86 [20.65 ; 26.87] | 4661 [2843 ; 6715] | 11 [5 ; 18] | 2 [0 ; 5] |
| CNN 1D | 259 | 23.89 [20.74 ; 26.85] | 4437 [2797 ; 6311] | 12 [6 ; 19] | 0 [0 ; 0] |

Comparaisons appariees (A moins B ; negatif = A meilleur) :

| A contre B | Difference de RMSE [95 %] | A meilleur (RMSE) | Difference de score NASA [95 %] | A meilleur (score) |
|---|---|---|---|---|
| LSTM (5 réseaux) contre XGBoost | -1.22 [-2.02 ; -0.44] | 99.9 % des tirages | -962 [-1973 ; -111] | 98.9 % des tirages |
| LSTM (5 réseaux) contre LightGBM | -1.36 [-2.18 ; -0.51] | 100.0 % des tirages | -1168 [-2359 ; -218] | 99.6 % des tirages |
| LSTM (5 réseaux) contre LSTM (1 réseau) | -1.48 [-1.91 ; -1.00] | 100.0 % des tirages | -1228 [-2047 ; -546] | 100.0 % des tirages |

## FD003

Chaque case : valeur ponctuelle [intervalle a 95 %].

| Modele | Moteurs | RMSE | Score NASA | Surestimes > 20 cycles | Alertes manquees |
|---|---|---|---|---|---|
| Référence naïve (moyenne) | 100 | 45.07 [40.19 ; 49.46] | 57950 [33800 ; 84251] | 49 [39 ; 58] | 20 [13 ; 28] |
| Random Forest | 100 | 12.34 [10.16 ; 14.56] | 256 [143 ; 416] | 6 [2 ; 11] | 2 [0 ; 5] |
| XGBoost | 100 | 11.78 [9.57 ; 13.92] | 246 [125 ; 420] | 6 [2 ; 11] | 3 [0 ; 7] |
| LightGBM | 100 | 12.14 [10.00 ; 14.30] | 256 [139 ; 426] | 4 [1 ; 8] | 3 [0 ; 7] |
| LSTM (5 réseaux) | 100 | 13.30 [10.91 ; 15.72] | 354 [201 ; 548] | 12 [6 ; 19] | 1 [0 ; 3] |
| LSTM (1 réseau) | 100 | 13.37 [10.96 ; 15.80] | 360 [201 ; 563] | 11 [5 ; 18] | 1 [0 ; 3] |
| CNN 1D | 100 | 11.92 [9.61 ; 14.32] | 266 [134 ; 448] | 7 [2 ; 12] | 0 [0 ; 0] |

Comparaisons appariees (A moins B ; negatif = A meilleur) :

| A contre B | Difference de RMSE [95 %] | A meilleur (RMSE) | Difference de score NASA [95 %] | A meilleur (score) |
|---|---|---|---|---|
| LSTM (5 réseaux) contre XGBoost | +1.51 [-0.55 ; +3.77] | 7.6 % des tirages | +108 [-40 ; +283] | 7.2 % des tirages |
| LSTM (5 réseaux) contre LightGBM | +1.16 [-0.84 ; +3.29] | 13.5 % des tirages | +97 [-39 ; +267] | 8.2 % des tirages |
| LSTM (5 réseaux) contre LSTM (1 réseau) | -0.07 [-0.33 ; +0.20] | 72.8 % des tirages | -7 [-23 ; +9] | 80.5 % des tirages |

## FD004

Chaque case : valeur ponctuelle [intervalle a 95 %].

| Modele | Moteurs | RMSE | Score NASA | Surestimes > 20 cycles | Alertes manquees |
|---|---|---|---|---|---|
| Référence naïve (moyenne) | 248 | 54.90 [51.81 ; 58.01] | 189683 [148791 ; 233491] | 101 [85 ; 116] | 53 [40 ; 66] |
| Random Forest | 248 | 25.18 [22.47 ; 27.88] | 3857 [2773 ; 5084] | 18 [10 ; 26] | 6 [2 ; 11] |
| XGBoost | 248 | 24.67 [21.95 ; 27.36] | 3715 [2643 ; 4918] | 21 [13 ; 30] | 3 [0 ; 7] |
| LightGBM | 248 | 24.82 [22.08 ; 27.50] | 3763 [2697 ; 5008] | 18 [10 ; 26] | 6 [2 ; 11] |
| LSTM (5 réseaux) | 248 | 23.75 [20.96 ; 26.53] | 3529 [2420 ; 4824] | 10 [4 ; 17] | 5 [1 ; 9] |
| LSTM (1 réseau) | 248 | 23.03 [20.43 ; 25.53] | 2991 [2136 ; 4001] | 20 [12 ; 29] | 7 [2 ; 13] |
| CNN 1D | 248 | 26.83 [23.89 ; 29.80] | 5288 [3465 ; 7404] | 11 [5 ; 17] | 2 [0 ; 5] |

Comparaisons appariees (A moins B ; negatif = A meilleur) :

| A contre B | Difference de RMSE [95 %] | A meilleur (RMSE) | Difference de score NASA [95 %] | A meilleur (score) |
|---|---|---|---|---|
| LSTM (5 réseaux) contre XGBoost | -0.92 [-1.72 ; -0.21] | 99.4 % des tirages | -186 [-604 ; +241] | 80.3 % des tirages |
| LSTM (5 réseaux) contre LightGBM | -1.07 [-1.88 ; -0.32] | 99.9 % des tirages | -234 [-618 ; +185] | 86.8 % des tirages |
| LSTM (5 réseaux) contre LSTM (1 réseau) | +0.72 [+0.05 ; +1.37] | 1.7 % des tirages | +538 [+131 ; +1004] | 0.3 % des tirages |

## Limites

- Le bootstrap mesure la dispersion due au choix des moteurs du jeu de test, PAS celle de l'entrainement (graines, reglages).
- Un intervalle de difference qui contient 0 veut dire que l'ecart observe ne se distingue pas du bruit d'echantillonnage de ce jeu de test ; il ne prouve pas que les deux modeles sont equivalents.
- Les seuils (20 cycles de surestimation, 30 cycles d'alerte) sont ceux du depot, le seuil d'alerte est une hypothese de travail de l'equipe.
- Sur de petits nombres (surestimes, alertes manquees), l'intervalle bootstrap est grossier : peu de valeurs possibles.
- Quand aucun cas n'est observe, le bootstrap donne [0 ; 0] : cela ne veut PAS dire risque nul. Avec n moteurs et aucun cas, la regle de trois donne une borne haute d'environ 3/n de la flotte (3 % pour 100 moteurs).
