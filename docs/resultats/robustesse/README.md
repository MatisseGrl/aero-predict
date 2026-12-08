# Robustesse et domaine de validité

Fichier GÉNÉRÉ par `scripts/mesurer_robustesse.py` : ne pas le modifier à la main.

**Règle : c'est une mesure, pas un réglage.** Le jeu de test officiel est lu une fois, avec les modèles finaux déjà entraînés et figés. Rien n'a été choisi, réglé ni modifié d'après ces résultats (exigence EX-10 : le jeu de test ne sert jamais à choisir). Les scénarios, les niveaux de bruit, les troncatures et les capteurs perturbés ont été fixés avant la mesure.

- Date : 2026-12-08 ; code mesuré : commit bb3c992.
- Fichiers : [`robustesse.json`](robustesse.json) (valeurs agrégées et conditions), [`robustesse_brut.csv.gz`](robustesse_brut.csv.gz) (une ligne par moteur, scénario et modèle : chaque chiffre ci-dessous s'y recalcule).
- Sous-jeux : FD001, FD002, FD003, FD004 ; modèles : lstm, xgboost_phase3, lightgbm ; durée du calcul : 358 s (machine chargée, pas une référence de vitesse).
- Graine de base du bruit : 20261208 ; chaque tirage combine cette graine, le numéro du moteur, celui du capteur et le niveau k (`numpy.random.default_rng([graine, moteur, capteur, k])`).

## Méthode

Les perturbations (`src/robustesse.py`) s'appliquent aux **mesures brutes** d'un moteur de test. Le moteur perturbé passe ensuite par le **même chemin que la démonstration** (`src.inference.predire_au_cycle` : préparation apprise sur le train, écart à l'état initial calculé sur les cycles observés, fenêtres des réseaux). Aucune préparation n'est réimplémentée. La prédiction est celle du **dernier cycle observé**.

- **Référence** : aucune perturbation. Vérifiée avant tout scénario contre les `metriques_test` publiées (comptes égaux, RMSE / MAE / score NASA à 1e-06 relatif près, comparaison en mémoire contre le JSON en pleine précision) : sous-jeux mesurés FD001, FD002, FD003, FD004, tous les modèles : comptes égaux, écart relatif maximal 4.7e-08 (FD001, lstm, score_nasa).
- **Troncature K** ∈ [10, 25, 50, 100] : les K premiers cycles sont retirés, les cycles restants sont renumérotés à partir de 1 (la préparation de la démonstration l'exige). Le numéro de cycle vu par le modèle est donc celui du suivi, pas l'âge réel, et l'écart à l'état initial se calcule sur les premiers cycles du suivi. Seuls les moteurs qui gardent au moins 30 cycles sont mesurés ; la colonne « réf. mêmes moteurs » est la référence recalculée sur ces moteurs.
- **Bruit** k ∈ [1, 2, 3] : bruit gaussien d'écart-type k × (écart-type du capteur sur le train du sous-jeu, tous régimes confondus), sur un seul capteur à la fois, à tous ses cycles. Rapport entre cet écart-type global et l'écart-type moyen À L'INTÉRIEUR d'un régime (régimes du K-Means du train ; 1 = un seul régime) :

  - FD001 : sensor_11 1.0, sensor_15 1.0, sensor_4 1.0, sensor_6 1.0. Un « k = 1 » vaut donc, en variation intra-régime, k fois ce rapport.
  - FD002 : sensor_11 13.5, sensor_4 15.2, sensor_15 19.3, sensor_10 87.4. Un « k = 1 » vaut donc, en variation intra-régime, k fois ce rapport.
  - FD003 : sensor_11 1.0, sensor_4 1.0, sensor_17 1.0, sensor_10 1.0. Un « k = 1 » vaut donc, en variation intra-régime, k fois ce rapport.
  - FD004 : sensor_11 11.6, sensor_4 13.5, sensor_17 17.1, sensor_13 590.9. Un « k = 1 » vaut donc, en variation intra-régime, k fois ce rapport.

- **Capteur figé** : le capteur garde sa valeur du cycle n − 30 jusqu'à la fin (les 30 derniers cycles sont figés ; un moteur de 30 cycles ou moins est figé dès le cycle 1). La valeur gardée est une valeur réellement mesurée, mais elle ne vaut que pour le régime du cycle de gel :

  - FD001 : 0 cycles figés sur 3000 (0.0 %) appartiennent à un autre régime de vol que le cycle de gel (régime lu avec le K-Means du train, sans le refaire) ; la valeur figée est alors incohérente avec le régime courant. Le scénario n'a donc pas la même portée dans un sous-jeu à un régime et dans un sous-jeu à six régimes.
  - FD002 : 6361 cycles figés sur 7733 (82.3 %) appartiennent à un autre régime de vol que le cycle de gel (régime lu avec le K-Means du train, sans le refaire) ; la valeur figée est alors incohérente avec le régime courant. Le scénario n'a donc pas la même portée dans un sous-jeu à un régime et dans un sous-jeu à six régimes.
  - FD003 : 0 cycles figés sur 3000 (0.0 %) appartiennent à un autre régime de vol que le cycle de gel (régime lu avec le K-Means du train, sans le refaire) ; la valeur figée est alors incohérente avec le régime courant. Le scénario n'a donc pas la même portée dans un sous-jeu à un régime et dans un sous-jeu à six régimes.
  - FD004 : 6057 cycles figés sur 7359 (82.3 %) appartiennent à un autre régime de vol que le cycle de gel (régime lu avec le K-Means du train, sans le refaire) ; la valeur figée est alors incohérente avec le régime courant. Le scénario n'a donc pas la même portée dans un sous-jeu à un régime et dans un sous-jeu à six régimes.

- **Capteurs perturbés** : les 3 plus influents et le moins influent d'après l'importance native du XGBoost final (`feature_importances_`, lue dans le modèle entraîné sur le train, sans le jeu de test), additionnée par capteur :

  - FD001 : influents sensor_11, sensor_15, sensor_4 ; peu influent sensor_6.
  - FD002 : influents sensor_11, sensor_4, sensor_15 ; peu influent sensor_10.
  - FD003 : influents sensor_11, sensor_4, sensor_17 ; peu influent sensor_10.
  - FD004 : influents sensor_11, sensor_4, sensor_17 ; peu influent sensor_13.

Colonnes : RMSE, score NASA (somme des pénalités, plus petit = mieux) et alertes manquées (vraie RUL ≤ 30 cycles, prédite au-dessus ; seuil par défaut du dépôt) au dernier cycle ; Δ = scénario − référence sur les mêmes moteurs ; |Δ prédiction| = écart absolu moyen entre la prédiction perturbée et la prédiction de référence du même moteur.

## Moteurs que la démonstration refuserait à l'import

Chaque moteur perturbé est aussi passé par le contrôle d'import de la démonstration (`src.inference.lire_fichier_mesures`, appelé tel quel : plage d'entraînement du sous-jeu élargie de 50 %, cycles consécutifs, régimes). Un moteur refusé reste mesuré dans les tableaux ci-dessous (colonnes RMSE, score NASA...), mais l'application ne le prédirait pas : la colonne « RMSE acceptés » ne porte que sur les moteurs que l'application accepterait. Ce décompte ne dépend pas du modèle.

### FD001 : moteurs refusés / moteurs mesurés

| Scénario | Refusés | Mesurés |
|---|---|---|
| reference | 0 | 100 |
| troncature_K10 | 0 | 96 |
| troncature_K25 | 0 | 90 |
| troncature_K50 | 0 | 77 |
| troncature_K100 | 0 | 56 |
| bruit_k1_sensor_11 | 0 | 100 |
| bruit_k1_sensor_15 | 0 | 100 |
| bruit_k1_sensor_4 | 0 | 100 |
| bruit_k1_sensor_6 | 3 | 100 |
| bruit_k2_sensor_11 | 54 | 100 |
| bruit_k2_sensor_15 | 20 | 100 |
| bruit_k2_sensor_4 | 30 | 100 |
| bruit_k2_sensor_6 | 96 | 100 |
| bruit_k3_sensor_11 | 99 | 100 |
| bruit_k3_sensor_15 | 98 | 100 |
| bruit_k3_sensor_4 | 97 | 100 |
| bruit_k3_sensor_6 | 100 | 100 |
| fige_30_sensor_11 | 0 | 100 |
| fige_30_sensor_15 | 0 | 100 |
| fige_30_sensor_4 | 0 | 100 |
| fige_30_sensor_6 | 0 | 100 |

### FD002 : moteurs refusés / moteurs mesurés

| Scénario | Refusés | Mesurés |
|---|---|---|
| reference | 0 | 259 |
| troncature_K10 | 0 | 247 |
| troncature_K25 | 0 | 229 |
| troncature_K50 | 0 | 188 |
| troncature_K100 | 0 | 134 |
| bruit_k1_sensor_11 | 120 | 259 |
| bruit_k1_sensor_4 | 177 | 259 |
| bruit_k1_sensor_15 | 163 | 259 |
| bruit_k1_sensor_10 | 240 | 259 |
| bruit_k2_sensor_11 | 258 | 259 |
| bruit_k2_sensor_4 | 259 | 259 |
| bruit_k2_sensor_15 | 259 | 259 |
| bruit_k2_sensor_10 | 259 | 259 |
| bruit_k3_sensor_11 | 259 | 259 |
| bruit_k3_sensor_4 | 259 | 259 |
| bruit_k3_sensor_15 | 259 | 259 |
| bruit_k3_sensor_10 | 259 | 259 |
| fige_30_sensor_11 | 0 | 259 |
| fige_30_sensor_4 | 0 | 259 |
| fige_30_sensor_15 | 0 | 259 |
| fige_30_sensor_10 | 0 | 259 |

### FD003 : moteurs refusés / moteurs mesurés

| Scénario | Refusés | Mesurés |
|---|---|---|
| reference | 0 | 100 |
| troncature_K10 | 0 | 99 |
| troncature_K25 | 0 | 96 |
| troncature_K50 | 0 | 86 |
| troncature_K100 | 0 | 60 |
| bruit_k1_sensor_11 | 0 | 100 |
| bruit_k1_sensor_4 | 0 | 100 |
| bruit_k1_sensor_17 | 0 | 100 |
| bruit_k1_sensor_10 | 0 | 100 |
| bruit_k2_sensor_11 | 67 | 100 |
| bruit_k2_sensor_4 | 37 | 100 |
| bruit_k2_sensor_17 | 61 | 100 |
| bruit_k2_sensor_10 | 4 | 100 |
| bruit_k3_sensor_11 | 99 | 100 |
| bruit_k3_sensor_4 | 99 | 100 |
| bruit_k3_sensor_17 | 100 | 100 |
| bruit_k3_sensor_10 | 73 | 100 |
| fige_30_sensor_11 | 0 | 100 |
| fige_30_sensor_4 | 0 | 100 |
| fige_30_sensor_17 | 0 | 100 |
| fige_30_sensor_10 | 0 | 100 |

### FD004 : moteurs refusés / moteurs mesurés

| Scénario | Refusés | Mesurés |
|---|---|---|
| reference | 0 | 248 |
| troncature_K10 | 0 | 232 |
| troncature_K25 | 0 | 225 |
| troncature_K50 | 0 | 206 |
| troncature_K100 | 0 | 151 |
| bruit_k1_sensor_11 | 125 | 248 |
| bruit_k1_sensor_4 | 182 | 248 |
| bruit_k1_sensor_17 | 169 | 248 |
| bruit_k1_sensor_13 | 247 | 248 |
| bruit_k2_sensor_11 | 246 | 248 |
| bruit_k2_sensor_4 | 246 | 248 |
| bruit_k2_sensor_17 | 247 | 248 |
| bruit_k2_sensor_13 | 248 | 248 |
| bruit_k3_sensor_11 | 248 | 248 |
| bruit_k3_sensor_4 | 248 | 248 |
| bruit_k3_sensor_17 | 248 | 248 |
| bruit_k3_sensor_13 | 248 | 248 |
| fige_30_sensor_11 | 0 | 248 |
| fige_30_sensor_4 | 0 | 248 |
| fige_30_sensor_17 | 0 | 248 |
| fige_30_sensor_13 | 0 | 248 |

## Résultats

### FD001 — lstm

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 100 | 0 | 11.16 | 11.16 | 0.00 | 11.16 → 11.16 (100) | 227.2 | 227.2 | 0 → 0 | 0.00 |
| troncature_K10 | 96 | 0 | 11.10 | 11.60 | 0.50 | 11.10 → 11.60 (96) | 219.0 | 222.1 | 0 → 0 | 3.15 |
| troncature_K25 | 90 | 0 | 10.81 | 12.12 | 1.31 | 10.81 → 12.12 (90) | 201.7 | 226.3 | 0 → 0 | 6.71 |
| troncature_K50 | 77 | 0 | 8.90 | 15.54 | 6.64 | 8.90 → 15.54 (77) | 84.5 | 231.0 | 0 → 0 | 11.42 |
| troncature_K100 | 56 | 0 | 6.09 | 18.04 | 11.95 | 6.09 → 18.04 (56) | 34.9 | 330.2 | 0 → 2 | 12.41 |
| bruit_k1_sensor_11 | 100 | 0 | 11.16 | 11.69 | 0.54 | 11.16 → 11.69 (100) | 227.2 | 256.1 | 0 → 1 | 3.05 |
| bruit_k1_sensor_15 | 100 | 0 | 11.16 | 11.34 | 0.18 | 11.16 → 11.34 (100) | 227.2 | 228.1 | 0 → 2 | 1.54 |
| bruit_k1_sensor_4 | 100 | 0 | 11.16 | 11.62 | 0.46 | 11.16 → 11.62 (100) | 227.2 | 261.7 | 0 → 0 | 1.95 |
| bruit_k1_sensor_6 | 100 | 3 | 11.16 | 11.26 | 0.11 | 11.31 → 11.42 (97) | 227.2 | 233.6 | 0 → 0 | 0.42 |
| bruit_k2_sensor_11 | 100 | 54 | 11.16 | 13.06 | 1.90 | 11.62 → 12.85 (46) | 227.2 | 327.2 | 0 → 0 | 5.55 |
| bruit_k2_sensor_15 | 100 | 20 | 11.16 | 12.71 | 1.56 | 11.02 → 12.82 (80) | 227.2 | 280.3 | 0 → 1 | 3.17 |
| bruit_k2_sensor_4 | 100 | 30 | 11.16 | 13.83 | 2.68 | 12.15 → 14.02 (70) | 227.2 | 283.8 | 0 → 2 | 5.23 |
| bruit_k2_sensor_6 | 100 | 96 | 11.16 | 11.06 | -0.09 | 14.50 → 14.52 (4) | 227.2 | 225.9 | 0 → 0 | 0.71 |
| bruit_k3_sensor_11 | 100 | 99 | 11.16 | 13.31 | 2.15 | 15.02 → 28.94 (1) | 227.2 | 283.0 | 0 → 1 | 7.03 |
| bruit_k3_sensor_15 | 100 | 98 | 11.16 | 13.22 | 2.06 | 13.23 → 13.94 (2) | 227.2 | 338.8 | 0 → 2 | 5.01 |
| bruit_k3_sensor_4 | 100 | 97 | 11.16 | 14.99 | 3.84 | 18.78 → 25.10 (3) | 227.2 | 382.3 | 0 → 1 | 7.19 |
| bruit_k3_sensor_6 | 100 | 100 | 11.16 | 11.11 | -0.05 | nan → nan (0) | 227.2 | 234.8 | 0 → 1 | 1.02 |
| fige_30_sensor_11 | 100 | 0 | 11.16 | 14.25 | 3.10 | 11.16 → 14.25 (100) | 227.2 | 321.2 | 0 → 2 | 5.27 |
| fige_30_sensor_15 | 100 | 0 | 11.16 | 11.58 | 0.43 | 11.16 → 11.58 (100) | 227.2 | 245.4 | 0 → 3 | 2.39 |
| fige_30_sensor_4 | 100 | 0 | 11.16 | 11.60 | 0.45 | 11.16 → 11.60 (100) | 227.2 | 263.5 | 0 → 5 | 3.75 |
| fige_30_sensor_6 | 100 | 0 | 11.16 | 11.16 | 0.00 | 11.16 → 11.16 (100) | 227.2 | 222.6 | 0 → 0 | 0.16 |

### FD001 — xgboost_phase3

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 100 | 0 | 12.78 | 12.78 | 0.00 | 12.78 → 12.78 (100) | 232.5 | 232.5 | 5 → 5 | 0.00 |
| troncature_K10 | 96 | 0 | 12.84 | 12.55 | -0.28 | 12.84 → 12.55 (96) | 225.3 | 211.8 | 5 → 3 | 3.55 |
| troncature_K25 | 90 | 0 | 12.34 | 13.44 | 1.10 | 12.34 → 13.44 (90) | 196.0 | 235.0 | 5 → 1 | 6.05 |
| troncature_K50 | 77 | 0 | 11.85 | 15.76 | 3.91 | 11.85 → 15.76 (77) | 130.5 | 317.9 | 5 → 0 | 10.07 |
| troncature_K100 | 56 | 0 | 9.55 | 19.98 | 10.42 | 9.55 → 19.98 (56) | 67.0 | 521.4 | 4 → 3 | 13.55 |
| bruit_k1_sensor_11 | 100 | 0 | 12.78 | 13.26 | 0.48 | 12.78 → 13.26 (100) | 232.5 | 247.9 | 5 → 6 | 3.07 |
| bruit_k1_sensor_15 | 100 | 0 | 12.78 | 13.23 | 0.45 | 12.78 → 13.23 (100) | 232.5 | 236.3 | 5 → 5 | 2.45 |
| bruit_k1_sensor_4 | 100 | 0 | 12.78 | 12.85 | 0.07 | 12.78 → 12.85 (100) | 232.5 | 233.6 | 5 → 5 | 2.66 |
| bruit_k1_sensor_6 | 100 | 3 | 12.78 | 12.58 | -0.20 | 12.94 → 12.76 (97) | 232.5 | 229.7 | 5 → 5 | 1.15 |
| bruit_k2_sensor_11 | 100 | 54 | 12.78 | 15.13 | 2.35 | 13.41 → 15.72 (46) | 232.5 | 318.9 | 5 → 8 | 4.84 |
| bruit_k2_sensor_15 | 100 | 20 | 12.78 | 13.72 | 0.94 | 12.73 → 13.74 (80) | 232.5 | 258.6 | 5 → 5 | 3.50 |
| bruit_k2_sensor_4 | 100 | 30 | 12.78 | 13.86 | 1.09 | 13.45 → 13.53 (70) | 232.5 | 259.3 | 5 → 5 | 3.92 |
| bruit_k2_sensor_6 | 100 | 96 | 12.78 | 12.27 | -0.51 | 17.47 → 18.06 (4) | 232.5 | 213.8 | 5 → 5 | 1.62 |
| bruit_k3_sensor_11 | 100 | 99 | 12.78 | 15.03 | 2.25 | 24.62 → 24.76 (1) | 232.5 | 304.4 | 5 → 6 | 5.20 |
| bruit_k3_sensor_15 | 100 | 98 | 12.78 | 13.11 | 0.33 | 9.77 → 11.49 (2) | 232.5 | 253.0 | 5 → 9 | 4.16 |
| bruit_k3_sensor_4 | 100 | 97 | 12.78 | 14.35 | 1.57 | 5.16 → 4.35 (3) | 232.5 | 264.1 | 5 → 6 | 5.78 |
| bruit_k3_sensor_6 | 100 | 100 | 12.78 | 12.45 | -0.33 | nan → nan (0) | 232.5 | 226.2 | 5 → 5 | 1.54 |
| fige_30_sensor_11 | 100 | 0 | 12.78 | 14.60 | 1.82 | 12.78 → 14.60 (100) | 232.5 | 294.3 | 5 → 7 | 4.88 |
| fige_30_sensor_15 | 100 | 0 | 12.78 | 12.26 | -0.52 | 12.78 → 12.26 (100) | 232.5 | 218.1 | 5 → 7 | 3.87 |
| fige_30_sensor_4 | 100 | 0 | 12.78 | 13.58 | 0.80 | 12.78 → 13.58 (100) | 232.5 | 285.8 | 5 → 12 | 4.73 |
| fige_30_sensor_6 | 100 | 0 | 12.78 | 12.86 | 0.08 | 12.78 → 12.86 (100) | 232.5 | 235.7 | 5 → 5 | 0.19 |

### FD001 — lightgbm

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 100 | 0 | 12.76 | 12.76 | 0.00 | 12.76 → 12.76 (100) | 234.6 | 234.6 | 4 → 4 | 0.00 |
| troncature_K10 | 96 | 0 | 12.82 | 12.69 | -0.13 | 12.82 → 12.69 (96) | 227.8 | 221.1 | 4 → 1 | 3.41 |
| troncature_K25 | 90 | 0 | 12.41 | 13.21 | 0.80 | 12.41 → 13.21 (90) | 199.9 | 224.5 | 4 → 0 | 5.54 |
| troncature_K50 | 77 | 0 | 12.04 | 15.70 | 3.66 | 12.04 → 15.70 (77) | 135.0 | 282.1 | 4 → 0 | 9.52 |
| troncature_K100 | 56 | 0 | 10.25 | 20.42 | 10.17 | 10.25 → 20.42 (56) | 75.6 | 574.1 | 4 → 3 | 14.26 |
| bruit_k1_sensor_11 | 100 | 0 | 12.76 | 12.88 | 0.12 | 12.76 → 12.88 (100) | 234.6 | 237.2 | 4 → 5 | 3.20 |
| bruit_k1_sensor_15 | 100 | 0 | 12.76 | 12.85 | 0.09 | 12.76 → 12.85 (100) | 234.6 | 218.3 | 4 → 4 | 2.54 |
| bruit_k1_sensor_4 | 100 | 0 | 12.76 | 12.90 | 0.14 | 12.76 → 12.90 (100) | 234.6 | 236.5 | 4 → 3 | 2.80 |
| bruit_k1_sensor_6 | 100 | 3 | 12.76 | 12.71 | -0.05 | 12.94 → 12.89 (97) | 234.6 | 235.0 | 4 → 4 | 0.61 |
| bruit_k2_sensor_11 | 100 | 54 | 12.76 | 14.99 | 2.23 | 13.49 → 15.09 (46) | 234.6 | 317.3 | 4 → 8 | 5.45 |
| bruit_k2_sensor_15 | 100 | 20 | 12.76 | 14.00 | 1.24 | 12.59 → 13.88 (80) | 234.6 | 271.2 | 4 → 5 | 3.82 |
| bruit_k2_sensor_4 | 100 | 30 | 12.76 | 14.41 | 1.65 | 13.21 → 13.79 (70) | 234.6 | 283.6 | 4 → 4 | 3.90 |
| bruit_k2_sensor_6 | 100 | 96 | 12.76 | 12.17 | -0.59 | 16.59 → 16.74 (4) | 234.6 | 214.3 | 4 → 4 | 1.26 |
| bruit_k3_sensor_11 | 100 | 99 | 12.76 | 15.59 | 2.82 | 24.52 → 24.51 (1) | 234.6 | 327.5 | 4 → 7 | 6.34 |
| bruit_k3_sensor_15 | 100 | 98 | 12.76 | 12.97 | 0.21 | 9.29 → 13.01 (2) | 234.6 | 247.1 | 4 → 7 | 4.29 |
| bruit_k3_sensor_4 | 100 | 97 | 12.76 | 14.73 | 1.97 | 7.51 → 6.90 (3) | 234.6 | 283.4 | 4 → 6 | 5.98 |
| bruit_k3_sensor_6 | 100 | 100 | 12.76 | 12.62 | -0.15 | nan → nan (0) | 234.6 | 234.5 | 4 → 4 | 1.32 |
| fige_30_sensor_11 | 100 | 0 | 12.76 | 14.29 | 1.53 | 12.76 → 14.29 (100) | 234.6 | 289.7 | 4 → 6 | 4.94 |
| fige_30_sensor_15 | 100 | 0 | 12.76 | 12.30 | -0.46 | 12.76 → 12.30 (100) | 234.6 | 220.9 | 4 → 8 | 3.61 |
| fige_30_sensor_4 | 100 | 0 | 12.76 | 13.66 | 0.90 | 12.76 → 13.66 (100) | 234.6 | 283.1 | 4 → 10 | 4.58 |
| fige_30_sensor_6 | 100 | 0 | 12.76 | 12.84 | 0.08 | 12.76 → 12.84 (100) | 234.6 | 237.6 | 4 → 4 | 0.17 |

### FD002 — lstm

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 259 | 0 | 22.38 | 22.38 | 0.00 | 22.38 → 22.38 (259) | 3432.5 | 3432.5 | 0 → 0 | 0.00 |
| troncature_K10 | 247 | 0 | 22.15 | 22.39 | 0.24 | 22.15 → 22.39 (247) | 3304.0 | 3335.5 | 0 → 0 | 3.48 |
| troncature_K25 | 229 | 0 | 21.52 | 22.48 | 0.96 | 21.52 → 22.48 (229) | 3034.7 | 3436.2 | 0 → 0 | 6.56 |
| troncature_K50 | 188 | 0 | 16.81 | 20.93 | 4.12 | 16.81 → 20.93 (188) | 1499.9 | 2273.7 | 0 → 0 | 10.62 |
| troncature_K100 | 134 | 0 | 8.44 | 30.07 | 21.63 | 8.44 → 30.07 (134) | 146.7 | 30175.1 | 0 → 10 | 20.53 |
| bruit_k1_sensor_11 | 259 | 120 | 22.38 | 54.70 | 32.33 | 24.58 → 56.82 (139) | 3432.5 | 3950272.1 | 0 → 19 | 33.32 |
| bruit_k1_sensor_4 | 259 | 177 | 22.38 | 47.63 | 25.25 | 28.12 → 53.04 (82) | 3432.5 | 270696.0 | 0 → 13 | 27.54 |
| bruit_k1_sensor_15 | 259 | 163 | 22.38 | 51.96 | 29.58 | 26.11 → 57.94 (96) | 3432.5 | 576392.3 | 0 → 22 | 32.62 |
| bruit_k1_sensor_10 | 259 | 240 | 22.38 | 26.68 | 4.30 | 24.04 → 28.71 (19) | 3432.5 | 8716.8 | 0 → 5 | 7.83 |
| bruit_k2_sensor_11 | 259 | 258 | 22.38 | 69.06 | 46.68 | 36.85 → 159.32 (1) | 3432.5 | 5024356.9 | 0 → 29 | 46.44 |
| bruit_k2_sensor_4 | 259 | 259 | 22.38 | 62.95 | 40.57 | nan → nan (0) | 3432.5 | 5615341.1 | 0 → 26 | 41.38 |
| bruit_k2_sensor_15 | 259 | 259 | 22.38 | 63.58 | 41.20 | nan → nan (0) | 3432.5 | 6063449.2 | 0 → 29 | 40.80 |
| bruit_k2_sensor_10 | 259 | 259 | 22.38 | 31.54 | 9.16 | nan → nan (0) | 3432.5 | 13130.9 | 0 → 30 | 14.54 |
| bruit_k3_sensor_11 | 259 | 259 | 22.38 | 67.91 | 45.54 | nan → nan (0) | 3432.5 | 6697270.8 | 0 → 33 | 43.96 |
| bruit_k3_sensor_4 | 259 | 259 | 22.38 | 68.13 | 45.75 | nan → nan (0) | 3432.5 | 5030720.7 | 0 → 32 | 46.25 |
| bruit_k3_sensor_15 | 259 | 259 | 22.38 | 65.66 | 43.29 | nan → nan (0) | 3432.5 | 5940167.2 | 0 → 37 | 44.79 |
| bruit_k3_sensor_10 | 259 | 259 | 22.38 | 34.98 | 12.60 | nan → nan (0) | 3432.5 | 21213.5 | 0 → 44 | 19.58 |
| fige_30_sensor_11 | 259 | 0 | 22.38 | 74.86 | 52.48 | 22.38 → 74.86 (259) | 3432.5 | 7870266.8 | 0 → 31 | 53.25 |
| fige_30_sensor_4 | 259 | 0 | 22.38 | 73.63 | 51.25 | 22.38 → 73.63 (259) | 3432.5 | 7043236.2 | 0 → 33 | 52.24 |
| fige_30_sensor_15 | 259 | 0 | 22.38 | 64.70 | 42.32 | 22.38 → 64.70 (259) | 3432.5 | 4157195.7 | 0 → 25 | 42.29 |
| fige_30_sensor_10 | 259 | 0 | 22.38 | 34.19 | 11.81 | 22.38 → 34.19 (259) | 3432.5 | 21279.7 | 0 → 29 | 16.19 |

### FD002 — xgboost_phase3

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 259 | 0 | 23.60 | 23.60 | 0.00 | 23.60 → 23.60 (259) | 4394.7 | 4394.7 | 1 → 1 | 0.00 |
| troncature_K10 | 247 | 0 | 23.42 | 23.61 | 0.19 | 23.42 → 23.61 (247) | 4262.3 | 4128.3 | 1 → 0 | 3.41 |
| troncature_K25 | 229 | 0 | 22.89 | 23.14 | 0.25 | 22.89 → 23.14 (229) | 3991.7 | 3751.6 | 1 → 0 | 5.82 |
| troncature_K50 | 188 | 0 | 18.68 | 20.75 | 2.07 | 18.68 → 20.75 (188) | 2278.6 | 2114.2 | 1 → 0 | 9.43 |
| troncature_K100 | 134 | 0 | 9.18 | 21.58 | 12.40 | 9.18 → 21.58 (134) | 171.2 | 2277.2 | 1 → 7 | 15.00 |
| bruit_k1_sensor_11 | 259 | 120 | 23.60 | 33.69 | 10.09 | 26.24 → 36.21 (139) | 4394.7 | 26565.0 | 1 → 21 | 15.23 |
| bruit_k1_sensor_4 | 259 | 177 | 23.60 | 27.53 | 3.94 | 30.08 → 33.69 (82) | 4394.7 | 6962.1 | 1 → 20 | 9.61 |
| bruit_k1_sensor_15 | 259 | 163 | 23.60 | 26.30 | 2.70 | 27.52 → 30.69 (96) | 4394.7 | 5194.7 | 1 → 16 | 8.91 |
| bruit_k1_sensor_10 | 259 | 240 | 23.60 | 23.75 | 0.15 | 25.50 → 25.88 (19) | 4394.7 | 4650.8 | 1 → 1 | 1.04 |
| bruit_k2_sensor_11 | 259 | 258 | 23.60 | 34.23 | 10.64 | 37.31 → 64.97 (1) | 4394.7 | 23546.3 | 1 → 30 | 16.93 |
| bruit_k2_sensor_4 | 259 | 259 | 23.60 | 27.79 | 4.19 | nan → nan (0) | 4394.7 | 7887.0 | 1 → 25 | 10.40 |
| bruit_k2_sensor_15 | 259 | 259 | 23.60 | 27.82 | 4.23 | nan → nan (0) | 4394.7 | 10043.1 | 1 → 15 | 9.48 |
| bruit_k2_sensor_10 | 259 | 259 | 23.60 | 23.67 | 0.07 | nan → nan (0) | 4394.7 | 4584.5 | 1 → 1 | 1.05 |
| bruit_k3_sensor_11 | 259 | 259 | 23.60 | 34.14 | 10.55 | nan → nan (0) | 4394.7 | 21741.8 | 1 → 27 | 16.16 |
| bruit_k3_sensor_4 | 259 | 259 | 23.60 | 28.60 | 5.00 | nan → nan (0) | 4394.7 | 8438.9 | 1 → 25 | 10.40 |
| bruit_k3_sensor_15 | 259 | 259 | 23.60 | 27.08 | 3.48 | nan → nan (0) | 4394.7 | 8694.8 | 1 → 17 | 9.33 |
| bruit_k3_sensor_10 | 259 | 259 | 23.60 | 23.75 | 0.16 | nan → nan (0) | 4394.7 | 4525.7 | 1 → 1 | 1.02 |
| fige_30_sensor_11 | 259 | 0 | 23.60 | 34.58 | 10.98 | 23.60 → 34.58 (259) | 4394.7 | 20913.9 | 1 → 26 | 16.35 |
| fige_30_sensor_4 | 259 | 0 | 23.60 | 28.39 | 4.80 | 23.60 → 28.39 (259) | 4394.7 | 6758.2 | 1 → 33 | 10.94 |
| fige_30_sensor_15 | 259 | 0 | 23.60 | 27.87 | 4.28 | 23.60 → 27.87 (259) | 4394.7 | 10226.6 | 1 → 19 | 10.47 |
| fige_30_sensor_10 | 259 | 0 | 23.60 | 23.58 | -0.02 | 23.60 → 23.58 (259) | 4394.7 | 4530.2 | 1 → 1 | 1.03 |

### FD002 — lightgbm

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 259 | 0 | 23.73 | 23.73 | 0.00 | 23.73 → 23.73 (259) | 4600.3 | 4600.3 | 0 → 0 | 0.00 |
| troncature_K10 | 247 | 0 | 23.60 | 23.70 | 0.10 | 23.60 → 23.70 (247) | 4478.1 | 4165.5 | 0 → 0 | 2.98 |
| troncature_K25 | 229 | 0 | 23.13 | 23.21 | 0.08 | 23.13 → 23.21 (229) | 4214.4 | 3804.4 | 0 → 1 | 5.52 |
| troncature_K50 | 188 | 0 | 18.94 | 20.79 | 1.85 | 18.94 → 20.79 (188) | 2460.2 | 2081.6 | 0 → 0 | 9.26 |
| troncature_K100 | 134 | 0 | 9.35 | 20.92 | 11.56 | 9.35 → 20.92 (134) | 175.2 | 1938.8 | 0 → 6 | 14.40 |
| bruit_k1_sensor_11 | 259 | 120 | 23.73 | 34.44 | 10.71 | 26.32 → 37.29 (139) | 4600.3 | 31786.3 | 0 → 21 | 15.98 |
| bruit_k1_sensor_4 | 259 | 177 | 23.73 | 27.90 | 4.17 | 30.27 → 34.83 (82) | 4600.3 | 8119.5 | 0 → 19 | 9.42 |
| bruit_k1_sensor_15 | 259 | 163 | 23.73 | 26.95 | 3.21 | 27.74 → 32.03 (96) | 4600.3 | 6104.4 | 0 → 16 | 9.43 |
| bruit_k1_sensor_10 | 259 | 240 | 23.73 | 23.75 | 0.02 | 25.32 → 25.32 (19) | 4600.3 | 4619.4 | 0 → 0 | 0.29 |
| bruit_k2_sensor_11 | 259 | 258 | 23.73 | 35.11 | 11.38 | 37.59 → 74.04 (1) | 4600.3 | 33088.7 | 0 → 30 | 17.44 |
| bruit_k2_sensor_4 | 259 | 259 | 23.73 | 28.20 | 4.46 | nan → nan (0) | 4600.3 | 8964.0 | 0 → 23 | 10.29 |
| bruit_k2_sensor_15 | 259 | 259 | 23.73 | 28.51 | 4.78 | nan → nan (0) | 4600.3 | 10786.4 | 0 → 17 | 9.93 |
| bruit_k2_sensor_10 | 259 | 259 | 23.73 | 23.73 | -0.01 | nan → nan (0) | 4600.3 | 4604.7 | 0 → 0 | 0.30 |
| bruit_k3_sensor_11 | 259 | 259 | 23.73 | 34.92 | 11.19 | nan → nan (0) | 4600.3 | 29238.8 | 0 → 27 | 16.59 |
| bruit_k3_sensor_4 | 259 | 259 | 23.73 | 29.25 | 5.52 | nan → nan (0) | 4600.3 | 10019.7 | 0 → 25 | 10.41 |
| bruit_k3_sensor_15 | 259 | 259 | 23.73 | 27.72 | 3.98 | nan → nan (0) | 4600.3 | 9371.8 | 0 → 20 | 9.88 |
| bruit_k3_sensor_10 | 259 | 259 | 23.73 | 23.76 | 0.02 | nan → nan (0) | 4600.3 | 4593.9 | 0 → 0 | 0.33 |
| fige_30_sensor_11 | 259 | 0 | 23.73 | 35.20 | 11.47 | 23.73 → 35.20 (259) | 4600.3 | 26538.0 | 0 → 25 | 16.90 |
| fige_30_sensor_4 | 259 | 0 | 23.73 | 28.63 | 4.90 | 23.73 → 28.63 (259) | 4600.3 | 7662.0 | 0 → 34 | 10.79 |
| fige_30_sensor_15 | 259 | 0 | 23.73 | 28.55 | 4.81 | 23.73 → 28.55 (259) | 4600.3 | 11018.6 | 0 → 23 | 10.84 |
| fige_30_sensor_10 | 259 | 0 | 23.73 | 23.72 | -0.01 | 23.73 → 23.72 (259) | 4600.3 | 4606.8 | 0 → 0 | 0.32 |

### FD003 — lstm

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 100 | 0 | 13.30 | 13.30 | 0.00 | 13.30 → 13.30 (100) | 353.9 | 353.9 | 1 → 1 | 0.00 |
| troncature_K10 | 99 | 0 | 13.36 | 12.62 | -0.74 | 13.36 → 12.62 (99) | 353.5 | 289.3 | 1 → 1 | 3.33 |
| troncature_K25 | 96 | 0 | 12.70 | 12.73 | 0.03 | 12.70 → 12.73 (96) | 307.1 | 325.7 | 1 → 0 | 6.82 |
| troncature_K50 | 86 | 0 | 12.26 | 18.15 | 5.89 | 12.26 → 18.15 (86) | 257.0 | 807.7 | 1 → 0 | 12.98 |
| troncature_K100 | 60 | 0 | 9.52 | 26.10 | 16.58 | 9.52 → 26.10 (60) | 94.1 | 5144.4 | 1 → 6 | 17.96 |
| bruit_k1_sensor_11 | 100 | 0 | 13.30 | 14.92 | 1.62 | 13.30 → 14.92 (100) | 353.9 | 744.0 | 1 → 1 | 5.24 |
| bruit_k1_sensor_4 | 100 | 0 | 13.30 | 13.45 | 0.16 | 13.30 → 13.45 (100) | 353.9 | 330.0 | 1 → 1 | 3.82 |
| bruit_k1_sensor_17 | 100 | 0 | 13.30 | 13.36 | 0.06 | 13.30 → 13.36 (100) | 353.9 | 346.4 | 1 → 1 | 1.66 |
| bruit_k1_sensor_10 | 100 | 0 | 13.30 | 13.27 | -0.03 | 13.30 → 13.27 (100) | 353.9 | 347.7 | 1 → 1 | 0.34 |
| bruit_k2_sensor_11 | 100 | 67 | 13.30 | 21.12 | 7.82 | 14.93 → 26.06 (33) | 353.9 | 2206.1 | 1 → 4 | 10.26 |
| bruit_k2_sensor_4 | 100 | 37 | 13.30 | 14.92 | 1.63 | 15.04 → 15.53 (63) | 353.9 | 398.0 | 1 → 1 | 6.57 |
| bruit_k2_sensor_17 | 100 | 61 | 13.30 | 14.43 | 1.13 | 14.98 → 16.27 (39) | 353.9 | 421.5 | 1 → 0 | 3.15 |
| bruit_k2_sensor_10 | 100 | 4 | 13.30 | 13.32 | 0.02 | 13.53 → 13.54 (96) | 353.9 | 354.6 | 1 → 1 | 0.62 |
| bruit_k3_sensor_11 | 100 | 99 | 13.30 | 23.59 | 10.29 | 20.89 → 25.38 (1) | 353.9 | 2152.8 | 1 → 3 | 14.00 |
| bruit_k3_sensor_4 | 100 | 99 | 13.30 | 20.61 | 7.32 | 14.79 → 5.62 (1) | 353.9 | 1412.0 | 1 → 3 | 10.77 |
| bruit_k3_sensor_17 | 100 | 100 | 13.30 | 15.56 | 2.26 | nan → nan (0) | 353.9 | 484.4 | 1 → 1 | 4.80 |
| bruit_k3_sensor_10 | 100 | 73 | 13.30 | 13.48 | 0.18 | 14.32 → 14.12 (27) | 353.9 | 374.1 | 1 → 1 | 0.86 |
| fige_30_sensor_11 | 100 | 0 | 13.30 | 18.17 | 4.87 | 13.30 → 18.17 (100) | 353.9 | 1224.8 | 1 → 5 | 9.17 |
| fige_30_sensor_4 | 100 | 0 | 13.30 | 16.33 | 3.03 | 13.30 → 16.33 (100) | 353.9 | 565.4 | 1 → 4 | 5.97 |
| fige_30_sensor_17 | 100 | 0 | 13.30 | 15.36 | 2.06 | 13.30 → 15.36 (100) | 353.9 | 538.5 | 1 → 4 | 3.65 |
| fige_30_sensor_10 | 100 | 0 | 13.30 | 13.29 | -0.01 | 13.30 → 13.29 (100) | 353.9 | 353.4 | 1 → 1 | 0.12 |

### FD003 — xgboost_phase3

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 100 | 0 | 11.78 | 11.78 | 0.00 | 11.78 → 11.78 (100) | 246.0 | 246.0 | 3 → 3 | 0.00 |
| troncature_K10 | 99 | 0 | 11.84 | 11.90 | 0.07 | 11.84 → 11.90 (99) | 245.6 | 247.2 | 3 → 2 | 2.67 |
| troncature_K25 | 96 | 0 | 11.01 | 12.60 | 1.60 | 11.01 → 12.60 (96) | 196.7 | 232.2 | 3 → 2 | 5.69 |
| troncature_K50 | 86 | 0 | 9.92 | 16.36 | 6.43 | 9.92 → 16.36 (86) | 114.5 | 441.6 | 3 → 0 | 10.17 |
| troncature_K100 | 60 | 0 | 8.85 | 19.75 | 10.90 | 8.85 → 19.75 (60) | 60.4 | 339.7 | 3 → 1 | 14.84 |
| bruit_k1_sensor_11 | 100 | 0 | 11.78 | 14.09 | 2.30 | 11.78 → 14.09 (100) | 246.0 | 333.8 | 3 → 1 | 4.39 |
| bruit_k1_sensor_4 | 100 | 0 | 11.78 | 11.31 | -0.48 | 11.78 → 11.31 (100) | 246.0 | 201.0 | 3 → 2 | 2.34 |
| bruit_k1_sensor_17 | 100 | 0 | 11.78 | 11.80 | 0.02 | 11.78 → 11.80 (100) | 246.0 | 245.0 | 3 → 4 | 1.48 |
| bruit_k1_sensor_10 | 100 | 0 | 11.78 | 11.80 | 0.01 | 11.78 → 11.80 (100) | 246.0 | 248.4 | 3 → 3 | 0.06 |
| bruit_k2_sensor_11 | 100 | 67 | 11.78 | 15.99 | 4.20 | 13.97 → 17.10 (33) | 246.0 | 405.3 | 3 → 7 | 7.07 |
| bruit_k2_sensor_4 | 100 | 37 | 11.78 | 13.96 | 2.18 | 12.28 → 13.44 (63) | 246.0 | 344.3 | 3 → 4 | 4.54 |
| bruit_k2_sensor_17 | 100 | 61 | 11.78 | 13.03 | 1.24 | 13.11 → 14.39 (39) | 246.0 | 298.8 | 3 → 3 | 2.59 |
| bruit_k2_sensor_10 | 100 | 4 | 11.78 | 11.79 | 0.00 | 11.98 → 11.97 (96) | 246.0 | 247.8 | 3 → 3 | 0.06 |
| bruit_k3_sensor_11 | 100 | 99 | 11.78 | 17.21 | 5.43 | 5.97 → 14.12 (1) | 246.0 | 544.6 | 3 → 5 | 8.59 |
| bruit_k3_sensor_4 | 100 | 99 | 11.78 | 17.02 | 5.23 | 12.75 → 21.84 (1) | 246.0 | 712.7 | 3 → 7 | 6.98 |
| bruit_k3_sensor_17 | 100 | 100 | 11.78 | 13.30 | 1.51 | nan → nan (0) | 246.0 | 280.9 | 3 → 4 | 3.28 |
| bruit_k3_sensor_10 | 100 | 73 | 11.78 | 11.77 | -0.01 | 12.67 → 12.67 (27) | 246.0 | 246.1 | 3 → 3 | 0.09 |
| fige_30_sensor_11 | 100 | 0 | 11.78 | 14.44 | 2.66 | 11.78 → 14.44 (100) | 246.0 | 362.6 | 3 → 7 | 5.95 |
| fige_30_sensor_4 | 100 | 0 | 11.78 | 14.57 | 2.79 | 11.78 → 14.57 (100) | 246.0 | 390.4 | 3 → 6 | 5.45 |
| fige_30_sensor_17 | 100 | 0 | 11.78 | 12.36 | 0.57 | 11.78 → 12.36 (100) | 246.0 | 274.0 | 3 → 7 | 2.67 |
| fige_30_sensor_10 | 100 | 0 | 11.78 | 11.79 | 0.01 | 11.78 → 11.79 (100) | 246.0 | 246.2 | 3 → 3 | 0.02 |

### FD003 — lightgbm

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 100 | 0 | 12.14 | 12.14 | 0.00 | 12.14 → 12.14 (100) | 256.5 | 256.5 | 3 → 3 | 0.00 |
| troncature_K10 | 99 | 0 | 12.19 | 12.29 | 0.10 | 12.19 → 12.29 (99) | 256.1 | 264.1 | 3 → 3 | 2.47 |
| troncature_K25 | 96 | 0 | 11.35 | 12.80 | 1.46 | 11.35 → 12.80 (96) | 200.0 | 239.6 | 3 → 2 | 5.49 |
| troncature_K50 | 86 | 0 | 10.38 | 16.31 | 5.92 | 10.38 → 16.31 (86) | 127.5 | 446.1 | 3 → 0 | 9.01 |
| troncature_K100 | 60 | 0 | 9.39 | 19.58 | 10.19 | 9.39 → 19.58 (60) | 66.4 | 350.5 | 3 → 1 | 13.81 |
| bruit_k1_sensor_11 | 100 | 0 | 12.14 | 14.86 | 2.72 | 12.14 → 14.86 (100) | 256.5 | 362.4 | 3 → 1 | 5.43 |
| bruit_k1_sensor_4 | 100 | 0 | 12.14 | 11.25 | -0.88 | 12.14 → 11.25 (100) | 256.5 | 173.1 | 3 → 4 | 2.93 |
| bruit_k1_sensor_17 | 100 | 0 | 12.14 | 12.07 | -0.07 | 12.14 → 12.07 (100) | 256.5 | 250.9 | 3 → 4 | 1.98 |
| bruit_k1_sensor_10 | 100 | 0 | 12.14 | 12.13 | -0.01 | 12.14 → 12.13 (100) | 256.5 | 257.9 | 3 → 3 | 0.12 |
| bruit_k2_sensor_11 | 100 | 67 | 12.14 | 17.59 | 5.45 | 14.34 → 18.94 (33) | 256.5 | 489.6 | 3 → 5 | 8.45 |
| bruit_k2_sensor_4 | 100 | 37 | 12.14 | 14.08 | 1.94 | 12.68 → 13.64 (63) | 256.5 | 325.2 | 3 → 5 | 5.10 |
| bruit_k2_sensor_17 | 100 | 61 | 12.14 | 13.36 | 1.23 | 14.01 → 15.00 (39) | 256.5 | 287.3 | 3 → 3 | 2.91 |
| bruit_k2_sensor_10 | 100 | 4 | 12.14 | 12.13 | -0.01 | 12.35 → 12.33 (96) | 256.5 | 257.6 | 3 → 3 | 0.12 |
| bruit_k3_sensor_11 | 100 | 99 | 12.14 | 18.78 | 6.64 | 6.31 → 12.92 (1) | 256.5 | 644.8 | 3 → 5 | 10.01 |
| bruit_k3_sensor_4 | 100 | 99 | 12.14 | 16.62 | 4.48 | 11.07 → 22.57 (1) | 256.5 | 454.4 | 3 → 8 | 7.53 |
| bruit_k3_sensor_17 | 100 | 100 | 12.14 | 13.68 | 1.54 | nan → nan (0) | 256.5 | 282.6 | 3 → 3 | 3.78 |
| bruit_k3_sensor_10 | 100 | 73 | 12.14 | 12.12 | -0.01 | 13.23 → 13.21 (27) | 256.5 | 256.9 | 3 → 3 | 0.12 |
| fige_30_sensor_11 | 100 | 0 | 12.14 | 14.77 | 2.63 | 12.14 → 14.77 (100) | 256.5 | 376.3 | 3 → 7 | 6.11 |
| fige_30_sensor_4 | 100 | 0 | 12.14 | 13.84 | 1.70 | 12.14 → 13.84 (100) | 256.5 | 338.8 | 3 → 7 | 4.85 |
| fige_30_sensor_17 | 100 | 0 | 12.14 | 12.78 | 0.65 | 12.14 → 12.78 (100) | 256.5 | 278.7 | 3 → 7 | 2.89 |
| fige_30_sensor_10 | 100 | 0 | 12.14 | 12.14 | 0.00 | 12.14 → 12.14 (100) | 256.5 | 256.5 | 3 → 3 | 0.01 |

### FD004 — lstm

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 248 | 0 | 23.75 | 23.75 | 0.00 | 23.75 → 23.75 (248) | 3529.2 | 3529.2 | 5 → 5 | 0.00 |
| troncature_K10 | 232 | 0 | 22.28 | 23.15 | 0.87 | 22.28 → 23.15 (232) | 2868.9 | 3008.2 | 5 → 3 | 3.46 |
| troncature_K25 | 225 | 0 | 21.76 | 24.08 | 2.32 | 21.76 → 24.08 (225) | 2710.1 | 3383.6 | 5 → 3 | 6.01 |
| troncature_K50 | 206 | 0 | 20.89 | 26.83 | 5.95 | 20.89 → 26.83 (206) | 2279.5 | 4424.5 | 5 → 7 | 10.79 |
| troncature_K100 | 151 | 0 | 16.88 | 33.02 | 16.14 | 16.88 → 33.02 (151) | 891.6 | 23192.6 | 4 → 22 | 19.62 |
| bruit_k1_sensor_11 | 248 | 125 | 23.75 | 57.35 | 33.60 | 26.07 → 62.90 (123) | 3529.2 | 2583573.0 | 5 → 29 | 36.53 |
| bruit_k1_sensor_4 | 248 | 182 | 23.75 | 47.93 | 24.18 | 29.36 → 57.84 (66) | 3529.2 | 886290.3 | 5 → 24 | 26.84 |
| bruit_k1_sensor_17 | 248 | 169 | 23.75 | 41.56 | 17.81 | 27.92 → 47.51 (79) | 3529.2 | 146135.4 | 5 → 15 | 22.14 |
| bruit_k1_sensor_13 | 248 | 247 | 23.75 | 56.98 | 33.23 | 1.17 → 65.74 (1) | 3529.2 | 416499.5 | 5 → 52 | 36.28 |
| bruit_k2_sensor_11 | 248 | 246 | 23.75 | 71.96 | 48.22 | 41.10 → 45.97 (2) | 3529.2 | 7238179.9 | 5 → 29 | 49.22 |
| bruit_k2_sensor_4 | 248 | 246 | 23.75 | 61.59 | 37.84 | 32.02 → 104.89 (2) | 3529.2 | 1167687.6 | 5 → 28 | 39.35 |
| bruit_k2_sensor_17 | 248 | 247 | 23.75 | 58.82 | 35.07 | 57.83 → 53.99 (1) | 3529.2 | 1776545.4 | 5 → 22 | 36.36 |
| bruit_k2_sensor_13 | 248 | 248 | 23.75 | 61.62 | 37.87 | nan → nan (0) | 3529.2 | 457683.6 | 5 → 53 | 40.27 |
| bruit_k3_sensor_11 | 248 | 248 | 23.75 | 72.51 | 48.76 | nan → nan (0) | 3529.2 | 6075404.2 | 5 → 36 | 51.43 |
| bruit_k3_sensor_4 | 248 | 248 | 23.75 | 65.10 | 41.35 | nan → nan (0) | 3529.2 | 3207924.8 | 5 → 26 | 43.18 |
| bruit_k3_sensor_17 | 248 | 248 | 23.75 | 63.24 | 39.49 | nan → nan (0) | 3529.2 | 3964109.9 | 5 → 20 | 38.57 |
| bruit_k3_sensor_13 | 248 | 248 | 23.75 | 63.66 | 39.91 | nan → nan (0) | 3529.2 | 549882.8 | 5 → 53 | 42.10 |
| fige_30_sensor_11 | 248 | 0 | 23.75 | 78.29 | 54.54 | 23.75 → 78.29 (248) | 3529.2 | 10973041.9 | 5 → 32 | 58.42 |
| fige_30_sensor_4 | 248 | 0 | 23.75 | 72.88 | 49.13 | 23.75 → 72.88 (248) | 3529.2 | 6845928.3 | 5 → 35 | 53.22 |
| fige_30_sensor_17 | 248 | 0 | 23.75 | 70.46 | 46.72 | 23.75 → 70.46 (248) | 3529.2 | 5827507.7 | 5 → 34 | 50.32 |
| fige_30_sensor_13 | 248 | 0 | 23.75 | 51.09 | 27.34 | 23.75 → 51.09 (248) | 3529.2 | 165062.3 | 5 → 45 | 30.40 |

### FD004 — xgboost_phase3

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 248 | 0 | 24.67 | 24.67 | 0.00 | 24.67 → 24.67 (248) | 3715.2 | 3715.2 | 3 → 3 | 0.00 |
| troncature_K10 | 232 | 0 | 23.24 | 23.55 | 0.31 | 23.24 → 23.55 (232) | 3051.7 | 3286.1 | 3 → 2 | 3.28 |
| troncature_K25 | 225 | 0 | 22.86 | 23.81 | 0.96 | 22.86 → 23.81 (225) | 2920.6 | 3463.7 | 3 → 5 | 5.18 |
| troncature_K50 | 206 | 0 | 22.11 | 25.51 | 3.40 | 22.11 → 25.51 (206) | 2485.8 | 4237.0 | 3 → 6 | 9.31 |
| troncature_K100 | 151 | 0 | 17.36 | 25.94 | 8.58 | 17.36 → 25.94 (151) | 898.4 | 4194.4 | 3 → 11 | 13.89 |
| bruit_k1_sensor_11 | 248 | 125 | 24.67 | 40.80 | 16.13 | 27.38 → 45.87 (123) | 3715.2 | 51465.0 | 3 → 30 | 20.80 |
| bruit_k1_sensor_4 | 248 | 182 | 24.67 | 28.84 | 4.17 | 30.01 → 34.17 (66) | 3715.2 | 6203.0 | 3 → 20 | 7.61 |
| bruit_k1_sensor_17 | 248 | 169 | 24.67 | 26.25 | 1.57 | 29.12 → 30.84 (79) | 3715.2 | 4845.1 | 3 → 9 | 4.63 |
| bruit_k1_sensor_13 | 248 | 247 | 24.67 | 24.60 | -0.07 | 1.39 → 2.04 (1) | 3715.2 | 3672.3 | 3 → 3 | 0.72 |
| bruit_k2_sensor_11 | 248 | 246 | 24.67 | 40.49 | 15.81 | 40.87 → 67.94 (2) | 3715.2 | 36925.5 | 3 → 29 | 20.46 |
| bruit_k2_sensor_4 | 248 | 246 | 24.67 | 29.19 | 4.52 | 33.91 → 41.10 (2) | 3715.2 | 7023.8 | 3 → 22 | 8.17 |
| bruit_k2_sensor_17 | 248 | 247 | 24.67 | 26.49 | 1.82 | 57.54 → 57.44 (1) | 3715.2 | 4577.4 | 3 → 8 | 5.16 |
| bruit_k2_sensor_13 | 248 | 248 | 24.67 | 24.55 | -0.12 | nan → nan (0) | 3715.2 | 3644.4 | 3 → 4 | 0.72 |
| bruit_k3_sensor_11 | 248 | 248 | 24.67 | 40.44 | 15.77 | nan → nan (0) | 3715.2 | 45514.5 | 3 → 28 | 19.89 |
| bruit_k3_sensor_4 | 248 | 248 | 24.67 | 29.28 | 4.61 | nan → nan (0) | 3715.2 | 6916.8 | 3 → 22 | 8.58 |
| bruit_k3_sensor_17 | 248 | 248 | 24.67 | 26.21 | 1.53 | nan → nan (0) | 3715.2 | 4684.6 | 3 → 9 | 4.94 |
| bruit_k3_sensor_13 | 248 | 248 | 24.67 | 24.63 | -0.04 | nan → nan (0) | 3715.2 | 3669.5 | 3 → 3 | 0.71 |
| fige_30_sensor_11 | 248 | 0 | 24.67 | 42.05 | 17.38 | 24.67 → 42.05 (248) | 3715.2 | 37077.8 | 3 → 29 | 23.63 |
| fige_30_sensor_4 | 248 | 0 | 24.67 | 28.78 | 4.11 | 24.67 → 28.78 (248) | 3715.2 | 5804.6 | 3 → 29 | 9.31 |
| fige_30_sensor_17 | 248 | 0 | 24.67 | 26.07 | 1.40 | 24.67 → 26.07 (248) | 3715.2 | 4550.9 | 3 → 8 | 4.94 |
| fige_30_sensor_13 | 248 | 0 | 24.67 | 24.58 | -0.10 | 24.67 → 24.58 (248) | 3715.2 | 3646.1 | 3 → 3 | 0.56 |

### FD004 — lightgbm

| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | Alertes manquées réf. → scénario | \|Δ prédiction\| moyen |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 248 | 0 | 24.82 | 24.82 | 0.00 | 24.82 → 24.82 (248) | 3762.9 | 3762.9 | 6 → 6 | 0.00 |
| troncature_K10 | 232 | 0 | 23.42 | 23.89 | 0.46 | 23.42 → 23.89 (232) | 3090.3 | 3420.2 | 6 → 3 | 3.01 |
| troncature_K25 | 225 | 0 | 23.06 | 24.03 | 0.96 | 23.06 → 24.03 (225) | 2970.6 | 3559.0 | 6 → 4 | 4.76 |
| troncature_K50 | 206 | 0 | 22.32 | 24.84 | 2.52 | 22.32 → 24.84 (206) | 2514.5 | 3891.8 | 6 → 4 | 8.35 |
| troncature_K100 | 151 | 0 | 17.80 | 24.74 | 6.94 | 17.80 → 24.74 (151) | 1003.2 | 4196.5 | 5 → 6 | 11.73 |
| bruit_k1_sensor_11 | 248 | 125 | 24.82 | 45.16 | 20.34 | 27.66 → 51.05 (123) | 3762.9 | 107212.1 | 6 → 30 | 24.58 |
| bruit_k1_sensor_4 | 248 | 182 | 24.82 | 28.89 | 4.07 | 30.03 → 34.08 (66) | 3762.9 | 6304.1 | 6 → 17 | 7.56 |
| bruit_k1_sensor_17 | 248 | 169 | 24.82 | 26.68 | 1.86 | 29.16 → 30.81 (79) | 3762.9 | 5157.4 | 6 → 11 | 4.88 |
| bruit_k1_sensor_13 | 248 | 247 | 24.82 | 24.79 | -0.03 | 0.34 → 0.09 (1) | 3762.9 | 3747.3 | 6 → 6 | 0.15 |
| bruit_k2_sensor_11 | 248 | 246 | 24.82 | 44.66 | 19.84 | 41.36 → 78.69 (2) | 3762.9 | 79114.3 | 6 → 29 | 24.13 |
| bruit_k2_sensor_4 | 248 | 246 | 24.82 | 29.19 | 4.37 | 35.32 → 42.90 (2) | 3762.9 | 6985.4 | 6 → 22 | 8.09 |
| bruit_k2_sensor_17 | 248 | 247 | 24.82 | 26.81 | 1.99 | 58.35 → 58.35 (1) | 3762.9 | 4772.4 | 6 → 11 | 5.31 |
| bruit_k2_sensor_13 | 248 | 248 | 24.82 | 24.80 | -0.01 | nan → nan (0) | 3762.9 | 3746.2 | 6 → 6 | 0.16 |
| bruit_k3_sensor_11 | 248 | 248 | 24.82 | 45.02 | 20.21 | nan → nan (0) | 3762.9 | 92376.8 | 6 → 28 | 23.49 |
| bruit_k3_sensor_4 | 248 | 248 | 24.82 | 29.14 | 4.32 | nan → nan (0) | 3762.9 | 6723.8 | 6 → 19 | 8.29 |
| bruit_k3_sensor_17 | 248 | 248 | 24.82 | 26.51 | 1.69 | nan → nan (0) | 3762.9 | 4882.9 | 6 → 11 | 5.26 |
| bruit_k3_sensor_13 | 248 | 248 | 24.82 | 24.77 | -0.04 | nan → nan (0) | 3762.9 | 3733.3 | 6 → 6 | 0.17 |
| fige_30_sensor_11 | 248 | 0 | 24.82 | 46.91 | 22.09 | 24.82 → 46.91 (248) | 3762.9 | 72998.2 | 6 → 29 | 28.21 |
| fige_30_sensor_4 | 248 | 0 | 24.82 | 28.65 | 3.83 | 24.82 → 28.65 (248) | 3762.9 | 5935.1 | 6 → 27 | 9.23 |
| fige_30_sensor_17 | 248 | 0 | 24.82 | 26.59 | 1.77 | 24.82 → 26.59 (248) | 3762.9 | 4783.8 | 6 → 16 | 5.24 |
| fige_30_sensor_13 | 248 | 0 | 24.82 | 24.80 | -0.02 | 24.82 → 24.80 (248) | 3762.9 | 3753.8 | 6 → 6 | 0.15 |

## Ce que la mesure ne dit pas

- Elle ne dit pas POURQUOI un modèle se dégrade : toute cause avancée dans ce dossier est une hypothèse tant qu'une ablation ne l'a pas isolée (par exemple, la troncature change à la fois l'écart à l'état initial et le numéro de cycle).
- Les perturbations sont synthétiques : un bruit gaussien indépendant d'un cycle à l'autre, un capteur figé à une valeur réellement mesurée mais valable pour un seul régime. Un vrai capteur défaillant peut dériver ou saturer : ces cas ne sont pas mesurés. Un capteur qui SORT de sa plage est refusé par la démonstration à l'import : le décompte est donné plus haut (section « Moteurs que la démonstration refuserait à l'import ») ; les résultats d'un moteur refusé décrivent le modèle, pas ce que l'application afficherait.
- Une seule perturbation à la fois : les combinaisons (plusieurs capteurs, troncature et bruit) ne sont pas mesurées.
- Dans un sous-jeu à plusieurs régimes, l'écart-type du capteur sur le train contient l'écart entre régimes (rapports chiffrés plus haut) : un bruit de k écarts-types y est bien plus fort, en proportion de la variation d'un régime, que dans un sous-jeu à un régime. Les niveaux de bruit ne sont donc pas comparables d'un sous-jeu à l'autre. Une variante avec l'écart-type intra-régime n'est pas mesurée.
- Les moteurs du jeu de test ne sont observés que jusqu'à un cycle choisi par les organisateurs : la mesure porte sur ce dernier cycle observé, pas sur un suivi continu. 100 moteurs (FD001), 259 moteurs (FD002), 100 moteurs (FD003), 248 moteurs (FD004), un seul tirage de bruit par moteur : l'incertitude statistique n'est pas chiffrée ici.
- Les mesures portent sur le test officiel des sous-jeux mesurés (FD001, FD002, FD003, FD004) uniquement ; rien n'est dit d'un autre moteur, d'une autre flotte ou d'une autre condition d'exploitation.
