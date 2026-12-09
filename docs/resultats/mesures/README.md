# Mesures de performance de l'inférence en direct

Fichier GÉNÉRÉ par `scripts/mesurer_performances.py` le 2026-12-08 : ne pas le modifier à la main.

- Valeurs agrégées et conditions : [`performances_2026-12-08_2153.json`](performances_2026-12-08_2153.json)
- Données brutes, une ligne par appel et par modèle : [`performances_2026-12-08_2153_brut.csv.gz`](performances_2026-12-08_2153_brut.csv.gz)

## Objectif de latence retrouvé (fixé avant cette mesure)

Premier objectif de latence écrit dans le dépôt (`git log -S`, puis `git blame`) : 200.0 ms au 95e centile ; règle : « la cible est atteinte si p95 <= cible ».

- Commit : 0bf69cd (copie identique : 2dd4a5c), le 2026-11-04 16:02:01 +0100 (benassou423)
- Fichier : src/demo.py, ligne 76 (module supprime depuis ; present dans la branche phase-04/prototype-ben)
- Phrase exacte : `CIBLE_MS_DEFAUT = 200.0  # temps de reponse cible pour UN moteur (exigence non fonctionnelle)`
- Seconde source, dans l'historique de `main` : commit f2389b8, le 2026-11-05 00:50:15 +0100, `docs/STATUS.md` : « préparation + prédiction d'un moteur en 35,6 ms au 95e centile (cible 200 ms), mesuré sous charge. »

Cet objectif n'a pas été choisi ni ajusté pour cette mesure. Il a été écrit pour un autre geste : préparer et prédire TOUS les cycles d'un moteur avec XGBoost seul (ancien module `src/demo.py`). Ici il est appliqué tel quel à une prédiction au cycle t (préparation des cycles 1..t + un modèle), pour chacun des modèles de la démonstration. Les seuils de 500 ms (rapport de prototypage du 08/11) et de 1 s (support du 12/11) viennent de documents hors dépôt, tous deux postérieurs à l'objectif de 200 ms (04/11) et à la mesure de 35,6 ms (05/11) : ils ne sont pas retenus ici.

## Résultats par sous-jeu

Latence d'une prédiction au cycle t = temps de préparation des mesures 1..t + temps du modèle, en ms. 12 moteurs de test × 20 cycles = 240 appels par série, 3 séries successives l'une après l'autre dans le même processus, soit 720 appels à chaud par sous-jeu et par modèle, plus 1 appel à froid (une seule fois, avant la série 1). La médiane, le p95 et le max portent sur toutes les séries réunies ; le tableau « Dispersion entre séries » donne le p95 de chaque série, puis le minimum, le maximum et l'étendue (max − min) entre séries.

### FD001

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 0.8771 s ; rechargements suivants (cache disque chaud) : [0.3606, 0.3399] s, médiane 0.3502 s.
- Mémoire maximale du processus : 350.1 Mo après les imports, 1060.9 Mo après le premier chargement, 1068.6 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 6.0421 | 5.7331 | 6.2543 | 10.9138 | -193.7457 | tenu |
| random_forest | 13.4734 | 12.4748 | 13.2657 | 22.2574 | -186.7343 | tenu |
| xgboost_phase3 | 7.0902 | 6.4196 | 7.1193 | 12.4173 | -192.8807 | tenu |
| lightgbm | 6.6432 | 6.0591 | 6.6005 | 11.3286 | -193.3995 | tenu |
| lstm | 14.2453 | 13.361 | 14.1683 | 24.6357 | -185.8317 | tenu |
| lstm_1_reseau | 9.699 | 9.494 | 10.3631 | 18.1502 | -189.6369 | tenu |
| cnn1d | 21.4494 | 20.8766 | 21.9963 | 88.6394 | -178.0037 | tenu |

Dispersion entre séries (p95 de chaque série, en ms) :

| Modèle | p95 de chaque série | Minimum | Maximum | Étendue (max − min) |
|---|---|---|---|---|
| reference_naive | [6.083, 6.2461, 6.9816] | 6.083 | 6.9816 | 0.8986 |
| random_forest | [13.0967, 13.2155, 14.385] | 13.0967 | 14.385 | 1.2883 |
| xgboost_phase3 | [6.9263, 7.0334, 7.9835] | 6.9263 | 7.9835 | 1.0572 |
| lightgbm | [6.4333, 6.5849, 7.3538] | 6.4333 | 7.3538 | 0.9205 |
| lstm | [13.9596, 14.0202, 15.4328] | 13.9596 | 15.4328 | 1.4732 |
| lstm_1_reseau | [10.1046, 10.1541, 11.8133] | 10.1046 | 11.8133 | 1.7087 |
| cnn1d | [21.6429, 21.7518, 24.0843] | 21.6429 | 24.0843 | 2.4414 |

### FD002

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 1.5143 s ; rechargements suivants (cache disque chaud) : [0.9564, 0.8932] s, médiane 0.9248 s.
- Mémoire maximale du processus : 350.0 Mo après les imports, 1925.0 Mo après le premier chargement, 1925.0 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 6.9287 | 8.4024 | 9.0337 | 11.2189 | -190.9663 | tenu |
| random_forest | 14.2745 | 15.1761 | 15.9994 | 17.9581 | -184.0006 | tenu |
| xgboost_phase3 | 8.0452 | 9.1336 | 9.8611 | 11.9274 | -190.1389 | tenu |
| lightgbm | 7.5495 | 8.7447 | 9.3682 | 11.5294 | -190.6318 | tenu |
| lstm | 16.5749 | 17.4794 | 18.3287 | 20.8443 | -181.6713 | tenu |
| lstm_1_reseau | 10.6942 | 11.9202 | 12.8499 | 72.09 | -187.1501 | tenu |
| cnn1d | 22.0577 | 23.0556 | 23.9512 | 26.1824 | -176.0488 | tenu |

Dispersion entre séries (p95 de chaque série, en ms) :

| Modèle | p95 de chaque série | Minimum | Maximum | Étendue (max − min) |
|---|---|---|---|---|
| reference_naive | [9.1135, 8.9698, 8.8937] | 8.8937 | 9.1135 | 0.2198 |
| random_forest | [16.1619, 15.8165, 15.797] | 15.797 | 16.1619 | 0.3649 |
| xgboost_phase3 | [9.9078, 9.7381, 9.6668] | 9.6668 | 9.9078 | 0.241 |
| lightgbm | [9.4763, 9.3242, 9.2654] | 9.2654 | 9.4763 | 0.2109 |
| lstm | [18.3511, 18.2475, 18.3245] | 18.2475 | 18.3511 | 0.1036 |
| lstm_1_reseau | [12.9258, 12.7776, 12.741] | 12.741 | 12.9258 | 0.1848 |
| cnn1d | [24.0648, 23.8776, 23.7754] | 23.7754 | 24.0648 | 0.2894 |

### FD003

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 0.8999 s ; rechargements suivants (cache disque chaud) : [0.3895, 0.3732] s, médiane 0.3813 s.
- Mémoire maximale du processus : 350.1 Mo après les imports, 1097.2 Mo après le premier chargement, 1106.6 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 6.4502 | 6.0514 | 6.4899 | 8.7906 | -193.5101 | tenu |
| random_forest | 13.4232 | 12.8165 | 13.407 | 16.9305 | -186.5931 | tenu |
| xgboost_phase3 | 7.5362 | 6.7666 | 7.2972 | 10.2936 | -192.7029 | tenu |
| lightgbm | 7.039 | 6.3891 | 6.8199 | 9.1289 | -193.1801 | tenu |
| lstm | 24.9214 | 24.073 | 24.8096 | 26.9577 | -175.1904 | tenu |
| lstm_1_reseau | 12.7381 | 12.2043 | 12.937 | 15.0024 | -187.0630 | tenu |
| cnn1d | 27.1023 | 26.2457 | 27.1822 | 85.4831 | -172.8178 | tenu |

Dispersion entre séries (p95 de chaque série, en ms) :

| Modèle | p95 de chaque série | Minimum | Maximum | Étendue (max − min) |
|---|---|---|---|---|
| reference_naive | [6.4254, 6.4528, 6.568] | 6.4254 | 6.568 | 0.1426 |
| random_forest | [13.3437, 13.3923, 13.493] | 13.3437 | 13.493 | 0.1493 |
| xgboost_phase3 | [7.2414, 7.2964, 7.3229] | 7.2414 | 7.3229 | 0.0815 |
| lightgbm | [6.7756, 6.8036, 6.9151] | 6.7756 | 6.9151 | 0.1395 |
| lstm | [24.7331, 24.6857, 24.9444] | 24.6857 | 24.9444 | 0.2587 |
| lstm_1_reseau | [12.8871, 12.8652, 13.0483] | 12.8652 | 13.0483 | 0.1831 |
| cnn1d | [27.1115, 27.0258, 27.6251] | 27.0258 | 27.6251 | 0.5993 |

### FD004

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 1.5212 s ; rechargements suivants (cache disque chaud) : [1.0793, 0.9347] s, médiane 1.007 s.
- Mémoire maximale du processus : 350.3 Mo après les imports, 1896.8 Mo après le premier chargement, 1896.8 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 7.0986 | 8.4405 | 9.0361 | 9.5529 | -190.9639 | tenu |
| random_forest | 14.1268 | 15.2663 | 15.9874 | 16.912 | -184.0126 | tenu |
| xgboost_phase3 | 8.1443 | 9.1748 | 9.8609 | 10.4799 | -190.1391 | tenu |
| lightgbm | 7.697 | 8.7875 | 9.3843 | 9.8805 | -190.6157 | tenu |
| lstm | 21.8777 | 23.1687 | 23.9139 | 28.2729 | -176.0861 | tenu |
| lstm_1_reseau | 11.9388 | 13.1737 | 14.1134 | 71.3337 | -185.8866 | tenu |
| cnn1d | 21.7935 | 23.0646 | 24.0297 | 24.7827 | -175.9703 | tenu |

Dispersion entre séries (p95 de chaque série, en ms) :

| Modèle | p95 de chaque série | Minimum | Maximum | Étendue (max − min) |
|---|---|---|---|---|
| reference_naive | [9.0994, 8.8895, 9.046] | 8.8895 | 9.0994 | 0.2099 |
| random_forest | [16.126, 15.8884, 15.9568] | 15.8884 | 16.126 | 0.2376 |
| xgboost_phase3 | [9.9447, 9.8168, 9.8758] | 9.8168 | 9.9447 | 0.1279 |
| lightgbm | [9.4669, 9.2586, 9.3919] | 9.2586 | 9.4669 | 0.2083 |
| lstm | [23.8755, 23.8625, 24.0538] | 23.8625 | 24.0538 | 0.1913 |
| lstm_1_reseau | [14.1064, 14.0642, 14.1237] | 14.0642 | 14.1237 | 0.0595 |
| cnn1d | [24.1203, 23.96, 23.9834] | 23.96 | 24.1203 | 0.1603 |

## Comparaison à l'objectif

28 lignes sur 28 (sous-jeu × modèle) ont un p95 inférieur ou égal à 200.0 ms. Le p95 le plus élevé est de 27.1822 ms (FD003 / cnn1d). L'écart est donné en ms : négatif = marge sous l'objectif, positif = dépassement.

## Conditions de mesure

- Date : 2026-12-08 (heure de fin de mesure : 21:53:51)
- Machine : Apple M5 Pro, 15 coeurs logiques, 24.0 Go de mémoire
- Système : macOS-26.6.2-arm64-arm-64bit-Mach-O
- Python 3.13.9 ; paquets : {"numpy": "2.5.3", "pandas": "3.0.6", "scikit-learn": "1.9.1", "xgboost": "3.4.1", "lightgbm": "4.7.0", "torch": "2.15.0", "joblib": "1.6.0"}
- Calcul : 1 coeur (OMP_NUM_THREADS=1, comme l'application ; src.inference regle PyTorch sur 1 coeur)
- Commit du code mesuré : `9781d44a61a22de42ab43cf117a2a869571d7165`, arbre de travail propre : True
- Protocole : 12 moteurs de test répartis régulièrement, 20 cycles par moteur répartis du cycle 1 au dernier cycle observe ; 3 séries de latence ; 1 appel à froid (le premier après le chargement) à part ; 3 chargements par sous-jeu ; un sous-processus par sous-jeu, sous-jeux mesurés à la suite.
- Charge de la machine (`os.getloadavg`, moyennes sur 1, 5 et 15 minutes), au début puis à la fin de chaque sous-jeu :
  - FD001 : [5.7998046875, 6.59765625, 9.53173828125] puis [6.201171875, 6.61865234375, 9.43701171875]
  - FD002 : [6.10498046875, 6.59130859375, 9.41064453125] puis [5.62060546875, 6.439453125, 9.2421875]
  - FD003 : [5.62060546875, 6.439453125, 9.2421875] puis [4.95947265625, 6.14404296875, 8.9873046875]
  - FD004 : [4.96240234375, 6.125, 8.9638671875] puis [5.0556640625, 6.02294921875, 8.79638671875]

## Ce que cette mesure ne dit pas

- Une seule machine, un seul système : un autre ordinateur donnera d'autres temps. Aucune mesure sur le matériel de la démonstration devant le jury, sauf si le jury lance `scripts/rejouer_pour_le_jury.py` sur cette machine.
- Les séries sont rejouées à la suite dans le même processus : elles mesurent la stabilité du chiffre d'un passage à l'autre, pas son indépendance d'une autre machine ni d'un autre moment de la journée. Avec 3 séries, l'étendue est une indication, pas un intervalle de confiance. Une étendue grande face à la médiane signale une machine chargée ou instable.
- Aucune charge concurrente contrôlée : la charge machine relevée ci-dessus montre ce qui tournait en parallèle ; si elle est élevée, les temps sont pessimistes. Aucun test de plusieurs utilisateurs à la fois.
- Aucun réseau ni interface : le temps mesuré est celui du calcul (`predire_au_cycle`), sans Streamlit, sans lecture de fichier importé ni écriture du journal.
- Les temps de préparation et de modèle viennent des chronomètres de `predire_au_cycle` (`time.perf_counter`) ; la latence d'un modèle compte la préparation commune, comptée une fois par appel.
- Le premier chargement est mesuré dans un processus neuf mais le cache disque du système peut déjà contenir les fichiers de modèles (lancements précédents) : ce n'est pas un démarrage machine froide. Les rechargements suivants sont donnés à titre secondaire.
- L'objectif de 200 ms a été écrit pour un autre geste (voir plus haut) : la comparaison est indicative sur le périmètre, exacte sur la valeur et la statistique (p95).
- La mémoire est le pic du processus entier (Python, bibliothèques, données du train du sous-jeu, modèles), pas celle d'un seul modèle.

## Rejouer

```
python scripts/mesurer_performances.py        # régénère ces trois fichiers (quelques minutes ; --repetitions N : N séries)
python scripts/rejouer_pour_le_jury.py        # mesure en direct, moins de 2 minutes, compare à ce fichier
```

<!-- section-demonstration -->
## Durées de la démonstration

Mesure du 2026-12-09 (de 05:37:00 à 05:38:13), faite par `python scripts/mesurer_performances.py --demonstration`. Valeurs : [`demonstration_2026-12-09_0538.json`](demonstration_2026-12-09_0538.json). Textes affichés par les rejeux : [`demonstration_2026-12-09_0538_sortie_brute.txt`](demonstration_2026-12-09_0538_sortie_brute.txt).

- Commit du code mesuré : `2dc22bb95a58f576dd8e0c52de03c33089b02904`
- Plateforme : macOS-26.6.2-arm64-arm-64bit-Mach-O, Apple M5 Pro
- Charge de la machine (`os.getloadavg`, 1, 5 et 15 minutes) : [7.56, 10.43, 8.87] au début, [6.1, 9.37, 8.58] à la fin.

| Rejeu | Commande | Durée (s) | Code de sortie | Lignes de verdict affichées |
|---|---|---|---|---|
| FD001 (rejeu 1) | `python scripts/rejouer_pour_le_jury.py` | 8.29 | 0 | LSTM (5 réseaux)     11.16   11.16   -0.00        227.2   227.2    -0.0   identique au rapport ; XGBoost              12.78   12.73   +0.05        232.5   223.5    +9.0   identique à la référence de cette plateforme ; LSTM (5 réseaux)     13.1 ms  13.8 ms  14.3 ms   13.4 / 14.2 ms (2026-12-08)     objectif tenu ; XGBoost               6.1 ms   6.8 ms   7.3 ms   6.4 / 7.1 ms (2026-12-08)       objectif tenu ; Aucun écart. Durée totale (imports compris) : 7.9 s |
| FD001 (rejeu 2) | `python scripts/rejouer_pour_le_jury.py` | 8.38 | 0 | LSTM (5 réseaux)     11.16   11.16   -0.00        227.2   227.2    -0.0   identique au rapport ; XGBoost              12.78   12.73   +0.05        232.5   223.5    +9.0   identique à la référence de cette plateforme ; LSTM (5 réseaux)     13.1 ms  13.9 ms  14.9 ms   13.4 / 14.2 ms (2026-12-08)     objectif tenu ; XGBoost               6.2 ms   6.9 ms   8.0 ms   6.4 / 7.1 ms (2026-12-08)       objectif tenu ; Aucun écart. Durée totale (imports compris) : 8.0 s |
| FD001 (rejeu 3) | `python scripts/rejouer_pour_le_jury.py` | 8.22 | 0 | LSTM (5 réseaux)     11.16   11.16   -0.00        227.2   227.2    -0.0   identique au rapport ; XGBoost              12.78   12.73   +0.05        232.5   223.5    +9.0   identique à la référence de cette plateforme ; LSTM (5 réseaux)     13.2 ms  13.7 ms  14.3 ms   13.4 / 14.2 ms (2026-12-08)     objectif tenu ; XGBoost               6.3 ms   6.8 ms   7.2 ms   6.4 / 7.1 ms (2026-12-08)       objectif tenu ; Aucun écart. Durée totale (imports compris) : 7.9 s |
| FD002 | `python scripts/rejouer_pour_le_jury.py --sous-jeu FD002` | 19.39 | 0 | LSTM (5 réseaux)     22.38   22.38   +0.00       3432.5  3432.5    +0.0   identique au fichier de prédictions ; XGBoost              23.60   23.60   +0.00       4394.7  4394.7    +0.0   identique au fichier de prédictions ; LSTM (5 réseaux)     17.5 ms  18.4 ms  20.8 ms   17.5 / 18.3 ms (2026-12-08)     objectif tenu ; XGBoost               9.0 ms   9.7 ms  12.4 ms   9.1 / 9.9 ms (2026-12-08)       objectif tenu ; Aucun écart. Durée totale (imports compris) : 19.0 s |
| FD004 moteur 25 | `python scripts/rejouer_pour_le_jury.py --sous-jeu FD004 --moteur 25` | 22.98 | 0 | LSTM (5 réseaux)     23.75   23.75   +0.00       3529.2  3529.2    +0.0   identique au fichier de prédictions ; XGBoost              24.67   24.67   +0.00       3715.2  3715.2    +0.0   identique au fichier de prédictions ; LSTM (5 réseaux)     23.0 ms  24.1 ms  33.3 ms   23.2 / 23.9 ms (2026-12-08)     objectif tenu ; XGBoost               9.3 ms  10.2 ms  13.3 ms   9.2 / 9.9 ms (2026-12-08)       objectif tenu ; Aucun écart. Durée totale (imports compris) : 22.6 s |

Rejeu complet de FD001, 3 passages réussis : minimum 8.22 s, médiane 8.29 s, maximum 8.38 s (3 passages ne donnent pas un 95e centile).

Ouverture de la page « Tester un moteur » jusqu'à une prédiction (FD001, moteur 1, 5 vols reçus) :

| Ouverture | Imports (s) | Lancer l'application (s) | Choisir le moteur (s) | Prédictions (s) | Total (s) | Prédiction affichée |
|---|---|---|---|---|---|---|
| première du processus | 1.6 | 1.197 | 0.101 | 0.292 | 3.189 | True |
| suivante n° 1 | 0.0 | 0.09 | 0.05 | 0.199 | 0.339 | True |
| suivante n° 2 | 0.0 | 0.088 | 0.048 | 0.199 | 0.336 | True |

Le total de la première ouverture contient l'import des bibliothèques de calcul (colonne « Imports ») et le chargement des modèles de FD001 ; les suivantes, dans le même processus, n'ont ni l'un ni l'autre.

Changement de sous-jeu dans la page déjà ouverte (moteur 1, 5 vols reçus) : le premier passage par FD002 charge ses modèles, le retour à FD001 les trouve déjà chargés.

| Changement | Changer de sous-jeu (s) | Choisir le moteur (s) | Prédictions (s) | Total (s) | Prédiction affichée |
|---|---|---|---|---|---|
| vers FD002 | 1.21 | 0.015 | 0.015 | 1.24 | True |
| vers FD001 | 0.015 | 0.016 | 0.015 | 0.046 | True |

Ce qu'il ne faut pas lire dans ces chiffres :

- Le temps de la page est un temps de rendu SANS navigateur (`streamlit.testing.v1.AppTest`, comme `tests/test_application.py`) : il ne contient ni le navigateur, ni le réseau, ni le dessin des graphiques. Un chargement dans un vrai navigateur n'est pas mesuré ici.
- Une seule machine, quelques passages, une charge qui n'est pas contrôlée : ces durées sont des ordres de grandeur, pas des garanties.
- Les rejeux sont lancés à la suite, chacun dans un processus neuf, avec le même interpréteur que ce script ; le cache disque du système peut déjà contenir les modèles.

<!-- section-api -->
## Latence HTTP de l'API

Mesure du 2026-12-09 (fin à 07:57:25), faite par `python scripts/mesurer_performances.py --api`. Valeurs : [`api_2026-12-09_0757.json`](api_2026-12-09_0757.json). Une ligne par appel : [`api_2026-12-09_0757_brut.csv.gz`](api_2026-12-09_0757_brut.csv.gz).

- Commit du code mesuré : `2457ce42a5a6f8713751688082dd3e1101ecc4f4`
- Plateforme : macOS-26.6.2-arm64-arm-64bit-Mach-O, Apple M5 Pro, Python 3.13.9
- Versions : {"numpy": "2.5.3", "pandas": "3.0.6", "scikit-learn": "1.9.1", "xgboost": "3.4.1", "lightgbm": "4.7.0", "torch": "2.15.0", "joblib": "1.6.0", "httpx": "0.29.0", "uvicorn": "0.54.0", "fastapi": "0.165.2", "starlette": "1.10.0", "pydantic": "2.14.4", "python-multipart": "0.0.33"}
- Charge de la machine (`os.getloadavg`, 1, 5 et 15 minutes) : [6.52, 6.14, 5.62] au début, [5.6, 5.97, 5.6] à la fin.
- Protocole : uvicorn, un seul processus, 127.0.0.1, port libre ; client httpx 0.29.0, une connexion réutilisée, appels séquentiels ; 10 appels de chauffe non comptés, puis 240 appels mesurés par cas ; requêtes sur le moteur 1 du jeu de test de FD001 (GET /moteurs-test/FD001/1) ; deux cas de /predire sont refaits sur le moteur de FD001 qui a le plus de cycles ; journal d'accès d'uvicorn désactivé.
- Démarrage : 7.018 s entre le lancement d'uvicorn et la première réponse 200 de `/sante` (`/sante` lit les modèles au premier appel : leur chargement est compris).

Durée d'un appel, chronométrée côté client, en ms (écart = p95 − 200.0 ms ; négatif = marge) :

| Cas | Appels | Premier appel (ms) | Médiane (ms) | Moyenne (ms) | p95 (ms) | Max (ms) | Écart du p95 | Pour information | Ce qui a répondu | Moteur envoyé |
|---|---|---|---|---|---|---|---|---|---|---|
| POST /predire, origine connue | 240 | 124.1538 | 53.5259 | 54.4617 | 68.3639 | 127.3971 | -131.6361 | sous 200.0 ms | FD001, mode origine_connue, 6 modèles : cnn1d, lightgbm, lstm, random_forest, reference_naive, xgboost_phase3 | moteur 1 de FD001, 31 cycles |
| POST /predire, sans origine, sous-jeu auto | 240 | 55.5939 | 10.0815 | 10.1966 | 11.2631 | 12.6339 | -188.7369 | sous 200.0 ms | FD003, mode sans_origine, 2 modèles : lightgbm_sans_origine, xgboost_sans_origine | moteur 1 de FD001, 31 cycles |
| POST /predire/fichier, origine connue | 240 | 49.7241 | 46.709 | 49.3003 | 59.4099 | 62.2659 | -140.5901 | sous 200.0 ms | FD001, mode origine_connue, 6 modèles : cnn1d, lightgbm, lstm, random_forest, reference_naive, xgboost_phase3 | moteur 1 de FD001, 31 cycles |
| GET /sante | 240 | 35.6532 | 32.3104 | 32.6389 | 35.4683 | 37.7852 | -164.5317 | sous 200.0 ms | statut « ok » |  |
| POST /predire, origine connue, moteur long | 240 | 51.395 | 46.3612 | 46.4381 | 48.4807 | 56.3409 | -151.5193 | sous 200.0 ms | FD001, mode origine_connue, 6 modèles : cnn1d, lightgbm, lstm, random_forest, reference_naive, xgboost_phase3 | moteur 49 de FD001, 303 cycles |
| POST /predire, sans origine, sous-jeu auto, moteur long | 240 | 18.177 | 16.9663 | 17.1878 | 18.8192 | 20.0117 | -181.1808 | sous 200.0 ms | FD003, mode sans_origine, 2 modèles : lightgbm_sans_origine, xgboost_sans_origine | moteur 49 de FD001, 303 cycles |

Comparaison à l'exigence EX-23 (p95 ≤ 200.0 ms), donnée pour information seulement : EX-23 vise une prédiction au cycle t par modèle (préparation + modèle, tableaux ci-dessus), pas un appel HTTP complet. Un appel de `/predire` fait prédire tous les modèles du mode choisi et construit la réponse.

Ce que la mesure inclut : l'envoi de la requête et la réception complète de la réponse sur la boucle locale (127.0.0.1) ; côté client, l'encodage du corps (JSON pour `/predire`, formulaire multipart pour `/predire/fichier`), sans décodage du JSON de la réponse ; côté serveur, pour les cinq cas de prédiction (routes `/predire` et `/predire/fichier`) : la lecture et la validation de la requête, la préparation des mesures, les prédictions de tous les modèles du mode, les intervalles, la construction et la sérialisation JSON de la réponse et l'écriture du journal de l'API (dossier temporaire). `GET /sante` lit l'état des modèles et lance `git rev-parse` à chaque appel.

Ce qu'elle n'inclut pas :

- Aucun vrai réseau (pas de latence entre deux machines, pas de TLS, pas de pare-feu ni de répartiteur de charge) : un service en ligne ajouterait ces temps.
- Aucun appel simultané : un seul client, les appels l'un après l'autre ; le serveur calcule sous un verrou, des clients concurrents attendraient leur tour.
- Aucun démarrage à froid par requête : les modèles sont chargés avant la mesure (par `/sante` au démarrage, puis par les appels de chauffe) ; le premier appel de chaque cas est donné à part.
- Une seule connexion réutilisée (keep-alive) : l'ouverture d'une connexion par requête n'est pas dans les durées.
- Deux moteurs seulement, de FD001 : le moteur 1 (31 cycles, le plus court des 100 moteurs de test de FD001, qui en ont de 31 à 303) pour les trois premiers cas de prédiction, et le moteur 49 (303 cycles, le plus long) pour les deux cas « moteur long » de `/predire`. `/predire/fichier` n'est mesuré que sur le moteur court ; aucun moteur de FD002 à FD004 n'est envoyé. En sous-jeu auto, la détection aiguille les moteurs de FD001 (un seul régime) vers les modèles sans origine de FD003 : ce sont eux que mesurent ces deux cas. Les modèles origine connue de FD002 à FD004 et les modèles sans origine de FD001, FD002 et FD004 ne sont pas mesurés.
- Une seule machine, une charge non contrôlée (voir ci-dessus) : des ordres de grandeur, pas des garanties. Pas de conteneur Docker.
