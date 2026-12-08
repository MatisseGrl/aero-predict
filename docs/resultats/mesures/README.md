# Mesures de performance de l'inférence en direct

Fichier GÉNÉRÉ par `scripts/mesurer_performances.py` le 2026-12-08 : ne pas le modifier à la main.

- Valeurs agrégées et conditions : [`performances_2026-12-08_1951.json`](performances_2026-12-08_1951.json)
- Données brutes, une ligne par appel et par modèle : [`performances_2026-12-08_1951_brut.csv.gz`](performances_2026-12-08_1951_brut.csv.gz)

## Objectif de latence retrouvé (fixé avant cette mesure)

Premier objectif de latence écrit dans le dépôt (`git log -S`, puis `git blame`) : 200.0 ms au 95e centile ; règle : « la cible est atteinte si p95 <= cible ».

- Commit : 0bf69cd (copie identique : 2dd4a5c), le 2026-11-04 16:02:01 +0100 (benassou423)
- Fichier : src/demo.py, ligne 76 (module supprime depuis ; present dans la branche phase-04/prototype-ben)
- Phrase exacte : `CIBLE_MS_DEFAUT = 200.0  # temps de reponse cible pour UN moteur (exigence non fonctionnelle)`
- Seconde source, dans l'historique de `main` : commit f2389b8, le 2026-11-05 00:50:15 +0100, `docs/STATUS.md` : « préparation + prédiction d'un moteur en 35,6 ms au 95e centile (cible 200 ms), mesuré sous charge. »

Cet objectif n'a pas été choisi ni ajusté pour cette mesure. Il a été écrit pour un autre geste : préparer et prédire TOUS les cycles d'un moteur avec XGBoost seul (ancien module `src/demo.py`). Ici il est appliqué tel quel à une prédiction au cycle t (préparation des cycles 1..t + un modèle), pour chacun des modèles de la démonstration. Les seuils de 500 ms (rapport de prototypage du 08/11) et de 1 s (support du 12/11) viennent de documents hors dépôt, tous deux postérieurs à l'objectif de 200 ms (04/11) et à la mesure de 35,6 ms (05/11) : ils ne sont pas retenus ici.

## Résultats par sous-jeu

Latence d'une prédiction au cycle t = temps de préparation des mesures 1..t + temps du modèle, en ms. 12 moteurs de test × 20 cycles = 240 appels par sous-jeu et par modèle (à chaud), plus 1 appel à froid.

### FD001

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 0.841 s ; rechargements suivants (cache disque chaud) : [0.337, 0.3343] s, médiane 0.3357 s.
- Mémoire maximale du processus : 349.4 Mo après les imports, 1059.1 Mo après le premier chargement, 1066.6 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 6.0957 | 5.8925 | 6.2358 | 7.3968 | -193.7643 | tenu |
| random_forest | 13.0021 | 12.6269 | 13.0477 | 14.3307 | -186.9523 | tenu |
| xgboost_phase3 | 7.1538 | 6.6583 | 6.996 | 8.1596 | -193.0040 | tenu |
| lightgbm | 6.6906 | 6.2289 | 6.539 | 7.6445 | -193.4610 | tenu |
| lstm | 14.456 | 13.7444 | 14.1382 | 15.7937 | -185.8618 | tenu |
| lstm_1_reseau | 10.258 | 9.8049 | 10.3297 | 11.3676 | -189.6703 | tenu |
| cnn1d | 21.8672 | 21.2233 | 21.8543 | 22.7261 | -178.1457 | tenu |

### FD002

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 1.4864 s ; rechargements suivants (cache disque chaud) : [0.9941, 0.9291] s, médiane 0.9616 s.
- Mémoire maximale du processus : 349.4 Mo après les imports, 1923.5 Mo après le premier chargement, 1923.5 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 7.5041 | 8.6593 | 9.1411 | 9.6021 | -190.8589 | tenu |
| random_forest | 15.083 | 15.5071 | 16.3051 | 16.6929 | -183.6949 | tenu |
| xgboost_phase3 | 8.8262 | 9.4588 | 9.9636 | 10.5489 | -190.0364 | tenu |
| lightgbm | 8.0316 | 8.9992 | 9.4614 | 9.8579 | -190.5386 | tenu |
| lstm | 17.202 | 18.1075 | 18.7385 | 19.8223 | -181.2615 | tenu |
| lstm_1_reseau | 11.2369 | 12.4548 | 13.0598 | 14.0771 | -186.9402 | tenu |
| cnn1d | 22.4284 | 23.4322 | 24.1357 | 24.8002 | -175.8643 | tenu |

### FD003

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 0.8842 s ; rechargements suivants (cache disque chaud) : [0.3539, 0.3588] s, médiane 0.3564 s.
- Mémoire maximale du processus : 348.9 Mo après les imports, 1097.1 Mo après le premier chargement, 1108.1 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 6.5058 | 6.247 | 6.7163 | 7.1385 | -193.2837 | tenu |
| random_forest | 13.4634 | 12.9679 | 13.7595 | 15.7242 | -186.2405 | tenu |
| xgboost_phase3 | 7.7114 | 7.0173 | 7.5609 | 8.6477 | -192.4391 | tenu |
| lightgbm | 7.0764 | 6.5899 | 7.0339 | 7.5866 | -192.9661 | tenu |
| lstm | 25.5452 | 24.7321 | 25.7404 | 26.6334 | -174.2596 | tenu |
| lstm_1_reseau | 12.8411 | 12.6884 | 13.3132 | 13.9344 | -186.6868 | tenu |
| cnn1d | 27.4126 | 26.715 | 27.7264 | 28.0466 | -172.2736 | tenu |

### FD004

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 1.4557 s ; rechargements suivants (cache disque chaud) : [0.9306, 0.884] s, médiane 0.9073 s.
- Mémoire maximale du processus : 349.1 Mo après les imports, 1894.6 Mo après le premier chargement, 1894.6 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 6.9254 | 8.6337 | 9.0842 | 10.6957 | -190.9158 | tenu |
| random_forest | 14.0495 | 15.3979 | 16.0763 | 17.9047 | -183.9237 | tenu |
| xgboost_phase3 | 8.1023 | 9.4335 | 10.0076 | 11.6506 | -189.9924 | tenu |
| lightgbm | 7.5349 | 8.9728 | 9.486 | 11.0219 | -190.5140 | tenu |
| lstm | 22.51 | 23.8017 | 24.3912 | 26.2342 | -175.6088 | tenu |
| lstm_1_reseau | 12.0836 | 13.6324 | 14.2825 | 16.0142 | -185.7175 | tenu |
| cnn1d | 21.6634 | 23.4003 | 24.3054 | 26.1397 | -175.6946 | tenu |

## Comparaison à l'objectif

28 lignes sur 28 (sous-jeu × modèle) ont un p95 inférieur ou égal à 200.0 ms. Le p95 le plus élevé est de 27.7264 ms (FD003 / cnn1d). L'écart est donné en ms : négatif = marge sous l'objectif, positif = dépassement.

## Conditions de mesure

- Date : 2026-12-08 (heure de fin de mesure : 19:51:33)
- Machine : Apple M5 Pro, 15 coeurs logiques, 24.0 Go de mémoire
- Système : macOS-26.6.2-arm64-arm-64bit-Mach-O
- Python 3.13.9 ; paquets : {"numpy": "2.5.3", "pandas": "3.0.6", "scikit-learn": "1.9.1", "xgboost": "3.4.1", "lightgbm": "4.7.0", "torch": "2.15.0", "joblib": "1.6.0"}
- Calcul : 1 coeur (OMP_NUM_THREADS=1, comme l'application ; src.inference regle PyTorch sur 1 coeur)
- Commit du code mesuré : `7d2ad8bf70021a39da92144519931bb7ab500ee0`, arbre de travail propre : True
- Protocole : 12 moteurs de test répartis régulièrement, 20 cycles par moteur répartis du cycle 1 au dernier cycle observe ; 1 appel à froid (le premier après le chargement) à part ; 3 chargements par sous-jeu ; un sous-processus par sous-jeu, sous-jeux mesurés à la suite.
- Charge de la machine (`os.getloadavg`, moyennes sur 1, 5 et 15 minutes), au début puis à la fin de chaque sous-jeu :
  - FD001 : [34.576171875, 25.447265625, 19.83447265625] puis [27.6552734375, 24.36279296875, 19.54541015625]
  - FD002 : [27.6552734375, 24.36279296875, 19.54541015625] puis [22.35302734375, 23.34912109375, 19.26708984375]
  - FD003 : [22.35302734375, 23.34912109375, 19.26708984375] puis [16.8271484375, 22.01611328125, 18.8828125]
  - FD004 : [16.8271484375, 22.01611328125, 18.8828125] puis [15.1962890625, 21.3955078125, 18.71533203125]
  - ATTENTION : charge de la machine supérieure au nombre de coeurs pendant FD001 : temps pessimistes.
  - ATTENTION : charge de la machine supérieure au nombre de coeurs pendant FD002 : temps pessimistes.
  - ATTENTION : charge de la machine supérieure au nombre de coeurs pendant FD003 : temps pessimistes.
  - ATTENTION : charge de la machine supérieure au nombre de coeurs pendant FD004 : temps pessimistes.

## Ce que cette mesure ne dit pas

- Une seule machine, un seul système : un autre ordinateur donnera d'autres temps. Aucune mesure sur le matériel de la démonstration devant le jury, sauf si le jury lance `scripts/rejouer_pour_le_jury.py` sur cette machine.
- Aucune charge concurrente contrôlée : la charge machine relevée ci-dessus montre ce qui tournait en parallèle ; si elle est élevée, les temps sont pessimistes. Aucun test de plusieurs utilisateurs à la fois.
- Aucun réseau ni interface : le temps mesuré est celui du calcul (`predire_au_cycle`), sans Streamlit, sans lecture de fichier importé ni écriture du journal.
- Les temps de préparation et de modèle viennent des chronomètres de `predire_au_cycle` (`time.perf_counter`) ; la latence d'un modèle compte la préparation commune, comptée une fois par appel.
- Le premier chargement est mesuré dans un processus neuf mais le cache disque du système peut déjà contenir les fichiers de modèles (lancements précédents) : ce n'est pas un démarrage machine froide. Les rechargements suivants sont donnés à titre secondaire.
- L'objectif de 200 ms a été écrit pour un autre geste (voir plus haut) : la comparaison est indicative sur le périmètre, exacte sur la valeur et la statistique (p95).
- La mémoire est le pic du processus entier (Python, bibliothèques, données du train du sous-jeu, modèles), pas celle d'un seul modèle.

## Rejouer

```
python scripts/mesurer_performances.py        # régénère ces trois fichiers (quelques minutes)
python scripts/rejouer_pour_le_jury.py        # mesure en direct, moins de 2 minutes, compare à ce fichier
```
