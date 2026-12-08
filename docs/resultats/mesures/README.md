# Mesures de performance de l'inférence en direct

Fichier GÉNÉRÉ par `scripts/mesurer_performances.py` le 2026-12-08 : ne pas le modifier à la main.

- Valeurs agrégées et conditions : [`performances_2026-12-08_1922.json`](performances_2026-12-08_1922.json)
- Données brutes, une ligne par appel et par modèle : [`performances_2026-12-08_1922_brut.csv.gz`](performances_2026-12-08_1922_brut.csv.gz)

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

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 0.759 s ; rechargements suivants (cache disque chaud) : [0.4625, 0.3548] s, médiane 0.4087 s.
- Mémoire maximale du processus : 351.0 Mo après les imports, 1059.0 Mo après le premier chargement, 1066.9 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 6.1385 | 7.3144 | 12.8283 | 22.1183 | -187.1717 | tenu |
| random_forest | 13.0604 | 14.9713 | 25.1363 | 45.826 | -174.8637 | tenu |
| xgboost_phase3 | 7.3865 | 8.3728 | 14.4038 | 24.4429 | -185.5962 | tenu |
| lightgbm | 6.7683 | 7.6927 | 13.4759 | 23.7514 | -186.5241 | tenu |
| lstm | 14.1362 | 16.3372 | 26.2572 | 38.4033 | -173.7428 | tenu |
| lstm_1_reseau | 10.4072 | 12.3075 | 19.788 | 31.5579 | -180.2120 | tenu |
| cnn1d | 21.9728 | 25.1968 | 35.0883 | 48.7916 | -164.9117 | tenu |

### FD002

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 1.5674 s ; rechargements suivants (cache disque chaud) : [1.0084, 0.9616] s, médiane 0.985 s.
- Mémoire maximale du processus : 350.9 Mo après les imports, 1925.0 Mo après le premier chargement, 1925.0 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 7.7765 | 9.7371 | 17.0751 | 26.684 | -182.9249 | tenu |
| random_forest | 15.1532 | 17.0699 | 26.9019 | 36.4515 | -173.0981 | tenu |
| xgboost_phase3 | 9.2063 | 10.6962 | 18.9345 | 28.0306 | -181.0655 | tenu |
| lightgbm | 8.4097 | 10.0826 | 17.8145 | 26.7825 | -182.1855 | tenu |
| lstm | 17.2663 | 19.866 | 31.2179 | 38.7877 | -168.7821 | tenu |
| lstm_1_reseau | 11.633 | 14.1001 | 22.9438 | 31.6979 | -177.0562 | tenu |
| cnn1d | 23.2662 | 25.7848 | 36.8978 | 49.4639 | -163.1022 | tenu |

### FD003

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 0.9995 s ; rechargements suivants (cache disque chaud) : [0.3877, 0.4032] s, médiane 0.3954 s.
- Mémoire maximale du processus : 351.6 Mo après les imports, 1107.3 Mo après le premier chargement, 1116.9 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 6.7735 | 7.2995 | 9.3352 | 14.186 | -190.6648 | tenu |
| random_forest | 15.028 | 14.5933 | 17.0971 | 26.5776 | -182.9029 | tenu |
| xgboost_phase3 | 8.5077 | 8.3199 | 10.4187 | 16.4425 | -189.5813 | tenu |
| lightgbm | 7.5164 | 7.6717 | 9.7336 | 15.6964 | -190.2664 | tenu |
| lstm | 27.1169 | 27.7292 | 31.3286 | 43.9254 | -168.6714 | tenu |
| lstm_1_reseau | 13.5309 | 14.5658 | 17.1657 | 25.1116 | -182.8343 | tenu |
| cnn1d | 29.3542 | 30.373 | 33.8414 | 40.7814 | -166.1586 | tenu |

### FD004

- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) 1.573 s ; rechargements suivants (cache disque chaud) : [1.1578, 1.1559] s, médiane 1.1568 s.
- Mémoire maximale du processus : 351.2 Mo après les imports, 1898.1 Mo après le premier chargement, 1898.1 Mo après les prédictions (un seul jeu de modèles en mémoire).

| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à 200.0 ms | Objectif |
|---|---|---|---|---|---|---|
| reference_naive | 8.648 | 10.6486 | 12.4384 | 17.8383 | -187.5616 | tenu |
| random_forest | 16.7698 | 18.3502 | 20.9717 | 25.4621 | -179.0283 | tenu |
| xgboost_phase3 | 10.0898 | 11.6564 | 13.8994 | 18.7499 | -186.1006 | tenu |
| lightgbm | 9.2869 | 10.9995 | 12.9547 | 17.931 | -187.0453 | tenu |
| lstm | 27.0244 | 27.56 | 30.3374 | 37.5639 | -169.6626 | tenu |
| lstm_1_reseau | 14.1289 | 16.3604 | 19.0442 | 23.7378 | -180.9557 | tenu |
| cnn1d | 26.0902 | 27.7897 | 31.1695 | 34.702 | -168.8305 | tenu |

## Comparaison à l'objectif

28 lignes sur 28 (sous-jeu × modèle) ont un p95 inférieur ou égal à 200.0 ms. Le p95 le plus élevé est de 36.8978 ms (FD002 / cnn1d). L'écart est donné en ms : négatif = marge sous l'objectif, positif = dépassement.

## Conditions de mesure

- Date : 2026-12-08 (heure de fin de mesure : 19:22:01)
- Machine : Apple M5 Pro, 15 coeurs logiques, 24.0 Go de mémoire
- Système : macOS-26.6.2-arm64-arm-64bit-Mach-O
- Python 3.13.9 ; paquets : {"numpy": "2.5.3", "pandas": "3.0.6", "scikit-learn": "1.9.1", "xgboost": "3.4.1", "lightgbm": "4.7.0", "torch": "2.15.0", "joblib": "1.6.0"}
- Calcul : 1 coeur (OMP_NUM_THREADS=1, comme l'application ; src.inference regle PyTorch sur 1 coeur)
- Commit du code mesuré : `2f6b5ddf03c4e95437c400d7ed412b8009a141b9`, arbre de travail propre : False
  - ATTENTION : l'arbre de travail contenait des modifications non commitées, le commit ci-dessus n'est donc pas exactement le code mesuré : mesure NON définitive, à régénérer après le commit.
- Protocole : 12 moteurs de test répartis régulièrement, 20 cycles par moteur répartis du cycle 1 au dernier cycle observe ; 1 appel à froid (le premier après le chargement) à part ; 3 chargements par sous-jeu ; un sous-processus par sous-jeu, sous-jeux mesurés à la suite.
- Charge de la machine (`os.getloadavg`, moyennes sur 1, 5 et 15 minutes), au début puis à la fin de chaque sous-jeu :
  - FD001 : [15.07958984375, 23.4912109375, 21.2578125] puis [13.61669921875, 22.775390625, 21.0419921875]
  - FD002 : [13.61669921875, 22.775390625, 21.0419921875] puis [11.876953125, 21.78515625, 20.7265625]
  - FD003 : [11.876953125, 21.78515625, 20.7265625] puis [10.15673828125, 20.74658203125, 20.3779296875]
  - FD004 : [10.15673828125, 20.74658203125, 20.3779296875] puis [9.13720703125, 19.83642578125, 20.06005859375]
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
