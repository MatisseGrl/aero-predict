# Intervalle autour de la RUL prédite : mesures

Fichier GÉNÉRÉ par `python scripts/calibrer_intervalles.py` : ne pas le modifier à la main. Agrégats : `intervalles_<SOUS_JEU>.json` ; données brutes (une ligne par moteur de test) : `intervalles_<SOUS_JEU>__<modèle>_brut.csv`. Méthode : docstring de `src/intervalle.py`.

- **Arbres** (Random Forest, XGBoost, LightGBM) : intervalle empirique, à 90 % visé. Demi-largeur = erreur absolue que 9 prédictions sur 10 ne dépassent pas sur les moteurs de la validation croisée (chaque moteur d'entraînement prédit par un modèle qui ne l'a pas vu ; plis de la graine 42), par tranche de RUL prédite. Intervalle = prédiction ± demi-largeur, borné à 0 en bas.
- **LSTM (5 réseaux)** : même méthode que les arbres, calibrée sur les prédictions hors pli de l'ensemble (découpage de la graine 2000, qui n'a servi à aucun choix de configuration du réseau, voir `docs/resultats/protocole_reseaux/README.md`). Réserve : ces prédictions viennent de réseaux entraînés avec arrêt précoce sur 4/5 des moteurs d'entraînement de chaque pli, alors que les modèles finaux de la démo tournent à nombre d'époques fixe sur tous les moteurs ; les deux régimes n'ont peut-être pas la même échelle d'erreur, et seule la couverture sur le test le dit après coup.
- **Historique** : avant ce changement (mesure du 2026-12-08, commit ac8a9b2), l'intervalle du LSTM était l'enveloppe des 5 réseaux, non calibrée : couverture sur le test de 48 / 38 / 19 / 45 % (FD001 à FD004). **Le remplacement de l'enveloppe a été décidé après avoir vu cette couverture sur le test.** La méthode n'est pas nouvelle (celle des arbres, fixée avant) et les demi-largeurs du LSTM ne dépendent que de la validation, mais le choix de remplacer a suivi une mesure sur le test : c'est un deuxième regard sur le même jeu de test, donc la couverture publiée du LSTM est un peu moins « neuve » que celle des arbres.
- **Couverture sur le test** : part des moteurs du jeu de test officiel dont la vraie RUL au dernier cycle observé (`RUL_FD00X.txt`, non plafonnée) tombe dans l'intervalle. Le test ne sert qu'à cette mesure : rien n'est réglé dessus, et le résultat est publié tel quel, même loin de 90 %.
- **Pourquoi la couverture sur le test peut s'éloigner de 90 %** : la calibration porte sur tous les cycles des moteurs d'entraînement, alors que le test mesure le seul dernier cycle observé de chaque moteur, dont la vraie RUL n'est pas plafonnée ; or les modèles sont entraînés sur une RUL plafonnée à 125 et ne prédisent presque jamais au-delà. Le nombre de moteurs de test dont la vraie RUL dépasse 125 est donné pour chaque sous-jeu. Pour les arbres, la méthode n'a pas été retouchée pour rapprocher la couverture de 90 %. Pour le LSTM, les demi-largeurs n'ont pas été retouchées non plus, mais le remplacement de l'enveloppe a suivi une mesure sur le test (voir « Historique »).
- **Couverture selon la vraie RUL** : la couverture est aussi donnée séparément pour les moteurs dont la vraie RUL est ≤ 125 et pour ceux dont elle est > 125 (le plafond de la cible d'entraînement), avec l'effectif de chaque strate. C'est une **mesure sur le test, faite une fois quand tout est figé : rien n'est réglé d'après elle**. Hypothèse à tester, non établie : la sous-couverture vient surtout des moteurs dont la vraie RUL dépasse 125 ; les chiffres ci-dessous disent ce que la mesure montre, pas pourquoi. Avec peu de moteurs dans une strate, sa couverture est très incertaine (un moteur de plus ou de moins déplace la valeur de 1 / effectif).
- **Données brutes** : `intervalles_<SOUS_JEU>__<modèle>_brut.csv`, une ligne par moteur de test (vraie RUL, prédiction, bornes, dedans).
- **Lecture des demi-largeurs** : la tranche « ≥ 100 » est plus étroite que celle de 60 à 100, parce que la cible de validation y est plafonnée à 125 et que ces prédictions sont surtout des débuts de vie. L'erreur citée (« 9 fois sur 10 inférieure à X cycles ») est mesurée contre la RUL plafonnée de la validation, pas contre la vraie RUL non plafonnée du test.

Durée de la dernière exécution du script : 233 s.

## FD001

Mesuré le 2026-12-09 sur le commit `51a74ba`. Moteurs de test dont la vraie RUL dépasse le plafond de 125 : 11.

Demi-largeur (± cycles) par tranche de RUL prédite : < 30, 30 à 60, 60 à 100, ≥ 100.

| Modèle | Demi-largeurs par tranche | Couverture en validation | Couverture sur le test | Visé | Largeur moyenne sur le test | Moteurs de test |
|---|---|---|---|---|---|---|
| Random Forest | 5,7 / 11,4 / 25,1 / 17,1 | 90 % | 79 % | 90 % | 30,8 cycles | 100 |
| XGBoost | 5,9 / 10,4 / 21,7 / 15,9 | 90 % | 81 % | 90 % | 28,5 cycles | 100 |
| LightGBM | 6,2 / 10,8 / 21,2 / 15,7 | 90 % | 80 % | 90 % | 28,5 cycles | 100 |
| LSTM (5 réseaux) | 3,4 / 6,5 / 18,1 / 13,8 | 90 % | 77 % | 90 % | 22,2 cycles | 100 |

Couverture sur le test selon la vraie RUL du moteur (effectif de la strate entre parenthèses) :

| Modèle | Vraie RUL ≤ 125 | Vraie RUL > 125 |
|---|---|---|
| Random Forest | 87 % (n = 89) | 18 % (n = 11) |
| XGBoost | 88 % (n = 89) | 27 % (n = 11) |
| LightGBM | 87 % (n = 89) | 27 % (n = 11) |
| LSTM (5 réseaux) | 82 % (n = 89) | 36 % (n = 11) |

## FD002

Mesuré le 2026-12-09 sur le commit `51a74ba`. Moteurs de test dont la vraie RUL dépasse le plafond de 125 : 57.

Demi-largeur (± cycles) par tranche de RUL prédite : < 30, 30 à 60, 60 à 100, ≥ 100.

| Modèle | Demi-largeurs par tranche | Couverture en validation | Couverture sur le test | Visé | Largeur moyenne sur le test | Moteurs de test |
|---|---|---|---|---|---|---|
| Random Forest | 6,6 / 13,5 / 28,4 / 18,7 | 90 % | 73 % | 90 % | 34,8 cycles | 259 |
| XGBoost | 6,9 / 12,7 / 27,2 / 18,2 | 90 % | 72 % | 90 % | 33,0 cycles | 259 |
| LightGBM | 7,5 / 13,0 / 26,9 / 18,4 | 90 % | 72 % | 90 % | 33,6 cycles | 259 |
| LSTM (5 réseaux) | 4,8 / 9,2 / 23,7 / 16,6 | 90 % | 68 % | 90 % | 28,2 cycles | 259 |

Couverture sur le test selon la vraie RUL du moteur (effectif de la strate entre parenthèses) :

| Modèle | Vraie RUL ≤ 125 | Vraie RUL > 125 |
|---|---|---|
| Random Forest | 89 % (n = 202) | 16 % (n = 57) |
| XGBoost | 88 % (n = 202) | 14 % (n = 57) |
| LightGBM | 89 % (n = 202) | 12 % (n = 57) |
| LSTM (5 réseaux) | 83 % (n = 202) | 12 % (n = 57) |

## FD003

Mesuré le 2026-12-09 sur le commit `51a74ba`. Moteurs de test dont la vraie RUL dépasse le plafond de 125 : 15.

Demi-largeur (± cycles) par tranche de RUL prédite : < 30, 30 à 60, 60 à 100, ≥ 100.

| Modèle | Demi-largeurs par tranche | Couverture en validation | Couverture sur le test | Visé | Largeur moyenne sur le test | Moteurs de test |
|---|---|---|---|---|---|---|
| Random Forest | 6,3 / 13,4 / 28,5 / 13,3 | 90 % | 77 % | 90 % | 32,5 cycles | 100 |
| XGBoost | 6,2 / 12,4 / 26,0 / 13,2 | 90 % | 84 % | 90 % | 30,0 cycles | 100 |
| LightGBM | 7,3 / 13,3 / 26,2 / 13,2 | 90 % | 81 % | 90 % | 31,1 cycles | 100 |
| LSTM (5 réseaux) | 5,4 / 9,1 / 20,9 / 11,0 | 90 % | 72 % | 90 % | 23,2 cycles | 100 |

Couverture sur le test selon la vraie RUL du moteur (effectif de la strate entre parenthèses) :

| Modèle | Vraie RUL ≤ 125 | Vraie RUL > 125 |
|---|---|---|
| Random Forest | 88 % (n = 85) | 13 % (n = 15) |
| XGBoost | 93 % (n = 85) | 33 % (n = 15) |
| LightGBM | 91 % (n = 85) | 27 % (n = 15) |
| LSTM (5 réseaux) | 81 % (n = 85) | 20 % (n = 15) |

## FD004

Mesuré le 2026-12-09 sur le commit `51a74ba`. Moteurs de test dont la vraie RUL dépasse le plafond de 125 : 67.

Demi-largeur (± cycles) par tranche de RUL prédite : < 30, 30 à 60, 60 à 100, ≥ 100.

| Modèle | Demi-largeurs par tranche | Couverture en validation | Couverture sur le test | Visé | Largeur moyenne sur le test | Moteurs de test |
|---|---|---|---|---|---|---|
| Random Forest | 9,8 / 17,4 / 29,5 / 16,0 | 90 % | 67 % | 90 % | 36,0 cycles | 248 |
| XGBoost | 10,3 / 16,4 / 28,0 / 15,2 | 90 % | 68 % | 90 % | 33,8 cycles | 248 |
| LightGBM | 10,7 / 16,7 / 28,3 / 15,5 | 90 % | 67 % | 90 % | 34,3 cycles | 248 |
| LSTM (5 réseaux) | 9,2 / 12,8 / 25,7 / 13,5 | 90 % | 67 % | 90 % | 30,0 cycles | 248 |

Couverture sur le test selon la vraie RUL du moteur (effectif de la strate entre parenthèses) :

| Modèle | Vraie RUL ≤ 125 | Vraie RUL > 125 |
|---|---|---|
| Random Forest | 86 % (n = 181) | 15 % (n = 67) |
| XGBoost | 88 % (n = 181) | 13 % (n = 67) |
| LightGBM | 86 % (n = 181) | 15 % (n = 67) |
| LSTM (5 réseaux) | 87 % (n = 181) | 10 % (n = 67) |
