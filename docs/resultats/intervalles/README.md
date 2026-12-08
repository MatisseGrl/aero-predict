# Intervalle autour de la RUL prédite : mesures

Fichier GÉNÉRÉ par `python scripts/calibrer_intervalles.py` : ne pas le modifier à la main. Les données brutes sont les `intervalles_<SOUS_JEU>.json` de ce dossier. Méthode : docstring de `src/intervalle.py`.

- **Arbres** (Random Forest, XGBoost, LightGBM) : intervalle empirique, à 90 % visé. Demi-largeur = erreur absolue que 9 prédictions sur 10 ne dépassent pas sur les moteurs de la validation croisée (chaque moteur d'entraînement prédit par un modèle qui ne l'a pas vu), par tranche de RUL prédite. Intervalle = prédiction ± demi-largeur, borné à 0 en bas.
- **LSTM (5 réseaux)** : enveloppe (minimum, maximum) des 5 prédictions. Elle ne mesure que l'effet de la graine d'entraînement : ce n'est **pas** un intervalle calibré, aucun niveau de confiance n'y est attaché.
- **Couverture sur le test** : part des moteurs du jeu de test officiel dont la vraie RUL au dernier cycle observé (`RUL_FD00X.txt`, non plafonnée) tombe dans l'intervalle. Le test ne sert qu'à cette mesure : rien n'est réglé dessus, et le résultat est publié tel quel, même loin de 90 %.
- **Pourquoi la couverture sur le test peut s'éloigner de 90 %** : la calibration porte sur tous les cycles des moteurs d'entraînement, alors que le test mesure le seul dernier cycle observé de chaque moteur, dont la vraie RUL n'est pas plafonnée ; or les modèles à arbres sont entraînés sur une RUL plafonnée à 125 et ne prédisent presque jamais au-delà. Le nombre de moteurs de test dont la vraie RUL dépasse 125 est donné pour chaque sous-jeu. La méthode n'a pas été retouchée pour rapprocher la couverture de 90 %.
- **Lecture des demi-largeurs** : la tranche « ≥ 100 » est plus étroite que celle de 60 à 100, parce que la cible de validation y est plafonnée à 125 et que ces prédictions sont surtout des débuts de vie. L'erreur citée (« 9 fois sur 10 inférieure à X cycles ») est mesurée contre la RUL plafonnée de la validation, pas contre la vraie RUL non plafonnée du test.

Durée de la dernière exécution du script : 20 s.

## FD001

Mesuré le 2026-12-08 sur le commit `2f6b5dd` (modifications non commitées). Moteurs de test dont la vraie RUL dépasse le plafond de 125 : 11.

Demi-largeur (± cycles) par tranche de RUL prédite : < 30, 30 à 60, 60 à 100, ≥ 100.

| Modèle | Demi-largeurs par tranche | Couverture en validation | Couverture sur le test | Visé | Largeur moyenne sur le test | Moteurs de test |
|---|---|---|---|---|---|---|
| Random Forest | 5,7 / 11,4 / 25,1 / 17,1 | 90 % | 79 % | 90 % | 30,8 cycles | 100 |
| XGBoost | 5,9 / 10,4 / 21,7 / 15,9 | 90 % | 81 % | 90 % | 28,5 cycles | 100 |
| LightGBM | 6,2 / 10,8 / 21,2 / 15,7 | 90 % | 80 % | 90 % | 28,5 cycles | 100 |
| LSTM (5 réseaux), enveloppe non calibrée | sans objet | sans objet | 48 % | aucun | 9,0 cycles | 100 |

## FD002

Mesuré le 2026-12-08 sur le commit `2f6b5dd` (modifications non commitées). Moteurs de test dont la vraie RUL dépasse le plafond de 125 : 57.

Demi-largeur (± cycles) par tranche de RUL prédite : < 30, 30 à 60, 60 à 100, ≥ 100.

| Modèle | Demi-largeurs par tranche | Couverture en validation | Couverture sur le test | Visé | Largeur moyenne sur le test | Moteurs de test |
|---|---|---|---|---|---|---|
| Random Forest | 6,6 / 13,5 / 28,4 / 18,7 | 90 % | 73 % | 90 % | 34,8 cycles | 259 |
| XGBoost | 6,9 / 12,7 / 27,2 / 18,2 | 90 % | 72 % | 90 % | 33,0 cycles | 259 |
| LightGBM | 7,5 / 13,0 / 26,9 / 18,4 | 90 % | 72 % | 90 % | 33,6 cycles | 259 |
| LSTM (5 réseaux), enveloppe non calibrée | sans objet | sans objet | 38 % | aucun | 8,5 cycles | 259 |

## FD003

Mesuré le 2026-12-08 sur le commit `2f6b5dd` (modifications non commitées). Moteurs de test dont la vraie RUL dépasse le plafond de 125 : 15.

Demi-largeur (± cycles) par tranche de RUL prédite : < 30, 30 à 60, 60 à 100, ≥ 100.

| Modèle | Demi-largeurs par tranche | Couverture en validation | Couverture sur le test | Visé | Largeur moyenne sur le test | Moteurs de test |
|---|---|---|---|---|---|---|
| Random Forest | 6,3 / 13,4 / 28,5 / 13,3 | 90 % | 77 % | 90 % | 32,5 cycles | 100 |
| XGBoost | 6,2 / 12,4 / 26,0 / 13,2 | 90 % | 84 % | 90 % | 30,0 cycles | 100 |
| LightGBM | 7,3 / 13,3 / 26,2 / 13,2 | 90 % | 81 % | 90 % | 31,1 cycles | 100 |
| LSTM (5 réseaux), enveloppe non calibrée | sans objet | sans objet | 19 % | aucun | 4,2 cycles | 100 |

## FD004

Mesuré le 2026-12-08 sur le commit `2f6b5dd` (modifications non commitées). Moteurs de test dont la vraie RUL dépasse le plafond de 125 : 67.

Demi-largeur (± cycles) par tranche de RUL prédite : < 30, 30 à 60, 60 à 100, ≥ 100.

| Modèle | Demi-largeurs par tranche | Couverture en validation | Couverture sur le test | Visé | Largeur moyenne sur le test | Moteurs de test |
|---|---|---|---|---|---|---|
| Random Forest | 9,8 / 17,4 / 29,5 / 16,0 | 90 % | 67 % | 90 % | 36,0 cycles | 248 |
| XGBoost | 10,3 / 16,4 / 28,0 / 15,2 | 90 % | 68 % | 90 % | 33,8 cycles | 248 |
| LightGBM | 10,7 / 16,7 / 28,3 / 15,5 | 90 % | 67 % | 90 % | 34,3 cycles | 248 |
| LSTM (5 réseaux), enveloppe non calibrée | sans objet | sans objet | 45 % | aucun | 14,1 cycles | 248 |
