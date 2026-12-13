# Provenance des modèles et des mesures

Le serveur charge uniquement les cinq familles de fichiers locales de ce dossier. Le code de calcul est dans `server/ml.py`. Les fichiers d’origine appartiennent au projet Aero Predict. Les données de simulation proviennent de NASA C-MAPSS (Saxena et al., *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, 2008).

| Famille | Origine et transformation |
| --- | --- |
| `FD00X__lstm_g42.pt` à `g46.pt` | Copies des poids de `models/04h`. Cinq réseaux par jeu, chargés en lecture seule sur CPU. |
| `FD00X.ubj` | Booster XGBoost natif extrait du modèle `models/FD00X__xgboost_phase3.joblib` via `get_booster().save_model()`. |
| `FD00X.json` | Empreinte de préparation du même artefact, incluant capteurs, bornes de normalisation et centres de régimes. Le champ `bounds` reprend les bornes brutes de `train_FD00X.txt` pour contrôler les imports. |
| `FD00X_donneurs.npz`, `rul_test.json` | Trajectoires complètes (3 réglages, 21 capteurs, jusqu'à la panne) des moteurs d'entraînement `train_FD00X.txt`, et durées de vie restantes `RUL_FD00X.txt` du jeu de test. Générés par `construire_donneurs.py`. |
| `FD00X.npz` | Copie compressée sans perte des 24 entrées brutes de `data/test_FD00X.txt`, indexées par moteur et classées par numéro de vol. Aucune cible, aucun capteur supplémentaire. |

Chaque vol est traité à partir de son historique disponible. La normalisation par régime, la moyenne mobile et l’écart à la moyenne des premières observations suivent les fonctions du projet. Les références initiales utilisent au plus 20 ou 30 observations selon les poids. Le premier relevé complète à gauche les fenêtres courtes. L’estimation correspond à la moyenne des cinq LSTM. Les contributions TreeSHAP expliquent **XGBoost uniquement**. Le groupe 0 est l’âge observé, les autres regroupent les variables d’un même capteur.

## Portée de la simulation

Les références commerciales, les prix et les numéros de série sont fictifs. L’exemple français utilise les historiques de test des unités 248 et 247 du quatrième jeu et 257 du deuxième. Le premier réglage est converti en pieds dans le CSV. Le deuxième est le nombre de Mach et le troisième la commande de manette TRA (valeurs brutes 60 ou 100 dans les fichiers). Les petites fluctuations des réglages dans le CSV reproduisent les mesures publiées.

La vraie RUL du jeu de test (`rul_test.json`) sert uniquement à placer un moteur de démonstration sur sa trajectoire, jamais d'entrée aux modèles. Les donneurs sont des moteurs d'entraînement, que les modèles ont vus : les estimations sont donc optimistes, et l'interface le dit dans sa ligne de provenance.

Chaque moteur suit une seule trajectoire de capteurs : celle d'un moteur d'entraînement NASA « donneur » du même sous-jeu, rejouée relevé après relevé. Le donneur est choisi de façon déterministe : sa fin de trajectoire lissée (30 vols) est la plus proche des derniers relevés du moteur, positionné pour avoir la même durée de vie restante (vraie RUL pour un moteur du jeu de test, sinon l'estimation courante). Un moteur neuf démarre au début de vie d'un donneur. Les régimes du donneur sont conservés ; un profil de vol personnalisé est mémorisé mais ne modifie plus les relevés. Chaque relevé reçu passe par les cinq LSTM. Une révision remet le moteur sur le début de vie d'un autre donneur, et les estimations repartent des seuls relevés postérieurs. Les relevés sont rejoués depuis un jeu de simulation et ne proviennent pas d'avions réels. Les jeux 1 et 3 sont limités au niveau de la mer. Les jeux 2 et 4 comportent six régimes observés.

## Vérification

Depuis la racine du dossier, lancer `python -m pytest -q tests/test_ml.py tests/test_ml_import.py`. Ces tests utilisent des sorties de référence, contrôlent la causalité et vérifient l’import HTTP sur une base SQLite temporaire. Aucune connexion au dépôt d’origine n’est nécessaire.
