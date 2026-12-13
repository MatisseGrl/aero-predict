# Provenance des modèles et des mesures

Le serveur charge uniquement les quatre familles de fichiers locales de ce dossier. Le code de calcul est dans `server/ml.py`. Les fichiers d’origine appartiennent au projet Aero Predict. Les données de simulation proviennent de NASA C-MAPSS (Saxena et al., *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*, 2008).

| Famille | Origine et transformation |
| --- | --- |
| `FD00X__lstm_g42.pt` à `g46.pt` | Copies des poids de `models/04h`. Cinq réseaux par jeu, chargés en lecture seule sur CPU. |
| `FD00X.ubj` | Booster XGBoost natif extrait du modèle `models/FD00X__xgboost_phase3.joblib` via `get_booster().save_model()`. |
| `FD00X.json` | Empreinte de préparation du même artefact, incluant capteurs, bornes de normalisation et centres de régimes. Le champ `bounds` reprend les bornes brutes de `train_FD00X.txt` pour contrôler les imports. |
| `FD00X.npz` | Copie compressée sans perte des 24 entrées brutes de `data/test_FD00X.txt`, indexées par moteur et classées par numéro de vol. Aucune cible. |

Chaque vol est traité à partir de son historique disponible. La normalisation par régime, la moyenne mobile et l’écart à la moyenne des premières observations suivent les fonctions du projet. Les références initiales utilisent au plus 20 ou 30 observations selon les poids. Le premier relevé complète à gauche les fenêtres courtes. L’estimation correspond à la moyenne des cinq LSTM. Les contributions TreeSHAP expliquent **XGBoost uniquement**. Le groupe 0 est l’âge observé, les autres regroupent les variables d’un même capteur.

## Portée de la simulation

Les références commerciales, les prix et les numéros de série sont fictifs. L’exemple français utilise les historiques de test des unités 248 et 247 du quatrième jeu et 257 du deuxième. Le premier réglage est converti en pieds dans le CSV. Le deuxième est le nombre de Mach et le troisième la commande de manette TRA (valeurs brutes 60 ou 100 dans les fichiers). Les petites fluctuations des réglages dans le CSV reproduisent les mesures publiées.

Le simulateur choisit, parmi les observations d’un régime compatible, un vecteur complet de 21 mesures à un âge comparable, sans dépasser l’âge simulé. Pour un réglage personnalisé il utilise le régime le plus proche selon les mêmes centres que la normalisation. Au-delà des âges disponibles il rééchantillonne les derniers âges observés. La simulation illustre la chaîne de calcul et n’établit aucun effet physique causal d’une commande. Les jeux 1 et 3 sont limités au niveau de la mer. Les jeux 2 et 4 comportent six régimes observés.

## Vérification

Depuis la racine du dossier, lancer `python -m pytest -q tests/test_ml.py tests/test_ml_import.py`. Ces tests utilisent des sorties de référence, contrôlent la causalité et vérifient l’import HTTP sur une base SQLite temporaire. Aucune connexion au dépôt d’origine n’est nécessaire.
