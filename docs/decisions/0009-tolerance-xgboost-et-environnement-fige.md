# ADR-0009 : Tolérance documentée pour XGBoost final sur FD001, et environnement figé

**Statut** : Proposée
**Date** : 2026-12-08
**Décideurs** : proposé par Benjamin (avec Claude Code), à valider par l'équipe

## Contexte

`scripts/generer_predictions_arbres.py` contrôlait par égalité stricte que XGBoost FD001 (31 variables, réglages finaux, 1 cœur) redonne un RMSE test de 12,73 et un score NASA de 223,5 (`ATTENDU_FD001_FINAL`). Avec `subsample` < 1, XGBoost ne construit pas les mêmes arbres d'une machine à l'autre. Quatre mesures existent :

| Machine | Cœurs | RMSE test | Score NASA | Surestimés (> 20) |
|---|---|---|---|---|
| Matisse, 16 cœurs (notebook 04g) | tous | 12,70 | 220,0 | non documenté |
| Matisse, 16 cœurs | 4 | 12,78 | non documenté | non documenté |
| Matisse, 16 cœurs | 1 | 12,73 | 223,5 | 2 |
| Apple M5 Pro, arm64, xgboost 3.4.1 (mesuré le 2026-12-08, 0,6 s) | 1 | 12,78 | 232,5 | 2 |

Sur ce dernier Mac, le contrôle échouait : `scripts/preparer_demo.py` s'arrêtait à l'étape des arbres, et la recette ne se rejouait pas depuis le dépôt. Un commentaire du script affirmait que « sur 1 cœur, le résultat ne dépend plus de la machine », ce que la dernière ligne contredit. Le même jour, sur le même Mac, Random Forest (13,14 / 243,3 / 3), LightGBM (12,76 / 234,6 / 3) et XGBoost à réglages de base (19,70 / 852,9 / 9 et 13,10 / 237,0 / 2) redonnent leurs chiffres publiés à l'identique. Aucune version de paquet n'était fixée (`requirements.txt` sans version), et il listait six paquets que aucun fichier du dépôt n'importe (seaborn, shap, fastapi, uvicorn, sqlalchemy, mlflow ; vérifié par grep, notebooks compris).

## Décision

1. Le contrôle de XGBoost final sur FD001, et lui seul, devient un contrôle à tolérance : écart absolu au chiffre de référence (12,73 / 223,5) d'au plus **0,10** de RMSE et **12,0** de score NASA (`TOLERANCE_RMSE_XGBOOST_FINAL`, `TOLERANCE_NASA_XGBOOST_FINAL`, définies une seule fois dans `scripts/generer_predictions_arbres.py` et importées par `tests/test_evaluation_sous_jeu.py`). Le script affiche la valeur mesurée et l'écart. Le nombre de surestimés (2) reste contrôlé par égalité stricte. Random Forest, LightGBM et les versions à réglages de base gardent l'égalité stricte.
2. Les documents continuent de citer **12,73 / 223,5** comme chiffre de référence de XGBoost final sur FD001, avec la mention « 12,78 / 232,5 sur le Mac arm64 de génération de la démo ».
3. `requirements-lock.txt` fige les versions des paquets importés par le code, relevées avec `importlib.metadata` (Python 3.13.9, macOS arm64, 2026-12-08). `requirements.txt` ne garde que ce que le code importe.

Les tolérances valent environ 2 fois (RMSE) et 1,3 fois (score NASA) l'écart maximal observé à la référence (0,05 et 9,0). Une régression est refusée : XGBoost à réglages de base donne 13,10 / 237,0 sur FD001, soit des écarts de 0,37 et 13,5.

## Alternatives envisagées

- **Garder l'égalité stricte et fixer la machine de génération** : écartée, elle impose à chaque contributeur et au jury la machine de Matisse, et la recette reste cassée ailleurs.
- **Remplacer la référence par 12,78 / 232,5** : écartée, elle déplace le contrôle vers la machine de Benjamin et casse sur celle de Matisse (écart inverse), sans régler la dépendance.
- **Retirer le contrôle sur XGBoost final** (ce qui avait été fait hors dépôt pour générer les fichiers de la démo) : écartée, plus rien ne détecterait une vraie régression de ce modèle.
- **Rendre XGBoost déterministe (`subsample` = 1)** : écartée, cela change les réglages finaux d'Optuna (notebooks 04f et 04g) et les chiffres publiés.

## Conséquences

**Positives** :
- `scripts/generer_predictions_arbres.py` passe sur les mesures connues et échoue sur une régression de l'ordre de celle des réglages de base.
- `tests/test_evaluation_sous_jeu.py` utilise la même tolérance (une définition) : pour XGBoost FD001, RMSE brut, RMSE contre la RUL plafonnée et RMSE de validation croisée sont contrôlés à cet écart. Les deux derniers (11,46 et 9,12) sont ceux des fichiers générés sur le Mac arm64 : la tolérance leur est extrapolée, sans mesure de leur dispersion.
- Les versions exactes de l'environnement de génération sont écrites dans le dépôt.

**Négatives / coûts acceptés** (obligatoire) :
- La tolérance est fondée sur quatre mesures sur deux machines ; une troisième machine peut sortir de l'intervalle sans régression du code. La cause de l'écart (calcul en virgule flottante propre à la plateforme combiné à `subsample` < 1) reste non démontrée.
- Le contrôle de XGBoost final est moins sévère que les autres : un changement de code qui dégraderait le RMSE de moins de 0,10 ou le score NASA de moins de 12,0 passe sans alerte.
- Le chiffre publié (12,73) n'est pas celui des fichiers de la démo générés sur le Mac arm64 (12,78) ; les documents doivent porter les deux.
- La tolérance de 0,10 appliquée au RMSE plafonné (11,46) et à la validation croisée (9,12) n'est pas fondée sur une mesure entre machines : sur les fichiers de Matisse, ces deux chiffres peuvent sortir de l'intervalle.
- `requirements-lock.txt` fige les paquets importés, pas leurs dépendances indirectes, et a été produit sur macOS arm64 seulement : il ne garantit pas un environnement identique sous Windows ou Linux.
- Retirer `jupyter`, `seaborn`, `shap`, `fastapi`, `uvicorn`, `sqlalchemy` et `mlflow` de `requirements.txt` oblige à les réajouter si la Phase 5 (explicabilité) ou la Phase 6 (plateforme) est réalisée.
