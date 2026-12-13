# ADR-0011 : Référence de reproduction par plateforme pour XGBoost final, à la place de la tolérance de l'ADR-0009

**Statut** : Proposée
**Date** : 2026-12-08
**Décideurs** : proposé par Benjamin (avec Claude Code), à valider par l'équipe
**Remplace** : les décisions 1 et 2 de l'[ADR-0009](0009-tolerance-xgboost-et-environnement-fige.md) (tolérance de 0,10 / 12,0 et chiffre unique à citer). Sa décision 3 (versions figées dans `requirements-lock.txt`) reste en vigueur.

## Contexte

L'ADR-0009 remplaçait l'égalité stricte du contrôle de XGBoost final sur FD001 par une tolérance de 0,10 de RMSE et de 12,0 de score NASA autour de 12,73 / 223,5. Elle s'appuyait sur deux machines et listait elle-même son risque : « une troisième machine peut sortir de l'intervalle sans régression du code ».

Le 2026-12-08, le projet a été exécuté pour la première fois sur une machine qui n'appartient à aucun membre : un runner GitHub (Linux x86_64, Python 3.13, versions de `requirements-lock.txt`), commit `537a519`, [run 48139892410](https://github.com/MatisseGrl/aero-predict/actions/runs/48139892410). Constats :

- la suite de tests passe sur un clone neuf : 181 réussis, 67 sautés (les mêmes nombres que sur le Mac sans modèles) ;
- `scripts/generer_predictions_arbres.py --sous-jeux FD001` s'arrête en erreur sur le contrôle de XGBoost final.

| Modèle (FD001, test officiel) | Machine de Matisse | Mac Apple M5 Pro (Darwin arm64) | Runner GitHub (Linux x86_64) |
|---|---|---|---|
| Référence naïve | 43,07 | identique | identique |
| Random Forest final | 13,14 / 243,3 / 3 | identique | identique |
| XGBoost, réglages de base, 31 variables | 13,10 / 237,0 / 2 | identique | identique |
| **XGBoost final (réglages 04f)** | **12,73 / 223,5 / 2** | **12,78 / 232,5 / 2** | **12,44 / 210,1 / 2** |
| LightGBM final | 12,76 / 234,6 / 3 | identique | non atteint (arrêt avant) |

Lecture : RMSE / score NASA / moteurs surestimés de plus de 20 cycles. La plateforme de la machine de Matisse n'a pas été relevée. Le chiffre du Mac vient du fichier de prédictions daté du 2026-11-07, retrouvé à l'identique le 2026-12-08 par un rejeu complet sur une copie propre du commit `a3bb43b`. Les valeurs non arrondies sont dans `scripts/generer_predictions_arbres.py`.

L'écart de la mesure Linux à la référence est de 0,29 de RMSE et de 13,4 de score NASA : il sort de la tolérance de l'ADR-0009. L'hypothèse de cette ADR (« l'écart entre machines tient dans 0,10 ») est donc infirmée. La cause n'est pas établie. Une hypothèse, non vérifiée : le tirage du sous-échantillonnage des réglages finaux (`subsample` 0,58, `colsample_bytree` 0,87) dépend de la plateforme. Le fait qui la soutient : sans ces réglages, XGBoost redonne les mêmes chiffres sur les trois machines.

Deux conséquences pratiques avaient échappé à l'ADR-0009 :

- un membre ou un repreneur qui prépare la démonstration sur une plateforme jamais mesurée (Windows, par exemple) peut être arrêté par une erreur qui ne signale aucun défaut du code ;
- l'étendue observée sur une seule exécution par machine (0,34 de RMSE) est du même ordre que les écarts entre modèles à arbres sur FD001 (LightGBM 12,76, Random Forest 13,14).

## Décision

1. Le contrôle de reproduction sert à détecter une régression du code, pas à mesurer la variance du modèle. Pour XGBoost final sur FD001, la référence est donnée **par plateforme**, la clé étant `(platform.system(), platform.machine())` : `REFERENCES_FD001_FINAL_PAR_PLATEFORME` dans `scripts/generer_predictions_arbres.py`, une seule définition, importée par `scripts/rejouer_pour_le_jury.py` et par les tests. Deux plateformes sont référencées : Darwin arm64 et Linux x86_64.
2. Sur une plateforme référencée, le contrôle est serré : 0,005 de RMSE et 0,1 de score NASA (`TOLERANCE_ARRONDI_RMSE`, `TOLERANCE_ARRONDI_NASA`, des écarts d'arrondi de lecture), égalité stricte du nombre de surestimés. Un écart est une régression : le script s'arrête avec un message qui le dit.
3. Sur une plateforme non référencée, le script ne s'arrête plus. Il affiche les chiffres obtenus, leur écart à la référence d'origine et aux plateformes connues, écrit dans les métadonnées du modèle qu'aucun contrôle de régression n'a été possible (`controle_reproduction`), et indique comment ajouter la référence de cette plateforme.
4. Les contrôles par égalité stricte des autres modèles sont conservés. Si un autre modèle montre un écart sur une plateforme, il reçoit une ligne dans la même table.
5. L'intégration continue (`.github/workflows/tests.yml`) rejoue à chaque push, sur Linux x86_64 : la suite de tests, les arbres de FD001 avec ces contrôles, puis l'ensemble de 5 LSTM (poids versionnés) comparé à 11,16 / 227,2.
6. Les documents citent pour XGBoost final sur FD001 les trois valeurs mesurées, chacune avec sa machine. La démonstration tourne sur le Mac et montre 12,78.

## Alternatives envisagées

- **Élargir la tolérance** (à 0,35 ou plus) : écartée. Le seuil serait fixé après la mesure pour la faire passer, et il ne distinguerait plus XGBoost final de XGBoost à réglages de base (13,10, soit 0,32 d'écart avec la référence du Mac).
- **Garder la tolérance de l'ADR-0009 et accepter l'échec sous Linux** : écartée, l'intégration continue resterait en échec permanent et ne signalerait plus rien.
- **Rendre XGBoost indépendant de la plateforme** (`subsample` et `colsample_bytree` à 1) : écartée pour la même raison que dans l'ADR-0009, cela change les réglages finaux et tous les chiffres publiés des arbres. C'est la piste à étudier si XGBoost devait devenir le modèle retenu.
- **Fixer la plateforme par une image Docker** : non réalisable dans le périmètre livré (Docker n'est pas livré, [ADR-0010](0010-perimetre-de-la-livraison-finale.md)). C'est la réponse complète au problème, recommandée à un repreneur.
- **Retirer le contrôle de XGBoost final** : écartée, plus rien ne détecterait une régression de ce modèle.

## Conséquences

**Positives** :
- Sur le Mac de démonstration et sur Linux, le contrôle de XGBoost final est plus sévère qu'avant (0,005 au lieu de 0,10) et couvre aussi le RMSE contre la RUL plafonnée et le RMSE de validation croisée dans `tests/test_evaluation_sous_jeu.py`.
- L'intégration continue redevient un signal : un échec y désigne une régression, sur une machine que personne dans l'équipe ne contrôle.
- La préparation de la démonstration n'est plus bloquée sur une plateforme inconnue.

**Négatives / coûts acceptés** (obligatoire) :
- Sur une plateforme non référencée, aucune régression de XGBoost final n'est détectée. C'est probablement le cas de la machine d'origine de Matisse, dont la plateforme n'a pas été relevée : le chiffre historique 12,73 n'est plus contrôlé par aucun test.
- Un même modèle a trois valeurs publiées. Tout classement des modèles à arbres sur FD001 fondé sur une seule exécution est fragile : LightGBM (12,76) se trouve à l'intérieur de l'étendue de XGBoost (12,44 à 12,78).
- La cause de l'écart reste non établie ; la table décrit un symptôme.
- La table est à mettre à jour à chaque changement de version de XGBoost ou de plateforme, à la main.
- Les valeurs Linux du RMSE plafonné (11,04) et du RMSE de validation croisée (9,157) ont été lues dans un journal à 2 et 3 décimales ; elles sont à remplacer par les valeurs complètes de l'artefact du prochain run.
- LightGBM n'a pas encore été mesuré sous Linux : son contrôle par égalité stricte peut échouer au prochain run.
- Les fichiers de la démonstration n'ont été produits que sur une plateforme. Les chiffres des arbres de FD002 à FD004 n'ont aucune mesure sur une autre machine.

## Complément du 2026-12-08 (seconde exécution sous Linux)

Ajouté après la publication de cette ADR, sans modifier ce qui précède.

L'intégration continue a tourné sur les commits `2291fa0` et `eeb8a77` ([run 48150383247](https://github.com/MatisseGrl/aero-predict/actions/runs/48150383247)), avec le contrôle décrit ci-dessus : les deux jobs ont réussi.

- XGBoost final redonne sur Linux x86_64 exactement les valeurs de la première exécution (12,4432 / 210,149 / 2) : le contrôle de la plateforme référencée passe.
- LightGBM final, atteint pour la première fois sous Linux, redonne 12,76 / 234,6 / 3, à l'identique : la conséquence négative « son contrôle par égalité stricte peut échouer » ne s'est pas réalisée.
- L'ensemble de 5 LSTM, rejoué sous Linux à partir des poids versionnés, redonne 11,16 / 227,2, identique au rapport.
- Comparaison cycle par cycle des 13 096 prédictions de test de FD001 (artefact `predictions-fd001-linux-x86_64` contre les fichiers du Mac) : identiques pour LightGBM et la référence naïve, à 4e-14 près pour Random Forest ; différentes sur toutes les lignes pour XGBoost final, avec un écart maximal de 10,6 cycles sur une même prédiction. L'écart entre plateformes n'est donc pas un arrondi : ce sont d'autres arbres.
- Les valeurs Linux du RMSE plafonné et du RMSE de validation croisée, lues dans un journal à 2 et 3 décimales, sont remplacées dans `scripts/generer_predictions_arbres.py` par leurs valeurs complètes, lues dans le fichier de métadonnées de l'artefact (11,0415 et 9,1573).
