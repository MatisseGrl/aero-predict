# Protocole d'évaluation complété pour l'ensemble de 5 LSTM (FD001, découpage 2000)

Ce dossier est **généré** par `scripts/completer_protocole_reseaux.py` (ne pas modifier à la main). Il comble deux manques du protocole d'évaluation ([`docs/protocole_evaluation.md`](../../../protocole_evaluation.md), règle 11 d'`AGENTS.md`, exigence EX-13) pour le modèle retenu : la courbe d'apprentissage (§5) et la classification avec un seuil choisi en validation (§4).

## Conditions du calcul

- Date : 2026-12-09T10:40:04+01:00 ; commit : `b48af1d` ; arbre de travail : propre.
- Configuration : celle de `CONFIGS_RESEAUX_RETENUES['FD001']['lstm']` (`src/optimisation_reseaux.py`), validation croisée 5 plis par moteur, **graine du découpage en plis : 2000**, arrêt précoce sur 20 % des moteurs d'entraînement de chaque pli (comme `opt.entrainer_un_pli`). Graines des réseaux : 42, 43, 44, 45, 46 ; ensemble = moyenne de 5 réseau(x).
- Durée mesurée : 1 min 53 s au total sur 10 processus (durée moyenne d'un entraînement complet, hors courbe : 24 s).

## 1. Prédictions hors pli de la configuration finale

Fichier : [`predictions_hors_pli_FD001.csv.gz`](predictions_hors_pli_FD001.csv.gz) (une ligne par cycle de chaque moteur prédit, colonnes : moteur, cycle, pli, RUL vraie plafonnée à 125, une colonne par graine, l'ensemble).

| Modèle | RMSE hors pli (cycles) |
|---|---|
| LSTM, graine 42 | 8,159 |
| LSTM, graine 43 | 7,928 |
| LSTM, graine 44 | 9,055 |
| LSTM, graine 45 | 8,576 |
| LSTM, graine 46 | 8,647 |
| **Ensemble (5 graine(s))** | **7,782** |

Ensemble hors pli : MAE 4,700, R² 0,9651, biais -0,056 (positif = surestimation), 20631 prédictions.

**Cohérence avec le chiffre archivé** : non faite ici. Le RMSE hors pli archivé du 04h est calculé sur les plis de la graine 42 ; cette exécution utilise les plis de la graine 2000 (la comparaison se fait avec `--graine-plis 42`).

Le chiffre de l'ensemble n'est comparable à aucun chiffre archivé : le 04h mesure l'ensemble sur des découpages neufs (graines 1000 à 1002), pas sur les plis de la graine 2000. Deux découpages différents donnent deux RMSE différents pour les mêmes réseaux.

**Biais de sélection** : le découpage de la graine 2000 n'a servi à aucun choix de configuration. Les graines de découpage utilisées au 04h sont 42 (recherche Optuna) et 1000 à 1002 (confirmation du candidat, ablation, choix de l'ensemble) : vérifié dans `src/`, `scripts/` et `docs/resultats/04h/`. Le RMSE hors pli, les seuils choisis en validation et la courbe d'apprentissage ne dépendent donc pas d'un découpage sur lequel quelque chose a été optimisé.

Réserve : « neuf » veut dire que le *découpage* n'a servi à rien, pas que les *moteurs* sont inconnus : ce sont les mêmes moteurs d'entraînement du sous-jeu que ceux que la recherche Optuna a vus dans d'autres plis. La configuration a été choisie pour bien prédire ces moteurs. Un biais de sélection résiduel est donc possible ; seul le test officiel (moteurs jamais vus) y échappe.

## 2. Classification : « panne dans les N prochains cycles ? »

Classe positive : RUL vraie ≤ N. Décision : alerte si RUL prédite ≤ seuil. Score de classement (ROC, précision moyenne) : −RUL prédite. Seuil **choisi en validation seulement** (`choisir_seuil_alerte`) : parmi les seuils de rappel ≥ 0,95, celui de précision maximale, calculé sur les prédictions hors pli. Le test ne sert qu'à rapporter.

| N | Jeu | Seuil | Positifs | Accuracy | Précision | Rappel | F1 | AUC ROC | Préc. moyenne | VN / FP / FN / VP |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 | validation (hors pli) | 15,0 (défaut = N) | 1600 / 20631 (7,8 %) | 0,993 | 0,956 | 0,948 | 0,952 | 0,999 | 0,992 | 18962 / 69 / 83 / 1517 |
| 15 | validation (hors pli) | 15,1 (choisi en validation) | 1600 / 20631 (7,8 %) | 0,992 | 0,953 | 0,950 | 0,951 | 0,999 | 0,992 | 18956 / 75 / 80 / 1520 |
| 15 | test | 15,0 (défaut = N) | 10 / 100 (10,0 %) | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 90 / 0 / 0 / 10 |
| 15 | test | 15,1 (choisi en validation) | 10 / 100 (10,0 %) | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 90 / 0 / 0 / 10 |
| 30 | validation (hors pli) | 30,0 (défaut = N) | 3100 / 20631 (15,0 %) | 0,989 | 0,972 | 0,955 | 0,963 | 0,999 | 0,995 | 17446 / 85 / 141 / 2959 |
| 30 | validation (hors pli) | 29,8 (choisi en validation) | 3100 / 20631 (15,0 %) | 0,989 | 0,973 | 0,952 | 0,962 | 0,999 | 0,995 | 17450 / 81 / 149 / 2951 |
| 30 | test | 30,0 (défaut = N) | 25 / 100 (25,0 %) | 0,990 | 0,962 | 1,000 | 0,980 | 0,999 | 0,997 | 74 / 1 / 0 / 25 |
| 30 | test | 29,8 (choisi en validation) | 25 / 100 (25,0 %) | 0,990 | 0,962 | 1,000 | 0,980 | 0,999 | 0,997 | 74 / 1 / 0 / 25 |
| 50 | validation (hors pli) | 50,0 (défaut = N) | 5100 / 20631 (24,7 %) | 0,984 | 0,975 | 0,958 | 0,967 | 0,999 | 0,996 | 15408 / 123 / 212 / 4888 |
| 50 | validation (hors pli) | 49,3 (choisi en validation) | 5100 / 20631 (24,7 %) | 0,983 | 0,979 | 0,951 | 0,965 | 0,999 | 0,996 | 15428 / 103 / 252 / 4848 |
| 50 | test | 50,0 (défaut = N) | 33 / 100 (33,0 %) | 0,980 | 1,000 | 0,939 | 0,969 | 0,999 | 0,997 | 67 / 0 / 2 / 31 |
| 50 | test | 49,3 (choisi en validation) | 33 / 100 (33,0 %) | 0,970 | 1,000 | 0,909 | 0,952 | 0,999 | 0,997 | 67 / 0 / 3 / 30 |

Lecture : l'accuracy est trompeuse (les positifs sont minoritaires : voir la colonne « Positifs » et le protocole §4). Les lignes « validation, seuil choisi » sont **en échantillon** : le seuil a été choisi sur ces mêmes prédictions, leur précision et leur rappel sont donc optimistes ; ce sont les lignes « test » qui disent ce que donne ce seuil sur des moteurs jamais vus. Le test n'a qu'un point par moteur (son dernier cycle, RUL vraie non plafonnée), la validation un point par cycle de chaque moteur : les proportions de positifs ne sont pas comparables (protocole §1, point 5).

Seuils choisis en validation (rappel minimal 0,95) : N = 15 → 15,09 cycles (précision 0,953, rappel 0,950); N = 30 → 29,85 cycles (précision 0,973, rappel 0,952); N = 50 → 49,34 cycles (précision 0,979, rappel 0,951).

Hypothèse à connaître : le seuil est choisi sur les réseaux de la validation croisée (arrêt précoce, 4/5 des moteurs d'entraînement), puis appliqué aux modèles finaux archivés pour le test (nombre d'époques fixe, sans arrêt précoce, tous les moteurs d'entraînement). C'est la pratique habituelle, mais rien ne garantit que les deux régimes donnent des RUL prédites de même échelle.

Fichiers : [`classification_FD001.csv`](classification_FD001.csv), figures [`roc_precision_rappel_N30_FD001.png`](../../../figures/protocole_reseaux/FD001_plis2000/roc_precision_rappel_N30_FD001.png) et [`confusion_N30_FD001.png`](../../../figures/protocole_reseaux/FD001_plis2000/confusion_N30_FD001.png).

Prédictions de test lues : `docs/resultats/04h/04h_test_dernier_cycle.csv` (colonne `lstm_5_graines`, moyenne des colonnes `lstm_g<graine>` des graines retenues, vérifiée ; 100 moteurs, RUL vraie relue de `RUL_FD001.txt` par le lecteur du projet et recoupée avec le fichier).

## 3. Courbe d'apprentissage (nombre de moteurs d'entraînement)

Pour chaque pli, le LSTM est entraîné sur 1/8, 1/4, 1/2, 3/4 puis la totalité des moteurs d'entraînement du pli (sous-ensembles emboîtés, tirage à graine fixe), avec la même validation à chaque taille : les moteurs de validation du pli. Graine(s) de réseau : 42 (une seule par défaut, pour tenir le coût ; les 5 plis donnent déjà 5 tirages de moteurs par taille). L'erreur d'entraînement est mesurée sur les moteurs qui ajustent les poids (pas ceux de l'arrêt précoce).

| Moteurs d'entraînement (moyenne) | RMSE entraînement | RMSE validation | MAE entraînement | MAE validation | R² entraînement | R² validation |
|---|---|---|---|---|---|---|
| 10,0 | 8,451 ± 1,688 | 14,396 ± 4,362 | 6,171 | 10,016 | 0,9572 | 0,8691 |
| 20,0 | 7,876 ± 1,201 | 10,597 ± 0,839 | 5,272 | 7,070 | 0,9635 | 0,9348 |
| 40,0 | 7,749 ± 0,792 | 9,388 ± 0,867 | 5,250 | 6,463 | 0,9650 | 0,9487 |
| 60,0 | 5,509 ± 0,536 | 7,808 ± 1,231 | 3,497 | 4,837 | 0,9823 | 0,9640 |
| 80,0 | 6,178 ± 0,863 | 8,159 ± 0,886 | 4,076 | 5,208 | 0,9775 | 0,9611 |

Règle de lecture (écrite avant la mesure) : baisse du RMSE de validation entre 3/4 et la totalité des moteurs = -0,351 cycle ; seuil 0,3. Constat : la courbe est plate à partir de 3/4 des moteurs : ajouter des moteurs n'apporte pas 0,3 cycle de RMSE (seuil du projet). À 100 % des moteurs, le RMSE de validation dépasse celui d'entraînement de 1,980 cycle (écart entraînement / validation, à lire avec la barre d'écart-type entre plis).

Fichiers : [`courbe_apprentissage_FD001.csv`](courbe_apprentissage_FD001.csv) (une ligne par pli, graine et taille), [`courbe_apprentissage_resume_FD001.csv`](courbe_apprentissage_resume_FD001.csv), figure [`courbe_apprentissage_FD001.png`](../../../figures/protocole_reseaux/FD001_plis2000/courbe_apprentissage_FD001.png).

## Ce qui reste non fait

| Élément | État | Raison |
|---|---|---|
| Autres sous-jeux | selon le contenu de l'index | Un sous-jeu et un découpage par lancement (`--sous-jeu`, `--graine-plis`) : voir `../README.md` pour ceux qui ont été calculés. |
| CNN 1D | non fait | Coût, et le CNN 1D n'est pas le modèle retenu (l'ensemble retenu est celui de 5 LSTM) : la courbe et la classification n'ont pas été calculées pour lui. |
| Classifieur dédié (protocole §4, 2e méthode) | non fait | Seule la lecture « alerte si RUL prédite ≤ seuil » du modèle de régression est faite ici ; un réseau entraîné directement sur l'étiquette 0/1 n'a pas été entraîné. |
| Stabilité des seuils d'un découpage à l'autre | non fait | Un seul découpage (graine 2000) est calculé ici : on ne sait pas de combien les seuils choisis changeraient avec un autre. |

## Reproduire

```bash
python scripts/completer_protocole_reseaux.py --graine-plis 2000 --processus 10
```

Versions : python 3.13.9, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, torch 2.15.0, matplotlib 3.11.2.
