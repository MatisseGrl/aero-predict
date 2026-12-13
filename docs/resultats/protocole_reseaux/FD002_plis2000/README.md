# Protocole d'évaluation complété pour l'ensemble de 5 LSTM (FD002, découpage 2000)

Ce dossier est **généré** par `scripts/completer_protocole_reseaux.py` (ne pas modifier à la main). Il comble deux manques du protocole d'évaluation ([`docs/protocole_evaluation.md`](../../../protocole_evaluation.md), règle 11 d'`AGENTS.md`, exigence EX-13) pour le modèle retenu : la courbe d'apprentissage (§5) et la classification avec un seuil choisi en validation (§4).

## Conditions du calcul

- Date : 2026-12-09T10:43:41+01:00 ; commit : `b48af1d` ; arbre de travail : propre (hors sorties non commitées de ce script : ?? docs/figures/protocole_reseaux/, ?? docs/resultats/protocole_reseaux/).
- Configuration : celle de `CONFIGS_RESEAUX_RETENUES['FD002']['lstm']` (`src/optimisation_reseaux.py`), validation croisée 5 plis par moteur, **graine du découpage en plis : 2000**, arrêt précoce sur 20 % des moteurs d'entraînement de chaque pli (comme `opt.entrainer_un_pli`). Graines des réseaux : 42, 43, 44, 45, 46 ; ensemble = moyenne de 5 réseau(x).
- Durée mesurée : 4 min 28 s au total sur 10 processus (durée moyenne d'un entraînement complet, hors courbe : 1 min 04 s).

## 1. Prédictions hors pli de la configuration finale

Fichier : [`predictions_hors_pli_FD002.csv.gz`](predictions_hors_pli_FD002.csv.gz) (une ligne par cycle de chaque moteur prédit, colonnes : moteur, cycle, pli, RUL vraie plafonnée à 125, une colonne par graine, l'ensemble).

| Modèle | RMSE hors pli (cycles) |
|---|---|
| LSTM, graine 42 | 9,960 |
| LSTM, graine 43 | 9,879 |
| LSTM, graine 44 | 9,986 |
| LSTM, graine 45 | 10,059 |
| LSTM, graine 46 | 10,026 |
| **Ensemble (5 graine(s))** | **9,528** |

Ensemble hors pli : MAE 6,124, R² 0,9477, biais -0,163 (positif = surestimation), 53759 prédictions.

**Cohérence avec le chiffre archivé** : non faite ici. Le RMSE hors pli archivé du 04h est calculé sur les plis de la graine 42 ; cette exécution utilise les plis de la graine 2000 (la comparaison se fait avec `--graine-plis 42`).

Le chiffre de l'ensemble n'est comparable à aucun chiffre archivé : le 04h mesure l'ensemble sur des découpages neufs (graines 1000 à 1002), pas sur les plis de la graine 2000. Deux découpages différents donnent deux RMSE différents pour les mêmes réseaux.

**Biais de sélection** : le découpage de la graine 2000 n'a servi à aucun choix de configuration. Les graines de découpage utilisées au 04h sont 42 (recherche Optuna) et 1000 à 1002 (confirmation du candidat, ablation, choix de l'ensemble) : vérifié dans `src/`, `scripts/` et `docs/resultats/04h/`. Le RMSE hors pli, les seuils choisis en validation et la courbe d'apprentissage ne dépendent donc pas d'un découpage sur lequel quelque chose a été optimisé.

Réserve : « neuf » veut dire que le *découpage* n'a servi à rien, pas que les *moteurs* sont inconnus : ce sont les mêmes moteurs d'entraînement du sous-jeu que ceux que la recherche Optuna a vus dans d'autres plis. La configuration a été choisie pour bien prédire ces moteurs. Un biais de sélection résiduel est donc possible ; seul le test officiel (moteurs jamais vus) y échappe.

## 2. Classification : « panne dans les N prochains cycles ? »

Classe positive : RUL vraie ≤ N. Décision : alerte si RUL prédite ≤ seuil. Score de classement (ROC, précision moyenne) : −RUL prédite. Seuil **choisi en validation seulement** (`choisir_seuil_alerte`) : parmi les seuils de rappel ≥ 0,95, celui de précision maximale, calculé sur les prédictions hors pli. Le test ne sert qu'à rapporter.

| N | Jeu | Seuil | Positifs | Accuracy | Précision | Rappel | F1 | AUC ROC | Préc. moyenne | VN / FP / FN / VP |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 | validation (hors pli) | 15,0 (défaut = N) | 4160 / 53759 (7,7 %) | 0,989 | 0,941 | 0,916 | 0,928 | 0,999 | 0,985 | 49362 / 237 / 350 / 3810 |
| 15 | validation (hors pli) | 16,2 (choisi en validation) | 4160 / 53759 (7,7 %) | 0,989 | 0,907 | 0,950 | 0,928 | 0,999 | 0,985 | 49194 / 405 / 208 / 3952 |
| 15 | test | 15,0 (défaut = N) | 46 / 259 (17,8 %) | 0,961 | 0,929 | 0,848 | 0,886 | 0,997 | 0,984 | 210 / 3 / 7 / 39 |
| 15 | test | 16,2 (choisi en validation) | 46 / 259 (17,8 %) | 0,973 | 0,915 | 0,935 | 0,925 | 0,997 | 0,984 | 209 / 4 / 3 / 43 |
| 30 | validation (hors pli) | 30,0 (défaut = N) | 8060 / 53759 (15,0 %) | 0,985 | 0,964 | 0,932 | 0,948 | 0,999 | 0,992 | 45419 / 280 / 551 / 7509 |
| 30 | validation (hors pli) | 31,0 (choisi en validation) | 8060 / 53759 (15,0 %) | 0,985 | 0,951 | 0,950 | 0,951 | 0,999 | 0,992 | 45305 / 394 / 401 / 7659 |
| 30 | test | 30,0 (défaut = N) | 61 / 259 (23,6 %) | 0,992 | 0,968 | 1,000 | 0,984 | 1,000 | 0,999 | 196 / 2 / 0 / 61 |
| 30 | test | 31,0 (choisi en validation) | 61 / 259 (23,6 %) | 0,992 | 0,968 | 1,000 | 0,984 | 1,000 | 0,999 | 196 / 2 / 0 / 61 |
| 50 | validation (hors pli) | 50,0 (défaut = N) | 13260 / 53759 (24,7 %) | 0,975 | 0,964 | 0,935 | 0,949 | 0,997 | 0,992 | 40031 / 468 / 865 / 12395 |
| 50 | validation (hors pli) | 51,6 (choisi en validation) | 13260 / 53759 (24,7 %) | 0,976 | 0,951 | 0,950 | 0,951 | 0,997 | 0,992 | 39847 / 652 / 660 / 12600 |
| 50 | test | 50,0 (défaut = N) | 88 / 259 (34,0 %) | 0,988 | 0,989 | 0,977 | 0,983 | 1,000 | 0,999 | 170 / 1 / 2 / 86 |
| 50 | test | 51,6 (choisi en validation) | 88 / 259 (34,0 %) | 0,988 | 0,978 | 0,989 | 0,983 | 1,000 | 0,999 | 169 / 2 / 1 / 87 |

Lecture : l'accuracy est trompeuse (les positifs sont minoritaires : voir la colonne « Positifs » et le protocole §4). Les lignes « validation, seuil choisi » sont **en échantillon** : le seuil a été choisi sur ces mêmes prédictions, leur précision et leur rappel sont donc optimistes ; ce sont les lignes « test » qui disent ce que donne ce seuil sur des moteurs jamais vus. Le test n'a qu'un point par moteur (son dernier cycle, RUL vraie non plafonnée), la validation un point par cycle de chaque moteur : les proportions de positifs ne sont pas comparables (protocole §1, point 5).

Seuils choisis en validation (rappel minimal 0,95) : N = 15 → 16,24 cycles (précision 0,907, rappel 0,950); N = 30 → 31,03 cycles (précision 0,951, rappel 0,950); N = 50 → 51,60 cycles (précision 0,951, rappel 0,950).

Hypothèse à connaître : le seuil est choisi sur les réseaux de la validation croisée (arrêt précoce, 4/5 des moteurs d'entraînement), puis appliqué aux modèles finaux archivés pour le test (nombre d'époques fixe, sans arrêt précoce, tous les moteurs d'entraînement). C'est la pratique habituelle, mais rien ne garantit que les deux régimes donnent des RUL prédites de même échelle.

Fichiers : [`classification_FD002.csv`](classification_FD002.csv), figures [`roc_precision_rappel_N30_FD002.png`](../../../figures/protocole_reseaux/FD002_plis2000/roc_precision_rappel_N30_FD002.png) et [`confusion_N30_FD002.png`](../../../figures/protocole_reseaux/FD002_plis2000/confusion_N30_FD002.png).

Prédictions de test lues : `docs/resultats/04h/04h_fd002_test_dernier_cycle.csv` (colonne `lstm_5_graines`, moyenne des colonnes `lstm_g<graine>` des graines retenues, vérifiée ; 259 moteurs, RUL vraie relue de `RUL_FD002.txt` par le lecteur du projet et recoupée avec le fichier).

## 3. Courbe d'apprentissage (nombre de moteurs d'entraînement)

Pour chaque pli, le LSTM est entraîné sur 1/8, 1/4, 1/2, 3/4 puis la totalité des moteurs d'entraînement du pli (sous-ensembles emboîtés, tirage à graine fixe), avec la même validation à chaque taille : les moteurs de validation du pli. Graine(s) de réseau : 42 (une seule par défaut, pour tenir le coût ; les 5 plis donnent déjà 5 tirages de moteurs par taille). L'erreur d'entraînement est mesurée sur les moteurs qui ajustent les poids (pas ceux de l'arrêt précoce).

| Moteurs d'entraînement (moyenne) | RMSE entraînement | RMSE validation | MAE entraînement | MAE validation | R² entraînement | R² validation |
|---|---|---|---|---|---|---|
| 26,0 | 10,686 ± 2,441 | 14,351 ± 1,602 | 7,242 | 9,713 | 0,9307 | 0,8798 |
| 52,0 | 9,471 ± 0,792 | 11,285 ± 0,129 | 6,339 | 7,524 | 0,9480 | 0,9266 |
| 104,0 | 8,989 ± 0,452 | 10,747 ± 0,420 | 6,213 | 7,185 | 0,9533 | 0,9333 |
| 156,0 | 8,993 ± 0,401 | 10,627 ± 0,312 | 5,986 | 6,967 | 0,9533 | 0,9349 |
| 208,0 | 8,455 ± 0,284 | 9,961 ± 0,210 | 5,642 | 6,478 | 0,9588 | 0,9428 |

Règle de lecture (écrite avant la mesure) : baisse du RMSE de validation entre 3/4 et la totalité des moteurs = 0,666 cycle ; seuil 0,3. Constat : le RMSE de validation baisse encore d'au moins 0,3 cycle entre 3/4 et la totalité des moteurs : plus de moteurs aideraient. À 100 % des moteurs, le RMSE de validation dépasse celui d'entraînement de 1,506 cycle (écart entraînement / validation, à lire avec la barre d'écart-type entre plis).

Fichiers : [`courbe_apprentissage_FD002.csv`](courbe_apprentissage_FD002.csv) (une ligne par pli, graine et taille), [`courbe_apprentissage_resume_FD002.csv`](courbe_apprentissage_resume_FD002.csv), figure [`courbe_apprentissage_FD002.png`](../../../figures/protocole_reseaux/FD002_plis2000/courbe_apprentissage_FD002.png).

## Ce qui reste non fait

| Élément | État | Raison |
|---|---|---|
| Autres sous-jeux | selon le contenu de l'index | Un sous-jeu et un découpage par lancement (`--sous-jeu`, `--graine-plis`) : voir `../README.md` pour ceux qui ont été calculés. |
| CNN 1D | non fait | Coût, et le CNN 1D n'est pas le modèle retenu (l'ensemble retenu est celui de 5 LSTM) : la courbe et la classification n'ont pas été calculées pour lui. |
| Classifieur dédié (protocole §4, 2e méthode) | non fait | Seule la lecture « alerte si RUL prédite ≤ seuil » du modèle de régression est faite ici ; un réseau entraîné directement sur l'étiquette 0/1 n'a pas été entraîné. |
| Stabilité des seuils d'un découpage à l'autre | non fait | Un seul découpage (graine 2000) est calculé ici : on ne sait pas de combien les seuils choisis changeraient avec un autre. |

## Reproduire

```bash
python scripts/completer_protocole_reseaux.py --sous-jeu FD002 --graine-plis 2000 --processus 10
```

Versions : python 3.13.9, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, torch 2.15.0, matplotlib 3.11.2.
