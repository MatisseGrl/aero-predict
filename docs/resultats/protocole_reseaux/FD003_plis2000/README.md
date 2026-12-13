# Protocole d'évaluation complété pour l'ensemble de 5 LSTM (FD003, découpage 2000)

Ce dossier est **généré** par `scripts/completer_protocole_reseaux.py` (ne pas modifier à la main). Il comble deux manques du protocole d'évaluation ([`docs/protocole_evaluation.md`](../../../protocole_evaluation.md), règle 11 d'`AGENTS.md`, exigence EX-13) pour le modèle retenu : la courbe d'apprentissage (§5) et la classification avec un seuil choisi en validation (§4).

## Conditions du calcul

- Date : 2026-12-09T14:05:19+01:00 ; commit : `b48af1d` ; arbre de travail : propre (hors sorties non commitées de ce script : ?? docs/figures/protocole_reseaux/, ?? docs/resultats/protocole_reseaux/).
- Configuration : celle de `CONFIGS_RESEAUX_RETENUES['FD003']['lstm']` (`src/optimisation_reseaux.py`), validation croisée 5 plis par moteur, **graine du découpage en plis : 2000**, arrêt précoce sur 20 % des moteurs d'entraînement de chaque pli (comme `opt.entrainer_un_pli`). Graines des réseaux : 42, 43, 44, 45, 46 ; ensemble = moyenne de 5 réseau(x).
- Durée mesurée : 6 min 31 s au total sur 10 processus (durée moyenne d'un entraînement complet, hors courbe : 1 min 36 s).
- Statut du modèle : les réseaux de FD003 ont été calculés le 2026-11-08 à la demande de Benjamin, en écart à la règle du plan du 2026-11-07 ; la décision de Matisse est attendue et n'est pas enregistrée (`docs/STATUS.md`, entrée du 2026-11-08).

## 1. Prédictions hors pli de la configuration finale

Fichier : [`predictions_hors_pli_FD003.csv.gz`](predictions_hors_pli_FD003.csv.gz) (une ligne par cycle de chaque moteur prédit, colonnes : moteur, cycle, pli, RUL vraie plafonnée à 125, une colonne par graine, l'ensemble).

| Modèle | RMSE hors pli (cycles) |
|---|---|
| LSTM, graine 42 | 8,268 |
| LSTM, graine 43 | 7,988 |
| LSTM, graine 44 | 8,229 |
| LSTM, graine 45 | 7,828 |
| LSTM, graine 46 | 8,065 |
| **Ensemble (5 graine(s))** | **7,602** |

Ensemble hors pli : MAE 4,402, R² 0,9650, biais 0,090 (positif = surestimation), 24720 prédictions.

**Cohérence avec le chiffre archivé** : non faite ici. Le RMSE hors pli archivé du 04h est calculé sur les plis de la graine 42 ; cette exécution utilise les plis de la graine 2000 (la comparaison se fait avec `--graine-plis 42`).

Le chiffre de l'ensemble n'est comparable à aucun chiffre archivé : le 04h mesure l'ensemble sur des découpages neufs (graines 1000 à 1002), pas sur les plis de la graine 2000. Deux découpages différents donnent deux RMSE différents pour les mêmes réseaux.

**Biais de sélection** : le découpage de la graine 2000 n'a servi à aucun choix de configuration. Les graines de découpage utilisées au 04h sont 42 (recherche Optuna) et 1000 à 1002 (confirmation du candidat, ablation, choix de l'ensemble) : vérifié dans `src/`, `scripts/` et `docs/resultats/04h/`. Le RMSE hors pli, les seuils choisis en validation et la courbe d'apprentissage ne dépendent donc pas d'un découpage sur lequel quelque chose a été optimisé.

Réserve : « neuf » veut dire que le *découpage* n'a servi à rien, pas que les *moteurs* sont inconnus : ce sont les mêmes moteurs d'entraînement du sous-jeu que ceux que la recherche Optuna a vus dans d'autres plis. La configuration a été choisie pour bien prédire ces moteurs. Un biais de sélection résiduel est donc possible ; seul le test officiel (moteurs jamais vus) y échappe.

## 2. Classification : « panne dans les N prochains cycles ? »

Classe positive : RUL vraie ≤ N. Décision : alerte si RUL prédite ≤ seuil. Score de classement (ROC, précision moyenne) : −RUL prédite. Seuil **choisi en validation seulement** (`choisir_seuil_alerte`) : parmi les seuils de rappel ≥ 0,95, celui de précision maximale, calculé sur les prédictions hors pli. Le test ne sert qu'à rapporter.

| N | Jeu | Seuil | Positifs | Accuracy | Précision | Rappel | F1 | AUC ROC | Préc. moyenne | VN / FP / FN / VP |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 | validation (hors pli) | 15,0 (défaut = N) | 1600 / 24720 (6,5 %) | 0,990 | 0,944 | 0,891 | 0,917 | 0,998 | 0,979 | 23035 / 85 / 174 / 1426 |
| 15 | validation (hors pli) | 16,7 (choisi en validation) | 1600 / 24720 (6,5 %) | 0,990 | 0,897 | 0,951 | 0,923 | 0,998 | 0,979 | 22945 / 175 / 79 / 1521 |
| 15 | test | 15,0 (défaut = N) | 10 / 100 (10,0 %) | 0,980 | 0,900 | 0,900 | 0,900 | 0,999 | 0,991 | 89 / 1 / 1 / 9 |
| 15 | test | 16,7 (choisi en validation) | 10 / 100 (10,0 %) | 0,980 | 0,900 | 0,900 | 0,900 | 0,999 | 0,991 | 89 / 1 / 1 / 9 |
| 30 | validation (hors pli) | 30,0 (défaut = N) | 3100 / 24720 (12,5 %) | 0,988 | 0,962 | 0,945 | 0,953 | 0,999 | 0,994 | 21505 / 115 / 171 / 2929 |
| 30 | validation (hors pli) | 30,3 (choisi en validation) | 3100 / 24720 (12,5 %) | 0,989 | 0,959 | 0,950 | 0,954 | 0,999 | 0,994 | 21493 / 127 / 155 / 2945 |
| 30 | test | 30,0 (défaut = N) | 20 / 100 (20,0 %) | 0,980 | 0,950 | 0,950 | 0,950 | 0,998 | 0,992 | 79 / 1 / 1 / 19 |
| 30 | test | 30,3 (choisi en validation) | 20 / 100 (20,0 %) | 0,980 | 0,950 | 0,950 | 0,950 | 0,998 | 0,992 | 79 / 1 / 1 / 19 |
| 50 | validation (hors pli) | 50,0 (défaut = N) | 5100 / 24720 (20,6 %) | 0,981 | 0,964 | 0,943 | 0,953 | 0,998 | 0,993 | 19439 / 181 / 293 / 4807 |
| 50 | validation (hors pli) | 50,6 (choisi en validation) | 5100 / 24720 (20,6 %) | 0,981 | 0,958 | 0,950 | 0,954 | 0,998 | 0,993 | 19410 / 210 / 255 / 4845 |
| 50 | test | 50,0 (défaut = N) | 29 / 100 (29,0 %) | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 71 / 0 / 0 / 29 |
| 50 | test | 50,6 (choisi en validation) | 29 / 100 (29,0 %) | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 71 / 0 / 0 / 29 |

Lecture : l'accuracy est trompeuse (les positifs sont minoritaires : voir la colonne « Positifs » et le protocole §4). Les lignes « validation, seuil choisi » sont **en échantillon** : le seuil a été choisi sur ces mêmes prédictions, leur précision et leur rappel sont donc optimistes ; ce sont les lignes « test » qui disent ce que donne ce seuil sur des moteurs jamais vus. Le test n'a qu'un point par moteur (son dernier cycle, RUL vraie non plafonnée), la validation un point par cycle de chaque moteur : les proportions de positifs ne sont pas comparables (protocole §1, point 5).

Seuils choisis en validation (rappel minimal 0,95) : N = 15 → 16,71 cycles (précision 0,897, rappel 0,951); N = 30 → 30,28 cycles (précision 0,959, rappel 0,950); N = 50 → 50,63 cycles (précision 0,958, rappel 0,950).

Hypothèse à connaître : le seuil est choisi sur les réseaux de la validation croisée (arrêt précoce, 4/5 des moteurs d'entraînement), puis appliqué aux modèles finaux archivés pour le test (nombre d'époques fixe, sans arrêt précoce, tous les moteurs d'entraînement). C'est la pratique habituelle, mais rien ne garantit que les deux régimes donnent des RUL prédites de même échelle.

Fichiers : [`classification_FD003.csv`](classification_FD003.csv), figures [`roc_precision_rappel_N30_FD003.png`](../../../figures/protocole_reseaux/FD003_plis2000/roc_precision_rappel_N30_FD003.png) et [`confusion_N30_FD003.png`](../../../figures/protocole_reseaux/FD003_plis2000/confusion_N30_FD003.png).

Prédictions de test lues : `docs/resultats/04h/04h_fd003_test_dernier_cycle.csv` (colonne `lstm_5_graines`, moyenne des colonnes `lstm_g<graine>` des graines retenues, vérifiée ; 100 moteurs, RUL vraie relue de `RUL_FD003.txt` par le lecteur du projet et recoupée avec le fichier).

## 3. Courbe d'apprentissage (nombre de moteurs d'entraînement)

Pour chaque pli, le LSTM est entraîné sur 1/8, 1/4, 1/2, 3/4 puis la totalité des moteurs d'entraînement du pli (sous-ensembles emboîtés, tirage à graine fixe), avec la même validation à chaque taille : les moteurs de validation du pli. Graine(s) de réseau : 42 (une seule par défaut, pour tenir le coût ; les 5 plis donnent déjà 5 tirages de moteurs par taille). L'erreur d'entraînement est mesurée sur les moteurs qui ajustent les poids (pas ceux de l'arrêt précoce).

| Moteurs d'entraînement (moyenne) | RMSE entraînement | RMSE validation | MAE entraînement | MAE validation | R² entraînement | R² validation |
|---|---|---|---|---|---|---|
| 10,0 | 8,972 ± 4,873 | 16,986 ± 8,413 | 6,382 | 11,721 | 0,9392 | 0,7806 |
| 20,0 | 8,110 ± 0,689 | 11,760 ± 1,037 | 5,453 | 7,955 | 0,9606 | 0,9155 |
| 40,0 | 7,258 ± 1,379 | 10,127 ± 1,575 | 4,841 | 6,668 | 0,9669 | 0,9360 |
| 60,0 | 6,468 ± 1,013 | 8,818 ± 0,943 | 4,178 | 5,674 | 0,9736 | 0,9524 |
| 80,0 | 6,443 ± 0,409 | 8,230 ± 0,741 | 3,885 | 4,836 | 0,9748 | 0,9586 |

Règle de lecture (écrite avant la mesure) : baisse du RMSE de validation entre 3/4 et la totalité des moteurs = 0,588 cycle ; seuil 0,3. Constat : le RMSE de validation baisse encore d'au moins 0,3 cycle entre 3/4 et la totalité des moteurs : plus de moteurs aideraient. À 100 % des moteurs, le RMSE de validation dépasse celui d'entraînement de 1,787 cycle (écart entraînement / validation, à lire avec la barre d'écart-type entre plis).

Fichiers : [`courbe_apprentissage_FD003.csv`](courbe_apprentissage_FD003.csv) (une ligne par pli, graine et taille), [`courbe_apprentissage_resume_FD003.csv`](courbe_apprentissage_resume_FD003.csv), figure [`courbe_apprentissage_FD003.png`](../../../figures/protocole_reseaux/FD003_plis2000/courbe_apprentissage_FD003.png).

## Ce qui reste non fait

| Élément | État | Raison |
|---|---|---|
| Autres sous-jeux | selon le contenu de l'index | Un sous-jeu et un découpage par lancement (`--sous-jeu`, `--graine-plis`) : voir `../README.md` pour ceux qui ont été calculés. |
| CNN 1D | non fait | Coût, et le CNN 1D n'est pas le modèle retenu (l'ensemble retenu est celui de 5 LSTM) : la courbe et la classification n'ont pas été calculées pour lui. |
| Classifieur dédié (protocole §4, 2e méthode) | non fait | Seule la lecture « alerte si RUL prédite ≤ seuil » du modèle de régression est faite ici ; un réseau entraîné directement sur l'étiquette 0/1 n'a pas été entraîné. |
| Stabilité des seuils d'un découpage à l'autre | non fait | Un seul découpage (graine 2000) est calculé ici : on ne sait pas de combien les seuils choisis changeraient avec un autre. |

## Reproduire

```bash
python scripts/completer_protocole_reseaux.py --sous-jeu FD003 --graine-plis 2000 --processus 10
```

Versions : python 3.13.9, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, torch 2.15.0, matplotlib 3.11.2.
