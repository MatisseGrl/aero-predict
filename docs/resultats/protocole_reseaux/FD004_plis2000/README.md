# Protocole d'évaluation complété pour l'ensemble de 5 LSTM (FD004, découpage 2000)

Ce dossier est **généré** par `scripts/completer_protocole_reseaux.py` (ne pas modifier à la main). Il comble deux manques du protocole d'évaluation ([`docs/protocole_evaluation.md`](../../../protocole_evaluation.md), règle 11 d'`AGENTS.md`, exigence EX-13) pour le modèle retenu : la courbe d'apprentissage (§5) et la classification avec un seuil choisi en validation (§4).

## Conditions du calcul

- Date : 2026-12-09T13:54:46+01:00 ; commit : `b48af1d` ; arbre de travail : propre (hors sorties non commitées de ce script : ?? docs/figures/protocole_reseaux/, ?? docs/resultats/protocole_reseaux/).
- Configuration : celle de `CONFIGS_RESEAUX_RETENUES['FD004']['lstm']` (`src/optimisation_reseaux.py`), validation croisée 5 plis par moteur, **graine du découpage en plis : 2000**, arrêt précoce sur 20 % des moteurs d'entraînement de chaque pli (comme `opt.entrainer_un_pli`). Graines des réseaux : 42, 43, 44, 45, 46 ; ensemble = moyenne de 5 réseau(x).
- Durée mesurée : 10 min 30 s au total sur 10 processus (durée moyenne d'un entraînement complet, hors courbe : 2 min 35 s).
- Statut du modèle : les réseaux de FD004 ont été calculés le 2026-11-08 à la demande de Benjamin, en écart à la règle du plan du 2026-11-07 ; la décision de Matisse est attendue et n'est pas enregistrée (`docs/STATUS.md`, entrée du 2026-11-08). Pour FD004, la configuration est la référence du 03b (aucun candidat Optuna confirmé) et le repli k = 20 (valeur d'écart initial) reste ouvert sans décision.

## 1. Prédictions hors pli de la configuration finale

Fichier : [`predictions_hors_pli_FD004.csv.gz`](predictions_hors_pli_FD004.csv.gz) (une ligne par cycle de chaque moteur prédit, colonnes : moteur, cycle, pli, RUL vraie plafonnée à 125, une colonne par graine, l'ensemble).

| Modèle | RMSE hors pli (cycles) |
|---|---|
| LSTM, graine 42 | 11,021 |
| LSTM, graine 43 | 11,571 |
| LSTM, graine 44 | 11,345 |
| LSTM, graine 45 | 11,845 |
| LSTM, graine 46 | 11,180 |
| **Ensemble (5 graine(s))** | **10,767** |

Ensemble hors pli : MAE 5,914, R² 0,9299, biais -0,017 (positif = surestimation), 61249 prédictions.

**Cohérence avec le chiffre archivé** : non faite ici. Le RMSE hors pli archivé du 04h est calculé sur les plis de la graine 42 ; cette exécution utilise les plis de la graine 2000 (la comparaison se fait avec `--graine-plis 42`).

Le chiffre de l'ensemble n'est comparable à aucun chiffre archivé : le 04h mesure l'ensemble sur des découpages neufs (graines 1000 à 1002), pas sur les plis de la graine 2000. Deux découpages différents donnent deux RMSE différents pour les mêmes réseaux.

**Biais de sélection** : le découpage de la graine 2000 n'a servi à aucun choix de configuration. Les graines de découpage utilisées au 04h sont 42 (recherche Optuna) et 1000 à 1002 (confirmation du candidat, ablation, choix de l'ensemble) : vérifié dans `src/`, `scripts/` et `docs/resultats/04h/`. Le RMSE hors pli, les seuils choisis en validation et la courbe d'apprentissage ne dépendent donc pas d'un découpage sur lequel quelque chose a été optimisé.

Réserve : « neuf » veut dire que le *découpage* n'a servi à rien, pas que les *moteurs* sont inconnus : ce sont les mêmes moteurs d'entraînement du sous-jeu que ceux que la recherche Optuna a vus dans d'autres plis. Pour FD004, la configuration retenue est la référence du 03b (choisie sur FD001) ; sur FD004, seuls le rejet du candidat Optuna et le choix de l'ensemble ont été faits sur ces moteurs. Un biais de sélection résiduel est donc possible ; seul le test officiel (moteurs jamais vus) y échappe.

## 2. Classification : « panne dans les N prochains cycles ? »

Classe positive : RUL vraie ≤ N. Décision : alerte si RUL prédite ≤ seuil. Score de classement (ROC, précision moyenne) : −RUL prédite. Seuil **choisi en validation seulement** (`choisir_seuil_alerte`) : parmi les seuils de rappel ≥ 0,95, celui de précision maximale, calculé sur les prédictions hors pli. Le test ne sert qu'à rapporter.

| N | Jeu | Seuil | Positifs | Accuracy | Précision | Rappel | F1 | AUC ROC | Préc. moyenne | VN / FP / FN / VP |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 | validation (hors pli) | 15,0 (défaut = N) | 3984 / 61249 (6,5 %) | 0,981 | 0,899 | 0,803 | 0,848 | 0,995 | 0,933 | 56906 / 359 / 785 / 3199 |
| 15 | validation (hors pli) | 20,5 (choisi en validation) | 3984 / 61249 (6,5 %) | 0,975 | 0,737 | 0,950 | 0,830 | 0,995 | 0,933 | 55917 / 1348 / 199 / 3785 |
| 15 | test | 15,0 (défaut = N) | 36 / 248 (14,5 %) | 0,940 | 0,957 | 0,611 | 0,746 | 0,990 | 0,933 | 211 / 1 / 14 / 22 |
| 15 | test | 20,5 (choisi en validation) | 36 / 248 (14,5 %) | 0,964 | 0,886 | 0,861 | 0,873 | 0,990 | 0,933 | 208 / 4 / 5 / 31 |
| 30 | validation (hors pli) | 30,0 (défaut = N) | 7719 / 61249 (12,6 %) | 0,978 | 0,927 | 0,895 | 0,911 | 0,995 | 0,962 | 52987 / 543 / 812 / 6907 |
| 30 | validation (hors pli) | 33,5 (choisi en validation) | 7719 / 61249 (12,6 %) | 0,978 | 0,882 | 0,950 | 0,915 | 0,995 | 0,962 | 52549 / 981 / 385 / 7334 |
| 30 | test | 30,0 (défaut = N) | 53 / 248 (21,4 %) | 0,964 | 0,923 | 0,906 | 0,914 | 0,995 | 0,983 | 191 / 4 / 5 / 48 |
| 30 | test | 33,5 (choisi en validation) | 53 / 248 (21,4 %) | 0,964 | 0,879 | 0,962 | 0,919 | 0,995 | 0,983 | 188 / 7 / 2 / 51 |
| 50 | validation (hors pli) | 50,0 (défaut = N) | 12699 / 61249 (20,7 %) | 0,969 | 0,938 | 0,912 | 0,925 | 0,993 | 0,967 | 47784 / 766 / 1122 / 11577 |
| 50 | validation (hors pli) | 54,0 (choisi en validation) | 12699 / 61249 (20,7 %) | 0,969 | 0,907 | 0,950 | 0,928 | 0,993 | 0,967 | 47313 / 1237 / 633 / 12066 |
| 50 | test | 50,0 (défaut = N) | 80 / 248 (32,3 %) | 0,980 | 0,963 | 0,975 | 0,969 | 0,998 | 0,995 | 165 / 3 / 2 / 78 |
| 50 | test | 54,0 (choisi en validation) | 80 / 248 (32,3 %) | 0,976 | 0,930 | 1,000 | 0,964 | 0,998 | 0,995 | 162 / 6 / 0 / 80 |

Lecture : l'accuracy est trompeuse (les positifs sont minoritaires : voir la colonne « Positifs » et le protocole §4). Les lignes « validation, seuil choisi » sont **en échantillon** : le seuil a été choisi sur ces mêmes prédictions, leur précision et leur rappel sont donc optimistes ; ce sont les lignes « test » qui disent ce que donne ce seuil sur des moteurs jamais vus. Le test n'a qu'un point par moteur (son dernier cycle, RUL vraie non plafonnée), la validation un point par cycle de chaque moteur : les proportions de positifs ne sont pas comparables (protocole §1, point 5).

Seuils choisis en validation (rappel minimal 0,95) : N = 15 → 20,49 cycles (précision 0,737, rappel 0,950); N = 30 → 33,49 cycles (précision 0,882, rappel 0,950); N = 50 → 54,02 cycles (précision 0,907, rappel 0,950).

Hypothèse à connaître : le seuil est choisi sur les réseaux de la validation croisée (arrêt précoce, 4/5 des moteurs d'entraînement), puis appliqué aux modèles finaux archivés pour le test (nombre d'époques fixe, sans arrêt précoce, tous les moteurs d'entraînement). C'est la pratique habituelle, mais rien ne garantit que les deux régimes donnent des RUL prédites de même échelle.

Fichiers : [`classification_FD004.csv`](classification_FD004.csv), figures [`roc_precision_rappel_N30_FD004.png`](../../../figures/protocole_reseaux/FD004_plis2000/roc_precision_rappel_N30_FD004.png) et [`confusion_N30_FD004.png`](../../../figures/protocole_reseaux/FD004_plis2000/confusion_N30_FD004.png).

Prédictions de test lues : `docs/resultats/04h/04h_fd004_test_dernier_cycle.csv` (colonne `lstm_5_graines`, moyenne des colonnes `lstm_g<graine>` des graines retenues, vérifiée ; 248 moteurs, RUL vraie relue de `RUL_FD004.txt` par le lecteur du projet et recoupée avec le fichier).

## 3. Courbe d'apprentissage (nombre de moteurs d'entraînement)

Pour chaque pli, le LSTM est entraîné sur 1/8, 1/4, 1/2, 3/4 puis la totalité des moteurs d'entraînement du pli (sous-ensembles emboîtés, tirage à graine fixe), avec la même validation à chaque taille : les moteurs de validation du pli. Graine(s) de réseau : 42 (une seule par défaut, pour tenir le coût ; les 5 plis donnent déjà 5 tirages de moteurs par taille). L'erreur d'entraînement est mesurée sur les moteurs qui ajustent les poids (pas ceux de l'arrêt précoce).

| Moteurs d'entraînement (moyenne) | RMSE entraînement | RMSE validation | MAE entraînement | MAE validation | R² entraînement | R² validation |
|---|---|---|---|---|---|---|
| 25,0 | 9,849 ± 1,291 | 15,346 ± 2,439 | 6,569 | 9,853 | 0,9407 | 0,8537 |
| 50,0 | 10,372 ± 1,784 | 13,354 ± 1,059 | 6,976 | 8,707 | 0,9331 | 0,8913 |
| 100,0 | 11,276 ± 4,819 | 14,378 ± 5,116 | 7,343 | 9,046 | 0,9096 | 0,8590 |
| 149,2 | 9,515 ± 0,896 | 11,098 ± 1,509 | 5,572 | 6,477 | 0,9449 | 0,9238 |
| 199,2 | 9,150 ± 1,085 | 10,915 ± 1,285 | 5,378 | 6,180 | 0,9486 | 0,9267 |

Règle de lecture (écrite avant la mesure) : baisse du RMSE de validation entre 3/4 et la totalité des moteurs = 0,183 cycle ; seuil 0,3. Constat : la courbe est plate à partir de 3/4 des moteurs : ajouter des moteurs n'apporte pas 0,3 cycle de RMSE (seuil du projet). À 100 % des moteurs, le RMSE de validation dépasse celui d'entraînement de 1,765 cycle (écart entraînement / validation, à lire avec la barre d'écart-type entre plis).

Fichiers : [`courbe_apprentissage_FD004.csv`](courbe_apprentissage_FD004.csv) (une ligne par pli, graine et taille), [`courbe_apprentissage_resume_FD004.csv`](courbe_apprentissage_resume_FD004.csv), figure [`courbe_apprentissage_FD004.png`](../../../figures/protocole_reseaux/FD004_plis2000/courbe_apprentissage_FD004.png).

## Ce qui reste non fait

| Élément | État | Raison |
|---|---|---|
| Autres sous-jeux | selon le contenu de l'index | Un sous-jeu et un découpage par lancement (`--sous-jeu`, `--graine-plis`) : voir `../README.md` pour ceux qui ont été calculés. |
| CNN 1D | non fait | Coût, et le CNN 1D n'est pas le modèle retenu (l'ensemble retenu est celui de 5 LSTM) : la courbe et la classification n'ont pas été calculées pour lui. |
| Classifieur dédié (protocole §4, 2e méthode) | non fait | Seule la lecture « alerte si RUL prédite ≤ seuil » du modèle de régression est faite ici ; un réseau entraîné directement sur l'étiquette 0/1 n'a pas été entraîné. |
| Stabilité des seuils d'un découpage à l'autre | non fait | Un seul découpage (graine 2000) est calculé ici : on ne sait pas de combien les seuils choisis changeraient avec un autre. |

## Reproduire

```bash
python scripts/completer_protocole_reseaux.py --sous-jeu FD004 --graine-plis 2000 --processus 10
```

Versions : python 3.13.9, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, torch 2.15.0, matplotlib 3.11.2.
