# Protocole d'évaluation complété pour l'ensemble de 5 LSTM (FD001, découpage 42)

Ce dossier est **généré** par `scripts/completer_protocole_reseaux.py` (ne pas modifier à la main). Il comble deux manques du protocole d'évaluation ([`docs/protocole_evaluation.md`](../../../protocole_evaluation.md), règle 11 d'`AGENTS.md`, exigence EX-13) pour le modèle retenu : la courbe d'apprentissage (§5) et la classification avec un seuil choisi en validation (§4).

## Conditions du calcul

- Date : 2026-12-09T10:42:00+01:00 ; commit : `b48af1d` ; arbre de travail : propre (hors sorties non commitées de ce script : ?? docs/figures/protocole_reseaux/, ?? docs/resultats/protocole_reseaux/).
- Configuration : celle de `CONFIGS_RESEAUX_RETENUES['FD001']['lstm']` (`src/optimisation_reseaux.py`), validation croisée 5 plis par moteur, **graine du découpage en plis : 42**, arrêt précoce sur 20 % des moteurs d'entraînement de chaque pli (comme `opt.entrainer_un_pli`). Graines des réseaux : 42, 43, 44, 45, 46 ; ensemble = moyenne de 5 réseau(x).
- Durée mesurée : 1 min 39 s au total sur 10 processus (durée moyenne d'un entraînement complet, hors courbe : 21 s).

## 1. Prédictions hors pli de la configuration finale

Fichier : [`predictions_hors_pli_FD001.csv.gz`](predictions_hors_pli_FD001.csv.gz) (une ligne par cycle de chaque moteur prédit, colonnes : moteur, cycle, pli, RUL vraie plafonnée à 125, une colonne par graine, l'ensemble).

| Modèle | RMSE hors pli (cycles) |
|---|---|
| LSTM, graine 42 | 7,498 |
| LSTM, graine 43 | 8,506 |
| LSTM, graine 44 | 8,474 |
| LSTM, graine 45 | 8,487 |
| LSTM, graine 46 | 8,253 |
| **Ensemble (5 graine(s))** | **7,670** |

Ensemble hors pli : MAE 4,659, R² 0,9661, biais 0,213 (positif = surestimation), 20631 prédictions.

**Cohérence avec le chiffre archivé** : `docs/resultats/04h/04h_confirmation_lstm.json` (clé `cv_candidat['42']['metriques_oof']['rmse']`) donne, pour la graine 42 et les mêmes plis, un RMSE hors pli de 7,4895 ; ce script recalcule 7,4976. Écart : 0,0081 cycle. Les deux calculs appellent la même fonction d'entraînement.

Écart de 0,0081 cycle, sous la tolérance de 0,01 fixée dans le script. Les deux calculs ne sont pas identiques bit à bit (cause non vérifiée : la version de torch utilisée au 04h n'a pas été archivée).

Le chiffre de l'ensemble n'est comparable à aucun chiffre archivé : le 04h mesure l'ensemble sur des découpages neufs (graines 1000 à 1002), pas sur les plis de la graine 42. Deux découpages différents donnent deux RMSE différents pour les mêmes réseaux.

**Limite (biais de sélection)** : les plis de la graine 42 sont ceux sur lesquels la recherche Optuna a choisi la configuration (`opt.evaluer_config_cv`, graine des plis 42). Le RMSE hors pli, les seuils choisis en validation et le point à 100 % de la courbe d'apprentissage sont donc susceptibles d'être optimistes. C'est pour l'éviter que le 04h confirme sur des découpages neufs. Pour le LSTM de graine 42 de FD001 (`04h_confirmation_lstm.json`, clé `rmse_cv_moyen`) : le candidat Optuna fait 7,48 sur les plis de la graine 42 contre 7,72 à 7,95 sur les découpages neufs 1000 à 1002 (moyenne 7,85, écart 0,37) ; la référence du 03b, qui n'est pas le résultat de la recherche Optuna, fait 8,94 contre 9,23 à 9,40 (moyenne 9,34, écart 0,39). L'écart est du même ordre pour les deux configurations : les archives ne séparent pas l'optimisme dû au choix Optuna de la difficulté propre aux plis de la graine 42.

## 2. Classification : « panne dans les N prochains cycles ? »

Classe positive : RUL vraie ≤ N. Décision : alerte si RUL prédite ≤ seuil. Score de classement (ROC, précision moyenne) : −RUL prédite. Seuil **choisi en validation seulement** (`choisir_seuil_alerte`) : parmi les seuils de rappel ≥ 0,95, celui de précision maximale, calculé sur les prédictions hors pli. Le test ne sert qu'à rapporter.

| N | Jeu | Seuil | Positifs | Accuracy | Précision | Rappel | F1 | AUC ROC | Préc. moyenne | VN / FP / FN / VP |
|---|---|---|---|---|---|---|---|---|---|---|
| 15 | validation (hors pli) | 15,0 (défaut = N) | 1600 / 20631 (7,8 %) | 0,993 | 0,964 | 0,941 | 0,952 | 0,999 | 0,992 | 18975 / 56 / 95 / 1505 |
| 15 | validation (hors pli) | 15,3 (choisi en validation) | 1600 / 20631 (7,8 %) | 0,993 | 0,957 | 0,950 | 0,953 | 0,999 | 0,992 | 18962 / 69 / 80 / 1520 |
| 15 | test | 15,0 (défaut = N) | 10 / 100 (10,0 %) | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 90 / 0 / 0 / 10 |
| 15 | test | 15,3 (choisi en validation) | 10 / 100 (10,0 %) | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 90 / 0 / 0 / 10 |
| 30 | validation (hors pli) | 30,0 (défaut = N) | 3100 / 20631 (15,0 %) | 0,989 | 0,975 | 0,950 | 0,962 | 0,999 | 0,996 | 17457 / 74 / 156 / 2944 |
| 30 | validation (hors pli) | 30,0 (choisi en validation) | 3100 / 20631 (15,0 %) | 0,989 | 0,974 | 0,950 | 0,962 | 0,999 | 0,996 | 17451 / 80 / 155 / 2945 |
| 30 | test | 30,0 (défaut = N) | 25 / 100 (25,0 %) | 0,990 | 0,962 | 1,000 | 0,980 | 0,999 | 0,997 | 74 / 1 / 0 / 25 |
| 30 | test | 30,0 (choisi en validation) | 25 / 100 (25,0 %) | 0,990 | 0,962 | 1,000 | 0,980 | 0,999 | 0,997 | 74 / 1 / 0 / 25 |
| 50 | validation (hors pli) | 50,0 (défaut = N) | 5100 / 20631 (24,7 %) | 0,984 | 0,980 | 0,954 | 0,967 | 0,999 | 0,996 | 15430 / 101 / 236 / 4864 |
| 50 | validation (hors pli) | 49,7 (choisi en validation) | 5100 / 20631 (24,7 %) | 0,983 | 0,981 | 0,950 | 0,965 | 0,999 | 0,996 | 15438 / 93 / 254 / 4846 |
| 50 | test | 50,0 (défaut = N) | 33 / 100 (33,0 %) | 0,980 | 1,000 | 0,939 | 0,969 | 0,999 | 0,997 | 67 / 0 / 2 / 31 |
| 50 | test | 49,7 (choisi en validation) | 33 / 100 (33,0 %) | 0,980 | 1,000 | 0,939 | 0,969 | 0,999 | 0,997 | 67 / 0 / 2 / 31 |

Lecture : l'accuracy est trompeuse (les positifs sont minoritaires : voir la colonne « Positifs » et le protocole §4). Les lignes « validation, seuil choisi » sont **en échantillon** : le seuil a été choisi sur ces mêmes prédictions, leur précision et leur rappel sont donc optimistes ; ce sont les lignes « test » qui disent ce que donne ce seuil sur des moteurs jamais vus. Le test n'a qu'un point par moteur (son dernier cycle, RUL vraie non plafonnée), la validation un point par cycle de chaque moteur : les proportions de positifs ne sont pas comparables (protocole §1, point 5).

Seuils choisis en validation (rappel minimal 0,95) : N = 15 → 15,27 cycles (précision 0,957, rappel 0,950); N = 30 → 30,03 cycles (précision 0,974, rappel 0,950); N = 50 → 49,71 cycles (précision 0,981, rappel 0,950).

Hypothèse à connaître : le seuil est choisi sur les réseaux de la validation croisée (arrêt précoce, 4/5 des moteurs d'entraînement), puis appliqué aux modèles finaux archivés pour le test (nombre d'époques fixe, sans arrêt précoce, tous les moteurs d'entraînement). C'est la pratique habituelle, mais rien ne garantit que les deux régimes donnent des RUL prédites de même échelle.

Fichiers : [`classification_FD001.csv`](classification_FD001.csv), figures [`roc_precision_rappel_N30_FD001.png`](../../../figures/protocole_reseaux/FD001_plis42/roc_precision_rappel_N30_FD001.png) et [`confusion_N30_FD001.png`](../../../figures/protocole_reseaux/FD001_plis42/confusion_N30_FD001.png).

Prédictions de test lues : `docs/resultats/04h/04h_test_dernier_cycle.csv` (colonne `lstm_5_graines`, moyenne des colonnes `lstm_g<graine>` des graines retenues, vérifiée ; 100 moteurs, RUL vraie relue de `RUL_FD001.txt` par le lecteur du projet et recoupée avec le fichier).

## 3. Courbe d'apprentissage (nombre de moteurs d'entraînement)

Pour chaque pli, le LSTM est entraîné sur 1/8, 1/4, 1/2, 3/4 puis la totalité des moteurs d'entraînement du pli (sous-ensembles emboîtés, tirage à graine fixe), avec la même validation à chaque taille : les moteurs de validation du pli. Graine(s) de réseau : 42 (une seule par défaut, pour tenir le coût ; les 5 plis donnent déjà 5 tirages de moteurs par taille). L'erreur d'entraînement est mesurée sur les moteurs qui ajustent les poids (pas ceux de l'arrêt précoce).

| Moteurs d'entraînement (moyenne) | RMSE entraînement | RMSE validation | MAE entraînement | MAE validation | R² entraînement | R² validation |
|---|---|---|---|---|---|---|
| 10,0 | 8,809 ± 6,709 | 13,303 ± 3,885 | 6,561 | 9,417 | 0,9295 | 0,8891 |
| 20,0 | 7,332 ± 1,169 | 10,645 ± 1,121 | 5,247 | 7,169 | 0,9681 | 0,9339 |
| 40,0 | 6,534 ± 1,499 | 9,243 ± 1,091 | 4,296 | 6,026 | 0,9742 | 0,9501 |
| 60,0 | 8,665 ± 2,215 | 9,776 ± 1,812 | 5,931 | 6,646 | 0,9539 | 0,9430 |
| 80,0 | 5,988 ± 0,382 | 7,487 ± 0,494 | 3,810 | 4,626 | 0,9792 | 0,9676 |

Règle de lecture (écrite avant la mesure) : baisse du RMSE de validation entre 3/4 et la totalité des moteurs = 2,289 cycle ; seuil 0,3. Constat : le RMSE de validation baisse encore d'au moins 0,3 cycle entre 3/4 et la totalité des moteurs : plus de moteurs aideraient. À 100 % des moteurs, le RMSE de validation dépasse celui d'entraînement de 1,498 cycle (écart entraînement / validation, à lire avec la barre d'écart-type entre plis).

Fichiers : [`courbe_apprentissage_FD001.csv`](courbe_apprentissage_FD001.csv) (une ligne par pli, graine et taille), [`courbe_apprentissage_resume_FD001.csv`](courbe_apprentissage_resume_FD001.csv), figure [`courbe_apprentissage_FD001.png`](../../../figures/protocole_reseaux/FD001_plis42/courbe_apprentissage_FD001.png).

## Ce qui reste non fait

| Élément | État | Raison |
|---|---|---|
| Autres sous-jeux | selon le contenu de l'index | Un sous-jeu et un découpage par lancement (`--sous-jeu`, `--graine-plis`) : voir `../README.md` pour ceux qui ont été calculés. |
| CNN 1D | non fait | Coût, et le CNN 1D n'est pas le modèle retenu (l'ensemble retenu est celui de 5 LSTM) : la courbe et la classification n'ont pas été calculées pour lui. |
| Classifieur dédié (protocole §4, 2e méthode) | non fait | Seule la lecture « alerte si RUL prédite ≤ seuil » du modèle de régression est faite ici ; un réseau entraîné directement sur l'étiquette 0/1 n'a pas été entraîné. |
| Seuils choisis sur des découpages neufs | non fait | Les seuils sont choisis sur les prédictions hors pli des plis de la graine 42, ceux du choix Optuna : ils sont optimistes (voir la limite de la section 1) et leur stabilité sur d'autres découpages n'a pas été mesurée. |

## Reproduire

```bash
python scripts/completer_protocole_reseaux.py --graine-plis 42 --processus 10
```

Versions : python 3.13.9, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1, scipy 1.18.1, torch 2.15.0, matplotlib 3.11.2.
