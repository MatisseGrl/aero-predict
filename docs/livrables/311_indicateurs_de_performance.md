---
numero: 311
titre: Tableau des indicateurs de performance et des objectifs
pages_max: 1
date_redaction: 2026-12-08
orientation: paysage
---

## Indicateurs

Huit indicateurs, liés au risque que le projet veut réduire : surestimer la RUL (annoncer plus de cycles de vie qu'il n'en reste). Mesures sur les tests officiels C-MAPSS, une prédiction par moteur à son dernier cycle, ensemble de 5 LSTM (sauf 5 à 8). Chaque résultat vient d'un fichier versionné.

| Indicateur | Définition et code | Objectif, source, date | Résultat, fichier, écart | Ne mesure pas |
|---|---|---|---|---|
| **1. RMSE** (cycles) | Racine de la moyenne des carrés de (vraie − prédite) : `rmse`, [src/evaluation.py](../../src/evaluation.py) | SC-01, EX-06. FD001 < 18,91 : slide 1 de la soutenance 1 (2026-10-01), = baseline du 2026-09-27 ([03_modelisation](../03_modelisation.md)). FD002 à FD004 : aucun objectif antérieur | FD001 **11,16** (écart −7,75) ; FD002 22,38 ; FD003 13,30 ; FD004 23,75 : [04h_test.json](../resultats/04h/04h_test.json) et `04h_fd00X_test.json` | L'asymétrie ; la dispersion |
| **2. Score NASA** (sans unité) | Somme de exp(−d/13) − 1 si d < 0, exp(d/10) − 1 si d ≥ 0, d = prédite − vraie (Saxena 2008) : `score_nasa`, [src/evaluation.py](../../src/evaluation.py) | SC-02, CO-22. FD001 < 1 082,6 : slide 1 de la soutenance 1, = baseline du 2026-09-27. Autres jeux : aucun objectif antérieur | FD001 **227,2** (écart −855,4) ; FD002 3 432,5 ; FD003 353,9 ; FD004 3 529,2 : mêmes fichiers | Une somme : dominée par les pires erreurs |
| **3. Surestimations de plus de 20 cycles** (moteurs) | Moteurs avec prédite − vraie > 20 : `nb_surestimes`, [src/evaluation.py](../../src/evaluation.py) | EX-11. Aucun objectif antérieur. Le seuil de 20 cycles est une hypothèse de travail (docstring de `nb_surestimes`) | FD001 **4/100** (prédiction constante : 41/100) ; FD002 17/259 ; FD003 12/100 ; FD004 10/248 : mêmes fichiers ; constante : [test](../../tests/test_evaluation_sous_jeu.py) | L'ampleur au-delà de 20 cycles |
| **4. Alertes manquées** (moteurs) | Vraie RUL ≤ 30 et prédite > 30 : `alertes_manquees`, [src/evaluation.py](../../src/evaluation.py) ; seuil réglable dans l'application ([src/alertes.py](../../src/alertes.py)) | CO-29, IH-07. Aucun objectif antérieur. Le seuil de 30 cycles est une hypothèse de travail déclarée | FD001 **0/100** ; FD002 0/259 ; FD003 1/100 ; FD004 5/248 : mêmes fichiers | Le délai de détection |
| **5. Latence p95** (ms) | 95e centile du temps d'une prédiction (préparation + modèle), 1 cœur, 240 appels par modèle et sous-jeu : [mesurer_performances.py](../../scripts/mesurer_performances.py) | EX-23. ≤ 200 ms : commit 0bf69cd, 2026-11-04 (`CIBLE_MS_DEFAUT`), écrit pour un autre geste, appliqué tel quel | Pire p95 **27,7 ms** (CNN 1D, FD003), écart −172,3 ms ; chargement 0,84 à 1,49 s ; mémoire 1,07 à 1,92 Go : [mesures](../resultats/mesures/README.md), commit 7d2ad8b | Le débit ; machine chargée (34 sur 15 cœurs) : temps pessimistes |
| **6. Couverture de l'intervalle** (%) | Part des moteurs de test dont la vraie RUL est dans l'intervalle : `couverture`, [src/intervalle.py](../../src/intervalle.py) | IH-06, CO-28. 90 % (`NIVEAU_VISE`) : écrit le 2026-12-08, commit 6410380, avec la mesure. Aucun objectif antérieur | XGBoost **81 / 72 / 84 / 68 %** (FD001 à FD004), écart −9 / −18 / −6 / −22 points ; enveloppe des 5 LSTM 48 / 38 / 19 / 45 %, non calibrée : [intervalles](../resultats/intervalles/README.md) | La finesse (28,5 à 33,8 cycles) |
| **7. Exigences satisfaites** (%) | Part des 80 exigences dont tous les tests liés réussissent : [matrice](../recette/matrice_conformite.md) | Aucun objectif antérieur | **51/80 = 64 %** (68 % hors bonus), 19 partielles, 8 non satisfaites, 2 non testées ; commit 121f712 | La qualité des tests |
| **8. Tests réussis** (nombre) | Tests pytest réussis sur collectés, aucun sauté : `tests/` | EX-17. La suite passe, 0 sauté (rapport de prototypage du 2026-11-08, [exigences.csv](../exigences/exigences.csv)) | **248/248**, 0 sauté, commit 121f712 ([matrice](../recette/matrice_conformite.md)) ; rejoué sur a3bb43b : 248 réussis | La couverture du code |

## Références du score NASA et ancienneté des objectifs

**Score NASA, FD001, 100 moteurs.** Prédiction constante (moyenne de la RUL d'entraînement) : **33 629,2** ([test figé](../../tests/test_evaluation_sous_jeu.py)). Prédiction au hasard (un tirage uniforme entre 0 et 125 cycles par moteur, graine 42, baseline « Aléatoire uniforme » de [src/evaluation_sous_jeu.py](../../src/evaluation_sous_jeu.py)) : **111 774,6** ([notebooks/resultats/FD001.ipynb](../../notebooks/resultats/FD001.ipynb)). Le modèle retenu (227,2) est 148 fois sous la constante, 492 fois sous le hasard.

**Ancienneté.** Antérieurs à la mesure : RMSE < 18,91 et score < 1 082,6 (slide 1, 2026-10-01, égaux à la baseline) ; latence ≤ 200 ms (2026-11-04) ; tests sans test sauté (EX-17, 2026-11-08). Posé après la mesure, non présenté comme objectif : EX-07, RMSE < 12,73 (2026-11-08, après le 11,16 du 2026-11-07). Le reste : **aucun objectif antérieur** ; 20 cycles, 30 cycles et 90 % sont des hypothèses de travail déclarées. Limites : arbres entraînés une fois ; écart au XGBoost final (12,73) non significatif (Wilcoxon, p corrigée 0,061, EX-07 de [exigences.csv](../exigences/exigences.csv)) ; données simulées.
