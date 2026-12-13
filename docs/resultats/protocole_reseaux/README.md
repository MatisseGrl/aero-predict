# Protocole d'évaluation complété pour les ensembles de LSTM : index des calculs

Ce fichier est **généré** par `scripts/completer_protocole_reseaux.py` à la fin de chaque calcul (ne pas modifier à la main) : il liste les sous-dossiers `<SOUS_JEU>_plis<graine>/` présents, un par sous-jeu et par découpage en plis. Chaque sous-dossier a son `README.md` (conditions, tableaux complets, limites, commande pour reproduire).

| Dossier | Découpage (graine) | RMSE hors pli, ensemble (cycles) | Validation, N = 30 : précision / rappel (seuil choisi) | Test, N = 30 : précision / rappel (même seuil) | Courbe : baisse du RMSE de validation, 3/4 → tous (cycles) | Remarques |
|---|---|---|---|---|---|---|
| [`FD001_plis42/`](FD001_plis42/README.md) | 42 | 7,670 | 0,974 / 0,950 (seuil 30,0) | 0,962 / 1,000 | 2,289 | plis du choix Optuna : optimiste |
| [`FD001_plis2000/`](FD001_plis2000/README.md) | 2000 | 7,782 | 0,973 / 0,952 (seuil 29,8) | 0,962 / 1,000 | -0,351 |  |
| [`FD002_plis2000/`](FD002_plis2000/README.md) | 2000 | 9,528 | 0,951 / 0,950 (seuil 31,0) | 0,968 / 1,000 | 0,666 |  |
| [`FD003_plis2000/`](FD003_plis2000/README.md) | 2000 | 7,602 | 0,959 / 0,950 (seuil 30,3) | 0,950 / 0,950 | 0,588 |  |
| [`FD004_plis2000/`](FD004_plis2000/README.md) | 2000 | 10,767 | 0,882 / 0,950 (seuil 33,5) | 0,879 / 0,962 | 0,183 |  |

Lecture : la précision et le rappel de validation sont **en échantillon** (le seuil est choisi sur ces mêmes prédictions) ; ceux du test disent ce que donne ce seuil sur des moteurs jamais vus (un point par moteur, dernier cycle). Comparer deux lignes de découpages différents n'a de sens qu'avec leurs écarts : un autre découpage change le RMSE hors pli.
