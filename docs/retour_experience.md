# Retour d'expérience du projet Aero Predict

Proposé par Benjamin, avec Claude Code, à partir du dépôt (état du commit `2236a65`, 2026-12-08). À relire et compléter par chaque membre de l'équipe : aucun membre n'a relu ce texte, et il ne contient aucune contribution individuelle. Chaque point renvoie à sa preuve : une entrée datée de [`STATUS.md`](STATUS.md), une [ADR](decisions/), un notebook, un fichier de résultats ou un commit.

## 1. Hypothèses infirmées par l'expérience

| Hypothèse | Ce que la mesure a montré | Preuve |
|---|---|---|
| L'âge du moteur (`time_cycles`) dit peu de chose sur la RUL | Validation croisée : RMSE 18,64 à 16,86, score NASA moyen 62 279 à 29 729. Au test : 18,91 à 19,70, non concluant sur 100 moteurs | [STATUS](STATUS.md), 2026-09-30 |
| `variance == 0` détecte les capteurs constants | `sensor_5` et `sensor_16` ont une variance de 1e-29 et 1e-35 : critère remplacé par `nunique() == 1` (6 capteurs constants) | [STATUS](STATUS.md), 2026-09-22 |
| Un plafond de RUL plus haut que 125 aide | RMSE de validation contre la RUL plafonnée à 125, plafond 130 : +0,017 de RMSE ; 140 : +0,198 ; 150 : +0,355 (140 et 150 plus mauvais sur 10 découpages sur 10) | [pistes non retenues](04_pistes_non_retenues.md) |
| Changer les constantes 13 et 10 du score NASA rend le modèle plus prudent | Aucune prédiction ne change : seul le score change (852,9 à 0,13 pour un facteur 1 000) | [STATUS](STATUS.md), 2026-11-04 ; [evolution.ipynb](../notebooks/evolution.ipynb) §7.1 |
| Un réseau entraîné une fois représente le modèle | CNN 1D du 03b : 17,3 à 21,3 selon la graine ; CNN 1D réglé par Optuna, 5 graines sur FD001 : 12,89 ± 1,58 ; LSTM seul 11,73 ± 0,24 contre 11,16 pour l'ensemble de 5 | [STATUS](STATUS.md), 2026-11-04 et 2026-11-07 |
| Sur 1 cœur, XGBoost redonne les mêmes arbres d'une machine à l'autre (puis : l'écart tient dans 0,10 de RMSE) | 12,78 sur Mac arm64, 12,44 sur Linux x86_64 (écart de 0,29 à la référence 12,73). Cause non établie | [STATUS](STATUS.md), 2026-11-05 et 2026-11-07 ; [ADR-0009](decisions/0009-tolerance-xgboost-et-environnement-fige.md), [ADR-0011](decisions/0011-reference-xgboost-par-plateforme.md) |
| L'ensemble LSTM bat XGBoost sur tous les sous-jeux | Bootstrap sur les moteurs : meilleur sur FD002 (−1,22 [−2,02 ; −0,44]) et FD004 (−0,92 [−1,72 ; −0,21]) ; FD001 non concluant ; FD003 : XGBoost meilleur dans 92 % des tirages, non concluant (XGBoost 11,78 contre 13,30). Méthode distincte des tests de Wilcoxon du notebook | [incertitude](resultats/incertitude/README.md) |
| Le modèle vaut pour un moteur suivi à partir de n'importe quel cycle | Suivi commencé 100 cycles après le début de vie : RMSE de l'ensemble LSTM de 6,09 à 18,04 sur 56 moteurs de FD001 | [robustesse](resultats/robustesse/README.md) |

## 2. Erreurs commises et ce qu'elles ont coûté

| Erreur | Coût | Preuve |
|---|---|---|
| Phase 3 évaluée avec le RMSE et le score NASA seulement (une seule baseline, ajoutée le 2026-10-21 sur question ; ni classification, ni recherche d'hyperparamètres) ; manques non signalés à temps par l'assistant | Protocole d'évaluation rédigé, Phase 4 ouverte pour combler | [protocole §0](protocole_evaluation.md), [ADR-0007](decisions/0007-protocole-evaluation-obligatoire.md), [STATUS](STATUS.md), 2026-11-04 |
| Documentation affirmant que `main` était protégée ; GitHub Free ne l'applique pas à un dépôt privé. Revue ensuite suspendue en période solo | Aucune barrière technique, aucune relecture externe pendant cette période | [ADR-0004](decisions/0004-pas-de-protection-technique-main.md), [ADR-0005](decisions/0005-assouplissement-workflow-git-periode-solo.md) |
| Chiffre dérivé du benchmark (16 moteurs sur 100 surestimés de plus de 20 vols) mis sur une slide sans code rejouable ; notebook archivé le 2026-09-21 puis supprimé le 2026-09-23 | Le notebook du 18,97 n'est plus dans le dépôt courant, seul son texte reste ; il n'est récupérable que dans l'historique git ([ADR-0006](decisions/0006-suppression-baseline-exploratoire.md)). Le 2026-10-21, XGBoost (19,70) ne battait pas ce benchmark ; ce que disait le support de la soutenance 1 n'est pas versionné : non vérifié | [STATUS](STATUS.md), 2026-09-27 et 2026-10-21 ; [ADR-0006](decisions/0006-suppression-baseline-exploratoire.md) |
| Exigence EX-10 (le test ne sert jamais à choisir) déclarée « Vérifiée » par une revue de PR : GitHub n'en garde aucune pour les PR 2 à 14 | Passée à « non satisfaite » le 2026-12-08 (6 chemins de code vers le test), préparation réécrite au lot 3 (`6410380`). Reste partielle : la borne de k a été fixée d'après le plus court moteur de test, et les notebooks (dont `02_choix_du_modele`) chargent le test hors du champ de l'analyse, sans contrôle | [STATUS](STATUS.md), 2026-12-08 (lots 2 et 3) ; [matrice](recette/matrice_conformite.md) |
| Min-max et régimes appris sur tout le train avant la découpe en plis (EX-03), contre la règle du protocole | Fuite légère de la validation vers la préparation ; effet non mesuré | [STATUS](STATUS.md), 2026-11-05 ; [matrice](recette/matrice_conformite.md) |
| Services promis à la soutenance 1 sortis des exigences (54 services, 24 exigences) sans décision écrite | Audit du 2026-12-08 : traçabilité au plus bas niveau de la grille ; services réintégrés (80 lignes) : 8 non satisfaites dont 5 bonus, 69 % en strict sur le périmètre initial | [ADR-0010](decisions/0010-perimetre-de-la-livraison-finale.md) (proposée), [matrice](recette/matrice_conformite.md) |
| Reproduction jamais essayée hors des machines de l'équipe avant le 2026-12-08 (premier essai : intégration continue, `537a519`) | Script arrêté avant LightGBM, ADR-0009 infirmée. L'étendue de XGBoost final (12,44 à 12,78) contient LightGBM (12,76) : le classement des arbres sur FD001 ne tient pas d'une machine à l'autre | [STATUS](STATUS.md), 2026-12-08 (lot 4) |
| Calcul Optuna lancé à 15 processus sur FD002 : mémoire de 31 Go saturée | Essai rapide arrêté ; fenêtres construites à la demande (1 371 à 468 Mo par processus) | [STATUS](STATUS.md), 2026-11-06 et 2026-11-07 |
| Documents et code écrits par des agents, relus par d'autres agents | 77 défauts relevés dont 25 bloquants (lot 4) ; jury blanc d'agents : 77 corrections, aucun niveau vert (lot 5). Aucune relecture par un membre | [STATUS](STATUS.md), 2026-12-08 (lots 4 et 5) |

## 3. Décisions issues des expérimentations

| Décision | Ce qui l'a fondée | Preuve |
|---|---|---|
| Règle écrite avant les essais : gain d'au moins 0,3 cycle de RMSE et Wilcoxon p < 0,05 | Appliquée : k = 25 refusé (gain de 0,199 sur 10 découpages sur 10, sous le seuil) ; plafond 125 gardé | [pistes non retenues](04_pistes_non_retenues.md) ; [STATUS](STATUS.md), 2026-11-05 |
| Variable `ecartinit_20` retenue sur les 5 modèles qui apprennent | RMSE de validation croisée de XGBoost 16,87 à 9,36. Limite : elle suppose d'avoir vu le moteur neuf (voir §1) | [STATUS](STATUS.md), 2026-11-05 ; [evolution.ipynb](../notebooks/evolution.ipynb) étape 4 |
| Ensemble de 5 LSTM plutôt que 5 LSTM et 5 CNN | Écart de validation de 0,02 cycle, sous le seuil : on garde le plus simple. Choix fait avant de lire le test | [STATUS](STATUS.md), 2026-11-07 |
| Réglages du 03b gardés sur FD004 | Candidats Optuna non confirmés sur 3 découpages neufs (p = 0,53 et 0,65) | [STATUS](STATUS.md), 2026-11-08 |
| Référence de XGBoost final par plateforme, à la place de la tolérance de 0,10 | Trois valeurs mesurées sur trois machines ; ADR proposée, non validée par l'équipe | [ADR-0011](decisions/0011-reference-xgboost-par-plateforme.md) |
| 14 notebooks remplacés par 4 écrits à la main et 4 générés ; journaux individuels abandonnés | Résultats d'un sous-jeu éparpillés entre 3 notebooks ; journaux en contradiction avec la règle sur le niveau des personnes | [ADR-0008](decisions/0008-organisation-des-notebooks.md), [ADR-0003](decisions/0003-abandon-journaux-individuels.md) |

## 4. Ce que l'équipe ferait différemment (propositions à confirmer par chaque membre)

Aucun membre n'a donné son avis : ce qui suit est déduit des erreurs de la section 2 et reste à confirmer, corriger ou retirer par l'équipe.

- Appliquer le protocole d'évaluation dès la première modélisation, pas après une revue (première erreur de la section 2).
- Exécuter les tests sur une machine extérieure à l'équipe dès les premiers modèles, pas la dernière semaine (reproduction, section 2).
- Apprendre la préparation dans chaque pli de validation croisée depuis le début (EX-03).
- Ne déclarer une exigence vérifiée que si la preuve est versionnée (EX-10).
- Inscrire par écrit chaque retrait de service du périmètre, au moment où il est décidé (ADR-0010).
- Faire relire le code et les documents par un membre de l'équipe avant de les présenter comme acquis (STATUS, lot 5).

## 5. Enseignements transférables

- **Écrire la règle de décision avant l'expérience.** Le seuil de 0,3 cycle a refusé k = 25 alors qu'il était meilleur 10 fois sur 10 (§1, §3).
- **Une exécution n'est pas un résultat.** Même code, graines ou machines différentes : CNN 1D de 17,3 à 21,3, XGBoost final de 12,44 à 12,78.
- **La validation croisée ne prédit pas tout.** Le CNN 1D de FD004 était à 11,60 en validation et s'est dégradé au test (score NASA 446 374) ([STATUS](STATUS.md), 2026-11-05).
- **Mesurer le domaine de validité, pas seulement la moyenne** (6,09 à 18,04 selon le début du suivi) ([robustesse](resultats/robustesse/README.md)).
- **Toute garantie annoncée doit renvoyer à une trace consultable** : la protection de `main` et la revue de EX-10 n'en avaient pas ([ADR-0004](decisions/0004-pas-de-protection-technique-main.md)).
- **Écrire les décisions avec leur coût, et corriger par une nouvelle entrée** : le complément de l'[ADR-0011](decisions/0011-reference-xgboost-par-plateforme.md) ajoute au texte sans le réécrire.
- **Un résultat produit par un agent n'est pas un résultat d'équipe** tant qu'un membre ne l'a pas relu ([STATUS](STATUS.md), lots 4 et 5).
