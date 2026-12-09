# ADR-0010 : Périmètre de la livraison finale face aux services promis à la soutenance 1

**Statut** : Acceptée le 2026-12-09 par l'équipe (décision transmise par Benjamin ; le Transformer, CO-19, n'est pas prévu pour le moment). Proposée le 2026-12-08.
**Date** : 2026-12-08
**Décideurs** : proposé par Benjamin (avec Claude Code), à valider par l'équipe

## Contexte

Le support de la soutenance 1 (2026-10-01, slide 2) liste 54 services fonctionnels (IH-01 à 09, PA-01 à 03, SE-01 à 05, DO-01 à 06, CO-01 à 31), et sa slide 6 annonce une plateforme en ligne (API FastAPI, base SQL, Docker Compose, simulateur de flotte). Le rapport de prototypage du 2026-11-08 ne reprend que 24 exigences (EX-01 à 24) et classe la plateforme en « prévu ».

Un audit du dépôt, le 2026-12-08, a constaté que plusieurs services de la slide 2 n'existent pas dans le code et ne figurent plus dans les exigences, sans qu'aucune décision écrite ne l'explique : SE-01 et SE-02 (authentification, rôles), SE-04 et DO-05 (traçabilité, archivage), SE-05 (secrets), PA-03 (alertes vers une GMAO simulée), IH-02 (exploration des signaux dans l'application), IH-06 et CO-28 (intervalle de confiance), IH-08, CO-25 et CO-26 (influence des capteurs), CO-19 (Transformer), CO-31 (mise à disposition par une API).

Le cahier des charges ([`docs/cahier_des_charges.md`](../cahier_des_charges.md), section 5) place l'explicabilité, l'intervalle de confiance et les alertes dans la Phase 5, qui n'est pas un bonus. Il classe la Phase 6 (API, base de données, flux simulé, Docker Compose, MLflow) en bonus et le Transformer en option.

La soutenance finale a lieu le 2026-12-17. Ses consignes demandent que chaque service de l'engagement initial porte un état réel (livré, partiellement livré, non livré, externe), qu'aucun ne disparaisse sans justification, et que le taux de conformité soit donné sur le périmètre initial et sur le périmètre modifié.

## Décision

1. **Services maintenus, à livrer avant la soutenance** :
   - IH-06 et CO-28, intervalle autour de la RUL prédite : pour les modèles à arbres, demi-largeur tirée des erreurs de validation croisée (jamais du test) ; pour l'ensemble LSTM, dispersion des 5 réseaux déjà entraînés ; dans les deux cas, couverture mesurée sur les moteurs de test et publiée ;
   - IH-08, CO-25 et CO-26, influence des capteurs, par les contributions calculées nativement par XGBoost et LightGBM (valeurs de Shapley des arbres), sans nouvelle dépendance ;
   - SE-04 et DO-05, journal des prédictions et des alertes ;
   - PA-03, fichier des alertes déclenchées tenant lieu de boîte de réception de la GMAO simulée ;
   - IH-02, page d'exploration des signaux dans l'application ;
   - SE-03, validation des données d'entrée (livrée le 2026-12-08).
2. **Services déclarés non livrés** :
   - SE-01 et SE-02 : l'application est une démonstration locale à un seul utilisateur, sans déploiement ; l'authentification et les rôles n'ont pas d'objet tant qu'il n'existe pas de service en ligne ;
   - SE-05 : le projet ne contient aucun secret (aucune clé, aucun service externe) ; le service est sans objet à ce stade et revient avec la Phase 6 ;
   - CO-19 : le Transformer est une option du cahier des charges, non réalisée ;
   - CO-31, EX-20 à EX-24 et la partie « en ligne » de la slide 6 (API, base SQL, Docker Compose, simulateur de flotte, MLflow) : Phase 6, bonus du cahier des charges, non réalisée. La prédiction en direct est servie par des appels de fonctions dans un seul processus (`src/inference.py`).
3. Tous les services, livrés ou non, restent dans la source des exigences ([`docs/exigences/exigences.csv`](../exigences/exigences.csv)) et dans la matrice de conformité ([`docs/recette/matrice_conformite.md`](../recette/matrice_conformite.md)), avec leur statut et, pour chaque écart, sa cause et sa conséquence.

Si la plateforme de la Phase 6 est construite avant la soutenance, une nouvelle ADR remplacera le point 2.

## Alternatives envisagées

- **Livrer aussi la plateforme (API, base, Docker Compose)** : écartée à cette date. L'audit l'estime à environ 28 heures, à 9 jours de la soutenance, alors que les services du cœur n'ont pas encore toutes leurs preuves.
- **Ne rien ajouter et déclarer tous ces services non livrés** : écartée. L'explicabilité est un critère de réussite affiché sur la slide 1 du support de la soutenance 1, et l'intervalle de confiance figure dans la Phase 5 du cahier des charges ; les deux réutilisent des modèles déjà entraînés.
- **Laisser les exigences telles quelles (EX-01 à 24)** : écartée. C'est l'état constaté par l'audit, où des services ont disparu sans justification.

## Conséquences

**Positives** :
- Chaque service promis à la soutenance 1 a un statut écrit et une justification quand il n'est pas livré.
- Le taux de conformité peut être calculé sur deux périmètres déclarés.

**Négatives / coûts acceptés** (obligatoire) :
- Le périmètre livré est plus petit que celui annoncé à la soutenance 1 : pas d'authentification, pas d'API, pas de base de données, pas de Docker. Le taux de conformité sur le périmètre initial reste sous 100 %.
- La dispersion de 5 réseaux n'est pas un intervalle de confiance calibré : elle ne mesure que l'effet de la graine. Sa couverture réelle doit être mesurée et publiée, et elle peut être faible. L'intervalle des arbres suppose que les erreurs de validation croisée ressemblent à celles du test ; sa couverture mesurée peut s'écarter de la valeur visée.
- Les contributions natives des arbres expliquent les modèles à arbres seulement, pas le réseau LSTM retenu comme modèle principal sur FD001.
- Le journal et le fichier d'alertes sont des fichiers locaux : ce ne sont ni une base de données, ni une GMAO.
- Les services maintenus ajoutent du code et des tests à écrire et à comprendre par toute l'équipe dans les 9 jours restants.
- La décision est proposée par une seule personne ; elle n'a pas été discutée en équipe à la date de rédaction.
