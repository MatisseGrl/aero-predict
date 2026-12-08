---
numero: 204
titre: Spécifications techniques et exigences testables
pages_max: 2
date_redaction: 2026-12-08
---

## Origine des 80 exigences et changement de périmètre

La table [exigences.csv](../exigences/exigences.csv) (annexe : détail complet) compte **80 lignes** : **54 services** de la slide 2 du support de la soutenance 1 (IH-01 à 09, PA-01 à 03, SE-01 à 05, DO-01 à 06, CO-01 à 31), **24 exigences** EX-01 à EX-24 du rapport de prototypage du 2026-11-08, **2 critères chiffrés** de la slide 1 (SC-01, SC-02). Le rapport ne reprenait que les EX ; l'audit du 2026-12-08 a trouvé des services disparus sans décision écrite : tous sont restaurés ([STATUS.md](../STATUS.md)). Priorités : 58 indispensables, 15 souhaitables, 7 bonus. Types : 70 fonctionnelles, 10 non fonctionnelles.

**Périmètre** : l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), **proposée et non validée par l'équipe**, maintient IH-02, IH-06, IH-08, PA-03, SE-03, SE-04, DO-05, CO-25, CO-26 et CO-28, et déclare non livrés SE-01, SE-02, SE-05, CO-19, CO-31 et EX-20 à EX-24 ; la matrice classe depuis SE-05, CO-31 et EX-22 en partiellement satisfaites et EX-23 en satisfaite (latence mesurée le 2026-12-08).

<p class="petit">Statuts : [matrice de conformité](../recette/matrice_conformite.md). Origine : S1 = support S1 slide 2 ; S1e = idem, service externe ; S1+CdC = idem et cahier des charges ; S1c = critère de la slide 1 ; RP = rapport de prototypage (S1 et RP hors dépôt). Priorité (I, S, B) : indispensable, souhaitable, bonus. Non livré : SE-01 et SE-02, démonstration locale mono-utilisateur ; CO-19 et EX-19, Transformer (option) ; EX-20, EX-21, EX-24, Phase 6 (bonus) ; partiels : CO-31, EX-22 (sans API ni base), SE-05.</p>

## Exigences non fonctionnelles (10)

| ID, exigence | Orig. prio | Critère mesurable | État au 2026-12-08 |
|---|---|---|---|
| EX-23 Latence | RP B | p95 d'une prédiction (préparation + modèle) ≤ 200 ms par modèle, 4 sous-jeux ; objectif du 2026-11-04, écrit pour tous les cycles d'un moteur, appliqué ici au cycle t | <span class="st-livre">livré</span> p95 max 27,7 ms |
| EX-16 Reproductibilité | RP I | graines fixées, poids rechargés, prédictions à 1e-4 ; XGBoost FD001 : écart à 12,73 / 223,5 d'au plus 0,10 (RMSE) et 12,0 (score NASA) (ADR-0009) | <span class="st-partiel">partiel</span> 12,73 (machine de Matisse), 12,78 (Mac arm64) |
| EX-17 Suite de tests | RP I | 0 échec, 0 test sauté, macOS, Python 3.13 | <span class="st-livre">livré</span> 248 réussis |
| EX-18 Docstrings | RP I | 100 % des fonctions et classes de src/, app/, scripts/, tests/ | <span class="st-livre">livré</span> |
| SE-03 Validation des entrées | S1 I | entrée invalide refusée avec un message qui dit quoi corriger, sans exception ni prédiction absurde | <span class="st-livre">livré</span> |
| SE-04 Traçabilité | S1 S | journal de chaque prédiction et alerte : date, moteur, cycle, modèle | <span class="st-livre">livré</span> fichiers locaux |
| SE-01, SE-02 Authentification, rôles | S1 S | non authentifié refusé ; 2 rôles au moins, droits différents | <span class="st-non-livre">non livré</span> |
| SE-05 Secrets | S1 S | aucun secret versionné (.env, secrets.toml exclus) | <span class="st-partiel">partiel</span> exclusion git |
| EX-24 Déploiement | RP B | docker compose up démarre la plateforme sur machine propre | <span class="st-non-livre">non livré</span> |

<p class="petit">Déduites par l'équipe : EX-16, EX-17 (un tiers retrouve les chiffres) ; EX-18 (règle 2 d'AGENTS.md) ; EX-23 (objectif du 2026-11-04, [mesures](../resultats/mesures/README.md)).</p>

## Exigences fonctionnelles (70, regroupées par famille)

| Exigence : énoncé et critère d'acceptation mesurable | Orig. prio |
|---|---|
| *Données* | |
| **PA-01** Fournir le jeu C-MAPSS : 4 sous-jeux (train, test, RUL) chargés, 0 valeur manquante | S1e I |
| **DO-01** Stocker les données brutes : 4 sous-jeux versionnés dans data/, relus sans erreur | S1 I |
| **DO-02** Stocker les données prétraitées : données normalisées et lissées conservées et relisibles | S1 S |
| **DO-03** Conserver les séquences : fenêtres de 20 à 30 cycles conservées sur disque | S1 S |
| **DO-04** Versionner les modèles entraînés : poids identifiés par sous-jeu et modèle, versionnés par git | S1 S |
| **CO-01, EX-01** Charger les 4 sous-jeux : 26 colonnes, dimensions de data/readme.txt, 0 valeur manquante | S1 / RP I |
| *Préparation* | |
| **CO-02** Analyser les distributions : 21 capteurs tracés et commentés par sous-jeu | S1 I |
| **CO-03, CO-04, EX-02** Retirer les capteurs constants : 6 sur 21 en FD001, liste documentée, presque constant gardé | S1 / RP I |
| **CO-05, CO-06, EX-04** Régimes opératoires (FD002, FD004) : K-Means et min-max par régime, train seul | S1 / RP I |
| **CO-07** Réduire le bruit des signaux : moyenne mobile causale, moteur par moteur | S1 I |
| **CO-08** Construire la RUL : 0 au dernier cycle, décroît de 1 par vol | S1 I |
| **CO-09, EX-05** Plafonner la RUL à 125 : max = 125, valeurs plus basses intactes, puis −1 par vol | S1 / RP I |
| **CO-10** Associer la cible aux moteurs : RUL par moteur ; nombre de RUL incorrect refusé | S1 I |
| **CO-11** Séparer train et validation : aucun moteur à la fois en train et en validation | S1 I |
| **CO-12** Extraire les indicateurs de signaux : moyenne, écart-type glissants, écart initial recalculés à la main | S1 I |
| **EX-03** Rien appris hors de l'entraînement : normalisation et régimes appris sur le train, avant les plis en CV | RP I |
| *Modèles* | |
| **CO-13** Entraîner un modèle de référence : XGBoost FD001 reproduit à la tolérance de l'ADR-0009 | S1 I |
| **CO-14** Comparer plusieurs modèles classiques : 4 sous-jeux × (référence naïve, RF, XGBoost, LightGBM) | S1 I |
| **CO-16** Construire les séquences : fenêtre d'un seul moteur, cycles ≤ t, paresseuses = complètes | S1 I |
| **CO-17, CO-18** Entraîner LSTM et CNN 1D : poids rechargés, prédictions à 1e-4 près, graine 42 reprise | S1 I |
| **CO-19, EX-19** Transformer (option) : entraîné et évalué comme les autres réseaux, poids versionnés | S1+CdC / RP B |
| **CO-20** Prédire la RUL sur le test : 1 prédiction par moteur de test, au dernier cycle, par modèle | S1 I |
| **CO-23** Optimiser les hyperparamètres : gain ≥ 0,3 cycle, 3 découpages sur 3, Wilcoxon p < 0,05, par sous-jeu | S1 I |
| *Évaluation* | |
| **CO-15** Évaluer en régression : RMSE, MAE, score NASA, surestimations recalculés à la main | S1 I |
| **CO-21, CO-22** RMSE et score NASA : recalculés à la main ; surestimer coûte plus que sous-estimer | S1 I |
| **CO-24** Comparer les modèles (Wilcoxon) : toutes les paires comparées, sur le test, par sous-jeu | S1 I |
| **CO-25** Mesurer l'influence des capteurs : base + somme des contributions = prédiction, sur la référence | S1+CdC I |
| **CO-26** Identifier les capteurs influents : classement publié avec la méthode | S1+CdC I |
| **CO-28** Estimer l'intervalle de confiance : intervalle par prédiction, couverture mesurée sur le test | S1+CdC I |
| **EX-06** Battre le benchmark 18,97 : RMSE test FD001 < 18,97 et < 18,91 | RP I |
| **EX-07** Battre XGBoost final (12,73) : RMSE test FD001 du LSTM à 5 graines < 12,73 | RP S |
| **EX-08** Comparer à une baseline naïve : chaque modèle appris < Ridge < référence naïve (RMSE test) | RP I |
| **EX-09** Règle de retenue d'un réglage : décisions des 8 fichiers de confirmation conformes à la règle | RP I |
| **EX-11** Rapporter score NASA et surestimations : fichier sans ces métriques refusé ; 4 sous-jeux calculés | RP I |
| **EX-12** 4 sous-jeux, 6 modèles évalués : tableaux complets par sous-jeu et par modèle | RP I |
| **EX-13** Courbe d'apprentissage par famille : courbe pour les arbres et pour les réseaux | RP S |
| **SC-01, SC-02** Critères chiffrés sur FD001 : RMSE test < 18,91 et score NASA test < 1082,6 (XGBoost à la soutenance 1) | S1c I |
| *Démonstration* | |
| **IH-01** Choisir un moteur et un sous-jeu : la page s'ouvre sans exception ; 4 sous-jeux : direct = précalculé | S1 I |
| **IH-02** Explorer les signaux capteurs : capteur, moteur et sous-jeu au choix, signaux tracés | S1 S |
| **IH-03** Lancer la simulation temps réel : au cycle t : prédiction finie et positive par modèle, cycles 1 à t seuls | S1 I |
| **IH-04** Tracer la courbe de dégradation : RUL prédite tracée selon le cycle, vérité ensuite | S1 I |
| **IH-05** Afficher RUL prédite et réelle : RUL vraie calculée contre RUL_FD00X.txt, affichée après « Révéler » | S1 I |
| **IH-06** Afficher l'intervalle de confiance : intervalle affiché, couverture mesurée sur le test | S1+CdC I |
| **IH-07** Afficher les alertes : alerte si RUL prédite ≤ seuil (30 par défaut, 5 à 100) | S1+CdC I |
| **IH-08** Afficher l'influence des capteurs : capteurs les plus pesants affichés (contributions) | S1+CdC I |
| **IH-09** Comparer les modèles : tableau RMSE et score NASA ; fichier invalide : message | S1 I |
| **PA-03** Recevoir les alertes (GMAO simulée) : chaque alerte écrite et retrouvable dans la boîte simulée | S1e S |
| **CO-27** Prédire en flux simulé : prédiction au cycle t ne dépend que des cycles 1 à t | S1 I |
| **CO-29** Générer les alertes : alerte si RUL prédite ≤ seuil, cas limites corrects | S1+CdC I |
| *Robustesse* | |
| **EX-14** Démo avec les cycles 1 à t seuls : modifier les cycles > t ne change aucune prédiction | RP I |
| **EX-15** Direct = précalculé : écart maximal < 1e-4, 6 modèles × 4 sous-jeux | RP I |
| *Traçabilité* | |
| **DO-05** Archiver prédictions et alertes : archivées et relisibles avec leurs métadonnées | S1 S |
| **DO-06** Journaliser les métriques : métriques et réglages dans des fichiers datés relisibles | S1 S |
| **EX-10** Le test ne sert jamais à choisir : aucune racine de sélection n'atteint un lecteur du test | RP I |
| *Plateforme* | |
| **PA-02** Fournir les bibliothèques ML et SHAP : 8 bibliothèques listées dans requirements.txt et importées | S1e I |
| **CO-30** Orchestrer le pipeline : une commande prépare tout et signale l'échec d'une étape | S1 S |
| **CO-31** Mettre les prédictions à disposition : consultables sans le code (API ou application) | S1 S |
| **EX-20, EX-21, EX-22** API, base, flux : POST /predict testé ; schéma ER avant le SQL ; rejeu écrit en base | RP B |
