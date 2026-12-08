---
numero: 204
titre: Spécifications techniques et exigences testables
pages_max: 2
date_redaction: 2026-12-08
---

## Origine des 80 exigences et changement de périmètre

La table [exigences.csv](../exigences/exigences.csv) (annexe : détail complet) compte **80 lignes** : **54 services** de la slide 2 du support de la soutenance 1 (IH-01 à 09, PA-01 à 03, SE-01 à 05, DO-01 à 06, CO-01 à 31), **24 exigences** EX-01 à EX-24 du rapport de prototypage du 2026-11-08, **2 critères chiffrés** de la slide 1 (SC-01, SC-02). Le rapport ne reprenait que les EX ; l'audit du 2026-12-08 a trouvé des services disparus sans décision écrite : tous sont restaurés ([STATUS.md](../STATUS.md)). 58 indispensables, 15 souhaitables, 7 bonus ; 70 fonctionnelles, 10 non fonctionnelles.

**Périmètre** : l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), **proposée et non validée par l'équipe**, maintient IH-02, IH-06, IH-08, PA-03, SE-03, SE-04, DO-05, CO-25, CO-26, CO-28 et déclare non livrés SE-01, SE-02, SE-05, CO-19, CO-31, EX-20 à EX-24. Aucun périmètre modifié n'est décidé : le seul calculé en plus de l'initial est « hors bonus ». **États** au commit `86e2b5c` ([matrice](../recette/matrice_conformite.md), 354 tests réussis) : 55 satisfaites (S), 16 partiellement (P), 8 non satisfaites (N), 1 non testée (T).

<p class="petit">Statuts : [matrice de conformité](../recette/matrice_conformite.md). Origine : S1 = support S1 slide 2 (e : service externe ; +CdC : et cahier des charges) ; S1c = critère de la slide 1 ; RP = rapport de prototypage. S1 et RP sont hors dépôt ; le PDF 103 (S1) n'est pas fourni, RP n'a aucun document à déposer (le 209 est le support 2) : aucune vérification depuis le dépôt qu'aucune exigence n'a disparu. Priorité (I, S, B) : indispensable, souhaitable, bonus. Non livré : SE-01, SE-02 (démonstration locale), DO-03 (séquences recalculées à la volée, non conservées), CO-19, EX-19 (Transformer, option), EX-20, EX-21, EX-24 (Phase 6, bonus). État (S, P, N, T) : satisfaite, partiellement, non satisfaite, non testée ; plusieurs lettres pour plusieurs identifiants.</p>

## Exigences non fonctionnelles (10)

| ID, exigence | Orig. prio | Critère mesurable | État au 2026-12-08 |
|---|---|---|---|
| EX-23 Latence | RP B | p95 d'une prédiction (préparation + modèle) ≤ 200 ms par modèle, 4 sous-jeux ; objectif du 2026-11-04, écrit pour tous les cycles d'un moteur, appliqué ici au cycle t | <span class="st-livre">livré</span> p95 max 27,2 ms (CNN 1D, FD003), 3 séries (étendue 0,06 à 2,44 ms), une machine, un utilisateur |
| EX-16 Reproductibilité | RP I | graines fixées, poids rechargés, mêmes prédictions à 1e-4, environnement reconstructible depuis requirements-lock.txt | <span class="st-partiel">partiel</span> XGBoost final : 12,73 (machine de Matisse, plateforme non relevée), 12,78 (Mac arm64), 12,44 (Linux x86_64), cause non établie ; autres modèles identiques sur Mac et Linux ; référence par plateforme proposée ([ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md)) |
| EX-17 Suite de tests ; EX-18 docstrings | RP I | 0 échec, 0 test sauté, macOS, Python 3.13 ; 100 % des fonctions et classes de src/, app/, scripts/, tests/ avec docstring | <span class="st-livre">livré</span> 354 réussis, 0 sauté avec les modèles ; sans artefact : 268 et 86 sautés ; Linux (CI) : 279 et 75 |
| SE-03 Validation des entrées | S1 I | entrée invalide refusée avec un message qui dit quoi corriger, sans exception ni prédiction absurde | <span class="st-livre">livré</span> virgule décimale et en-tête non reconnu expliqués, colonne constante aberrante signalée, fichier FD001 refusé sous FD002/FD004, aucun faux rejet sur 707 moteurs. Limite : fichier à un régime sous un sous-jeu à six non détecté sous 10 cycles |
| SE-04 Traçabilité | S1 S | journal de chaque prédiction et alerte : date, moteur, cycle, modèle | <span class="st-livre">livré</span> fichiers locaux |
| SE-01, SE-02 Authentification, rôles ; EX-24 déploiement | S1 S, RP B | non authentifié refusé ; 2 rôles, droits différents ; docker compose up sur machine propre | <span class="st-non-livre">non livré</span> |
| SE-05 Secrets | S1 S | aucun secret versionné (.env, secrets.toml) | <span class="st-partiel">partiel</span> exclusion git |

<p class="petit">Imposée ou déduite : EX-16, EX-17 déduites par l'équipe (un tiers retrouve les chiffres) ; EX-18 (règle 2 d'AGENTS.md) ; EX-23 : objectif du 2026-11-04 ([mesures](../resultats/mesures/README.md)) ; SE-01 à SE-05 : déduites à la soutenance 1 pour la plateforme en ligne de la slide 6 ([ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md)) ; EX-24 : Phase 6 du [cahier des charges](../cahier_des_charges.md), bonus. Panne : `.pt` illisible, réseau indisponible (fichier nommé) ; `.joblib` illisible, réentraîné par « Tester un moteur », indisponible sur « Expliquer » (test_pannes.py, page non ouverte) ; `.pt` altéré au milieu : non détecté. Aucune exigence non fonctionnelle n'a été vérifiée sous charge contrôlée ni à plusieurs utilisateurs. Robustesse (historique tronqué, bruit, capteur figé) : [mesurée](../resultats/robustesse/README.md) après coup, sans exigence écrite avant.</p>

## Exigences fonctionnelles (70, dans l'ordre des familles du document 205)

| Exigence : énoncé et critère d'acceptation mesurable | Orig. prio | État |
|---|---|---|
| **PA-01, DO-01** Fournir et stocker le jeu C-MAPSS : 4 sous-jeux (train, test, RUL) versionnés dans data/, relus sans erreur, 0 valeur manquante | S1 I | S |
| **DO-02, DO-04** Stocker les données prétraitées (normalisées, lissées, relisibles) ; versionner les poids par sous-jeu et modèle | S1 S | P |
| **DO-03** Conserver les séquences : fenêtres de 20 à 30 cycles conservées sur disque | S1 S | N |
| **CO-01, EX-01** Charger les 4 sous-jeux : 26 colonnes, dimensions de data/readme.txt, 0 valeur manquante | S1 / RP I | S |
| **CO-02** Analyser les distributions : 21 capteurs tracés et commentés par sous-jeu | S1 I | T |
| **CO-03, CO-04, EX-02** Retirer les capteurs constants : 6 sur 21 en FD001, liste documentée | S1 / RP I | S |
| **CO-05, CO-06, EX-04** Régimes opératoires (FD002, FD004) : K-Means et min-max par régime, train seul | S1 / RP I | S |
| **CO-07** Réduire le bruit des signaux : moyenne mobile causale, moteur par moteur | S1 I | S |
| **CO-08, CO-09, EX-05** Construire la RUL, plafonnée à 125 : 0 au dernier cycle, −1 par vol, max = 125, valeurs plus basses intactes | S1 / RP I | S |
| **CO-10, CO-11** RUL par moteur, nombre de RUL incorrect refusé ; aucun moteur à la fois en train et en validation | S1 I | S |
| **CO-12** Extraire les indicateurs de signaux : moyenne, écart-type glissants, écart initial recalculés à la main | S1 I | S |
| **EX-03** Rien appris hors de l'entraînement : normalisation et régimes appris sur le train, avant les plis en CV | RP I | P |
| **CO-13** Entraîner un modèle de référence : XGBoost FD001 reproduit à la tolérance de l'ADR-0009 (critère écrit, infirmé sous Linux ; référence par plateforme proposée par l'ADR-0011, non validée) | S1 I | S |
| **CO-14, CO-24** Comparer les modèles classiques : 4 sous-jeux × (référence naïve, RF, XGBoost, LightGBM) ; Wilcoxon sur toutes les paires, sur le test | S1 I | S |
| **CO-16** Construire les séquences : fenêtre d'un seul moteur, cycles ≤ t, paresseuses = complètes | S1 I | S |
| **CO-17, CO-18** Entraîner LSTM et CNN 1D : poids rechargés, prédictions à 1e-4 près, graine 42 reprise | S1 I | S |
| **CO-19, EX-19** Transformer (option) : entraîné et évalué comme les autres réseaux, poids versionnés | S1+CdC / RP B | N |
| **CO-20** Prédire la RUL sur le test : 1 prédiction par moteur de test, au dernier cycle, par modèle | S1 I | S |
| **CO-23** Optimiser les hyperparamètres : gain ≥ 0,3 cycle, 3 découpages sur 3, Wilcoxon p < 0,05, par sous-jeu | S1 I | P |
| **CO-15, CO-21, CO-22** Évaluer en régression : RMSE, MAE, score NASA, surestimations recalculés à la main ; surestimer coûte plus que sous-estimer | S1 I | S |
| **CO-25, CO-26** Mesurer et classer l'influence des capteurs (classement publié avec la méthode) : influence de chaque capteur mesurée (SHAP) sur le modèle de référence et un moteur ; XGBoost et LightGBM seulement, ni LSTM ni Random Forest | S1+CdC I | P (CO-26 : S) |
| **CO-28** Estimer l'intervalle de confiance : intervalle par prédiction, couverture mesurée sur le test (visée 90 %, mesurée 66,5 % à 84 % pour les arbres, 19 % à 48 % pour l'enveloppe LSTM) | S1+CdC I | P |
| **EX-06** Battre le benchmark 18,97 : RMSE test FD001 < 18,97 et < 18,91 | RP I | S |
| **EX-07** Battre XGBoost final (12,73) : RMSE test FD001 du LSTM à 5 graines < 12,73 ; écart non démontré significatif (Wilcoxon corrigé p = 0,061) | RP S | S |
| **EX-08** Comparer à une baseline naïve : chaque modèle appris < Ridge < référence naïve (RMSE test) | RP I | S |
| **EX-09** Règle de retenue d'un réglage : décisions des 8 fichiers de confirmation conformes à la règle | RP I | S |
| **EX-11, EX-12** Rapporter score NASA et surestimations, 4 sous-jeux, 6 modèles : fichier sans ces métriques refusé ; tableaux complets par sous-jeu et par modèle | RP I | S |
| **EX-13** Courbe d'apprentissage par famille : courbe pour les arbres et pour les réseaux | RP S | P |
| **SC-01, SC-02** Critères chiffrés sur FD001 : RMSE test < 18,91 et score NASA test < 1082,6 (XGBoost à la soutenance 1) | S1c I | S |
| **IH-01, IH-02** Choisir un moteur, un sous-jeu, un capteur : la page s'ouvre sans exception, signaux tracés ; 4 sous-jeux : direct = précalculé | S1 I / S | S |
| **IH-03** Lancer la simulation temps réel : au cycle t : prédiction finie et positive par modèle, cycles 1 à t seuls | S1 I | S |
| **IH-04, IH-05** Courbe de dégradation, RUL prédite et réelle : RUL prédite tracée selon le cycle ; RUL vraie calculée contre RUL_FD00X.txt, affichée après « Révéler » | S1 I | S |
| **IH-06** Afficher l'intervalle de confiance : intervalle affiché, couverture mesurée sur le test | S1+CdC I | S |
| **IH-07** Afficher les alertes : alerte si RUL prédite ≤ seuil (30 par défaut, 5 à 100) | S1+CdC I | S |
| **IH-08** Afficher l'influence des capteurs : capteurs les plus pesants affichés (contributions) | S1+CdC I | S |
| **IH-09** Comparer les modèles : tableau RMSE et score NASA ; fichier invalide : message | S1 I | S |
| **PA-03** Recevoir les alertes (GMAO simulée) : chaque alerte écrite et retrouvable dans la boîte simulée | S1e S | S |
| **CO-29** Générer les alertes : alerte si RUL prédite ≤ seuil, cas limites corrects | S1+CdC I | S |
| **CO-27, EX-14** Flux simulé avec les cycles 1 à t seuls : modifier les cycles > t ne change aucune prédiction | S1 / RP I | S |
| **EX-15** Direct = précalculé : écart maximal < 1e-4, 6 modèles × 4 sous-jeux | RP I | S |
| **DO-05, DO-06** Archiver prédictions, alertes et métriques : relisibles, avec métadonnées et réglages, fichiers datés | S1 S | P |
| **EX-10** Le test ne sert jamais à choisir : aucune racine de sélection n'atteint un lecteur du test | RP I | P |
| **PA-02, CO-30, CO-31** 8 bibliothèques ML et SHAP importées ; pipeline en une commande, échec signalé ; prédictions consultables sans le code | S1 | P |
| **EX-20, EX-21, EX-22** API, base, flux : POST /predict testé ; schéma ER avant le SQL ; rejeu écrit en base | RP B | N/N/P |
