---
numero: 204
titre: Spécifications techniques et exigences testables
pages_max: 2
date_redaction: 2026-12-09
---

<style>table{font-size:8pt} p{font-size:9pt}</style>

## Origine des 80 exigences et changement de périmètre

La table [exigences.csv](../exigences/exigences.csv) compte **80 lignes** : **54 services** de la slide 2 du support de la soutenance 1 (IH-01 à 09, PA-01 à 03, SE-01 à 05, DO-01 à 06, CO-01 à 31), **24 exigences** EX-01 à EX-24 du rapport de prototypage du 2026-11-08, **2 critères chiffrés** de la slide 1 (SC-01, SC-02). L'audit du 2026-12-08 a trouvé des services disparus sans décision écrite : tous sont restaurés ([STATUS.md](../STATUS.md)). 58 indispensables, 15 souhaitables, 7 bonus ; 70 fonctionnelles, 10 non fonctionnelles.

**Périmètre** : l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), **proposée et non validée par l'équipe**, maintient IH-02, IH-06, IH-08, PA-03, SE-03, SE-04, DO-05, CO-25, CO-26, CO-28 et déclare non livrés SE-01, SE-02, SE-05, CO-19, CO-31, EX-20 à EX-24. L'[ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), **proposée aussi**, remplace ce point pour EX-20, EX-24 et CO-31 (demande du 2026-12-09). Aucun périmètre modifié n'est décidé ; « hors bonus » est un calcul en plus. **États** au commit testé `22ee9cd` ([matrice](../recette/matrice_conformite.md), 536 tests réussis) : 57 satisfaites (S), 16 partiellement (P), 6 non satisfaites (N), 1 non testée (T), soit 71 % en strict sur 80 et 75 % hors bonus.

<p class="petit">Statuts : [matrice de conformité](../recette/matrice_conformite.md). Origine : S1 = support S1 slide 2 (e : service externe ; +CdC : et cahier des charges) ; S1c = slide 1 ; RP = rapport de prototypage. S1 et RP sont hors dépôt (PDF 103 non fourni) : aucune vérification depuis le dépôt qu'aucune exigence n'a disparu. Priorité : I indispensable, S souhaitable, B bonus. Non livré : SE-01, SE-02, DO-03 (séquences recalculées à la volée), CO-19, EX-19 (Transformer), EX-21 (base). État (S, P, N, T) : satisfaite, partiellement, non satisfaite, non testée ; plusieurs lettres : plusieurs identifiants.</p>

## Exigences non fonctionnelles (10)

| ID, exigence | Orig. prio | Critère mesurable | État au 2026-12-09 |
|---|---|---|---|
| EX-23 Latence | RP B | p95 d'une prédiction (préparation + modèle) ≤ 200 ms par modèle, 4 sous-jeux ; objectif du 2026-11-04 | <span class="st-livre">livré</span> p95 max 27,2 ms (`9781d44`), CNN 1D, FD003 ; 3 séries, une machine, un utilisateur ; 7 modèles « origine connue » × 4 sous-jeux ; modèles sans origine non mesurés en direct. Latence HTTP de l'API mesurée à part (`2457ce4`, 240 appels par cas, p95 de 11,3 à 68,4 ms), pour information : autre geste que celui d'EX-23 |
| EX-16 Reproductibilité | RP I | graines fixées, poids rechargés, mêmes prédictions à 1e-4, environnement reconstructible depuis requirements-lock.txt | <span class="st-partiel">partiel</span> XGBoost final : 12,73 (machine de Matisse), 12,78 (Mac arm64), 12,44 (Linux), cause non établie ; autres modèles identiques ; [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md) proposée |
| EX-17 Suite de tests ; EX-18 docstrings | RP I | 0 échec, 0 test sauté, macOS, Python 3.13 ; 100 % des fonctions et classes de src/, app/, scripts/, tests/ avec docstring (le test contrôle aussi api/) | <span class="st-livre">livré</span> 536 réussis, 0 sauté (`22ee9cd`, 285 s) ; sans artefact (`2457ce4`, 515 tests alors) : 410 réussis, 105 sautés ; Linux (run 48310617517, tête `cdc2b7f`) : 443 réussis, 93 sautés, soit 536 |
| SE-03 Validation des entrées | S1 I | entrée invalide refusée avec un message qui dit quoi corriger, sans exception ni prédiction absurde ; fichier d'un autre sous-jeu refusé | <span class="st-partiel">partiel</span> virgule décimale, en-tête, colonne aberrante signalés ; FD001 refusé sous FD002/FD004 ; 0 faux rejet sur 707 moteurs ; **non tenu** : FD001 et FD003, comme FD002 et FD004, indiscernables (mêmes régimes) ; sous 10 cycles, régimes non fiables ; mêmes refus par l'API (test_api.py) |
| SE-04 Traçabilité | S1 S | journal de chaque prédiction et alerte : date, moteur, cycle, modèle | <span class="st-livre">livré</span> fichiers locaux ; l'API journalise chaque appel |
| SE-01, SE-02 Authentification, rôles ; SE-05 Secrets | S1 S | non authentifié refusé ; 2 rôles, droits différents ; aucun secret versionné (.env, secrets.toml) | <span class="st-non-livre">non livré</span> ; SE-05 <span class="st-partiel">partiel</span> (exclusion git) |
| EX-24 Déploiement | RP B | docker compose up sur machine propre | <span class="st-partiel">partiel</span> image construite et interrogée sous Linux (job « image », run 48198673518) ; `docker compose up` jamais lancé (moteur Docker arrêté) |

<p class="petit">Imposée ou déduite : EX-16, EX-17 déduites par l'équipe (EX-16 : sans graines ni environnement figés, aucun chiffre ne se refait ; EX-17 : une suite verte rejoue les preuves des autres exigences) ; EX-18 (règle 2 d'AGENTS.md) ; EX-23 : objectif du 2026-11-04 ([mesures](../resultats/mesures/README.md)) ; SE-01 à SE-05 : déduites à la soutenance 1 pour la plateforme en ligne de la slide 6 ([ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md)) ; EX-24 : Phase 6 du [cahier des charges](../cahier_des_charges.md). **Mise en ligne** : API prête, non mise en ligne, hébergement à décider ([ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md) : Space Hugging Face refusé le 2026-12-09, options gratuites à choisir par l'équipe). [Robustesse](../resultats/robustesse/README.md) : mesurée après coup, sans exigence écrite. Mode sans origine : aucune exigence écrite ; protocole encore partiel (205), donc non « évalué » (règle 11 d'AGENTS.md) ; l'arbitrage précision contre suivi court (sous 54 vols : « peu fiable ») est une décision de l'équipe, non prise.</p>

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
| **CO-13** Entraîner un modèle de référence : XGBoost FD001 reproduit à la tolérance de l'ADR-0009 (infirmé sous Linux ; ADR-0011 proposée) | S1 I | S |
| **CO-14, CO-24** Comparer les modèles classiques : 4 sous-jeux × (référence, RF, XGBoost, LightGBM) ; Wilcoxon sur toutes les paires | S1 I | S |
| **CO-16** Construire les séquences : fenêtre d'un seul moteur, cycles ≤ t, paresseuses = complètes | S1 I | S |
| **CO-17, CO-18** Entraîner LSTM et CNN 1D : poids rechargés, prédictions à 1e-4 près, graine 42 reprise | S1 I | S |
| **CO-19, EX-19** Transformer (option) : entraîné et évalué comme les autres réseaux, poids versionnés | S1+CdC / RP B | N |
| **CO-20** Prédire la RUL sur le test : 1 prédiction par moteur de test, au dernier cycle, par modèle | S1 I | S |
| **CO-23** Optimiser les hyperparamètres : gain ≥ 0,3 cycle, 3 découpages sur 3, Wilcoxon p < 0,05, par sous-jeu | S1 I | P |
| **CO-15, CO-21, CO-22** Évaluer en régression : RMSE, MAE, score NASA, surestimations recalculés à la main ; surestimer coûte plus | S1 I | S |
| **CO-25, CO-26** Mesurer et classer l'influence des capteurs : mesurée (contributions de Shapley natives, sans le paquet `shap`) pour XGBoost et LightGBM seulement, ni LSTM ni Random Forest | S1+CdC I | P (CO-26 : S) |
| **CO-28** Intervalle de confiance par prédiction, couverture mesurée sur le test (visée 90 %, mesurée 66,5 % à 84 % arbres, 19 % à 48 % enveloppe LSTM) | S1+CdC I | P |
| **EX-06** Battre le benchmark 18,97 : RMSE test FD001 < 18,97 et < 18,91 | RP I | S |
| **EX-07** Battre XGBoost final (12,73) : RMSE test FD001 du LSTM à 5 graines < 12,73 ; écart non significatif (Wilcoxon corrigé p = 0,061) | RP S | S |
| **EX-08** Comparer à une baseline naïve : chaque modèle appris < Ridge < référence naïve (RMSE test) | RP I | S |
| **EX-09** Règle de retenue d'un réglage : décisions des 8 fichiers de confirmation conformes à la règle | RP I | S |
| **EX-11, EX-12** Rapporter score NASA et surestimations, 4 sous-jeux, 6 modèles : fichier sans ces métriques refusé ; tableaux complets | RP I | S |
| **EX-13** Courbe d'apprentissage par famille : arbres (XGBoost FD001 : figure, sans test lié) et LSTM retenu (configuration de l'ensemble, une graine de réseau, 42), FD001 à FD004 ([index](../resultats/protocole_reseaux/README.md)) ; baisse du RMSE de validation de 3/4 à tous les moteurs : −0,351 (FD001, bruit d'une graine), +0,666, +0,588, +0,183 ; CNN 1D : sans courbe | RP S | S |
| **SC-01, SC-02** Critères chiffrés sur FD001 : RMSE test < 18,91 et score NASA test < 1082,6 (XGBoost à la soutenance 1) | S1c I | S |
| **IH-01, IH-02** Choisir un moteur, un sous-jeu, un capteur : page sans exception, signaux tracés ; direct = précalculé | S1 I / S | S |
| **IH-03** Lancer la simulation temps réel : au cycle t : prédiction finie et positive par modèle, cycles 1 à t seuls | S1 I | S |
| **IH-04, IH-05** Courbe de dégradation, RUL prédite et réelle : RUL prédite par cycle ; RUL vraie lue dans RUL_FD00X.txt, affichée après « Révéler » | S1 I | S |
| **IH-06** Afficher l'intervalle de confiance : intervalle affiché, couverture mesurée sur le test | S1+CdC I | S |
| **IH-07** Afficher les alertes : alerte si RUL prédite ≤ seuil (30 par défaut, 5 à 100) | S1+CdC I | S |
| **IH-08** Afficher l'influence des capteurs : capteurs les plus pesants affichés (contributions) | S1+CdC I | S |
| **IH-09** Comparer les modèles : tableau RMSE et score NASA ; fichier invalide : message | S1 I | S |
| **PA-03** Recevoir les alertes (GMAO simulée) : chaque alerte écrite et retrouvable dans la boîte simulée | S1e S | S |
| **CO-29** Générer les alertes : alerte si RUL prédite ≤ seuil, cas limites corrects | S1+CdC I | S |
| **CO-27, EX-14** Flux simulé avec les cycles 1 à t seuls : modifier les cycles > t ne change rien | S1 / RP I | S |
| **EX-15** Direct = précalculé : écart maximal < 1e-4, 6 modèles × 4 sous-jeux | RP I | S |
| **DO-05, DO-06** Archiver prédictions, alertes, métriques : relisibles, avec réglages, datés | S1 S | P |
| **EX-10** Le test ne sert jamais à choisir : aucune racine de sélection n'atteint un lecteur du test | RP I | P |
| **PA-02, CO-30, CO-31** 8 bibliothèques ML et SHAP ; pipeline en une commande, échec signalé ; prédictions consultables sans accès au code | S1e I / S1 S | P (CO-31 : S) |
| **EX-20, EX-21, EX-22** API, base, flux : POST /predict testé ([test_api.py](../../tests/test_api.py)), non en ligne ; schéma ER avant le SQL ; rejeu écrit en base | RP B | S, N, P |
