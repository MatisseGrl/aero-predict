---
numero: 310
titre: Cahier de recette et matrice de conformité
pages_max: 3
date_redaction: 2026-12-08
---

## Version testée et taux de conformité

**Version testée** : commit `86e2b5c`, run du 2026-12-08 (22:07), Python 3.13.9, macOS arm64 ; **354 tests réussis**, 0 échoué, 0 sauté (pytest : 201 s) ; sans artefact : 268 réussis, 86 sautés (un test sauté ne prouve rien). Cette version et cette date valent pour chaque ligne ci-dessous. « Satisfaite » : tous les tests liés réussissent ; les autres statuts viennent de [exigences.csv](../exigences/exigences.csv) ou d'un test en échec. La plus grande partie des tests et du code a été écrite avec Claude Code, sous la conduite de membres de l'équipe. Les lots du 2026-12-08 ont été relus par des agents, sans relecture par un membre de l'équipe ([STATUS.md](../STATUS.md)).

| Statut | Périmètre initial | Hors bonus |
|---|---|---|
| satisfaite | 55 | 54 |
| partiellement satisfaite | 16 | 15 |
| non satisfaite | 8 | 3 |
| non testée | 1 | 1 |
| **Total** | 80 | 73 |
| **Taux strict** (satisfaites seules) | **55 / 80 = 69 %** | **54 / 73 = 74 %** |
| Taux indicatif (partielles comptées 0,5) | 63 / 80 = 79 % | 61,5 / 73 = 84 % |

Le **périmètre initial** (80 lignes) : soutenance 1 (54 services), rapport de prototypage (EX-01 à EX-24), deux critères chiffrés (SC-01, SC-02). **Hors bonus** (73 lignes) retire les 7 lignes bonus (CO-19, EX-19 à EX-24 : Transformer et Phase 6) : ce n'est **pas un périmètre modifié décidé par l'équipe**, seulement le calcul dans le sens de l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), **proposée et non validée** ; SE-01 et SE-02 (non satisfaites), SE-05 et CO-31 (partiellement) restent des écarts hors bonus. Indispensables (58) : 50 satisfaites, 7 partiellement, 1 non testée, 0 non satisfaite.

**Preuves datées.** EX-23 : mesure du 2026-12-08, commit `9781d44`. Preuves par revue (PA-02, DO-04, DO-06, CO-02, CO-30, EX-13, EX-21) : **non relues**, ni date ni relecteur ; par démonstration (SE-01, SE-02, DO-03, CO-19, EX-19, EX-24) : non livrés. **IH-06 et IH-08** : critère d'affichage tenu ; couverture trop basse et influence limitée aux arbres portées par CO-28 et CO-25.

## Exigences satisfaites (55)

Méthode : test automatique, sauf EX-23 (mesure). Énoncés : [document 204](204_specifications_exigences_testables.md). Preuve : fichier `tests/test_<nom>.py`, ou fichier cité.

| ID | Critère d'acceptation (court) | Preuve |
|---|---|---|
| <span style="white-space:nowrap">IH-01</span> | la page s'ouvre sans exception ; 4 sous-jeux : direct = précalculé | [application](../../tests/test_application.py), [anti_triche](../../tests/test_anti_triche.py) |
| <span style="white-space:nowrap">IH-02</span> | capteur, moteur et sous-jeu au choix, signaux tracés | [application](../../tests/test_application.py) |
| <span style="white-space:nowrap">IH-03</span> | rejeu cycle par cycle : au cycle t, prédiction avec les cycles 1 à t, minuteur de lecture non exercé hors démonstration | [application](../../tests/test_application.py), [anti_triche](../../tests/test_anti_triche.py), [lecture](../../tests/test_lecture.py) |
| <span style="white-space:nowrap">IH-04</span> | une courbe par modèle coché, vérité tracée après « Révéler » | [application](../../tests/test_application.py) |
| <span style="white-space:nowrap">IH-05</span> | RUL vraie égale à RUL_FD00X.txt, écart affiché après « Révéler » | [contrat_predictions](../../tests/test_contrat_predictions.py), [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py), [application](../../tests/test_application.py) |
| <span style="white-space:nowrap">IH-06</span> | intervalle affiché, couverture mesurée sur le test | [intervalle](../../tests/test_intervalle.py) |
| <span style="white-space:nowrap">IH-07</span> | alerte si RUL prédite ≤ seuil (30, réglable 5 à 100), badge suivant le seuil | [alertes](../../tests/test_alertes.py), [entrees_invalides](../../tests/test_entrees_invalides.py), [application](../../tests/test_application.py) |
| <span style="white-space:nowrap">IH-08</span> | capteurs les plus pesants affichés (contributions) | [explicabilite](../../tests/test_explicabilite.py) |
| <span style="white-space:nowrap">IH-09</span> | tableau RMSE et score NASA ; fichier invalide : message | [application](../../tests/test_application.py), [exigences](../../tests/test_exigences.py), [contrat_predictions](../../tests/test_contrat_predictions.py) |
| <span style="white-space:nowrap">PA-01</span> | 4 sous-jeux (train, test, RUL) chargés, 0 valeur manquante | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">PA-03</span> | chaque alerte écrite et retrouvable dans la boîte simulée | [journal](../../tests/test_journal.py) |
| <span style="white-space:nowrap">SE-03</span> | toute entrée invalide refusée avec message, sans exception ; limite : fichier à un régime de moins de 10 cycles non détecté sous un sous-jeu à six ; colonne constante aberrante : avertissement | [entrees_invalides](../../tests/test_entrees_invalides.py), [application](../../tests/test_application.py) |
| <span style="white-space:nowrap">SE-04</span> | journal avec date, moteur, cycle et modèle | [journal](../../tests/test_journal.py) |
| <span style="white-space:nowrap">DO-01</span> | 4 sous-jeux versionnés dans data/, relus sans erreur | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">CO-01</span> | 26 colonnes, comptes attendus, 0 valeur manquante | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">CO-03</span> | 6 sur 21 en FD001 ; capteur presque constant conservé | [preprocessing](../../tests/test_preprocessing.py), [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">CO-04</span> | 21 capteurs réduits à 15 en FD001, autres colonnes gardées | [preprocessing](../../tests/test_preprocessing.py), [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">CO-05</span> | K-Means appris sur le train seul (FD002, FD004) | [anti_triche](../../tests/test_anti_triche.py), [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">CO-06</span> | min-max par régime appris sur le train, appliqué au test | [anti_triche](../../tests/test_anti_triche.py), [exigences](../../tests/test_exigences.py), [preprocessing](../../tests/test_preprocessing.py) |
| <span style="white-space:nowrap">CO-07</span> | moyenne mobile causale, moteur par moteur | [preprocessing](../../tests/test_preprocessing.py) |
| <span style="white-space:nowrap">CO-08</span> | 0 au dernier cycle, décroît de 1 par vol | [preprocessing](../../tests/test_preprocessing.py), [contrat_predictions](../../tests/test_contrat_predictions.py) |
| <span style="white-space:nowrap">CO-09</span> | plafond à 125, valeurs plus basses intactes | [preprocessing](../../tests/test_preprocessing.py) |
| <span style="white-space:nowrap">CO-10</span> | RUL par moteur ; nombre de RUL incorrect refusé | [preprocessing](../../tests/test_preprocessing.py), [contrat_predictions](../../tests/test_contrat_predictions.py) |
| <span style="white-space:nowrap">CO-11</span> | aucun moteur à la fois en train et en validation | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">CO-12</span> | moyenne, écart-type glissants, écart initial recalculés à la main | [features](../../tests/test_features.py) |
| <span style="white-space:nowrap">CO-13</span> | XGBoost FD001 reproduit ; critère écrit : tolérance de l'ADR-0009 (infirmée sous Linux ; remplacement proposé par l'ADR-0011, non validé) | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| <span style="white-space:nowrap">CO-14</span> | 4 sous-jeux × (référence naïve, RF, XGBoost, LightGBM) | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| <span style="white-space:nowrap">CO-15</span> | RMSE, MAE, score NASA, surestimations recalculés à la main | [evaluation](../../tests/test_evaluation.py) |
| <span style="white-space:nowrap">CO-16</span> | fenêtre d'un seul moteur, cycles ≤ t, paresseuses = complètes | [fenetres_paresseuses](../../tests/test_fenetres_paresseuses.py), [anti_triche](../../tests/test_anti_triche.py) |
| <span style="white-space:nowrap">CO-17</span> | LSTM : poids rechargés, prédictions à 1e-4, graine 42 reprise | [anti_triche](../../tests/test_anti_triche.py), [fenetres_paresseuses](../../tests/test_fenetres_paresseuses.py) |
| <span style="white-space:nowrap">CO-18</span> | CNN 1D : poids rechargés, prédictions à 1e-4 | [anti_triche](../../tests/test_anti_triche.py) |
| <span style="white-space:nowrap">CO-20</span> | 1 prédiction par moteur de test, au dernier cycle, par modèle | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py), [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">CO-21</span> | recalculé à la main, nul si parfait, insensible au signe | [evaluation](../../tests/test_evaluation.py) |
| <span style="white-space:nowrap">CO-22</span> | recalculé à la main, surestimer coûte plus, 0 si parfait | [evaluation](../../tests/test_evaluation.py) |
| <span style="white-space:nowrap">CO-24</span> | toutes les paires comparées, sur le test, par sous-jeu | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| <span style="white-space:nowrap">CO-26</span> | classement publié avec la méthode | [explicabilite](../../tests/test_explicabilite.py) |
| <span style="white-space:nowrap">CO-27</span> | prédiction au cycle t ne dépend que des cycles 1 à t | [application](../../tests/test_application.py), [anti_triche](../../tests/test_anti_triche.py) |
| <span style="white-space:nowrap">CO-29</span> | alerte si RUL prédite ≤ seuil, cas limites corrects | [alertes](../../tests/test_alertes.py) |
| <span style="white-space:nowrap">EX-01</span> | 0 valeur manquante, dimensions de data/readme.txt | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">EX-02</span> | 6 sur 21 en FD001, liste documentée | [preprocessing](../../tests/test_preprocessing.py), [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">EX-04</span> | K-Means et min-max appris sur le train seul | [anti_triche](../../tests/test_anti_triche.py), [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">EX-05</span> | max = 125, puis décroissance de 1 par vol | [preprocessing](../../tests/test_preprocessing.py) |
| <span style="white-space:nowrap">EX-06</span> | RMSE test FD001 < 18,97 et < 18,91 | [exigences](../../tests/test_exigences.py), [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| <span style="white-space:nowrap">EX-07</span> | RMSE test FD001 du LSTM à 5 graines < 12,73 ; écart non démontré significatif (Wilcoxon corrigé p = 0,061 ; bootstrap −1,62 [−3,47 ; +0,15], [incertitude](../resultats/incertitude/README.md)) | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">EX-08</span> | chaque modèle appris < Ridge < référence naïve (RMSE test) | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| <span style="white-space:nowrap">EX-09</span> | décisions des 8 fichiers de confirmation conformes à la règle | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">EX-11</span> | fichier sans ces métriques refusé ; 4 sous-jeux calculés | [contrat_predictions](../../tests/test_contrat_predictions.py), [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">EX-12</span> | tableaux complets par sous-jeu et par modèle | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py), [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">EX-14</span> | modifier les cycles > t ne change aucune prédiction | [anti_triche](../../tests/test_anti_triche.py), [features](../../tests/test_features.py), [preprocessing](../../tests/test_preprocessing.py) |
| <span style="white-space:nowrap">EX-15</span> | écart maximal < 1e-4, 6 modèles × 4 sous-jeux | [anti_triche](../../tests/test_anti_triche.py) |
| <span style="white-space:nowrap">EX-17</span> | 0 échec, 0 test sauté, macOS et Python 3.13 | [tests/](../../tests/) : 354 réussis avec les modèles ; sans artefact 268 réussis, 86 sautés |
| <span style="white-space:nowrap">EX-18</span> | 100 % des fonctions et classes de src/, app/, scripts/, tests/ | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">EX-23</span> | p95 ≤ 200 ms par modèle, 4 sous-jeux (mesuré : 27,2 ms au pire) | [mesures](../../tests/test_mesures.py), [données de mesure](../resultats/mesures/README.md) |
| <span style="white-space:nowrap">SC-01</span> | meilleur modèle < 18,91 (XGBoost 18,91 à la soutenance 1) | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">SC-02</span> | meilleur modèle < 1082,6 (XGBoost 1082,6 à la soutenance 1) | [exigences](../../tests/test_exigences.py) |

## Écarts : critère, cause, conséquence, action (25)

**Aucun responsable ni échéance n'est décidé** : ces actions sont des propositions de rédaction, pas des engagements de l'équipe. Aucun avenant daté n'existe : ceux cités restent à écrire. Annexe : [matrice_conformite.md](../recette/matrice_conformite.md), générée par `scripts/generer_matrice_conformite.py` (3 à 8 min).

### Partiellement satisfaites (16) <span class="st-partiel">partiel</span>

| ID | Critère ; méthode ; preuve | Cause → conséquence | Action |
|---|---|---|---|
| <span style="white-space:nowrap">PA-02</span> | 8 bibliothèques listées et importées ; revue ; [requirements.txt](../../requirements.txt), [lock](../../requirements-lock.txt) | shap ni listé ni importé, contributions natives des arbres (ADR-0010, proposée) → critère non tenu à la lettre. | Faire valider l'ADR-0010, ou ajouter shap. |
| <span style="white-space:nowrap">SE-05</span> | aucun secret versionné, .env et secrets.toml exclus ; test ; [exigences](../../tests/test_exigences.py), [.gitignore](../../.gitignore) | Aucun secret manipulé, seule l'exclusion git existe → sans objet sans SE-01 ni Phase 6. | Lire les secrets (st.secrets) avec l'authentification. |
| <span style="white-space:nowrap">DO-02</span> | données prétraitées conservées et relisibles ; test ; [anti_triche](../../tests/test_anti_triche.py), [inference](../../src/inference.py) | Préparation recalculée à chaque chargement → reproductible, mais rien de stocké. | Écrire un fichier, ou déclarer le recalcul comme choix. |
| <span style="white-space:nowrap">DO-04</span> | poids identifiés par sous-jeu et modèle, versionnés ; revue ; [models/04h/](../../models/04h/), [.gitignore](../../.gitignore) | 16 modèles .joblib exclus de git, pas de table des versions → un clone les régénère (14 min 2 s en environnement neuf). | Versionner les .joblib ou leurs empreintes. |
| <span style="white-space:nowrap">DO-05</span> | prédictions et alertes archivées avec métadonnées ; test ; [contrat_predictions](../../tests/test_contrat_predictions.py), [journal](../../tests/test_journal.py) | Archives dans sorties/, non versionné → absentes d'un clone avant relance. | Verser les métriques clés dans docs/resultats/. |
| <span style="white-space:nowrap">DO-06</span> | métriques et réglages dans des fichiers datés ; revue ; [docs/resultats/04h/](../resultats/04h/) | Fichiers et base Optuna, sans MLflow (Phase 6) → retrouvables, non comparables dans un outil. | Décrire le format, ou ajouter MLflow. |
| <span style="white-space:nowrap">CO-23</span> | gain ≥ 0,3 cycle, 3 découpages sur 3, Wilcoxon p < 0,05 ; test ; [exigences](../../tests/test_exigences.py), [résultats 04h](../resultats/04h/) | Optuna règle les réseaux des 4 sous-jeux, arbres de FD002 à FD004 sur la configuration de FD001 → non réglés. | Recherche pour ces arbres, ou avenant. |
| <span style="white-space:nowrap">CO-25</span> | influence de chaque capteur mesurée sur le modèle de référence ; test ; [explicabilite](../../tests/test_explicabilite.py) | XGBoost et LightGBM seulement (écart max 1,15e-4 cycle sur 288 décompositions), ni LSTM ni Random Forest → le réseau affiché en premier n'est pas expliqué. | Permutation des capteurs pour les réseaux. |
| <span style="white-space:nowrap">CO-28</span> | intervalle par prédiction, couverture mesurée sur le test ; test ; [intervalle](../../tests/test_intervalle.py), [intervalles](../resultats/intervalles/README.md) | Arbres calibrés à 90 % ; couverture test 86 % à 93 % sous le plafond de 125, 12 % à 33 % au-dessus, 66,5 % à 84 % au total ; enveloppe LSTM non calibrée, 19 % à 48 % → intervalle trop étroit, surtout loin de la panne. | Calibrer sur des moteurs de validation tronqués, sans le test. |
| <span style="white-space:nowrap">CO-30</span> | une commande prépare tout et signale l'échec ; revue (non relue) ; [preparer_demo.py](../../scripts/preparer_demo.py) | 3 sous-processus, entraînement et Optuna manuels ; rejoué une fois en environnement neuf (14 min 2 s, par un agent, sans erreur) → pas d'orchestrateur complet. | Archiver la sortie, relecture par un membre. |
| <span style="white-space:nowrap">CO-31</span> | prédictions consultables sans accès au code ; test ; [application](../../tests/test_application.py) | Fichiers et Streamlit seulement, ni API ni base (Phase 6) → aucun autre client possible. | Voir EX-20. |
| <span style="white-space:nowrap">EX-03</span> | normalisation et régimes appris sur le train, avant les plis ; test ; [anti_triche](../../tests/test_anti_triche.py), [preprocessing](../../tests/test_preprocessing.py) | En validation croisée, préparation apprise sur tout le train avant les plis (écart déclaré le 08/11) → fuite légère vers le pli. | Réapprendre par pli, ou mesurer l'effet. |
| <span style="white-space:nowrap">EX-10</span> | aucune racine de sélection n'atteint un lecteur du test ; test ; [exigences](../../tests/test_exigences.py) | k fixé d'après le plus court moteur de test, notebooks non contrôlés → l'espace d'Optuna dépend d'une longueur lue dans le test. | Fonder k sur le train, relire 3 cellules. |
| <span style="white-space:nowrap">EX-13</span> | courbe d'apprentissage pour arbres et réseaux ; revue ; [courbe](../figures/04c_courbe_apprentissage_rmse.png) | Courbe pour XGBoost seulement → protocole incomplet pour les réseaux. | Courbe pour le LSTM, ou avenant. |
| <span style="white-space:nowrap">EX-16</span> | graines fixées, poids rechargés, prédictions à 1e-4 ; test ; [anti_triche](../../tests/test_anti_triche.py), [reference_plateforme](../../tests/test_reference_plateforme.py), [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md) | XGBoost final : 12,73 (machine de Matisse), 12,78 / 232,5 (Mac arm64), 12,44 / 210,1 (Linux x86_64), 13 096 prédictions de FD001 différentes (jusqu'à 10,6 cycles), cause non établie ; autres modèles identiques → reproductible par plateforme, pas d'une machine à l'autre. | Image Docker, ou XGBoost sans sous-échantillonnage ; relever la plateforme de la machine de Matisse. |
| <span style="white-space:nowrap">EX-22</span> | un script rejoue les cycles, appelle l'API, écrit en base ; test ; [application](../../tests/test_application.py) | Rejeu dans l'application, sans API ni base → seule la partie rejeu est livrée. | Brancher sur API et base si la Phase 6 reprend. |

### Non satisfaites (8) <span class="st-non-livre">non livré</span> et non testée (1) <span class="st-non-livre">non testée</span>

| ID | Critère ; méthode ; preuve | Cause → conséquence | Action |
|---|---|---|---|
| <span style="white-space:nowrap">SE-01</span>, <span style="white-space:nowrap">SE-02</span> | non authentifié refusé ; 2 rôles aux droits différents ; démonstration ; aucune | Démonstration locale mono-utilisateur, aucune décision écrite ; SE-02 dépend de SE-01 → tous les droits pour quiconque atteint l'adresse. | Avenant daté, ou st.login avec deux rôles. |
| <span style="white-space:nowrap">DO-03</span> | fenêtres de 20 à 30 cycles sur disque ; démonstration ; [deep_learning.py](../../src/deep_learning.py) | Fenêtres construites à la volée pour économiser la mémoire → aucune séquence conservée. | Déclarer le choix par un avenant. |
| <span style="white-space:nowrap">CO-19</span>, <span style="white-space:nowrap">EX-19</span> | Transformer évalué comme les autres réseaux, poids et résultats versionnés ; démonstration ; aucune | Option jamais commencée → aucune comparaison avec un mécanisme d'attention. | Avenant daté, sinon implémenter. |
| <span style="white-space:nowrap">EX-20</span>, <span style="white-space:nowrap">EX-21</span>, <span style="white-space:nowrap">EX-24</span> | API FastAPI POST /predict (test) ; schéma ER avant le SQL (revue) ; docker compose up sur machine propre (démonstration) ; aucune preuve, ni fastapi ni Dockerfile | Phase 6 (bonus) reportée → le modèle n'est pas un service, aucune base, installation par requirements-lock.txt et Streamlit seul ; l'architecture de la slide 6 du support 1 n'est pas conforme. | Avenant daté, ou implémenter l'API. |
| <span style="white-space:nowrap">CO-02</span> non testée | 21 capteurs tracés et commentés par sous-jeu ; revue (non relue) ; [01_donnees.ipynb](../../notebooks/01_donnees.ipynb) | Notebook sans assertion, non rejoué → preuve à relire, non relue. | Rejouer, dater, nommer le relecteur. |

