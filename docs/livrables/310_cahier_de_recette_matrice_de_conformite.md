---
numero: 310
titre: Cahier de recette et matrice de conformité
pages_max: 3
date_redaction: 2026-12-09
---

<style>table{font-size:8pt} p{font-size:9pt}</style>

## Version testée et taux de conformité

**Version testée** : commit `22ee9cd` (matrice écrite au commit `27eebae`), run du 2026-12-09 (14:16 CET), Python 3.13.9, macOS arm64 ; **536 tests réussis**, 0 échoué, 0 sauté (pytest : 285 s) ; sans artefact (message du commit `2457ce4`, 515 tests alors) : 410 réussis, 105 sautés (un test sauté ne prouve rien). Intégration continue : 3 jobs verts, dont « image », sur la tête `cdc2b7f` ([run 48310617517](https://github.com/MatisseGrl/aero-predict/actions/runs/48310617517)) : sous Linux, 443 réussis, 93 sautés, soit 536. « Satisfaite » : tous les tests liés réussissent ; les autres statuts viennent de [exigences.csv](../exigences/exigences.csv) ou d'un test en échec. Tests et code écrits en grande partie avec Claude Code, relus par des agents, sans relecture par un membre ([STATUS.md](../STATUS.md)).

| Statut | Périmètre initial | Hors bonus |
|---|---|---|
| satisfaite | 57 | 55 |
| partiellement satisfaite | 16 | 14 |
| non satisfaite | 6 | 3 |
| non testée | 1 | 1 |
| **Total** | 80 | 73 |
| **Taux strict** (satisfaites seules) | **57 / 80 = 71 %** | **55 / 73 = 75 %** |
| Taux indicatif (partielles comptées 0,5) | 65 / 80 = 81 % | 62 / 73 = 85 % |

**Périmètre initial** : 80 lignes ([204](204_specifications_exigences_testables.md)). **Hors bonus** : 73 lignes, sans les 7 lignes bonus (CO-19, EX-19 à EX-24) ; **pas un périmètre décidé par l'équipe**, seulement le calcul dans le sens de l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), **proposée et non validée** ; SE-01 et SE-02 (non satisfaites) et SE-05 (partiellement) restent des écarts hors bonus ; EX-20 (bonus) est satisfaite, EX-22 et EX-24 partielles. SE-03 est passée à partiellement satisfaite le 2026-12-09. Indispensables (58) : 49 satisfaites, 8 partiellement, 1 non testée, 0 non satisfaite.

**Preuves datées.** EX-13 : protocole du LSTM retenu calculé le 2026-12-09 sur `b48af1d`, archive committée en `22ee9cd`. EX-23 : mesure du 2026-12-08, commit `9781d44` ; latence HTTP de l'API mesurée à part le 2026-12-09 (commit `2457ce4`), pour information. Revues (PA-02, DO-04, DO-06, CO-02, CO-30, EX-21) : **non relues**, ni date ni relecteur ; démonstrations (SE-01, SE-02, DO-03, CO-19, EX-19) : non livrées ; EX-24 : `docker compose up` jamais lancé. **API** : prête, **non mise en ligne**, hébergement à décider (Space Hugging Face refusé le 2026-12-09). Le protocole du LSTM retenu reste partiel (CNN 1D, classifieur dédié, stabilité du seuil non faits) : il n'est pas « évalué » (règle 11). Le mode sans origine n'a pas d'exigence écrite et son protocole d'évaluation, étendu le 2026-12-09, reste partiel ([205](205_plan_de_validation.md)). **IH-06, IH-08** : affichage tenu ; limites en CO-28 et CO-25.

## Exigences satisfaites (57)

Méthode : test automatique, sauf EX-23 (mesure). Énoncés : [document 204](204_specifications_exigences_testables.md). Preuve : fichier `tests/test_<nom>.py`, ou fichier cité.

| ID | Critère d'acceptation (court) | Preuve |
|---|---|---|
| <span style="white-space:nowrap">IH-01</span> | la page s'ouvre sans exception ; 4 sous-jeux : direct = précalculé | [application](../../tests/test_application.py), [anti_triche](../../tests/test_anti_triche.py) |
| <span style="white-space:nowrap">IH-02</span> | capteur, moteur et sous-jeu au choix, signaux tracés | [application](../../tests/test_application.py) |
| <span style="white-space:nowrap">IH-03</span> | rejeu cycle par cycle : au cycle t, prédiction avec les cycles 1 à t ; minuteur de lecture non exercé | [application](../../tests/test_application.py), [anti_triche](../../tests/test_anti_triche.py), [lecture](../../tests/test_lecture.py) |
| <span style="white-space:nowrap">IH-04</span> | une courbe par modèle coché, vérité tracée après « Révéler » | [application](../../tests/test_application.py) |
| <span style="white-space:nowrap">IH-05</span> | RUL vraie égale à RUL_FD00X.txt, écart affiché après « Révéler » | [contrat_predictions](../../tests/test_contrat_predictions.py), [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py), [application](../../tests/test_application.py) |
| <span style="white-space:nowrap">IH-06</span> | intervalle affiché, couverture mesurée sur le test | [intervalle](../../tests/test_intervalle.py) |
| <span style="white-space:nowrap">IH-07</span> | alerte si RUL prédite ≤ seuil (30, réglable 5 à 100), badge suivant le seuil | [alertes](../../tests/test_alertes.py), [entrees_invalides](../../tests/test_entrees_invalides.py), [application](../../tests/test_application.py) |
| <span style="white-space:nowrap">IH-08</span> | capteurs les plus pesants affichés (contributions) | [explicabilite](../../tests/test_explicabilite.py) |
| <span style="white-space:nowrap">IH-09</span> | tableau RMSE et score NASA ; fichier invalide : message | [application](../../tests/test_application.py), [exigences](../../tests/test_exigences.py), [contrat_predictions](../../tests/test_contrat_predictions.py) |
| <span style="white-space:nowrap">PA-01</span>, <span style="white-space:nowrap">DO-01</span>, <span style="white-space:nowrap">CO-01</span>, <span style="white-space:nowrap">EX-01</span> | 4 sous-jeux (train, test, RUL) versionnés dans data/, relus sans erreur : 26 colonnes, dimensions de data/readme.txt, 0 valeur manquante | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">PA-03</span> | chaque alerte écrite et retrouvable dans la boîte simulée | [journal](../../tests/test_journal.py) |
| <span style="white-space:nowrap">SE-04</span> | journal avec date, moteur, cycle et modèle | [journal](../../tests/test_journal.py) |
| <span style="white-space:nowrap">CO-03</span>, <span style="white-space:nowrap">CO-04</span>, <span style="white-space:nowrap">EX-02</span> | 6 capteurs constants sur 21 retirés en FD001, 15 gardés, liste documentée ; capteur presque constant conservé | [preprocessing](../../tests/test_preprocessing.py), [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">CO-05</span>, <span style="white-space:nowrap">CO-06</span>, <span style="white-space:nowrap">EX-04</span> | K-Means (FD002, FD004) et min-max par régime appris sur le train seul, appliqués au test | [anti_triche](../../tests/test_anti_triche.py), [exigences](../../tests/test_exigences.py), [preprocessing](../../tests/test_preprocessing.py) |
| <span style="white-space:nowrap">CO-07</span> | moyenne mobile causale, moteur par moteur | [preprocessing](../../tests/test_preprocessing.py) |
| <span style="white-space:nowrap">CO-08</span>, <span style="white-space:nowrap">CO-09</span>, <span style="white-space:nowrap">EX-05</span> | RUL : 0 au dernier cycle, −1 par vol, plafond à 125, valeurs plus basses intactes | [preprocessing](../../tests/test_preprocessing.py), [contrat_predictions](../../tests/test_contrat_predictions.py) |
| <span style="white-space:nowrap">CO-10</span> | RUL par moteur ; nombre de RUL incorrect refusé | [preprocessing](../../tests/test_preprocessing.py), [contrat_predictions](../../tests/test_contrat_predictions.py) |
| <span style="white-space:nowrap">CO-11</span> | aucun moteur à la fois en train et en validation | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">CO-12</span> | moyenne, écart-type glissants, écart initial recalculés à la main | [features](../../tests/test_features.py) |
| <span style="white-space:nowrap">CO-13</span> | XGBoost FD001 reproduit à la tolérance de l'ADR-0009 (infirmée sous Linux ; ADR-0011 proposée) | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| <span style="white-space:nowrap">CO-14</span> | 4 sous-jeux × (référence naïve, RF, XGBoost, LightGBM) | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| <span style="white-space:nowrap">CO-15</span>, <span style="white-space:nowrap">CO-21</span>, <span style="white-space:nowrap">CO-22</span> | RMSE, MAE, score NASA, surestimations recalculés à la main ; nuls si parfait ; surestimer coûte plus | [evaluation](../../tests/test_evaluation.py) |
| <span style="white-space:nowrap">CO-16</span> | fenêtre d'un seul moteur, cycles ≤ t, paresseuses = complètes | [fenetres_paresseuses](../../tests/test_fenetres_paresseuses.py), [anti_triche](../../tests/test_anti_triche.py) |
| <span style="white-space:nowrap">CO-17</span>, <span style="white-space:nowrap">CO-18</span> | LSTM (graine 42 reprise) et CNN 1D : poids rechargés, prédictions à 1e-4 | [anti_triche](../../tests/test_anti_triche.py), [fenetres_paresseuses](../../tests/test_fenetres_paresseuses.py) |
| <span style="white-space:nowrap">CO-20</span> | 1 prédiction par moteur de test, au dernier cycle, par modèle | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py), [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">CO-24</span> | toutes les paires comparées, sur le test, par sous-jeu | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| <span style="white-space:nowrap">CO-26</span> | classement publié avec la méthode | [explicabilite](../../tests/test_explicabilite.py) |
| <span style="white-space:nowrap">CO-27</span>, <span style="white-space:nowrap">EX-14</span> | prédiction au cycle t ne dépend que des cycles 1 à t : modifier les cycles > t ne change rien | [application](../../tests/test_application.py), [anti_triche](../../tests/test_anti_triche.py), [features](../../tests/test_features.py), [preprocessing](../../tests/test_preprocessing.py) |
| <span style="white-space:nowrap">CO-29</span> | alerte si RUL prédite ≤ seuil, cas limites corrects | [alertes](../../tests/test_alertes.py) |
| <span style="white-space:nowrap">CO-31</span> | prédictions consultables sans accès au code : API (`POST /predire`, alias `/predict`) ou page « Estimer un nouveau moteur » ; API non mise en ligne | [api](../../tests/test_api.py), [page_estimer](../../tests/test_page_estimer.py) |
| <span style="white-space:nowrap">EX-06</span> | RMSE test FD001 < 18,97 et < 18,91 | [exigences](../../tests/test_exigences.py), [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| <span style="white-space:nowrap">EX-07</span> | RMSE test FD001 du LSTM à 5 graines < 12,73 ; écart non significatif (Wilcoxon corrigé p = 0,061 ; bootstrap −1,62 [−3,47 ; +0,15], [incertitude](../resultats/incertitude/README.md)) | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">EX-08</span> | chaque modèle appris < Ridge < référence naïve (RMSE test) | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| <span style="white-space:nowrap">EX-09</span> | décisions des 8 fichiers de confirmation conformes à la règle | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">EX-11</span>, <span style="white-space:nowrap">EX-12</span> | fichier sans ces métriques refusé ; 4 sous-jeux calculés, tableaux complets par sous-jeu et par modèle | [contrat_predictions](../../tests/test_contrat_predictions.py), [exigences](../../tests/test_exigences.py), [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| <span style="white-space:nowrap">EX-13</span> | courbe d'erreur selon le nombre de moteurs pour les arbres (XGBoost FD001 ; sans origine) et pour le LSTM retenu (configuration de l'ensemble, une graine de réseau, 42 ; arbres XGBoost FD001 : figure sans test lié), FD001 à FD004 (découpage neuf de graine 2000, mêmes moteurs que ceux vus par Optuna : biais résiduel possible) ; baisse du RMSE de validation de 3/4 à tous les moteurs : −0,351, +0,666, +0,588, +0,183 ; **CNN 1D : sans courbe** | [protocole_reseaux](../../tests/test_protocole_reseaux.py), [index](../resultats/protocole_reseaux/README.md) |
| <span style="white-space:nowrap">EX-15</span> | écart maximal < 1e-4, 6 modèles × 4 sous-jeux | [anti_triche](../../tests/test_anti_triche.py) |
| <span style="white-space:nowrap">EX-17</span> | 0 échec, 0 test sauté, macOS et Python 3.13 | [tests/](../../tests/) : 536 réussis avec les modèles ; sans artefact : 410 réussis, 105 sautés (`2457ce4`, 515 tests alors) |
| <span style="white-space:nowrap">EX-18</span> | 100 % des fonctions et classes de src/, app/, scripts/, tests/ (le test contrôle aussi api/) | [exigences](../../tests/test_exigences.py) |
| <span style="white-space:nowrap">EX-20</span> | API FastAPI, `POST /predict` (alias de `/predire`) : tests sans serveur, dont un avertissement par modèle indisponible ; image interrogée sous Linux (« origine connue » : LSTM et CNN 1D seulement) ; non mise en ligne, hébergement à décider | [api](../../tests/test_api.py), [verifier_api.py](../../scripts/verifier_api.py) |
| <span style="white-space:nowrap">EX-23</span> | p95 ≤ 200 ms par modèle, 4 sous-jeux (mesuré : 27,2 ms au pire ; 7 modèles × 4 sous-jeux, au commit `9781d44` ; modèles sans origine non mesurés en direct ; API mesurée à part, p95 de 11,3 à 68,4 ms, 240 appels par cas, pour information : autre geste) | [mesures](../../tests/test_mesures.py), [données de mesure](../resultats/mesures/README.md) |
| <span style="white-space:nowrap">SC-01</span>, <span style="white-space:nowrap">SC-02</span> | meilleur modèle < 18,91 (RMSE) et < 1082,6 (score NASA), XGBoost à la soutenance 1 | [exigences](../../tests/test_exigences.py) |

## Écarts : critère, cause, conséquence, action (23)

**Aucun responsable ni échéance n'est décidé** : ces actions sont des propositions de rédaction, pas des engagements de l'équipe. Aucun avenant daté n'existe : ceux cités restent à écrire. Annexe : [matrice_conformite.md](../recette/matrice_conformite.md), générée.

### Partiellement satisfaites (16) <span class="st-partiel">partiel</span>

| ID | Méthode ; preuve | Critère ; cause → conséquence ; action |
|---|---|---|
| <span style="white-space:nowrap">PA-02</span> | revue ; [requirements](../../requirements.txt) | *8 bibliothèques listées et importées.* shap ni listé ni importé, contributions natives des arbres (ADR-0010, proposée) → critère non tenu à la lettre. **Action** : Faire valider l'ADR-0010, ou ajouter shap. |
| <span style="white-space:nowrap">SE-03</span> | test ; [entrees_invalides](../../tests/test_entrees_invalides.py) | *entrée invalide et autre sous-jeu refusés.* FD001 et FD003 (un régime, mêmes réglages) indiscernables par les mesures ; sous 10 cycles le nombre de régimes n'est pas fiable (test `test_limite_fichier_court_d_un_autre_sous_jeu_non_detecte`) → critère tenu pour un régime sous six, à partir de 10 cycles seulement. **Action** : Restreindre le critère par une décision écrite, ou demander le sous-jeu à l'utilisateur. |
| <span style="white-space:nowrap">SE-05</span> | test ; [exigences](../../tests/test_exigences.py) | *aucun secret versionné.* Aucun secret manipulé, seule l'exclusion git existe → sans objet sans SE-01. **Action** : Lire les secrets (st.secrets) avec l'authentification. |
| <span style="white-space:nowrap">DO-02</span> | test ; [anti_triche](../../tests/test_anti_triche.py) | *données prétraitées conservées.* Préparation recalculée à chaque chargement → reproductible, mais rien de stocké. **Action** : Écrire un fichier, ou déclarer le recalcul comme choix. |
| <span style="white-space:nowrap">DO-04</span> | revue ; [models/04h/](../../models/04h/) | *poids versionnés par sous-jeu et modèle.* 16 modèles .joblib exclus de git (les 8 sans origine, 12,8 Mo, sont versionnés), pas de table des versions → un clone les régénère (14 min 2 s). **Action** : Versionner les .joblib ou leurs empreintes. |
| <span style="white-space:nowrap">DO-05</span> | test ; [contrat_predictions](../../tests/test_contrat_predictions.py) | *prédictions et alertes archivées.* Archives dans sorties/, non versionné → absentes d'un clone avant relance. **Action** : Verser les métriques clés dans docs/resultats/. |
| <span style="white-space:nowrap">DO-06</span> | revue ; [résultats 04h](../resultats/04h/) | *métriques et réglages datés.* Fichiers et base Optuna, sans MLflow (Phase 6) → retrouvables, non comparables dans un outil. **Action** : Décrire le format, ou ajouter MLflow. |
| <span style="white-space:nowrap">CO-23</span> | test ; [exigences](../../tests/test_exigences.py) | *gain ≥ 0,3 cycle, 3 découpages sur 3, p < 0,05.* Recherche Optuna des réseaux sur les 4 sous-jeux : candidat retenu sur FD001, FD002 et FD003, non retenu sur FD004 (gain 0,14, 1 découpage sur 3, p = 0,53 : réglages du 03b gardés) ; arbres de FD002 à FD004 sur la configuration de FD001 → non réglés. **Action** : Recherche pour ces arbres, ou avenant. |
| <span style="white-space:nowrap">CO-25</span> | test ; [explicabilite](../../tests/test_explicabilite.py) | *influence de chaque capteur.* XGBoost et LightGBM seulement, ni LSTM ni Random Forest → le réseau affiché en premier n'est pas expliqué. **Action** : Permutation des capteurs pour les réseaux. |
| <span style="white-space:nowrap">CO-28</span> | test ; [intervalles](../resultats/intervalles/README.md) | *intervalle par prédiction.* Arbres calibrés à 90 % ; couverture test 86 % à 93 % sous le plafond de 125, 12 % à 33 % au-dessus, 66,5 % à 84 % au total ; enveloppe LSTM 19 % à 48 % → intervalle trop étroit. **Action** : Calibrer sur des moteurs de validation tronqués, sans le test. |
| <span style="white-space:nowrap">CO-30</span> | revue (non relue) ; [preparer_demo.py](../../scripts/preparer_demo.py) | *une commande prépare tout.* 3 sous-processus, entraînement et Optuna manuels ; rejoué une fois par un agent en environnement neuf (14 min 2 s) → pas d'orchestrateur complet. **Action** : Archiver la sortie, relecture par un membre. |
| <span style="white-space:nowrap">EX-03</span> | test ; [anti_triche](../../tests/test_anti_triche.py) | *préparation apprise sur le train, avant les plis.* En validation croisée, préparation apprise sur tout le train avant les plis (écart déclaré le 08/11) → fuite légère vers le pli. **Action** : Réapprendre par pli, ou mesurer l'effet. |
| <span style="white-space:nowrap">EX-10</span> | test ; [exigences](../../tests/test_exigences.py) | *aucune racine de sélection n'atteint le test.* k fixé d'après le plus court moteur de test, notebooks non contrôlés → l'espace d'Optuna dépend d'une longueur lue dans le test. **Action** : Fonder k sur le train, relire 3 cellules. |
| <span style="white-space:nowrap">EX-16</span> | test ; [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md) | *graines fixées, prédictions à 1e-4.* XGBoost final : 12,73 (machine de Matisse), 12,78 / 232,5 (Mac arm64), 12,44 / 210,1 (Linux), cause non établie ; autres modèles identiques → reproductible par plateforme seulement. **Action** : Image Docker, ou XGBoost sans sous-échantillonnage ; relever la plateforme de la machine de Matisse. |
| <span style="white-space:nowrap">EX-22</span> | test ; [application](../../tests/test_application.py) | *rejeu, API, base.* Rejeu dans l'application ; l'API existe depuis le 2026-12-09, mais le rejeu ne l'appelle pas et aucune base n'enregistre → seul le rejeu est livré. **Action** : Faire appeler l'API par le rejeu, ajouter une base si la Phase 6 reprend. |
| <span style="white-space:nowrap">EX-24</span> | démonstration ; [Dockerfile](../../Dockerfile) | *`docker compose up` machine propre.* Image interrogée sous Linux (run 48198673518), mais `docker compose up` jamais lancé (moteur Docker arrêté sur la machine de l'équipe) → démarrage complet non prouvé. **Action** : Le lancer là où Docker tourne, ou l'ajouter au job « image ». |

### Non satisfaites (6) <span class="st-non-livre">non livré</span> et non testée (1) <span class="st-non-livre">non testée</span>

| ID | Méthode ; preuve | Critère ; cause → conséquence ; action |
|---|---|---|
| <span style="white-space:nowrap">SE-01</span>, <span style="white-space:nowrap">SE-02</span> | démonstration ; aucune | *non authentifié refusé ; 2 rôles aux droits différents.* Démonstration locale mono-utilisateur, aucune décision écrite ; SE-02 dépend de SE-01 → tous les droits pour quiconque atteint l'adresse. **Action** : Avenant daté, ou st.login avec deux rôles. |
| <span style="white-space:nowrap">DO-03</span> | démonstration ; [deep_learning.py](../../src/deep_learning.py) | *fenêtres de 20 à 30 cycles sur disque.* Fenêtres construites à la volée pour économiser la mémoire → aucune séquence conservée. **Action** : Déclarer le choix par un avenant. |
| <span style="white-space:nowrap">CO-19</span>, <span style="white-space:nowrap">EX-19</span> | démonstration ; aucune | *Transformer évalué comme les autres réseaux, poids et résultats versionnés.* Option jamais commencée → aucune comparaison avec un mécanisme d'attention. **Action** : Avenant daté, sinon implémenter. |
| <span style="white-space:nowrap">EX-21</span> | revue ; aucune | *schéma ER dessiné et validé avant le SQL.* Phase 6 (bonus) reportée → aucune base relationnelle, les résultats vivent dans des fichiers. **Action** : avenant propre à EX-21 (EX-20, API, est satisfaite), ou schéma ER à produire d'abord. |
| <span style="white-space:nowrap">CO-02</span> non testée | revue (non relue) ; [01_donnees.ipynb](../../notebooks/01_donnees.ipynb) | *21 capteurs tracés et commentés par sous-jeu.* Notebook sans assertion, non rejoué → preuve non relue. **Action** : Rejouer, dater, nommer le relecteur. |

