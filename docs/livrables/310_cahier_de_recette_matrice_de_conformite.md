---
numero: 310
titre: Cahier de recette et matrice de conformité
pages_max: 3
date_redaction: 2026-12-08
---

## Version testée et taux de conformité

**Version testée** : commit `121f712`, run du 2026-12-08 (19:54), Python 3.13.9, macOS arm64 ; **248 tests réussis**, 0 échoué, 0 sauté (pytest : 178 s). Chaque ligne porte cette version et cette date. « Satisfaite » : tous les tests liés réussissent. Les autres statuts viennent de [exigences.csv](../exigences/exigences.csv) (statut déclaré, écart, action) ou d'un test en échec. La plus grande partie des tests et du code a été écrite avec Claude Code, sous la conduite de membres de l'équipe. Les lots du 2026-12-08 ont été relus par des agents, sans relecture par un membre de l'équipe ([STATUS.md](../STATUS.md)).

| Statut | Périmètre initial | Hors bonus |
|---|---|---|
| satisfaite | 51 | 50 |
| partiellement satisfaite | 19 | 18 |
| non satisfaite | 8 | 3 |
| non testée | 2 | 2 |
| **Total** | 80 | 73 |
| **Taux strict** (satisfaites seules) | **51 / 80 = 64 %** | **50 / 73 = 68 %** |
| Taux indicatif (partielles comptées 0,5) | 60,5 / 80 = 76 % | 59 / 73 = 81 % |

Le **périmètre initial** (80 lignes) est l'engagement de la soutenance 1 (54 services), du rapport de prototypage (EX-01 à EX-24) et de deux critères chiffrés (SC-01, SC-02). Le **périmètre modifié** (73 lignes) retire les 7 lignes bonus (CO-19, EX-19 à EX-24 : Transformer et Phase 6), dans le sens de l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md), **proposée et non validée par l'équipe** ; SE-01, SE-02, SE-05 et CO-31, qu'elle déclare non livrés sans être bonus, restent comptés comme écarts. Bonus : CO-19, EX-19 à EX-24.

## Exigences satisfaites (51)

Méthode : test automatique, sauf EX-23 (mesure). Preuve : fichier `tests/test_<nom>.py`, ou fichier cité.

| ID | Critère d'acceptation (court) | Preuve |
|---|---|---|
| IH-01 | la page s'ouvre sans exception ; 4 sous-jeux : direct = précalculé | [application](../../tests/test_application.py), [anti_triche](../../tests/test_anti_triche.py) |
| IH-02 | capteur, moteur et sous-jeu au choix, signaux tracés | [application](../../tests/test_application.py) |
| IH-06 | intervalle affiché, couverture mesurée sur le test | [intervalle](../../tests/test_intervalle.py) |
| IH-08 | capteurs les plus pesants affichés (contributions) | [explicabilite](../../tests/test_explicabilite.py) |
| IH-09 | tableau RMSE et score NASA ; fichier invalide : message | [application](../../tests/test_application.py), [exigences](../../tests/test_exigences.py), [contrat_predictions](../../tests/test_contrat_predictions.py) |
| PA-01 | 4 sous-jeux (train, test, RUL) chargés, 0 valeur manquante | [exigences](../../tests/test_exigences.py) |
| PA-03 | chaque alerte écrite et retrouvable dans la boîte simulée | [journal](../../tests/test_journal.py) |
| SE-03 | toute entrée invalide refusée avec message, sans exception | [entrees_invalides](../../tests/test_entrees_invalides.py), [application](../../tests/test_application.py) |
| SE-04 | journal avec date, moteur, cycle et modèle | [journal](../../tests/test_journal.py) |
| DO-01 | 4 sous-jeux versionnés dans data/, relus sans erreur | [exigences](../../tests/test_exigences.py) |
| CO-01 | 26 colonnes, comptes attendus, 0 valeur manquante | [exigences](../../tests/test_exigences.py) |
| CO-03 | 6 sur 21 en FD001 ; capteur presque constant conservé | [preprocessing](../../tests/test_preprocessing.py), [exigences](../../tests/test_exigences.py) |
| CO-04 | 21 capteurs réduits à 15 en FD001, autres colonnes gardées | [preprocessing](../../tests/test_preprocessing.py), [exigences](../../tests/test_exigences.py) |
| CO-05 | K-Means appris sur le train seul (FD002, FD004) | [anti_triche](../../tests/test_anti_triche.py), [exigences](../../tests/test_exigences.py) |
| CO-06 | min-max par régime appris sur le train, appliqué au test | [anti_triche](../../tests/test_anti_triche.py), [exigences](../../tests/test_exigences.py), [preprocessing](../../tests/test_preprocessing.py) |
| CO-07 | moyenne mobile causale, moteur par moteur | [preprocessing](../../tests/test_preprocessing.py) |
| CO-08 | 0 au dernier cycle, décroît de 1 par vol | [preprocessing](../../tests/test_preprocessing.py), [contrat_predictions](../../tests/test_contrat_predictions.py) |
| CO-09 | plafond à 125, valeurs plus basses intactes | [preprocessing](../../tests/test_preprocessing.py) |
| CO-10 | RUL par moteur ; nombre de RUL incorrect refusé | [preprocessing](../../tests/test_preprocessing.py), [contrat_predictions](../../tests/test_contrat_predictions.py) |
| CO-11 | aucun moteur à la fois en train et en validation | [exigences](../../tests/test_exigences.py) |
| CO-12 | moyenne, écart-type glissants, écart initial recalculés à la main | [features](../../tests/test_features.py) |
| CO-13 | XGBoost FD001 reproduit à la tolérance de l'ADR-0009 | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| CO-14 | 4 sous-jeux × (référence naïve, RF, XGBoost, LightGBM) | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| CO-15 | RMSE, MAE, score NASA, surestimations recalculés à la main | [evaluation](../../tests/test_evaluation.py) |
| CO-16 | fenêtre d'un seul moteur, cycles ≤ t, paresseuses = complètes | [fenetres_paresseuses](../../tests/test_fenetres_paresseuses.py), [anti_triche](../../tests/test_anti_triche.py) |
| CO-17 | LSTM : poids rechargés, prédictions à 1e-4, graine 42 reprise | [anti_triche](../../tests/test_anti_triche.py), [fenetres_paresseuses](../../tests/test_fenetres_paresseuses.py) |
| CO-18 | CNN 1D : poids rechargés, prédictions à 1e-4 | [anti_triche](../../tests/test_anti_triche.py) |
| CO-20 | 1 prédiction par moteur de test, au dernier cycle, par modèle | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py), [exigences](../../tests/test_exigences.py) |
| CO-21 | recalculé à la main, nul si parfait, insensible au signe | [evaluation](../../tests/test_evaluation.py) |
| CO-22 | recalculé à la main, surestimer coûte plus, 0 si parfait | [evaluation](../../tests/test_evaluation.py) |
| CO-24 | toutes les paires comparées, sur le test, par sous-jeu | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| CO-26 | classement publié avec la méthode | [explicabilite](../../tests/test_explicabilite.py) |
| CO-27 | prédiction au cycle t ne dépend que des cycles 1 à t | [application](../../tests/test_application.py), [anti_triche](../../tests/test_anti_triche.py) |
| CO-29 | alerte si RUL prédite ≤ seuil, cas limites corrects | [alertes](../../tests/test_alertes.py) |
| EX-01 | 0 valeur manquante, dimensions de data/readme.txt | [exigences](../../tests/test_exigences.py) |
| EX-02 | 6 sur 21 en FD001, liste documentée | [preprocessing](../../tests/test_preprocessing.py), [exigences](../../tests/test_exigences.py) |
| EX-04 | K-Means et min-max appris sur le train seul | [anti_triche](../../tests/test_anti_triche.py), [exigences](../../tests/test_exigences.py) |
| EX-05 | max = 125, puis décroissance de 1 par vol | [preprocessing](../../tests/test_preprocessing.py) |
| EX-06 | RMSE test FD001 < 18,97 et < 18,91 | [exigences](../../tests/test_exigences.py), [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| EX-07 | RMSE test FD001 du LSTM à 5 graines < 12,73 | [exigences](../../tests/test_exigences.py) |
| EX-08 | chaque modèle appris < Ridge < référence naïve (RMSE test) | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) |
| EX-09 | décisions des 8 fichiers de confirmation conformes à la règle | [exigences](../../tests/test_exigences.py) |
| EX-11 | fichier sans ces métriques refusé ; 4 sous-jeux calculés | [contrat_predictions](../../tests/test_contrat_predictions.py), [exigences](../../tests/test_exigences.py) |
| EX-12 | tableaux complets par sous-jeu et par modèle | [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py), [exigences](../../tests/test_exigences.py) |
| EX-14 | modifier les cycles > t ne change aucune prédiction | [anti_triche](../../tests/test_anti_triche.py), [features](../../tests/test_features.py), [preprocessing](../../tests/test_preprocessing.py) |
| EX-15 | écart maximal < 1e-4, 6 modèles × 4 sous-jeux | [anti_triche](../../tests/test_anti_triche.py) |
| EX-17 | 0 échec, 0 test sauté, macOS et Python 3.13 | [tests/](../../tests/) |
| EX-18 | 100 % des fonctions et classes de src/, app/, scripts/, tests/ | [exigences](../../tests/test_exigences.py) |
| EX-23 | p95 ≤ 200 ms par modèle, 4 sous-jeux (mesuré : 27,7 ms au pire) | [mesures](../../tests/test_mesures.py), [données de mesure](../resultats/mesures/README.md) |
| SC-01 | meilleur modèle < 18,91 (XGBoost 18,91 à la soutenance 1) | [exigences](../../tests/test_exigences.py) |
| SC-02 | meilleur modèle < 1082,6 (XGBoost 1082,6 à la soutenance 1) | [exigences](../../tests/test_exigences.py) |

## Écarts : critère, cause, conséquence, action (29)

Aucun avenant daté n'existe : ceux cités en action restent à écrire, et l'ADR-0010 est proposée, pas actée. Critère et méthode : [exigences.csv](../exigences/exigences.csv) ; preuve : [matrice](../recette/matrice_conformite.md).

### Partiellement satisfaites (19) <span class="st-partiel">partiel</span>

| ID | Critère ; méthode ; preuve | Cause → conséquence | Action |
|---|---|---|---|
| <span style="white-space:nowrap">IH-03</span> | rejeu cycle par cycle, prédiction au cycle t avec les cycles 1 à t ; test ; [application](../../tests/test_application.py), [anti_triche](../../tests/test_anti_triche.py) | Tests sans navigateur, minuteur non exercé → temporisation prouvée en démonstration seulement. | Archiver un enregistrement, ou tester la lecture à part. |
| <span style="white-space:nowrap">IH-05</span> | vérité calculée contre RUL_FD00X.txt, affichée après « Révéler » ; test ; [contrat_predictions](../../tests/test_contrat_predictions.py), [evaluation_sous_jeu](../../tests/test_evaluation_sous_jeu.py) | Calcul testé, affichage et écart non testés → moitié du service prouvée. | Test AppTest qui clique et lit l'écart. |
| <span style="white-space:nowrap">IH-07</span> | alerte si RUL prédite ≤ seuil (30, réglable 5 à 100) ; test ; [alertes](../../tests/test_alertes.py), [entrees_invalides](../../tests/test_entrees_invalides.py) | Badge non testé, seuil non validé → le LSTM manque 5 alertes en FD004 et 1 en FD003 (sorties/predictions/, non versionné). | Valider le seuil en validation croisée, tester le badge. |
| <span style="white-space:nowrap">PA-02</span> | 8 bibliothèques listées et importées ; revue ; [requirements.txt](../../requirements.txt), [lock](../../requirements-lock.txt) | shap ni listé ni importé, contributions natives des arbres (ADR-0010, proposée) → critère non tenu à la lettre. | Faire valider l'ADR-0010, ou ajouter shap. |
| <span style="white-space:nowrap">SE-05</span> | aucun secret versionné, .env et secrets.toml exclus ; test ; [exigences](../../tests/test_exigences.py), [.gitignore](../../.gitignore) | Aucun secret manipulé, seule l'exclusion git existe → sans objet sans SE-01 ni Phase 6. | Lire les secrets (st.secrets) avec l'authentification. |
| <span style="white-space:nowrap">DO-02</span> | données prétraitées conservées et relisibles ; test ; [anti_triche](../../tests/test_anti_triche.py), [inference](../../src/inference.py) | Préparation recalculée à chaque chargement → reproductible, mais rien de stocké. | Écrire un fichier, ou déclarer le recalcul comme choix. |
| <span style="white-space:nowrap">DO-04</span> | poids identifiés par sous-jeu et modèle, versionnés ; revue ; [models/04h/](../../models/04h/), [.gitignore](../../.gitignore) | 16 modèles .joblib exclus de git, pas de table des versions → un clone les régénère (21 min 39 s). | Versionner les .joblib ou leurs empreintes. |
| <span style="white-space:nowrap">DO-05</span> | prédictions et alertes archivées avec métadonnées ; test ; [contrat_predictions](../../tests/test_contrat_predictions.py), [journal](../../tests/test_journal.py) | Archives dans sorties/, non versionné → absentes d'un clone avant relance. | Verser les métriques clés dans docs/resultats/. |
| <span style="white-space:nowrap">DO-06</span> | métriques et réglages dans des fichiers datés ; revue ; [docs/resultats/04h/](../resultats/04h/) | Fichiers et base Optuna, sans MLflow (Phase 6) → retrouvables, non comparables dans un outil. | Décrire le format, ou ajouter MLflow. |
| <span style="white-space:nowrap">CO-23</span> | gain ≥ 0,3 cycle, 3 découpages sur 3, Wilcoxon p < 0,05 ; test ; [exigences](../../tests/test_exigences.py), [résultats 04h](../resultats/04h/) | Optuna règle les réseaux des 4 sous-jeux, arbres de FD002 à FD004 sur la configuration de FD001 → non réglés. | Recherche pour ces arbres, ou avenant. |
| <span style="white-space:nowrap">CO-25</span> | influence de chaque capteur mesurée sur le modèle de référence ; test ; [explicabilite](../../tests/test_explicabilite.py) | XGBoost et LightGBM seulement (écart max 1,15e-4 cycle sur 288 décompositions), ni LSTM ni Random Forest → le réseau affiché en premier n'est pas expliqué. | Permutation des capteurs pour les réseaux. |
| <span style="white-space:nowrap">CO-28</span> | intervalle par prédiction, couverture mesurée sur le test ; test ; [intervalle](../../tests/test_intervalle.py), [intervalles](../resultats/intervalles/README.md) | Arbres calibrés à 90 %, couverture test 67 % à 84 % ; LSTM non calibré, 19 % à 48 % → intervalle trop étroit. | Calibrer sur des moteurs de validation tronqués. |
| <span style="white-space:nowrap">CO-30</span> | une commande prépare tout et signale l'échec ; revue ; [preparer_demo.py](../../scripts/preparer_demo.py) | 3 sous-processus, entraînement et Optuna manuels, script non rejoué par les tests → pas d'orchestrateur complet. | Rejouer sur machine propre, archiver la sortie. |
| <span style="white-space:nowrap">CO-31</span> | prédictions consultables sans accès au code ; test ; [application](../../tests/test_application.py) | Fichiers et Streamlit seulement, ni API ni base (Phase 6) → aucun autre client possible. | Voir EX-20. |
| <span style="white-space:nowrap">EX-03</span> | normalisation et régimes appris sur le train, avant les plis ; test ; [anti_triche](../../tests/test_anti_triche.py), [preprocessing](../../tests/test_preprocessing.py) | En validation croisée, préparation apprise sur tout le train avant les plis (écart déclaré le 08/11) → fuite légère vers le pli. | Réapprendre par pli, ou mesurer l'effet. |
| <span style="white-space:nowrap">EX-10</span> | aucune racine de sélection n'atteint un lecteur du test ; test ; [exigences](../../tests/test_exigences.py) | k fixé d'après le plus court moteur de test, notebooks non contrôlés → l'espace d'Optuna dépend d'une longueur lue dans le test. | Fonder k sur le train, relire 3 cellules. |
| <span style="white-space:nowrap">EX-13</span> | courbe d'apprentissage pour arbres et réseaux ; revue ; [courbe](../figures/04c_courbe_apprentissage_rmse.png) | Courbe pour XGBoost seulement → protocole incomplet pour les réseaux. | Courbe pour le LSTM, ou avenant. |
| <span style="white-space:nowrap">EX-16</span> | graines fixées, poids rechargés, prédictions à 1e-4 ; test ; [anti_triche](../../tests/test_anti_triche.py), [ADR-0009](../decisions/0009-tolerance-xgboost-et-environnement-fige.md) | XGBoost FD001 : 12,73 (machine de Matisse), 12,78 (Mac arm64), cause non établie → reproductible à une tolérance près. | Établir la cause, ou garder la tolérance. |
| <span style="white-space:nowrap">EX-22</span> | un script rejoue les cycles, appelle l'API, écrit en base ; test ; [application](../../tests/test_application.py) | Rejeu dans l'application, sans API ni base → seule la partie rejeu est livrée. | Brancher sur API et base si la Phase 6 reprend. |

### Non satisfaites (8) <span class="st-non-livre">non livré</span> et non testées (2) <span class="st-non-livre">non testée</span>

| ID | Critère ; méthode ; preuve | Cause → conséquence | Action |
|---|---|---|---|
| <span style="white-space:nowrap">SE-01</span> | non authentifié refusé ; démonstration ; aucune | Démonstration locale mono-utilisateur, aucune décision écrite → tous les droits pour quiconque atteint l'adresse. | Avenant daté, ou st.login avec deux rôles. |
| <span style="white-space:nowrap">SE-02</span> | 2 rôles aux droits différents ; démonstration ; aucune | Dépend de SE-01 → tous les utilisateurs font la même chose. | Idem SE-01. |
| <span style="white-space:nowrap">DO-03</span> | fenêtres de 20 à 30 cycles sur disque ; démonstration ; [deep_learning.py](../../src/deep_learning.py) | Fenêtres construites à la volée pour économiser la mémoire → aucune séquence conservée. | Déclarer le choix par un avenant. |
| <span style="white-space:nowrap">CO-19</span> | Transformer évalué comme les autres réseaux ; démonstration ; aucune | Option jamais commencée → aucune comparaison avec un mécanisme d'attention. | Avenant daté, sinon implémenter. |
| <span style="white-space:nowrap">EX-19</span> | poids et résultats d'un Transformer versionnés ; démonstration ; aucune | Même cause et même conséquence que CO-19. | Idem CO-19. |
| <span style="white-space:nowrap">EX-20</span> | API FastAPI POST /predict, tests de contrat ; test ; aucune (fastapi absent) | Phase 6 (bonus) reportée → le modèle n'est pas un service, l'architecture de la slide 6 du support 1 n'est pas conforme. | Avenant daté, ou implémenter l'API. |
| <span style="white-space:nowrap">EX-21</span> | schéma ER validé avant le SQL ; revue ; aucune | Phase 6 reportée → aucune base, résultats dans des fichiers. | Idem EX-20. |
| <span style="white-space:nowrap">EX-24</span> | docker compose up sur machine propre ; démonstration ; aucune (ni Dockerfile ni compose) | Phase 6 reportée → installation par requirements-lock.txt et Streamlit seul. | Idem EX-20. |
| <span style="white-space:nowrap">IH-04</span> non testée | RUL prédite tracée selon le cycle ; démonstration ; [figures.py](../../app/figures.py) | Aucun test n'inspecte le graphique → tracé visible en démonstration, sans preuve archivée. | Assertion AppTest sur la présence du graphique. |
| <span style="white-space:nowrap">CO-02</span> non testée | 21 capteurs tracés et commentés par sous-jeu ; revue ; [01_donnees.ipynb](../../notebooks/01_donnees.ipynb) | Notebook sans assertion, non rejoué à la relecture → la preuve est un document à relire. | Rejouer le notebook, archiver la date. |

**Annexe.** Détail complet : [matrice_conformite.md](../recette/matrice_conformite.md), généré depuis [exigences.csv](../exigences/exigences.csv) par `python scripts/generer_matrice_conformite.py` (3 à 8 min).
