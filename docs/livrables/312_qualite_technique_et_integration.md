---
numero: 312
titre: Dossier de qualité technique et d'intégration
pages_max: 2
date_redaction: 2026-12-08
orientation: portrait
---

## 1. Historique de versions et point d'entrée

- **Historique au commit a3bb43b** : 101 commits du 2026-09-10 au 2026-12-08. `git shortlog -sn` : Garlot 75, benassou423 13, MatisseGrl 12, Gabrielnestour 1, soit quatre identités git pour six membres : Garlot et MatisseGrl sont deux identités git de Matisse Garlot (nom dans [CONTRIBUTORS.md](../../CONTRIBUTORS.md), adresse mgarlot75), benassou423 est Benjamin Assouline, Gabrielnestour est Gabriel Nestour ; 3 membres n'ont aucun commit. Git ne voit ni Notion, ni les essais manuels, ni la rédaction : la part des autres membres n'y est pas mesurable.
- **Fusions** : 14 commits de fusion, dont 3 volumineux : PR 14 (100 fichiers, +60 264 −14 466 lignes), PR 8 (+19 509), PR 11 (+9 471). Sur `main`, 3 commits de benassou423 regroupent chacun un lot entier (+60 175, +15 697 et +3 817 lignes) : l'histoire commit par commit de ces travaux n'est pas dans `main`.
- **Revues** : sur 15 pull requests (`gh pr list`, 2026-12-08), 11 sont fusionnées, 2 fermées (#7, #10), 2 ouvertes (#12, #15). Aucune n'a reçu de revue d'un tiers : 2 revues « commentaire » sur la #1 par son propre auteur, 2 commentaires sur #7 et #10. L'[ADR-0005](../decisions/0005-assouplissement-workflow-git-periode-solo.md) autorisait la fusion sans revue pendant la période solo. Les lots du 2026-12-08 ont été relus par un second agent IA, par aucun membre ([STATUS](../STATUS.md)).
- **Branche** : `main` s'arrête au 2026-11-08 (ab986be) ; les commits du 2026-12-08 (de ab2a672 à a3bb43b) sont sur la branche `claude/aero-predict-review-docs-8e04a7`, PR #15 ouverte. Une intégration continue ([.github/workflows/tests.yml](../../.github/workflows/tests.yml), tests et rejeu des arbres de FD001 sur Linux) est ajoutée au commit 537a519, après 121f712 ; son résultat n'est pas repris ici.
- **Où commencer** : [README.md](../../README.md) (pages, mise en route), puis [docs/STATUS.md](../STATUS.md) (3 entrées du 2026-12-08 en tête), [matrice de conformité](../recette/matrice_conformite.md), puis le code : [app/tableau_de_bord.py](../../app/tableau_de_bord.py) (4 pages), [src/inference.py](../../src/inference.py) (prédiction en direct), [src/contrat_predictions.py](../../src/contrat_predictions.py) (format des fichiers). Règles de travail : [AGENTS.md](../../AGENTS.md).

## 2. Preuve d'intégration : interfaces et tests

Format de tous les échanges de prédictions : `sorties/predictions/<SOUS_JEU>__<modele>.csv.gz` + `.json`, validé par `valider_predictions`.

| De → vers | Fonction ou fichier | Format | Test (nombre) |
|---|---|---|---|
| `data/*.txt` → préparation | `charger_sous_jeu`, `preparer_sous_jeu_train` ([src/sous_jeux.py](../../src/sous_jeux.py)) | texte NASA, 26 colonnes → tableaux | `test_quatre_sous_jeux_sans_valeur_manquante...`, `test_preparation_apprise_sur_le_train`, `..._fd004_...` (3) |
| préparation → réseaux | `construire_fenetres_paresseuses` ([src/deep_learning.py](../../src/deep_learning.py)) ; poids `models/04h/*.pt` (40, versionnés) | tableaux numpy, PyTorch | `test_memes_fenetres` (6), `test_meme_apprentissage` (1) |
| scripts d'entraînement → fichiers de prédictions | `ecrire_predictions` ([src/contrat_predictions.py](../../src/contrat_predictions.py)) | csv.gz + json | 46 tests du contrat (validation, RUL vraie) ; l'écriture elle-même : aucun test |
| fichiers → évaluation → notebooks | `lire_predictions`, [src/evaluation_sous_jeu.py](../../src/evaluation_sous_jeu.py), [generer_notebooks_resultats.py](../../scripts/generer_notebooks_resultats.py) | csv.gz, json, `.ipynb` | `test_evaluer_fd001_chiffres_de_reference` (1), `test_evaluer_tous_les_sous_jeux` (4), `test_verifier_moteur_egal_fichiers_demo` (4), `test_generateur_ecrit...`, `test_modele_sans_reseau_s_execute` (2) |
| poids et artefacts → prédiction en direct | `obtenir_reseau`, `charger_artefact_arbres`, `predire_au_cycle` ([src/inference.py](../../src/inference.py)) ; `models/*.joblib` non versionnés | PyTorch, joblib | `test_direct_egal_precalcule` : 7 modèles × 4 sous-jeux = 28 (écart < 1e-4), `test_cycles_futurs_sans_effet` (1) |
| utilisateur → inférence | `lire_fichier_mesures`, `ErreurFichierMesures` | CSV ou texte NASA | [test_entrees_invalides.py](../../tests/test_entrees_invalides.py) (14) |
| inférence → alertes, intervalle, journal | `classer_alerte` ([src/alertes.py](../../src/alertes.py)), `intervalle_modele` ([src/inference.py](../../src/inference.py), méthode dans [src/intervalle.py](../../src/intervalle.py)), `enregistrer_alerte` ([src/journal.py](../../src/journal.py)) | tuple, dictionnaire, JSON lignes | test_alertes (11), test_intervalle (14), test_journal (6 hors pages) |
| fichiers + inférence → 4 pages | [src/donnees_demo.py](../../src/donnees_demo.py), [app/vues/](../../app/vues/) | DataFrame | 16 tests de pages (`streamlit.testing.AppTest`) : 9 de [tests/test_application.py](../../tests/test_application.py), 7 dans test_exigences, test_explicabilite, test_intervalle et test_journal |
| arbres → influence des capteurs | `decomposer_prediction` ([src/explicabilite.py](../../src/explicabilite.py)) | dictionnaire | `test_additivite_sur_les_vrais_modeles` (8) |
| `docs/resultats/04h/*.json` → démo | `chemin_resultats_test_04h` (src/donnees_demo.py) | JSON | couplage : un dossier de documentation sert de source à l'exécution ; test indirect |

**Résultats au commit 121f712** ([matrice](../recette/matrice_conformite.md)) : 248 tests collectés, 248 réussis, 0 échoué, 0 sauté (178 s). Rejoués le 2026-12-08 sur a3bb43b (code identique) : 248 réussis en 302 s. 71 de ces tests sont d'intégration (classement par la rédaction de ce document : 28 direct = précalculé, 11 évaluation de bout en bout, 16 pages, 8 explicabilité sur modèles réels, 3 préparation, 3 anti-triche sur modèles réels, 2 notebooks) ; les 177 autres sont unitaires ou contrôlent le dépôt. Sur un clone sans `models/` ni `sorties/`, 181 réussis et 67 sautés : les tests d'intégration qui lisent ces dossiers ne s'y exécutent pas. **Interfaces sans test direct** : écriture des fichiers de prédictions, lecture et écriture des artefacts d'arbres (`sauvegarder_artefact_arbres`, `charger_artefact_arbres`), configuration des modèles (`valider_config`).

## 3. Remplacer un composant : ce qui a été fait, ce que ça coûterait

**Composant interchangeable branché et mesuré : un LSTM seul (clé `lstm_1_reseau`) ajouté à côté de l'ensemble de 5 LSTM (clé `lstm`), sous le même contrat de prédictions. L'ensemble n'a pas été retiré : c'est un essai de substitution côte à côte, pas un remplacement en service.** Faite le 2026-11-11 ([entrée STATUS](../STATUS.md)), committée seulement le 2026-12-08 (ab2a672 : 11 fichiers, +1 365 −72 lignes). Aucun réseau réentraîné : le LSTM seul relit `models/04h/<SOUS_JEU>__lstm_g42.pt`.

- **Touchés** : `src/inference.py` (+426, table `RESEAUX_DEMO`), `src/donnees_demo.py` (+201), `src/contrat_predictions.py` (une clé dans `MODELES_CONNUS`), `src/evaluation_sous_jeu.py` (+4 lignes), `app/commun.py`, `app/figures.py`, `app/vues/comparaison.py`, `app/vues/prediction_en_direct.py`, `scripts/publier_reseaux_04h.py`, `tests/test_anti_triche.py` (+113). **Intacts** : le format csv.gz + json, `valider_predictions`, `lire_predictions`, `src/evaluation.py`, les notebooks de résultats (6 modèles).
- **Tests qui ont suivi** : 4 cas de plus dans `test_direct_egal_precalcule` (28 au lieu de 24), `test_lstm_1_reseau_reprend_la_graine_42`, `test_preuve_moteur_importe_et_dernier_cycle` ; 54 réussis, 0 sauté à ce commit.
- **Vérification** : `python -m pytest tests/test_anti_triche.py` (34 tests, 7 modèles de la démo), `scripts/publier_reseaux_04h.py` (contrôle à 1e-4 des RMSE du LSTM seul contre `04h*_test.json`), page « Comparer les modèles » (encadré « LSTM : 1 réseau ou 5 ? »).
- **Défaut révélé** : `MODELES_CONNUS` sert à la fois aux modèles évalués et aux modèles montrés ; il a fallu ajouter dans `evaluation_sous_jeu.py` un test `if cle not in inf.MODELES_INFERENCE: continue`. Le registre a deux rôles, ce qui est une dette.

Avant (5 réseaux) et après (1 réseau), test officiel, RMSE / score NASA / surestimés > 20 / alertes manquées ([04h_test.json](../resultats/04h/04h_test.json), `04h_fd00X_test.json`) :

| Sous-jeu | 5 LSTM | 1 LSTM |
|---|---|---|
| FD001 | 11,16 / 227,2 / 4 / 0 | 11,46 / 212,9 / 1 / 0 |
| FD002 | 22,38 / 3 432,5 / 17 / 0 | 23,86 / 4 660,7 / 11 / 2 |
| FD003 | 13,30 / 353,9 / 12 / 1 | 13,37 / 360,5 / 11 / 1 |
| FD004 | 23,75 / 3 529,2 / 10 / 5 | 23,03 / 2 990,9 / 20 / 7 |

Le LSTM seul ne gagne pas partout : sur FD004 le RMSE baisse de 0,72 mais les surestimations doublent (10 à 20) et 2 alertes de plus sont manquées. Le RMSE seul l'aurait caché.

**Non réalisé : XGBoost par LightGBM.** LightGBM est déjà entraîné, évalué et servi sur les 4 sous-jeux (clé `lightgbm`) : le remplacement change son rôle de modèle arbre de référence, il n'ajoute pas de modèle. La clé `xgboost_phase3` figure dans 34 fichiers versionnés : 21 fichiers Python (6 de `src/`, 3 de `app/`, 3 de `scripts/`, 9 de `tests/`), les 6 notebooks de résultats et d'évolution, les 4 fichiers d'intervalles et les 2 fichiers de mesures (à régénérer), et STATUS. Parties impactées et vérification :

1. Valeurs attendues et tolérance propres à XGBoost : `ATTENDU_FD001_FINAL` dans [generer_predictions_arbres.py](../../scripts/generer_predictions_arbres.py), [ADR-0009](../decisions/0009-tolerance-xgboost-et-environnement-fige.md). Vérification : `valider_arbres_finaux.py` (493 s).
2. Chiffres figés de [test_evaluation_sous_jeu.py](../../tests/test_evaluation_sous_jeu.py) et tests qui citent la clé. Vérification : `python -m pytest tests` (248 tests, 178 s).
3. Intervalles : à recalibrer si LightGBM prend la place sous la même clé (`calibrer_intervalles.py`, 220 s). Influence des capteurs : LightGBM y figure déjà (`MODELES_EXPLICABLES`).
4. Matrice de conformité (`generer_matrice_conformite.py`) et tableau du README. Reconstruction complète des modèles : `preparer_demo.py`, 21 min 39 s. Temps de modification du code : non estimé.

Sur FD001, LightGBM donne 12,76 / 234,6 et XGBoost 12,73 / 223,5 (12,78 / 232,5 sur le Mac arm64 des notebooks) : l'écart (0,03) est plus petit que celui d'XGBoost entre deux machines (0,05). Sur FD002 à FD004 ([notebooks/resultats/](../../notebooks/resultats/FD002.ipynb), Mac arm64), RMSE de test : XGBoost 23,60 / 11,78 / 24,67, LightGBM 23,73 / 12,14 / 24,82 ; LightGBM est moins bon de 0,13 à 0,36 cycle, et sur FD003 l'écart est 7 fois plus grand que celui d'XGBoost entre deux machines.

## 4. Part IA et tierce, diagnostic, dette

- **IA** : la plus grande partie du code et de la documentation a été écrite avec Claude Code, dirigé par des membres de l'équipe. Les 42 entrées de [docs/STATUS.md](../STATUS.md) le déclarent (une aussi avec Codex) ; 13 commits sur 101 (à a3bb43b) portent une ligne `Co-Authored-By` Claude : cette ligne n'est pas systématique et ne mesure pas la part de l'IA. **Tierce** : données NASA C-MAPSS ([data/](../../data/)), bibliothèques listées dans [requirements-lock.txt](../../requirements-lock.txt) (pandas, scikit-learn, XGBoost, LightGBM, PyTorch, Optuna, Streamlit).
- **Diagnostic** : journal en direct `sorties/journal/evenements.jsonl` (chargement, prédiction, alerte, entrée refusée) et `alertes_gmao.jsonl`, affiché sur la page « Tester un moteur » ; messages d'erreur qui disent quoi corriger (ligne, colonne, valeur, plage ; nom du fichier de prédictions fautif ; raison d'un artefact périmé) ; 14 tests d'entrées invalides.
- **Dette** : 4 fichiers de plus de 1 600 lignes sur 54 fichiers Python (28 093 lignes) : `src/inference.py` 2 273, `scripts/entrainer_deep_learning.py` 2 162, `src/deep_learning.py` 1 810, `src/evaluation_sous_jeu.py` 1 697. Constantes dupliquées : `PLAFOND_RUL = 125` défini 7 fois (`contrat_predictions`, `optimisation_reseaux`, `figures_resultats`, `evaluation_sous_jeu` et 3 scripts), `SEUIL_SURESTIMATION = 20` 3 fois, le seuil d'alerte 30 dans `src/alertes.py` (`SEUIL_ALERTE_DEFAUT`) et 2 scripts, les deux seuils aussi en valeur par défaut de 8 signatures de fonctions (`src/evaluation.py`, `src/deep_learning.py`, `src/contrat_predictions.py`), la tolérance `1e-4` recopiée dans un test. `valider_config` sans test ; `ecrire_predictions` sans test d'écriture.
