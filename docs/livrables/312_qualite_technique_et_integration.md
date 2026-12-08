---
numero: 312
titre: Dossier de qualité technique et d'intégration
pages_max: 2
date_redaction: 2026-12-08
orientation: portrait
---

## 1. Historique de versions et point d'entrée

- **Historique à 2236a65** : 112 commits du 2026-09-10 au 2026-12-08 (`git rev-list --count`). `git shortlog -sn` : Garlot 75, benassou423 24, MatisseGrl 12, Gabrielnestour 1, soit quatre identités git pour six membres. Garlot et MatisseGrl : lus comme deux identités de Matisse Garlot ([CONTRIBUTORS.md](../../CONTRIBUTORS.md) ; non confirmé par lui), benassou423 est Benjamin Assouline, Gabrielnestour a fait 1 commit (données). 3 membres n'ont aucun commit : git ne voit ni Notion, ni les essais. 21 des 24 commits de benassou423 sont du seul 2026-12-08.
- **Revues** : 15 pull requests (`gh pr list`) : 11 fusionnées, 2 fermées (#7, #10), 2 ouvertes (#12, #15). Aucune revue d'un tiers : seuls des commentaires de leur auteur (#1, #7, #10). [ADR-0005](../decisions/0005-assouplissement-workflow-git-periode-solo.md) autorisait la fusion sans revue. Les lots du 2026-12-08 : relus par un second agent IA, par aucun membre.
- **Branche** : `main` s'arrête au 2026-11-08 (ab986be) ; les 21 commits du 2026-12-08 sont sur la branche de la PR #15, non fusionnée.
- **Où commencer** : [README.md](../../README.md), puis [STATUS.md](../STATUS.md), la [matrice de conformité](../recette/matrice_conformite.md), puis [app/tableau_de_bord.py](../../app/tableau_de_bord.py) (4 pages), [src/inference.py](../../src/inference.py) (prédiction en direct), [src/contrat_predictions.py](../../src/contrat_predictions.py) (format des fichiers). Règles : [AGENTS.md](../../AGENTS.md).

## 2. Intégration : interfaces, tests, intégration continue

Format des prédictions : `sorties/predictions/<SOUS_JEU>__<modele>.csv.gz` + `.json`, validé par `valider_predictions`. Tests comptés à 2236a65 (354 collectés).

| De → vers | Fonction ou fichier | Test (nombre) |
|---|---|---|
| `data/*.txt` → préparation | `charger_sous_jeu`, `preparer_sous_jeu_train` ([src/sous_jeux.py](../../src/sous_jeux.py)) | `test_quatre_sous_jeux_sans_valeur_manquante...`, `test_preparation_apprise_sur_le_train`, `test_lisser_par_moteur_egal_lisser_capteurs_sur_le_train_de_fd001` (3) |
| préparation → réseaux | `construire_fenetres_paresseuses` ([src/deep_learning.py](../../src/deep_learning.py)) ; 40 poids `models/04h/*.pt` versionnés | `test_memes_fenetres` (6), `test_meme_apprentissage`, `test_fenetres_sans_autre_moteur_ni_futur` (2) |
| scripts → fichiers de prédictions | `ecrire_predictions` | 46 tests du contrat (validation) ; **l'écriture : aucun test** |
| fichiers → évaluation → notebooks | `lire_predictions`, [src/evaluation_sous_jeu.py](../../src/evaluation_sous_jeu.py), [generer_notebooks_resultats.py](../../scripts/generer_notebooks_resultats.py) | [test_evaluation_sous_jeu.py](../../tests/test_evaluation_sous_jeu.py) (13, dont 4 par sous-jeu) |
| poids, arbres → prédiction en direct | `obtenir_reseau`, `charger_artefact_arbres`, `predire_au_cycle` | `test_direct_egal_precalcule` (28) ; `test_cycles_futurs_sans_effet` ; [test_pannes.py](../../tests/test_pannes.py) (9) |
| utilisateur → inférence | `lire_fichier_mesures`, `ErreurFichierMesures` | [test_entrees_invalides.py](../../tests/test_entrees_invalides.py) (30) |
| inférence → alertes, intervalle, journal | `classer_alerte`, `intervalle_modele`, `enregistrer_alerte` | test_alertes (11), test_intervalle (16), test_journal (16) |
| fichiers + inférence → 4 pages | [app/vues/](../../app/vues/), [src/donnees_demo.py](../../src/donnees_demo.py) | [test_application.py](../../tests/test_application.py) (19), test_lecture (4), pages de test_explicabilite, test_intervalle, test_journal |
| arbres → influence des capteurs | `decomposer_prediction` ([src/explicabilite.py](../../src/explicabilite.py)) | test_explicabilite (15, dont 8 d'additivité sur les vrais modèles) |
| `docs/resultats/` → exécution | `04h/` lu par `src/donnees_demo.py:68` et `src/evaluation_sous_jeu.py:112` (constante en double) ; `intervalles/` lu par `src/inference.py:223` ; la page affiche le niveau lu, pas `NIVEAU_VISE` | indirect : la documentation sert de source à l'exécution |

**Résultats** ([matrice](../recette/matrice_conformite.md), commit testé 86e2b5c) : 354 réussis, 0 échoué, 0 sauté en 201 s, avec les modèles. Sur une copie sans artefact : 268 réussis, 86 sautés ([STATUS](../STATUS.md)). Les tests qui lisent `models/` ou `sorties/` ne tournent en entier qu'après `scripts/preparer_demo.py` (14 min 2 s en environnement neuf). **Sans test direct** : écriture des fichiers de prédictions, lecture et écriture des artefacts d'arbres (`test_pannes` : lecture seule), `valider_config`.

**Intégration continue** ([tests.yml](../../.github/workflows/tests.yml), commit 537a519, sur chaque pull request et chaque push sur `main`) : Linux x86_64, Python 3.13, [requirements-lock.txt](../../requirements-lock.txt). Deux jobs en parallèle. **`tests`** (4 min 12 s) : publie les prédictions des réseaux depuis les poids versionnés (`continue-on-error`), puis `pytest` : **279 réussis, 75 sautés** (96,9 s). **`rejeu-fd001`** (6 min 3 s) : régénère les arbres de FD001, rejoue l'ensemble de 5 LSTM (poids versionnés) et le compare à 11,16 / 227,2. Runs 48149604379, 48150383247, 48158450930 (9781d44) et 48161789728 (2236a65 : 280 réussis, 74 sautés, non versionné) verts ; le premier (48139892410, 537a519) **rouge** : XGBoost de FD001 donnait 12,44 contre 12,73 attendu, d'où l'[ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md) (proposée). **Ce qu'elle ne rejoue pas** : 73 des 75 sautés exigent les arbres (non versionnés) ou `sorties/`, 1 manque de pandoc et pdfinfo, 1 d'un fichier pas encore généré à 9781d44 ; la latence n'y est pas mesurée.

## 3. Tests de panne, qualité, diagnostic

- **Pannes** ([test_pannes.py](../../tests/test_pannes.py), 9 tests, sur une copie des fichiers de FD001) : poids `.pt` remplacé par du texte, tronqué, vide, aléatoire ou d'un autre type ; `.joblib` corrompu ou tronqué. Attendu, vérifié : aucune exception, le modèle visé est « indisponible » avec le **nom du fichier** et la commande de restauration (`git checkout -- models/04h/`), les autres modèles prédisent, la panne est journalisée. En CI, 4 de ces tests se sautent (pas de `.joblib`). **Non détecté** : une corruption silencieuse d'un `.pt` (octets altérés au milieu du fichier).
- **Entrées** : 30 tests ; messages qui disent quoi corriger (virgule décimale d'Excel ; en-tête inconnu ; fichier d'un sous-jeu à un régime sous un sous-jeu à six, non détecté sous 10 cycles) ; modèle réentraîné en direct signalé (`test_un_modele_reentraine_ici_est_signale_par_un_avertissement`).
- **Indicateur de qualité exploité** : `test_pas_de_code_condense_dans_src_app_scripts` ([test_exigences.py](../../tests/test_exigences.py)) refuse, par analyse syntaxique (`ast`), les compréhensions, expressions génératrices et `x if c else y` dans `src/`, `app/`, `scripts/` (règle 3 d'[AGENTS.md](../../AGENTS.md) ; `tests/` non contrôlé). Rejoué : 2 occurrences à 2291fa0, 0 à 9781d44 (ajout du test). Il ne mesure ni clarté ni commentaires.
- **Modifier en direct** (seuil, quantile, ajout d'un modèle) : [313 §7](313_kit_de_transmission.md). **Diagnostic** : journal `sorties/journal/evenements.jsonl` (chargement avec les fichiers lus et leur empreinte, prédiction, alerte, entrée refusée) et `alertes_gmao.jsonl`, affiché sur la page « Tester un moteur ».

## 4. Remplacer un composant : ce qui a été fait, ce que ça coûterait

**Fait : un LSTM seul (clé `lstm_1_reseau`) ajouté à côté de l'ensemble de 5 LSTM (clé `lstm`), sous le même contrat de prédictions. C'est un ajout côte à côte : l'ensemble n'est pas retiré, ce n'est pas un remplacement en service.** Travail du 2026-11-11 ([STATUS](../STATUS.md)), committé le 2026-12-08 (ab2a672 : 11 fichiers, +1 365 −72). Aucun réseau réentraîné.

- **Touchés** : `src/inference.py` (+397 −29), `app/figures.py` (+261 −1), `app/vues/prediction_en_direct.py` (+238 −1), `src/donnees_demo.py` (+201), `app/vues/comparaison.py` (+86), `tests/test_anti_triche.py` (+86 −27), `scripts/publier_reseaux_04h.py` (+68 −10). **Intacts** : le format, `valider_predictions`, `lire_predictions`, `src/evaluation.py`.
- **Vérification** : `pytest tests/test_anti_triche.py` (34 tests) ; `scripts/publier_reseaux_04h.py` (RMSE du LSTM seul contre `04h*_test.json`, à 1e-4). **Défaut révélé** : `evaluation_sous_jeu.py:229` a dû ignorer les clés de `MODELES_CONNUS` absentes de `MODELES_INFERENCE`.

Avant (5 réseaux) puis après (1 réseau), test officiel, RMSE / score NASA / surestimés / manquées ([04h_test.json](../resultats/04h/04h_test.json), `04h_fd00X_test.json`) : FD001 11,16 / 227,2 / 4 / 0 puis 11,46 / 212,9 / 1 / 0 ; FD002 22,38 / 3 432,5 / 17 / 0 puis 23,86 / 4 660,7 / 11 / 2 ; FD003 13,30 / 353,9 / 12 / 1 puis 13,37 / 360,5 / 11 / 1 ; FD004 23,75 / 3 529,2 / 10 / 5 puis 23,03 / 2 990,9 / 20 / 7. Sur FD004 le RMSE baisse de 0,72 (différence ensemble moins LSTM seul : +0,72 [+0,05 ; +1,37]) mais les surestimations doublent et 2 alertes de plus sont manquées : le RMSE seul l'aurait caché.

**Non réalisé : XGBoost par LightGBM** (déjà entraîné, évalué et servi, clé `lightgbm`). `xgboost_phase3` figure dans 26 fichiers Python, 6 notebooks et 14 fichiers de résultats qui citent la clé, plus 4 CSV bruts nommés d'après elle. Parties impactées et vérification : (1) `ATTENDU_FD001_FINAL` de [generer_predictions_arbres.py](../../scripts/generer_predictions_arbres.py), vérifié par `valider_arbres_finaux.py` (7 min) ; (2) chiffres figés de [test_evaluation_sous_jeu.py](../../tests/test_evaluation_sous_jeu.py), vérifiés par `pytest tests` (201 s) ; (3) intervalles à recalibrer (`calibrer_intervalles.py`, 183 s) ; (4) matrice et README ; reconstruction : `preparer_demo.py` (14 min 2 s). Sur FD001 ([incertitude](../resultats/incertitude/README.md), [ADR-0011](../decisions/0011-reference-xgboost-par-plateforme.md)), LightGBM 12,76 contre XGBoost 12,78 (Mac) et 12,44 (Linux) : l'écart entre les arbres (0,02) est plus petit que celui d'XGBoost entre deux machines (0,34) ; sur FD002 à FD004 LightGBM est moins bon de 0,13 à 0,36.

## 5. Part IA, tierce, dette

- **IA** : la plus grande partie du code et des documents est écrite avec Claude Code, dirigé par des membres de l'équipe. 24 commits sur 112 portent une ligne `Co-Authored-By: Claude` (22 de benassou423, 2 de Garlot) : pas systématique, elle ne mesure pas la part de l'IA. D'après les 45 entrées de [STATUS.md](../STATUS.md) seules (32 de Matisse, 13 de Benjamin ; Claude Code dans les 45, dont 1 avec Codex), sans rien estimer :

| Module ou dossier | Commit ou entrée de STATUS | Dirigé par (selon STATUS) |
|---|---|---|
| Phases 1 à 3 (`src/preprocessing.py`), protocole d'évaluation (af6c50c) | entrées 2026-09-21 à 2026-11-04 | Matisse (Codex pour la normalisation, 2026-09-23) |
| Socle du prototype (`src/evaluation.py`, `features.py`, `deep_learning.py`), démo (`src/inference.py`, `app/`) | f2389b8, 3a91e23, entrées « Démo Streamlit » et « Variable `ecartinit_20` » (2026-11-05) | Benjamin |
| Arbres finaux et démo des arbres (`src/config_modele.py`, `scripts/generer_predictions_arbres.py`), Phase 4 (04a à 04g) | entrées 2026-11-05 « Démo : modèles à arbres finaux » et 2026-11-07 « Phase 4 marquée terminée » | Matisse |
| Optuna des réseaux (`src/optimisation_reseaux.py`, `models/04h/`) | 8b58d97 à efe9434 (2026-11-06, 2026-11-07) | Matisse ; FD003 et FD004 (89f1392) : Benjamin |
| LSTM à 1 réseau, preuve anti-triche ; garde-fous, exigences, journal, intervalle, influence, mesures, CI, pannes, incertitude, robustesse | ab2a672 ; lots 1 à 5 (1e88104 à 86e2b5c) | Benjamin |

STATUS ne dit pas qui a relu ou compris chaque partie : **non vérifié**. **Tierce** : données NASA C-MAPSS ([data/](../../data/)), [requirements-lock.txt](../../requirements-lock.txt).

- **Dette** : 65 fichiers Python, 33 872 lignes (43 fichiers et 27 405 lignes hors `tests/`) à 2236a65 (66 fichiers avec `generer_figures_livrables.py`) ; 4 fichiers de plus de 1 600 lignes (`src/inference.py` 2 536). **Séparation** : `src/inference.py:533` exécute `scripts/generer_predictions_arbres.py` (`importlib`) ; `src/evaluation_sous_jeu.py:51` importe `src/inference.py` (PyTorch) pour `MODELES_INFERENCE`. **Doublons** : `PLAFOND_RUL = 125` 7 fois, `SEUIL_SURESTIMATION = 20` 3 fois, seuil d'alerte 30 dans `src/alertes.py` et 2 scripts, `COULEURS_MODELES` 2 fois, 20 et 125 par défaut dans 14 signatures de `src/` (9 et 5) ; **deux chaînes de préparation et deux lissages** : équivalence testée sur le seul train de FD001.
