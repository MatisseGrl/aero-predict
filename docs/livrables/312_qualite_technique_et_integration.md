---
numero: 312
titre: Dossier de qualité technique et d'intégration
pages_max: 2
date_redaction: 2026-12-09
orientation: portrait
---

## 1. Historique de versions et point d'entrée

- **Historique à ee91f5e** : 134 commits du 2026-09-10 au 2026-12-09. `git shortlog -sn` : Garlot 75, benassou423 46, MatisseGrl 12, Gabrielnestour 1, soit quatre identités git pour six membres. Garlot et MatisseGrl : lus comme deux identités de Matisse Garlot ([CONTRIBUTORS.md](../../CONTRIBUTORS.md) ; non confirmé), benassou423 : Benjamin Assouline. 3 membres sans commit (travail hors dépôt invisible).
- **Revues** : 15 pull requests : 11 fusionnées, 2 fermées (#7, #10), 2 ouvertes (#12, #15). Aucune revue d'un tiers. L'[ADR-0005](../decisions/0005-assouplissement-workflow-git-periode-solo.md) suspendait la revue tant que Matisse était seul à coder ; Benjamin code depuis le 2026-11-04 (46 commits), la revue par PR est donc de nouveau obligatoire, et la PR #15 est ouverte sans revue. Lots du 2026-12-08 : relus par un second agent IA ([STATUS](../STATUS.md)) ; lot 8 : par des agents ([ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md)) ; lot 11 : par un agent, puis contrôle croisé ; lot 12 : relu, puis contre-relu par un agent (message du commit) ; lots 7 et 10 : aucune relecture enregistrée. Aucun membre n'a relu ces lots.
- **Branche** : `main` s'arrête au 2026-11-08 (ab986be, 91 commits) ; les 43 suivants sont sur la branche de la PR #15, non fusionnée.
- **Où commencer** : [README.md](../../README.md), [STATUS.md](../STATUS.md), la [matrice](../recette/matrice_conformite.md), `app/tableau_de_bord.py`, `api/principal.py`, `src/inference.py`, [deploiement.md](../deploiement.md). Règles : [AGENTS.md](../../AGENTS.md).

## 2. Intégration : interfaces, tests, intégration continue

Format des prédictions : `sorties/predictions/<SOUS_JEU>__<modele>.csv.gz` + `.json`, validé par `valider_predictions`. 515 tests à ee91f5e.

| De → vers | Fonction ou fichier | Test (nombre) |
|---|---|---|
| `data/*.txt` → préparation → réseaux | `charger_sous_jeu`, `preparer_sous_jeu_train` (`src/sous_jeux.py`), `construire_fenetres_paresseuses` (`src/deep_learning.py`) ; 40 poids `.pt` versionnés | chargement, préparation apprise sur le train, lissage (3 tests) ; test_fenetres_paresseuses (7) |
| scripts → fichiers de prédictions | `ecrire_predictions` | 46 tests du contrat (validation) ; **l'écriture : aucun test** |
| fichiers → évaluation → notebooks | `lire_predictions`, `src/evaluation_sous_jeu.py`, `generer_notebooks_resultats.py` | test_evaluation_sous_jeu (13) |
| poids, arbres → prédiction en direct | `obtenir_reseau`, `charger_artefact_arbres`, `predire_au_cycle` | direct = précalculé (test_anti_triche, 34) ; test_pannes (9) |
| utilisateur → inférence | `lire_fichier_mesures`, `ErreurFichierMesures` | test_entrees_invalides (30) |
| inférence → alertes, intervalle, journal, influence | `classer_alerte`, `intervalle_modele`, `enregistrer_alerte`, `decomposer_prediction` | test_alertes (11), test_intervalle (16), test_journal (16), test_explicabilite (15) |
| fichiers + inférence → 5 pages | `app/vues/`, `src/donnees_demo.py` | test_application (24), test_page_estimer (11) |
| **client HTTP → API** | `api/principal.py` : `POST /predire` (alias `/predict`), `/predire/fichier`, `GET /sante` (« degrade » si un modèle présent est illisible), `/modeles`, `/moteurs-test/…`, `/docs`. `DemandePrediction` (`mesures` ou `texte`, `sous_jeu` ou « auto », `origine_connue`, `seuil_alerte`) vers `ReponsePrediction` (dont `avertissements`, un par modèle indisponible, et `fiabilite` : « peu fiable » sous 54 vols en mode sans origine) ; refus 422, 413, 503 | test_api (29) ; verifier_api.py (appels HTTP réels) ; job `image` ; latence HTTP : `mesurer_performances.py --api`, test_mesures (37) |
| API, page « Estimer » → `src/sans_origine.py` | `predire_contenu` (aussi appelée par la page), `predire_sans_origine` | égalité avec l'application (dans test_api) ; test_sans_origine (83) |

**Résultats** ([matrice](../recette/matrice_conformite.md), commit testé 6f02751, fichier au commit ee91f5e) : 515 réussis, 0 échoué, 0 sauté en 247 s, avec les modèles. **Sans test direct** : écriture des prédictions, artefacts d'arbres, `valider_config` ; fichiers de `docs/resultats/` lus à l'exécution. **Rejeu pour le jury** ([mesures](../resultats/mesures/README.md)) : FD001 en 8,2 à 8,4 s ; p95 au plus 1,5 fois le plus grand p95 archivé (5 LSTM : 14,0 à 15,4 ms, limite 23,1 ms).

**Intégration continue** ([tests.yml](../../.github/workflows/tests.yml), sur chaque pull request et chaque push sur `main`) : Linux x86_64, [requirements-lock.txt](../../requirements-lock.txt). Trois jobs en parallèle, verts au run 48247747051 (**tête 2457ce4**) puis au run 48255399564 (**tête ee91f5e**) ; GitHub teste le commit de fusion de la PR #15. Run sur 2457ce4 : **`tests`** (5 min 36 s) : `pytest`, **421 réussis, 94 sautés** (422 et 93 sur ee91f5e) ; **`rejeu-fd001`** (7 min 11 s) : régénère les arbres de FD001, rejoue les 5 LSTM (11,16 / 227,2) ; **`image`** (3 min 08 s) : `docker build` du [Dockerfile](../../Dockerfile), `docker run` sur le port 7860, puis `scripts/verifier_api.py` : `/sante` (« degrade » accepté), `/docs` et 4 `POST /predire` (moteur 1 de FD001, dont un suivi commençant au cycle 11) ; échec si une réponse n'est pas 200 ou une RUL non finie.

**Non rejoué** : les 93 sautés de l'intégration continue, non reclassés ; **`docker compose up` (API et application) n'a jamais été lancé**, moteur Docker arrêté sur la machine de l'équipe. **Mise en ligne** : non mise en ligne, hébergement à décider ; le Space Hugging Face prévu a été refusé le 2026-12-09 (abonnement PRO) ([ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md)).

## 3. Tests de panne, qualité, diagnostic

- **Pannes** (`test_pannes`, 9 tests, copie des fichiers de FD001) : poids `.pt` remplacé par du texte, tronqué, vide ou aléatoire ; `.joblib` altéré. Vérifié : aucune exception, le modèle visé est « indisponible » avec le **nom du fichier** et la commande de restauration, les autres prédisent, panne journalisée. **Non détecté** : un `.pt` altéré au milieu. L'API avertit et `/sante` passe à « degrade ».
- **Entrées et API** : 30 tests, messages qui disent quoi corriger (virgule décimale, en-tête inconnu ; fichier à un régime sous un sous-jeu à six, non détecté sous 10 cycles). API : 422, 413, 503, 500 sans détail. **Diagnostic** ([313 §4](313_kit_de_transmission.md), `src/journal.py`) : journal `sorties/journal/evenements.jsonl`, affiché sur la page « Tester un moteur ».
- **Provenance des archives** : les archives écrites par les scripts depuis le 2026-12-08 (incertitude, robustesse, intervalles, mesures, remplacement, sans origine) citent le commit du code mesuré ; celles de `03b` et `04h` (calculs de nuit de novembre, dont les chiffres de test 11,16) n'en citent aucun, seulement la date et la machine. `entrainer_sans_origine.py` lit l'état de git au lancement, avant toute écriture (`git status --porcelain`) : ses propres sorties passaient auparavant pour des modifications locales du code (lot 11). Intervalles de FD002 à FD004 : `ac8a9b2` « modifications non commitées », non régénérés ([intervalles](../resultats/intervalles/README.md)).
- **Qualité exploitée** : `test_pas_de_code_condense_dans_src_app_scripts` refuse compréhensions, générateurs et `x if c else y` dans `src/`, `app/`, `scripts/`, `api/` (règle 3 d'[AGENTS.md](../../AGENTS.md)).

## 4. Remplacer un composant : deux essais, un défaut corrigé

**Essai A (ab2a672)** : un LSTM seul à côté de l'ensemble de 5 LSTM : pas un remplacement.

**Essai B, remplacement réel dans une copie du dépôt (2026-12-09) : XGBoost par LightGBM sous la clé `xgboost_phase3`** ([rapport](../resultats/remplacement/README.md)). Commit d'origine 50cece8, arbre propre, **une seule exécution**, dépôt inchangé.

- **Modification** : 1 fichier, 2 lignes (`scripts/generer_predictions_arbres.py` : configurations XGBoost remplacées par celles de LightGBM, déjà dans le dépôt). **Fonctionne** : prédiction en direct de 100 moteurs (RMSE 12,76), journal, explication, page « Tester ».
- **Casse** : l'entraînement s'arrête après 67,2 s sur un chiffre figé (RMSE de test 20,4492 au lieu de 19,7) ; le rejeu signale un écart (12,76 contre 12,73 publié) ; **12 tests échouent** sur 495, 2 de plus sont sautés (copie intacte : 494 réussis, 1 échec attendu) : 5 de `test_anti_triche`, 5 de `test_evaluation_sous_jeu`, 1 de `test_mesures`, 1 de `test_api` ; les fichiers `FD00X__xgboost_phase3.*` ne sont pas réécrits ; l'application affiche « XGBoost ».
- **Non mesuré** : le coût d'un état cohérent.
- **Défaut corrigé** (464fd11) : `predire_un_modele` lisait sans message la première valeur d'une sortie de plusieurs valeurs ; une forme autre que (1,) lève une `ValueError`. Vérifié par 2 tests.

## 5. Part IA, tierce, dette

- **IA** : la plus grande partie du code et des documents est écrite avec Claude Code, dirigé par des membres. 46 commits sur 134 portent `Co-Authored-By: Claude` : cela ne mesure pas la part de l'IA. D'après les 49 entrées de [STATUS.md](../STATUS.md) (32 de Matisse, 17 de Benjamin ; Claude Code dans 48, Codex dans 1) : **Matisse** a dirigé les phases 1 à 4, le protocole d'évaluation (af6c50c), les arbres finaux (0635b55) et l'Optuna des réseaux (8b58d97 à efe9434) ; **Benjamin** le prototype (f2389b8), les réseaux de FD003 et FD004 (89f1392), le LSTM seul (ab2a672), les lots 1 à 12 (1e88104 à ee91f5e ; le lot 12 n'a pas encore d'entrée dans STATUS). Relecture et compréhension : **non vérifiées**. **Tierce** : NASA C-MAPSS, [requirements-lock.txt](../../requirements-lock.txt), image `python:3.13-slim` (Dockerfile:11).
- **Dette** : 77 fichiers Python suivis par git, 49 378 lignes à ee91f5e ; 6 fichiers de plus de 1 600 lignes (`entrainer_sans_origine.py` 5 153, `inference.py` 2 541). **Séparation** : `src/inference.py:533-535` exécute un script de `scripts/` ; `src/evaluation_sous_jeu.py:51` importe `inference` ; la page « Estimer » importe FastAPI (`app/vues/estimer.py:22`) ; le repli sans origine dépend du texte d'un message (`api/principal.py:464`). **Erreur mal classée** : une RUL non finie lève `ErreurFichierMesures` (`src/inference.py:2059`) : 422, non 500. **Doublons** : `PLAFOND_RUL` 9 définitions, `SEUIL_SURESTIMATION` 4 ; **deux chaînes de préparation et deux lissages**, équivalence testée sur le train de FD001 seul.

**Modules touchés à la finale** : écrits par Claude Code, dirigés par Benjamin, 8 commits (9781d44, 6410380, 464fd11, 3623b40, a90d41f, c20998b, d13e6ab, 2457ce4), tous `Co-Authored-By: Claude`.

**Relu par** (à remplir après la répétition) : `api/principal.py` : agents (lot 8, [ADR-0012](../decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md)), lot 10 personne ; `src/sans_origine.py` et `app/vues/estimer.py` : agents (lot 8), lot 10 personne ; `Dockerfile` : agents (lot 8) ; `scripts/entrainer_sans_origine.py` : agents (lots 8 et 12), lot 10 personne ; `scripts/mesurer_performances.py` : agents (lot 12) ; `scripts/essayer_remplacement.py` : aucune. Aucun membre.
