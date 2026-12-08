---
numero: 102
titre: Architecture technique et état de l'art composant
pages_max: 2
date_redaction: 2026-12-08
orientation: portrait
---

## 1. Architecture technique réelle au 2026-12-08

Chaque composant n'apparaît qu'une fois. Chaque flèche dessinée va de gauche à droite ; les flux 6 et 8, en lecture, sont décrits dans le tableau. Le schéma de la soutenance 1 montrait SHAP à deux endroits (tableau de bord et API) et une plateforme en ligne qui n'existe pas. Tout tourne sur un ordinateur : des scripts Python **hors ligne** (entraînement), puis **un seul processus** Python **en ligne** (<code>streamlit run app/<wbr>tableau_<wbr>de_<wbr>bord.py</code>). Aucun réseau entre les composants Python : seul le navigateur parle à Streamlit, sur la machine locale. Ni API, ni base.

<div class="note"><strong>Hors ligne</strong> (scripts, durées : `preparer_demo.py` 21 min 39 s ([STATUS](../STATUS.md)) ; calculs de nuit des réseaux (Optuna, confirmation, test) 11 h 58 pour FD001 et FD002, puis 16 h 12 pour FD003 et FD004, sur deux machines ([résumé](../resultats/04h/README.md))) :</div>
<div class="flux">
<div class="boite"><strong>[1] Fichiers</strong>`data/` C-MAPSS, 4 sous-jeux <span class="st-tiers">tiers</span></div>
<div class="fleche">1</div>
<div class="boite"><strong>[2] Préparation</strong>(aussi appelée en ligne par [7]) `src/sous_jeux.py`, `preprocessing.py`, `features.py` <span class="st-integre">intégré</span></div>
<div class="fleche">2</div>
<div class="boite"><strong>[3] Entraînement, réglage, évaluation</strong>`scripts/` (arbres, Optuna, poids des réseaux), `src/evaluation.py` <span class="st-integre">intégré</span></div>
<div class="fleche">3</div>
<div class="boite"><strong>[4] Artefacts sur disque</strong>modèles `.joblib` et `.pt`, `sorties/predictions/` <span class="st-preenregistre">préenregistré</span>, `docs/resultats/`</div>
</div>
<div class="note"><strong>En ligne</strong> (démonstration, un seul processus ; p95 d'une prédiction au plus 27,7 ms, [mesures](../resultats/mesures/README.md)) :</div>
<div class="flux">
<div class="boite"><strong>[5] Navigateur</strong>l'utilisateur <span class="st-tiers">tiers</span></div>
<div class="fleche">4</div>
<div class="boite"><strong>[6] Application Streamlit</strong>`app/`, 4 pages ; rejeu d'un moteur cycle par cycle <span class="st-simule">simulé</span></div>
<div class="fleche">5</div>
<div class="boite"><strong>[7] Inférence et modules</strong>`src/inference.py`, `intervalle.py`, `alertes.py`, `explicabilite.py` <span class="st-integre">intégré</span></div>
<div class="fleche">7</div>
<div class="boite"><strong>[8] Journal</strong>`sorties/journal/*.jsonl` <span class="st-integre">intégré</span></div>
</div>

| N° | De vers | Ce qui circule (format, protocole) |
|---|---|---|
| 1 | [1] vers [2] | Fichiers texte à 26 colonnes (moteur, cycle, 3 réglages, 21 capteurs), lus par pandas |
| 2 | [2] vers [3] | Tableaux pandas et numpy en mémoire, fenêtres glissantes pour les réseaux |
| 3 | [3] vers [4] | Écriture de fichiers : `.joblib` (modèle, empreinte de la préparation, colonnes, <code>VERSION_<wbr>FORMAT_<wbr>ARTEFACT = 1</code>), `.pt` PyTorch (poids, colonnes, longueur de fenêtre, bornes), prédictions CSV gzip et JSON validées par `VERSION_CONTRAT = 1` |
| 4 | [5] vers [6] | Requêtes du navigateur à Streamlit (HTTP et WebSocket, machine locale), affichage renvoyé dans le même canal |
| 5 | [6] vers [7] | Appels de fonctions Python, même processus |
| 6 | [4] vers [6] et [7] | Lecture des modèles, des prédictions précalculées et des JSON d'intervalles. Les `.pt`, les prédictions et les JSON ne sont jamais écrits en ligne ; voir le flux 10 pour les `.joblib`. Flèche non dessinée, pour ne pas croiser le schéma |
| 7 | [6] et [7] vers [8] | Une ligne JSON par événement (module `logging` standard) : chargement, prédiction, entrée refusée ; alertes aussi dans `alertes_gmao.jsonl` |
| 8 | [8] vers [6] | Lecture des 15 derniers événements pour l'encadré « Journal en direct » (seule relecture du journal) |
| 9 | [1] vers [7] | Au chargement d'un sous-jeu, lecture de `train_`, `test_` et `RUL_FD00X.txt` ; la préparation [2] est réapprise sur le train dans le processus en ligne (`src/inference.py`, `preparer_contexte`) |
| 10 | [7] vers [4] | Si un modèle à arbres (`.joblib`) manque ou est périmé, la page « Tester un moteur » l'entraîne et l'écrit dans `models/` (`charger_modeles`, `entrainer_si_absent=True`) ; la page « Expliquer une prédiction » ne l'écrit jamais |

**Promis à la soutenance 1 (slide 6) et non construit**, par choix proposé dans l'[ADR-0010](../decisions/0010-perimetre-de-la-livraison-finale.md) (statut « Proposée », non validée par l'équipe) : <span class="st-non-fonctionnel">non fonctionnel (non construit)</span> API FastAPI (`POST /predict`) ; base SQLite puis PostgreSQL à 3 tables ; Docker Compose ; simulateur de flotte (remplacé par le rejeu d'un moteur, page « Tester un moteur », <span class="st-simule">simulé</span>). SQLite n'est utilisé que par Optuna (<code>docs/<wbr>resultats/<wbr>04h/<wbr>04h_<wbr>optuna.db</code>). Le paquet SHAP est remplacé par les valeurs de Shapley natives de XGBoost et LightGBM. Le dépôt n'importe ni `fastapi`, ni `sqlalchemy`, ni `mlflow`, ni `shap`, ni `dash` (vérifié par recherche des `import` dans `src/`, `app/`, `scripts/`, `tests/` et `notebooks/`). Conséquence : aucun autre client ne peut interroger le modèle ; la prédiction n'est disponible que dans l'application.

## 2. État de l'art par composant

Colonne « Options » : les outils qui ne figurent pas dans la colonne « Retenu » ne sont ni importés ni utilisés (vérifié par grep). Les choix marqués « confort » n'ont pas été comparés à une alternative dans le dépôt.

| Composant | Options du marché | Retenu et pourquoi | Preuve du dépôt |
|---|---|---|---|
| Préparation [2] | Standardisation, min-max global, min-max par régime de vol (regroupement K-Means), lissage glissant | K-Means, min-max par régime, lissage causal. Le min-max ne suppose aucune loi gaussienne, or `sensor_9` est asymétrique ([doc](../01_eda_preparation.md)) ; le lissage causal ne lit pas le futur | Appris sur le train seul : <code>test_<wbr>preparation_<wbr>apprise_<wbr>sur_<wbr>le_<wbr>train</code>, <code>test_<wbr>preparation_<wbr>fd004_<wbr>apprise_<wbr>sur_<wbr>le_<wbr>train</code> |
| Modèles classiques [3] | Régression linéaire, Random Forest, XGBoost, LightGBM | Trois arbres comparés, XGBoost en référence, régression linéaire en baseline | Test FD001, RMSE : XGBoost 12,73 (12,78 sur le Mac arm64 de démonstration, [ADR-0009](../decisions/0009-tolerance-xgboost-et-environnement-fige.md)), LightGBM 12,76, Random Forest 13,14, moyenne 43,07 ([README](../../README.md), [STATUS](../STATUS.md)) ; sur FD003, XGBoost 11,78 bat l'ensemble LSTM 13,30 |
| Réseaux séquentiels [3] | LSTM, CNN 1D, Transformer, réseau de graphes ; PyTorch ou TensorFlow | Ensemble de 5 LSTM et CNN 1D, PyTorch. **PyTorch : confort**, aucun essai TensorFlow dans le dépôt. Transformer non construit (CO-19). Risque connu : PyTorch et XGBoost bloquaient ensemble (2026-11-04), calcul réglé sur 1 cœur | FD001, RMSE 11,16 contre 12,73 pour XGBoost, écart non significatif après correction (p = 0,061, [FD001.ipynb](../../notebooks/resultats/FD001.ipynb), §6) ([04h_test.json](../resultats/04h/04h_test.json)) ; correction : `torch.set_num_threads(1)` (`src/deep_learning.py`) et `OMP_NUM_THREADS=1` (`app/tableau_de_bord.py`) |
| Réglage [3] | Grille, recherche aléatoire, TPE (Optuna, Hyperopt) | Optuna (TPE), réglage retenu si gain moyen d'au moins 0,3 cycle, 3 découpages neufs sur 3, Wilcoxon p < 0,05, règle écrite avant les essais | <code>test_<wbr>decisions_<wbr>de_<wbr>confirmation_<wbr>optuna_<wbr>suivent_<wbr>la_<wbr>regle</code> (8 fichiers) ; arbres de FD002 à FD004 non réglés (CO-23 partiel) |
| Évaluation [3] | RMSE, MAE, R², score asymétrique NASA, tests de significativité | RMSE, score NASA, surestimations de plus de 20 cycles, alertes manquées, Wilcoxon apparié, découpe par moteur (5 plis). Surestimer coûte plus cher que sous-estimer | Critères de la soutenance 1 tenus : 11,16 < 18,91 et 227,2 < 1 082,6 (<code>test_<wbr>chiffres_<wbr>de_<wbr>test_<wbr>versionnes_<wbr>tiennent_<wbr>les_<wbr>seuils</code>) ; fuite légère de la préparation en validation croisée (EX-03) |
| Explicabilité [7] | Paquet SHAP, LIME, importance par permutation, valeurs de Shapley natives des arbres | Natives (`pred_contribs` de XGBoost, LightGBM) : aucune dépendance ajoutée. **Limite : pas d'explication du LSTM retenu** | Base + somme des contributions = prédiction, écart maximal mesuré 1,15e-4 cycle sur 288 décompositions ([STATUS](../STATUS.md)) ; le test <code>test_<wbr>additivite_<wbr>sur_<wbr>les_<wbr>vrais_<wbr>modeles</code> impose moins de 1e-3 |
| Incertitude [7] | Régression quantile, prédiction conforme, bootstrap, ensemble de réseaux | Arbres : quantile à 90 % des erreurs de validation croisée par tranche de RUL. LSTM : enveloppe des 5 réseaux, non calibrée | Couverture mesurée sur le test, 90 % visé : arbres 67 % à 84 %, LSTM 19 % à 48 % ([intervalles](../resultats/intervalles/README.md)) ; méthode non retouchée après la mesure |
| Interface [6] | Streamlit, Dash, Flask ou FastAPI avec un front JavaScript | Streamlit, 4 pages en Python seul. **Confort** : Dash n'a pas été essayé | <code>tests/<wbr>test_<wbr>application.py</code> (sans navigateur : le minuteur de lecture n'est pas testé, IH-03) |
| Stockage et service [4] | `joblib`, ONNX, registre MLflow, API FastAPI, base PostgreSQL | Fichiers `joblib` et `.pt` chargés dans le processus : suffisant pour un utilisateur local | Chargement 0,84 à 1,49 s, mémoire 1,07 à 1,92 Go ([mesures](../resultats/mesures/README.md)) ; direct égal au précalculé à moins de 1e-4 (<code>test_<wbr>direct_<wbr>egal_<wbr>precalcule</code>) ; les `.joblib` ne sont pas versionnés (DO-04) |
| Journal [8] | Module `logging`, base SQL, pile d'observabilité (Elastic, Prometheus) | `logging` standard, JSON par ligne : aucune installation | 10 tests (`tests/test_journal.py`) ; surcoût 0,03 ms par prédiction (modèle factice, [STATUS](../STATUS.md)) |

<p class="petit">Le code et la documentation ont été écrits en grande partie avec des assistants IA (Claude Code), dirigés par des membres de l'équipe ; aucune relecture par un membre de l'équipe n'est enregistrée. Qualité : 248 tests réussis avec les modèles, 181 réussis et 67 sautés sur un clone sans modèles ([STATUS](../STATUS.md)), versions figées dans `requirements-lock.txt`, intégration continue GitHub Actions ajoutée au commit 537a519 (tests sur clone neuf et rejeu des arbres de FD001 ; [workflow](../../.github/workflows/tests.yml)), sans exécution constatée dans ce dépôt ; XGBoost FD001 donne 12,73 ou 12,78 selon la machine ([ADR-0009](../decisions/0009-tolerance-xgboost-et-environnement-fige.md), « Proposée »). Mesures de latence : une seule machine, sans utilisateurs simultanés. Liste exacte des dépendances importées : <a href="../../requirements.txt">requirements.txt</a>.</p>
