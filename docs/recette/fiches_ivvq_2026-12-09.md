# Fiches de test IVVQ : campagne du 2026-12-09

IVVQ = **I**ntégration, **V**érification, **V**alidation, **Q**ualification (atelier IVVQ Thales, ECE ING4). Chaque fiche est rangée sous la lettre à laquelle elle répond :

| Lettre | Question à laquelle la fiche répond | Préfixe |
|---|---|---|
| **I** : Intégration | Les composants assemblés fonctionnent-ils ensemble ? | INT- |
| **V** : Vérification | A-t-on construit le produit conformément aux exigences écrites (doc 204) ? | VER- |
| **V** : Validation | A-t-on construit le bon produit, celui qui répond au besoin réel de l'utilisateur ? | VAL- |
| **Q** : Qualification | Le produit fonctionne-t-il dans les conditions réelles d'utilisation, et l'équipe l'accepte-t-elle ? | QUA- |

Campagne lancée par un agent (Claude Code) à la demande de l'équipe, **sans testeur humain**. Les fiches qui exigent un utilisateur, un tiers, une revue ou une signature restent à faire par un membre de l'équipe **qui n'a pas écrit le code concerné** (indépendance de la vérification). Ce document ne remplace aucune entrée de [`STATUS.md`](../STATUS.md) ni de la [matrice](matrice_conformite.md) ; il complète le plan de validation ([205](../livrables/205_plan_de_validation.md)), qui notait « aucun essai sous Windows ». La première version de ce fichier numérotait toutes les fiches V-01 à V-18 ; l'ancien numéro est rappelé entre parenthèses, les résultats obtenus sont inchangés.

Verdicts : **OK** (résultat attendu obtenu), **KO** (écart constaté), **PARTIEL**, **NF** (non fait).

## Bilan

| Lettre | Fiches | OK | PARTIEL | KO | NF |
|---|---|---|---|---|---|
| I : Intégration | 4 | 2 | 1 | 0 | 1 |
| V : Vérification | 12 | 6 | 3 | 2 | 1 |
| V : Validation | 6 | 0 | 0 | 0 | 6 |
| Q : Qualification | 8 | 1 | 1 | 2 | 4 |
| **Total** | **30** | **9** | **5** | **4** | **12** |

VER-10 compte deux verdicts (OK pour la fonction, KO pour l'environnement B) : il est compté une fois, en KO.

## Priorité des tests selon le risque

Grille de l'atelier IVVQ (p. 46) : impact d'une défaillance × fréquence d'usage. L'effort de test va d'abord aux fonctions critiques.

| Fonction | Impact d'une défaillance | Usage | Priorité | Fiches |
|---|---|---|---|---|
| Alerte de maintenance (une alerte manquée laisse voler un moteur trop longtemps) | Sécurité | Fréquent | **Critique** | INT-01, VER-06, VAL-01, QUA-07 |
| RUL prédite sans surestimation dangereuse (score NASA) | Sécurité | Fréquent | **Critique** | VER-04, VER-05, VAL-02 |
| Refus des entrées invalides (domaine de validité) | Prédiction absurde | Fréquent | **Critique** | VER-07, VAL-06 |
| Panne d'un modèle (fichier abîmé) | Plus de prédiction | Rare | Modérée | VER-08, QUA-06 |
| Estimation d'un moteur inconnu (mode « sans origine ») | Prédiction moins fiable | Moyen | Modérée | VAL-05, QUA-03 (ANO-02) |
| Explication par capteur, comparaison des modèles | Compréhension | Moyen | À surveiller | VER-03, VAL-03, VAL-04 |
| Documents, mise en forme | Faible | Rare | Faible | (tests de `test_livrables.py`, hors fiches) |

## Conditions d'essai (préconditions communes)

| Élément | Valeur |
|---|---|
| Machine | Windows 11 Famille 10.0.26200, x86_64, 31,9 Go de mémoire |
| Version testée | commit `93dccd6` (branche `phase-05/doc-explicabilite-dashboard`, PR 16) |
| Environnement A : installation neuve | `git clone` puis `py -3.14 -m venv` et `pip install -r requirements-lock.txt` dans un dossier temporaire. **Python 3.14.0** (le protocole cite 3.13.9, non installé sur cette machine ; l'image Docker utilise 3.13). Modèles à arbres non régénérés (`preparer_demo.py` non lancé) |
| Environnement B : poste de l'équipe | `.venv` existant du dépôt, Python 3.14.0, **Streamlit 1.64.0** (le fichier figé exige 1.66.1), modèles à arbres présents sauf FD003 |
| Navigateur | navigateur intégré de l'application Claude, application lancée par `streamlit run app/tableau_de_bord.py` (environnement B) |

---

## I : Intégration

*Les composants assemblés fonctionnent-ils ensemble ?*

| ID | Objectif (exigences) | Méthode | Étapes | Attendu | Obtenu | Verdict | Testeur, date |
|---|---|---|---|---|---|---|---|
| INT-01 (ex V-03b) | Chaîne complète mesures → modèles → alerte → GMAO simulée (IH-07, CO-29, PA-03) | Démonstration | FD001, moteur 34 (vraie RUL 7), lecture jusqu'au vol 203, seuil 30 | Badge « ALERTE », alerte écrite dans la GMAO simulée | XGBoost 4,2, LSTM 6,0, CNN 1D 5,5 : trois badges « ALERTE » ; `sorties/journal/alertes_gmao.jsonl` : moteur 34, vol 203, statut « alerte correcte » | **OK** | Agent, 2026-12-09 |
| INT-02 (ex V-14) | L'API répond comme l'application (EX-20, CO-31) | Test | `python scripts/verifier_api.py`, environnement B | Appels en 200, mêmes RUL que l'application, code de sortie 0 | 8 appels en 200 ; moteur 1 de FD001 : XGBoost 119,62, LSTM 122,36, CNN 1D 116,68, égaux à l'écran (VER-01). Mais **code de sortie 1** : le script plante en supprimant son dossier temporaire, le journal étant encore ouvert par le serveur (ANO-07). Mode sans origine : seul LightGBM répond (ANO-02) | **PARTIEL** | Agent, 2026-12-09 |
| INT-03 (ex V-15) | Remplacer un composant sans retoucher le reste (doc 312) | Démonstration | `test_remplacement.py` | Le remplaçant prédit, le contrat est respecté | Réussis sauf le test de rédaction du rapport (ANO-05, défaut de l'outil de test, pas du produit) | **OK** | Agent, 2026-12-09 |
| INT-04 (ex V-18) | Application et API assemblées par `docker compose up` (EX-24) | Démonstration | Lancer Docker Desktop puis `docker compose up --build` | Application et API servies | Docker Desktop s'arrête au démarrage sur cette machine (moteur arrêté, fichier `AppData\Local\Docker\run\sailor-ingest.sock` inaccessible) ; non corrigé, non lancé | **NF** | Agent, 2026-12-09 |

---

## V : Vérification

*A-t-on construit le produit conformément aux exigences écrites ?*

| ID | Objectif (exigences) | Méthode | Étapes ou preuve rejouée | Attendu | Obtenu | Verdict | Testeur, date |
|---|---|---|---|---|---|---|---|
| VER-01 (ex V-03a) | Scénario nominal dans un vrai navigateur (IH-01, IH-03, IH-04, IH-05) | Démonstration | FD001, moteur 1, « Lecture », attendre la fin, « Révéler la vraie RUL » | Lecture jusqu'au dernier vol puis arrêt ; vraie RUL = `data/RUL_FD001.txt` | Lecture du vol 0 au vol 31, arrêt seul ; vraie RUL affichée 112 = ligne 1 du fichier ; XGBoost 119,6 [104 ; 136], LSTM 122,4, CNN 1D 116,7 ; courbe et intervalle affichés | **OK** | Agent, 2026-12-09 |
| VER-02 (ex V-03c) | Preuve anti-triche dans le navigateur (EX-14, EX-15) | Démonstration | Moteur 34, pause au vol 41, « Saboter les vols futurs » | Tableau des prédictions identiques | **Exception affichée à l'écran** : `TypeError: plotly_chart() got an unexpected keyword argument 'alt'` (environnement B, Streamlit 1.64.0). Streamlit 1.66.1 (environnement A) accepte l'argument : le défaut vient d'un environnement non conforme au fichier figé (ANO-06). Aucun test automatique ne clique sur ce bouton | **KO** (environnement B) | Agent, 2026-12-09 |
| VER-03 (ex V-03d) | Les quatre autres pages s'ouvrent (IH-02, IH-08, IH-09) | Démonstration | Ouvrir « Comparer », « Explorer », « Expliquer », « Estimer » | Aucune exception, chiffres affichés | Les quatre s'ouvrent ; Comparer : LSTM 11,16, XGBoost 12,73 ; Explorer : 6 capteurs retirés, RUL plafonnée à 125 ; Expliquer : 16 capteurs classés | **OK** | Agent, 2026-12-09 |
| VER-04 (ex V-07) | Le modèle bat la référence (SC-01, SC-02, EX-06, EX-07) | Test | `test_exigences.py::test_chiffres_de_test_versionnes_tiennent_les_seuils` ; page « Comparer » | RMSE < 18,91, score NASA < 1 082,6 | Réussi ; LSTM 11,16 < 18,91, score NASA 227 < 1 082,6 (affichés) | **OK** | Agent, 2026-12-09 |
| VER-05 (ex V-08) | Le système ne voit ni le futur ni le test (EX-10, EX-14, EX-15) | Test | `test_anti_triche.py`, tests EX-10 de `test_exigences.py` | Réussis | Réussis ; 6 cas sautés faute de prédictions précalculées sur ce poste ; preuve dans le navigateur : KO (VER-02, ANO-06) | **PARTIEL** | Agent, 2026-12-09 |
| VER-06 (ex V-09) | Alerte au bon moment (CO-29, IH-07) | Test + démonstration | `test_alertes.py` ; INT-01 | Les quatre cas autour du seuil sont justes | Réussis ; alerte observée dans le navigateur | **OK** | Agent, 2026-12-09 |
| VER-07 (ex V-10) | Entrée invalide refusée avec message (SE-03) | Test | `test_entrees_invalides.py` (30 tests, dont les 707 moteurs de test) | Réussis | Réussis | **OK** | Agent, 2026-12-09 |
| VER-08 (ex V-11) | Une panne de modèle ne fait pas planter (robustesse) | Test | `test_pannes.py` | Réussis | Réussis | **OK** | Agent, 2026-12-09 |
| VER-09 (ex V-12) | Réponse en moins de 200 ms (EX-23) | Analyse | `test_mesures.py` : non exécutable (ANO-01) ; durées affichées par la page | p95 ≤ 200 ms | Par prédiction, à l'écran : 25 à 75 ms de modèle + 56 à 72 ms de préparation (moteurs 1 et 34), sous 200 ms ; pas de mesure répétée sous Windows | **PARTIEL** | Agent, 2026-12-09 |
| VER-10 (ex V-16) | Chaque prédiction et alerte est tracée (SE-04, DO-05) | Test + démonstration | `test_journal.py` ; INT-01 | Réussis ; alerte retrouvée dans le journal | 2 échecs dus à ANO-06 ; alerte du moteur 34 trouvée dans `alertes_gmao.jsonl` | **OK** (fonction), **KO** (environnement B) | Agent, 2026-12-09 |
| VER-11 (ex V-17) | Non-régression (EX-17) | Test | intégration continue (Linux) ; cette campagne | Suite verte sur chaque plateforme | Linux vert d'après le 205 ; Windows absent de l'intégration continue ; suite en échec sous Windows (ANO-01 à ANO-05) | **PARTIEL** | Agent, 2026-12-09 |
| VER-12 (ex V-05) | Revue des 7 exigences vérifiées par « revue » (PA-02, DO-04, DO-06, CO-02, CO-30, EX-13, EX-21) | Inspection | Un membre qui n'a pas écrit le code relit avec une liste de points ; CO-02 : relire les figures de distribution de `notebooks/01_donnees.ipynb` | Verdict signé par exigence | Non fait | **NF** | À désigner |

---

## V : Validation

*A-t-on construit le bon produit pour l'utilisateur réel ?* Le besoin du cahier des charges : un responsable de maintenance doit savoir **quand intervenir sur un moteur** avant la panne.

Conditions communes : le testeur est un membre de l'équipe **qui n'a pas codé l'application**, dans le rôle d'un responsable de maintenance. Il ne reçoit aucune aide pendant le scénario ; un observateur note le temps, les hésitations et les questions posées. Environnement conforme au fichier figé (ANO-06 corrigée avant). Critère commun : le testeur atteint l'objectif seul, et sa réponse est juste.

| ID | Besoin utilisateur (exigences) | Scénario donné au testeur | Critère de réussite | Obtenu | Verdict | Testeur, date |
|---|---|---|---|---|---|---|
| VAL-01 | Décider d'une intervention (IH-04 à IH-07, CO-29) | « Voici deux moteurs de FD001 : le 1 et le 34. Lequel envoies-tu en maintenance, et pourquoi ? » | Moteur 34 désigné (vraie RUL 7, alerte) et moteur 1 laissé en service (vraie RUL 112), décision justifiée par la RUL ou l'alerte, en moins de 5 minutes | | **NF** | À désigner |
| VAL-02 | Comprendre la fiabilité d'une prédiction (IH-06, CO-28) | « L'écran dit entre X et Y. Qu'est-ce que ça veut dire pour toi ? Peux-tu attendre Y cycles ? » | Le testeur explique que la vraie RUL est probablement dans la fourchette, et qu'il faut se fier à la borne basse pour la sécurité | | **NF** | À désigner |
| VAL-03 | Comprendre pourquoi le modèle prédit cela (IH-08, CO-26) | « Pourquoi le modèle pense-t-il que ce moteur est usé ? » (page « Expliquer une prédiction ») | Le testeur cite les capteurs qui pèsent le plus, lus sur le graphique | | **NF** | À désigner |
| VAL-04 | Choisir le modèle à utiliser (IH-09, CO-24) | « Tu dois choisir un seul modèle pour ta flotte. Lequel, et pourquoi ? » (page « Comparer les modèles ») | Choix justifié par le RMSE, le score NASA ou les alertes manquées affichés | | **NF** | À désigner |
| VAL-05 | Estimer un moteur suivi depuis peu (mode « sans origine ») | « On vient de récupérer 31 vols d'un moteur dont on ignore l'âge. Que peux-tu en dire ? » (page « Estimer un nouveau moteur ») | Le testeur importe le fichier seul et comprend que l'estimation est « peu fiable » (moins de 54 vols) | | **NF** | À désigner |
| VAL-06 | Corriger seul une erreur de fichier (SE-03) | Lui donner un fichier enregistré par Excel en français (virgules décimales), puis un fichier avec une valeur absurde | Le testeur comprend le message et corrige le fichier sans aide | | **NF** | À désigner |

---

## Q : Qualification

*Le produit fonctionne-t-il dans les conditions réelles, et l'équipe l'accepte-t-elle ?*

Deux tests reprennent les leçons des cas étudiés à l'atelier IVVQ :
- **Test « Ariane 5 »** (QUA-03 à QUA-05) : un composant qui marche dans un contexte doit être re-testé dans le nouveau contexte. Nos modèles marchaient sur Mac et Linux ; sous Windows, les modèles XGBoost « sans origine » ne se relisent pas (ANO-02).
- **Test « 737 MAX / MCAS »** (QUA-07) : combiner une panne de capteur avec une situation réelle critique.

| ID | Objectif (exigences) | Méthode | Étapes | Attendu | Obtenu | Verdict | Testeur, date |
|---|---|---|---|---|---|---|---|
| QUA-01 (ex V-01) | Un tiers installe le projet seul (EX-16, doc 313) | Démonstration | Un membre qui n'a pas codé suit le README et le kit 313 sur sa machine ; noter le temps et chaque blocage | Application lancée sans aide | Non fait : demande un humain | **NF** | À désigner |
| QUA-02 (ex V-02a) | Installation propre sous Windows (EX-16) | Test | Clone, environnement neuf, `pip install -r requirements-lock.txt` | Installation sans erreur | Code de sortie 0, 746 s (téléchargement compris) | **OK** | Agent, 2026-12-09 |
| QUA-03 (ex V-02b) | Test « Ariane » : la suite de tests démarre sous Windows (EX-17) | Test | `python -m pytest`, environnement A | 0 échec | **La collecte s'arrête** : `scripts/mesurer_performances.py` importe `resource`, module absent sous Windows ; 0 test exécuté (ANO-01) | **KO** | Agent, 2026-12-09 |
| QUA-04 (ex V-02c) | Test « Ariane » : suite sans le fichier bloquant (EX-17) | Test | `pytest --ignore=tests/test_mesures.py`, environnement A | 0 échec | 376 réussis, **17 échoués**, 100 sautés (modèles à arbres absents), 347 s. Causes : ANO-02 (9), ANO-03 (5), ANO-01 (1), ANO-04 (1), ANO-05 (1) | **KO** | Agent, 2026-12-09 |
| QUA-05 (ex V-13) | Test « Ariane » : mêmes résultats d'une machine à l'autre (EX-16) | Test | `test_reference_plateforme.py`, `test_evaluation_sous_jeu.py` | Réussis, chiffre de XGBoost contrôlé | Réussis ; XGBoost FD001 non contrôlé sous Windows (ANO-09) | **PARTIEL** | Agent, 2026-12-09 |
| QUA-06 (ex V-04) | Répétition générale de la démonstration et plan B (doc 314) | Démonstration | Sur le PC du 2026-12-17 : dérouler les scénarios du 314 devant l'équipe, chronométrés ; puis plan B : un modèle abîmé, l'API arrêtée, pas de réseau | Démo dans le temps, plan B fonctionnel | Non fait : demande l'équipe | **NF** | À désigner |
| QUA-07 | Test « MCAS » : panne de capteur sur un moteur proche de la panne (CO-29, EX-15) | Test | Moteur de FD001 dont la vraie RUL finale est sous le seuil (ex. moteur 34) ; figer un capteur influent 30 vols avant la fin (`src/robustesse.py`) ; lire jusqu'au dernier vol | L'alerte part quand même, ou, sinon, l'écart est mesuré et écrit comme limite | Non fait : `test_robustesse.py` mesure l'effet sur le RMSE, pas sur l'alerte | **NF** | À désigner |
| QUA-08 (ex V-06) | Procès-verbal de recette (acceptation) | Inspection | L'équipe prononce chaque verdict de la [matrice](matrice_conformite.md) et de ces fiches | Document signé | Non fait | **NF** | Équipe |

---

## Anomalies relevées

| ID | Gravité | Constat | Effet | Piste |
|---|---|---|---|---|
| ANO-01 | Bloquante (Windows) | `scripts/mesurer_performances.py` fait `import resource` (Unix seulement) | `python -m pytest` ne démarre pas sous Windows ; `test_exigences.py::test_chaque_test_cite_existe` échoue aussi (EX-23 cite des tests de ce fichier) | Importer `resource` seulement hors Windows |
| ANO-02 | Majeure | Les 4 fichiers `models/sans_origine/*__xgboost_sans_origine.joblib`, identiques à git, ne se relisent pas sous Windows : `XGBoostError input stream corrupted`, avec XGBoost 3.4.1 (version figée) | En mode sans origine, seul LightGBM répond (API et page « Estimer ») ; 9 tests échouent | Sauvegarder le modèle au format natif de XGBoost (`save_model`, JSON ou UBJ) plutôt que dans le `.joblib` ; à vérifier sur les trois plateformes |
| ANO-03 | Mineure (tests) | 5 tests créent un lien symbolique vers `models/04h` | `WinError 1314` sans le mode développeur de Windows | Copier le dossier, ou sauter le test sous Windows sans privilège |
| ANO-04 | Mineure | `core.autocrlf=true` convertit les sources Markdown en CRLF à l'extraction | `test_livrables.py::test_chaque_document_a_son_pdf_a_jour` voit le PDF 101 « périmé » alors que la source est inchangée (`i/lf w/crlf`) | `.gitattributes` (`*.md text eol=lf`) ou empreinte calculée après normalisation des fins de ligne |
| ANO-05 | Mineure | Le rapport de `test_remplacement.py` ne remplace pas les chemins Windows (`\`) | 1 test échoue | Normaliser les séparateurs avant remplacement |
| ANO-06 | Majeure pour la démo | Le `.venv` du poste ne suit pas `requirements-lock.txt` (Streamlit 1.64.0 contre 1.66.1) | Bouton « Saboter les vols futurs » en exception dans le navigateur ; 9 tests de l'application échouent sur la même ligne (`prediction_en_direct.py:636`) : la suite le détecte, elle n'avait pas été lancée sur ce poste | Réinstaller `pip install -r requirements-lock.txt` sur la machine de démonstration, puis relancer la suite avant la soutenance |
| ANO-07 | Mineure (Windows) | `verifier_api.py` supprime le journal alors que le serveur le tient ouvert | Code de sortie 1 après des vérifications réussies | Arrêter le serveur avant le nettoyage, ou `ignore_cleanup_errors=True` |
| ANO-08 | Mineure | `.claude/launch.json` annonce le port 5500, Streamlit écoute sur 8501 | Aperçu ouvert sur une page vide | Ajouter `--server.port 5500`, ou annoncer 8501 |
| ANO-09 | Mineure | Aucune référence XGBoost pour Windows/AMD64 dans `REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME` | Le chiffre de XGBoost FD001 n'est pas contrôlé sous Windows (test sauté) | Mesurer et ajouter la référence Windows (ADR-0011) |

Contre-vérification du 2026-12-09 (seconde session de l'agent) : ANO-01, ANO-02, ANO-04, ANO-06 et ANO-08 reproduites. Pour ANO-02, l'empreinte du fichier sur le disque est égale à celle de git (`7b2df28`) : le fichier n'est pas abîmé, c'est sa relecture par XGBoost sous Windows qui échoue ; cause exacte non établie.

Suites données le 2026-12-09, après la campagne :
- **ANO-01 corrigée** : `scripts/mesurer_performances.py` n'importe plus `resource` que s'il existe (mémoire maximale non mesurée, NaN, sous Windows). `tests/test_mesures.py` se collecte de nouveau sous Windows (37 tests). Le reste de ce script appelle encore `os.getloadavg` sans protection : la mesure de latence complète (`mesurer_performances.py`) reste réservée à Unix.
- **Suite automatique IVVQ** créée dans [`tests/ivvq/`](../../tests/ivvq/README.md) : 28 tests (89 cas), un fichier par lettre, avec l'audit des 27 fichiers de tests existants. Elle complète ces fiches manuelles sans les remplacer. Sur ce poste : 81 réussis, 6 échecs attendus documentés, 2 échecs (QUA-A03 : 7 écarts d'environnement, dont `torch` 2.14.0 au lieu de 2.15.0, ce qui élargit ANO-06 ; QUA-A04 : latence mesurée pendant un calcul lourd, à refaire).
- **ANO-06 corrigée sur ce poste** : `scripts/preparer_demo.py` relancé (code de sortie 0 ; réseaux identiques au calcul de nuit, direct = précalculé à 1,4e-14 près ; ces fichiers ont été produits AVANT la réinstallation, avec `torch` 2.14.0), puis `pip install -r requirements-lock.txt` dans le `.venv`. Suite IVVQ relancée : 83 réussis, 6 échecs attendus, 0 échec ; latence au repos sous 200 ms pour les 6 modèles (LSTM retenu : 169 ms au 95e centile). VER-02 (bouton « Saboter les vols futurs ») reste à refaire dans le navigateur.
- **Suite complète après réinstallation** (`pytest tests`, hors `tests/ivvq`, 24 min 41 s) : 507 réussis, 19 échoués, 4 sautés. Causes, d'après les messages d'erreur : ANO-02 (9), ANO-03 (5), ANO-04 (1), ANO-05 (1), un dossier temporaire encore tenu par le serveur à la suppression, même mécanisme qu'ANO-07 (1), et **2 dus à une nouvelle anomalie, ANO-10**. Plus aucun échec dû à ANO-06.
- **ANO-10, majeure pour la démonstration, corrigée** : `scripts/rejouer_pour_le_jury.py` appelait `os.getloadavg`, qui n'existe pas sous Windows, et s'arrêtait à la fin de sa partie sur la latence. Le défaut était caché par ANO-01 (les tests de `test_mesures.py` ne se collectaient pas). Correction : la charge de la machine est affichée « non disponible » sous Windows. Le rejeu réel va au bout sous Windows : code 0, « Aucun écart », LSTM 11,16 / 227,2, identique au rapport ; XGBoost 12,73 / 223,5, sans verdict (ANO-09) ; latence au 95e centile 112 ms (LSTM) et 73 ms (XGBoost), objectif tenu ; cohérence avec l'archive « hors plage » (ce poste est 7 à 10 fois plus lent que le Mac de l'archive, ce qui n'est pas un écart à l'objectif) ; durée 61 s contre 8 s sur le Mac. `scripts/mesurer_performances.py` et `scripts/essayer_remplacement.py` appellent encore `os.getloadavg` sans protection : ce sont des outils de mesure, hors démonstration, qui restent réservés à Unix.

## Suite complète sur le poste de l'équipe

Environnement B, `pytest --ignore=tests/test_mesures.py` : **455 réussis, 27 échoués, 11 sautés**, 1 419 s. Répartition des échecs d'après les messages d'erreur : ANO-06 (9), ANO-02 (9), ANO-03 (5), ANO-01 (1), ANO-04 (1), ANO-05 (1), artefacts de FD003 incomplets sur ce poste (1). Aucun échec ne met en cause un calcul de RUL ou une métrique.

## Ce qui reste à faire par l'équipe

1. Corriger ANO-01 et ANO-02 (les deux défauts qui touchent le produit sous Windows), puis relancer QUA-03 et QUA-04.
2. Réinstaller l'environnement figé sur la machine de démonstration (ANO-06) et relancer `python -m pytest` avant le 2026-12-17, puis refaire VER-02.
3. Faire les 6 fiches de Validation (VAL-01 à VAL-06) avec un membre qui n'a pas codé l'application.
4. Faire QUA-01 (un tiers installe), QUA-06 (répétition et plan B), QUA-07 (test « MCAS »), VER-12 (revue) et QUA-08 (procès-verbal signé).
5. Redémarrer Docker Desktop et faire INT-04.
