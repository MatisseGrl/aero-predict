# État du projet — Aero Predict

Mis à jour après chaque changement significatif. Sert de point d'entrée pour savoir où en est le projet collectivement et ce qui vient de se passer — lu automatiquement en début de session par les assistants IA (voir [`AGENTS.md`](../AGENTS.md), section "Suivi de l'avancement et des décisions"). Pour le détail de qui a poussé quel commit, `git log` / l'historique GitHub font déjà foi ; ce fichier donne le contexte que le git log ne donne pas (pourquoi, quel impact). Les décisions structurantes (pas le travail courant) vivent dans [`docs/decisions/`](decisions/), jamais réécrites une fois actées.

Écriture factuelle uniquement — pas d'opinion non étayée, pas de réécriture silencieuse d'une entrée déjà publiée (voir [`AGENTS.md`](../AGENTS.md), section "Ton d'écriture").

## Phase actuelle

**Phases 1 à 4 terminées** (Phase 4 validée par Matisse le 2026-11-07, voir l'entrée « Phase 4 marquée terminée »). Le tableau de bord Streamlit (`app/`) existe depuis le 2026-11-05. L'influence des capteurs et l'intervalle autour de la RUL (Phase 5) sont livrés depuis le 2026-12-08, avec des limites écrites, et pas encore validés par l'équipe. Phase 6 (bonus), en partie depuis le 2026-12-09 : une API FastAPI (`api/`), une image Docker construite et interrogée par l'intégration continue, et un modèle « sans origine » pour un moteur dont on ne connaît pas le premier vol ([ADR-0012](decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), proposée). Depuis le 2026-12-09 aussi : une base SQLite ([ADR-0014](decisions/0014-base-sqlite-modele-entite-relation.md)) et une interface web servie par l'API (`api/interface/`). **En ligne depuis le 2026-12-10** : interface sur Vercel (<https://aero-predict-blush.vercel.app>), API sur Azure Container Apps ([`docs/deploiement.md`](deploiement.md)). Authentification des utilisateurs et MLflow ne sont pas réalisés.

**En cours : préparation de la soutenance finale du 2026-12-17** (démonstration, qualification, transmission), sur la branche `claude/aero-predict-review-docs-8e04a7` ([PR 15](https://github.com/MatisseGrl/aero-predict/pull/15)), non relue et non fusionnée dans `main` à ce jour : la branche `main` du dépôt montre encore l'état du 2026-11-08.

## Dernière modification

### 2026-12-15 — Parcours de présentation refait pour la soutenance du 17/12

- **Qui** : Benjamin, avec Codex (refonte) puis Claude Code (corrections), à partir du retour du passage blanc du 14/12 et de la grille officielle C01–C17.
- **Parcours** : 18 pages dans l’ordre de la soutenance (rappel, démonstration, preuves, transmission). Nouvelles pages `parcours`, `engagements`, `architecture`, `technique/indicateurs`, `transmission` ; `technique/limites` rétablie ; `capteurs` et `sources` hors parcours. Les flèches changent de page même après un clic sur un bouton ; les onglets reviennent à leur état initial à chaque visite. Six accès directs à l’espace client dans le sommaire.
- **Contenu** : chiffres alignés sur la matrice déposée le 11/12 (62/80, 50/58 indispensables, 864/866 tests) ; colonne « Preuve » pour les 54 services ; rôles de la soutenance 1 sur la page Équipe et usage d’un assistant IA déclaré ; paysage concurrentiel et coût d’immobilisation tirés de l’étude R&D ; intervalles à 95 % sur les résultats ; colonne « Ne mesure pas » et explication du rappel des alertes ; écarts au protocole (EX-03, EX-09, EX-10) et seuil de 30 vols déclarés ; prérequis de transmission. L’avion de la démo publique devient F-SKYD (F-SKYA reste celui de l’espace client, avec un autre moteur).
- **Dépôt** : `plateforme/README.md` gagne les prérequis et une section « Reprendre la plateforme » (limites, précautions, évolutions par priorité). Bandeau en tête de `docs/recette/matrice_conformite.md` : remplacée par le 310 (à reporter dans `exigences.csv` avant la prochaine régénération).
- **Vérifications** : `node build.cjs` et syntaxe JavaScript ; 86 tests de `plateforme/tests` réussis ; parcours complet aux flèches dans un navigateur en 1280 × 720 et 1440 × 900, démos AeroLease (98/101, 4,53 M€) et SkyWay (18,3/20, six capteurs) sans erreur console ; l’API en ligne calcule déjà les démos du nouveau site. Suite complète locale du 15/12 : 945 réussis, 2 échecs attendus, 5 échecs dus uniquement à des copies iCloud non versionnées (« fichier 2.py ») et à des `.DS_Store` du dossier de travail ; intégration continue du 14/12 sur main : 867 réussis, aucun échec.
- **Allègement (16/12)** : environ 30 % de texte visible en moins ; dates, décisions et précautions dites à l’oral (script). L’architecture devient un schéma SVG en deux chaînes (icône et statut par composant, protocoles sur les flèches, poids chargés au premier calcul, vols rejoués préenregistrés). Toutes les pages tiennent en 1280 × 720 ; 86 tests de plateforme réussis.
- **Démonstrations (16/12)** : AeroLease compare deux moteurs en % de vie restante et en valeur marchande (A 6 %, 3,05 M€ ; B 38 %, 4,53 M€ ; écart 1,48 M€). AeroLease et SkyWay montrent « Ce qui se passe derrière » : chaque étape du calcul avec ses valeurs réelles (relevés, préparation, 5 LSTM, moyenne, règle, explication). Noms des présentateurs retirés du site, sauf la page Équipe. Recette navigateur et 86 tests de plateforme réussis.
- **Pages techniques (16/12)** : la course des 7 modèles montre la vraie durée NASA (moteur de test 103 du Dataset 4 : 9 + 145 − vol) ; la page Tests dit ce que vérifient les 866 tests (6 familles), explique les 2 échecs attendus et la mesure refaite en 4 étapes ; la page Limites remplace les codes EX par des phrases et ajoute les deux décisions prises après le calcul (XGBoost FD001 à +0,229, départage des ensembles FD001), écrites dans les 205 et 206. Latence : 200 ms (204, 311) et 500 ms (310), les deux tenues. Convention de langue écrite dans CONTRIBUTING ; README racine et README de la plateforme mis à jour (étape 0, périmètre livré, rectificatif du 313, espace disque).
- **Mode présentation (16/12, après-midi)** : « Découvrir » lance un mode diaporama (`plateforme/web/present.js`) : sommaire des 8 parties fixe à gauche, chaque clic ou → révèle l’information suivante puis passe à la page suivante, ← revient, Échap quitte ; le site normal est inchangé (recette navigateur et 86 tests réussis). Autres changements du jour : page des engagements retirée du parcours (bilan dit à l’oral, détail dans le 310), page Tests réduite aux familles de tests et à la campagne IVVQ (116 cas, 114 réussis), vue SHAP limitée aux capteurs de plus de 10 vols, onglets Modèles redessinés (machine learning et deep learning), bascule vers un capteur constant (S01) sur la page Signaux.
- **Architecture et démo (16/12, soir)** : sous l’API, la base SQLite et la sauvegarde Azure Blob, une bulle dit leur rôle, d’après `server/main.py`, `server/schema.sql` et `server/blob.py` ; en mode présentation, chaque bulle a son clic, après la phase 2 et avant la légende. Page Démo : SkyWay passe à gauche et devient le use case 1, AeroLease le use case 2 ; ordre des pages et liens précédent / suivant alignés (démo, SkyWay, AeroLease, indicateurs).
- **Optuna à l’écran (16/12, soir)** : sous la figure du deep learning, une ligne « Optimisation des hyperparamètres → Optuna », révélée au clic qui suit « 5 LSTM » en mode présentation. Chiffre d’appui pour l’oral, tiré de `docs/04_evaluation.md` : RMSE de validation du LSTM de FD001 de 9,33 à 7,85, réglage retenu.
- **Course des 7 modèles (16/12, soir)** : le moteur de test 103 du Dataset 4 est remplacé par le moteur de test 42 du Dataset 1, vols 117 à 137, à la demande de Benjamin, pour montrer l’apport de l’ensemble et du deep learning. Écart absolu moyen sur ces 21 vols, tiré des prédictions versionnées : 5 LSTM 1,7 vol, CNN 1D 2,7, LSTM seul 3,4, Random Forest 7,1, XGBoost 7,6, LightGBM 9,1, référence naïve 47,8. Exemple choisi parmi 100 moteurs pour illustrer : il n’est pas représentatif (RMSE de test du Dataset 1 : 11,16 pour les 5 LSTM, 11,46 pour un LSTM, 12,78 pour XGBoost) ; la légende le dit.
- **Ordre de présentation (16/12, fin d’après-midi)** : ordre repris de la répétition enregistrée ; l’architecture revient quatre fois et se complète à chaque passage (données NASA ; nettoyer, normaliser, lisser ; comparer ; retenir, enregistrer et chaîne de démonstration) ; la valeur passe juste avant AeroLease ; les indicateurs suivent les résultats. Sommaire escamotable au survol du bord gauche. Limites et transmission sorties du parcours, en attente de confirmation de l’équipe.
- **Reste** : chaque membre confirme son rôle ; prise en main par un membre sur un Mac neuf ; mise en ligne de l’interface sur l’adresse publique (une adresse d’aperçu reçoit « Origine refusée »).

### 2026-12-14 — Capacité restante : plus de remontée au raccord

- **Qui** : Benjamin (avec Claude Code).
- **Quoi** : sur la fiche du moteur SW-002 en ligne, la capacité descendait à 22 % puis remontait à 33 % sans révision. Cause : après l'historique NASA, les relevés viennent d'un autre moteur (donneur) dont les niveaux de capteurs diffèrent ; la fenêtre de 30 vols des LSTM mélangeait les deux moteurs.
  - Raccord : donneur et position choisis par ressemblance des 30 derniers relevés (parmi les donneurs dont la durée restante est proche de l'estimation des modèles), relevés décalés capteur par capteur pour prolonger les niveaux du moteur, donneurs qui font remonter seuls l'estimation de plus de 12 vols écartés (`server/apmodel/donneurs_remontee.json`). La vraie RUL NASA n'est plus utilisée (`rul_test.json` supprimé).
  - Affichage : la capacité, l'état et la valeur utilisent le minimum courant des estimations depuis la dernière révision (la capacité ne remonte qu'après une révision) ; l'estimation brute des 5 LSTM reste tracée en gris ; zone plafonnée en un seul bloc.
  - « Remplir avec un exemple » (saisie manuelle) : 200 vols d'un moteur NASA du modèle, arrêtés 15 vols avant sa fin de vie (12 vols avant).
- **Impact** : remontée maximale de l'estimation brute sans révision sur les 8 moteurs de démo : 25,9 vols avant, 5,1 après (script de mesure hors dépôt). Les moteurs déjà volés dans une base existante gardent leurs anciens relevés jusqu'à leur remise à zéro. 86 tests de la plateforme, `tests/test_anti_triche.py` (34) et les parcours `qa-ui` passent en local.

### 2026-12-14 — Plateforme : page « Tests » (bilan IVVQ) à la place de « Limites » et « SHAP » (Matisse)

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-12-14
- **Quoi** : dans la Solution technique de la [plateforme](../plateforme/README.md), les pages « Limites » et « SHAP » sont retirées et remplacées par une page « Tests » : le bilan de la recette IVVQ. Quatre tuiles (Intégration, Vérification, Validation, Qualification) s'allument une par une, une phrase de synthèse, puis les chiffres de la campagne du 2026-12-09 ([`docs/recette/ivvq/`](recette/ivvq/README.md)) : 104 cas automatiques, 102 réussis, 2 échecs attendus. Onglets, sommaire, ordre des pages au clavier, lien de la page Sources et `plateforme/qa/navigateur.py` mis à jour.
- **Pourquoi** : préparation de la soutenance ; demande de Matisse. Une version avec une étape animée par lettre existe sur la branche locale `phase-06/page-tests`, non publiée.
- **Impact** : la page publique n'affiche plus le plafond de 125 vols, la part médiane de la vie au plafond, ni le détail SHAP ; ces limites restent écrites dans `docs/`. La phrase de synthèse ne cite pas les 2 échecs attendus (VAL-A02 sur FD004 et VAL-A04, d'après `docs/recette/ivvq/README.md`) : seul leur nombre est affiché. Les chiffres ne sont pas relancés.

### 2026-12-14 — Application SaaS centrée sur les moteurs

- **Qui** : Benjamin (avec Claude Code). La landing page reste à Mathis, sur sa propre branche.
- **Quoi** : refonte de l’espace entreprise de la [plateforme](../plateforme/README.md) (onglets à gauche), décidée en réunion le 2026-12-13 : l’application ne gère plus que les moteurs d’une compagnie et leur évolution dans le temps.
  - Onglets retirés : « Avant le vol », « Vols » (planning) et « Pièces ». Les anciennes adresses mènent à la Vue d’ensemble.
  - Relevés capteurs : chaque moteur suit maintenant la trajectoire d’un seul moteur d’entraînement NASA du même sous-jeu (le plus proche de son historique), relevé après relevé, et chaque relevé passe par les cinq LSTM. L’ancien générateur tirait chaque vol parmi tous les moteurs encore en vie au même âge, ce qui faisait remonter l’estimation (SW-103 : 7,6 → 118 vols restants en 30 vols simulés).
  - Révision manuelle (« Envoyer en révision ») : le moteur repart d’un début de trajectoire saine, la courbe marque la révision. Sans révision, un moteur en fin de trajectoire est immobilisé avec son avion.
  - Horloge de flotte : choix du jour, jour suivant, lecture continue et retour à une date antérieure (`/api/fleet/advance`, `/api/fleet/rewind`). Le rejeu après un retour redonne les mêmes valeurs.
  - Capacité restante affichée en pourcentage : r / (r + n), n = vols depuis la dernière révision ; « ≥ X % » au plafond de 125 vols. Le seuil d’alerte reste 30 vols restants.
  - Prix catalogue repris des valeurs centrales de l’étude R&D de Cédric (2026-12-13), en euros sans conversion depuis le dollar : GEnx-1B 35 M€, LEAP-1A 14 M€, LEAP-1B 14 M€ (hypothèse), CFM56-5B et CFM56-7B 5 M€. Chaque moteur est valorisé sur le prix de son modèle.
  - Vue d’ensemble : globe Three.js (`plateforme/web/engine/globe.js`), une route fixe Paris ⇄ destination par avion, vols seulement pendant la lecture, panneau « Ma flotte ».
  - Ajout de moteur : catalogue par modèle (référence et numéro de série générés), moteur déjà en service par un curseur de vols, import CSV, saisie manuelle des mesures (`/api/engines/measures`).
- **Pourquoi** : rendre la démo défendable devant le jury (soutenance du 2026-12-17) : moins de fonctions, toutes fondées sur les modèles du projet.
- **Impact** :
  - Tests : 75 tests de la plateforme et `tests/test_anti_triche.py` (34) passent en local, ainsi que les parcours navigateur `qa-ui.py` (public et privé) et `qa-ui-mobile.py`.
  - Schéma : deux tables ajoutées (`revisions`, `flight_days`). La migration du blob Azure est additive mais à sens unique : l’image précédente refuse la base migrée (procédure de sauvegarde et de retour arrière dans le [guide de déploiement](../plateforme/deploiement/README.md)).
  - Limites connues : les donneurs sont des moteurs d’entraînement des LSTM, donc les estimations de la démo sont plus précises que sur un moteur inconnu (les scores à citer restent ceux du jeu de test) ; la fin de vie des moteurs de démo suit leur vraie RUL NASA (`server/apmodel/rul_test.json`, jamais donnée aux modèles) ; les comptes de démonstration sont partagés par tous les visiteurs ; la landing contient encore des liens et des prix de l’ancienne version.

### 2026-12-13 — Plateforme : pages publiques refaites pour la soutenance (Matisse)

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-12-13
- **Quoi** : pages publiques de la [plateforme](../plateforme/README.md) (`plateforme/web/public.html`, `public.css`, `actions.js`, `index.html` reconstruit par `node build.cjs`), sur la branche `phase-06/plateforme-aero-predict`.
  - Accueil : titre « Prédire l’usure. », accroche « Ni trop tôt, ni trop tard. ». Page « Cas d’usage » supprimée (doublon de « Démo »).
  - Prix fondés sur l’étude R&D de Cédric Morciano (13/12/2026, p. 9) : CFM56-5B d’occasion entre 3 M$ (bas) et 8 M$ (haut), 5 M$ au centre, convertis au cours BCE du 11/12/2026 (1 € = 1,0820 $) : 2,77 / 4,62 / 7,39 M€. Prix = prix bas + durée de vie restante prédite × (prix haut − prix bas). Remplace la règle précédente (5 M€ × part de vie restante), qui ne reposait sur aucune source. Pages R&D › Marché, Solution technique › Résultats et Sources mises à jour.
  - Use case 1, « Estimation de la valeur moteur » : moteur A = test n° 82 de FD001 (162 vols), moteur B = test n° 232 de FD002 (159 vols), pour montrer deux régimes de fonctionnement. Écart de prix 1,48 M€ (3,05 contre 4,53 M€), prix d’un vol restant 293 400 € contre 46 300 €. Détail : vols restants prédits 10 et 98 contre 9 et 101 réels (`data/RUL_FD00X.txt`, que le serveur ne lit pas). Le moteur B remplace aussi le test n° 57 de FD001 dans le portefeuille AeroLease de l’espace client.
  - Use case 2, « Alerte maintenance » : test n° 100 de FD001 rejoué vol par vol (198 vols) ; alerte sous 30 vols au vol 188 ; au dernier vol, 18,3 vols prédits (5 LSTM) contre 20 réels. Page suivante : SHAP en cascade (XGBoost, 86,8 → 19,2 vols) ; plus de 10 vols retirés = « à remplacer tout de suite » (S09, S11, S14), de 5 à 10 = « à contrôler » (S15, S04, S20).
  - Solution technique › Données : régimes exprimés en % des relevés (fichiers d’entraînement NASA) et encadré sur les moteurs A et B.
  - API : `/api/demo/{clé}/predict` renvoie aussi la courbe vol par vol, les contributions SHAP du dernier vol, le point de départ et l’estimation XGBoost ; clés acceptées : 4-103, 4-55, 1-82, 2-232, 1-100.
  - Le mot « RUL » ne figure plus dans les pages ni les scripts de la plateforme (« durée de vie restante »).
- **Pourquoi** : préparation de la soutenance finale du 2026-12-17 ; prix et marché alignés sur la recherche de Cédric.
- **Vérification** : les 54 tests de `plateforme/tests` passent ; démos vérifiées dans un navigateur sur le serveur local. `plateforme/qa/navigateur.py` est mis à jour mais n’a pas été lancé.
- **Limites** :
  - Le seuil de 10 vols et le libellé « à remplacer tout de suite » sont une convention d’équipe, sans justification écrite ; SHAP indique ce qui pèse sur l’estimation, pas la panne d’un capteur, ce que dit la note de la même page.
  - Les trois prix de l’étude sont des hypothèses, pas des cotations ; le cours de change est figé au 11/12/2026.
  - L’espace client garde l’ancienne règle de prix (en euros, proportionnelle à la part de vie) et affecte toujours le test n° 103 de FD004 au F-SKYA : il ne montre pas les mêmes chiffres que les démos.
  - Le moteur B a 159 vols, pas 160 : aucun moteur de FD002 ou FD004 à 160 vols ne donnait une erreur aussi faible (−0,7 point).
  - Aucun membre de l’équipe n’a relu ces pages.

### 2026-12-13 — Plateforme web V4

Benjamin a regroupé les sources de la [plateforme](../plateforme/README.md) dans un dossier autonome pour que l’équipe puisse modifier le site publié, l’API FastAPI, les modèles 3D et les tests. Les notebooks, les scripts d’entraînement et le prototype Streamlit restent en place. Cette livraison ne clôture pas à elle seule une phase du projet.

La prévision utilise les cinq LSTM du jeu sélectionné. Les contributions SHAP décrivent XGBoost. La version Azure enregistre les données des comptes dans SQLite et synchronise les écritures avec un blob privé. Les comptes et les fichiers importés sont absents du dépôt.

Les 54 tests de la plateforme passent en local. Pendant la recette du déploiement, les données, une session privée et le fichier de 574 relevés ont été retrouvés après arrêt et redémarrage du service Azure. Les [instructions de recette](../plateforme/deploiement/README.md) permettent à l’équipe de reproduire ces contrôles.

### 2026-12-10 — Refonte de l'interface, base SQLite, mise en ligne

- **Qui** : Benjamin (avec Claude Code ; code écrit par des agents Sonnet, relu par des agents Opus, plan et vérifications par la session principale)
- **Date** : 2026-12-10
- **Quoi** : refonte de l'interface web, base SQLite utilisée par la page, mise en ligne ([PR 30](https://github.com/MatisseGrl/aero-predict/pull/30), commit `206e2c8` puis documents).
  - Interface (`api/interface/`) : nouveau design (bandeau, six onglets, ruban gradué de 0 à 125 cycles, thème clair, polices du système, aucune ressource externe) ; accueil « Tester un moteur au hasard » (tirage parmi les 4 sous-jeux, rejeu automatique) ou dépôt d'un fichier ; le rejeu envoie « suivi », donc moteur, lectures, prédictions et alertes sont enregistrés en base (case décochée par défaut pour un fichier déposé) ; onglet « Banc d'essai » (un moteur de test tiré au hasard dans chacun des 4 sous-jeux, tous les modèles, vraie RUL) ; onglet « Historique » (moteurs enregistrés, détail par cycle et par modèle) ; onglet « Modèles » (RMSE de test par modèle et par sous-jeu). Mesuré dans Chrome : aucun débordement horizontal à 375 et 1440 px sur les six onglets.
  - API : `GET /historique` (liste paginée des moteurs enregistrés, lecture seule). XGBoost, LightGBM et la référence naïve « origine connue » sont versionnés (12 fichiers, 1,4 Mo) et servis par l'image, avec une copie de secours du choix des variables (`models/origine_connue/`) ; le Random Forest (241 Mo) reste hors dépôt et hors image. Écart maximal entre la production et le Mac sur 4 moteurs : 7,5e-6 cycle.
  - Tests : 852 réussis et 2 échecs attendus en local (macOS) ; intégration continue de la PR 30 verte sous Linux (tests, rejeu FD001, image).
  - Relecture par trois agents indépendants (API et base, JavaScript et accessibilité, vérité des textes affichés) : 31 constats, dont 3 bloquants (un test qui aurait échoué sous Linux, « fourchette probable » plus favorable que la mesure, une explication du plafond de 125 cycles souvent fausse dans le banc d'essai), tous corrigés ou rejetés avec preuve ; un contrôle final n'a laissé que 4 défauts mineurs, dont 3 corrigés.
  - Mise en ligne : interface sur Vercel (<https://aero-predict-blush.vercel.app>), API sur Azure Container Apps (`spaincentral`, une réplique). `scripts/verifier_api.py --securite` passe sur les adresses publiques ; parcours rejoué dans un navigateur. Détail et obstacles (construction dans Azure refusée à l'abonnement étudiant, mode « Express ») : [`docs/deploiement.md`](deploiement.md).
- **Pourquoi** : demande de Benjamin du 2026-12-10 : une application simple pour une entreprise qui veut évaluer son moteur, un meilleur design, les modèles de deep learning et de machine learning, un test sur les 4 sous-jeux, et une mise en production avec l'API et la base SQLite.
- **Impact** : la réplique Azure et le registre consomment le crédit étudiant tant qu'ils existent (à supprimer après la soutenance). La base en ligne est vidée à chaque redémarrage. Restent ouverts : après un conflit (409) dans le banc d'essai, pas de lien vers le moteur déjà en base ; la plateforme d'entraînement n'est pas écrite dans les `.joblib` versionnés ; le script de déploiement entier n'a pas été relancé dans sa forme finale ; le libellé « modèle retenu » n'est acté que sur FD001 et FD002 (la page le dit) ; aucun membre de l'équipe n'a relu cette PR ; la Phase 6 n'est pas validée et `docs/06_plateforme_mlops.md` n'existe pas.

### 2026-12-09 — Finale, lot 13 : protocole complété pour l'ensemble de 5 LSTM

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-12-09
- **Quoi** : treizième lot (commits `15c7df1` à `27eebae`, puis documents) : deux étapes du protocole ajoutées pour le modèle retenu, l'ensemble de 5 LSTM.
  - [`scripts/completer_protocole_reseaux.py`](../scripts/completer_protocole_reseaux.py), [résultats](resultats/protocole_reseaux/README.md) calculés sur le commit `b48af1d` (arbre propre), sur un découpage neuf (graine 2000 : ni la recherche Optuna, graine 42, ni les confirmations, 1000 à 1002) : prédictions hors pli des 5 graines ; classification N = 15, 30, 50 avec seuil choisi en validation (N = 30 : 29,8 / 31,0 / 30,3 / 33,5 de FD001 à FD004), test en rapport seulement (rappel au test 1,000 / 1,000 / 0,950 / 0,962) ; courbe d'apprentissage (baisse du RMSE de validation entre 3/4 et tous les moteurs : −0,351 / +0,666 / +0,588 / +0,183, une graine de réseau).
  - Biais de sélection mesuré sur FD001 : sur les plis du choix Optuna, la graine 42 du réseau donne 7,4976 (7,4895 archivé) contre 8,25 à 8,51 pour les quatre autres ; sur le découpage neuf, 8,16.
  - EX-13 (courbe d'apprentissage pour chaque famille) satisfaite, liée à un test de l'archive. [Matrice](recette/matrice_conformite.md) au commit `22ee9cd` : 536 tests réussis ; 57 satisfaites, 16 partiellement, 6 non satisfaites, 1 non testée.
  - Restent non faits : CNN 1D, classifieur dédié, stabilité du seuil sur d'autres découpages, score NASA de validation ; les seuils choisis en validation ne sont adoptés par aucune décision. Le modèle n'est donc toujours pas « évalué » au sens de la règle 11.
  - Documents remis à jour (livrables, README, `docs/04_evaluation.md`, `AGENTS.md`), relus par lot puis contrôle croisé. Fusion de la PR 16 de Matisse (`docs/05_explicabilite_dashboard.md`) dans la branche.
- **Pourquoi** : règle 11 d'`AGENTS.md` ; limite écrite à la Phase 4 (« courbe d'apprentissage et classification non démontrées pour les réseaux »).
- **Impact** : décision d'équipe à prendre sur l'adoption des seuils choisis en validation (le produit garde 30 cycles).

### 2026-12-09 — Documentation IVVQ rangée par lettre (Matisse)

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-12-09
- **Quoi** : documentation IVVQ réorganisée dans [`docs/recette/ivvq/`](recette/ivvq/README.md) : un index, un fichier par lettre (`1_integration.md`, `2_verification.md`, `3_validation.md`, `4_qualification.md` : tests automatiques et fiches de test, avec leur état), `anomalies.md` (10 anomalies et leur statut), `audit_tests.md` (les 27 fichiers de `tests/` par lettre) et `campagnes.md` (l'historique daté des lancements). `docs/recette/fiches_ivvq_2026-12-09.md`, cité par l'entrée précédente, est retiré : son contenu est réparti dans ces fichiers, et les verdicts de sa première campagne sont recopiés dans `campagnes.md`. `tests/ivvq/README.md` ne garde que le mode d'emploi du code. Les fiches tiennent compte de ce qui a changé depuis la première campagne : VER-09, VER-10, QUA-03 et QUA-07 passent à OK ; VER-02 reste KO, à rejouer dans le navigateur. Total des fiches : 13 OK, 4 partielles, 2 KO, 10 non faites.
- **Pourquoi** : un seul gros document mélangeait les quatre lettres, les anomalies et l'historique ; demande de Matisse.
- **Impact** : aucun changement de code ni de test, hors chemins dans les commentaires.

### 2026-12-09 — Suite de tests IVVQ et campagne Windows

- **Qui** : Matisse (avec Claude Code ; tests écrits par quatre sessions d'agent en parallèle, relus et lancés par une cinquième)
- **Date** : 2026-12-09
- **Quoi** : suite de tests IVVQ (Intégration, Vérification, Validation, Qualification) et première campagne de tests sous Windows.
  - [`tests/ivvq/`](../tests/ivvq/README.md) : 28 tests automatiques (89 cas), un fichier par lettre, et l'audit des 27 fichiers de `tests/` lettre par lettre. Avant cette suite, la Validation n'avait aucun test. Sur le poste Windows de l'équipe : 83 réussis, 6 échecs attendus (`xfail` strict, chiffre dans la raison), 0 échec. Échecs attendus : rappel des alertes du modèle retenu sur FD004 de 48/53 = 0,906, sous le 0,95 du protocole ; numéro de cycle 2e élément le plus influent de XGBoost sur FD001 ; 4 modèles XGBoost « sans origine » illisibles sous Windows (ANO-02).
  - Constats de validation : avec les modèles à intervalle calibré, décider sur la borne basse signale 159 moteurs proches de la panne sur 159 (4 sous-jeux). Test « MCAS » : moteur 34 de FD001, 1 puis 3 capteurs les plus influents figés 30 vols avant la fin, LSTM 6,0 → 8,0 → 12,1 cycles, toujours en alerte.
  - [`docs/recette/fiches_ivvq_2026-12-09.md`](recette/fiches_ivvq_2026-12-09.md) : 30 fiches classées par lettre, 10 anomalies. Les fiches manuelles (utilisateur qui n'a pas codé, installation par un tiers, répétition, procès-verbal) ne sont pas faites.
  - Code : `scripts/mesurer_performances.py` n'importe plus `resource` sans condition (ANO-01 : la suite de tests ne se collectait pas sous Windows) ; `scripts/rejouer_pour_le_jury.py` ne s'arrête plus sous Windows sur `os.getloadavg` (ANO-10, défaut caché par ANO-01). Rejeu réel sous Windows : code 0, LSTM 11,16 / 227,2, identique au rapport, 61 s.
  - Poste de l'équipe : `.venv` réinstallé depuis `requirements-lock.txt` (7 écarts avant, dont `torch` 2.14.0 au lieu de 2.15.0 et `streamlit` 1.64.0 au lieu de 1.66.1) ; `scripts/preparer_demo.py` relancé avant la réinstallation. Suite complète ensuite : 507 réussis, 19 échoués (17 dus aux anomalies Windows connues ANO-02 à ANO-07, 2 à ANO-10, corrigée depuis), 4 sautés. Latence au repos sous 200 ms au 95e centile pour les 6 modèles (LSTM 169 ms, Random Forest 193 ms).
- **Pourquoi** : le dossier de recette (documents 205, 310, 312, 314) doit couvrir les quatre lettres de l'IVVQ ; aucun essai sous Windows n'avait été fait (205).
- **Impact** : restent ouverts ANO-02 (format de sauvegarde de XGBoost, module de Benjamin), ANO-03 à ANO-05, ANO-07 et ANO-09 ; les fiches manuelles ; l'intégration continue ne tourne pas sous Windows. Aucun membre n'a relu la suite IVVQ.

### 2026-12-09 — Signaler le document de Phase 5 (README, AGENTS)

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-12-09
- **Quoi** : la [PR 16](https://github.com/MatisseGrl/aero-predict/pull/16) (`docs/05_explicabilite_dashboard.md`) est fusionnée par Matisse dans la branche de la PR 15 (commit `d122972`). Mises à jour qui en découlent :
  - `README.md` : ligne Phase 5 du tableau « Project status » et liste « Documentation » pointent vers le document, marqué « in progress ».
  - `AGENTS.md` : état de la Phase 5 (section « État actuel du projet ») et règle 4, à laquelle s'ajoute l'exception décidée le 2026-12-09, limitée à ce document. La règle elle-même n'est pas modifiée.
- **Pourquoi** : que les documents d'entrée (README, AGENTS) disent qu'un document de Phase 5 existe et qu'il décrit une phase non terminée.
- **Impact** : aucun changement de code. La Phase 5 reste non validée ; les 7 manques de la section 4 du document restent ouverts.

### 2026-12-09 — Document de la Phase 5, rédigé avant la fin de la phase

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-12-09
- **Quoi** : première version de [`docs/05_explicabilite_dashboard.md`](05_explicabilite_dashboard.md), document de la Phase 5, **rédigé avant la fin de la phase**, statut « en cours, non validée ».
  - Contenu : méthode et vérifications de l'explicabilité (contributions natives de XGBoost et LightGBM, `src/explicabilite.py`), les 5 pages de l'application, l'intervalle et sa couverture mesurée, la règle d'alerte et le journal ; chiffres repris des sources versionnées citées (lot 3 du 2026-12-08, `resultats/intervalles/README.md`), aucun recalcul.
  - Section 4 : 7 manques pour terminer la phase, dont l'absence d'explicabilité pour l'ensemble de 5 LSTM retenu, le paquet `shap` non utilisé (PA-02 partielle, ADR-0010 « Proposée »), le classement global des capteurs archivé dans aucun fichier versionné, l'enveloppe LSTM non calibrée (couverture de 19 à 48 %), le seuil d'alerte de 30 cycles non choisi.
- **Pourquoi** : décision de Matisse le 2026-12-09, en exception à la règle 4 d'`AGENTS.md` (pas de document de phase avant validation), pour avoir le document avant la soutenance du 2026-12-17 pendant que Benjamin termine la Phase 4 (`scripts/completer_protocole_reseaux.py`, commit `15c7df1`).
- **Impact** : le document décrit une phase non terminée ; il sera complété par des sections datées, pas réécrit. La règle 4 d'`AGENTS.md` n'est pas modifiée : l'exception vaut pour ce document seulement. Branche `phase-05/doc-explicabilite-dashboard`, créée depuis celle de la PR 15. Code de la Phase 5 non relu par l'équipe à cette date.

### 2026-12-09 — Finale, lot 12 : protocole du modèle sans origine étendu, latence de l'API, document de la Phase 4

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-12-09
- **Quoi** : douzième lot (commits `2457ce4` à `ee91f5e`, puis documents) : protocole du modèle sans origine étendu, latence HTTP de l'API, document de la Phase 4.
  - Modèle sans origine ([résultats](resultats/sans_origine/README.md), régénérés au commit `aa2e9b8`, arbre propre) : classifieur dédié (XGBClassifier, plis stratifiés par moteur, seuil choisi en validation) comparé à l'alerte dérivée de la RUL prédite ; courbes de validation selon la profondeur et le nombre d'arbres ; courbe d'apprentissage de LightGBM ; importance des variables (gain natif, permutation hors pli pour XGBoost) ; sept figures ([`figures/sans_origine/`](figures/sans_origine/)). Restent partiels : métriques d'entraînement réduites et pas de MAPE au test (§3), courbes de validation et permutation pour XGBoost seulement ; non faits : validation croisée imbriquée, réseau sans origine. Le modèle n'est donc toujours pas « évalué » au sens de la règle 11. Les arbres des 8 modèles sont identiques à ceux du lot 10 (vérifié arbre par arbre) ; seuls leur nom de réglages (« réglages Optuna ») et la provenance de l'archive (lue avant toute écriture) changent.
  - Latence HTTP de l'API ([mesures](resultats/mesures/README.md), `api_2026-12-09_0757.json`) : 240 appels par cas après 10 de chauffe, un client, réseau local, charge de la machine de 5,6 à 6,5. 95e centile : 68,4 ms pour `/predire` avec premier vol connu (moteur de 31 cycles), 48,5 ms sur le moteur le plus long (303 cycles), 11,3 et 18,8 ms en mode sans origine (les moteurs de FD001 sont aiguillés vers les modèles de FD003), 59,4 ms pour `/predire/fichier`, 35,5 ms pour `/sante`. Pour information face à EX-23 (200 ms, critère écrit pour un autre geste).
  - [`docs/04_evaluation.md`](04_evaluation.md) : document technique de la Phase 4, absent jusque-là alors que la phase est validée depuis le 2026-11-07 ; non relu par l'équipe. Il rend visibles deux faits relevés par une contre-relecture : sur FD001, la règle qui départage « 5 LSTM » et « 5 LSTM + 5 CNN 1D » a été écrite après la nuit de calcul (choix fondé sur la validation, qui écarte l'ensemble meilleur au test : 10,97 contre 11,16 ; sur FD002 le départage n'a pas servi) ; Random Forest et LightGBM ont été réglés par Optuna (40 essais) sans règle écrite ni confirmation, avec un code non versionné.
  - Méthode : chaque lot relu, puis contre-relu par un relecteur adverse chargé de prouver ou réfuter ; défauts corrigés (dont un bogue de reprise de `entrainer_sans_origine.py` et une mesure de latence limitée au moteur le plus court). Documents (13 livrables, README, `AGENTS.md`, `docs/deploiement.md`, retour d'expérience) remis à jour par lot, puis contrôle croisé (17 contradictions corrigées).
  - [Matrice](recette/matrice_conformite.md) au commit `6f02751` : 515 tests réussis ; 56 satisfaites, 17 partiellement, 6 non satisfaites, 1 non testée (inchangé). Intégration continue verte sur `2457ce4` et `ee91f5e`.
- **Pourquoi** : règle 11 d'`AGENTS.md` ; demande du second jury blanc (latence de l'API) ; étape 4 du déroulé obligatoire pour la Phase 4.
- **Impact** : le modèle retenu (ensemble de 5 LSTM) n'a toujours ni courbe d'apprentissage ni seuil d'alerte choisi en validation (EX-13 partielle) : c'est le prochain lot. Les décisions de l'équipe listées au lot 11 restent ouvertes.

### 2026-12-09 — Finale, lot 11 : documents à jour du lot 10, corrections

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-12-09
- **Quoi** : onzième lot : documents remis à jour après le lot 10, et corrections.
  - Les 13 documents de `docs/livrables/` (PDF régénérés dans leurs limites de pages), `README.md`, `docs/deploiement.md`, `docs/retour_experience.md`, la structure et l'état d'`AGENTS.md` et l'installation de `CONTRIBUTING.md` (`requirements-lock.txt`) citent maintenant les chiffres du lot 10 : W = 50 (40 pour FD003), seuil de 54 vols, écart au suivi tardif de 1,884. Ils intègrent aussi les corrections de documents du second jury blanc. Chaque lot a été relu par un agent, puis un contrôle croisé a relevé 18 contradictions, corrigées, et 10 manques, traités dans ce lot ou listés dans « Impact ». Aucune relecture humaine.
  - **Correction de l'entrée du lot 10 ci-dessous** : « protocole complet » y est faux. Quatre étapes du protocole restent partielles ou non faites pour le modèle sans origine : classification (§4), courbe de validation selon W seulement (§5), importance des variables (§7), figures (§9). Le modèle n'est donc pas « évalué » au sens de la règle 11. L'« Impact » du lot 10 (documents encore à W = 30) est traité par ce lot. Même correction dans un second complément de l'ADR-0012 (taille réelle des modèles, 12,8 Mo ; conséquence « en ligne » non réalisée ; surcoût du choix automatique du sous-jeu remesuré : + 0,18 à + 1,34 de RMSE).
  - `docs/exigences/exigences.csv` : CO-25 cite l'écart mesuré (1,15e-4 cycle, au lieu de 1e-4) ; SE-05 ne dit plus « ni API » ; l'action d'EX-21 ne renvoie plus à EX-20, satisfaite.
  - Code : le nom de la configuration d'un modèle sans origine dit maintenant « réglages Optuna » quand des réglages ont été adoptés (il disait « réglages finaux 04f » à côté d'hyperparamètres différents) ; test ajouté. Les modèles versionnés portent encore l'ancien nom jusqu'à leur prochaine régénération (leurs arbres sont identiques, vérifié arbre par arbre entre `c20998b` et `50cece8`).
- **Pourquoi** : documents déposés le 2026-12-11 ; règle 10 d'`AGENTS.md` (aucune réécriture silencieuse).
- **Impact** : restent à faire, hors équipe : compléter le protocole du modèle sans origine (§4, §5, §7, §9), mesurer la latence de l'API, écrire `docs/04_evaluation.md` (Phase 4 validée le 2026-11-07, document de phase absent). Restent à l'équipe : relecture et fusion de la PR 15, validation des ADR-0009 à 0012, arbitrage précision contre suivi court, choix de l'hébergement, documents 103 et 209.

### 2026-12-09 — Finale, lot 10 : protocole du modèle sans origine, suivi court, pannes signalées par l'API

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-12-09
- **Quoi** : dixième lot (commits `c20998b` à `935de3b`) : corrections de code relevées par un second jury blanc simulé par des agents (indépendant du premier, aucun critère au vert, détail hors dépôt).
  - Modèle sans origine, protocole complet ([résultats](resultats/sans_origine/README.md)) : courbe d'apprentissage, courbe de validation sur la fenêtre W (grille étendue de 10 à 50), diagnostic pli par pli, recherche Optuna en validation croisée (30 essais par modèle et par sous-jeu). Les règles, écrites avant les mesures, retiennent W = 50 (40 pour FD003) et les réglages Optuna pour les 8 modèles (gains de RMSE en validation croisée de 0,34 à 0,46 cycle) : les 8 modèles sont réentraînés. Test officiel, premier vol connu : RMSE de XGBoost sans origine 13,73 (FD001), 24,34 (FD002), 14,82 (FD003), 25,99 (FD004), contre 13,82, 25,88, 15,90 et 27,23 au lot 8. Diagnostic pli par pli : sur-apprentissage (rapport validation sur entraînement de 2,8 à 3,5 sur FD001), que le diagnostic global du lot 8 sous-estimait.
  - Coût de ce choix, mesuré : la fenêtre plus longue rend le modèle moins robuste à un suivi tardif. Écart de RMSE à moteurs constants entre K = 0 et K = 100 cycles retirés : au plus 1,884 cycle, contre 0,116 au lot 8 (et 21,63 pour les modèles actuels). La règle de choix de W ne visait que le RMSE ; l'arbitrage entre précision et suivi court est soumis à l'équipe (ADR-0012), il n'a pas été tranché après coup.
  - Suivi court, mesuré pour la première fois : en validation croisée sur FD001, avec les 10 derniers vols seulement, le rappel des alertes tombe à 19,8 % (88,5 % avec tout le suivi) et le RMSE à 26,8. Seuil de fiabilité choisi en validation croisée par une règle écrite avant la mesure : `NB_VOLS_MIN_FIABLE` = 54 vols (W + 4 pour FD002 et FD004 : au-delà, la prédiction ne dépend plus de la longueur du suivi). Sous ce seuil, l'API et la page « Estimer » marquent l'estimation « peu fiable ». Le balayage du test officiel est archivé (`test_suivi_court.csv`).
  - API et page « Estimer » : un avertissement par modèle indisponible (raison sans chemin de fichier), `/sante` « degrade » si un modèle présent est illisible, chargement journalisé en mode sans origine, champ « fiabilite » dans la réponse ; la page efface son résultat dès qu'un réglage change.
  - Rejeu pour le jury : échantillon de latence aligné sur l'archive (240 appels), plage de cohérence direct sur archive déclarée dans le code, charge de la machine affichée ; [durées](resultats/mesures/README.md) : 8,2 à 8,4 s sur FD001. Rapports générés sans chemin absolu, avec l'empreinte de chaque modèle.
  - SE-03 passe de satisfaite à partiellement satisfaite : deux sous-jeux à un régime de vol sont indiscernables, et sous 10 cycles le nombre de régimes n'est pas fiable. [Matrice](recette/matrice_conformite.md) au commit `935de3b` : 495 tests réussis ; 56 satisfaites, 17 partiellement, 6 non satisfaites, 1 non testée ; 70 % en strict sur le périmètre initial, 74 % hors bonus.
  - Tests : 495 réussis avec les modèles ; 391 réussis et 103 sautés sur une copie sans artefact. Intégration continue verte sur `c20998b`.
  - Le paragraphe « Phase actuelle » ci-dessus est mis à jour (API, image, modèle sans origine ; rien en ligne).
- **Pourquoi** : second jury blanc ; règle 11 d'AGENTS.md (protocole complet avant de dire un modèle « évalué ») ; cas le plus risqué du mode sans origine non mesuré.
- **Impact** : les documents de `docs/livrables/` citent encore les chiffres du lot 8 (W = 30) : à mettre à jour. Le mode sans origine reste proposé par défaut pour un fichier inconnu ; la décision appartient à l'équipe. Aucune relecture humaine ; ADR-0009 à 0012 « Proposée ».

### 2026-12-09 — Finale, lots 7 et 8 : essai de remplacement, API, modèle sans origine, conteneur

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-12-09
- **Quoi** : septième et huitième lots (commits `464fd11` à `a90d41f`). Le huitième répond à une demande de Benjamin du 2026-12-09 : une API en ligne, un produit fini, une meilleure présentation, et une estimation de la RUL pour n'importe quelle donnée de moteur, « parce que dans la vraie vie on ne sait sûrement pas quand commence le premier vol ».
  - Modèle « sans origine » ([ADR-0012](decisions/0012-api-modele-sans-origine-et-mise-en-ligne.md), proposée ; [`src/sans_origine.py`](../src/sans_origine.py), [résultats](resultats/sans_origine/README.md)) : XGBoost et LightGBM dont les seules variables sont la dernière valeur lissée et la pente de chaque capteur sur les 30 derniers vols observés ; ni numéro de cycle, ni état initial. Fenêtre et variables choisies en validation croisée par moteur, sans lire le test. La prédiction est identique à 1e-9 près si l'on renumérote les cycles ou si l'on retire le début de l'historique (`tests/test_sans_origine.py`). Sur le test officiel, quand le suivi commence jusqu'à 100 cycles en retard, le RMSE varie d'au plus 0,116 cycle à moteurs constants, contre jusqu'à 21,63 pour les modèles actuels. Quand le premier vol est connu, il est moins bon : XGBoost sans origine 13,82 contre 12,78 sur FD001, 15,90 contre 11,78 sur FD003, 25,88 contre 23,60 sur FD002, 27,23 contre 24,67 sur FD004. Le sous-jeu d'une donnée quelconque est choisi par le nombre de régimes de vol (FD003 ou FD004), choix vérifié sur les moteurs d'entraînement de FD001 et FD002 : modèle de FD003 sur FD001 12,63 contre 12,54 pour celui de FD001.
  - API FastAPI ([`api/principal.py`](../api/principal.py)) : `/sante`, `/modeles`, `POST /predire` (alias `/predict`), `/predire/fichier`, `/moteurs-test/…`, documentation `/docs` ; mêmes refus que l'application, chaque appel journalisé ; `tests/test_api.py`. Page « Estimer un nouveau moteur » ; refonte visuelle des quatre autres pages (en-tête, cartes de chiffres clés, résultat en premier, thème unique).
  - `Dockerfile`, `docker-compose.yml`, job d'intégration continue « image » : l'image est construite sous Linux et interrogée par `scripts/verifier_api.py` dans les trois modes ; mêmes prédictions que sur le Mac ([run 48198673518](https://github.com/MatisseGrl/aero-predict/actions/runs/48198673518), vert).
  - Mise en ligne : le Space Hugging Face prévu (compte de Benjamin) a été refusé à la création, le 2026-12-09 : les Spaces Docker demandent désormais un abonnement PRO. Rien n'est en ligne à cette date.
  - Lot 7 : essai réel du remplacement de XGBoost par LightGBM dans une copie du dépôt ([rapport](resultats/remplacement/README.md)) : 2 lignes de configuration suffisent à changer le modèle, mais l'entraînement s'arrête sur un chiffre figé et 11 tests échouent ; défaut trouvé par cet essai et corrigé (une sortie de modèle de mauvaise forme passait en silence). Durées de la démonstration [archivées](resultats/mesures/README.md) : rejeu pour le jury 6,5 à 6,8 s sur FD001, 17,8 s sur FD002, 20,7 s pour FD004 moteur 25 ; première ouverture de la page 3,3 s sans navigateur. Support 315 allégé ; fiche de préparation de l'oral hors dépôt ; structure d'AGENTS.md à jour.
  - Exigences : EX-20 (API) et CO-31 satisfaites ; EX-24 partielle (image construite et interrogée en intégration continue, `docker compose up` jamais lancé). [Matrice](recette/matrice_conformite.md) au commit `a90d41f` : 430 tests réussis ; 57 satisfaites, 16 partiellement, 6 non satisfaites, 1 non testée ; 71 % en strict sur le périmètre initial, 75 % hors bonus.
  - Tests : 430 réussis avec les modèles ; 327 réussis et 102 sautés sans artefact.
- **Pourquoi** : demande de l'équipe du 2026-12-09 ; critère C08 (remplacement d'un composant démontré) ; limite mesurée au lot 5 (suivi tardif).
- **Impact** : le mode sans origine perd 1 à 4 cycles de RMSE quand le premier vol est connu ; il est proposé par défaut pour un fichier inconnu, et l'écran le dit. Pas de réseau de neurones sans origine, pas de recherche d'hyperparamètres pour ce modèle, fenêtre au bord de la grille essayée. L'API n'est pas en ligne. Les documents de `docs/livrables/` ne décrivent pas encore l'API ni le mode sans origine. Les ADR-0009 à 0012 restent « Proposée » ; aucune relecture par un membre de l'équipe.

### 2026-12-08 — Finale, lot 6 : documents remis en cohérence, support de la finale, retour d'expérience

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-12-08
- **Quoi** : préparation de la soutenance finale, sixième lot : documents à déposer remis en cohérence avec les lots 4 et 5, support de la finale, retour d'expérience.
  - Les 12 documents de [`docs/livrables/`](livrables/README.md) sont mis à jour : matrice du commit `86e2b5c`, intégration continue Linux, référence par plateforme (ADR-0011), intervalles par tranche de RUL, incertitude par bootstrap, robustesse, statut réel à l'écran, pannes gérées. Chaque lot a été relu par un autre agent contre le dépôt et les consignes (108 défauts relevés, dont 32 bloquants, corrigés), puis un contrôle croisé de tous les documents a relevé 22 contradictions entre eux, corrigées.
  - Nouveau : [`315_support_soutenance_finale.md`](livrables/315_support_soutenance_finale.md), support de la finale en 10 diapositives, et ses figures, générées par `scripts/generer_figures_livrables.py` à partir des seules archives versionnées : score NASA et RMSE de FD001 face à une prédiction constante et à une prédiction au hasard (graphe demandé par le jury de la soutenance 1), RMSE avec intervalle bootstrap par sous-jeu, robustesse au suivi tardif, couverture de l'intervalle par tranche, latence face à l'objectif.
  - Nouveau : [`docs/retour_experience.md`](retour_experience.md), hypothèses infirmées, erreurs, décisions issues des expériences, ce qui serait fait autrement, chaque point avec sa preuve ; proposé, à valider et compléter par chaque membre.
  - README et kit de transmission alignés sur une seule commande d'installation (`pip install -r requirements-lock.txt`).
  - Les deux scripts d'entraînement lisaient leur propre seuil d'alerte (30) ; ils lisent maintenant `SEUIL_ALERTE_DEFAUT` de `src/alertes.py`. Le contrôle de rognage de `tests/test_livrables.py` ignore aussi les traits d'union, que `pdftotext` retire quand il recolle un mot coupé en fin de ligne.
  - Pages : 101 à 314 dans leurs limites (2, 2, 2, 2, 3, 2, 2, 3, 1, 2, 4, 2) ; 315 en 10 pages paysage. Tests : 354 réussis avec les modèles.
  - Correction de l'entrée du lot 5 ci-dessous, sans la réécrire : (1) un `.joblib` illisible n'est rendu indisponible que lorsque l'entraînement en direct est interdit (page « Expliquer une prédiction », scripts) ; sur la page « Tester un moteur », il est réentraîné et réécrit, avec un avertissement ; seul un `.pt` illisible y rend le réseau indisponible. (2) « Seuil d'alerte défini une seule fois » n'était vrai que dans `src/` ; les deux scripts d'entraînement le recopiaient, corrigé dans ce lot.
- **Pourquoi** : la consigne de dépôt (15 documents au plus tard le 2026-12-11) et les 37 corrections de documents du jury blanc ; les faits des lots 4 et 5 rendaient plusieurs documents inexacts.
- **Impact** : les documents ont été écrits et relus par des agents ; aucun membre de l'équipe ne les a relus. Plusieurs durées citées dans 313, 314 et 315 (rejeu pour le jury, chargement vu de la page) viennent d'observations d'agents non versionnées : elles y sont marquées comme telles. Les supports réellement projetés aux soutenances 1 et 2 (documents 103 et 209) ne sont pas dans le dépôt : à exporter et nommer par l'équipe. La recette complète n'a pas été rejouée sur l'état final du code (dernière fois sur `a3bb43b`).

### 2026-12-08 — Finale, lot 5 : corrections du jury blanc, mesures répétées, incertitude, robustesse

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-12-08
- **Quoi** : préparation de la soutenance finale, cinquième lot (commits `9781d44` à `86e2b5c`) : corrections relevées par un jury blanc simulé par des agents (quatre jurés en lecture seule, notation sur la grille de la finale), mesures répétées, incertitude, robustesse.
  - Application : chaque page affiche sous son titre le statut réel de ce qu'elle montre (réel, simulé, préenregistré, fourni par un tiers), comme la consigne de la finale le demande « à l'oral et à l'écran ». Corrigés : la RUL saisie à l'import passait au fichier suivant avec une source fausse ; un message d'erreur d'import restait affiché sur les moteurs suivants. Un modèle réentraîné en direct est signalé par un avertissement ; le journal est ouvert par défaut. Nouveaux tests d'affichage : IH-04 (une courbe par modèle coché), IH-05 (vraie RUL révélée égale au fichier), IH-07 (badge selon le seuil), IH-03 (pas de lecture en fonction pure).
  - Pannes et entrées : un poids `.pt` ou un `.joblib` illisible rend le modèle indisponible avec le nom du fichier, au lieu de faire planter la page (`tests/test_pannes.py`). Messages pour la virgule décimale et l'en-tête non reconnu ; une colonne constante aberrante donne un avertissement ; un fichier d'un sous-jeu à un régime est refusé sous un sous-jeu à six (aucun faux rejet sur les 707 moteurs de test ; limite : non détecté sous 10 cycles). Le journal liste les fichiers d'artefacts lus et leur empreinte.
  - Intégration continue sous Linux x86_64, toutes vertes depuis `2291fa0` (runs 48149604379, 48150383247, 48158450930) : LightGBM, Random Forest, XGBoost de base et l'ensemble de 5 LSTM redonnent les chiffres du Mac ; les 12 réseaux republiés à partir des poids versionnés redonnent leurs RMSE de test ; 279 tests réussis, 75 sautés. Cycle par cycle sur FD001, XGBoost final diffère du Mac sur les 13 096 prédictions (jusqu'à 10,6 cycles) : complément daté à l'[ADR-0011](decisions/0011-reference-xgboost-par-plateforme.md).
  - [Mesures](resultats/mesures/README.md) en 3 séries (commit `9781d44`) : pire 95e centile 27,2 ms (CNN 1D, FD003), pour un objectif de 200 ms ; étendue du 95e centile entre séries de 0,06 à 2,44 ms (la plus grande : CNN 1D de FD001) ; premier chargement 0,88 à 1,52 s ; mémoire après chargement 1,06 à 1,93 Go ; charge moyenne de la machine entre 5 et 7 pendant la mesure.
  - [Intervalles](resultats/intervalles/README.md), avec données brutes par moteur : les arbres couvrent 86 % à 93 % des moteurs de test dont la vraie RUL est au plus 125, et 12 % à 33 % de ceux au-dessus ; l'hypothèse « la sous-couverture vient des moteurs au-dessus du plafond » est soutenue par cette mesure. Enveloppe LSTM : 22 % à 61 % sous le plafond.
  - [Incertitude](resultats/incertitude/README.md) des chiffres de test (bootstrap sur les moteurs, 2 000 tirages, graine fixée) : FD001, ensemble LSTM 11,16 [9,06 ; 13,47], XGBoost 12,78 [10,61 ; 14,97] ; écart apparié −1,62 [−3,47 ; +0,15], non concluant. L'ensemble fait mieux que XGBoost sur FD002 (−1,22 [−2,02 ; −0,44]) et FD004 (−0,92 [−1,72 ; −0,21]) ; sur FD003, XGBoost fait mieux dans 92 % des tirages, écart non concluant.
  - [Robustesse](resultats/robustesse/README.md), mesurée sur le test avec les modèles finaux, rien n'est choisi d'après : un suivi qui commence 100 cycles après le début de vie fait passer le RMSE de l'ensemble LSTM de 6,09 à 18,04 sur les mêmes 56 moteurs de FD001 (la variable « écart à l'état initial » suppose d'avoir vu le moteur neuf) ; un capteur figé (sensor_11, 30 derniers cycles) ajoute 3,1 de RMSE ; un bruit d'un écart-type fait refuser 120 moteurs sur 259 à l'import sur FD002.
  - Maintenabilité : seuil d'alerte défini une seule fois ; `lisser_par_moteur` testée ; un test refuse le code condensé dans `src/`, `app/` et `scripts/` ; versions de `pre-commit` et `nbstripout` figées.
  - Exigences : IH-03, IH-04, IH-05, IH-07 reliées à leurs tests ; CO-28, SE-03, CO-07, EX-16 mises à jour. [Matrice](recette/matrice_conformite.md) au commit `86e2b5c` : 354 tests réussis ; 55 satisfaites, 16 partiellement, 8 non satisfaites, 1 non testée ; 69 % en strict sur le périmètre initial, 74 % hors bonus.
  - Tests : 354 réussis avec les modèles ; 268 réussis et 86 sautés, aucun échec, sur une copie sans artefact.
  - Recette complète rejouée dans un environnement neuf (copie propre de `a3bb43b`, `requirements-lock.txt`) : installation 62 s, `preparer_demo.py` 14 min 2 s, `valider_arbres_finaux.py` 7 min 0 s, `--complements` 32 min 23 s, puis 248 tests réussis sans saut et `rejouer_pour_le_jury.py` sans écart.
- **Pourquoi** : le jury blanc a relevé 77 corrections (27 de code, 37 de documents, 13 pour l'équipe) et n'a attribué aucun niveau vert ; ce lot traite celles du code.
- **Impact** : les écarts entre modèles restent non concluants sur FD001 et FD003 ; le classement « ensemble LSTM devant XGBoost » ne tient, intervalle à l'appui, que sur FD002 et FD004. Le domaine de validité est étroit : le modèle suppose un suivi depuis la mise en service. Les scénarios de bruit au-delà d'un écart-type sont presque entièrement refusés à l'import : ils chiffrent le modèle, pas ce que l'application afficherait. Une corruption silencieuse d'un poids `.pt` (octets altérés au milieu du fichier) n'est pas détectée. Le minuteur de lecture n'est exercé qu'en démonstration, jamais répétée dans un navigateur réel. Les documents de `docs/livrables/` ne reflètent pas encore ce lot. Les ADR-0009 à 0011 restent « Proposée » ; aucune relecture par un membre de l'équipe.

### 2026-12-08 — Finale, lot 4 : intégration continue, référence par plateforme, documents à déposer

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-12-08
- **Quoi** : préparation de la soutenance finale, quatrième lot : intégration continue, référence de reproduction par plateforme, documents à déposer.
  - Intégration continue (`.github/workflows/tests.yml`, commit `537a519`). Premier essai du projet sur une machine qui n'appartient à aucun membre : runner GitHub, Linux x86_64, Python 3.13, versions de `requirements-lock.txt` ([run 48139892410](https://github.com/MatisseGrl/aero-predict/actions/runs/48139892410)). Suite de tests : 181 réussis, 67 sautés. Arbres de FD001 : référence naïve, Random Forest (13,14 / 243,3 / 3) et XGBoost à réglages de base (19,70 / 852,9 / 9 et 13,10 / 237,0 / 2) retrouvés à l'identique ; XGBoost final 12,44 / 210,1 / 2, hors de la tolérance de l'ADR-0009 (12,73 ± 0,10) : le script s'est arrêté, LightGBM n'a pas été atteint.
  - [ADR-0011](decisions/0011-reference-xgboost-par-plateforme.md), statut « Proposée » : le contrôle de XGBoost final compare à la référence de sa plateforme (Darwin arm64 : 12,78 / 232,5 ; Linux x86_64 : 12,44 / 210,1), à 0,005 de RMSE et 0,1 de score NASA près ; sur une plateforme non référencée, le script affiche les chiffres et continue, et écrit `controle_reproduction` dans les métadonnées. `scripts/rejouer_pour_le_jury.py` suit la même règle (options `--modeles`, `--sans-latence`). Nouveau `tests/test_reference_plateforme.py` (8 tests, plateforme simulée, sans artefact). Le job `rejeu-fd001` de l'intégration continue enchaîne les arbres de FD001, puis l'ensemble de 5 LSTM (poids versionnés) comparé à 11,16 / 227,2, et conserve `sorties/predictions/` en artefact.
  - Documents à déposer : [`docs/livrables/`](livrables/README.md). Douze sources Markdown (101, 102, 204 à 208, 310 à 314), converties par `scripts/generer_livrables.py` (pandoc, puis Chrome sans interface) en PDF au nom imposé (`AAAAMMJJ-#PPE27-P-3462-#NNN.pdf`), nombre de pages contrôlé. Pages obtenues : 2, 2, 2, 2, 3, 2, 2, 3, 1, 2, 4, 2, chacune dans sa limite. `tests/test_livrables.py` contrôle les en-têtes, les liens, les caractères invisibles, le nombre de pages, le rognage du texte dans les tableaux et, par empreinte SHA-256, qu'aucun PDF n'est périmé par rapport à sa source, au style ou au script. Chaque document a été rédigé par un agent, puis relu par un autre contre le dépôt et les consignes : 77 défauts relevés, dont 25 bloquants (par exemple des états plus favorables que la matrice, un schéma technique qui taisait l'écriture de modèles en ligne, une décision d'équipe présentée comme prise), corrigés. Manquent : 103 et 209 (supports réellement projetés aux soutenances 1 et 2, à fournir par l'équipe) et 315 (support de la finale).
  - Boucle complète de `scripts/generer_predictions_arbres.py` rejouée sur une copie propre du commit `a3bb43b` (13 min 9 s, 4 sous-jeux) : prédictions identiques à celles d'avant la séparation entraînement / test pour XGBoost, LightGBM et la référence naïve ; Random Forest à 8,5e-14 cycle près. Le point laissé ouvert au lot 3 est fermé.
  - Installation depuis zéro sur le Mac, en suivant le README : environnement neuf (Python 3.13.9), `pip install -r requirements-lock.txt` en 62 s (1,5 Go), puis 181 tests réussis et 67 sautés en 47 s. Recette complète dans cet environnement : `preparer_demo.py` 14 min 2 s, `valider_arbres_finaux.py` 7 min 0 s, sans erreur.
  - Tests sur l'état de ce lot : 268 réussis, aucun sauté, avec les modèles (228 s, machine chargée par la recette en parallèle) ; 200 réussis et 68 sautés, aucun échec, sur une copie sans `models/*.joblib` ni `sorties/`. README mis à jour (nombres de tests, quatre pages).
- **Pourquoi** : consigne de dépôt (15 PDF au nom imposé, limites de pages strictes) ; aucun essai du projet n'avait été fait hors des machines de l'équipe ; échec du contrôle de l'ADR-0009 au premier essai.
- **Impact** : l'hypothèse de l'ADR-0009 est infirmée et la cause de l'écart entre machines n'est pas établie. Le chiffre historique de XGBoost final (12,73, machine de Matisse, plateforme non relevée) n'est plus contrôlé par aucun test. LightGBM n'a pas encore été mesuré sous Linux. Sur FD001, l'étendue de XGBoost final entre machines (12,44 à 12,78) contient LightGBM (12,76) : le classement des arbres sur FD001 ne tient pas d'une machine à l'autre. Les documents ont été écrits par des agents et ne sont relus par aucun membre de l'équipe ; ils citent encore la matrice du commit `121f712` et des durées de l'état `c77bf83`, à mettre à jour au lot suivant. Les ADR-0009, 0010 et 0011 restent « Proposée ».

### 2026-12-08 — Finale, lot 3 : séparation entraînement / test, intervalle, influence des capteurs, mesures

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-12-08
- **Quoi** : préparation de la soutenance finale, troisième lot (commits `6410380` à `121f712`, puis matrice et documentation).
  - EX-10 : la préparation existe en version « entraînement seul » (`preparer_sous_jeu_train`, `preparer_tableaux_train`, `choisir_jeux_features`) ; le test n'est ajouté qu'ensuite (`ajouter_test_au_contexte`). Aucune des 9 racines de sélection n'atteint plus un lecteur du test : l'échec attendu du test d'analyse du code est retiré. Empreinte de 40 objets préparés identique avant et après sur les 4 sous-jeux ; seuls les centres K-Means de FD002 et FD004 varient de 1e-14 d'un lancement à l'autre, comme avant le changement. Statut dans la matrice : « partiellement satisfaite », pour deux écarts écrits : les valeurs autorisées de k (`VALEURS_ECART_INITIAL_PAR_SOUS_JEU`) ont été fixées d'après la longueur du plus court moteur de test ; les notebooks chargent le test hors du champ de l'analyse.
  - Intervalle autour de la RUL (IH-06, CO-28) : `src/intervalle.py`, `scripts/calibrer_intervalles.py` (220 s), données dans [`docs/resultats/intervalles/`](resultats/intervalles/README.md). Arbres : demi-largeur = quantile à 90 % de l'erreur absolue en validation croisée, par tranche de RUL prédite. Ensemble LSTM : enveloppe des 5 réseaux, non calibrée. Couverture mesurée sur le test, visée 90 % : XGBoost 81 % / 72 % / 84 % / 68 % de FD001 à FD004 ; enveloppe LSTM 48 % / 38 % / 19 % / 45 %. L'intervalle et sa couverture mesurée s'affichent sur chaque carte de la page « Tester un moteur ».
  - Influence des capteurs (IH-08, CO-25, CO-26) : `src/explicabilite.py`, contributions calculées nativement par XGBoost et LightGBM, sans le paquet `shap` ; page « Expliquer une prédiction ». Base + somme des contributions = prédiction, écart maximal mesuré 1,15e-4 cycle sur 288 décompositions. `sensor_11` est le premier capteur sur les 4 sous-jeux ; le numéro de cycle est 2e à 4e.
  - Mesures : `scripts/mesurer_performances.py` (67 s) écrit dans [`docs/resultats/mesures/`](resultats/mesures/README.md) les agrégats, les données brutes par appel et les conditions. Objectif de référence : 200 ms au 95e centile, posé le 2026-11-04. Mesuré le 2026-12-08 sur le commit `7d2ad8b`, dépôt propre, 240 appels par modèle : pire 95e centile 27,7 ms (CNN 1D, FD003) ; premier chargement des modèles 0,84 à 1,49 s ; mémoire 1,07 à 1,92 Go. `scripts/rejouer_pour_le_jury.py` refait en moins de 10 s les chiffres de test de FD001 (ensemble LSTM 11,16 / 227,2, identique ; XGBoost 12,78 / 232,5, dans la tolérance de l'ADR-0009) et une mesure de latence.
  - Recette complète rejouée sur une copie de l'état `c77bf83` sans aucun artefact : `preparer_demo.py` 21 min 39 s, `valider_arbres_finaux.py` 8 min 13 s, option `--complements` 28 min 56 s, puis 174 tests réussis, aucun sauté.
  - Tests : 248 réussis, aucun sauté (176 s) avec les modèles ; 181 réussis et 67 sautés sur une copie sans modèles. Matrice de conformité au commit `121f712` : 51 satisfaites, 19 partiellement satisfaites, 8 non satisfaites, 2 non testées ; 64 % en strict sur le périmètre initial, 68 % hors bonus.
  - Application vérifiée dans un navigateur : quatre pages, intervalle et couverture affichés, décomposition d'une prédiction qui retombe sur la sortie du modèle.
- **Pourquoi** : ADR-0010 (services maintenus) et audit du 2026-12-08 (EX-10 non satisfaite, aucune mesure de latence archivée).
- **Impact** : la couverture des intervalles est sous la valeur visée et publiée telle quelle ; la méthode n'a pas été retouchée après la mesure. L'influence des capteurs n'explique que les modèles à arbres, pas l'ensemble LSTM retenu. Les mesures de latence viennent d'une seule machine, chargée par des processus système pendant la mesure (charge moyenne 34 sur 15 cœurs), sans utilisateurs simultanés. La boucle complète de `scripts/generer_predictions_arbres.py` n'a pas été rejouée après la séparation entraînement / test (seule la partie de sélection l'a été). `docs/05_explicabilite_dashboard.md` n'est pas rédigé : la Phase 5 n'est pas validée par l'équipe. Les ADR-0009 et 0010 restent « Proposée ». Aucune relecture par un membre de l'équipe.

### 2026-12-08 — Finale, lot 2 : exigences tracées, journal, page Explorer

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-12-08
- **Quoi** : préparation de la soutenance finale, deuxième lot, sur la branche `claude/aero-predict-review-docs-8e04a7`.
  - Exigences : [`docs/exigences/exigences.csv`](exigences/exigences.csv) devient la source unique, 80 lignes : les 54 services du support de la soutenance 1, EX-01 à EX-24 (EX-20 à 24 décomposées) et les deux critères chiffrés de sa slide 1. `scripts/generer_matrice_conformite.py` relance pytest et écrit [`docs/recette/matrice_conformite.md`](recette/matrice_conformite.md) : statut à quatre valeurs déduit des tests, commit testé, écarts. Au 2026-12-08 : 47 satisfaites, 16 partiellement satisfaites, 14 non satisfaites, 3 non testées ; 59 % en strict sur le périmètre initial, 64 % hors bonus.
  - EX-10 (« le test officiel ne sert jamais à choisir ») passe de « Vérifié » à « non satisfaite ». Le rapport de prototypage du 2026-11-08 la déclarait vérifiée par une revue de Pull Request ; aucune revue n'est enregistrée sur GitHub pour les PR 2 à 14. Une analyse du code (`tests/test_exigences.py`, module `ast`) trouve 6 chemins par lesquels le code de sélection charge les fichiers de test : `preparer_sous_jeu` et `preparer_tableaux` chargent l'entraînement et le test dans le même objet. Le test correspondant est un échec attendu strict (`xfail`). L'analyse ne montre pas que ces valeurs servent à choisir ; elle montre que rien ne l'empêche.
  - Journal : `src/journal.py` écrit une ligne JSON par événement (chargement des modèles, prédiction, alerte, entrée refusée) dans `sorties/journal/evenements.jsonl`, et chaque alerte déclenchée dans `alertes_gmao.jsonl`, qui tient lieu de boîte de réception de la GMAO simulée. Encadré « Journal en direct » sur la page « Tester un moteur ». Surcoût mesuré : 0,03 ms par prédiction (modèle factice, médiane de 200 appels). `tests/conftest.py` redirige le journal vers un dossier temporaire pendant les tests.
  - Application : troisième page, « Explorer les signaux » (`app/vues/exploration.py`), qui ne lit que `data/` ; la page « Comparer les modèles » nomme le fichier de prédictions fautif (`lire_predictions` donne le chemin, y compris pour un fichier gzip corrompu).
  - Tests : 209 réussis et 1 échec attendu (194 s) avec les modèles ; 155 réussis, 54 sautés et 1 échec attendu (18 s) sur une copie sans `models/*.joblib` ni `sorties/`.
  - Recette rejouée sur une copie de l'état committé `c77bf83`, sans aucun artefact, sur Mac arm64 : `scripts/preparer_demo.py` en 1 299 s (21 min 39 s), `scripts/valider_arbres_finaux.py` en 493 s, sans erreur ; l'option `--complements` tournait encore à la rédaction.
  - `README.md` réécrit : pages de l'application, résultats par sous-jeu, mise en route, périmètre livré et non livré. [ADR-0010](decisions/0010-perimetre-de-la-livraison-finale.md), statut « Proposée » : services maintenus et services déclarés non livrés.
- **Pourquoi** : audit du 2026-12-08 : traçabilité de la validation au niveau le plus bas de la grille (exigence déclarée vérifiée sans preuve, services disparus des exigences sans décision), aucune trace observable en direct, README annonçant une pile non livrée.
- **Impact** : EX-10 reste non satisfaite tant que le chargement du test n'est pas séparé de celui de l'entraînement. L'influence des capteurs et l'intervalle autour de la RUL ne sont pas livrés. La latence (EX-23) n'a aucune mesure archivée. Les ADR-0009 et 0010 ne sont pas validées par l'équipe. Les lots ont été écrits puis relus par des agents (Claude Code) ; aucune relecture par un membre de l'équipe. Les lignes de la matrice dont les tests lisent `models/` ou `sorties/` passent « non testée » sur un clone sans artefacts.

### 2026-12-08 — Finale, lot 1 : recette rejouable, garde-fous d'entrée, tests unitaires

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-12-08
- **Quoi** : préparation de la soutenance finale, premier lot, sur la branche `claude/aero-predict-review-docs-8e04a7` (non fusionnée).
  - Le code de la démo du 2026-11-11 (entrée suivante), resté non committé depuis la soutenance 2, est committé tel quel (11 fichiers, +1 365 lignes).
  - Contrôle de reproduction de XGBoost final sur FD001 : l'égalité stricte est remplacée par une tolérance (0,10 de RMSE, 12,0 de score NASA), définie dans `scripts/generer_predictions_arbres.py` et importée par `tests/test_evaluation_sous_jeu.py` ([ADR-0009](decisions/0009-tolerance-xgboost-et-environnement-fige.md), statut « Proposée »). Mesuré le 2026-12-08 sur un Mac arm64 (Apple M5 Pro, xgboost 3.4.1, 1 cœur) : 12,78 / 232,5 / 2 surestimés, pour une référence publiée de 12,73 / 223,5. Le script, lancé sur FD001 dans un dossier de brouillon, passe en 94 s ; avant, il s'arrêtait sur cette machine.
  - `requirements-lock.txt` : versions des paquets importés par le code (Python 3.13.9, macOS arm64). `requirements.txt` : retrait de seaborn, shap, fastapi, uvicorn, sqlalchemy, mlflow et jupyter, qu'aucun fichier du dépôt n'importe.
  - Garde-fous d'entrée (`src/inference.py`) : `lire_fichier_mesures(contenu, sous_jeu)` refuse une mesure non finie ou hors de la plage d'entraînement du sous-jeu élargie de 50 % (`MARGE_PLAGE_ENTRAINEMENT`), en donnant la ligne, la colonne, la valeur et la plage ; un réglage de vol hors plage signale un fichier d'un autre sous-jeu ; une prédiction non finie ou négative n'est plus affichée comme une RUL. Aucun faux rejet sur les 707 moteurs de test des 4 sous-jeux. La page « Comparer les modèles » affiche un message au lieu d'une exception quand un fichier de prédictions est invalide ; un fichier importé est revalidé quand on change de sous-jeu.
  - Tests : 174 réussis, 0 sauté (54 avant). Nouveaux fichiers : `test_preprocessing.py`, `test_features.py`, `test_alertes.py`, `test_evaluation.py`, `test_contrat_predictions.py` (99 tests unitaires sur de petites données, sans `models/` ni `sorties/`), `test_entrees_invalides.py` et `test_application.py` (entrées refusées ; application lancée sans serveur avec `streamlit.testing`).
  - Section « Phase actuelle » ci-dessus mise à jour : elle décrivait encore la Phase 4 comme commencée et deux Pull Requests en revue.
  - Correctif du même jour : sur une copie de l'état committé sans `models/*.joblib` ni `sorties/` (comme un clone neuf), `test_preuve_moteur_importe_et_dernier_cycle` échouait au lieu d'être sauté. Il se saute maintenant avec la raison donnée par l'inférence. Sur cette copie : 126 réussis, 48 sautés, 0 échec (13 s) ; avec les modèles et les sorties : 174 réussis.
- **Pourquoi** : audit du dépôt face à la grille de la soutenance finale (2026-12-08) : démo absente de GitHub, recette non rejouable sur la machine de démonstration, aucune vérification d'entrée invalide, aucun test unitaire des modules de préparation, de métriques et d'alertes.
- **Impact** : chaque lot a été écrit par un agent d'exécution, puis relu sur le code par un second agent (Claude Code) ; aucune relecture par un membre de l'équipe à ce jour. Restent ouverts : l'étape des arbres de `scripts/preparer_demo.py` n'a pas été rejouée sur les 4 sous-jeux ; la tolérance appliquée au RMSE plafonné (11,46) et à la validation croisée (9,12) de XGBoost n'est fondée sur aucune mesure entre machines ; la page « Comparer » ne nomme pas le fichier fautif ; `requirements-lock.txt` ne fige pas les dépendances indirectes et n'a été essayé sur aucune autre machine ; les services promis à la soutenance 1 et non livrés (influence des capteurs, intervalle de confiance, API, base de données, Docker, authentification) ne sont pas tranchés.

### 2026-11-11 — Démo : LSTM à 1 réseau et preuve anti-triche

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-11-11
- **Quoi** : la démo Streamlit montre un 7e modèle, « LSTM (1 réseau) » (clé `lstm_1_reseau`), pour comparer un LSTM seul à la moyenne des 5. L'ancien « LSTM » s'affiche « LSTM (5 réseaux) » ; sa clé `lstm` ne change pas.
  - Aucun réseau réentraîné : le LSTM seul relit `models/04h/<SOUS_JEU>__lstm_g42.pt`, le premier des 5 réseaux de l'ensemble (correspondance clé → type de réseau et graines : `RESEAUX_DEMO`, `src/inference.py`).
  - RMSE test du LSTM seul : FD001 11,46 ; FD002 23,86 ; FD003 13,37 ; FD004 23,03, égales aux valeurs `lstm_g42` de `docs/resultats/04h/04h*_test.json` (contrôle à 1e-4 dans `scripts/publier_reseaux_04h.py`). Ensemble de 5 : 11,16 ; 22,38 ; 13,30 ; 23,75.
  - Page « Comparer les modèles » : nouvel encadré « LSTM : 1 réseau ou 5 ? » (tableau et graphique des 5 graines et de leur moyenne, lus dans `04h*_test.json`).
  - Page « Tester un moteur » : nouvelle section « Preuve en direct : le modèle ne triche pas ». En pause au vol t, le bouton « Saboter les vols futurs » multiplie par 1 000 puis efface les mesures des vols > t, trace un capteur avant et après, et affiche par modèle la prédiction normale, les deux prédictions sabotées et la valeur du fichier précalculé. Le calcul est `src.inference.preuve_anti_triche`, que `test_cycles_futurs_sans_effet` appelle aussi (mêmes assertions : égalité stricte pour le futur, 1e-4 pour le précalculé).
  - L'évaluation de la Phase 4 et les notebooks de résultats restent à 6 modèles (`MODELES_INFERENCE` inchangé ; `src/evaluation_sous_jeu.py` ignore les clés propres à la démo).
  - Tests : 54 réussis, 0 sauté ; `tests/test_anti_triche.py` (a) couvre les 7 modèles de la démo, plus un test sur le fichier de poids lu par le LSTM seul et un test de la preuve sur un moteur importé et au dernier cycle. Démo vérifiée dans le navigateur sur FD001 (moteur test 34, 7 modèles en direct, page de comparaison, preuve au vol 108 : 3 modèles identiques).
- **Pourquoi** : demande de Benjamin pour la soutenance 2, montrer ce que la moyenne de 5 réseaux apporte par rapport à un seul.
- **Impact** : la moyenne des 5 n'est pas la meilleure au test sur tous les sous-jeux : sur FD004, la graine 42 seule fait 23,03 contre 23,75 (7 alertes manquées contre 5), et la graine 44 seule 28,15 ; sur FD002, la graine 42 seule fait 23,86 contre 22,38. Le deck de soutenance annonce « 6 modèles » ; la démo en affiche 7. La preuve à l'écran montre que les modèles ne lisent pas le futur ; elle ne montre pas à elle seule que la prédiction est calculée à l'instant (aucun contrôle où saboter le passé fait changer la prédiction). Non vérifié dans l'interface : la preuve sur FD003 et FD004, sur un fichier importé, et le rendu sur vidéoprojecteur. Le nom « LSTM (5 réseaux) » apparaîtra dans les notebooks de résultats à leur prochaine régénération (non régénérés ici). XGBoost FD001 reste à 12,78 dans la démo sur cette machine (point ouvert de l'entrée précédente).

### 2026-11-08 — Étape E : retrait des 14 anciens notebooks

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-11-08
- **Quoi** : étape E du plan de réorganisation ([`docs/plan_refonte_notebooks.md`](plan_refonte_notebooks.md)) : les 14 anciens notebooks (01_eda_preparation, 01b, 02_target_engineering, 03_modelisation, 03b, 04a à 04h, 05) sont retirés de `notebooks/`, qui ne contient plus que `01_donnees`, `02_choix_du_modele`, `resultats/` (`_modele` et `FD001` à `FD004`) et `evolution`. Décision : [ADR-0008](decisions/0008-organisation-des-notebooks.md).
  - Les anciens notebooks restent consultables au tag `v1-avant-reorganisation` (commit `efe9434`, présent sur GitHub).
  - Contrôles faits avant le retrait : aucun fichier de `src/`, `tests/`, `scripts/` ni `app/` ne lit un ancien notebook ; dans les 7 notebooks de la v2 exécutés, chaque `plt.show()` a son image enregistrée (4 + 17 + 19 + 4 × 9 = 76 images), 0 erreur, 0 cellule non exécutée.
  - Liens mis à jour vers le tag : `docs/01_eda_preparation.md`, `02_target_engineering.md`, `03_modelisation.md`, `protocole_evaluation.md`, `docs/resultats/04h/README.md` ; `README.md` (Phase 4) et `AGENTS.md` (section « Structure du repo ») pointent vers les nouveaux notebooks.
  - Commit `6fd5660` (« Phase 4 marquée terminée », resté local sur `phase-04/optuna-reseaux`) repris sur cette branche.
  - Les liens relatifs vers les anciens notebooks dans les entrées précédentes de ce fichier ne sont pas modifiés (pas de réécriture) : ils se lisent au tag.
- **Pourquoi** : accord de Matisse le 2026-11-08 pour remplacer l'ancienne organisation par la nouvelle, plutôt que de garder les deux côte à côte.
- **Impact** : restent ouverts, sans décision à ce jour : XGBoost FD001 à 12,78 au lieu de 12,73 au test sur la machine de génération ; réseaux Optuna sur FD003/FD004, contraires à la règle du plan du 2026-11-07 ; repli k = 20 sur FD004 ; 3 figures v1 sans équivalent exact (listées dans `docs/comparaison_v1_v2.md`) ; 04b §8 gardé « en attente » dans `02` section 13.3.

### 2026-11-08 — Réseaux Optuna sur FD003 et FD004

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-11-08
- **Quoi** : recherche Optuna des réseaux (processus du notebook 04h) faite sur FD003 et FD004, et réseaux publiés dans la démo. Les 4 sous-jeux ont maintenant un LSTM et un CNN 1D.
  - Calcul : `scripts/nuit_04h_fd003_fd004_mac.sh` (mêmes étapes et nombres d'essais que `nuit_04h.sh`, adapté à macOS), 16 h 12 sur 12 processus. 9 travailleurs CNN 1D ajoutés en cours de route sur FD004 (cœurs inactifs), détail dans le journal du plan.
  - FD003 : LSTM et CNN 1D réglés par Optuna, confirmés en validation (gains 0,45 et 1,26 cycle, 3 découpages neufs sur 3). FD004 : candidats Optuna non confirmés (p = 0,53 et 0,65), réglages du 03b gardés. Ensemble retenu sur les deux : 5 LSTM (graines 42 à 46), l'ensemble avec 5 CNN en plus restant sous le seuil de 0,3 cycle.
  - Test officiel (RUL brute / plafonnée à 125 / score NASA) : FD003 ensemble 5 LSTM 13,30 / 12,05 / 353,9, CNN 1D 11,92 / 10,35 / 265,8 ; XGBoost reste meilleur au test sur FD003 (11,78 / 9,96). FD004 ensemble 5 LSTM 23,75 / 10,63 / 3 529,2, meilleur modèle du sous-jeu (XGBoost 24,67 / 12,35) ; le LSTM du 03b (v1) faisait 23,55.
  - Fichiers : `src/optimisation_reseaux.py` (`CONFIGS_RESEAUX_RETENUES`, `ENSEMBLES_RETENUS`), `models/04h/FD003__*.pt` et `FD004__*.pt`, `docs/resultats/04h/04h_fd003_*` et `04h_fd004_*`, `scripts/publier_reseaux_04h.py` et `sauvegarder_poids_04h.py` (option `--sous-jeux`), notebooks de résultats régénérés.
  - Tests : 48 réussis, 0 sauté. Démo vérifiée dans le navigateur : FD004 affiche LSTM 23,75 et CNN 1D 26,83 ; un moteur FD003 tiré au hasard est prédit en direct par les deux réseaux.
- **Pourquoi** : demande de Benjamin, avoir des réseaux optimisés sur les 4 sous-jeux comme sur FD001 et FD002.
- **Impact** : écart à la règle du 2026-11-07 du plan (« FD003 et FD004 sans réseau ») ; décision attendue de Matisse dans la PR. Point ouvert : sur FD004 le plus court moteur test a 19 cycles alors que l'écart initial est calculé sur k = 20 (aucune valeur plus petite dans `valeurs_ecart_initial`).

### 2026-11-07 — Réorganisation des notebooks (étapes B à D)

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-11-07
- **Quoi** : étapes B, C et D du plan de réorganisation des notebooks ([`docs/plan_refonte_notebooks.md`](plan_refonte_notebooks.md)) exécutées dans le dossier `aero-predict-refonte`, branche `refonte/notebooks`. Rien n'est committé ni poussé ; l'étape E (retrait des anciens notebooks, ADR, PR) attend la relecture de [`docs/comparaison_v1_v2.md`](comparaison_v1_v2.md) par Matisse.
  - Nouveaux notebooks, exécutés avec leurs sorties (0 erreur) : `notebooks/01_donnees.ipynb`, `02_choix_du_modele.ipynb`, `evolution.ipynb`, `resultats/_modele.ipynb` et les 4 `resultats/FD00X.ipynb` générés par `scripts/generer_notebooks_resultats.py` (nbconvert). Code nouveau : `src/evaluation_sous_jeu.py` (`evaluer_sous_jeu`, `verifier_moteur`), `src/figures_resultats.py`, `scripts/valider_arbres_finaux.py`, `tests/test_evaluation_sous_jeu.py`. Les 13 anciens notebooks ne sont pas modifiés.
  - Tests : 43 réussis, 4 sautés (réseaux de FD003 et FD004). `verifier_moteur` recalcule la prédiction d'un moteur depuis les données brutes sans lire `sorties/predictions/`, et retrouve les fichiers de la démo (écart max 1,5e-5).
  - Non-régression, test FD001 : référence naïve 43,07, Random Forest 13,14, LightGBM 12,76, LSTM (5 graines) 11,16 / 10,09 contre la RUL plafonnée, CNN 1D 11,68 ; FD002 : LSTM 22,38 / 10,62, CNN 1D 23,89. Identiques aux entrées précédentes. Écart : **XGBoost FD001 12,78 / NASA 232,5 au lieu de 12,73 / 223,5** sur ce Mac (arm64, xgboost 3.4.1), avec 1, 2, 4 ou 8 cœurs ; l'entrée du 2026-11-05 indique que le résultat sur 1 cœur ne dépend plus de la machine, ce qui n'est pas vérifié ici. Cause non établie (machine ou version de bibliothèque : `requirements.txt` ne fixe aucune version). `ATTENDU_FD001_FINAL` et `CONFIG_XGBOOST_FINAL['metriques_test']` ne sont pas modifiés.
  - Arbres sur FD002 à FD004 (réglages finaux, trouvés sur FD001), test RMSE brut / contre la RUL plafonnée : FD002 XGBoost 23,60 / 11,30 ; FD003 XGBoost 11,78 / 9,96 ; FD004 XGBoost 24,67 / 12,35. Erreur d'entraînement des arbres calculée pli par pli (ex. FD001 XGBoost 5,45 en entraînement contre 9,12 en validation).
  - Le détail des écarts au plan est dans son journal (section 13).
- **Pourquoi** : plan de réorganisation de Matisse, étapes B à D ; demande de Benjamin.
- **Impact** : la v2 est consultable dans `aero-predict-refonte` ; décisions attendues de Matisse listées dans `docs/comparaison_v1_v2.md` section 5 (chiffre XGBoost de référence, source du 03b, figures sans équivalent exact, rappel minimal 0,95 ou 0,99). Calcul Optuna des réseaux lancé sur FD003 et FD004 le même soir (`scripts/nuit_04h_fd003_fd004_mac.sh`), résultats pas encore disponibles.

### 2026-11-07 — La démo utilise les réseaux du 04h

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-11-07
- **Quoi** : la démo utilise les réseaux du notebook 04h à la place de ceux du 03b, sur FD001 et FD002.
  - LSTM affiché : moyenne des 5 LSTM retenus (`ENSEMBLES_RETENUS`, graines 42 à 46). CNN 1D affiché : configuration retenue, graine 42 (FD001 : réglages Optuna ; FD002 : réglages du 03b, Optuna non confirmé).
  - `src/inference.py` (démo en direct) : charge `models/04h/<SOUS_JEU>__<réseau>_g<graine>.pt` (`chemins_poids_reseau`, `graines_reseau`) ; un réseau peut être un ensemble, sa prédiction est la moyenne simple des graines. `app/commun.py` : le cache de la démo suit les 5 fichiers.
  - `scripts/publier_reseaux_04h.py` écrit `sorties/predictions/<SOUS_JEU>__lstm` et `__cnn1d` à partir des poids sauvegardés (aucun entraînement) ; il vérifie que le RMSE au dernier cycle est celui du calcul de nuit. Test FD001 : LSTM 11,16, CNN 1D 11,68 ; FD002 : LSTM 22,38, CNN 1D 23,89. FD002 a maintenant des réseaux dans la démo (avant : arbres et référence seulement).
  - Anciens fichiers du 03b gardés, non supprimés : `models/archive_03b/` et `sorties/predictions_archive_03b/` (non versionnés, comme avant).
  - Tests : 31 réussis, 4 sautés (réseaux de FD003 et FD004, qui n'en ont pas). Le test anti-triche (a) compare maintenant la prédiction en direct aux fichiers précalculés pour les réseaux de FD001 et de FD002. Démo vérifiée dans le navigateur : la page « Comparer les modèles » affiche LSTM 11,16 et CNN 1D 11,68 sur FD001.
- **Pourquoi** : demande de Matisse, la démo doit montrer les résultats finaux, plus ceux du 03b.
- **Impact** : FD003 et FD004 n'ont toujours pas de réseaux dans la démo (pas de recherche Optuna sur ces sous-jeux).

### 2026-11-07 — Phase 4 marquée terminée

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-11-07
- **Quoi** : la Phase 4 est marquée terminée à la demande de Matisse. `README.md` (tableau des phases) et `AGENTS.md` (état actuel) mis à jour. Les sections « Phase actuelle » ci-dessus et les entrées précédentes ne sont pas modifiées.
  - Contrôles faits avant : 31 tests réussis, 4 sautés (réseaux de FD003 et FD004) ; arbre git propre.
  - Limites connues au moment de la validation, relevées à la relecture :
    - la courbe d'apprentissage (protocole §5) n'apparaît dans aucun notebook (04c l'a pour XGBoost seulement, pas pour les réseaux) ;
    - baselines naïves, Ridge, métriques de classification et erreur par tranche de RUL sont dans le notebook 05 pour les 6 modèles ; leur couverture des réseaux du 04h n'a pas été vérifiée ;
    - FD003 et FD004 n'ont pas de recherche Optuna des réseaux ni de réseaux dans la démo ;
    - `docs/04_evaluation.md` (étape 4 de la Definition of Done) n'est pas encore rédigé.
- **Pourquoi** : décision de Matisse ; le travail Optuna, la démo et les résultats sont documentés.
- **Impact** : le README n'affiche plus la Phase 4 « To do ». Les limites ci-dessus restent ouvertes tant qu'elles ne sont pas traitées.

### 2026-11-07 — Poids des réseaux du 04h

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-11-07
- **Quoi** : poids des modèles retenus au notebook 04h sauvegardés, sans relancer Optuna.
  - `scripts/sauvegarder_poids_04h.py` entraîne les 10 LSTM retenus (ensembles de 5 graines, FD001 et FD002) avec les réglages figés (`CONFIGS_RESEAUX_RETENUES`), en environ 5 min sur 10 cœurs.
  - `models/04h/<SOUS_JEU>__lstm_g<graine>.pt` : poids, hyperparamètres, colonnes d'entrée, longueur de fenêtre, k et bornes min-max de l'écart initial (nouvelle clé `min_max_ecart_initial` de `preparer_tableaux`). 924 Ko en tout, ajoutés à git malgré la règle `*.pt` du `.gitignore`, à la demande de Matisse.
  - Contrôle fait par le script : les prédictions au dernier cycle sont identiques à celles du calcul de nuit (écart < 1e-4 imposé). L'ensemble redonne 11,16 / 10,09 au test FD001 et 22,38 / 10,62 au test FD002. Un modèle rechargé avec `charger_modele` redonne les mêmes prédictions (écart 1e-14).
  - Les anciens poids de la démo (`models/FD001__lstm.pt`, `models/FD001__cnn1d.pt`, 03b) ne sont pas touchés.
  - Ajout du même jour : les poids des CNN 1D (5 graines, FD001 et FD002) sont sauvegardés à côté, à la demande de Matisse, bien qu'ils ne soient pas retenus : `models/04h/<SOUS_JEU>__cnn1d_g<graine>.pt`. FD001 : CNN réglé par Optuna ; FD002 : CNN du 03b (meilleur essai Optuna non confirmé). `scripts/sauvegarder_poids_04h.py --reseaux cnn1d`. Prédictions identiques au calcul de nuit. Moyenne des 5 CNN au test, chiffre relevé après coup et qui ne change aucun choix : FD001 11,21 / 9,84 ; FD002 23,62 / 11,20.
- **Pourquoi** : demande de Matisse, avoir les poids finaux sans réentraîner.
- **Impact** : la démo et `sorties/predictions/` utilisent toujours les anciens réseaux du 03b ; les brancher sur `models/04h/` reste à faire.

### 2026-11-07 — Résultats Optuna figés et notebook 04h

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-11-07
- **Quoi** : les résultats Optuna des réseaux (entrée suivante) sont figés et documentés, pour ne plus avoir à relancer la recherche (environ 11 h de calcul).
  - `notebooks/04h_optuna_reseaux.ipynb` : protocole, historique des 4 recherches, importance des réglages, confirmation, ablation, ensembles, test officiel, évolution avant / après (anciens résultats du 03b gardés à côté), littérature, limites. Il ne relance aucun calcul : il relit `docs/resultats/04h/` en moins d'une minute.
  - `docs/resultats/04h/` : copie versionnée des résultats de la nuit (base Optuna, JSON, CSV, journal) et des anciens résultats du 03b utilisés pour la comparaison, avec un README.
  - `src/optimisation_reseaux.py` : `CONFIGS_RESEAUX_RETENUES` (réglages retenus par sous-jeu et par réseau, recopiés sans arrondi, chaque réglage expliqué en commentaire, avec le nombre d'époques du modèle final) et `ENSEMBLES_RETENUS`. Le notebook vérifie qu'ils sont identiques à ceux du calcul de nuit. `CONFIG_LSTM_REFERENCE` et `CONFIG_CNN_REFERENCE` (03b) sont inchangées.
  - Points relevés en écrivant le notebook :
    - le gain au test FD001 (12,29 → 11,16, soit 1,13 cycle) est plus petit que le gain en validation (9,34 → 7,38, soit 1,96) ;
    - la recherche du CNN 1D de FD001 n'était peut-être pas finie (dernier record à l'essai 77 sur 89) ;
    - FD002 : 57 moteurs test sur 259 ont une RUL vraie au-dessus de 125 (FD001 : 11 sur 100), ce qui explique son RMSE brut ;
    - le fichier `03b_deep_learning.csv` donne 13,09 au test FD001 pour le CNN 1D du 03b, l'entrée du 2026-11-05 ci-dessous donne 12,74. Le fichier a été réécrit par un entraînement plus récent du 03b ; aucun des deux chiffres n'est retouché.
- **Pourquoi** : demande de Matisse ; garder les résultats et l'évolution sans relancer Optuna, et avoir les réglages expliqués dans le code.
- **Impact** : les poids des réseaux ne sont pas sauvegardés ; `sorties/predictions/` et la démo n'utilisent pas encore ces réglages. Les sorties du notebook sont effacées au commit par `nbstripout`, comme pour les autres notebooks (l'exécuter pour voir les figures).

### 2026-11-07 — Résultats du calcul de nuit (Optuna, FD001 et FD002)

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-11-07
- **Quoi** : résultats du calcul de nuit (`bash scripts/nuit_04h.sh`, du 2026-11-07 0 h 36 à 12 h 34, aucune erreur) : Optuna, confirmation, ablation, ensemble et test officiel des réseaux, sur FD001 et FD002. Fichiers `sorties/resultats/04h_*` (FD001) et `04h_fd002_*` (FD002), non versionnés. Notebook 04h pas encore écrit.
  - Études Optuna : FD001 LSTM 111 essais utiles, CNN 1D 82 ; FD002 LSTM 111, CNN 1D 82.
  - **FD001, confirmation sur 3 découpages neufs** (RMSE de validation, référence du 03b → candidat) :
    - LSTM (essai 50 : 2 × 32 unités, dropout 0,13, pas 2,4e-3, lots de 128, fenêtre de 20 cycles, k = 30) : 9,33 → 7,85 en moyenne, gain 1,49, meilleur sur 3 découpages sur 3, p = 9,4e-7. **Retenu.**
    - CNN 1D (essai 77 : 3 blocs de 32 filtres, noyau 9, dropout 0,05, pas 1,1e-3, lots de 128, fenêtre de 20, k = 30) : 9,60 → 8,30, gain 1,31, 3 sur 3, p = 1,0e-5. **Retenu.**
  - FD001, ablation des entrées sur le LSTM retenu : pente sur 30 cycles (gain −0,39), pente sur 50 (−0,37), sans les capteurs (−1,63). Aucune retenue.
  - FD001, ensembles (moyenne simple) contre le LSTM retenu seul : 5 graines du LSTM 7,38 en moyenne (gain 0,47, p = 3,0e-6, retenu) ; 5 LSTM + 5 CNN 7,35 (gain 0,50, p = 3,3e-6, retenu). Entre les deux, l'écart de validation (0,02 cycle) est sous le seuil de 0,3 : on garde le plus simple, les 5 graines du LSTM. Ce choix est fait sur la validation, pas sur le test.
  - **FD001, test officiel** (RMSE contre la RUL brute / contre la RUL plafonnée à 125, score NASA), lu une fois : ensemble de 5 LSTM **11,16 / 10,09 / 227,2** ; LSTM seul (graine 42) 11,46 / 10,37 / 212,9 (5 graines : 11,73 ± 0,24) ; CNN 1D seul 11,68 / 10,33 / 189,3 (5 graines : 12,89 ± 1,58) ; ensemble 5 LSTM + 5 CNN 10,97 / 9,72 / 190,9 (non retenu, voir ci-dessus). Avant : LSTM du 03b 12,29 / 11,37 / 228,7 ; XGBoost final 12,73.
  - **FD002, confirmation** : LSTM (essai 74 : 3 × 32 unités, dropout 0,15, pas 2,2e-3, lots de 128, fenêtre de 20, k = 20) : 10,28 → 9,90, gain 0,38, 3 sur 3, p = 1,6e-3. **Retenu.** CNN 1D (essai 47) : gain 0,38 mais p = 0,25 et le dernier découpage ne gagne que 0,19. **Non retenu** : le CNN de FD002 garde les réglages du 03b.
  - FD002, ablation : pente sur 30 (+0,03), sur 50 (+0,14), sans capteurs (−1,33). Aucune retenue (gain < 0,3).
  - FD002, ensembles : 5 graines du LSTM 9,50 (gain 0,39, p = 2,6e-13, retenu) ; 5 LSTM + 5 CNN 9,72 (gain 0,18, non retenu).
  - **FD002, test officiel** : ensemble de 5 LSTM **22,38 / 10,62 / 3 432,5** ; LSTM seul 23,86 / 10,88 (5 graines : 22,65 ± 0,64) ; CNN 1D (réglages du 03b) 23,89 / 11,16. Le RMSE brut de FD002 reste élevé parce qu'une grande part des moteurs test a une RUL vraie au-dessus de 125, que le modèle ne peut pas atteindre (notebook 01b, section F.2) ; le RMSE plafonné est comparable à celui de FD001.
- **Pourquoi** : demande de Matisse, réglages des réseaux cherchés sur chaque sous-jeu (entrées suivantes).
- **Impact** :
  - Sur FD001, l'ensemble de 5 LSTM passe sous le XGBoost final (12,73) et sous les chiffres de la littérature relevés au notebook 05 (DCNN 12,61, DAST 11,43, STAGNN 11,50) ; la comparaison à la littérature reste indicative (protocoles des articles pas tous identiques).
  - `sorties/predictions/` et la démo ne sont pas encore mises à jour avec ces réglages.
  - FD003 et FD004 gardent les réglages de FD001 du 03b, sans recherche propre.

### 2026-11-07 — Fenêtres paresseuses et nombre de processus

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-11-07
- **Quoi** : fenêtres des réseaux construites à la demande, lot par lot, pour l'optimisation Optuna (suite des deux entrées suivantes).
  - `src/deep_learning.py` : `FenetresParesseuses` et `construire_fenetres_paresseuses`. Elles gardent le tableau 2D des entrées et, pour chaque fenêtre, les numéros de ses lignes ; une fenêtre est construite seulement quand un lot la demande. `entrainer_modele` et `predire_echelle` acceptent les deux formes. `construire_fenetres` est inchangée : la démo et le 03b ne changent pas.
  - `src/optimisation_reseaux.py` les utilise, et sépare les moteurs d'un pli sans recopier de fenêtres (`selection`).
  - `tests/test_fenetres_paresseuses.py` : fenêtres identiques (`np.array_equal`) sur FD001 et FD002, train et test, 20, 30 et 50 cycles ; un LSTM entraîné 2 époques donne des prédictions identiques au bit près avec les deux méthodes. Les essais Optuna déjà faits sur FD001 restent donc comparables. Suite complète : 29 tests réussis, 6 sautés (modèles de la démo non générés sur cette machine).
  - Mémoire mesurée (un processus, FD002, fenêtres de 50 cycles, données préparées plus les fenêtres d'un pli) : 1 371 Mo avant, 468 Mo après. La part des fenêtres passe de 948 Mo à 45 Mo.
- **Pourquoi** : le 2026-11-06, 15 processus sur FD002 saturaient les 31 Go de la machine (entrée suivante).
  - Nombre de processus : mesure du débit d'apprentissage (FD002, LSTM de référence, 3 époques, fenêtres paresseuses) : 8 processus 14 600 fenêtres/s au total, 12 processus 18 900, 15 processus 19 400 ; environ 0,63 Go par processus dans les trois cas. `scripts/nuit_04h.sh` utilise donc 12 processus par défaut (97 % du débit de 15), réglable avec `AERO_PROCESSUS` (ex. 8 pour moins de chaleur et de bruit, environ 25 % plus lent).
  - Essai rapide terminé (`AERO_ESSAI_RAPIDE=1`, 2 époques par réseau, chiffres sans valeur) : FD001 et FD002, toutes les étapes vont au bout, sans saturer la mémoire. La reprise marche : relancé, le script saute les études Optuna complètes et les étapes dont le fichier existe.
- **Impact** : avec 12 processus, environ 8 Go au lieu d'environ 20 Go pour 15 avant. Le vrai calcul de nuit (`bash scripts/nuit_04h.sh`) est prêt à être lancé : fin de FD001 environ 4 h, FD002 environ 11 h, donc sur deux nuits.

### 2026-11-06 — Optuna des réseaux étendu à FD002

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-11-06
- **Quoi** : l'optimisation Optuna des réseaux (entrée suivante) est étendue à FD002. Rien n'est encore calculé sur FD002.
  - Changement de règle, écrit avant tout calcul : jusqu'ici, les réglages des réseaux choisis sur FD001 étaient appliqués tels quels à FD002–FD004 (entrée du 2026-11-05, et règle des fichiers `03b_*`). Désormais, chaque sous-jeu a sa propre étude Optuna sur ses propres plis par moteur, avec les mêmes étapes et les mêmes règles de décision que FD001 (confirmation sur 3 découpages neufs, gain d'au moins 0,3 cycle, Wilcoxon p < 0,05). La référence de chaque sous-jeu reste la configuration du 03b retenue sur FD001. La règle est recopiée dans le code (`TEXTE_REGLE_SOUS_JEUX`) et dans l'étude Optuna.
  - Seule différence avec FD001 : k (écart à l'état initial) reste strictement plus petit que le plus court moteur test du sous-jeu. FD002 : 21 cycles, donc k = 20 seulement (FD001 : 20, 25 ou 30).
  - `src/optimisation_reseaux.py` et `scripts/optimiser_reseaux.py` : option `--sous-jeu` (FD001 par défaut). FD002 à FD004 sont préparés par `src/sous_jeux.py`, comme au 03b. Fichiers et études séparés : `04h_*` et étude `04h_lstm` pour FD001 (noms inchangés, l'étude en cours reprend), `04h_fd002_*` et `04h_fd002_lstm` pour FD002. Un seul jeu de fenêtres en mémoire par processus (FD002 avec 50 cycles : environ 0,5 Go par jeu).
  - L'essai rapide (`AERO_ESSAI_RAPIDE=1`) a maintenant sa propre base Optuna dans `sorties/essai_rapide/`. Avant, il écrivait ses essais dans la vraie base.
  - `scripts/nuit_04h.sh` : FD001 puis FD002. Une étape dont le fichier de résultats existe est sautée, et une étude Optuna complète ne relance aucun essai : la même commande reprend la nuit suivante là où elle s'était arrêtée. Quand le CNN a fini, ses 4 cœurs passent au LSTM. `scripts/arreter_04h.sh` arrête seulement les processus de l'optimisation.
- **Pourquoi** : demande de Matisse. Appliquer les réglages de FD001 aux autres sous-jeux sans les y chercher n'est pas la méthode du projet (règle 11 d'`AGENTS.md`). FD003 et FD004 restent pour l'instant avec les réglages de FD001, et sont présentés comme tels.
- **Impact** :
  - Durées estimées à partir des essais déjà faits : fin de FD001 environ 4 h, FD002 environ 10 h 30. FD002 se termine donc la deuxième nuit (2026-11-07).
  - `sorties/predictions/` et la démo ne changent pas tant que les résultats `final` n'ont pas été relus.
  - Essai rapide du 2026-11-06 au soir (`AERO_ESSAI_RAPIDE=1 bash scripts/nuit_04h.sh`, 2 époques par réseau, chiffres sans valeur) : toutes les étapes de FD001 vont au bout (optuna, confirmer, ablation, ensemble, final). Sur FD002 : optuna, confirmer LSTM et confirmer CNN vont au bout. **L'essai a été arrêté pendant l'ablation de FD002** : la mémoire vive de la machine (31 Go, une partie déjà prise par d'autres programmes) ne suivait pas avec 15 processus sur FD002. Ablation, ensemble et final de FD002 ne sont donc **pas testés**. Avant de lancer FD002 en vrai, réduire le nombre de processus de ses étapes, ou fermer les autres programmes. Le vrai calcul de nuit n'a pas été lancé.

### 2026-11-06 — Optuna sur le LSTM et le CNN 1D (FD001, en cours)

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-11-06
- **Quoi** : optimisation des hyperparamètres du LSTM et du CNN 1D avec Optuna, **en cours** (branche `phase-04/optuna-reseaux`). Aucun modèle n'est retenu et le test n'a pas été lu.
  - `src/optimisation_reseaux.py` : validation croisée d'une configuration de réseau pli par pli (mêmes plis et même séparation d'arrêt précoce que le 03b), pente glissante (famille F2 du 04e, vérifiée contre `np.polyfit`), deux architectures supplémentaires (CNN puis LSTM, LSTM avec attention), espaces de recherche Optuna.
  - `scripts/optimiser_reseaux.py` : étapes `verifier`, `nettoyer`, `optuna`, `confirmer`, `ablation`, `ensemble`, `final`, avec les règles de décision écrites dans le code avant les calculs. `scripts/nuit_04h.sh` enchaîne toutes les étapes (7 à 9 h estimées, tout le processeur).
  - Contrôle : la configuration de référence du 03b redonne le même RMSE de validation (8,9421) et les mêmes prédictions hors-pli à 5e-5 près.
  - État des études au 2026-11-06, 9 h 36 (RMSE de validation sur les plis 42, choisi sur ces mêmes plis donc optimiste, non confirmé) : LSTM 28 essais utiles sur 100, meilleur 7,60 (référence 8,94) ; CNN 1D 64 sur 80, meilleur 8,21 (référence 10,15).
  - Correction en cours de route : chaque processus fixe maintenant `OMP_NUM_THREADS`, `MKL_NUM_THREADS` et `OPENBLAS_NUM_THREADS` à 1. Avant, des travailleurs utilisaient jusqu'à 1,6 cœur et les 15 saturaient la machine.
- **Pourquoi** : les réglages des réseaux étaient fixés à l'avance, jamais optimisés (manque listé dans l'entrée du 2026-11-05, règle 11 d'`AGENTS.md`), et la méthode de choix des features du 04e n'avait pas été appliquée aux réseaux ; demande de Matisse.
- **Impact** :
  - Rien ne change dans `sorties/predictions/` ni dans la démo tant que l'étape `final` n'a pas tourné et que ses résultats n'ont pas été relus.
  - Le calcul occupe tout le processeur : il est lancé la nuit (`bash scripts/nuit_04h.sh`, journal `sorties/resultats/04h_nuit.log`).
  - Notebook 04h et résultats finaux pas encore écrits.

### 2026-11-05 — Démo : modèles à arbres finaux

- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-11-05
- **Quoi** : la démo utilise les modèles à arbres finaux de la Phase 4 (branche `phase-04/modele-final-demo`).
  - `src/config_modele.py` : 3 configurations finales (`CONFIG_XGBOOST_FINAL`, `CONFIG_LIGHTGBM_FINAL`, `CONFIG_RANDOM_FOREST_FINAL`), réglages Optuna recopiés du notebook 04g.
  - `scripts/generer_predictions_arbres.py` : la règle de choix des features de Benjamin est inchangée (réglages de base). Ensuite, si `ecart_initial_20` est retenu, le modèle final est réentraîné avec les réglages finaux (validation croisée refaite sur les mêmes plis). C'est lui qui écrit les fichiers de `sorties/predictions/`. Les résultats `05_*` (notebook 05) restent ceux des réglages de base.
  - `src/inference.py` : la démo lit la même configuration finale (`configuration_version_retenue`).
  - XGBoost final sur 1 cœur : avec `subsample` < 1, XGBoost ne construit pas les mêmes arbres selon le nombre de cœurs (FD001, machine à 16 cœurs : RMSE test 12,70 avec tous les cœurs, comme au 04g ; 12,73 avec 1 ; 12,78 avec 4). Sur 1 cœur, le résultat ne dépend plus de la machine.
  - Test FD001, contrôlé par le script (RMSE / score NASA / surestimés de plus de 20 cycles) : XGBoost 12,73 / 223,5 / 2 (avant : 13,10 / 237,0 / 2) ; LightGBM 12,76 / 234,6 / 3 (avant : 13,40 / 283,6) ; Random Forest 13,14 / 243,3 / 3 (avant : 14,27 / 301,9). Les chiffres à réglages de base (19,70 et 13,10) sont toujours retrouvés.
  - Tests anti-triche sur FD001 : 7 réussis, 2 sautés (LSTM et CNN 1D non entraînés sur cette machine au moment du test).
  - `app/vues/prediction_en_direct.py` : pendant la lecture, la courbe n'apparaissait qu'à la fin quand le calcul d'une image dépassait l'intervalle de 0,5 s (constaté avec XGBoost, LightGBM et Random Forest : environ 1 s pour 6 cycles). Streamlit relançait l'image avant que la courbe, dessinée en dernier, soit envoyée. Désormais, chaque image dessine d'abord (cartes et courbe), puis calcule les cycles suivants, dans un budget de 0,3 s (`BUDGET_CALCUL_S`). Vérifié avec ces 3 modèles et le processeur à 100 % : courbe en direct, au même cycle que les cartes. Sur une machine lente, la lecture ralentit au lieu de perdre la courbe.
- **Pourquoi** : la démo affichait des modèles à arbres avec les réglages de base, alors que le modèle final de la Phase 4 (04f) utilise les réglages Optuna.
- **Impact** :
  - FD002–FD004 régénérés avec les réglages finaux, mais pas encore relus. Ces réglages ont été cherchés sur FD001 seulement.
  - Le notebook 05 et l'entrée suivante citent encore les modèles à arbres de la démo à réglages de base (13,10 pour XGBoost).
  - Sur 100 moteurs test, l'écart avec le LSTM (12,29) n'est pas significatif (protocole du notebook 05, section G).

### 2026-11-05 — Démo Streamlit du prototype

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-11-05
- **Quoi** : démo Streamlit du prototype (branche `phase-04/demo-ben`, empilée sur `phase-04/modeles-ben`). Lancement : `streamlit run app/tableau_de_bord.py`.
  - Page « Tester un moteur » : un moteur de `test_FD00X.txt` est tiré au hasard (ou choisi) ; à chaque cycle reçu, XGBoost, LSTM et CNN 1D (au choix parmi les 6 modèles) prédisent la RUL **en direct** (`src/inference.py`) à partir des seuls cycles 1..t ; la vraie RUL (`RUL_FD00X.txt`) reste cachée jusqu'à la révélation. Règle d'alerte dans `src/alertes.py`.
  - Page « Comparer les modèles » : RMSE, score NASA, surestimés de plus de 20 cycles et alertes manquées au test, pour les 6 modèles et les 4 sous-jeux (fichiers de `sorties/predictions/`).
  - Les modèles de la démo sont les versions retenues de la PR des modèles (avec `ecartinit_20`) ; le nom affiché « XGBoost Phase 3 » devient « XGBoost » (version à 31 variables).
  - Section J du notebook 05 : la même démo dans le notebook (moteur mystère, prédiction en direct, révélation), puis lancement et arrêt de l'application.
  - Tests anti-triche (a) et (b) : la prédiction en direct au cycle t est égale aux prédictions précalculées pour les 24 couples sous-jeu × modèle (écart maximal 1,4e-14), et modifier les cycles après t ne la change pas. 28 tests pytest au total.
- **Pourquoi** : soutenance 2 (12/11) : montrer un prototype qui prédit la RUL de moteurs que les modèles n'ont jamais vus.
- **Impact** : `scripts/preparer_demo.py` régénère les prédictions et les modèles (non versionnés). Sur FD004, le CNN 1D reste proposé dans la démo malgré sa dégradation au test (voir l'entrée suivante).

### 2026-11-05 — Variable `ecartinit_20` sur les 6 modèles, protocole d'évaluation et littérature

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-11-05
- **Quoi** : la variable `ecartinit_20` de Matisse (notebook 04e : écart de chaque capteur lissé à sa moyenne sur les 20 premiers cycles du moteur) est ajoutée à `src/features.py` et `src/sous_jeux.py` (option `ecart_initial`, causale, calculée moteur par moteur ; un test le vérifie), puis testée sur nos 6 modèles. Le notebook 05 est réorganisé : partie 1 inchangée (sections A à E, 46 variables), section F (améliorations testées), G (protocole d'évaluation, FD001), H (littérature), I (synthèse).
  - Reproduction du XGBoost de Matisse : validation croisée 9,27 (moyenne de 3 graines de plis), test FD001 13,10 / score NASA 237,0, identiques au notebook 04e.
  - Règle de décision écrite avant les résultats : une amélioration est gardée si le RMSE de validation croisée FD001 baisse d'au moins 0,3 cycle et si le test de Wilcoxon apparié par moteur donne p < 0,05 ; le choix fait sur FD001 est appliqué tel quel à FD002–FD004.
  - Retenue pour les 5 modèles qui apprennent (la référence naïve n'utilise pas les variables). RMSE de validation croisée FD001, avant → après : Random Forest 16,96 → 10,19 ; XGBoost 16,87 → 9,36 ; LightGBM 16,85 → 9,35 ; LSTM 13,70 → 8,94 ; CNN 1D 16,96 → 10,05 (p ≤ 2,2e-13 pour chacun).
  - Fenêtre de 50 cycles pour les réseaux (idée tirée de DAST et STAGNN) : non retenue (CNN 1D : p = 0,41 ; LSTM avec la variable : 9,32 contre 8,94).
  - Test officiel FD001 (RMSE contre la RUL brute / contre la RUL plafonnée à 125, score NASA) : LSTM 12,29 / 11,37 / 228,7 (3 graines : 12,28 ± 0,25 / 11,26 ± 0,43) ; CNN 1D 12,74 / 12,38 / 346,4 ; XGBoost 13,10 / 11,88 / 237,0 ; LightGBM 13,40 / 12,13 / 283,6 ; Random Forest 14,27 / 13,03 / 301,9 ; référence naïve 43,07 / 41,94.
  - Test FD002 / FD003 / FD004, RMSE contre la RUL brute (contre la RUL plafonnée) : LSTM 22,57 (11,05) / 13,40 (11,93) / 23,55 (10,95) ; XGBoost 23,90 (11,47) / 12,24 (10,52) / 24,76 (12,57).
  - Protocole (FD001) : 5 baselines (moyenne, médiane, constante 125, aléatoire, Ridge), métriques de régression en validation et au test, erreur par tranche de RUL, classification pour N = 15, 30 et 50, comparaisons appariées des 21 paires de modèles. Les 5 modèles qui apprennent battent les baselines en RMSE, MAE, R² et score NASA ; sur les 100 moteurs test, aucune paire de modèles appris n'est significativement différente.
  - Littérature (H) : DCNN (Li et al., 2018) 12,61 sur FD001 avec les mêmes réglages (fenêtre 30, plafond 125) ; DAST (2022) 11,43 ; STAGNN (2023) 11,50. Les articles ne disent pas s'ils plafonnent la RUL vraie du test ; leurs chiffres FD002 et FD004, sous le plancher calculé pour une RUL brute, le suggèrent. Notre comparaison utilise donc la RMSE plafonnée, comme hypothèse.
  - `scripts/entrainer_deep_learning.py` : la mesure CPU contre MPS, qui faisait planter le script (code 139), ne se lance plus qu'avec l'option `--mesurer-appareils`.
  - Correction de l'entrée précédente : la branche comptait 27 tests pytest, et non 219 (nombre d'avant l'allègement) ; elle en compte maintenant 28, dont 3 dans la PR des modèles.
- **Pourquoi** : reprendre l'amélioration de Matisse sur tous nos modèles et appliquer le protocole d'évaluation (règle 11 d'`AGENTS.md`) avant la soutenance 2 ; demande de Benjamin.
- **Impact** :
  - Les versions retenues remplacent les versions de base dans `sorties/predictions/` ; la clé de fichier `xgboost_phase3` désigne maintenant la version à 31 variables (nom gardé pour le format des fichiers).
  - Limites : choix faits sur FD001 seulement ; hyperparamètres non réoptimisés pour les 31 variables ; un seul entraînement par modèle (3 graines pour les réseaux sur FD001) contre 10 dans les articles ; scalers min-max appris sur tout le train avant la validation croisée (écart à la règle 1.3 du protocole, sans information de cible).
  - Sur FD004, le CNN 1D retenu se dégrade au test (score NASA 446 374, 55 moteurs sur 248 surestimés de plus de 20 cycles) ; la validation croisée (11,60) ne le laissait pas prévoir. Constat fait sur le test, qui ne change pas le choix.
  - Encore manquant au protocole : optimisation des hyperparamètres des réseaux, courbes de validation et d'apprentissage complètes, protocole complet sur FD002–FD004.

### 2026-11-04 — Intégration de `main` et allègement de la branche

- **Qui** : Benjamin (avec Claude Code)
- **Date** : 2026-11-04
- **Quoi** : intégration de `main` (Phase 4 de Matisse) dans la branche `phase-04/prototype-ben`, puis allègement de la branche. Aucun fichier de Matisse n'est modifié.
  - Retirés, pour ne pas doubler ni contredire la Phase 4 de Matisse (notebook 04d : réglages XGBoost conservés) : la recherche Optuna (`src/optimisation.py`, `scripts/lancer_optuna.py`, résultats `04_optuna_*`), le modèle « XGBoost retenu » (alpha = 2,26) et l'ADR qui le proposait (`docs/decisions/0007-modele-retenu-penalite-surestimations.md`, jamais acceptée, dont le numéro était déjà pris par l'ADR-0007 de Matisse). L'expérience de pénalité des surestimations reste dans le notebook 05, sans modèle retenu.
  - Démo : application Streamlit réduite à 2 pages. « Tester un moteur » tire un moteur de test au hasard ; XGBoost Phase 3, LSTM et CNN 1D prédisent la RUL en direct à partir des seuls cycles reçus ; la vraie RUL reste cachée jusqu'à la révélation. « Comparer les modèles » montre un tableau et un graphique. La démo en ligne de commande (`src/demo.py`) est supprimée ; la règle d'alerte est déplacée dans `src/alertes.py`. Un test vérifie que l'inférence en direct est égale aux prédictions précalculées pour les 12 couples sous-jeu × modèle (écart maximal 1,4e-14).
  - Renommages, pour ne pas confondre nos notebooks avec les notebooks 04a–04e de Matisse : `notebooks/04b_sous_jeux_fd002_fd004.ipynb` devient [`notebooks/01b_sous_jeux_fd002_fd004.ipynb`](../notebooks/01b_sous_jeux_fd002_fd004.ipynb) (figures et résultats `04b_*` → `01b_*`), et `notebooks/04_comparaison_evaluation.ipynb` devient [`notebooks/05_comparaison_evaluation.ipynb`](../notebooks/05_comparaison_evaluation.ipynb) (`04_*` → `05_*`). Les liens des deux entrées suivantes pointent vers les anciens noms.
  - Chiffres inchangés après réexécution des notebooks 01b, 03b et 05 : XGBoost Phase 3 (CV 16,87 ; test 19,70 / score NASA 852,9), LSTM (CV 13,70 ; test 13,86 / 293,2), CNN 1D (CV 16,96 ; test 21,27 / 762,9). 219 tests pytest.
- **Pourquoi** : éviter les doublons et les contradictions avec la Phase 4 de Matisse fusionnée sur `main` ; une démo plus simple pour la soutenance (demande de Benjamin).
- **Impact** :
  - Nos comparaisons utilisent le XGBoost de la Phase 3 (test 19,70). Le XGBoost de Matisse avec la variable « écart à l'état initial » (notebook 04e : RMSE de validation 9,27, test 13,10) n'a pas été comparé au LSTM (test 13,86) moteur par moteur.
  - Le protocole d'évaluation (règle 11) n'est pas appliqué en entier au LSTM, au CNN 1D ni aux résultats par sous-jeu. Il manque : les baselines médiane, constante 125, aléatoire et Ridge ; les métriques de classification pour plusieurs N ; les courbes d'apprentissage ; l'optimisation des hyperparamètres des réseaux ; l'ablation de leurs entrées (dont la variable de Matisse).

### 2026-11-04 — Extension du prototype (FD002–FD004, deep learning, démo)
- **Qui** : Benjamin (avec Claude Code)
- **Quoi** : extension du prototype, sur la même branche.
  - Sous-jeux FD002–FD004 ([`notebooks/04b_sous_jeux_fd002_fd004.ipynb`](../notebooks/04b_sous_jeux_fd002_fd004.ipynb), `src/sous_jeux.py`) : 6 régimes opératoires pour FD002/FD004 (K-Means appris sur le train, silhouette 0,9997), un MinMaxScaler par régime, puis lissage et features par moteur ; FD001 reste identique bit à bit. Normalisation par régime en validation croisée : RMSE 16,41 contre 19,48 sans (FD002, XGBoost Phase 3). Test, XGBoost Phase 3 : FD002 27,23, FD003 18,09, FD004 28,24 ; 22 % (FD002) et 27 % (FD004) des moteurs test ont une RUL vraie supérieure au plafond de 125. Le XGBoost retenu (réglé sur FD001) est significativement moins bon que la Phase 3 sur le test de FD002 et FD004 (p ≤ 0,0002).
  - Deep learning ([`notebooks/03b_deep_learning_lstm_cnn.ipynb`](../notebooks/03b_deep_learning_lstm_cnn.ipynb), `src/deep_learning.py`) : fenêtres de 30 cycles, LSTM 2×64 et CNN 1D, réglages fixés à l'avance (non optimisés). FD001, mêmes 5 plis : RMSE CV LSTM 13,70, CNN 16,96, XGBoost Phase 3 16,87. Test FD001 : LSTM 13,86 / score NASA 293,2 / 8 surestimés / 0 alerte manquée, contre 19,70 / 852,9 / 9 / 7 pour XGBoost Phase 3 (p = 0,0009 sur l'erreur absolue par moteur) ; 3 graines : 14,22 ± 0,30. CNN 1D non différent de XGBoost (p ≥ 0,14) et instable selon la graine (17,3 à 21,3). Test LSTM sur FD002 / FD003 / FD004 : 25,45 / 16,80 / 26,14 (meilleur que XGBoost Phase 3 sur FD002 et FD004, non significatif sur FD003). Recalcul indépendant du test LSTM FD001 : mêmes chiffres ; fenêtres mélangées entre moteurs : RMSE 56,4.
  - Démo interactive Streamlit (`app/`, lancement : `streamlit run app/tableau_de_bord.py`), alimentée par un format commun de fichiers de prédictions (`src/contrat_predictions.py`, fichiers régénérés par `scripts/preparer_demo.py`, non versionnés).
  - Blocage et erreur de segmentation quand torch et xgboost tournent dans le même processus (trois copies d'OpenMP) : corrigé par torch sur 1 cœur et l'import de xgboost avant torch (`src/deep_learning.py`).
- **Pourquoi** : cahier des charges, section 5 (LSTM obligatoire, CNN 1D recommandé, FD001 puis FD002–FD004) ; soutenance 2 : démontrer un prototype qui prédit sur des moteurs jamais vus.
- **Impact** : l'ADR-0007 (proposée) ne couvre que le choix parmi les modèles à arbres ; le choix entre arbres et LSTM reste à décider par l'équipe. `docs/0X_*.md` et résumés Notion non rédigés (phases non validées).

### 2026-11-04 — Premier prototype de Phase 4 (comparaison de modèles, Optuna)
- **Qui** : Benjamin (avec Claude Code)
- **Quoi** : premier prototype de Phase 4, sur la branche `phase-04/prototype-ben` (non mergée).
  - Socle réutilisable : `src/features.py`, `src/evaluation.py`, `src/modeles.py`, `src/config_modele.py`, `src/optimisation.py` ; dans `src/preprocessing.py`, `DATA_DIR` devient un chemin absolu (seule modification). 125 tests pytest.
  - [`notebooks/04_comparaison_evaluation.ipynb`](../notebooks/04_comparaison_evaluation.ipynb), mêmes 5 plis `GroupKFold` pour tous les modèles : RMSE CV XGBoost 16,87, LightGBM 16,85, Random Forest 16,96, référence naïve 41,69. Écarts entre les trois modèles non significatifs (tests appariés sur le RMSE par moteur, 100 moteurs, p ≥ 0,58). Entraînement 5 plis : 3,9 s (XGBoost) contre 28 s (Random Forest).
  - Pénalité des surestimations placée dans l'apprentissage (perte quadratique asymétrique `alpha`, perte de forme NASA `h_sous`/`h_sur`), puis Optuna multi-objectif (RMSE CV, score NASA CV) : 160 essais, 3 études, TPE graine 42, règle de choix fixée avant le test (RMSE ≤ 1,05 × meilleur RMSE du front de Pareto, puis plus petit score NASA). Retenu : XGBoost, perte quadratique, `alpha` = 2,26 ([`docs/resultats/04_config_retenue.json`](resultats/04_config_retenue.json)). En CV, par rapport à la Phase 3 : surestimations > 20 cycles −36 % (p < 0,0001), score NASA −29 % (p = 0,007), RMSE 17,28 contre 16,87 (différence par moteur non significative, p = 0,67).
  - Test officiel, évalué une fois : retenu RMSE 19,73, score NASA 675,4, 9/100 surestimés de plus de 20 cycles, 7 alertes manquées (seuil 30 cycles, hypothèse de travail) ; Phase 3 : 19,70 / 852,9 / 9 / 7. Différence non significative sur 100 moteurs (p = 0,94) ; l'écart de score NASA vient presque entièrement du moteur 37 (sans lui : 646,1 contre 629,3). Résultat non concluant sur le test.
  - Perte de forme NASA une fois convergée (1 000 arbres) : moins bonne que la Phase 3 en CV, en RMSE comme en score NASA ; son bon résultat à 200 arbres tient à l'arrêt précoce, pas à la perte seule.
  - Changer les constantes 13/10 du score d'évaluation ne change aucune prédiction (score 852,9 → 0,13 pour un facteur 1 000) : ces constantes restent fixes pour évaluer.
  - Démo `python -m src.demo` (`entrainer`, `moteur`, `flotte`, `benchmark`) : préparation + prédiction d'un moteur en 35,6 ms au 95e centile (cible 200 ms), mesuré sous charge.
- **Pourquoi** : soutenance 2 du 12/11 : justifier XGBoost face à des alternatives mesurées (demande du coach, réunion du 29/10), tester la piste « pénaliser davantage les surestimations » et Optuna, disposer d'un prototype démontrable.
- **Impact** : dans le venv du projet (Python 3.13), la validation croisée de la Phase 3 donne 16,87 / 29 782,6 (doc de Phase 3 : 16,86 / 29 729,3, obtenus dans un autre environnement ; notebook 03 réexécuté identique au code refactoré). Chiffres de test de la Phase 3 inchangés. Branche à comparer avec le travail de Matisse avant toute intégration. `docs/04_evaluation.md` non rédigé (phase non validée).

### 2026-11-04 — Protocole d'évaluation obligatoire pour tout modèle
- **Qui** : Matisse (avec Claude Code)
- **Date** : 2026-11-04
- **Quoi** : création de [`docs/protocole_evaluation.md`](protocole_evaluation.md), un protocole d'évaluation obligatoire pour tout modèle. Il couvre le cadre de validation par moteur, 5 baselines (moyenne, médiane, constante 125, aléatoire, Ridge), 10 métriques de régression plus l'erreur par tranche de RUL, les métriques de classification sur la question « panne dans les N prochains cycles ? » (matrice de confusion, accuracy, précision, rappel, F1, ROC/AUC, précision-rappel), les diagnostics sur-apprentissage/sous-apprentissage (dont les courbes d'apprentissage), l'optimisation des hyperparamètres (grid search, random search, Optuna), les features justifiées par ablation, la comparaison statistique et le contenu minimal d'un rapport. Ajout de la règle 11 dans `AGENTS.md`, de l'[ADR-0007](decisions/0007-protocole-evaluation-obligatoire.md), et mise à jour de la ligne Phase 4 du tableau des phases. Aucun code ni aucun chiffre modifié.
- **Pourquoi** : revue de Matisse à partir du cours *Introduction to ML* (« Code cours 2 »). La Phase 3 n'avait été présentée qu'avec le RMSE et le score NASA, sans métrique de classification, sans optimisation des hyperparamètres, avec une seule famille de features et un seul modèle. Le diagnostic biais/variance et la baseline moyenne n'existaient que parce que la question avait été posée le 2026-10-21. Détail vérifié dans la section 0 du protocole.
- **Impact** : le XGBoost de la Phase 3 n'est pas considéré comme complètement évalué tant que le protocole ne lui a pas été appliqué. Les chiffres déjà publiés (RMSE test 19.70, score NASA 852.9) restent valables. Le seuil N de la lecture classification, le même que le seuil d'alerte resté ouvert depuis la Soutenance 1, reste à décider en équipe.

### 2026-10-21 — Situer l'erreur sur une échelle (Phase 3)
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : nouvelle section 13 de `notebooks/03_modelisation.ipynb` qui situe l'erreur par rapport à quatre références, sans réentraîner le modèle : échelle de la cible (RUL 0-125), baseline qui prédit toujours la RUL moyenne du train, R² (formule vérifiée contre `sklearn.metrics.r2_score` sur un pli) et besoin du sujet. Résultats : baseline 41.69 en validation croisée et 43.07 sur le test officiel, contre 16.86 et 19.70 pour XGBoost (2.5 et 2.2 fois mieux) ; R² train 0.931, validation 0.835, test 0.775 ; RMSE validation = 13.5 % de la plage de la cible. Le cahier des charges ne fixe aucune erreur acceptable chiffrée ; la seule référence chiffrée sourcée, le benchmark exploratoire du README (RMSE test 18.97), **n'est pas battue** (19.70, écart non testé statistiquement). Figure `docs/figures/03_echelle_erreur_baseline.png`, nouvelle section 7 et limite ajoutée dans `docs/03_modelisation.md`.
- **Pourquoi** : question de Matisse après le diagnostic biais/variance : « si les deux erreurs sont grandes, comment on sait qu'elles sont grandes pour notre sujet ? » — sans référence, les mots « haute » et « basse » du diagnostic n'avaient pas de sens chiffré. Des RMSE publiés en littérature pour FD001 ont été cherchés mais n'ont pu être confirmés que par des sources secondaires : non utilisés, conformément à la règle sur les chiffres non sourcés.
- **Impact** : aucun chiffre déjà publié ne change. Si la Soutenance 1 présente le XGBoost comme meilleur que le benchmark exploratoire, c'est faux sur le RMSE test (19.70 contre 18.97) ; seul le score NASA est meilleur (852.9 contre 1 053.9, non testé statistiquement). Pour la Phase 4 : fixer une erreur acceptable sourcée et mesurer l'erreur près de la panne.

### 2026-10-21 — Diagnostic biais/variance (Phase 3)
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : ajout d'un diagnostic biais/variance à `notebooks/03_modelisation.ipynb`. La boucle de validation croisée (section 7) calcule maintenant aussi le RMSE sur les moteurs appris (RMSE train), sans changer les chiffres de validation ; nouvelle section 12 avec trois mesures, toutes en validation croisée (jeu de test non utilisé) : écart train/validation par pli, courbe de validation sur `max_depth` (1 à 10) et sur `n_estimators` (1 à 1000 arbres, via `eval_set`). Résultats : RMSE train moyen **10.94** contre **16.86** en validation (écart +5.91, présent sur les 5 plis) ; le RMSE de validation le plus bas est obtenu avec `max_depth=3` (16.55) ou 90 arbres (16.72), soit au plus 0.31 de mieux que les réglages actuels, contre un écart-type d'environ 1.2 entre plis. Lecture : sur-apprentissage modéré mais peu coûteux ; la validation ne descend sous 16.5 avec aucun réglage, ce plancher vient des features ou du bruit des données, pas d'un modèle trop complexe. Réglages inchangés ; test officiel inchangé (19.70 / 852.9 / 9 sur 100). Trois figures ajoutées (`docs/figures/03_biais_variance_*.png`), `docs/03_modelisation.md` complété (nouvelle section 6, colonne RMSE train dans le tableau des plis, limites mises à jour), ligne Phase 3 du `README.md` mise à jour.
- **Pourquoi** : question de Matisse (« est-ce qu'on a comparé l'erreur train et l'erreur test pour voir si on a sur-appris ou sous-appris ? ») : vérification faite, aucune erreur train n'avait jamais été calculée en Phase 3, donc aucun diagnostic biais/variance n'était possible.
- **Impact** : aucun chiffre déjà publié ne change. Piste ajoutée pour la Phase 4 : tester un modèle plus simple (`max_depth=3` ou moins d'arbres) avec un test statistique. La Soutenance 1 peut citer l'écart train/validation (10.94 vs 16.86) si la question du sur-apprentissage est posée.

### 2026-09-30 — Ajout de time_cycles aux features (test d'ablation)
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : ajout de `time_cycles` (numéro du cycle en cours) aux features de `notebooks/03_modelisation.ipynb` : 46 features au lieu de 45. Décision prise sur un test d'ablation (nouvelle section 11 du notebook, validation croisée uniquement, jeu de test non utilisé) comparant 7 jeux de features : les colonnes glissantes (moyennes, écarts-types) n'améliorent pas le RMSE de façon mesurable (18.54 à 18.73 pour 15, 30 et 45 features, contre un bruit d'environ 1.3 entre plis), alors que `time_cycles` fait passer le RMSE moyen de 18.64 à 16.86 et le score NASA moyen de 62 279 à 29 729. « 15 capteurs + `time_cycles` » (16 features) fait aussi bien (16.95) — simplification possible en Phase 4. Nouveaux résultats sur le test officiel : **RMSE 19.70, score NASA 852.9, 9/100 moteurs surestimés de plus de 20 cycles** (contre 18.91 / 1082.6 / 14/100 à 45 features, commit `a97a82d`) — résultat mixte, non concluant avec 100 points. `docs/03_modelisation.md` réécrit en conséquence, figure de validation regénérée ; deux compréhensions de liste du notebook remplacées par des boucles explicites (règle du projet).
- **Pourquoi** : question soulevée par Matisse pendant la revue du code (« pourquoi 45 colonnes ? ») — vérifiée par un test plutôt que supposée. L'hypothèse initiale (« l'âge du moteur dit peu de chose sur la RUL ») s'est révélée fausse en validation croisée.
- **Impact** : les chiffres de la Soutenance 1 doivent être mis à jour (slides 1, 4, 5 et 10 : RMSE 19,70 ; score NASA 852,9 ; 9/100 surestimés ; RMSE moyen de validation croisée 16,86 ; 46 features). Les chiffres des Phases 1 et 2 sont inchangés.

### 2026-09-28 — Ajout de shuffle=True à GroupKFold
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : ajout de `shuffle=True, random_state=42` à `GroupKFold` dans `notebooks/03_modelisation.ipynb` — par défaut, `GroupKFold` répartit les moteurs entre les plis selon leur ordre d'apparition dans le fichier, pas au hasard, ce qui aurait pu biaiser la validation croisée si cet ordre correspondait à autre chose qu'un simple ordre de simulation (jamais vérifié jusqu'ici). Testé : avec le mélange, le RMSE moyen passe de 18.61 à 18.64 — écart négligeable, donc pas de biais cachés détecté, mais le mélange (graine fixe) est conservé pour ne plus avoir à le supposer. `docs/03_modelisation.md` mis à jour avec les nouveaux chiffres de plis (16.58/20.22/18.09/18.34/19.97, moyenne 18.64).
- **Pourquoi** : question soulevée par Matisse en apprenant le fonctionnement de `GroupKFold` (répartition déterministe par défaut, pas aléatoire) — vérifiée plutôt que supposée sans risque, conformément à la règle du projet.
- **Impact** : slide 4 de la Soutenance 1 (qui cite "RMSE moyen 18,17", puis "18,61") doit être mise à jour avec **18,64**. Les chiffres du test officiel (18,91 / 1082,6 / 14 sur 100) restent inchangés.

### 2026-09-28 — Ré-exécution dans le venv du projet (RMSE CV 18.17 → 18.61)
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : ré-exécution complète de `notebooks/03_modelisation.ipynb` dans un environnement différent (venv du projet, Python 3.14, après résolution d'un problème d'installation de xgboost). Les chiffres de validation croisée (`GroupKFold`) ont légèrement changé : RMSE moyen 18.61 (contre 18.17 lors du premier run), malgré `random_state=42` fixé — XGBoost parallélise la construction des arbres, et l'ordre des calculs flottants en parallèle n'est pas garanti identique d'un environnement à l'autre. Le modèle final et son évaluation sur le test officiel sont restés strictement identiques (RMSE 18.91, score NASA 1082.6, 14/100).
- **Pourquoi** : le notebook a été réexécuté pour vérifier qu'il tournait bien dans l'environnement réellement utilisé (le premier run avait eu lieu dans un environnement différent) — règle du projet : ne jamais committer un notebook dont l'exécution n'a pas été revérifiée.
- **Impact** : chiffre remplacé par celui de l'entrée du dessus (18.64) après l'ajout du `shuffle`.

### 2026-09-27 — Baseline Phase 3 : premier run (XGBoost, score NASA)
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : création de [`src/preprocessing.py`](../src/preprocessing.py) (fonctions réutilisables des Phases 1-2), puis [`notebooks/03_modelisation.ipynb`](../notebooks/03_modelisation.ipynb) : features par fenêtre glissante (moyenne/écart-type sur 5 cycles), score NASA implémenté et vérifié par calcul, XGBoost validé par `GroupKFold` par moteur (RMSE moyen 18.17, score NASA moyen 55 949.6 — voir l'entrée du 2026-09-28 ci-dessus pour la mise à jour de ce chiffre), puis évalué sur le jeu de test officiel `test_FD001.txt`+`RUL_FD001.txt` : **RMSE 18.91, score NASA 1082.6, 14/100 moteurs surestimés de plus de 20 cycles**. Documenté dans [`docs/03_modelisation.md`](03_modelisation.md), figure de validation `docs/figures/03_predictions_vs_vraies_rul_test.png`. Tableau des phases (`README.md`) et "État actuel du projet" (`AGENTS.md`) mis à jour.
- **Pourquoi** : remplacer les chiffres invérifiables utilisés (par erreur) dans le support de Soutenance 1 — voir l'entrée du 2026-09-27 sur la mise en garde baseline ci-dessous — par un résultat obtenu avec du code présent dans le repo aujourd'hui, reproductible par quiconque exécute le notebook.
- **Impact** : aucun sur le pipeline des Phases 1-2 (réutilisé tel quel via `src/preprocessing.py`, vérifié identique par exécution). La colonne "aujourd'hui" de la slide 1 et le chiffre de la slide 4 de la Soutenance 1 peuvent maintenant être corrigés avec ces valeurs sourcées.

### 2026-09-27 — Rédaction du rapport de Phase 2
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : rédaction de [`docs/02_target_engineering.md`](02_target_engineering.md) (rapport de Phase 2), mise à jour du tableau des phases dans `README.md` et de l'"État actuel du projet" dans `AGENTS.md` (Phase 2 : ✅ Terminée).
- **Pourquoi** : dernière étape du déroulé obligatoire de phase (`AGENTS.md`) — documentation technique écrite seulement après validation explicite de la phase, jamais avant.
- **Impact** : aucun sur le code ; Phase 3 a pu démarrer ensuite.

### 2026-09-27 — Phase 2 validée : calcul et plafonnement de la RUL
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : [`notebooks/02_target_engineering.ipynb`](../notebooks/02_target_engineering.ipynb) — calcul de la vraie RUL par cycle sur `train_FD001.txt` (`dernier_cycle_du_moteur − cycle_actuel`, vérifié sur le moteur 1 : RUL = 0 exactement au dernier cycle), puis plafonnement à 125 cycles (Piecewise Linear RUL). Argument du plafond vérifié empiriquement plutôt qu'affirmé : sur 3 moteurs (1, 50, 100), `sensor_11` est nettement plus stable en début de vie (RUL > 125, écart-type ≈ 0,09–0,12) qu'en fin de vie (RUL ≤ 125, écart-type ≈ 0,22–0,26, soit 2 à 2,7× plus dispersé), avec une dérive de moyenne de +0,29 à +0,33. Validation visuelle : RUL brute vs plafonnée sur le moteur 1 (`docs/figures/02_rul_brute_vs_plafonnee_moteur1.png`) et signal des 3 moteurs (`docs/figures/02_signal_3_moteurs_sensor11.png`).
- **Pourquoi** : cahier des charges, section Phase 2 — capping à 125 cycles avec validation attendue (visu RUL brute vs cappée). L'argument "signal plat en début de vie" est vérifié sur des données réelles plutôt que repris tel quel de la littérature communautaire.
- **Impact** : aucun sur `main` à l'époque (travail sur branche `phase-02/target-engineering`, mergée depuis). La slide de soutenance "Zoom 1, notre plus-value" sera reconstruite à partir de ce résultat réel, à la place de l'ancien benchmark exploratoire non reproductible.

### 2026-09-27 — Mise en garde sur le benchmark baseline (README, état de l'art)
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : ajout d'une mise en garde explicite dans le `README.md` (section "Benchmark de référence") et `docs/00_etat_de_l_art.md` : le notebook baseline exploratoire (supprimé, ADR-0006) ne doit plus jamais servir à dériver une nouvelle statistique ou justifier une décision — seuls les 6 chiffres déjà publiés (RMSE/score NASA) restent utilisables tels quels.
- **Pourquoi** : en préparant la Soutenance 1, un chiffre dérivé de ce benchmark ("16/100 moteurs surestimés de plus de 20 vols") a été mis sur une slide sans code reproductible ni source vérifiable — impossible à défendre devant un jury. Plutôt que de reconstruire ce vieux notebook pour vérifier un chiffre ponctuel, décision de repartir sur un vrai résultat de Phase 2 (voir entrée ci-dessus) pour la slide concernée.
- **Impact** : aucun sur le pipeline ML/données.

### 2026-09-23 — Utiliser scikit-learn pour la normalisation (Phase 1)
- **Qui** : Matisse (avec Codex ; push et documentation par Claude Code après un crash de Codex avant le push)
- **Date** : 2026-09-23
- **Quoi** : dans [`notebooks/01_eda_preparation.ipynb`](../notebooks/01_eda_preparation.ipynb), l'étape de normalisation (min-max et standardisation) repasse d'une boucle manuelle (calcul direct de min/max ou moyenne/écart-type) à `MinMaxScaler`/`StandardScaler` de scikit-learn. Résultats numériques identiques (mêmes formules) — vérifié par ré-exécution complète du notebook à froid (0 erreur, min=0/max=1 confirmés sur les 15 capteurs). Documentation technique mise à jour en conséquence : [`docs/01_eda_preparation.md`](01_eda_preparation.md).
- **Pourquoi** : l'objet `scaler` retourné par `fit` conserve les paramètres appris sur `train` — nécessaire pour appliquer plus tard la même transformation à `test_FD001.txt` via `.transform()` sans réapprendre de paramètres sur le test (fuite de données sinon). `scikit-learn` était déjà une dépendance déclarée du projet (`requirements.txt`, prévue pour la Phase 3).
- **Impact** : aucun sur la décision déjà actée (min-max retenu) ni sur les valeurs produites ; changement d'implémentation uniquement.

### 2026-09-23 — Phase 1 validée : rapport et figures
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : Phase 1 validée — [`docs/01_eda_preparation.md`](01_eda_preparation.md) rédigé, avec les deux figures de vérification (`docs/figures/01_normalisation_comparaison_minmax_standard.png`, `docs/figures/01_lissage_moteur1_sensor11.png`) sauvegardées séparément puisque `nbstripout` nettoie les outputs du notebook à chaque commit. Tableau des phases du README et `AGENTS.md` mis à jour (Phase 1 : ✅ Terminée).
- **Pourquoi** : dernière étape du déroulé obligatoire de phase (`AGENTS.md`) — documentation technique écrite seulement après validation explicite de la phase, jamais avant.
- **Impact** : aucun sur le code ; Phase 2 peut démarrer.

### 2026-09-23 — Fin des étapes techniques de la Phase 1 (normalisation, lissage)
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : dans [`notebooks/01_eda_preparation.ipynb`](../notebooks/01_eda_preparation.ipynb), fin des étapes 2/3 et 3/3 de la Phase 1. Normalisation : comparaison empirique min-max vs `StandardScaler` sur les 15 capteurs (histogrammes de `sensor_9`/`sensor_11`) — les deux sont des transformations linéaires, aucune ne change la forme d'une distribution ; `sensor_9`/`14`/`8` montrent des valeurs extrêmes réelles (z-score jusqu'à +8.12 en standardisé). Min-max retenu : coût nul pour les modèles à arbres de la Phase 3, entrées bornées adaptées au LSTM prévu ensuite, hypothèse gaussienne de la standardisation de toute façon mise à mal par nos données. Lissage : moyenne mobile (fenêtre 5 cycles), appliquée moteur par moteur (masque booléen sur `unit_number`) pour ne jamais mélanger deux moteurs, causale par construction (`pandas.rolling()` ne regarde que le passé) pour rester valide sur le jeu de test.
- **Pourquoi** : cahier des charges, section Phase 1 (normalisation par capteur, lissage du signal) — méthodes choisies et justifiées plutôt qu'appliquées par défaut, avec vérification empirique sur les vraies données avant de trancher entre min-max et standardisation.
- **Impact** : aucun sur `main` (travail sur branche de phase à l'époque). Coût accepté : le choix min-max n'est pas prouvé optimal, seulement argumenté — à revalider en Phase 4 avec un vrai chiffre (RMSE / score NASA) si le LSTM performe mal sur les capteurs asymétriques identifiés.

## Historique

<!-- Nouvelle entrée en haut, même format que ci-dessus (Qui / Date / Quoi / Pourquoi / Impact). -->

### 2026-09-23 — Suppression du notebook baseline exploratoire
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : suppression du notebook `notebooks/exploration/baseline_fd001_v0.ipynb`, qui remplace la décision d'archivage prise dans ADR-0002. Références corrigées dans `README.md`, `AGENTS.md` et `docs/00_etat_de_l_art.md`. Détail : [ADR-0006](decisions/0006-suppression-baseline-exploratoire.md).
- **Pourquoi** : le chiffre de référence qu'il contenait (RMSE 18.97, score NASA 1053.9) est déjà dupliqué dans le README et `00_etat_de_l_art.md` depuis la Phase 0 — le fichier n'était donc plus la seule source de ce résultat, et sa présence pouvait laisser croire à tort qu'il fait partie du pipeline actif.
- **Impact** : aucun sur le pipeline ML/données (le fichier n'a jamais été repris comme code, seulement comme référence chiffrée). Coût accepté : le code source de ce résultat n'est plus auditable/ré-exécutable directement dans le repo (reste récupérable via l'historique git).

### 2026-09-23 — Assouplissement temporaire du workflow git
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : revue obligatoire et PR suspendues tant que Matisse est seul contributeur actif au code, merge/push direct sur `main` autorisé. Détail : [ADR-0005](decisions/0005-assouplissement-workflow-git-periode-solo.md).
- **Pourquoi** : le workflow d'équipe (branche + PR + revue) suppose un second relecteur disponible ; en l'absence des deux autres contributeurs code, exiger une revue n'apportait aucune relecture réelle, juste de la friction.
- **Impact** : aucun sur le pipeline ML/données. Le workflow complet redevient obligatoire dès qu'un autre contributeur recode sur le projet (condition posée dans l'ADR elle-même).

### 2026-09-22 — Démarrage Phase 1 : détection des capteurs constants
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : [`notebooks/01_eda_preparation.ipynb`](../notebooks/01_eda_preparation.ipynb) (branche `phase-01/eda-preparation`, pas encore mergée) : chargement de `train_FD001.txt` et détection des capteurs à variance nulle. Un premier critère naïf (`variance == 0`) s'est révélé insuffisant — vérifié en croisant avec `nunique()` : `sensor_5` et `sensor_16` sont réellement constants mais leur variance calculée tombe à ≈1e-29/1e-35 (erreur d'arrondi flottant, pas 0 exact) — remplacé par le critère `nunique() == 1`, fiable. Résultat : 6 capteurs constants (`sensor_1, 5, 10, 16, 18, 19`), 15 capteurs informatifs conservés sur 21.
- **Pourquoi** : première étape de la Phase 1 (cahier des charges, section Phase 1) — retirer les capteurs non informatifs avant normalisation et lissage.
- **Impact** : aucun sur le pipeline de modélisation (pas encore commencé) ; travail encore sur une branche de phase, pas sur `main`.

### 2026-09-22 — Phase 0 validée
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : [`docs/00_etat_de_l_art.md`](00_etat_de_l_art.md) rédigé à partir d'une lecture complète de Saxena et al. (2008) et de la veille communautaire déjà présente dans le cahier des charges. Une équation du papier (indice de santé `h(t)`) s'est révélée corrompue par l'extraction automatique du PDF — vérifié en la recalculant numériquement (elle diverge hors de [0,1]) — donc non reproduite dans le doc, remplacée par une description qualitative.
- **Pourquoi** : Phase 0 = pré-requis avant tout code (cahier des charges, Section 5). La fonction de score NASA, elle, a été vérifiée numériquement et confirmée cohérente (retard pénalisé ~2x plus qu'avance à écart égal) — c'est celle-là qui compte pour la Phase 4.
- **Impact** : aucun sur le code ; Phase 1 a pu démarrer.

### 2026-09-22 — Correction : main n'est pas protégée techniquement
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : correction de `AGENTS.md`/`CONTRIBUTING.md`, qui affirmaient à tort que `main` était protégée techniquement. En tentant de configurer un ruleset GitHub, découverte que GitHub Free n'applique pas ces règles sur un dépôt privé — le ruleset créé est inactif. Décision : rester privé, sans protection technique, discipline d'équipe à la place. Détail : [ADR-0004](decisions/0004-pas-de-protection-technique-main.md).
- **Pourquoi** : ne pas laisser une doc affirmer une protection qui n'existe pas — exactement le genre de fausse confiance qu'on avait identifié comme dangereux avec les journaux individuels (ADR-0003), ici appliqué à une garantie technique plutôt qu'à un historique.
- **Impact** : aucune barrière technique contre un push direct sur `main` — repose entièrement sur le fait que les 3 personnes qui codent suivent la convention documentée dans `CONTRIBUTING.md`.

### 2026-09-22 — Hook pre-commit (nbstripout)
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : ajout d'un hook git local (`pre-commit` + `nbstripout`, voir `.pre-commit-config.yaml`) qui nettoie automatiquement les outputs des cellules de notebook avant chaque commit. Testé en local (notebook avec output → outputs vidés au commit, confirmé).
- **Pourquoi** : sans ça, un notebook Jupyter exécuté par 3 personnes différentes produit des diffs énormes et des conflits git sans rapport avec le vrai changement de code — dette technique identifiée avant même la Phase 0.
- **Impact** : chaque personne doit lancer `pre-commit install` une fois après avoir cloné/pull (documenté dans `CONTRIBUTING.md`/`README.md`) ; aucun changement sur le pipeline ML/données.

### 2026-09-22 — Abandon des journaux individuels
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : suppression de `docs/journal/` (5 fichiers vides + celui de Matisse) et introduction de `docs/decisions/` (ADR). Détail et raisons complètes : [ADR-0003](decisions/0003-abandon-journaux-individuels.md).
- **Pourquoi** : les journaux individuels contredisaient une règle déjà actée (ne jamais déduire le niveau de quelqu'un d'un historique écrit) et risquaient de dériver vers la complaisance, rédigés par un assistant dont la consigne est d'être encourageant — problématique pour un dépôt public en portfolio.
- **Impact** : aucun sur le pipeline ML/données ; réduction du nombre de fichiers de process à maintenir.

### 2026-09-21 — Mise en place du suivi d'avancement (journaux individuels, depuis retirés — voir ADR-0003)
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : ce fichier et un journal personnel par membre de l'équipe dans `docs/journal/`.
- **Pourquoi** : pour que n'importe quel membre de l'équipe reprenne une session Claude Code sans perdre le fil, et pour garder une trace de pourquoi chaque changement a été fait.
- **Impact** : aucun sur le pipeline ML/données. Le volet "journaux individuels" a été retiré le lendemain — voir l'entrée du 2026-09-22 ci-dessus.

### 2026-09-21 — Fondations du projet
- **Qui** : Matisse (avec Claude Code)
- **Quoi** : arborescence initiale (`CLAUDE.md`, `CONTRIBUTING.md`, `CONTRIBUTORS.md`, `docs/cahier_des_charges.md`, `docs/00_brief_original.md`), workflow git d'équipe (branches par phase, PR obligatoire, revue), archivage de `baseline_fd001.ipynb` en `notebooks/exploration/` comme benchmark de référence (RMSE test 18.97, score NASA test 1053.9).
- **Pourquoi** : poser un process d'ingénierie rigoureux avant de commencer la Phase 0, avec une équipe de 6 dont 3 poussent du code.
- **Impact** : aucun changement sur le pipeline ML ; fondation du process de travail.
