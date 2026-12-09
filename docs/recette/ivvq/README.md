# Recette IVVQ d'Aero Predict

**IVVQ** = **I**ntégration, **V**érification, **V**alidation, **Q**ualification. Chaque lettre pose une question différente sur le produit. Ce dossier donne, pour chacune, les tests qui y répondent et leur résultat.

| Lettre | Question | Document |
|---|---|---|
| **I** : Intégration | Les composants assemblés fonctionnent-ils ensemble ? | [1_integration.md](1_integration.md) |
| **V** : Vérification | A-t-on construit le produit conformément aux exigences écrites ? | [2_verification.md](2_verification.md) |
| **V** : Validation | A-t-on construit le **bon** produit, celui qui sert vraiment au responsable de maintenance ? | [3_validation.md](3_validation.md) |
| **Q** : Qualification | Le produit fonctionne-t-il dans les conditions réelles (machine de démonstration, environnement, temps de réponse, panne) ? | [4_qualification.md](4_qualification.md) |

Les autres documents du dossier :

| Document | Contenu |
|---|---|
| [anomalies.md](anomalies.md) | Les 10 défauts trouvés par ces tests (ANO-01 à ANO-10), leur gravité et leur statut |
| [audit_tests.md](audit_tests.md) | Les 27 fichiers de tests qui existaient déjà, rangés par lettre, avec ce qui leur manquait |
| [campagnes.md](campagnes.md) | L'historique daté de chaque campagne et de chaque lancement, avec ses chiffres |

## Deux sortes de tests

- **Tests automatiques** (identifiants INT-**A**01, VER-**A**01, VAL-**A**01, QUA-**A**01…) : du code, dans [`tests/ivvq/`](../../../tests/ivvq/), un fichier par lettre. Ils se relancent en une commande : `python -m pytest tests/ivvq -v` (1 min 30 à 2 min 30 sous Windows avant l'ajout de VAL-A10 à VAL-A17 ; 12 s sous macOS avant cet ajout ; 2 min 31 s sous macOS au commit `80cda8d`). Depuis le 2026-12-09, la colonne `tests` de [`docs/exigences/exigences.csv`](../../exigences/exigences.csv) cite 28 des 80 exigences avec leurs tests IVVQ (chercher `ivvq`) : la [matrice de conformité](../matrice_conformite.md) tient donc compte de cette suite, ce qui n'était pas le cas avant.
- **Fiches de test** (INT-01, VER-01, VAL-01, QUA-01…) : un essai joué par une personne, ou par l'agent, avec un résultat observé. Certaines ne peuvent être jouées que par un humain : un utilisateur qui n'a pas codé l'application, un tiers qui installe le projet, une signature.

Les deux se complètent : un test automatique ne remplace pas un utilisateur, et une fiche ne se rejoue pas à chaque modification.

## Bilan au 2026-12-09, macOS (Apple M5 Pro)

Après les changements du 2026-12-09 (nouveaux scénarios VAL-A10 à VAL-A17, tests existants renforcés), mesuré au commit `0d7a008`, puis au commit `80cda8d` avec les mêmes résultats. **Mis à jour au commit `a5b16ef`** (après fusion de la branche de la finale `3699aff`) : VAL-A03 du LSTM passe sur les 4 sous-jeux depuis l'intervalle calibré de la PR 24, d'où 2 échecs attendus au lieu de 4 ; le tableau ci-dessous donne cet état, les précédents sont dans l'[historique des campagnes](campagnes.md). Les modifications ont été faites par des agents (Claude Code), relues par un agent, et ne sont **pas relues par un membre de l'équipe**.

| Lettre | Tests automatiques | Fiches : OK | Partiel | KO | Non fait |
|---|---|---|---|---|---|
| I : Intégration | 4 réussis sur 4 | 2 | 1 | 0 | 1 |
| V : Vérification | 8 tests (17 cas), réussis | 8 | 2 | 1 | 1 |
| V : Validation | 18 tests (28 cas) : 26 réussis, 2 échecs attendus | 0 | 0 | 0 | 6 |
| Q : Qualification | 7 tests (55 cas), réussis | 3 | 1 | 1 | 3 |
| **Total** | **104 cas : 102 réussis, 2 échecs attendus, 0 échec** | **13** | **4** | **2** | **10** |

Ce que ce bilan ne dit pas : les 4 modèles XGBoost « sans origine » se relisent sous macOS (QUA-A02 réussit), ce qui n'est pas le cas sous Windows ([ANO-02](anomalies.md)). Les fiches (colonnes de droite) n'ont pas été rejouées le 2026-12-09 sous macOS : ce sont celles du bilan Windows ci-dessous.

| Mesure (macOS, `0d7a008`) | Résultat |
|---|---|
| `pytest tests` (suite complète, machine chargée) | 636 réussis, 4 échecs attendus, 0 échec, 0 sauté, 496 s |
| `pytest tests/ivvq` | 100 réussis, 4 échecs attendus (I 4, V 17, Validation 13 + 4 échecs attendus, scénarios 11, Q 55) |
| copie du dépôt sans artefacts (modèles à arbres et sorties absents) | 470 réussis, 120 sautés, 3 échecs attendus, 0 échec (même résultat au commit `80cda8d`, 127 s) |
| `pytest tests/ivvq` sur le commit `63c33b0` (avant les changements) | 87 réussis, 2 échecs attendus (VAL-A02 FD004, VAL-A04), 0 échec, 12 s |
| `pytest tests` (suite complète) sur le commit `80cda8d` | 640 tests : 636 réussis, 4 échecs attendus, 0 échec, 0 sauté, 408 s ; `tests/ivvq` seul : 100 réussis, 4 échecs attendus, 151 s |
| `pytest tests` (suite complète) sur le commit `a5b16ef`, après fusion de la branche de la finale | 828 tests : 826 réussis, 2 échecs attendus (VAL-A02 FD004, VAL-A04), 0 échec, 0 sauté, 411 s ; dont `tests/ivvq` : 102 réussis, 2 échecs attendus |

Les rappels de l'alerte par le produit (LSTM retenu, dernier cycle observé) : FD001 25/25, FD002 61/61, FD003 19/20, FD004 48/53.

## Bilan au 2026-12-09 (poste Windows de l'équipe, version antérieure des tests)

Mesuré avant l'ajout de VAL-A10 à VAL-A17 et avant le renforcement de VAL-A01 à VAL-A09. Non relancé depuis.

| Lettre | Tests automatiques | Fiches : OK | Partiel | KO | Non fait |
|---|---|---|---|---|---|
| I : Intégration | 4 réussis sur 4 | 2 | 1 | 0 | 1 |
| V : Vérification | 8 réussis sur 8 (17 cas) | 8 | 2 | 1 | 1 |
| V : Validation | 9 (13 cas) : 7 réussis, 2 avec un échec attendu | 0 | 0 | 0 | 6 |
| Q : Qualification | 7 (55 cas) : 51 cas réussis, 4 en échec attendu | 3 | 1 | 1 | 3 |
| **Total** | **28 tests, 89 cas : 83 réussis, 6 en échec attendu, 0 échec** | **13** | **4** | **2** | **10** |

Un **échec attendu** est une vraie limite du produit, mesurée et écrite avec son chiffre ; le critère n'a pas été assoupli pour faire passer le test. Les 6 : le rappel des alertes sur FD004 (48 moteurs sur 53), le numéro de cycle 2e élément le plus influent de l'explication, et les 4 modèles XGBoost « sans origine » illisibles sous Windows ([ANO-02](anomalies.md)).

## Ce qu'il faut retenir pour le jury

- **Validation** : si le responsable de maintenance décide sur la borne basse de la fourchette, **aucun moteur proche de la panne ne passe**, avec les trois arbres comme avec le modèle retenu (LSTM, intervalle calibré depuis la PR 24 ; 159 moteurs proches de la panne, 4 sous-jeux). Corrigé le 2026-12-09 : avant la PR 24, la borne basse du LSTM laissait passer 1 moteur sur FD003 et 1 sur FD004. Coût mesuré, pas un critère : décider sur cette borne basse donne 38 fausses alertes sur 548 moteurs sains, contre 8 en décidant sur la RUL prédite seule, qui laisse en revanche passer 1 moteur dangereux sur FD003 et 5 sur FD004 (moteurs 15, 42, 73, 77 et 123). **Le choix entre les deux est une décision d'équipe, non tranchée** ([détail](3_validation.md)).
- **Validation, application jouée** : depuis le 2026-12-09, la Validation fait tourner l'application elle-même et l'API (VAL-A10 à VAL-A17, scénarios de la fiche 314, dont deux contrôles négatifs : un moteur sain et un moteur en cours de vie loin de la panne ne déclenchent pas d'alerte). Avant, les tests VAL-A n'appelaient que le code d'inférence du produit.
- **Qualification, test « 737 MAX / MCAS »** : capteurs les plus influents figés sur un moteur à 7 cycles de la panne, l'alerte part toujours.
- **Qualification, test « Ariane 5 »** : le premier essai sous Windows a trouvé 10 anomalies, dont une qui faisait **planter le rejeu devant le jury** (ANO-10, corrigée).
- **Vérification indépendante** : le RMSE (11,16) et le score NASA (227,2) publiés ont été recalculés à la main depuis les fichiers bruts, sans le code qui les avait produits.

## Priorité des tests selon le risque

Grille du cours IVVQ (impact d'une défaillance × fréquence d'usage). L'effort de test va d'abord aux fonctions critiques.

| Fonction | Impact d'une défaillance | Usage | Priorité | Tests et fiches |
|---|---|---|---|---|
| Alerte de maintenance (une alerte manquée laisse voler un moteur trop longtemps) | Sécurité | Fréquent | **Critique** | INT-A01, VER-A06, VAL-A01, VAL-A02, VAL-A03, VAL-A10, VAL-A11, VAL-A14, VAL-A15, VAL-A16, QUA-A05 ; INT-01, VER-06, VAL-01, QUA-07 |
| RUL prédite sans surestimation dangereuse (score NASA) | Sécurité | Fréquent | **Critique** | VER-A01, VER-A02, VAL-A05, VAL-A13 ; VER-04, VAL-02 |
| Refus des entrées invalides (domaine de validité) | Prédiction absurde | Fréquent | **Critique** | VER-A07, VAL-A07 ; VER-07, VAL-06 |
| Panne d'un modèle (fichier abîmé) | Plus de prédiction | Rare | Modérée | QUA-A02, QUA-A06, VAL-A17 ; VER-08, QUA-06 |
| Estimation d'un moteur inconnu (mode « sans origine ») | Prédiction moins fiable | Moyen | Modérée | VAL-A06, VAL-A08, VAL-A15, VAL-A16 ; VAL-05 |
| Explication par capteur, comparaison des modèles | Compréhension | Moyen | À surveiller | VAL-A04, VAL-A09, VAL-A12 ; VER-03, VAL-03, VAL-04 |

## Ce qui reste à faire par l'équipe

1. Jouer les 6 fiches de **Validation** (VAL-01 à VAL-06) avec un membre qui n'a pas codé l'application.
2. **Répéter la démonstration** sur le PC du 2026-12-17, avec son plan B (QUA-06), et rejouer le bouton « Saboter les vols futurs » (VER-02).
3. Faire installer le projet par un tiers (QUA-01) et lancer réellement `docker compose up` (INT-04).
4. Relire les 7 exigences vérifiées par relecture (VER-12), puis signer le procès-verbal de recette (QUA-08).
5. Corriger [ANO-02](anomalies.md), le format de sauvegarde des modèles XGBoost « sans origine » (module de Benjamin).

**Indépendance** : ces tests ont été écrits par des agents IA (Claude Code). Les changements du 2026-12-09 ont été relus par un agent, qui a cassé le produit exprès (mutants) pour voir quels tests restaient verts. Aucun membre de l'équipe ne les a encore relus.
