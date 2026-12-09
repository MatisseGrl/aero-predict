# Audit des tests existants

Chacun des 27 fichiers de `tests/` (hors `tests/ivvq/`) a été relu et rangé selon la lettre IVVQ à laquelle il répond. La dernière colonne indique ce qui manquait, et le test IVVQ qui le comble.

[← Retour à l'index IVVQ](README.md)

## Constat

Avant la suite IVVQ :
- la **Validation** n'avait **aucun** test : rien ne jugeait le produit sur le besoin du responsable de maintenance. Précision du 2026-12-09 : « aucun test » veut dire aucun test d'identifiant VAL-A ; des fichiers de `tests/` (listés plus bas) testaient déjà les fonctions d'alerte, d'intervalle et d'explication ; ce qui manquait est un scénario d'usage jugé sur la vraie RUL de la NASA ;
- l'**Intégration** n'avait ni chaîne complète jusqu'à la GMAO simulée, ni test d'écriture du contrat de prédictions ;
- la **Qualification** ne vérifiait ni la relecture des modèles sur une autre plateforme, ni l'environnement installé, ni la portabilité du code. La suite ne démarrait même pas sous Windows ([ANO-01](anomalies.md)).

Même après l'ajout des tests VAL-A01 à VAL-A09, la Validation restait sans test de l'application elle-même : l'application n'était pas pilotée par un test VAL-A avant VAL-A10 (2026-12-09).

La **Vérification** était déjà bien couverte, fonction par fonction. Il lui manquait le recalcul indépendant des chiffres publiés.

## Fichier par fichier

Niveaux : **unitaire** (une fonction), **intégration** (plusieurs modules ensemble), **système** (l'application ou l'API entière), **acceptation** (les exigences elles-mêmes).

| Fichier de `tests/` | Tests | Niveau | Lettre | Ce qui manquait → test IVVQ ajouté |
|---|---|---|---|---|
| `test_preprocessing.py` | 18 | unitaire | V | vérification indépendante de la cible et des capteurs retirés → VER-A03, VER-A04 |
| `test_features.py` | 17 | unitaire | V | aucun (intégration déjà prouvée par `test_anti_triche.py`) |
| `test_evaluation.py` | 16 | unitaire | V | recalcul indépendant des chiffres publiés → VER-A01, VER-A02 |
| `test_alertes.py` | 11 | unitaire | V | chaîne jusqu'à la GMAO → INT-A01 ; décision de l'utilisateur → VAL-A01, VAL-A02 |
| `test_contrat_predictions.py` | 26 | unitaire | V | écriture puis relecture → INT-A02 |
| `test_entrees_invalides.py` | 30 | unitaire | V | bornes exactes du domaine de validité → VER-A07 ; correction par l'utilisateur → VAL-A07 |
| `test_lecture.py` | 4 | unitaire | V | minuteur dans un vrai navigateur → fiche VER-01 |
| `test_incertitude.py` | 13 | unitaire | V | aucun manque bloquant |
| `test_reference_plateforme.py` | 8 | unitaire | Q (plateforme simulée) | relecture réelle sur la plateforme → QUA-A02 ; pas de référence Windows ([ANO-09](anomalies.md)) |
| `test_fenetres_paresseuses.py` | 2 | intégration | V | aucun |
| `test_evaluation_sous_jeu.py` | 7 | intégration | I | aucun |
| `test_journal.py` | 16 | intégration | I, V | aucun |
| `test_intervalle.py` | 16 | intégration | V | usage de la fourchette pour décider → VAL-A03 |
| `test_explicabilite.py` | 7 | intégration | V | crédibilité physique de l'explication → VAL-A04, VAL-A09 |
| `test_robustesse.py` | 11 | intégration | V | panne combinée sur un moteur proche de la panne → QUA-A05 |
| `test_sans_origine.py` | 69 | intégration | V, I | moteur repris en cours de vie → VAL-A06 ; relecture sous Windows → QUA-A02 |
| `test_remplacement.py` | 12 | intégration | I | aucun (scénario de remplacement d'un composant) |
| `test_mesures.py` | 37 | intégration | Q | ne démarrait pas sous Windows ([ANO-01](anomalies.md), corrigée), ce qui cachait le plantage du rejeu pour le jury ([ANO-10](anomalies.md), corrigée) ; latence sur cette machine → QUA-A04 |
| `test_protocole_reseaux.py` | 15 | intégration | V | aucun |
| `test_anti_triche.py` | 7 | système | V, I | causalité par suppression du futur → VER-A05 |
| `test_api.py` | 29 | système | I, V | trois chemins comparés → INT-A03 ; suivi court vu par l'utilisateur → VAL-A08 ; démarrage sur la plateforme → QUA-A06 |
| `test_application.py` | 24 | système | V | scénarios d'usage joués sur l'application elle-même → VAL-A10 à VAL-A12 et VAL-A14 à VAL-A17 (corrigé le 2026-12-09 : cette cellule disait « VAL-A01 à VAL-A08 », or aucun de ces tests n'utilisait l'application ; VAL-A01 à VAL-A09 appellent le code d'inférence du produit, sans `AppTest`) |
| `test_page_estimer.py` | 11 | système | V | aucun |
| `test_pannes.py` | 7 | système | Q | aucun |
| `test_exigences.py` | 19 | acceptation | V | aucun (traçabilité des exigences vers les tests) |
| `test_livrables.py` | 11 | documents | (hors produit) | aucun |
| `conftest.py` | | socle | | |
