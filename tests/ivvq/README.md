# Suite de tests IVVQ

Ce dossier contient les tests qui répondent aux quatre questions de l'**IVVQ** (Intégration, Vérification, Validation, Qualification), telles que les pose le cours IVVQ (Thales, ECE ING4, cas d'Ariane 5 et du 737 MAX). Les 515 tests du dossier parent `tests/` vérifient le code fonction par fonction ; cette suite regarde le produit **comme un tout**, du point de vue des exigences, de l'utilisateur et des conditions réelles.

| Fichier | Lettre | Question posée | Tests |
|---|---|---|---|
| [`test_1_integration.py`](test_1_integration.py) | **I** : Intégration | Les composants assemblés fonctionnent-ils ensemble ? | INT-A01 à INT-A04 |
| [`test_2_verification.py`](test_2_verification.py) | **V** : Vérification | Le produit est-il conforme aux exigences écrites ? Chaque chiffre est **recalculé autrement**, depuis les données brutes, sans réutiliser le code qui l'a produit (indépendance de la vérification). | VER-A01 à VER-A08 |
| [`test_3_validation.py`](test_3_validation.py) | **V** : Validation | Le produit répond-il au **besoin réel** du responsable de maintenance (« quand intervenir sur ce moteur ? ») ? Chaque test est un scénario d'usage, jugé sur la vraie durée de vie donnée par la NASA. | VAL-A01 à VAL-A09 |
| [`test_4_qualification.py`](test_4_qualification.py) | **Q** : Qualification | Le produit fonctionne-t-il **sur cette machine**, dans les conditions réelles (plateforme, environnement, temps de réponse, panne de capteur) ? | QUA-A01 à QUA-A06 |
| [`conftest.py`](conftest.py) | (socle) | Chemins, moteurs de référence (1 : loin de la panne ; 34 : proche de la panne), modèles chargés une fois | |

Le suffixe **A** (INT-**A**01…) désigne un test **automatique**. Les fiches **manuelles** (INT-01, VAL-01…), qui demandent un humain (un utilisateur qui n'a pas codé, un tiers qui installe, une signature), sont dans [`docs/recette/fiches_ivvq_2026-12-09.md`](../../docs/recette/fiches_ivvq_2026-12-09.md). Les deux se complètent : un test automatique ne remplace pas un utilisateur.

## Lancer la suite

Depuis la racine du dépôt :

```
python -m pytest tests/ivvq -v
```

Une seule lettre : `python -m pytest tests/ivvq/test_3_validation.py -v`. Durée : 1 min 30 à 2 min 30 selon la charge de la machine. Un modèle absent fait **sauter** le test avec la commande à lancer (`python scripts/preparer_demo.py`) ; il ne le fait jamais échouer.

Règle d'honnêteté appliquée partout : un critère est écrit **avant** la mesure. S'il échoue sur une vraie limite du produit, il n'est pas assoupli : le test est marqué `xfail(strict=True)` (« échec attendu »), avec le chiffre mesuré dans la raison. `strict` signifie que le jour où la limite disparaît, le test le signale.

## Résultat sur le poste de l'équipe (2026-12-09, Windows 11, Python 3.14)

**Dernier lancement : 83 réussis, 6 échecs attendus (xfail) documentés, 0 échec, en 1 min 30.**

Historique du même jour, dans l'ordre (rien n'est effacé) :
1. Premier lancement : 81 réussis, 6 xfail, **2 échecs**. QUA-A03 : l'environnement Python de ce poste n'était **pas** celui du fichier figé (7 écarts, dont `torch` 2.14.0 au lieu de 2.15.0, `streamlit` 1.64.0 au lieu de 1.66.1, `fastapi` 0.141.1 au lieu de 0.165.2 ; anomalie ANO-06). QUA-A04 : temps de réponse au-dessus de 200 ms pour 4 modèles (LSTM 336 ms au 95e centile), mesuré **pendant** la régénération des modèles sur la même machine.
2. Régénération des modèles et des prédictions (`python scripts/preparer_demo.py`, avec l'ancien environnement) : les réseaux redonnent exactement les RUL du calcul de nuit (RMSE 22,38, 13,30, 23,75 sur FD002 à FD004), et la prédiction en direct égale le précalculé à 1,4e-14 près pour chaque modèle des 4 sous-jeux.
3. Réinstallation : `pip install -r requirements-lock.txt` dans le `.venv`.
4. Second lancement : **83 réussis, 6 xfail, 0 échec**. QUA-A03 passe. QUA-A04, machine au repos, 95e centile (préparation + modèle) : référence naïve 108 ms, Random Forest 193 ms, XGBoost 115 ms, LightGBM 107 ms, **LSTM retenu 169 ms**, CNN 1D 155 ms, tous sous 200 ms ; la Random Forest est à 7 ms de la limite.

Les 6 échecs attendus :

| Résultat | Tests | Signification |
|---|---|---|
| Échec attendu | VAL-A02 [FD004] | Sur FD004, le modèle retenu alerte 48 des 53 moteurs proches de la panne (rappel 0,906, sous le 0,95 du protocole ; seuil non tranché par l'équipe, ADR-0012). |
| Échec attendu | VAL-A04 | Le 2e élément le plus influent de XGBoost sur FD001 est le **numéro de cycle** (l'âge du moteur), pas un capteur d'usure. VAL-A09 vérifie, à part, que les 3 premiers **capteurs** suivent bien l'usure. |
| Échec attendu (×4) | QUA-A02 [FD00X__xgboost_sans_origine] | Sous Windows, les modèles XGBoost « sans origine » ne se relisent pas (ANO-02), alors que le fichier est identique à git. Ils passent sous Linux et macOS. |

## Les tests, lettre par lettre

### I : Intégration

| Test | Ce qu'il prouve | Exigences |
|---|---|---|
| INT-A01 | Le fichier d'un moteur proche de la panne traverse toute la chaîne (lecture, prédiction, journal) et chaque alerte arrive dans la boîte de la GMAO simulée, avec le bon statut. | IH-07, CO-29, PA-03, SE-04 |
| INT-A02 | Des prédictions écrites au format du contrat se relisent sans perte, et leurs métriques se recalculent à l'identique. L'écriture n'avait aucun test (doc 312). | DO-05, CO-31 |
| INT-A03 | L'application, l'API en JSON et l'API par fichier téléversé donnent la même RUL, modèle par modèle. | EX-20, CO-31 |
| INT-A04 | Les fichiers Docker s'emboîtent : même port partout, l'interface trouve l'API, les sondes visent des adresses qui existent, l'image embarque les modèles. Contrôle statique : Docker n'a jamais été lancé sur ce poste. | EX-24 |

### V : Vérification (indépendante)

| Test | Ce qu'il prouve | Exigences |
|---|---|---|
| VER-A01 | RMSE (11,16) et score NASA (227,2) du modèle retenu sur FD001, recalculés à la main depuis les prédictions versionnées, battent les seuils (18,91, 18,97, 1082,6) ; la vraie RUL est bien celle du fichier NASA. | SC-01, SC-02, EX-06 |
| VER-A02 | Pour les 4 sous-jeux, RMSE, score NASA et surestimations recalculés sont égaux aux chiffres publiés. | EX-11, EX-12 |
| VER-A03 | La cible d'entraînement (RUL plafonnée à 125), recalculée depuis le fichier brut, est exactement celle donnée aux modèles. | EX-05, CO-08, CO-09 |
| VER-A04 | Les 6 capteurs constants, retrouvés sur le brut, sont ceux que le projet retire, et aucun modèle ne les lit. | EX-02, CO-03, CO-04 |
| VER-A05 | Supprimer le futur ne change aucune prédiction : le modèle ne lit jamais les vols suivants. | EX-14 |
| VER-A06 | La règle d'alerte du produit est identique à la règle recodée, sur une grille exhaustive. | CO-29, IH-07 |
| VER-A07 | Domaine de validité des entrées (leçon d'Ariane 5) : une valeur pile à la borne est acceptée, juste au-delà elle est refusée avec la colonne et la plage. | SE-03 |
| VER-A08 | Les fichiers NASA ont le nombre de moteurs annoncé, 26 colonnes et aucune valeur manquante. | EX-01, PA-01 |

### V : Validation (scénarios du responsable de maintenance)

| Test | Question de l'utilisateur | Résultat |
|---|---|---|
| VAL-A01 | « Lequel de ces deux moteurs dois-je envoyer en maintenance ? » | Le moteur 34 (7 cycles restants) est en alerte, le moteur 1 (112) ne l'est pas : la décision est celle de la vérité. |
| VAL-A02 | « Sur toute ma flotte, l'outil me prévient-il de chaque moteur proche de la panne ? » | FD001 25/25, FD002 61/61, FD003 19/20, FD004 48/53 (échec attendu). |
| VAL-A03 | « Si je décide sur la borne basse de la fourchette, est-ce que je laisse passer un moteur dangereux ? » | Non : avec les modèles à fourchette calibrée, 159 moteurs proches de la panne sur 159 sont signalés, sur les 4 sous-jeux. |
| VAL-A04 | « L'explication du modèle est-elle crédible ? » | Partiellement : le numéro de cycle est 2e (échec attendu). |
| VAL-A09 | (complément) « Les capteurs mis en avant suivent-ils l'usure ? » | Oui : les 3 premiers capteurs sont fortement corrélés à la durée de vie restante (sensor_11 : 0,72 ; sensor_4 : 0,70). |
| VAL-A05 | « Quel modèle dois-je utiliser pour ma flotte ? » | Le modèle retenu (5 LSTM) est à la fois le plus précis (11,16) et celui qui manque le moins d'alertes (0) sur FD001. |
| VAL-A06 | « On me confie un moteur déjà en service, dont j'ignore les premiers vols : l'outil m'alerte-t-il ? » | Oui : moteur 34 sans ses 100 premiers vols, estimation « fiable » et en alerte. |
| VAL-A07 | « Mon fichier est refusé : puis-je le corriger seul grâce au message ? » | Oui : en appliquant littéralement le message (virgule décimale, valeur hors plage), le fichier est accepté. |
| VAL-A08 | « Avec seulement 31 vols, l'outil me dit-il de me méfier ? » | Oui : « peu fiable », avec 31 vols reçus et 54 demandés. |

### Q : Qualification

| Test | Ce qu'il prouve |
|---|---|
| QUA-A01 | **Leçon d'Ariane 5**. Aucun module propre à Unix n'est importé sans protection (le défaut ANO-01 empêchait toute la suite de tests de démarrer sous Windows ; corrigé le 2026-12-09). Un second test prouve que le détecteur voit bien le défaut. |
| QUA-A02 | **Leçon d'Ariane 5**. Chaque modèle versionné, entraîné sur Mac, se relit sur cette plateforme avec le code du produit (48 fichiers). |
| QUA-A03 | La machine a exactement les versions de bibliothèques figées (ADR-0009). Rouge sur ce poste avant réinstallation (7 écarts), vert après. |
| QUA-A04 | Préparer un moteur et prédire prend au plus 200 ms au 95e centile, par modèle (EX-23). Au repos : 107 à 193 ms selon le modèle, LSTM retenu 169 ms. |
| QUA-A05 | **Leçon du 737 MAX / MCAS**. Panne de capteur combinée à une situation réelle : moteur 34 (7 cycles restants), capteur le plus influent figé 30 vols avant la fin, puis les 3 plus influents. Le modèle retenu reste en alerte (LSTM : 6,0 puis 8,0, puis 12,1 cycles) et XGBoost aussi (4,2 puis 9,0, puis 26,9) : pas de désaccord entre les deux modèles. |
| QUA-A06 | L'API démarre sur cette plateforme et répond sur `/sante` et `/docs` (statut « degrade » sous Windows, à cause d'ANO-02). |

## Audit des 27 fichiers de tests existants

Chaque fichier de `tests/` a été relu et rangé selon la lettre IVVQ à laquelle il répond. La dernière colonne indique ce qui manquait, et le test de cette suite qui le comble.

| Fichier de `tests/` | Tests | Niveau | Lettre | Ce qui manquait → ajouté ici |
|---|---|---|---|---|
| test_preprocessing.py | 18 | unitaire | V | vérification indépendante de la cible → VER-A03, VER-A04 |
| test_features.py | 17 | unitaire | V | (intégration déjà prouvée par test_anti_triche) |
| test_evaluation.py | 16 | unitaire | V | recalcul indépendant des chiffres publiés → VER-A01, VER-A02 |
| test_alertes.py | 11 | unitaire | V | chaîne jusqu'à la GMAO → INT-A01 ; décision utilisateur → VAL-A01, VAL-A02 |
| test_contrat_predictions.py | 26 | unitaire | V | écriture puis relecture → INT-A02 |
| test_entrees_invalides.py | 30 | unitaire | V | bornes exactes du domaine → VER-A07 ; correction par l'utilisateur → VAL-A07 |
| test_lecture.py | 4 | unitaire | V | minuteur dans un vrai navigateur → fiche manuelle |
| test_incertitude.py | 13 | unitaire | V | aucun manque bloquant |
| test_reference_plateforme.py | 8 | unitaire | Q (simulée) | relecture réelle sur la plateforme → QUA-A02 ; pas de référence Windows (ANO-09) |
| test_fenetres_paresseuses.py | 2 | intégration | V | aucun |
| test_evaluation_sous_jeu.py | 7 | intégration | I | aucun |
| test_journal.py | 16 | intégration | I, V | aucun |
| test_intervalle.py | 16 | intégration | V | usage de la fourchette pour décider → VAL-A03 |
| test_explicabilite.py | 7 | intégration | V | crédibilité physique de l'explication → VAL-A04, VAL-A09 |
| test_robustesse.py | 11 | intégration | V | panne combinée sur un moteur proche de la panne → QUA-A05 |
| test_sans_origine.py | 69 | intégration | V, I | scénario du moteur repris en cours de vie → VAL-A06 ; relecture sous Windows → QUA-A02 |
| test_remplacement.py | 12 | intégration | I | aucun (scénario de remplacement d'un composant) |
| test_mesures.py | 35 | intégration | Q | ne démarrait pas sous Windows (ANO-01, corrigé), ce qui cachait un plantage du rejeu pour le jury sous Windows (ANO-10, corrigé) ; latence sur cette machine → QUA-A04 |
| test_protocole_reseaux.py | 15 | intégration | V | aucun |
| test_anti_triche.py | 7 | système | V, I | causalité par suppression du futur → VER-A05 |
| test_api.py | 29 | système | I, V | trois chemins comparés → INT-A03 ; suivi court côté utilisateur → VAL-A08 ; démarrage sur la plateforme → QUA-A06 |
| test_application.py | 24 | système | V | scénarios d'usage → VAL-A01 à VAL-A08 |
| test_page_estimer.py | 11 | système | V | aucun |
| test_pannes.py | 7 | système | Q | aucun |
| test_exigences.py | 19 | acceptation | V | aucun (traçabilité exigences → tests) |
| test_livrables.py | 11 | documents | (hors produit) | aucun |
| conftest.py | | socle | | |

**Constat de l'audit** : avant cette suite, la **Validation** n'avait aucun test, l'**Intégration** n'avait pas de chaîne complète jusqu'à la GMAO ni de test d'écriture du contrat, et la **Qualification** ne vérifiait ni la relecture des modèles, ni l'environnement, ni la portabilité sur la machine de démonstration (Windows).

## Ce qu'aucun test automatique ne prouve

Ces points demandent un humain et sont suivis dans les [fiches IVVQ](../../docs/recette/fiches_ivvq_2026-12-09.md) :

- **Validation par un utilisateur réel** (VAL-01 à VAL-06) : un membre qui n'a pas codé l'application la prend en main seul.
- **Installation par un tiers** (QUA-01) et **répétition de la démonstration** avec son plan B (QUA-06).
- **`docker compose up`** réellement lancé (INT-04).
- **Revue des 7 exigences vérifiées par relecture** (VER-12) et **procès-verbal de recette signé** (QUA-08).
- **Indépendance** : cette suite a été écrite par des agents IA ; aucun membre de l'équipe ne l'a encore relue.
