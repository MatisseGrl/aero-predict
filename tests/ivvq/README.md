# Tests IVVQ automatiques

Le code des tests IVVQ (Intégration, Vérification, Validation, Qualification), un fichier par lettre. **Les résultats, les fiches de test, les anomalies et l'audit sont dans [`docs/recette/ivvq/`](../../docs/recette/ivvq/README.md).**

| Fichier | Lettre | Tests | Documentation |
|---|---|---|---|
| [`test_1_integration.py`](test_1_integration.py) | I : Intégration | INT-A01 à INT-A04 | [1_integration.md](../../docs/recette/ivvq/1_integration.md) |
| [`test_2_verification.py`](test_2_verification.py) | V : Vérification | VER-A01 à VER-A08 | [2_verification.md](../../docs/recette/ivvq/2_verification.md) |
| [`test_3_validation.py`](test_3_validation.py) | V : Validation | VAL-A01 à VAL-A09 | [3_validation.md](../../docs/recette/ivvq/3_validation.md) |
| [`test_3_validation_scenarios_314.py`](test_3_validation_scenarios_314.py) | V : Validation (suite) | VAL-A10 à VAL-A17 : scénarios 1, 2, 4, 5, 7, 8 et 9 de la fiche 314, joués sur l'application Streamlit (`AppTest`) et sur l'API (`TestClient`) ; deux contrôles négatifs (VAL-A11, moteur sain ; VAL-A16, moteur en cours de vie loin de la panne) | [3_validation.md](../../docs/recette/ivvq/3_validation.md) |
| [`test_4_qualification.py`](test_4_qualification.py) | Q : Qualification | QUA-A01 à QUA-A06 | [4_qualification.md](../../docs/recette/ivvq/4_qualification.md) |
| [`conftest.py`](conftest.py) | socle commun | chemins, moteurs de référence (1 : loin de la panne ; 34 : proche de la panne), modèles chargés une seule fois (`inference_fd001` ; `inference_sous_jeu` pour FD001 à FD004) | |

## Lancer

Depuis la racine du dépôt :

```
python -m pytest tests/ivvq -v
```

Une seule lettre : `python -m pytest tests/ivvq/test_3_validation.py -v`.

Durée mesurée :

| Machine | Version | Durée de `tests/ivvq` |
|---|---|---|
| Windows (poste de l'équipe) | avant l'ajout de VAL-A10 à VAL-A17 | 1 min 30 à 2 min 30 selon la charge de la machine |
| macOS, Apple M5 Pro | commit `63c33b0` (87 réussis, 2 échecs attendus) | 12 s |
| macOS, Apple M5 Pro | commit `80cda8d` (100 réussis, 4 échecs attendus) | 2 min 31 s (151 s) |
| macOS, Apple M5 Pro | commit `a5b16ef` (102 réussis, 2 échecs attendus) | 134 s cumulés dans la suite complète (pas lancé seul) |

La hausse vient surtout de VAL-A02 et VAL-A03, qui prédisent maintenant les 707 moteurs de test par le produit, et des scénarios VAL-A10 à VAL-A17, qui pilotent l'application.

## Conventions

- Chaque test porte un identifiant **XXX-Annn** (A pour automatique), répété au début de sa docstring, suivi des exigences couvertes et du critère.
- Un modèle absent fait **sauter** le test avec la commande à lancer (`python scripts/preparer_demo.py`) ; il ne le fait jamais échouer.
- Un critère est écrit **avant** la mesure (deux exceptions, dites dans leur docstring : VAL-A09, écrit après la mesure de VAL-A04 ; VAL-A05, dont le critère et la mesure arrivent dans le même commit). S'il échoue sur une vraie limite du produit, il n'est pas assoupli : le test est un échec attendu, avec le chiffre mesuré dans la raison.
- Deux formes d'échec attendu. Dans `test_4_qualification.py`, c'est la marque `xfail(strict=True, raises=XGBoostError)` : `strict` signifie que le jour où la limite disparaît, le test le signale, et `raises` limite l'échec attendu à l'erreur connue (une autre erreur reste rouge). Dans `test_3_validation.py` (VAL-A02 sur FD004, VAL-A04 ; VAL-A03 du LSTM sur FD003 et FD004 jusqu'au commit `80cda8d`), le test vérifie d'abord que l'état mesuré est **exactement** l'état connu, écrit en dur (par exemple les moteurs manqués de FD004 : 15, 42, 73, 77 et 123), puis appelle `pytest.xfail` : une aggravation comme une amélioration rend le test rouge, et un plantage n'est pas pris pour la limite connue.
- Les jugements de la Validation sont recalculés dans le test (décision d'alerte, textes de badge, RMSE, score NASA), avec les seuils écrits en dur, et non lus dans le code du produit.

Ces tests ont été écrits et modifiés par des agents (Claude Code), relus par un agent, et pas encore relus par un membre de l'équipe.
