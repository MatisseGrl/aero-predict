# Tests IVVQ automatiques

Le code des tests IVVQ (Intégration, Vérification, Validation, Qualification), un fichier par lettre. **Les résultats, les fiches de test, les anomalies et l'audit sont dans [`docs/recette/ivvq/`](../../docs/recette/ivvq/README.md).**

| Fichier | Lettre | Tests | Documentation |
|---|---|---|---|
| [`test_1_integration.py`](test_1_integration.py) | I : Intégration | INT-A01 à INT-A04 | [1_integration.md](../../docs/recette/ivvq/1_integration.md) |
| [`test_2_verification.py`](test_2_verification.py) | V : Vérification | VER-A01 à VER-A08 | [2_verification.md](../../docs/recette/ivvq/2_verification.md) |
| [`test_3_validation.py`](test_3_validation.py) | V : Validation | VAL-A01 à VAL-A09 | [3_validation.md](../../docs/recette/ivvq/3_validation.md) |
| [`test_4_qualification.py`](test_4_qualification.py) | Q : Qualification | QUA-A01 à QUA-A06 | [4_qualification.md](../../docs/recette/ivvq/4_qualification.md) |
| [`conftest.py`](conftest.py) | socle commun | chemins, moteurs de référence (1 : loin de la panne ; 34 : proche de la panne), modèles chargés une seule fois | |

## Lancer

Depuis la racine du dépôt :

```
python -m pytest tests/ivvq -v
```

Une seule lettre : `python -m pytest tests/ivvq/test_3_validation.py -v`. Durée : 1 min 30 à 2 min 30 selon la charge de la machine.

## Conventions

- Chaque test porte un identifiant **XXX-Annn** (A pour automatique), répété au début de sa docstring, suivi des exigences couvertes et du critère.
- Un modèle absent fait **sauter** le test avec la commande à lancer (`python scripts/preparer_demo.py`) ; il ne le fait jamais échouer.
- Un critère est écrit **avant** la mesure. S'il échoue sur une vraie limite du produit, il n'est pas assoupli : le test est marqué `xfail(strict=True)` (échec attendu), avec le chiffre mesuré dans la raison. `strict` signifie que le jour où la limite disparaît, le test le signale.
