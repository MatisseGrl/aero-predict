# Table des exigences

`exigences.csv` (séparateur `;`, UTF-8) est la source unique des exigences : les 54 services de la slide 2 du support de la soutenance 1, les exigences EX-01 à EX-24 du rapport de prototypage et deux critères de réussite de la slide 1 (SC-01, SC-02). Aucun service ne disparaît : un service non livré reste présent, avec le statut « non satisfaite », sa cause et son action.

**Ajouter une exigence** : ajouter une ligne avec un identifiant neuf. Remplir `critere_acceptation` (chiffré si possible), `methode` et `tests` (identifiants `tests/fichier.py::nom_du_test` séparés par un espace ; sans crochets, un test couvre toutes ses variantes paramétrées ; `tests/` désigne toute la suite). Sans test, remplir `statut_declare` (`partiellement satisfaite`, `non satisfaite` ou `non testée`), avec `ecart` (cause et conséquence) et `action`. Laisser `statut_declare` vide quand les tests suffisent.

**Régénérer la matrice** (lance pytest sur `tests/`, de 3 à 8 minutes selon la machine) :

    python scripts/generer_matrice_conformite.py

Avec un rapport déjà produit (`pytest tests --junitxml=rapport.xml`) : `python scripts/generer_matrice_conformite.py rapport.xml`. Le résultat est `docs/recette/matrice_conformite.md` (ne pas le modifier à la main). Les contrôles de la table sont dans `tests/test_exigences.py`.
