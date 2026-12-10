"""
Tests des fonctions pures des onglets Modeles, Explication et Supervision (api/interface/js/pur_onglets.js), lancees avec Node, SANS serveur.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_interface_onglets.py

Le test saute si `node` n'est pas dans le PATH. pur_onglets.js est copie sous le nom pur_onglets.mjs dans un dossier
temporaire : Node le charge ainsi comme module ES sans qu'un package.json soit necessaire.
"""

import os
import shutil
import subprocess

import pytest

# racine du depot (dossier parent de tests/)
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHEMIN_PUR = os.path.join(RACINE_DEPOT, "api", "interface", "js", "pur_onglets.js")
CHEMIN_SCRIPT = os.path.join(RACINE_DEPOT, "tests", "test_interface_pur_onglets.mjs")


def test_les_fonctions_pures_des_onglets_passent_leurs_cas(tmp_path):
    """Node execute tests/test_interface_pur_onglets.mjs : matrice RMSE groupee, cases vides a null, meilleure case par sous-jeu."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node n'est pas dans le PATH : les fonctions pures des onglets ne sont pas testees ici")
    shutil.copy(CHEMIN_PUR, os.path.join(str(tmp_path), "pur_onglets.mjs"))
    shutil.copy(CHEMIN_SCRIPT, os.path.join(str(tmp_path), "test_pur_onglets.mjs"))
    resultat = subprocess.run([node, os.path.join(str(tmp_path), "test_pur_onglets.mjs")], capture_output=True, text=True, timeout=60)
    assert resultat.returncode == 0, resultat.stdout + resultat.stderr
    assert resultat.stdout.strip() == "ok"
