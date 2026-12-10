"""
Tests des fonctions pures de l'onglet « Historique » (api/interface/js/pur_historique.js), lancees avec Node, SANS serveur.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_interface_historique.py

Meme principe que tests/test_interface_js.py : le test saute si `node` n'est pas dans le PATH ; pur_historique.js est copie
sous le nom pur_historique.mjs dans un dossier temporaire, pour que Node le charge comme module ES sans package.json.
"""

import os
import shutil
import subprocess

import pytest

# racine du depot (dossier parent de tests/)
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHEMIN_PUR = os.path.join(RACINE_DEPOT, "api", "interface", "js", "pur_historique.js")
CHEMIN_SCRIPT = os.path.join(RACINE_DEPOT, "tests", "test_interface_pur_historique.mjs")


def test_les_fonctions_pures_de_l_historique_passent_leurs_cas(tmp_path):
    """Node execute tests/test_interface_pur_historique.mjs : regroupement par modele trie par cycle, pagination bornee, dates, libelles, messages d'erreur."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node n'est pas dans le PATH : les fonctions pures de l'historique ne sont pas testees ici (l'integration continue Ubuntu l'a)")
    shutil.copy(CHEMIN_PUR, os.path.join(str(tmp_path), "pur_historique.mjs"))
    shutil.copy(CHEMIN_SCRIPT, os.path.join(str(tmp_path), "test_pur_historique.mjs"))
    resultat = subprocess.run([node, os.path.join(str(tmp_path), "test_pur_historique.mjs")], capture_output=True, text=True, timeout=60)
    assert resultat.returncode == 0, resultat.stdout + resultat.stderr
    assert resultat.stdout.strip() == "ok"
