"""
Tests des fonctions pures du JavaScript de l'interface (api/interface/js/pur.js), lancees avec Node, SANS serveur.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_interface_js.py

Le test saute si `node` n'est pas dans le PATH (l'integration continue Ubuntu l'a). Ce n'est pas une chaine de build :
aucun paquet npm, seulement Node et le module « node:assert ». pur.js est copie sous le nom pur.mjs dans un dossier
temporaire : Node le charge ainsi comme module ES sans qu'un package.json soit necessaire.
"""

import os
import shutil
import subprocess

import pytest

# racine du depot (dossier parent de tests/)
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHEMIN_PUR = os.path.join(RACINE_DEPOT, "api", "interface", "js", "pur.js")
CHEMIN_SCRIPT = os.path.join(RACINE_DEPOT, "tests", "test_interface_pur.mjs")


def test_les_fonctions_pures_du_js_passent_leurs_cas(tmp_path):
    """Node execute tests/test_interface_pur.mjs : prefixes sans ligne future, en-tete CSV garde, fichier a l'envers trie, quatre statuts d'alerte et cas pile au seuil."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node n'est pas dans le PATH : les fonctions pures du JS ne sont pas testees ici (l'integration continue Ubuntu l'a)")
    shutil.copy(CHEMIN_PUR, os.path.join(str(tmp_path), "pur.mjs"))
    shutil.copy(CHEMIN_SCRIPT, os.path.join(str(tmp_path), "test_pur.mjs"))
    resultat = subprocess.run([node, os.path.join(str(tmp_path), "test_pur.mjs")], capture_output=True, text=True, timeout=60)
    assert resultat.returncode == 0, resultat.stdout + resultat.stderr
    assert resultat.stdout.strip() == "ok"
