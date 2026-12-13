"""
Tests des fonctions pures de l'onglet « Banc d'essai » (api/interface/js/pur_banc.js), lancees avec Node, SANS serveur.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_interface_banc.py

Meme principe que tests/test_interface_js.py : le test saute si `node` n'est pas dans le PATH ; pur_banc.js est copie sous
le nom pur_banc.mjs dans un dossier temporaire pour que Node le charge comme module ES sans package.json.
"""

import os
import shutil
import subprocess

import pytest

# racine du depot (dossier parent de tests/)
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHEMIN_PUR_BANC = os.path.join(RACINE_DEPOT, "api", "interface", "js", "pur_banc.js")
CHEMIN_SCRIPT = os.path.join(RACINE_DEPOT, "tests", "test_interface_pur_banc.mjs")


def test_les_fonctions_pures_du_banc_passent_leurs_cas(tmp_path):
    """Node execute tests/test_interface_pur_banc.mjs : tirage avec hasard injecte, ecart signe, moyenne des erreurs absolues, regroupement Deep learning / Machine learning, RMSE archive."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node n'est pas dans le PATH : les fonctions pures du banc d'essai ne sont pas testees ici")
    shutil.copy(CHEMIN_PUR_BANC, os.path.join(str(tmp_path), "pur_banc.mjs"))
    shutil.copy(CHEMIN_SCRIPT, os.path.join(str(tmp_path), "test_pur_banc.mjs"))
    resultat = subprocess.run([node, os.path.join(str(tmp_path), "test_pur_banc.mjs")], capture_output=True, text=True, timeout=60)
    assert resultat.returncode == 0, resultat.stdout + resultat.stderr
    assert resultat.stdout.strip() == "ok"


def test_le_module_pur_banc_n_importe_rien():
    """pur_banc.js ne doit rien importer (sinon Node ne pourrait pas le charger seul) et ne touche jamais la page."""
    with open(CHEMIN_PUR_BANC, encoding="utf-8") as fichier:
        texte = fichier.read()
    assert not texte.startswith("import ") and "\nimport " not in texte
    assert "document." not in texte
    assert "fetch(" not in texte
