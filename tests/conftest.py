"""
Reglages communs a tous les tests.

Le journal d'evenements (src/journal.py) ecrit par defaut dans sorties/journal/, le dossier que la demo affiche
dans son encadre "Journal en direct". Sans redirection, lancer les tests y ajouterait des evenements de test.
Chaque test recoit donc un dossier de journal temporaire, qu'il utilise le journal ou non.
"""

import os
import sys

import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import journal  # noqa: E402  (apres l'ajout de la racine du depot au chemin d'import)


@pytest.fixture(autouse=True)
def journal_dans_un_dossier_temporaire(tmp_path, monkeypatch):
    """Redirige le journal vers un dossier temporaire propre a chaque test : rien n'est ecrit dans sorties/journal/."""
    monkeypatch.setenv(journal.VARIABLE_ENV_DOSSIER, str(tmp_path / "journal"))


@pytest.fixture(autouse=True)
def base_dans_un_dossier_temporaire(tmp_path, monkeypatch):
    """Redirige la base SQLite vers un fichier temporaire propre a chaque test : rien n'est ecrit dans sorties/base/."""
    monkeypatch.setenv("AERO_PREDICT_BASE", str(tmp_path / "base" / "aero_predict.sqlite3"))
