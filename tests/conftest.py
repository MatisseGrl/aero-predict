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


# Le Random Forest « origine connue » (241 Mo pour les quatre sous-jeux) n'est pas versionné : sur un clone neuf, models/ n'a
# que XGBoost, LightGBM et la référence naïve. La page Streamlit (app/commun.py) ENTRAÎNE un modèle à arbres absent et le
# sauvegarde dans models/ : le premier test qui ouvre la page créerait donc models/FD001__random_forest.joblib, et les tests
# suivants, qui se sautent normalement faute des six modèles, se mettraient à tourner (selon l'ordre) sur un état mi-figé.
# Cette fixture EMPÊCHE l'écriture au lieu de supprimer après coup : un test n'efface donc jamais un fichier, même créé
# pendant la session par un autre processus (scripts/preparer_demo.py dans un autre terminal, lien vers une autre copie).
SOUS_JEUX_RANDOM_FOREST = ["FD001", "FD002", "FD003", "FD004"]


def chemins_random_forest():
    """Les quatre chemins models/FD00X__random_forest.joblib du dépôt."""
    chemins = []
    for sous_jeu in SOUS_JEUX_RANDOM_FOREST:
        chemins.append(os.path.join(RACINE_DEPOT, "models", sous_jeu + "__random_forest.joblib"))
    return chemins


@pytest.fixture(autouse=True)
def pas_de_random_forest_cree_par_un_test(monkeypatch):
    """Ne laisse aucun test écrire un Random Forest absent dans models/ (les autres écritures, en dossier temporaire, restent réelles)."""
    from src import inference as inf  # import tardif : le premier import de src.inference est lourd

    ecriture_reelle = inf.sauvegarder_artefact_arbres
    interdits = chemins_random_forest()

    def ecriture_sans_random_forest(artefact, chemin):
        """Écrit comme d'habitude, sauf un Random Forest du dépôt qui n'existe pas encore : rien n'est écrit."""
        if os.path.abspath(chemin) in interdits and not os.path.lexists(chemin):
            return chemin
        return ecriture_reelle(artefact, chemin)

    monkeypatch.setattr(inf, "sauvegarder_artefact_arbres", ecriture_sans_random_forest)
    yield
