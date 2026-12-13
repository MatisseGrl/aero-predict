"""
Socle commun de la suite IVVQ (tests/ivvq/) : chemins, commandes a citer quand un artefact manque, et objets
couteux charges une seule fois par lancement.

IVVQ = Integration, Verification, Validation, Qualification. La suite est rangee en quatre fichiers, un par lettre :

- test_1_integration.py   : les composants assembles fonctionnent-ils ensemble ?
- test_2_verification.py  : le produit est-il conforme aux exigences ecrites, verifie de facon INDEPENDANTE
                            (recalcul a partir des donnees brutes, sans reutiliser le code qui a produit le chiffre) ?
- test_3_validation.py    : le produit repond-il au besoin reel du responsable de maintenance (scenarios d'usage,
                            juges sur la verite du terrain) ?
- test_4_qualification.py : le produit fonctionne-t-il dans les conditions reelles (plateforme, environnement,
                            temps de reponse, panne combinee) ?

Le fichier tests/conftest.py (dossier parent) s'applique aussi ici : chaque test recoit un journal d'evenements
dans un dossier temporaire, rien n'est ecrit dans sorties/journal/.
"""

import os
import sys

import pytest

# racine du depot (deux niveaux au-dessus de ce fichier : tests/ivvq/ -> tests/ -> racine)
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

# ordre d'import voulu par le projet : src.inference importe xgboost AVANT torch (voir src/deep_learning.py)
from src import inference as inf  # noqa: E402
from src import journal  # noqa: E402

# commandes a citer dans le message d'un test saute faute d'artefact (le test dit quoi lancer)
COMMANDE_PREPARATION = "python scripts/preparer_demo.py"
COMMANDE_SANS_ORIGINE = "python scripts/entrainer_sans_origine.py"

# dossiers et fichiers versionnes, lus par plusieurs fichiers de la suite
DOSSIER_DONNEES = os.path.join(RACINE_DEPOT, "data")
DOSSIER_RESULTATS = os.path.join(RACINE_DEPOT, "docs", "resultats")
DOSSIER_MODELES = os.path.join(RACINE_DEPOT, "models")

# moteurs de reference des scenarios (jeu de test officiel de FD001, data/test_FD001.txt et data/RUL_FD001.txt) :
# - le moteur 1 est loin de la panne (vraie RUL au dernier cycle : 112) ;
# - le moteur 34 est proche de la panne (vraie RUL au dernier cycle : 7, 203 cycles observes).
MOTEUR_SAIN = 1
MOTEUR_PROCHE_PANNE = 34

# seuil d'alerte par defaut du projet (30 cycles, src/alertes.py), recopie ici pour la lisibilite des scenarios
SEUIL_ALERTE = 30.0


@pytest.fixture(scope="session")
def inference_fd001(tmp_path_factory):
    """
    Modeles « origine connue » de FD001 charges UNE fois pour toute la suite IVVQ (le chargement prend plusieurs secondes).

    Rien n'est entraine ni sauvegarde : si un modele manque, il est simplement absent de "modeles". Le chargement
    journalise un evenement : on le redirige vers un dossier temporaire (la fixture du conftest parent ne s'applique
    qu'aux tests, pas a une fixture de session).

    Returns
    -------
    dict
        Le resultat de `src.inference.charger_modeles("FD001", ...)`.
    """
    # journal du chargement dans un dossier temporaire propre a cette fixture
    dossier_journal = tmp_path_factory.mktemp("journal_chargement")
    ancien = os.environ.get(journal.VARIABLE_ENV_DOSSIER)
    os.environ[journal.VARIABLE_ENV_DOSSIER] = str(dossier_journal)
    try:
        inference = inf.charger_modeles("FD001", entrainer_si_absent=False, sauvegarder=False)
    finally:
        # on remet la variable d'environnement dans son etat d'avant
        if ancien is None:
            del os.environ[journal.VARIABLE_ENV_DOSSIER]
        else:
            os.environ[journal.VARIABLE_ENV_DOSSIER] = ancien
    return inference


@pytest.fixture(scope="session")
def inference_sous_jeu(tmp_path_factory):
    """
    Fabrique de modeles « origine connue » pour un sous-jeu quelconque (FD001 a FD004), charges UNE seule fois chacun.

    Meme principe que `inference_fd001` (rien n'est entraine ni sauvegarde, le journal du chargement est redirige vers
    un dossier temporaire), mais pour les scenarios qui parcourent toute la flotte de test des quatre sous-jeux.

    Returns
    -------
    function
        `charger(sous_jeu)` : rend le resultat de `src.inference.charger_modeles(sous_jeu, ...)`, mis en cache.
    """
    # dossier temporaire du journal de chargement, commun a tous les sous-jeux
    dossier_journal = tmp_path_factory.mktemp("journal_chargement_sous_jeux")
    deja_charges = {}

    def charger(sous_jeu):
        """
        Charge (une fois) les modeles d'un sous-jeu.

        Parameters
        ----------
        sous_jeu : str
            "FD001" a "FD004".

        Returns
        -------
        dict
            Le resultat de `src.inference.charger_modeles(sous_jeu, ...)`.
        """
        # un sous-jeu deja charge n'est pas recharge
        if sous_jeu in deja_charges:
            return deja_charges[sous_jeu]
        ancien = os.environ.get(journal.VARIABLE_ENV_DOSSIER)
        os.environ[journal.VARIABLE_ENV_DOSSIER] = str(dossier_journal)
        try:
            inference = inf.charger_modeles(sous_jeu, entrainer_si_absent=False, sauvegarder=False)
        finally:
            # on remet la variable d'environnement dans son etat d'avant
            if ancien is None:
                del os.environ[journal.VARIABLE_ENV_DOSSIER]
            else:
                os.environ[journal.VARIABLE_ENV_DOSSIER] = ancien
        deja_charges[sous_jeu] = inference
        return inference

    return charger


def exiger_modeles(inference, modeles):
    """
    Saute le test (avec la commande a lancer) si l'un des modeles demandes n'est pas disponible.

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    modeles : list de str
        Les cles de modeles indispensables au test (ex. ["xgboost_phase3", "lstm"]).
    """
    for modele in modeles:
        if modele not in inference["modeles"]:
            pytest.skip(f"modele {modele} de {inference['sous_jeu']} indisponible (lancer {COMMANDE_PREPARATION})")
