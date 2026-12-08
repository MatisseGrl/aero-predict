"""
Tests unitaires de src/alertes.py : la decision d'alerte de maintenance et son statut.

Regle testee : une alerte est declenchee des que la RUL predite est INFERIEURE OU EGALE au seuil ; le moteur
"aurait du" etre arrete si sa vraie RUL est inferieure ou egale au seuil. Le cas qui compte pour le jury est
le cas limite : pile au seuil, on est "en alerte". Aucune lecture de models/ ni de sorties/.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_alertes.py
"""

import os
import sys

import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src.alertes import (  # noqa: E402
    SEUIL_ALERTE_DEFAUT,
    STATUT_ALERTE_CORRECTE,
    STATUT_ALERTE_MANQUEE,
    STATUT_FAUSSE_ALERTE,
    STATUT_RIEN_A_SIGNALER,
    classer_alerte,
)
from src.evaluation import alertes_manquees, fausses_alertes  # noqa: E402


def test_seuil_par_defaut_est_30_cycles():
    """Prouve que le seuil par defaut est 30 cycles (hypothese de travail documentee) : les autres tests s'y referent."""
    assert SEUIL_ALERTE_DEFAUT == 30.0


def test_alerte_correcte_les_deux_sous_le_seuil():
    """Prouve qu'un moteur proche de la panne (vrai 12) predit proche (15) donne une alerte correcte."""
    assert classer_alerte(15.0, 12.0) == (True, STATUT_ALERTE_CORRECTE)


def test_alerte_manquee_cas_dangereux():
    """Prouve le cas dangereux : predit 45 alors qu'il reste 12 cycles -> pas d'alerte, statut ALERTE MANQUEE."""
    assert classer_alerte(45.0, 12.0) == (False, STATUT_ALERTE_MANQUEE)


def test_fausse_alerte_le_moteur_avait_de_la_marge():
    """Prouve qu'une alerte sur un moteur sain (predit 20, vrai 80) est une fausse alerte : un cout, pas un risque."""
    assert classer_alerte(20.0, 80.0) == (True, STATUT_FAUSSE_ALERTE)


def test_rien_a_signaler_les_deux_au_dessus_du_seuil():
    """Prouve qu'un moteur sain predit sain (predit 90, vrai 100) ne declenche rien."""
    assert classer_alerte(90.0, 100.0) == (False, STATUT_RIEN_A_SIGNALER)


def test_prediction_pile_au_seuil_declenche_l_alerte():
    """Prouve la regle "<=" : une prediction de exactement 30 declenche l'alerte, 30.0001 ne la declenche pas."""
    assert classer_alerte(30.0, 10.0)[0] is True  # pile au seuil : en alerte
    assert classer_alerte(30.0001, 10.0)[0] is False  # juste au-dessus : pas d'alerte


def test_vraie_rul_pile_au_seuil_compte_comme_a_arreter():
    """
    Prouve que la vraie RUL de exactement 30 compte comme "aurait du alerter" : predite 31 -> alerte MANQUEE,
    alors que vraie 31 et predite 31 -> rien a signaler.
    """
    assert classer_alerte(31.0, 30.0) == (False, STATUT_ALERTE_MANQUEE)
    assert classer_alerte(31.0, 31.0) == (False, STATUT_RIEN_A_SIGNALER)


def test_quatre_cas_limites_autour_du_seuil():
    """Prouve les 4 combinaisons pile au seuil et un cycle au-dessus : un tableau de reference pour le jury."""
    assert classer_alerte(30, 30)[1] == STATUT_ALERTE_CORRECTE  # predit 30, vrai 30
    assert classer_alerte(31, 30)[1] == STATUT_ALERTE_MANQUEE  # predit 31, vrai 30
    assert classer_alerte(30, 31)[1] == STATUT_FAUSSE_ALERTE  # predit 30, vrai 31
    assert classer_alerte(31, 31)[1] == STATUT_RIEN_A_SIGNALER  # predit 31, vrai 31


def test_seuil_personnalise():
    """Prouve que le seuil est un parametre : avec un seuil de 10, predit 20 et vrai 5 devient une alerte manquee."""
    assert classer_alerte(20.0, 5.0, seuil_alerte=10.0) == (False, STATUT_ALERTE_MANQUEE)
    assert classer_alerte(20.0, 5.0)[1] == STATUT_ALERTE_CORRECTE  # meme cas avec le seuil par defaut (30)


def test_le_booleen_renvoye_est_un_vrai_bool_python():
    """Prouve que le premier element est un bool Python (pas un numpy.bool_), comme le promet la docstring."""
    declenchee, _ = classer_alerte(10.0, 10.0)
    assert type(declenchee) is bool


def test_coherent_avec_les_compteurs_de_src_evaluation():
    """
    Prouve que classer_alerte et les compteurs de src/evaluation.py appliquent la meme regle : sur 4 moteurs
    limites, le nombre de statuts "MANQUEE" et "fausse alerte" egale alertes_manquees et fausses_alertes.
    """
    vrais = [30, 30, 31, 10]
    predits = [30, 31, 30, 31]
    statuts = []
    for vrai, predit in zip(vrais, predits):
        statuts.append(classer_alerte(predit, vrai)[1])
    # ligne 1 : correcte ; ligne 2 : manquee ; ligne 3 : fausse alerte ; ligne 4 : manquee
    assert statuts.count(STATUT_ALERTE_MANQUEE) == alertes_manquees(vrais, predits) == 2
    assert statuts.count(STATUT_FAUSSE_ALERTE) == fausses_alertes(vrais, predits) == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
