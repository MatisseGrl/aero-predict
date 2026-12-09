"""
Test du pas de lecture automatique (exigence IH-03) : fonctions pures de app/commun.py, sans navigateur ni minuteur.

Le minuteur lui-meme (`st.fragment(run_every=...)`) n'existe pas sous `streamlit.testing.v1.AppTest` : il reste montre
en demonstration. Ce que l'on teste ici est la regle qu'il applique a chaque image : de quel cycle a quel cycle on
avance, ou la lecture s'arrete, et ce que fait le bouton Lecture / Pause a la fin du moteur.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_lecture.py
"""

import os
import sys

# racine du depot (dossier parent de tests/) importable, pour "import app..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from app import commun  # noqa: E402


def test_un_cycle_par_image_passe_de_t_a_t_plus_1():
    """IH-03 : avec 1 cycle par image, la cible est t + 1, sans fin tant que le dernier cycle n'est pas recu."""
    assert commun.pas_de_lecture(0, 10, 1) == (1, False)
    assert commun.pas_de_lecture(1, 10, 1) == (2, False)
    assert commun.pas_de_lecture(8, 10, 1) == (9, False)
    assert commun.pas_de_lecture(9, 10, 1) == (10, False)  # le dernier cycle est calcule, puis...


def test_la_lecture_s_arrete_au_dernier_cycle_observe():
    """IH-03 : au dernier cycle, la cible reste nb_cycles et la fin est signalee ; jamais de cycle au-dela."""
    assert commun.pas_de_lecture(10, 10, 1) == (10, True)
    assert commun.pas_de_lecture(10, 10, 6) == (10, True)
    # pas plus grand que ce qui reste : la cible est plafonnee au dernier cycle
    assert commun.pas_de_lecture(8, 10, 6) == (10, False)
    assert commun.pas_de_lecture(0, 4, 6) == (4, False)


def test_une_lecture_complete_arrive_au_bout_sans_depasser():
    """IH-03 : on rejoue la boucle de la page (pas, puis arret) : cycles croissants, jamais > nb_cycles, fin atteinte."""
    nb_cycles = 31
    cycle = 0
    vus = []
    nb_images = 0
    fin = False
    while not fin:
        cible, fin = commun.pas_de_lecture(cycle, nb_cycles)  # pas par defaut : CYCLES_PAR_IMAGE
        if not fin:
            vus.append(cible)
            cycle = cible
        nb_images = nb_images + 1
        assert nb_images < 100  # garde-fou : la boucle doit se terminer
    assert vus == [6, 12, 18, 24, 30, 31]
    assert cycle == nb_cycles


def test_le_bouton_lecture_pause_et_la_fin_du_moteur():
    """IH-03 : un clic en lecture met en pause ; un clic a l'arret reprend ; a la fin du moteur il repart du debut."""
    assert commun.etat_apres_bouton_lecture(True, 5, 10) == (False, False)  # pause, rien n'est oublie
    assert commun.etat_apres_bouton_lecture(False, 5, 10) == (True, False)  # reprise la ou on en etait
    assert commun.etat_apres_bouton_lecture(False, 0, 10) == (True, False)  # premiere lecture
    assert commun.etat_apres_bouton_lecture(False, 10, 10) == (True, True)  # fin du moteur : on recommence a zero
    assert commun.etat_apres_bouton_lecture(True, 10, 10) == (False, False)
