"""
Tests unitaires des metriques de src/evaluation.py : RMSE, MAE, score NASA, surestimations, alertes manquees.

Chaque valeur attendue est calculee a la main sur 2 a 5 exemples et expliquee en commentaire. Les cas limites
(exactement 20 cycles d'ecart, exactement le seuil d'alerte) sont ceux que le jury peut verifier au tableau.
Aucune lecture de models/ ni de sorties/.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_evaluation.py
"""

import math
import os
import sys

import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src.alertes import SEUIL_ALERTE_DEFAUT  # noqa: E402  (seuil par defaut, defini une seule fois)
from src.evaluation import (  # noqa: E402
    alertes_manquees,
    fausses_alertes,
    mae,
    nb_surestimes,
    rmse,
    score_nasa,
)


def test_rmse_calcule_a_la_main():
    """Prouve le RMSE : erreurs 0, 0, 0, 10 -> racine((0+0+0+100)/4) = racine(25) = 5."""
    vrais = [50, 60, 70, 80]
    predits = [50, 60, 70, 90]
    assert rmse(vrais, predits) == pytest.approx(5.0)


def test_rmse_est_nul_pour_une_prediction_parfaite():
    """Prouve qu'une prediction parfaite donne un RMSE de 0 (point de reference de l'echelle)."""
    assert rmse([10, 20, 30], [10, 20, 30]) == 0.0


def test_rmse_ne_depend_pas_du_signe_de_l_erreur():
    """Prouve que surestimer de 4 ou sous-estimer de 4 donne le meme RMSE (4) : le RMSE ne voit pas le sens."""
    assert rmse([10, 10], [14, 14]) == pytest.approx(4.0)
    assert rmse([10, 10], [6, 6]) == pytest.approx(4.0)


def test_rmse_penalise_plus_les_grosses_erreurs_que_la_mae():
    """
    Prouve que le RMSE (5) est plus grand que la MAE (2.5) quand une seule grosse erreur domine : c'est pour cela
    que le protocole d'evaluation les compare entre elles.
    """
    vrais = [50, 60, 70, 80]
    predits = [50, 60, 70, 90]
    assert mae(vrais, predits) == pytest.approx(2.5)  # (0+0+0+10)/4
    assert rmse(vrais, predits) > mae(vrais, predits)


def test_mae_calculee_a_la_main():
    """Prouve la MAE : erreurs +3 et -5 -> (3 + 5) / 2 = 4 (les signes ne s'annulent pas)."""
    assert mae([10, 20], [13, 15]) == pytest.approx(4.0)


def test_score_nasa_surestimation_de_20_cycles():
    """Prouve que surestimer de d = 20 cycles (vrai 50, predit 70) coute exp(20/10) - 1 = exp(2) - 1 = 6.389056..."""
    attendu = math.exp(20 / 10) - 1
    assert attendu == pytest.approx(6.38905609893065)  # valeur numerique de la formule, ecrite en dur
    assert score_nasa([50], [70]) == pytest.approx(6.38905609893065)


def test_score_nasa_sous_estimation_de_20_cycles():
    """Prouve que sous-estimer de d = 20 cycles (vrai 70, predit 50) coute exp(20/13) - 1 = 3.657419..."""
    attendu = math.exp(20 / 13) - 1
    assert attendu == pytest.approx(3.657419495658906)  # valeur numerique de la formule, ecrite en dur
    assert score_nasa([70], [50]) == pytest.approx(3.657419495658906)


def test_score_nasa_asymetrique_surestimer_coute_plus_que_sous_estimer():
    """
    Prouve l'asymetrie, la raison d'etre du score : a ecart egal (20 cycles), la surestimation (6.389) coute
    plus cher que la sous-estimation (3.657), car predire une panne trop tard est le cas dangereux.
    """
    cout_sur = score_nasa([50], [70])
    cout_sous = score_nasa([70], [50])
    assert cout_sur > cout_sous


def test_score_nasa_zero_pour_une_prediction_parfaite():
    """Prouve que d = 0 coute exp(0) - 1 = 0 : une prediction parfaite a un score de 0 (le meilleur possible)."""
    assert score_nasa([10, 40, 90], [10, 40, 90]) == 0.0


def test_score_nasa_est_la_somme_des_penalites_individuelles():
    """Prouve que le score est une SOMME (pas une moyenne) : surestimation de 20 + sous-estimation de 20 = 6.389 + 3.657."""
    total = score_nasa([50, 70], [70, 50])  # 1er exemple surestime de 20, 2e sous-estime de 20
    assert total == pytest.approx(6.38905609893065 + 3.657419495658906)


def test_nb_surestimes_exactement_20_n_est_pas_compte():
    """
    Prouve que la comparaison est stricte (> 20) : un ecart de exactement 20 n'est PAS une surestimation
    dangereuse, 21 l'est.
    """
    vrais = [100, 100, 100, 100]
    predits = [120, 121, 80, 100]  # ecarts : +20 (pile), +21 (compte), -20 (sous-estime), 0
    assert nb_surestimes(vrais, predits) == 1  # seul +21 depasse strictement 20


def test_nb_surestimes_ignore_les_sous_estimations():
    """Prouve qu'une grosse sous-estimation (-50) n'est jamais comptee : seule la surestimation est dangereuse."""
    assert nb_surestimes([100], [50]) == 0


def test_nb_surestimes_seuil_personnalise():
    """Prouve que le seuil est un parametre : avec un seuil de 5, un ecart de +6 est compte et +5 ne l'est pas."""
    assert nb_surestimes([10, 10], [16, 15], seuil=5) == 1


def test_alertes_manquees_et_fausses_alertes_cas_limites_au_seuil():
    """
    Prouve les cas limites du seuil par defaut S (SEUIL_ALERTE_DEFAUT, 30 cycles aujourd'hui) sur 4 moteurs (vrai, predit) =
    (S, S), (S, S + 1), (S + 1, S), (S - 20, S + 1) :
    - (S, S) : alerte declenchee a raison -> ni manquee ni fausse ;
    - (S, S + 1) : il fallait alerter (S <= S) et le modele ne l'a pas fait (S + 1 > S) -> MANQUEE ;
    - (S + 1, S) : le moteur avait de la marge (S + 1 > S) mais le modele alerte (S <= S) -> FAUSSE ;
    - (S - 20, S + 1) : vrai proche de la panne, predit au-dessus -> MANQUEE.
    Le seuil est lu dans src/alertes.py : changer la constante ne casse pas ce test.
    """
    seuil = SEUIL_ALERTE_DEFAUT
    vrais = [seuil, seuil, seuil + 1, seuil - 20]
    predits = [seuil, seuil + 1, seuil, seuil + 1]
    assert alertes_manquees(vrais, predits) == 2
    assert fausses_alertes(vrais, predits) == 1


def test_alertes_manquees_seuil_personnalise():
    """Prouve que le seuil est un parametre : avec un seuil de 10, (vrai 10, predit 11) est manquee, (vrai 11, predit 11) non."""
    assert alertes_manquees([10, 11], [11, 11], seuil_alerte=10) == 1


def test_aucune_alerte_manquee_ni_fausse_si_tout_est_au_dessus_du_seuil():
    """Prouve que des moteurs sains correctement predits (vrai et predit au-dessus du seuil par defaut) ne produisent aucune alerte."""
    vrais = [SEUIL_ALERTE_DEFAUT + 70, SEUIL_ALERTE_DEFAUT + 60]
    predits = [SEUIL_ALERTE_DEFAUT + 65, SEUIL_ALERTE_DEFAUT + 55]
    assert alertes_manquees(vrais, predits) == 0
    assert fausses_alertes(vrais, predits) == 0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
