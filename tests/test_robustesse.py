"""
Tests de la mesure de robustesse : src/robustesse.py et scripts/mesurer_robustesse.py.
Lancement, depuis la racine du depot : python -m pytest -p no:cacheprovider -q tests/test_robustesse.py

Sans artefact (donnees fabriquees a la main) :
(a) `test_troncature_retire_k_cycles_et_garde_l_ordre` : K cycles retires, ordre et valeurs gardes, cycles
    renumerotes a partir de 1, tableau d'origine intact ;
(b) `test_troncature_trop_grande_refusee` : retirer tous les cycles est une erreur claire ;
(c) `test_bruit_ne_touche_que_le_capteur_vise` : les autres colonnes sont identiques, l'ecart-type du bruit est celui
    attendu (graine fixee), meme graine = meme bruit ;
(d) `test_capteur_fige_constant_apres_le_cycle` : 10, 11, 12, 13, 14 figes au cycle 3 donnent 10, 11, 12, 12, 12 ;
(e) `test_perturbation_nulle_rend_les_mesures_identiques` : K = 0, k = 0 et un gel au dernier cycle ne changent rien ;
(f) `test_scenarios_du_script` : 21 scenarios, et une troncature qui ne laisse pas assez de cycles exclut le moteur ;
(f2) `test_limite_cycles_min` : 129 cycles - K = 100 exclu (29 < 30), 130 cycles gardes (30 cycles) ;
(f3) `test_entrees_invalides_refusees` : K non entier, ecart-type ou k NaN / infini / negatif levent ValueError ;
(f4) `test_refus_a_l_import` : un bruit enorme sort de la plage et la demonstration refuse (True), un bruit nul non (False) ;
(f5) `test_cycles_min_zero_refuse_par_la_ligne_de_commande` : --cycles-min 0 est refuse.

Avec artefacts (se saute, avec la commande a lancer, quand models/ manque) :
(g) `test_perturbation_nulle_redonne_la_prediction_de_la_demonstration` : sur 3 moteurs, une perturbation nulle
    redonne a 1e-4 pres la prediction de la demonstration (`predire_au_cycle` sur les mesures d'origine), pour XGBoost
    et pour l'ensemble de 5 LSTM (saute si ses poids manquent).
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)
sys.path.insert(0, os.path.join(RACINE_DEPOT, "scripts"))

# src.inference importe xgboost AVANT torch (ordre voulu, voir src/deep_learning.py) : importe avant le reste
from src import inference as inf  # noqa: E402
from src import robustesse  # noqa: E402
import mesurer_robustesse as mr  # noqa: E402

COMMANDE_ARTEFACTS = "python scripts/sauvegarder_poids_04h.py ; python scripts/generer_predictions_arbres.py"


def fabriquer_moteur(nb_cycles):
    """
    Fabrique les mesures brutes d'un faux moteur : 2 capteurs a valeurs distinctes par cycle.

    Parameters
    ----------
    nb_cycles : int
        Nombre de cycles.

    Returns
    -------
    pandas.DataFrame
        unit_number, time_cycles (1..n), sensor_1 (10, 11, 12...), sensor_2 (100, 101, 102...).
    """
    tableau = pd.DataFrame()
    tableau["unit_number"] = np.ones(nb_cycles, dtype=int)
    tableau["time_cycles"] = np.arange(1, nb_cycles + 1)
    tableau["sensor_1"] = 10.0 + np.arange(nb_cycles, dtype=float)
    tableau["sensor_2"] = 100.0 + np.arange(nb_cycles, dtype=float)
    return tableau


def test_troncature_retire_k_cycles_et_garde_l_ordre():
    """Retirer K = 4 cycles de 10 laisse 6 lignes, dans l'ordre, renumerotees 1..6 ; l'original est intact."""
    moteur = fabriquer_moteur(10)
    copie_avant = moteur.copy()
    tronque = robustesse.tronquer_historique(moteur, 4)
    assert len(tronque) == 6
    assert list(tronque["time_cycles"]) == [1, 2, 3, 4, 5, 6]
    # les valeurs gardees sont celles des anciens cycles 5 a 10, dans le meme ordre
    assert list(tronque["sensor_1"]) == [14.0, 15.0, 16.0, 17.0, 18.0, 19.0]
    assert list(tronque["sensor_2"]) == [104.0, 105.0, 106.0, 107.0, 108.0, 109.0]
    assert list(tronque.index) == [0, 1, 2, 3, 4, 5]
    pd.testing.assert_frame_equal(moteur, copie_avant)  # le tableau recu n'est pas modifie


def test_troncature_trop_grande_refusee():
    """Retirer tous les cycles (ou plus) est une erreur, comme un K negatif."""
    moteur = fabriquer_moteur(5)
    # K = nombre de cycles : il ne resterait rien, erreur
    with pytest.raises(ValueError):
        robustesse.tronquer_historique(moteur, 5)
    # K negatif : sans sens, erreur
    with pytest.raises(ValueError):
        robustesse.tronquer_historique(moteur, -1)


def test_bruit_ne_touche_que_le_capteur_vise():
    """Le bruit k = 2 d'un capteur d'ecart-type 0.5 a un ecart-type de 1.0 ; rien d'autre ne change ; graine fixee."""
    nb_cycles = 20000  # assez de lignes pour que l'ecart-type empirique soit proche de la valeur voulue
    moteur = fabriquer_moteur(nb_cycles)
    bruite = robustesse.ajouter_bruit(moteur, "sensor_1", 2.0, 0.5, graine=[7, 1, 1, 2])
    # les autres colonnes sont strictement identiques
    for colonne in ["unit_number", "time_cycles", "sensor_2"]:
        assert np.array_equal(bruite[colonne].to_numpy(), moteur[colonne].to_numpy())
    # le capteur vise a change, avec l'ecart-type attendu (a 5 % pres) et une moyenne proche de 0
    difference = bruite["sensor_1"].to_numpy() - moteur["sensor_1"].to_numpy()
    assert abs(float(np.std(difference)) - 1.0) < 0.05
    assert abs(float(np.mean(difference))) < 0.05
    # meme graine = meme bruit ; autre graine = autre bruit
    meme = robustesse.ajouter_bruit(moteur, "sensor_1", 2.0, 0.5, graine=[7, 1, 1, 2])
    autre = robustesse.ajouter_bruit(moteur, "sensor_1", 2.0, 0.5, graine=[8, 1, 1, 2])
    assert np.array_equal(bruite["sensor_1"].to_numpy(), meme["sensor_1"].to_numpy())
    assert not np.array_equal(bruite["sensor_1"].to_numpy(), autre["sensor_1"].to_numpy())


def test_capteur_fige_constant_apres_le_cycle():
    """Des valeurs 10..14 figees au cycle 3 donnent 10, 11, 12, 12, 12 ; l'autre capteur ne bouge pas."""
    moteur = fabriquer_moteur(5)
    # on fige sensor_1 a partir du cycle 3 : les cycles 4 et 5 recoivent la valeur du cycle 3 (12.0)
    fige = robustesse.figer_capteur(moteur, "sensor_1", 3)
    assert list(fige["sensor_1"]) == [10.0, 11.0, 12.0, 12.0, 12.0]
    assert list(fige["sensor_2"]) == list(moteur["sensor_2"])
    assert list(moteur["sensor_1"]) == [10.0, 11.0, 12.0, 13.0, 14.0]  # l'original est intact


def test_perturbation_nulle_rend_les_mesures_identiques():
    """K = 0, bruit k = 0 et un gel au dernier cycle (rien a figer) rendent des mesures identiques."""
    moteur = fabriquer_moteur(12)
    # K = 0 : aucun cycle retire
    pd.testing.assert_frame_equal(robustesse.tronquer_historique(moteur, 0), moteur)
    # k = 0 : aucun bruit, meme avec un ecart-type non nul
    pd.testing.assert_frame_equal(robustesse.ajouter_bruit(moteur, "sensor_2", 0, 3.0, graine=1), moteur)
    # gel au dernier cycle (12 sur 12) : aucun cycle apres lui, rien a figer
    pd.testing.assert_frame_equal(robustesse.figer_capteur(moteur, "sensor_1", 12), moteur)


def test_scenarios_du_script():
    """21 scenarios (1 + 4 + 12 + 4) ; une troncature qui ne laisse pas 30 cycles exclut le moteur (None)."""
    scenarios = mr.construire_scenarios(["sensor_11", "sensor_4", "sensor_15"], "sensor_6")
    assert len(scenarios) == 21
    assert scenarios[0]["nom"] == "reference"
    moteur_court = fabriquer_moteur(100)
    troncature_100 = None
    for scenario in scenarios:
        if scenario["nom"] == "troncature_K100":
            troncature_100 = scenario
    assert troncature_100 is not None
    # 100 cycles - 100 = 0 cycle gardes : exclu ; 100 - 10 = 90 >= 30 : mesure
    assert mr.perturber_moteur(troncature_100, moteur_court, 1, {}, 30) is None
    troncature_10 = scenarios[1]
    garde = mr.perturber_moteur(troncature_10, moteur_court, 1, {}, 30)
    assert garde is not None
    assert len(garde) == 90


def test_limite_cycles_min():
    """129 cycles avec K = 100 laissent 29 cycles (< 30) : exclu ; 130 cycles laissent 30 cycles : mesure."""
    scenarios = mr.construire_scenarios(["sensor_11", "sensor_4", "sensor_15"], "sensor_6")
    troncature_100 = None
    for scenario in scenarios:
        if scenario["nom"] == "troncature_K100":
            troncature_100 = scenario
    assert troncature_100 is not None
    assert mr.perturber_moteur(troncature_100, fabriquer_moteur(129), 1, {}, 30) is None
    garde = mr.perturber_moteur(troncature_100, fabriquer_moteur(130), 1, {}, 30)
    assert garde is not None
    assert len(garde) == 30


def test_entrees_invalides_refusees():
    """Un K non entier, un k ou un ecart-type NaN / infini / negatif sont refuses, au lieu de passer en silence."""
    moteur = fabriquer_moteur(10)
    # K non entier : 2.9 ne doit pas etre tronque en silence a 2
    with pytest.raises(ValueError):
        robustesse.tronquer_historique(moteur, 2.9)
    # bruit : k ou ecart-type NaN, infini ou negatif
    valeurs_invalides = [float("nan"), float("inf"), -1.0]
    for valeur in valeurs_invalides:
        with pytest.raises(ValueError):
            robustesse.ajouter_bruit(moteur, "sensor_1", valeur, 1.0, graine=1)
        with pytest.raises(ValueError):
            robustesse.ajouter_bruit(moteur, "sensor_1", 1.0, valeur, graine=1)


def test_refus_a_l_import():
    """Sur un vrai moteur de FD001 (donnees versionnees), un bruit enorme est refuse a l'import, un bruit nul non."""
    mesures = inf.mesures_moteur_test("FD001", 1)["mesures"]
    sigmas = mr.ecarts_types_train("FD001", ["sensor_11"])
    # bruit nul : les mesures d'origine, que la demonstration accepte
    nul = robustesse.ajouter_bruit(mesures, "sensor_11", 0, sigmas["sensor_11"], graine=[1, 1])
    refuse, motif = mr.refuse_a_l_import(nul, "FD001")
    assert refuse is False
    assert motif == ""
    # bruit de 1000 ecarts-types : bien au-dela de la plage d'entrainement elargie de 50 %
    enorme = robustesse.ajouter_bruit(mesures, "sensor_11", 1000, sigmas["sensor_11"], graine=[1, 1])
    refuse, motif = mr.refuse_a_l_import(enorme, "FD001")
    assert refuse is True
    assert "sensor_11" in motif


def test_cycles_min_zero_refuse_par_la_ligne_de_commande():
    """--cycles-min 0 est refuse (argparse sort avec le code 2) ; 1 est accepte."""
    with pytest.raises(SystemExit):
        mr.lire_arguments(["--cycles-min", "0"])
    arguments = mr.lire_arguments(["--cycles-min", "1"])
    assert arguments.cycles_min == 1


def test_perturbation_nulle_redonne_la_prediction_de_la_demonstration():
    """Avec les modeles de models/ : K = 0 et k = 0 redonnent, a 1e-4 pres, la prediction de la demonstration (3 moteurs)."""
    chemin_modele = inf.chemin_artefact_arbres("FD001", "xgboost_phase3")
    if not os.path.exists(chemin_modele):
        pytest.skip(f"modele absent ({chemin_modele}) : lancer {COMMANDE_ARTEFACTS}")
    # jamais d'entrainement ni d'ecriture : on lit les modeles finaux tels qu'ils sont (arbres et ensemble de 5 LSTM)
    inference = inf.charger_modeles("FD001", modeles=["xgboost_phase3", "lstm"], entrainer_si_absent=False,
                                    sauvegarder=False)
    if "xgboost_phase3" not in inference["modeles"]:
        pytest.skip(f"modele indisponible : {inference['indisponibles']} ; lancer {COMMANDE_ARTEFACTS}")
    # les modeles effectivement charges (le LSTM est saute seul si ses poids de models/04h manquent)
    modeles = ["xgboost_phase3"]
    if "lstm" in inference["modeles"]:
        modeles.append("lstm")
    for moteur in [1, 2, 3]:
        donnees = inf.mesures_moteur_test("FD001", moteur)
        mesures = donnees["mesures"]
        dernier_cycle = int(mesures["time_cycles"].iloc[-1])
        # la prediction de la demonstration : les mesures d'origine, au dernier cycle
        demo = inf.predire_au_cycle(inference, mesures, dernier_cycle, modeles)["predictions"]
        # les trois perturbations nulles, enchainees
        nulle = robustesse.tronquer_historique(mesures, 0)
        nulle = robustesse.ajouter_bruit(nulle, "sensor_11", 0, 1.0, graine=[1, moteur])
        nulle = robustesse.figer_capteur(nulle, "sensor_11", dernier_cycle)
        perturbee = inf.predire_au_cycle(inference, nulle, dernier_cycle, modeles)["predictions"]
        for modele in modeles:
            assert abs(perturbee[modele] - demo[modele]) < 1e-4
