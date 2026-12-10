"""
Tests de src/incertitude.py (bootstrap sur les moteurs) : donnees synthetiques, aucun artefact requis.

Un dernier test relit les CSV bruts versionnes (docs/resultats/incertitude/) s'ils existent et recalcule le RMSE
ponctuel pour le comparer au JSON voisin ; il est saute proprement si ces fichiers n'existent pas encore.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_incertitude.py
"""

import csv
import json
import math
import os
import sys

import numpy as np
import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src.evaluation import rmse  # noqa: E402
from src.incertitude import (  # noqa: E402
    bornes_percentile,
    difference_appariee,
    intervalle_bootstrap,
    metriques_des_moteurs,
    metriques_par_tirage,
    tirer_indices_moteurs,
)

SOUS_JEUX_ATTENDUS = ["FD001", "FD002", "FD003", "FD004"]

DOSSIER_INCERTITUDE = os.path.join(RACINE_DEPOT, "docs", "resultats", "incertitude")


def fabriquer_jeu(nb_moteurs, graine=0, bruit=10.0):
    """
    Fabrique un jeu synthetique : RUL vraies tirees entre 5 et 125, predictions bruitees.

    Parameters
    ----------
    nb_moteurs : int
        Nombre de moteurs.
    graine : int, optionnel
        Graine du generateur de donnees.
    bruit : float, optionnel
        Ecart-type du bruit de prediction, en cycles.

    Returns
    -------
    tuple de numpy.ndarray
        (vrais, predits).
    """
    generateur = np.random.default_rng(graine)
    vrais = generateur.uniform(5, 125, size=nb_moteurs)
    predits = vrais + generateur.normal(0, bruit, size=nb_moteurs)
    return vrais, predits


def test_intervalle_contient_la_valeur_ponctuelle():
    """L'intervalle a 95 % contient la valeur ponctuelle, pour chacune des quatre metriques."""
    vrais, predits = fabriquer_jeu(100)
    resultat = intervalle_bootstrap(vrais, predits, nb_tirages=500)
    for nom in resultat:
        assert resultat[nom]["bas"] <= resultat[nom]["valeur"] <= resultat[nom]["haut"]


def test_intervalle_se_resserre_avec_plus_de_moteurs():
    """Avec 10 fois plus de moteurs, la largeur de l'intervalle du RMSE diminue."""
    vrais_petit, predits_petit = fabriquer_jeu(50, graine=1)
    vrais_grand, predits_grand = fabriquer_jeu(500, graine=1)
    petit = intervalle_bootstrap(vrais_petit, predits_petit, nb_tirages=500)["rmse"]
    grand = intervalle_bootstrap(vrais_grand, predits_grand, nb_tirages=500)["rmse"]
    assert (grand["haut"] - grand["bas"]) < (petit["haut"] - petit["bas"])


def test_deux_modeles_identiques_difference_nulle():
    """Deux modeles identiques : difference nulle, intervalle reduit a 0, jamais strictement meilleur."""
    vrais, predits = fabriquer_jeu(80)
    resultat = difference_appariee(vrais, predits, predits.copy(), nb_tirages=300)
    for nom in ["rmse", "score_nasa"]:
        assert resultat[nom]["difference"] == 0.0
        assert resultat[nom]["bas"] == 0.0
        assert resultat[nom]["haut"] == 0.0
        assert resultat[nom]["part_a_meilleur"] == 0.0  # comparaison stricte : une egalite n'est pas « meilleur »


def test_modele_clairement_meilleur_gagne_presque_toujours():
    """Un modele 10 fois moins bruite gagne dans presque tous les tirages, avec une difference negative."""
    vrais, mauvais = fabriquer_jeu(100, graine=3, bruit=20.0)
    bons = vrais + (mauvais - vrais) / 10.0
    resultat = difference_appariee(vrais, bons, mauvais, nb_tirages=300)
    assert resultat["rmse"]["difference"] < 0
    assert resultat["rmse"]["haut"] < 0
    assert resultat["rmse"]["part_a_meilleur"] > 0.99


def test_la_graine_rend_le_resultat_reproductible():
    """Meme graine : memes tirages et memes intervalles ; graine differente : tirages differents."""
    vrais, predits = fabriquer_jeu(60)
    un = intervalle_bootstrap(vrais, predits, nb_tirages=200, graine=7)
    deux = intervalle_bootstrap(vrais, predits, nb_tirages=200, graine=7)
    assert un == deux
    assert np.array_equal(tirer_indices_moteurs(60, 50, 7), tirer_indices_moteurs(60, 50, 7))
    assert not np.array_equal(tirer_indices_moteurs(60, 50, 7), tirer_indices_moteurs(60, 50, 8))


def test_tirages_sur_les_moteurs_pas_sur_les_cycles():
    """Chaque tirage contient autant de moteurs que le jeu, tous des indices valides de moteurs."""
    indices = tirer_indices_moteurs(30, 40, 0)
    assert indices.shape == (40, 30)
    assert indices.min() >= 0
    assert indices.max() <= 29


def test_exemple_calcule_a_la_main():
    """
    Quatre moteurs, vraies RUL 100, 50, 20, 10 ; predictions 100, 60, 45, 5.

    Ecarts (prediction - verite) : 0, +10, +25, -5.
    RMSE = racine((0 + 100 + 625 + 25) / 4) = racine(187,5) = 13,693...
    Surestimes de plus de 20 cycles : seulement +25 -> 1.
    Alertes manquees (vraie <= 30 et prediction > 30) : le moteur 3 (vraie 20, predite 45) -> 1 ; le moteur 4
    (vraie 10, predite 5) est bien alerte.
    Score NASA : moteur 2 : exp(10/10) - 1 ; moteur 3 : exp(25/10) - 1 ; moteur 4 : exp(5/13) - 1 (sous-estimation).
    """
    vrais = np.array([100.0, 50.0, 20.0, 10.0])
    predits = np.array([100.0, 60.0, 45.0, 5.0])
    resultat = metriques_des_moteurs(vrais, predits)
    assert resultat["rmse"] == pytest.approx(math.sqrt(187.5))
    assert resultat["nb_surestimes"] == 1
    assert resultat["alertes_manquees"] == 1
    attendu = (math.exp(1.0) - 1) + (math.exp(2.5) - 1) + (math.exp(5.0 / 13.0) - 1)
    assert resultat["score_nasa"] == pytest.approx(attendu)
    # la valeur ponctuelle de l'intervalle est la meme
    intervalle = intervalle_bootstrap(vrais, predits, nb_tirages=100)
    assert intervalle["rmse"]["valeur"] == pytest.approx(math.sqrt(187.5))


def test_prediction_negative_clippee_a_zero():
    """Une prediction negative est ramenee a 0 avant le calcul (meme protocole que les metriques publiees)."""
    resultat = metriques_des_moteurs(np.array([10.0]), np.array([-5.0]))
    assert resultat["rmse"] == pytest.approx(10.0)  # ecart de 10 et non de 15


def test_bornes_percentile_niveau_et_methode():
    """Sur 0, 1, ..., 1000 : 95 % donne les percentiles 2,5 et 97,5 (25 et 975), 80 % donne 100 et 900."""
    valeurs = np.arange(1001.0)
    assert bornes_percentile(valeurs) == pytest.approx((25.0, 975.0))
    assert bornes_percentile(valeurs, 0.80) == pytest.approx((100.0, 900.0))


def test_bootstrap_calcule_a_la_main_sur_trois_tirages():
    """
    Deux moteurs de vraie RUL 10, predictions 10 et 20 (ecarts 0 et +10) ; tirages choisis a la main :
    [0, 0] -> ecarts 0, 0 -> RMSE 0 ; [0, 1] -> 0, 10 -> racine(50) ; [1, 1] -> 10, 10 -> RMSE 10.
    """
    vrais = np.array([10.0, 10.0])
    predits = np.array([10.0, 20.0])
    indices = np.array([[0, 0], [0, 1], [1, 1]])
    tirages = metriques_par_tirage(vrais, predits, indices)
    assert tirages["rmse"] == pytest.approx([0.0, math.sqrt(50.0), 10.0])
    # surestimes de plus de 20 cycles : aucun (ecart max 10) ; le nombre de tirages est respecte
    assert list(tirages["nb_surestimes"]) == [0.0, 0.0, 0.0]


def test_difference_appariee_ponctuelle_a_la_main():
    """A = [10, 20], B parfait, vraie RUL 10 : difference de RMSE = racine(50) - 0, A jamais meilleur."""
    vrais = np.array([10.0, 10.0])
    resultat = difference_appariee(vrais, np.array([10.0, 20.0]), np.array([10.0, 10.0]), nb_tirages=200)
    assert resultat["rmse"]["difference"] == pytest.approx(math.sqrt(50.0))
    assert resultat["rmse"]["bas"] >= 0.0  # A ne fait jamais mieux que B sur aucun tirage
    assert resultat["rmse"]["haut"] <= 10.0 + 1e-9
    assert resultat["rmse"]["part_a_meilleur"] == 0.0


def test_nombre_de_tirages_invalide_refuse():
    """Zero ou un nombre negatif de tirages : erreur claire, pas une trace obscure de numpy."""
    with pytest.raises(ValueError):
        tirer_indices_moteurs(10, 0, 42)
    with pytest.raises(ValueError):
        tirer_indices_moteurs(10, -5, 42)


def test_csv_bruts_versionnes_redonnent_le_rmse_du_json():
    """
    Les CSV bruts versionnes suffisent a recalculer le RMSE ponctuel du JSON (saute si absents).

    Le test ne peut pas passer a vide : il exige les 4 sous-jeux, les memes modeles dans le CSV et dans le JSON,
    autant de lignes que de moteurs par modele, et 3 comparaisons appariees par sous-jeu.
    """
    chemin_json = os.path.join(DOSSIER_INCERTITUDE, "incertitude.json")
    if not os.path.isfile(chemin_json):
        pytest.skip("docs/resultats/incertitude/ pas encore genere")
    with open(chemin_json, encoding="utf-8") as fichier:
        rapport = json.load(fichier)

    assert set(rapport["resultats"]) == set(SOUS_JEUX_ATTENDUS)
    for sous_jeu in SOUS_JEUX_ATTENDUS:
        chemin_csv = os.path.join(DOSSIER_INCERTITUDE, "incertitude_" + sous_jeu + "_brut.csv")
        assert os.path.isfile(chemin_csv), chemin_csv
        vrais_par_modele = {}
        predits_par_modele = {}
        with open(chemin_csv, encoding="utf-8", newline="") as fichier:
            for ligne in csv.DictReader(fichier):
                modele = ligne["modele"]
                if modele not in vrais_par_modele:
                    vrais_par_modele[modele] = []
                    predits_par_modele[modele] = []
                vrais_par_modele[modele].append(float(ligne["rul_vraie"]))
                predits_par_modele[modele].append(float(ligne["rul_predite"]))
        assert set(vrais_par_modele) == set(rapport["resultats"][sous_jeu])
        assert len(rapport["comparaisons"][sous_jeu]) == 3
        for modele in rapport["resultats"][sous_jeu]:
            entree = rapport["resultats"][sous_jeu][modele]
            assert len(vrais_par_modele[modele]) == entree["nb_moteurs"]
            vrais = np.array(vrais_par_modele[modele])
            predits = np.clip(np.array(predits_par_modele[modele]), 0, None)
            attendu = entree["metriques"]["rmse"]["valeur"]
            assert rmse(vrais, predits) == pytest.approx(attendu, rel=1e-9)
