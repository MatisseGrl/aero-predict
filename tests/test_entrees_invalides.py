"""
Entrees invalides : chaque test prouve qu'une mauvaise entree est REFUSEE avec un message qui dit quoi corriger.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_entrees_invalides.py

Trois cibles :
- `src.inference.lire_fichier_mesures` (fichier de mesures importe dans l'application) ;
- `src.contrat_predictions.valider_predictions` (fichiers de predictions lus par la page "Comparer") ;
- `src.alertes.classer_alerte` (cas limites du seuil d'alerte).
Aucun modele n'est charge : les tests lisent seulement data/ (jeu de test brut et plages du train).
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

# src.inference importe xgboost AVANT torch (ordre voulu, voir src/deep_learning.py)
from src import inference as inf  # noqa: E402
from src.alertes import (  # noqa: E402
    STATUT_ALERTE_CORRECTE,
    STATUT_ALERTE_MANQUEE,
    STATUT_FAUSSE_ALERTE,
    STATUT_RIEN_A_SIGNALER,
    classer_alerte,
)
from src.contrat_predictions import valider_predictions  # noqa: E402
from src.sous_jeux import charger_sous_jeu  # noqa: E402


def texte_moteur(sous_jeu="FD001", moteur=1, nb_cycles=None, modifier=None):
    """
    Ecrit un moteur du jeu de test au format C-MAPSS brut (une ligne par cycle, nombres separes par des espaces).

    Parameters
    ----------
    sous_jeu : str, optionnel
        Le sous-jeu du moteur.
    moteur : int, optionnel
        Le numero du moteur test.
    nb_cycles : int ou None, optionnel
        Garder seulement les nb_cycles premiers cycles (None : tous).
    modifier : dict ou None, optionnel
        colonne -> valeur a ecrire dans TOUTES les lignes (pour fabriquer une mesure aberrante).

    Returns
    -------
    str
        Le contenu du fichier.
    """
    test = charger_sous_jeu(sous_jeu, "test")
    tableau = test[test["unit_number"] == moteur].copy()
    if nb_cycles is not None:
        tableau = tableau.head(nb_cycles)
    if modifier is not None:
        for colonne in modifier:
            tableau[colonne] = modifier[colonne]
    lignes = []
    for ligne in tableau.itertuples(index=False):
        valeurs = []
        for valeur in ligne:
            valeurs.append(repr(valeur))
        lignes.append(" ".join(valeurs))
    return "\n".join(lignes)


def predictions_valides():
    """
    Fabrique un petit fichier de predictions respectant le contrat (2 moteurs, 3 cycles chacun).

    Returns
    -------
    pandas.DataFrame
        Les predictions.
    """
    lignes = []
    for moteur in [1, 2]:
        for cycle in [1, 2, 3]:
            ligne = {}
            ligne["unit_number"] = moteur
            ligne["time_cycles"] = cycle
            ligne["rul_predite"] = 50.0
            ligne["rul_vraie"] = 60.0
            ligne["rul_vraie_cappee"] = 60.0
            ligne["regime"] = 0
            lignes.append(ligne)
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------------------------------------------
# lire_fichier_mesures
# ---------------------------------------------------------------------------------------------------

def test_fichier_valide_et_moteurs_courts_acceptes():
    """Un vrai moteur de test est accepte, y compris tronque a 1, 8 ou 19 cycles : le garde-fou ne rejette pas a tort."""
    for nb_cycles in [None, 1, 8, 19]:
        mesures = inf.lire_fichier_mesures(texte_moteur(nb_cycles=nb_cycles), "FD001")
        if nb_cycles is not None:
            assert len(mesures) == nb_cycles


def test_capteur_manquant_refuse():
    """Un CSV sans la colonne sensor_11 est refuse, et le message nomme la colonne manquante."""
    colonnes = ["unit_number", "time_cycles", "op_setting_1", "op_setting_2", "op_setting_3"]
    for numero in range(1, 21):  # sensor_21 absent
        colonnes.append(f"sensor_{numero}")
    entete = ",".join(colonnes)
    ligne = ",".join(["1"] * 25)
    with pytest.raises(inf.ErreurFichierMesures, match="Colonnes manquantes dans l'en-tête : sensor_21"):
        inf.lire_fichier_mesures(entete + "\n" + ligne, "FD001")


def test_valeur_vide_refusee():
    """Une case vide dans un CSV est refusee : le message donne la ligne et la colonne."""
    colonnes = ["unit_number", "time_cycles", "op_setting_1", "op_setting_2", "op_setting_3"]
    for numero in range(1, 22):
        colonnes.append(f"sensor_{numero}")
    valeurs = texte_moteur(nb_cycles=1).split()  # une vraie ligne de mesures, 26 valeurs
    valeurs[10] = ""  # la case de sensor_6 est vide
    contenu = ",".join(colonnes) + "\n" + ",".join(valeurs)
    with pytest.raises(inf.ErreurFichierMesures, match=r"Ligne 2, colonne sensor_6 : '' n'est pas un nombre"):
        inf.lire_fichier_mesures(contenu, "FD001")


def test_deux_moteurs_refuses():
    """Un fichier qui contient deux moteurs est refuse : un seul moteur est attendu."""
    contenu = texte_moteur(moteur=1, nb_cycles=2) + "\n" + texte_moteur(moteur=2, nb_cycles=2)
    with pytest.raises(inf.ErreurFichierMesures, match="contient 2 moteurs"):
        inf.lire_fichier_mesures(contenu, "FD001")


def test_texte_quelconque_refuse():
    """Du texte qui n'est pas un fichier de mesures est refuse, avec le nombre de valeurs lues et attendues."""
    with pytest.raises(inf.ErreurFichierMesures, match="7 valeurs au lieu de 26"):
        inf.lire_fichier_mesures("bonjour je ne suis pas un fichier", "FD001")


def test_valeur_hors_plage_refusee():
    """sensor_11 x 1000 (cas de l'audit : 101 060 cycles predits sans message) est refuse, avec ligne, colonne, valeur et plage."""
    brut = charger_sous_jeu("FD001", "test")
    valeur = float(brut[brut["unit_number"] == 1]["sensor_11"].iloc[0]) * 1000.0
    contenu = texte_moteur(modifier={"sensor_11": valeur})
    with pytest.raises(inf.ErreurFichierMesures) as erreur:
        inf.lire_fichier_mesures(contenu, "FD001")
    message = str(erreur.value)
    assert "Ligne 1, colonne sensor_11" in message
    assert f"{valeur:g}" in message  # la valeur fautive
    assert "plage admise [" in message  # la plage admise
    assert "ne semble pas venir du sous-jeu" not in message  # un capteur aberrant n'accuse pas le sous-jeu


def test_valeur_non_finie_refusee():
    """Une valeur nan ou inf est refusee (message : valeur non finie), et 9e99, finie mais absurde, l'est comme hors plage."""
    with pytest.raises(inf.ErreurFichierMesures, match="valeur non finie"):
        inf.lire_fichier_mesures(texte_moteur(modifier={"sensor_11": float("nan")}), "FD001")
    with pytest.raises(inf.ErreurFichierMesures, match="valeur non finie"):
        inf.lire_fichier_mesures(texte_moteur(modifier={"sensor_11": float("inf")}), "FD001")
    with pytest.raises(inf.ErreurFichierMesures, match="hors de la plage admise"):
        inf.lire_fichier_mesures(texte_moteur(modifier={"sensor_11": 9e99}), "FD001")


def test_reglages_d_un_autre_sous_jeu_refuses():
    """Un moteur FD002 importe alors que FD001 est selectionne (cas de l'audit) est refuse, en le disant."""
    with pytest.raises(inf.ErreurFichierMesures, match="ne semble pas venir du sous-jeu FD001") as erreur:
        inf.lire_fichier_mesures(texte_moteur("FD002", 1), "FD001")
    assert "colonne op_setting_" in str(erreur.value)


def test_sans_sous_jeu_pas_de_controle_de_plage():
    """Sans sous-jeu, la lecture reste celle d'avant (aucune plage verifiee) : l'argument est facultatif."""
    mesures = inf.lire_fichier_mesures(texte_moteur(modifier={"sensor_11": 9e99}))
    assert float(mesures["sensor_11"].iloc[0]) == 9e99


# ---------------------------------------------------------------------------------------------------
# valider_predictions
# ---------------------------------------------------------------------------------------------------

def test_predictions_valides_acceptees():
    """Un fichier de predictions conforme au contrat passe sans erreur (le test negatif ci-dessous est donc significatif)."""
    valider_predictions(predictions_valides())


def test_predictions_colonne_manquante():
    """Une colonne obligatoire absente est refusee, et le message nomme la colonne."""
    tableau = predictions_valides().drop(columns=["rul_predite"])
    with pytest.raises(ValueError, match="Colonnes obligatoires manquantes : rul_predite"):
        valider_predictions(tableau)


def test_predictions_valeur_invalide():
    """Une RUL predite negative, une valeur manquante et un doublon (moteur, cycle) sont refuses avec un message precis."""
    negatif = predictions_valides()
    negatif.loc[0, "rul_predite"] = -3.0
    with pytest.raises(ValueError, match="1 valeur.s. de rul_predite sont negatives"):
        valider_predictions(negatif)
    manquant = predictions_valides()
    manquant.loc[0, "rul_predite"] = np.nan
    with pytest.raises(ValueError, match="1 valeur.s. manquante.s."):
        valider_predictions(manquant)
    doublon = predictions_valides()
    doublon.loc[1, "time_cycles"] = 1
    with pytest.raises(ValueError, match="doublon"):
        valider_predictions(doublon)


# ---------------------------------------------------------------------------------------------------
# classer_alerte
# ---------------------------------------------------------------------------------------------------

def test_alerte_cas_limites_du_seuil():
    """Egal au seuil compte comme en alerte (<=) ; un cycle de plus sort de l'alerte ; les quatre statuts sont atteints."""
    seuil = 30.0
    assert classer_alerte(30.0, 30.0, seuil) == (True, STATUT_ALERTE_CORRECTE)  # predite et vraie egales au seuil
    assert classer_alerte(30.1, 12.0, seuil) == (False, STATUT_ALERTE_MANQUEE)  # juste au-dessus : alerte manquee
    assert classer_alerte(29.9, 30.1, seuil) == (True, STATUT_FAUSSE_ALERTE)  # vraie juste au-dessus du seuil
    assert classer_alerte(30.1, 30.1, seuil) == (False, STATUT_RIEN_A_SIGNALER)
    assert classer_alerte(0.0, 0.0, seuil) == (True, STATUT_ALERTE_CORRECTE)  # RUL nulle : en alerte


# ---------------------------------------------------------------------------------------------------
# Derniere barriere : la prediction
# ---------------------------------------------------------------------------------------------------

def test_prediction_non_finie_ou_negative_refusee(monkeypatch):
    """Un modele qui rend NaN, l'infini ou une valeur negative ne produit jamais une RUL : une erreur claire a la place."""
    mesures = inf.lire_fichier_mesures(texte_moteur(nb_cycles=3), "FD001")
    inference = {"modeles": {"xgboost_phase3": {}}, "contexte": None}
    monkeypatch.setattr(inf, "appliquer_preparation", lambda contexte, recues: recues)  # preparation sans effet
    for mauvaise_valeur in [float("nan"), float("inf"), -4.0]:
        monkeypatch.setattr(inf, "predire_un_modele", lambda entree, preparees, v=mauvaise_valeur: v)
        with pytest.raises(inf.ErreurFichierMesures, match="Prédiction inexploitable de .* au cycle 3"):
            inf.predire_au_cycle(inference, mesures, 3)
    monkeypatch.setattr(inf, "predire_un_modele", lambda entree, preparees: 42.0)  # une valeur normale passe
    assert inf.predire_au_cycle(inference, mesures, 3)["predictions"]["xgboost_phase3"] == 42.0
