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


def texte_depuis_tableau(tableau):
    """
    Ecrit un tableau de mesures (un moteur) au format C-MAPSS brut : une ligne par cycle, valeurs separees par des espaces.

    Parameters
    ----------
    tableau : pandas.DataFrame
        Les mesures d'un moteur (26 colonnes de src/preprocessing.COLUMNS).

    Returns
    -------
    str
        Le contenu du fichier.
    """
    lignes = []
    for ligne in tableau.itertuples(index=False):
        valeurs = []
        for valeur in ligne:
            valeurs.append(repr(float(valeur)))
        lignes.append(" ".join(valeurs))
    return "\n".join(lignes)


def moteurs_de_test(sous_jeu):
    """
    Decoupe le jeu de test brut d'un sous-jeu en moteurs.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    list de pandas.DataFrame
        Un tableau par moteur, dans l'ordre des numeros.
    """
    # jeu de test officiel lu pour MESURER seulement (EX-10) : aucun seuil ni aucune regle n'est reglee d'apres lui
    test = charger_sous_jeu(sous_jeu, "test")
    moteurs = []
    for numero in sorted(test["unit_number"].unique()):
        moteurs.append(test[test["unit_number"] == numero])
    return moteurs


def texte_csv(nb_cycles=3, entete=None, remplacer=None):
    """
    Ecrit les premiers cycles du moteur 1 de FD001 en CSV avec en-tete (virgules).

    Parameters
    ----------
    nb_cycles : int, optionnel
        Le nombre de cycles.
    entete : list de str ou None, optionnel
        Les noms de colonnes a ecrire (None : les 26 noms de src/preprocessing.COLUMNS).
    remplacer : dict ou None, optionnel
        indice de colonne -> texte a ecrire a sa place dans la derniere ligne (pour une virgule decimale).

    Returns
    -------
    str
        Le contenu du fichier.
    """
    cases_par_ligne = texte_moteur(nb_cycles=nb_cycles).split("\n")
    if entete is None:
        entete = list(inf.COLUMNS)
    lignes = [",".join(entete)]
    for position in range(len(cases_par_ligne)):
        cases = cases_par_ligne[position].split()
        if remplacer is not None and position == len(cases_par_ligne) - 1:
            for indice in remplacer:
                cases[indice] = remplacer[indice]
        lignes.append(",".join(cases))
    return "\n".join(lignes)


# ---------------------------------------------------------------------------------------------------
# Messages de lecture : virgule decimale, en-tete en majuscules, en-tete non reconnu
# ---------------------------------------------------------------------------------------------------

def test_virgule_decimale_d_excel_francais_dit_quoi_faire():
    """Un CSV d'Excel francais ("0,0023" entre guillemets, separateur ;) donne un message qui demande le point."""
    ligne = texte_moteur(nb_cycles=1).split()
    ligne[2] = '"0,0023"'  # op_setting_1 ecrit avec une virgule decimale
    contenu = ";".join(inf.COLUMNS) + "\n" + ";".join(ligne)
    with pytest.raises(inf.ErreurFichierMesures) as erreur:
        inf.lire_fichier_mesures(contenu, "FD001")
    message = str(erreur.value)
    assert "Ligne 2, colonne op_setting_1" in message
    assert "'0,0023' n'est pas un nombre" in message
    assert "séparateur décimal : utiliser le point" in message


def test_pas_de_conseil_de_virgule_sans_virgule():
    """Une valeur non numerique SANS virgule n'ajoute pas le conseil sur le separateur decimal."""
    ligne = texte_moteur(nb_cycles=1).split()
    ligne[5] = "abc"
    contenu = ";".join(inf.COLUMNS) + "\n" + ";".join(ligne)
    with pytest.raises(inf.ErreurFichierMesures) as erreur:
        inf.lire_fichier_mesures(contenu, "FD001")
    assert "'abc' n'est pas un nombre" in str(erreur.value)
    assert "séparateur décimal" not in str(erreur.value)


def test_en_tete_en_majuscules_reconnu():
    """Un en-tete ecrit en majuscules (UNIT_NUMBER, TIME_CYCLES...) est lu comme le meme en-tete en minuscules."""
    majuscules = []
    for nom in inf.COLUMNS:
        majuscules.append(nom.upper())
    mesures = inf.lire_fichier_mesures(texte_csv(nb_cycles=3, entete=majuscules), "FD001")
    attendu = inf.lire_fichier_mesures(texte_moteur(nb_cycles=3), "FD001")
    assert len(mesures) == 3
    assert mesures.equals(attendu)


def test_en_tete_non_reconnu_donne_les_noms_attendus():
    """Une premiere ligne de mots qui n'est pas un en-tete connu dit quels noms de colonnes sont attendus."""
    contenu = "numero moteur cycle reglage\n" + texte_moteur(nb_cycles=2)
    with pytest.raises(inf.ErreurFichierMesures) as erreur:
        inf.lire_fichier_mesures(contenu, "FD001")
    message = str(erreur.value)
    assert "Ligne 1 : 4 valeurs au lieu de 26" in message
    assert "En-tête non reconnu : noms attendus unit_number, time_cycles, op_setting_1" in message


def test_csv_excel_francais_sans_en_tete_dit_quoi_faire():
    """Un CSV a ';' et virgules decimales SANS en-tete n'est pas pris pour un en-tete mal ecrit."""
    contenu = "1;1;-0,0007;-0,0004;100;518,67\n"
    with pytest.raises(inf.ErreurFichierMesures) as erreur:
        inf.lire_fichier_mesures(contenu, "FD001")
    message = str(erreur.value)
    assert "Ligne 1 : 1 valeurs au lieu de 26" in message
    assert "sans en-tête" in message
    assert "séparateur décimal : utiliser le point" in message
    assert "En-tête non reconnu" not in message


def test_ligne_de_mesures_trop_courte_n_est_pas_un_en_tete():
    """Une premiere ligne NUMERIQUE mais incomplete garde le message de comptage, sans parler d'en-tete."""
    contenu = "1 1 0.5 0.5 100\n"
    with pytest.raises(inf.ErreurFichierMesures) as erreur:
        inf.lire_fichier_mesures(contenu, "FD001")
    assert "5 valeurs au lieu de 26" in str(erreur.value)
    assert "En-tête non reconnu" not in str(erreur.value)


# ---------------------------------------------------------------------------------------------------
# Colonnes constantes a l'entrainement : avertissement, jamais de refus
# ---------------------------------------------------------------------------------------------------

def test_colonnes_constantes_memorisees():
    """Sur FD001, les 7 colonnes constantes du train sont memorisees avec leur valeur ; FD002 n'en a aucune."""
    constantes = inf.colonnes_constantes("FD001")
    assert sorted(constantes) == ["op_setting_3", "sensor_1", "sensor_10", "sensor_16", "sensor_18", "sensor_19", "sensor_5"]
    assert constantes["sensor_1"] == pytest.approx(518.67)
    assert inf.colonnes_constantes("FD002") == {}
    for colonne in constantes:  # une colonne constante n'a pas de plage
        assert colonne not in inf.plages_entrainement("FD001")


def test_colonne_constante_aberrante_avertit_sans_refuser():
    """sensor_1 = 1e9 sur FD001 : le fichier est accepte, la prediction n'est pas touchee, un avertissement le dit."""
    mesures = inf.lire_fichier_mesures(texte_moteur(nb_cycles=4, modifier={"sensor_1": 1e9}), "FD001")
    assert len(mesures) == 4
    assert float(mesures["sensor_1"].iloc[0]) == 1e9  # la valeur n'est pas modifiee
    avertissements = mesures.attrs["avertissements"]
    assert len(avertissements) == 1  # un seul message pour la colonne, pas un par ligne
    assert "colonne sensor_1 ignorée par les modèles, valeur inhabituelle : 1e+09" in avertissements[0]
    assert "ligne 1" in avertissements[0]
    assert "4 ligne(s)" in avertissements[0]
    assert "518.67" in avertissements[0]


def test_plusieurs_colonnes_constantes_aberrantes_un_message_chacune():
    """Deux colonnes constantes aberrantes donnent deux avertissements, un par colonne."""
    mesures = inf.lire_fichier_mesures(texte_moteur(nb_cycles=2, modifier={"sensor_1": 1e9, "sensor_18": 5.0}), "FD001")
    assert len(mesures.attrs["avertissements"]) == 2


def test_fichier_normal_sans_avertissement_et_sans_sous_jeu():
    """Un moteur normal n'a aucun avertissement ; sans sous-jeu, la liste existe et reste vide."""
    assert inf.lire_fichier_mesures(texte_moteur(nb_cycles=3), "FD001").attrs["avertissements"] == []
    assert inf.lire_fichier_mesures(texte_moteur(nb_cycles=3, modifier={"sensor_1": 1e9})).attrs["avertissements"] == []


def test_aucun_faux_avertissement_ni_faux_rejet_sur_les_707_moteurs_de_test():
    """
    Les 707 moteurs de test des 4 sous-jeux (100 + 259 + 100 + 248) passent sous leur propre sous-jeu, sans avertissement.

    Le jeu de test sert ici a MESURER seulement (EX-10) : le seuil des avertissements (SEUIL_ECART_CONSTANTE) et
    celui du controle des regimes (NB_MIN_CYCLES_SIX_REGIMES) sont fixes dans src/inference.py avant cette mesure.
    """
    nb_moteurs = 0
    nb_avertissements = 0
    for sous_jeu in ["FD001", "FD002", "FD003", "FD004"]:
        for tableau in moteurs_de_test(sous_jeu):
            mesures = inf.lire_fichier_mesures(texte_depuis_tableau(tableau), sous_jeu)  # leve si faux rejet
            nb_moteurs = nb_moteurs + 1
            nb_avertissements = nb_avertissements + len(mesures.attrs["avertissements"])
    assert nb_moteurs == 707
    assert nb_avertissements == 0


# ---------------------------------------------------------------------------------------------------
# Coherence du sous-jeu : un moteur a un regime refuse sous un sous-jeu a six regimes
# ---------------------------------------------------------------------------------------------------

def test_fichier_fd001_refuse_sous_fd002_et_fd004():
    """Un moteur de FD001 (un seul regime) est refuse quand FD002 ou FD004 (six regimes) est selectionne."""
    for sous_jeu in ["FD002", "FD004"]:
        with pytest.raises(inf.ErreurFichierMesures) as erreur:
            inf.lire_fichier_mesures(texte_moteur("FD001", 1), sous_jeu)
        message = str(erreur.value)
        assert "seul régime" in message
        assert sous_jeu in message
        assert "FD001 ou FD003" in message


def test_fichier_fd003_refuse_sous_fd004():
    """Meme regle pour FD003 sous FD004, et pour un moteur FD001 tronque a exactement 10 cycles."""
    with pytest.raises(inf.ErreurFichierMesures, match="seul régime"):
        inf.lire_fichier_mesures(texte_moteur("FD003", 1), "FD004")
    with pytest.raises(inf.ErreurFichierMesures, match="seul régime"):
        inf.lire_fichier_mesures(texte_moteur("FD001", 1, nb_cycles=inf.NB_MIN_CYCLES_SIX_REGIMES), "FD002")


def test_limite_fichier_court_d_un_autre_sous_jeu_non_detecte():
    """
    LIMITE DECLAREE : sous 10 cycles, un fichier de FD001 passe sous FD002 (un vrai moteur de FD002 n'a pas encore vu
    plusieurs regimes en 3 cycles : 6 a 9 moteurs sur 250 seraient rejetes a tort). Ce test documente le trou.
    """
    mesures = inf.lire_fichier_mesures(texte_moteur("FD001", 1, nb_cycles=inf.NB_MIN_CYCLES_SIX_REGIMES - 1), "FD002")
    assert len(mesures) == inf.NB_MIN_CYCLES_SIX_REGIMES - 1


def test_dix_premiers_cycles_de_chaque_moteur_six_regimes_acceptes():
    """
    Les 10 premiers cycles de chacun des 507 moteurs de test de FD002 et FD004 sont acceptes (aucun faux rejet).
    Mesure seule (EX-10) : le jeu de test ne sert pas a regler NB_MIN_CYCLES_SIX_REGIMES, fixe a priori.
    """
    nb_moteurs = 0
    for sous_jeu in ["FD002", "FD004"]:
        for tableau in moteurs_de_test(sous_jeu):
            inf.lire_fichier_mesures(texte_depuis_tableau(tableau.head(inf.NB_MIN_CYCLES_SIX_REGIMES)), sous_jeu)
            nb_moteurs = nb_moteurs + 1
    assert nb_moteurs == 507


def test_moteur_fd002_accepte_sous_fd004_et_refuse_sous_fd001():
    """Un moteur a six regimes reste accepte sous l'autre sous-jeu a six regimes, et refuse sous un sous-jeu a un regime."""
    assert len(inf.lire_fichier_mesures(texte_moteur("FD002", 1), "FD004")) > 0
    with pytest.raises(inf.ErreurFichierMesures, match="ne semble pas venir du sous-jeu FD001"):
        inf.lire_fichier_mesures(texte_moteur("FD002", 1), "FD001")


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
