"""
IVVQ, lettre V (premiere) : VERIFICATION INDEPENDANTE. Question posee : « le produit est-il conforme aux exigences
ecrites (docs/exigences/exigences.csv) ? »

Pour un non-specialiste : verifier, c'est comparer le produit a sa specification. Les 515 tests du depot le font
deja, fonction par fonction, mais avec le code du projet lui-meme. Le cours IVVQ (Thales : Ariane 5, 737 MAX)
insiste sur l'INDEPENDANCE de la verification : si le meme code produit un chiffre puis le controle, une erreur
dans ce code passe deux fois inapercue. Ici, chaque test refait le calcul AUTREMENT : il relit les fichiers bruts
(data/, docs/resultats/) et applique une formule ecrite dans le test (numpy, pandas). On n'importe JAMAIS
src.evaluation pour obtenir le chiffre verifie ; le produit n'est importe que pour comparer SA reponse a notre
recalcul (ex. la regle d'alerte, la cible d'entrainement, la lecture d'un fichier).

Les criteres sont ecrits AVANT la mesure, a partir des exigences. Un artefact absent fait sauter le test avec la
commande a lancer, il ne le fait jamais echouer.

Tests (identifiant A = automatique, pour ne pas confondre avec les fiches humaines VER-01... de
docs/recette/fiches_ivvq_2026-12-09.md) :

- VER-A01 : RMSE et score NASA de test de FD001 recalcules depuis les predictions versionnees (SC-01, SC-02, EX-06).
- VER-A02 : RMSE, score NASA et surestimations de plus de 20 cycles recalcules sur les 4 sous-jeux (EX-11, EX-12).
- VER-A03 : cible d'entrainement (RUL plafonnee a 125) recalculee depuis train_FD001.txt brut (EX-05, CO-08, CO-09).
- VER-A04 : capteurs constants recalcules depuis le train brut, absents des entrees des modeles (EX-02, CO-03, CO-04).
- VER-A05 : causalite par troncature, le futur supprime ne change aucune prediction (EX-14).
- VER-A06 : regle d'alerte du produit egale a la regle recodee, sur une grille exhaustive (CO-29, IH-07).
- VER-A07 : domaine de validite des entrees, borne admise acceptee et juste au-dela refusee (SE-03, Ariane 5).
- VER-A08 : nombre de moteurs, de lignes de RUL, de colonnes et de valeurs manquantes des fichiers bruts (EX-01, PA-01).
"""

import json
import math
import os

import numpy as np
import pandas as pd
import pytest

from tests.ivvq.conftest import (
    COMMANDE_PREPARATION,
    DOSSIER_DONNEES,
    DOSSIER_RESULTATS,
    MOTEUR_PROCHE_PANNE,
    SEUIL_ALERTE,
    exiger_modeles,
)

# ---------------------------------------------------------------------------------------------------------------
# Constantes ecrites a partir des exigences (AVANT toute mesure)
# ---------------------------------------------------------------------------------------------------------------

# les quatre sous-jeux du dataset NASA C-MAPSS
SOUS_JEUX = ["FD001", "FD002", "FD003", "FD004"]

# les 26 colonnes d'un fichier C-MAPSS brut, ecrites ici a la main d'apres data/readme.txt (pas importees du produit)
COLONNES_BRUTES = ["unit_number", "time_cycles", "op_setting_1", "op_setting_2", "op_setting_3"]
for _numero in range(1, 22):
    COLONNES_BRUTES.append("sensor_" + str(_numero))

# dossier des predictions et chiffres de test des reseaux retenus (recherche 04h)
DOSSIER_04H = os.path.join(DOSSIER_RESULTATS, "04h")

# colonne des predictions du modele retenu : l'ensemble de 5 LSTM
COLONNE_MODELE_RETENU = "lstm_5_graines"

# seuils de SC-01, SC-02 et EX-06 (exigences.csv)
SEUIL_RMSE_SOUTENANCE_1 = 18.91  # SC-01 : XGBoost a la soutenance 1
SEUIL_RMSE_BENCHMARK = 18.97  # EX-06 : benchmark exploratoire (Random Forest)
SEUIL_SCORE_NASA_SOUTENANCE_1 = 1082.6  # SC-02 : XGBoost a la soutenance 1

# chiffres publies pour le modele retenu sur FD001 (README, matrice de conformite), a l'arrondi pres
RMSE_PUBLIE_FD001 = 11.16
SCORE_NASA_PUBLIE_FD001 = 227.2

# surestimation dangereuse : prediction - verite strictement superieure a 20 cycles (EX-11)
SEUIL_SURESTIMATION = 20.0

# plafond de la RUL d'entrainement (EX-05, CO-09)
PLAFOND_RUL = 125

# capteurs constants de FD001 attendus (EX-02 : 6 capteurs sur 21)
CAPTEURS_CONSTANTS_ATTENDUS_FD001 = ["sensor_1", "sensor_5", "sensor_10", "sensor_16", "sensor_18", "sensor_19"]

# nombre de moteurs (entrainement, test) de chaque sous-jeu, d'apres data/readme.txt (EX-01)
MOTEURS_ATTENDUS = {
    "FD001": (100, 100),
    "FD002": (260, 259),
    "FD003": (100, 100),
    "FD004": (249, 248),
}

# cycle "present" de l'essai de causalite (EX-14)
CYCLE_TRONCATURE = 100

# colonnes de FD001 dont on eprouve la borne admise (SE-03) : 3 capteurs variables et 1 reglage
COLONNES_BORNES = ["sensor_2", "sensor_7", "sensor_11", "op_setting_1"]

# "juste au-dela" de la borne : un millieme de l'etendue observee a l'entrainement
FRACTION_AU_DELA = 0.001


# ---------------------------------------------------------------------------------------------------------------
# Lecture des fichiers bruts (code du test, independant de src/)
# ---------------------------------------------------------------------------------------------------------------

def exiger_fichier(chemin, commande):
    """
    Saute le test si un fichier necessaire manque, en citant la commande qui le produit.

    Parameters
    ----------
    chemin : str
        Le chemin du fichier attendu.
    commande : str
        La commande a lancer pour l'obtenir.
    """
    if not os.path.exists(chemin):
        pytest.skip(f"fichier absent : {chemin} (lancer {commande})")


def lire_brut(sous_jeu, partie):
    """
    Lit un fichier C-MAPSS brut (train ou test) avec pandas seul, sans passer par src/.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    partie : str
        "train" ou "test".

    Returns
    -------
    pandas.DataFrame
        Une ligne par cycle, colonnes COLONNES_BRUTES (si le fichier a bien 26 colonnes).
    """
    chemin = os.path.join(DOSSIER_DONNEES, partie + "_" + sous_jeu + ".txt")
    exiger_fichier(chemin, "git checkout -- data/ (le dataset est versionne)")
    # separateur : espaces de largeur variable ; pas d'en-tete dans les fichiers NASA
    tableau = pd.read_csv(chemin, sep=r"\s+", header=None)
    # on ne nomme les colonnes que si le compte est le bon (VER-A08 verifie ce compte a part)
    if tableau.shape[1] == len(COLONNES_BRUTES):
        tableau.columns = COLONNES_BRUTES
    return tableau


def lire_rul_brute(sous_jeu):
    """
    Lit data/RUL_FD00X.txt : la vraie RUL de chaque moteur de test a son dernier cycle observe.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    numpy.ndarray
        Une valeur par moteur de test, dans l'ordre des moteurs (1, 2, 3, ...).
    """
    chemin = os.path.join(DOSSIER_DONNEES, "RUL_" + sous_jeu + ".txt")
    exiger_fichier(chemin, "git checkout -- data/ (le dataset est versionne)")
    tableau = pd.read_csv(chemin, sep=r"\s+", header=None)
    # une seule colonne de nombres
    return tableau.iloc[:, 0].to_numpy(dtype=float)


def chemins_resultats_test(sous_jeu):
    """
    Donne les chemins du CSV de predictions au dernier cycle et du JSON des chiffres publies d'un sous-jeu.

    FD001 a des noms sans suffixe (04h_test...), les autres sous-jeux un suffixe (04h_fd002_test...).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    (str, str)
        Chemin du CSV, chemin du JSON.
    """
    if sous_jeu == "FD001":
        prefixe = "04h_test"
    else:
        prefixe = "04h_" + sous_jeu.lower() + "_test"
    chemin_csv = os.path.join(DOSSIER_04H, prefixe + "_dernier_cycle.csv")
    chemin_json = os.path.join(DOSSIER_04H, prefixe + ".json")
    return chemin_csv, chemin_json


# ---------------------------------------------------------------------------------------------------------------
# Formules des metriques, recodees dans le test (pas d'import de src.evaluation)
# ---------------------------------------------------------------------------------------------------------------

def recalculer_rmse(vrais, predits):
    """
    Racine de l'erreur quadratique moyenne, ecrite a la main.

    Parameters
    ----------
    vrais : numpy.ndarray
        Les vraies RUL.
    predits : numpy.ndarray
        Les RUL predites.

    Returns
    -------
    float
        sqrt(moyenne((predit - vrai)^2)).
    """
    somme_carres = 0.0
    for position in range(len(vrais)):
        ecart = float(predits[position]) - float(vrais[position])
        somme_carres = somme_carres + ecart * ecart
    return math.sqrt(somme_carres / len(vrais))


def recalculer_score_nasa(vrais, predits):
    """
    Score NASA (Saxena et al. 2008), ecrit a la main : penalite exponentielle, plus forte en surestimation.

    Avec d = predit - vrai : exp(-d / 13) - 1 si d < 0 (sous-estimation), exp(d / 10) - 1 sinon ; somme sur les moteurs.

    Parameters
    ----------
    vrais : numpy.ndarray
        Les vraies RUL.
    predits : numpy.ndarray
        Les RUL predites.

    Returns
    -------
    float
        Le score (plus bas = meilleur).
    """
    score = 0.0
    for position in range(len(vrais)):
        ecart = float(predits[position]) - float(vrais[position])
        if ecart < 0:
            # sous-estimation : on arrete le moteur trop tot, penalite plus douce
            score = score + math.exp(-ecart / 13.0) - 1.0
        else:
            # surestimation : on le laisse voler trop longtemps, penalite plus forte
            score = score + math.exp(ecart / 10.0) - 1.0
    return score


def recalculer_surestimations(vrais, predits):
    """
    Compte les moteurs surestimes de plus de SEUIL_SURESTIMATION cycles (predit - vrai > 20).

    Parameters
    ----------
    vrais : numpy.ndarray
        Les vraies RUL.
    predits : numpy.ndarray
        Les RUL predites.

    Returns
    -------
    int
        Le nombre de surestimations dangereuses.
    """
    compte = 0
    for position in range(len(vrais)):
        ecart = float(predits[position]) - float(vrais[position])
        if ecart > SEUIL_SURESTIMATION:
            compte = compte + 1
    return compte


def predictions_ramenees_a_zero(colonne):
    """
    Ramene a 0 les predictions negatives (une RUL negative n'a pas de sens physique), sans boucle cachee.

    Parameters
    ----------
    colonne : pandas.Series
        Les predictions lues dans le CSV.

    Returns
    -------
    numpy.ndarray
        Les predictions, chaque valeur negative remplacee par 0.
    """
    valeurs = colonne.to_numpy(dtype=float)
    resultat = np.zeros(len(valeurs))
    for position in range(len(valeurs)):
        if valeurs[position] > 0:
            resultat[position] = valeurs[position]
    return resultat


def lire_predictions_dernier_cycle(sous_jeu):
    """
    Lit le CSV versionne des predictions au dernier cycle de test et verifie que la verite est celle de data/.

    La colonne rul_vraie, rangee par numero de moteur, doit etre exactement data/RUL_FD00X.txt (RUL NON plafonnee) :
    sinon le chiffre recalcule ne prouverait rien.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        Les vraies RUL (rangees par moteur) et les predictions du modele retenu ramenees a 0.
    """
    chemin_csv, _ = chemins_resultats_test(sous_jeu)
    exiger_fichier(chemin_csv, "python scripts/publier_reseaux_04h.py")
    tableau = pd.read_csv(chemin_csv)
    # rangement par numero de moteur, pour aligner avec RUL_FD00X.txt
    tableau = tableau.sort_values("unit_number").reset_index(drop=True)

    # les numeros de moteurs doivent etre 1, 2, ..., n sans trou ni doublon
    attendus = np.arange(1, len(tableau) + 1)
    assert np.array_equal(tableau["unit_number"].to_numpy(), attendus), \
        f"{sous_jeu} : numeros de moteurs du CSV differents de 1..{len(tableau)}"

    # la verite du CSV doit etre celle du fichier NASA (et donc non plafonnee)
    vrais = tableau["rul_vraie"].to_numpy(dtype=float)
    rul_nasa = lire_rul_brute(sous_jeu)
    assert len(vrais) == len(rul_nasa), f"{sous_jeu} : {len(vrais)} moteurs dans le CSV, {len(rul_nasa)} dans RUL_{sous_jeu}.txt"
    assert np.array_equal(vrais, rul_nasa), f"{sous_jeu} : rul_vraie du CSV differente de data/RUL_{sous_jeu}.txt"

    # predictions du modele retenu : presentes, finies, ramenees a 0 si negatives
    assert COLONNE_MODELE_RETENU in tableau.columns, f"{sous_jeu} : colonne {COLONNE_MODELE_RETENU} absente du CSV"
    predits = predictions_ramenees_a_zero(tableau[COLONNE_MODELE_RETENU])
    assert bool(np.all(np.isfinite(predits))), f"{sous_jeu} : prediction non finie dans le CSV"
    return vrais, predits


# ---------------------------------------------------------------------------------------------------------------
# Objets partages, calcules une fois par fichier
# ---------------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def contexte_train_fd001():
    """
    Preparation du train de FD001 par le produit (`preparer_sous_jeu_train`), pour COMPARER sa cible et ses entrees
    a notre recalcul. Calculee une fois pour VER-A03 et VER-A04.

    Returns
    -------
    dict
        Le contexte renvoye par `src.sous_jeux.preparer_sous_jeu_train("FD001")`.
    """
    from src.sous_jeux import preparer_sous_jeu_train  # import ici : la preparation n'est utile qu'a deux tests
    return preparer_sous_jeu_train("FD001")


# ---------------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------------

def test_ver_a01_rmse_et_score_nasa_fd001_recalcules():
    """
    VER-A01 : le RMSE et le score NASA de test du modele retenu (ensemble de 5 LSTM) sur FD001, recalcules a la
    main depuis le fichier de predictions versionne, battent les seuils fixes et redonnent les chiffres publies.

    Exigences : SC-01, SC-02, EX-06.
    Critere : rul_vraie (non plafonnee) egale a data/RUL_FD001.txt ; RMSE < 18,91 et < 18,97 ; score NASA < 1082,6 ;
    RMSE arrondi a 2 decimales = 11,16 et score arrondi a 1 decimale = 227,2.
    """
    # lecture et controle de la verite (egalite avec RUL_FD001.txt), predictions ramenees a 0
    vrais, predits = lire_predictions_dernier_cycle("FD001")
    assert len(vrais) == 100, f"FD001 : {len(vrais)} moteurs de test au lieu de 100"

    # recalcul independant des deux metriques
    rmse = recalculer_rmse(vrais, predits)
    score = recalculer_score_nasa(vrais, predits)

    # seuils des exigences
    assert rmse < SEUIL_RMSE_SOUTENANCE_1, f"SC-01 : RMSE recalcule {rmse:.4f} >= {SEUIL_RMSE_SOUTENANCE_1}"
    assert rmse < SEUIL_RMSE_BENCHMARK, f"EX-06 : RMSE recalcule {rmse:.4f} >= {SEUIL_RMSE_BENCHMARK}"
    assert score < SEUIL_SCORE_NASA_SOUTENANCE_1, f"SC-02 : score NASA recalcule {score:.3f} >= {SEUIL_SCORE_NASA_SOUTENANCE_1}"

    # egalite avec les chiffres publies, a l'arrondi pres
    assert round(rmse, 2) == RMSE_PUBLIE_FD001, f"RMSE recalcule {rmse:.4f}, publie {RMSE_PUBLIE_FD001}"
    assert round(score, 1) == SCORE_NASA_PUBLIE_FD001, f"score NASA recalcule {score:.3f}, publie {SCORE_NASA_PUBLIE_FD001}"


@pytest.mark.parametrize("sous_jeu", SOUS_JEUX)
def test_ver_a02_metriques_des_quatre_sous_jeux_recalculees(sous_jeu):
    """
    VER-A02 : pour chacun des 4 sous-jeux, le RMSE, le score NASA et le nombre de surestimations de plus de 20 cycles
    du modele retenu, recalcules depuis les predictions versionnees, sont finis et egaux aux chiffres publies.

    Exigences : EX-11, EX-12.
    Critere : les trois chiffres sont finis ; RMSE et score NASA egaux a ceux du JSON publie a 1e-6 pres (relatif) ;
    nombre de surestimations egal exactement.
    """
    # lecture des predictions (et controle de la verite contre data/RUL_FD00X.txt)
    vrais, predits = lire_predictions_dernier_cycle(sous_jeu)

    # recalcul independant
    rmse = recalculer_rmse(vrais, predits)
    score = recalculer_score_nasa(vrais, predits)
    surestimations = recalculer_surestimations(vrais, predits)

    # les chiffres doivent exister et etre finis (EX-11)
    assert math.isfinite(rmse), f"{sous_jeu} : RMSE non fini"
    assert math.isfinite(score), f"{sous_jeu} : score NASA non fini"

    # chiffres publies dans le JSON du sous-jeu
    _, chemin_json = chemins_resultats_test(sous_jeu)
    exiger_fichier(chemin_json, "python scripts/publier_reseaux_04h.py")
    with open(chemin_json, encoding="utf-8") as fichier:
        publie = json.load(fichier)
    assert publie["sous_jeu"] == sous_jeu, f"le JSON {chemin_json} annonce le sous-jeu {publie['sous_jeu']}"
    metriques = publie["metriques_test"][COLONNE_MODELE_RETENU]

    # comparaison recalcul / publie
    assert len(vrais) == metriques["nb_lignes"], f"{sous_jeu} : {len(vrais)} moteurs recalcules, {metriques['nb_lignes']} publies"
    assert math.isclose(rmse, metriques["rmse"], rel_tol=1e-6), f"{sous_jeu} : RMSE recalcule {rmse:.4f}, publie {metriques['rmse']:.4f}"
    assert math.isclose(score, metriques["score_nasa"], rel_tol=1e-6), \
        f"{sous_jeu} : score NASA recalcule {score:.3f}, publie {metriques['score_nasa']:.3f}"
    assert surestimations == metriques["nb_surestimes"], \
        f"{sous_jeu} : {surestimations} surestimations recalculees, {metriques['nb_surestimes']} publiees"


def test_ver_a03_cible_rul_plafonnee_recalculee_depuis_le_brut(contexte_train_fd001):
    """
    VER-A03 : la cible d'entrainement de FD001 (duree de vie restante plafonnee a 125), recalculee depuis
    train_FD001.txt brut, est exactement celle que le projet donne aux modeles, ligne a ligne.

    Exigences : EX-05, CO-08, CO-09.
    Critere : RUL = dernier cycle du moteur - cycle, puis min(RUL, 125) ; egalite exacte avec la cible y du produit
    sur chaque (moteur, cycle) ; maximum = 125 ; RUL = 0 au dernier cycle de chaque moteur.
    """
    # 1. recalcul a partir du fichier brut
    brut = lire_brut("FD001", "train")
    dernier_cycle_par_moteur = {}
    for moteur, groupe in brut.groupby("unit_number"):
        dernier_cycle_par_moteur[int(moteur)] = int(groupe["time_cycles"].max())
    rul_recalculee = []
    for moteur, cycle in zip(brut["unit_number"], brut["time_cycles"]):
        rul_brute = dernier_cycle_par_moteur[int(moteur)] - int(cycle)
        rul_recalculee.append(min(rul_brute, PLAFOND_RUL))
    attendu = pd.DataFrame({
        "unit_number": brut["unit_number"].astype(int),
        "time_cycles": brut["time_cycles"].astype(int),
        "rul_recalculee": rul_recalculee,
    })

    # contrôles de la formule elle-meme : 125 au plus, et 0 au dernier cycle de chaque moteur
    assert int(attendu["rul_recalculee"].max()) == PLAFOND_RUL, "le maximum recalcule n'est pas 125"
    for moteur in dernier_cycle_par_moteur:
        derniere = attendu[(attendu["unit_number"] == moteur) & (attendu["time_cycles"] == dernier_cycle_par_moteur[moteur])]
        assert int(derniere["rul_recalculee"].iloc[0]) == 0, f"moteur {moteur} : RUL non nulle au dernier cycle"

    # 2. cible du produit, rattachee a son (moteur, cycle)
    produit = pd.DataFrame({
        "unit_number": contexte_train_fd001["train"]["unit_number"].astype(int).to_numpy(),
        "time_cycles": contexte_train_fd001["train"]["time_cycles"].astype(int).to_numpy(),
        "y_produit": contexte_train_fd001["y"].to_numpy(dtype=float),
    })
    assert len(produit) == len(attendu), f"{len(produit)} lignes de cible dans le produit, {len(attendu)} dans le brut"

    # 3. comparaison ligne a ligne, par (moteur, cycle)
    fusion = attendu.merge(produit, on=["unit_number", "time_cycles"], how="inner", validate="one_to_one")
    assert len(fusion) == len(attendu), "des couples (moteur, cycle) du brut manquent dans la cible du produit"
    nb_differences = int(np.sum(fusion["rul_recalculee"].to_numpy(dtype=float) != fusion["y_produit"].to_numpy()))
    assert nb_differences == 0, f"{nb_differences} lignes ou la cible du produit differe du recalcul"
    assert float(produit["y_produit"].max()) == float(PLAFOND_RUL), "le maximum de la cible du produit n'est pas 125"


def colonne_lit_un_capteur(nom_colonne, capteur):
    """
    Dit si une colonne d'entree d'un modele est construite a partir d'un capteur donne.

    "sensor_1" est lu par "sensor_1" ou "sensor_1_glissante_moy", mais pas par "sensor_11" : on compare le nom exact
    ou le prefixe suivi d'un tiret bas.

    Parameters
    ----------
    nom_colonne : str
        Le nom de la colonne d'entree.
    capteur : str
        Le nom du capteur brut.

    Returns
    -------
    bool
        Vrai si la colonne derive de ce capteur.
    """
    if nom_colonne == capteur:
        return True
    return nom_colonne.startswith(capteur + "_")


def test_ver_a04_capteurs_constants_recalcules_et_absents_des_entrees(contexte_train_fd001, inference_fd001):
    """
    VER-A04 : les capteurs constants de FD001, retrouves sur le train brut par la regle « une seule valeur
    distincte », sont exactement ceux que le projet retire, et aucun modele ne les lit en entree.

    Exigences : EX-02, CO-03, CO-04.
    Critere : recalcul = {sensor_1, sensor_5, sensor_10, sensor_16, sensor_18, sensor_19} = capteurs retires par le
    produit ; aucune colonne d'entree (preparation du train et chaque modele charge) ne derive de l'un d'eux.
    """
    # 1. recalcul : un capteur est constant s'il ne prend qu'une seule valeur sur tout le train brut
    brut = lire_brut("FD001", "train")
    constants_recalcules = []
    for numero in range(1, 22):
        capteur = "sensor_" + str(numero)
        if int(brut[capteur].nunique()) == 1:
            constants_recalcules.append(capteur)
    assert constants_recalcules == CAPTEURS_CONSTANTS_ATTENDUS_FD001, \
        f"capteurs constants recalcules {constants_recalcules}, attendus {CAPTEURS_CONSTANTS_ATTENDUS_FD001}"

    # 2. ceux que le produit retire (preparation du train, et contexte de l'inference en direct)
    assert sorted(contexte_train_fd001["capteurs_retires"]) == sorted(constants_recalcules), \
        f"le produit retire {contexte_train_fd001['capteurs_retires']}"
    assert sorted(inference_fd001["contexte"]["capteurs_retires"]) == sorted(constants_recalcules), \
        f"l'inference en direct retire {inference_fd001['contexte']['capteurs_retires']}"

    # 3. toutes les listes de colonnes d'entree connues : preparation du train, puis chaque modele charge
    listes_entrees = {"preparation du train": list(contexte_train_fd001["feature_cols"])}
    for cle in inference_fd001["modeles"]:
        entree = inference_fd001["modeles"][cle]
        if "feature_cols" in entree:
            listes_entrees[cle] = list(entree["feature_cols"])
        if "colonnes_entree" in entree:
            listes_entrees[cle] = list(entree["colonnes_entree"])

    # aucune colonne d'entree ne doit deriver d'un capteur constant
    fautes = []
    for nom_liste in listes_entrees:
        for colonne in listes_entrees[nom_liste]:
            for capteur in constants_recalcules:
                if colonne_lit_un_capteur(colonne, capteur):
                    fautes.append(f"{nom_liste} : {colonne}")
    assert fautes == [], f"colonnes d'entree construites sur un capteur constant : {fautes}"


def test_ver_a05_causalite_par_troncature(inference_fd001):
    """
    VER-A05 : au cycle t = 100 du moteur de test 34 de FD001, chaque modele disponible donne exactement la meme
    prediction avec toutes les mesures du moteur et avec les seules mesures des cycles 1 a 100 (futur supprime).

    Exigences : EX-14.
    Critere : egalite exacte, modele par modele, des deux predictions ; au moins un modele disponible.
    """
    from src.inference import predire_au_cycle  # le produit, pour comparer ses deux reponses

    # il faut au moins un modele ; sinon on dit quoi lancer
    if len(inference_fd001["modeles"]) == 0:
        pytest.skip(f"aucun modele de FD001 disponible (lancer {COMMANDE_PREPARATION})")
    exiger_modeles(inference_fd001, list(inference_fd001["modeles"].keys()))

    # mesures brutes du moteur 34, lues par le test
    test = lire_brut("FD001", "test")
    moteur = test[test["unit_number"] == MOTEUR_PROCHE_PANNE].reset_index(drop=True)
    assert int(moteur["time_cycles"].max()) > CYCLE_TRONCATURE, "le moteur 34 doit avoir des cycles apres t = 100"

    # deux jeux de mesures : complet, et tronque au cycle t (les lignes futures n'existent plus)
    complet = moteur.copy()
    tronque = moteur[moteur["time_cycles"] <= CYCLE_TRONCATURE].reset_index(drop=True).copy()

    avec_futur = predire_au_cycle(inference_fd001, complet, CYCLE_TRONCATURE)["predictions"]
    sans_futur = predire_au_cycle(inference_fd001, tronque, CYCLE_TRONCATURE)["predictions"]

    # comparaison modele par modele
    differences = []
    for cle in inference_fd001["modeles"]:
        if avec_futur[cle] != sans_futur[cle]:
            differences.append(f"{cle} : {avec_futur[cle]!r} avec futur, {sans_futur[cle]!r} sans")
    assert differences == [], f"prediction changee par la suppression du futur : {differences}"


def regle_alerte_recodee(rul_predite, rul_vraie, seuil):
    """
    Regle d'alerte ecrite dans le test, d'apres CO-29 et IH-07 : alerte si la RUL predite est <= seuil ; le moteur
    aurait du etre arrete si sa vraie RUL est <= seuil ; quatre statuts.

    Parameters
    ----------
    rul_predite : float
        La RUL predite.
    rul_vraie : float
        La vraie RUL.
    seuil : float
        Le seuil d'intervention.

    Returns
    -------
    (bool, str)
        L'alerte (vrai / faux) et le statut en clair.
    """
    alerte = rul_predite <= seuil
    besoin = rul_vraie <= seuil
    if alerte and besoin:
        return True, "alerte correcte"
    if besoin:
        return False, "ALERTE MANQUEE"
    if alerte:
        return True, "fausse alerte"
    return False, "rien a signaler"


def test_ver_a06_regle_d_alerte_egale_a_la_regle_recodee():
    """
    VER-A06 : la regle d'alerte du produit (`classer_alerte`) donne la meme decision et le meme statut que la regle
    recodee dans le test, sur une grille exhaustive de RUL predites et vraies.

    Exigences : CO-29, IH-07.
    Critere : sur la grille 0 a 200 par pas de 0,5 (predit et vrai), plus les valeurs pile au seuil et a un
    milliardieme de part et d'autre, zero difference ; les quatre statuts sont atteints.
    """
    from src.alertes import classer_alerte  # le produit, pour comparer sa reponse a la regle recodee

    # grille : 0 a 200 par pas de 0,5, plus le seuil et ses voisins immediats
    valeurs = []
    for pas in range(0, 401):
        valeurs.append(pas * 0.5)
    valeurs.append(SEUIL_ALERTE - 1e-9)
    valeurs.append(SEUIL_ALERTE)
    valeurs.append(SEUIL_ALERTE + 1e-9)

    differences = []
    statuts_vus = set()
    for predit in valeurs:
        for vrai in valeurs:
            attendu = regle_alerte_recodee(predit, vrai, SEUIL_ALERTE)
            obtenu = classer_alerte(predit, vrai, SEUIL_ALERTE)
            statuts_vus.add(attendu[1])
            if (bool(obtenu[0]), obtenu[1]) != attendu:
                differences.append((predit, vrai, obtenu, attendu))

    assert differences == [], f"{len(differences)} cas differents, premiers : {differences[:5]}"
    assert statuts_vus == {"alerte correcte", "ALERTE MANQUEE", "fausse alerte", "rien a signaler"}, \
        f"statuts atteints : {statuts_vus}"
    # cas pile au seuil : une prediction de 30 declenche l'alerte (inegalite large)
    assert classer_alerte(SEUIL_ALERTE, 100.0, SEUIL_ALERTE)[0] is True, "une RUL predite de 30 doit declencher l'alerte"


@pytest.mark.parametrize("colonne", COLONNES_BORNES)
def test_ver_a07_domaine_de_validite_des_entrees(colonne):
    """
    VER-A07 : pour un reglage et des capteurs variables de FD001, une valeur pile a la borne admise est acceptee et
    une valeur juste au-dela est refusee avec un message qui cite la colonne et la plage (lecon d'Ariane 5 : une
    entree hors du domaine pour lequel le logiciel a ete concu doit etre arretee a l'entree).

    Exigences : SE-03.
    Critere : borne admise = [min - marge ; max + marge], marge = 50 % de l'etendue observee sur train_FD001.txt
    (recalculee ici) ; min - marge et max + marge acceptes ; un millieme d'etendue au-dela refuse ; le message cite
    la colonne et les deux bornes admises.
    """
    from src.inference import MARGE_PLAGE_ENTRAINEMENT, ErreurFichierMesures, lire_fichier_mesures
    from tests.test_entrees_invalides import texte_moteur  # fabrique un fichier de moteur de test modifie

    # la marge du produit doit etre celle documentee (50 %), sinon la borne recalculee ne voudrait rien dire
    assert MARGE_PLAGE_ENTRAINEMENT == 0.5, f"marge du produit {MARGE_PLAGE_ENTRAINEMENT}, 0,5 documente"

    # plage observee, recalculee sur le train brut
    brut = lire_brut("FD001", "train")
    minimum = float(brut[colonne].min())
    maximum = float(brut[colonne].max())
    etendue = maximum - minimum
    assert etendue > 0, f"{colonne} est constante sur le train : elle n'a pas de plage a eprouver"
    marge = 0.5 * etendue
    borne_basse = minimum - marge
    borne_haute = maximum + marge
    au_dela = FRACTION_AU_DELA * etendue

    # pile aux bornes : accepte (aucune exception)
    for valeur in [borne_basse, borne_haute]:
        contenu = texte_moteur("FD001", 1, nb_cycles=40, modifier={colonne: valeur})
        mesures = lire_fichier_mesures(contenu, sous_jeu="FD001")
        assert float(mesures[colonne].iloc[0]) == valeur, f"{colonne} : valeur relue differente de {valeur!r}"

    # juste au-dela : refuse, message qui cite la colonne et la plage admise
    for valeur in [borne_basse - au_dela, borne_haute + au_dela]:
        contenu = texte_moteur("FD001", 1, nb_cycles=40, modifier={colonne: valeur})
        with pytest.raises(ErreurFichierMesures) as erreur:
            lire_fichier_mesures(contenu, sous_jeu="FD001")
        message = str(erreur.value)
        assert colonne in message, f"le message ne cite pas la colonne : {message}"
        assert "plage" in message, f"le message ne parle pas de plage : {message}"
        assert format(borne_basse, "g") in message, f"le message ne cite pas la borne basse {borne_basse:g} : {message}"
        assert format(borne_haute, "g") in message, f"le message ne cite pas la borne haute {borne_haute:g} : {message}"


@pytest.mark.parametrize("sous_jeu", SOUS_JEUX)
def test_ver_a08_comptes_des_fichiers_bruts(sous_jeu):
    """
    VER-A08 : les fichiers bruts du sous-jeu ont le nombre de moteurs annonce par data/readme.txt, autant de RUL de
    reference que de moteurs de test, 26 colonnes et aucune valeur manquante.

    Exigences : EX-01, PA-01.
    Critere : moteurs (train, test) = (100, 100), (260, 259), (100, 100), (249, 248) pour FD001 a FD004 ; lignes de
    RUL_FD00X.txt = moteurs de test ; 26 colonnes dans train et test ; 0 valeur manquante dans les trois fichiers.
    """
    attendu_train, attendu_test = MOTEURS_ATTENDUS[sous_jeu]
    train = lire_brut(sous_jeu, "train")
    test = lire_brut(sous_jeu, "test")
    rul = lire_rul_brute(sous_jeu)

    # 26 colonnes dans chaque fichier de mesures
    assert train.shape[1] == 26, f"train_{sous_jeu} : {train.shape[1]} colonnes au lieu de 26"
    assert test.shape[1] == 26, f"test_{sous_jeu} : {test.shape[1]} colonnes au lieu de 26"

    # aucune valeur manquante
    assert int(train.isna().sum().sum()) == 0, f"train_{sous_jeu} : valeurs manquantes"
    assert int(test.isna().sum().sum()) == 0, f"test_{sous_jeu} : valeurs manquantes"
    assert int(np.sum(np.isnan(rul))) == 0, f"RUL_{sous_jeu} : valeurs manquantes"

    # nombre de moteurs distincts
    nb_train = int(train["unit_number"].nunique())
    nb_test = int(test["unit_number"].nunique())
    assert nb_train == attendu_train, f"train_{sous_jeu} : {nb_train} moteurs au lieu de {attendu_train}"
    assert nb_test == attendu_test, f"test_{sous_jeu} : {nb_test} moteurs au lieu de {attendu_test}"

    # une RUL de reference par moteur de test
    assert len(rul) == nb_test, f"RUL_{sous_jeu} : {len(rul)} lignes pour {nb_test} moteurs de test"
