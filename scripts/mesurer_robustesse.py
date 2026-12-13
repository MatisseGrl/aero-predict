"""
Mesure la ROBUSTESSE des modeles finaux a trois pannes de mesure : historique tronque, bruit, capteur fige.

REGLE DE CE SCRIPT (a lire en premier) : c'est une MESURE, pas un reglage. Le jeu de test officiel est lu ici
pour mesurer, une fois, avec les modeles FINAUX deja entraines et figes ; RIEN n'est choisi, regle ni
modifie d'apres ce qu'on y voit (ni modele, ni seuil, ni capteur, ni hyperparametre : exigence EX-10, le jeu de
test ne sert jamais a choisir). Les seuils et les capteurs perturbes sont fixes AVANT la mesure, a partir du train
et des fichiers du depot (voir plus bas). Le README genere repete cette regle.

Pourquoi ? Le jury blanc a note que les hypotheses les plus risquees n'avaient aucun scenario mesure : un suivi qui
commence en cours de vie (la variable « ecart a l'etat initial » est calculee sur les premiers cycles vus), un
capteur bruite, un capteur fige. Ce script les chiffre.

Comment ? Les perturbations (src/robustesse.py) s'appliquent aux MESURES BRUTES d'un moteur de test, puis le moteur
perturbe passe par le MEME chemin que la demonstration : `src.inference.predire_au_cycle` (preparation apprise sur
le train, ecart a l'etat initial calcule sur les cycles observes, fenetres des reseaux). Aucune preparation n'est
reimplementee ici. La prediction est celle du DERNIER cycle observe du moteur, comme les metriques publiees.

Scenarios (pour chaque sous-jeu) :
- reference : aucune perturbation ; ses metriques doivent redonner celles du contrat de predictions
  (cle "metriques_test" des JSON de sorties/predictions/) ; sinon le script s'arrete en erreur, avant tout scenario ;
- troncature K = 10, 25, 50, 100 : les K premiers cycles sont retires (les cycles restants sont renumerotes a partir
  de 1) ; seuls les moteurs qui gardent au moins `--cycles-min` cycles (30 par defaut) sont mesures, l'effectif est
  donne, et la reference est recalculee sur ces memes moteurs ;
- bruit k = 1, 2, 3 : bruit gaussien d'ecart-type k x (ecart-type du capteur sur le train du sous-jeu), sur UN capteur a
  la fois, graine fixee, sur les 3 capteurs les plus influents et sur 1 capteur peu influent ;
- capteur fige : le capteur garde sa valeur du cycle n - 30 pendant les 30 derniers cycles (memes capteurs).

Domaine de validite : chaque moteur perturbe passe aussi par le controle d'import de la demonstration
(`inf.lire_fichier_mesures`, appele tel quel) ; la colonne « refuse_a_l_import » du CSV brut dit si l'application
refuserait ces mesures, et les metriques sont donnees sur tous les moteurs mesurables ET sur les seuls acceptes.

Capteurs perturbes : choisis AVANT la mesure, d'apres l'importance native du XGBoost final (`feature_importances_`,
lue dans le modele entraine sur le train, sans le jeu de test), regroupee par capteur ; les 3 plus influents et le
moins influent.

Utilisation, depuis la racine du depot :

    python scripts/mesurer_robustesse.py                         # FD001 et FD004, dossier docs/resultats/robustesse/
    python scripts/mesurer_robustesse.py --sous-jeux FD001 FD002 FD003 FD004
    python scripts/mesurer_robustesse.py --dossier-sortie /chemin/brouillon   # ecrit ailleurs que dans docs/
"""

import argparse
import datetime
import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
import time

# un seul coeur, comme l'application (voir src/inference.py) : a regler AVANT les imports de calcul
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

# racine du depot = dossier parent de scripts/ ; ajoutee au chemin d'import pour "import src..."
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

# src.inference d'abord : xgboost est importe AVANT torch (ordre voulu, voir src/deep_learning.py)
from src import inference as inf  # noqa: E402
from src import journal  # noqa: E402
from src import robustesse  # noqa: E402
from src.alertes import SEUIL_ALERTE_DEFAUT  # noqa: E402
from src.contrat_predictions import lire_metadonnees  # noqa: E402
from src.evaluation import alertes_manquees, fausses_alertes, mae, nb_surestimes, rmse, score_nasa  # noqa: E402
from src.explicabilite import groupe_de_variable  # noqa: E402
from src.sous_jeux import attribuer_regimes, charger_sous_jeu  # noqa: E402

# ---------------------------------------------------------------------------------------------------
# Constantes de la mesure (toutes fixees AVANT de regarder un resultat)
# ---------------------------------------------------------------------------------------------------

DOSSIER_PAR_DEFAUT = os.path.join(RACINE_DEPOT, "docs", "resultats", "robustesse")
SOUS_JEUX_PAR_DEFAUT = ["FD001", "FD004"]  # un sous-jeu a un regime, un a six
# modeles mesures : l'ensemble de 5 LSTM (retenu), XGBoost et LightGBM (coup de prediction faible)
MODELES_MESURES = ["lstm", "xgboost_phase3", "lightgbm"]
TRONCATURES = [10, 25, 50, 100]
NIVEAUX_BRUIT = [1, 2, 3]  # en ecarts-types du capteur sur le train
NB_CYCLES_FIGES = 30
# cycles minimaux gardes apres troncature : valeur d'implementation (pas une decision d'equipe), egale au plus grand
# des k d'ecart a l'etat initial et des longueurs de fenetre des LSTM de FD001 (k = 30, fenetre 20) et de FD004
# (k = 20, fenetre 30), lus dans charger_modeles
CYCLES_MIN_DEFAUT = 30
NB_CAPTEURS_INFLUENTS = 3
GRAINE_BRUIT = 20261208  # graine de base ; combinee au moteur, au capteur et au niveau pour chaque tirage
# tolerance de la verification de la reference : la comparaison se fait en memoire contre le JSON en pleine precision
# (pas d'arrondi d'ecriture CSV, contrairement au contrat qui tolere 1e-4) ; ecarts flottants du LSTM mesures : < 5e-8
# relatif. Un ecart au-dela de 1e-6 relatif arrete donc le script.
TOLERANCE_RELATIVE_REFERENCE = 1e-6
LONGUEUR_MAX_MOTIF = 160  # motif de refus a l'import, tronque dans le CSV brut
METRIQUES_COMPTES = ["nb_surestimes", "alertes_manquees", "fausses_alertes"]  # comparees exactement
METRIQUES_REELLES = ["rmse", "mae", "score_nasa"]  # comparees a la tolerance relative
NOM_REFERENCE = "reference"


# ---------------------------------------------------------------------------------------------------
# Git et date (lecture seule)
# ---------------------------------------------------------------------------------------------------

def lire_git(arguments):
    """
    Lance une commande git en lecture seule dans le depot et renvoie sa sortie, ou "" en cas d'echec.

    Parameters
    ----------
    arguments : list de str
        Les arguments apres "git".

    Returns
    -------
    str
        La sortie standard sans espaces de bord.
    """
    try:
        sortie = subprocess.run(["git"] + arguments, cwd=RACINE_DEPOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return sortie.stdout.strip()


def etat_du_code():
    """
    Commit du code mesure, et vrai si l'arbre de travail a des modifications locales.

    Returns
    -------
    tuple (str, bool)
        (commit court, modifications_locales).
    """
    commit = lire_git(["rev-parse", "--short", "HEAD"])
    modifications = lire_git(["status", "--porcelain"])
    return commit, bool(modifications != "")


# ---------------------------------------------------------------------------------------------------
# Choix des capteurs et ecarts-types (train uniquement)
# ---------------------------------------------------------------------------------------------------

def ecarts_types_train(sous_jeu, capteurs):
    """
    Ecart-type brut de chaque capteur sur le TRAIN du sous-jeu (tous moteurs, tous cycles, tous regimes).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    capteurs : list de str
        Les capteurs voulus.

    Returns
    -------
    dict
        capteur -> ecart-type (pandas, ddof = 1). Dans un sous-jeu a plusieurs regimes, cet ecart-type contient
        aussi l'ecart ENTRE regimes (il est donc grand) : le bruit y est plus fort que dans un sous-jeu a un regime.
    """
    train = charger_sous_jeu(sous_jeu, "train")
    resultat = {}
    for capteur in capteurs:
        resultat[capteur] = float(train[capteur].std())
    return resultat


def ecarts_types_intra_regime(sous_jeu, capteurs, kmeans):
    """
    Ecart-type brut de chaque capteur A L'INTERIEUR d'un regime de vol (moyenne des ecarts-types des regimes), sur le train.

    Les regimes sont ceux du K-Means deja appris sur le train (`attribuer_regimes`, predict seul : rien n'est
    reappris). Dans un sous-jeu a un seul regime, cet ecart-type est l'ecart-type global.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    capteurs : list de str
        Les capteurs voulus.
    kmeans : sklearn.cluster.KMeans ou None
        Le K-Means du contexte de l'inference (None : un seul regime).

    Returns
    -------
    dict
        capteur -> moyenne, sur les regimes, de l'ecart-type du capteur dans le regime (pandas, ddof = 1).
    """
    train = charger_sous_jeu(sous_jeu, "train")
    regimes = attribuer_regimes(train, kmeans)
    resultat = {}
    for capteur in capteurs:
        valeurs = train[capteur].to_numpy(dtype=float)
        somme = 0.0
        nb_regimes = 0
        for regime in np.unique(regimes):
            # ecart-type du capteur dans ce regime seulement (ddof = 1, comme pandas)
            somme = somme + float(np.std(valeurs[regimes == regime], ddof=1))
            nb_regimes = nb_regimes + 1
        resultat[capteur] = somme / nb_regimes
    return resultat


def part_cycles_figes_autre_regime(donnees_moteurs, kmeans, nb_cycles_figes):
    """
    Part des cycles figes qui appartiennent a un autre regime de vol que le cycle de gel (moteurs de test).

    Un capteur fige garde la valeur du cycle de gel ; en FD002 et FD004 le moteur change ensuite de regime, et cette
    valeur brute est alors incoherente avec le regime courant.

    Parameters
    ----------
    donnees_moteurs : dict
        moteur -> resultat de `inf.mesures_moteur_test`.
    kmeans : sklearn.cluster.KMeans ou None
        Le K-Means du contexte de l'inference (None : un seul regime, donc part nulle).
    nb_cycles_figes : int
        Nombre de derniers cycles figes.

    Returns
    -------
    dict
        "nb_autre_regime", "nb_cycles_figes", "part" (0 si aucun cycle fige).
    """
    nb_autre = 0
    nb_total = 0
    for moteur in donnees_moteurs:
        mesures = donnees_moteurs[moteur]["mesures"]
        regimes = attribuer_regimes(mesures, kmeans)
        nb_cycles = len(mesures)
        cycle_debut = max(1, nb_cycles - int(nb_cycles_figes))  # meme regle que perturber_moteur
        regime_gel = regimes[cycle_debut - 1]  # le cycle numero c est a la position c - 1
        regimes_figes = regimes[cycle_debut:]  # les cycles apres le cycle de gel
        nb_total = nb_total + int(len(regimes_figes))
        nb_autre = nb_autre + int(np.sum(regimes_figes != regime_gel))
    part = 0.0
    if nb_total > 0:
        part = float(nb_autre) / float(nb_total)
    return {"nb_autre_regime": int(nb_autre), "nb_cycles_figes": int(nb_total), "part": part}


def importance_du_couple(couple):
    """
    Cle de tri du classement des capteurs : l'importance, deuxieme element du couple (capteur, importance).

    Parameters
    ----------
    couple : tuple (str, float)
        (capteur, importance).

    Returns
    -------
    float
        L'importance.
    """
    return couple[1]


def classer_capteurs_par_importance(inference):
    """
    Capteurs du sous-jeu classes du plus au moins influent d'apres le XGBoost final (importance native, train).

    Les importances des colonnes d'un meme capteur (valeur lissee, moyenne, ecart-type glissant, ecart a l'etat
    initial) sont additionnees. Aucune donnee de test n'est lue.

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles` (doit contenir "xgboost_phase3").

    Returns
    -------
    list de tuple
        (capteur, importance), trie par importance decroissante ; seuls les capteurs "sensor_N".
    """
    entree = inference["modeles"]["xgboost_phase3"]
    colonnes = list(entree["feature_cols"])
    importances = entree["objet"].feature_importances_
    somme_par_capteur = {}
    for position in range(len(colonnes)):
        groupe = groupe_de_variable(colonnes[position])
        if not groupe.startswith("sensor_"):
            continue  # numero de cycle, regime : pas un capteur
        if groupe not in somme_par_capteur:
            somme_par_capteur[groupe] = 0.0
        somme_par_capteur[groupe] = somme_par_capteur[groupe] + float(importances[position])
    classement = []
    for groupe in somme_par_capteur:
        classement.append((groupe, somme_par_capteur[groupe]))
    classement.sort(key=importance_du_couple, reverse=True)
    return classement


def construire_scenarios(capteurs_influents, capteur_faible):
    """
    Liste ordonnee des scenarios de perturbation (reference d'abord).

    Parameters
    ----------
    capteurs_influents : list de str
        Les capteurs les plus influents.
    capteur_faible : str
        Un capteur peu influent.

    Returns
    -------
    list de dict
        Chaque scenario : "nom", "famille" (reference, troncature, bruit, fige), "parametre" (K, k ou nombre de
        cycles figes ; 0 pour la reference), "capteur" ("" si aucun), "role_capteur" (influent, faible ou "").
    """
    scenarios = []
    scenarios.append({"nom": NOM_REFERENCE, "famille": "reference", "parametre": 0, "capteur": "", "role_capteur": ""})
    for nb_retires in TRONCATURES:
        scenarios.append({"nom": f"troncature_K{nb_retires}", "famille": "troncature", "parametre": nb_retires,
                          "capteur": "", "role_capteur": ""})
    capteurs = []
    for capteur in capteurs_influents:
        capteurs.append((capteur, "influent"))
    capteurs.append((capteur_faible, "faible"))
    for niveau in NIVEAUX_BRUIT:
        for capteur, role in capteurs:
            scenarios.append({"nom": f"bruit_k{niveau}_{capteur}", "famille": "bruit", "parametre": niveau,
                              "capteur": capteur, "role_capteur": role})
    for capteur, role in capteurs:
        scenarios.append({"nom": f"fige_{NB_CYCLES_FIGES}_{capteur}", "famille": "fige", "parametre": NB_CYCLES_FIGES,
                          "capteur": capteur, "role_capteur": role})
    return scenarios


# ---------------------------------------------------------------------------------------------------
# Perturbation et prediction d'un moteur
# ---------------------------------------------------------------------------------------------------

def perturber_moteur(scenario, mesures, moteur, sigmas, cycles_min):
    """
    Applique un scenario aux mesures brutes d'un moteur.

    Parameters
    ----------
    scenario : dict
        Un element de `construire_scenarios`.
    mesures : pandas.DataFrame
        Les mesures brutes du moteur (cycles 1..n).
    moteur : int
        Le numero du moteur (entre dans la graine du bruit).
    sigmas : dict
        capteur -> ecart-type du train.
    cycles_min : int
        Cycles minimaux a garder apres une troncature.

    Returns
    -------
    pandas.DataFrame ou None
        Les mesures perturbees, ou None si le moteur n'est pas mesurable dans ce scenario (troncature qui ne laisse
        pas `cycles_min` cycles).
    """
    famille = scenario["famille"]
    nb_cycles = len(mesures)
    if famille == "reference":
        return mesures.copy()
    if famille == "troncature":
        if nb_cycles - int(scenario["parametre"]) < cycles_min:
            return None
        return robustesse.tronquer_historique(mesures, scenario["parametre"])
    capteur = scenario["capteur"]
    if famille == "bruit":
        numero_capteur = int(capteur.split("_")[1])  # "sensor_11" -> 11
        graine = [GRAINE_BRUIT, int(moteur), numero_capteur, int(scenario["parametre"])]
        return robustesse.ajouter_bruit(mesures, capteur, scenario["parametre"], sigmas[capteur], graine)
    if famille == "fige":
        # les 30 derniers cycles : on garde la valeur du cycle n - 30 (au moins le cycle 1)
        cycle_debut = max(1, nb_cycles - int(scenario["parametre"]))
        return robustesse.figer_capteur(mesures, capteur, cycle_debut)
    raise ValueError(f"Famille de scenario inconnue : {famille!r}.")


def refuse_a_l_import(mesures, sous_jeu):
    """
    Dit si la demonstration refuserait ces mesures a l'import, en appelant SON controle (aucune regle reimplementee).

    Les mesures perturbees sont ecrites en CSV puis relues par `src.inference.lire_fichier_mesures` avec le sous-jeu :
    c'est le chemin du televersement de app/vues/prediction_en_direct.py (plage d'entrainement elargie de
    MARGE_PLAGE_ENTRAINEMENT, cycles consecutifs, regimes, nombres finis...).

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures brutes (eventuellement perturbees) d'un moteur, 26 colonnes.
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    tuple (bool, str)
        (refuse, motif) ; le motif est le message de la demonstration, tronque ("" si accepte).
    """
    contenu = mesures.to_csv(index=False)
    try:
        inf.lire_fichier_mesures(contenu, sous_jeu)
    except inf.ErreurFichierMesures as erreur:
        return True, str(erreur)[:LONGUEUR_MAX_MOTIF]
    return False, ""


def predire_dernier_cycle(inference, mesures, modeles):
    """
    Predit le DERNIER cycle observe par le chemin de la demonstration (`predire_au_cycle`).

    Parameters
    ----------
    inference : dict
        Le resultat de `charger_modeles`.
    mesures : pandas.DataFrame
        Les mesures brutes (eventuellement perturbees), cycles 1..n.
    modeles : list de str
        Les modeles.

    Returns
    -------
    tuple (dict, str)
        (modele -> RUL predite, message d'erreur ou ""). En cas d'erreur de prediction (valeur non finie), les
        predictions sont NaN et le message dit pourquoi.
    """
    dernier_cycle = int(mesures["time_cycles"].iloc[-1])
    try:
        resultat = inf.predire_au_cycle(inference, mesures, dernier_cycle, modeles)
    except ValueError as erreur:
        predictions = {}
        for modele in modeles:
            predictions[modele] = float("nan")
        return predictions, str(erreur)
    return resultat["predictions"], ""


# ---------------------------------------------------------------------------------------------------
# Metriques
# ---------------------------------------------------------------------------------------------------

def calculer_metriques(vrais, predits):
    """
    Metriques de test du depot sur une liste de moteurs (RUL brute, prediction deja >= 0).

    Parameters
    ----------
    vrais : array-like
        RUL vraies au dernier cycle (RUL_FD00X.txt).
    predits : array-like
        RUL predites.

    Returns
    -------
    dict
        rmse, mae, score_nasa, nb_surestimes, alertes_manquees, fausses_alertes, nb_moteurs.
    """
    vrais = np.asarray(vrais, dtype=float)
    predits = np.asarray(predits, dtype=float)
    resultat = {}
    resultat["rmse"] = rmse(vrais, predits)
    resultat["mae"] = mae(vrais, predits)
    resultat["score_nasa"] = score_nasa(vrais, predits)
    resultat["nb_surestimes"] = nb_surestimes(vrais, predits)
    resultat["alertes_manquees"] = alertes_manquees(vrais, predits, seuil_alerte=SEUIL_ALERTE_DEFAUT)
    resultat["fausses_alertes"] = fausses_alertes(vrais, predits, seuil_alerte=SEUIL_ALERTE_DEFAUT)
    resultat["nb_moteurs"] = int(len(vrais))
    return resultat


def verifier_reference(sous_jeu, modele, brut_reference, tolerance):
    """
    Compare les metriques de la reference (inference en direct, sans perturbation) a celles du contrat publie.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    modele : str
        Le modele.
    brut_reference : pandas.DataFrame
        Les lignes du scenario "reference" pour ce sous-jeu et ce modele.
    tolerance : float
        Ecart relatif tolere sur rmse, mae et score NASA, a max(1, |valeur publiee|) pres (les comptes doivent etre egaux).

    Returns
    -------
    dict
        "metrique" -> {"publiee", "mesuree", "ecart", "ecart_relatif", "ok"} et la cle "ok" globale (bool).
    """
    meta = lire_metadonnees(sous_jeu, modele)
    publiees = meta["metriques_test"]
    mesurees = calculer_metriques(brut_reference["rul_vraie"], brut_reference["rul_predite"])
    verdict = {}
    tout_ok = True
    for cle in METRIQUES_COMPTES + METRIQUES_REELLES:
        publiee = float(publiees[cle])
        mesuree = float(mesurees[cle])
        ecart = mesuree - publiee
        # ecart relatif (meme echelle que la tolerance) ; 0 pour un compte egal
        ecart_relatif = abs(ecart) / max(1.0, abs(publiee))
        if cle in METRIQUES_COMPTES:
            ok = bool(int(round(mesuree)) == int(round(publiee)))
        else:
            ok = bool(ecart_relatif <= tolerance)
        if not ok:
            tout_ok = False
        verdict[cle] = {"publiee": publiee, "mesuree": mesuree, "ecart": ecart, "ecart_relatif": ecart_relatif, "ok": ok}
    verdict["ok"] = tout_ok
    return verdict


def resumer_scenarios(brut):
    """
    Une ligne par (sous-jeu, modele, scenario) : metriques, reference sur les MEMES moteurs, et ecarts.

    Parameters
    ----------
    brut : pandas.DataFrame
        Le CSV brut : une ligne par (sous-jeu, scenario, moteur, modele), avec la colonne booleenne "refuse_a_l_import".

    Returns
    -------
    list de dict
        Les lignes du resume (voir les cles dans le corps de la fonction). Les metriques "_acceptes" ne portent que
        sur les moteurs que la demonstration accepterait a l'import ; les autres portent sur tous les moteurs mesurables.
    """
    lignes = []
    for sous_jeu in brut["sous_jeu"].unique():
        du_sous_jeu = brut[brut["sous_jeu"] == sous_jeu]
        for modele in du_sous_jeu["modele"].unique():
            du_modele = du_sous_jeu[du_sous_jeu["modele"] == modele]
            reference = du_modele[du_modele["scenario"] == NOM_REFERENCE].set_index("moteur")
            noms_scenarios = list(du_modele["scenario"].unique())
            for nom in noms_scenarios:
                du_scenario = du_modele[du_modele["scenario"] == nom]
                valides = du_scenario[du_scenario["erreur"].fillna("") == ""]
                valides = valides[np.isfinite(valides["rul_predite"].to_numpy(dtype=float))]
                moteurs = list(valides["moteur"])
                ref_memes = reference.loc[moteurs]
                metriques = calculer_metriques(valides["rul_vraie"], valides["rul_predite"])
                metriques_ref = calculer_metriques(ref_memes["rul_vraie"], ref_memes["rul_predite"])
                ecarts_prediction = valides["rul_predite"].to_numpy(dtype=float) - ref_memes["rul_predite"].to_numpy(dtype=float)
                premiere = du_scenario.iloc[0]
                ligne = {}
                ligne["sous_jeu"] = str(sous_jeu)
                ligne["modele"] = str(modele)
                ligne["scenario"] = str(nom)
                ligne["famille"] = str(premiere["famille"])
                ligne["parametre"] = int(premiere["parametre"])
                ligne["capteur"] = str(premiere["capteur"])
                ligne["role_capteur"] = str(premiere["role_capteur"])
                ligne["nb_moteurs_mesures"] = int(len(valides))
                ligne["nb_moteurs_exclus_ou_en_erreur"] = int(len(du_scenario) - len(valides))
                # moteurs que la demonstration refuserait a l'import (controle de src/inference.py), sur tous les moteurs
                # mesurables du scenario ; puis les metriques sur les seuls moteurs ACCEPTES, avec leur reference
                ligne["nb_moteurs_refuses_a_l_import"] = int(np.sum(du_scenario["refuse_a_l_import"].to_numpy(dtype=bool)))
                acceptes = valides[~valides["refuse_a_l_import"].to_numpy(dtype=bool)]
                ligne["nb_moteurs_acceptes"] = int(len(acceptes))
                if len(acceptes) > 0:
                    ref_acceptes = reference.loc[list(acceptes["moteur"])]
                    metriques_acc = calculer_metriques(acceptes["rul_vraie"], acceptes["rul_predite"])
                    metriques_ref_acc = calculer_metriques(ref_acceptes["rul_vraie"], ref_acceptes["rul_predite"])
                else:
                    metriques_acc = None
                    metriques_ref_acc = None
                for cle in ["rmse", "score_nasa", "alertes_manquees"]:
                    if metriques_acc is None:
                        ligne[cle + "_acceptes"] = float("nan")
                        ligne[cle + "_reference_acceptes"] = float("nan")
                    else:
                        ligne[cle + "_acceptes"] = float(metriques_acc[cle])
                        ligne[cle + "_reference_acceptes"] = float(metriques_ref_acc[cle])
                for cle in ["rmse", "mae", "score_nasa", "nb_surestimes", "alertes_manquees", "fausses_alertes"]:
                    ligne[cle] = float(metriques[cle])
                    ligne[cle + "_reference_memes_moteurs"] = float(metriques_ref[cle])
                    ligne["ecart_" + cle] = float(metriques[cle]) - float(metriques_ref[cle])
                if len(ecarts_prediction) > 0:
                    ligne["ecart_moyen_prediction"] = float(np.mean(ecarts_prediction))
                    ligne["ecart_absolu_moyen_prediction"] = float(np.mean(np.abs(ecarts_prediction)))
                else:
                    ligne["ecart_moyen_prediction"] = float("nan")
                    ligne["ecart_absolu_moyen_prediction"] = float("nan")
                lignes.append(ligne)
    return lignes


# ---------------------------------------------------------------------------------------------------
# README genere
# ---------------------------------------------------------------------------------------------------

def formater(valeur, decimales=2):
    """
    Nombre en texte pour le README (virgule decimale evitee : point, comme le reste des tableaux generes).

    Parameters
    ----------
    valeur : float
        Le nombre.
    decimales : int, optionnel
        Nombre de decimales.

    Returns
    -------
    str
        Le texte ("nan" si la valeur n'est pas finie).
    """
    if not math.isfinite(valeur):
        return "nan"
    return f"{valeur:.{decimales}f}"


def ecrire_readme(chemin, meta, resume):
    """
    Ecrit le README genere : regle, methode, tableaux par sous-jeu et modele, ce que la mesure ne dit pas.

    Parameters
    ----------
    chemin : str
        Le fichier README.md a ecrire.
    meta : dict
        Les metadonnees de la mesure (date, commit, graines, capteurs, verification de la reference...).
    resume : list de dict
        Le resume de `resumer_scenarios`.
    """
    etat = meta["commit"]
    if meta["modifications_locales"]:
        etat = etat + " + modifications locales"
    lignes = []
    lignes.append("# Robustesse et domaine de validité")
    lignes.append("")
    lignes.append("Fichier GÉNÉRÉ par `scripts/mesurer_robustesse.py` : ne pas le modifier à la main.")
    lignes.append("")
    lignes.append("**Règle : c'est une mesure, pas un réglage.** Le jeu de test officiel est lu une fois, avec les "
                  "modèles finaux déjà entraînés et figés. Rien n'a été choisi, réglé ni modifié d'après ces "
                  "résultats (exigence EX-10 : le jeu de test ne sert jamais à choisir). Les scénarios, les niveaux "
                  "de bruit, les troncatures et les capteurs perturbés ont été fixés avant la mesure.")
    lignes.append("")
    lignes.append(f"- Date : {meta['date']} ; code mesuré : commit {etat}.")
    lignes.append(f"- Fichiers : [`robustesse.json`](robustesse.json) (valeurs agrégées et conditions), "
                  f"[`robustesse_brut.csv.gz`](robustesse_brut.csv.gz) (une ligne par moteur, scénario et modèle : "
                  f"chaque chiffre ci-dessous s'y recalcule).")
    lignes.append(f"- Sous-jeux : {', '.join(meta['sous_jeux'])} ; modèles : {', '.join(meta['modeles'])} ; durée du "
                  f"calcul : {formater(meta['duree_s'], 0)} s (machine chargée, pas une référence de vitesse).")
    lignes.append(f"- Graine de base du bruit : {meta['graine_bruit']} ; chaque tirage combine cette graine, le numéro du "
                  f"moteur, celui du capteur et le niveau k (`numpy.random.default_rng([graine, moteur, capteur, k])`).")
    lignes.append("")
    lignes.append("## Méthode")
    lignes.append("")
    lignes.append("Les perturbations (`src/robustesse.py`) s'appliquent aux **mesures brutes** d'un moteur de test. Le "
                  "moteur perturbé passe ensuite par le **même chemin que la démonstration** "
                  "(`src.inference.predire_au_cycle` : préparation apprise sur le train, écart à l'état initial calculé "
                  "sur les cycles observés, fenêtres des réseaux). Aucune préparation n'est réimplémentée. La "
                  "prédiction est celle du **dernier cycle observé**.")
    lignes.append("")
    lignes.append(f"- **Référence** : aucune perturbation. Vérifiée avant tout scénario contre les `metriques_test` "
                  f"publiées (comptes égaux, RMSE / MAE / score NASA à {meta['tolerance_reference']:.0e} relatif près, "
                  f"comparaison en mémoire contre le JSON en pleine précision) : {meta['verification_reference_resume']}.")
    lignes.append(f"- **Troncature K** ∈ {meta['troncatures']} : les K premiers cycles sont retirés, les cycles restants "
                  f"sont renumérotés à partir de 1 (la préparation de la démonstration l'exige). Le numéro de cycle vu "
                  f"par le modèle est donc celui du suivi, pas l'âge réel, et l'écart à l'état initial se calcule sur "
                  f"les premiers cycles du suivi. Seuls les moteurs qui gardent au moins {meta['cycles_min']} cycles "
                  f"sont mesurés ; la colonne « réf. mêmes moteurs » est la référence recalculée sur ces moteurs.")
    lignes.append(f"- **Bruit** k ∈ {meta['niveaux_bruit']} : bruit gaussien d'écart-type k × (écart-type du capteur sur "
                  f"le train du sous-jeu, tous régimes confondus), sur un seul capteur à la fois, à tous ses cycles. "
                  f"Rapport entre cet écart-type global et l'écart-type moyen À L'INTÉRIEUR d'un régime (régimes du "
                  f"K-Means du train ; 1 = un seul régime) :")
    lignes.append("")
    for sous_jeu in meta["sous_jeux"]:
        rapports = meta["par_sous_jeu"][sous_jeu]["rapport_global_sur_intra_regime"]
        morceaux = []
        for capteur in rapports:
            morceaux.append(f"{capteur} {formater(rapports[capteur], 1)}")
        lignes.append(f"  - {sous_jeu} : {', '.join(morceaux)}. Un « k = 1 » vaut donc, en variation intra-régime, "
                      f"k fois ce rapport.")
    lignes.append("")
    lignes.append(f"- **Capteur figé** : le capteur garde sa valeur du cycle n − {meta['nb_cycles_figes']} jusqu'à la fin "
                  f"(les {meta['nb_cycles_figes']} derniers cycles sont figés ; un moteur de {meta['nb_cycles_figes']} "
                  f"cycles ou moins est figé dès le cycle 1). La valeur gardée est une valeur réellement mesurée, mais "
                  f"elle ne vaut que pour le régime du cycle de gel :")
    lignes.append("")
    for sous_jeu in meta["sous_jeux"]:
        figes = meta["par_sous_jeu"][sous_jeu]["cycles_figes_autre_regime"]
        lignes.append(f"  - {sous_jeu} : {figes['nb_autre_regime']} cycles figés sur {figes['nb_cycles_figes']} "
                      f"({formater(100.0 * figes['part'], 1)} %) appartiennent à un autre régime de vol que le cycle de "
                      f"gel (régime lu avec le K-Means du train, sans le refaire) ; la valeur figée est alors incohérente "
                      f"avec le régime courant. Le scénario n'a donc pas la même portée dans un sous-jeu à un régime "
                      f"et dans un sous-jeu à six régimes.")
    lignes.append("")
    lignes.append("- **Capteurs perturbés** : les 3 plus influents et le moins influent d'après l'importance native du "
                  "XGBoost final (`feature_importances_`, lue dans le modèle entraîné sur le train, sans le jeu de test), "
                  "additionnée par capteur :")
    lignes.append("")
    for sous_jeu in meta["sous_jeux"]:
        choix = meta["capteurs"][sous_jeu]
        lignes.append(f"  - {sous_jeu} : influents {', '.join(choix['influents'])} ; peu influent {choix['faible']}.")
    lignes.append("")
    lignes.append("Colonnes : RMSE, score NASA (somme des pénalités, plus petit = mieux) et alertes manquées (vraie RUL "
                  f"≤ {formater(SEUIL_ALERTE_DEFAUT, 0)} cycles, prédite au-dessus ; seuil par défaut du dépôt) au dernier cycle ; "
                  "Δ = scénario − référence sur les mêmes moteurs ; |Δ prédiction| = écart absolu moyen entre la "
                  "prédiction perturbée et la prédiction de référence du même moteur.")
    lignes.append("")
    lignes.append("## Moteurs que la démonstration refuserait à l'import")
    lignes.append("")
    lignes.append("Chaque moteur perturbé est aussi passé par le contrôle d'import de la démonstration "
                  "(`src.inference.lire_fichier_mesures`, appelé tel quel : plage d'entraînement du sous-jeu élargie de "
                  f"{formater(100.0 * inf.MARGE_PLAGE_ENTRAINEMENT, 0)} %, cycles consécutifs, régimes). Un moteur refusé "
                  "reste mesuré dans les tableaux ci-dessous (colonnes RMSE, score NASA...), mais l'application ne le "
                  "prédirait pas : la colonne « RMSE acceptés » ne porte que sur les moteurs que l'application accepterait. "
                  "Ce décompte ne dépend pas du modèle.")
    lignes.append("")
    premier_modele = meta["modeles"][0]
    for sous_jeu in meta["sous_jeux"]:
        lignes.append(f"### {sous_jeu} : moteurs refusés / moteurs mesurés")
        lignes.append("")
        lignes.append("| Scénario | Refusés | Mesurés |")
        lignes.append("|---|---|---|")
        for ligne in resume:
            if ligne["sous_jeu"] != sous_jeu or ligne["modele"] != premier_modele:
                continue
            lignes.append("| " + ligne["scenario"] + " | " + str(ligne["nb_moteurs_refuses_a_l_import"]) + " | "
                          + str(ligne["nb_moteurs_mesures"]) + " |")
        lignes.append("")
    lignes.append("## Résultats")
    lignes.append("")
    for sous_jeu in meta["sous_jeux"]:
        for modele in meta["modeles"]:
            lignes.append(f"### {sous_jeu} — {modele}")
            lignes.append("")
            lignes.append("| Scénario | Moteurs | Refusés à l'import | RMSE réf. mêmes moteurs | RMSE | Δ RMSE | "
                          "RMSE acceptés (réf. → scénario) | Score NASA réf. | Score NASA | "
                          "Alertes manquées réf. → scénario | \\|Δ prédiction\\| moyen |")
            lignes.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for ligne in resume:
                if ligne["sous_jeu"] != sous_jeu or ligne["modele"] != modele:
                    continue
                lignes.append("| " + ligne["scenario"] + " | " + str(ligne["nb_moteurs_mesures"])
                              + " | " + str(ligne["nb_moteurs_refuses_a_l_import"])
                              + " | " + formater(ligne["rmse_reference_memes_moteurs"])
                              + " | " + formater(ligne["rmse"])
                              + " | " + formater(ligne["ecart_rmse"])
                              + " | " + formater(ligne["rmse_reference_acceptes"]) + " → "
                              + formater(ligne["rmse_acceptes"]) + " (" + str(ligne["nb_moteurs_acceptes"]) + ")"
                              + " | " + formater(ligne["score_nasa_reference_memes_moteurs"], 1)
                              + " | " + formater(ligne["score_nasa"], 1)
                              + " | " + str(int(ligne["alertes_manquees_reference_memes_moteurs"])) + " → "
                              + str(int(ligne["alertes_manquees"]))
                              + " | " + formater(ligne["ecart_absolu_moyen_prediction"]) + " |")
            lignes.append("")
    lignes.append("## Ce que la mesure ne dit pas")
    lignes.append("")
    lignes.append("- Elle ne dit pas POURQUOI un modèle se dégrade : toute cause avancée dans ce dossier est une "
                  "hypothèse tant qu'une ablation ne l'a pas isolée (par exemple, la troncature change à la fois "
                  "l'écart à l'état initial et le numéro de cycle).")
    lignes.append("- Les perturbations sont synthétiques : un bruit gaussien indépendant d'un cycle à l'autre, un capteur "
                  "figé à une valeur réellement mesurée mais valable pour un seul régime. Un vrai capteur défaillant peut "
                  "dériver ou saturer : ces cas ne sont pas mesurés. Un capteur qui SORT de sa plage est refusé par la "
                  "démonstration à l'import : le décompte est donné plus haut (section « Moteurs que la démonstration "
                  "refuserait à l'import ») ; les résultats d'un moteur refusé décrivent le modèle, pas ce que l'application "
                  "afficherait.")
    lignes.append("- Une seule perturbation à la fois : les combinaisons (plusieurs capteurs, troncature et bruit) ne sont "
                  "pas mesurées.")
    lignes.append("- Dans un sous-jeu à plusieurs régimes, l'écart-type du capteur sur le train contient l'écart entre "
                  "régimes (rapports chiffrés plus haut) : un bruit de k écarts-types y est bien plus fort, en proportion de "
                  "la variation d'un régime, que dans un sous-jeu à un régime. Les niveaux de bruit ne sont donc pas "
                  "comparables d'un sous-jeu à l'autre. Une variante avec l'écart-type intra-régime n'est pas mesurée.")
    effectifs = []
    for sous_jeu in meta["sous_jeux"]:
        effectifs.append(f"{meta['par_sous_jeu'][sous_jeu]['nb_moteurs']} moteurs ({sous_jeu})")
    lignes.append("- Les moteurs du jeu de test ne sont observés que jusqu'à un cycle choisi par les organisateurs : la "
                  "mesure porte sur ce dernier cycle observé, pas sur un suivi continu. " + ", ".join(effectifs)
                  + ", un seul tirage de bruit par moteur : l'incertitude statistique n'est pas chiffrée ici.")
    lignes.append("- Les mesures portent sur le test officiel des sous-jeux mesurés (" + ", ".join(meta["sous_jeux"]) + ") uniquement ; rien n'est dit d'un autre "
                  "moteur, d'une autre flotte ou d'une autre condition d'exploitation.")
    lignes.append("")
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write("\n".join(lignes))


# ---------------------------------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------------------------------

def mesurer_sous_jeu(sous_jeu, cycles_min, tolerance):
    """
    Mesure tous les scenarios d'un sous-jeu pour tous les modeles ; verifie d'abord la reference.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    cycles_min : int
        Cycles minimaux gardes apres une troncature.
    tolerance : float
        Tolerance relative de la verification de la reference.

    Returns
    -------
    tuple (pandas.DataFrame, dict)
        (le brut : une ligne par scenario, moteur et modele ; les informations du sous-jeu : capteurs, ecarts-types,
        verification de la reference).

    Raises
    ------
    SystemExit
        Si un modele est indisponible ou si la reference ne redonne pas les metriques publiees.
    """
    debut = time.perf_counter()
    # jamais d'entrainement ni d'ecriture de modele ici : on mesure les modeles finaux tels qu'ils sont
    inference = inf.charger_modeles(sous_jeu, modeles=MODELES_MESURES, entrainer_si_absent=False, sauvegarder=False)
    if len(inference["indisponibles"]) > 0:
        raise SystemExit(f"{sous_jeu} : modeles indisponibles : {inference['indisponibles']}")

    classement = classer_capteurs_par_importance(inference)
    influents = []
    for capteur, _ in classement[:NB_CAPTEURS_INFLUENTS]:
        influents.append(capteur)
    faible = classement[-1][0]
    capteurs_concernes = list(influents)
    capteurs_concernes.append(faible)
    sigmas = ecarts_types_train(sous_jeu, capteurs_concernes)
    sigmas_intra = ecarts_types_intra_regime(sous_jeu, capteurs_concernes, inference["contexte"]["kmeans"])
    scenarios = construire_scenarios(influents, faible)
    print(f"[{sous_jeu}] capteurs influents {influents}, peu influent {faible}, {len(scenarios)} scenarios", flush=True)

    # LECTURE DU JEU DE TEST : pour MESURER uniquement, avec des modeles finaux figes ; rien n'est regle d'apres elle
    moteurs = inf.lister_moteurs_test(sous_jeu)
    donnees_moteurs = {}
    for moteur in moteurs:
        donnees_moteurs[moteur] = inf.mesures_moteur_test(sous_jeu, moteur)

    lignes = []
    # 1. reference d'abord, verifiee contre le contrat publie avant tout scenario
    for ordre in range(len(scenarios)):
        scenario = scenarios[ordre]
        for moteur in moteurs:
            donnees = donnees_moteurs[moteur]
            perturbees = perturber_moteur(scenario, donnees["mesures"], moteur, sigmas, cycles_min)
            if perturbees is None:
                continue  # moteur non mesurable dans ce scenario
            predictions, erreur = predire_dernier_cycle(inference, perturbees, MODELES_MESURES)
            # la demonstration accepterait-elle ces mesures a l'import ? (son propre controle, non reimplemente)
            refuse, motif = refuse_a_l_import(perturbees, sous_jeu)
            for modele in MODELES_MESURES:
                ligne = {}
                ligne["sous_jeu"] = sous_jeu
                ligne["scenario"] = scenario["nom"]
                ligne["famille"] = scenario["famille"]
                ligne["parametre"] = scenario["parametre"]
                ligne["capteur"] = scenario["capteur"]
                ligne["role_capteur"] = scenario["role_capteur"]
                ligne["moteur"] = moteur
                ligne["nb_cycles_origine"] = donnees["nb_cycles"]
                ligne["nb_cycles_observes"] = int(len(perturbees))
                ligne["modele"] = modele
                ligne["rul_predite"] = float(predictions[modele])
                ligne["rul_vraie"] = donnees["rul_finale"]
                ligne["erreur"] = erreur
                ligne["refuse_a_l_import"] = bool(refuse)
                ligne["motif_refus"] = motif
                lignes.append(ligne)
        if ordre == 0:
            # la reference vient d'etre calculee : on la verifie AVANT de passer aux scenarios
            brut_reference = pd.DataFrame(lignes)
            verification = {}
            for modele in MODELES_MESURES:
                du_modele = brut_reference[brut_reference["modele"] == modele]
                verification[modele] = verifier_reference(sous_jeu, modele, du_modele, tolerance)
                if not verification[modele]["ok"]:
                    raise SystemExit(f"{sous_jeu} / {modele} : la reference sans perturbation ne redonne pas les "
                                     f"metriques publiees : {json.dumps(verification[modele], indent=1)}")
            print(f"[{sous_jeu}] reference verifiee contre le contrat (tous les modeles)", flush=True)
        else:
            print(f"[{sous_jeu}] {scenario['nom']} fait ({time.perf_counter() - debut:.0f} s)", flush=True)

    infos = {}
    infos["influents"] = influents
    infos["faible"] = faible
    infos["importances"] = {}
    for capteur, importance in classement:
        infos["importances"][capteur] = importance
    infos["ecarts_types_train"] = sigmas
    infos["ecarts_types_intra_regime_train"] = sigmas_intra
    infos["rapport_global_sur_intra_regime"] = {}
    for capteur in capteurs_concernes:
        infos["rapport_global_sur_intra_regime"][capteur] = sigmas[capteur] / sigmas_intra[capteur]
    infos["cycles_figes_autre_regime"] = part_cycles_figes_autre_regime(
        donnees_moteurs, inference["contexte"]["kmeans"], NB_CYCLES_FIGES)
    infos["verification_reference"] = verification
    nb_courts = 0
    for moteur in moteurs:
        if donnees_moteurs[moteur]["nb_cycles"] <= NB_CYCLES_FIGES:
            nb_courts = nb_courts + 1
    infos["nb_moteurs_au_plus_30_cycles"] = nb_courts
    infos["nb_moteurs"] = int(len(moteurs))
    return pd.DataFrame(lignes), infos


def resumer_verification(infos_par_sous_jeu, sous_jeux):
    """
    Texte du README sur la verification de la reference, calcule a partir de l'ecart relatif maximal observe.

    Parameters
    ----------
    infos_par_sous_jeu : dict
        sous-jeu -> infos de `mesurer_sous_jeu` (cle "verification_reference").
    sous_jeux : list de str
        Les sous-jeux mesures.

    Returns
    -------
    str
        La phrase : sous-jeux et modeles verifies, comptes egaux, ecart relatif maximal et ou il est atteint.
    """
    plus_grand = -1.0
    ou = ""
    for sous_jeu in sous_jeux:
        verification = infos_par_sous_jeu[sous_jeu]["verification_reference"]
        for modele in verification:
            for cle in METRIQUES_REELLES:
                ecart_relatif = verification[modele][cle]["ecart_relatif"]
                if ecart_relatif > plus_grand:
                    plus_grand = ecart_relatif
                    ou = f"{sous_jeu}, {modele}, {cle}"
    return (f"sous-jeux mesurés {', '.join(sous_jeux)}, tous les modèles : comptes égaux, écart relatif maximal "
            f"{plus_grand:.1e} ({ou})")


def lire_arguments(argv=None):
    """
    Lit la ligne de commande.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Les arguments (None : ceux du processus).

    Returns
    -------
    argparse.Namespace
        sous_jeux, dossier_sortie, cycles_min.
    """
    lecteur = argparse.ArgumentParser(description="Mesure la robustesse des modeles finaux (troncature, bruit, capteur fige).")
    lecteur.add_argument("--sous-jeux", nargs="+", default=SOUS_JEUX_PAR_DEFAUT, help="sous-jeux a mesurer (FD001 FD004 par defaut)")
    lecteur.add_argument("--dossier-sortie", default=DOSSIER_PAR_DEFAUT, help="dossier des resultats (docs/resultats/robustesse par defaut)")
    lecteur.add_argument("--cycles-min", type=int, default=CYCLES_MIN_DEFAUT, help="cycles minimaux gardes apres une troncature")
    arguments = lecteur.parse_args(argv)
    if arguments.cycles_min < 1:
        # avec 0, un moteur d'exactement K cycles ferait lever tronquer_historique hors de tout controle
        lecteur.error("--cycles-min doit etre >= 1")
    return arguments


def main(argv=None):
    """
    Point d'entree : mesure, ecrit le CSV brut, le JSON et le README.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Les arguments de la ligne de commande.

    Returns
    -------
    int
        0 si tout s'est bien passe.
    """
    arguments = lire_arguments(argv)
    debut = time.perf_counter()
    # le journal de l'application ne doit pas recevoir les evenements de cette mesure (chargement des modeles)
    if os.environ.get(journal.VARIABLE_ENV_DOSSIER, "") == "":
        os.environ[journal.VARIABLE_ENV_DOSSIER] = tempfile.mkdtemp(prefix="robustesse_journal_")

    bruts = []
    infos_par_sous_jeu = {}
    for sous_jeu in arguments.sous_jeux:
        brut, infos = mesurer_sous_jeu(sous_jeu, arguments.cycles_min, TOLERANCE_RELATIVE_REFERENCE)
        bruts.append(brut)
        infos_par_sous_jeu[sous_jeu] = infos
    brut_total = pd.concat(bruts, ignore_index=True)
    resume = resumer_scenarios(brut_total)

    commit, modifie = etat_du_code()
    meta = {}
    meta["date"] = datetime.date.today().isoformat()
    meta["commit"] = commit
    meta["modifications_locales"] = modifie
    meta["sous_jeux"] = list(arguments.sous_jeux)
    meta["modeles"] = list(MODELES_MESURES)
    meta["troncatures"] = list(TRONCATURES)
    meta["niveaux_bruit"] = list(NIVEAUX_BRUIT)
    meta["nb_cycles_figes"] = NB_CYCLES_FIGES
    meta["cycles_min"] = int(arguments.cycles_min)
    meta["graine_bruit"] = GRAINE_BRUIT
    meta["seuil_alerte"] = SEUIL_ALERTE_DEFAUT
    meta["tolerance_reference"] = TOLERANCE_RELATIVE_REFERENCE
    meta["duree_s"] = float(time.perf_counter() - debut)
    meta["verification_reference_resume"] = resumer_verification(infos_par_sous_jeu, arguments.sous_jeux)
    meta["capteurs"] = {}
    for sous_jeu in arguments.sous_jeux:
        meta["capteurs"][sous_jeu] = {"influents": infos_par_sous_jeu[sous_jeu]["influents"],
                                      "faible": infos_par_sous_jeu[sous_jeu]["faible"]}
    meta["par_sous_jeu"] = infos_par_sous_jeu
    meta["resume"] = resume

    os.makedirs(arguments.dossier_sortie, exist_ok=True)
    chemin_csv = os.path.join(arguments.dossier_sortie, "robustesse_brut.csv.gz")
    # mtime fixe a 0 dans l'en-tete gzip : le meme contenu donne le meme fichier
    with gzip.GzipFile(chemin_csv, "wb", mtime=0) as flux:
        flux.write(brut_total.to_csv(index=False, float_format="%.6f").encode("utf-8"))
    with open(os.path.join(arguments.dossier_sortie, "robustesse.json"), "w", encoding="utf-8") as fichier:
        json.dump(meta, fichier, indent=1, ensure_ascii=False, allow_nan=True)
    ecrire_readme(os.path.join(arguments.dossier_sortie, "README.md"), meta, resume)
    print(f"Ecrit dans {arguments.dossier_sortie} en {meta['duree_s']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
