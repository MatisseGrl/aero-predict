"""
Entraine, evalue et publie les modeles « sans origine » (src/sans_origine.py) : tout le protocole, sur les 4 sous-jeux.

Pourquoi ? Les modeles actuels supposent d'avoir vu le moteur neuf (ecart a l'etat initial, numero de cycle). Ces
modeles-ci ne lisent que les W derniers cycles observes : ils estiment la RUL d'un moteur suivi en cours de vie.
La methode et la propriete garantie (invariance, causalite) sont decrites en tete de src/sans_origine.py.

REGLE DE CE SCRIPT (a lire en premier). Tout ce qui CHOISIT (taille de fenetre W, familles de variables) se decide
en VALIDATION CROISEE sur le train seulement, par la regle ecrite ci-dessous AVANT la mesure. Le jeu de test officiel
n'est lu qu'a la fin, UNE fois, avec les modeles finaux deja ecrits sur le disque : rien n'est choisi d'apres lui
(exigence EX-10). Le test passe par les fonctions de la demonstration (`inf.lister_moteurs_test`,
`inf.mesures_moteur_test`), comme scripts/mesurer_robustesse.py.

Etapes, dans l'ordre (pour chaque sous-jeu, puis transversales) :
 A. choix de W (grille 10, 20, 30, 40, 50, avec courbe de validation sur W) puis des familles de variables par
    ablation en validation croisee (XGBoost, reglages finaux du projet) ;
 A'. recherche Optuna des hyperparametres, en validation croisee seulement (XGBoost et LightGBM), adoptee ou non par
    la regle ecrite plus bas (sinon on garde les reglages finaux du projet) ;
 B. validation croisee finale des deux modeles et des references naives (memes plis), erreur par tranche, alerte,
    seuil d'alerte choisi en validation, erreur d'entrainement contre validation PLI PAR PLI (sur ou
    sous-apprentissage), courbe d'apprentissage (nombre de moteurs d'entrainement), intervalle calibre par tranche ;
 B+. classifieur dedie (methode 2 du protocole §4, N = 15, 30, 50), courbes de validation selon max_depth et n_estimators (§5),
    courbe d'apprentissage de LightGBM aussi, importance des variables (gain natif du modele final, permutation hors pli : §7),
    figures (§9, dossier docs/figures/sans_origine) : tout cela decrit ou compare, rien ne change les modeles ecrits ;
 B'. suivi court : mesure en validation croisee de l'erreur et du rappel des alertes quand on ne garde que les L
    derniers vols observes, et regle (src/sans_origine.choisir_nb_vols_min) qui fixe NB_VOLS_MIN_FIABLE ;
 C. entrainement sur tout le train et ecriture de models/sans_origine/<SOUS_JEU>__<modele>.joblib ;
 D. verification du choix automatique du sous-jeu SANS le test : modele de FD003 sur les moteurs d'entrainement de
    FD001, modele de FD004 sur ceux de FD002, et le repli FD004 sur ceux de FD001 et de FD003 (cas ambigu), contre
    le modele du sous-jeu lui-meme en validation croisee ;
    detection du sous-jeu sur les moteurs d'entrainement des quatre sous-jeux, selon le nombre de cycles vus ;
 E. test officiel, une fois, au dernier cycle observe, K = 0, 10, 25, 50, 100 premiers cycles retires
    (src/robustesse.py importe sans modification), face aux modeles actuels (docs/resultats/robustesse/robustesse.json),
    puis balayage du suivi court (les L derniers vols, L de VOLS_CANDIDATS) : mesure archivee telle quelle, rien n'en
    est choisi (NB_VOLS_MIN_FIABLE est fixe AVANT, en validation croisee).

Utilisation, depuis la racine du depot :

    python scripts/entrainer_sans_origine.py                                   # tout, ecrit models/sans_origine/ et docs/resultats/sans_origine/
    python scripts/entrainer_sans_origine.py --sous-jeux FD001                 # un seul sous-jeu (pas de verification du choix)
    python scripts/entrainer_sans_origine.py --dossier-sortie /brouillon/sortie --dossier-modeles /brouillon/modeles
    python scripts/entrainer_sans_origine.py --sans-test                       # s'arrete avant le test officiel
    python scripts/entrainer_sans_origine.py --essais-optuna 3                 # essai rapide (le rapport dit le nombre d'essais reel)
"""

import argparse
import datetime
import hashlib
import json
import os
import pickle
import subprocess
import sys
import textwrap
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

# racine du depot = dossier parent de scripts/ ; ajoutee au chemin d'import pour "import src..."
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import inference as inf  # noqa: E402 (xgboost avant torch, voir src/deep_learning.py)
from src import intervalle as calcul_intervalle  # noqa: E402
from src import robustesse  # noqa: E402
from src import sans_origine as so  # noqa: E402
from src.alertes import SEUIL_ALERTE_DEFAUT  # noqa: E402
from src.config_modele import CONFIG_REFERENCE_NAIVE, construire_fabrique_depuis_config, convertir_en_types_python  # noqa: E402
from src.contrat_predictions import extraire_dernier_cycle, lire_predictions  # noqa: E402
from src.evaluation import (  # noqa: E402
    alertes_manquees,
    calculer_plis,
    choisir_seuil_alerte,
    comparer_apparie,
    erreurs_par_moteur,
    erreurs_par_tranche_rul,
    evaluer_en_validation_croisee,
    fausses_alertes,
    mae,
    metriques_classification_alerte,
    metriques_regression,
    metriques_regression_par_pli,
    nb_surestimes,
    resumer_plis,
    rmse,
    score_nasa,
)
from src.sous_jeux import SOUS_JEUX, appliquer_preparation, charger_sous_jeu  # noqa: E402

# ---------------------------------------------------------------------------------------------------
# Constantes de la mesure (toutes fixees AVANT de regarder un resultat)
# ---------------------------------------------------------------------------------------------------

DOSSIER_SORTIE_DEFAUT = os.path.join(RACINE_DEPOT, "docs", "resultats", "sans_origine")
DOSSIER_MODELES_DEFAUT = os.path.join(RACINE_DEPOT, "models", "sans_origine")
CHEMIN_ROBUSTESSE = os.path.join(RACINE_DEPOT, "docs", "resultats", "robustesse", "robustesse.json")

N_PLIS = 5  # validation croisee par moteur : GroupKFold, 5 plis
GRAINE_PLIS = 42  # graine du melange des moteurs entre plis (comme scripts/generer_predictions_arbres.py)
GRAINE_TIRAGE = 42  # graine de la reference « tirage uniforme »
SEUIL_SURESTIMATION = 20  # cycles : surestimation comptee comme dangereuse (choix de la Phase 3)

# regle de choix de W et des familles, ecrite AVANT la mesure, meme logique que scripts/generer_predictions_arbres.py
SEUIL_BAISSE_RMSE_CV = 0.3  # cycles : le RMSE moyen de validation doit baisser d'au moins 0,3
SEUIL_P_VALEUR = 0.05  # et le test de Wilcoxon apparie par moteur doit donner p < 0,05 en faveur du candidat
REGLE_DE_DECISION = (
    "Un candidat remplace la variante courante si, sur les memes 5 plis par moteur, (a) le RMSE moyen de validation "
    "baisse d'au moins 0,3 cycle ET (b) le test de Wilcoxon apparie sur le RMSE par moteur (prediction hors pli) donne "
    "p < 0,05 en faveur du candidat (difference moyenne negative). Sinon on garde la variante la plus simple. "
    "Choix de W : on part de W = 10 (le plus simple : le moins de cycles exiges) avec les quatre familles de variables, "
    "puis on teste chaque W suivant de la grille (20, 30, 40, 50) contre le W retenu a ce stade (grille etendue le "
    "2026-12-09 a 40 et 50 : W = 30 etait au bord de la premiere grille). Choix des familles : on part de la seule "
    "derniere valeur lissee, puis on ajoute, une a une, la famille (moyenne, ecart-type, pente) qui satisfait la regle "
    "avec le plus grand gain, jusqu'a ce qu'aucune ne la satisfasse. Le choix est fait par sous-jeu, avec XGBoost "
    "(reglages finaux du projet), et applique tel quel a LightGBM. Le jeu de test n'intervient jamais."
)

# --- Optuna (hyperparametres), regle ecrite AVANT la mesure ---
GRAINE_OPTUNA = 42  # graine du sampler TPE (protocole section 6)
N_ESSAIS_OPTUNA = 30  # essais par (sous-jeu, modele), le premier est celui des reglages finaux du projet (reference)
REGLE_OPTUNA = (
    "Recherche en validation croisee SEULEMENT (memes 5 plis que le reste, jamais le test), sampler TPE de graine 42, "
    "N essais par sous-jeu et par modele ; le premier essai est celui des reglages finaux du projet (la reference est "
    "donc dans la recherche). Les nouveaux reglages sont adoptes si, face aux reglages finaux du projet sur les memes plis, "
    "le RMSE moyen de validation baisse d'au moins 0,3 cycle ET le test de Wilcoxon apparie sur le RMSE par moteur "
    "(prediction hors pli) donne p < 0,05 en faveur des nouveaux reglages ; sinon on garde les reglages finaux du projet. "
    "Limite connue : le meilleur de N essais est choisi sur ces memes plis, son gain est optimiste (protocole section 6) ; "
    "la validation croisee imbriquee n'est pas faite."
)

# espace de recherche (protocole section 6 : « a rapporter ») : (nom, type, borne basse, borne haute, echelle log), dans l'ORDRE des tirages
ESPACE_OPTUNA = {
    "xgboost_sans_origine": (
        ("max_depth", "int", 3, 8, False),
        ("learning_rate", "float", 0.01, 0.2, True),
        ("n_estimators", "int", 100, 800, False),
        ("subsample", "float", 0.5, 1.0, False),
        ("colsample_bytree", "float", 0.5, 1.0, False),
        ("min_child_weight", "float", 1.0, 20.0, True),
        ("reg_lambda", "float", 1.0, 100.0, True),
    ),
    "lightgbm_sans_origine": (
        ("num_leaves", "int", 4, 64, False),
        ("learning_rate", "float", 0.01, 0.2, True),
        ("n_estimators", "int", 100, 800, False),
        ("min_child_samples", "int", 10, 200, False),
        ("subsample", "float", 0.5, 1.0, False),
        ("colsample_bytree", "float", 0.5, 1.0, False),
        ("reg_lambda", "float", 0.1, 100.0, True),
    ),
}

# --- courbe d'apprentissage, regle de lecture ecrite AVANT la mesure ---
FRACTIONS_COURBE_APPRENTISSAGE = (0.125, 0.25, 0.5, 0.75, 1.0)  # part des moteurs d'entrainement du pli (10, 20, 40, 60, 80 pour FD001)
NB_TIRAGES_COURBE = 3  # tirages de moteurs par taille (un seul a 100 % : rien a tirer)
GRAINE_COURBE = 42
REGLE_COURBE_APPRENTISSAGE = (
    "Pour chaque pli, le modele est entraine sur une part (1/8, 1/4, 1/2, 3/4, tout) des moteurs d'entrainement du pli "
    "(3 tirages par taille sauf a 100 %) et mesure sur les memes moteurs de validation. Lecture : si le RMSE de validation "
    "baisse encore d'au moins 0,3 cycle entre 3/4 et la totalite des moteurs, plus de moteurs aideraient ; sinon la courbe "
    "est plate et la limite vient des variables ou du modele."
)

# --- diagnostic sur / sous-apprentissage pli par pli, regle ecrite AVANT la mesure ---
RAPPORT_SURAPPRENTISSAGE = 1.5  # RMSE validation / RMSE entrainement : au moins 1,5 = variance (sur-apprentissage)
R2_ENTRAINEMENT_MIN = 0.80  # R2 d'entrainement sous 0,80 (niveau de la regression lineaire de reference en validation : 0,76 a 0,80) = biais
REGLE_DIAGNOSTIC = (
    "Par pli : biais (sous-apprentissage) si le R2 d'entrainement est inferieur a 0,80 ; sinon variance "
    "(sur-apprentissage) si RMSE de validation / RMSE d'entrainement >= 1,5 ; sinon bon ajustement."
)

TRONCATURES = (0, 10, 25, 50, 100)  # K = nombre de premiers cycles retires (0 : aucun)
# cycles minimaux gardes apres troncature (K > 0) : meme valeur que CYCLES_MIN_DEFAUT de scripts/mesurer_robustesse.py,
# pour mesurer les memes moteurs que docs/resultats/robustesse/robustesse.json (verifie par le nombre de moteurs)
CYCLES_MIN_TRONCATURE = 30
HORIZONS_CLASSIFICATION = (15, 30, 50)  # N de la section 4 du protocole
LONGUEURS_DETECTION = (1, 2, 3, 5, 9, 10, 20, 50)  # nombre de premiers cycles vus par le detecteur de sous-jeu
MODELES_ACTUELS = ("xgboost_phase3", "lightgbm", "lstm")  # modeles de robustesse.json (comparaison)
# (sous-jeu cible, sous-jeu dont on applique le modele) : les deux choix automatiques, puis le repli FD004 (cas ambigu)
# applique a des moteurs a un seul regime
PAIRES_VERIFICATION = (("FD001", "FD003"), ("FD002", "FD004"), ("FD001", "FD004"), ("FD003", "FD004"))
PLAFOND_RUL = so.PLAFOND_RUL
# ancien ecart maximal (W = 30), lu dans docs/resultats/sans_origine/test_resume.csv du commit ci-dessous (|RMSE a K - RMSE a K = 0|, sans origine)
COMMIT_ANCIEN_W30 = "34155c4"
ECART_MAX_ANCIEN_W30 = 0.116


# ---------------------------------------------------------------------------------------------------
# Petites aides (git, ecriture, metriques)
# ---------------------------------------------------------------------------------------------------

def lire_git(arguments):
    """
    Lance une commande git en lecture seule dans le depot et renvoie sa sortie, ou None si git echoue (absent, code de sortie non nul).

    Parameters
    ----------
    arguments : list de str
        Les arguments apres "git".

    Returns
    -------
    str ou None
        La sortie standard sans espaces finaux ; None si git n'a pas pu repondre (un depot propre donne "" pour `status`, pas None).
    """
    try:
        sortie = subprocess.run(["git"] + arguments, cwd=RACINE_DEPOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if sortie.returncode != 0:
        return None  # hors depot ou git en erreur : on ne confond pas avec « arbre propre »
    return sortie.stdout.rstrip()  # rstrip seulement : le premier caractere de `git status --porcelain` peut etre une espace


def chemin_relatif_depot(chemin, nom_canonique=None):
    """
    Chemin d'un fichier RELATIF a la racine du depot (jamais absolu), avec « / » comme separateur.

    Un fichier hors du depot (dossier de travail, dossier temporaire) n'est jamais cite par son chemin : on donne
    `nom_canonique` s'il est fourni (l'emplacement versionne du meme fichier), sinon seulement son nom.

    Parameters
    ----------
    chemin : str
        Le chemin du fichier.
    nom_canonique : str ou None, optionnel
        Chemin relatif a donner si le fichier est hors du depot.

    Returns
    -------
    str
        Par exemple "models/sans_origine/FD001__xgboost_sans_origine.joblib".
    """
    absolu = os.path.abspath(chemin)
    racine = os.path.abspath(RACINE_DEPOT)
    if absolu.startswith(racine + os.sep):
        return os.path.relpath(absolu, racine).replace(os.sep, "/")
    if nom_canonique is not None:
        return nom_canonique
    return os.path.basename(absolu)


def empreinte_sha256(chemin):
    """
    Empreinte SHA-256 d'un fichier (lue par blocs), ou None si le fichier est absent.

    Parameters
    ----------
    chemin : str
        Le fichier.

    Returns
    -------
    str ou None
        L'empreinte en hexadecimal (64 caracteres), None si le fichier n'existe pas.
    """
    if not os.path.exists(chemin):
        return None
    calcul = hashlib.sha256()
    with open(chemin, "rb") as fichier:
        bloc = fichier.read(1024 * 1024)
        while len(bloc) > 0:
            calcul.update(bloc)
            bloc = fichier.read(1024 * 1024)
    return calcul.hexdigest()


def lignes_empreintes_modeles(sous_jeux, dossier_modeles):
    """
    Une ligne par modele : chemin RELATIF au depot, empreinte du fichier ecrit par cette execution, empreinte du fichier versionne.

    Le fichier versionne est celui de `DOSSIER_MODELES_DEFAUT` (models/sans_origine/) tel qu'il est sur le disque au moment
    de la generation : si l'execution ecrit ailleurs (dossier de travail), les deux empreintes peuvent differer et le
    rapport le dit ; si elle ecrit dans models/sans_origine/, elles sont egales.

    Parameters
    ----------
    sous_jeux : list de str
        Les sous-jeux traites.
    dossier_modeles : str
        Le dossier ou cette execution a ecrit ses artefacts.

    Returns
    -------
    list de dict
        "sous_jeu", "modele", "chemin" (relatif au depot, du fichier versionne), "ecrit_dans_le_depot" (bool),
        "sha256_ecrit", "sha256_versionne", "taille_octets" (du fichier ecrit).
    """
    lignes = []
    for sous_jeu in sous_jeux:
        for modele in so.MODELES_SANS_ORIGINE:
            nom = f"{sous_jeu}__{modele}.joblib"
            ecrit = os.path.join(dossier_modeles, nom)
            versionne = os.path.join(DOSSIER_MODELES_DEFAUT, nom)
            canonique = chemin_relatif_depot(versionne)
            ligne = {}
            ligne["sous_jeu"] = sous_jeu
            ligne["modele"] = modele
            ligne["chemin"] = canonique
            ligne["ecrit_dans_le_depot"] = bool(chemin_relatif_depot(ecrit, "<hors depot>") == canonique)
            ligne["sha256_ecrit"] = empreinte_sha256(ecrit)
            ligne["sha256_versionne"] = empreinte_sha256(versionne)
            ligne["taille_octets"] = None
            if os.path.exists(ecrit):
                ligne["taille_octets"] = int(os.path.getsize(ecrit))
            lignes.append(ligne)
    return lignes


def empreinte_du_code():
    """
    Empreintes SHA-256 du script d'entrainement et de src/sans_origine.py tels qu'ils sont sur le disque (provenance des mesures).

    Returns
    -------
    dict
        "script" et "src" : empreintes en hexadecimal.
    """
    empreintes = {}
    empreintes["script"] = empreinte_sha256(os.path.join(RACINE_DEPOT, "scripts", "entrainer_sans_origine.py"))
    empreintes["src"] = empreinte_sha256(os.path.join(RACINE_DEPOT, "src", "sans_origine.py"))
    return empreintes


def lire_fichier_etats(chemin):
    """
    Relit un fichier d'etats ecrit par `--sauver-etats` : le nouveau format (etats + provenance) ou l'ancien (etats seuls).

    Parameters
    ----------
    chemin : str
        Le fichier .pkl.

    Returns
    -------
    tuple
        (etats, provenance) ; provenance est None pour l'ancien format (empreinte du code non enregistree).
    """
    with open(chemin, "rb") as fichier:
        contenu = pickle.load(fichier)
    if "etats" in contenu and "provenance" in contenu and "FD001" not in contenu:
        return contenu["etats"], contenu["provenance"]
    return contenu, None


def verifier_modeles_contre_etats(etats, sous_jeux, dossier_modeles):
    """
    En reprise : verifie que chaque artefact du dossier a la fenetre, les familles et les reglages des etats relus.

    Les etats (mesures de validation croisee) et les modeles ecrits viennent de la meme execution seulement si ces trois choses concordent.

    Parameters
    ----------
    etats : dict
        sous-jeu -> resultat de `traiter_sous_jeu` ("fenetre", "familles", "hyperparametres").
    sous_jeux : list de str
        Les sous-jeux a verifier.
    dossier_modeles : str
        Le dossier des artefacts.

    Returns
    -------
    list de str
        Les ecarts trouves (liste vide si tout concorde).
    """
    ecarts = []
    for sous_jeu in sous_jeux:
        for modele in so.MODELES_SANS_ORIGINE:
            chemin = so.chemin_artefact(sous_jeu, modele, dossier_modeles)
            if not os.path.exists(chemin):
                ecarts.append(f"{sous_jeu} {modele} : artefact absent")
                continue
            artefact = so.lire_artefact(chemin)
            if int(artefact["fenetre_variables"]) != int(etats[sous_jeu]["fenetre"]):
                ecarts.append(f"{sous_jeu} {modele} : W {artefact['fenetre_variables']} dans l'artefact, {etats[sous_jeu]['fenetre']} dans les etats")
            if list(artefact["familles"]) != list(etats[sous_jeu]["familles"]):
                ecarts.append(f"{sous_jeu} {modele} : familles {list(artefact['familles'])} dans l'artefact, {list(etats[sous_jeu]['familles'])} dans les etats")
            # reglages adoptes (None si la recherche Optuna n'a pas ete adoptee) : la configuration donne alors ceux du projet
            adoptes = etats[sous_jeu]["hyperparametres"].get(modele)
            attendus = so.configuration_sans_origine(modele, adoptes)["hyperparametres"]
            presents = artefact["config"]["hyperparametres"]
            for cle in attendus:
                if cle not in presents or abs(float(presents[cle]) - float(attendus[cle])) > 1e-12:
                    ecarts.append(f"{sous_jeu} {modele} : reglage {cle} = {presents.get(cle)} dans l'artefact, {attendus[cle]} dans les etats")
    return ecarts


def lister_arbre_non_propre():
    """
    Les lignes de `git status --porcelain` (fichiers modifies ou non suivis), une par fichier ; liste vide si l'arbre est propre, None si git est indisponible.

    Returns
    -------
    list de str ou None
        Les lignes, sans chemin absolu (git donne des chemins relatifs a la racine) ; None si git n'a pas pu repondre.
    """
    sortie = lire_git(["status", "--porcelain"])
    if sortie is None:
        return None
    lignes = []
    for ligne in sortie.splitlines():
        if ligne.strip() != "":
            lignes.append(ligne)
    return lignes


def afficher(message):
    """
    Affiche un message de progression tout de suite (meme si la sortie est redirigee vers un fichier).

    Parameters
    ----------
    message : str
        Le texte a afficher.
    """
    print(message, flush=True)


def calculer_metriques(vrais, predits):
    """
    Les metriques d'un jeu de predictions : celles du protocole (RMSE, MAE, NASA, surestimes, alertes).

    Parameters
    ----------
    vrais : array-like
        Les RUL vraies.
    predits : array-like
        Les RUL predites (deja ramenees a >= 0), dans le meme ordre.

    Returns
    -------
    dict
        "n", "rmse", "mae", "score_nasa", "nb_surestimes", "alertes_manquees", "fausses_alertes", "biais".
    """
    vrais = np.asarray(vrais, dtype=float)
    predits = np.asarray(predits, dtype=float)
    metriques = {}
    metriques["n"] = int(len(vrais))
    metriques["rmse"] = rmse(vrais, predits)
    metriques["mae"] = mae(vrais, predits)
    metriques["score_nasa"] = score_nasa(vrais, predits)
    metriques["nb_surestimes"] = nb_surestimes(vrais, predits, seuil=SEUIL_SURESTIMATION)
    metriques["alertes_manquees"] = alertes_manquees(vrais, predits, seuil_alerte=SEUIL_ALERTE_DEFAUT)
    metriques["fausses_alertes"] = fausses_alertes(vrais, predits, seuil_alerte=SEUIL_ALERTE_DEFAUT)
    metriques["biais"] = float(np.mean(predits - vrais))
    # autres metriques de regression du protocole (section 3), absentes jusqu'au 2026-12-09 au test
    complete = metriques_regression(vrais, predits, seuil_surestimation=SEUIL_SURESTIMATION)
    for cle in ["mse", "r2", "erreur_absolue_mediane", "erreur_max", "nasa_moyen"]:
        metriques[cle] = complete[cle]
    return metriques


def diagnostiquer(rmse_entrainement, rmse_validation, r2_entrainement):
    """
    Diagnostic sur / sous-apprentissage d'UN pli, par la regle REGLE_DIAGNOSTIC (ecrite avant la mesure).

    Parameters
    ----------
    rmse_entrainement, rmse_validation : float
        Les RMSE du pli.
    r2_entrainement : float
        Le R2 d'entrainement du pli.

    Returns
    -------
    str
        "biais (sous-apprentissage)", "variance (sur-apprentissage)" ou "bon ajustement".
    """
    if r2_entrainement < R2_ENTRAINEMENT_MIN:
        return "biais (sous-apprentissage)"
    if rmse_validation / rmse_entrainement >= RAPPORT_SURAPPRENTISSAGE:
        return "variance (sur-apprentissage)"
    return "bon ajustement"


def ajuster_par_pli(fabrique, X, y, groups, plis, borner_a_zero=False, garder_modeles=False):
    """
    Entraine un modele NEUF par pli (memes plis que le reste) et mesure l'erreur d'entrainement ET de validation de chaque pli.

    Comme `evaluer_en_validation_croisee` (src/evaluation.py : un modele neuf par pli, predictions hors pli, garde-fou
    « aucun moteur des deux cotes »), mais garde aussi l'erreur sur les moteurs d'ENTRAINEMENT du pli et les modeles
    entraines : il faut les deux pour le diagnostic pli par pli, la courbe de validation et le suivi court.

    Parameters
    ----------
    fabrique : callable
        Fonction sans argument qui renvoie un modele neuf.
    X, y, groups : pandas.DataFrame, pandas.Series, pandas.Series
        Les variables, la RUL plafonnee et le numero de moteur de chaque ligne.
    plis : list de (numpy.ndarray, numpy.ndarray)
        Les plis de `calculer_plis`.
    borner_a_zero : bool, optionnel
        Vrai : les predictions sont ramenees a >= 0 avant les metriques (comme l'application).
    garder_modeles : bool, optionnel
        Vrai : renvoie aussi les modeles entraines (un par pli).

    Returns
    -------
    dict
        "predictions_oof" ; par pli : "rmse_validation", "mae_validation", "r2_validation", "nasa_validation",
        "surestimes_validation", "rmse_entrainement", "mae_entrainement", "r2_entrainement", "nb_moteurs_entrainement",
        "nb_moteurs_validation" ; "modeles" (si demande).
    """
    vrais = np.asarray(y, dtype=float)
    groupes = np.asarray(groups)
    oof = np.full(len(vrais), np.nan)
    resultat = {}
    for cle in ["rmse_validation", "mae_validation", "r2_validation", "nasa_validation", "surestimes_validation",
                "rmse_entrainement", "mae_entrainement", "r2_entrainement", "nb_moteurs_entrainement",
                "nb_moteurs_validation", "modeles"]:
        resultat[cle] = []
    for idx_train, idx_val in plis:
        assert len(set(groupes[idx_train]) & set(groupes[idx_val])) == 0, "moteur(s) des deux cotes d'un pli"
        X_tr = X.iloc[idx_train]
        X_val = X.iloc[idx_val]
        modele = fabrique()
        modele.fit(X_tr, vrais[idx_train])
        predits_val = np.asarray(modele.predict(X_val), dtype=float)
        predits_tr = np.asarray(modele.predict(X_tr), dtype=float)
        if borner_a_zero:
            predits_val = np.clip(predits_val, 0.0, None)
            predits_tr = np.clip(predits_tr, 0.0, None)
        oof[idx_val] = predits_val
        mesure_val = metriques_regression(vrais[idx_val], predits_val, seuil_surestimation=SEUIL_SURESTIMATION)
        mesure_tr = metriques_regression(vrais[idx_train], predits_tr, seuil_surestimation=SEUIL_SURESTIMATION)
        resultat["rmse_validation"].append(mesure_val["rmse"])
        resultat["mae_validation"].append(mesure_val["mae"])
        resultat["r2_validation"].append(mesure_val["r2"])
        resultat["nasa_validation"].append(mesure_val["nasa_somme"])
        resultat["surestimes_validation"].append(mesure_val["surestimes"])
        resultat["rmse_entrainement"].append(mesure_tr["rmse"])
        resultat["mae_entrainement"].append(mesure_tr["mae"])
        resultat["r2_entrainement"].append(mesure_tr["r2"])
        resultat["nb_moteurs_entrainement"].append(int(len(set(groupes[idx_train]))))
        resultat["nb_moteurs_validation"].append(int(len(set(groupes[idx_val]))))
        if garder_modeles:
            resultat["modeles"].append(modele)
    assert int(np.sum(np.isnan(oof))) == 0, "lignes sans prediction hors pli"
    resultat["predictions_oof"] = oof
    if not garder_modeles:
        resultat["modeles"] = None
    return resultat


class TirageUniforme:
    """
    Reference « modele complet raté » du protocole : predit un tirage uniforme entre 0 et 125, graine fixe.

    Meme interface que les modeles scikit-learn (fit, predict) pour passer dans `evaluer_en_validation_croisee`.
    """

    def __init__(self, graine=GRAINE_TIRAGE):
        """
        Enregistre la graine du tirage.

        Parameters
        ----------
        graine : int, optionnel
            Graine du generateur numpy.
        """
        self.graine = graine

    def fit(self, X, y):
        """
        N'apprend rien (le tirage ne depend pas des donnees) ; renvoie l'objet comme scikit-learn.

        Parameters
        ----------
        X : array-like
            Les variables (ignorees).
        y : array-like
            La cible (ignoree).

        Returns
        -------
        TirageUniforme
            L'objet lui-meme.
        """
        self.generateur_ = np.random.default_rng(self.graine)
        return self

    def predict(self, X):
        """
        Une valeur tiree uniformement entre 0 et le plafond de la RUL, par ligne.

        Parameters
        ----------
        X : array-like
            Les variables (seul le nombre de lignes compte).

        Returns
        -------
        numpy.ndarray
            Une prediction par ligne.
        """
        return self.generateur_.uniform(0.0, float(PLAFOND_RUL), size=len(X))


def fabrique_reference(nom):
    """
    Fabrique d'un modele de reference du protocole (section 2), a passer a `evaluer_en_validation_croisee`.

    Parameters
    ----------
    nom : str
        "moyenne", "mediane", "plafond", "tirage" ou "ridge".

    Returns
    -------
    callable
        Fonction sans argument qui renvoie un modele neuf.

    Raises
    ------
    ValueError
        Si le nom est inconnu.
    """
    def fabrique_moyenne():
        """Modele qui predit la RUL moyenne du train."""
        return construire_fabrique_depuis_config(CONFIG_REFERENCE_NAIVE)()

    def fabrique_mediane():
        """Modele qui predit la RUL mediane du train."""
        return DummyRegressor(strategy="median")

    def fabrique_plafond():
        """Modele qui predit toujours le plafond de 125 cycles (« le moteur est toujours en bonne sante »)."""
        return DummyRegressor(strategy="constant", constant=float(PLAFOND_RUL))

    def fabrique_tirage():
        """Modele qui tire un nombre au hasard entre 0 et 125."""
        return TirageUniforme()

    def fabrique_ridge():
        """Regression lineaire regularisee sur les memes variables."""
        return Ridge()

    fabriques = {}
    fabriques["moyenne"] = fabrique_moyenne
    fabriques["mediane"] = fabrique_mediane
    fabriques["plafond"] = fabrique_plafond
    fabriques["tirage"] = fabrique_tirage
    fabriques["ridge"] = fabrique_ridge
    if nom not in fabriques:
        raise ValueError(f"Reference inconnue : {nom!r} (possibles : {sorted(fabriques)}).")
    return fabriques[nom]


# ---------------------------------------------------------------------------------------------------
# Etape A : choix de W et des familles de variables (validation croisee, train seulement)
# ---------------------------------------------------------------------------------------------------

def evaluer_variante(cache, tableaux, capteurs, fenetre, familles, y, groups, plis):
    """
    Evalue en validation croisee XGBoost (reglages finaux) sur une variante de variables, sans refaire un calcul deja fait.

    Parameters
    ----------
    cache : dict
        Resultats deja calcules, cle (fenetre, familles triees) ; complete ici.
    tableaux : dict
        fenetre -> DataFrame des quatre familles de variables (toutes les lignes du train).
    capteurs : list de str
        Les capteurs gardes du sous-jeu.
    fenetre : int
        W de la variante.
    familles : list de str
        Familles facultatives de la variante.
    y, groups : pandas.Series
        La RUL plafonnee et le numero de moteur de chaque ligne.
    plis : list de (numpy.ndarray, numpy.ndarray)
        Les plis de `calculer_plis`, les memes pour toutes les variantes.

    Returns
    -------
    dict
        "fenetre", "familles", "nb_variables", "rmse_moyen", "rmse_ecart_type", "nasa_moyen", "surestimes_moyen",
        "rmse_entrainement_moyen", "rmse_validation_par_pli", "rmse_entrainement_par_pli",
        "rmse_par_moteur" (numpy.ndarray, ordre des moteurs croissant).
    """
    cle = (int(fenetre), tuple(sorted(familles)))
    if cle in cache:
        return cache[cle]
    colonnes = so.colonnes_variables(capteurs, fenetre, familles)
    fabrique = construire_fabrique_depuis_config(so.configuration_sans_origine("xgboost_sans_origine"))
    resultats = ajuster_par_pli(fabrique, tableaux[fenetre][colonnes], y, groups, plis)
    par_moteur = erreurs_par_moteur(y, resultats["predictions_oof"], groups)

    fiche = {}
    fiche["fenetre"] = int(fenetre)
    fiche["familles"] = list(familles)
    fiche["nb_variables"] = int(len(colonnes))
    fiche["rmse_moyen"] = float(np.mean(resultats["rmse_validation"]))
    fiche["rmse_ecart_type"] = float(np.std(resultats["rmse_validation"]))
    fiche["nasa_moyen"] = float(np.mean(resultats["nasa_validation"]))
    fiche["surestimes_moyen"] = float(np.mean(resultats["surestimes_validation"]))
    fiche["rmse_entrainement_moyen"] = float(np.mean(resultats["rmse_entrainement"]))
    fiche["rmse_validation_par_pli"] = list(resultats["rmse_validation"])
    fiche["rmse_entrainement_par_pli"] = list(resultats["rmse_entrainement"])
    fiche["rmse_par_moteur"] = par_moteur["rmse"].to_numpy(dtype=float)
    cache[cle] = fiche
    return fiche


def comparer_candidat(candidat, reference):
    """
    Applique la regle de decision : le candidat bat-il la reference (gain >= 0,3 cycle ET Wilcoxon p < 0,05) ?

    Parameters
    ----------
    candidat, reference : dict
        Deux resultats de `evaluer_variante`.

    Returns
    -------
    dict
        "gain_rmse" (RMSE reference - RMSE candidat, positif = candidat meilleur), "p_wilcoxon",
        "difference_moyenne_par_moteur" (candidat - reference), "retenu" (bool).
    """
    gain = reference["rmse_moyen"] - candidat["rmse_moyen"]
    test = comparer_apparie(candidat["rmse_par_moteur"], reference["rmse_par_moteur"])
    comparaison = {}
    comparaison["gain_rmse"] = float(gain)
    comparaison["p_wilcoxon"] = test["p_valeur_wilcoxon"]
    comparaison["difference_moyenne_par_moteur"] = test["difference_moyenne"]
    comparaison["retenu"] = bool(
        gain >= SEUIL_BAISSE_RMSE_CV and test["p_valeur_wilcoxon"] < SEUIL_P_VALEUR and test["difference_moyenne"] < 0
    )
    return comparaison


def ligne_ablation(sous_jeu, etape, variante, fiche, comparaison, reference):
    """
    Une ligne du tableau d'ablation (CSV) : la variante, ses chiffres de validation, sa comparaison et la decision.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    etape : str
        "fenetre" ou "familles".
    variante : str
        Texte lisible de la variante (ex. "W=20, familles=moyenne+pente").
    fiche : dict
        Resultat de `evaluer_variante`.
    comparaison : dict ou None
        Resultat de `comparer_candidat` (None pour la variante de depart).
    reference : str
        Texte de la variante a laquelle elle est comparee ("" pour la variante de depart).

    Returns
    -------
    dict
        Une ligne du tableau.
    """
    ligne = {}
    ligne["sous_jeu"] = sous_jeu
    ligne["etape"] = etape
    ligne["variante"] = variante
    ligne["comparee_a"] = reference
    ligne["nb_variables"] = fiche["nb_variables"]
    ligne["rmse_cv_moyen"] = fiche["rmse_moyen"]
    ligne["rmse_cv_ecart_type"] = fiche["rmse_ecart_type"]
    ligne["score_nasa_cv_moyen"] = fiche["nasa_moyen"]
    ligne["surestimes_cv_moyen"] = fiche["surestimes_moyen"]
    if comparaison is None:
        ligne["gain_rmse"] = np.nan
        ligne["p_wilcoxon"] = np.nan
        ligne["retenu"] = ""
    else:
        ligne["gain_rmse"] = comparaison["gain_rmse"]
        ligne["p_wilcoxon"] = comparaison["p_wilcoxon"]
        ligne["retenu"] = "non"
        if comparaison["retenu"]:
            ligne["retenu"] = "oui"
    return ligne


def ligne_courbe_validation(sous_jeu, fiche):
    """
    Une ligne de la courbe de validation sur W : l'erreur d'entrainement et de validation d'une taille de fenetre.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    fiche : dict
        Resultat de `evaluer_variante` (variante a quatre familles).

    Returns
    -------
    dict
        "sous_jeu", "fenetre", "nb_variables", RMSE d'entrainement et de validation (moyenne, ecart-type de validation),
        "rapport" (validation / entrainement) et les RMSE de chaque pli.
    """
    ligne = {}
    ligne["sous_jeu"] = sous_jeu
    ligne["fenetre"] = fiche["fenetre"]
    ligne["nb_variables"] = fiche["nb_variables"]
    ligne["rmse_entrainement_moyen"] = fiche["rmse_entrainement_moyen"]
    ligne["rmse_validation_moyen"] = fiche["rmse_moyen"]
    ligne["rmse_validation_ecart_type"] = fiche["rmse_ecart_type"]
    ligne["rapport_validation_sur_entrainement"] = fiche["rmse_moyen"] / fiche["rmse_entrainement_moyen"]
    for pli in range(len(fiche["rmse_validation_par_pli"])):
        ligne[f"rmse_validation_pli{pli}"] = fiche["rmse_validation_par_pli"][pli]
        ligne[f"rmse_entrainement_pli{pli}"] = fiche["rmse_entrainement_par_pli"][pli]
    return ligne


def texte_variante(fenetre, familles):
    """
    Texte lisible d'une variante : « W=20, derniere + moyenne + pente ».

    Parameters
    ----------
    fenetre : int
        W.
    familles : list de str
        Familles facultatives.

    Returns
    -------
    str
        Le texte.
    """
    texte = f"W={fenetre}, derniere"
    for famille in so.FAMILLES_FACULTATIVES:  # ordre canonique
        if famille in familles:
            texte = texte + " + " + famille
    return texte


def etape_choix(sous_jeu, tableaux, capteurs, y, groups, plis):
    """
    Etape A : choisit W puis les familles de variables par la regle de decision, en validation croisee seulement.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu (pour les lignes du tableau).
    tableaux : dict
        fenetre -> DataFrame des quatre familles de variables du train.
    capteurs : list de str
        Les capteurs gardes du sous-jeu.
    y, groups : pandas.Series
        La RUL plafonnee et le numero de moteur.
    plis : list
        Les plis de validation croisee.

    Returns
    -------
    (int, list de str, list de dict, list de dict)
        W retenu, familles retenues, lignes du tableau d'ablation, lignes de la courbe de validation sur W (une par W
        de la grille, avec les quatre familles : RMSE d'entrainement et de validation, pli par pli et en moyenne).
    """
    cache = {}
    lignes = []
    courbe = []
    toutes = list(so.FAMILLES_FACULTATIVES)

    # --- choix de W, avec les quatre familles ---
    fenetre_courante = so.FENETRES_CANDIDATES[0]
    fiche_courante = evaluer_variante(cache, tableaux, capteurs, fenetre_courante, toutes, y, groups, plis)
    lignes.append(ligne_ablation(sous_jeu, "fenetre", texte_variante(fenetre_courante, toutes), fiche_courante, None, ""))
    courbe.append(ligne_courbe_validation(sous_jeu, fiche_courante))
    for candidate in so.FENETRES_CANDIDATES[1:]:
        fiche = evaluer_variante(cache, tableaux, capteurs, candidate, toutes, y, groups, plis)
        courbe.append(ligne_courbe_validation(sous_jeu, fiche))
        comparaison = comparer_candidat(fiche, fiche_courante)
        lignes.append(ligne_ablation(sous_jeu, "fenetre", texte_variante(candidate, toutes), fiche, comparaison,
                                     texte_variante(fenetre_courante, toutes)))
        afficher(f"    W={candidate} contre W={fenetre_courante} : gain {comparaison['gain_rmse']:+.3f}, "
                 f"p={comparaison['p_wilcoxon']:.3g}, retenu={comparaison['retenu']}")
        if comparaison["retenu"]:
            fenetre_courante = candidate
            fiche_courante = fiche

    # --- choix des familles, a W fixe : on part de la derniere valeur lissee seule, on ajoute une famille a la fois ---
    familles = []
    reference = evaluer_variante(cache, tableaux, capteurs, fenetre_courante, familles, y, groups, plis)
    lignes.append(ligne_ablation(sous_jeu, "familles", texte_variante(fenetre_courante, familles), reference, None, ""))
    restantes = list(toutes)
    while len(restantes) > 0:
        meilleure = None
        meilleure_fiche = None
        meilleure_comparaison = None
        for famille in restantes:
            essai = familles + [famille]
            fiche = evaluer_variante(cache, tableaux, capteurs, fenetre_courante, essai, y, groups, plis)
            comparaison = comparer_candidat(fiche, reference)
            lignes.append(ligne_ablation(sous_jeu, "familles", texte_variante(fenetre_courante, essai), fiche,
                                         comparaison, texte_variante(fenetre_courante, familles)))
            afficher(f"    + {famille} : gain {comparaison['gain_rmse']:+.3f}, p={comparaison['p_wilcoxon']:.3g}, "
                     f"retenu={comparaison['retenu']}")
            if comparaison["retenu"] and (meilleure is None or comparaison["gain_rmse"] > meilleure_comparaison["gain_rmse"]):
                meilleure = famille
                meilleure_fiche = fiche
                meilleure_comparaison = comparaison
        if meilleure is None:
            break  # aucune famille ne satisfait la regle : on s'arrete
        familles.append(meilleure)
        restantes.remove(meilleure)
        reference = meilleure_fiche
    return int(fenetre_courante), familles, lignes, courbe


# ---------------------------------------------------------------------------------------------------
# Etape A' : recherche Optuna des hyperparametres (validation croisee seulement)
# ---------------------------------------------------------------------------------------------------

def suggerer_hyperparametres(essai, modele):
    """
    Tire les hyperparametres d'UN essai Optuna dans l'espace de recherche du modele.

    Les reglages finaux du projet (src/config_modele.py) sont a l'interieur de ces espaces : la reference fait partie de la recherche.

    Parameters
    ----------
    essai : optuna.trial.Trial
        L'essai en cours.
    modele : str
        "xgboost_sans_origine" ou "lightgbm_sans_origine".

    Returns
    -------
    dict
        Les hyperparametres tires (a donner a `so.configuration_sans_origine`).
    """
    hyperparametres = {}
    espace = ESPACE_OPTUNA["lightgbm_sans_origine"]
    if modele == "xgboost_sans_origine":
        espace = ESPACE_OPTUNA["xgboost_sans_origine"]
    for nom, genre, bas, haut, echelle_log in espace:
        if genre == "int":
            hyperparametres[nom] = essai.suggest_int(nom, bas, haut)
        else:
            hyperparametres[nom] = essai.suggest_float(nom, bas, haut, log=echelle_log)
    return hyperparametres


def hyperparametres_de_reference(modele):
    """
    Les hyperparametres FINAUX du projet, limites aux cles de l'espace de recherche (premier essai d'Optuna).

    Parameters
    ----------
    modele : str
        "xgboost_sans_origine" ou "lightgbm_sans_origine".

    Returns
    -------
    dict
        Les valeurs de src/config_modele.py pour les cles recherchees.
    """
    cles_xgboost = ["max_depth", "learning_rate", "n_estimators", "subsample", "colsample_bytree", "min_child_weight", "reg_lambda"]
    cles_lightgbm = ["num_leaves", "learning_rate", "n_estimators", "min_child_samples", "subsample", "colsample_bytree", "reg_lambda"]
    cles = cles_lightgbm
    if modele == "xgboost_sans_origine":
        cles = cles_xgboost
    reglages = so.configuration_sans_origine(modele)["hyperparametres"]
    reference = {}
    for cle in cles:
        reference[cle] = reglages[cle]
    return reference


def etape_optuna_sans_origine(sous_jeu, modele, X, y, groups, plis, nb_essais):
    """
    Cherche de meilleurs hyperparametres par Optuna (TPE, graine fixee) en validation croisee, et applique la regle d'adoption.

    Le premier essai est celui des reglages finaux du projet. Adoption (REGLE_OPTUNA, ecrite avant la mesure) : gain de
    RMSE moyen >= 0,3 ET Wilcoxon apparie par moteur p < 0,05, par `comparer_candidat`. Le test officiel n'est jamais lu.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    modele : str
        "xgboost_sans_origine" ou "lightgbm_sans_origine".
    X, y, groups : pandas.DataFrame, pandas.Series, pandas.Series
        Les variables retenues (W et familles choisis a l'etape A), la RUL plafonnee, les moteurs.
    plis : list
        Les plis de validation croisee (les memes que tout le reste).
    nb_essais : int
        Nombre d'essais (reference comprise).

    Returns
    -------
    dict
        "sous_jeu", "modele", "nb_essais", "graine", "rmse_reference", "rmse_meilleur", "gain_rmse", "p_wilcoxon", "adopte",
        "hyperparametres_adoptes" (dict ou None), "meilleur_essai", "essais" (une ligne par essai), "duree_s".
    """
    debut = time.perf_counter()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    predictions_par_essai = {}
    essais = []

    def objectif_optuna_sans_origine(essai):
        """Erreur (RMSE moyen de validation croisee) de l'essai en cours : la fonction que minimise Optuna."""
        hyperparametres = suggerer_hyperparametres(essai, modele)
        fabrique = construire_fabrique_depuis_config(so.configuration_sans_origine(modele, hyperparametres))
        resultats = evaluer_en_validation_croisee(fabrique, X, y, groups, plis)
        predictions_par_essai[essai.number] = resultats["predictions_oof"]
        ligne = {"sous_jeu": sous_jeu, "modele": modele, "essai": int(essai.number),
                 "rmse_cv_moyen": resultats["rmse_moyen"], "rmse_cv_ecart_type": resultats["rmse_ecart_type"],
                 "score_nasa_cv_moyen": resultats["nasa_moyen"], "surestimes_cv_moyen": resultats["surestimes_moyen"],
                 "hyperparametres": json.dumps(convertir_en_types_python(hyperparametres), sort_keys=True)}
        essais.append(ligne)
        return resultats["rmse_moyen"]

    etude = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=GRAINE_OPTUNA))
    etude.enqueue_trial(hyperparametres_de_reference(modele))  # essai 0 : les reglages finaux du projet
    etude.optimize(objectif_optuna_sans_origine, n_trials=int(nb_essais))

    meilleur = etude.best_trial
    reference = {"rmse_moyen": essais[0]["rmse_cv_moyen"]}
    reference["rmse_par_moteur"] = erreurs_par_moteur(y, predictions_par_essai[0], groups)["rmse"].to_numpy(dtype=float)
    resultat = {}
    resultat["sous_jeu"] = sous_jeu
    resultat["modele"] = modele
    resultat["nb_essais"] = int(nb_essais)
    resultat["graine"] = GRAINE_OPTUNA
    resultat["rmse_reference"] = float(reference["rmse_moyen"])
    resultat["rmse_meilleur"] = float(meilleur.value)
    resultat["meilleur_essai"] = int(meilleur.number)
    resultat["adopte"] = False
    resultat["hyperparametres_adoptes"] = None
    resultat["gain_rmse"] = float(reference["rmse_moyen"] - meilleur.value)
    resultat["p_wilcoxon"] = float("nan")
    resultat["meilleurs_hyperparametres"] = convertir_en_types_python(dict(meilleur.params))
    if meilleur.number != 0:  # sinon le meilleur essai est la reference : rien a comparer
        candidat = {"rmse_moyen": float(meilleur.value)}
        candidat["rmse_par_moteur"] = erreurs_par_moteur(y, predictions_par_essai[meilleur.number], groups)["rmse"].to_numpy(dtype=float)
        comparaison = comparer_candidat(candidat, reference)
        resultat["p_wilcoxon"] = float(comparaison["p_wilcoxon"])
        resultat["adopte"] = bool(comparaison["retenu"])
        if resultat["adopte"]:
            resultat["hyperparametres_adoptes"] = convertir_en_types_python(dict(meilleur.params))
    resultat["essais"] = essais
    resultat["duree_s"] = float(time.perf_counter() - debut)
    return resultat


# ---------------------------------------------------------------------------------------------------
# Courbe d'apprentissage (erreur selon le nombre de moteurs d'entrainement)
# ---------------------------------------------------------------------------------------------------

def etape_courbe_apprentissage_sans_origine(sous_jeu, modele, X, y, groups, plis, hyperparametres):
    """
    Courbe d'apprentissage du protocole (section 5) : erreur d'entrainement et de validation selon la part de moteurs d'entrainement.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    modele : str
        Le modele mesure (XGBoost ou LightGBM).
    X, y, groups : pandas.DataFrame, pandas.Series, pandas.Series
        Les variables retenues, la RUL plafonnee, les moteurs.
    plis : list
        Les plis de validation croisee ; la validation est toujours celle du pli.
    hyperparametres : dict ou None
        Hyperparametres adoptes (None : ceux du projet).

    Returns
    -------
    dict
        "lignes" (une par pli, taille et tirage), "resume" (une ligne par taille : moyennes), "baisse_derniere_etape"
        (RMSE de validation a 3/4 moins RMSE a 100 %), "plus_de_moteurs_aideraient" (bool, REGLE_COURBE_APPRENTISSAGE).
    """
    fabrique = construire_fabrique_depuis_config(so.configuration_sans_origine(modele, hyperparametres))
    vrais = np.asarray(y, dtype=float)
    groupes = np.asarray(groups)
    lignes = []
    for numero_pli in range(len(plis)):
        idx_train, idx_val = plis[numero_pli]
        moteurs_train = np.unique(groupes[idx_train])
        X_val = X.iloc[idx_val]
        for rang_fraction in range(len(FRACTIONS_COURBE_APPRENTISSAGE)):
            fraction = FRACTIONS_COURBE_APPRENTISSAGE[rang_fraction]
            nb_tirages = NB_TIRAGES_COURBE
            if fraction >= 1.0:
                nb_tirages = 1
            for tirage in range(nb_tirages):
                nb_moteurs = int(round(fraction * len(moteurs_train)))
                choisis = moteurs_train
                if fraction < 1.0:
                    generateur = np.random.default_rng([GRAINE_COURBE, numero_pli, rang_fraction, tirage])
                    choisis = generateur.choice(moteurs_train, size=nb_moteurs, replace=False)
                lignes_train = idx_train[np.isin(groupes[idx_train], choisis)]
                estimateur = fabrique()
                estimateur.fit(X.iloc[lignes_train], vrais[lignes_train])
                predits_val = np.clip(np.asarray(estimateur.predict(X_val), dtype=float), 0.0, None)
                predits_tr = np.clip(np.asarray(estimateur.predict(X.iloc[lignes_train]), dtype=float), 0.0, None)
                ligne = {}
                ligne["sous_jeu"] = sous_jeu
                ligne["modele"] = modele
                ligne["pli"] = int(numero_pli)
                ligne["fraction"] = float(fraction)
                ligne["tirage"] = int(tirage)
                ligne["nb_moteurs_entrainement"] = int(len(choisis))
                ligne["rmse_entrainement"] = rmse(vrais[lignes_train], predits_tr)
                ligne["rmse_validation"] = rmse(vrais[idx_val], predits_val)
                lignes.append(ligne)
    tableau = pd.DataFrame(lignes)
    resume = []
    for fraction in FRACTIONS_COURBE_APPRENTISSAGE:
        extrait = tableau[tableau["fraction"] == fraction]
        fiche = {"sous_jeu": sous_jeu, "modele": modele, "fraction": float(fraction)}
        fiche["nb_moteurs_entrainement_moyen"] = float(extrait["nb_moteurs_entrainement"].mean())
        fiche["rmse_entrainement_moyen"] = float(extrait["rmse_entrainement"].mean())
        fiche["rmse_validation_moyen"] = float(extrait["rmse_validation"].mean())
        resume.append(fiche)
    rmse_trois_quarts = resume[len(resume) - 2]["rmse_validation_moyen"]
    rmse_total = resume[len(resume) - 1]["rmse_validation_moyen"]
    sortie = {}
    sortie["lignes"] = lignes
    sortie["resume"] = resume
    sortie["baisse_derniere_etape"] = float(rmse_trois_quarts - rmse_total)
    sortie["plus_de_moteurs_aideraient"] = bool(rmse_trois_quarts - rmse_total >= SEUIL_BAISSE_RMSE_CV)
    return sortie


# ---------------------------------------------------------------------------------------------------
# Suivi court : mesure en validation croisee (NB_VOLS_MIN_FIABLE) puis balayage du test (une fois, apres)
# ---------------------------------------------------------------------------------------------------

def compter_alertes(vrais, predits):
    """
    Positifs (RUL vraie <= seuil d'alerte), alertes manquees, fausses alertes et rappel d'un jeu de predictions.

    Parameters
    ----------
    vrais, predits : array-like
        RUL vraie et RUL predite (meme ordre). Le seuil est SEUIL_ALERTE_DEFAUT (30 cycles) pour les deux.

    Returns
    -------
    dict
        "nb_positifs", "alertes_manquees", "fausses_alertes", "rappel" (NaN sans positif).
    """
    vrais = np.asarray(vrais, dtype=float)
    predits = np.asarray(predits, dtype=float)
    positifs = vrais <= SEUIL_ALERTE_DEFAUT
    alertes = predits <= SEUIL_ALERTE_DEFAUT
    fiche = {}
    fiche["nb_positifs"] = int(np.sum(positifs))
    fiche["alertes_manquees"] = int(np.sum(positifs & ~alertes))
    fiche["fausses_alertes"] = int(np.sum(~positifs & alertes))
    fiche["rappel"] = float("nan")
    if fiche["nb_positifs"] > 0:
        fiche["rappel"] = float(1.0 - fiche["alertes_manquees"] / fiche["nb_positifs"])
    return fiche


def etape_suivi_court_validation_sans_origine(sous_jeu, contexte, fenetre, familles, modeles_par_pli, oofs, plis, y, groups):
    """
    Mesure, en validation croisee, ce que vaut une estimation quand on ne garde que les L derniers vols observes.

    Pour chaque pli, chaque moteur de VALIDATION, chaque L de `so.VOLS_CANDIDATS` et chaque cycle t >= L, on predit
    avec le modele du pli (qui n'a jamais vu ce moteur) a partir des seuls vols t - L + 1 a t ; on compare a la
    prediction hors pli de la fenetre complete sur les MEMES lignes. La regle `so.choisir_nb_vols_min` (ecrite avant)
    donne, avec XGBoost, le L minimal du sous-jeu. Le test officiel n'est pas lu.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    contexte : dict
        Le contexte d'entrainement (preparation apprise sur le train).
    fenetre : int
        W retenu.
    familles : list de str
        Familles retenues.
    modeles_par_pli : dict
        modele -> liste des modeles entraines, un par pli (de `ajuster_par_pli`).
    oofs : dict
        modele -> predictions hors pli de la fenetre complete (>= 0), une par ligne du train.
    plis : list
        Les plis de validation croisee.
    y, groups : pandas.Series
        La RUL plafonnee et le moteur de chaque ligne.

    Returns
    -------
    dict
        "lignes" (une par modele et par L), "nb_vols_min" (int ou None, XGBoost), "nb_lignes_par_vols".
    """
    brut = charger_sous_jeu(sous_jeu, "train").reset_index(drop=True)
    if len(brut) != len(y):
        raise RuntimeError(f"{sous_jeu} : {len(brut)} lignes brutes pour {len(y)} cibles, alignement impossible")
    normalisees = so.normaliser_sans_lissage(contexte, brut)
    capteurs = contexte["capteurs"]
    colonnes = so.colonnes_variables(capteurs, fenetre, familles)
    vrais = np.asarray(y, dtype=float)
    groupes = np.asarray(groups)

    # accumulateurs : par L, les lignes (positions dans le train) et, par modele, les predictions coupees
    lignes_par_vols = {}
    predictions_par_vols = {}
    for nb_vols in so.VOLS_CANDIDATS:
        lignes_par_vols[nb_vols] = []
        predictions_par_vols[nb_vols] = {}
        for modele in so.MODELES_SANS_ORIGINE:
            predictions_par_vols[nb_vols][modele] = []
    for numero_pli in range(len(plis)):
        idx_val = plis[numero_pli][1]
        moteurs_val = np.unique(groupes[idx_val])
        for nb_vols in so.VOLS_CANDIDATS:
            blocs = []
            positions_globales = []
            for moteur in moteurs_val:
                lignes_moteur = np.flatnonzero(groupes == moteur)
                if len(lignes_moteur) < nb_vols:
                    continue
                positions, variables = so.variables_apres_coupe(normalisees.iloc[lignes_moteur], capteurs, fenetre, nb_vols)
                blocs.append(variables[colonnes])
                positions_globales.append(lignes_moteur[positions])
            if len(blocs) == 0:
                continue
            variables_pli = pd.concat(blocs, ignore_index=True)
            lignes_pli = np.concatenate(positions_globales)
            lignes_par_vols[nb_vols].append(lignes_pli)
            for modele in so.MODELES_SANS_ORIGINE:
                predits = np.asarray(modeles_par_pli[modele][numero_pli].predict(variables_pli), dtype=float)
                predictions_par_vols[nb_vols][modele].append(np.clip(predits, 0.0, None))

    lignes = []
    ligne_pour_regle = []
    nb_lignes = {}
    for nb_vols in so.VOLS_CANDIDATS:
        if len(lignes_par_vols[nb_vols]) == 0:
            continue
        rangees = np.concatenate(lignes_par_vols[nb_vols])
        nb_lignes[nb_vols] = int(len(rangees))
        for modele in so.MODELES_SANS_ORIGINE:
            coupees = np.concatenate(predictions_par_vols[nb_vols][modele])
            completes = oofs[modele][rangees]
            vrais_l = vrais[rangees]
            alertes_coupees = compter_alertes(vrais_l, coupees)
            alertes_completes = compter_alertes(vrais_l, completes)
            fiche = {}
            fiche["sous_jeu"] = sous_jeu
            fiche["modele"] = modele
            fiche["nb_vols"] = int(nb_vols)
            fiche["n_lignes"] = int(len(rangees))
            fiche["nb_positifs"] = alertes_coupees["nb_positifs"]
            fiche["rmse"] = rmse(vrais_l, coupees)
            fiche["rmse_complet"] = rmse(vrais_l, completes)
            fiche["biais"] = float(np.mean(coupees - vrais_l))
            fiche["biais_complet"] = float(np.mean(completes - vrais_l))
            fiche["rappel"] = alertes_coupees["rappel"]
            fiche["rappel_complet"] = alertes_completes["rappel"]
            fiche["alertes_manquees"] = alertes_coupees["alertes_manquees"]
            fiche["alertes_manquees_complet"] = alertes_completes["alertes_manquees"]
            fiche["fausses_alertes"] = alertes_coupees["fausses_alertes"]
            fiche["fausses_alertes_complet"] = alertes_completes["fausses_alertes"]
            fiche["conditions_regle_satisfaites"] = bool(so.condition_fiable(fiche))
            lignes.append(fiche)
            if modele == "xgboost_sans_origine":
                ligne_pour_regle.append(fiche)
    resultat = {}
    resultat["lignes"] = lignes
    resultat["nb_vols_min"] = so.choisir_nb_vols_min(ligne_pour_regle)
    resultat["nb_lignes_par_vols"] = nb_lignes
    return resultat


def etape_suivi_court_test_sans_origine(sous_jeu, dossier_modeles):
    """
    Balayage du suivi court sur le test officiel : chaque moteur de test, ramene a ses L derniers vols observes. A LIRE UNE FOIS.

    Cette mesure n'est jamais utilisee pour choisir : NB_VOLS_MIN_FIABLE vient de la validation croisee et est deja
    ecrit dans src/sans_origine.py. Chaque moteur de test qui a au moins L vols est predit par `so.predire_sans_origine`
    (le chemin du produit) sur ses L derniers vols ; le meme moteur est aussi predit avec tout son suivi (reference).
    RMSE contre la RUL vraie NON plafonnee du fichier de verite.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    dossier_modeles : str
        Dossier des artefacts.

    Returns
    -------
    dict
        "brut" (DataFrame : une ligne par moteur, L et modele), "resume" (list de dict : une ligne par L et modele).
    """
    modeles = so.charger_modeles_sans_origine(sous_jeu, dossier_modeles)
    if len(modeles["modeles"]) != len(so.MODELES_SANS_ORIGINE):
        raise RuntimeError(f"{sous_jeu} : modeles indisponibles {modeles['indisponibles']}")
    lignes_brutes = []
    for moteur in inf.lister_moteurs_test(sous_jeu):
        donnees = inf.mesures_moteur_test(sous_jeu, moteur)
        mesures = donnees["mesures"]
        tailles = [0]  # 0 = tout le suivi (reference)
        for nb_vols in so.VOLS_CANDIDATS:
            if len(mesures) >= nb_vols:
                tailles.append(nb_vols)
        for nb_vols in tailles:
            observees = mesures
            if nb_vols > 0:
                observees = mesures.iloc[len(mesures) - nb_vols:].reset_index(drop=True)
            resultat = so.predire_sans_origine(observees, sous_jeu, modeles)
            for modele in so.MODELES_SANS_ORIGINE:
                ligne = {}
                ligne["sous_jeu"] = sous_jeu
                ligne["moteur"] = int(moteur)
                ligne["nb_vols_demandes"] = int(nb_vols)
                ligne["nb_vols_recus"] = int(resultat["nb_cycles_recus"])
                ligne["modele"] = modele
                ligne["rul_vraie"] = float(donnees["rul_finale"])
                ligne["rul_predite"] = float(resultat["predictions"][modele])
                ligne["alerte"] = bool(resultat["alertes"][modele])
                ligne["fiable"] = bool(resultat["fiabilite"]["fiable"])
                ligne["nb_vols_min_fiable"] = int(resultat["fiabilite"]["nb_vols_min"])
                lignes_brutes.append(ligne)
    brut = pd.DataFrame(lignes_brutes)

    resume = []
    for modele in so.MODELES_SANS_ORIGINE:
        du_modele = brut[brut["modele"] == modele]
        for nb_vols in so.VOLS_CANDIDATS:
            extrait = du_modele[du_modele["nb_vols_demandes"] == nb_vols]
            if len(extrait) == 0:
                continue
            complet = du_modele[(du_modele["nb_vols_demandes"] == 0) & (du_modele["moteur"].isin(extrait["moteur"]))]
            complet = complet.set_index("moteur").loc[extrait["moteur"].to_numpy()]
            vrais = extrait["rul_vraie"].to_numpy()
            predits = extrait["rul_predite"].to_numpy()
            alertes_coupees = compter_alertes(vrais, predits)
            alertes_completes = compter_alertes(vrais, complet["rul_predite"].to_numpy())
            fiche = {}
            fiche["sous_jeu"] = sous_jeu
            fiche["modele"] = modele
            fiche["nb_vols"] = int(nb_vols)
            fiche["nb_moteurs"] = int(len(extrait))
            fiche["fiable_selon_la_constante"] = bool(nb_vols >= so.NB_VOLS_MIN_FIABLE)
            fiche["rmse"] = rmse(vrais, predits)
            fiche["rmse_complet_memes_moteurs"] = rmse(vrais, complet["rul_predite"].to_numpy())
            fiche["mae"] = mae(vrais, predits)
            fiche["biais"] = float(np.mean(predits - vrais))
            fiche["nb_positifs"] = alertes_coupees["nb_positifs"]
            fiche["alertes_manquees"] = alertes_coupees["alertes_manquees"]
            fiche["alertes_manquees_complet"] = alertes_completes["alertes_manquees"]
            fiche["rappel"] = alertes_coupees["rappel"]
            fiche["rappel_complet"] = alertes_completes["rappel"]
            fiche["fausses_alertes"] = alertes_coupees["fausses_alertes"]
            resume.append(fiche)
    return {"brut": brut, "resume": resume}


# ---------------------------------------------------------------------------------------------------
# Etapes B et C : validation croisee finale, diagnostic, entrainement final, ecriture
# ---------------------------------------------------------------------------------------------------

def resume_cv(sous_jeu, nom, resultats_cv, y, plis, colonne_famille):
    """
    Une ligne de synthese de validation croisee : moyenne et ecart-type entre plis, plus les metriques sur tous les hors-pli.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    nom : str
        Le nom du modele ou de la reference.
    resultats_cv : dict
        Le resultat de `evaluer_en_validation_croisee`.
    y : pandas.Series
        La RUL plafonnee (ordre de X).
    plis : list
        Les plis utilises.
    colonne_famille : str
        "modele" ou "reference" (texte de la colonne « famille »).

    Returns
    -------
    dict
        Une ligne : metriques de regression par pli (moyenne et ecart-type), alertes et surestimes hors pli.
    """
    oof = np.clip(resultats_cv["predictions_oof"], 0.0, None)
    par_pli = metriques_regression_par_pli(y, oof, plis)
    ligne = {"sous_jeu": sous_jeu, "modele": nom, "famille": colonne_famille}
    resume = resumer_plis(par_pli)
    for cle in ["rmse", "mae", "r2", "erreur_absolue_mediane", "erreur_max", "biais", "nasa_somme", "nasa_moyen",
                "surestimes", "mape"]:
        ligne[cle + "_cv_moyenne"] = resume[cle + "_moyenne"]
        ligne[cle + "_cv_ecart_type"] = resume[cle + "_ecart_type"]
    ligne["alertes_manquees_hors_pli"] = alertes_manquees(y, oof, seuil_alerte=SEUIL_ALERTE_DEFAUT)
    ligne["fausses_alertes_hors_pli"] = fausses_alertes(y, oof, seuil_alerte=SEUIL_ALERTE_DEFAUT)
    ligne["rmse_hors_pli_total"] = rmse(y, oof)
    return ligne


def etape_modeles(sous_jeu, contexte, tableaux, fenetre, familles, plis, dossier_modeles, hyperparametres=None):
    """
    Etapes B et C pour un sous-jeu : validation croisee finale, references, diagnostic, intervalle, entrainement, ecriture.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    contexte : dict
        Le contexte d'entrainement (`so.preparer_contexte_sans_origine`).
    tableaux : dict
        fenetre -> DataFrame des quatre familles de variables du train.
    fenetre : int
        W retenu a l'etape A.
    familles : list de str
        Familles retenues a l'etape A.
    plis : list
        Les plis de validation croisee.
    dossier_modeles : str
        Dossier ou ecrire les artefacts.
    hyperparametres : dict ou None, optionnel
        modele -> hyperparametres adoptes par la regle d'Optuna (absent ou None : reglages finaux du projet).

    Returns
    -------
    dict
        "cv" (lignes de synthese, modeles et references), "tranches" (erreur par tranche hors pli), "classification"
        (alerte hors pli), "seuils" (seuil d'alerte choisi en validation), "diagnostic" (entrainement contre validation,
        global), "diagnostic_par_pli", "intervalles", "oof" (modele -> predictions hors pli >= 0), "modeles_par_pli"
        (modele -> modeles entraines, un par pli), "fichiers" (chemins relatifs et tailles), "importance_gain" (gain natif
        de chaque variable du modele final), "duree_s".
    """
    debut = time.perf_counter()
    if hyperparametres is None:
        hyperparametres = {}
    y = contexte["y"]
    groups = contexte["groups"]
    capteurs = contexte["capteurs"]
    colonnes = so.colonnes_variables(capteurs, fenetre, familles)
    X = tableaux[fenetre][colonnes]

    sortie = {"cv": [], "tranches": [], "classification": [], "seuils": [], "diagnostic": [], "diagnostic_par_pli": [],
              "intervalles": {}, "oof": {}, "modeles_par_pli": {}, "fichiers": [], "importance_gain": []}

    # --- references du protocole (section 2), memes plis ---
    for nom in ["moyenne", "mediane", "plafond", "tirage", "ridge"]:
        resultats = evaluer_en_validation_croisee(fabrique_reference(nom), X, y, groups, plis)
        sortie["cv"].append(resume_cv(sous_jeu, "reference_" + nom, resultats, y, plis, "reference"))

    # --- les deux modeles ---
    for modele in so.MODELES_SANS_ORIGINE:
        reglages = hyperparametres.get(modele)
        fabrique = construire_fabrique_depuis_config(so.configuration_sans_origine(modele, reglages))
        suivi = ajuster_par_pli(fabrique, X, y, groups, plis, borner_a_zero=True, garder_modeles=True)
        oof = suivi["predictions_oof"]
        sortie["oof"][modele] = oof
        sortie["modeles_par_pli"][modele] = suivi["modeles"]
        ligne = resume_cv(sous_jeu, modele, {"predictions_oof": oof}, y, plis, "sans_origine")
        sortie["cv"].append(ligne)
        afficher(f"    {modele} : RMSE CV {ligne['rmse_cv_moyenne']:.2f} +- {ligne['rmse_cv_ecart_type']:.2f}")

        # diagnostic sur / sous-apprentissage PLI PAR PLI (regle REGLE_DIAGNOSTIC)
        for pli in range(len(plis)):
            fiche_pli = {}
            fiche_pli["sous_jeu"] = sous_jeu
            fiche_pli["modele"] = modele
            fiche_pli["pli"] = int(pli)
            fiche_pli["nb_moteurs_entrainement"] = suivi["nb_moteurs_entrainement"][pli]
            fiche_pli["nb_moteurs_validation"] = suivi["nb_moteurs_validation"][pli]
            fiche_pli["rmse_entrainement"] = suivi["rmse_entrainement"][pli]
            fiche_pli["rmse_validation"] = suivi["rmse_validation"][pli]
            fiche_pli["mae_entrainement"] = suivi["mae_entrainement"][pli]
            fiche_pli["mae_validation"] = suivi["mae_validation"][pli]
            fiche_pli["r2_entrainement"] = suivi["r2_entrainement"][pli]
            fiche_pli["r2_validation"] = suivi["r2_validation"][pli]
            fiche_pli["rapport_rmse_validation_sur_entrainement"] = suivi["rmse_validation"][pli] / suivi["rmse_entrainement"][pli]
            fiche_pli["diagnostic"] = diagnostiquer(suivi["rmse_entrainement"][pli], suivi["rmse_validation"][pli],
                                                    suivi["r2_entrainement"][pli])
            sortie["diagnostic_par_pli"].append(fiche_pli)

        # erreur par tranche de RUL (vraie plafonnee) hors pli
        tranches = erreurs_par_tranche_rul(y, oof)
        for position in range(len(tranches)):
            fiche = tranches.iloc[position].to_dict()
            fiche["sous_jeu"] = sous_jeu
            fiche["modele"] = modele
            sortie["tranches"].append(fiche)
        # alerte vue comme une classification, a plusieurs horizons (section 4 du protocole, methode 1), puis seuil
        # d'alerte CHOISI EN VALIDATION (rappel minimal 0,95, precision maximale) : calcule et publie, non adopte
        for horizon in HORIZONS_CLASSIFICATION:
            fiche = metriques_classification_alerte(y, oof, horizon=horizon)
            fiche["sous_jeu"] = sous_jeu
            fiche["modele"] = modele
            sortie["classification"].append(fiche)
            choix = choisir_seuil_alerte(y, oof, horizon, rappel_min=so.RAPPEL_MIN_PROTOCOLE)
            choix["sous_jeu"] = sous_jeu
            choix["modele"] = modele
            choix["seuil_du_projet"] = float(horizon)
            choix["rappel_au_seuil_du_projet"] = fiche["rappel"]
            choix["precision_au_seuil_du_projet"] = fiche["precision"]
            sortie["seuils"].append(choix)

        # intervalle calibre par tranche de RUL predite (erreurs hors pli)
        calibration = so.calibrer_intervalle(oof, y)
        sortie["intervalles"][modele] = calibration

        # --- entrainement sur tout le train, diagnostic sur ou sous-apprentissage global, ecriture ---
        estimateur, duree = so.entrainer_estimateur(modele, X, y, reglages)
        predictions_train = np.clip(np.asarray(estimateur.predict(X), dtype=float), 0.0, None)
        metriques_train = metriques_regression(y, predictions_train)
        diagnostic = {}
        diagnostic["sous_jeu"] = sous_jeu
        diagnostic["modele"] = modele
        diagnostic["rmse_entrainement"] = metriques_train["rmse"]
        diagnostic["mae_entrainement"] = metriques_train["mae"]
        diagnostic["r2_entrainement"] = metriques_train["r2"]
        diagnostic["rmse_validation_moyen"] = ligne["rmse_cv_moyenne"]
        diagnostic["mae_validation_moyen"] = ligne["mae_cv_moyenne"]
        diagnostic["r2_validation_moyen"] = ligne["r2_cv_moyenne"]
        diagnostic["rapport_rmse_validation_sur_entrainement"] = ligne["rmse_cv_moyenne"] / metriques_train["rmse"]
        sortie["diagnostic"].append(diagnostic)

        # importance des variables (protocole section 7) : gain natif du modele FINAL (celui qui est ecrit ci-dessous)
        for fiche_gain in lignes_gain_natif(sous_jeu, modele, estimateur, list(X.columns)):
            sortie["importance_gain"].append(fiche_gain)

        resume_artefact = {}
        resume_artefact["rmse_cv_moyen"] = ligne["rmse_cv_moyenne"]
        resume_artefact["rmse_cv_ecart_type"] = ligne["rmse_cv_ecart_type"]
        resume_artefact["nb_plis"] = N_PLIS
        artefact = so.construire_artefact(contexte, modele, fenetre, familles, estimateur, calibration, duree, resume_artefact,
                                          hyperparametres=reglages)
        chemin = so.sauvegarder_artefact(artefact, dossier_modeles)
        fichier = {"sous_jeu": sous_jeu, "modele": modele, "chemin": chemin_relatif_depot(chemin, "models/sans_origine/" + os.path.basename(chemin)),
                   "taille_octets": int(os.path.getsize(chemin))}
        sortie["fichiers"].append(fichier)
        afficher(f"    {modele} ecrit : {fichier['taille_octets'] / 1e6:.2f} Mo")

    sortie["duree_s"] = float(time.perf_counter() - debut)
    return sortie


# ---------------------------------------------------------------------------------------------------
# Etape D : verification du choix automatique du sous-jeu (sans le test)
# ---------------------------------------------------------------------------------------------------

def etape_verification_choix(etats, dossier_modeles):
    """
    Etape D : applique le modele de FD003 aux moteurs d'entrainement de FD001, celui de FD004 a ceux de FD002.

    Ces moteurs n'ont JAMAIS ete vus par ces modeles. La reference est le modele du sous-jeu lui-meme, en validation
    croisee (predictions hors pli, donc lui non plus ne les a pas vus). Le test officiel n'est pas lu.

    Parameters
    ----------
    etats : dict
        sous-jeu -> resultat de `traiter_sous_jeu` (on y lit "y", "oof" et "reference_moyenne").
    dossier_modeles : str
        Dossier des artefacts ecrits a l'etape C.

    Returns
    -------
    list de dict
        Une ligne par (paire, modele, source des predictions).
    """
    lignes = []
    references_ecrites = []  # (cible, modele) dont la reference hors pli est deja dans le tableau (une seule fois)
    for cible, source in PAIRES_VERIFICATION:
        if cible not in etats or source not in etats:
            afficher(f"  verification {source} sur {cible} : ignoree (sous-jeu non traite dans cette execution)")
            continue
        afficher(f"  verification : modeles de {source} sur les moteurs d'entrainement de {cible}")
        brut = charger_sous_jeu(cible, "train")
        modeles_source = so.charger_modeles_sans_origine(source, dossier_modeles)
        y = etats[cible]["y"]
        if len(brut) != len(y):
            raise RuntimeError(f"{cible} : {len(brut)} lignes brutes pour {len(y)} cibles, alignement impossible")
        preparees = appliquer_preparation(modeles_source["contexte"], brut)
        capteurs = modeles_source["contexte"]["capteurs"]

        variables_par_modele = {}
        for modele in so.MODELES_SANS_ORIGINE:
            entree = modeles_source["modeles"][modele]
            variables = so.calculer_variables(preparees, capteurs, entree["fenetre_variables"])
            variables_par_modele[modele] = variables[entree["feature_cols"]]
            predictions = np.clip(np.asarray(entree["objet"].predict(variables_par_modele[modele]), dtype=float), 0.0, None)
            sources = {}
            sources["modele_de_" + source + "_sur_" + cible] = predictions
            sources["modele_de_" + cible + "_hors_pli"] = etats[cible]["oof"][modele]
            for nom_source in sources:
                if nom_source == "modele_de_" + cible + "_hors_pli":
                    if (cible, modele) in references_ecrites:
                        continue
                    references_ecrites.append((cible, modele))
                ligne = calculer_metriques(y, sources[nom_source])
                ligne["cible"] = cible
                ligne["source_du_modele"] = source
                ligne["modele"] = modele
                ligne["predictions"] = nom_source
                # zone de decision : les lignes dont la vraie RUL (plafonnee) est <= 30 cycles
                masque = np.asarray(y, dtype=float) <= SEUIL_ALERTE_DEFAUT
                ligne["rmse_rul_vraie_au_plus_30"] = rmse(np.asarray(y, dtype=float)[masque], sources[nom_source][masque])
                lignes.append(ligne)

        # controle de coherence du chemin complet : predire_sans_origine, cycle par cycle, donne la meme valeur que
        # le calcul par lots ci-dessus (3 moteurs, 2 cycles chacun)
        ecart_max = 0.0
        nb_controles = 0
        groupes = np.asarray(etats[cible]["groups"])
        moteurs = np.unique(groupes)
        for moteur in moteurs[:3]:
            lignes_moteur = np.flatnonzero(groupes == moteur)
            mesures_moteur = brut.iloc[lignes_moteur].reset_index(drop=True)
            for nb_cycles in [60, len(mesures_moteur)]:
                tronquees = mesures_moteur.iloc[:nb_cycles]
                resultat = so.predire_sans_origine(tronquees, source, modeles_source)
                for modele in so.MODELES_SANS_ORIGINE:
                    entree = modeles_source["modeles"][modele]
                    ligne_attendue = variables_par_modele[modele].iloc[[lignes_moteur[nb_cycles - 1]]]
                    attendu = float(max(entree["objet"].predict(ligne_attendue)[0], 0.0))
                    ecart_max = max(ecart_max, abs(attendu - resultat["predictions"][modele]))
                    nb_controles = nb_controles + 1
        afficher(f"    coherence predire_sans_origine / calcul par lots : ecart max {ecart_max:.2e} sur {nb_controles} controles")
        lignes.append({"cible": cible, "source_du_modele": source, "modele": "coherence", "predictions": "ecart_max_absolu",
                       "rmse": ecart_max, "n": nb_controles})
    return lignes


def etape_detection():
    """
    Etape D (suite) : le detecteur de sous-jeu, applique aux moteurs d'ENTRAINEMENT des quatre sous-jeux.

    Pour chaque moteur et chaque nombre de premiers cycles vus (1 a 50, puis toute la serie), on regarde quel sous-jeu
    est propose et si la detection est ambigue. Bonne reponse : FD003 pour FD001 et FD003 (un regime), FD004 pour FD002
    et FD004 (six regimes).

    Returns
    -------
    list de dict
        Une ligne par (sous-jeu reel, nombre de cycles vus) : effectifs, part de bonnes reponses, part ambigue.
    """
    centres = so.centres_regimes_reference()
    lignes = []
    for sous_jeu in SOUS_JEUX:
        brut = charger_sous_jeu(sous_jeu, "train")
        if sous_jeu in ("FD001", "FD003"):
            attendu = so.SOUS_JEU_UN_REGIME
        else:
            attendu = so.SOUS_JEU_SIX_REGIMES
        moteurs = np.sort(brut["unit_number"].unique())
        for longueur in list(LONGUEURS_DETECTION) + [0]:  # 0 : toute la serie
            nb_moteurs = 0
            nb_bonnes = 0
            nb_ambigus = 0
            nb_bonnes_non_ambigues = 0
            nb_fausses_non_ambigues = 0
            for moteur in moteurs:
                mesures_moteur = brut[brut["unit_number"] == moteur]
                if longueur > 0:
                    mesures_moteur = mesures_moteur.iloc[:longueur]
                detection = so.detecter_sous_jeu(mesures_moteur, centres=centres)
                nb_moteurs = nb_moteurs + 1
                if detection["sous_jeu"] == attendu:
                    nb_bonnes = nb_bonnes + 1
                if detection["ambigu"]:
                    nb_ambigus = nb_ambigus + 1
                elif detection["sous_jeu"] == attendu:
                    nb_bonnes_non_ambigues = nb_bonnes_non_ambigues + 1
                else:
                    nb_fausses_non_ambigues = nb_fausses_non_ambigues + 1
            ligne = {}
            ligne["sous_jeu_reel"] = sous_jeu
            ligne["sous_jeu_attendu"] = attendu
            ligne["cycles_vus"] = int(longueur)
            if longueur == 0:
                ligne["cycles_vus"] = "tous"
            ligne["nb_moteurs"] = nb_moteurs
            ligne["bonne_reponse"] = nb_bonnes
            ligne["ambigus"] = nb_ambigus
            ligne["bonnes_non_ambigues"] = nb_bonnes_non_ambigues
            ligne["fausses_non_ambigues"] = nb_fausses_non_ambigues
            lignes.append(ligne)
    return lignes


# ---------------------------------------------------------------------------------------------------
# Etape E : test officiel, une fois
# ---------------------------------------------------------------------------------------------------

def lire_robustesse():
    """
    Lit docs/resultats/robustesse/robustesse.json : les chiffres des modeles ACTUELS sous troncature.

    Returns
    -------
    dict ou None
        Le JSON, ou None si le fichier est absent ou illisible (la comparaison est alors sautee et le dit).
    """
    if not os.path.exists(CHEMIN_ROBUSTESSE):
        return None
    try:
        with open(CHEMIN_ROBUSTESSE, "r", encoding="utf-8") as fichier:
            return json.load(fichier)
    except (OSError, ValueError):
        return None


def lignes_modeles_actuels(robustesse_json, sous_jeu, k):
    """
    Les lignes de robustesse.json d'un sous-jeu et d'une troncature K, une par modele actuel.

    Parameters
    ----------
    robustesse_json : dict
        Le JSON lu par `lire_robustesse`.
    sous_jeu : str
        Le sous-jeu.
    k : int
        Nombre de premiers cycles retires (0 : scenario « reference »).

    Returns
    -------
    dict
        modele -> ligne du JSON (cles "rmse", "mae", "score_nasa", "nb_surestimes", "alertes_manquees",
        "fausses_alertes", "nb_moteurs_mesures", "rmse_reference_memes_moteurs"...).
    """
    if k == 0:
        scenario = "reference"
    else:
        scenario = f"troncature_K{k}"
    trouvees = {}
    for ligne in robustesse_json["resume"]:
        if ligne["sous_jeu"] == sous_jeu and ligne["scenario"] == scenario and ligne["modele"] in MODELES_ACTUELS:
            trouvees[ligne["modele"]] = ligne
    return trouvees


def predictions_actuelles_dernier_cycle(sous_jeu, modele):
    """
    Predictions au dernier cycle d'un modele actuel, lues dans sorties/predictions/ (contrat de predictions), ou None.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    modele : str
        "xgboost_phase3", "lstm"...

    Returns
    -------
    pandas.DataFrame ou None
        Une ligne par moteur (colonnes unit_number, rul_predite, rul_vraie), ou None si le fichier est absent.
    """
    try:
        predictions, _ = lire_predictions(sous_jeu, modele)
    except (FileNotFoundError, ValueError):
        return None
    return extraire_dernier_cycle(predictions)


def etape_test(sous_jeu, dossier_modeles, etat, robustesse_json):
    """
    Etape E pour un sous-jeu : test officiel au dernier cycle observe, pour K = 0, 10, 25, 50, 100.

    Chaque moteur de test passe par `so.predire_sans_origine` (le chemin du produit : tri, preparation, variables,
    modeles, intervalle). Les moteurs de moins de 30 cycles apres troncature sont ecartes (meme regle que
    scripts/mesurer_robustesse.py, pour mesurer les memes moteurs que les modeles actuels).

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    dossier_modeles : str
        Dossier des artefacts.
    etat : dict
        Le resultat de `traiter_sous_jeu` (on y lit les constantes des references).
    robustesse_json : dict ou None
        Les chiffres des modeles actuels (None : comparaison sautee).

    Returns
    -------
    dict
        "brut" (lignes par moteur, K et modele), "resume" (lignes par K et modele, face aux modeles actuels),
        "intervalles", "classification", "tranches", "comparaison_actuels" (test apparie a K = 0), "classifieur" et
        "comparaison_classification" (methode 2 et methodes 1 et 2, K = 0, seuils de validation), "scores" (RUL vraies et
        predites, probabilites du classifieur : pour les figures), "duree_s".
    """
    debut = time.perf_counter()
    modeles = so.charger_modeles_sans_origine(sous_jeu, dossier_modeles)
    if len(modeles["modeles"]) != len(so.MODELES_SANS_ORIGINE):
        raise RuntimeError(f"{sous_jeu} : modeles indisponibles {modeles['indisponibles']}")
    moteurs = inf.lister_moteurs_test(sous_jeu)

    lignes_brutes = []
    mesures_k0 = []  # mesures completes de chaque moteur, pour le classifieur dedie (K = 0)
    moteurs_k0 = []
    for moteur in moteurs:
        donnees = inf.mesures_moteur_test(sous_jeu, moteur)
        mesures = donnees["mesures"]
        mesures_k0.append(mesures)
        moteurs_k0.append(int(moteur))
        for k in TRONCATURES:
            if k > 0 and len(mesures) - k < CYCLES_MIN_TRONCATURE:
                continue  # trop peu de cycles apres troncature : moteur ecarte
            if k > 0:
                observees = robustesse.tronquer_historique(mesures, k)
            else:
                observees = mesures
            resultat = so.predire_sans_origine(observees, sous_jeu, modeles)
            for modele in so.MODELES_SANS_ORIGINE:
                ligne = {}
                ligne["sous_jeu"] = sous_jeu
                ligne["k"] = int(k)
                ligne["moteur"] = int(moteur)
                ligne["nb_cycles_observes"] = int(resultat["nb_cycles_recus"])
                ligne["modele"] = modele
                ligne["rul_vraie"] = float(donnees["rul_finale"])
                ligne["rul_predite"] = float(resultat["predictions"][modele])
                ligne["borne_basse"] = float(resultat["intervalles"][modele]["bas"])
                ligne["borne_haute"] = float(resultat["intervalles"][modele]["haut"])
                ligne["alerte"] = bool(resultat["alertes"][modele])
                ligne["nb_avertissements"] = int(len(resultat["avertissements"]))
                lignes_brutes.append(ligne)
    brut = pd.DataFrame(lignes_brutes)

    # --- tableaux de mesures : par K et par modele, sur les moteurs gardes ---
    resume = []
    intervalles = []
    for k in TRONCATURES:
        actuels = None
        if robustesse_json is not None:
            actuels = lignes_modeles_actuels(robustesse_json, sous_jeu, k)
        for modele in so.MODELES_SANS_ORIGINE:
            sous_tableau = brut[(brut["k"] == k) & (brut["modele"] == modele)]
            vrais = sous_tableau["rul_vraie"].to_numpy()
            predits = sous_tableau["rul_predite"].to_numpy()
            ligne = calculer_metriques(vrais, predits)
            ligne["sous_jeu"] = sous_jeu
            ligne["k"] = int(k)
            ligne["modele"] = modele
            ligne["famille"] = "sans_origine"
            # le meme modele a K = 0 sur les memes moteurs (courbe plate = aucune perte quand l'origine disparait)
            moteurs_gardes = set(sous_tableau["moteur"].tolist())
            reference = brut[(brut["k"] == 0) & (brut["modele"] == modele) & (brut["moteur"].isin(moteurs_gardes))]
            ligne["rmse_k0_memes_moteurs"] = rmse(reference["rul_vraie"].to_numpy(), reference["rul_predite"].to_numpy())
            resume.append(ligne)

            bas = sous_tableau["borne_basse"].to_numpy()
            haut = sous_tableau["borne_haute"].to_numpy()
            fiche = {"sous_jeu": sous_jeu, "k": int(k), "modele": modele, "n": int(len(vrais))}
            fiche["couverture"] = calcul_intervalle.couverture(vrais, bas, haut)
            fiche["largeur_moyenne"] = float(np.mean(haut - bas))
            strates = calcul_intervalle.couverture_par_strate(vrais, bas, haut, PLAFOND_RUL)
            fiche["nb_rul_au_plus_125"] = strates["au_plus_plafond"]["nb"]
            fiche["couverture_rul_au_plus_125"] = strates["au_plus_plafond"]["couverture"]
            fiche["nb_rul_au_dessus_125"] = strates["au_dessus_plafond"]["nb"]
            fiche["couverture_rul_au_dessus_125"] = strates["au_dessus_plafond"]["couverture"]
            intervalles.append(fiche)

        # modeles actuels, sur les memes moteurs (robustesse.json) : verification du nombre de moteurs
        if actuels is not None:
            nb_mes = int(len(brut[(brut["k"] == k) & (brut["modele"] == so.MODELES_SANS_ORIGINE[0])]))
            for modele in actuels:
                source = actuels[modele]
                if int(source["nb_moteurs_mesures"]) != nb_mes:
                    raise RuntimeError(f"{sous_jeu} K={k} : {nb_mes} moteurs ici, {source['nb_moteurs_mesures']} dans "
                                       f"robustesse.json pour {modele} : les moteurs mesures different")
                ligne = {}
                ligne["n"] = int(source["nb_moteurs_mesures"])
                ligne["rmse"] = float(source["rmse"])
                ligne["mae"] = float(source["mae"])
                ligne["score_nasa"] = float(source["score_nasa"])
                ligne["nb_surestimes"] = float(source["nb_surestimes"])
                ligne["alertes_manquees"] = float(source["alertes_manquees"])
                ligne["fausses_alertes"] = float(source["fausses_alertes"])
                ligne["biais"] = np.nan
                ligne["sous_jeu"] = sous_jeu
                ligne["k"] = int(k)
                ligne["modele"] = modele
                ligne["famille"] = "actuel"
                ligne["rmse_k0_memes_moteurs"] = float(source["rmse_reference_memes_moteurs"])
                resume.append(ligne)

    # --- references constantes au test (K = 0) : moyenne, mediane, plafond, tirage ---
    reference_k0 = brut[(brut["k"] == 0) & (brut["modele"] == so.MODELES_SANS_ORIGINE[0])]
    vrais_k0 = reference_k0["rul_vraie"].to_numpy()
    constantes = {}
    constantes["reference_moyenne"] = np.full(len(vrais_k0), etat["moyenne_y"])
    constantes["reference_mediane"] = np.full(len(vrais_k0), etat["mediane_y"])
    constantes["reference_plafond"] = np.full(len(vrais_k0), float(PLAFOND_RUL))
    constantes["reference_tirage"] = np.random.default_rng(GRAINE_TIRAGE).uniform(0.0, float(PLAFOND_RUL), size=len(vrais_k0))
    for nom in constantes:
        ligne = calculer_metriques(vrais_k0, constantes[nom])
        ligne["sous_jeu"] = sous_jeu
        ligne["k"] = 0
        ligne["modele"] = nom
        ligne["famille"] = "reference"
        ligne["rmse_k0_memes_moteurs"] = ligne["rmse"]
        resume.append(ligne)

    # --- classification (alerte) et erreur par tranche, K = 0, XGBoost sans origine ---
    classification = []
    tranches = []
    for modele in so.MODELES_SANS_ORIGINE:
        sous_tableau = brut[(brut["k"] == 0) & (brut["modele"] == modele)]
        for horizon in HORIZONS_CLASSIFICATION:
            fiche = metriques_classification_alerte(sous_tableau["rul_vraie"], sous_tableau["rul_predite"], horizon=horizon)
            fiche["sous_jeu"] = sous_jeu
            fiche["modele"] = modele
            classification.append(fiche)
        tableau_tranches = erreurs_par_tranche_rul(sous_tableau["rul_vraie"], sous_tableau["rul_predite"])
        for position in range(len(tableau_tranches)):
            fiche = tableau_tranches.iloc[position].to_dict()
            fiche["sous_jeu"] = sous_jeu
            fiche["modele"] = modele
            tranches.append(fiche)

    # --- test apparie, K = 0, contre les modeles actuels (erreur absolue par moteur), si leurs predictions existent ---
    comparaison_actuels = []
    for actuel in ("xgboost_phase3", "lstm"):
        derniers = predictions_actuelles_dernier_cycle(sous_jeu, actuel)
        if derniers is None:
            comparaison_actuels.append({"sous_jeu": sous_jeu, "actuel": actuel, "fait": False,
                                        "raison": "sorties/predictions/ absent (non versionne : lancer scripts/generer_predictions_arbres.py)"})
            continue
        for modele in so.MODELES_SANS_ORIGINE:
            nouveau = brut[(brut["k"] == 0) & (brut["modele"] == modele)].sort_values("moteur")
            fusion = nouveau.merge(derniers[["unit_number", "rul_predite", "rul_vraie"]], left_on="moteur", right_on="unit_number",
                                   suffixes=("", "_actuel"))
            if len(fusion) != len(nouveau) or not np.allclose(fusion["rul_vraie"], fusion["rul_vraie_actuel"]):
                comparaison_actuels.append({"sous_jeu": sous_jeu, "actuel": actuel, "modele": modele, "fait": False,
                                            "raison": "moteurs ou RUL vraies non alignes avec le fichier de predictions"})
                continue
            erreur_nouveau = np.abs(fusion["rul_predite"].to_numpy() - fusion["rul_vraie"].to_numpy())
            erreur_actuel = np.abs(fusion["rul_predite_actuel"].to_numpy() - fusion["rul_vraie"].to_numpy())
            test = comparer_apparie(erreur_nouveau, erreur_actuel)
            test["sous_jeu"] = sous_jeu
            test["actuel"] = actuel
            test["modele"] = modele
            test["fait"] = True
            test["mesure"] = "erreur absolue par moteur, dernier cycle, K = 0 (difference = sans origine - actuel)"
            comparaison_actuels.append(test)

    # --- classifieur dedie (methode 2) et methode 1 aux seuils choisis en VALIDATION, K = 0 : rapport, rien n'en est choisi ---
    xgboost_k0 = brut[(brut["k"] == 0) & (brut["modele"] == "xgboost_sans_origine")]
    assert list(xgboost_k0["moteur"]) == moteurs_k0, "ordre des moteurs de test different"
    variables_test = variables_du_dernier_cycle(mesures_k0, modeles)
    mesure_classifieur = evaluer_classifieur_au_test(sous_jeu, etat["classifieur"], variables_test,
                                                     xgboost_k0["rul_vraie"].to_numpy(), xgboost_k0["rul_predite"].to_numpy())

    resultat = {}
    resultat["brut"] = brut
    resultat["resume"] = resume
    resultat["intervalles"] = intervalles
    resultat["classification"] = classification
    resultat["tranches"] = tranches
    resultat["comparaison_actuels"] = comparaison_actuels
    resultat["classifieur"] = mesure_classifieur["lignes"]
    resultat["comparaison_classification"] = mesure_classifieur["comparaison"]
    resultat["scores"] = {"vrais": xgboost_k0["rul_vraie"].to_numpy(dtype=float), "predits": xgboost_k0["rul_predite"].to_numpy(dtype=float),
                          "probabilites": mesure_classifieur["probabilites"]}
    resultat["duree_s"] = float(time.perf_counter() - debut)
    return resultat


# ---------------------------------------------------------------------------------------------------
# Protocole §4 (classifieur dedie), §5 (courbes de validation sur les reglages), §7 (importance des variables)
# ---------------------------------------------------------------------------------------------------

# --- courbes de validation sur les reglages de complexite (protocole §5), un reglage a la fois ---
# XGBoost sans origine, W et familles retenus, tous les autres reglages = ceux ADOPTES ; la courbe ne choisit RIEN
# (elle decrit : les reglages adoptes viennent d'Optuna, pas d'elle).
REGLAGES_COURBES_VALIDATION = {
    "max_depth": (2, 4, 6, 8, 10),
    "n_estimators": (100, 200, 400, 800),
}

# --- classifieur dedie (protocole §4, methode 2) : reglages FIXES a la main, jamais cherches ---
# XGBClassifier sur les memes variables (W et familles retenus). Justification des valeurs : arbres peu profonds
# (profondeur 4, comme les reglages finaux du projet pour XGBoost), pas d'apprentissage 0,05 avec 300 arbres (un
# compromis classique sur 20 631 (FD001) a 61 249 (FD004) lignes d'entrainement ; le sur-apprentissage du classifieur
# n'est pas mesure), sous-echantillonnage 0,8 des lignes et
# des variables et forte regularisation L2 (10) pour limiter la variance, graine 42. Aucune recherche : le but est de
# comparer une methode « classifieur » a la methode « regression + seuil » avec un reglage raisonnable, pas de gagner.
REGLAGES_CLASSIFIEUR = {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5.0,
    "reg_lambda": 10.0,
    "random_state": 42,
    "n_jobs": so.NB_COEURS_ENTRAINEMENT,
    "eval_metric": "logloss",
}
REGLE_CLASSIFIEUR = (
    "Un XGBClassifier par horizon N (15, 30, 50), étiquette 1 si la RUL vraie plafonnée est ≤ N, sur les mêmes variables que la "
    "régression, réglages fixés dans le code (`REGLAGES_CLASSIFIEUR`), validation par StratifiedGroupKFold (5 plis, mélange, graine 42, "
    "groupes = moteurs : un moteur n'est jamais des deux côtés). Le seuil de probabilité est choisi sur les probabilités hors pli de la "
    "validation SEULEMENT : rappel minimal 0,95, précision maximale (même règle que `choisir_seuil_alerte`). Au test, le seuil est celui "
    "de la validation et le test est un rapport. La méthode 1 (régression, alerte si RUL prédite ≤ seuil) est lue de la même façon, avec "
    "son seuil choisi par la même règle sur les prédictions hors pli."
)

# --- importance par permutation (protocole §7) ---
NB_REPETITIONS_PERMUTATION = 5
GRAINE_PERMUTATION = 42
MODELES_PERMUTATION = ("xgboost_sans_origine",)  # XGBoost seulement (cout : une prediction par variable, repetition et pli)

# --- figures (protocole §9) ---
DOSSIER_FIGURES_DEFAUT = os.path.join(RACINE_DEPOT, "docs", "figures", "sans_origine")
HORIZON_FIGURES = 30  # N de la matrice de confusion et des courbes ROC et precision-rappel (seuil d'alerte du produit)
NB_POINTS_MAX_FIGURE = 4000  # un nuage de points ne garde que 4000 lignes (tirage de graine fixe) : lisible et deterministe
GRAINE_FIGURES = 42
MODELE_FIGURES = "xgboost_sans_origine"


def chercher_ligne(lignes, criteres):
    """
    Premiere ligne d'une liste de dictionnaires qui a toutes les valeurs demandees (None si aucune).

    Parameters
    ----------
    lignes : list de dict
        Les lignes a parcourir.
    criteres : dict
        cle -> valeur attendue.

    Returns
    -------
    dict ou None
        La ligne trouvee, ou None.
    """
    for ligne in lignes:
        correspond = True
        for cle in criteres:
            if cle not in ligne or ligne[cle] != criteres[cle]:
                correspond = False
        if correspond:
            return ligne
    return None


def ligne_courbe_reglage(sous_jeu, reglage, valeur, valeur_adoptee, mesures):
    """
    Une ligne de la courbe de validation sur un reglage de complexite : erreurs d'entrainement et de validation moyennes sur les plis.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    reglage : str
        "max_depth" ou "n_estimators".
    valeur : int
        La valeur du reglage de cette ligne.
    valeur_adoptee : int
        La valeur adoptee de ce reglage (pour marquer la ligne qui correspond aux reglages du modele final).
    mesures : dict
        "rmse_validation", "rmse_entrainement", "mae_validation", "mae_entrainement" : une valeur par pli.

    Returns
    -------
    dict
        La ligne : moyennes, ecarts-types de validation et valeurs par pli.
    """
    ligne = {}
    ligne["sous_jeu"] = sous_jeu
    ligne["modele"] = "xgboost_sans_origine"
    ligne["reglage"] = reglage
    ligne["valeur"] = int(valeur)
    ligne["valeur_adoptee"] = bool(int(valeur) == int(valeur_adoptee))
    ligne["rmse_entrainement_moyen"] = float(np.mean(mesures["rmse_entrainement"]))
    ligne["rmse_validation_moyen"] = float(np.mean(mesures["rmse_validation"]))
    ligne["rmse_validation_ecart_type"] = float(np.std(mesures["rmse_validation"]))
    ligne["mae_entrainement_moyen"] = float(np.mean(mesures["mae_entrainement"]))
    ligne["mae_validation_moyen"] = float(np.mean(mesures["mae_validation"]))
    ligne["mae_validation_ecart_type"] = float(np.std(mesures["mae_validation"]))
    for pli in range(len(mesures["rmse_validation"])):
        ligne[f"rmse_validation_pli{pli}"] = float(mesures["rmse_validation"][pli])
        ligne[f"rmse_entrainement_pli{pli}"] = float(mesures["rmse_entrainement"][pli])
        ligne[f"mae_validation_pli{pli}"] = float(mesures["mae_validation"][pli])
        ligne[f"mae_entrainement_pli{pli}"] = float(mesures["mae_entrainement"][pli])
    return ligne


def ajuster_par_pli_selon_nb_arbres(fabrique, X, y, groups, plis, nombres_arbres):
    """
    Un seul entrainement par pli avec le plus grand nombre d'arbres, puis les erreurs de chaque taille plus petite (arbres tronques).

    Avec XGBoost, les n premiers arbres d'un modele de N > n arbres sont exactement ceux d'un modele entraine avec n arbres
    (meme graine, memes reglages) : `predict(iteration_range=(0, n))` donne donc la meme prediction qu'un entrainement a n
    arbres, pour le prix d'un seul (prouve par tests/test_sans_origine.py). Les predictions sont ramenees a >= 0.

    Parameters
    ----------
    fabrique : callable
        Fonction sans argument qui renvoie un XGBRegressor neuf avec le PLUS GRAND nombre d'arbres de la liste.
    X, y, groups : pandas.DataFrame, pandas.Series, pandas.Series
        Les variables, la RUL plafonnee et le moteur de chaque ligne.
    plis : list de (numpy.ndarray, numpy.ndarray)
        Les plis de `calculer_plis`.
    nombres_arbres : tuple de int
        Les nombres d'arbres a mesurer (le plus grand est celui de la fabrique).

    Returns
    -------
    dict
        nombre d'arbres -> {"rmse_validation", "rmse_entrainement", "mae_validation", "mae_entrainement"} (une valeur par pli).
    """
    vrais = np.asarray(y, dtype=float)
    groupes = np.asarray(groups)
    resultat = {}
    for nombre in nombres_arbres:
        resultat[nombre] = {"rmse_validation": [], "rmse_entrainement": [], "mae_validation": [], "mae_entrainement": []}
    for idx_train, idx_val in plis:
        assert len(set(groupes[idx_train]) & set(groupes[idx_val])) == 0, "moteur(s) des deux cotes d'un pli"
        X_tr = X.iloc[idx_train]
        X_val = X.iloc[idx_val]
        modele = fabrique()
        modele.fit(X_tr, vrais[idx_train])
        for nombre in nombres_arbres:
            predits_val = np.clip(np.asarray(modele.predict(X_val, iteration_range=(0, int(nombre))), dtype=float), 0.0, None)
            predits_tr = np.clip(np.asarray(modele.predict(X_tr, iteration_range=(0, int(nombre))), dtype=float), 0.0, None)
            resultat[nombre]["rmse_validation"].append(rmse(vrais[idx_val], predits_val))
            resultat[nombre]["rmse_entrainement"].append(rmse(vrais[idx_train], predits_tr))
            resultat[nombre]["mae_validation"].append(mae(vrais[idx_val], predits_val))
            resultat[nombre]["mae_entrainement"].append(mae(vrais[idx_train], predits_tr))
    return resultat


def etape_courbes_validation_reglages(sous_jeu, X, y, groups, plis, hyperparametres):
    """
    Courbes de validation du protocole (section 5) selon max_depth puis n_estimators, un reglage a la fois, XGBoost sans origine.

    Les autres reglages sont ceux ADOPTES (ou ceux du projet si `hyperparametres` est None). Erreur d'entrainement et de
    validation (RMSE, MAE) sur les memes 5 plis que le reste. Cette mesure decrit, elle ne choisit rien : les modeles
    finaux ne changent pas.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    X, y, groups : pandas.DataFrame, pandas.Series, pandas.Series
        Les variables retenues, la RUL plafonnee et le moteur de chaque ligne.
    plis : list
        Les plis de validation croisee.
    hyperparametres : dict ou None
        Hyperparametres adoptes de XGBoost (None : ceux du projet).

    Returns
    -------
    list de dict
        Une ligne par reglage et par valeur (`ligne_courbe_reglage`).
    """
    modele = "xgboost_sans_origine"
    reglages_base = so.configuration_sans_origine(modele, hyperparametres)["hyperparametres"]
    lignes = []

    # --- max_depth : un entrainement par pli et par profondeur ---
    for profondeur in REGLAGES_COURBES_VALIDATION["max_depth"]:
        variante = {}
        if hyperparametres is not None:
            for cle in hyperparametres:
                variante[cle] = hyperparametres[cle]
        variante["max_depth"] = int(profondeur)
        fabrique = construire_fabrique_depuis_config(so.configuration_sans_origine(modele, variante))
        mesures = ajuster_par_pli(fabrique, X, y, groups, plis, borner_a_zero=True)
        lignes.append(ligne_courbe_reglage(sous_jeu, "max_depth", profondeur, reglages_base["max_depth"], mesures))

    # --- n_estimators : un entrainement par pli avec le plus grand nombre d'arbres, puis arbres tronques ---
    nombres = []
    for nombre in REGLAGES_COURBES_VALIDATION["n_estimators"]:
        nombres.append(int(nombre))
    # la valeur adoptee (Optuna : 100 a 800, jamais sur la grille) est ajoutee si elle tient sous le maximum :
    # un seul entrainement a 800 arbres sert a tous les points tronques, et son RMSE doit egaler celui de cv_resume.csv
    adoptee = int(reglages_base["n_estimators"])
    if adoptee not in nombres and adoptee <= max(nombres):
        nombres.append(adoptee)
    nombres.sort()
    variante = {}
    if hyperparametres is not None:
        for cle in hyperparametres:
            variante[cle] = hyperparametres[cle]
    variante["n_estimators"] = int(max(nombres))
    fabrique = construire_fabrique_depuis_config(so.configuration_sans_origine(modele, variante))
    par_nombre = ajuster_par_pli_selon_nb_arbres(fabrique, X, y, groups, plis, nombres)
    for nombre in nombres:
        lignes.append(ligne_courbe_reglage(sous_jeu, "n_estimators", nombre, reglages_base["n_estimators"], par_nombre[nombre]))
    return lignes


# ---------------------------------------------------------------------------------------------------
# Classifieur dedie (methode 2) et lecture de la regression comme classifieur (methode 1)
# ---------------------------------------------------------------------------------------------------

def fabrique_classifieur():
    """
    Un classifieur XGBoost neuf, avec les reglages fixes REGLAGES_CLASSIFIEUR.

    Returns
    -------
    xgboost.XGBClassifier
        Le classifieur, non entraine.
    """
    return XGBClassifier(**REGLAGES_CLASSIFIEUR)


def metriques_du_classifieur(vrais, probabilites, horizon, seuil_probabilite):
    """
    Les metriques de classification d'un classifieur dedie, pour une classe positive « RUL vraie <= horizon » et un seuil de probabilite.

    Reutilise `metriques_classification_alerte` en lui donnant -probabilite comme « RUL predite » : alerte si
    -p <= -seuil, c'est-a-dire p >= seuil, et le score de classement de la ROC (-RUL predite) devient exactement la
    probabilite. Aucune approximation.

    Parameters
    ----------
    vrais : array-like
        Les RUL vraies (plafonnees en validation, non plafonnees au test).
    probabilites : array-like
        La probabilite d'etre positif donnee par le classifieur, une par ligne.
    horizon : float
        N, en cycles.
    seuil_probabilite : float
        Alerte si la probabilite est au moins egale a ce seuil.

    Returns
    -------
    dict
        Les cles de `metriques_classification_alerte`, sauf "seuil_alerte" remplace par "seuil_probabilite".
    """
    pseudo_rul = -np.asarray(probabilites, dtype=float)
    fiche = metriques_classification_alerte(vrais, pseudo_rul, horizon, seuil_alerte=-float(seuil_probabilite))
    sortie = {}
    for cle in fiche:
        if cle != "seuil_alerte":
            sortie[cle] = fiche[cle]
    sortie["seuil_probabilite"] = float(seuil_probabilite)
    return sortie


def choisir_seuil_classifieur(vrais, probabilites, horizon):
    """
    Choisit le seuil de probabilite du classifieur sur des probabilites de VALIDATION (jamais le test) : rappel >= 0,95, precision maximale.

    Meme regle que `choisir_seuil_alerte` (protocole §4), appliquee a la probabilite (score de classement = probabilite).

    Parameters
    ----------
    vrais : array-like
        Les RUL vraies plafonnees de la validation.
    probabilites : array-like
        Les probabilites hors pli du classifieur, dans le meme ordre.
    horizon : float
        N, en cycles.

    Returns
    -------
    dict
        "horizon", "rappel_min", "seuil_probabilite" (NaN si aucun seuil n'atteint le rappel minimal),
        "precision_validation", "rappel_validation".
    """
    pseudo_rul = -np.asarray(probabilites, dtype=float)
    choix = choisir_seuil_alerte(vrais, pseudo_rul, horizon, rappel_min=so.RAPPEL_MIN_PROTOCOLE)
    sortie = {}
    sortie["horizon"] = float(horizon)
    sortie["rappel_min"] = float(so.RAPPEL_MIN_PROTOCOLE)
    sortie["seuil_probabilite"] = float(-choix["seuil_alerte"])
    sortie["precision_validation"] = choix["precision_validation"]
    sortie["rappel_validation"] = choix["rappel_validation"]
    return sortie


def ligne_comparaison_methode(sous_jeu, partie, methode, fiche, seuil, unite_seuil):
    """
    Une ligne du tableau de comparaison des deux methodes de classification.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    partie : str
        "validation_hors_pli" ou "test_k0".
    methode : str
        "regression_seuil_choisi" (methode 1) ou "classifieur_dedie" (methode 2).
    fiche : dict
        Les metriques (`metriques_classification_alerte` ou `metriques_du_classifieur`).
    seuil : float
        Le seuil utilise (cycles de RUL predite pour la methode 1, probabilite pour la methode 2).
    unite_seuil : str
        "RUL predite (cycles)" ou "probabilite".

    Returns
    -------
    dict
        La ligne.
    """
    ligne = {}
    ligne["sous_jeu"] = sous_jeu
    ligne["partie"] = partie
    ligne["horizon"] = float(fiche["horizon"])
    ligne["methode"] = methode
    ligne["seuil"] = float(seuil)
    ligne["unite_seuil"] = unite_seuil
    for cle in ["n", "nb_positifs", "proportion_positifs", "vn", "fp", "fn", "vp", "accuracy", "precision", "rappel", "f1",
                "auc_roc", "precision_moyenne"]:
        ligne[cle] = fiche[cle]
    return ligne


def etape_classifieur_sans_origine(sous_jeu, X, y, groups, oof_regression):
    """
    Methode 2 du protocole (section 4) en validation croisee, et sa comparaison a la methode 1, pour N = 15, 30, 50.

    Pour chaque N : un XGBClassifier par pli (StratifiedGroupKFold, moteurs jamais des deux cotes), probabilites hors pli,
    seuil de probabilite choisi sur ces probabilites (rappel minimal 0,95, precision maximale), metriques au seuil choisi ;
    meme lecture pour la regression (alerte si RUL predite <= seuil choisi par la meme regle). Puis un classifieur final
    entraine sur tout le train (gardé en memoire pour le test, qui est lu apres). Rien n'est ecrit sur disque ici et le
    test n'est pas lu.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    X, y, groups : pandas.DataFrame, pandas.Series, pandas.Series
        Les variables retenues, la RUL plafonnee et le moteur de chaque ligne.
    oof_regression : array-like
        Les predictions hors pli de XGBoost sans origine (>= 0), une par ligne : methode 1.

    Returns
    -------
    dict
        "lignes" (methode 2, hors pli, une par N), "comparaison" (methodes 1 et 2, hors pli), "probabilites_oof" (N -> array),
        "seuils_probabilite" (N -> float), "seuils_regression" (N -> float), "classifieurs" (N -> XGBClassifier final),
        "duree_s".
    """
    debut = time.perf_counter()
    vrais = np.asarray(y, dtype=float)
    groupes = np.asarray(groups)
    sortie = {"lignes": [], "comparaison": [], "probabilites_oof": {}, "seuils_probabilite": {}, "seuils_regression": {},
              "classifieurs": {}}
    for horizon in HORIZONS_CLASSIFICATION:
        etiquettes = (vrais <= horizon).astype(int)
        decoupage = StratifiedGroupKFold(n_splits=N_PLIS, shuffle=True, random_state=GRAINE_PLIS)
        probabilites = np.full(len(vrais), np.nan)
        for idx_train, idx_val in decoupage.split(X, etiquettes, groups=groupes):
            assert len(set(groupes[idx_train]) & set(groupes[idx_val])) == 0, "moteur(s) des deux cotes d'un pli"
            classifieur = fabrique_classifieur()
            classifieur.fit(X.iloc[idx_train], etiquettes[idx_train])
            probabilites[idx_val] = classifieur.predict_proba(X.iloc[idx_val])[:, 1]
        assert int(np.sum(np.isnan(probabilites))) == 0, "lignes sans probabilite hors pli"
        sortie["probabilites_oof"][horizon] = probabilites

        # methode 2 : seuil de probabilite choisi sur la validation, metriques hors pli au seuil choisi
        choix = choisir_seuil_classifieur(vrais, probabilites, horizon)
        seuil_probabilite = choix["seuil_probabilite"]
        if np.isnan(seuil_probabilite):
            raise AssertionError("aucun seuil de probabilite n'atteint le rappel minimal")  # inatteignable : le plus petit seuil donne un rappel de 1
        fiche_2 = metriques_du_classifieur(vrais, probabilites, horizon, seuil_probabilite)
        fiche_2["sous_jeu"] = sous_jeu
        fiche_2["rappel_min"] = choix["rappel_min"]
        sortie["lignes"].append(fiche_2)
        sortie["seuils_probabilite"][horizon] = float(seuil_probabilite)

        # methode 1 : regression, seuil de RUL predite choisi par la meme regle sur les predictions hors pli
        choix_1 = choisir_seuil_alerte(vrais, oof_regression, horizon, rappel_min=so.RAPPEL_MIN_PROTOCOLE)
        seuil_regression = choix_1["seuil_alerte"]
        if np.isnan(seuil_regression):
            raise AssertionError("aucun seuil de RUL predite n'atteint le rappel minimal")  # inatteignable : le plus grand seuil donne un rappel de 1
        fiche_1 = metriques_classification_alerte(vrais, oof_regression, horizon, seuil_alerte=seuil_regression)
        sortie["seuils_regression"][horizon] = float(seuil_regression)
        sortie["comparaison"].append(ligne_comparaison_methode(sous_jeu, "validation_hors_pli", "regression_seuil_choisi", fiche_1,
                                                               seuil_regression, "RUL predite (cycles)"))
        sortie["comparaison"].append(ligne_comparaison_methode(sous_jeu, "validation_hors_pli", "classifieur_dedie", fiche_2,
                                                               seuil_probabilite, "probabilite"))

        # classifieur final sur tout le train : sert au test, lu apres (aucun artefact ecrit : les modeles finaux ne changent pas)
        final = fabrique_classifieur()
        final.fit(X, etiquettes)
        sortie["classifieurs"][horizon] = final
    sortie["duree_s"] = float(time.perf_counter() - debut)
    return sortie


def variables_du_dernier_cycle(liste_mesures, modeles):
    """
    Les variables (colonnes du XGBoost sans origine) du DERNIER cycle de chaque moteur, comme le chemin du produit.

    Meme chaine que `so.predire_sans_origine` (verification, preparation apprise sur le train, variables des W derniers cycles
    lisses), mais renvoie les variables au lieu d'une prediction : sert a donner au classifieur dedie les memes entrees que la
    regression. Ne lit aucun fichier : les mesures sont deja lues par l'appelant.

    Parameters
    ----------
    liste_mesures : list de pandas.DataFrame
        Les mesures brutes de chaque moteur (format C-MAPSS).
    modeles : dict
        Le resultat de `so.charger_modeles_sans_origine` (preparation et colonnes du XGBoost).

    Returns
    -------
    pandas.DataFrame
        Une ligne par moteur, dans l'ordre de `liste_mesures`, colonnes = variables du XGBoost sans origine.
    """
    entree = modeles["modeles"]["xgboost_sans_origine"]
    capteurs = modeles["contexte"]["capteurs"]
    colonnes = list(entree["feature_cols"])
    lignes = []
    for mesures in liste_mesures:
        propres = so.verifier_mesures_sans_origine(mesures)
        preparees = appliquer_preparation(modeles["contexte"], propres)
        variables = so.calculer_variables(preparees, capteurs, entree["fenetre_variables"], derniers_seulement=True)
        lignes.append(variables[colonnes].iloc[0].to_numpy(dtype=float))
    return pd.DataFrame(np.asarray(lignes), columns=colonnes)


def evaluer_classifieur_au_test(sous_jeu, etat_classifieur, variables, vrais, predits_regression):
    """
    Methode 2 et methode 1 au test (K = 0), aux seuils choisis en VALIDATION ; le test est un rapport, rien n'en est choisi.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    etat_classifieur : dict
        Le resultat de `etape_classifieur_sans_origine` (classifieurs finaux et seuils de validation).
    variables : pandas.DataFrame
        Les variables du dernier cycle de chaque moteur de test (`variables_du_dernier_cycle`).
    vrais : array-like
        Les RUL vraies (non plafonnees) du test, meme ordre que `variables`.
    predits_regression : array-like
        Les RUL predites par XGBoost sans origine au dernier cycle, meme ordre.

    Returns
    -------
    dict
        "lignes" (methode 2, une par N), "comparaison" (methodes 1 et 2), "probabilites" (N -> array).
    """
    sortie = {"lignes": [], "comparaison": [], "probabilites": {}}
    for horizon in HORIZONS_CLASSIFICATION:
        probabilites = etat_classifieur["classifieurs"][horizon].predict_proba(variables)[:, 1]
        sortie["probabilites"][horizon] = probabilites
        seuil_probabilite = etat_classifieur["seuils_probabilite"][horizon]
        fiche_2 = metriques_du_classifieur(vrais, probabilites, horizon, seuil_probabilite)
        fiche_2["sous_jeu"] = sous_jeu
        sortie["lignes"].append(fiche_2)
        seuil_regression = etat_classifieur["seuils_regression"][horizon]
        fiche_1 = metriques_classification_alerte(vrais, predits_regression, horizon, seuil_alerte=seuil_regression)
        sortie["comparaison"].append(ligne_comparaison_methode(sous_jeu, "test_k0", "regression_seuil_choisi", fiche_1,
                                                               seuil_regression, "RUL predite (cycles)"))
        sortie["comparaison"].append(ligne_comparaison_methode(sous_jeu, "test_k0", "classifieur_dedie", fiche_2,
                                                               seuil_probabilite, "probabilite"))
    return sortie


# ---------------------------------------------------------------------------------------------------
# Importance des variables apres selection (protocole §7) : gain natif du modele final, permutation hors pli
# ---------------------------------------------------------------------------------------------------

def lignes_gain_natif(sous_jeu, modele, estimateur, colonnes):
    """
    Gain total natif de chaque variable dans le modele FINAL (celui qui est ecrit), et sa part du gain total.

    XGBoost : `importance_type="total_gain"` ; LightGBM : `importance_type="gain"` (c'est aussi un total). Une variable jamais
    utilisee pour une division a un gain nul.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    modele : str
        "xgboost_sans_origine" ou "lightgbm_sans_origine".
    estimateur : XGBRegressor ou LGBMRegressor
        Le modele final entraine sur tout le train.
    colonnes : list de str
        Les variables, dans l'ordre des colonnes d'entrainement.

    Returns
    -------
    list de dict
        Une ligne par variable : "sous_jeu", "modele", "variable", "gain_total", "part_gain", "rang_gain" (1 = le plus grand).
    """
    gains = np.zeros(len(colonnes))
    if modele == "xgboost_sans_origine":
        scores = estimateur.get_booster().get_score(importance_type="total_gain")
        for position in range(len(colonnes)):
            if colonnes[position] in scores:
                gains[position] = float(scores[colonnes[position]])
    else:
        valeurs = estimateur.booster_.feature_importance(importance_type="gain")
        for position in range(len(colonnes)):
            gains[position] = float(valeurs[position])
    total = float(np.sum(gains))
    ordre = np.argsort(-gains, kind="stable")  # plus grand gain d'abord, egalites dans l'ordre des colonnes
    rangs = np.zeros(len(colonnes), dtype=int)
    for rang in range(len(ordre)):
        rangs[ordre[rang]] = rang + 1
    lignes = []
    for position in range(len(colonnes)):
        ligne = {}
        ligne["sous_jeu"] = sous_jeu
        ligne["modele"] = modele
        ligne["variable"] = colonnes[position]
        ligne["gain_total"] = float(gains[position])
        ligne["part_gain"] = 0.0
        if total > 0:
            ligne["part_gain"] = float(gains[position] / total)
        ligne["rang_gain"] = int(rangs[position])
        lignes.append(ligne)
    return lignes


def importance_par_permutation(sous_jeu, modele, X, y, modeles_par_pli, plis):
    """
    Importance par permutation HORS PLI : sur chaque pli, la hausse du RMSE de validation quand on melange une variable, avec le modele du pli.

    `sklearn.inspection.permutation_importance` sur les lignes de validation du pli (moteurs que le modele du pli n'a jamais
    vus), 5 repetitions, graine 42, score = -RMSE : la hausse est donc RMSE apres melange moins RMSE de depart. Moyenne et
    ecart-type de cette hausse entre les 5 plis. Les predictions ne sont pas ramenees a >= 0 ici (limite : un RMSE legerement
    different de celui de la validation croisee).

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    modele : str
        Le nom du modele.
    X, y : pandas.DataFrame, pandas.Series
        Les variables retenues et la RUL plafonnee.
    modeles_par_pli : list
        Les modeles entraines, un par pli (`ajuster_par_pli(..., garder_modeles=True)`).
    plis : list
        Les plis de validation croisee.

    Returns
    -------
    list de dict
        Une ligne par variable : "hausse_rmse_permutation" (moyenne entre plis), "hausse_rmse_ecart_type_plis", "rang_permutation".
    """
    vrais = np.asarray(y, dtype=float)
    colonnes = list(X.columns)
    par_pli = np.zeros((len(plis), len(colonnes)))
    for numero in range(len(plis)):
        idx_val = plis[numero][1]
        mesure = permutation_importance(modeles_par_pli[numero], X.iloc[idx_val], vrais[idx_val],
                                        scoring="neg_root_mean_squared_error", n_repeats=NB_REPETITIONS_PERMUTATION,
                                        random_state=GRAINE_PERMUTATION, n_jobs=1)
        par_pli[numero, :] = mesure.importances_mean
    moyennes = np.mean(par_pli, axis=0)
    ecarts = np.std(par_pli, axis=0)
    ordre = np.argsort(-moyennes, kind="stable")
    rangs = np.zeros(len(colonnes), dtype=int)
    for rang in range(len(ordre)):
        rangs[ordre[rang]] = rang + 1
    lignes = []
    for position in range(len(colonnes)):
        ligne = {}
        ligne["sous_jeu"] = sous_jeu
        ligne["modele"] = modele
        ligne["variable"] = colonnes[position]
        ligne["hausse_rmse_permutation"] = float(moyennes[position])
        ligne["hausse_rmse_ecart_type_plis"] = float(ecarts[position])
        ligne["rang_permutation"] = int(rangs[position])
        lignes.append(ligne)
    return lignes


def fusionner_importances(lignes_gain, lignes_permutation):
    """
    Un tableau « une ligne par modele et par variable » : gain natif du modele final et, quand elle est faite, permutation hors pli.

    Parameters
    ----------
    lignes_gain : list de dict
        Les lignes de `lignes_gain_natif`.
    lignes_permutation : list de dict
        Les lignes de `importance_par_permutation` (peut ne couvrir qu'un des modeles).

    Returns
    -------
    list de dict
        Les lignes de gain, completees par les colonnes de permutation (NaN quand absente).
    """
    fusion = []
    for ligne_gain in lignes_gain:
        ligne = dict(ligne_gain)
        ligne["hausse_rmse_permutation"] = np.nan
        ligne["hausse_rmse_ecart_type_plis"] = np.nan
        ligne["rang_permutation"] = np.nan
        for ligne_perm in lignes_permutation:
            meme = ligne_perm["sous_jeu"] == ligne["sous_jeu"] and ligne_perm["modele"] == ligne["modele"]
            if meme and ligne_perm["variable"] == ligne["variable"]:
                ligne["hausse_rmse_permutation"] = ligne_perm["hausse_rmse_permutation"]
                ligne["hausse_rmse_ecart_type_plis"] = ligne_perm["hausse_rmse_ecart_type_plis"]
                ligne["rang_permutation"] = ligne_perm["rang_permutation"]
        fusion.append(ligne)
    return fusion


# ---------------------------------------------------------------------------------------------------
# Figures (protocole §9) : XGBoost sans origine, un panneau par sous-jeu, titres et axes en francais
# ---------------------------------------------------------------------------------------------------

COULEUR_VALIDATION = "#1f77b4"
COULEUR_TEST = "#d62728"
COULEUR_METHODE_2 = "#ff7f0e"
COULEUR_ENTRAINEMENT = "#7f7f7f"


def ouvrir_matplotlib():
    """
    Importe matplotlib avec le moteur sans fenetre (Agg) : les figures sont ecrites dans des fichiers, jamais affichees.

    Returns
    -------
    module
        `matplotlib.pyplot`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def nouvelle_grille(plt, nb_lignes, sous_jeux, titre):
    """
    Une figure avec une ligne par type de panneau et une colonne par sous-jeu.

    Parameters
    ----------
    plt : module
        `matplotlib.pyplot`.
    nb_lignes : int
        Nombre de lignes de panneaux.
    sous_jeux : list de str
        Les sous-jeux : une colonne chacun.
    titre : str
        Le titre general de la figure.

    Returns
    -------
    (Figure, numpy.ndarray)
        La figure et le tableau d'axes (lignes x colonnes, toujours a deux dimensions).
    """
    largeur = max(8.0, 4.6 * len(sous_jeux))  # assez large pour le titre general quand il n'y a qu'un sous-jeu
    figure, axes = plt.subplots(nb_lignes, len(sous_jeux), figsize=(largeur, 4.0 * nb_lignes), squeeze=False)
    figure.suptitle(textwrap.fill(titre, width=max(40, int(largeur * 7))), fontsize=13)  # le titre passe a la ligne si la figure est etroite
    return figure, axes


def enregistrer_figure(plt, figure, dossier, nom):
    """
    Ecrit la figure en PNG (sans date ni version dans l'image : deterministe) et la ferme.

    Parameters
    ----------
    plt : module
        `matplotlib.pyplot`.
    figure : matplotlib.figure.Figure
        La figure.
    dossier : str
        Dossier de destination (cree au besoin).
    nom : str
        Nom du fichier, extension comprise.

    Returns
    -------
    str
        Le nom du fichier ecrit.
    """
    os.makedirs(dossier, exist_ok=True)
    figure.tight_layout(rect=[0, 0, 1, 0.92])
    figure.savefig(os.path.join(dossier, nom), dpi=100, metadata={"Software": None})
    plt.close(figure)
    return nom


def positions_echantillon(nb_lignes):
    """
    Positions des lignes gardees dans un nuage de points : toutes si elles sont peu nombreuses, sinon un tirage de graine fixe.

    Parameters
    ----------
    nb_lignes : int
        Nombre de lignes disponibles.

    Returns
    -------
    numpy.ndarray
        Les positions gardees, en ordre croissant.
    """
    positions = np.arange(nb_lignes)
    if nb_lignes > NB_POINTS_MAX_FIGURE:
        generateur = np.random.default_rng(GRAINE_FIGURES)
        positions = np.sort(generateur.choice(nb_lignes, size=NB_POINTS_MAX_FIGURE, replace=False))
    return positions


def donnees_de_panneau(etat, test, sous_jeu, partie):
    """
    Les RUL vraies et predites (XGBoost sans origine) d'un panneau : validation hors pli ou test a K = 0.

    Parameters
    ----------
    etat : dict
        L'etat du sous-jeu (`traiter_sous_jeu`).
    test : dict ou None
        Les mesures du test (None : test non lu).
    sous_jeu : str
        Le sous-jeu.
    partie : str
        "validation" ou "test".

    Returns
    -------
    (numpy.ndarray, numpy.ndarray) ou None
        (vrais, predits), ou None si la partie n'est pas disponible.
    """
    if partie == "validation":
        return np.asarray(etat["y"], dtype=float), np.asarray(etat["oof"][MODELE_FIGURES], dtype=float)
    if test is None or sous_jeu not in test["scores"]:
        return None
    return test["scores"][sous_jeu]["vrais"], test["scores"][sous_jeu]["predits"]


def figure_predite_contre_vraie(plt, etats, test, sous_jeux, dossier):
    """
    RUL predite contre RUL vraie, avec la diagonale ideale : validation hors pli (ligne 1) et test a K = 0 (ligne 2).

    Parameters
    ----------
    plt : module
        `matplotlib.pyplot`.
    etats : dict
        sous-jeu -> etat.
    test : dict ou None
        Les mesures du test.
    sous_jeux : list de str
        Les sous-jeux.
    dossier : str
        Dossier des figures.

    Returns
    -------
    str
        Le nom du fichier ecrit.
    """
    parties = ["validation"]
    if test is not None:
        parties.append("test")
    figure, axes = nouvelle_grille(plt, len(parties), sous_jeux, "XGBoost sans origine : RUL prédite contre RUL vraie")
    for colonne in range(len(sous_jeux)):
        sous_jeu = sous_jeux[colonne]
        for ligne in range(len(parties)):
            axe = axes[ligne][colonne]
            donnees = donnees_de_panneau(etats[sous_jeu], test, sous_jeu, parties[ligne])
            if donnees is None:
                axe.set_visible(False)
                continue
            vrais, predits = donnees
            positions = positions_echantillon(len(vrais))
            couleur = COULEUR_VALIDATION
            legende = "validation hors pli"
            if parties[ligne] == "test":
                couleur = COULEUR_TEST
                legende = "test, K = 0 (un point par moteur)"
            axe.scatter(vrais[positions], predits[positions], s=6, alpha=0.3, color=couleur, label=legende)
            maximum = float(max(np.max(vrais), np.max(predits)))
            axe.plot([0, maximum], [0, maximum], color="black", linewidth=1.0, label="idéal : prédite = vraie")
            axe.set_title(f"{sous_jeu} : {legende}\nRMSE toutes lignes réunies = {virgule(rmse(vrais, predits))} cycles", fontsize=10)
            axe.set_xlabel("RUL vraie (cycles)")
            axe.set_ylabel("RUL prédite (cycles)")
            axe.legend(fontsize=7, loc="upper left")
    return enregistrer_figure(plt, figure, dossier, "rul_predite_contre_vraie.png")


def figure_residus(plt, etats, test, sous_jeux, dossier):
    """
    Residus (predite moins vraie) selon la RUL vraie : validation hors pli (ligne 1) et test a K = 0 (ligne 2), avec la moyenne par tranche de 10 cycles.

    Parameters
    ----------
    plt : module
        `matplotlib.pyplot`.
    etats : dict
        sous-jeu -> etat.
    test : dict ou None
        Les mesures du test.
    sous_jeux : list de str
        Les sous-jeux.
    dossier : str
        Dossier des figures.

    Returns
    -------
    str
        Le nom du fichier ecrit.
    """
    parties = ["validation"]
    if test is not None:
        parties.append("test")
    figure, axes = nouvelle_grille(plt, len(parties), sous_jeux, "XGBoost sans origine : résidus (prédite moins vraie) selon la RUL vraie")
    for colonne in range(len(sous_jeux)):
        sous_jeu = sous_jeux[colonne]
        for ligne in range(len(parties)):
            axe = axes[ligne][colonne]
            donnees = donnees_de_panneau(etats[sous_jeu], test, sous_jeu, parties[ligne])
            if donnees is None:
                axe.set_visible(False)
                continue
            vrais, predits = donnees
            residus = predits - vrais
            positions = positions_echantillon(len(vrais))
            couleur = COULEUR_VALIDATION
            legende = "validation hors pli"
            if parties[ligne] == "test":
                couleur = COULEUR_TEST
                legende = "test, K = 0"
            axe.scatter(vrais[positions], residus[positions], s=6, alpha=0.3, color=couleur, label=legende)
            axe.axhline(0.0, color="black", linewidth=1.0)
            # moyenne des residus par tranche de 10 cycles de RUL vraie (les tranches vides sont sautees)
            centres = []
            moyennes = []
            borne = 0.0
            while borne <= float(np.max(vrais)):
                masque = (vrais >= borne) & (vrais < borne + 10.0)
                if int(np.sum(masque)) > 0:
                    centres.append(borne + 5.0)
                    moyennes.append(float(np.mean(residus[masque])))
                borne = borne + 10.0
            axe.plot(centres, moyennes, color="black", linewidth=1.6, marker="o", markersize=3, label="moyenne par tranche de 10 cycles")
            axe.set_title(f"{sous_jeu} : {legende}\nbiais moyen toutes lignes = {virgule_signee(float(np.mean(residus)))} cycles", fontsize=10)
            axe.set_xlabel("RUL vraie (cycles)")
            axe.set_ylabel("résidu : prédite moins vraie (cycles)")
            axe.legend(fontsize=7, loc="best")
    return enregistrer_figure(plt, figure, dossier, "residus_selon_rul_vraie.png")


def figure_entrainement_contre_validation(plt, etats, sous_jeux, dossier):
    """
    Erreur d'entrainement contre erreur de validation, pli par pli (RMSE), XGBoost sans origine.

    Parameters
    ----------
    plt : module
        `matplotlib.pyplot`.
    etats : dict
        sous-jeu -> etat.
    sous_jeux : list de str
        Les sous-jeux.
    dossier : str
        Dossier des figures.

    Returns
    -------
    str
        Le nom du fichier ecrit.
    """
    figure, axes = nouvelle_grille(plt, 1, sous_jeux, "XGBoost sans origine : erreur d'entraînement contre erreur de validation, pli par pli")
    for colonne in range(len(sous_jeux)):
        sous_jeu = sous_jeux[colonne]
        axe = axes[0][colonne]
        entrainement = []
        validation = []
        for fiche in etats[sous_jeu]["diagnostic_par_pli"]:
            if fiche["modele"] == MODELE_FIGURES:
                entrainement.append(fiche["rmse_entrainement"])
                validation.append(fiche["rmse_validation"])
        positions = np.arange(len(entrainement))
        axe.bar(positions - 0.2, entrainement, width=0.4, color=COULEUR_ENTRAINEMENT, label="entraînement")
        axe.bar(positions + 0.2, validation, width=0.4, color=COULEUR_VALIDATION, label="validation")
        axe.set_xticks(positions)
        axe.set_xticklabels(positions + 1)
        axe.set_title(sous_jeu, fontsize=10)
        axe.set_xlabel("pli de validation croisée")
        axe.set_ylabel("RMSE (cycles)")
        axe.legend(fontsize=8)
    return enregistrer_figure(plt, figure, dossier, "entrainement_contre_validation_par_pli.png")


def tracer_courbe_validation(axe, abscisses, entrainement, validation, ecart_type, titre, etiquette_x):
    """
    Trace une courbe de validation : RMSE d'entrainement (pointille) et de validation (trait plein, bande = ecart-type entre plis).

    Parameters
    ----------
    axe : matplotlib.axes.Axes
        Le panneau.
    abscisses : list
        Valeurs du reglage.
    entrainement, validation, ecart_type : list de float
        RMSE d'entrainement, RMSE de validation et son ecart-type entre plis, pour chaque valeur.
    titre : str
        Titre du panneau.
    etiquette_x : str
        Libelle de l'axe horizontal.
    """
    validation = np.asarray(validation, dtype=float)
    ecart_type = np.asarray(ecart_type, dtype=float)
    axe.plot(abscisses, entrainement, color=COULEUR_ENTRAINEMENT, linestyle="--", marker="o", markersize=4, label="entraînement")
    axe.plot(abscisses, validation, color=COULEUR_VALIDATION, marker="o", markersize=4, label="validation")
    axe.fill_between(abscisses, validation - ecart_type, validation + ecart_type, color=COULEUR_VALIDATION, alpha=0.2)
    axe.set_title(titre, fontsize=10)
    axe.set_xlabel(etiquette_x)
    axe.set_ylabel("RMSE (cycles)")
    axe.legend(fontsize=8)


LIBELLES_REGLAGES_FIGURE = {
    "max_depth": "profondeur maximale des arbres (max_depth)",
    "n_estimators": "nombre d'arbres (n_estimators)",
}


def figure_courbes_validation(plt, etats, sous_jeux, dossier):
    """
    Courbes de validation : selon W (ligne 1), la profondeur max_depth (ligne 2) et le nombre d'arbres n_estimators (ligne 3), XGBoost sans origine.

    Parameters
    ----------
    plt : module
        `matplotlib.pyplot`.
    etats : dict
        sous-jeu -> etat.
    sous_jeux : list de str
        Les sous-jeux.
    dossier : str
        Dossier des figures.

    Returns
    -------
    str
        Le nom du fichier ecrit.
    """
    figure, axes = nouvelle_grille(plt, 3, sous_jeux, "XGBoost sans origine : courbes de validation (entraînement et validation)")
    for colonne in range(len(sous_jeux)):
        sous_jeu = sous_jeux[colonne]
        # ligne 1 : W (les quatre familles de variables, reglages finaux du projet)
        fenetres = []
        entrainement = []
        validation = []
        ecarts = []
        for fiche in etats[sous_jeu]["courbe_validation"]:
            fenetres.append(fiche["fenetre"])
            entrainement.append(fiche["rmse_entrainement_moyen"])
            validation.append(fiche["rmse_validation_moyen"])
            ecarts.append(fiche["rmse_validation_ecart_type"])
        tracer_courbe_validation(axes[0][colonne], fenetres, entrainement, validation, ecarts,
                                 f"{sous_jeu} : taille de la fenêtre W (quatre familles, réglages du projet)", "W (cycles)")
        # lignes 2 et 3 : max_depth, n_estimators (autres reglages = reglages adoptes)
        rang = 1
        for reglage in ["max_depth", "n_estimators"]:
            valeurs = []
            entrainement = []
            validation = []
            ecarts = []
            for fiche in etats[sous_jeu]["courbes_reglages"]:
                if fiche["reglage"] == reglage:
                    valeurs.append(fiche["valeur"])
                    entrainement.append(fiche["rmse_entrainement_moyen"])
                    validation.append(fiche["rmse_validation_moyen"])
                    ecarts.append(fiche["rmse_validation_ecart_type"])
            tracer_courbe_validation(axes[rang][colonne], valeurs, entrainement, validation, ecarts,
                                     f"{sous_jeu} : {LIBELLES_REGLAGES_FIGURE[reglage]} (variables retenues, réglages adoptés)", LIBELLES_REGLAGES_FIGURE[reglage])
            rang = rang + 1
    return enregistrer_figure(plt, figure, dossier, "courbes_de_validation.png")


def figure_courbe_apprentissage(plt, etats, sous_jeux, dossier):
    """
    Courbe d'apprentissage : RMSE selon le nombre de moteurs d'entrainement, XGBoost sans origine et LightGBM sans origine.

    Parameters
    ----------
    plt : module
        `matplotlib.pyplot`.
    etats : dict
        sous-jeu -> etat.
    sous_jeux : list de str
        Les sous-jeux.
    dossier : str
        Dossier des figures.

    Returns
    -------
    str
        Le nom du fichier ecrit.
    """
    figure, axes = nouvelle_grille(plt, 1, sous_jeux, "Courbe d'apprentissage (selon le nombre de moteurs d'entraînement), XGBoost et LightGBM sans origine")
    for colonne in range(len(sous_jeux)):
        sous_jeu = sous_jeux[colonne]
        axe = axes[0][colonne]
        courbes = [("courbe_apprentissage", "XGBoost", COULEUR_VALIDATION), ("courbe_apprentissage_lightgbm", "LightGBM", "#2ca02c")]
        for cle, nom, couleur in courbes:
            resume = etats[sous_jeu][cle]["resume"]
            moteurs = []
            entrainement = []
            validation = []
            for fiche in resume:
                moteurs.append(fiche["nb_moteurs_entrainement_moyen"])
                entrainement.append(fiche["rmse_entrainement_moyen"])
                validation.append(fiche["rmse_validation_moyen"])
            axe.plot(moteurs, entrainement, color=couleur, linestyle="--", marker="o", markersize=4, alpha=0.6, label=f"{nom} : entraînement")
            axe.plot(moteurs, validation, color=couleur, marker="o", markersize=4, label=f"{nom} : validation")
        axe.set_title(sous_jeu, fontsize=10)
        axe.set_xlabel("moteurs d'entraînement (moyenne sur les plis)")
        axe.set_ylabel("RMSE (cycles)")
        axe.legend(fontsize=7)
    return enregistrer_figure(plt, figure, dossier, "courbe_d_apprentissage.png")


def figure_matrice_confusion(plt, etats, test, sous_jeux, dossier):
    """
    Matrice de confusion de l'alerte « RUL <= 30 » (seuil = N = 30) : validation hors pli (ligne 1) et test a K = 0 (ligne 2), XGBoost sans origine.

    Parameters
    ----------
    plt : module
        `matplotlib.pyplot`.
    etats : dict
        sous-jeu -> etat.
    test : dict ou None
        Les mesures du test.
    sous_jeux : list de str
        Les sous-jeux.
    dossier : str
        Dossier des figures.

    Returns
    -------
    str
        Le nom du fichier ecrit.
    """
    parties = ["validation"]
    if test is not None:
        parties.append("test")
    figure, axes = nouvelle_grille(plt, len(parties), sous_jeux,
                                   f"XGBoost sans origine : matrice de confusion de l'alerte (RUL prédite ≤ {HORIZON_FIGURES}, panne dans {HORIZON_FIGURES} cycles ou moins)")
    for colonne in range(len(sous_jeux)):
        sous_jeu = sous_jeux[colonne]
        for ligne in range(len(parties)):
            axe = axes[ligne][colonne]
            if parties[ligne] == "validation":
                fiche = chercher_ligne(etats[sous_jeu]["classification"], {"modele": MODELE_FIGURES, "horizon": float(HORIZON_FIGURES)})
                legende = "validation hors pli"
            else:
                fiche = chercher_ligne(test["classification"], {"sous_jeu": sous_jeu, "modele": MODELE_FIGURES, "horizon": float(HORIZON_FIGURES)})
                legende = "test, K = 0"
            if fiche is None:
                axe.set_visible(False)
                continue
            matrice = np.array([[fiche["vn"], fiche["fp"]], [fiche["fn"], fiche["vp"]]], dtype=float)
            axe.imshow(matrice, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    couleur_texte = "black"
                    if matrice[i][j] > 0.5 * np.max(matrice):
                        couleur_texte = "white"
                    axe.text(j, i, f"{int(matrice[i][j])}", ha="center", va="center", color=couleur_texte, fontsize=12)
            axe.set_xticks([0, 1])
            axe.set_yticks([0, 1])
            axe.set_xticklabels([f"pas d'alerte\n(prédite > {HORIZON_FIGURES})", f"alerte\n(prédite ≤ {HORIZON_FIGURES})"], fontsize=8)
            axe.set_yticklabels([f"sain\n(vraie > {HORIZON_FIGURES})", f"à retirer\n(vraie ≤ {HORIZON_FIGURES})"], fontsize=8)
            axe.set_xlabel("décision du modèle")
            axe.set_ylabel("réalité")
            axe.set_title(f"{sous_jeu} : {legende}\nrappel {pourcentage(fiche['rappel'])}, précision {pourcentage(fiche['precision'])}", fontsize=10)
    return enregistrer_figure(plt, figure, dossier, "matrice_de_confusion_N30.png")


def tracer_roc_et_precision_rappel(axe_roc, axe_pr, vrais, scores, couleur, style, etiquette):
    """
    Ajoute une courbe ROC et une courbe precision-rappel (score : plus il est haut, plus le moteur est jugé urgent) a deux panneaux.

    Parameters
    ----------
    axe_roc, axe_pr : matplotlib.axes.Axes
        Les deux panneaux.
    vrais : array-like
        Les etiquettes 0 / 1 (1 = RUL vraie <= N).
    scores : array-like
        Le score de classement (probabilite, ou -RUL predite).
    couleur : str
        Couleur de la courbe.
    style : str
        Style de ligne matplotlib.
    etiquette : str
        Libelle de la courbe.
    """
    if len(np.unique(vrais)) < 2:
        return  # une seule classe : ni ROC ni precision-rappel
    taux_fp, taux_vp, _ = roc_curve(vrais, scores)
    precisions, rappels, _ = precision_recall_curve(vrais, scores)
    auc = roc_auc_score(vrais, scores)
    precision_moyenne = average_precision_score(vrais, scores)
    axe_roc.plot(taux_fp, taux_vp, color=couleur, linestyle=style, label=f"{etiquette} (AUC {virgule(auc, 3)})")
    axe_pr.plot(rappels, precisions, color=couleur, linestyle=style, label=f"{etiquette} (PM {virgule(precision_moyenne, 3)})")


def figure_roc_precision_rappel(plt, etats, test, sous_jeux, dossier):
    """
    Courbes ROC (ligne 1) et precision-rappel (ligne 2) de l'alerte « RUL <= 30 », methode 1 et methode 2, validation et test, avec la reference aleatoire.

    Parameters
    ----------
    plt : module
        `matplotlib.pyplot`.
    etats : dict
        sous-jeu -> etat.
    test : dict ou None
        Les mesures du test.
    sous_jeux : list de str
        Les sous-jeux.
    dossier : str
        Dossier des figures.

    Returns
    -------
    str
        Le nom du fichier ecrit.
    """
    figure, axes = nouvelle_grille(plt, 2, sous_jeux,
                                   f"Alerte « RUL ≤ {HORIZON_FIGURES} » : courbes ROC (haut) et précision-rappel (bas), XGBoost sans origine")
    for colonne in range(len(sous_jeux)):
        sous_jeu = sous_jeux[colonne]
        etat = etats[sous_jeu]
        axe_roc = axes[0][colonne]
        axe_pr = axes[1][colonne]
        etiquettes = (np.asarray(etat["y"], dtype=float) <= HORIZON_FIGURES).astype(int)
        tracer_roc_et_precision_rappel(axe_roc, axe_pr, etiquettes, -np.asarray(etat["oof"][MODELE_FIGURES], dtype=float),
                                       COULEUR_VALIDATION, "-", "méthode 1, validation")
        tracer_roc_et_precision_rappel(axe_roc, axe_pr, etiquettes, etat["classifieur"]["probabilites_oof"][HORIZON_FIGURES],
                                       COULEUR_METHODE_2, "-", "méthode 2, validation")
        if test is not None and sous_jeu in test["scores"]:
            donnees = test["scores"][sous_jeu]
            etiquettes_test = (donnees["vrais"] <= HORIZON_FIGURES).astype(int)
            tracer_roc_et_precision_rappel(axe_roc, axe_pr, etiquettes_test, -donnees["predits"], COULEUR_VALIDATION, "--", "méthode 1, test")
            tracer_roc_et_precision_rappel(axe_roc, axe_pr, etiquettes_test, donnees["probabilites"][HORIZON_FIGURES],
                                           COULEUR_METHODE_2, "--", "méthode 2, test")
        axe_roc.plot([0, 1], [0, 1], color="black", linewidth=1.0, linestyle=":", label="hasard (AUC 0,5)")
        proportion = float(np.mean(etiquettes))
        axe_pr.plot([0, 1], [proportion, proportion], color="black", linewidth=1.0, linestyle=":",
                    label=f"hasard, validation ({pourcentage(proportion)})")
        if test is not None and sous_jeu in test["scores"]:
            proportion_test = float(np.mean(etiquettes_test))
            axe_pr.plot([0, 1], [proportion_test, proportion_test], color="black", linewidth=1.0, linestyle="--",
                        label=f"hasard, test ({pourcentage(proportion_test)})")
        axe_roc.set_title(f"{sous_jeu} : courbe ROC", fontsize=10)
        axe_roc.set_xlabel("taux de fausses alertes")
        axe_roc.set_ylabel("rappel (taux de pannes détectées)")
        axe_roc.legend(fontsize=6, loc="lower right")
        axe_pr.set_title(f"{sous_jeu} : courbe précision-rappel", fontsize=10)
        axe_pr.set_xlabel("rappel")
        axe_pr.set_ylabel("précision")
        axe_pr.set_ylim(0.0, 1.02)
        axe_pr.legend(fontsize=6, loc="lower left")
    return enregistrer_figure(plt, figure, dossier, "courbes_roc_et_precision_rappel_N30.png")


def ecrire_figures(etats, test, sous_jeux, dossier):
    """
    Ecrit les figures du protocole (section 9) pour XGBoost sans origine : une figure par type, un panneau par sous-jeu traite.

    Parameters
    ----------
    etats : dict
        sous-jeu -> etat (`traiter_sous_jeu`).
    test : dict ou None
        Les mesures du test (None : les panneaux de test sont omis).
    sous_jeux : list de str
        Les sous-jeux traites.
    dossier : str
        Dossier des figures (cree au besoin).

    Returns
    -------
    list de str
        Les noms des fichiers ecrits, dans l'ordre du protocole.
    """
    plt = ouvrir_matplotlib()
    noms = []
    noms.append(figure_predite_contre_vraie(plt, etats, test, sous_jeux, dossier))
    noms.append(figure_residus(plt, etats, test, sous_jeux, dossier))
    noms.append(figure_entrainement_contre_validation(plt, etats, sous_jeux, dossier))
    noms.append(figure_courbes_validation(plt, etats, sous_jeux, dossier))
    noms.append(figure_courbe_apprentissage(plt, etats, sous_jeux, dossier))
    noms.append(figure_matrice_confusion(plt, etats, test, sous_jeux, dossier))
    noms.append(figure_roc_precision_rappel(plt, etats, test, sous_jeux, dossier))
    return noms


# ---------------------------------------------------------------------------------------------------
# Un sous-jeu de bout en bout (etapes A, B, C)
# ---------------------------------------------------------------------------------------------------

def traiter_sous_jeu(sous_jeu, dossier_modeles, nb_essais_optuna):
    """
    Etapes A, A', B, B' et C pour un sous-jeu : choix, Optuna, validation croisee, courbes, suivi court, entrainement, ecriture.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    dossier_modeles : str
        Dossier ou ecrire les artefacts.
    nb_essais_optuna : int
        Nombre d'essais Optuna par modele (0 : pas de recherche, reglages finaux du projet).

    Returns
    -------
    dict
        "fenetre", "familles", "ablation", "courbe_validation", "optuna", "hyperparametres", "courbe_apprentissage",
        "suivi_court", les cles de `etape_modeles`, plus "y", "groups", "moyenne_y", "mediane_y".
    """
    afficher(f"=== {sous_jeu} ===")
    debut = time.perf_counter()
    contexte = so.preparer_contexte_sans_origine(sous_jeu)
    y = contexte["y"]
    groups = contexte["groups"]
    tableaux = {}
    for fenetre in so.FENETRES_CANDIDATES:
        tableaux[fenetre] = so.calculer_variables(contexte["train"], contexte["capteurs"], fenetre)
    # les plis ne dependent que du nombre de lignes et des moteurs : les memes pour toutes les variantes et tous les modeles
    plis = calculer_plis(tableaux[so.FENETRES_CANDIDATES[0]], y, groups, n_splits=N_PLIS, random_state=GRAINE_PLIS)
    afficher(f"  {len(y)} lignes, {groups.nunique()} moteurs, {len(contexte['capteurs'])} capteurs gardes")

    afficher("  A. choix de W et des familles (validation croisee, XGBoost)")
    debut_choix = time.perf_counter()
    fenetre, familles, ablation, courbe_validation = etape_choix(sous_jeu, tableaux, contexte["capteurs"], y, groups, plis)
    duree_choix = time.perf_counter() - debut_choix
    afficher(f"  retenu : {texte_variante(fenetre, familles)} ({duree_choix:.0f} s)")
    colonnes = so.colonnes_variables(contexte["capteurs"], fenetre, familles)
    X = tableaux[fenetre][colonnes]

    # --- A' : Optuna, en validation croisee seulement ---
    optuna_resultats = []
    hyperparametres = {}
    if nb_essais_optuna > 0:
        afficher(f"  A'. Optuna ({nb_essais_optuna} essais par modele, validation croisee seulement)")
        for modele in so.MODELES_SANS_ORIGINE:
            recherche = etape_optuna_sans_origine(sous_jeu, modele, X, y, groups, plis, nb_essais_optuna)
            optuna_resultats.append(recherche)
            hyperparametres[modele] = recherche["hyperparametres_adoptes"]
            afficher(f"    {modele} : RMSE {recherche['rmse_reference']:.3f} -> {recherche['rmse_meilleur']:.3f} "
                     f"(gain {recherche['gain_rmse']:+.3f}, p={recherche['p_wilcoxon']:.3g}), adopte={recherche['adopte']} "
                     f"({recherche['duree_s']:.0f} s)")

    afficher("  B et C. validation croisee finale, references, entrainement, ecriture")
    etat = etape_modeles(sous_jeu, contexte, tableaux, fenetre, familles, plis, dossier_modeles, hyperparametres)

    # --- nouvelles etapes du protocole (7, 5, 4) : elles ne touchent ni aux modeles ecrits ni aux choix ; XGBoost garde ses reglages ---
    afficher("  B. importance des variables : permutation hors pli (XGBoost)")
    debut_etape = time.perf_counter()
    lignes_permutation = []
    for modele in MODELES_PERMUTATION:
        lignes_permutation = lignes_permutation + importance_par_permutation(
            sous_jeu, modele, X, y, etat["modeles_par_pli"][modele], plis)
    etat["importance"] = fusionner_importances(etat["importance_gain"], lignes_permutation)
    duree_importance = time.perf_counter() - debut_etape
    afficher(f"    {duree_importance:.0f} s")

    afficher("  B. courbes de validation sur max_depth et n_estimators (XGBoost)")
    debut_etape = time.perf_counter()
    etat["courbes_reglages"] = etape_courbes_validation_reglages(sous_jeu, X, y, groups, plis, hyperparametres.get("xgboost_sans_origine"))
    duree_courbes = time.perf_counter() - debut_etape
    afficher(f"    {duree_courbes:.0f} s")

    afficher("  B. classifieur dedie (methode 2) pour N = 15, 30, 50")
    etat["classifieur"] = etape_classifieur_sans_origine(sous_jeu, X, y, groups, etat["oof"]["xgboost_sans_origine"])
    afficher(f"    {etat['classifieur']['duree_s']:.0f} s")

    afficher("  B. courbe d'apprentissage (XGBoost et LightGBM)")
    debut_etape = time.perf_counter()
    courbe_apprentissage = etape_courbe_apprentissage_sans_origine(
        sous_jeu, "xgboost_sans_origine", X, y, groups, plis, hyperparametres.get("xgboost_sans_origine"))
    afficher(f"    baisse du RMSE de validation entre 3/4 et tous les moteurs : {courbe_apprentissage['baisse_derniere_etape']:+.3f}")
    etat["courbe_apprentissage_lightgbm"] = etape_courbe_apprentissage_sans_origine(
        sous_jeu, "lightgbm_sans_origine", X, y, groups, plis, hyperparametres.get("lightgbm_sans_origine"))
    duree_apprentissage = time.perf_counter() - debut_etape
    afficher(f"    LightGBM : baisse {etat['courbe_apprentissage_lightgbm']['baisse_derniere_etape']:+.3f} ; {duree_apprentissage:.0f} s au total")
    etat["durees_nouvelles_etapes_s"] = {"importance": float(duree_importance), "courbes_reglages": float(duree_courbes),
                                         "classifieur": float(etat["classifieur"]["duree_s"]),
                                         "courbe_apprentissage": float(duree_apprentissage)}

    afficher("  B'. suivi court en validation croisee (les L derniers vols)")
    suivi_court = etape_suivi_court_validation_sans_origine(
        sous_jeu, contexte, fenetre, familles, etat["modeles_par_pli"], etat["oof"], plis, y, groups)
    afficher(f"    nombre minimal de vols fiable (XGBoost, regle) : {suivi_court['nb_vols_min']}")
    etat["modeles_par_pli"] = None  # libere la memoire : plus utile

    etat["fenetre"] = fenetre
    etat["familles"] = familles
    etat["ablation"] = ablation
    etat["courbe_validation"] = courbe_validation
    etat["optuna"] = optuna_resultats
    etat["hyperparametres"] = hyperparametres
    etat["courbe_apprentissage"] = courbe_apprentissage
    etat["suivi_court"] = suivi_court
    etat["duree_choix_s"] = float(duree_choix)
    etat["y"] = y.to_numpy(dtype=float)
    etat["groups"] = groups.to_numpy()
    etat["moyenne_y"] = float(np.mean(y))
    etat["mediane_y"] = float(np.median(y))
    etat["nb_lignes_train"] = int(len(y))
    etat["nb_moteurs_train"] = int(groups.nunique())
    etat["capteurs"] = list(contexte["capteurs"])
    etat["duree_totale_s"] = float(time.perf_counter() - debut)
    return etat


# ---------------------------------------------------------------------------------------------------
# Ecriture des resultats
# ---------------------------------------------------------------------------------------------------

def mesurer_nb_vols_min_global(etats, sous_jeux):
    """
    NB_VOLS_MIN_FIABLE mesure : le plus grand des L des sous-jeux (le plus prudent), et sa concordance avec la constante de src/.

    Parameters
    ----------
    etats : dict
        sous-jeu -> resultat de `traiter_sous_jeu` (cle "suivi_court").
    sous_jeux : list de str
        Les sous-jeux traites.

    Returns
    -------
    dict
        "par_sous_jeu" (L de chaque sous-jeu, None si aucun L ne convient), "mesure" (int ou None), "constante" (valeur de
        `so.NB_VOLS_MIN_FIABLE`), "tous_les_sous_jeux" (bool), "concordance" (bool ou None si les 4 sous-jeux ne sont pas
        tous traites), "texte" (phrase pour le journal et le rapport).
    """
    par_sous_jeu = {}
    mesure = None
    une_absence = False
    for sous_jeu in sous_jeux:
        valeur = etats[sous_jeu]["suivi_court"]["nb_vols_min"]
        par_sous_jeu[sous_jeu] = valeur
        if valeur is None:
            une_absence = True
        elif mesure is None or valeur > mesure:
            mesure = valeur
    if une_absence:
        mesure = None  # au moins un sous-jeu sans taille qui convienne : aucune valeur globale
    resultat = {}
    resultat["par_sous_jeu"] = par_sous_jeu
    resultat["mesure"] = mesure
    resultat["constante"] = int(so.NB_VOLS_MIN_FIABLE)
    resultat["tous_les_sous_jeux"] = bool(len(sous_jeux) == len(SOUS_JEUX))
    resultat["concordance"] = None
    if resultat["tous_les_sous_jeux"]:
        resultat["concordance"] = bool(mesure == resultat["constante"])
    resultat["texte"] = f"par sous-jeu {par_sous_jeu}, mesure {mesure}, constante de src/sans_origine.py {resultat['constante']}"
    return resultat


def corriger_holm(comparaisons):
    """
    Ajoute a chaque comparaison faite la p-valeur corrigee de Holm (famille = toutes les comparaisons faites ensemble).

    Pourquoi : on compare plusieurs modeles sur plusieurs sous-jeux ; a seuil 0,05 sans correction, quelques « differences
    significatives » apparaissent par hasard. Holm : tri croissant des p, p_corrigee(i) = max sur j <= i de min(1, (m - j) x p(j))
    avec j compte depuis 0 et m le nombre de comparaisons.

    Parameters
    ----------
    comparaisons : list de dict
        Lignes de `test_compare_actuels` ; celles avec "fait" vrai ont "p_valeur_wilcoxon". Modifiees sur place.

    Returns
    -------
    int
        Le nombre de comparaisons de la famille (m).
    """
    faites = []
    for fiche in comparaisons:
        if fiche.get("fait"):
            faites.append(fiche)
    taille = len(faites)
    ordre = sorted(faites, key=_p_wilcoxon_de)
    maximum = 0.0
    for rang in range(taille):
        brute = float(ordre[rang]["p_valeur_wilcoxon"])
        corrigee = min(1.0, (taille - rang) * brute)
        maximum = max(maximum, corrigee)  # la correction ne doit jamais diminuer quand p augmente
        ordre[rang]["p_wilcoxon_holm"] = float(maximum)
        ordre[rang]["nb_comparaisons_famille"] = int(taille)
    return taille


def _p_wilcoxon_de(fiche):
    """Cle de tri : la p-valeur de Wilcoxon d'une comparaison."""
    return float(fiche["p_valeur_wilcoxon"])


def ecrire_csv(lignes, chemin):
    """
    Ecrit une liste de dictionnaires dans un CSV (colonnes dans l'ordre de leur premiere apparition).

    Parameters
    ----------
    lignes : list de dict
        Les lignes.
    chemin : str
        Le fichier a ecrire ; ".gz" en extension le compresse.
    """
    pd.DataFrame(lignes).to_csv(chemin, index=False)


def pourcentage(valeur):
    """
    Un nombre entre 0 et 1 en pourcentage a une decimale, virgule francaise.

    Parameters
    ----------
    valeur : float ou None
        La part.

    Returns
    -------
    str
        Par exemple "79,0 %", ou "n/a" si la valeur est absente.
    """
    if valeur is None or (isinstance(valeur, float) and np.isnan(valeur)):
        return "n/a"
    return f"{100.0 * valeur:.1f} %".replace(".", ",")


def virgule(valeur, decimales=2):
    """
    Un nombre avec une virgule decimale (lecture francaise).

    Parameters
    ----------
    valeur : float
        Le nombre.
    decimales : int, optionnel
        Nombre de decimales.

    Returns
    -------
    str
        Par exemple "12,34".
    """
    return f"{valeur:.{decimales}f}".replace(".", ",")


def virgule_signee(valeur, decimales=2):
    """
    Un nombre avec son signe explicite et une virgule decimale (gains et ecarts).

    Parameters
    ----------
    valeur : float
        Le nombre.
    decimales : int, optionnel
        Nombre de decimales.

    Returns
    -------
    str
        Par exemple "+0,38" ou "-1,20".
    """
    return f"{valeur:+.{decimales}f}".replace(".", ",")


def texte_p_valeur(valeur):
    """
    Une p-valeur a trois chiffres significatifs, virgule decimale (notation scientifique si tres petite).

    Parameters
    ----------
    valeur : float
        La p-valeur.

    Returns
    -------
    str
        Par exemple "0,0419" ou "1,01e-4".
    """
    return f"{float(valeur):.3g}".replace(".", ",")


def ligne_resume(tableau, sous_jeu, k, modele):
    """
    Trouve la ligne d'un tableau de resume pour un sous-jeu, un K et un modele (None si absente).

    Parameters
    ----------
    tableau : list de dict
        Les lignes de resume du test.
    sous_jeu, k, modele : str, int, str
        La ligne voulue.

    Returns
    -------
    dict ou None
        La ligne, ou None.
    """
    for ligne in tableau:
        if ligne["sous_jeu"] == sous_jeu and ligne["k"] == k and ligne["modele"] == modele:
            return ligne
    return None


def lignes_tableau_protocole(contexte):
    """
    Les lignes du tableau « protocole, etape par etape » du README : fait, partiel ou non fait, et pourquoi, sans rien annoncer de non fait.

    Parameters
    ----------
    contexte : dict
        Tout ce que le script a mesure (voir `main`).

    Returns
    -------
    list de str
        Les lignes du tableau Markdown (en-tete comprise).
    """
    test_fait = contexte["test"] is not None
    optuna_fait = contexte["nb_essais_optuna"] > 0
    lignes = []
    lignes.append("| Étape (docs/protocole_evaluation.md) | État | Détail |")
    lignes.append("|---|---|---|")
    lignes.append("| §1 Cadre : validation croisée par moteur, mêmes plis | Fait, avec un écart à §1.3 | GroupKFold 5 plis, mélange, graine 42 (`calculer_plis` vérifie qu'aucun moteur n'est des deux côtés) ; mêmes plis pour toutes les variantes, tous les modèles et toutes les références. **Écart** : la préparation (K-Means des régimes, normalisation, capteurs retirés) est apprise sur tout le train du sous-jeu AVANT la validation croisée, comme le reste du projet (voir `PROTOCOLE_VALIDATION` de `scripts/generer_predictions_arbres.py`), et non refaite dans chaque pli : la validation est très légèrement optimiste. |")
    if test_fait:
        lignes.append("| §1 Test officiel jamais utilisé pour choisir | Fait | Le test n'est lu qu'à l'étape E, après l'écriture des modèles. Le nombre minimal de vols fiable (`NB_VOLS_MIN_FIABLE`) est fixé en validation croisée par une règle écrite avant la mesure (voir « Suivi court ») ; le balayage du test n'en choisit rien. |")
        lignes.append("| §2 Références | Fait (validation croisée) ; test : sauf Ridge | Moyenne, médiane, constante 125, tirage uniforme (graine 42), Ridge sur les mêmes variables. Au test : les quatre premières seulement (Ridge n'est pas entraîné au-delà de la validation croisée). |")
    else:
        lignes.append("| §1 Test officiel jamais utilisé pour choisir | Fait (non lu dans cette exécution) | Option `--sans-test` : le test officiel n'a pas été lu. |")
        lignes.append("| §2 Références | Fait (validation croisée) ; test : non mesuré dans cette exécution | Moyenne, médiane, constante 125, tirage uniforme (graine 42), Ridge sur les mêmes variables. |")
    lignes.append("| §3 Métriques de régression | Partiel | Validation croisée (`cv_resume.csv`, moyenne ± écart-type entre plis) : RMSE, MAE, R², erreur absolue médiane, erreur max, biais, score NASA (somme et moyenne), surestimés de plus de 20 cycles, MAPE (publiée mais peu informative : la RUL vraie vaut 0 au dernier cycle d'un moteur d'entraînement). Entraînement (`diagnostic_sur_sous_apprentissage.csv`, `diagnostic_par_pli.csv`) : RMSE, MAE, R² seulement. Test (`test_resume.csv`, si lu) : RMSE, MAE, MSE, R², erreur absolue médiane, erreur max, score NASA (somme et moyenne), surestimés, alertes manquées, fausses alertes, biais ; **pas de MAPE au test**. |")
    lignes.append("| §3 Erreur par tranche de RUL | Fait | Hors pli (`cv_tranches.csv`) et au test à K = 0 (`test_tranches.csv`). |")
    if test_fait:
        lignes.append("| §4 Classification « panne dans N cycles » | Fait | N = 15, 30, 50. Méthode 1 (alerte si RUL prédite ≤ N) hors pli et au test à K = 0 : matrice de confusion, accuracy avec la proportion de positifs, précision, rappel, F1, AUC ROC, précision moyenne (`cv_classification.csv`, `test_classification.csv`). Méthode 2 : classifieur XGBoost dédié, réglages fixés dans le code (aucune recherche), StratifiedGroupKFold par moteur, seuil de probabilité choisi en validation (rappel minimal 0,95, précision maximale), test en rapport seulement (`cv_classifieur.csv`, `test_classifieur.csv`). Comparaison des deux méthodes : `comparaison_methodes_classification.csv`. Seuil choisi sur la validation **calculé et publié** (`cv_seuil_alerte.csv`), **non adopté** : le seuil d'alerte du produit reste 30 cycles (`SEUIL_ALERTE_DEFAUT`). **Limites** : plis du classifieur différents de ceux de la régression ; pas de test de significativité entre les deux méthodes ; classifieur non écrit sur disque (reconstruit à chaque exécution). |")
    else:
        lignes.append("| §4 Classification « panne dans N cycles » | Partiel (test non lu dans cette exécution) | Validation croisée seulement : méthode 1 (`cv_classification.csv`) et méthode 2, classifieur XGBoost dédié à réglages fixes (`cv_classifieur.csv`, `comparaison_methodes_classification.csv`). Option `--sans-test` : rien au test. |")
    lignes.append("| §5 Erreur d'entraînement contre validation | Fait, pli par pli | RMSE, MAE et R² d'entraînement et de validation de chacun des 5 plis, et diagnostic par une règle écrite avant la mesure (`diagnostic_par_pli.csv`) ; ainsi que le diagnostic global sur tout le train (`diagnostic_sur_sous_apprentissage.csv`). |")
    lignes.append("| §5 Courbe de validation | Fait (XGBoost) | Erreur d'entraînement et de validation (RMSE, MAE) selon W ∈ {10, 20, 30, 40, 50} (`courbe_validation_W.csv`), selon `max_depth` ∈ {2, 4, 6, 8, 10} puis `n_estimators` ∈ {100, 200, 400, 800} plus la valeur adoptée, un réglage à la fois, les autres réglages étant ceux adoptés (`courbes_validation_reglages.csv`). **Non fait** : courbes de validation de LightGBM ; raison : non demandé pour ce lot (coût : 5 plis × 9 valeurs d'entraînement par sous-jeu en plus). |")
    lignes.append("| §5 Courbe d'apprentissage | Fait (XGBoost et LightGBM) | Erreur selon la part des moteurs d'entraînement (1/8, 1/4, 1/2, 3/4, tous ; 3 tirages), validation sur les mêmes moteurs de chaque pli (`courbe_apprentissage.csv`, colonne `modele`). |")
    if optuna_fait:
        lignes.append(f"| §6 Optimisation des hyperparamètres | Fait (Optuna seulement) | Recherche TPE, graine {GRAINE_OPTUNA}, {contexte['nb_essais_optuna']} essais par modèle et par sous-jeu, validation croisée seulement, réglages finaux du projet en essai 0 ; adoption par une règle écrite avant la mesure (voir « Optimisation des hyperparamètres »). **Non fait** : comparaison à une recherche aléatoire ou en grille au même budget ; validation croisée imbriquée (le gain du meilleur essai est donc optimiste) ; raison : coût de calcul, non demandé pour ce lot. |")
    else:
        lignes.append("| §6 Optimisation des hyperparamètres | **Non fait dans cette exécution** | Option `--essais-optuna 0` : réglages finaux du projet repris tels quels. |")
    lignes.append("| §7 Choix de variables par ablation | Fait | W ∈ {10, 20, 30, 40, 50} puis familles, en validation croisée (`ablation_choix.csv`). **Non essayé** : EWMA, autres lissages que 5 cycles. |")
    lignes.append("| §7 Importance des variables après sélection (gain, permutation) | Fait, permutation pour XGBoost seulement | Gain total natif du modèle final (XGBoost et LightGBM) et importance par permutation hors pli (XGBoost : un `permutation_importance` par pli de validation, modèle du pli, 5 répétitions, graine 42, score RMSE) dans `importance_variables.csv`. **Non fait** : permutation de LightGBM (coût) ; valeurs de Shapley (Phase 5). |")
    if test_fait:
        lignes.append("| §8 Comparaison significative | Fait, avec correction de Holm au test | Wilcoxon apparié par moteur en validation croisée pour chaque choix ; au test, test apparié (erreur absolue par moteur, K = 0) contre XGBoost et LSTM actuels si leurs prédictions sont présentes (`test_compare_actuels.csv`), avec la p-valeur corrigée de Holm sur toute la famille de comparaisons (`p_wilcoxon_holm`). |")
    else:
        lignes.append("| §8 Comparaison significative | Fait en validation croisée ; test non lu | Wilcoxon apparié par moteur en validation croisée pour chaque choix. |")
    if contexte.get("figures"):
        lignes.append("| §9 Figures (prédite contre vraie, résidus, entraînement contre validation, courbes de validation et d'apprentissage, matrice de confusion, ROC, précision-rappel) | Fait | Sept figures, XGBoost sans origine, un panneau par sous-jeu traité (section « Figures »). La validation est « hors pli » ; le test est lu à K = 0. |")
        if not test_fait:
            lignes[-1] = ("| §9 Figures (prédite contre vraie, résidus, entraînement contre validation, courbes de validation et d'apprentissage, matrice de confusion, ROC, précision-rappel) | "
                          "Fait (validation seulement ; test non lu dans cette exécution) | Sept figures, XGBoost sans origine, un panneau par sous-jeu traité, sans panneau de test (section « Figures »). La validation est « hors pli ». |")
        lignes.append("| §9 Chaque métrique gardée ou écartée | Fait | Section « Métriques gardées ou écartées » : verdict et raison pour chaque métrique ; chiffre de cette exécution pour celles qui sont écartées (MAPE, accuracy comme critère de choix). |")
    else:
        lignes.append("| §9 Figures (prédite contre vraie, résidus, ROC, matrice de confusion) | **Non fait dans cette exécution** | Aucune figure écrite. |")
        lignes.append("| §9 Chaque métrique gardée ou écartée | **Non fait dans cette exécution** | Section absente de ce rapport. |")
    lignes.append("| Réseau sans origine (LSTM, CNN 1D) | **Non fait** | Raison : coût d'entraînement, limite assumée. Seuls les arbres sont « sans origine ». |")
    lignes.append("| Suivi court (hors protocole : mesure demandée par le second jeu blanc) | Fait | Erreur et rappel des alertes quand on ne garde que les L derniers vols, en validation croisée ; règle écrite avant la mesure ; balayage du test archivé tel quel si le test est lu (voir « Suivi court »). |")
    return lignes


def lignes_choix_et_courbes(contexte):
    """
    Les sections du README sur le choix de W, la courbe de validation, Optuna, le diagnostic pli par pli, la courbe d'apprentissage et le seuil.

    Parameters
    ----------
    contexte : dict
        Tout ce que le script a mesure (voir `main`).

    Returns
    -------
    list de str
        Les lignes Markdown.
    """
    etats = contexte["etats"]
    sous_jeux = contexte["sous_jeux"]
    texte = []
    texte.append("## Choix de W et des familles (validation croisée, XGBoost)")
    texte.append("")
    texte.append("Grille de W : 10, 20, 30, 40, 50. La grille a été étendue à 40 et 50 le 2026-12-09, parce que W = 30, retenu partout, était au bord de la première grille.")
    texte.append("")
    texte.append("| Sous-jeu | W retenu | W = 30 tient-il ? | Familles retenues | RMSE CV (XGBoost) |")
    texte.append("|---|---|---|---|---|")
    for sous_jeu in sous_jeux:
        etat = etats[sous_jeu]
        familles = "dernière valeur lissée"
        for famille in etat["familles"]:
            familles = familles + " + " + famille
        rmse_cv = ""
        for ligne in etat["cv"]:
            if ligne["modele"] == "xgboost_sans_origine":
                rmse_cv = f"{virgule(ligne['rmse_cv_moyenne'])} ± {virgule(ligne['rmse_cv_ecart_type'])}"
        if etat["fenetre"] == 30:
            tient = "oui : 40 et 50 ne satisfont pas la règle"
        else:
            tient = f"non : la règle retient W = {etat['fenetre']}"
        texte.append(f"| {sous_jeu} | {etat['fenetre']} | {tient} | {familles} | {rmse_cv} |")
    texte.append("")
    texte.append("Chaque essai (gain de RMSE, p de Wilcoxon, décision) est dans `ablation_choix.csv`.")
    texte.append("")
    plus_grand = so.FENETRES_CANDIDATES[len(so.FENETRES_CANDIDATES) - 1]
    for sous_jeu in sous_jeux:
        if etats[sous_jeu]["fenetre"] == plus_grand:
            texte.append(f"- {sous_jeu} : W = {plus_grand} est le plus grand W essayé (bord de la grille) : un W plus grand n'a pas été essayé, le gain pourrait continuer ; la grille n'a pas été étendue davantage (un W grand exige un suivi long : voir « Suivi court » et « Limites »). Décision d'équipe à tracer dans une ADR : assumer ce W, ou étendre la grille (60, 70) par une règle écrite avant une nouvelle mesure, en tenant compte du coût en suivi court et en robustesse au suivi tardif.")
    texte.append("")
    texte.append("### Courbe de validation sur W (les quatre familles de variables)")
    texte.append("")
    texte.append("| Sous-jeu | W | Variables | RMSE entraînement | RMSE validation ± écart-type | Rapport validation / entraînement |")
    texte.append("|---|---|---|---|---|---|")
    for sous_jeu in sous_jeux:
        for ligne in etats[sous_jeu]["courbe_validation"]:
            texte.append(f"| {sous_jeu} | {ligne['fenetre']} | {ligne['nb_variables']} | {virgule(ligne['rmse_entrainement_moyen'])} | "
                         f"{virgule(ligne['rmse_validation_moyen'])} ± {virgule(ligne['rmse_validation_ecart_type'])} | "
                         f"{virgule(ligne['rapport_validation_sur_entrainement'])} |")
    texte.append("")

    # --- Optuna ---
    texte.append("## Optimisation des hyperparamètres (Optuna, validation croisée seulement)")
    texte.append("")
    if contexte["nb_essais_optuna"] == 0:
        texte.append("**Non faite dans cette exécution** (`--essais-optuna 0`) : réglages finaux du projet repris tels quels.")
        texte.append("")
    else:
        texte.append("**Règle (écrite avant la mesure).** " + REGLE_OPTUNA)
        texte.append("")
        texte.append(f"Essais par modèle et par sous-jeu : {contexte['nb_essais_optuna']} (le premier est la référence) ; graine {GRAINE_OPTUNA}. Détail de chaque essai : `optuna_essais.csv` ; résumé : `optuna_resume.csv`.")
        texte.append("")
        texte.append("Espace de recherche (protocole §6, `ESPACE_OPTUNA`) :")
        texte.append("")
        for modele in so.MODELES_SANS_ORIGINE:
            descriptions = []
            for nom, genre, bas, haut, echelle_log in ESPACE_OPTUNA[modele]:
                decimales = 2
                if genre == "int":
                    decimales = 0
                borne = f"{nom} ∈ [{virgule(bas, decimales)} ; {virgule(haut, decimales)}]"
                if genre == "int":
                    borne = borne + " (entier)"
                if echelle_log:
                    borne = borne + " (échelle log)"
                descriptions.append(borne)
            texte.append(f"- {modele} : " + ", ".join(descriptions) + ".")
        texte.append("")
        texte.append("| Sous-jeu | Modèle | RMSE réglages du projet | RMSE meilleur essai | Gain | p (Wilcoxon) | Adopté | Réglages adoptés |")
        texte.append("|---|---|---|---|---|---|---|---|")
        for sous_jeu in sous_jeux:
            for recherche in etats[sous_jeu]["optuna"]:
                adopte = "non (réglages finaux du projet conservés)"
                reglages = "—"
                if recherche["adopte"]:
                    adopte = "oui"
                    reglages = json.dumps(recherche["hyperparametres_adoptes"], sort_keys=True)
                p_texte = "n/a (le meilleur essai est la référence)"
                if recherche["meilleur_essai"] != 0:
                    p_texte = texte_p_valeur(recherche['p_wilcoxon'])
                texte.append(f"| {sous_jeu} | {recherche['modele']} | {virgule(recherche['rmse_reference'], 3)} | "
                             f"{virgule(recherche['rmse_meilleur'], 3)} | {virgule_signee(recherche['gain_rmse'], 3)} | {p_texte} | {adopte} | {reglages} |")
        texte.append("")

    # --- diagnostic pli par pli ---
    texte.append("## Sur ou sous-apprentissage, pli par pli")
    texte.append("")
    texte.append("**Règle (écrite avant la mesure).** " + REGLE_DIAGNOSTIC + " Les 5 plis de chaque modèle sont dans `diagnostic_par_pli.csv` ; résumé :")
    texte.append("")
    texte.append("| Sous-jeu | Modèle | Rapport min – max entre plis | R² entraînement min – max | Plis : bon ajustement / variance / biais |")
    texte.append("|---|---|---|---|---|")
    for sous_jeu in sous_jeux:
        for modele in so.MODELES_SANS_ORIGINE:
            rapports = []
            r2 = []
            compte = {"bon ajustement": 0, "variance (sur-apprentissage)": 0, "biais (sous-apprentissage)": 0}
            for ligne in etats[sous_jeu]["diagnostic_par_pli"]:
                if ligne["modele"] == modele:
                    rapports.append(ligne["rapport_rmse_validation_sur_entrainement"])
                    r2.append(ligne["r2_entrainement"])
                    compte[ligne["diagnostic"]] = compte[ligne["diagnostic"]] + 1
            texte.append(f"| {sous_jeu} | {modele} | {virgule(min(rapports))} – {virgule(max(rapports))} | {virgule(min(r2), 3)} – {virgule(max(r2), 3)} | "
                         f"{compte['bon ajustement']} / {compte['variance (sur-apprentissage)']} / {compte['biais (sous-apprentissage)']} |")
    texte.append("")

    # --- courbe d'apprentissage ---
    texte.append("## Courbe d'apprentissage (XGBoost et LightGBM)")
    texte.append("")
    texte.append("**Règle de lecture (écrite avant la mesure).** " + REGLE_COURBE_APPRENTISSAGE)
    texte.append("")
    texte.append("| Sous-jeu | Modèle | Part des moteurs | Moteurs d'entraînement (moyenne) | RMSE entraînement | RMSE validation |")
    texte.append("|---|---|---|---|---|---|")
    courbes_modeles = [("courbe_apprentissage", "XGBoost"), ("courbe_apprentissage_lightgbm", "LightGBM")]
    for sous_jeu in sous_jeux:
        for cle_courbe, nom_courbe in courbes_modeles:
            for ligne in etats[sous_jeu][cle_courbe]["resume"]:
                texte.append(f"| {sous_jeu} | {nom_courbe} | {virgule(ligne['fraction'], 3)} | {virgule(ligne['nb_moteurs_entrainement_moyen'], 1)} | "
                             f"{virgule(ligne['rmse_entrainement_moyen'])} | {virgule(ligne['rmse_validation_moyen'])} |")
    texte.append("")
    for sous_jeu in sous_jeux:
        for cle_courbe, nom_courbe in courbes_modeles:
            courbe = etats[sous_jeu][cle_courbe]
            verdict = "plus de moteurs n'aideraient pas (courbe plate au sens de la règle)"
            if courbe["plus_de_moteurs_aideraient"]:
                verdict = "plus de moteurs aideraient"
            texte.append(f"- {sous_jeu}, {nom_courbe} : baisse du RMSE de validation entre 3/4 et tous les moteurs = {virgule_signee(courbe['baisse_derniere_etape'], 2)} cycle : {verdict}.")
    texte.append("")
    texte.append("Contrairement à l'ablation, la courbe d'apprentissage compare des tailles d'entraînement : elle ne choisit rien. Elle est dans `courbe_apprentissage.csv` (une ligne par pli, taille et tirage) et `courbe_apprentissage_resume.csv`.")
    texte.append("")

    # --- seuil d'alerte choisi en validation ---
    texte.append("## Seuil d'alerte choisi sur la validation (protocole §4), non adopté")
    texte.append("")
    texte.append("Règle du protocole : parmi les seuils qui donnent un rappel d'au moins 0,95 en validation croisée (prédictions hors pli), prendre celui qui maximise la précision. Le produit garde 30 cycles (`SEUIL_ALERTE_DEFAUT`) : ce lot ne le change pas. Le tableau dit ce que donnerait le seuil choisi, face au seuil N du projet.")
    texte.append("")
    texte.append("| Sous-jeu | Modèle | N (cycles) | Seuil choisi (RUL prédite ≤) | Précision au seuil choisi | Rappel au seuil choisi | Rappel avec seuil = N | Précision avec seuil = N |")
    texte.append("|---|---|---|---|---|---|---|---|")
    for sous_jeu in sous_jeux:
        for ligne in etats[sous_jeu]["seuils"]:
            texte.append(f"| {sous_jeu} | {ligne['modele']} | {int(ligne['horizon'])} | {virgule(ligne['seuil_alerte'], 1)} | "
                         f"{pourcentage(ligne['precision_validation'])} | {pourcentage(ligne['rappel_validation'])} | "
                         f"{pourcentage(ligne['rappel_au_seuil_du_projet'])} | {pourcentage(ligne['precision_au_seuil_du_projet'])} |")
    texte.append("")
    return texte


def rappel_avec_tout_le_suivi(etat):
    """
    Le rappel de la fenetre complete (XGBoost) lu sur la plus grande taille L testee d'un sous-jeu.

    Parameters
    ----------
    etat : dict
        Le resultat de `traiter_sous_jeu` pour un sous-jeu (cle "suivi_court", "lignes").

    Returns
    -------
    float ou None
        Le rappel ; None si aucune ligne XGBoost.
    """
    meilleure = None
    for ligne in etat["suivi_court"]["lignes"]:
        if ligne["modele"] != "xgboost_sans_origine":
            continue
        if meilleure is None or int(ligne["nb_vols"]) > int(meilleure["nb_vols"]):
            meilleure = ligne
    if meilleure is None:
        return None
    return float(meilleure["rappel_complet"])


def phrase_plancher_rappel(etats, sous_jeux):
    """
    Dit, a partir des rappels MESURES avec tout le suivi, si le plafond de 0,95 de la regle est actif ou non.

    Le seuil de rappel d'un sous-jeu vaut min(0,95 ; rappel complet - tolerance). Le plafond 0,95 n'est actif que si le rappel complet
    est au moins 0,95 + tolerance ; sinon c'est « rappel complet - tolerance » qui s'applique et 0,95 ne joue aucun role.

    Parameters
    ----------
    etats : dict
        Les etats par sous-jeu.
    sous_jeux : list de str
        Les sous-jeux traites.

    Returns
    -------
    str
        La phrase du README (valeurs lues dans les etats, rien en dur).
    """
    morceaux = []
    plafond_actif = False
    for sous_jeu in sous_jeux:
        rappel = rappel_avec_tout_le_suivi(etats[sous_jeu])
        if rappel is None:
            continue
        seuil = min(so.RAPPEL_MIN_PROTOCOLE, rappel - so.TOLERANCE_RAPPEL)
        if rappel - so.TOLERANCE_RAPPEL >= so.RAPPEL_MIN_PROTOCOLE:
            plafond_actif = True
        morceaux.append(f"{sous_jeu} {pourcentage(rappel)} (seuil de rappel appliqué : {pourcentage(seuil)})")
    liste = ", ".join(morceaux)
    if plafond_actif:
        return (f"Rappel du modèle avec tout le suivi, à la plus grande taille testée : {liste}. Pour au moins un sous-jeu le plafond de "
                f"{virgule(so.RAPPEL_MIN_PROTOCOLE)} est actif : la règle y exige le rappel du protocole.")
    return (f"Rappel du modèle avec tout le suivi, à la plus grande taille testée : {liste}. Dans cette mesure le plafond de "
            f"{virgule(so.RAPPEL_MIN_PROTOCOLE)} N'EST ACTIF POUR AUCUN sous-jeu : c'est « rappel de la fenêtre complète − {virgule(so.TOLERANCE_RAPPEL)} » qui s'applique, "
            f"parce que le modèle n'atteint pas {virgule(so.RAPPEL_MIN_PROTOCOLE)} même avec tout le suivi ; sans ce terme aucune taille ne pourrait convenir.")


def lignes_portee_suivi_court(etats, sous_jeux):
    """
    La portee de la regle du suivi court : satisfaite par construction des W + 4 vols, et ce que « fiable » veut dire.

    Des W + 4 vols (W + FENETRE_LISSAGE - 1), la prediction coupee est IDENTIQUE a celle de la fenetre complete : la regle y est donc
    satisfaite par construction, et `NB_VOLS_MIN_FIABLE` ne peut pas depasser W + 4 du plus grand W retenu.

    Parameters
    ----------
    etats : dict
        Les etats par sous-jeu (cle "fenetre" et "suivi_court").
    sous_jeux : list de str
        Les sous-jeux traites.

    Returns
    -------
    list de str
        Les lignes Markdown (un paragraphe).
    """
    morceaux = []
    for sous_jeu in sous_jeux:
        w4 = int(etats[sous_jeu]["fenetre"]) + so.FENETRE_LISSAGE - 1
        valeur = etats[sous_jeu]["suivi_court"]["nb_vols_min"]
        morceaux.append(f"{sous_jeu} : W + 4 = {w4}, L minimal mesuré {valeur}")
    texte = []
    texte.append("**Portée de la règle.** À partir de W + 4 vols (W + 5 − 1, le lissage portant sur 5 cycles), la prédiction du suivi coupé est identique à celle de la "
                 "fenêtre complète : rappel et RMSE y sont égaux à ceux de « tout le suivi », la règle est donc satisfaite PAR CONSTRUCTION pour tout L ≥ W + 4, "
                 "et `NB_VOLS_MIN_FIABLE` ne peut pas dépasser W + 4 (" + " ; ".join(morceaux) + "). Pour un sous-jeu dont le L minimal vaut W + 4, "
                 "cette valeur n'est donc pas une mesure indépendante de fiabilité : elle découle du W retenu. "
                 "**« Fiable » veut dire « proche de la fenêtre complète » (rappel et RMSE à la tolérance près), pas « rappel du protocole atteint »** : "
                 "le rappel des alertes reste inférieur à 0,95 même avec tout le suivi (voir le tableau ci-dessous).")
    return texte


def lignes_suivi_court(contexte):
    """
    La section « Suivi court » du README : regle, mesure en validation croisee, constante, balayage du test (si lu).

    Parameters
    ----------
    contexte : dict
        Tout ce que le script a mesure (voir `main`).

    Returns
    -------
    list de str
        Les lignes Markdown.
    """
    etats = contexte["etats"]
    sous_jeux = contexte["sous_jeux"]
    global_ = contexte["suivi_court_global"]
    texte = []
    texte.append("## Suivi court : combien de vols faut-il observer ?")
    texte.append("")
    texte.append("**Règle (écrite dans `src/sans_origine.py` avant la mesure).** Chaque moteur de validation est coupé à ses L derniers vols observés (L ∈ "
                 f"{list(so.VOLS_CANDIDATS)}), pour chaque cycle t ≥ L, avec le modèle du pli qui n'a jamais vu ce moteur ; la prédiction est comparée à celle de la fenêtre complète sur les mêmes lignes. "
                 f"Une taille L convient si (a) le rappel des alertes au seuil par défaut ({int(SEUIL_ALERTE_DEFAUT)} cycles) est au moins min({virgule(so.RAPPEL_MIN_PROTOCOLE)}, rappel de la fenêtre complète − {virgule(so.TOLERANCE_RAPPEL)}) "
                 f"et (b) le RMSE dépasse celui de la fenêtre complète d'au plus {int(100 * so.ECART_RELATIF_RMSE_MAX)} %. "
                 + phrase_plancher_rappel(etats, sous_jeux) + " "
                 "Le L retenu pour un sous-jeu est le plus petit qui convient ainsi que toutes les tailles plus grandes de la grille (XGBoost) ; la constante globale est le plus grand des quatre.")
    texte.append("")
    for ligne in lignes_portee_suivi_court(etats, sous_jeux):
        texte.append(ligne)
    texte.append("")
    texte.append("| Sous-jeu | L minimal (validation croisée, XGBoost) |")
    texte.append("|---|---|")
    for sous_jeu in sous_jeux:
        valeur = global_["par_sous_jeu"][sous_jeu]
        if valeur is None:
            valeur = "aucune taille de la grille ne convient"
        texte.append(f"| {sous_jeu} | {valeur} |")
    texte.append("")
    mesure = global_["mesure"]
    if mesure is None:
        texte.append("**Valeur mesurée de `NB_VOLS_MIN_FIABLE` : aucune** (au moins un sous-jeu n'a aucune taille qui convienne, ou sous-jeux non traités).")
    else:
        texte.append(f"**Valeur mesurée de `NB_VOLS_MIN_FIABLE` : {mesure} vols.**")
    texte.append("")
    if global_["concordance"] is None:
        texte.append(f"Constante de `src/sans_origine.py` : {global_['constante']} ; comparaison non faite (les quatre sous-jeux ne sont pas tous traités dans cette exécution).")
    elif global_["concordance"]:
        texte.append(f"Constante de `src/sans_origine.py` : {global_['constante']} : **identique** à la valeur mesurée.")
    else:
        texte.append(f"Constante de `src/sans_origine.py` : {global_['constante']} : **DIFFÉRENTE** de la valeur mesurée ({mesure}). Corriger la constante avant de lire le test officiel.")
    texte.append("")
    texte.append("Le rappel de la fenêtre complète (colonne « Rappel, tout le suivi ») est celui des mêmes lignes avec toute l'histoire du moteur. Mesure en validation croisée (`cv_suivi_court.csv`, XGBoost ici ; LightGBM dans le CSV) :")
    texte.append("")
    texte.append("| Sous-jeu | L | Lignes | Positifs | Rappel | Rappel, tout le suivi | RMSE | RMSE, tout le suivi | Biais | Règle (a)+(b) |")
    texte.append("|---|---|---|---|---|---|---|---|---|---|")
    for sous_jeu in sous_jeux:
        for ligne in etats[sous_jeu]["suivi_court"]["lignes"]:
            if ligne["modele"] != "xgboost_sans_origine":
                continue
            convient = "non"
            if ligne["conditions_regle_satisfaites"]:
                convient = "oui"
            texte.append(f"| {sous_jeu} | {ligne['nb_vols']} | {ligne['n_lignes']} | {ligne['nb_positifs']} | {pourcentage(ligne['rappel'])} | "
                         f"{pourcentage(ligne['rappel_complet'])} | {virgule(ligne['rmse'])} | {virgule(ligne['rmse_complet'])} | "
                         f"{virgule(ligne['biais'], 1)} | {convient} |")
    texte.append("")
    test = contexte["test"]
    if test is None:
        texte.append("Balayage du test officiel : **non fait dans cette exécution** (`--sans-test`).")
        texte.append("")
        return texte
    texte.append("### Balayage du test officiel (lu une fois, rien n'en est choisi)")
    texte.append("")
    texte.append("Chaque moteur de test qui a au moins L vols est prédit, par `predire_sans_origine`, sur ses L derniers vols ; RMSE contre la RUL vraie non plafonnée. "
                 "« Positifs » : moteurs dont la RUL vraie est ≤ 30 cycles. Brut : `test_suivi_court_brut.csv.gz` ; résumé : `test_suivi_court.csv` (XGBoost ici). "
                 "Avec peu de moteurs et peu de positifs, ces rappels sont très incertains.")
    texte.append("")
    texte.append("| Sous-jeu | L | Moteurs | RMSE | RMSE, tout le suivi (mêmes moteurs) | Biais | Positifs | Alertes manquées | Alertes manquées, tout le suivi | Rappel | Fiable (≥ constante) |")
    texte.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for ligne in test["suivi_court"]:
        if ligne["modele"] != "xgboost_sans_origine":
            continue
        fiable = "non (estimation « peu fiable »)"
        if ligne["fiable_selon_la_constante"]:
            fiable = "oui"
        texte.append(f"| {ligne['sous_jeu']} | {ligne['nb_vols']} | {ligne['nb_moteurs']} | {virgule(ligne['rmse'])} | "
                     f"{virgule(ligne['rmse_complet_memes_moteurs'])} | {virgule(ligne['biais'], 1)} | {ligne['nb_positifs']} | "
                     f"{ligne['alertes_manquees']} | {ligne['alertes_manquees_complet']} | {pourcentage(ligne['rappel'])} | {fiable} |")
    texte.append("")
    return texte


def phrase_reglages_utilises(etats, sous_jeux):
    """
    Dit, a partir des etats mesures, quels reglages ont servi a entrainer les modeles : ceux du projet ou ceux adoptes par Optuna.

    Parameters
    ----------
    etats : dict
        sous-jeu -> resultat de `traiter_sous_jeu` (cle "hyperparametres" : modele -> reglages adoptes, vide si rien n'est adopte).
    sous_jeux : list de str
        Les sous-jeux traites.

    Returns
    -------
    str
        La phrase, sans chiffre invente : comptes lus dans les etats.
    """
    adoptes = 0
    total = 0
    for sous_jeu in sous_jeux:
        for modele in so.MODELES_SANS_ORIGINE:
            total = total + 1
            if modele in etats[sous_jeu]["hyperparametres"]:
                adoptes = adoptes + 1
    if adoptes == 0:
        return "Réglages : les réglages finaux du projet (`src/config_modele.py`), aucun réglage Optuna adopté."
    if adoptes == total:
        return (f"Réglages : ceux adoptés par la recherche Optuna pour les {total} modèles (sur {total}), par la règle de la section "
                "« Optimisation des hyperparamètres » ; les réglages finaux du projet (`src/config_modele.py`) ne servent que de référence et de valeurs de départ.")
    return (f"Réglages : adoptés par Optuna pour {adoptes} modèles sur {total} (règle de la section « Optimisation des hyperparamètres »), "
            "réglages finaux du projet (`src/config_modele.py`) pour les autres.")


def ecart_max_sans_origine_par_k(resume):
    """
    Pour chaque K > 0, l'ecart maximal |RMSE au K - RMSE a K = 0 sur les memes moteurs| de la famille sans origine, et ou il se produit.

    Parameters
    ----------
    resume : list de dict
        Les lignes de `test["resume"]` (cles "k", "famille", "rmse", "rmse_k0_memes_moteurs", "sous_jeu", "modele").

    Returns
    -------
    dict
        k -> {"ecart": float, "sous_jeu": str, "modele": str}.
    """
    meilleur = {}
    for ligne in resume:
        if ligne["k"] == 0 or ligne["famille"] != "sans_origine":
            continue
        ecart = abs(float(ligne["rmse"]) - float(ligne["rmse_k0_memes_moteurs"]))
        k = int(ligne["k"])
        if k not in meilleur or ecart > meilleur[k]["ecart"]:
            meilleur[k] = {"ecart": ecart, "sous_jeu": ligne["sous_jeu"], "modele": ligne["modele"]}
    return meilleur


def moteurs_sous_w_plus_4(test, etats, sous_jeux):
    """
    Par sous-jeu et par K, le nombre de moteurs de test dont le suivi, apres troncature, tombe sous W + 4 cycles (fenetre incomplete).

    Parameters
    ----------
    test : dict
        Le resultat de l'etape E (cle "brut" : une table par sous-jeu, colonnes "k", "moteur", "nb_cycles_observes", "modele").
    etats : dict
        Les etats (cle "fenetre" : W de chaque sous-jeu).
    sous_jeux : list de str
        Les sous-jeux traites.

    Returns
    -------
    dict
        (sous_jeu, k) -> (nombre de moteurs sous W + 4, nombre de moteurs mesures).
    """
    comptes = {}
    for tableau in test["brut"]:
        if len(tableau) == 0:
            continue
        sous_jeu = str(tableau["sous_jeu"].iloc[0])
        if sous_jeu not in sous_jeux:
            continue
        seuil = int(etats[sous_jeu]["fenetre"]) + so.FENETRE_LISSAGE - 1
        un_modele = tableau[tableau["modele"] == so.MODELES_SANS_ORIGINE[0]]
        for k in TRONCATURES:
            lignes_k = un_modele[un_modele["k"] == k]
            courts = int((lignes_k["nb_cycles_observes"] < seuil).sum())
            comptes[(sous_jeu, k)] = (courts, int(len(lignes_k)))
    return comptes


def lignes_robustesse_suivi_tardif(contexte):
    """
    Le paragraphe « Limites » sur la robustesse au suivi tardif : ce que le W retenu coute, calcule a partir de test_resume.

    Le W plus grand baisse le RMSE en validation croisee mais exige plus de vols : un suivi qui commence tard (K premiers cycles retires)
    laisse moins de cycles, donc des fenetres incompletes. Les chiffres viennent de `test["resume"]` et de `test["brut"]`.

    Parameters
    ----------
    contexte : dict
        Tout ce que le script a mesure (voir `main`).

    Returns
    -------
    list de str
        Les lignes Markdown (liste vide si le test n'a pas ete lu).
    """
    test = contexte["test"]
    if test is None:
        return []
    etats = contexte["etats"]
    sous_jeux = contexte["sous_jeux"]
    ecarts = ecart_max_sans_origine_par_k(test["resume"])
    pire_k = None
    for k in ecarts:
        if pire_k is None or ecarts[k]["ecart"] > ecarts[pire_k]["ecart"]:
            pire_k = k
    fenetres = []
    for sous_jeu in sous_jeux:
        fenetres.append(f"{sous_jeu} W = {etats[sous_jeu]['fenetre']}")
    comptes = moteurs_sous_w_plus_4(test, etats, sous_jeux)
    par_k = []
    for k in sorted(ecarts):
        par_k.append(f"K = {k} : {virgule(ecarts[k]['ecart'], 3)}")
    texte = []
    texte.append(f"- **Coût du W retenu en robustesse au suivi tardif.** Le choix de W en validation croisée ({', '.join(fenetres)}) baisse le RMSE de validation, "
                 "mais un W plus grand exige plus de vols : un suivi qui commence tard laisse des fenêtres incomplètes. "
                 f"Au test, à moteurs constants, le RMSE d'un même modèle à K > 0 s'écarte de son RMSE à K = 0 d'au plus {virgule(ecarts[pire_k]['ecart'], 3)} cycle "
                 f"(K = {pire_k}, {ecarts[pire_k]['sous_jeu']}, {ecarts[pire_k]['modele']}) ; par K, écart maximal : "
                 + ", ".join(par_k) + ". "
                 f"Avec W = 30 (publication du commit {COMMIT_ANCIEN_W30}), cet écart maximal était {virgule(ECART_MAX_ANCIEN_W30, 3)} cycle : "
                 "le gain de validation croisée se paie donc en robustesse au suivi tardif. "
                 "Moteurs dont le suivi tombe sous W + 4 cycles après troncature (fenêtre incomplète) : "
                 + "; ".join(phrase_comptes_courts(comptes, sous_jeux)) + ". "
                 "Décision d'équipe à prendre : garder ce W, ou revenir à W = 30 en attendant ; la règle de choix de W n'est pas réécrite après coup.")
    return texte


def phrase_comptes_courts(comptes, sous_jeux):
    """
    Une phrase par sous-jeu : pour chaque K, moteurs sous W + 4 cycles sur moteurs mesures.

    Parameters
    ----------
    comptes : dict
        Le resultat de `moteurs_sous_w_plus_4`.
    sous_jeux : list de str
        Les sous-jeux traites.

    Returns
    -------
    list de str
        Par exemple "FD001 : K = 0 : 3/100, K = 10 : 5/100".
    """
    phrases = []
    for sous_jeu in sous_jeux:
        morceaux = []
        for k in TRONCATURES:
            if (sous_jeu, k) in comptes:
                courts, mesures = comptes[(sous_jeu, k)]
                morceaux.append(f"K = {k} : {courts}/{mesures}")
        phrases.append(f"{sous_jeu} ({', '.join(morceaux)})")
    return phrases


def phrase_provenance_etats(contexte):
    """
    Dit de quel code viennent les mesures relues en reprise, par les empreintes SHA-256, ou que l'empreinte n'a pas ete enregistree.

    Parameters
    ----------
    contexte : dict
        Le contexte du README ("provenance_etats", "empreinte_code").

    Returns
    -------
    str
        La phrase.
    """
    provenance = contexte["provenance_etats"]
    courant = contexte["empreinte_code"]
    if provenance is None:
        return ("Empreinte du code qui a produit ces mesures : non enregistrée (fichier d'états d'un ancien format) ; "
                f"code de cette exécution : `scripts/entrainer_sans_origine.py` {courant['script']}, `src/sans_origine.py` {courant['src']}.")
    ancien = provenance["empreinte_code"]
    if ancien == courant:
        verdict = "identique au code de cette exécution"
    else:
        verdict = "DIFFÉRENT du code de cette exécution"
    return (f"Code qui a produit ces mesures (SHA-256) : `scripts/entrainer_sans_origine.py` {ancien['script']}, `src/sans_origine.py` {ancien['src']} ; {verdict}.")


def lignes_fichiers_modeles(contexte):
    """
    La section « Fichiers des modeles » du README : chemin relatif au depot et empreinte SHA-256 de chaque modele, et arbre git.

    Parameters
    ----------
    contexte : dict
        Tout ce que le script a mesure (voir `main`).

    Returns
    -------
    list de str
        Les lignes Markdown (aucun chemin absolu, aucun dossier temporaire).
    """
    texte = []
    texte.append("## Fichiers des modèles")
    texte.append("")
    empreintes = contexte["empreintes"]
    ecrit_ailleurs = False
    differences = 0
    for ligne in empreintes:
        if not ligne["ecrit_dans_le_depot"]:
            ecrit_ailleurs = True
        if ligne["sha256_ecrit"] != ligne["sha256_versionne"]:
            differences = differences + 1
    if ecrit_ailleurs:
        texte.append("Cette exécution a écrit ses modèles dans un dossier de travail HORS du dépôt (non cité). L'empreinte « écrite » est celle de ce dossier ; l'empreinte « versionnée » est celle du fichier du dépôt au moment de la génération.")
    else:
        texte.append("Cette exécution a écrit ses modèles directement dans `models/sans_origine/` : l'empreinte « écrite » et l'empreinte « versionnée » sont celles du même fichier.")
    texte.append("")
    texte.append("Vérifier un modèle versionné : `shasum -a 256 models/sans_origine/<fichier>` et comparer à la colonne « versionnée ».")
    texte.append("")
    texte.append("| Fichier (relatif au dépôt) | Taille écrite | SHA-256 écrit | SHA-256 versionné | Identiques |")
    texte.append("|---|---|---|---|---|")
    for ligne in empreintes:
        taille = "n/a"
        if ligne["taille_octets"] is not None:
            taille = f"{virgule(ligne['taille_octets'] / 1e6, 2)} Mo"
        ecrit = ligne["sha256_ecrit"]
        versionne = ligne["sha256_versionne"]
        identiques = "oui"
        if ecrit != versionne:
            identiques = "non"
        if ecrit is None:
            ecrit = "absent"
        if versionne is None:
            versionne = "absent"
        texte.append(f"| `{ligne['chemin']}` | {taille} | `{ecrit}` | `{versionne}` | {identiques} |")
    texte.append("")
    if differences > 0:
        texte.append(f"{differences} fichier(s) écrit(s) par cette exécution diffèrent du fichier versionné (octets différents : date et durée d'entraînement sont dans l'artefact, même quand les prédictions sont identiques).")
        texte.append("")
    texte.append("État de l'arbre git au lancement du script, avant toute écriture (`git status --porcelain`) :")
    texte.append("")
    if contexte["arbre_non_propre"] is None:
        texte.append("état de l'arbre git inconnu (git indisponible ou hors dépôt) : la liste des fichiers modifiés n'a pas pu être établie.")
    elif len(contexte["arbre_non_propre"]) == 0:
        texte.append("arbre propre (aucune modification, aucun fichier non suivi).")
    else:
        texte.append("```text")
        for ligne in contexte["arbre_non_propre"]:
            texte.append(ligne)
        texte.append("```")
    texte.append("")
    return texte


# ---------------------------------------------------------------------------------------------------
# README : sections ajoutees (classifieur, courbes sur les reglages, importance, figures, metriques gardees ou ecartees)
# ---------------------------------------------------------------------------------------------------

DESCRIPTION_FIGURES = (
    ("rul_predite_contre_vraie.png", "RUL prédite contre RUL vraie, diagonale idéale : validation hors pli (ligne 1) et test à K = 0 (ligne 2)"),
    ("residus_selon_rul_vraie.png", "résidus (prédite moins vraie) selon la RUL vraie : validation hors pli et test à K = 0, avec la moyenne par tranche de 10 cycles"),
    ("entrainement_contre_validation_par_pli.png", "RMSE d'entraînement contre RMSE de validation, pli par pli"),
    ("courbes_de_validation.png", "courbes de validation : selon W, selon max_depth, selon n_estimators"),
    ("courbe_d_apprentissage.png", "courbe d'apprentissage (nombre de moteurs d'entraînement), XGBoost et LightGBM"),
    ("matrice_de_confusion_N30.png", "matrice de confusion de l'alerte « RUL ≤ 30 » (seuil = 30) : validation hors pli et test à K = 0"),
    ("courbes_roc_et_precision_rappel_N30.png", "courbes ROC et précision-rappel de l'alerte « RUL ≤ 30 », méthodes 1 et 2, validation et test, avec la référence aléatoire"),
)


def lignes_classification_methodes(contexte):
    """
    Les sections du README sur la classification « panne dans N cycles » : methode 1 (regression + seuil), methode 2 (classifieur dedie) et leur comparaison.

    Parameters
    ----------
    contexte : dict
        Tout ce que le script a mesure (voir `main`).

    Returns
    -------
    list de str
        Les lignes Markdown.
    """
    etats = contexte["etats"]
    sous_jeux = contexte["sous_jeux"]
    test = contexte["test"]
    texte = []
    texte.append("## Classification « panne dans N cycles » (protocole §4)")
    texte.append("")
    texte.append("Classe positive : RUL vraie ≤ N (validation : RUL plafonnée à 125 ; test : RUL vraie non plafonnée). N = 15, 30, 50. "
                 "Matrices de confusion (lignes = vrai, colonnes = prédit : vn, fp, fn, vp), accuracy avec la proportion de positifs, "
                 "précision, rappel, F1, AUC ROC et précision moyenne sont dans `cv_classification.csv` et `test_classification.csv` (méthode 1, "
                 "seuil = N), `cv_classifieur.csv` et `test_classifieur.csv` (méthode 2). La comparaison des deux méthodes est dans "
                 "`comparaison_methodes_classification.csv`.")
    texte.append("")
    texte.append("**Méthode 2 (classifieur dédié).** " + REGLE_CLASSIFIEUR)
    texte.append("")
    texte.append("Réglages du classifieur (fixés dans le code, aucune recherche) : " + json.dumps(REGLAGES_CLASSIFIEUR, sort_keys=True) + ".")
    texte.append("")
    texte.append("Limites. (1) Les plis du classifieur (StratifiedGroupKFold) ne sont pas ceux de la régression (GroupKFold) : les deux méthodes sont "
                 "comparées sur les mêmes lignes d'entraînement, mais pas avec le même découpage. (2) En validation, le seuil est choisi et les métriques "
                 "sont calculées sur les mêmes prédictions hors pli : précision et rappel au seuil choisi sont légèrement optimistes ; seul le test est "
                 "indépendant du choix. (3) Le seuil d'alerte du produit reste 30 cycles : le seuil choisi est publié, pas adopté.")
    texte.append("")

    texte.append("### Méthode 1 (alerte si RUL prédite ≤ N), XGBoost sans origine")
    texte.append("")
    texte.append("| Sous-jeu | Partie | N | Positifs | vn | fp | fn | vp | Accuracy | Précision | Rappel | F1 | AUC ROC | Précision moyenne |")
    texte.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for sous_jeu in sous_jeux:
        parties = [("validation", etats[sous_jeu]["classification"])]
        if test is not None:
            parties.append(("test K = 0", test["classification"]))
        for nom_partie, lignes in parties:
            for horizon in HORIZONS_CLASSIFICATION:
                fiche = chercher_ligne(lignes, {"sous_jeu": sous_jeu, "modele": MODELE_FIGURES, "horizon": float(horizon)})
                if fiche is None:
                    fiche = chercher_ligne(lignes, {"modele": MODELE_FIGURES, "horizon": float(horizon)})
                if fiche is None:
                    continue
                texte.append(f"| {sous_jeu} | {nom_partie} | {horizon} | {pourcentage(fiche['proportion_positifs'])} | {fiche['vn']} | {fiche['fp']} | "
                             f"{fiche['fn']} | {fiche['vp']} | {pourcentage(fiche['accuracy'])} | {pourcentage(fiche['precision'])} | "
                             f"{pourcentage(fiche['rappel'])} | {virgule(fiche['f1'], 3)} | {virgule(fiche['auc_roc'], 3)} | "
                             f"{virgule(fiche['precision_moyenne'], 3)} |")
    texte.append("")

    texte.append("### Méthode 2 (classifieur dédié), seuil de probabilité choisi en validation")
    texte.append("")
    texte.append("| Sous-jeu | Partie | N | Seuil de probabilité | Positifs | vn | fp | fn | vp | Accuracy | Précision | Rappel | F1 | AUC ROC | Précision moyenne |")
    texte.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for sous_jeu in sous_jeux:
        parties = [("validation", etats[sous_jeu]["classifieur"]["lignes"])]
        if test is not None:
            parties.append(("test K = 0", test["classifieur"]))
        for nom_partie, lignes in parties:
            for fiche in lignes:
                if fiche["sous_jeu"] != sous_jeu:
                    continue
                texte.append(f"| {sous_jeu} | {nom_partie} | {int(fiche['horizon'])} | {virgule(fiche['seuil_probabilite'], 3)} | "
                             f"{pourcentage(fiche['proportion_positifs'])} | {fiche['vn']} | {fiche['fp']} | {fiche['fn']} | {fiche['vp']} | "
                             f"{pourcentage(fiche['accuracy'])} | {pourcentage(fiche['precision'])} | {pourcentage(fiche['rappel'])} | "
                             f"{virgule(fiche['f1'], 3)} | {virgule(fiche['auc_roc'], 3)} | {virgule(fiche['precision_moyenne'], 3)} |")
    texte.append("")

    texte.append("### Méthode 1 contre méthode 2 (seuils choisis en validation : rappel minimal 0,95, précision maximale)")
    texte.append("")
    texte.append("| Sous-jeu | Partie | N | AUC (1 / 2) | Précision moyenne (1 / 2) | Rappel au seuil (1 / 2) | Précision au seuil (1 / 2) | Seuil (1, cycles / 2, probabilité) |")
    texte.append("|---|---|---|---|---|---|---|---|")
    nb_comparaisons = 0
    auc_meilleur = 0
    ap_meilleur = 0
    for sous_jeu in sous_jeux:
        for nom_partie, cle_partie in [("validation", "validation_hors_pli"), ("test K = 0", "test_k0")]:
            if cle_partie == "test_k0" and test is None:
                continue
            for horizon in HORIZONS_CLASSIFICATION:
                criteres = {"sous_jeu": sous_jeu, "partie": cle_partie, "horizon": float(horizon)}
                criteres["methode"] = "regression_seuil_choisi"
                un = chercher_ligne(contexte["comparaison_classification"], criteres)
                criteres["methode"] = "classifieur_dedie"
                deux = chercher_ligne(contexte["comparaison_classification"], criteres)
                if un is None or deux is None:
                    continue
                nb_comparaisons = nb_comparaisons + 1
                if deux["auc_roc"] > un["auc_roc"]:
                    auc_meilleur = auc_meilleur + 1
                if deux["precision_moyenne"] > un["precision_moyenne"]:
                    ap_meilleur = ap_meilleur + 1
                texte.append(f"| {sous_jeu} | {nom_partie} | {horizon} | {virgule(un['auc_roc'], 3)} / {virgule(deux['auc_roc'], 3)} | "
                             f"{virgule(un['precision_moyenne'], 3)} / {virgule(deux['precision_moyenne'], 3)} | "
                             f"{pourcentage(un['rappel'])} / {pourcentage(deux['rappel'])} | "
                             f"{pourcentage(un['precision'])} / {pourcentage(deux['precision'])} | "
                             f"{virgule(un['seuil'], 1)} / {virgule(deux['seuil'], 3)} |")
    texte.append("")
    texte.append(f"Lecture, sur {nb_comparaisons} comparaisons (sous-jeu, partie, N) : l'AUC de la méthode 2 est strictement supérieure à celle de la méthode 1 "
                 f"dans {auc_meilleur} cas, la précision moyenne dans {ap_meilleur} cas. Aucun test de significativité n'est fait entre les deux méthodes "
                 "(les plis ne sont pas les mêmes) : ces comptes décrivent, ils ne concluent pas.")
    texte.append("")
    return texte


def lignes_courbes_reglages(contexte):
    """
    La section du README sur les courbes de validation selon max_depth et n_estimators (XGBoost sans origine).

    Parameters
    ----------
    contexte : dict
        Tout ce que le script a mesure (voir `main`).

    Returns
    -------
    list de str
        Les lignes Markdown.
    """
    etats = contexte["etats"]
    texte = []
    texte.append("## Courbes de validation selon la complexité (protocole §5)")
    texte.append("")
    texte.append("XGBoost sans origine, W et familles retenus, réglages adoptés pour tout le reste ; un seul réglage varie à la fois (`max_depth` ∈ {2, 4, 6, 8, 10}, "
                 "puis `n_estimators` ∈ {100, 200, 400, 800} plus la valeur adoptée). Mêmes 5 plis que le reste ; erreur d'entraînement et de validation (RMSE, MAE), moyennes entre plis. "
                 "Pour `n_estimators`, un seul entraînement à 800 arbres par pli, puis arbres tronqués (`iteration_range`) : les n premiers arbres sont ceux d'un modèle "
                 "à n arbres (vérifié par `tests/test_sans_origine.py`). Cette courbe décrit, elle ne choisit rien : les réglages viennent d'Optuna. Détail par pli : "
                 "`courbes_validation_reglages.csv`. Marque ★ : valeur des réglages adoptés.")
    texte.append("")
    texte.append("| Sous-jeu | Réglage | Valeur | RMSE entraînement | RMSE validation ± écart-type | MAE entraînement | MAE validation |")
    texte.append("|---|---|---|---|---|---|---|")
    for sous_jeu in contexte["sous_jeux"]:
        for fiche in etats[sous_jeu]["courbes_reglages"]:
            marque = ""
            if fiche["valeur_adoptee"]:
                marque = " ★"
            texte.append(f"| {sous_jeu} | {fiche['reglage']} | {fiche['valeur']}{marque} | {virgule(fiche['rmse_entrainement_moyen'])} | "
                         f"{virgule(fiche['rmse_validation_moyen'])} ± {virgule(fiche['rmse_validation_ecart_type'])} | "
                         f"{virgule(fiche['mae_entrainement_moyen'])} | {virgule(fiche['mae_validation_moyen'])} |")
    texte.append("")
    for sous_jeu in contexte["sous_jeux"]:
        for reglage in ["max_depth", "n_estimators"]:
            meilleur = None
            adopte = None
            for fiche in etats[sous_jeu]["courbes_reglages"]:
                if fiche["reglage"] != reglage:
                    continue
                if meilleur is None or fiche["rmse_validation_moyen"] < meilleur["rmse_validation_moyen"]:
                    meilleur = fiche
                if fiche["valeur_adoptee"]:
                    adopte = fiche
            phrase = f"- {sous_jeu}, {reglage} : RMSE de validation le plus bas à {meilleur['valeur']} ({virgule(meilleur['rmse_validation_moyen'])})"
            if adopte is None:
                phrase = phrase + " ; la valeur adoptée n'est pas dans la grille."
            else:
                phrase = phrase + f" ; valeur adoptée {adopte['valeur']} ({virgule(adopte['rmse_validation_moyen'])})."
            texte.append(phrase)
    texte.append("")
    return texte


def lignes_importance(contexte):
    """
    La section du README sur l'importance des variables (gain natif du modele final, permutation hors pli).

    Parameters
    ----------
    contexte : dict
        Tout ce que le script a mesure (voir `main`).

    Returns
    -------
    list de str
        Les lignes Markdown.
    """
    etats = contexte["etats"]
    texte = []
    texte.append("## Importance des variables après sélection (protocole §7)")
    texte.append("")
    texte.append(f"Deux mesures, dans `importance_variables.csv` (toutes les variables). **Gain natif** du modèle final (celui qui est écrit) : gain total de "
                 f"chaque variable (XGBoost `total_gain`, LightGBM `gain`), en part du gain total. **Permutation hors pli** (XGBoost seulement) : sur chaque pli, "
                 f"`sklearn.inspection.permutation_importance` sur les moteurs de validation avec le modèle du pli, {NB_REPETITIONS_PERMUTATION} répétitions, "
                 f"graine {GRAINE_PERMUTATION}, score RMSE ; valeur = hausse du RMSE (cycles) quand la variable est mélangée, moyenne entre les 5 plis. "
                 "Des variables corrélées (une même grandeur peut apparaître par plusieurs capteurs et par deux familles) se partagent l'information : mélanger l'une "
                 "laisse les autres la porter, donc la permutation peut sous-estimer des variables redondantes. **Non fait** : permutation pour LightGBM (coût : une prédiction par "
                 "variable, répétition et pli) ; valeurs de Shapley (Phase 5).")
    texte.append("")
    texte.append("Dix premières variables de XGBoost sans origine, classées par permutation :")
    texte.append("")
    texte.append("| Sous-jeu | Rang | Variable | Hausse du RMSE par permutation ± écart-type entre plis | Part du gain total | Rang par gain |")
    texte.append("|---|---|---|---|---|---|")
    for sous_jeu in contexte["sous_jeux"]:
        lignes = []
        for fiche in etats[sous_jeu]["importance"]:
            if fiche["modele"] == "xgboost_sans_origine":
                lignes.append(fiche)
        classees = sorted(lignes, key=cle_rang_permutation)
        for fiche in classees[:10]:
            texte.append(f"| {sous_jeu} | {int(fiche['rang_permutation'])} | `{fiche['variable']}` | "
                         f"{virgule(fiche['hausse_rmse_permutation'], 3)} ± {virgule(fiche['hausse_rmse_ecart_type_plis'], 3)} | "
                         f"{pourcentage(fiche['part_gain'])} | {fiche['rang_gain']} |")
    texte.append("")
    texte.append("Cinq premières variables par gain natif de LightGBM sans origine :")
    texte.append("")
    texte.append("| Sous-jeu | Rang | Variable | Part du gain total |")
    texte.append("|---|---|---|---|")
    for sous_jeu in contexte["sous_jeux"]:
        lignes = []
        for fiche in etats[sous_jeu]["importance"]:
            if fiche["modele"] == "lightgbm_sans_origine":
                lignes.append(fiche)
        classees = sorted(lignes, key=cle_rang_gain)
        for fiche in classees[:5]:
            texte.append(f"| {sous_jeu} | {fiche['rang_gain']} | `{fiche['variable']}` | {pourcentage(fiche['part_gain'])} |")
    texte.append("")
    texte.append("Variable en tête de XGBoost, par permutation puis par gain :")
    texte.append("")
    for sous_jeu in contexte["sous_jeux"]:
        tete_permutation = ""
        tete_gain = ""
        for fiche in etats[sous_jeu]["importance"]:
            if fiche["modele"] != "xgboost_sans_origine":
                continue
            if int(fiche["rang_permutation"]) == 1:
                tete_permutation = fiche["variable"]
            if int(fiche["rang_gain"]) == 1:
                tete_gain = fiche["variable"]
        accord = "les deux mesures désignent la même variable"
        if tete_permutation != tete_gain:
            accord = "les deux mesures désignent des variables différentes"
        texte.append(f"- {sous_jeu} : permutation `{tete_permutation}`, gain `{tete_gain}` : {accord}.")
    texte.append("")
    return texte


def cle_rang_permutation(fiche):
    """
    Cle de tri d'une ligne d'importance : son rang par permutation.

    Parameters
    ----------
    fiche : dict
        Une ligne de `fusionner_importances`.

    Returns
    -------
    int
        Le rang par permutation.
    """
    return int(fiche["rang_permutation"])


def cle_rang_gain(fiche):
    """
    Cle de tri d'une ligne d'importance : son rang par gain natif.

    Parameters
    ----------
    fiche : dict
        Une ligne de `fusionner_importances`.

    Returns
    -------
    int
        Le rang par gain.
    """
    return int(fiche["rang_gain"])


def description_figure_sans_test(description):
    """
    La description d'une figure quand le test n'a pas ete lu : les mentions du panneau de test sont retirees.

    Parameters
    ----------
    description : str
        Description de `DESCRIPTION_FIGURES`.

    Returns
    -------
    str
        La description sans « test à K = 0 » ; « validation et test » devient « validation ».
    """
    texte = description.replace(" (ligne 1) et test à K = 0 (ligne 2)", "")
    texte = texte.replace(" et test à K = 0", "")
    texte = texte.replace("validation et test", "validation")
    return texte


def lignes_figures(contexte):
    """
    La section du README sur les figures : liens vers les fichiers ecrits (ou mention d'un dossier de travail hors du depot).

    Parameters
    ----------
    contexte : dict
        Tout ce que le script a mesure (voir `main`) ; "figures" (noms ecrits) et "figures_dans_le_depot" (bool).

    Returns
    -------
    list de str
        Les lignes Markdown.
    """
    texte = []
    texte.append("## Figures (protocole §9)")
    texte.append("")
    figures = contexte.get("figures")
    if not figures:
        texte.append("**Non faites dans cette exécution.**")
        texte.append("")
        return texte
    texte.append("XGBoost sans origine, titres et axes en français, un panneau par sous-jeu traité, sans date dans l'image (le script les réécrit à l'identique à données égales).")
    texte.append("")
    test_lu = contexte.get("test") is not None
    if contexte.get("figures_dans_le_depot"):
        for nom, description in DESCRIPTION_FIGURES:
            if not test_lu:
                description = description_figure_sans_test(description)
            if nom in figures:
                texte.append(f"- [`{nom}`](../../figures/sans_origine/{nom}) : {description}.")
    else:
        texte.append("Cette exécution a écrit ses figures dans un dossier de travail HORS du dépôt (non cité) ; fichiers écrits :")
        texte.append("")
        for nom, description in DESCRIPTION_FIGURES:
            if not test_lu:
                description = description_figure_sans_test(description)
            if nom in figures:
                texte.append(f"- `{nom}` : {description}.")
    texte.append("")
    return texte


def lignes_metriques_gardees_ou_ecartees(contexte):
    """
    La section « Metriques gardees ou ecartees » (derniere phrase du §9) : chaque metrique, son verdict et le chiffre qui le justifie.

    Les chiffres sont lus dans les mesures de cette execution, pas ecrits a la main.

    Parameters
    ----------
    contexte : dict
        Tout ce que le script a mesure (voir `main`).

    Returns
    -------
    list de str
        Les lignes Markdown.
    """
    etats = contexte["etats"]
    sous_jeux = contexte["sous_jeux"]
    # MAPE de XGBoost sans origine en validation croisee, par sous-jeu
    mape = []
    for sous_jeu in sous_jeux:
        for ligne in etats[sous_jeu]["cv"]:
            if ligne["modele"] == MODELE_FIGURES:
                mape.append(f"{sous_jeu} " + f"{float(ligne['mape_cv_moyenne']):.3g}".replace(".", ","))
    # accuracy contre la regle « ne jamais alerter » (N = 30), validation
    accuracy = []
    for sous_jeu in sous_jeux:
        fiche = chercher_ligne(etats[sous_jeu]["classification"], {"modele": MODELE_FIGURES, "horizon": float(HORIZON_FIGURES)})
        if fiche is not None:
            accuracy.append(f"{sous_jeu} {pourcentage(fiche['accuracy'])} contre {pourcentage(1.0 - fiche['proportion_positifs'])}")
    texte = []
    texte.append("## Métriques gardées ou écartées (protocole §9)")
    texte.append("")
    texte.append("Toutes les métriques ci-dessous ont été calculées avant d'être gardées ou écartées. Les chiffres cités viennent de cette exécution.")
    texte.append("")
    texte.append("| Métrique | Verdict | Pourquoi |")
    texte.append("|---|---|---|")
    texte.append("| RMSE | Gardée | Standard de la littérature C-MAPSS, critère de choix de toutes les règles de ce dossier. |")
    texte.append("| MAE | Gardée | Erreur moyenne en cycles, lisible : « on se trompe de N vols en moyenne ». |")
    texte.append("| MSE | Gardée comme étape du RMSE | Publiée au test (`test_resume.csv`), non publiée pli par pli en validation croisée : redondante avec le RMSE. |")
    texte.append("| R² | Gardée | Part de variation expliquée ; 0 = aussi bon que prédire la moyenne (`cv_resume.csv`). |")
    texte.append("| Erreur absolue médiane, erreur maximale | Gardées | La médiane montre l'erreur typique, le maximum le pire moteur (`cv_resume.csv`, `test_resume.csv`). |")
    texte.append("| Biais moyen | Gardé | Positif = surestimation moyenne, le sens dangereux ; figure des résidus. |")
    texte.append("| Score NASA | Gardé, en somme ET en moyenne par prédiction | La somme ne se compare pas entre validation (milliers de lignes) et test (un moteur par ligne) ; la moyenne par prédiction, oui. |")
    texte.append("| Surestimations de plus de 20 cycles | Gardées | Nombre de cas dangereux, lisible par un non-spécialiste. |")
    texte.append("| MAPE | **Écartée** | Divise par la RUL vraie, qui vaut 0 au dernier cycle d'un moteur d'entraînement : la valeur explose. MAPE de XGBoost sans origine en validation croisée (fraction, 1 = 100 %) : " + ", ".join(mape) + ". |")
    texte.append("| Accuracy | Gardée à titre d'information, **écartée comme critère de choix** | Les positifs sont minoritaires : une règle qui ne déclenche jamais d'alerte aurait une accuracy de 1 moins la proportion de positifs. Validation, N = 30, XGBoost sans origine contre « jamais d'alerte » : " + ", ".join(accuracy) + ". La proportion de positifs est affichée à côté dans les tableaux. |")
    texte.append("| Précision, rappel, F1 | Gardés ; le **rappel** est prioritaire | Le faux négatif (moteur laissé en vol alors qu'il allait tomber en panne) est le cas grave ; le seuil se choisit sous contrainte de rappel. |")
    texte.append("| AUC ROC | Gardée | Classe les moteurs du plus au moins urgent, indépendamment du seuil ; avec des positifs rares, elle peut rester élevée alors que la précision est faible : à lire avec la précision moyenne. |")
    texte.append("| Précision moyenne et courbe précision-rappel | Gardées | Plus informatives que la ROC quand les positifs sont rares ; la référence aléatoire est la proportion de positifs. |")
    texte.append("| Matrice de confusion | Gardée | Donne les quatre cas, dont le faux négatif. |")
    texte.append("")
    return texte


def ecrire_readme(chemin, contexte):
    """
    Ecrit le README genere : etape par etape du protocole, ce qui est fait et ce qui ne l'est pas, avec les chiffres.

    Parameters
    ----------
    chemin : str
        Le fichier README.md a ecrire.
    contexte : dict
        Tout ce que le script a mesure (voir `main`).
    """
    etats = contexte["etats"]
    test = contexte["test"]
    verification = contexte["verification"]
    detection = contexte["detection"]
    sous_jeux = contexte["sous_jeux"]
    texte = []
    texte.append("# Estimer la RUL sans connaître le premier vol (modèles « sans origine »)")
    texte.append("")
    texte.append("Fichier GÉNÉRÉ par `scripts/entrainer_sans_origine.py` : ne pas le modifier à la main.")
    texte.append("")
    texte.append("**Règle : le test officiel ne sert jamais à choisir (EX-10).** W et les familles de variables sont choisis en "
                 "validation croisée sur le train ; le test est lu une seule fois, à la fin, avec les modèles finaux déjà écrits.")
    texte.append("")
    mention_code = "."
    commit_texte = contexte["commit"]
    if contexte["commit"] is None:
        commit_texte = "inconnu (git indisponible)"
    if contexte["arbre_non_propre"] is None:
        mention_code = " (état de l'arbre git inconnu : git indisponible)."
    elif contexte["modifications_locales"]:
        mention_code = f" ({len(contexte['arbre_non_propre'])} fichier(s) modifié(s) ou non suivi(s) : liste en bas de ce fichier)."
    texte.append(f"- Date : {contexte['date']} ; code : commit {commit_texte}" + mention_code)
    mention_duree = "(machine chargée, pas une référence de vitesse)."
    if contexte["reprise"]:
        mention_duree = ("(reprise : les mesures des étapes A à B' viennent d'un fichier d'états écrit par une exécution précédente ; "
                         "la fenêtre, les familles et les réglages des modèles du dossier ont été vérifiés identiques à ceux de ces états ; "
                         "cette durée ne compte que les étapes D et E). " + phrase_provenance_etats(contexte))
    texte.append(f"- Sous-jeux traités : {', '.join(sous_jeux)} ; durée totale : {virgule(contexte['duree_s'], 0)} s " + mention_duree)
    texte.append("- Fichiers : `sans_origine.json` (tout, en valeurs agrégées), CSV bruts (une ligne par essai, par modèle, par moteur) ; "
                 "modèles dans `models/sans_origine/<SOUS_JEU>__<modele>.joblib` (chemins et empreintes SHA-256 : section « Fichiers des modèles »).")
    texte.append(f"- Versions : {contexte['versions']}.")
    texte.append("")
    texte.append("## Méthode")
    texte.append("")
    texte.append("Variables : seulement les W derniers cycles observés, après la préparation du projet (capteurs constants retirés, "
                 "normalisation par régime apprise sur le train, lissage causal sur 5 cycles). Par capteur : dernière valeur lissée "
                 "(toujours), puis moyenne, écart-type, pente (facultatifs). **Aucun numéro de cycle, aucun écart à l'état initial.** "
                 "Invariance (renumérotation, retrait des K premiers cycles) et causalité sont prouvées par `tests/test_sans_origine.py` "
                 "à 1e-9 près. Cible : RUL plafonnée à 125. Modèles : XGBoost et LightGBM. " + phrase_reglages_utilises(etats, sous_jeux))
    texte.append("")
    texte.append("**Règle de choix (écrite avant la mesure).** " + REGLE_DE_DECISION)
    texte.append("")

    # --- etape par etape du protocole ---
    texte.append("## Protocole d'évaluation, étape par étape")
    texte.append("")
    for ligne in lignes_tableau_protocole(contexte):
        texte.append(ligne)
    texte.append("")

    # --- choix, courbes, Optuna, diagnostic, seuil ---
    for ligne in lignes_choix_et_courbes(contexte):
        texte.append(ligne)
    for ligne in lignes_courbes_reglages(contexte):
        texte.append(ligne)
    for ligne in lignes_classification_methodes(contexte):
        texte.append(ligne)
    for ligne in lignes_importance(contexte):
        texte.append(ligne)

    # --- validation croisee ---
    texte.append("## Validation croisée (hors pli) et références")
    texte.append("")
    texte.append("RMSE moyen ± écart-type entre les 5 plis ; score NASA moyen par prédiction ; alertes manquées et fausses alertes sur toutes les prédictions hors pli (seuil 30 cycles). Cible : RUL plafonnée à 125, tous les cycles.")
    texte.append("")
    texte.append("| Sous-jeu | Modèle | RMSE | MAE | R² | Score NASA moyen | Surestimés > 20 (moy. par pli) | Alertes manquées | Fausses alertes |")
    texte.append("|---|---|---|---|---|---|---|---|---|")
    for sous_jeu in sous_jeux:
        for ligne in etats[sous_jeu]["cv"]:
            texte.append(f"| {sous_jeu} | {ligne['modele']} | {virgule(ligne['rmse_cv_moyenne'])} ± {virgule(ligne['rmse_cv_ecart_type'])} | "
                         f"{virgule(ligne['mae_cv_moyenne'])} | {virgule(ligne['r2_cv_moyenne'])} | {virgule(ligne['nasa_moyen_cv_moyenne'], 1)} | "
                         f"{virgule(ligne['surestimes_cv_moyenne'], 0)} | {int(ligne['alertes_manquees_hors_pli'])} | "
                         f"{int(ligne['fausses_alertes_hors_pli'])} |")
    texte.append("")
    texte.append("### Sur ou sous-apprentissage (entraînement contre validation)")
    texte.append("")
    texte.append("| Sous-jeu | Modèle | RMSE entraînement | RMSE validation | Rapport | R² entraînement | R² validation |")
    texte.append("|---|---|---|---|---|---|---|")
    for sous_jeu in sous_jeux:
        for ligne in etats[sous_jeu]["diagnostic"]:
            texte.append(f"| {sous_jeu} | {ligne['modele']} | {virgule(ligne['rmse_entrainement'])} | {virgule(ligne['rmse_validation_moyen'])} | "
                         f"{virgule(ligne['rapport_rmse_validation_sur_entrainement'])} | {virgule(ligne['r2_entrainement'], 3)} | "
                         f"{virgule(ligne['r2_validation_moyen'], 3)} |")
    texte.append("")
    texte.append("Lecture : un rapport proche de 1 = bon ajustement ; nettement au-dessus de 1 (par exemple 1,5 et plus) = écart entre entraînement et validation, signe de variance (sur-apprentissage). Le diagnostic pli par pli est dans la section « Sur ou sous-apprentissage, pli par pli ».")
    texte.append("")

    # --- test ---
    if test is None:
        texte.append("## Test officiel")
        texte.append("")
        texte.append("**Non mesuré dans cette exécution** (option `--sans-test`).")
        texte.append("")
    else:
        resume = test["resume"]
        texte.append("## Test officiel (une fois, dernier cycle observé), K premiers cycles retirés")
        texte.append("")
        texte.append("K = nombre de premiers cycles retirés (suivi qui commence en cours de vie) ; les cycles restants sont renumérotés à partir de 1. "
                     f"Pour K > 0, seuls les moteurs qui gardent au moins {CYCLES_MIN_TRONCATURE} cycles sont mesurés, **les mêmes que dans "
                     "`docs/resultats/robustesse/robustesse.json`** (nombre de moteurs vérifié égal). RMSE contre la RUL vraie NON plafonnée du fichier de vérité du test.")
        texte.append("")
        for sous_jeu in sous_jeux:
            texte.append(f"### {sous_jeu} : RMSE au test selon K")
            texte.append("")
            texte.append("| K | Moteurs | XGBoost sans origine | LightGBM sans origine | XGBoost actuel | LightGBM actuel | Ensemble LSTM actuel |")
            texte.append("|---|---|---|---|---|---|---|")
            for k in TRONCATURES:
                xgb = ligne_resume(resume, sous_jeu, k, "xgboost_sans_origine")
                lgb = ligne_resume(resume, sous_jeu, k, "lightgbm_sans_origine")
                if xgb is None:
                    continue
                cellules = []
                for modele in MODELES_ACTUELS:
                    ligne = ligne_resume(resume, sous_jeu, k, modele)
                    if ligne is None:
                        cellules.append("n/a")
                    else:
                        cellules.append(virgule(ligne["rmse"]))
                texte.append(f"| {k} | {xgb['n']} | {virgule(xgb['rmse'])} | {virgule(lgb['rmse'])} | {cellules[0]} | {cellules[1]} | {cellules[2]} |")
            texte.append("")
        texte.append("**Lecture.** Les RMSE d'une même colonne ne se comparent pas d'un K à l'autre : plus K est grand, moins il reste de moteurs (les plus longs), "
                     "et ces moteurs sont plus faciles. La comparaison honnête est « à moteurs constants » : la colonne `rmse_k0_memes_moteurs` de `test_resume.csv` "
                     "donne, pour chaque K, le RMSE du MÊME modèle à K = 0 sur les mêmes moteurs. Écart maximal entre les deux (tous sous-jeux, tous modèles de la famille), "
                     "calculé à partir de `test_resume.csv` :")
        texte.append("")
        texte.append("")
        texte.append("| K | Écart max, sans origine (cycles) | Écart max, modèles actuels (cycles) |")
        texte.append("|---|---|---|")
        for k in TRONCATURES:
            if k == 0:
                continue
            ecart_nouveau = 0.0
            ecart_actuel = 0.0
            for ligne in resume:
                if ligne["k"] != k:
                    continue
                ecart = abs(float(ligne["rmse"]) - float(ligne["rmse_k0_memes_moteurs"]))
                if ligne["famille"] == "sans_origine":
                    ecart_nouveau = max(ecart_nouveau, ecart)
                if ligne["famille"] == "actuel":
                    ecart_actuel = max(ecart_actuel, ecart)
            texte.append(f"| {k} | {virgule(ecart_nouveau, 3)} | {virgule(ecart_actuel, 2)} |")
        texte.append("")
        texte.append("### Ce que le sans origine perd à K = 0 (dernier cycle, tous les moteurs)")
        texte.append("")
        texte.append("| Sous-jeu | XGBoost sans origine | XGBoost actuel | Écart | Score NASA sans origine | Score NASA actuel |")
        texte.append("|---|---|---|---|---|---|")
        for sous_jeu in sous_jeux:
            nouveau = ligne_resume(resume, sous_jeu, 0, "xgboost_sans_origine")
            actuel = ligne_resume(resume, sous_jeu, 0, "xgboost_phase3")
            if actuel is None:
                texte.append(f"| {sous_jeu} | {virgule(nouveau['rmse'])} | n/a | n/a | {virgule(nouveau['score_nasa'], 1)} | n/a |")
            else:
                texte.append(f"| {sous_jeu} | {virgule(nouveau['rmse'])} | {virgule(actuel['rmse'])} | {virgule_signee(nouveau['rmse'] - actuel['rmse'], 2)} | "
                             f"{virgule(nouveau['score_nasa'], 1)} | {virgule(actuel['score_nasa'], 1)} |")
        texte.append("")
        texte.append("### Test apparié, K = 0 (erreur absolue par moteur, Wilcoxon)")
        texte.append("")
        faits = 0
        for fiche in test["comparaison_actuels"]:
            if fiche["fait"]:
                faits = faits + 1
                texte.append(f"- {fiche['sous_jeu']} : {fiche['modele']} contre {fiche['actuel']} : différence moyenne {virgule_signee(fiche['difference_moyenne'], 2)} cycle, "
                             f"p (Wilcoxon) = {texte_p_valeur(fiche['p_valeur_wilcoxon'])}, corrigée de Holm ({fiche['nb_comparaisons_famille']} comparaisons) = {texte_p_valeur(fiche['p_wilcoxon_holm'])}.")
        if faits == 0:
            texte.append("- Non fait : `sorties/predictions/` absent (non versionné), donc pas de prédictions par moteur des modèles actuels.")
        texte.append("")
        texte.append("### Intervalle (quantile à 90 % des erreurs hors pli, par tranche de RUL prédite), couverture mesurée au test")
        texte.append("")
        texte.append("| Sous-jeu | K | Modèle | Couverture | Largeur moyenne | Couverture si RUL vraie ≤ 125 | Couverture si RUL vraie > 125 |")
        texte.append("|---|---|---|---|---|---|---|")
        for fiche in test["intervalles"]:
            if fiche["k"] not in (0, 100):
                continue
            texte.append(f"| {fiche['sous_jeu']} | {fiche['k']} | {fiche['modele']} | {pourcentage(fiche['couverture'])} | "
                         f"{virgule(fiche['largeur_moyenne'], 1)} | {pourcentage(fiche['couverture_rul_au_plus_125'])} (n = {fiche['nb_rul_au_plus_125']}) | "
                         f"{pourcentage(fiche['couverture_rul_au_dessus_125'])} (n = {fiche['nb_rul_au_dessus_125']}) |")
        texte.append("")
        texte.append("Visée : 90 %. La couverture au test est publiée telle quelle, rien n'a été réglé dessus ; la sous-couverture est attendue pour les moteurs dont la vraie RUL dépasse 125 (la cible d'entraînement est plafonnée).")
        texte.append("")

    # --- suivi court ---
    for ligne in lignes_suivi_court(contexte):
        texte.append(ligne)

    # --- verification du choix automatique ---
    texte.append("## Choix automatique du sous-jeu : vérification sans toucher au test")
    texte.append("")
    texte.append("Règle (`src.sans_origine.detecter_sous_jeu`) : chaque ligne est rangée dans le régime de vol le plus proche (six centres appris par la préparation du projet sur FD004) ; au moins 2 régimes visités : **FD004** (six régimes, deux modes de panne) ; un seul régime et au moins 10 cycles : **FD003** (un régime, deux modes de panne) ; un seul régime et moins de 10 cycles, ou plus de 10 % de lignes loin de tout régime connu : **ambigu**, FD004 proposé (le plus général).")
    texte.append("")
    if len(verification) == 0:
        texte.append("Vérification des modèles non faite dans cette exécution (FD001 et FD003, ou FD002 et FD004, pas tous traités).")
    else:
        texte.append("Modèle de FD003 sur les moteurs d'ENTRAÎNEMENT de FD001 (jamais vus), de FD004 sur ceux de FD002 (les deux choix automatiques), puis le repli « ambigu » : modèle de FD004 sur les moteurs de FD001 et de FD003 (un seul régime). Référence : le modèle du sous-jeu lui-même en validation croisée (hors pli). Toutes les lignes (tous les cycles), cible plafonnée à 125. La colonne « Prédictions » dit d'où viennent les prédictions (`modele_de_X_sur_Y` : le modèle de X appliqué aux moteurs de Y ; `modele_de_Y_hors_pli` : la référence) :")
        texte.append("")
        texte.append("| Moteurs | Modèle | Prédictions | RMSE | MAE | Score NASA | Surestimés > 20 | RMSE si RUL ≤ 30 |")
        texte.append("|---|---|---|---|---|---|---|---|")
        for ligne in verification:
            if ligne["modele"] == "coherence":
                continue
            texte.append(f"| {ligne['cible']} | {ligne['modele']} | {ligne['predictions']} | {virgule(ligne['rmse'])} | {virgule(ligne['mae'])} | "
                         f"{virgule(ligne['score_nasa'], 0)} | {ligne['nb_surestimes']} | {virgule(ligne['rmse_rul_vraie_au_plus_30'])} |")
    texte.append("")
    texte.append("### Détection du sous-jeu sur les moteurs d'entraînement, selon le nombre de premiers cycles vus")
    texte.append("")
    texte.append("| Sous-jeu réel | Réponse attendue | Cycles vus | Moteurs | Bonne réponse | Ambigus | Fausses (non ambiguës) |")
    texte.append("|---|---|---|---|---|---|---|")
    for ligne in detection:
        texte.append(f"| {ligne['sous_jeu_reel']} | {ligne['sous_jeu_attendu']} | {ligne['cycles_vus']} | {ligne['nb_moteurs']} | "
                     f"{ligne['bonne_reponse']} | {ligne['ambigus']} | {ligne['fausses_non_ambigues']} |")
    texte.append("")
    texte.append("**Limites de la règle.** (1) Moins de 10 cycles : impossible de compter les régimes, la détection est ambiguë et FD004 est proposé. "
                 "(2) Elle ne voit que les réglages de vol : le mode de panne (HPC ou ventilateur) n'est pas détectable, donc FD001 et FD002 (un seul mode de panne) ne sont jamais proposés, au profit de FD003 et FD004 qui contiennent les deux modes. "
                 "(3) Un moteur de FD002 ou FD004 qui n'a visité qu'un régime sur plus de 10 cycles serait pris pour FD003 : la probabilité est négligeable avec des régimes tirés au hasard (6 × (1/6)^10), mais non nulle si un moteur reste longtemps dans un régime. "
                 "(4) Les centres viennent de FD004 : des réglages d'un autre appareil sortent des six régimes (lignes « inconnues »). "
                 "(5) La vérification porte sur les moteurs d'entraînement (cible plafonnée à 125, tous les cycles), pas sur le test officiel. "
                 "(6) La comparaison n'est pas tout à fait équitable : le modèle de FD003 (ou de FD004) est entraîné sur tous les moteurs de son train (100 pour FD003), alors que la référence « modèle du sous-jeu hors pli » l'est sur environ 80 % des moteurs du sien : le coût du choix automatique est donc légèrement SOUS-estimé.")
    texte.append("")

    # --- figures, metriques gardees ou ecartees ---
    for ligne in lignes_figures(contexte):
        texte.append(ligne)
    for ligne in lignes_metriques_gardees_ou_ecartees(contexte):
        texte.append(ligne)

    # --- fichiers ---
    for ligne in lignes_fichiers_modeles(contexte):
        texte.append(ligne)
    texte.append("## Limites et ce qui n'est pas fait")
    texte.append("")
    texte.append("- Un suivi de moins de W + 4 cycles donne des fenêtres incomplètes ; `predire_sans_origine` l'écrit dans `avertissements` et dans `fiabilite` (« peu fiable » sous `NB_VOLS_MIN_FIABLE` vols). À l'entraînement les fenêtres incomplètes n'existent qu'en début de vie : un moteur déjà usé observé depuis 3 cycles est hors de ce que le modèle a vu ; aucun entraînement sur des suivis coupés n'a été essayé.")
    for ligne in lignes_robustesse_suivi_tardif(contexte):
        texte.append(ligne)
    texte.append("- Le test à K > 0 ne couvre que les suivis d'au moins 30 cycles ; le suivi plus court est couvert par le balayage « suivi court » (si le test a été lu).")
    texte.append("- Aucun réseau (LSTM, CNN 1D) sans origine ; pas de comparaison de l'optimisation à une recherche aléatoire ou en grille ; pas de validation croisée imbriquée ; pas de courbes de validation de LightGBM ; pas de permutation pour LightGBM ; pas de test de significativité entre la méthode 1 et la méthode 2 de classification.")
    texte.append("- Le seuil d'alerte choisi en validation (régression comme classifieur) est calculé mais non adopté (le produit garde 30 cycles). Le classifieur dédié n'est pas écrit sur disque : il est entraîné à chaque exécution, avec des réglages fixés sans recherche.")
    texte.append("- Le choix de W et des familles est fait avec XGBoost seul puis appliqué à LightGBM ; il est fait sous-jeu par sous-jeu, une seule fois, W avant les familles. L'optimisation des hyperparamètres vient après ce choix (variables d'abord, réglages ensuite).")
    texte.append("- À K = 0 le sans origine perd face aux modèles actuels (voir le tableau « Ce que le sans origine perd ») : c'est le prix de ne pas connaître l'état neuf. La couverture de l'intervalle au test est inférieure à 90 % dans plusieurs sous-jeux (surtout quand la vraie RUL dépasse 125).")
    texte.append("- Les modèles XGBoost peuvent donner des chiffres légèrement différents selon la machine et le nombre de coeurs (sous-échantillonnage ; voir le commentaire de `configuration_version_retenue` dans `scripts/generer_predictions_arbres.py`).")
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write("\n".join(texte) + "\n")


# ---------------------------------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------------------------------

def main(argv=None):
    """
    Lance tout le protocole et ecrit les modeles et les resultats.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Arguments de la ligne de commande (None : sys.argv).

    Returns
    -------
    int
        0 si tout s'est bien passe.
    """
    parseur = argparse.ArgumentParser(description="Entraine et evalue les modeles sans origine (RUL sans le premier vol).")
    parseur.add_argument("--sous-jeux", nargs="+", default=list(SOUS_JEUX), choices=list(SOUS_JEUX), help="sous-jeux a traiter (defaut : les quatre)")
    parseur.add_argument("--dossier-sortie", default=DOSSIER_SORTIE_DEFAUT, help="dossier des resultats (JSON, CSV, README)")
    parseur.add_argument("--dossier-modeles", default=DOSSIER_MODELES_DEFAUT, help="dossier des artefacts .joblib")
    parseur.add_argument("--dossier-figures", default=None,
                         help="dossier des figures PNG (defaut : docs/figures/sans_origine si --dossier-sortie est le defaut, sinon <dossier-sortie>/figures)")
    parseur.add_argument("--sans-test", action="store_true", help="s'arrete avant le test officiel")
    parseur.add_argument("--sauver-etats", default=None, help="fichier (hors depot) ou ecrire les mesures des etapes A a B' ; permet de relancer sans les refaire")
    parseur.add_argument("--reprendre-etats", default=None, help="fichier ecrit par --sauver-etats : saute les etapes A a B' et passe a D et E")
    parseur.add_argument("--essais-optuna", type=int, default=N_ESSAIS_OPTUNA,
                         help=f"essais Optuna par modele et par sous-jeu (defaut {N_ESSAIS_OPTUNA} ; 0 : pas de recherche)")
    arguments = parseur.parse_args(argv)

    debut = time.perf_counter()
    # etat de git lu AVANT toute ecriture : sinon les sorties de ce script passent pour des modifications du code
    commit = lire_git(["rev-parse", "--short", "HEAD"])
    arbre_non_propre = lister_arbre_non_propre()
    os.makedirs(arguments.dossier_sortie, exist_ok=True)
    sous_jeux = list(arguments.sous_jeux)

    # --- etapes A, B, C par sous-jeu ---
    etats = {}
    provenance_etats = None
    if arguments.reprendre_etats is not None:
        etats, provenance_etats = lire_fichier_etats(arguments.reprendre_etats)
        sous_jeux = sorted(etats)
        manquantes = []
        for sous_jeu in sous_jeux:
            for cle in ["importance", "courbes_reglages", "classifieur", "courbe_apprentissage_lightgbm"]:
                if cle not in etats[sous_jeu]:
                    manquantes.append(f"{sous_jeu}:{cle}")
        if len(manquantes) > 0:
            afficher(f"ERREUR reprise : ces mesures (classifieur, courbes de validation, importance) manquent dans le fichier d'etats : {manquantes}. "
                     "Relancer sans --reprendre-etats.")
            return 2
        ecarts_reprise = verifier_modeles_contre_etats(etats, sous_jeux, arguments.dossier_modeles)
        if len(ecarts_reprise) > 0:
            for ecart in ecarts_reprise:
                afficher(f"ERREUR reprise : {ecart}")
            afficher("Les modeles du dossier ne correspondent pas aux mesures relues : reprise refusee.")
            return 2
        afficher(f"Mesures des etapes A a B' relues ({sous_jeux}) : fenetre, familles et reglages des artefacts verifies identiques")
    else:
        for sous_jeu in sous_jeux:
            etats[sous_jeu] = traiter_sous_jeu(sous_jeu, arguments.dossier_modeles, arguments.essais_optuna)
        if arguments.sauver_etats is not None:
            provenance_etats = {"empreinte_code": empreinte_du_code(), "date": datetime.date.today().isoformat()}
            with open(arguments.sauver_etats, "wb") as fichier:
                pickle.dump({"etats": etats, "provenance": provenance_etats}, fichier)

    # --- NB_VOLS_MIN_FIABLE : mesure en validation croisee, comparee a la constante de src/ AVANT toute lecture du test ---
    suivi_court_global = mesurer_nb_vols_min_global(etats, sous_jeux)
    afficher(f"=== suivi court : {suivi_court_global['texte']} ===")
    if suivi_court_global["concordance"] is False:
        afficher("ERREUR : la constante NB_VOLS_MIN_FIABLE de src/sans_origine.py ne redonne pas la mesure de validation croisee.")
        if not arguments.sans_test:
            afficher("Arret AVANT l'etape E : corriger la constante, puis relancer (le test officiel n'a pas ete lu).")
            return 2

    # --- etape D : verification du choix automatique (train seulement) ---
    afficher("=== D. choix automatique du sous-jeu ===")
    verification = etape_verification_choix(etats, arguments.dossier_modeles)
    detection = etape_detection()

    # --- etape E : test officiel, une seule fois ---
    test = None
    if not arguments.sans_test:
        afficher("=== E. test officiel ===")
        robustesse_json = lire_robustesse()
        if robustesse_json is None:
            afficher("  robustesse.json absent : la comparaison aux modeles actuels sera sautee")
        test = {"resume": [], "intervalles": [], "classification": [], "tranches": [], "comparaison_actuels": [], "brut": [],
                "suivi_court": [], "suivi_court_brut": [], "classifieur": [], "comparaison_classification": [], "scores": {}}
        for sous_jeu in sous_jeux:
            afficher(f"  {sous_jeu}")
            mesure = etape_test(sous_jeu, arguments.dossier_modeles, etats[sous_jeu], robustesse_json)
            test["resume"] = test["resume"] + mesure["resume"]
            test["intervalles"] = test["intervalles"] + mesure["intervalles"]
            test["classification"] = test["classification"] + mesure["classification"]
            test["tranches"] = test["tranches"] + mesure["tranches"]
            test["comparaison_actuels"] = test["comparaison_actuels"] + mesure["comparaison_actuels"]
            test["classifieur"] = test["classifieur"] + mesure["classifieur"]
            test["comparaison_classification"] = test["comparaison_classification"] + mesure["comparaison_classification"]
            test["scores"][sous_jeu] = mesure["scores"]
            test["brut"].append(mesure["brut"])
            court = etape_suivi_court_test_sans_origine(sous_jeu, arguments.dossier_modeles)
            test["suivi_court"] = test["suivi_court"] + court["resume"]
            test["suivi_court_brut"].append(court["brut"])
            ligne = ligne_resume(mesure["resume"], sous_jeu, 0, "xgboost_sans_origine")
            afficher(f"    K=0 : RMSE XGBoost sans origine {ligne['rmse']:.2f}, score NASA {ligne['score_nasa']:.1f} ({mesure['duree_s']:.0f} s)")

    # nombre d'essais Optuna REELLEMENT faits (lu dans les mesures, pas dans l'argument : en reprise, l'argument ne compte pas)
    nb_essais_effectif = 0
    for sous_jeu in sous_jeux:
        for recherche in etats[sous_jeu]["optuna"]:
            nb_essais_effectif = int(recherche["nb_essais"])

    if test is not None:
        suivi_court_global["taille_famille_holm"] = corriger_holm(test["comparaison_actuels"])

    # --- ecriture ---
    duree = time.perf_counter() - debut
    sortie = arguments.dossier_sortie
    ablation = []
    cv = []
    tranches = []
    classification = []
    diagnostic = []
    fichiers = []
    courbe_validation = []
    diagnostic_par_pli = []
    seuils = []
    optuna_resume = []
    optuna_essais = []
    courbe_apprentissage = []
    courbe_apprentissage_resume = []
    suivi_court_cv = []
    courbes_reglages = []
    importance = []
    classifieur_cv = []
    comparaison_classification = []
    for sous_jeu in sous_jeux:
        ablation = ablation + etats[sous_jeu]["ablation"]
        cv = cv + etats[sous_jeu]["cv"]
        tranches = tranches + etats[sous_jeu]["tranches"]
        classification = classification + etats[sous_jeu]["classification"]
        diagnostic = diagnostic + etats[sous_jeu]["diagnostic"]
        fichiers = fichiers + etats[sous_jeu]["fichiers"]
        courbe_validation = courbe_validation + etats[sous_jeu]["courbe_validation"]
        diagnostic_par_pli = diagnostic_par_pli + etats[sous_jeu]["diagnostic_par_pli"]
        seuils = seuils + etats[sous_jeu]["seuils"]
        for recherche in etats[sous_jeu]["optuna"]:
            resume_recherche = {}
            for cle in recherche:
                if cle != "essais":
                    resume_recherche[cle] = recherche[cle]
            resume_recherche["meilleurs_hyperparametres"] = json.dumps(recherche["meilleurs_hyperparametres"], sort_keys=True)
            resume_recherche["hyperparametres_adoptes"] = json.dumps(recherche["hyperparametres_adoptes"], sort_keys=True)
            optuna_resume.append(resume_recherche)
            optuna_essais = optuna_essais + recherche["essais"]
        courbe_apprentissage = courbe_apprentissage + etats[sous_jeu]["courbe_apprentissage"]["lignes"]
        courbe_apprentissage_resume = courbe_apprentissage_resume + etats[sous_jeu]["courbe_apprentissage"]["resume"]
        suivi_court_cv = suivi_court_cv + etats[sous_jeu]["suivi_court"]["lignes"]
        courbe_apprentissage = courbe_apprentissage + etats[sous_jeu]["courbe_apprentissage_lightgbm"]["lignes"]
        courbe_apprentissage_resume = courbe_apprentissage_resume + etats[sous_jeu]["courbe_apprentissage_lightgbm"]["resume"]
        courbes_reglages = courbes_reglages + etats[sous_jeu]["courbes_reglages"]
        importance = importance + etats[sous_jeu]["importance"]
        classifieur_cv = classifieur_cv + etats[sous_jeu]["classifieur"]["lignes"]
        comparaison_classification = comparaison_classification + etats[sous_jeu]["classifieur"]["comparaison"]
    if test is not None:
        comparaison_classification = comparaison_classification + test["comparaison_classification"]
    empreintes = lignes_empreintes_modeles(sous_jeux, arguments.dossier_modeles)
    ecrire_csv(ablation, os.path.join(sortie, "ablation_choix.csv"))
    ecrire_csv(courbe_validation, os.path.join(sortie, "courbe_validation_W.csv"))
    ecrire_csv(diagnostic_par_pli, os.path.join(sortie, "diagnostic_par_pli.csv"))
    ecrire_csv(seuils, os.path.join(sortie, "cv_seuil_alerte.csv"))
    ecrire_csv(courbe_apprentissage, os.path.join(sortie, "courbe_apprentissage.csv"))
    ecrire_csv(courbe_apprentissage_resume, os.path.join(sortie, "courbe_apprentissage_resume.csv"))
    ecrire_csv(suivi_court_cv, os.path.join(sortie, "cv_suivi_court.csv"))
    ecrire_csv(courbes_reglages, os.path.join(sortie, "courbes_validation_reglages.csv"))
    ecrire_csv(importance, os.path.join(sortie, "importance_variables.csv"))
    ecrire_csv(classifieur_cv, os.path.join(sortie, "cv_classifieur.csv"))
    ecrire_csv(comparaison_classification, os.path.join(sortie, "comparaison_methodes_classification.csv"))
    ecrire_csv(empreintes, os.path.join(sortie, "empreintes_modeles.csv"))
    if len(optuna_resume) > 0:
        ecrire_csv(optuna_resume, os.path.join(sortie, "optuna_resume.csv"))
        ecrire_csv(optuna_essais, os.path.join(sortie, "optuna_essais.csv"))
    ecrire_csv(cv, os.path.join(sortie, "cv_resume.csv"))
    ecrire_csv(tranches, os.path.join(sortie, "cv_tranches.csv"))
    ecrire_csv(classification, os.path.join(sortie, "cv_classification.csv"))
    ecrire_csv(diagnostic, os.path.join(sortie, "diagnostic_sur_sous_apprentissage.csv"))
    ecrire_csv(verification, os.path.join(sortie, "verification_choix_sous_jeu.csv"))
    ecrire_csv(detection, os.path.join(sortie, "detection_sous_jeu.csv"))
    if test is not None:
        ecrire_csv(test["resume"], os.path.join(sortie, "test_resume.csv"))
        ecrire_csv(test["intervalles"], os.path.join(sortie, "test_intervalles.csv"))
        ecrire_csv(test["classification"], os.path.join(sortie, "test_classification.csv"))
        ecrire_csv(test["tranches"], os.path.join(sortie, "test_tranches.csv"))
        ecrire_csv(test["comparaison_actuels"], os.path.join(sortie, "test_compare_actuels.csv"))
        ecrire_csv(test["classifieur"], os.path.join(sortie, "test_classifieur.csv"))
        pd.concat(test["brut"], ignore_index=True).to_csv(os.path.join(sortie, "test_brut.csv.gz"), index=False)
        ecrire_csv(test["suivi_court"], os.path.join(sortie, "test_suivi_court.csv"))
        pd.concat(test["suivi_court_brut"], ignore_index=True).to_csv(os.path.join(sortie, "test_suivi_court_brut.csv.gz"), index=False)

    # --- figures (protocole section 9) ---
    afficher("=== figures ===")
    # un essai avec un dossier de sortie de travail ne doit pas ecraser les figures versionnees du depot
    dossier_figures = arguments.dossier_figures
    if dossier_figures is None:
        if os.path.realpath(arguments.dossier_sortie) == os.path.realpath(DOSSIER_SORTIE_DEFAUT):
            dossier_figures = DOSSIER_FIGURES_DEFAUT
        else:
            dossier_figures = os.path.join(arguments.dossier_sortie, "figures")
    figures = ecrire_figures(etats, test, sous_jeux, dossier_figures)
    figures_dans_le_depot = bool(os.path.realpath(dossier_figures) == os.path.realpath(DOSSIER_FIGURES_DEFAUT))
    afficher(f"  {len(figures)} figures ecrites")

    modifications = bool(arbre_non_propre is not None and len(arbre_non_propre) > 0)
    contexte = {}
    contexte["date"] = datetime.date.today().isoformat()
    contexte["commit"] = commit
    contexte["modifications_locales"] = modifications
    contexte["arbre_non_propre"] = arbre_non_propre
    contexte["empreintes"] = empreintes
    contexte["suivi_court_global"] = suivi_court_global
    contexte["nb_essais_optuna"] = nb_essais_effectif
    contexte["reprise"] = bool(arguments.reprendre_etats is not None)
    contexte["provenance_etats"] = provenance_etats
    contexte["empreinte_code"] = empreinte_du_code()
    contexte["versions"] = inf.lire_versions()
    contexte["duree_s"] = duree
    contexte["sous_jeux"] = sous_jeux
    contexte["etats"] = etats
    contexte["test"] = test
    contexte["verification"] = verification
    contexte["detection"] = detection
    contexte["figures"] = figures
    contexte["figures_dans_le_depot"] = figures_dans_le_depot
    contexte["comparaison_classification"] = comparaison_classification

    resume_json = {}
    resume_json["date"] = contexte["date"]
    resume_json["commit"] = commit
    resume_json["modifications_locales"] = modifications
    resume_json["arbre_non_propre"] = arbre_non_propre
    resume_json["empreintes_modeles"] = empreintes
    resume_json["empreinte_code"] = contexte["empreinte_code"]
    resume_json["provenance_etats"] = provenance_etats
    resume_json["suivi_court"] = suivi_court_global
    resume_json["regle_optuna"] = REGLE_OPTUNA
    resume_json["nb_essais_optuna"] = nb_essais_effectif
    resume_json["graine_optuna"] = GRAINE_OPTUNA
    resume_json["espace_optuna"] = ESPACE_OPTUNA
    resume_json["regle_courbe_apprentissage"] = REGLE_COURBE_APPRENTISSAGE
    resume_json["regle_diagnostic"] = REGLE_DIAGNOSTIC
    resume_json["regle_classifieur"] = REGLE_CLASSIFIEUR
    resume_json["reglages_classifieur"] = REGLAGES_CLASSIFIEUR
    resume_json["reglages_courbes_validation"] = REGLAGES_COURBES_VALIDATION
    resume_json["figures"] = figures
    resume_json["versions"] = contexte["versions"]
    resume_json["duree_s"] = duree
    resume_json["regle_de_decision"] = REGLE_DE_DECISION
    resume_json["seuil_baisse_rmse_cv"] = SEUIL_BAISSE_RMSE_CV
    resume_json["seuil_p_valeur"] = SEUIL_P_VALEUR
    resume_json["troncatures"] = list(TRONCATURES)
    resume_json["cycles_min_troncature"] = CYCLES_MIN_TRONCATURE
    resume_json["seuil_alerte"] = SEUIL_ALERTE_DEFAUT
    resume_json["sous_jeux"] = sous_jeux
    par_sous_jeu = {}
    for sous_jeu in sous_jeux:
        fiche = {}
        fiche["fenetre"] = etats[sous_jeu]["fenetre"]
        fiche["familles"] = etats[sous_jeu]["familles"]
        fiche["nb_lignes_train"] = etats[sous_jeu]["nb_lignes_train"]
        fiche["nb_moteurs_train"] = etats[sous_jeu]["nb_moteurs_train"]
        fiche["capteurs"] = etats[sous_jeu]["capteurs"]
        fiche["intervalles"] = etats[sous_jeu]["intervalles"]
        fiche["hyperparametres_adoptes"] = etats[sous_jeu]["hyperparametres"]
        fiche["nb_vols_min_validation_croisee"] = etats[sous_jeu]["suivi_court"]["nb_vols_min"]
        fiche["plus_de_moteurs_aideraient"] = etats[sous_jeu]["courbe_apprentissage"]["plus_de_moteurs_aideraient"]
        fiche["duree_choix_s"] = etats[sous_jeu]["duree_choix_s"]
        fiche["duree_totale_s"] = etats[sous_jeu]["duree_totale_s"]
        fiche["durees_nouvelles_etapes_s"] = etats[sous_jeu].get("durees_nouvelles_etapes_s")
        par_sous_jeu[sous_jeu] = fiche
    resume_json["par_sous_jeu"] = par_sous_jeu
    resume_json["cv"] = cv
    resume_json["diagnostic"] = diagnostic
    resume_json["diagnostic_par_pli"] = diagnostic_par_pli
    resume_json["courbe_validation_W"] = courbe_validation
    resume_json["seuils_alerte_validation"] = seuils
    resume_json["optuna"] = optuna_resume
    resume_json["courbe_apprentissage_resume"] = courbe_apprentissage_resume
    resume_json["courbes_validation_reglages"] = courbes_reglages
    resume_json["importance_variables"] = importance
    resume_json["classifieur_validation"] = classifieur_cv
    resume_json["comparaison_methodes_classification"] = comparaison_classification
    resume_json["suivi_court_validation_croisee"] = suivi_court_cv
    resume_json["verification_choix_sous_jeu"] = verification
    resume_json["detection_sous_jeu"] = detection
    resume_json["fichiers_modeles"] = fichiers
    if test is not None:
        resume_json["test"] = {"resume": test["resume"], "intervalles": test["intervalles"], "classification": test["classification"],
                               "tranches": test["tranches"], "comparaison_actuels": test["comparaison_actuels"],
                               "suivi_court": test["suivi_court"], "classifieur": test["classifieur"]}
    with open(os.path.join(sortie, "sans_origine.json"), "w", encoding="utf-8") as fichier:
        json.dump(convertir_en_types_python(resume_json), fichier, ensure_ascii=False, indent=1)
    ecrire_readme(os.path.join(sortie, "README.md"), contexte)
    afficher(f"Termine en {duree:.0f} s. Resultats : {sortie} ; modeles : {arguments.dossier_modeles}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
