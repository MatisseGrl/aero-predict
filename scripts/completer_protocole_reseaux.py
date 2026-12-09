"""
Complete le protocole d'evaluation (docs/protocole_evaluation.md) pour le modele RETENU : l'ensemble de 5 LSTM.

Deux manques sont ecrits dans docs/STATUS.md, docs/04_evaluation.md (section 4) et l'exigence EX-13 :
(a) pas de courbe d'apprentissage (erreur selon le nombre de moteurs d'entrainement) pour les reseaux ;
(b) classification (« panne dans les N prochains cycles ? ») seulement au seuil par defaut, sans seuil choisi en
    validation : il n'existe pas de predictions HORS PLI de la configuration finale (docs/resultats/04h/ n'a que
    les predictions de test au dernier cycle).

Ce script comble les deux, pour un sous-jeu (FD001 par defaut), en 4 etapes :
1. predictions hors pli de la configuration finale : plis par moteur (GroupKFold) d'une graine de decoupage
   `--graine-plis` (defaut 2000 : un decoupage NEUF, qui n'a servi a aucun choix de configuration), meme
   preparation, meme fenetre, memes reglages et meme arret precoce que la validation croisee du 04h (on appelle
   `src.optimisation_reseaux.entrainer_un_pli`, aucune boucle d'apprentissage n'est reinventee) ; 5 graines
   de reseau (42 a 46), ensemble = moyenne des 5 ;
2. classification de l'ensemble pour N = 15, 30, 50 : hors pli, seuil choisi en validation seulement (rappel minimal
   0,95, precision maximale : `src.evaluation.choisir_seuil_alerte`), puis au test en rapport seulement ;
3. courbe d'apprentissage : part des moteurs d'entrainement de chaque pli 1/8, 1/4, 1/2, 3/4, tous (tirage des
   moteurs a graine fixe, sous-ensembles emboites), validation toujours sur les memes moteurs du pli ;
4. figures, CSV, JSON resume et README.

Le test officiel n'intervient qu'a l'etape 2, en RAPPORT : le seuil est choisi avant, sur les predictions hors pli.
Les predictions de test sont celles deja archivees (docs/resultats/04h/04h_test_dernier_cycle.csv pour FD001,
04h_fd00X_test_dernier_cycle.csv pour les autres, colonne lstm_5_graines) : rien n'est reentraine pour le test, et
le test ne sert a choisir aucune des fonctions ci-dessous.

Cout : un entrainement complet prend de l'ordre de 10 s sur un coeur (FD001). Le calcul complet compte
5 graines x 5 plis = 25 entrainements (hors pli) + 5 tailles x 5 plis x 1 graine = 25 entrainements (courbe).
Sorties : <dossier-sortie>/<SOUS_JEU>_plis<graine>/ (CSV, JSON, README) et <dossier-figures>/<SOUS_JEU>_plis<graine>/
(PNG), plus un README d'index <dossier-sortie>/README.md qui liste les sous-dossiers presents.
Options : --reduit (essai rapide, chiffres sans valeur), --graines, --graines-courbe, --sous-jeu, --graine-plis,
--processus, --mesurer-duree (mesure un entrainement complet et estime la duree du calcul complet).

Utilisation, depuis la racine du depot :
    python scripts/completer_protocole_reseaux.py --mesurer-duree
    python scripts/completer_protocole_reseaux.py --processus 8
    python scripts/completer_protocole_reseaux.py --sous-jeu FD002 --processus 8
    python scripts/completer_protocole_reseaux.py --graine-plis 42   # plis du choix Optuna (biais de selection)
    python scripts/completer_protocole_reseaux.py --reduit --dossier-sortie /un/dossier/temporaire
"""

import argparse
import csv
import datetime
import gzip
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import metadata

import numpy as np

# racine du depot = dossier parent de scripts/ ; elle est ajoutee au chemin d'import pour "import src..."
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

# Ordre des imports voulu (voir src/deep_learning.py) : les modules du projet AVANT torch (conflit OpenMP).
import src.optimisation_reseaux as opt  # noqa: E402
from src.config_modele import convertir_en_types_python  # noqa: E402
from src.deep_learning import entrainer_modele, predire, separer_moteurs  # noqa: E402
from src.evaluation import (  # noqa: E402
    choisir_seuil_alerte,
    mae,
    metriques_classification_alerte,
    metriques_regression,
    rmse,
)

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # trace dans un fichier, sans fenetre : indispensable en ligne de commande
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import precision_recall_curve, r2_score, roc_curve  # noqa: E402

import torch  # noqa: E402  (apres les modules du projet)

# ---------------------------------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------------------------------

NIVEAUX_N = (15, 30, 50)  # horizons de la classification (protocole, section 4)
N_FIGURES = 30  # horizon des figures (ROC, precision-rappel, matrice de confusion)
RAPPEL_MIN = 0.95  # rappel minimal exige pour choisir le seuil (protocole, section 4)
FRACTIONS_COURBE = (0.125, 0.25, 0.5, 0.75, 1.0)  # part des moteurs d'entrainement du pli (protocole, section 5)
GRAINE_COURBE = 42  # graine du tirage des moteurs de la courbe d'apprentissage
# Graines de decoupage (plis par moteur) qui ont deja servi a CHOISIR ou CONFIRMER quelque chose (verifie le 2026-12-09 par
# recherche dans src/, scripts/ et docs/resultats/04h/) : 42 (plis des arbres et recherche Optuna des reseaux) ; 1000, 1001,
# 1002 (GRAINES_PLIS_NEUFS de scripts/optimiser_reseaux.py : confirmation du candidat Optuna, ablation, choix de l'ensemble).
GRAINES_PLIS_DEJA_UTILISEES = (42, 1000, 1001, 1002)
GRAINE_PLIS_NEUVE_DEFAUT = 2000  # decoupage qui n'a servi a aucun choix de configuration (absent de la liste ci-dessus)
GRAINES_COURBE_DEFAUT = (42,)  # une seule graine de reseau pour la courbe, par defaut (cout)
MIN_MOTEURS_COURBE = 3  # sous ce nombre, la separation apprentissage / arret precoce n'a plus de sens
SEUIL_BAISSE_RMSE = 0.3  # cycles : meme seuil que toutes les regles de decision du projet (04h, sans origine)
TOLERANCE_ECART_ARCHIVE = 0.01  # cycles : seuil fixe dans le script ; au-dessus, l'ecart au chiffre archive est signale (cause non verifiee)
# --mesurer-duree mesure le pli 0, le plus court : meilleures epoques archivees de la graine 42 = [16, 17, 28, 25, 24],
# soit 32 epoques jouees en moyenne contre 26 pour le pli 0 (docs/resultats/04h/) : facteur 32 / 26 arrondi a 1,23.
FACTEUR_PLI_COURT = 1.23

# essai reduit (--reduit) : peu de plis, peu de moteurs, peu d'epoques, une graine ; chiffres sans AUCUN sens
NB_PLIS_REDUIT = 2
NB_MOTEURS_TRAIN_REDUIT = 16
NB_MOTEURS_VAL_REDUIT = 10
MAX_EPOQUES_REDUIT = 2
GRAINE_REDUCTION = 42  # tirage des moteurs gardes en mode reduit (le meme pour toutes les graines de reseau)

DOSSIER_SORTIE_DEFAUT = os.path.join(RACINE_DEPOT, "docs", "resultats", "protocole_reseaux")
DOSSIER_FIGURES_DEFAUT = os.path.join(RACINE_DEPOT, "docs", "figures", "protocole_reseaux")
DOSSIER_TEST_DEFAUT = os.path.join(RACINE_DEPOT, "docs", "resultats", "04h")  # predictions de test archivees

DPI_FIGURES = 130
COULEUR_VALIDATION = "#1b4f8a"
COULEUR_TEST = "#b3402a"
COULEUR_REFERENCE = "#777777"


# ---------------------------------------------------------------------------------------------------
# Petites aides (git, versions, affichage, ecriture)
# ---------------------------------------------------------------------------------------------------

def afficher(message):
    """
    Affiche un message de progression tout de suite (meme si la sortie est redirigee vers un fichier).

    Parameters
    ----------
    message : str
        Le texte a afficher.
    """
    print(message, flush=True)


def lire_git(arguments):
    """
    Lance une commande git en LECTURE SEULE dans le depot ; renvoie sa sortie, ou None si git echoue.

    Parameters
    ----------
    arguments : list de str
        Les arguments apres "git".

    Returns
    -------
    str ou None
        La sortie standard sans espaces finaux ; None si git n'a pas pu repondre (hors depot, git absent).
    """
    try:
        sortie = subprocess.run(["git"] + arguments, cwd=RACINE_DEPOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if sortie.returncode != 0:
        return None
    return sortie.stdout.rstrip()


def filtrer_sorties_du_script(lignes_porcelain, prefixes_ignores):
    """
    Retire des lignes de `git status --porcelain` celles qui designent les dossiers de sortie de ce script.

    Quand plusieurs calculs s'enchainent (FD001 puis FD002...), les sorties du premier, pas encore
    commitees, ne sont pas des modifications du code : les compter ferait dire « arbre non propre » a tort.

    Parameters
    ----------
    lignes_porcelain : list de str
        Les lignes de `git status --porcelain` (deux caracteres d'etat, une espace, le chemin).
    prefixes_ignores : list de str
        Chemins relatifs a la racine du depot, termines par « / » (dossiers de sortie de ce script).

    Returns
    -------
    tuple (list de str, list de str)
        Les lignes gardees, puis les lignes ignorees.
    """
    gardees = []
    ignorees = []
    for ligne in lignes_porcelain:
        chemin = ligne[3:].strip().strip('"')  # le chemin apres l'etat ; git le met entre guillemets s'il a des espaces
        est_une_sortie = False
        for prefixe in prefixes_ignores:
            if chemin.startswith(prefixe):
                est_une_sortie = True
        if est_une_sortie:
            ignorees.append(ligne)
        else:
            gardees.append(ligne)
    return gardees, ignorees


def lister_arbre_non_propre():
    """
    Les lignes de `git status --porcelain` (fichiers modifies ou non suivis) ; liste vide si l'arbre est propre.

    Returns
    -------
    list de str ou None
        Une ligne par fichier ; None si git est indisponible.
    """
    sortie = lire_git(["status", "--porcelain"])
    if sortie is None:
        return None
    lignes = []
    for ligne in sortie.splitlines():
        if ligne.strip() != "":
            lignes.append(ligne)
    return lignes


def versions_logiciels():
    """
    Versions des bibliotheques qui influencent les chiffres (pour la reproductibilite).

    Returns
    -------
    dict
        Nom -> version (texte), "inconnue" si le paquet n'est pas installe.
    """
    versions = {"python": platform.python_version()}
    for nom in ["numpy", "pandas", "scikit-learn", "scipy", "torch", "matplotlib"]:
        try:
            versions[nom] = metadata.version(nom)
        except metadata.PackageNotFoundError:
            versions[nom] = "inconnue"
    return versions


def remplacer_nan(valeur):
    """
    Remplace recursivement les NaN et infinis par None (JSON standard n'a pas de NaN).

    Parameters
    ----------
    valeur : objet
        dict, list, nombre ou texte (deja en types Python simples).

    Returns
    -------
    objet
        La meme structure, sans NaN.
    """
    if isinstance(valeur, dict):
        resultat = {}
        for cle in valeur:
            resultat[cle] = remplacer_nan(valeur[cle])
        return resultat
    if isinstance(valeur, list):
        resultat = []
        for element in valeur:
            resultat.append(remplacer_nan(element))
        return resultat
    if isinstance(valeur, float):
        if math.isnan(valeur) or math.isinf(valeur):
            return None
    return valeur


def ecrire_json(chemin, contenu):
    """
    Ecrit un dictionnaire en JSON lisible (UTF-8, NaN remplaces par null).

    Parameters
    ----------
    chemin : str
        Le fichier a ecrire.
    contenu : dict
        Le contenu (types numpy acceptes).
    """
    propre = remplacer_nan(convertir_en_types_python(contenu))
    with open(chemin, "w", encoding="utf-8") as fichier:
        json.dump(propre, fichier, ensure_ascii=False, indent=2)
        fichier.write("\n")


def ecrire_csv(chemin, lignes, colonnes):
    """
    Ecrit une liste de dictionnaires en CSV (virgule, UTF-8), colonnes dans l'ordre donne.

    Un chemin en « .gz » est compresse (gzip sans date ni nom de fichier dans l'en-tete : memes octets
    a chaque execution, comme les autres fichiers bruts versionnes du depot).

    Parameters
    ----------
    chemin : str
        Le fichier a ecrire.
    lignes : list de dict
        Une ligne par dictionnaire ; une cle manquante donne une cellule vide.
    colonnes : list de str
        Les colonnes, dans l'ordre.
    """
    tampon = io.StringIO(newline="")  # le CSV est d'abord ecrit en memoire
    ecrivain = csv.writer(tampon)
    ecrivain.writerow(colonnes)
    for ligne in lignes:
        cellules = []
        for colonne in colonnes:
            valeur = ligne.get(colonne, "")
            if isinstance(valeur, (float, np.floating)):
                valeur = repr(float(valeur))  # repr : tous les chiffres significatifs, relisibles sans perte
            cellules.append(valeur)
        ecrivain.writerow(cellules)
    octets = tampon.getvalue().encode("utf-8")
    with open(chemin, "wb") as fichier:
        if chemin.endswith(".gz"):
            # mtime=0 et filename="" : aucune date ni aucun nom dans l'en-tete gzip
            with gzip.GzipFile(filename="", mode="wb", fileobj=fichier, mtime=0) as compresse:
                compresse.write(octets)
        else:
            fichier.write(octets)


# ---------------------------------------------------------------------------------------------------
# Configuration retenue, moteurs gardes en mode reduit, tirage de la courbe d'apprentissage
# ---------------------------------------------------------------------------------------------------

def charger_config_retenue(sous_jeu):
    """
    Renvoie la configuration LSTM retenue d'un sous-jeu et les graines de son ensemble (src.optimisation_reseaux).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    (dict, list de int)
        La configuration (copie independante, sans la cle "nb_epoques_final" : elle ne sert qu'au modele final
        entraine sans arret precoce, pas a la validation croisee) et les graines de l'ensemble retenu.
    """
    opt.verifier_sous_jeu(sous_jeu)
    ensemble = opt.ENSEMBLES_RETENUS[sous_jeu]
    if ensemble["reseau"] != "lstm":
        raise ValueError(f"L'ensemble retenu de {sous_jeu} n'est pas un LSTM : {ensemble['reseau']!r}.")
    config = opt.copie_config(opt.CONFIGS_RESEAUX_RETENUES[sous_jeu]["lstm"])
    if "nb_epoques_final" in config:
        del config["nb_epoques_final"]
    graines = []
    for graine in ensemble["graines"]:
        graines.append(int(graine))
    return config, graines


def reduire_config(config):
    """
    Copie d'une configuration avec 2 epoques au plus et une patience de 1 (essai --reduit).

    Parameters
    ----------
    config : dict
        La configuration complete.

    Returns
    -------
    dict
        La copie reduite ; l'originale n'est pas modifiee.
    """
    copie = opt.copie_config(config)
    copie["reglages"]["max_epoques"] = MAX_EPOQUES_REDUIT
    copie["reglages"]["patience"] = 1
    return copie


def reduire_pli(idx_train, idx_val, groupes, nb_moteurs_train=NB_MOTEURS_TRAIN_REDUIT, nb_moteurs_val=NB_MOTEURS_VAL_REDUIT):
    """
    Ne garde que quelques moteurs d'un pli (essai --reduit) : tirage a graine fixe, moteurs entiers, jamais de fuite.

    Parameters
    ----------
    idx_train, idx_val : numpy.ndarray
        Les lignes d'entrainement et de validation du pli.
    groupes : numpy.ndarray
        Le numero de moteur de chaque ligne du train.
    nb_moteurs_train, nb_moteurs_val : int, optionnel
        Nombre de moteurs gardes de chaque cote.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        Les lignes gardees (dans l'ordre d'origine) : entrainement et validation.
    """
    generateur = np.random.default_rng(GRAINE_REDUCTION)
    moteurs_train = generateur.permutation(np.unique(groupes[idx_train]))[:nb_moteurs_train]
    moteurs_val = generateur.permutation(np.unique(groupes[idx_val]))[:nb_moteurs_val]
    garde_train = idx_train[np.isin(groupes[idx_train], moteurs_train)]
    garde_val = idx_val[np.isin(groupes[idx_val], moteurs_val)]
    return garde_train, garde_val


def tirer_moteurs_courbe(moteurs_train, fraction, numero_pli, graine):
    """
    Tire les moteurs d'entrainement d'une taille de la courbe d'apprentissage (sous-ensembles EMBOITES).

    Pour un pli et une graine, un seul melange des moteurs d'entrainement est tire (graine fixe) ; la taille
    1/8 prend le debut de ce melange, 1/4 un debut plus long, etc. Les petites tailles sont donc incluses dans
    les grandes : la courbe ne varie que par la quantite de donnees, pas par un tirage different a chaque taille.
    Les moteurs de validation ne sont jamais ici : `moteurs_train` ne contient que les moteurs d'entrainement du pli.

    Parameters
    ----------
    moteurs_train : array-like
        Les numeros des moteurs d'entrainement du pli.
    fraction : float
        Part des moteurs gardes (1.0 : tous).
    numero_pli : int
        Numero du pli (change le melange d'un pli a l'autre).
    graine : int
        Graine du reseau (change le melange d'une graine a l'autre).

    Returns
    -------
    numpy.ndarray
        Les moteurs gardes, tries (au moins MIN_MOTEURS_COURBE, au plus tous).
    """
    uniques = np.unique(np.asarray(moteurs_train))
    generateur = np.random.default_rng([GRAINE_COURBE, int(numero_pli), int(graine)])
    ordre = generateur.permutation(uniques)
    nombre = int(round(fraction * len(uniques)))
    nombre = max(nombre, MIN_MOTEURS_COURBE)
    nombre = min(nombre, len(uniques))
    return np.sort(ordre[:nombre])


# ---------------------------------------------------------------------------------------------------
# Un entrainement de pli (hors pli, courbe) et son execution en parallele
# ---------------------------------------------------------------------------------------------------

def entrainer_pli_avec_erreur_train(config, donnees, idx_train, idx_val, graine):
    """
    Meme entrainement qu'`opt.entrainer_un_pli`, mais renvoie aussi les erreurs sur les moteurs d'APPRENTISSAGE.

    Pourquoi dupliquer le corps ? `entrainer_un_pli` ne garde pas le reseau : on ne peut pas lui demander
    l'erreur d'entrainement. Les etapes sont les memes, avec les memes fonctions du projet : separation des moteurs
    d'arret precoce (20 %, meme graine), `entrainer_modele`, `predire`. L'erreur d'entrainement est mesuree sur les
    moteurs qui ont servi a ajuster les poids (pas sur ceux de l'arret precoce).

    Parameters
    ----------
    config : dict
        La configuration du reseau.
    donnees : dict
        Le resultat de `opt.preparer_fenetres_train`.
    idx_train, idx_val : numpy.ndarray
        Les lignes d'entrainement (eventuellement un sous-ensemble de moteurs) et de validation.
    graine : int
        Graine des poids, des lots et de la separation d'arret precoce.

    Returns
    -------
    dict
        "metriques_train" et "metriques_validation" (rmse, mae, r2), "nb_moteurs_apprentissage",
        "meilleure_epoque", "duree_s".
    """
    groupes = donnees["groups"]
    moteurs_communs = set(groupes[idx_train]) & set(groupes[idx_val])
    assert len(moteurs_communs) == 0, "un moteur est des deux cotes du pli"

    # separation apprentissage / arret precoce parmi les moteurs d'entrainement (comme opt.entrainer_un_pli)
    moteurs_apprentissage, _ = separer_moteurs(np.unique(groupes[idx_train]),
                                               fraction_validation=opt.FRACTION_ARRET_PRECOCE, graine=graine)
    masque = np.isin(groupes[idx_train], moteurs_apprentissage)
    idx_apprentissage = idx_train[masque]
    idx_arret = idx_train[~masque]

    reglages = config["reglages"]
    modele = opt.construire_reseau(config, donnees["fenetres"].shape[2], graine=graine)
    historique = entrainer_modele(
        modele,
        donnees["fenetres"].selection(idx_apprentissage),
        donnees["y"][idx_apprentissage],
        fenetres_validation=donnees["fenetres"].selection(idx_arret),
        y_validation=donnees["y"][idx_arret],
        alpha=reglages.get("alpha", 1.0),
        taux_apprentissage=reglages["taux_apprentissage"],
        taille_lot=reglages["taille_lot"],
        max_epoques=reglages["max_epoques"],
        patience=reglages["patience"],
        graine=graine,
    )
    predits_train = predire(modele, donnees["fenetres"].selection(idx_apprentissage))
    predits_val = predire(modele, donnees["fenetres"].selection(idx_val))
    vrais_train = donnees["y"][idx_apprentissage]
    vrais_val = donnees["y"][idx_val]

    resultat = {}
    resultat["metriques_train"] = {"rmse": rmse(vrais_train, predits_train), "mae": mae(vrais_train, predits_train),
                                   "r2": float(r2_score(vrais_train, predits_train))}
    resultat["metriques_validation"] = {"rmse": rmse(vrais_val, predits_val), "mae": mae(vrais_val, predits_val),
                                        "r2": float(r2_score(vrais_val, predits_val))}
    resultat["nb_moteurs_apprentissage"] = int(len(moteurs_apprentissage))
    resultat["meilleure_epoque"] = int(historique["meilleure_epoque"])
    resultat["duree_s"] = float(historique["duree_s"])
    return resultat


def executer_tache_protocole(tache):
    """
    Execute UNE tache dans un processus de calcul : un pli d'une graine, pour les predictions hors pli ou la courbe.

    Parameters
    ----------
    tache : dict
        "genre" ("hors_pli" ou "courbe"), "sous_jeu", "config", "numero_pli", "graine", "graine_plis", "reduit" (bool) ;
        pour la courbe aussi "fraction".

    Returns
    -------
    dict
        La tache, plus : pour "hors_pli", "idx_val", "predictions", "meilleure_epoque", "duree_s" ;
        pour "courbe", "nb_moteurs", "metriques_train", "metriques_validation", "meilleure_epoque", "duree_s".
    """
    torch.set_num_threads(1)  # 1 coeur par apprentissage, comme au 04h (voir src/deep_learning.py)
    sous_jeu = tache["sous_jeu"]
    config = tache["config"]
    donnees = opt.preparer_fenetres_train(config["entrees"], sous_jeu=sous_jeu)
    plis = opt.plis_sous_jeu(tache["graine_plis"], sous_jeu=sous_jeu)  # decoupage choisi par --graine-plis
    idx_train, idx_val = plis[tache["numero_pli"]]
    groupes = donnees["groups"]
    if tache["reduit"]:
        idx_train, idx_val = reduire_pli(idx_train, idx_val, groupes)

    sortie = dict(tache)
    if tache["genre"] == "hors_pli":
        # exactement la fonction de la validation croisee du 04h
        resultat = opt.entrainer_un_pli(config, donnees, idx_train, idx_val, graine=tache["graine"])
        sortie["idx_val"] = idx_val
        sortie["predictions"] = resultat["predictions"]
        sortie["meilleure_epoque"] = int(resultat["meilleure_epoque"])
        sortie["duree_s"] = float(resultat["duree_s"])
        return sortie

    # courbe d'apprentissage : on ne garde qu'une part des moteurs d'entrainement du pli
    moteurs_gardes = tirer_moteurs_courbe(np.unique(groupes[idx_train]), tache["fraction"], tache["numero_pli"], tache["graine"])
    idx_train_garde = idx_train[np.isin(groupes[idx_train], moteurs_gardes)]
    resultat = entrainer_pli_avec_erreur_train(config, donnees, idx_train_garde, idx_val, tache["graine"])
    sortie["nb_moteurs"] = int(len(moteurs_gardes))
    sortie["metriques_train"] = resultat["metriques_train"]
    sortie["metriques_validation"] = resultat["metriques_validation"]
    sortie["meilleure_epoque"] = resultat["meilleure_epoque"]
    sortie["duree_s"] = resultat["duree_s"]
    return sortie


def lancer_taches(taches, nb_processus):
    """
    Execute les taches, dans ce processus (nb_processus = 1) ou dans un groupe de processus.

    Parameters
    ----------
    taches : list de dict
        Voir `executer_tache_protocole`.
    nb_processus : int
        Nombre de processus de calcul (1 coeur chacun).

    Returns
    -------
    list de dict
        Les resultats, dans l'ordre des taches.
    """
    resultats = []
    if nb_processus <= 1:
        for numero in range(len(taches)):
            resultats.append(executer_tache_protocole(taches[numero]))
            afficher(f"  {numero + 1}/{len(taches)} : {resume_tache(resultats[numero])}")
        return resultats

    afficher(f"{len(taches)} apprentissages, {nb_processus} processus")
    par_numero = {}
    with ProcessPoolExecutor(max_workers=nb_processus) as executeur:
        futurs = {}
        for numero in range(len(taches)):
            futurs[executeur.submit(executer_tache_protocole, taches[numero])] = numero
        nb_finis = 0
        for futur in as_completed(futurs):
            par_numero[futurs[futur]] = futur.result()
            nb_finis = nb_finis + 1
            afficher(f"  {nb_finis}/{len(taches)} : {resume_tache(par_numero[futurs[futur]])}")
    for numero in range(len(taches)):
        resultats.append(par_numero[numero])
    return resultats


def resume_tache(resultat):
    """
    Une phrase de progression pour une tache finie.

    Parameters
    ----------
    resultat : dict
        Le resultat d'`executer_tache_protocole`.

    Returns
    -------
    str
        Genre, graine, pli, part des moteurs (courbe), epoque retenue, duree.
    """
    texte = f"{resultat['genre']} graine {resultat['graine']} pli {resultat['numero_pli'] + 1}"
    if resultat["genre"] == "courbe":
        texte = texte + f" part {resultat['fraction']:.3f}"
    texte = texte + f", epoque {resultat['meilleure_epoque']}, {resultat['duree_s']:.0f} s"
    return texte


def construire_taches(sous_jeu, config, graines, graines_courbe, reduit, graine_plis):
    """
    Liste toutes les taches du calcul : un entrainement par (graine, pli) pour le hors pli, par (graine, pli, part) pour la courbe.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    config : dict
        La configuration (deja reduite si `reduit`).
    graines : list de int
        Les graines de l'ensemble.
    graines_courbe : list de int
        Les graines de la courbe d'apprentissage.
    reduit : bool
        Essai reduit : seulement NB_PLIS_REDUIT plis.
    graine_plis : int
        Graine du decoupage en plis par moteur.

    Returns
    -------
    list de dict
        Les taches, les plus lourdes (courbe a 100 %, hors pli) en premier pour mieux remplir les processus.
    """
    nb_plis = opt.N_PLIS
    if reduit:
        nb_plis = NB_PLIS_REDUIT
    taches = []
    for graine in graines:
        for numero_pli in range(nb_plis):
            tache = {}
            tache["genre"] = "hors_pli"
            tache["sous_jeu"] = sous_jeu
            tache["config"] = config
            tache["numero_pli"] = numero_pli
            tache["graine"] = int(graine)
            tache["graine_plis"] = int(graine_plis)
            tache["reduit"] = bool(reduit)
            taches.append(tache)
    for graine in graines_courbe:
        for numero_pli in range(nb_plis):
            for fraction in FRACTIONS_COURBE:
                tache = {}
                tache["genre"] = "courbe"
                tache["sous_jeu"] = sous_jeu
                tache["config"] = config
                tache["numero_pli"] = numero_pli
                tache["graine"] = int(graine)
                tache["fraction"] = float(fraction)
                tache["graine_plis"] = int(graine_plis)
                tache["reduit"] = bool(reduit)
                taches.append(tache)
    return taches


def estimer_duree_complete(duree_un_entrainement_s, nb_graines, nb_graines_courbe, nb_processus=1):
    """
    Estime la duree du calcul complet a partir de la duree d'UN entrainement complet (un pli, pleine taille).

    Hypothese (grossiere, a lire comme un ordre de grandeur) : la duree d'un entrainement est proportionnelle
    au nombre de moteurs d'apprentissage ; le nombre d'epoques avant l'arret precoce est supposé le meme.
    La courbe coute donc `somme des parts` (0,125 + 0,25 + 0,5 + 0,75 + 1 = 2,625) entrainements complets par
    (pli, graine). Avec plusieurs processus, on divise par leur nombre (sans tenir compte du chargement des donnees).

    Parameters
    ----------
    duree_un_entrainement_s : float
        Duree mesuree d'un entrainement complet, en secondes.
    nb_graines : int
        Graines de l'ensemble (hors pli).
    nb_graines_courbe : int
        Graines de la courbe d'apprentissage.
    nb_processus : int, optionnel
        Nombre de processus en parallele.

    Returns
    -------
    dict
        "nb_entrainements_hors_pli", "equivalents_complets_courbe", "duree_hors_pli_s", "duree_courbe_s",
        "duree_totale_s" (un coeur), "duree_totale_parallele_s".
    """
    nb_hors_pli = int(nb_graines) * opt.N_PLIS
    somme_parts = float(sum(FRACTIONS_COURBE))
    equivalents_courbe = float(nb_graines_courbe) * opt.N_PLIS * somme_parts
    estimation = {}
    estimation["nb_entrainements_hors_pli"] = nb_hors_pli
    estimation["equivalents_complets_courbe"] = equivalents_courbe
    estimation["duree_hors_pli_s"] = float(nb_hors_pli * duree_un_entrainement_s)
    estimation["duree_courbe_s"] = float(equivalents_courbe * duree_un_entrainement_s)
    estimation["duree_totale_s"] = estimation["duree_hors_pli_s"] + estimation["duree_courbe_s"]
    estimation["duree_totale_parallele_s"] = estimation["duree_totale_s"] / max(int(nb_processus), 1)
    return estimation


# ---------------------------------------------------------------------------------------------------
# Predictions hors pli de l'ensemble
# ---------------------------------------------------------------------------------------------------

def assembler_hors_pli(resultats, graines, sous_jeu, config):
    """
    Assemble les predictions hors pli de chaque graine, l'ensemble (moyenne des graines) et leurs erreurs.

    Les lignes sans prediction (plis non calcules en mode reduit, moteurs ecartes) sont retirees ; toutes les
    graines predisent exactement les memes lignes (memes plis, meme reduction).

    Parameters
    ----------
    resultats : list de dict
        Les resultats des taches "hors_pli".
    graines : list de int
        Les graines, dans l'ordre des colonnes.
    sous_jeu : str
        Le sous-jeu.
    config : dict
        La configuration (pour retrouver les tableaux du train).

    Returns
    -------
    dict
        "lignes" (liste de dict : unit_number, time_cycles, pli, rul_vraie, une colonne par graine, ensemble),
        "nom_ensemble", "vrais", "predits_ensemble" (tableaux numpy alignes), "rmse_par_graine",
        "rmse_par_pli_par_graine", "regression_ensemble" (metriques_regression), "regression_par_graine".
    """
    tableaux = opt.preparer_tableaux_train(config["entrees"]["ecart_initial"], config["entrees"].get("pente"), sous_jeu=sous_jeu)
    y = np.asarray(tableaux["y"], dtype=float)
    groupes = np.asarray(tableaux["groups"])
    cycles = tableaux["train"]["time_cycles"].to_numpy()
    nb_lignes = len(y)

    predictions = {}
    pli_de_ligne = np.full(nb_lignes, -1)
    for graine in graines:
        predictions[graine] = np.full(nb_lignes, np.nan)
    for resultat in resultats:
        graine = resultat["graine"]
        predictions[graine][resultat["idx_val"]] = resultat["predictions"]
        pli_de_ligne[resultat["idx_val"]] = resultat["numero_pli"]

    masque = np.isfinite(predictions[graines[0]])
    for graine in graines:
        assert bool(np.array_equal(masque, np.isfinite(predictions[graine]))), "les graines ne predisent pas les memes lignes"
    assert int(masque.sum()) > 0, "aucune prediction hors pli"

    matrice = np.zeros((int(masque.sum()), len(graines)))
    for rang in range(len(graines)):
        matrice[:, rang] = predictions[graines[rang]][masque]
    ensemble = matrice.mean(axis=1)  # moyenne simple des graines, comme l'ensemble retenu
    vrais = y[masque]

    nom_ensemble = f"lstm_{len(graines)}_graines"
    lignes = []
    positions = np.flatnonzero(masque)
    for rang_ligne in range(len(positions)):
        position = positions[rang_ligne]
        ligne = {}
        ligne["unit_number"] = int(groupes[position])
        ligne["time_cycles"] = int(cycles[position])
        ligne["pli"] = int(pli_de_ligne[position])
        ligne["rul_vraie"] = float(vrais[rang_ligne])
        for rang in range(len(graines)):
            ligne[f"lstm_g{graines[rang]}"] = float(matrice[rang_ligne, rang])
        ligne[nom_ensemble] = float(ensemble[rang_ligne])
        lignes.append(ligne)

    rmse_par_graine = {}
    regression_par_graine = {}
    rmse_par_pli_par_graine = {}
    plis_presents = np.unique(pli_de_ligne[masque])
    for rang in range(len(graines)):
        graine = graines[rang]
        rmse_par_graine[graine] = rmse(vrais, matrice[:, rang])
        regression_par_graine[graine] = metriques_regression(vrais, matrice[:, rang])
        par_pli = []
        for numero_pli in plis_presents:
            dans_pli = pli_de_ligne[masque] == numero_pli
            par_pli.append(rmse(vrais[dans_pli], matrice[dans_pli, rang]))
        rmse_par_pli_par_graine[graine] = par_pli

    sortie = {}
    sortie["lignes"] = lignes
    sortie["nom_ensemble"] = nom_ensemble
    sortie["vrais"] = vrais
    sortie["predits_ensemble"] = ensemble
    sortie["rmse_par_graine"] = rmse_par_graine
    sortie["rmse_par_pli_par_graine"] = rmse_par_pli_par_graine
    sortie["regression_ensemble"] = metriques_regression(vrais, ensemble)
    sortie["regression_par_graine"] = regression_par_graine
    return sortie


def comparer_au_chiffre_archive(sous_jeu, config, rmse_hors_pli_graine_42, dossier_04h=DOSSIER_TEST_DEFAUT):
    """
    Compare le RMSE hors pli de la graine 42 au chiffre deja archive par la validation croisee du 04h.

    Le fichier `04h_[fd00X_]confirmation_lstm.json` contient, pour les memes plis (graine 42) et la meme graine
    de reseau (42), le RMSE hors pli ("metriques_oof") du candidat ET de la reference. On prend celui dont
    les reglages sont ceux de la configuration retenue.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    config : dict
        La configuration retenue.
    rmse_hors_pli_graine_42 : float
        Le RMSE hors pli recalcule (graine de reseau 42).
    dossier_04h : str, optionnel
        Dossier des resultats du 04h.

    Returns
    -------
    dict
        "fichier", "cle", "rmse_archive", "rmse_recalcule", "ecart" (recalcule - archive), "ecart_inexplique" (True si
        |ecart| >= TOLERANCE_ECART_ARCHIVE), ou {"disponible": False, "raison": ...}.
    """
    nom = "04h_confirmation_lstm.json"
    if sous_jeu != "FD001":
        nom = f"04h_{sous_jeu.lower()}_confirmation_lstm.json"
    chemin = os.path.join(dossier_04h, nom)
    if not os.path.isfile(chemin):
        return {"disponible": False, "raison": f"fichier absent : {nom}"}
    with open(chemin, encoding="utf-8") as fichier:
        archive = json.load(fichier)
    for cle_config, cle_cv in [("candidat", "cv_candidat"), ("reference", "cv_reference")]:
        if archive[cle_config] == config:
            valeur = float(archive[cle_cv]["42"]["metriques_oof"]["rmse"])
            comparaison = {}
            comparaison["disponible"] = True
            comparaison["fichier"] = f"docs/resultats/04h/{nom}"
            comparaison["cle"] = f"{cle_cv}['42']['metriques_oof']['rmse']"
            comparaison["rmse_archive"] = valeur
            comparaison["rmse_recalcule"] = float(rmse_hors_pli_graine_42)
            comparaison["ecart"] = float(rmse_hors_pli_graine_42) - valeur
            # drapeau : un ecart au-dessus de la tolerance n'est PAS explique, il doit etre examine
            comparaison["ecart_inexplique"] = bool(abs(comparaison["ecart"]) >= TOLERANCE_ECART_ARCHIVE)
            return comparaison
    return {"disponible": False, "raison": f"aucune des deux configurations de {nom} ne correspond a la configuration retenue"}


# ---------------------------------------------------------------------------------------------------
# Classification : seuil choisi en VALIDATION, puis rapport au test
# ---------------------------------------------------------------------------------------------------

def choisir_seuils_validation(vrais_validation, predits_validation, niveaux=NIVEAUX_N, rappel_min=RAPPEL_MIN):
    """
    Choisit le seuil d'alerte de chaque N sur les predictions HORS PLI seulement (jamais sur le test).

    Regle du protocole (section 4) : parmi les seuils qui donnent un rappel >= `rappel_min`, celui qui maximise
    la precision (`src.evaluation.choisir_seuil_alerte`). Cette fonction ne recoit AUCUNE donnee de test.

    Parameters
    ----------
    vrais_validation : array-like
        La RUL vraie (plafonnee) des lignes hors pli.
    predits_validation : array-like
        La RUL predite de l'ensemble pour ces lignes.
    niveaux : tuple de int, optionnel
        Les horizons N.
    rappel_min : float, optionnel
        Le rappel minimal exige.

    Returns
    -------
    dict
        N -> dict de `choisir_seuil_alerte` (seuil_alerte, precision_validation, rappel_validation, ...).
    """
    seuils = {}
    for horizon in niveaux:
        seuils[int(horizon)] = choisir_seuil_alerte(vrais_validation, predits_validation, horizon, rappel_min=rappel_min)
    return seuils


def classifier_ensemble(vrais, predits, niveaux, seuils, jeu):
    """
    Metriques de classification d'un jeu de predictions, au seuil par defaut (= N) et au seuil choisi en validation.

    Parameters
    ----------
    vrais, predits : array-like
        RUL vraie et RUL predite, meme ordre.
    niveaux : tuple de int
        Les horizons N.
    seuils : dict
        N -> dict de `choisir_seuils_validation`.
    jeu : str
        Etiquette du jeu : "hors_pli" ou "test".

    Returns
    -------
    list de dict
        Deux lignes par N (seuil "defaut" puis "valide"), avec "jeu", "horizon", "seuil_type", et les metriques de
        `metriques_classification_alerte`.
    """
    lignes = []
    for horizon in niveaux:
        for type_seuil in ["defaut", "valide"]:
            seuil_alerte = None  # None : alerte si RUL predite <= N
            if type_seuil == "valide":
                seuil_alerte = seuils[int(horizon)]["seuil_alerte"]
            mesures = metriques_classification_alerte(vrais, predits, horizon, seuil_alerte=seuil_alerte)
            ligne = {"jeu": jeu, "horizon": int(horizon), "seuil_type": type_seuil}
            for cle in mesures:
                if cle != "horizon":
                    ligne[cle] = mesures[cle]
            lignes.append(ligne)
    return lignes


COLONNES_CLASSIFICATION = [
    "jeu", "horizon", "seuil_type", "seuil_alerte", "n", "nb_positifs", "proportion_positifs",
    "vn", "fp", "fn", "vp", "nb_alertes", "accuracy", "precision", "rappel", "f1", "auc_roc", "precision_moyenne",
]


def lire_predictions_test(sous_jeu, graines_retenues, dossier_test=DOSSIER_TEST_DEFAUT):
    """
    Lit les predictions de test archivees (un point par moteur, dernier cycle) : colonnes unit_number, rul_vraie, ensemble.

    Le fichier est choisi selon le sous-jeu (`04h_test_dernier_cycle.csv` pour FD001, `04h_fd00X_test_dernier_cycle.csv`
    sinon). La colonne de l'ensemble retenu s'appelle `lstm_<n>_graines` ; on verifie qu'elle existe et qu'elle est bien
    la moyenne des colonnes `lstm_g<graine>` des graines retenues (sinon on lirait la colonne d'un autre ensemble).

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    graines_retenues : list de int
        Les graines de l'ensemble retenu (`ENSEMBLES_RETENUS`).
    dossier_test : str, optionnel
        Dossier de `04h_[fd00X_]test_dernier_cycle.csv`.

    Returns
    -------
    dict
        "unit_number", "rul_vraie_fichier", "predits" (tableaux numpy), "chemin", "colonne".
    """
    nom = "04h_test_dernier_cycle.csv"
    if sous_jeu != "FD001":
        nom = f"04h_{sous_jeu.lower()}_test_dernier_cycle.csv"
    chemin = os.path.join(dossier_test, nom)
    colonne = f"lstm_{len(graines_retenues)}_graines"
    unites = []
    vraies = []
    predites = []
    par_graine = []
    for graine in graines_retenues:
        par_graine.append([])
    with open(chemin, encoding="utf-8", newline="") as fichier:
        lecteur = csv.DictReader(fichier)
        colonnes_attendues = [colonne]
        for graine in graines_retenues:
            colonnes_attendues.append(f"lstm_g{graine}")
        for attendue in colonnes_attendues:
            if attendue not in lecteur.fieldnames:
                raise ValueError(f"colonne {attendue} absente de {nom} (colonnes : {lecteur.fieldnames})")
        for ligne in lecteur:
            unites.append(int(ligne["unit_number"]))
            vraies.append(float(ligne["rul_vraie"]))
            predites.append(float(ligne[colonne]))
            for rang in range(len(graines_retenues)):
                par_graine[rang].append(float(ligne[f"lstm_g{graines_retenues[rang]}"]))
    moyenne = np.mean(np.asarray(par_graine), axis=0)
    ecart = float(np.max(np.abs(moyenne - np.asarray(predites))))
    if ecart > 1e-6:
        raise ValueError(f"la colonne {colonne} de {nom} n'est pas la moyenne des graines {graines_retenues} (ecart {ecart})")
    sortie = {}
    sortie["unit_number"] = np.asarray(unites)
    sortie["rul_vraie_fichier"] = np.asarray(vraies)
    sortie["predits"] = np.asarray(predites)
    sortie["chemin"] = os.path.relpath(chemin, RACINE_DEPOT).replace(os.sep, "/")
    sortie["colonne"] = colonne
    return sortie


def lire_rul_vraie_du_test(sous_jeu, config):
    """
    La RUL vraie du test officiel (RUL_FD00X.txt, une valeur par moteur test), lue par le lecteur du projet.

    Passe par `opt.preparer_tableaux`, qui appelle les lecteurs du projet (src/features.py ou src/sous_jeux.py).
    N'est appelee que par l'etape de RAPPORT au test, jamais par le code qui choisit.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    config : dict
        La configuration retenue (pour le k de l'ecart a l'etat initial ; la RUL ne depend pas de k).

    Returns
    -------
    numpy.ndarray
        Les RUL vraies (non plafonnees), dans l'ordre des moteurs test.
    """
    tableaux = opt.preparer_tableaux(config["entrees"]["ecart_initial"], config["entrees"].get("pente"), sous_jeu=sous_jeu)
    return np.asarray(tableaux["y_test_vraie"], dtype=float)


def etape_rapport_au_test(sous_jeu, config, graines_retenues, niveaux, seuils, dossier_test):
    """
    Rapport au test (SEUL endroit qui lit le test) : classification de l'ensemble au seuil par defaut et au seuil de validation.

    Garde-fous : la RUL vraie de RUL_FD00X.txt doit etre celle du fichier de predictions archive ; l'ordre des moteurs aussi.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    config : dict
        La configuration retenue.
    graines_retenues : list de int
        Les graines de l'ensemble retenu (pour la colonne du fichier de test).
    niveaux : tuple de int
        Les horizons N.
    seuils : dict
        Les seuils choisis en validation (`choisir_seuils_validation`), deja figes.
    dossier_test : str
        Dossier des predictions de test archivees.

    Returns
    -------
    dict
        "lignes" (classification), "vrais", "predits" (tableaux), "chemin_predictions", "colonne_predictions", "nb_moteurs".
    """
    test = lire_predictions_test(sous_jeu, graines_retenues, dossier_test)
    vrais = lire_rul_vraie_du_test(sous_jeu, config)
    if len(vrais) != len(test["predits"]):
        raise ValueError(f"{len(vrais)} moteurs dans RUL_{sous_jeu}.txt mais {len(test['predits'])} dans {test['chemin']}")
    if not bool(np.array_equal(vrais, test["rul_vraie_fichier"])):
        raise ValueError(f"la RUL vraie de {test['chemin']} differe de celle de RUL_{sous_jeu}.txt : moteurs desalignes")
    sortie = {}
    sortie["lignes"] = classifier_ensemble(vrais, test["predits"], niveaux, seuils, "test")
    sortie["vrais"] = vrais
    sortie["predits"] = test["predits"]
    sortie["chemin_predictions"] = test["chemin"]
    sortie["colonne_predictions"] = test["colonne"]
    sortie["nb_moteurs"] = int(len(vrais))
    return sortie


# ---------------------------------------------------------------------------------------------------
# Courbe d'apprentissage
# ---------------------------------------------------------------------------------------------------

def etape_courbe_apprentissage_reseaux(resultats):
    """
    Resume la courbe d'apprentissage : pour chaque part des moteurs, moyenne et ecart-type sur les plis (et graines).

    Lecture (regle ecrite avant la mesure, comme pour les arbres et le modele sans origine) : si le RMSE de
    validation baisse encore d'au moins 0,3 cycle entre 3/4 et la totalite des moteurs, plus de moteurs aideraient ;
    sinon la courbe est plate et la limite vient des variables ou du modele.

    Parameters
    ----------
    resultats : list de dict
        Les resultats des taches "courbe".

    Returns
    -------
    dict
        "lignes" (une par tache), "resume" (une par part), "baisse_derniere_etape", "plus_de_moteurs_aideraient",
        "ecart_train_validation_a_100" (RMSE validation - RMSE entrainement a 100 %).
    """
    lignes = []
    for resultat in resultats:
        ligne = {}
        ligne["graine"] = int(resultat["graine"])
        ligne["pli"] = int(resultat["numero_pli"])
        ligne["fraction"] = float(resultat["fraction"])
        ligne["nb_moteurs_entrainement"] = int(resultat["nb_moteurs"])
        for jeu in ["train", "validation"]:
            for mesure in ["rmse", "mae", "r2"]:
                ligne[f"{mesure}_{jeu}"] = float(resultat[f"metriques_{jeu}"][mesure])
        ligne["meilleure_epoque"] = int(resultat["meilleure_epoque"])
        ligne["duree_s"] = float(resultat["duree_s"])
        lignes.append(ligne)

    resume = []
    for fraction in FRACTIONS_COURBE:
        retenues = []
        for ligne in lignes:
            if ligne["fraction"] == float(fraction):
                retenues.append(ligne)
        fiche = {"fraction": float(fraction), "nb_mesures": int(len(retenues))}
        nb_moteurs = []
        for ligne in retenues:
            nb_moteurs.append(ligne["nb_moteurs_entrainement"])
        fiche["nb_moteurs_entrainement_moyen"] = float(np.mean(nb_moteurs))
        for jeu in ["train", "validation"]:
            for mesure in ["rmse", "mae", "r2"]:
                valeurs = []
                for ligne in retenues:
                    valeurs.append(ligne[f"{mesure}_{jeu}"])
                fiche[f"{mesure}_{jeu}_moyen"] = float(np.mean(valeurs))
                fiche[f"{mesure}_{jeu}_ecart_type"] = float(np.std(valeurs))
        resume.append(fiche)

    trois_quarts = resume[len(resume) - 2]["rmse_validation_moyen"]
    total = resume[len(resume) - 1]["rmse_validation_moyen"]
    sortie = {}
    sortie["lignes"] = lignes
    sortie["resume"] = resume
    sortie["baisse_derniere_etape"] = float(trois_quarts - total)
    sortie["plus_de_moteurs_aideraient"] = bool(trois_quarts - total >= SEUIL_BAISSE_RMSE)
    sortie["ecart_train_validation_a_100"] = float(total - resume[len(resume) - 1]["rmse_train_moyen"])
    return sortie


# ---------------------------------------------------------------------------------------------------
# Figures (deterministes : Agg, police fournie avec matplotlib, aucune metadonnee de version)
# ---------------------------------------------------------------------------------------------------

def preparer_style():
    """Regle la police et les traits de matplotlib : rendu identique a chaque execution."""
    plt.rcParams["font.family"] = "DejaVu Sans"  # police livree avec matplotlib : meme rendu sur toute machine
    plt.rcParams["font.size"] = 10
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"


def enregistrer_figure(figure, chemin):
    """
    Enregistre une figure en PNG sans metadonnee de version (le fichier ne change pas avec matplotlib) puis la ferme.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        La figure.
    chemin : str
        Le fichier PNG a ecrire.
    """
    figure.savefig(chemin, dpi=DPI_FIGURES, metadata={"Software": None})
    plt.close(figure)


def tracer_courbe_apprentissage(resume, sous_jeu, chemin):
    """
    Figure : RMSE, MAE et R2 d'entrainement et de validation selon le nombre de moteurs d'entrainement.

    Parameters
    ----------
    resume : list de dict
        Le "resume" d'`etape_courbe_apprentissage_reseaux`.
    sous_jeu : str
        Le sous-jeu (pour le titre).
    chemin : str
        Le fichier PNG a ecrire.
    """
    preparer_style()
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    mesures = [("rmse", "RMSE (cycles)"), ("mae", "MAE (cycles)"), ("r2", "R²")]
    abscisses = []
    for fiche in resume:
        abscisses.append(fiche["nb_moteurs_entrainement_moyen"])
    for rang in range(len(mesures)):
        mesure = mesures[rang][0]
        axe = axes[rang]
        for jeu, etiquette, couleur, style in [("train", "entraînement", COULEUR_REFERENCE, "--"),
                                               ("validation", "validation", COULEUR_VALIDATION, "-")]:
            moyennes = []
            ecarts = []
            for fiche in resume:
                moyennes.append(fiche[f"{mesure}_{jeu}_moyen"])
                ecarts.append(fiche[f"{mesure}_{jeu}_ecart_type"])
            moyennes = np.asarray(moyennes)
            ecarts = np.asarray(ecarts)
            axe.plot(abscisses, moyennes, style, marker="o", color=couleur, label=etiquette)
            axe.fill_between(abscisses, moyennes - ecarts, moyennes + ecarts, color=couleur, alpha=0.15)
        axe.set_xlabel("moteurs d'entraînement (moyenne sur les plis)")
        axe.set_ylabel(mesures[rang][1])
        axe.set_title(mesures[rang][1])
        axe.legend(frameon=False)
    figure.suptitle(f"Courbe d'apprentissage du LSTM retenu, {sous_jeu} (bande : ± 1 écart-type entre plis)")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    enregistrer_figure(figure, chemin)


def tracer_roc_et_precision_rappel(vrais_val, predits_val, vrais_test, predits_test, horizon, sous_jeu, chemin, nb_graines=5):
    """
    Figure : courbes ROC et precision-rappel pour un horizon N, validation (hors pli) et test, avec reference aleatoire.

    Parameters
    ----------
    vrais_val, predits_val : array-like
        RUL vraie et predite hors pli.
    vrais_test, predits_test : array-like
        RUL vraie et predite au test (dernier cycle de chaque moteur).
    horizon : int
        N : classe positive = RUL vraie <= N.
    sous_jeu : str
        Le sous-jeu (pour le titre).
    chemin : str
        Le fichier PNG a ecrire.
    nb_graines : int, optionnel
        Nombre de reseaux de l'ensemble calcule (pour le titre).
    """
    preparer_style()
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.6))
    jeux = [("validation (hors pli)", vrais_val, predits_val, COULEUR_VALIDATION),
            ("test (un point par moteur)", vrais_test, predits_test, COULEUR_TEST)]
    axes[0].plot([0, 1], [0, 1], ":", color=COULEUR_REFERENCE, label="référence aléatoire (AUC 0,5)")
    for etiquette, vrais, predits, couleur in jeux:
        etiquettes = (np.asarray(vrais, dtype=float) <= horizon).astype(int)
        scores = -np.asarray(predits, dtype=float)  # score de classement : plus la RUL predite est basse, plus c'est urgent
        taux_fp, taux_vp, _ = roc_curve(etiquettes, scores)
        axes[0].plot(taux_fp, taux_vp, color=couleur, label=etiquette)
        precisions, rappels, _ = precision_recall_curve(etiquettes, scores)
        axes[1].plot(rappels, precisions, color=couleur, label=etiquette)
        proportion = float(np.mean(etiquettes))
        axes[1].axhline(proportion, linestyle=":", color=couleur, alpha=0.7,
                        label=f"référence aléatoire, {etiquette.split(' ')[0]} ({formater(100 * proportion, 1)} % de positifs)")
    axes[0].set_xlabel("taux de fausses alertes (1 − spécificité)")
    axes[0].set_ylabel("rappel (taux de vrais positifs)")
    axes[0].set_title("Courbe ROC")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
    axes[1].set_xlabel("rappel")
    axes[1].set_ylabel("précision")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Courbe précision-rappel")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=8)
    figure.suptitle(f"Ensemble de {nb_graines} LSTM, {sous_jeu} : panne dans les {horizon} prochains cycles ?")
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    enregistrer_figure(figure, chemin)


def tracer_matrices_confusion(lignes_validation, lignes_test, horizon, sous_jeu, chemin, nb_graines=5):
    """
    Figure : 4 matrices de confusion pour un horizon N (validation et test, seuil par defaut et seuil de validation).

    Lignes de la matrice = vrai, colonnes = predit ; classe 1 = « panne dans les N cycles ».

    Parameters
    ----------
    lignes_validation, lignes_test : list de dict
        Les lignes de `classifier_ensemble` (hors pli, test).
    horizon : int
        N.
    sous_jeu : str
        Le sous-jeu (pour le titre).
    chemin : str
        Le fichier PNG a ecrire.
    nb_graines : int, optionnel
        Nombre de reseaux de l'ensemble calcule (pour le titre).
    """
    preparer_style()
    figure, axes = plt.subplots(2, 2, figsize=(9, 8))
    jeux = [("validation (hors pli)", lignes_validation), ("test", lignes_test)]
    for rang_jeu in range(len(jeux)):
        for rang_seuil in range(2):
            type_seuil = ["defaut", "valide"][rang_seuil]
            ligne = None
            for candidate in jeux[rang_jeu][1]:
                if candidate["horizon"] == horizon and candidate["seuil_type"] == type_seuil:
                    ligne = candidate
            matrice = np.array([[ligne["vn"], ligne["fp"]], [ligne["fn"], ligne["vp"]]])
            axe = axes[rang_jeu][rang_seuil]
            axe.imshow(matrice, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    couleur = "black"
                    if matrice[i, j] > matrice.max() / 2:
                        couleur = "white"
                    axe.text(j, i, f"{matrice[i, j]:d}", ha="center", va="center", color=couleur, fontsize=14)
            axe.set_xticks([0, 1])
            axe.set_yticks([0, 1])
            axe.set_xticklabels(["pas d'alerte", "alerte"])
            axe.set_yticklabels(["RUL > N", "RUL ≤ N"])
            axe.set_xlabel("prédit")
            axe.set_ylabel("vrai")
            nom_seuil = f"seuil par défaut ({horizon})"
            if type_seuil == "valide":
                nom_seuil = f"seuil choisi en validation ({formater(ligne['seuil_alerte'], 1)})"
            axe.set_title(f"{jeux[rang_jeu][0]}\n{nom_seuil}", fontsize=10)
    figure.suptitle(f"Matrices de confusion, N = {horizon}, {sous_jeu} (ensemble de {nb_graines} LSTM)")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    enregistrer_figure(figure, chemin)


# ---------------------------------------------------------------------------------------------------
# README genere
# ---------------------------------------------------------------------------------------------------

def formater(valeur, decimales=3):
    """
    Un nombre en texte francais (virgule decimale) ; « n.d. » si absent ou non defini.

    Parameters
    ----------
    valeur : float ou None
        Le nombre.
    decimales : int, optionnel
        Nombre de decimales.

    Returns
    -------
    str
        Le texte.
    """
    if valeur is None:
        return "n.d."
    if isinstance(valeur, float) and (math.isnan(valeur) or math.isinf(valeur)):
        return "n.d."
    return f"{valeur:.{decimales}f}".replace(".", ",")


def formater_duree(secondes):
    """
    Une duree en texte : « 12 s », « 7 min 05 s » ou « 1 h 03 min ».

    Parameters
    ----------
    secondes : float
        La duree en secondes.

    Returns
    -------
    str
        Le texte.
    """
    secondes = float(secondes)
    if secondes < 60:
        return f"{secondes:.0f} s"
    if secondes < 3600:
        return f"{int(secondes // 60)} min {int(secondes % 60):02d} s"
    return f"{int(secondes // 3600)} h {int((secondes % 3600) // 60):02d} min"


def joindre_nombres(valeurs, separateur=", "):
    """
    Colle des nombres entiers en un texte (boucle explicite, sans expression generatrice).

    Parameters
    ----------
    valeurs : list de int
        Les nombres.
    separateur : str, optionnel
        Le texte entre deux nombres.

    Returns
    -------
    str
        Le texte, par exemple "42, 43, 44".
    """
    morceaux = []
    for valeur in valeurs:
        morceaux.append(str(valeur))
    return separateur.join(morceaux)


def ligne_de(lignes, horizon, type_seuil):
    """
    Retrouve la ligne de classification d'un horizon et d'un type de seuil.

    Parameters
    ----------
    lignes : list de dict
        Les lignes de `classifier_ensemble`.
    horizon : int
        N.
    type_seuil : str
        "defaut" ou "valide".

    Returns
    -------
    dict
        La ligne.
    """
    for ligne in lignes:
        if ligne["horizon"] == horizon and ligne["seuil_type"] == type_seuil:
            return ligne
    raise KeyError(f"pas de ligne pour N={horizon}, seuil {type_seuil}")


def nom_fichier_04h(sous_jeu, base):
    """
    Nom d'un fichier de resultats du 04h : `04h_<base>.json` pour FD001, `04h_fd00X_<base>.json` pour les autres sous-jeux.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    base : str
        Le nom sans prefixe, par exemple "confirmation_lstm" ou "ensemble".

    Returns
    -------
    str
        Le nom du fichier.
    """
    if sous_jeu == "FD001":
        return f"04h_{base}.json"
    return f"04h_{sous_jeu.lower()}_{base}.json"


def texte_biais_selection(sous_jeu, graine_plis):
    """
    Le ou les paragraphes sur le biais de selection, adaptes au decoupage utilise (rien n'est invente : chaque phrase renvoie a un fichier).

    Trois cas : la graine 42 (plis du choix Optuna : optimiste), une graine de GRAINES_PLIS_DEJA_UTILISEES autre que 42
    (a servi a confirmer, pas a chercher), une autre graine (n'a servi a aucun choix de configuration).

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu (FD004 : la configuration retenue est la reference du 03b, le candidat Optuna n'ayant pas ete confirme).
    graine_plis : int
        La graine du decoupage en plis utilisee.

    Returns
    -------
    list de str
        Les paragraphes, sans ligne vide entre eux.
    """
    paragraphes = []
    reserve = ("Réserve : « neuf » veut dire que le *découpage* n'a servi à rien, pas que les *moteurs* sont inconnus : ce sont les mêmes "
               "moteurs d'entraînement du sous-jeu que ceux que la recherche Optuna a vus dans d'autres plis. ")
    if sous_jeu == "FD004":
        reserve = reserve + ("Pour FD004, la configuration retenue est la référence du 03b (choisie sur FD001) ; sur FD004, seuls le rejet du candidat "
                             "Optuna et le choix de l'ensemble ont été faits sur ces moteurs. ")
    else:
        reserve = reserve + "La configuration a été choisie pour bien prédire ces moteurs. "
    reserve = reserve + "Un biais de sélection résiduel est donc possible ; seul le test officiel (moteurs jamais vus) y échappe."
    if graine_plis == opt.GRAINE_PLIS:
        if sous_jeu == "FD004":
            paragraphes.append("**Limite (biais de sélection)** : les plis de la graine 42 sont ceux sur lesquels la recherche Optuna a cherché un "
                               "candidat. Pour FD004 ce candidat n'a pas été confirmé et la configuration retenue est la référence du 03b (choisie "
                               "sur FD001) : aucun hyperparamètre n'a été retenu à partir de ces plis ; seul le nombre d'époques du modèle final "
                               "(14, médiane des meilleures époques de ces plis, `src/optimisation_reseaux.py`) en vient, et ce réglage a produit "
                               "les prédictions de test archivées auxquelles le seuil est appliqué. Ces plis ont aussi servi à juger le candidat. "
                               "L'effet sur le RMSE hors pli, les seuils et la courbe d'apprentissage n'a pas été mesuré.")
        else:
            chiffres_biais = "L'ampleur n'a pas été mesurée pour ce sous-jeu."
            if sous_jeu == "FD001":
                chiffres_biais = ("Pour le LSTM de graine 42 de FD001 (`04h_confirmation_lstm.json`, clé `rmse_cv_moyen`) : le candidat Optuna fait 7,48 "
                                  "sur les plis de la graine 42 contre 7,72 à 7,95 sur les découpages neufs 1000 à 1002 (moyenne 7,85, écart 0,37) ; "
                                  "la référence du 03b, qui n'est pas le résultat de la recherche Optuna, fait 8,94 contre 9,23 à 9,40 (moyenne 9,34, "
                                  "écart 0,39). L'écart est du même ordre pour les deux configurations : les archives ne séparent pas l'optimisme dû "
                                  "au choix Optuna de la difficulté propre aux plis de la graine 42.")
            paragraphes.append("**Limite (biais de sélection)** : les plis de la graine 42 sont ceux sur lesquels la recherche Optuna a choisi la "
                               "configuration (`opt.evaluer_config_cv`, graine des plis 42). Le RMSE hors pli, les seuils choisis en validation et "
                               "le point à 100 % de la courbe d'apprentissage sont donc susceptibles d'être optimistes. C'est pour l'éviter que le "
                               "04h confirme sur des découpages neufs. " + chiffres_biais)
    elif graine_plis in GRAINES_PLIS_DEJA_UTILISEES:
        paragraphes.append(f"**Limite (biais de sélection)** : les plis de la graine {graine_plis} ont servi au 04h à confirmer le candidat Optuna "
                           "et à choisir l'ensemble (`GRAINES_PLIS_NEUFS` de `scripts/optimiser_reseaux.py`), pas à chercher la configuration. "
                           "Le biais est plus faible qu'avec la graine 42, mais ce découpage n'est pas indépendant de tout choix : pour un découpage "
                           "qui n'a servi à rien, utiliser `--graine-plis " + str(GRAINE_PLIS_NEUVE_DEFAUT) + "`.")
    else:
        paragraphes.append(f"**Biais de sélection** : le découpage de la graine {graine_plis} n'a servi à aucun choix de configuration. Les graines de "
                           f"découpage utilisées au 04h sont 42 (recherche Optuna) et 1000 à 1002 (confirmation du candidat, ablation, choix de l'ensemble) : "
                           "vérifié dans `src/`, `scripts/` et `docs/resultats/04h/`. Le RMSE hors pli, les seuils choisis en validation et la courbe "
                           "d'apprentissage ne dépendent donc pas d'un découpage sur lequel quelque chose a été optimisé.")
        paragraphes.append(reserve)
    return paragraphes


def ecrire_readme(chemin, contexte):
    """
    Ecrit le README du dossier de resultats : ce qui est fait, ce qui reste non fait (avec la raison), les chiffres, les liens.

    Tous les chiffres sont lus dans `contexte` (rien n'est ecrit a la main).

    Parameters
    ----------
    chemin : str
        Le fichier README a ecrire.
    contexte : dict
        Les resultats et les conditions du calcul (voir `lancer`).
    """
    sj = contexte["sous_jeu"]
    lignes = []
    gp = contexte["graine_plis"]
    lignes.append(f"# Protocole d'évaluation complété pour l'ensemble de {len(contexte['graines'])} LSTM ({sj}, découpage {gp})")
    lignes.append("")
    if contexte["reduit"]:
        lignes.append("> **ESSAI RÉDUIT (`--reduit`) : peu de plis, peu de moteurs, 2 époques, une graine. Les chiffres ci-dessous n'ont "
                      "AUCUN sens et ne doivent être cités nulle part. Ce dossier ne sert qu'à vérifier que le script va jusqu'au bout.**")
        lignes.append("")
    # lien calcule depuis le dossier du README (un niveau de sous-dossier de plus que la racine de sortie)
    lien_protocole = os.path.relpath(os.path.join(RACINE_DEPOT, "docs", "protocole_evaluation.md"), os.path.dirname(chemin)).replace(os.sep, "/")
    lignes.append(f"Ce dossier est **généré** par `scripts/completer_protocole_reseaux.py` (ne pas modifier à la main). Il comble deux manques "
                  f"du protocole d'évaluation ([`docs/protocole_evaluation.md`]({lien_protocole}), règle 11 d'`AGENTS.md`, "
                  "exigence EX-13) pour le modèle retenu : la courbe d'apprentissage (§5) et la classification avec un seuil choisi en validation (§4).")
    lignes.append("")
    lignes.append("## Conditions du calcul")
    lignes.append("")
    lignes.append(f"- Date : {contexte['date']} ; commit : `{contexte['commit']}` ; arbre de travail : {contexte['etat_arbre']}.")
    lignes.append(f"- Configuration : celle de `CONFIGS_RESEAUX_RETENUES['{sj}']['lstm']` (`src/optimisation_reseaux.py`), validation croisée "
                  f"5 plis par moteur, **graine du découpage en plis : {gp}**, arrêt précoce sur 20 % des moteurs d'entraînement de chaque pli "
                  f"(comme `opt.entrainer_un_pli`). Graines des réseaux : {joindre_nombres(contexte['graines'])} ; "
                  f"ensemble = moyenne de {len(contexte['graines'])} réseau(x).")
    lignes.append(f"- Durée mesurée : {formater_duree(contexte['duree_totale_s'])} au total sur {contexte['nb_processus']} processus "
                  f"(durée moyenne d'un entraînement complet, hors courbe : {formater_duree(contexte['duree_moyenne_entrainement_s'])}).")
    if sj in ("FD003", "FD004"):
        # sans cette ligne, le README presente l'ensemble comme « le modele retenu » sans la reserve de STATUS.md et de 04_evaluation.md
        ligne_statut = ("- Statut du modèle : les réseaux de " + sj + " ont été calculés le 2026-11-08 à la demande de Benjamin, en écart à la règle du "
                        "plan du 2026-11-07 ; la décision de Matisse est attendue et n'est pas enregistrée (`docs/STATUS.md`, entrée du 2026-11-08).")
        if sj == "FD004":
            ligne_statut = ligne_statut + (" Pour FD004, la configuration est la référence du 03b (aucun candidat Optuna confirmé) et le "
                                           "repli k = 20 (valeur d'écart initial) reste ouvert sans décision.")
        lignes.append(ligne_statut)
    lignes.append("")

    lignes.append("## 1. Prédictions hors pli de la configuration finale")
    lignes.append("")
    lignes.append(f"Fichier : [`predictions_hors_pli_{sj}.csv.gz`](predictions_hors_pli_{sj}.csv.gz) (une ligne par cycle de chaque moteur "
                  f"prédit, colonnes : moteur, cycle, pli, RUL vraie plafonnée à 125, une colonne par graine, l'ensemble).")
    lignes.append("")
    lignes.append("| Modèle | RMSE hors pli (cycles) |")
    lignes.append("|---|---|")
    for graine in contexte["graines"]:
        lignes.append(f"| LSTM, graine {graine} | {formater(contexte['hors_pli']['rmse_par_graine'][graine])} |")
    regression = contexte["hors_pli"]["regression_ensemble"]
    lignes.append(f"| **Ensemble ({len(contexte['graines'])} graine(s))** | **{formater(regression['rmse'])}** |")
    lignes.append("")
    lignes.append(f"Ensemble hors pli : MAE {formater(regression['mae'])}, R² {formater(regression['r2'], 4)}, biais {formater(regression['biais'])} "
                  f"(positif = surestimation), {regression['n']} prédictions.")
    lignes.append("")
    archive = contexte["comparaison_archive"]
    if archive.get("disponible"):
        lignes.append(f"**Cohérence avec le chiffre archivé** : `{archive['fichier']}` (clé `{archive['cle']}`) donne, pour la graine 42 et les "
                      f"mêmes plis, un RMSE hors pli de {formater(archive['rmse_archive'], 4)} ; ce script recalcule {formater(archive['rmse_recalcule'], 4)}. "
                      f"Écart : {formater(archive['ecart'], 4)} cycle. "
                      "Les deux calculs appellent la même fonction d'entraînement.")
        if archive["ecart_inexplique"]:
            lignes.append("")
            lignes.append(f"**Écart NON expliqué, à examiner** : il dépasse la tolérance de {formater(TOLERANCE_ECART_ARCHIVE, 2)} cycle. "
                          "Aucune cause n'est avancée ici.")
        else:
            lignes.append("")
            texte_ecart = f"Écart de {formater(abs(archive['ecart']), 4)} cycle, sous la tolérance de {formater(TOLERANCE_ECART_ARCHIVE, 2)} fixée dans le script."
            if archive["ecart"] != 0.0:
                texte_ecart = texte_ecart + (" Les deux calculs ne sont pas identiques bit à bit (cause non vérifiée : la version de torch "
                                             "utilisée au 04h n'a pas été archivée).")
            lignes.append(texte_ecart)
    elif gp in GRAINES_PLIS_DEJA_UTILISEES and gp != opt.GRAINE_PLIS:
        lignes.append(f"**Cohérence avec le chiffre archivé** : non faite par ce script. Des chiffres archivés existent pour le découpage de la "
                      f"graine {gp} (`{nom_fichier_04h(sj, 'confirmation_lstm')}` : RMSE hors pli par pli du candidat et de la référence ; "
                      f"`{nom_fichier_04h(sj, 'ensemble')}` : RMSE de l'ensemble par découpage) ; la comparaison avec ce calcul n'est pas faite ici.")
    elif gp != opt.GRAINE_PLIS:
        lignes.append(f"**Cohérence avec le chiffre archivé** : non faite ici. Le RMSE hors pli archivé du 04h est calculé sur les plis de la "
                      f"graine {opt.GRAINE_PLIS} ; cette exécution utilise les plis de la graine {gp} (la comparaison se fait avec `--graine-plis {opt.GRAINE_PLIS}`).")
    else:
        lignes.append(f"**Cohérence avec le chiffre archivé** : non vérifiée ({archive.get('raison')}).")
    lignes.append("")
    if gp in GRAINES_PLIS_DEJA_UTILISEES and gp != opt.GRAINE_PLIS:
        lignes.append(f"Le 04h archive le RMSE de l'ensemble sur ce découpage (`{nom_fichier_04h(sj, 'ensemble')}`, `rmse_cv_par_decoupage`, "
                      "une valeur par graine de découpage 1000 à 1002) ; ce script ne les compare pas. Deux découpages différents donnent deux RMSE "
                      "différents pour les mêmes réseaux.")
    else:
        lignes.append("Le chiffre de l'ensemble n'est comparable à aucun chiffre archivé : le 04h mesure l'ensemble sur des découpages neufs (graines "
                      f"1000 à 1002), pas sur les plis de la graine {gp}. Deux découpages différents donnent deux RMSE différents pour les mêmes réseaux.")
    lignes.append("")
    for paragraphe in texte_biais_selection(sj, gp):
        lignes.append(paragraphe)
        lignes.append("")

    lignes.append("## 2. Classification : « panne dans les N prochains cycles ? »")
    lignes.append("")
    classif_val = contexte["classification_hors_pli"]
    classif_test = contexte["classification_test"]
    lignes.append(f"Classe positive : RUL vraie ≤ N. Décision : alerte si RUL prédite ≤ seuil. Score de classement (ROC, précision moyenne) : "
                  f"−RUL prédite. Seuil **choisi en validation seulement** (`choisir_seuil_alerte`) : parmi les seuils de rappel ≥ {formater(RAPPEL_MIN, 2)}, "
                  "celui de précision maximale, calculé sur les prédictions hors pli. Le test ne sert qu'à rapporter.")
    lignes.append("")
    lignes.append("| N | Jeu | Seuil | Positifs | Accuracy | Précision | Rappel | F1 | AUC ROC | Préc. moyenne | VN / FP / FN / VP |")
    lignes.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for horizon in contexte["niveaux"]:
        for jeu, jeu_lignes, nom_jeu in [("hors pli", classif_val, "validation (hors pli)"), ("test", classif_test, "test")]:
            for type_seuil in ["defaut", "valide"]:
                ligne = ligne_de(jeu_lignes, horizon, type_seuil)
                nom_seuil = f"{formater(ligne['seuil_alerte'], 1)} (défaut = N)"
                if type_seuil == "valide":
                    nom_seuil = f"{formater(ligne['seuil_alerte'], 1)} (choisi en validation)"
                lignes.append(
                    f"| {horizon} | {nom_jeu} | {nom_seuil} | {ligne['nb_positifs']} / {ligne['n']} ({formater(100 * ligne['proportion_positifs'], 1)} %) | "
                    f"{formater(ligne['accuracy'])} | {formater(ligne['precision'])} | {formater(ligne['rappel'])} | {formater(ligne['f1'])} | "
                    f"{formater(ligne['auc_roc'])} | {formater(ligne['precision_moyenne'])} | "
                    f"{ligne['vn']} / {ligne['fp']} / {ligne['fn']} / {ligne['vp']} |")
    lignes.append("")
    lignes.append("Lecture : l'accuracy est trompeuse (les positifs sont minoritaires : voir la colonne « Positifs » et le protocole §4). "
                  "Les lignes « validation, seuil choisi » sont **en échantillon** : le seuil a été choisi sur ces mêmes prédictions, "
                  "leur précision et leur rappel sont donc optimistes ; ce sont les lignes « test » qui disent ce que donne ce seuil sur des "
                  "moteurs jamais vus. Le test n'a qu'un point par moteur (son dernier cycle, RUL vraie non plafonnée), la validation un point "
                  "par cycle de chaque moteur : les proportions de positifs ne sont pas comparables (protocole §1, point 5).")
    lignes.append("")
    phrases_seuils = []
    for horizon in contexte["niveaux"]:
        seuil = contexte["seuils"][horizon]
        phrases_seuils.append(f"N = {horizon} → {formater(seuil['seuil_alerte'], 2)} cycles "
                              f"(précision {formater(seuil['precision_validation'])}, rappel {formater(seuil['rappel_validation'])})")
    lignes.append(f"Seuils choisis en validation (rappel minimal {formater(RAPPEL_MIN, 2)}) : " + "; ".join(phrases_seuils) + ".")
    lignes.append("")
    lignes.append("Hypothèse à connaître : le seuil est choisi sur les réseaux de la validation croisée (arrêt précoce, 4/5 des moteurs d'entraînement), "
                  "puis appliqué aux modèles finaux archivés pour le test (nombre d'époques fixe, sans arrêt précoce, tous les moteurs d'entraînement). "
                  "C'est la pratique habituelle, mais rien ne garantit que les deux régimes donnent des RUL prédites de même échelle.")
    lignes.append("")
    if not contexte["test_comparable"]:
        lignes.append("> **Avertissement** : les graines calculées ici diffèrent de celles de l'ensemble retenu "
                      f"({joindre_nombres(contexte['graines_retenues'])}) ou l'essai est réduit. Le seuil est choisi sur un ensemble hors pli de "
                      f"{len(contexte['graines'])} réseau(x) mais appliqué aux prédictions de test archivées de l'ensemble de "
                      f"{len(contexte['graines_retenues'])} réseaux : les lignes « test » ne sont pas comparables.")
        lignes.append("")
    lignes.append(f"Fichiers : [`classification_{sj}.csv`](classification_{sj}.csv), figures "
                  f"[`roc_precision_rappel_N{N_FIGURES}_{sj}.png`]({contexte['lien_figures']}/roc_precision_rappel_N{N_FIGURES}_{sj}.png) et "
                  f"[`confusion_N{N_FIGURES}_{sj}.png`]({contexte['lien_figures']}/confusion_N{N_FIGURES}_{sj}.png).")
    lignes.append("")
    lignes.append(f"Prédictions de test lues : `{contexte['chemin_predictions_test']}` (colonne `{contexte['colonne_predictions_test']}`, "
                  f"moyenne des colonnes `lstm_g<graine>` des graines retenues, vérifiée ; {contexte['nb_moteurs_test']} moteurs, "
                  "RUL vraie relue de `RUL_" + sj + ".txt` par le lecteur du projet et recoupée avec le fichier).")
    lignes.append("")

    courbe = contexte["courbe"]
    lignes.append("## 3. Courbe d'apprentissage (nombre de moteurs d'entraînement)")
    lignes.append("")
    lignes.append(f"Pour chaque pli, le LSTM est entraîné sur 1/8, 1/4, 1/2, 3/4 puis la totalité des moteurs d'entraînement du pli (sous-ensembles "
                  f"emboîtés, tirage à graine fixe), avec la même validation à chaque taille : les moteurs de validation du pli. Graine(s) de réseau : "
                  f"{joindre_nombres(contexte['graines_courbe'])} (une seule par défaut, pour tenir le coût ; les 5 plis donnent déjà 5 tirages "
                  "de moteurs par taille). L'erreur d'entraînement est mesurée sur les moteurs qui ajustent les poids (pas ceux de l'arrêt précoce).")
    lignes.append("")
    lignes.append("| Moteurs d'entraînement (moyenne) | RMSE entraînement | RMSE validation | MAE entraînement | MAE validation | R² entraînement | R² validation |")
    lignes.append("|---|---|---|---|---|---|---|")
    for fiche in courbe["resume"]:
        lignes.append(
            f"| {formater(fiche['nb_moteurs_entrainement_moyen'], 1)} | "
            f"{formater(fiche['rmse_train_moyen'])} ± {formater(fiche['rmse_train_ecart_type'])} | "
            f"{formater(fiche['rmse_validation_moyen'])} ± {formater(fiche['rmse_validation_ecart_type'])} | "
            f"{formater(fiche['mae_train_moyen'])} | {formater(fiche['mae_validation_moyen'])} | "
            f"{formater(fiche['r2_train_moyen'], 4)} | {formater(fiche['r2_validation_moyen'], 4)} |")
    lignes.append("")
    conclusion = "la courbe est plate à partir de 3/4 des moteurs : ajouter des moteurs n'apporte pas 0,3 cycle de RMSE (seuil du projet)"
    if courbe["plus_de_moteurs_aideraient"]:
        conclusion = "le RMSE de validation baisse encore d'au moins 0,3 cycle entre 3/4 et la totalité des moteurs : plus de moteurs aideraient"
    lignes.append(f"Règle de lecture (écrite avant la mesure) : baisse du RMSE de validation entre 3/4 et la totalité des moteurs = "
                  f"{formater(courbe['baisse_derniere_etape'])} cycle ; seuil 0,3. Constat : {conclusion}. À 100 % des moteurs, le RMSE de "
                  f"validation dépasse celui d'entraînement de {formater(courbe['ecart_train_validation_a_100'])} cycle (écart entraînement / validation, "
                  "à lire avec la barre d'écart-type entre plis).")
    lignes.append("")
    lignes.append(f"Fichiers : [`courbe_apprentissage_{sj}.csv`](courbe_apprentissage_{sj}.csv) (une ligne par pli, graine et taille), "
                  f"[`courbe_apprentissage_resume_{sj}.csv`](courbe_apprentissage_resume_{sj}.csv), figure "
                  f"[`courbe_apprentissage_{sj}.png`]({contexte['lien_figures']}/courbe_apprentissage_{sj}.png).")
    lignes.append("")

    lignes.append("## Ce qui reste non fait")
    lignes.append("")
    lignes.append("| Élément | État | Raison |")
    lignes.append("|---|---|---|")
    lignes.append("| Autres sous-jeux | selon le contenu de l'index | Un sous-jeu et un découpage par lancement (`--sous-jeu`, `--graine-plis`) : "
                  "voir `../README.md` pour ceux qui ont été calculés. |")
    lignes.append("| CNN 1D | non fait | Coût, et le CNN 1D n'est pas le modèle retenu (l'ensemble retenu est celui de 5 LSTM) : la courbe et la classification n'ont pas été calculées pour lui. |")
    lignes.append("| Classifieur dédié (protocole §4, 2e méthode) | non fait | Seule la lecture « alerte si RUL prédite ≤ seuil » du modèle de régression est faite ici ; "
                  "un réseau entraîné directement sur l'étiquette 0/1 n'a pas été entraîné. |")
    if gp == opt.GRAINE_PLIS:
        lignes.append("| Seuils choisis sur des découpages neufs | non fait | Les seuils sont choisis sur les prédictions hors pli des plis de la graine 42, "
                      "ceux du choix Optuna : ils sont optimistes (voir la limite de la section 1) et leur stabilité sur d'autres découpages n'a pas été mesurée. |")
    else:
        lignes.append(f"| Stabilité des seuils d'un découpage à l'autre | non fait | Un seul découpage (graine {gp}) est calculé ici : "
                      "on ne sait pas de combien les seuils choisis changeraient avec un autre. |")
    lignes.append("")
    lignes.append("## Reproduire")
    lignes.append("")
    lignes.append("```bash")
    lignes.append(contexte["commande"])
    lignes.append("```")
    lignes.append("")
    morceaux_versions = []
    for nom in contexte["versions"]:
        morceaux_versions.append(f"{nom} {contexte['versions'][nom]}")
    lignes.append("Versions : " + ", ".join(morceaux_versions) + ".")
    lignes.append("")
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write("\n".join(lignes))


# ---------------------------------------------------------------------------------------------------
# Enchainement complet
# ---------------------------------------------------------------------------------------------------

def lister_calculs_presents(racine_sortie):
    """
    Les sous-dossiers `<SOUS_JEU>_plis<graine>/` de la racine de sortie qui contiennent un `resume_<SOUS_JEU>.json`.

    Parameters
    ----------
    racine_sortie : str
        Le dossier racine des resultats.

    Returns
    -------
    list de dict
        Une entree par calcul, triee par sous-jeu puis par graine de decoupage : "dossier", "sous_jeu", "graine_plis", "resume" (JSON lu).
    """
    calculs = []
    for nom in sorted(os.listdir(racine_sortie)):
        sous_jeu, separateur, graine = nom.partition("_plis")
        if separateur == "" or not graine.isdigit():
            continue
        chemin_json = os.path.join(racine_sortie, nom, f"resume_{sous_jeu}.json")
        if not os.path.isfile(chemin_json):
            continue
        with open(chemin_json, encoding="utf-8") as fichier:
            calculs.append({"dossier": nom, "sous_jeu": sous_jeu, "graine_plis": int(graine), "resume": json.load(fichier)})
    calculs.sort(key=lambda calcul: (calcul["sous_jeu"], calcul["graine_plis"]))
    return calculs


def ecrire_readme_index(racine_sortie):
    """
    Ecrit `<racine_sortie>/README.md` : la liste des calculs presents avec leurs chiffres principaux (tout est relu des JSON).

    Chiffres par calcul : RMSE hors pli de l'ensemble ; pour N = 30, precision et rappel au seuil choisi en validation, en validation
    (en echantillon : le seuil y a ete choisi) puis au test ; baisse du RMSE de validation de la courbe entre 3/4 et tous les moteurs.

    Parameters
    ----------
    racine_sortie : str
        Le dossier racine des resultats (cree s'il n'existe pas).
    """
    os.makedirs(racine_sortie, exist_ok=True)
    horizon = N_FIGURES
    lignes = []
    lignes.append("# Protocole d'évaluation complété pour les ensembles de LSTM : index des calculs")
    lignes.append("")
    lignes.append("Ce fichier est **généré** par `scripts/completer_protocole_reseaux.py` à la fin de chaque calcul (ne pas modifier à la main) : "
                  "il liste les sous-dossiers `<SOUS_JEU>_plis<graine>/` présents, un par sous-jeu et par découpage en plis. "
                  "Chaque sous-dossier a son `README.md` (conditions, tableaux complets, limites, commande pour reproduire).")
    lignes.append("")
    calculs = lister_calculs_presents(racine_sortie)
    if len(calculs) == 0:
        lignes.append("Aucun calcul présent.")
        lignes.append("")
    else:
        lignes.append(f"| Dossier | Découpage (graine) | RMSE hors pli, ensemble (cycles) | Validation, N = {horizon} : précision / rappel (seuil choisi) | "
                      f"Test, N = {horizon} : précision / rappel (même seuil) | Courbe : baisse du RMSE de validation, 3/4 → tous (cycles) | Remarques |")
        lignes.append("|---|---|---|---|---|---|---|")
        for calcul in calculs:
            resume = calcul["resume"]
            remarques = []
            if resume["reduit"]:
                remarques.append("essai réduit : chiffres sans valeur")
            if not resume["test_comparable"] and not resume["reduit"]:
                remarques.append("graines différentes de l'ensemble retenu : test non comparable")
            if resume["graine_plis"] == opt.GRAINE_PLIS:
                remarques.append("plis du choix Optuna : optimiste")
            elif resume["graine_plis"] in resume["graines_plis_deja_utilisees"]:
                remarques.append("découpage ayant servi à confirmer")
            val = ligne_de(resume["classification_hors_pli"], horizon, "valide")
            test = ligne_de(resume["classification_test"], horizon, "valide")
            lignes.append(
                f"| [`{calcul['dossier']}/`]({calcul['dossier']}/README.md) | {resume['graine_plis']} | "
                f"{formater(resume['hors_pli']['regression_ensemble']['rmse'])} | "
                f"{formater(val['precision'])} / {formater(val['rappel'])} (seuil {formater(val['seuil_alerte'], 1)}) | "
                f"{formater(test['precision'])} / {formater(test['rappel'])} | "
                f"{formater(resume['courbe']['baisse_derniere_etape'])} | {' ; '.join(remarques)} |")
        lignes.append("")
        lignes.append("Lecture : la précision et le rappel de validation sont **en échantillon** (le seuil est choisi sur ces mêmes prédictions) ; "
                      "ceux du test disent ce que donne ce seuil sur des moteurs jamais vus (un point par moteur, dernier cycle). "
                      "Comparer deux lignes de découpages différents n'a de sens qu'avec leurs écarts : un autre découpage change le RMSE hors pli.")
        lignes.append("")
    with open(os.path.join(racine_sortie, "README.md"), "w", encoding="utf-8") as fichier:
        fichier.write("\n".join(lignes))


def commande_reelle(arguments):
    """
    Reconstruit la ligne de commande a partir des options reellement utilisees (celles qui different du defaut, plus la graine du decoupage).

    Parameters
    ----------
    arguments : argparse.Namespace
        Les options du script.

    Returns
    -------
    str
        La commande, par exemple "python scripts/completer_protocole_reseaux.py --sous-jeu FD002 --graine-plis 2000 --processus 8".
    """
    defauts = lire_arguments([])
    morceaux = ["python scripts/completer_protocole_reseaux.py"]
    for nom in vars(arguments):
        valeur = getattr(arguments, nom)
        if valeur == getattr(defauts, nom) and nom != "graine_plis":
            continue  # la graine du decoupage est TOUJOURS ecrite : elle change les chiffres
        option = "--" + nom.replace("_", "-")
        if valeur is True:
            morceaux.append(option)
        elif isinstance(valeur, list):
            texte = option
            for element in valeur:
                texte = texte + " " + str(element)
            morceaux.append(texte)
        else:
            morceaux.append(f"{option} {valeur}")
    return " ".join(morceaux)


def verifier_essai_rapide_absent():
    """
    Refuse de continuer si AERO_ESSAI_RAPIDE=1 : les epoques seraient limitees a 2 sans que le script le sache.
    """
    if opt.ESSAI_RAPIDE:
        raise SystemExit("AERO_ESSAI_RAPIDE=1 est defini : les epoques seraient limitees a 2 sans que ce script le sache. "
                         "Retirer la variable (ou utiliser --reduit).")


def mesurer_duree(arguments):
    """
    Entraine UN pli complet (pleine taille, graine 42) et estime la duree du calcul complet ; n'ecrit rien dans le depot.

    Parameters
    ----------
    arguments : argparse.Namespace
        Les options du script (sous_jeu, graines, graines_courbe, processus).

    Returns
    -------
    dict
        "duree_un_entrainement_s" et l'estimation d'`estimer_duree_complete`.
    """
    verifier_essai_rapide_absent()
    config, graines = charger_config_retenue(arguments.sous_jeu)
    if len(arguments.graines) > 0:
        graines = arguments.graines
    tache = {"genre": "hors_pli", "sous_jeu": arguments.sous_jeu, "config": config, "numero_pli": 0, "graine": 42,
             "graine_plis": arguments.graine_plis, "reduit": False}
    debut = time.perf_counter()
    resultat = executer_tache_protocole(tache)
    duree_totale = time.perf_counter() - debut
    afficher(f"un entrainement complet : {resultat['duree_s']:.1f} s d'apprentissage ({duree_totale:.1f} s avec la preparation des donnees), "
             f"epoque retenue {resultat['meilleure_epoque']}")
    # FD001 seulement : le pli 0 de la graine 42 est le plus court (arret precoce plus tot) ; on corrige par le facteur observe sur
    # les epoques archivees. Pour les autres sous-jeux ou une autre graine de plis, ce facteur n'a pas ete mesure : aucune correction.
    facteur = 1.0
    if arguments.sous_jeu == "FD001" and arguments.graine_plis == opt.GRAINE_PLIS:
        facteur = FACTEUR_PLI_COURT
    duree_corrigee = resultat["duree_s"] * facteur
    estimation = estimer_duree_complete(duree_corrigee, len(graines), len(arguments.graines_courbe), arguments.processus)
    if facteur != 1.0:
        afficher(f"duree du pli 0 (le plus court) corrigee x{facteur} (epoques archivees) : {duree_corrigee:.1f} s par entrainement complet")
    else:
        afficher(f"duree du pli 0 prise telle quelle (aucun facteur de correction mesure pour {arguments.sous_jeu}, plis {arguments.graine_plis}) : "
                 f"{duree_corrigee:.1f} s par entrainement complet ; les autres plis peuvent durer plus ou moins")
    afficher(f"estimation du calcul complet ({estimation['nb_entrainements_hors_pli']} entrainements hors pli + "
             f"{estimation['equivalents_complets_courbe']:.1f} equivalents pour la courbe) : "
             f"{formater_duree(estimation['duree_totale_s'])} sur un coeur, "
             f"environ {formater_duree(estimation['duree_totale_parallele_s'])} sur {arguments.processus} processus "
             "(suppose des coeurs equivalents : avec des coeurs performance et des coeurs efficacite, compter davantage)")
    sortie = {"duree_un_entrainement_s": resultat["duree_s"], "duree_corrigee_s": duree_corrigee, "meilleure_epoque": resultat["meilleure_epoque"]}
    sortie.update(estimation)
    return sortie


def lancer(arguments):
    """
    Enchaine les 4 etapes (hors pli, classification, courbe, ecriture) et ecrit tous les fichiers de sortie.

    Parameters
    ----------
    arguments : argparse.Namespace
        Les options du script.

    Returns
    -------
    dict
        Le contexte des resultats (celui qui nourrit le JSON et le README).
    """
    if arguments.reduit and os.path.abspath(arguments.dossier_sortie) == os.path.abspath(DOSSIER_SORTIE_DEFAUT):
        # un essai reduit ecrirait des chiffres sans aucun sens dans le sous-dossier d'un calcul complet (meme nom)
        raise SystemExit("--reduit refuse d'ecrire dans le dossier par defaut (docs/resultats/protocole_reseaux) : il y ecraserait les "
                         "resultats d'un calcul complet. Ajouter --dossier-sortie /un/dossier/temporaire.")
    debut = time.perf_counter()
    # etat de git lu AVANT toute ecriture : sinon les sorties de ce script passent pour des modifications du code
    commit = lire_git(["rev-parse", "--short", "HEAD"])
    arbre = lister_arbre_non_propre()
    sorties_ignorees = []
    if arbre is not None:
        # les dossiers de sortie de ce script (calculs precedents de la meme serie) ne sont pas du code
        prefixes = []
        for dossier in [DOSSIER_SORTIE_DEFAUT, DOSSIER_FIGURES_DEFAUT]:
            prefixes.append(os.path.relpath(dossier, RACINE_DEPOT).replace(os.sep, "/") + "/")
        arbre, sorties_ignorees = filtrer_sorties_du_script(arbre, prefixes)
    date = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    if arbre is None:
        etat_arbre = "inconnu (git indisponible)"
    elif len(arbre) == 0:
        etat_arbre = "propre"
        if len(sorties_ignorees) > 0:
            etat_arbre = etat_arbre + " (hors sorties non commitées de ce script : " + ", ".join(sorties_ignorees) + ")"
    else:
        etat_arbre = f"NON propre ({len(arbre)} fichier(s) modifié(s) ou non suivi(s) : " + ", ".join(arbre) + ")"

    verifier_essai_rapide_absent()

    sous_jeu = arguments.sous_jeu
    config, graines = charger_config_retenue(sous_jeu)
    graines_retenues = list(graines)
    if len(arguments.graines) > 0:
        graines = list(arguments.graines)
    graines_courbe = list(arguments.graines_courbe)
    if arguments.reduit:
        config = reduire_config(config)
        graines = graines[:1]
        graines_courbe = graines_courbe[:1]
    # les predictions de test archivees sont celles de l'ensemble retenu : comparables seulement si on calcule les memes graines
    test_comparable = bool((not arguments.reduit) and sorted(graines) == sorted(graines_retenues))
    if not test_comparable:
        afficher("AVERTISSEMENT : graines ou essai reduit differents de l'ensemble retenu ; les lignes de test (ensemble archive) "
                 "ne sont pas comparables au seuil choisi ici")
    graine_plis = int(arguments.graine_plis)
    nom_sous_dossier = f"{sous_jeu}_plis{graine_plis}"
    racine_sortie = arguments.dossier_sortie
    racine_figures = arguments.dossier_figures
    if racine_figures is None:
        racine_figures = DOSSIER_FIGURES_DEFAUT
        if os.path.abspath(racine_sortie) != os.path.abspath(DOSSIER_SORTIE_DEFAUT):
            racine_figures = os.path.join(racine_sortie, "figures")
    # un sous-dossier par sous-jeu ET par decoupage : deux calculs differents ne s'ecrasent jamais
    dossier_sortie = os.path.join(racine_sortie, nom_sous_dossier)
    dossier_figures = os.path.join(racine_figures, nom_sous_dossier)
    os.makedirs(dossier_sortie, exist_ok=True)
    os.makedirs(dossier_figures, exist_ok=True)

    afficher(f"{sous_jeu} : plis de la graine {graine_plis}, graines {graines}, courbe {graines_courbe}, {arguments.processus} processus, "
             f"reduit={arguments.reduit}")
    taches = construire_taches(sous_jeu, config, graines, graines_courbe, arguments.reduit, graine_plis)
    resultats = lancer_taches(taches, arguments.processus)
    resultats_hors_pli = []
    resultats_courbe = []
    for resultat in resultats:
        if resultat["genre"] == "hors_pli":
            resultats_hors_pli.append(resultat)
        else:
            resultats_courbe.append(resultat)

    # --- etape 1 : predictions hors pli ---
    hors_pli = assembler_hors_pli(resultats_hors_pli, graines, sous_jeu, config)
    nom_ensemble = hors_pli["nom_ensemble"]
    colonnes_hors_pli = ["unit_number", "time_cycles", "pli", "rul_vraie"]
    for graine in graines:
        colonnes_hors_pli.append(f"lstm_g{graine}")
    colonnes_hors_pli.append(nom_ensemble)
    ecrire_csv(os.path.join(dossier_sortie, f"predictions_hors_pli_{sous_jeu}.csv.gz"), hors_pli["lignes"], colonnes_hors_pli)
    comparaison = {"disponible": False, "raison": "comparaison faite seulement avec la graine de réseau 42 sur les plis de la graine 42, hors essai réduit"}
    if 42 in graines and graine_plis == opt.GRAINE_PLIS and not arguments.reduit:
        comparaison = comparer_au_chiffre_archive(sous_jeu, config, hors_pli["rmse_par_graine"][42], arguments.dossier_test)
    morceaux_graines = []
    for graine in graines:
        morceaux_graines.append(f"{graine} : {hors_pli['rmse_par_graine'][graine]:.4f}")
    afficher(f"RMSE hors pli : ensemble {hors_pli['regression_ensemble']['rmse']:.4f}, par graine " + ", ".join(morceaux_graines))
    if comparaison.get("disponible"):
        afficher(f"  chiffre archive {comparaison['rmse_archive']:.4f}, recalcule {comparaison['rmse_recalcule']:.4f}, ecart {comparaison['ecart']:+.4f}")

    # --- etape 2 : classification (seuil choisi AVANT de lire le test) ---
    seuils = choisir_seuils_validation(hors_pli["vrais"], hors_pli["predits_ensemble"], NIVEAUX_N, RAPPEL_MIN)
    classification_hors_pli = classifier_ensemble(hors_pli["vrais"], hors_pli["predits_ensemble"], NIVEAUX_N, seuils, "hors_pli")
    rapport_test = etape_rapport_au_test(sous_jeu, config, graines_retenues, NIVEAUX_N, seuils, arguments.dossier_test)
    toutes_lignes = []
    for ligne in classification_hors_pli:
        toutes_lignes.append(ligne)
    for ligne in rapport_test["lignes"]:
        toutes_lignes.append(ligne)
    ecrire_csv(os.path.join(dossier_sortie, f"classification_{sous_jeu}.csv"), toutes_lignes, COLONNES_CLASSIFICATION)

    # --- etape 3 : courbe d'apprentissage ---
    courbe = etape_courbe_apprentissage_reseaux(resultats_courbe)
    colonnes_courbe = ["graine", "pli", "fraction", "nb_moteurs_entrainement", "rmse_train", "rmse_validation", "mae_train",
                       "mae_validation", "r2_train", "r2_validation", "meilleure_epoque", "duree_s"]
    ecrire_csv(os.path.join(dossier_sortie, f"courbe_apprentissage_{sous_jeu}.csv"), courbe["lignes"], colonnes_courbe)
    colonnes_resume = ["fraction", "nb_mesures", "nb_moteurs_entrainement_moyen"]
    for mesure in ["rmse", "mae", "r2"]:
        for jeu in ["train", "validation"]:
            colonnes_resume.append(f"{mesure}_{jeu}_moyen")
            colonnes_resume.append(f"{mesure}_{jeu}_ecart_type")
    ecrire_csv(os.path.join(dossier_sortie, f"courbe_apprentissage_resume_{sous_jeu}.csv"), courbe["resume"], colonnes_resume)
    afficher(f"courbe : baisse du RMSE de validation entre 3/4 et tous les moteurs {courbe['baisse_derniere_etape']:+.3f}")

    # --- etape 4 : figures ---
    tracer_courbe_apprentissage(courbe["resume"], sous_jeu, os.path.join(dossier_figures, f"courbe_apprentissage_{sous_jeu}.png"))
    tracer_roc_et_precision_rappel(hors_pli["vrais"], hors_pli["predits_ensemble"], rapport_test["vrais"], rapport_test["predits"],
                                   N_FIGURES, sous_jeu, os.path.join(dossier_figures, f"roc_precision_rappel_N{N_FIGURES}_{sous_jeu}.png"),
                                   len(graines))
    tracer_matrices_confusion(classification_hors_pli, rapport_test["lignes"], N_FIGURES, sous_jeu,
                              os.path.join(dossier_figures, f"confusion_N{N_FIGURES}_{sous_jeu}.png"), len(graines))

    # --- durees, JSON, README ---
    # durees : toutes les taches pour le total ; seules les taches HORS PLI (pleine taille) pour la duree d'UN entrainement complet
    durees_hors_pli = []
    for resultat in resultats_hors_pli:
        durees_hors_pli.append(resultat["duree_s"])
    duree_moyenne = float(np.mean(durees_hors_pli))
    duree_totale = time.perf_counter() - debut
    lien_figures = os.path.relpath(dossier_figures, dossier_sortie).replace(os.sep, "/")

    contexte = {}
    contexte["sous_jeu"] = sous_jeu
    contexte["graine_plis"] = graine_plis
    contexte["graines_plis_deja_utilisees"] = list(GRAINES_PLIS_DEJA_UTILISEES)
    contexte["reduit"] = bool(arguments.reduit)
    contexte["date"] = date
    contexte["commit"] = commit
    contexte["etat_arbre"] = etat_arbre
    contexte["arbre_non_propre"] = arbre
    contexte["versions"] = versions_logiciels()
    contexte["plateforme"] = platform.platform()
    contexte["nb_processus"] = int(arguments.processus)
    contexte["arguments"] = vars(arguments)
    contexte["commande"] = commande_reelle(arguments)
    contexte["graines"] = graines
    contexte["graines_retenues"] = graines_retenues
    contexte["test_comparable"] = test_comparable
    contexte["graines_courbe"] = graines_courbe
    contexte["niveaux"] = list(NIVEAUX_N)
    contexte["rappel_min"] = RAPPEL_MIN
    contexte["config"] = config
    contexte["seuils"] = seuils
    contexte["hors_pli"] = {"rmse_par_graine": hors_pli["rmse_par_graine"], "regression_ensemble": hors_pli["regression_ensemble"],
                            "rmse_par_pli_par_graine": hors_pli["rmse_par_pli_par_graine"]}
    contexte["comparaison_archive"] = comparaison
    contexte["classification_hors_pli"] = classification_hors_pli
    contexte["classification_test"] = rapport_test["lignes"]
    contexte["chemin_predictions_test"] = rapport_test["chemin_predictions"]
    contexte["colonne_predictions_test"] = rapport_test["colonne_predictions"]
    contexte["nb_moteurs_test"] = rapport_test["nb_moteurs"]
    contexte["courbe"] = courbe
    contexte["duree_moyenne_entrainement_s"] = duree_moyenne
    contexte["duree_totale_s"] = float(duree_totale)
    contexte["lien_figures"] = lien_figures
    contexte["estimation_calcul_complet"] = estimer_duree_complete(duree_moyenne, len(graines), len(graines_courbe), arguments.processus)

    ecrire_json(os.path.join(dossier_sortie, f"resume_{sous_jeu}.json"), contexte)
    ecrire_readme(os.path.join(dossier_sortie, "README.md"), contexte)
    ecrire_readme_index(racine_sortie)
    afficher(f"termine en {formater_duree(duree_totale)} ; sorties dans {dossier_sortie}, figures dans {dossier_figures}")
    return contexte


def lire_arguments(argv=None):
    """
    Lit la ligne de commande.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Les arguments (None : ceux de sys.argv).

    Returns
    -------
    argparse.Namespace
        Les options.
    """
    parseur = argparse.ArgumentParser(description="Complete le protocole d'evaluation de l'ensemble de 5 LSTM : predictions hors pli, "
                                                  "classification a seuil choisi en validation, courbe d'apprentissage.")
    parseur.add_argument("--sous-jeu", default=opt.SOUS_JEU_DEFAUT, choices=opt.SOUS_JEUX, help="sous-jeu (defaut FD001)")
    parseur.add_argument("--graine-plis", type=int, default=GRAINE_PLIS_NEUVE_DEFAUT,
                         help="graine du decoupage en plis par moteur (defaut 2000 : decoupage neuf, utilise par aucun choix de configuration ; "
                              "42 = plis de la recherche Optuna, seule valeur qui permette la comparaison au chiffre archive)")
    parseur.add_argument("--graines", nargs="+", type=int, default=[], help="graines de l'ensemble (defaut : celles de ENSEMBLES_RETENUS)")
    parseur.add_argument("--graines-courbe", nargs="+", type=int, default=list(GRAINES_COURBE_DEFAUT),
                         help="graines de reseau de la courbe d'apprentissage (defaut : 42 seule, pour tenir le cout)")
    parseur.add_argument("--processus", type=int, default=1, help="nombre de processus de calcul, 1 coeur chacun (defaut 1)")
    parseur.add_argument("--reduit", action="store_true", help="essai rapide (2 plis, peu de moteurs, 2 epoques, une graine) : chiffres sans valeur")
    parseur.add_argument("--mesurer-duree", action="store_true", help="entraine un pli complet, estime la duree du calcul complet, n'ecrit rien")
    parseur.add_argument("--dossier-sortie", default=DOSSIER_SORTIE_DEFAUT, help="dossier racine des resultats : un sous-dossier <SOUS_JEU>_plis<graine>/ par calcul, plus le README d'index")
    parseur.add_argument("--dossier-figures", default=None,
                         help="dossier racine des PNG (un sous-dossier <SOUS_JEU>_plis<graine>/ par calcul ; defaut : docs/figures/protocole_reseaux "
                              "si --dossier-sortie est le defaut, sinon <dossier-sortie>/figures)")
    parseur.add_argument("--dossier-test", default=DOSSIER_TEST_DEFAUT, help="dossier des predictions de test archivees (04h_test_dernier_cycle.csv pour FD001, 04h_fd00X_test_dernier_cycle.csv sinon)")
    return parseur.parse_args(argv)


def main(argv=None):
    """
    Point d'entree : mesure de duree (--mesurer-duree) ou calcul complet.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Les arguments (None : ceux de sys.argv).

    Returns
    -------
    int
        Code de sortie (0 : tout s'est bien passe).
    """
    arguments = lire_arguments(argv)
    if arguments.mesurer_duree:
        mesurer_duree(arguments)
        return 0
    lancer(arguments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
