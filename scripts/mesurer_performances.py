"""
Mesure les performances de l'inference en direct (temps, memoire) et archive les chiffres avec leurs donnees brutes.

Pourquoi ce script ? Une exigence non fonctionnelle (par exemple « une prediction en moins de X ms ») n'est
prouvee que par une mesure REPETABLE, faite avec le vrai code, dont chaque chiffre publie remonte a ses donnees
brutes. Ce script produit trois fichiers dans docs/resultats/mesures/ :

- performances_<date>_<HHMM>.json : les valeurs agregees (mediane, 95e centile, maximum...) et les conditions de mesure
                                 (machine, versions, commit, nombre d'appels) ;
- performances_<date>_<HHMM>_brut.csv.gz : UNE LIGNE PAR APPEL (sous-jeu, modele, serie, moteur, cycle, temps de
                                 preparation, temps du modele) : on peut recalculer a la main chaque chiffre du JSON ;
- README.md                    : le tableau lisible, la comparaison a l'objectif de latence et les limites.

Ce que l'on mesure, pour chaque sous-jeu (FD001 a FD004) et chaque modele de la demonstration :
(a) le temps de chargement des modeles du sous-jeu (src.inference.charger_modeles) : le PREMIER chargement du
    processus (celui du demarrage de l'application) est donne a part, puis 2 rechargements (cache disque chaud) ;
(b) la latence d'UNE prediction au cycle t = temps de preparation des mesures 1..t + temps du modele
    (src.inference.predire_au_cycle, code non modifie), sur 12 moteurs de test x 20 cycles = 240 appels PAR SERIE ;
    cette mesure est REPETEE en series successives (option --repetitions, 3 par defaut), les unes apres les autres
    dans le meme processus : le JSON donne le p95 de chaque serie, puis le minimum, le maximum et l'etendue (maximum -
    minimum) entre series, par modele et sous-jeu. Une serie unique ne dit pas si le chiffre est stable ; l'etendue
    entre series le dit (sur une machine chargee, elle peut etre grande : c'est une information, pas un defaut).
    La TOUTE PREMIERE prediction (« a froid », avant que les caches ne soient chauds) est mesuree a part, une fois ;
(c) la memoire maximale du processus (module resource, « resident set size » maximal).

Exemple chiffre de l'agregation. Cinq latences en ms : 1, 2, 3, 4, 5.
- la MEDIANE est la valeur du milieu : 3 ms (la moitie des appels est plus rapide, la moitie plus lente) ;
- le 95e CENTILE (p95) est la valeur sous laquelle tombent 95 % des appels. Ici 4,8 ms : la 5e valeur est a la
  position 4 (en comptant depuis 0), 95 % de 4 = 3,8, soit 80 % du chemin entre 4 (position 3) et 5 (position 4)
  = 4 + 0,8 x 1 = 4,8 (interpolation lineaire, celle de numpy.percentile) ;
- le MAXIMUM est la plus grande valeur : 5 ms.
On regarde le p95 plutot que la moyenne parce qu'une demonstration est jugee sur le cas lent, pas sur le cas
moyen ; on regarde la mediane pour savoir ce que voit l'utilisateur la plupart du temps.

Objectif de latence : ce script n'en fixe AUCUN. Il compare au seul objectif ecrit dans l'historique git AVANT
cette mesure (constante OBJECTIF ci-dessous : 200 ms au 95e centile, commit 0bf69cd du 2026-11-04).

Chaque sous-jeu est mesure dans un SOUS-PROCESSUS separe : (1) la memoire maximale d'un processus ne redescend
jamais, donc un sous-jeu ne doit pas heriter du pic du precedent ; (2) charger PyTorch et XGBoost / LightGBM dans le
meme processus peut le bloquer (voir l'explication en tete de scripts/preparer_demo.py), l'inference les isole
deja sur un coeur, mais un processus par sous-jeu garde la mesure propre. Les sous-jeux sont mesures a la suite,
jamais en parallele (deux mesures en meme temps se ralentiraient l'une l'autre).

Utilisation, depuis la racine du depot (duree : quelques minutes) :

    python scripts/mesurer_performances.py
    python scripts/mesurer_performances.py --sous-jeux FD001      # un seul sous-jeu (essai rapide)
    python scripts/mesurer_performances.py --repetitions 5        # 5 series de latence au lieu de 3
    python scripts/mesurer_performances.py --dossier-sortie /tmp/essai   # ecrit ailleurs que dans docs/ (verification)
    python scripts/mesurer_performances.py --demonstration       # durees de la demonstration (rejeux du jury, ouverture de la page)

Option --demonstration : mesure, en sous-processus avec le meme interpreteur, la duree de `scripts/rejouer_pour_le_jury.py`
(3 fois pour FD001, puis FD002, puis FD004 moteur 25) et le temps d'ouverture de la page « Tester un moteur » jusqu'a une
prediction (streamlit AppTest : temps de rendu SANS navigateur). Elle ecrit demonstration_<date>_<HHMM>.json et
demonstration_<date>_<HHMM>_sortie_brute.txt dans docs/resultats/mesures/ et ajoute une section au README, sans toucher
aux archives de latence.

Option --api : lance l'API (uvicorn, port libre, un seul processus, reutilise scripts/verifier_api.py), attend /sante (duree du
demarrage), puis, pour 6 cas (POST /predire origine connue et sans origine en sous-jeu auto, sur le moteur 1 du test de FD001 (le plus
court) puis sur celui qui a le plus de cycles (cherche par le calcul : l'API est interrogee moteur par moteur) ; POST /predire/fichier ; GET /sante), fait 10 appels de chauffe non comptes puis 240 appels sequentiels chronometres cote client (httpx ; --nb-chauffe
et --nb-appels pour changer). Ecrit api_<date>_<HHMM>.json et api_<date>_<HHMM>_brut.csv.gz dans docs/resultats/mesures/ et ajoute
une section au README. L'API est toujours arretee a la fin. Le p95 est compare a l'objectif de 200 ms (EX-23) pour information.
"""

import argparse
import csv
import datetime
import gc
import gzip
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

# le module resource n'existe que sous Unix (macOS, Linux) : sous Windows, l'importer sans condition empechait
# meme de COLLECTER la suite de tests (tests/test_mesures.py importe ce script ; anomalie ANO-01 de
# docs/recette/fiches_ivvq_2026-12-09.md). On l'importe donc seulement s'il existe ; sinon la memoire maximale
# n'est pas mesuree (NaN), et le reste du script garde le meme comportement sous Unix.
try:
    import resource  # Unix seulement
except ImportError:  # Windows
    resource = None

# racine du depot = dossier parent de scripts/ ; elle est ajoutee au chemin d'import pour "import src..."
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)
if DOSSIER_SCRIPTS not in sys.path:
    sys.path.insert(0, DOSSIER_SCRIPTS)  # pour "import verifier_api" (mode --api), quel que soit le dossier de lancement

DOSSIER_MESURES = os.path.join(RACINE_DEPOT, "docs", "resultats", "mesures")
SOUS_JEUX = ["FD001", "FD002", "FD003", "FD004"]

# L'OBJECTIF de latence retrouve dans l'historique git (git log -S "CIBLE_MS_DEFAUT", puis git blame) : c'est le
# premier objectif ecrit dans le depot, anterieur a toute mesure de ce script. Il n'est PAS choisi ici.
OBJECTIF = {}
OBJECTIF["valeur_ms"] = 200.0
OBJECTIF["statistique"] = "p95"
OBJECTIF["regle"] = "la cible est atteinte si p95 <= cible"  # docstring de benchmark_temps_reponse, meme commit
OBJECTIF["commit"] = "0bf69cd (copie identique : 2dd4a5c)"
OBJECTIF["date"] = "2026-11-04 16:02:01 +0100"
OBJECTIF["auteur"] = "benassou423"
OBJECTIF["fichier"] = "src/demo.py, ligne 76 (module supprime depuis ; present dans la branche phase-04/prototype-ben)"
OBJECTIF["phrase"] = "CIBLE_MS_DEFAUT = 200.0  # temps de reponse cible pour UN moteur (exigence non fonctionnelle)"
# seconde source du MEME objectif, atteignable depuis l'historique de main (0bf69cd n'existe que dans une branche
# qui peut etre supprimee) : le commit f2389b8 (ancetre de HEAD) ecrit la cible dans docs/STATUS.md
OBJECTIF["trace_main_commit"] = "f2389b8"
OBJECTIF["trace_main_date"] = "2026-11-05 00:50:15 +0100"
OBJECTIF["trace_main_fichier"] = "docs/STATUS.md"
OBJECTIF["trace_main_phrase"] = "préparation + prédiction d'un moteur en 35,6 ms au 95e centile (cible 200 ms), mesuré sous charge."

# protocole de mesure
NB_MOTEURS_DEFAUT = 12  # moteurs de test, repartis regulierement sur la liste des moteurs du sous-jeu
NB_CYCLES_DEFAUT = 20  # cycles par moteur, repartis regulierement du cycle 1 au dernier cycle observe
NB_CHARGEMENTS_DEFAUT = 3  # chargements successifs des modeles (dispersion du temps de chargement)
NB_REPETITIONS_DEFAUT = 3  # series successives de la mesure de latence (dispersion entre series)

# colonnes du fichier brut : une ligne par (appel, modele)
COLONNES_BRUT = ["sous_jeu", "modele", "serie", "moteur", "cycle", "appel", "a_froid", "temps_preparation_ms", "temps_modele_ms"]


# ---------------------------------------------------------------------------------------------------
# Fonctions d'agregation (sans dependance au reste du projet : testees a la main dans tests/test_mesures.py)
# ---------------------------------------------------------------------------------------------------

def resumer_valeurs(valeurs):
    """
    Resume une liste de mesures : nombre, mediane, 95e centile et maximum.

    Parameters
    ----------
    valeurs : list de float
        Les mesures (par exemple des latences en ms).

    Returns
    -------
    dict
        "nb" (int), "mediane" (float), "p95" (float, interpolation lineaire de numpy.percentile), "max" (float).
    """
    tableau = np.asarray(valeurs, dtype=float)
    resume = {}
    resume["nb"] = int(len(tableau))
    resume["mediane"] = float(np.median(tableau))
    resume["p95"] = float(np.percentile(tableau, 95))
    resume["max"] = float(np.max(tableau))
    return resume


def agreger_lignes(lignes, objectif_ms=None):
    """
    Agrege les lignes brutes : une latence = temps de preparation + temps du modele, par sous-jeu et par modele.

    Les appels « a froid » (le tout premier appel apres le chargement) sont mis de cote : ils ne comptent pas dans
    la mediane, le p95 ni le maximum, et sont donnes a part.

    Parameters
    ----------
    lignes : list de dict
        Les lignes du fichier brut (cles de COLONNES_BRUT ; les temps peuvent etre des chaines, comme dans un CSV).
    objectif_ms : float ou None, optionnel
        L'objectif de latence au 95e centile (None : OBJECTIF["valeur_ms"]).

    Returns
    -------
    dict
        sous_jeu -> modele -> {"nb", "mediane_ms", "p95_ms", "max_ms", "a_froid_ms", "ecart_p95_objectif_ms",
        "objectif_tenu", "series"}. La mediane, le p95 et le maximum portent sur TOUS les appels a chaud de toutes
        les series reunis ; "series" donne la dispersion : "nb_series", "p95_par_serie_ms" (dans l'ordre des series),
        "p95_min_ms", "p95_max_ms" et "p95_etendue_ms" (max - min). Une ligne sans colonne "serie" (archive
        anterieure a l'option --repetitions) compte comme la serie 1.
    """
    if objectif_ms is None:
        objectif_ms = OBJECTIF["valeur_ms"]

    # 1. regroupement des latences par (sous-jeu, modele), chaud et froid separes
    groupes = {}
    for ligne in lignes:
        cle = (ligne["sous_jeu"], ligne["modele"])
        if cle not in groupes:
            groupes[cle] = {"chaud": [], "froid": [], "series": {}}
        latence = float(ligne["temps_preparation_ms"]) + float(ligne["temps_modele_ms"])
        if int(ligne["a_froid"]) == 1:
            groupes[cle]["froid"].append(latence)
        else:
            groupes[cle]["chaud"].append(latence)
            # la meme latence est rangee aussi dans sa serie (pour le p95 de chaque serie)
            numero_serie = int(ligne.get("serie", 1))
            if numero_serie not in groupes[cle]["series"]:
                groupes[cle]["series"][numero_serie] = []
            groupes[cle]["series"][numero_serie].append(latence)

    # 2. resume de chaque groupe, compare a l'objectif
    agreges = {}
    for cle in groupes:
        sous_jeu = cle[0]
        modele = cle[1]
        if sous_jeu not in agreges:
            agreges[sous_jeu] = {}
        resume = resumer_valeurs(groupes[cle]["chaud"])
        entree = {}
        entree["nb"] = resume["nb"]
        entree["mediane_ms"] = round(resume["mediane"], 4)
        entree["p95_ms"] = round(resume["p95"], 4)
        entree["max_ms"] = round(resume["max"], 4)
        entree["a_froid_ms"] = None
        if len(groupes[cle]["froid"]) > 0:
            entree["a_froid_ms"] = round(groupes[cle]["froid"][0], 4)
        entree["ecart_p95_objectif_ms"] = round(resume["p95"] - objectif_ms, 4)
        entree["objectif_tenu"] = bool(resume["p95"] <= objectif_ms)
        # dispersion entre series : le p95 de chaque serie (dans l'ordre des numeros de serie), puis min, max, etendue
        p95_par_serie = []
        for numero_serie in sorted(groupes[cle]["series"].keys()):
            p95_par_serie.append(round(resumer_valeurs(groupes[cle]["series"][numero_serie])["p95"], 4))
        series = {}
        series["nb_series"] = len(p95_par_serie)
        series["p95_par_serie_ms"] = p95_par_serie
        series["p95_min_ms"] = round(min(p95_par_serie), 4)
        series["p95_max_ms"] = round(max(p95_par_serie), 4)
        series["p95_etendue_ms"] = round(max(p95_par_serie) - min(p95_par_serie), 4)
        entree["series"] = series
        agreges[sous_jeu][modele] = entree
    return agreges


def planifier_appels(sous_jeu, nb_moteurs=NB_MOTEURS_DEFAUT, nb_cycles=NB_CYCLES_DEFAUT):
    """
    Choisit, sans hasard, les appels a mesurer : `nb_moteurs` moteurs de test x `nb_cycles` cycles chacun.

    Les moteurs sont repartis regulierement sur la liste triee des moteurs de test ; pour chaque moteur, les cycles
    sont repartis regulierement du cycle 1 au dernier cycle observe (donc des preparations courtes et longues).
    Le test officiel ne sert ici qu'a MESURER UN TEMPS : aucune valeur de RUL n'est lue pour choisir ou regler.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    nb_moteurs : int, optionnel
        Nombre de moteurs de test.
    nb_cycles : int, optionnel
        Nombre de cycles par moteur (au moins 2).

    Returns
    -------
    tuple (list de tuple, dict)
        La liste des appels (moteur, cycle) dans l'ordre d'execution, et les mesures brutes de chaque moteur
        (moteur -> DataFrame), pour ne pas relire les fichiers pendant le chronometrage.
    """
    from src import inference as inf  # import tardif : le processus parent n'a pas besoin de PyTorch

    moteurs = inf.lister_moteurs_test(sous_jeu)
    appels = []
    mesures_par_moteur = {}
    for numero in range(nb_moteurs):
        position = (numero * len(moteurs)) // nb_moteurs
        moteur = moteurs[position]
        mesures = inf.mesures_moteur_test(sous_jeu, moteur)["mesures"]
        mesures_par_moteur[moteur] = mesures
        nb_cycles_moteur = int(len(mesures))
        for rang in range(nb_cycles):
            cycle = 1 + (rang * (nb_cycles_moteur - 1)) // (nb_cycles - 1)
            appels.append((moteur, cycle))
    return appels, mesures_par_moteur


# ---------------------------------------------------------------------------------------------------
# Releve des conditions de mesure
# ---------------------------------------------------------------------------------------------------

def lire_sysctl(cle):
    """
    Lit une valeur systeme macOS avec `sysctl -n` (chaine vide si la commande n'existe pas ou echoue).

    Parameters
    ----------
    cle : str
        Le nom de la valeur (par exemple "machdep.cpu.brand_string").

    Returns
    -------
    str
        La valeur lue, ou "".
    """
    try:
        sortie = subprocess.run(["sysctl", "-n", cle], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return sortie.stdout.strip()


def lire_git(arguments):
    """
    Lance une commande git (lecture seule) dans le depot et renvoie sa sortie, ou "" en cas d'echec.

    Parameters
    ----------
    arguments : list de str
        Les arguments apres "git" (par exemple ["rev-parse", "HEAD"]).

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


def relever_conditions():
    """
    Releve les conditions de la mesure : machine, systeme, versions des logiciels, commit du code mesure.

    Returns
    -------
    dict
        Les conditions (sans nom de machine ni identifiant personnel).
    """
    conditions = {}
    conditions["systeme"] = platform.platform()
    conditions["architecture"] = platform.machine()
    processeur = lire_sysctl("machdep.cpu.brand_string")
    if processeur == "":
        processeur = platform.processor()
    conditions["processeur"] = processeur
    conditions["nb_coeurs_logiques"] = os.cpu_count()
    memoire_octets = lire_sysctl("hw.memsize")
    conditions["memoire_totale_go"] = None
    if memoire_octets != "":
        conditions["memoire_totale_go"] = round(int(memoire_octets) / (1024 ** 3), 1)
    conditions["python"] = platform.python_version()
    versions = {}
    for paquet in ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "torch", "joblib"]:
        try:
            versions[paquet] = importlib.metadata.version(paquet)
        except importlib.metadata.PackageNotFoundError:
            versions[paquet] = "non installe"
    conditions["paquets"] = versions
    conditions["commit"] = lire_git(["rev-parse", "HEAD"])
    modifications = lire_git(["status", "--porcelain"])
    conditions["arbre_de_travail_propre"] = bool(modifications == "")
    conditions["calcul"] = "1 coeur (OMP_NUM_THREADS=1, comme l'application ; src.inference regle PyTorch sur 1 coeur)"
    return conditions


def memoire_max_mo():
    """
    Memoire residente MAXIMALE du processus depuis son demarrage, en Mo (module resource).

    Returns
    -------
    float
        Mo (1 Mo = 1 048 576 octets). Sous macOS getrusage donne des octets, sous Linux des kilo-octets.
        NaN sous Windows, ou le module resource n'existe pas (mesure non faite, jamais inventee).
    """
    if resource is None:  # Windows : pas de getrusage, on ne mesure pas
        return float("nan")
    valeur = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    octets = float(valeur)
    if sys.platform != "darwin":
        octets = octets * 1024.0
    return octets / (1024.0 * 1024.0)


# ---------------------------------------------------------------------------------------------------
# Mesure d'UN sous-jeu (executee dans un sous-processus)
# ---------------------------------------------------------------------------------------------------

def mesurer_un_sous_jeu(sous_jeu, nb_moteurs, nb_cycles, nb_chargements, nb_repetitions=NB_REPETITIONS_DEFAUT):
    """
    Mesure le chargement, la latence de chaque modele et la memoire pour un sous-jeu, dans CE processus.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    nb_moteurs : int
        Nombre de moteurs de test mesures.
    nb_cycles : int
        Nombre de cycles par moteur.
    nb_chargements : int
        Nombre de chargements des modeles : le premier sert aux predictions et a la memoire, les suivants sont des
        rechargements (temps seulement, faits apres le releve de memoire).
    nb_repetitions : int, optionnel
        Nombre de series successives de la mesure de latence (chacune rejoue les memes nb_moteurs x nb_cycles
        appels, a la suite de la precedente, dans ce processus). L'appel a froid n'est fait qu'une fois, avant la serie 1.

    Returns
    -------
    dict
        "chargements_s" (list), "memoire_mo" (apres imports, apres le premier chargement, a la fin),
        "modeles_mesures" (list), "modeles_indisponibles" (dict), "charge_systeme" (debut / fin),
        "lignes" (les lignes brutes, une par appel et par modele).
    """
    from src import inference as inf  # importe xgboost avant torch (ordre voulu du projet)

    resultat = {}
    resultat["charge_systeme"] = {"debut": list(os.getloadavg())}
    memoire = {}
    memoire["apres_imports_mo"] = round(memoire_max_mo(), 1)

    # (a) PREMIER chargement des modeles de la demonstration (celui que vit l'application au demarrage) ; rien n'est
    # entraine ni ecrit (pas de modele absent entraine : une mesure ne doit pas melanger entrainement et inference)
    chargements = []
    debut = time.perf_counter()
    inference = inf.charger_modeles(sous_jeu, modeles=inf.MODELES_DEMO, entrainer_si_absent=False, sauvegarder=False)
    chargements.append(round(time.perf_counter() - debut, 4))
    memoire["apres_premier_chargement_mo"] = round(memoire_max_mo(), 1)
    resultat["modeles_indisponibles"] = inference["indisponibles"]
    modeles_mesures = list(inference["modeles"].keys())
    resultat["modeles_mesures"] = modeles_mesures

    # (b) latence : la prediction de tous les modeles disponibles au cycle t, avec les temps de preparation et de modele
    appels, mesures_par_moteur = planifier_appels(sous_jeu, nb_moteurs, nb_cycles)
    lignes = []
    # une SEQUENCE = (serie, numero d'appel, a_froid, (moteur, cycle)). L'appel 0 de la serie 1 est LE PREMIER appel apres le
    # chargement (a froid) : il refait le premier appel prevu au plan, et n'est fait qu'une fois (les series suivantes
    # partent de caches deja chauds). Chaque serie rejoue ensuite tout le plan, a la suite de la precedente.
    sequence = [(1, 0, 1, appels[0])]
    for serie in range(1, nb_repetitions + 1):
        for numero in range(len(appels)):
            sequence.append((serie, numero + 1, 0, appels[numero]))
    for rang in sequence:
        numero_serie = rang[0]
        numero_appel = rang[1]
        a_froid = rang[2]
        moteur = rang[3][0]
        cycle = rang[3][1]
        prediction = inf.predire_au_cycle(inference, mesures_par_moteur[moteur], cycle)
        for modele in modeles_mesures:
            ligne = {}
            ligne["sous_jeu"] = sous_jeu
            ligne["modele"] = modele
            ligne["serie"] = int(numero_serie)
            ligne["moteur"] = int(moteur)
            ligne["cycle"] = int(cycle)
            ligne["appel"] = int(numero_appel)
            ligne["a_froid"] = int(a_froid)
            ligne["temps_preparation_ms"] = round(prediction["temps_preparation_ms"], 4)
            ligne["temps_modele_ms"] = round(prediction["temps_ms"][modele], 4)
            lignes.append(ligne)
    resultat["lignes"] = lignes

    # (c) memoire maximale, releve AVANT les rechargements : un seul jeu de modeles est en memoire, comme dans l'application
    memoire["fin_mo"] = round(memoire_max_mo(), 1)
    resultat["memoire_mo"] = memoire

    # (a, suite) rechargements : l'ancien jeu est libere AVANT de recharger (sinon deux jeux coexistent), et ces temps
    # sont chronometres apres le releve de memoire pour ne pas la gonfler ; ils profitent du cache disque
    for numero in range(1, nb_chargements):
        inference = None
        gc.collect()
        debut = time.perf_counter()
        inference = inf.charger_modeles(sous_jeu, modeles=inf.MODELES_DEMO, entrainer_si_absent=False, sauvegarder=False)
        chargements.append(round(time.perf_counter() - debut, 4))
    resultat["chargements_s"] = chargements
    resultat["charge_systeme"]["fin"] = list(os.getloadavg())
    return resultat


# ---------------------------------------------------------------------------------------------------
# Ecriture des fichiers archives
# ---------------------------------------------------------------------------------------------------

def ecrire_brut(lignes, chemin):
    """
    Ecrit le fichier brut (CSV compresse), une ligne par appel et par modele.

    Parameters
    ----------
    lignes : list de dict
        Les lignes brutes (cles de COLONNES_BRUT).
    chemin : str
        Le fichier a ecrire (.csv.gz).
    """
    with gzip.open(chemin, "wt", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.writer(fichier)
        ecrivain.writerow(COLONNES_BRUT)
        for ligne in lignes:
            valeurs = []
            for colonne in COLONNES_BRUT:
                valeurs.append(ligne[colonne])
            ecrivain.writerow(valeurs)


def lire_brut(chemin):
    """
    Relit un fichier brut ecrit par `ecrire_brut`.

    Parameters
    ----------
    chemin : str
        Le fichier .csv.gz.

    Returns
    -------
    list de dict
        Une ligne par appel et par modele (toutes les valeurs sont des chaines de caracteres).
    """
    lignes = []
    with gzip.open(chemin, "rt", newline="", encoding="utf-8") as fichier:
        for ligne in csv.DictReader(fichier):
            lignes.append(ligne)
    return lignes


def ecrire_readme(resultat, chemin, nom_json, nom_brut):
    """
    Ecrit docs/resultats/mesures/README.md : tableaux, comparaison a l'objectif, conditions et limites.

    Parameters
    ----------
    resultat : dict
        Le contenu du fichier JSON archive.
    chemin : str
        Le README a ecrire.
    nom_json : str
        Nom du fichier JSON (cite dans le README).
    nom_brut : str
        Nom du fichier brut (cite dans le README).
    """
    objectif = resultat["objectif"]
    conditions = resultat["conditions"]
    protocole = resultat["protocole"]
    lignes = []
    lignes.append("# Mesures de performance de l'inférence en direct")
    lignes.append("")
    lignes.append("Fichier GÉNÉRÉ par `scripts/mesurer_performances.py` le " + resultat["date"] + " : ne pas le modifier à la main.")
    lignes.append("")
    lignes.append("- Valeurs agrégées et conditions : [`" + nom_json + "`](" + nom_json + ")")
    lignes.append("- Données brutes, une ligne par appel et par modèle : [`" + nom_brut + "`](" + nom_brut + ")")
    lignes.append("")

    # objectif retrouve
    lignes.append("## Objectif de latence retrouvé (fixé avant cette mesure)")
    lignes.append("")
    lignes.append("Premier objectif de latence écrit dans le dépôt (`git log -S`, puis `git blame`) : " + str(objectif["valeur_ms"]) + " ms au "
                  + "95e centile ; règle : « " + objectif["regle"] + " ».")
    lignes.append("")
    lignes.append("- Commit : " + objectif["commit"] + ", le " + objectif["date"] + " (" + objectif["auteur"] + ")")
    lignes.append("- Fichier : " + objectif["fichier"])
    lignes.append("- Phrase exacte : `" + objectif["phrase"] + "`")
    lignes.append("- Seconde source, dans l'historique de `main` : commit " + objectif["trace_main_commit"] + ", le " + objectif["trace_main_date"]
                  + ", `" + objectif["trace_main_fichier"] + "` : « " + objectif["trace_main_phrase"] + " »")
    lignes.append("")
    lignes.append("Cet objectif n'a pas été choisi ni ajusté pour cette mesure. Il a été écrit pour un autre geste : préparer et "
                  "prédire TOUS les cycles d'un moteur avec XGBoost seul (ancien module `src/demo.py`). Ici il est appliqué "
                  "tel quel à une prédiction au cycle t (préparation des cycles 1..t + un modèle), pour chacun des modèles de la "
                  "démonstration. Les seuils de 500 ms (rapport de prototypage du 08/11) et de 1 s (support du 12/11) viennent de "
                  "documents hors dépôt, tous deux postérieurs à l'objectif de 200 ms (04/11) et à la mesure de 35,6 ms (05/11) : "
                  "ils ne sont pas retenus ici.")
    lignes.append("")

    # tableaux par sous-jeu
    lignes.append("## Résultats par sous-jeu")
    lignes.append("")
    lignes.append("Latence d'une prédiction au cycle t = temps de préparation des mesures 1..t + temps du modèle, en ms. "
                  + str(protocole["nb_moteurs"]) + " moteurs de test × " + str(protocole["nb_cycles"]) + " cycles = "
                  + str(protocole["nb_appels_chauds"]) + " appels par série, " + str(protocole["nb_repetitions"])
                  + " séries successives l'une après l'autre dans le même processus, soit "
                  + str(protocole["nb_appels_chauds"] * protocole["nb_repetitions"])
                  + " appels à chaud par sous-jeu et par modèle, plus 1 appel à froid (une seule fois, avant la série 1). "
                  "La médiane, le p95 et le max portent sur toutes les séries réunies ; le tableau « Dispersion entre séries » "
                  "donne le p95 de chaque série, puis le minimum, le maximum et l'étendue (max − min) entre séries.")
    lignes.append("")
    nb_tenus = 0
    nb_total = 0
    pire_p95 = -1.0
    pire_cas = ""
    for sous_jeu in resultat["sous_jeux"]:
        bloc = resultat["sous_jeux"][sous_jeu]
        lignes.append("### " + sous_jeu)
        lignes.append("")
        chargement = bloc["chargement_s"]
        texte_chargement = "- Chargement des modèles (préparation apprise sur le train + modèles) : premier chargement du processus (démarrage de l'application) " \
                           + str(chargement["a_froid_s"]) + " s"
        if len(chargement["suivants_s"]) > 0:
            texte_chargement = texte_chargement + " ; rechargements suivants (cache disque chaud) : " + str(chargement["suivants_s"]) \
                               + " s, médiane " + str(chargement["mediane_suivants_s"]) + " s"
        lignes.append(texte_chargement + ".")
        memoire = bloc["memoire_mo"]
        lignes.append("- Mémoire maximale du processus : " + str(memoire["apres_imports_mo"]) + " Mo après les imports, "
                      + str(memoire["apres_premier_chargement_mo"]) + " Mo après le premier chargement, " + str(memoire["fin_mo"])
                      + " Mo après les prédictions (un seul jeu de modèles en mémoire).")
        if len(bloc["modeles_indisponibles"]) > 0:
            lignes.append("- Modèles indisponibles (non mesurés) : " + json.dumps(bloc["modeles_indisponibles"], ensure_ascii=False))
        lignes.append("")
        lignes.append("| Modèle | À froid (ms) | Médiane (ms) | p95 (ms) | Max (ms) | Écart du p95 à " + str(objectif["valeur_ms"]) + " ms | Objectif |")
        lignes.append("|---|---|---|---|---|---|---|")
        for modele in bloc["modeles"]:
            mesure = bloc["modeles"][modele]
            verdict = "NON TENU"
            if mesure["objectif_tenu"]:
                verdict = "tenu"
            nb_total = nb_total + 1
            if mesure["objectif_tenu"]:
                nb_tenus = nb_tenus + 1
            if mesure["p95_ms"] > pire_p95:
                pire_p95 = mesure["p95_ms"]
                pire_cas = sous_jeu + " / " + modele
            lignes.append("| " + modele + " | " + str(mesure["a_froid_ms"]) + " | " + str(mesure["mediane_ms"]) + " | " + str(mesure["p95_ms"])
                          + " | " + str(mesure["max_ms"]) + " | " + format(mesure["ecart_p95_objectif_ms"], "+.4f") + " | " + verdict + " |")
        lignes.append("")
        # dispersion entre series (absente d'une archive anterieure a l'option --repetitions)
        lignes.append("Dispersion entre séries (p95 de chaque série, en ms) :")
        lignes.append("")
        lignes.append("| Modèle | p95 de chaque série | Minimum | Maximum | Étendue (max − min) |")
        lignes.append("|---|---|---|---|---|")
        for modele in bloc["modeles"]:
            series = bloc["modeles"][modele].get("series")
            if series is None:
                lignes.append("| " + modele + " | non mesurée | | | |")
                continue
            lignes.append("| " + modele + " | " + str(series["p95_par_serie_ms"]) + " | " + str(series["p95_min_ms"]) + " | "
                          + str(series["p95_max_ms"]) + " | " + str(series["p95_etendue_ms"]) + " |")
        lignes.append("")

    lignes.append("## Comparaison à l'objectif")
    lignes.append("")
    lignes.append(str(nb_tenus) + " lignes sur " + str(nb_total) + " (sous-jeu × modèle) ont un p95 inférieur ou égal à "
                  + str(objectif["valeur_ms"]) + " ms. Le p95 le plus élevé est de " + str(pire_p95) + " ms (" + pire_cas
                  + "). L'écart est donné en ms : négatif = marge sous l'objectif, positif = dépassement.")
    lignes.append("")

    # conditions
    lignes.append("## Conditions de mesure")
    lignes.append("")
    lignes.append("- Date : " + resultat["date"] + " (heure de fin de mesure : " + resultat["heure_fin"] + ")")
    lignes.append("- Machine : " + str(conditions["processeur"]) + ", " + str(conditions["nb_coeurs_logiques"]) + " coeurs logiques, "
                  + str(conditions["memoire_totale_go"]) + " Go de mémoire")
    lignes.append("- Système : " + conditions["systeme"])
    lignes.append("- Python " + conditions["python"] + " ; paquets : " + json.dumps(conditions["paquets"], ensure_ascii=False))
    lignes.append("- Calcul : " + conditions["calcul"])
    lignes.append("- Commit du code mesuré : `" + conditions["commit"] + "`, arbre de travail propre : " + str(conditions["arbre_de_travail_propre"]))
    if not conditions["arbre_de_travail_propre"]:
        lignes.append("  - ATTENTION : l'arbre de travail contenait des modifications non commitées, le commit ci-dessus n'est donc pas exactement le code mesuré : mesure NON définitive, à régénérer après le commit.")
    lignes.append("- Protocole : " + str(protocole["nb_moteurs"]) + " moteurs de test répartis régulièrement, " + str(protocole["nb_cycles"])
                  + " cycles par moteur répartis du cycle 1 au dernier cycle observe ; " + str(protocole["nb_repetitions"])
                  + " séries de latence ; 1 appel à froid (le premier après le chargement) "
                  + "à part ; " + str(protocole["nb_chargements"]) + " chargements par sous-jeu ; un sous-processus par sous-jeu, "
                  + "sous-jeux mesurés à la suite.")
    lignes.append("- Charge de la machine (`os.getloadavg`, moyennes sur 1, 5 et 15 minutes), au début puis à la fin de chaque sous-jeu :")
    for sous_jeu in resultat["sous_jeux"]:
        charge = resultat["sous_jeux"][sous_jeu]["charge_systeme"]
        lignes.append("  - " + sous_jeu + " : " + str(charge["debut"]) + " puis " + str(charge["fin"]))
    if conditions["nb_coeurs_logiques"] is not None:
        for sous_jeu in resultat["sous_jeux"]:
            if max(resultat["sous_jeux"][sous_jeu]["charge_systeme"]["debut"]) > conditions["nb_coeurs_logiques"]:
                lignes.append("  - ATTENTION : charge de la machine supérieure au nombre de coeurs pendant " + sous_jeu + " : temps pessimistes.")
    lignes.append("")

    # limites
    lignes.append("## Ce que cette mesure ne dit pas")
    lignes.append("")
    lignes.append("- Une seule machine, un seul système : un autre ordinateur donnera d'autres temps. Aucune mesure sur le matériel de la démonstration devant le jury, sauf si le jury lance `scripts/rejouer_pour_le_jury.py` sur cette machine.")
    lignes.append("- Les séries sont rejouées à la suite dans le même processus : elles mesurent la stabilité du chiffre d'un passage à l'autre, pas son indépendance d'une autre machine ni d'un autre moment de la journée. Avec "
                  + str(protocole["nb_repetitions"])
                  + " séries, l'étendue est une indication, pas un intervalle de confiance. Une étendue grande face à la médiane signale une machine chargée ou instable.")
    lignes.append("- Aucune charge concurrente contrôlée : la charge machine relevée ci-dessus montre ce qui tournait en parallèle ; si elle est élevée, les temps sont pessimistes. Aucun test de plusieurs utilisateurs à la fois.")
    lignes.append("- Aucun réseau ni interface : le temps mesuré est celui du calcul (`predire_au_cycle`), sans Streamlit, sans lecture de fichier importé ni écriture du journal.")
    lignes.append("- Les temps de préparation et de modèle viennent des chronomètres de `predire_au_cycle` (`time.perf_counter`) ; la latence d'un modèle compte la préparation commune, comptée une fois par appel.")
    lignes.append("- Le premier chargement est mesuré dans un processus neuf mais le cache disque du système peut déjà contenir les fichiers de modèles (lancements précédents) : ce n'est pas un démarrage machine froide. Les rechargements suivants sont donnés à titre secondaire.")
    lignes.append("- L'objectif de 200 ms a été écrit pour un autre geste (voir plus haut) : la comparaison est indicative sur le périmètre, exacte sur la valeur et la statistique (p95).")
    lignes.append("- La mémoire est le pic du processus entier (Python, bibliothèques, données du train du sous-jeu, modèles), pas celle d'un seul modèle.")
    lignes.append("")
    lignes.append("## Rejouer")
    lignes.append("")
    lignes.append("```")
    lignes.append("python scripts/mesurer_performances.py        # régénère ces trois fichiers (quelques minutes ; --repetitions N : N séries)")
    lignes.append("python scripts/rejouer_pour_le_jury.py        # mesure en direct, moins de 2 minutes, compare à ce fichier")
    lignes.append("```")
    lignes.append("")
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write("\n".join(lignes))
    # une mesure de demonstration deja archivee dans ce dossier reste dans le README (section ajoutee a la fin)
    completer_readme_demonstration(os.path.dirname(os.path.abspath(chemin)))
    completer_readme_api(os.path.dirname(os.path.abspath(chemin)))  # (sans effet s'il n'y a pas d'archive de l'API)


# ---------------------------------------------------------------------------------------------------
# Option --demonstration : durees de la demonstration devant le jury (rejeux et ouverture de la page)
# ---------------------------------------------------------------------------------------------------

NB_REJEUX_DEFAUT = 3  # rejeux complets de FD001 (dispersion d'un rejeu a l'autre)
NB_OUVERTURES_SUIVANTES_DEFAUT = 2  # ouvertures de la page apres la premiere (meme processus)
DELAI_COMMANDE_S = 900  # un rejeu dure environ 20 a 120 s : marge pour une machine chargee
PREFIXE_DEMONSTRATION = "demonstration_"
MARQUEUR_SECTION_DEMONSTRATION = "<!-- section-demonstration -->"
MOTS_DES_VERDICTS = ["identique", "ECART", "non référencée", "objectif tenu", "Aucun écart", "Durée totale"]
CYCLE_PAGE = 5  # nombre de vols recus avant d'afficher la prediction (comme tests/test_application.py)
DELAI_PAGE_S = 180  # delai maximal d'un run de l'application dans AppTest


def lancer_commande_chronometree(commande, delai_s=DELAI_COMMANDE_S):
    """
    Lance une commande dans un sous-processus, la chronometre et garde ce qu'elle affiche.

    Parameters
    ----------
    commande : list de str
        La commande complete (interpreteur compris).
    delai_s : float, optionnel
        Delai maximal en secondes ; au-dela, le sous-processus est arrete.

    Returns
    -------
    dict
        "duree_s", "code_sortie" (None si le delai est depasse), "delai_depasse" et "sortie" (texte affiche,
        erreurs comprises).
    """
    debut = time.perf_counter()
    resultat = {}
    resultat["delai_depasse"] = False
    try:
        execution = subprocess.run(commande, cwd=RACINE_DEPOT, capture_output=True, text=True, timeout=delai_s)
        resultat["code_sortie"] = execution.returncode
        resultat["sortie"] = execution.stdout + execution.stderr
    except subprocess.TimeoutExpired as erreur:
        resultat["code_sortie"] = None
        resultat["delai_depasse"] = True
        resultat["sortie"] = "DELAI DEPASSE (" + str(delai_s) + " s)\n"
        # en cas de delai depasse, subprocess renvoie des octets meme avec text=True : on les decode
        for reste in [erreur.stdout, erreur.stderr]:
            if isinstance(reste, bytes):
                reste = reste.decode("utf-8", "replace")
            if reste is not None:
                resultat["sortie"] = resultat["sortie"] + reste
    resultat["duree_s"] = round(time.perf_counter() - debut, 2)
    return resultat


def extraire_lignes_verdict(texte):
    """
    Garde les lignes d'un affichage de rejeu qui portent un verdict ou la duree totale.

    Parameters
    ----------
    texte : str
        Tout ce que le rejeu a affiche.

    Returns
    -------
    list de str
        Les lignes retenues, sans espaces de bord.
    """
    retenues = []
    for ligne in texte.splitlines():
        for mot in MOTS_DES_VERDICTS:
            if mot in ligne:
                retenues.append(ligne.strip())
                break
    return retenues


def plan_des_rejeux(nb_rejeux):
    """
    Liste les rejeux a chronometrer : N fois FD001, puis FD002, puis FD004 moteur 25 (une fois chacun).

    Parameters
    ----------
    nb_rejeux : int
        Nombre de rejeux complets de FD001.

    Returns
    -------
    list de tuple (str, list de str)
        Pour chaque rejeu : son nom et ses arguments apres le script (sans interpreteur).
    """
    plan = []
    for rang in range(nb_rejeux):
        plan.append(("FD001 (rejeu " + str(rang + 1) + ")", []))
    plan.append(("FD002", ["--sous-jeu", "FD002"]))
    plan.append(("FD004 moteur 25", ["--sous-jeu", "FD004", "--moteur", "25"]))
    return plan


def mesurer_rejeux(nb_rejeux, executer=lancer_commande_chronometree):
    """
    Chronometre les rejeux du plan, a la suite, chacun dans son sous-processus (jamais en parallele).

    Parameters
    ----------
    nb_rejeux : int
        Nombre de rejeux complets de FD001.
    executer : fonction, optionnel
        Prend la commande, renvoie le dict de `lancer_commande_chronometree` (remplacable dans les tests).

    Returns
    -------
    list de dict
        Par rejeu : "nom", "commande", "duree_s", "code_sortie", "delai_depasse", "lignes_verdict" et "sortie".
    """
    script = os.path.join("scripts", "rejouer_pour_le_jury.py")
    mesures = []
    for nom, arguments in plan_des_rejeux(nb_rejeux):
        commande = [sys.executable, script] + arguments
        print("Rejeu " + nom + " ...", flush=True)
        resultat = executer(commande)
        mesure = {}
        mesure["nom"] = nom
        mesure["commande"] = ("python " + script + " " + " ".join(arguments)).strip()
        mesure["duree_s"] = resultat["duree_s"]
        mesure["code_sortie"] = resultat["code_sortie"]
        mesure["delai_depasse"] = resultat["delai_depasse"]
        mesure["lignes_verdict"] = extraire_lignes_verdict(resultat["sortie"])
        mesure["sortie"] = resultat["sortie"]
        mesures.append(mesure)
        print("  " + str(mesure["duree_s"]) + " s, code de sortie " + str(mesure["code_sortie"]), flush=True)
    return mesures


def prediction_complete(etat, nb_exceptions):
    """
    Dit si la page a bien affiche des predictions completes : aucune exception et CYCLE_PAGE valeurs par modele.

    Parameters
    ----------
    etat : dict-like
        L'etat de session de l'application (cle "live_predictions" : modele -> liste des RUL predites).
    nb_exceptions : int
        Nombre d'exceptions affichees par l'application.

    Returns
    -------
    bool
        True seulement si tout est la (la page cree la liste d'un modele AVANT de la remplir : une cle ne suffit pas).
    """
    if nb_exceptions != 0:
        return False
    if "live_predictions" not in etat:
        return False
    predictions = etat["live_predictions"]
    if len(predictions) == 0:
        return False
    for modele in predictions:
        if len(predictions[modele]) != CYCLE_PAGE:
            return False
    return True


def choisir_moteur_et_predire(application, sous_jeu):
    """
    Dans une application AppTest deja lancee : choisit un sous-jeu puis le moteur 1, recoit CYCLE_PAGE vols et calcule.

    Parameters
    ----------
    application : streamlit.testing.v1.AppTest
        L'application, deja lancee une fois.
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    dict
        "sous_jeu_s" (changer de sous-jeu : modeles charges si besoin), "choix_moteur_s", "prediction_s", "total_s",
        "exceptions" et "prediction_affichee".
    """
    mesure = {}
    debut = time.perf_counter()
    application.selectbox(key="live_sous_jeu").select(sous_jeu).run()
    t_sous_jeu = time.perf_counter()
    application.selectbox(key="live_numero").select(1).run()
    t_choix = time.perf_counter()
    application.session_state["live_cycle"] = CYCLE_PAGE
    application.run()
    t_fin = time.perf_counter()
    mesure["sous_jeu_s"] = round(t_sous_jeu - debut, 3)
    mesure["choix_moteur_s"] = round(t_choix - t_sous_jeu, 3)
    mesure["prediction_s"] = round(t_fin - t_choix, 3)
    mesure["total_s"] = round(t_fin - debut, 3)
    mesure["exceptions"] = len(application.exception)
    mesure["prediction_affichee"] = prediction_complete(application.session_state, mesure["exceptions"])
    return mesure


def mesurer_ouverture_de_la_page(nb_suivantes):
    """
    Mesure, SANS navigateur, l'ouverture de la page « Tester un moteur » jusqu'a une prediction (streamlit AppTest).

    La premiere ouverture du processus est chronometree depuis l'import des bibliotheques de calcul (torch, xgboost,
    lightgbm, scikit-learn : l'application les importe a la premiere ouverture) et comprend le chargement des modeles
    de FD001. Viennent ensuite `nb_suivantes` ouvertures dans le meme processus (caches chauds), puis deux changements
    de sous-jeu dans la page deja ouverte : vers FD002 (modeles de FD002 a charger) puis retour vers FD001 (deja
    charges). Chaque ouverture : (1) lancer l'application, (2) choisir FD001 puis le moteur 1, (3) recevoir CYCLE_PAGE
    vols et calculer les predictions, comme tests/test_application.py. C'est un temps de rendu cote serveur Python :
    il ne contient ni le navigateur, ni le reseau, ni l'affichage reel des graphiques.

    Parameters
    ----------
    nb_suivantes : int
        Nombre d'ouvertures apres la premiere.

    Returns
    -------
    dict
        "ouvertures" (liste de dict : rang, imports_s, ouverture_s, choix_moteur_s, prediction_s, total_s, exceptions,
        prediction_affichee ; imports_s est compte dans total_s de la premiere ouverture et vaut 0 ensuite),
        "changements" (liste de dict de `choisir_moteur_et_predire`, plus "vers") et "cycle".
    """
    debut_imports = time.perf_counter()
    if RACINE_DEPOT not in sys.path:
        sys.path.insert(0, RACINE_DEPOT)
    from src import inference  # noqa: F401  (xgboost avant torch, voir src/deep_learning.py)
    from streamlit.testing.v1 import AppTest
    imports_s = round(time.perf_counter() - debut_imports, 3)

    chemin_application = os.path.join(RACINE_DEPOT, "app", "tableau_de_bord.py")
    ouvertures = []
    application = None
    for rang in range(1 + nb_suivantes):
        ouverture = {}
        ouverture["rang"] = rang + 1
        ouverture["imports_s"] = 0.0
        if rang == 0:
            ouverture["imports_s"] = imports_s
        debut = time.perf_counter()
        application = AppTest.from_file(chemin_application, default_timeout=DELAI_PAGE_S)
        application.run()
        t_ouverture = time.perf_counter()
        etapes = choisir_moteur_et_predire(application, "FD001")
        ouverture["ouverture_s"] = round(t_ouverture - debut, 3)
        ouverture["choix_moteur_s"] = round(etapes["sous_jeu_s"] + etapes["choix_moteur_s"], 3)
        ouverture["prediction_s"] = etapes["prediction_s"]
        ouverture["total_s"] = round(ouverture["imports_s"] + ouverture["ouverture_s"] + etapes["total_s"], 3)
        ouverture["exceptions"] = etapes["exceptions"]
        ouverture["prediction_affichee"] = etapes["prediction_affichee"]
        ouvertures.append(ouverture)
        print("  ouverture " + str(rang + 1) + " : " + str(ouverture["total_s"]) + " s", flush=True)
    # changements de sous-jeu dans la derniere application ouverte : FD002 (froid) puis retour a FD001 (chaud)
    changements = []
    for sous_jeu in ["FD002", "FD001"]:
        changement = choisir_moteur_et_predire(application, sous_jeu)
        changement["vers"] = sous_jeu
        changements.append(changement)
        print("  changement vers " + sous_jeu + " : " + str(changement["total_s"]) + " s", flush=True)
    return {"ouvertures": ouvertures, "changements": changements, "cycle": CYCLE_PAGE}


def mesurer_page_en_sous_processus(nb_suivantes, dossier_temporaire):
    """
    Lance `mesurer_ouverture_de_la_page` dans un processus neuf (la premiere ouverture est alors vraiment la premiere).

    Parameters
    ----------
    nb_suivantes : int
        Nombre d'ouvertures apres la premiere.
    dossier_temporaire : str
        Dossier ou le sous-processus ecrit son resultat JSON.

    Returns
    -------
    dict
        Le resultat de `mesurer_ouverture_de_la_page`, plus "duree_processus_s" et "code_sortie" ; "ouvertures" est
        vide si le sous-processus a echoue.
    """
    fichier_sortie = os.path.join(dossier_temporaire, "page.json")
    commande = [sys.executable, os.path.abspath(__file__), "--worker-page", "--sortie", fichier_sortie,
                "--nb-ouvertures-suivantes", str(nb_suivantes)]
    execution = lancer_commande_chronometree(commande)
    resultat = {"ouvertures": [], "changements": [], "cycle": CYCLE_PAGE}
    if execution["code_sortie"] == 0 and os.path.exists(fichier_sortie):
        with open(fichier_sortie, "r", encoding="utf-8") as fichier:
            resultat = json.load(fichier)
    else:
        print("  ECHEC de la mesure de la page :\n" + execution["sortie"][-2000:])
    resultat["duree_processus_s"] = execution["duree_s"]
    resultat["code_sortie"] = execution["code_sortie"]
    resultat["sortie"] = execution["sortie"]
    return resultat


def relever_charge():
    """
    Releve la charge de la machine (os.getloadavg : moyennes sur 1, 5 et 15 minutes).

    Returns
    -------
    list de float
        Les trois moyennes, arrondies a 2 decimales ([] si le systeme ne la fournit pas).
    """
    try:
        valeurs = os.getloadavg()
    except (OSError, AttributeError):
        return []
    charge = []
    for valeur in valeurs:
        charge.append(round(valeur, 2))
    return charge


def resumer_durees(durees):
    """
    Resume quelques durees : minimum, mediane, maximum (trop peu de valeurs pour un 95e centile).

    Parameters
    ----------
    durees : list de float
        Les durees en secondes.

    Returns
    -------
    dict
        "nb", "min_s", "mediane_s", "max_s" (valeurs vides : seulement "nb" a 0).
    """
    if len(durees) == 0:
        return {"nb": 0}
    resume = {}
    resume["nb"] = len(durees)
    resume["min_s"] = round(min(durees), 2)
    resume["mediane_s"] = round(float(np.median(durees)), 2)
    resume["max_s"] = round(max(durees), 2)
    return resume


def assembler_archive_demonstration(rejeux, page, conditions, charge_debut, charge_fin, heure_debut, heure_fin):
    """
    Assemble le JSON archive de la mesure des durees de la demonstration (sans les textes affiches, a part).

    Parameters
    ----------
    rejeux : list de dict
        Resultat de `mesurer_rejeux`.
    page : dict
        Resultat de `mesurer_page_en_sous_processus`.
    conditions : dict
        Resultat de `relever_conditions`.
    charge_debut, charge_fin : list de float
        Charge de la machine avant et apres la mesure.
    heure_debut, heure_fin : datetime.datetime
        Debut et fin de la mesure.

    Returns
    -------
    dict
        L'archive, sans les champs "sortie".
    """
    archive = {}
    archive["type"] = "demonstration"
    archive["date"] = heure_fin.date().isoformat()
    archive["heure_debut"] = heure_debut.strftime("%H:%M:%S")
    archive["heure_fin"] = heure_fin.strftime("%H:%M:%S")
    archive["script"] = "scripts/mesurer_performances.py --demonstration"
    archive["conditions"] = conditions
    commit = conditions["commit"]
    if not conditions["arbre_de_travail_propre"]:
        commit = commit + " + modifications locales"
    archive["commit_affiche"] = commit
    archive["charge_systeme"] = {"debut": charge_debut, "fin": charge_fin}
    rejeux_sans_sortie = []
    durees_fd001 = []
    for rejeu in rejeux:
        copie = {}
        for cle in rejeu:
            if cle != "sortie":
                copie[cle] = rejeu[cle]
        rejeux_sans_sortie.append(copie)
        if rejeu["nom"].startswith("FD001") and rejeu["code_sortie"] == 0:
            durees_fd001.append(rejeu["duree_s"])
    archive["rejeux"] = rejeux_sans_sortie
    archive["resume_rejeux_fd001"] = resumer_durees(durees_fd001)
    page_sans_sortie = {}
    for cle in page:
        if cle != "sortie":
            page_sans_sortie[cle] = page[cle]
    archive["page_tester_un_moteur"] = page_sans_sortie
    ouvertures = page["ouvertures"]
    archive["mesure_sans_navigateur"] = True
    archive["premiere_ouverture_total_s"] = None  # imports des bibliotheques de calcul COMPRIS
    archive["premiere_ouverture_imports_s"] = None
    suivantes = []
    for ouverture in ouvertures:
        if ouverture["rang"] == 1:
            archive["premiere_ouverture_total_s"] = ouverture["total_s"]
            archive["premiere_ouverture_imports_s"] = ouverture["imports_s"]
        else:
            suivantes.append(ouverture["total_s"])
    archive["ouvertures_suivantes_total_s"] = resumer_durees(suivantes)
    archive["changements_de_sous_jeu"] = page.get("changements", [])
    return archive


def ecrire_demonstration(archive, rejeux, page, dossier_sortie, horodatage):
    """
    Ecrit le JSON archive et la sortie brute (textes affiches par les rejeux et par la mesure de la page).

    Parameters
    ----------
    archive : dict
        Resultat de `assembler_archive_demonstration`.
    rejeux : list de dict
        Resultat de `mesurer_rejeux` (avec "sortie").
    page : dict
        Resultat de `mesurer_page_en_sous_processus` (avec "sortie").
    dossier_sortie : str
        Dossier d'ecriture (cree si besoin).
    horodatage : str
        "AAAA-MM-JJ_HHMM", partie variable du nom des fichiers.

    Returns
    -------
    tuple (str, str) ou None
        Les noms du JSON et du fichier brut ; None si le JSON existe deja (une archive n'est jamais ecrasee).
    """
    os.makedirs(dossier_sortie, exist_ok=True)
    nom_json = PREFIXE_DEMONSTRATION + horodatage + ".json"
    nom_brut = PREFIXE_DEMONSTRATION + horodatage + "_sortie_brute.txt"
    if os.path.exists(os.path.join(dossier_sortie, nom_json)):
        return None
    with open(os.path.join(dossier_sortie, nom_json), "w", encoding="utf-8") as fichier:
        json.dump(archive, fichier, indent=2, ensure_ascii=False)
        fichier.write("\n")
    with open(os.path.join(dossier_sortie, nom_brut), "w", encoding="utf-8") as fichier:
        for rejeu in rejeux:
            fichier.write("=" * 100 + "\n")
            fichier.write("REJEU " + rejeu["nom"] + " : " + rejeu["commande"] + "\n")
            fichier.write("duree " + str(rejeu["duree_s"]) + " s, code de sortie " + str(rejeu["code_sortie"]) + "\n")
            fichier.write("=" * 100 + "\n")
            fichier.write(rejeu["sortie"] + "\n")
        fichier.write("=" * 100 + "\n")
        fichier.write("OUVERTURE DE LA PAGE (AppTest) : processus de " + str(page.get("duree_processus_s")) + " s, code de sortie "
                      + str(page.get("code_sortie")) + "\n")
        fichier.write("=" * 100 + "\n")
        fichier.write(str(page.get("sortie", "")) + "\n")
    return nom_json, nom_brut


def lignes_section_demonstration(archive, nom_json, nom_brut):
    """
    Redige la section « Durées de la démonstration » du README des mesures.

    Parameters
    ----------
    archive : dict
        Le JSON d'une mesure de demonstration.
    nom_json, nom_brut : str
        Noms des deux fichiers de cette mesure (cites dans la section).

    Returns
    -------
    list de str
        Les lignes de la section, marqueur compris.
    """
    conditions = archive["conditions"]
    lignes = []
    lignes.append(MARQUEUR_SECTION_DEMONSTRATION)
    lignes.append("## Durées de la démonstration")
    lignes.append("")
    lignes.append("Mesure du " + archive["date"] + " (de " + archive["heure_debut"] + " à " + archive["heure_fin"] + "), faite par "
                  "`python scripts/mesurer_performances.py --demonstration`. Valeurs : [`" + nom_json + "`](" + nom_json
                  + "). Textes affichés par les rejeux : [`" + nom_brut + "`](" + nom_brut + ").")
    lignes.append("")
    lignes.append("- Commit du code mesuré : `" + archive["commit_affiche"] + "`")
    lignes.append("- Plateforme : " + conditions["systeme"] + ", " + str(conditions["processeur"]))
    lignes.append("- Charge de la machine (`os.getloadavg`, 1, 5 et 15 minutes) : " + str(archive["charge_systeme"]["debut"])
                  + " au début, " + str(archive["charge_systeme"]["fin"]) + " à la fin.")
    if not conditions["arbre_de_travail_propre"]:
        lignes.append("- ATTENTION : l'arbre de travail contenait des modifications non commitées : mesure NON définitive, à régénérer après le commit.")
    lignes.append("")
    lignes.append("| Rejeu | Commande | Durée (s) | Code de sortie | Lignes de verdict affichées |")
    lignes.append("|---|---|---|---|---|")
    for rejeu in archive["rejeux"]:
        verdicts = " ; ".join(rejeu["lignes_verdict"])
        verdicts = verdicts.replace("|", "/")
        lignes.append("| " + rejeu["nom"] + " | `" + rejeu["commande"] + "` | " + str(rejeu["duree_s"]) + " | " + str(rejeu["code_sortie"]) + " | " + verdicts + " |")
    lignes.append("")
    resume = archive["resume_rejeux_fd001"]
    if resume["nb"] > 0:
        lignes.append("Rejeu complet de FD001, " + str(resume["nb"]) + " passages réussis : minimum " + str(resume["min_s"]) + " s, médiane "
                      + str(resume["mediane_s"]) + " s, maximum " + str(resume["max_s"]) + " s (" + str(resume["nb"]) + " passages ne donnent pas un 95e centile).")
        lignes.append("")
    lignes.append("Ouverture de la page « Tester un moteur » jusqu'à une prédiction (FD001, moteur 1, "
                  + str(archive["page_tester_un_moteur"]["cycle"]) + " vols reçus) :")
    lignes.append("")
    lignes.append("| Ouverture | Imports (s) | Lancer l'application (s) | Choisir le moteur (s) | Prédictions (s) | Total (s) | Prédiction affichée |")
    lignes.append("|---|---|---|---|---|---|---|")
    for ouverture in archive["page_tester_un_moteur"]["ouvertures"]:
        nom = "première du processus"
        if ouverture["rang"] > 1:
            nom = "suivante n° " + str(ouverture["rang"] - 1)
        lignes.append("| " + nom + " | " + str(ouverture["imports_s"]) + " | " + str(ouverture["ouverture_s"]) + " | "
                      + str(ouverture["choix_moteur_s"]) + " | " + str(ouverture["prediction_s"]) + " | " + str(ouverture["total_s"])
                      + " | " + str(ouverture["prediction_affichee"]) + " |")
    lignes.append("")
    lignes.append("Le total de la première ouverture contient l'import des bibliothèques de calcul (colonne « Imports ») et le "
                  "chargement des modèles de FD001 ; les suivantes, dans le même processus, n'ont ni l'un ni l'autre.")
    lignes.append("")
    changements = archive["page_tester_un_moteur"].get("changements", [])
    if len(changements) > 0:
        lignes.append("Changement de sous-jeu dans la page déjà ouverte (moteur 1, " + str(archive["page_tester_un_moteur"]["cycle"])
                      + " vols reçus) : le premier passage par FD002 charge ses modèles, le retour à FD001 les trouve déjà chargés.")
        lignes.append("")
        lignes.append("| Changement | Changer de sous-jeu (s) | Choisir le moteur (s) | Prédictions (s) | Total (s) | Prédiction affichée |")
        lignes.append("|---|---|---|---|---|---|")
        for changement in changements:
            lignes.append("| vers " + changement["vers"] + " | " + str(changement["sous_jeu_s"]) + " | " + str(changement["choix_moteur_s"])
                          + " | " + str(changement["prediction_s"]) + " | " + str(changement["total_s"]) + " | "
                          + str(changement["prediction_affichee"]) + " |")
        lignes.append("")
    lignes.append("Ce qu'il ne faut pas lire dans ces chiffres :")
    lignes.append("")
    lignes.append("- Le temps de la page est un temps de rendu SANS navigateur (`streamlit.testing.v1.AppTest`, comme `tests/test_application.py`) : "
                  "il ne contient ni le navigateur, ni le réseau, ni le dessin des graphiques. Un chargement dans un vrai navigateur n'est pas mesuré ici.")
    lignes.append("- Une seule machine, quelques passages, une charge qui n'est pas contrôlée : ces durées sont des ordres de grandeur, pas des garanties.")
    lignes.append("- Les rejeux sont lancés à la suite, chacun dans un processus neuf, avec le même interpréteur que ce script ; le cache disque du système peut déjà contenir les modèles.")
    lignes.append("")
    return lignes


def completer_readme_demonstration(dossier):
    """
    Ajoute (ou remplace) la section « Durées de la démonstration » a la fin du README des mesures, si une mesure existe.

    Le README de latence reste intact : on coupe seulement a partir du marqueur de section, puis on re-ecrit la
    section depuis la derniere mesure de demonstration du dossier. Sans README ni mesure, ne fait rien.

    Parameters
    ----------
    dossier : str
        Le dossier des mesures (celui du README).

    Returns
    -------
    bool
        True si la section a ete ecrite.
    """
    chemin_readme = os.path.join(dossier, "README.md")
    fichiers = sorted(glob_json_demonstration(dossier))
    if len(fichiers) == 0 or not os.path.exists(chemin_readme):
        return False
    chemin_json = fichiers[-1]
    with open(chemin_json, "r", encoding="utf-8") as fichier:
        archive = json.load(fichier)
    nom_json = os.path.basename(chemin_json)
    nom_brut = nom_json[:-len(".json")] + "_sortie_brute.txt"
    with open(chemin_readme, "r", encoding="utf-8") as fichier:
        texte = fichier.read()
    # on coupe a partir de la premiere des deux sections (demonstration, puis API) : l'ordre du README est fixe
    position = texte.find(MARQUEUR_SECTION_DEMONSTRATION)
    position_api = texte.find(MARQUEUR_SECTION_API)
    if position < 0 or (position_api >= 0 and position_api < position):
        position = position_api
    if position >= 0:
        texte = texte[:position]
    texte = texte.rstrip("\n") + "\n\n"
    section = "\n".join(lignes_section_demonstration(archive, nom_json, nom_brut))
    with open(chemin_readme, "w", encoding="utf-8") as fichier:
        fichier.write(texte + section)
    completer_readme_api(dossier)  # la section de l'API vient apres celle de la demonstration
    return True


def glob_json_demonstration(dossier):
    """
    Liste les JSON de mesure de demonstration d'un dossier.

    Parameters
    ----------
    dossier : str
        Le dossier des mesures.

    Returns
    -------
    list de str
        Les chemins des fichiers demonstration_*.json.
    """
    chemins = []
    for nom in os.listdir(dossier):
        if nom.startswith(PREFIXE_DEMONSTRATION) and nom.endswith(".json"):
            chemins.append(os.path.join(dossier, nom))
    return chemins


def mesurer_la_demonstration(arguments):
    """
    Mesure les durees de la demonstration (rejeux et ouverture de la page) et les archive.

    Parameters
    ----------
    arguments : argparse.Namespace
        Les options : nb_rejeux, nb_ouvertures_suivantes, dossier_sortie.

    Returns
    -------
    int
        0 si tout a reussi (tous les codes de sortie nuls et la page affichee), 1 sinon.
    """
    heure_debut = datetime.datetime.now()
    charge_debut = relever_charge()
    dossier_temporaire = tempfile.mkdtemp(prefix="mesures_demo_")
    rejeux = mesurer_rejeux(arguments.nb_rejeux)
    print("Ouverture de la page (sans navigateur) ...", flush=True)
    page = mesurer_page_en_sous_processus(arguments.nb_ouvertures_suivantes, dossier_temporaire)
    heure_fin = datetime.datetime.now()
    charge_fin = relever_charge()
    archive = assembler_archive_demonstration(rejeux, page, relever_conditions(), charge_debut, charge_fin, heure_debut, heure_fin)
    dossier_sortie = os.path.abspath(arguments.dossier_sortie)
    ecrit = ecrire_demonstration(archive, rejeux, page, dossier_sortie, heure_fin.strftime("%Y-%m-%d_%H%M"))
    if ecrit is None:
        print("REFUS : une mesure de demonstration existe deja pour cette minute (relancer dans une minute)")
        return 1
    completer_readme_demonstration(dossier_sortie)
    print("")
    for rejeu in archive["rejeux"]:
        print(f"{rejeu['nom']:<20} {rejeu['duree_s']:7.1f} s   code {rejeu['code_sortie']}")
    print("Page : première ouverture " + str(archive["premiere_ouverture_total_s"]) + " s ; suivantes " + str(archive["ouvertures_suivantes_total_s"]))
    print(f"\nFichiers ecrits dans {dossier_sortie} : {ecrit[0]}, {ecrit[1]}")
    reussi = page["code_sortie"] == 0 and len(page["ouvertures"]) > 0
    for rejeu in rejeux:
        if rejeu["code_sortie"] != 0:
            reussi = False
    for ouverture in page["ouvertures"] + page.get("changements", []):
        if not ouverture["prediction_affichee"] or ouverture["exceptions"] != 0:
            reussi = False
    if reussi:
        return 0
    return 1


# ---------------------------------------------------------------------------------------------------
# Option --api : latence HTTP de l'API (lancee en local, interrogee comme un client)
# ---------------------------------------------------------------------------------------------------

PREFIXE_API = "api_"
MARQUEUR_SECTION_API = "<!-- section-api -->"
NB_APPELS_API_DEFAUT = 240  # appels mesures par cas (comme une serie de latence : 12 moteurs x 20 cycles)
NB_CHAUFFE_API_DEFAUT = 10  # appels de chauffe par cas, non comptes
DELAI_CLIENT_S = 120  # delai maximal d'une requete du client (le premier appel charge les modeles)
COLONNES_BRUT_API = ["cas", "appel", "duree_ms"]


def resumer_appels(durees_ms):
    """
    Resume les durees des appels HTTP d'un cas : nombre, mediane, 95e centile, maximum et moyenne.

    Parameters
    ----------
    durees_ms : list de float
        Les durees mesurees, en ms.

    Returns
    -------
    dict
        Les cles de `resumer_valeurs` plus "moyenne".
    """
    resume = resumer_valeurs(durees_ms)
    resume["moyenne"] = float(np.mean(np.asarray(durees_ms, dtype=float)))
    return resume


def mesures_en_texte_brut(lignes):
    """
    Ecrit des lignes de mesures au format C-MAPSS brut (une ligne par cycle, nombres separes par des espaces).

    Parameters
    ----------
    lignes : list de list
        Les lignes de 26 nombres renvoyees par GET /moteurs-test.

    Returns
    -------
    str
        Le texte envoye comme fichier a POST /predire/fichier.
    """
    textes = []
    for ligne in lignes:
        cases = []
        for valeur in ligne:
            cases.append(repr(float(valeur)))
        textes.append(" ".join(cases))
    return "\n".join(textes)


def longueurs_des_moteurs_test(client):
    """
    Compte les cycles de chaque moteur du jeu de test de FD001 en les demandant a l'API (GET /moteurs-test/FD001/<numero>
    pour 1, 2, 3... jusqu'au 404) : rien n'est ecrit en dur et aucun fichier de test n'est lu hors des lecteurs du depot.

    Parameters
    ----------
    client : httpx.Client
        Le client (adresse de base deja reglee) ; un faux client de meme interface convient aux tests.

    Returns
    -------
    tuple (dict, list, list)
        Le dict : "nb_moteurs", "cycles_min", "cycles_max", "numero_court" (le premier moteur le plus court) et "numero_long"
        (le premier moteur le plus long) ; puis les mesures du moteur court et celles du moteur long.

    Raises
    ------
    RuntimeError
        Si l'API ne repond ni 200 ni 404, ou n'a aucun moteur.
    """
    nb_moteurs = 0
    numero_court = None
    numero_long = None
    lignes_court = None
    lignes_long = None
    numero = 1
    while True:
        reponse = client.get("/moteurs-test/FD001/" + str(numero))
        if reponse.status_code == 404:
            break
        if reponse.status_code != 200:
            raise RuntimeError("GET /moteurs-test/FD001/" + str(numero) + " : HTTP " + str(reponse.status_code))
        lignes = reponse.json()["mesures"]
        nb_moteurs = numero
        if numero_court is None or len(lignes) < len(lignes_court):
            numero_court = numero
            lignes_court = lignes
        if numero_long is None or len(lignes) > len(lignes_long):
            numero_long = numero
            lignes_long = lignes
        numero = numero + 1
    if nb_moteurs == 0:
        raise RuntimeError("L'API ne renvoie aucun moteur de test de FD001.")
    longueurs = {}
    longueurs["nb_moteurs"] = nb_moteurs
    longueurs["cycles_min"] = len(lignes_court)
    longueurs["cycles_max"] = len(lignes_long)
    longueurs["numero_court"] = numero_court
    longueurs["numero_long"] = numero_long
    return longueurs, lignes_court, lignes_long


def definir_cas_api(lignes, numero=1, lignes_long=None, numero_long=None):
    """
    Liste les cas mesures : chacun est une requete decrite par une methode, un chemin et un corps.

    Parameters
    ----------
    lignes : list de list
        Les mesures du moteur le plus court du jeu de test de FD001 (obtenues par GET /moteurs-test/FD001/<numero>).
    numero : int
        Numero de ce moteur (le moteur 1 de FD001 est le plus court).
    lignes_long, numero_long : list de list, int ou None
        Les mesures et le numero du moteur qui a le plus de cycles ; s'ils sont donnes, deux cas de /predire s'ajoutent.

    Returns
    -------
    list de dict
        Par cas : "nom", "methode", "chemin", "moteur" et "nb_cycles" (None pour /sante) et, selon le cas, "json" ou
        "fichier" + "champs".
    """
    cas = []
    cas.append({"nom": "POST /predire, origine connue", "methode": "POST", "chemin": "/predire",
                "json": {"sous_jeu": "FD001", "origine_connue": True, "mesures": lignes}})
    cas.append({"nom": "POST /predire, sans origine, sous-jeu auto", "methode": "POST", "chemin": "/predire",
                "json": {"sous_jeu": "auto", "origine_connue": False, "mesures": lignes}})
    cas.append({"nom": "POST /predire/fichier, origine connue", "methode": "POST", "chemin": "/predire/fichier",
                "fichier": mesures_en_texte_brut(lignes), "champs": {"sous_jeu": "FD001", "origine_connue": "true"}})
    cas.append({"nom": "GET /sante", "methode": "GET", "chemin": "/sante"})
    for un_cas in cas:
        if un_cas["chemin"] != "/sante":
            un_cas["moteur"] = numero
            un_cas["nb_cycles"] = len(lignes)
    if lignes_long is not None:
        cas.append({"nom": "POST /predire, origine connue, moteur long", "methode": "POST", "chemin": "/predire",
                    "moteur": numero_long, "nb_cycles": len(lignes_long),
                    "json": {"sous_jeu": "FD001", "origine_connue": True, "mesures": lignes_long}})
        cas.append({"nom": "POST /predire, sans origine, sous-jeu auto, moteur long", "methode": "POST", "chemin": "/predire",
                    "moteur": numero_long, "nb_cycles": len(lignes_long),
                    "json": {"sous_jeu": "auto", "origine_connue": False, "mesures": lignes_long}})
    return cas


def envoyer_cas(client, cas):
    """
    Envoie la requete d'un cas, lit toute la reponse et verifie le code 200.

    Parameters
    ----------
    client : httpx.Client
        Le client (adresse de base deja reglee).
    cas : dict
        Un element de `definir_cas_api`.

    Returns
    -------
    httpx.Response
        La reponse (le corps n'est decode que si l'appelant le demande).

    Raises
    ------
    RuntimeError
        Si le service ne repond pas 200 (une mesure de latence sur des erreurs n'aurait aucun sens).
    """
    if cas["methode"] == "GET":
        reponse = client.get(cas["chemin"])
    elif "fichier" in cas:
        reponse = client.post(cas["chemin"], data=cas["champs"], files={"fichier": ("moteur.txt", cas["fichier"])})
    else:
        reponse = client.post(cas["chemin"], json=cas["json"])
    if reponse.status_code != 200:
        raise RuntimeError(cas["nom"] + " : HTTP " + str(reponse.status_code) + " : " + reponse.text[:300])
    return reponse


def chronometrer_cas(client, cas, nb_chauffe, nb_appels):
    """
    Fait `nb_chauffe` appels de chauffe (non comptes), puis `nb_appels` appels sequentiels chronometres cote client.

    Parameters
    ----------
    client : httpx.Client
        Le client.
    cas : dict
        Un element de `definir_cas_api`.
    nb_chauffe : int
        Appels de chauffe ; le tout premier est garde a part (« premier appel »), il peut charger des modeles.
    nb_appels : int
        Appels mesures.

    Returns
    -------
    dict
        "premier_appel_ms" (None sans chauffe), "durees_ms" (une valeur par appel mesure, dans l'ordre) et, lus dans la
        reponse du premier appel de chauffe : "statut" pour /sante, "sous_jeu_utilise", "mode" et "modeles" (cles triees)
        pour les cas de prediction (absents sans chauffe).
    """
    resultat = {"premier_appel_ms": None, "durees_ms": []}
    for rang in range(nb_chauffe):
        debut = time.perf_counter()
        reponse = envoyer_cas(client, cas)
        if rang == 0:
            resultat["premier_appel_ms"] = round(1000.0 * (time.perf_counter() - debut), 4)
            # ce qui a repondu (decode apres la mesure du temps, hors chronometre)
            corps = reponse.json()
            if cas["chemin"] == "/sante":
                resultat["statut"] = corps.get("statut")
            else:
                resultat["sous_jeu_utilise"] = corps.get("sous_jeu")
                resultat["mode"] = corps.get("mode")
                cles = []
                for cle in corps.get("modeles", {}):
                    cles.append(cle)
                resultat["modeles"] = sorted(cles)
    for _ in range(nb_appels):
        debut = time.perf_counter()
        envoyer_cas(client, cas)
        resultat["durees_ms"].append(round(1000.0 * (time.perf_counter() - debut), 4))
    return resultat


def attendre_premiere_reponse(base, processus, lancement):
    """
    Attend la premiere reponse 200 de /sante et renvoie la duree depuis `lancement` (sondage toutes les 50 ms).

    Parameters
    ----------
    base : str
        Adresse de base du service.
    processus : subprocess.Popen
        Le serveur lance par ce script (s'il s'arrete avant de repondre, on abandonne).
    lancement : float
        Instant (time.perf_counter) du lancement du processus.

    Returns
    -------
    float
        Duree en secondes entre le lancement et la premiere reponse 200 de /sante (/sante lit les modeles : elle est comprise).

    Raises
    ------
    RuntimeError
        Si le serveur s'arrete ou ne repond pas dans le delai de `verifier_api`.
    """
    import verifier_api as va
    while time.perf_counter() - lancement < va.DELAI_DEMARRAGE_S:
        if processus.poll() is not None:
            raise RuntimeError("Le serveur s'est arrete avant de repondre (code " + str(processus.returncode) + ").")
        try:
            code, _ = va.appeler(base + "/sante")
            if code == 200:
                return round(time.perf_counter() - lancement, 3)
        except OSError:
            pass  # le serveur n'ecoute pas encore (URLError est une OSError)
        time.sleep(0.05)
    raise RuntimeError("Pas de reponse de /sante en " + str(va.DELAI_DEMARRAGE_S) + " s.")


def arreter_serveur(processus):
    """Arrete le serveur lance par ce script : SIGTERM, puis SIGKILL s'il ne s'arrete pas en 15 s."""
    processus.terminate()
    try:
        processus.wait(timeout=15)
    except subprocess.TimeoutExpired:
        processus.kill()
        processus.wait()


def assembler_archive_api(conditions, charge_debut, charge_fin, heure_fin, demarrage_s, nb_appels, nb_chauffe, nb_cycles, resultats,
                          longueurs):
    """
    Assemble le JSON archive de la mesure de latence HTTP.

    Parameters
    ----------
    conditions : dict
        Resultat de `relever_conditions`, LU AVANT toute ecriture.
    charge_debut, charge_fin : list de float
        Charge de la machine avant le lancement de l'API et apres le dernier appel.
    heure_fin : datetime.datetime
        Fin de la mesure.
    demarrage_s : float
        Duree du lancement a la premiere reponse de /sante.
    nb_appels, nb_chauffe : int
        Appels mesures et appels de chauffe par cas.
    nb_cycles : int
        Nombre de cycles du moteur envoye (la latence depend de la longueur du suivi).
    resultats : dict
        Nom du cas -> resultat de `chronometrer_cas` (plus "moteur" et "nb_cycles" du moteur envoye, poses par `mesurer_l_api`).
    longueurs : dict
        Resultat de `longueurs_des_moteurs_test` (nombre de moteurs, cycles min et max, numero du plus long).

    Returns
    -------
    dict
        L'archive (les durees brutes restent dans le fichier brut, pas dans le JSON).
    """
    archive = {}
    archive["type"] = "api"
    archive["date"] = heure_fin.date().isoformat()
    archive["heure_fin"] = heure_fin.strftime("%H:%M:%S")
    archive["script"] = "scripts/mesurer_performances.py --api"
    archive["objectif"] = OBJECTIF
    archive["conditions"] = conditions
    commit = conditions["commit"]
    if not conditions["arbre_de_travail_propre"]:
        commit = commit + " + modifications locales"
    archive["commit_affiche"] = commit
    archive["charge_systeme"] = {"debut": charge_debut, "fin": charge_fin}
    protocole = {}
    protocole["nb_appels"] = nb_appels
    protocole["nb_chauffe"] = nb_chauffe
    protocole["moteur"] = ("moteur " + str(longueurs["numero_court"]) + " du jeu de test de FD001 (GET /moteurs-test/FD001/" + str(longueurs["numero_court"])
                           + ") ; deux cas de /predire sont refaits sur le moteur de FD001 qui a le plus de cycles")
    protocole["nb_cycles"] = nb_cycles
    protocole["moteurs_test"] = longueurs
    protocole["client"] = "httpx " + conditions["paquets"].get("httpx", "version inconnue") + ", une connexion réutilisée, appels séquentiels"
    protocole["serveur"] = "uvicorn, un seul processus, 127.0.0.1, port libre"
    archive["protocole"] = protocole
    archive["demarrage_s"] = demarrage_s
    archive["cas"] = {}
    for nom in resultats:
        resume = resumer_appels(resultats[nom]["durees_ms"])
        entree = {}
        entree["nb"] = resume["nb"]
        entree["mediane_ms"] = round(resume["mediane"], 4)
        entree["p95_ms"] = round(resume["p95"], 4)
        entree["max_ms"] = round(resume["max"], 4)
        entree["moyenne_ms"] = round(resume["moyenne"], 4)
        entree["premier_appel_ms"] = resultats[nom]["premier_appel_ms"]
        entree["ecart_p95_objectif_ms"] = round(resume["p95"] - OBJECTIF["valeur_ms"], 4)
        entree["objectif_tenu"] = bool(resume["p95"] <= OBJECTIF["valeur_ms"])
        # ce qui a repondu, lu au premier appel de chauffe (les arbres .joblib ne sont pas versionnes : cela depend de la machine)
        for cle in ["moteur", "nb_cycles", "statut", "sous_jeu_utilise", "mode", "modeles"]:
            if cle in resultats[nom]:
                entree[cle] = resultats[nom][cle]
        archive["cas"][nom] = entree
    return archive


def ecrire_archive_api(archive, resultats, dossier_sortie, horodatage):
    """
    Ecrit le JSON archive et le fichier brut (CSV compresse, une ligne par appel mesure).

    Parameters
    ----------
    archive : dict
        Resultat de `assembler_archive_api`.
    resultats : dict
        Nom du cas -> resultat de `chronometrer_cas`.
    dossier_sortie : str
        Dossier d'ecriture (cree si besoin).
    horodatage : str
        "AAAA-MM-JJ_HHMM", partie variable du nom des fichiers.

    Returns
    -------
    tuple (str, str) ou None
        Les noms du JSON et du fichier brut ; None si le JSON existe deja (une archive n'est jamais ecrasee).
    """
    os.makedirs(dossier_sortie, exist_ok=True)
    nom_json = PREFIXE_API + horodatage + ".json"
    nom_brut = PREFIXE_API + horodatage + "_brut.csv.gz"
    if os.path.exists(os.path.join(dossier_sortie, nom_json)):
        return None
    with open(os.path.join(dossier_sortie, nom_json), "w", encoding="utf-8") as fichier:
        json.dump(archive, fichier, indent=2, ensure_ascii=False)
        fichier.write("\n")
    with gzip.open(os.path.join(dossier_sortie, nom_brut), "wt", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.writer(fichier)
        ecrivain.writerow(COLONNES_BRUT_API)
        for nom in resultats:
            for rang, duree in enumerate(resultats[nom]["durees_ms"]):
                ecrivain.writerow([nom, rang + 1, duree])
    return nom_json, nom_brut


def lignes_section_api(archive, nom_json, nom_brut):
    """
    Redige la section « Latence HTTP de l'API » du README des mesures.

    Parameters
    ----------
    archive : dict
        Le JSON d'une mesure de latence HTTP.
    nom_json, nom_brut : str
        Noms des deux fichiers de cette mesure (cites dans la section).

    Returns
    -------
    list de str
        Les lignes de la section, marqueur compris.
    """
    conditions = archive["conditions"]
    protocole = archive["protocole"]
    objectif = archive["objectif"]["valeur_ms"]
    lignes = []
    lignes.append(MARQUEUR_SECTION_API)
    lignes.append("## Latence HTTP de l'API")
    lignes.append("")
    lignes.append("Mesure du " + archive["date"] + " (fin à " + archive["heure_fin"] + "), faite par `python scripts/mesurer_performances.py --api`. "
                  "Valeurs : [`" + nom_json + "`](" + nom_json + "). Une ligne par appel : [`" + nom_brut + "`](" + nom_brut + ").")
    lignes.append("")
    lignes.append("- Commit du code mesuré : `" + archive["commit_affiche"] + "`")
    lignes.append("- Plateforme : " + conditions["systeme"] + ", " + str(conditions["processeur"]) + ", Python " + conditions["python"])
    lignes.append("- Versions : " + json.dumps(conditions["paquets"], ensure_ascii=False))
    lignes.append("- Charge de la machine (`os.getloadavg`, 1, 5 et 15 minutes) : " + str(archive["charge_systeme"]["debut"])
                  + " au début, " + str(archive["charge_systeme"]["fin"]) + " à la fin.")
    if not conditions["arbre_de_travail_propre"]:
        lignes.append("- ATTENTION : l'arbre de travail contenait des modifications non commitées : mesure NON définitive, à régénérer après le commit.")
    lignes.append("- Protocole : " + protocole["serveur"] + " ; client " + protocole["client"] + " ; " + str(protocole["nb_chauffe"])
                  + " appels de chauffe non comptés, puis " + str(protocole["nb_appels"]) + " appels mesurés par cas ; requêtes sur le " + protocole["moteur"] + " ; journal d'accès d'uvicorn désactivé.")
    lignes.append("- Démarrage : " + str(archive["demarrage_s"]) + " s entre le lancement d'uvicorn et la première réponse 200 de `/sante` "
                  "(`/sante` lit les modèles au premier appel : leur chargement est compris).")
    lignes.append("")
    lignes.append("Durée d'un appel, chronométrée côté client, en ms (écart = p95 − " + str(objectif) + " ms ; négatif = marge) :")
    lignes.append("")
    lignes.append("| Cas | Appels | Premier appel (ms) | Médiane (ms) | Moyenne (ms) | p95 (ms) | Max (ms) | Écart du p95 | Pour information | Ce qui a répondu | Moteur envoyé |")
    lignes.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for nom in archive["cas"]:
        mesure = archive["cas"][nom]
        verdict = "au-dessus de " + str(objectif) + " ms"
        if mesure["objectif_tenu"]:
            verdict = "sous " + str(objectif) + " ms"
        reponse = ""
        if "statut" in mesure:
            reponse = "statut « " + str(mesure["statut"]) + " »"
        if "modeles" in mesure:
            reponse = (str(mesure["sous_jeu_utilise"]) + ", mode " + str(mesure["mode"]) + ", " + str(len(mesure["modeles"]))
                       + " modèles : " + ", ".join(mesure["modeles"]))
        moteur = ""
        if "moteur" in mesure:
            moteur = "moteur " + str(mesure["moteur"]) + " de FD001, " + str(mesure["nb_cycles"]) + " cycles"
        lignes.append("| " + nom + " | " + str(mesure["nb"]) + " | " + str(mesure["premier_appel_ms"]) + " | " + str(mesure["mediane_ms"])
                      + " | " + str(mesure["moyenne_ms"]) + " | " + str(mesure["p95_ms"]) + " | " + str(mesure["max_ms"])
                      + " | " + format(mesure["ecart_p95_objectif_ms"], "+.4f") + " | " + verdict + " | " + reponse + " | " + moteur + " |")
    lignes.append("")
    lignes.append("Comparaison à l'exigence EX-23 (p95 ≤ " + str(objectif) + " ms), donnée pour information seulement : EX-23 vise une prédiction "
                  "au cycle t par modèle (préparation + modèle, tableaux ci-dessus), pas un appel HTTP complet. Un appel de `/predire` "
                  "fait prédire tous les modèles du mode choisi et construit la réponse.")
    lignes.append("")
    lignes.append("Ce que la mesure inclut : l'envoi de la requête et la réception complète de la réponse sur la boucle locale (127.0.0.1) ; "
                  "côté client, l'encodage du corps (JSON pour `/predire`, formulaire multipart pour `/predire/fichier`), sans décodage du JSON de la réponse ; "
                  "côté serveur, pour les cinq cas de prédiction (routes `/predire` et `/predire/fichier`) : la lecture et la validation de la requête, la préparation des mesures, les prédictions "
                  "de tous les modèles du mode, les intervalles, la construction et la sérialisation JSON de la réponse et l'écriture du journal de l'API "
                  "(dossier temporaire). `GET /sante` lit l'état des modèles et lance `git rev-parse` à chaque appel.")
    lignes.append("")
    lignes.append("Ce qu'elle n'inclut pas :")
    lignes.append("")
    lignes.append("- Aucun vrai réseau (pas de latence entre deux machines, pas de TLS, pas de pare-feu ni de répartiteur de charge) : un service en ligne ajouterait ces temps.")
    lignes.append("- Aucun appel simultané : un seul client, les appels l'un après l'autre ; le serveur calcule sous un verrou, des clients concurrents attendraient leur tour.")
    lignes.append("- Aucun démarrage à froid par requête : les modèles sont chargés avant la mesure (par `/sante` au démarrage, puis par les appels de chauffe) ; le premier appel de chaque cas est donné à part.")
    lignes.append("- Une seule connexion réutilisée (keep-alive) : l'ouverture d'une connexion par requête n'est pas dans les durées.")
    longueurs = protocole["moteurs_test"]
    lignes.append("- Deux moteurs seulement, de FD001 : le moteur " + str(longueurs["numero_court"]) + " (" + str(protocole["nb_cycles"]) + " cycles, le plus court des "
                  + str(longueurs["nb_moteurs"]) + " moteurs de test de FD001, qui en ont de " + str(longueurs["cycles_min"]) + " à "
                  + str(longueurs["cycles_max"]) + ") pour les trois premiers cas de prédiction, et le moteur " + str(longueurs["numero_long"]) + " ("
                  + str(longueurs["cycles_max"]) + " cycles, le plus long) pour les deux cas « moteur long » de `/predire`. "
                  "`/predire/fichier` n'est mesuré que sur le moteur court ; aucun moteur de FD002 à FD004 n'est envoyé. En sous-jeu auto, la détection aiguille les moteurs de FD001 (un seul régime) vers "
                  "les modèles sans origine de FD003 : ce sont eux que mesurent ces deux cas. Les modèles origine connue de FD002 à FD004 et les modèles "
                  "sans origine de FD001, FD002 et FD004 ne sont pas mesurés.")
    lignes.append("- Une seule machine, une charge non contrôlée (voir ci-dessus) : des ordres de grandeur, pas des garanties. Pas de conteneur Docker.")
    lignes.append("")
    return lignes


def completer_readme_api(dossier):
    """
    Ajoute (ou remplace) la section « Latence HTTP de l'API » a la FIN du README des mesures, si une mesure existe.

    On coupe a partir du marqueur de la section (le reste du README est intact), puis on re-ecrit la section depuis la
    derniere archive api_*.json du dossier. Sans README ni archive, ne fait rien.

    Parameters
    ----------
    dossier : str
        Le dossier des mesures (celui du README).

    Returns
    -------
    bool
        True si la section a ete ecrite.
    """
    chemin_readme = os.path.join(dossier, "README.md")
    noms = []
    for nom in os.listdir(dossier):
        if nom.startswith(PREFIXE_API) and nom.endswith(".json"):
            noms.append(nom)
    if len(noms) == 0 or not os.path.exists(chemin_readme):
        return False
    nom_json = sorted(noms)[-1]
    with open(os.path.join(dossier, nom_json), "r", encoding="utf-8") as fichier:
        archive = json.load(fichier)
    nom_brut = nom_json[:-len(".json")] + "_brut.csv.gz"
    with open(chemin_readme, "r", encoding="utf-8") as fichier:
        texte = fichier.read()
    position = texte.find(MARQUEUR_SECTION_API)
    if position >= 0:
        texte = texte[:position]
    texte = texte.rstrip("\n") + "\n\n"
    with open(chemin_readme, "w", encoding="utf-8") as fichier:
        fichier.write(texte + "\n".join(lignes_section_api(archive, nom_json, nom_brut)))
    return True


def mesurer_l_api(arguments):
    """
    Lance l'API (uvicorn, port libre), mesure la latence HTTP de chaque cas, archive le resultat et arrete l'API.

    L'API est toujours arretee a la fin, meme en cas d'erreur. Les conditions (commit, etat git) sont lues AVANT toute ecriture.

    Parameters
    ----------
    arguments : argparse.Namespace
        Les options : nb_appels, nb_chauffe, dossier_sortie.

    Returns
    -------
    int
        0 si la mesure est archivee, 1 sinon.
    """
    import httpx
    import verifier_api as va
    conditions = relever_conditions()  # etat git lu avant d'ecrire quoi que ce soit
    # versions des paquets de la chaine HTTP (la validation pydantic des mesures fait partie du temps mesuré)
    for paquet in ["httpx", "uvicorn", "fastapi", "starlette", "pydantic", "python-multipart"]:
        try:
            conditions["paquets"][paquet] = importlib.metadata.version(paquet)
        except importlib.metadata.PackageNotFoundError:
            conditions["paquets"][paquet] = "non installe"
    charge_debut = relever_charge()
    dossier_journal = os.environ["AERO_PREDICT_DOSSIER_JOURNAL"]  # dossier temporaire deja cree par main()
    processus = None
    resultats = {}
    # pas de ligne de journal d'acces uvicorn par requete (ecrire dans un terminal fausserait la mesure) : variable lue par la
    # ligne de commande d'uvicorn et copiee dans l'environnement du serveur par verifier_api.lancer_serveur_local
    ancien_journal_acces = os.environ.get("UVICORN_ACCESS_LOG")
    os.environ["UVICORN_ACCESS_LOG"] = "false"
    try:
        port = va.port_libre()
        base = "http://127.0.0.1:" + str(port)
        lancement = time.perf_counter()
        processus = va.lancer_serveur_local(port, dossier_journal)
        demarrage_s = attendre_premiere_reponse(base, processus, lancement)
        print("API demarree en " + str(demarrage_s) + " s", flush=True)
        with httpx.Client(base_url=base, timeout=DELAI_CLIENT_S) as client:
            # les 100 moteurs de test sont parcourus pour trouver, par le calcul, le plus court et le plus long
            longueurs, lignes, lignes_long = longueurs_des_moteurs_test(client)
            for cas in definir_cas_api(lignes, longueurs["numero_court"], lignes_long, longueurs["numero_long"]):
                print("Cas : " + cas["nom"] + " ...", flush=True)
                resultats[cas["nom"]] = chronometrer_cas(client, cas, arguments.nb_chauffe, arguments.nb_appels)
                if "moteur" in cas:
                    resultats[cas["nom"]]["moteur"] = cas["moteur"]
                    resultats[cas["nom"]]["nb_cycles"] = cas["nb_cycles"]
                resume = resumer_appels(resultats[cas["nom"]]["durees_ms"])
                print(f"   mediane {resume['mediane']:8.2f} ms   p95 {resume['p95']:8.2f} ms   max {resume['max']:8.2f} ms", flush=True)
    except (RuntimeError, OSError, ValueError, httpx.HTTPError) as erreur:
        print("ECHEC : " + str(erreur))
        return 1
    finally:
        if processus is not None:
            arreter_serveur(processus)
        # la variable retrouve son etat d'avant (le test appelle main dans le processus de pytest)
        if ancien_journal_acces is None:
            os.environ.pop("UVICORN_ACCESS_LOG", None)
        else:
            os.environ["UVICORN_ACCESS_LOG"] = ancien_journal_acces
    charge_fin = relever_charge()
    heure_fin = datetime.datetime.now()
    archive = assembler_archive_api(conditions, charge_debut, charge_fin, heure_fin, demarrage_s, arguments.nb_appels,
                                    arguments.nb_chauffe, len(lignes), resultats, longueurs)
    dossier_sortie = os.path.abspath(arguments.dossier_sortie)
    ecrit = ecrire_archive_api(archive, resultats, dossier_sortie, heure_fin.strftime("%Y-%m-%d_%H%M"))
    if ecrit is None:
        print("REFUS : une mesure de l'API existe deja pour cette minute (relancer dans une minute)")
        return 1
    completer_readme_api(dossier_sortie)
    print(f"\nFichiers ecrits dans {dossier_sortie} : {ecrit[0]}, {ecrit[1]}")
    return 0


# ---------------------------------------------------------------------------------------------------
# Point d'entree
# ---------------------------------------------------------------------------------------------------

def lancer_sous_jeu_en_sous_processus(sous_jeu, arguments, dossier_temporaire):
    """
    Mesure un sous-jeu dans un sous-processus de ce meme script (option --worker) et lit son resultat.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    arguments : argparse.Namespace
        Les options du script (nombres de moteurs, de cycles et de chargements).
    dossier_temporaire : str
        Dossier ou le sous-processus ecrit son resultat JSON.

    Returns
    -------
    dict ou None
        Le resultat de `mesurer_un_sous_jeu`, ou None si le sous-processus a echoue.
    """
    fichier_sortie = os.path.join(dossier_temporaire, sous_jeu + ".json")
    commande = [sys.executable, os.path.abspath(__file__), "--worker", sous_jeu, "--sortie", fichier_sortie,
                "--nb-moteurs", str(arguments.nb_moteurs), "--nb-cycles", str(arguments.nb_cycles),
                "--nb-chargements", str(arguments.nb_chargements), "--repetitions", str(arguments.repetitions)]
    execution = subprocess.run(commande, cwd=RACINE_DEPOT)
    if execution.returncode != 0:
        print(f"  ECHEC du sous-processus {sous_jeu} (code {execution.returncode})")
        return None
    with open(fichier_sortie, "r", encoding="utf-8") as fichier:
        return json.load(fichier)


def main(argv=None):
    """
    Mesure les sous-jeux demandes, puis ecrit le JSON, le fichier brut et le README dans docs/resultats/mesures/.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Les arguments de la ligne de commande (None : ceux du processus).

    Returns
    -------
    int
        0 si tout a reussi, 1 sinon.
    """
    analyseur = argparse.ArgumentParser(description="Mesure le temps de chargement, la latence et la memoire de l'inference.")
    analyseur.add_argument("--sous-jeux", nargs="+", choices=SOUS_JEUX, default=SOUS_JEUX, help="sous-jeux a mesurer")
    analyseur.add_argument("--nb-moteurs", type=int, default=NB_MOTEURS_DEFAUT)
    analyseur.add_argument("--nb-cycles", type=int, default=NB_CYCLES_DEFAUT)
    analyseur.add_argument("--nb-chargements", type=int, default=NB_CHARGEMENTS_DEFAUT)
    analyseur.add_argument("--repetitions", type=int, default=NB_REPETITIONS_DEFAUT,
                           help="series successives de la mesure de latence (defaut : 3) ; le CSV brut porte une colonne serie")
    analyseur.add_argument("--dossier-sortie", default=DOSSIER_MESURES,
                           help="dossier des trois fichiers ecrits (defaut : docs/resultats/mesures/) ; pour verifier sans toucher a docs/")
    analyseur.add_argument("--demonstration", action="store_true",
                           help="mesure les durees de la demonstration (rejeux du jury, ouverture de la page) au lieu de la latence")
    analyseur.add_argument("--nb-rejeux", type=int, default=NB_REJEUX_DEFAUT, help="avec --demonstration : rejeux complets de FD001 (defaut : 3)")
    analyseur.add_argument("--nb-ouvertures-suivantes", type=int, default=NB_OUVERTURES_SUIVANTES_DEFAUT,
                           help="avec --demonstration : ouvertures de la page apres la premiere (defaut : 2)")
    analyseur.add_argument("--api", action="store_true",
                           help="mesure la latence HTTP de l'API (lancee en local, interrogee avec httpx) au lieu de la latence en processus")
    analyseur.add_argument("--nb-appels", type=int, default=NB_APPELS_API_DEFAUT, help="avec --api : appels mesures par cas (defaut : 240)")
    analyseur.add_argument("--nb-chauffe", type=int, default=NB_CHAUFFE_API_DEFAUT, help="avec --api : appels de chauffe non comptes par cas (defaut : 10)")
    analyseur.add_argument("--worker-page", action="store_true", help="usage interne : mesure l'ouverture de la page dans ce processus")
    analyseur.add_argument("--worker", choices=SOUS_JEUX, help="usage interne : mesure UN sous-jeu dans ce processus")
    analyseur.add_argument("--sortie", help="usage interne : fichier JSON du sous-processus")
    arguments = analyseur.parse_args(argv)
    if arguments.repetitions < 1:
        analyseur.error("--repetitions doit etre au moins 1")

    # comme l'application (app/tableau_de_bord.py) : un seul fil de calcul OpenMP ; le journal va dans un dossier
    # temporaire pour ne pas ajouter d'evenements de mesure au journal de la demonstration
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["AERO_PREDICT_DOSSIER_JOURNAL"] = tempfile.mkdtemp(prefix="journal_mesures_")

    # mode sous-processus de la page : ouvertures successives de l'application, resultat ecrit dans un fichier
    if arguments.worker_page:
        resultat = mesurer_ouverture_de_la_page(arguments.nb_ouvertures_suivantes)
        with open(arguments.sortie, "w", encoding="utf-8") as fichier:
            json.dump(resultat, fichier)
        return 0

    # mode API : latence HTTP de l'API lancee en local
    if arguments.api:
        if arguments.nb_appels < 1:
            analyseur.error("--nb-appels doit etre au moins 1")
        if arguments.nb_chauffe < 1:
            analyseur.error("--nb-chauffe doit etre au moins 1")
        # le journal du serveur (dossier cree plus haut) est supprime a la fin, meme en cas d'erreur ou d'interruption
        try:
            return mesurer_l_api(arguments)
        finally:
            shutil.rmtree(os.environ["AERO_PREDICT_DOSSIER_JOURNAL"], ignore_errors=True)

    # mode demonstration : durees des rejeux du jury et de l'ouverture de la page
    if arguments.demonstration:
        if arguments.nb_rejeux < 1:
            analyseur.error("--nb-rejeux doit etre au moins 1")
        return mesurer_la_demonstration(arguments)

    # mode sous-processus : mesure d'un seul sous-jeu, resultat ecrit dans un fichier
    if arguments.worker:
        resultat = mesurer_un_sous_jeu(arguments.worker, arguments.nb_moteurs, arguments.nb_cycles, arguments.nb_chargements,
                                    arguments.repetitions)
        with open(arguments.sortie, "w", encoding="utf-8") as fichier:
            json.dump(resultat, fichier)
        return 0

    # mode normal : un sous-processus par sous-jeu, a la suite
    debut = time.perf_counter()
    dossier_temporaire = tempfile.mkdtemp(prefix="mesures_")
    resultats = {}
    toutes_les_lignes = []
    for sous_jeu in arguments.sous_jeux:
        print(f"Mesure de {sous_jeu} ...", flush=True)
        resultat = lancer_sous_jeu_en_sous_processus(sous_jeu, arguments, dossier_temporaire)
        if resultat is None:
            return 1
        resultats[sous_jeu] = resultat
        for ligne in resultat["lignes"]:
            toutes_les_lignes.append(ligne)

    # assemblage du JSON archive
    agreges = agreger_lignes(toutes_les_lignes)
    maintenant = datetime.datetime.now()
    date = maintenant.date().isoformat()
    horodatage = maintenant.strftime("%Y-%m-%d_%H%M")
    archive = {}
    archive["date"] = date
    archive["heure_fin"] = maintenant.strftime("%H:%M:%S")
    archive["script"] = "scripts/mesurer_performances.py"
    archive["objectif"] = OBJECTIF
    archive["conditions"] = relever_conditions()
    protocole = {}
    protocole["nb_moteurs"] = arguments.nb_moteurs
    protocole["nb_cycles"] = arguments.nb_cycles
    protocole["nb_appels_chauds"] = arguments.nb_moteurs * arguments.nb_cycles
    protocole["nb_chargements"] = arguments.nb_chargements
    protocole["nb_repetitions"] = arguments.repetitions
    archive["protocole"] = protocole
    archive["sous_jeux"] = {}
    for sous_jeu in resultats:
        bloc = {}
        valeurs_chargement = resultats[sous_jeu]["chargements_s"]
        bloc["chargement_s"] = {"a_froid_s": valeurs_chargement[0], "suivants_s": valeurs_chargement[1:], "mediane_suivants_s": None}
        if len(valeurs_chargement) > 1:
            bloc["chargement_s"]["mediane_suivants_s"] = round(resumer_valeurs(valeurs_chargement[1:])["mediane"], 4)
        bloc["memoire_mo"] = resultats[sous_jeu]["memoire_mo"]
        bloc["modeles_indisponibles"] = resultats[sous_jeu]["modeles_indisponibles"]
        bloc["charge_systeme"] = resultats[sous_jeu]["charge_systeme"]
        bloc["modeles"] = agreges[sous_jeu]
        archive["sous_jeux"][sous_jeu] = bloc

    # ecriture des trois fichiers
    dossier_sortie = os.path.abspath(arguments.dossier_sortie)
    os.makedirs(dossier_sortie, exist_ok=True)
    nom_json = "performances_" + horodatage + ".json"
    nom_brut = "performances_" + horodatage + "_brut.csv.gz"
    # on n'ecrase jamais une archive existante : ses donnees brutes doivent rester disponibles
    if os.path.exists(os.path.join(dossier_sortie, nom_json)):
        print(f"REFUS : {nom_json} existe deja (relancer dans une minute)")
        return 1
    with open(os.path.join(dossier_sortie, nom_json), "w", encoding="utf-8") as fichier:
        json.dump(archive, fichier, indent=2, ensure_ascii=False)
        fichier.write("\n")
    ecrire_brut(toutes_les_lignes, os.path.join(dossier_sortie, nom_brut))
    ecrire_readme(archive, os.path.join(dossier_sortie, "README.md"), nom_json, nom_brut)

    # resume a l'ecran
    print("")
    for sous_jeu in archive["sous_jeux"]:
        print(f"{sous_jeu} : chargement a froid {archive['sous_jeux'][sous_jeu]['chargement_s']['a_froid_s']} s, "
              f"memoire max {archive['sous_jeux'][sous_jeu]['memoire_mo']['fin_mo']} Mo")
        for modele in archive["sous_jeux"][sous_jeu]["modeles"]:
            mesure = archive["sous_jeux"][sous_jeu]["modeles"][modele]
            print(f"   {modele:<16} mediane {mesure['mediane_ms']:8.2f} ms   p95 {mesure['p95_ms']:8.2f} ms   max {mesure['max_ms']:8.2f} ms"
                  f"   p95 par serie {mesure['series']['p95_par_serie_ms']} (etendue {mesure['series']['p95_etendue_ms']:.2f} ms)")
    print(f"\nFichiers ecrits dans {dossier_sortie}")
    print(f"Duree totale : {time.perf_counter() - debut:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
