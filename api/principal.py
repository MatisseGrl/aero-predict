"""
API Aero Predict (FastAPI) : estimer la duree de vie restante (RUL) d'un moteur a partir de ses mesures de vol.

Elle expose la MEME chaine que l'application Streamlit, sans la recopier : lecture et validation du fichier
(`src.inference.lire_fichier_mesures`), modeles a arbres et reseaux de l'evaluation (`src.inference`, mode « origine
connue ») et modeles « sans origine » (`src.sans_origine`, qui n'ont pas besoin de savoir quand le moteur a commence
a voler). La page « Estimer un nouveau moteur » de l'application appelle `predire_contenu`, la fonction que les
adresses /predire et /predire/fichier appellent aussi : un seul calcul, deux facons d'y acceder.

Adresses : GET /sante, GET /modeles, POST /predire, POST /predire/fichier, POST /expliquer,
GET /explicabilite/importance/{sous_jeu}, GET /moteurs-test/{sous_jeu}, GET /moteurs-test/{sous_jeu}/{numero},
GET /historique/{id_moteur}, GET /supervision/alertes, GET /supervision/journal et GET /supervision/lectures/{id_moteur}
(sécurité : limitation de débit, CORS et clés dans api/securite.py). Avec le champ facultatif « suivi » de /predire et
de /predire/fichier, le moteur, ses lectures, les prédictions et les alertes sont enregistrés dans la base SQLite
(src/base_donnees.py) ; sans « suivi », rien n'est écrit.
L'interface web de demonstration (api/interface/) est servie sous /interface, la racine y redirige.
Chaque appel est journalise (src/journal.py : type « appel_api » pour chaque adresse, plus une ligne « prediction »
par modele). Les modeles sont charges une seule fois puis gardes en memoire. Seuls les refus de fichier et de requete
(ErreurFichierMesures, RequeteInvalide) et l'absence de modele (ModelesIndisponibles) sont renvoyes au client avec leur
message ; toute autre exception devient une phrase generique (500), le detail va au journal du serveur.
"""

import csv
import hashlib
import json
import math
import mimetypes
import os
import sqlite3
import subprocess
import threading
import time
from typing import Annotated, Dict, List, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Path, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from api import securite
from src import inference as inf
from src import base_donnees as bd
from src import explicabilite as ex
from src import explicabilite_reseaux as exr
from src import journal
from src import sans_origine as so
from src.alertes import SEUIL_ALERTE_DEFAUT
from src.config_modele import RACINE_DEPOT
from src.preprocessing import COLUMNS
from src.sous_jeux import SOUS_JEUX

# ---------------------------------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------------------------------

VERSION_API = "1.0"
SOUS_JEU_AUTO = "auto"  # valeur de « sous_jeu » qui demande la detection automatique
MODE_ORIGINE_CONNUE = "origine_connue"  # modeles de l'evaluation : le fichier commence au cycle 1
MODE_SANS_ORIGINE = so.MODE  # "sans_origine" : modeles qui ne lisent que les derniers cycles
SEUIL_ALERTE_MAX = 1000.0  # un seuil au-dela n'a pas de sens (une RUL est plafonnee a 125 a l'entrainement)
DOSSIER_INTERFACE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "interface")  # pages web de la demonstration
VARIABLE_ENV_COMMIT = "AERO_PREDICT_COMMIT"  # commit annonce quand .git n'est pas dans l'image de deploiement

# phrase de inf.lire_fichier_mesures quand les cycles ne partent pas de 1 : seule erreur que le mode sans origine accepte
MARQUE_CYCLES = "cycles consécutifs à partir de 1 attendus"

# les cinq statuts d'un element montre (memes mots que app/commun.py : consigne de la finale, dits a l'ecran et a l'oral)
STATUT_REEL = "réel"
STATUT_PREENREGISTRE = "préenregistré"
STATUT_TIERS = "fourni par un tiers"
STATUT_SIMULE = "simulé"
TAILLE_CORPS_MAX_OCTETS = 2 * inf.TAILLE_MAX_FICHIER_OCTETS  # borne de transport : le corps JSON ou multipart est refuse (413) au-dela
ID_MAX = 2**63 - 1  # plus grand entier que SQLite sait ranger : un identifiant plus grand est refuse (422) au lieu de planter
CYCLE_MAX = 1_000_000  # un moteur ne vole pas un million de fois ; au-dela de 2**53 les entiers perdraient leur precision

# fichiers de chiffres de test versionnes (relus a chaque appel de /modeles : ils peuvent etre regeneres)
CHEMIN_INCERTITUDE = os.path.join(RACINE_DEPOT, "docs", "resultats", "incertitude", "incertitude.json")
CHEMIN_TEST_SANS_ORIGINE = os.path.join(RACINE_DEPOT, "docs", "resultats", "sans_origine", "test_resume.csv")
CHEMIN_INTERVALLES_SANS_ORIGINE = os.path.join(RACINE_DEPOT, "docs", "resultats", "sans_origine", "test_intervalles.csv")

# archive versionnee du classement global des variables (scripts d'explicabilite) et ses conditions de calcul
CHEMIN_IMPORTANCE = os.path.join(RACINE_DEPOT, "docs", "resultats", "explicabilite", "importance_capteurs.csv")
CHEMIN_CONDITIONS_EXPLICABILITE = os.path.join(RACINE_DEPOT, "docs", "resultats", "explicabilite", "conditions.json")

# modeles qu'on peut expliquer en mode origine connue, dans l'ordre de la reponse : le modele retenu (ensemble LSTM) d'abord.
# Random Forest et la reference naive n'ont pas d'explication : ils repondent leur message « non disponible », jamais une erreur.
CLES_EXPLIQUEES_ORIGINE = ["lstm", "cnn1d", "xgboost_phase3", "lightgbm", "random_forest", "reference_naive"]
NB_VARIABLES_DEFAUT = 8  # nombre de capteurs detailles dans une explication (le reste est regroupe dans « autres »)
METHODE_ARBRES = "valeurs_de_shapley_arbres"
NOM_METHODE_ARBRES = "Valeurs de Shapley des arbres (TreeSHAP natif de XGBoost / LightGBM)"
LIBELLE_REFERENCE_ARBRES = ("valeur de base du modèle : la RUL qu'il prédirait sans rien savoir du moteur (environ la RUL "
                            "moyenne de l'entraînement)")
LIBELLE_REFERENCE_RESEAUX = ("moteur neuf moyen du jeu d'entraînement : moyenne, sur les moteurs d'entraînement, de la "
                             "première fenêtre complète ; c'est la sortie du réseau pour ce moteur qui sert de point de départ")

# un seul calcul a la fois : XGBoost, LightGBM et PyTorch dans le meme processus ne doivent pas calculer en parallele
VERROU_CALCUL = threading.RLock()
MODELES_ORIGINE = {}  # (sous-jeu, dossier) -> resultat de src.inference.charger_modeles
MODELES_SANS_ORIGINE = {}  # (sous-jeu, dossier) -> resultat de src.sans_origine.charger_modeles_sans_origine
COMMIT_EN_MEMOIRE = {}  # "commit" -> commit du depot, lu une seule fois (voir commit_en_memoire)
ETAT_SANTE_BASE = {"erreur": None}  # derniere erreur de base deja journalisee par /sante (None : base saine ou absente)
REMARQUE_BASE_PRODUCTION = "base de démonstration, vidée au redémarrage du conteneur"

# cinq premieres lignes du moteur 1 du jeu de test FD001 (format C-MAPSS) : l'exemple qui marche de la documentation
EXEMPLE_MESURES = [
    [1, 1, 0.0023, 0.0003, 100.0, 518.67, 643.02, 1585.29, 1398.21, 14.62, 21.61, 553.90, 2388.04, 9050.17, 1.30,
     47.20, 521.72, 2388.03, 8125.55, 8.4052, 0.03, 392, 2388, 100.00, 38.86, 23.3735],
    [1, 2, -0.0027, -0.0003, 100.0, 518.67, 641.71, 1588.45, 1395.42, 14.62, 21.61, 554.85, 2388.01, 9054.42, 1.30,
     47.50, 522.16, 2388.06, 8139.62, 8.3803, 0.03, 393, 2388, 100.00, 39.02, 23.3916],
    [1, 3, 0.0003, 0.0001, 100.0, 518.67, 642.46, 1586.94, 1401.34, 14.62, 21.61, 554.11, 2388.05, 9056.96, 1.30,
     47.50, 521.97, 2388.03, 8130.10, 8.4441, 0.03, 393, 2388, 100.00, 39.08, 23.4166],
    [1, 4, 0.0042, 0.0000, 100.0, 518.67, 642.44, 1584.12, 1406.42, 14.62, 21.61, 554.07, 2388.03, 9045.29, 1.30,
     47.28, 521.38, 2388.05, 8132.90, 8.3917, 0.03, 391, 2388, 100.00, 39.00, 23.3737],
    [1, 5, 0.0014, 0.0000, 100.0, 518.67, 642.51, 1587.19, 1401.92, 14.62, 21.61, 554.16, 2388.01, 9044.55, 1.30,
     47.31, 522.15, 2388.03, 8129.54, 8.4031, 0.03, 390, 2388, 100.00, 38.99, 23.4130],
]


# ---------------------------------------------------------------------------------------------------
# Les deux seules exceptions dont le message est renvoye au client (toute autre devient une erreur 500 generique)
# ---------------------------------------------------------------------------------------------------

class RequeteInvalide(ValueError):
    """La requete est invalide (sous-jeu inconnu, seuil impossible...) : faute du client, message en francais, 422."""


class ModelesIndisponibles(RuntimeError):
    """Aucun modele disponible pour ce mode et ce sous-jeu : faute du serveur (503), message sans chemin de fichier."""


# ---------------------------------------------------------------------------------------------------
# Outils : statuts, version, disponibilite des modeles, chiffres de test
# ---------------------------------------------------------------------------------------------------

def statuts_elements(lieu="local"):
    """
    Dit ce qui est reel, simule, preenregistre ou fourni par un tiers dans une estimation (comme la ligne de statut de l'application).

    Parameters
    ----------
    lieu : str, optionnel
        "local" (calcul dans le processus de la page) ou "API" (calcul par le serveur de l'API) : ecrit dans la source.

    Returns
    -------
    list de dict
        Un dict "noms" / "statut" / "source" par groupe d'elements. Un seul element est simule : la GMAO (les alertes
        sont ecrites dans un fichier du serveur, comme dans la page « Tester un moteur »). Pas de flux de vols simule.
    """
    elements = []
    elements.append({
        "noms": "prédictions et alertes", "statut": STATUT_REEL,
        "source": f"calculées à la demande ({lieu}) par les modèles, à partir des seules mesures reçues",
    })
    elements.append({
        "noms": "mesures du moteur", "statut": STATUT_TIERS,
        "source": "fichier ou données envoyés par l'appelant : l'équipe ne les a pas produits",
    })
    elements.append({
        "noms": "modèles et calibration des intervalles", "statut": STATUT_PREENREGISTRE,
        "source": "entraînés avant l'appel sur les jeux d'entraînement NASA C-MAPSS, relus dans des fichiers",
    })
    elements.append({
        "noms": "transmission des alertes à la GMAO", "statut": STATUT_SIMULE,
        "source": "fichier alertes_gmao.jsonl du serveur, pas de vraie GMAO",
    })
    return elements


def version_commit():
    """
    Donne le commit du depot (`git rev-parse --short HEAD`), ou « inconnu » si .git n'est pas lisible.

    Returns
    -------
    str
        Par exemple "464fd11" ; la variable d'environnement AERO_PREDICT_COMMIT sert de repli (image de deploiement sans .git).
    """
    try:
        resultat = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RACINE_DEPOT, capture_output=True,
                                  text=True, timeout=5, check=False)
        texte = resultat.stdout.strip()
        if resultat.returncode == 0 and texte != "":
            return texte
    except (OSError, subprocess.SubprocessError):  # git absent ou trop lent
        pass
    repli = os.environ.get(VARIABLE_ENV_COMMIT, "").strip()
    if repli != "":
        return repli
    return "inconnu"


def modeles_disponibles():
    """
    Liste, par mode et par sous-jeu, les modeles dont les fichiers existent (sans les charger : appel instantane).

    Returns
    -------
    dict
        {"origine_connue": {"FD001": [cles...], ...}, "sans_origine": {...}}.
    """
    resultat = {MODE_ORIGINE_CONNUE: {}, MODE_SANS_ORIGINE: {}}
    for sous_jeu in SOUS_JEUX:
        cles = []
        for modele in inf.MODELES_ARBRES:
            if os.path.exists(inf.chemin_artefact_arbres(sous_jeu, modele)):
                cles.append(modele)
        for modele in inf.MODELES_RESEAUX:
            existants = True
            for chemin in inf.chemins_poids_reseau(sous_jeu, modele):  # un fichier par graine
                if not os.path.exists(chemin):
                    existants = False
            if existants:
                cles.append(modele)
        resultat[MODE_ORIGINE_CONNUE][sous_jeu] = cles
        cles_sans = []
        for modele in so.MODELES_SANS_ORIGINE:
            if os.path.exists(so.chemin_artefact(sous_jeu, modele)):
                cles_sans.append(modele)
        resultat[MODE_SANS_ORIGINE][sous_jeu] = cles_sans
    return resultat


def chiffres_origine_connue():
    """
    Lit les chiffres de test des modeles « origine connue » dans docs/resultats/incertitude/incertitude.json.

    Returns
    -------
    dict
        sous-jeu -> cle de modele -> {"rmse", "score_nasa", "nb_moteurs"} ; vide si le fichier est absent ou illisible.
    """
    chiffres = {}
    try:
        with open(CHEMIN_INCERTITUDE, encoding="utf-8") as fichier:
            contenu = json.load(fichier)
        for sous_jeu in contenu["resultats"]:
            chiffres[sous_jeu] = {}
            for cle in contenu["resultats"][sous_jeu]:
                entree = contenu["resultats"][sous_jeu][cle]
                metriques = entree["metriques"]
                chiffres[sous_jeu][cle] = {
                    "rmse": float(metriques["rmse"]["valeur"]),
                    "score_nasa": float(metriques["score_nasa"]["valeur"]),
                    "nb_moteurs": int(entree["nb_moteurs"]),
                }
    except (OSError, ValueError, KeyError, TypeError):  # fichier absent, illisible ou d'un autre format : pas de chiffres
        return {}
    return chiffres


def chiffres_sans_origine():
    """
    Lit les chiffres de test des modeles sans origine dans docs/resultats/sans_origine/test_resume.csv.

    Returns
    -------
    dict
        sous-jeu -> cle de modele -> {"rmse": RMSE a K = 0, "score_nasa": a K = 0, "rmse_par_k": {K: {"rmse", "n",
        "rmse_k0_memes_moteurs"}}} ; vide si le fichier n'existe pas encore. K est le nombre de cycles retires au debut
        du suivi du moteur de test ; pour K > 0, seuls les moteurs assez longs restent (n) : comparer le RMSE a K avec
        "rmse_k0_memes_moteurs" (RMSE a K = 0 sur ces MEMES moteurs), pas avec le RMSE a K = 0 de tous les moteurs.
    """
    chiffres = {}
    if not os.path.exists(CHEMIN_TEST_SANS_ORIGINE):
        return chiffres
    try:
        with open(CHEMIN_TEST_SANS_ORIGINE, encoding="utf-8", newline="") as fichier:
            for ligne in csv.DictReader(fichier):
                if ligne["famille"] != "sans_origine":
                    continue
                sous_jeu = ligne["sous_jeu"]
                cle = ligne["modele"]
                if sous_jeu not in chiffres:
                    chiffres[sous_jeu] = {}
                if cle not in chiffres[sous_jeu]:
                    chiffres[sous_jeu][cle] = {"rmse": None, "score_nasa": None, "rmse_par_k": {}}
                k = int(float(ligne["k"]))
                memes_moteurs = None
                if ligne.get("rmse_k0_memes_moteurs", "") != "":
                    memes_moteurs = float(ligne["rmse_k0_memes_moteurs"])
                chiffres[sous_jeu][cle]["rmse_par_k"][str(k)] = {
                    "rmse": float(ligne["rmse"]), "n": int(float(ligne["n"])), "rmse_k0_memes_moteurs": memes_moteurs,
                }
                if k == 0:
                    chiffres[sous_jeu][cle]["rmse"] = float(ligne["rmse"])
                    chiffres[sous_jeu][cle]["score_nasa"] = float(ligne["score_nasa"])
    except (OSError, ValueError, KeyError):  # fichier illisible : pas de chiffres plutot qu'une erreur
        return {}
    return chiffres


def couvertures_sans_origine():
    """
    Lit la couverture MESUREE sur le test des intervalles sans origine (K = 0) dans docs/resultats/sans_origine/test_intervalles.csv.

    Returns
    -------
    dict
        sous-jeu -> cle de modele -> couverture (part des moteurs de test dont la vraie RUL est dans l'intervalle, entre 0 et 1) ;
        vide si le fichier n'existe pas encore ou est illisible (la couverture est alors « non mesuree »).
    """
    couvertures = {}
    if not os.path.exists(CHEMIN_INTERVALLES_SANS_ORIGINE):
        return couvertures
    try:
        with open(CHEMIN_INTERVALLES_SANS_ORIGINE, encoding="utf-8", newline="") as fichier:
            for ligne in csv.DictReader(fichier):
                if int(float(ligne["k"])) != 0:
                    continue
                if ligne["sous_jeu"] not in couvertures:
                    couvertures[ligne["sous_jeu"]] = {}
                couvertures[ligne["sous_jeu"]][ligne["modele"]] = float(ligne["couverture"])
    except (OSError, ValueError, KeyError):
        return {}
    return couvertures


def informations_intervalles(mode, sous_jeu, calcul, charges):
    """
    Pour chaque intervalle d'un calcul : le niveau vise et la couverture mesuree sur le test (None si inconnus).

    Parameters
    ----------
    mode : str
        MODE_ORIGINE_CONNUE ou MODE_SANS_ORIGINE.
    sous_jeu : str
        Le sous-jeu des modeles.
    calcul : dict
        Le resultat du calcul (cle "intervalles").
    charges : dict
        Les modeles charges du mode (resultat de `modeles_origine` ou `modeles_sans_origine`).

    Returns
    -------
    dict
        cle de modele -> {"niveau_vise": float ou None, "couverture_test": float ou None}. Une enveloppe de dispersion
        (reseaux) n'a pas de niveau vise : sa couverture est celle de l'ensemble, mesuree sur le test.
    """
    informations = {}
    calibration = None
    couvertures = {}
    if mode == MODE_ORIGINE_CONNUE:
        calibration, _message = inf.lire_calibration_intervalles(sous_jeu)  # None sans fichier : pas de chiffre
    else:
        couvertures = couvertures_sans_origine().get(sous_jeu, {})
    for cle in calcul["intervalles"]:
        niveau = None
        couverture = None
        nature = calcul["intervalles"][cle]["nature"]
        if mode == MODE_ORIGINE_CONNUE and calibration is not None:
            if nature == "dispersion":
                if "lstm" in calibration:
                    couverture = float(calibration["lstm"]["couverture_test"])
            else:
                niveau = float(calibration["niveau_vise"])
                if cle in calibration["modeles"] and "couverture_test" in calibration["modeles"][cle]:
                    couverture = float(calibration["modeles"][cle]["couverture_test"])
        if mode == MODE_SANS_ORIGINE:
            if cle in charges["modeles"]:
                calibration_modele = charges["modeles"][cle].get("calibration_intervalle")
                if calibration_modele is not None and "niveau_vise" in calibration_modele:
                    niveau = float(calibration_modele["niveau_vise"])
            if cle in couvertures:
                couverture = couvertures[cle]
        informations[cle] = {"niveau_vise": niveau, "couverture_test": couverture}
    return informations


# ---------------------------------------------------------------------------------------------------
# Lecture des mesures
# ---------------------------------------------------------------------------------------------------

def mesures_en_texte(mesures):
    """
    Ecrit des mesures au format C-MAPSS brut (une ligne par cycle, 26 nombres separes par des espaces).

    Parameters
    ----------
    mesures : pandas.DataFrame ou list de list
        Soit un tableau aux 26 colonnes de src/preprocessing.COLUMNS, soit des lignes de 26 nombres.

    Returns
    -------
    str
        Le texte, lisible par `src.inference.lire_fichier_mesures`.
    """
    if hasattr(mesures, "to_numpy"):
        lignes_brutes = mesures[COLUMNS].to_numpy(dtype=float).tolist()
    else:
        lignes_brutes = mesures
    lignes = []
    for ligne in lignes_brutes:
        cases = []
        for valeur in ligne:
            cases.append(repr(float(valeur)))
        lignes.append(" ".join(cases))
    return "\n".join(lignes)


def renumeroter_cycles(texte):
    """
    Remplace les numeros de cycle d'un fichier par 1, 2, 3, ... et garde les vrais numeros a part.

    Sert au mode sans origine : un moteur suivi en cours de vie commence a son age reel (cycle 143, par exemple),
    ce que `src.inference.lire_fichier_mesures` refuse. En renumerotant, on garde pour le reste TOUTES ses verifications.

    Parameters
    ----------
    texte : str
        Le contenu du fichier (C-MAPSS brut ou CSV avec en-tete).

    Returns
    -------
    tuple (str, list de int ou None)
        Le texte renumerote et les vrais numeros de cycle dans l'ordre des lignes ; (texte, None) si la colonne des
        cycles est introuvable ou si un numero n'est pas un entier : l'erreur d'origine doit alors etre renvoyee.

    Raises
    ------
    src.inference.ErreurFichierMesures
        Si un numero de cycle est inferieur a 1 ou superieur a CYCLE_MAX (avec le numero de la ligne de donnees).
    """
    separateur = None  # None : espaces de largeur variable (format C-MAPSS brut)
    position_cycle = COLUMNS.index("time_cycles")
    entete_lu = False
    sortie = []
    vrais = []
    for ligne in texte.splitlines():
        propre = ligne.strip()
        if propre == "":
            sortie.append(ligne)
            continue
        if not entete_lu:
            entete_lu = True
            if COLUMNS[0] in propre.lower():  # CSV avec en-tete (meme regle que lire_fichier_mesures)
                separateur = ","
                if ";" in propre and "," not in propre:
                    separateur = ";"
                noms = []
                for nom in propre.split(separateur):
                    noms.append(nom.strip().strip('"').lower())
                if "time_cycles" not in noms:
                    return texte, None
                position_cycle = noms.index("time_cycles")
                sortie.append(ligne)
                continue
        cases = propre.split(separateur)
        if position_cycle >= len(cases):
            return texte, None
        try:
            valeur = float(cases[position_cycle].strip().strip('"'))
        except ValueError:
            return texte, None
        if not math.isfinite(valeur) or valeur != float(int(valeur)):
            return texte, None
        if valeur < 1 or valeur > CYCLE_MAX:  # un numero negatif, nul ou absurde n'est pas un age de moteur
            raise inf.ErreurFichierMesures(
                f"Ligne {len(vrais) + 1} : cycle {valeur:g} hors de la plage acceptée (entre 1 et {CYCLE_MAX})."
            )
        vrais.append(int(valeur))
        cases[position_cycle] = str(len(vrais))
        glue = " "
        if separateur is not None:
            glue = separateur
        sortie.append(glue.join(cases))
    return "\n".join(sortie), vrais


def lire_mesures(contenu, sous_jeu, origine_connue):
    """
    Lit et valide les mesures d'UN moteur avec les memes regles et les memes messages que l'application.

    Parameters
    ----------
    contenu : bytes ou str
        Le fichier (C-MAPSS brut ou CSV).
    sous_jeu : str ou None
        Le sous-jeu pour le controle des plages (None : pas de controle de plage).
    origine_connue : bool
        Vrai : cycles 1, 2, 3, ... exiges (regle de `src.inference.lire_fichier_mesures`). Faux : les cycles peuvent
        commencer n'importe ou (un seul refus de moins : « cycle X au lieu de 1 »), les doublons restent refuses plus loin.

    Returns
    -------
    pandas.DataFrame
        Les mesures (voir `src.inference.lire_fichier_mesures`), avertissements dans `mesures.attrs["avertissements"]`.

    Raises
    ------
    src.inference.ErreurFichierMesures
        Avec un message en francais qui dit quoi corriger (sous-jeu inconnu : RequeteInvalide).
    """
    try:
        return inf.lire_fichier_mesures(contenu, sous_jeu)
    except inf.ErreurFichierMesures as premiere_erreur:
        if origine_connue or MARQUE_CYCLES not in str(premiere_erreur):
            raise
        erreur_cycles = premiere_erreur
    # mode sans origine : on renumerote, on relit (memes verifications), puis on remet les vrais numeros de cycle
    texte = inf.decoder_contenu(contenu)
    renumerote, vrais = renumeroter_cycles(texte)
    if vrais is None:
        raise erreur_cycles
    mesures = inf.lire_fichier_mesures(renumerote, sous_jeu)
    mesures["time_cycles"] = vrais
    try:
        so.verifier_mesures_sans_origine(mesures)  # doublons de cycle, nombre de lignes... refuses AVANT le calcul
    except ValueError as erreur_so:
        raise inf.ErreurFichierMesures(str(erreur_so))
    return mesures


def preparer_mesures(contenu, sous_jeu, origine_connue):
    """
    Choisit le sous-jeu (indique ou detecte) et lit les mesures avec le controle de plage de ce sous-jeu.

    Parameters
    ----------
    contenu : bytes ou str
        Le fichier.
    sous_jeu : str
        "FD001" a "FD004", ou "auto" (detection : `src.sans_origine.detecter_sous_jeu`, qui propose FD003 ou FD004).
    origine_connue : bool
        Voir `lire_mesures`.

    Returns
    -------
    tuple (str, str, bool, pandas.DataFrame)
        Le sous-jeu utilise, la raison du choix, vrai si le sous-jeu a ete detecte, les mesures validees.

    Raises
    ------
    RequeteInvalide
        Sous-jeu inconnu.
    src.inference.ErreurFichierMesures
        Mesures invalides.
    """
    if sous_jeu == SOUS_JEU_AUTO:
        brutes = lire_mesures(contenu, None, origine_connue)  # sans controle de plage : le sous-jeu n'est pas encore connu
        detection = so.detecter_sous_jeu(brutes)
        utilise = detection["sous_jeu"]
        raison = detection["raison"]  # dit deja « ambigu » et « le plus general » quand c'est le cas
        mesures = lire_mesures(contenu, utilise, origine_connue)  # relecture : les plages de CE sous-jeu sont controlees
        return utilise, raison, True, mesures
    if sous_jeu not in SOUS_JEUX:
        raise RequeteInvalide(f"Sous-jeu inconnu : {sous_jeu!r} (attendu : {', '.join(SOUS_JEUX)} ou « {SOUS_JEU_AUTO} »).")
    mesures = lire_mesures(contenu, sous_jeu, origine_connue)
    return sous_jeu, "Sous-jeu indiqué par l'appelant.", False, mesures


# ---------------------------------------------------------------------------------------------------
# Modeles en memoire et calcul
# ---------------------------------------------------------------------------------------------------

def modeles_origine(sous_jeu):
    """
    Charge une seule fois les modeles « origine connue » d'un sous-jeu (jamais d'entrainement ici).

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.

    Returns
    -------
    dict
        Le resultat de `src.inference.charger_modeles`.

    Raises
    ------
    ModelesIndisponibles
        Aucun modele disponible : erreur du serveur, message sans chemin (le detail va au journal).
    """
    dossier = inf.dossier_modeles()
    cle = (sous_jeu, dossier)
    if cle not in MODELES_ORIGINE:
        inference = inf.charger_modeles(sous_jeu, dossier=dossier, entrainer_si_absent=False, sauvegarder=False)
        if len(inference["modeles"]) == 0:
            journal.enregistrer("erreur_serveur", {"mode": MODE_ORIGINE_CONNUE, "sous_jeu": sous_jeu,
                                                   "indisponibles": inference["indisponibles"]})
            raise ModelesIndisponibles(f"Modèles indisponibles pour {sous_jeu} (mode origine connue).")
        MODELES_ORIGINE[cle] = memoriser_empreintes(inference)
    return MODELES_ORIGINE[cle]


def modeles_sans_origine(sous_jeu):
    """
    Charge une seule fois les modeles sans origine d'un sous-jeu.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.

    Returns
    -------
    dict
        Le resultat de `src.sans_origine.charger_modeles_sans_origine`.

    Raises
    ------
    ModelesIndisponibles
        Aucun modele disponible : erreur du serveur, message sans chemin (le detail va au journal du serveur).
    """
    dossier = so.dossier_artefacts()
    cle = (sous_jeu, dossier)
    if cle not in MODELES_SANS_ORIGINE:
        modeles = charger_sans_origine_journalise(sous_jeu, dossier)
        if len(modeles["modeles"]) == 0:
            journal.enregistrer("erreur_serveur", {"mode": MODE_SANS_ORIGINE, "sous_jeu": sous_jeu,
                                                   "indisponibles": modeles["indisponibles"]})
            raise ModelesIndisponibles(f"Modèles sans origine indisponibles pour {sous_jeu}.")
        MODELES_SANS_ORIGINE[cle] = memoriser_empreintes(modeles)
    return MODELES_SANS_ORIGINE[cle]


def charger_sans_origine_journalise(sous_jeu, dossier):
    """
    Lit les modeles sans origine d'un sous-jeu et ecrit la ligne « chargement_modeles » (comme en origine connue).

    Appelee par /predire et par /sante : quel que soit l'appel qui charge le premier, le chargement est journalise
    et le detail brut des modeles indisponibles y figure (jamais envoye au client).

    Returns
    -------
    dict
        Le resultat de `src.sans_origine.charger_modeles_sans_origine`.
    """
    modeles = so.charger_modeles_sans_origine(sous_jeu, dossier)
    journal.enregistrer("chargement_modeles", {
        "sous_jeu": sous_jeu, "mode": MODE_SANS_ORIGINE, "modeles_charges": list(modeles["modeles"].keys()),
        "modeles_indisponibles": modeles["indisponibles"],
        "duree_ms": round(1000.0 * modeles["duree_chargement_s"], 1)})
    return modeles


def raison_sans_chemin(raison):
    """
    Resume une raison d'indisponibilite en une phrase fixe : ni chemin, ni nom d'exception, ni morceau du fichier.

    Le detail brut (qui peut citer un chemin ou le contenu du fichier) reste dans le journal du serveur
    (ligne « chargement_modeles ») ; le client n'en voit jamais le texte.

    Parameters
    ----------
    raison : str
        La raison donnee par le chargement des modeles.

    Returns
    -------
    str
        « fichier absent », « fichier illisible » ou « fichier inutilisable (...) », suivi de
        « détail dans le journal du serveur ».
    """
    texte = str(raison)
    if "absent" in texte:
        resume = "fichier absent"
    elif "illisible" in texte:
        resume = "fichier illisible"
    else:
        resume = "fichier inutilisable (autre format, autre sous-jeu ou préparation différente)"
    return resume + ", détail dans le journal du serveur"


def nom_du_modele(mode, cle):
    """Nom affiche d'un modele selon le mode (la cle elle-meme si le nom est inconnu)."""
    if mode == MODE_SANS_ORIGINE:
        return so.LIBELLES.get(cle, cle)
    try:
        return inf.nom_modele(cle)
    except (KeyError, ValueError):
        return cle


def avertissements_indisponibles(mode, charges):
    """
    Un avertissement par modele indisponible (absent ou illisible), avec sa raison sans chemin de fichier.

    Parameters
    ----------
    mode : str
        MODE_ORIGINE_CONNUE ou MODE_SANS_ORIGINE.
    charges : dict
        Le resultat du chargement des modeles (cle "indisponibles" : cle du modele -> raison).

    Returns
    -------
    list de str
        Par exemple « Modèle indisponible, absent de cette réponse : XGBoost sans origine (le fichier du modèle est illisible (EOFError)). ».
    """
    messages = []
    for cle in charges.get("indisponibles", {}):
        raison = raison_sans_chemin(charges["indisponibles"][cle])
        messages.append(f"Modèle indisponible, absent de cette réponse : {nom_du_modele(mode, cle)} ({raison}).")
    return messages


def charges_pour_sante(mode, sous_jeu):
    """
    Les modeles d'un mode et d'un sous-jeu, depuis la memoire ou en les lisant (sans lever d'erreur, sans entrainer).

    Sert a /sante : un fichier present mais illisible n'apparait qu'a la lecture. Un chargement non vide rejoint la memoire
    commune, comme pour une prediction.

    Returns
    -------
    dict
        Le resultat du chargement (cle "indisponibles" : cle du modele -> raison).
    """
    if mode == MODE_SANS_ORIGINE:
        dossier = so.dossier_artefacts()
        memoire = MODELES_SANS_ORIGINE
    else:
        dossier = inf.dossier_modeles()
        memoire = MODELES_ORIGINE
    cle = (sous_jeu, dossier)
    with VERROU_CALCUL:
        if cle in memoire:
            return memoire[cle]
        if mode == MODE_SANS_ORIGINE:
            charges = charger_sans_origine_journalise(sous_jeu, dossier)
        else:
            charges = inf.charger_modeles(sous_jeu, dossier=dossier, entrainer_si_absent=False, sauvegarder=False)
        if len(charges["modeles"]) > 0:
            memoire[cle] = memoriser_empreintes(charges)
        return charges


def construire_reponse(sous_jeu, raison, detecte, mode, mesures, calcul, noms, seuil, temps_total_ms, informations=None):
    """
    Assemble la reponse commune aux deux modes a partir du resultat d'un calcul.

    Parameters
    ----------
    sous_jeu, raison, detecte : str, str, bool
        Le sous-jeu utilise, pourquoi, et s'il a ete detecte.
    mode : str
        MODE_ORIGINE_CONNUE ou MODE_SANS_ORIGINE.
    mesures : pandas.DataFrame
        Les mesures lues (avertissements du fichier dans attrs).
    calcul : dict
        Le resultat de `predire_au_cycle` ou `predire_sans_origine` (cles "predictions", "intervalles").
    noms : dict
        cle de modele -> nom affiche.
    seuil : float
        Seuil d'alerte (cycles) : alerte si RUL predite <= seuil.
    temps_total_ms : float
        Duree du calcul des modeles, en millisecondes.
    informations : dict ou None, optionnel
        Resultat de `informations_intervalles` : niveau vise et couverture mesuree de chaque intervalle (None : inconnus).

    Returns
    -------
    dict
        La reponse (voir ReponsePrediction).
    """
    modeles = {}
    en_alerte = 0
    for cle in calcul["predictions"]:
        rul = float(calcul["predictions"][cle])
        intervalle = None
        if cle in calcul["intervalles"]:
            un = calcul["intervalles"][cle]
            intervalle = {"bas": float(un["bas"]), "haut": float(un["haut"]), "nature": str(un["nature"]),
                          "niveau_vise": None, "couverture_test": None}
            if informations is not None and cle in informations:
                intervalle["niveau_vise"] = informations[cle]["niveau_vise"]
                intervalle["couverture_test"] = informations[cle]["couverture_test"]
        alerte = bool(rul <= seuil)
        if alerte:
            en_alerte = en_alerte + 1
        modeles[cle] = {"nom": noms.get(cle, cle), "rul": rul, "intervalle": intervalle, "alerte": alerte}

    avertissements = list(mesures.attrs.get("avertissements", []))
    for message in calcul.get("avertissements", []):
        avertissements.append(message)

    reponse = {}
    reponse["sous_jeu"] = sous_jeu
    reponse["sous_jeu_detecte"] = bool(detecte)
    reponse["raison_sous_jeu"] = raison
    reponse["mode"] = mode
    reponse["nb_cycles_recus"] = int(len(mesures))
    reponse["cycle_final"] = int(mesures["time_cycles"].max())
    reponse["seuil_alerte"] = float(seuil)
    reponse["modeles"] = modeles
    reponse["nb_modeles_en_alerte"] = en_alerte
    reponse["message_intervalle"] = str(calcul.get("message_intervalle", ""))
    reponse["avertissements"] = avertissements
    reponse["fiabilite"] = calcul.get("fiabilite")  # mode sans origine seulement (None : pas de regle de longueur de suivi)
    reponse["temps_ms"] = float(temps_total_ms)
    return reponse


def journaliser_reponse(reponse, mesures, calcul, source):
    """
    Ecrit dans le journal une ligne « prediction » par modele, et une alerte (boite de la GMAO simulee) si le seuil est atteint.

    Parameters
    ----------
    reponse : dict
        La reponse construite par `construire_reponse`.
    mesures : pandas.DataFrame
        Les mesures lues (le numero de moteur sert de nom dans le journal).
    calcul : dict
        Le resultat du calcul (temps par modele pour le mode origine connue).
    source : str
        "api" ou "page" : qui a demande l'estimation.

    Returns
    -------
    None
    """
    moteur = f"{source}-{int(mesures['unit_number'].iloc[0])}"
    temps_par_modele = calcul.get("temps_ms", {})
    for cle in reponse["modeles"]:
        temps_modele = reponse["temps_ms"]  # mode sans origine : duree de l'appel entier (pas de temps par modele)
        temps_preparation = None  # non mesuree a part : comprise dans temps_modele_ms (voir le champ ci-dessous)
        inclut_preparation = True
        if isinstance(temps_par_modele, dict) and cle in temps_par_modele:
            temps_modele = float(temps_par_modele[cle])
            temps_preparation = round(float(calcul["temps_preparation_ms"]), 2)
            inclut_preparation = False
        rul = reponse["modeles"][cle]["rul"]
        journal.enregistrer("prediction", {
            "sous_jeu": reponse["sous_jeu"], "moteur": moteur, "cycle": reponse["cycle_final"], "modele": cle,
            "rul_predite": round(rul, 2), "temps_modele_ms": round(temps_modele, 2),
            "temps_preparation_ms": temps_preparation, "temps_modele_ms_inclut_preparation": inclut_preparation,
            "mode": reponse["mode"], "source": source,
        })
        journal.enregistrer_alerte(reponse["sous_jeu"], moteur, reponse["cycle_final"], cle, rul, None,
                                   reponse["seuil_alerte"])


def memoriser_empreintes(charges):
    """
    Calcule, UNE FOIS au chargement des modeles, l'empreinte des fichiers REELLEMENT lus, et la garde avec eux.

    Elle vient de `src.inference.lister_artefacts_lus` (memes chemins que ceux du journal « chargement_modeles ») : un
    fichier modifie sur le disque apres le chargement ne change donc pas l'empreinte tant que ces modeles sont en memoire,
    ce qui est exact (ce sont eux qui predisent). Un ensemble de reseaux a plusieurs fichiers : l'empreinte est celle du
    texte forme des empreintes de chaque fichier. Un fichier illisible vaut « illisible » (voir
    `src.inference.empreinte_fichier`) ; un modele entraine en memoire vaut « entraîné en mémoire ».

    Parameters
    ----------
    charges : dict
        Le resultat du chargement des modeles (cle "modeles"). Il recoit la cle "empreintes" : cle de modele -> empreinte.

    Returns
    -------
    dict
        La meme structure `charges`, enrichie.
    """
    par_modele = {}
    for fichier in inf.lister_artefacts_lus(charges["modeles"]):
        if fichier["modele"] not in par_modele:
            par_modele[fichier["modele"]] = []
        par_modele[fichier["modele"]].append(fichier["sha256_8"])
    empreintes = {}
    for cle in par_modele:
        if len(par_modele[cle]) == 1:
            empreintes[cle] = par_modele[cle][0]
        else:
            empreintes[cle] = hashlib.sha256("|".join(par_modele[cle]).encode("utf-8")).hexdigest()[:8]
    charges["empreintes"] = empreintes
    return charges


def commit_en_memoire():
    """Le commit du depot (`version_commit`), lu une seule fois par processus : le code qui tourne ne change pas."""
    if "commit" not in COMMIT_EN_MEMOIRE:
        COMMIT_EN_MEMOIRE["commit"] = version_commit()
    return COMMIT_EN_MEMOIRE["commit"]


def enregistrer_en_base(reponse, mesures, calcul, mode, suivi, charges):
    """
    Ecrit dans la base (src/base_donnees.py) le moteur, ses lectures, les modeles, les predictions et les alertes d'un appel.

    Parameters
    ----------
    reponse : dict
        La reponse construite par `construire_reponse` (sous-jeu, cycle final, seuil, modeles, fiabilite).
    mesures : pandas.DataFrame
        Les mesures lues (une ligne par cycle recu, 26 colonnes).
    calcul : dict
        Le resultat du calcul (temps par modele pour le mode origine connue).
    mode : str
        MODE_ORIGINE_CONNUE ou MODE_SANS_ORIGINE.
    suivi : dict
        {"origine", "reference"} : l'identification du moteur donnee par l'appelant (deja nettoyee).
    charges : dict
        Les modeles charges du mode (cle "empreintes" : voir `memoriser_empreintes`).

    Returns
    -------
    dict
        Le bilan de `src.base_donnees.enregistrer_suivi` (cle "id_moteur" notamment).

    Raises
    ------
    src.base_donnees.ConflitLecture
        Un cycle deja en base arrive avec d'autres valeurs : rien n'est ecrit.
    src.base_donnees.BasePleine, sqlite3.Error, OSError
        Base pleine ou en panne : rien n'est ecrit (voir `ajouter_enregistrement`, qui les traduit en avertissement).
    """
    sous_jeu = reponse["sous_jeu"]
    commit = commit_en_memoire()
    fiabilite = reponse.get("fiabilite")
    fiable = None
    if fiabilite is not None:
        fiable = bool(fiabilite["fiable"])
    temps_par_modele = calcul.get("temps_ms", {})
    predictions = []
    for cle in reponse["modeles"]:
        un = reponse["modeles"][cle]
        temps = float(reponse["temps_ms"])  # mode sans origine : duree de l'appel entier
        if isinstance(temps_par_modele, dict) and cle in temps_par_modele:
            temps = float(temps_par_modele[cle])
        borne_basse = None
        borne_haute = None
        nature = None
        if un["intervalle"] is not None:
            borne_basse = float(un["intervalle"]["bas"])
            borne_haute = float(un["intervalle"]["haut"])
            nature = str(un["intervalle"]["nature"])
        predictions.append({
            "modele": {"cle": cle, "nom": un["nom"], "mode": mode, "sous_jeu": sous_jeu,
                       "empreinte_fichier": charges["empreintes"].get(cle, "illisible"), "commit": commit},
            "rul_predite": float(un["rul"]), "borne_basse": borne_basse, "borne_haute": borne_haute,
            "nature_intervalle": nature, "fiable": fiable, "temps_ms": temps, "alerte": bool(un["alerte"]),
        })
    lectures = mesures[COLUMNS].to_dict("records")
    return bd.enregistrer_suivi(suivi, sous_jeu, mode == MODE_ORIGINE_CONNUE, lectures, reponse["cycle_final"],
                                predictions, reponse["seuil_alerte"])


def ajouter_enregistrement(reponse, mesures, calcul, mode, suivi, charges):
    """
    Ecrit en base (`enregistrer_en_base`) et ajoute a la reponse ce qui est VRAIMENT en base : « enregistre », « id_moteur », « enregistrement ».

    « enregistre » n'est vrai que si tout ce que la reponse annonce est en base : une prediction deja presente avec une
    AUTRE valeur (la premiere n'est jamais remplacee) ou une alerte qui contredit la reponse le rend faux, avec un
    avertissement en francais. Base pleine ou en panne : la prediction est quand meme renvoyee (« enregistre » faux,
    avertissement, evenement « erreur_serveur » au journal). Un conflit de lecture reste un refus du client (il remonte).

    Parameters
    ----------
    reponse : dict
        La reponse construite par `construire_reponse` (modifiee sur place).
    mesures, calcul, mode, suivi, charges :
        Voir `enregistrer_en_base`.

    Raises
    ------
    src.base_donnees.ConflitLecture
        Un cycle deja en base arrive avec d'autres valeurs (409) : rien n'est ecrit.
    """
    reponse["enregistre"] = False
    reponse["id_moteur"] = None
    reponse["enregistrement"] = None
    try:
        bilan = enregistrer_en_base(reponse, mesures, calcul, mode, suivi, charges)
    except bd.BasePleine as erreur:
        journal.enregistrer("erreur_serveur", {"message": f"base_pleine : {erreur}", "source": "api"})
        reponse["avertissements"].append("Base pleine : remise à zéro nécessaire. La prédiction est renvoyée mais n'a pas été enregistrée.")
        return
    except (sqlite3.Error, OSError) as erreur:  # disque, fichier corrompu, verrou depasse : l'estimation reussie est renvoyee quand meme
        journal.enregistrer("erreur_serveur", {"message": f"base inutilisable : {type(erreur).__name__} : {erreur}", "source": "api"})
        reponse["avertissements"].append("Enregistrement en base impossible (la base est inutilisable, détail dans le journal du "
                                         "serveur) : la prédiction est renvoyée mais n'a pas été enregistrée.")
        return
    reponse["id_moteur"] = int(bilan["id_moteur"])
    reponse["enregistrement"] = {
        "lectures_nouvelles": int(bilan["lectures_nouvelles"]),
        "predictions_nouvelles": int(bilan["predictions_nouvelles"]),
        "predictions_deja_presentes_identiques": int(bilan["predictions_identiques"]),
        "predictions_deja_presentes_differentes": bilan["predictions_differentes"],
        "alertes_nouvelles": int(bilan["alertes_nouvelles"]),
        "alertes_deja_presentes": int(bilan["alertes_deja_presentes"]),
        "alertes_contradictoires": bilan["alertes_contradictoires"],
    }
    for ecart in bilan["predictions_differentes"]:
        reponse["avertissements"].append(
            f"{nom_du_modele(mode, ecart['modele'])}, cycle {ecart['cycle']} : une prédiction est déjà enregistrée "
            f"({ecart['rul_gardee']:.2f} cycles) et diffère de celle calculée ici ({ecart['rul_calculee']:.2f}) ; la première "
            f"prédiction d'un cycle n'est jamais remplacée, c'est elle qui reste en base.")
    for ecart in bilan["alertes_contradictoires"]:
        if ecart["en_base"]:
            reponse["avertissements"].append(
                f"{nom_du_modele(mode, ecart['modele'])}, cycle {ecart['cycle']} : une alerte est déjà enregistrée (autre seuil "
                f"ou autre prédiction gardée) alors que cet appel n'en annonce pas ; la première alerte reste en base.")
        else:
            reponse["avertissements"].append(
                f"{nom_du_modele(mode, ecart['modele'])}, cycle {ecart['cycle']} : cet appel annonce une alerte mais la prédiction "
                f"gardée en base n'en déclenche pas ; aucune alerte n'a été écrite.")
    reponse["enregistre"] = len(bilan["predictions_differentes"]) == 0 and len(bilan["alertes_contradictoires"]) == 0


def predire_contenu(contenu, sous_jeu=SOUS_JEU_AUTO, origine_connue=False, seuil_alerte=None, source="api", suivi=None):
    """
    Estime la RUL d'un moteur a partir du contenu d'un fichier de mesures : le calcul commun de l'API et de la page.

    Mode origine connue : les mesures commencent au cycle 1, les six modeles de l'evaluation predisent au dernier
    cycle (`src.inference.predire_au_cycle`). Mode sans origine : le moteur peut avoir ete suivi a partir de n'importe
    quel age, les modeles sans origine lisent seulement les derniers cycles (`src.sans_origine.predire_sans_origine`).

    Parameters
    ----------
    contenu : bytes ou str
        Le fichier (C-MAPSS brut ou CSV).
    sous_jeu : str, optionnel
        "FD001" a "FD004" ou "auto".
    origine_connue : bool, optionnel
        Vrai si le premier vol du moteur est connu (fichier a partir du cycle 1).
    seuil_alerte : float ou None, optionnel
        Seuil d'alerte en cycles (None : 30, SEUIL_ALERTE_DEFAUT).
    source : str, optionnel
        "api" ou "page", ecrit dans le journal.
    suivi : dict ou None, optionnel
        {"origine": "test_nasa" | "fichier" | "flux_simule", "reference": texte de 1 a 80 caracteres} : si l'appelant
        identifie le moteur, le moteur, ses lectures, les predictions et les alertes sont ecrits dans la base
        (`src.base_donnees`) apres le calcul. None : rien n'est ecrit (cas de la page de l'application).

    Returns
    -------
    dict
        La reponse : "sous_jeu", "sous_jeu_detecte", "raison_sous_jeu", "mode", "nb_cycles_recus", "cycle_final",
        "seuil_alerte", "modeles" (cle -> {"nom", "rul", "intervalle", "alerte"}), "nb_modeles_en_alerte",
        "message_intervalle", "avertissements" (dont un par modele indisponible), "fiabilite" (mode sans origine : voir
        `src.sans_origine.evaluer_fiabilite` ; None en origine connue), "temps_ms", "statuts", "enregistre" (vrai
        seulement si tout ce que la reponse annonce est en base), "id_moteur" et "enregistrement" (None sans « suivi »).

    Raises
    ------
    src.base_donnees.ConflitLecture
        Un cycle deja en base pour ce moteur arrive avec d'autres valeurs (409 cote HTTP) : rien n'est ecrit.
    src.inference.ErreurFichierMesures, RequeteInvalide
        Erreur du client : fichier invalide, sous-jeu inconnu, seuil invalide, suivi invalide (message en francais, journalise en
        « entree_refusee »).
    ModelesIndisponibles
        Erreur du serveur : aucun modele disponible (message sans chemin).
    Exception
        Toute autre exception est une panne du serveur : elle remonte telle quelle a l'appelant, qui ne doit JAMAIS en
        montrer le texte au client (il le journalise en « erreur_serveur »).
    """
    seuil = float(SEUIL_ALERTE_DEFAUT)
    if seuil_alerte is not None:
        seuil = float(seuil_alerte)
    mode = MODE_SANS_ORIGINE
    if origine_connue:
        mode = MODE_ORIGINE_CONNUE
    try:
        if not math.isfinite(seuil) or seuil <= 0 or seuil > SEUIL_ALERTE_MAX:
            raise RequeteInvalide(f"Seuil d'alerte invalide : {seuil_alerte!r} (nombre de cycles entre 0 et {SEUIL_ALERTE_MAX:g}).")
        if suivi is not None:  # identification du moteur refusee AVANT tout calcul
            try:
                suivi = bd.verifier_suivi(suivi)  # reference nettoyee de ses espaces
            except ValueError as erreur_suivi:
                raise RequeteInvalide(str(erreur_suivi))
        utilise, raison, detecte, mesures = preparer_mesures(contenu, sous_jeu, origine_connue)
        with VERROU_CALCUL:
            noms = {}
            if origine_connue:
                charges = modeles_origine(utilise)  # chargement (premier appel seulement) hors du temps mesure
                for cle in charges["modeles"]:
                    noms[cle] = inf.nom_modele(cle)
                debut = time.perf_counter()
                calcul = inf.predire_au_cycle(charges, mesures, int(len(mesures)))
            else:
                charges = modeles_sans_origine(utilise)
                noms = dict(so.LIBELLES)
                debut = time.perf_counter()
                calcul = so.predire_sans_origine(mesures, utilise, charges)
            temps_ms = 1000.0 * (time.perf_counter() - debut)
    except (inf.ErreurFichierMesures, RequeteInvalide) as erreur:  # refus du client, journalise ; le reste remonte
        journal.enregistrer("entree_refusee", {"message": str(erreur), "source": source, "mode": mode})
        raise

    informations = informations_intervalles(mode, utilise, calcul, charges)
    reponse = construire_reponse(utilise, raison, detecte, mode, mesures, calcul, noms, seuil, temps_ms, informations)
    for message in avertissements_indisponibles(mode, charges):  # panne partielle : jamais silencieuse
        reponse["avertissements"].append(message)
    lieu = "local"
    if source == "api":
        lieu = "API"
    reponse["statuts"] = statuts_elements(lieu)
    reponse["enregistre"] = False  # sans « suivi », rien n'est ecrit en base
    reponse["id_moteur"] = None
    reponse["enregistrement"] = None
    if suivi is not None:
        # ecrit AVANT le journal : un conflit de lecture (409) ne laisse ni ligne en base ni « prediction » au journal
        ajouter_enregistrement(reponse, mesures, calcul, mode, suivi, charges)
    journaliser_reponse(reponse, mesures, calcul, source)
    return reponse


# ---------------------------------------------------------------------------------------------------
# Explication d'une prediction
# ---------------------------------------------------------------------------------------------------

def sens_de_contribution(valeur):
    """Dit en un mot l'effet d'une contribution sur la RUL predite : « allonge », « raccourcit » ou « neutre »."""
    if valeur > 0:
        return "allonge"
    if valeur < 0:
        return "raccourcit"
    return "neutre"


def modele_explique(mode, cle, resultat, nb_variables, duree_ms):
    """
    Met en forme l'explication d'un modele (arbres ou reseau) pour la reponse de POST /expliquer.

    Parameters
    ----------
    mode : str
        MODE_ORIGINE_CONNUE ou MODE_SANS_ORIGINE.
    cle : str
        La cle du modele.
    resultat : dict
        Le resultat de `ex.decomposer_prediction`, `ex.decomposer_prediction_sans_origine` ou `exr.expliquer_reseau`.
    nb_variables : int
        Combien de capteurs detailler (le reste va dans « autres », pour que la somme reste exacte).
    duree_ms : float
        Duree du calcul de cette explication.

    Returns
    -------
    dict
        Voir ModeleExplique ; si l'explication n'est pas disponible, seulement cle, nom, disponible et message.
    """
    nom = nom_du_modele(mode, cle)
    if not resultat["disponible"]:
        return {"cle": cle, "nom": nom, "disponible": False, "message": str(resultat["message"])}
    gardes, autres = ex.plus_fortes_contributions(resultat["par_capteur"], nb_variables)
    contributions = []
    for capteur, valeur in gardes:
        contributions.append({"capteur": capteur, "libelle": ex.libelle_groupe(capteur), "contribution": float(valeur),
                              "sens": sens_de_contribution(valeur)})
    sortie = {"cle": cle, "nom": nom, "disponible": True, "message": ""}
    if "ecart_completude" in resultat:  # gradients integres (reseaux)
        sortie["methode"] = resultat["methode"]
        sortie["nom_methode"] = resultat["nom_methode"]
        sortie["reference_libelle"] = LIBELLE_REFERENCE_RESEAUX
        sortie["nom_controle"] = "complétude"
        sortie["ecart_controle"] = float(resultat["ecart_completude"])
        sortie["nb_pas"] = int(resultat["nb_pas"])
        sortie["nb_reseaux"] = int(resultat["nb_reseaux"])
        sortie["sorties_reseaux"] = []
        for valeur in resultat["predictions_reseaux"]:
            sortie["sorties_reseaux"].append(float(valeur))
        sortie["par_pas_de_fenetre"] = list(resultat["par_pas_de_fenetre"])
        sortie["cycles_fenetre"] = list(resultat["cycles_fenetre"])
    else:  # valeurs de Shapley des arbres
        sortie["methode"] = METHODE_ARBRES
        sortie["nom_methode"] = NOM_METHODE_ARBRES
        sortie["reference_libelle"] = LIBELLE_REFERENCE_ARBRES
        sortie["nom_controle"] = "additivité"
        sortie["ecart_controle"] = float(resultat["ecart_additivite"])
        resultat = dict(resultat)
        resultat["reference"] = resultat["base"]
    sortie["reference"] = float(resultat["reference"])
    sortie["prediction_affichee"] = float(resultat["prediction_affichee"])
    sortie["prediction_modele"] = float(resultat["prediction_modele"])
    sortie["contributions"] = contributions
    sortie["autres"] = float(autres)
    sortie["duree_ms"] = round(float(duree_ms), 1)
    return sortie


def message_sans_methode(mode, cle):
    """
    Message d'un modele qui n'a PAS de methode d'explication (Random Forest, reference naive) : exact, et il dit ce qui est expliquee.

    Parameters
    ----------
    mode : str
        MODE_ORIGINE_CONNUE ou MODE_SANS_ORIGINE.
    cle : str
        La cle du modele.

    Returns
    -------
    str
        Une phrase en francais.
    """
    return (f"{nom_du_modele(mode, cle)} : pas de méthode d'explication pour ce modèle. XGBoost et LightGBM sont expliqués "
            f"par les valeurs de Shapley des arbres, les réseaux (LSTM, CNN 1D) par les gradients intégrés.")


def message_absent_du_deploiement(mode, cle, charges):
    """
    Message d'un modele explicable mais ABSENT (ou illisible) dans ce deploiement : sa raison, sans chemin de fichier.

    Parameters
    ----------
    mode : str
        MODE_ORIGINE_CONNUE ou MODE_SANS_ORIGINE.
    cle : str
        La cle du modele.
    charges : dict
        Le resultat du chargement des modeles du mode (cle "indisponibles").

    Returns
    -------
    str
        Par exemple « XGBoost : absent de ce déploiement (fichier absent, détail dans le journal du serveur). ».
    """
    raison = raison_sans_chemin(charges.get("indisponibles", {}).get(cle, "absent"))
    return f"{nom_du_modele(mode, cle)} : absent de ce déploiement ({raison})."


def expliquer_un_modele(mode, cle, charges, mesures, cycle):
    """
    Calcule l'explication d'UN modele avec la bonne methode, ou dit pourquoi il n'y en a pas.

    Parameters
    ----------
    mode : str
        MODE_ORIGINE_CONNUE ou MODE_SANS_ORIGINE.
    cle : str
        La cle du modele.
    charges : dict
        Les modeles charges du mode.
    mesures : pandas.DataFrame
        Les mesures validees du moteur.
    cycle : int
        Le dernier cycle recu.

    Returns
    -------
    dict
        Le resultat de `ex.decomposer_prediction`, `ex.decomposer_prediction_sans_origine` ou `exr.expliquer_reseau`,
        ou {"disponible": False, "message": ...} (modele sans methode d'explication, ou absent de ce deploiement).
    """
    if mode == MODE_SANS_ORIGINE:
        if cle not in charges["modeles"]:
            return {"disponible": False, "message": message_absent_du_deploiement(mode, cle, charges)}
        return ex.decomposer_prediction_sans_origine(charges, cle, mesures)
    explicable = cle in ex.MODELES_EXPLICABLES or cle in inf.MODELES_RESEAUX
    if not explicable:
        return {"disponible": False, "message": message_sans_methode(mode, cle)}
    if cle not in charges["modeles"]:
        return {"disponible": False, "message": message_absent_du_deploiement(mode, cle, charges)}
    if cle in ex.MODELES_EXPLICABLES:
        return ex.decomposer_prediction(charges, cle, mesures, cycle)
    return exr.expliquer_reseau(charges, mesures, cycle, cle)


def expliquer_contenu(contenu, sous_jeu=SOUS_JEU_AUTO, origine_connue=False, modele=None, nb_variables=NB_VARIABLES_DEFAUT):
    """
    Explique la prediction d'un moteur au dernier cycle recu : le calcul de POST /expliquer.

    Meme lecture et memes controles du fichier que `predire_contenu` (`preparer_mesures`), puis le MEME calcul de
    prediction que /predire (`inf.predire_au_cycle` ou `so.predire_sans_origine`) : il fournit les avertissements et la
    fiabilite identiques, et refuse de la meme facon une sortie non finie (422). Ensuite, origine connue : XGBoost et
    LightGBM par valeurs de Shapley des arbres, LSTM (ensemble de 5) et CNN 1D par gradients integres ; Random Forest et
    la reference naive repondent « pas de methode d'explication ». Sans origine : les deux modeles par
    `ex.decomposer_prediction_sans_origine`. Un modele explicable mais absent du deploiement le dit (raison sans chemin).

    Parameters
    ----------
    contenu : bytes ou str
        Le fichier (C-MAPSS brut ou CSV).
    sous_jeu : str, optionnel
        "FD001" a "FD004" ou "auto".
    origine_connue : bool, optionnel
        Vrai si le premier vol du moteur est connu.
    modele : str ou None, optionnel
        La cle d'un seul modele a expliquer (None : tous ceux du mode).
    nb_variables : int, optionnel
        Nombre de capteurs detailles.

    Returns
    -------
    dict
        La reponse (voir ReponseExplication).

    Raises
    ------
    src.inference.ErreurFichierMesures, RequeteInvalide
        Fichier invalide, sous-jeu ou modele inconnu, prediction non finie (message en francais).
    ModelesIndisponibles
        Aucun modele disponible pour ce mode et ce sous-jeu.
    """
    # 1. le mode et la liste des modeles qu'on peut demander dans ce mode
    mode = MODE_SANS_ORIGINE
    cles = list(so.MODELES_SANS_ORIGINE)
    if origine_connue:
        mode = MODE_ORIGINE_CONNUE
        cles = list(CLES_EXPLIQUEES_ORIGINE)
    try:
        # 2. un modele demande doit etre connu ; les mesures sont lues et validees comme pour /predire
        if modele is not None and modele not in cles:
            raise RequeteInvalide(f"Modèle inconnu pour ce mode : {modele!r} (attendu : {', '.join(cles)}).")
        utilise, raison, detecte, mesures = preparer_mesures(contenu, sous_jeu, origine_connue)
        if modele is not None:
            cles = [modele]
        cycle = int(mesures["time_cycles"].max())
        debut_total = time.perf_counter()
        modeles = []
        with VERROU_CALCUL:
            # 3. les modeles du mode (charges une seule fois, comme pour /predire)
            if origine_connue:
                charges = modeles_origine(utilise)
            else:
                charges = modeles_sans_origine(utilise)
            # 4. LA MEME prediction que /predire : avertissements et fiabilite identiques, et une sortie non finie
            #    refusee de la meme facon (422) AVANT toute explication
            if origine_connue:
                # sans filtre : exactement l'appel de /predire (memes modeles, meme ordre, donc memes messages) ;
                # avec un modele demande : seulement celui-la, s'il est charge
                presents = None
                if modele is not None:
                    presents = []
                    if modele in charges["modeles"]:
                        presents.append(modele)
                calcul = {}
                if presents is None or len(presents) > 0:
                    calcul = inf.predire_au_cycle(charges, mesures, cycle, modeles=presents)
            else:
                calcul = so.predire_sans_origine(mesures, utilise, charges)
            # 5. une explication par modele demande, chronometree
            for cle in cles:
                debut = time.perf_counter()
                resultat = expliquer_un_modele(mode, cle, charges, mesures, cycle)
                duree_ms = 1000.0 * (time.perf_counter() - debut)
                modeles.append(modele_explique(mode, cle, resultat, nb_variables, duree_ms))
    except (inf.ErreurFichierMesures, RequeteInvalide) as erreur:  # refus du client, journalise ; le reste remonte
        journal.enregistrer("entree_refusee", {"message": str(erreur), "source": "api", "mode": mode})
        raise

    # 6. la reponse : avertissements du fichier et du calcul de prediction (jamais perdus), fiabilite, statut
    avertissements = list(mesures.attrs.get("avertissements", []))
    for message in calcul.get("avertissements", []):
        avertissements.append(message)
    reponse = {}
    reponse["sous_jeu"] = utilise
    reponse["sous_jeu_detecte"] = bool(detecte)
    reponse["raison_sous_jeu"] = raison
    reponse["mode"] = mode
    reponse["cycle_final"] = cycle
    reponse["nb_variables"] = int(nb_variables)
    reponse["modeles"] = modeles
    reponse["avertissements"] = avertissements
    reponse["fiabilite"] = calcul.get("fiabilite")  # mode sans origine seulement
    reponse["temps_ms"] = round(1000.0 * (time.perf_counter() - debut_total), 1)
    reponse["statuts"] = [{
        "noms": "explication de la prédiction", "statut": STATUT_REEL,
        "source": "calculée à la demande par l'API à partir des seules mesures reçues (valeurs de Shapley des arbres ou gradients intégrés des réseaux)",
    }]
    return reponse


def lire_importance(sous_jeu):
    """
    Lit l'archive versionnee du classement global des variables d'un sous-jeu (docs/resultats/explicabilite/).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    dict
        {"modes": {mode: [ {cle, nom, methode, reference, nb_moteurs, lignes: [...]} ]}, "conditions": dict}.

    Raises
    ------
    ModelesIndisponibles
        Si l'archive manque, est illisible ou ne contient rien pour ce sous-jeu (message sans chemin de fichier).
    """
    try:
        # 1. les conditions de calcul de l'archive (commit, definitions, chiffres de l'age du moteur)
        with open(CHEMIN_CONDITIONS_EXPLICABILITE, encoding="utf-8") as fichier:
            conditions = json.load(fichier)
        modes = {}
        # 2. le classement : une ligne du CSV par (sous-jeu, mode, modele, capteur) ; on garde celles du sous-jeu demande
        with open(CHEMIN_IMPORTANCE, encoding="utf-8", newline="") as fichier:
            for ligne in csv.DictReader(fichier):
                if ligne["sous_jeu"] != sous_jeu:
                    continue
                mode = ligne["mode"]
                if mode not in modes:
                    modes[mode] = {}
                cle = ligne["modele"]
                # premiere ligne d'un modele : on cree son entete (methode, reference, nombre de moteurs decrits)
                if cle not in modes[mode]:
                    modes[mode][cle] = {"cle": cle, "nom": nom_du_modele(mode, cle), "methode": ligne["methode"],
                                        "reference": float(ligne["reference_cycles"]), "nb_moteurs": int(float(ligne["nb_moteurs"])),
                                        "lignes": []}
                # chaque ligne du CSV devient une ligne rangee du classement
                modes[mode][cle]["lignes"].append({
                    "rang": int(float(ligne["rang"])), "capteur": ligne["capteur"], "libelle": ligne["libelle"],
                    "importance": float(ligne["importance_cycles"]),
                    "contribution_moyenne": float(ligne["contribution_moyenne_cycles"]),
                    "part_moteurs_positifs": float(ligne["part_moteurs_positifs"]),
                })
    except (OSError, ValueError, KeyError, TypeError):  # archive absente, illisible ou d'un autre format
        raise ModelesIndisponibles("Classement global indisponible : l'archive docs/resultats/explicabilite/ est absente ou illisible.")
    if len(modes) == 0:
        raise ModelesIndisponibles(f"Classement global indisponible pour {sous_jeu} : l'archive ne contient rien pour ce sous-jeu.")
    # 3. le dictionnaire par modele devient une liste (l'ordre du CSV est garde : modeles puis rangs)
    sortie = {}
    for mode in modes:
        sortie[mode] = []
        for cle in modes[mode]:
            sortie[mode].append(modes[mode][cle])
    return {"modes": sortie, "conditions": conditions}


# ---------------------------------------------------------------------------------------------------
# Formats de l'API (documentes dans /docs)
# ---------------------------------------------------------------------------------------------------

class MesuresMoteur(BaseModel):
    """Les mesures d'UN moteur et le mode voulu : la partie commune des corps de /predire et de /expliquer."""

    sous_jeu: str = Field(
        SOUS_JEU_AUTO,
        description="« FD001 » à « FD004 », ou « auto » : le sous-jeu est détecté (FD003 ou FD004 : voir le champ raison_sous_jeu).",
    )
    origine_connue: bool = Field(
        False,
        description="Vrai si le premier vol du moteur est connu : les mesures partent alors du cycle 1 et les six modèles "
                    "de l'évaluation répondent. Faux (par défaut) : le suivi peut commencer à n'importe quel âge, les "
                    "modèles « sans origine » répondent.",
    )
    mesures: Optional[List[Annotated[List[float], Field(max_length=len(COLUMNS))]]] = Field(
        None, max_length=inf.NB_MAX_CYCLES_FICHIER, description="Une ligne par cycle, 26 nombres au format C-MAPSS : unit_number, time_cycles, op_setting_1 à 3, "
                          "sensor_1 à 21. À donner à la place de « texte ».",
    )
    texte: Optional[str] = Field(
        None, max_length=inf.TAILLE_MAX_FICHIER_OCTETS, description="Contenu d'un fichier C-MAPSS (espaces) ou CSV avec en-tête (26 colonnes). À donner à la place de « mesures ».",
    )


class Suivi(BaseModel):
    """Identification du moteur : l'appelant dit qui il est, l'API écrit alors dans la base (sans ce champ, rien n'est écrit)."""

    model_config = {"extra": "forbid"}  # un champ inconnu est refuse (422)

    origine: str = Field(description="« test_nasa » (moteur du jeu de test NASA), « fichier » (fichier d'un utilisateur) ou « flux_simule » (rejeu simulé).")
    reference: str = Field(description="Texte court de 1 à 80 caractères, sans caractère de contrôle (par exemple « FD001-49 »). Avec l'origine et le sous-jeu, il identifie le moteur.")


class DemandePrediction(MesuresMoteur):
    """Corps de POST /predire : les mesures d'UN moteur, en lignes de nombres ou en texte, le mode voulu et le seuil d'alerte."""

    seuil_alerte: Optional[float] = Field(
        None, gt=0, le=SEUIL_ALERTE_MAX, description="Seuil d'alerte en cycles : alerte si la RUL prédite est inférieure ou égale (30 par défaut).",
    )
    suivi: Optional[Suivi] = Field(
        None, description="Facultatif. Identifie le moteur : le moteur, ses lectures, les prédictions et les alertes sont alors enregistrés "
                          "(réponse : enregistre = true et id_moteur). Un cycle déjà enregistré avec d'autres valeurs est refusé (409).",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "sous_jeu": "FD001",
                "origine_connue": False,
                "mesures": EXEMPLE_MESURES,
                "seuil_alerte": 30,
            }]
        }
    }


class Intervalle(BaseModel):
    """Intervalle de RUL autour de la prediction d'un modele."""

    bas: float = Field(description="Borne basse, en cycles.")
    haut: float = Field(description="Borne haute, en cycles.")
    nature: str = Field(description="« calibre » : quantile des erreurs de validation croisée ; « dispersion » : enveloppe non calibrée des réseaux d'un ensemble.")
    niveau_vise: Optional[float] = Field(None, description="Part visée des vraies RUL dans l'intervalle (0,9 = 90 %) ; null pour une enveloppe non calibrée.")
    couverture_test: Optional[float] = Field(None, description="Part des moteurs de test dont la vraie RUL est dans l'intervalle (mesurée, publiée telle quelle) ; null si non mesurée.")


class ModelePredit(BaseModel):
    """La prediction d'un modele."""

    nom: str = Field(description="Nom affiché du modèle.")
    rul: float = Field(description="RUL prédite au dernier cycle reçu, en cycles (0 ou plus).")
    intervalle: Optional[Intervalle] = Field(None, description="Null pour les modèles qui n'en ont pas (référence naïve, CNN 1D) : voir message_intervalle.")
    alerte: bool = Field(description="Vrai si la RUL prédite est inférieure ou égale au seuil d'alerte.")


class Fiabilite(BaseModel):
    """Longueur du suivi du moteur : l'estimation sans origine est mesuree sur des suivis d'au moins nb_vols_min vols."""

    fiable: bool = Field(description="Faux si le fichier contient moins de nb_vols_min vols : estimation faite quand même, à ne pas croire.")
    nb_vols: int = Field(description="Nombre de vols observés dans le fichier.")
    nb_vols_min: int = Field(description="Nombre minimal de vols pour une estimation jugée fiable (src/sans_origine.py, NB_VOLS_MIN_FIABLE).")
    raison: str = Field(description="Phrase qui dit pourquoi, sans chemin de fichier.")


class ElementStatut(BaseModel):
    """Statut d'un groupe d'elements montres : reel, simule, preenregistre ou fourni par un tiers."""

    noms: str
    statut: str
    source: str


class MoteursTest(BaseModel):
    """Numeros des moteurs du jeu de test d'un sous-jeu."""

    sous_jeu: str
    moteurs: List[int] = Field(description="Les numéros de moteurs, triés : valeurs possibles de {numero} dans GET /moteurs-test/{sous_jeu}/{numero}.")
    statuts: List[ElementStatut]


class EcartPrediction(BaseModel):
    """Une prédiction déjà en base avec une autre valeur : la première est gardée, jamais remplacée."""

    modele: str = Field(description="Clé du modèle.")
    cycle: int
    rul_gardee: float = Field(description="RUL restée en base (première prédiction de ce cycle).")
    rul_calculee: float = Field(description="RUL calculée par cet appel, non enregistrée.")


class EcartAlerte(BaseModel):
    """Une alerte qui contredit la réponse : annoncée mais absente de la base, ou présente en base alors que l'appel n'en annonce pas."""

    modele: str
    cycle: int
    annoncee: bool = Field(description="Ce que dit « alerte » dans la réponse.")
    en_base: bool = Field(description="Ce qui est réellement en base.")


class BilanEnregistrement(BaseModel):
    """Ce que l'appel a changé en base, et ce qui y était déjà."""

    lectures_nouvelles: int
    predictions_nouvelles: int
    predictions_deja_presentes_identiques: int = Field(description="Déjà en base avec la même RUL (au millionième de cycle près).")
    predictions_deja_presentes_differentes: List[EcartPrediction] = Field(description="Déjà en base avec une autre RUL : la valeur gardée est donnée.")
    alertes_nouvelles: int
    alertes_deja_presentes: int
    alertes_contradictoires: List[EcartAlerte]


class ReponsePrediction(BaseModel):
    """Reponse de POST /predire et POST /predire/fichier."""

    sous_jeu: str = Field(description="Sous-jeu utilisé (celui des modèles).")
    sous_jeu_detecte: bool = Field(description="Vrai si « auto » a été demandé.")
    raison_sous_jeu: str = Field(description="Pourquoi ce sous-jeu.")
    mode: str = Field(description="« origine_connue » ou « sans_origine ».")
    nb_cycles_recus: int
    cycle_final: int = Field(description="Dernier numéro de cycle reçu : la RUL est prédite à ce cycle.")
    seuil_alerte: float
    modeles: Dict[str, ModelePredit] = Field(description="Une entrée par modèle disponible (clé du modèle).")
    nb_modeles_en_alerte: int
    message_intervalle: str = Field(description="Vide, ou pourquoi les arbres n'ont pas d'intervalle.")
    avertissements: List[str] = Field(description="Fichier et calcul, plus un avertissement par modèle indisponible (absent ou illisible).")
    fiabilite: Optional[Fiabilite] = Field(None, description="Mode sans origine : « fiable » est faux sous nb_vols_min vols observés. Null en mode origine connue.")
    temps_ms: float = Field(description="Durée du calcul des modèles, en millisecondes.")
    statuts: List[ElementStatut]
    enregistre: bool = Field(False, description="Vrai seulement si « suivi » était donné ET que tout ce que cette réponse annonce est en base. Faux sinon : rien écrit (pas de « suivi », base pleine ou en panne) ou une valeur différente est restée en base (voir « avertissements » et « enregistrement »).")
    id_moteur: Optional[int] = Field(None, description="Identifiant du moteur en base, quand quelque chose a été écrit : GET /historique/{id_moteur}. Null sinon.")
    enregistrement: Optional[BilanEnregistrement] = Field(None, description="Ce qui est réellement en base après l'appel. Null sans « suivi » ou si rien n'a pu être écrit.")


class ContributionCapteur(BaseModel):
    """Contribution d'un capteur (ou de l'age du moteur) a la RUL predite, en cycles."""

    capteur: str = Field(description="Identifiant du capteur (« sensor_11 ») ou « time_cycles » (l'age du moteur).")
    libelle: str = Field(description="Grandeur mesurée, en français.")
    contribution: float = Field(description="Cycles ajoutés (positif) ou retirés (négatif) à la RUL prédite par rapport à la référence.")
    sens: str = Field(description="« allonge » ou « raccourcit » la RUL prédite (« neutre » si la contribution est nulle).")


class ModeleExplique(BaseModel):
    """L'explication de la prediction d'un modele (ou son message « non disponible »)."""

    cle: str
    nom: str
    disponible: bool
    message: str = Field("", description="Vide si l'explication est disponible, sinon pourquoi elle ne l'est pas.")
    methode: Optional[str] = Field(None, description="« valeurs_de_shapley_arbres » ou « gradients_integres » (jamais appelés « SHAP » pour les réseaux).")
    nom_methode: Optional[str] = None
    reference: Optional[float] = Field(None, description="Point de départ de l'explication, en cycles : valeur de base (arbres) ou sortie du réseau pour le moteur neuf moyen.")
    reference_libelle: Optional[str] = Field(None, description="Ce qu'est exactement cette référence.")
    prediction_affichee: Optional[float] = Field(None, description="RUL prédite affichée, la même que POST /predire : chaque sortie négative est ramenée à 0 (pour un ensemble, chaque réseau l'est AVANT la moyenne, donc elle peut différer de prediction_modele même si leur moyenne est positive).")
    prediction_modele: Optional[float] = Field(None, description="Sortie brute du modèle (moyenne des sorties brutes pour un ensemble) : référence + somme de toutes les contributions = cette valeur (à l'écart de contrôle près).")
    sorties_reseaux: Optional[List[float]] = Field(None, description="Réseaux : la sortie brute de chaque réseau de l'ensemble, en cycles (avant le passage à 0 des sorties négatives).")
    nom_controle: Optional[str] = Field(None, description="« additivité » (arbres, exacte) ou « complétude » (réseaux, approchée).")
    ecart_controle: Optional[float] = Field(None, description="Écart de ce contrôle, en cycles.")
    contributions: List[ContributionCapteur] = Field(default_factory=list, description="Les nb_variables plus fortes contributions par capteur, en valeur absolue.")
    autres: Optional[float] = Field(None, description="Somme des contributions des autres capteurs : référence + contributions + autres = prediction_modele.")
    nb_pas: Optional[int] = Field(None, description="Réseaux : nombre de pas du chemin d'intégration.")
    nb_reseaux: Optional[int] = Field(None, description="Réseaux : nombre de réseaux de l'ensemble.")
    par_pas_de_fenetre: Optional[List[float]] = Field(None, description="Réseaux : contribution de chaque cycle de la fenêtre, du plus ancien au plus récent.")
    cycles_fenetre: Optional[List[int]] = Field(None, description="Réseaux : numéro de cycle de chaque pas de la fenêtre.")
    duree_ms: Optional[float] = Field(None, description="Durée du calcul de cette explication, en millisecondes.")


class ReponseExplication(BaseModel):
    """Reponse de POST /expliquer (avertissements et fiabilite identiques a ceux de POST /predire pour les memes mesures)."""

    sous_jeu: str
    sous_jeu_detecte: bool
    raison_sous_jeu: str
    mode: str
    cycle_final: int = Field(description="Dernier cycle reçu : l'explication décrit la prédiction à ce cycle.")
    nb_variables: int
    modeles: List[ModeleExplique]
    avertissements: List[str] = Field(description="Les mêmes que POST /predire : fichier, suivi court, régimes, cycles manquants.")
    fiabilite: Optional[Fiabilite] = Field(None, description="Mode sans origine : la même fiabilité que POST /predire (null en origine connue).")
    temps_ms: float = Field(description="Durée totale du calcul des explications, en millisecondes.")
    statuts: List[ElementStatut]


class DemandeExplication(MesuresMoteur):
    """Corps de POST /expliquer : les mesures d'UN moteur (comme /predire, sans seuil d'alerte), le modele voulu et le nombre de capteurs detailles."""

    modele: Optional[str] = Field(None, description="Clé d'UN modèle à expliquer (par défaut : tous ceux du mode). Origine connue : lstm, cnn1d, xgboost_phase3, lightgbm, random_forest, reference_naive. Sans origine : xgboost_sans_origine, lightgbm_sans_origine.")
    nb_variables: int = Field(NB_VARIABLES_DEFAUT, ge=3, le=20, description="Nombre de capteurs détaillés (de 3 à 20) ; les autres sont regroupés dans « autres ».")


class MoteurTest(BaseModel):
    """Mesures brutes d'un moteur du jeu de test, pour essayer l'API."""

    sous_jeu: str
    numero: int
    colonnes: List[str]
    nb_cycles: int
    mesures: List[List[float]] = Field(description="Une ligne par cycle, dans l'ordre de « colonnes » : directement utilisable comme « mesures » de POST /predire.")
    rul_vraie_dernier_cycle: float = Field(description="RUL vraie au dernier cycle renvoyé (fichier RUL du jeu de test), pour comparer à la prédiction.")
    rul_vraie_par_cycle: List[float] = Field(description="RUL vraie à chacun des cycles renvoyés (une valeur par ligne de « mesures », même règle que le dernier cycle : fichier RUL + cycles restants). Sert à révéler la vérité cycle par cycle.")
    statuts: List[ElementStatut]


# ---------------------------------------------------------------------------------------------------
# L'application FastAPI
# ---------------------------------------------------------------------------------------------------

DESCRIPTION_API = """
Estimer la **durée de vie restante (RUL)** d'un moteur d'avion à partir de ses mesures de vol (jeux NASA C-MAPSS).

**Deux modes.** *Origine connue* : le fichier commence au cycle 1 (premier vol connu), les six modèles de
l'évaluation (arbres, LSTM, CNN 1D) répondent. *Sans origine* (par défaut) : on ne sait pas quand le moteur a commencé
à voler ; les modèles sans origine ne lisent que les derniers cycles. C'est le mode à utiliser pour une donnée inconnue.

**Essayer.** `GET /moteurs-test/FD001/1` renvoie les mesures d'un moteur de test ; collez-les dans le champ « mesures »
de `POST /predire` (bouton « Try it out »). Les erreurs de fichier sont renvoyées en 422 avec le message en français.

Chaque appel est journalisé (une ligne par appel, plus une par modèle prédit). Les chiffres de test des modèles sont dans `GET /modeles`.
"""

TAGS = [
    {"name": "État", "description": "Santé du service et modèles disponibles."},
    {"name": "Prédiction", "description": "Estimer la RUL d'un moteur."},
    {"name": "Explication", "description": "Pourquoi un modèle prédit cette RUL : contributions des capteurs."},
    {"name": "Essai", "description": "Mesures d'un moteur de test pour essayer l'API."},
    {"name": "Historique", "description": "Moteurs enregistrés (champ « suivi » de POST /predire) : prédictions et alertes par cycle."},
    {"name": "Supervision", "description": "Journal et alertes du serveur (clé de supervision exigée hors local)."},
]

# rôles de sécurité (api/securite.py) : lecture et prédiction ouvertes par défaut, supervision protégée
CONSULTATION = [Depends(securite.exiger_consultation)]
SUPERVISION = [Depends(securite.exiger_supervision)]
NB_MAX_SUPERVISION = 500  # nombre maximal de lignes renvoyées par les routes de supervision

app = FastAPI(title="API Aero Predict", description=DESCRIPTION_API, version=VERSION_API, openapi_tags=TAGS)


@app.exception_handler(RequestValidationError)
async def refuser_requete_invalide(requete: Request, erreur: RequestValidationError):
    """Renvoie une requete mal formee (champ manquant, mauvais type) en 422 avec une phrase en francais."""
    morceaux = []
    for une in erreur.errors():
        champ = ""
        for partie in une.get("loc", [])[1:]:  # le premier element (body, query...) n'apprend rien au client
            if champ != "":
                champ = champ + "."
            champ = champ + str(partie)
        if champ == "":
            champ = "requête"
        morceaux.append(f"{champ} : {une.get('msg', 'valeur invalide')}")
    detail = "Requête invalide : " + " ; ".join(morceaux[:5]) + "."
    journal.enregistrer("entree_refusee", {"message": detail, "source": "api", "mode": "requete"})
    return JSONResponse(status_code=422, content={"detail": detail})


def estimer(contenu, sous_jeu, origine_connue, seuil_alerte, suivi=None):
    """
    Appelle `predire_contenu` et traduit ses exceptions en reponses HTTP : 422 (refus du client), 409 (lecture en conflit),
    503 (modeles absents), 500 (tout le reste).

    Parameters
    ----------
    contenu, sous_jeu, origine_connue, seuil_alerte, suivi :
        Voir `predire_contenu`.

    Returns
    -------
    dict
        La reponse de `predire_contenu`.

    Raises
    ------
    fastapi.HTTPException
        Avec un message en francais. Seuls les messages de nos refus (ErreurFichierMesures, RequeteInvalide,
        ConflitLecture) et de ModelesIndisponibles sont renvoyes ; une ValueError ou une RuntimeError venue d'une
        bibliotheque (torch, xgboost, pandas, sqlite...) ou d'un chemin du serveur est une panne : phrase generique,
        detail au journal.
    """
    try:
        return predire_contenu(contenu, sous_jeu, origine_connue, seuil_alerte, source="api", suivi=suivi)
    except (inf.ErreurFichierMesures, RequeteInvalide) as erreur:
        raise HTTPException(status_code=422, detail=str(erreur))
    except bd.ConflitLecture as erreur:
        journal.enregistrer("entree_refusee", {"message": str(erreur), "source": "api", "mode": "suivi"})
        raise HTTPException(status_code=409, detail=str(erreur))
    except ModelesIndisponibles as erreur:
        raise HTTPException(status_code=503, detail=str(erreur))
    except Exception as erreur:  # noqa: BLE001 : le client ne voit jamais l'exception, le journal la garde
        journal.enregistrer("erreur_serveur", {"message": f"{type(erreur).__name__} : {erreur}", "source": "api"})
        raise HTTPException(status_code=500, detail="Erreur interne du serveur : l'estimation a échoué (voir le journal du serveur).")


async def journaliser_appel(requete: Request, suite):
    """
    Journalise CHAQUE appel (type « appel_api » : methode, adresse sans la requete ni le corps, statut, duree), refuse (413)
    un corps annonce plus gros que TAILLE_CORPS_MAX_OCTETS avant de le lire, et transforme toute exception non rattrapee en
    reponse 500 generique (le detail va au journal) : cette reponse passe ainsi par le CORS, qui est exterieur a ce middleware.
    """
    debut = time.perf_counter()
    statut = 500
    # les fichiers de la page web (/interface/...) ne sont pas des appels de l'API : on ne les journalise pas
    # (sinon chaque ouverture de la page ajouterait une dizaine de lignes « appel_api » au journal)
    est_fichier_de_la_page = requete.url.path == "/interface" or requete.url.path.startswith("/interface/")
    try:
        longueur = requete.headers.get("content-length", "")
        if longueur.isdigit() and int(longueur) > TAILLE_CORPS_MAX_OCTETS:
            statut = 413
            return JSONResponse(status_code=413, content={
                "detail": f"Requête trop grosse (plus de {TAILLE_CORPS_MAX_OCTETS} octets) : un seul moteur attendu."})
        reponse = await suite(requete)
        statut = reponse.status_code
        return reponse
    except Exception as erreur:  # noqa: BLE001 : le client ne voit jamais l'exception, le journal la garde
        journal.enregistrer("erreur_serveur", {"message": f"{type(erreur).__name__} : {erreur}", "source": "api"})
        return JSONResponse(status_code=500, content={"detail": "Erreur interne du serveur (voir le journal du serveur)."})
    finally:  # le statut reste 500 si une exception est passee
        if not est_fichier_de_la_page:
            journal.enregistrer("appel_api", {"methode": requete.method, "adresse": requete.url.path, "statut": statut,
                                              "duree_ms": round(1000.0 * (time.perf_counter() - debut), 2)})


def installer_middlewares(application, origines):
    """
    Pose les middlewares de l'API dans l'ordre voulu, DE L'EXTERIEUR VERS L'INTERIEUR : CORS, journal (avec le 413 et le 500),
    limiteur de debit, controle de la taille du corps (corps envoyes par morceaux compris), application.

    Le dernier middleware ajoute est le plus exterieur, donc on les ajoute a l'envers. Ainsi un 429 est journalise
    (« appel_api ») et garde ses en-tetes CORS, et une 500 non rattrapee aussi.

    Parameters
    ----------
    application : fastapi.FastAPI
        L'application.
    origines : list
        Les origines CORS autorisees (liste vide : pas de CORS).
    """
    application.add_middleware(securite.LimiteCorps, taille_max=TAILLE_CORPS_MAX_OCTETS)
    application.middleware("http")(securite.appliquer_limite)
    application.middleware("http")(journaliser_appel)
    securite.ajouter_cors(application, origines)


# Les origines CORS sont lues UNE FOIS ici, au demarrage : changer AERO_PREDICT_ORIGINES_CORS demande de redemarrer le service.
ORIGINES_CORS = securite.origines_configurees()
installer_middlewares(app, ORIGINES_CORS)


def journaliser_erreur_base_une_fois(texte):
    """
    Ecrit « erreur_serveur » au journal pour une base inaccessible, UNE seule fois par etat d'erreur (pas a chaque appel).

    Commun a /sante et a GET /historique : meme texte d'erreur = meme etat = une seule ligne.

    Parameters
    ----------
    texte : str
        Le message d'erreur (« base inaccessible : <type> : <detail> »).
    """
    if ETAT_SANTE_BASE["erreur"] != texte:
        ETAT_SANTE_BASE["erreur"] = texte
        journal.enregistrer("erreur_serveur", {"message": texte, "source": "api"})


def bloc_base():
    """
    Etat de la base pour /sante, SANS jamais la creer ni l'ecrire (lecture seule) : active ou non, nombre de moteurs, de predictions et d'alertes.

    Returns
    -------
    dict
        {"active": bool, "nb_moteurs", "nb_predictions", "nb_alertes", "remarque"}. Fichier absent : « active » vrai,
        compteurs a 0 et remarque « pas encore creee » (elle le sera au premier appel avec « suivi »). Base inaccessible
        (corrompue, verrouillee) : « active » faux, remarque sans chemin ; l'evenement « erreur_serveur » n'est ecrit
        au journal qu'UNE fois par etat d'erreur (pas a chaque appel de /sante). En production (Azure), la remarque
        previent que la base vit dans le conteneur et est videe a son redemarrage.
    """
    bloc = {"active": True, "nb_moteurs": 0, "nb_predictions": 0, "nb_alertes": 0, "remarque": ""}
    if not os.path.exists(bd.chemin_base()):
        bloc["remarque"] = "pas encore créée (elle le sera au premier appel avec « suivi »)."
        ETAT_SANTE_BASE["erreur"] = None
    else:
        try:
            nombres = bd.compter_lecture_seule()
            bloc["nb_moteurs"] = nombres["nb_moteurs"]
            bloc["nb_predictions"] = nombres["nb_predictions"]
            bloc["nb_alertes"] = nombres["nb_alertes"]
            ETAT_SANTE_BASE["erreur"] = None
        except (sqlite3.Error, OSError) as erreur:  # disque, fichier corrompu ou verrouille
            bloc["active"] = False
            bloc["remarque"] = "base inaccessible (détail dans le journal du serveur) ; les prédictions avec « suivi » ne seront pas enregistrées."
            texte = f"base inaccessible : {type(erreur).__name__} : {erreur}"
            journaliser_erreur_base_une_fois(texte)
    if securite.environnement() == "production":
        if bloc["remarque"] != "":
            bloc["remarque"] = bloc["remarque"] + " "
        bloc["remarque"] = bloc["remarque"] + REMARQUE_BASE_PRODUCTION
    return bloc


@app.get("/sante", tags=["État"], summary="État du service")
def sante():
    """
    Dit si le service repond, quel commit tourne et quels modeles existent, par mode et par sous-jeu.

    Le statut est « degrade » si un mode n'a aucun modele OU si un fichier de modele present est illisible (il est alors
    liste dans « illisibles », sans chemin, avec sa raison). Le premier appel lit les modeles (quelques secondes).
    """
    disponibles = modeles_disponibles()
    nb_origine = 0
    nb_sans = 0
    for sous_jeu in SOUS_JEUX:
        nb_origine = nb_origine + len(disponibles[MODE_ORIGINE_CONNUE][sous_jeu])
        nb_sans = nb_sans + len(disponibles[MODE_SANS_ORIGINE][sous_jeu])
    # un fichier present peut etre illisible : on le sait seulement en le lisant (modeles gardes en memoire apres le 1er appel)
    illisibles = {MODE_ORIGINE_CONNUE: {}, MODE_SANS_ORIGINE: {}}
    remarques = []
    for mode in illisibles:
        for sous_jeu in SOUS_JEUX:
            if len(disponibles[mode][sous_jeu]) == 0:
                remarques.append(f"{sous_jeu} ({mode}) : aucun modèle disponible ; les prédictions de ce couple répondent 503.")
                continue  # rien a lire
            charges = charges_pour_sante(mode, sous_jeu)
            for cle in disponibles[mode][sous_jeu]:
                if cle in charges["indisponibles"]:
                    if sous_jeu not in illisibles[mode]:
                        illisibles[mode][sous_jeu] = {}
                    illisibles[mode][sous_jeu][cle] = raison_sans_chemin(charges["indisponibles"][cle])
                    remarques.append(f"{sous_jeu} ({mode}) : modèle {nom_du_modele(mode, cle)} présent mais illisible "
                                     f"({illisibles[mode][sous_jeu][cle]}) ; il manque dans les réponses.")
    for sous_jeu in SOUS_JEUX:  # un modele sans origine absent (le couple n'etant pas vide) est dit aussi
        absents_sans = []
        for cle in so.MODELES_SANS_ORIGINE:
            if cle not in disponibles[MODE_SANS_ORIGINE][sous_jeu]:
                absents_sans.append(nom_du_modele(MODE_SANS_ORIGINE, cle))
        if 0 < len(absents_sans) < len(so.MODELES_SANS_ORIGINE):
            remarques.append(f"{sous_jeu} ({MODE_SANS_ORIGINE}) : modèle absent ({', '.join(absents_sans)}) ; "
                             "il manque dans les réponses.")
    statut = "ok"
    if nb_origine == 0 or nb_sans == 0 or len(remarques) > 0:
        statut = "degrade"  # le service repond mais un mode n'a aucun modele, ou un modele present est illisible
    # dire ce qui manque, SANS changer le statut : l'image versionne XGBoost, LightGBM et la reference naive, mais pas le
    # Random Forest (241 Mo, hors depot et hors image) ; le mode origine connue sert alors les modeles restants
    for sous_jeu in SOUS_JEUX:
        absents = []
        for cle in inf.MODELES_ARBRES:
            if cle not in disponibles[MODE_ORIGINE_CONNUE][sous_jeu]:
                absents.append(cle)
        if len(absents) > 0:
            restants = []
            illisibles_du_couple = illisibles[MODE_ORIGINE_CONNUE].get(sous_jeu, {})
            for cle in disponibles[MODE_ORIGINE_CONNUE][sous_jeu]:
                if cle in illisibles_du_couple:  # present mais illisible : il ne sert pas, on ne le dit pas utilise
                    continue
                restants.append(cle)
            suite = "le mode origine connue n'a aucun modèle."
            if len(restants) > 0:
                suite = f"le mode origine connue utilise les modèles présents ({', '.join(restants)})."
            if absents == ["random_forest"]:
                remarques.append(f"{sous_jeu} : le Random Forest « origine connue » est absent de ce déploiement "
                                 f"(241 Mo pour les quatre sous-jeux, non versionné) ; {suite}")
            else:
                remarques.append(f"{sous_jeu} : modèles à arbres « origine connue » absents de ce déploiement "
                                 f"({', '.join(absents)}) ; {suite}")
    return {"statut": statut, "commit": version_commit(), "version_api": VERSION_API, "modeles": disponibles,
            "illisibles": illisibles, "remarques": remarques, "securite": securite.bloc_securite(ORIGINES_CORS),
            "base": bloc_base()}


@app.get("/modeles", tags=["État"], summary="Modèles disponibles et chiffres de test", dependencies=CONSULTATION)
def liste_modeles():
    """
    Liste, par mode et par sous-jeu, les modeles disponibles et leurs chiffres de test (RMSE et score NASA).

    Les chiffres sont lus dans les fichiers versionnes docs/resultats/incertitude/ (mode origine connue, test officiel
    complet, suivi depuis le cycle 1) et docs/resultats/sans_origine/ (mode sans origine, quand ce fichier existe). Un
    chiffre absent vaut null.
    """
    disponibles = modeles_disponibles()
    chiffres = {MODE_ORIGINE_CONNUE: chiffres_origine_connue(), MODE_SANS_ORIGINE: chiffres_sans_origine()}
    reponse = {}
    for mode in disponibles:
        reponse[mode] = {}
        for sous_jeu in SOUS_JEUX:
            liste = []
            for cle in disponibles[mode][sous_jeu]:
                ligne = {"cle": cle, "nom": cle, "disponible": True, "rmse_test": None, "score_nasa_test": None}
                if mode == MODE_ORIGINE_CONNUE:
                    ligne["nom"] = inf.nom_modele(cle)
                else:
                    ligne["nom"] = so.LIBELLES.get(cle, cle)
                un_chiffre = chiffres[mode].get(sous_jeu, {}).get(cle)
                if un_chiffre is not None:
                    ligne["rmse_test"] = un_chiffre["rmse"]
                    ligne["score_nasa_test"] = un_chiffre["score_nasa"]
                    if "rmse_par_k" in un_chiffre:
                        ligne["rmse_test_par_k"] = un_chiffre["rmse_par_k"]
                liste.append(ligne)
            reponse[mode][sous_jeu] = liste
    reponse["sources"] = {
        MODE_ORIGINE_CONNUE: "docs/resultats/incertitude/incertitude.json (test officiel, un moteur = un point, suivi depuis le cycle 1)",
        MODE_SANS_ORIGINE: "docs/resultats/sans_origine/test_resume.csv (RMSE à K = 0 ; rmse_test_par_k : suivi qui commence K cycles plus tard, "
                           "sur les seuls moteurs assez longs (n) : comparer avec rmse_k0_memes_moteurs, pas avec le RMSE à K = 0 de tous les moteurs)",
    }
    return reponse


# « /predict » : le nom de l'exigence EX-20 (rapport de prototypage), garde comme alias de « /predire », hors documentation
@app.post("/predict", response_model=ReponsePrediction, include_in_schema=False,
          dependencies=CONSULTATION)
@app.post("/predire", response_model=ReponsePrediction, tags=["Prédiction"],
          summary="Estimer la RUL d'un moteur (JSON)", dependencies=CONSULTATION,
          responses={409: {"description": "« suivi » donné et un cycle déjà enregistré pour ce moteur arrive avec d'autres valeurs : rien n'est écrit."},
                     422: {"description": "Mesures invalides : le message dit quoi corriger."},
                     503: {"description": "Aucun modèle disponible pour ce sous-jeu et ce mode."}})
def predire(demande: DemandePrediction):
    """
    Estime la RUL d'un moteur a partir de ses mesures, envoyees dans « mesures » (lignes de 26 nombres) ou « texte ».

    Le fichier est valide par les memes regles que dans l'application (plages d'entrainement, un seul moteur, nombres
    finis, au plus 1000 cycles). En mode sans origine, les numeros de cycle n'ont pas a partir de 1.

    Avec le champ facultatif « suivi » (origine et reference du moteur), le moteur, ses lectures, les predictions et les
    alertes sont aussi enregistres (reponse : enregistre = true, id_moteur ; historique : GET /historique/{id_moteur}).
    Sans « suivi », rien n'est ecrit.
    """
    if demande.mesures is None and demande.texte is None:
        raise HTTPException(status_code=422, detail="Fournir « mesures » (lignes de 26 nombres) ou « texte » (contenu d'un fichier).")
    if demande.mesures is not None and demande.texte is not None:
        raise HTTPException(status_code=422, detail="Fournir « mesures » ou « texte », pas les deux.")
    contenu = demande.texte
    if contenu is None:
        contenu = mesures_en_texte(demande.mesures)
    suivi = None
    if demande.suivi is not None:
        suivi = {"origine": demande.suivi.origine, "reference": demande.suivi.reference}
    return estimer(contenu, demande.sous_jeu, demande.origine_connue, demande.seuil_alerte, suivi)


@app.post("/predire/fichier", response_model=ReponsePrediction, tags=["Prédiction"],
          summary="Estimer la RUL d'un moteur (fichier téléversé)", dependencies=CONSULTATION,
          responses={409: {"description": "Suivi donné et un cycle déjà enregistré pour ce moteur arrive avec d'autres valeurs : rien n'est écrit."},
                     422: {"description": "Fichier invalide : le message dit quoi corriger."},
                     503: {"description": "Aucun modèle disponible pour ce sous-jeu et ce mode."}})
def predire_fichier(
    fichier: UploadFile = File(..., description="Fichier C-MAPSS (.txt, espaces) ou CSV avec en-tête, un seul moteur."),
    sous_jeu: str = Form(SOUS_JEU_AUTO, description="« FD001 » à « FD004 » ou « auto »."),
    origine_connue: bool = Form(False, description="Vrai si le premier vol du moteur est connu (fichier à partir du cycle 1)."),
    seuil_alerte: Optional[float] = Form(None, gt=0, le=SEUIL_ALERTE_MAX, description="Seuil d'alerte en cycles (30 par défaut)."),
    suivi_origine: Optional[str] = Form(None, description="Facultatif, avec suivi_reference : « test_nasa », « fichier » ou « flux_simule » (le moteur est alors enregistré)."),
    suivi_reference: Optional[str] = Form(None, description="Facultatif, avec suivi_origine : texte de 1 à 80 caractères qui identifie le moteur."),
):
    """
    Meme estimation que POST /predire, avec un fichier televerse (multipart/form-data) :
    `curl -F "fichier=@moteur.txt" -F "sous_jeu=auto" -F "origine_connue=false" http://.../predire/fichier`.
    Avec `suivi_origine` et `suivi_reference` (les deux ou aucun), le moteur est enregistre comme avec « suivi » de /predire.
    """
    suivi = None
    if suivi_origine is not None or suivi_reference is not None:
        if suivi_origine is None or suivi_reference is None:
            raise HTTPException(status_code=422, detail="Suivi : donner suivi_origine ET suivi_reference (ou aucun des deux).")
        suivi = {"origine": suivi_origine, "reference": suivi_reference}
    contenu = fichier.file.read(inf.TAILLE_MAX_FICHIER_OCTETS + 1)  # un octet de plus : on voit le depassement sans tout lire
    if len(contenu) > inf.TAILLE_MAX_FICHIER_OCTETS:
        message = f"Fichier trop gros (plus de {inf.TAILLE_MAX_FICHIER_OCTETS} octets) : un seul moteur attendu."
        journal.enregistrer("entree_refusee", {"message": message, "source": "api", "mode": "fichier"})
        raise HTTPException(status_code=422, detail=message)
    return estimer(contenu, sous_jeu, origine_connue, seuil_alerte, suivi)


@app.post("/expliquer", response_model=ReponseExplication, tags=["Explication"],
          summary="Expliquer une prédiction : contributions des capteurs", dependencies=CONSULTATION,
          responses={422: {"description": "Mesures invalides, sous-jeu, modèle ou nb_variables inconnu : le message dit quoi corriger."},
                     503: {"description": "Aucun modèle disponible pour ce sous-jeu et ce mode."}})
def expliquer(demande: DemandeExplication):
    """
    Explique la prediction d'un moteur au dernier cycle recu (memes mesures et memes controles que POST /predire).

    Arbres : valeurs de Shapley natives (additivite exacte). Reseaux (LSTM, CNN 1D) : gradients integres, qui ne sont PAS
    des valeurs de Shapley (completude approchee). Chaque modele donne sa reference, ses contributions par capteur et
    « autres », telles que reference + contributions + autres = prediction_modele. Le calcul du LSTM prend quelques
    centaines de millisecondes : a demander a la demande, pas a chaque cycle.
    """
    if demande.mesures is None and demande.texte is None:
        raise HTTPException(status_code=422, detail="Fournir « mesures » (lignes de 26 nombres) ou « texte » (contenu d'un fichier).")
    if demande.mesures is not None and demande.texte is not None:
        raise HTTPException(status_code=422, detail="Fournir « mesures » ou « texte », pas les deux.")
    contenu = demande.texte
    if contenu is None:
        contenu = mesures_en_texte(demande.mesures)
    try:
        return expliquer_contenu(contenu, demande.sous_jeu, demande.origine_connue, demande.modele, demande.nb_variables)
    except (inf.ErreurFichierMesures, RequeteInvalide) as erreur:
        raise HTTPException(status_code=422, detail=str(erreur))
    except ModelesIndisponibles as erreur:
        raise HTTPException(status_code=503, detail=str(erreur))
    except Exception as erreur:  # noqa: BLE001 : le client ne voit jamais l'exception, le journal la garde
        journal.enregistrer("erreur_serveur", {"message": f"{type(erreur).__name__} : {erreur}", "source": "api"})
        raise HTTPException(status_code=500, detail="Erreur interne du serveur : l'explication a échoué (voir le journal du serveur).")


@app.get("/explicabilite/importance/{sous_jeu}", tags=["Explication"],
         summary="Classement global des variables (archive préenregistrée)", dependencies=CONSULTATION,
         responses={404: {"description": "Sous-jeu inconnu."}, 503: {"description": "Archive absente ou illisible."}})
def importance_globale(sous_jeu: str):
    """
    Classement global des capteurs d'un sous-jeu, lu dans l'archive versionnee docs/resultats/explicabilite/.

    Par (mode, modele) : methode, reference, nombre de moteurs de test decrits, et une liste rangee (capteur, libelle,
    importance = moyenne de |contribution| en cycles, contribution moyenne signee, part des moteurs ou elle est positive).
    Les references different selon la methode : les importances ne se comparent pas chiffre a chiffre.
    """
    # sous-jeu inconnu : 404 ; archive absente ou illisible : 503 avec un message clair
    if sous_jeu not in SOUS_JEUX:
        raise HTTPException(status_code=404, detail=f"Sous-jeu inconnu : {sous_jeu!r} (attendu : {', '.join(SOUS_JEUX)}).")
    try:
        archive = lire_importance(sous_jeu)
    except ModelesIndisponibles as erreur:
        raise HTTPException(status_code=503, detail=str(erreur))
    conditions = archive["conditions"]
    commit = str(conditions.get("commit", "inconnu"))[:7]
    # la reponse : le classement, les phrases de conditions.json sur les limites, et le statut « preenregistre » avec sa source
    return {
        "sous_jeu": sous_jeu,
        "definition_importance": str(conditions.get("definition_importance", "")),
        "modes": archive["modes"],
        "references_non_comparables": str(conditions.get("references_non_comparables", "")),
        "limite_age_du_moteur": str(conditions.get("limite_age_du_moteur", "")),
        "age_du_moteur": conditions.get("gradients_integres_par_sous_jeu", {}).get(sous_jeu, {}).get("age"),
        "statuts": [{"noms": "classement global des variables", "statut": STATUT_PREENREGISTRE,
                     "source": f"docs/resultats/explicabilite/importance_capteurs.csv, description de modèles déjà entraînés, calculée sur les moteurs de test, qui ne servent ici ni à choisir ni à régler (commit {commit} de conditions.json)"}],
    }


@app.get("/moteurs-test/{sous_jeu}", response_model=MoteursTest, tags=["Essai"],
         summary="Numéros des moteurs de test d'un sous-jeu", dependencies=CONSULTATION,
         responses={404: {"description": "Sous-jeu inconnu."}})
def liste_moteurs_test(sous_jeu: str):
    """
    Liste les numeros des moteurs du jeu de test d'un sous-jeu (de quoi remplir un menu dans l'interface web).

    Declaree avant `/moteurs-test/{sous_jeu}/{numero}` : les deux adresses n'ont pas le meme nombre de segments,
    aucune ne cache l'autre.
    """
    if sous_jeu not in SOUS_JEUX:
        raise HTTPException(status_code=404, detail=f"Sous-jeu inconnu : {sous_jeu!r} (attendu : {', '.join(SOUS_JEUX)}).")
    reponse = {}
    reponse["sous_jeu"] = sous_jeu
    reponse["moteurs"] = inf.lister_moteurs_test(sous_jeu)
    reponse["statuts"] = [{"noms": "numéros de moteurs", "statut": STATUT_PREENREGISTRE,
                           "source": f"jeu de test NASA C-MAPSS (data/test_{sous_jeu}.txt), lu dans un fichier"}]
    return reponse


@app.get("/moteurs-test/{sous_jeu}/{numero}", response_model=MoteurTest, tags=["Essai"],
         summary="Mesures brutes d'un moteur de test", dependencies=CONSULTATION,
         responses={404: {"description": "Moteur ou sous-jeu inconnu."}})
def moteur_test(
    sous_jeu: str,
    numero: int,
    cycle_debut: int = Query(1, ge=1, description="Premier cycle renvoyé (par exemple 100 : un suivi qui commence en cours de vie)."),
    cycle_fin: Optional[int] = Query(None, ge=1, description="Dernier cycle renvoyé (par défaut : le dernier du moteur)."),
):
    """
    Renvoie les mesures brutes d'un moteur du jeu de test, avec la RUL vraie au dernier cycle renvoye.

    Utile pour essayer l'API : le resultat se colle dans « mesures » de POST /predire. `cycle_debut` simule un suivi
    qui commence en cours de vie (mode sans origine).
    """
    if sous_jeu not in SOUS_JEUX:
        raise HTTPException(status_code=404, detail=f"Sous-jeu inconnu : {sous_jeu!r} (attendu : {', '.join(SOUS_JEUX)}).")
    try:
        moteur = inf.mesures_moteur_test(sous_jeu, numero)
    except ValueError as erreur:
        raise HTTPException(status_code=404, detail=str(erreur))
    mesures = moteur["mesures"]
    verite = inf.verite_moteur(mesures, moteur["rul_finale"])
    garde = mesures["time_cycles"] >= cycle_debut
    if cycle_fin is not None:
        garde = garde & (mesures["time_cycles"] <= cycle_fin)
    selection = mesures[garde]
    if len(selection) == 0:
        fin_texte = "la fin du moteur"
        if cycle_fin is not None:
            fin_texte = f"le cycle {cycle_fin}"
        raise HTTPException(status_code=422, detail=f"Aucun cycle entre le cycle {cycle_debut} et {fin_texte} : le moteur a {moteur['nb_cycles']} cycles.")
    dernier_cycle = int(selection["time_cycles"].iloc[-1])
    rul_vraie = float(verite[verite["time_cycles"] == dernier_cycle]["rul_vraie"].iloc[0])
    lignes = selection[COLUMNS].to_numpy(dtype=float).tolist()
    reponse = {}
    reponse["sous_jeu"] = sous_jeu
    reponse["numero"] = int(numero)
    reponse["colonnes"] = list(COLUMNS)
    reponse["nb_cycles"] = int(len(selection))
    reponse["mesures"] = lignes
    reponse["rul_vraie_dernier_cycle"] = rul_vraie
    # une RUL vraie par cycle renvoye : la page revele la verite cycle par cycle sans recoder la regle de `verite_moteur`
    vraie_par_numero = {}
    for _indice, ligne_verite in verite.iterrows():
        vraie_par_numero[int(ligne_verite["time_cycles"])] = float(ligne_verite["rul_vraie"])
    par_cycle = []
    for numero_cycle in selection["time_cycles"]:
        par_cycle.append(vraie_par_numero[int(numero_cycle)])
    reponse["rul_vraie_par_cycle"] = par_cycle
    reponse["statuts"] = [{"noms": "mesures et RUL vraie", "statut": STATUT_PREENREGISTRE,
                           "source": "jeu de test NASA C-MAPSS, lu dans un fichier : rien n'est simulé"}]
    return reponse


@app.get("/supervision/alertes", tags=["Supervision"], summary="Dernières alertes de la boîte de la GMAO simulée",
         dependencies=SUPERVISION,
         responses={401: {"description": "Clé de supervision absente ou incorrecte."},
                    503: {"description": "Clé de supervision non configurée (hors environnement local)."}})
def supervision_alertes(n: int = Query(50, ge=1, le=NB_MAX_SUPERVISION, description="Nombre d'alertes voulues (les plus récentes).")):
    """
    Renvoie les n dernières alertes de la boîte de réception de la GMAO simulée (alertes_gmao.jsonl), de la plus ancienne à la plus récente.

    Le fichier est écrit par le serveur ; la GMAO elle-même est simulée (aucun système de maintenance réel ne reçoit ces alertes).
    """
    alertes = journal.lire_derniers(n, journal.chemin_boite_gmao())
    statuts = [{"noms": "alertes de la boîte de la GMAO", "statut": STATUT_SIMULE,
                "source": "fichier alertes_gmao.jsonl du serveur : pas de vraie GMAO"}]
    return {"n": n, "nb": len(alertes), "alertes": alertes, "statuts": statuts}


@app.get("/supervision/journal", tags=["Supervision"], summary="Derniers événements du journal du serveur",
         dependencies=SUPERVISION,
         responses={401: {"description": "Clé de supervision absente ou incorrecte."},
                    503: {"description": "Clé de supervision non configurée (hors environnement local)."}})
def supervision_journal(n: int = Query(50, ge=1, le=NB_MAX_SUPERVISION, description="Nombre d'événements voulus (les plus récents).")):
    """
    Renvoie les n derniers événements du journal du serveur (appels, prédictions, alertes, refus), du plus ancien au plus récent.

    Le journal ne contient ni clé d'API ni adresse IP de client.
    """
    evenements = journal.lire_derniers(n)
    statuts = [{"noms": "journal d'événements", "statut": STATUT_REEL,
                "source": "fichier evenements.jsonl écrit par le serveur à chaque appel"}]
    return {"n": n, "nb": len(evenements), "evenements": evenements, "statuts": statuts}


def statut_des_mesures(origine):
    """
    Statut des mesures d'un moteur enregistre : l'origine est DECLAREE par l'appelant, l'API ne peut pas la verifier.

    Parameters
    ----------
    origine : str
        « test_nasa », « flux_simule » ou « fichier » (valeur donnee par l'appelant dans « suivi »).

    Returns
    -------
    dict
        Un element de statut (noms, statut, source) : toujours « fourni par un tiers » sauf le rejeu declare simule.
    """
    if origine == "test_nasa":
        return {"noms": "mesures du moteur", "statut": STATUT_TIERS,
                "source": "fourni par un tiers : origine déclarée par l'appelant (jeu de test NASA)"}
    if origine == "flux_simule":
        return {"noms": "mesures du moteur", "statut": STATUT_SIMULE,
                "source": "rejeu déclaré simulé par l'appelant : aucun avion réel n'envoie de données"}
    return {"noms": "mesures du moteur", "statut": STATUT_TIERS,
            "source": "fichier ou données envoyés par l'appelant : l'équipe ne les a pas produits"}


@app.get("/historique", tags=["Historique"], summary="Liste des moteurs enregistrés", dependencies=CONSULTATION)
def liste_historique(
    limite: int = Query(20, ge=1, le=100, description="Nombre maximal de moteurs renvoyés (les plus récemment actifs d'abord)."),
    decalage: int = Query(0, ge=0, le=1000000, description="Nombre de moteurs sautés (les plus récents d'abord) : page suivante = décalage + limite."),
):
    """
    Liste les moteurs enregistres en base (champ « suivi » de POST /predire), le plus recemment actif d'abord.

    Chaque moteur reprend les champs de « moteur » de GET /historique/{id_moteur} et ajoute « nb_lectures »,
    « nb_predictions », « nb_alertes », « dernier_cycle » (plus grand cycle predit, null sans prediction) et
    « derniere_activite ». Lecture seule : cette route ne cree jamais la base. Base absente : liste vide ; base
    inaccessible : liste vide et « base.active » faux (jamais d'erreur 500). Aucune lecture brute n'est renvoyee.
    """
    moteurs = []
    nb_total = 0
    try:
        moteurs, nb_total = bd.lister_moteurs(limite, decalage)
    except (sqlite3.Error, OSError) as erreur:  # base corrompue ou verrouillee : liste vide, bloc « base » le dit
        # meme texte et meme deduplication que /sante : ouvrir l'onglet Historique dix fois n'ajoute qu'une ligne au journal
        journaliser_erreur_base_une_fois(f"base inaccessible : {type(erreur).__name__} : {erreur}")
    statuts = [
        {"noms": "prédictions et alertes enregistrées", "statut": STATUT_REEL,
         "source": "enregistrées par l'API à chaque appel avec « suivi » (base SQLite du serveur)"},
    ]
    # les mesures : un element par origine presente dans la page, donne par statut_des_mesures (comme le detail d'un moteur) ;
    # sans moteur, l'entree generique
    origines = []
    for moteur in moteurs:
        if moteur["origine"] not in origines:
            origines.append(moteur["origine"])
    if len(origines) == 0:
        statuts.append({"noms": "mesures des moteurs", "statut": STATUT_TIERS,
                        "source": "fournies par les appelants : origine déclarée par eux (jeu de test NASA, fichier ou rejeu simulé)"})
    for origine in origines:
        # meme regle que GET /historique/{id_moteur} : l'origine est declaree par l'appelant, l'API ne peut pas la verifier
        element = statut_des_mesures(origine)
        element["noms"] = "mesures des moteurs (" + origine + ")"
        statuts.append(element)
    statuts.append({"noms": "transmission des alertes à la GMAO", "statut": STATUT_SIMULE,
                    "source": "fichier alertes_gmao.jsonl du serveur, pas de vraie GMAO"})
    return {"moteurs": moteurs, "nb_total": nb_total, "base": bloc_base(), "statuts": statuts}


@app.get("/historique/{id_moteur}", tags=["Historique"], summary="Historique d'un moteur enregistré", dependencies=CONSULTATION,
         responses={404: {"description": "Moteur inconnu."}, 503: {"description": "Base inaccessible."}})
def historique(
    id_moteur: int = Path(ge=1, le=ID_MAX, description="Identifiant du moteur (champ « id_moteur » de la réponse de /predire)."),
    limite: int = Query(bd.LIMITE_PAGE_DEFAUT, ge=1, le=bd.LIMITE_PAGE_MAX, description="Nombre maximal de CYCLES renvoyés (tous les modèles de ces cycles)."),
    depuis_cycle: int = Query(1, ge=1, le=CYCLE_MAX, description="Premier cycle renvoyé (inclus) ; pour la page suivante, prendre « cycle_suivant »."),
):
    """
    Renvoie un moteur enregistre (champ « suivi » de POST /predire) : ses informations, son nombre de lectures, ses
    predictions par cycle et par modele (avec le modele precis : mode, empreinte des fichiers, commit) et ses alertes.

    Les lectures brutes ne sont pas renvoyees ici : elles sont reservees au role supervision (GET /supervision/lectures/{id_moteur}).
    Les predictions sont celles qui ont ete calculees et enregistrees par l'API, a partir des seules lectures du cycle et avant
    (« premier_cycle_utilise » donne le premier cycle de la fenetre de chaque prediction). Reponse paginee par `limite` cycles :
    « cycle_suivant » est le `depuis_cycle` de la page d'apres (null a la derniere), « nb_predictions_total » et
    « nb_cycles_total » donnent la taille de l'historique entier.
    """
    try:
        contenu = bd.lire_historique(id_moteur, limite, depuis_cycle)
    except (sqlite3.Error, OSError) as erreur:  # base corrompue ou verrouillee : 503 sans chemin, comme GET /historique le dit en liste
        journaliser_erreur_base_une_fois(f"base inaccessible : {type(erreur).__name__} : {erreur}")
        raise HTTPException(status_code=503, detail="Base inaccessible (détail dans le journal du serveur).")
    if contenu is None:
        raise HTTPException(status_code=404, detail=f"Moteur inconnu : {id_moteur} (aucun moteur enregistré sous cet identifiant).")
    contenu["statuts"] = [
        {"noms": "prédictions et alertes enregistrées", "statut": STATUT_REEL,
         "source": "enregistrées par l'API à chaque appel avec « suivi » (base SQLite du serveur)"},
        statut_des_mesures(contenu["moteur"]["origine"]),
        {"noms": "transmission des alertes à la GMAO", "statut": STATUT_SIMULE,
         "source": "fichier alertes_gmao.jsonl du serveur, pas de vraie GMAO"},
    ]
    return contenu


@app.get("/supervision/lectures/{id_moteur}", tags=["Supervision"], summary="Lectures brutes d'un moteur enregistré",
         dependencies=SUPERVISION,
         responses={401: {"description": "Clé de supervision absente ou incorrecte."},
                    404: {"description": "Moteur inconnu."},
                    503: {"description": "Clé de supervision non configurée (hors environnement local)."}})
def supervision_lectures(
    id_moteur: int = Path(ge=1, le=ID_MAX, description="Identifiant du moteur."),
    limite: int = Query(bd.LIMITE_PAGE_DEFAUT, ge=1, le=NB_MAX_SUPERVISION, description="Nombre maximal de lectures renvoyées."),
    depuis_cycle: int = Query(1, ge=1, le=CYCLE_MAX, description="Premier cycle renvoyé (inclus) ; pour la page suivante, prendre « cycle_suivant »."),
):
    """
    Renvoie les lectures brutes (3 reglages et 21 capteurs de chaque cycle) d'un moteur enregistre, par cycle croissant.

    Reservee au role supervision : le contenu brut envoye par les appelants n'est pas public, contrairement aux predictions.
    Reponse paginee : « nb_total » est le nombre de lectures du moteur, « cycle_suivant » le `depuis_cycle` de la page d'apres.
    """
    contenu = bd.lire_lectures(id_moteur, limite, depuis_cycle)
    if contenu is None:
        raise HTTPException(status_code=404, detail=f"Moteur inconnu : {id_moteur} (aucun moteur enregistré sous cet identifiant).")
    contenu["nb"] = len(contenu["lectures"])  # lectures de cette page ; le total est « nb_total »
    contenu["statuts"] = [statut_des_mesures(contenu["moteur"]["origine"])]
    return contenu


# ---------------------------------------------------------------------------------------------------
# Interface web de demonstration (fichiers statiques de api/interface/, aucune ressource externe)
# ---------------------------------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def accueil():
    """Envoie la racine du site vers l'interface web (hors documentation OpenAPI)."""
    return RedirectResponse(url="/interface/")


# Windows lit parfois « text/plain » pour .js dans son registre : le navigateur refuserait alors les modules ES.
# On impose le type avant de monter les fichiers.
mimetypes.add_type("text/javascript", ".js")

# Les fichiers de deploiement Vercel ne servent pas dans la demonstration locale : ils ne sont pas servis (404).
FICHIERS_DEPLOIEMENT_NON_SERVIS = ["construire_config_vercel.sh", "vercel.json"]


class FichiersInterface(StaticFiles):
    """Fichiers statiques de l'interface, sauf ceux qui ne servent qu'au deploiement sur Vercel (voir FICHIERS_DEPLOIEMENT_NON_SERVIS)."""

    async def get_response(self, path, scope):
        """Refuse (404) un fichier de deploiement ; sert tous les autres comme StaticFiles."""
        if path in FICHIERS_DEPLOIEMENT_NON_SERVIS:
            raise HTTPException(status_code=404)
        return await super().get_response(path, scope)


# html=True : « /interface/ » sert index.html. Monte en dernier : les adresses de l'API ci-dessus restent prioritaires.
app.mount("/interface", FichiersInterface(directory=DOSSIER_INTERFACE, html=True), name="interface")
