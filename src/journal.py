"""
Journal d'evenements : une trace lisible, en direct, des echanges entre les composants de l'application.

Pourquoi ce module ? Sans journal, rien ne prouve ce que l'application a fait pendant une demonstration. Ici,
chaque evenement important (chargement des modeles, prediction, alerte, entree refusee) est ecrit en UNE ligne
JSON dans sorties/journal/evenements.jsonl (module `logging` de la bibliotheque standard). Les alertes
declenchees sont aussi ajoutees a sorties/journal/alertes_gmao.jsonl : c'est la "boite de reception" de la
GMAO simulee (gestion de maintenance : le systeme qui recevrait les alertes), une ligne par alerte declenchee.

Un evenement = {"horodatage": ISO 8601, "type": ..., + les champs propres au type} (CHAMPS_OBLIGATOIRES).
Le dossier (sorties/journal, non versionne) est cree a la demande ; la variable d'environnement
AERO_PREDICT_DOSSIER_JOURNAL le redirige (meme principe que AERO_PREDICT_DOSSIER_PREDICTIONS, utile aux tests).

Regle d'or : le journal ne fait JAMAIS echouer une prediction. Si le dossier n'est pas inscriptible, un
avertissement est emis une seule fois puis on continue sans journal.

Interface : `enregistrer(type, champs, gmao=False)` et `enregistrer_alerte(...)` ecrivent, `lire_derniers(n)` relit les n derniers evenements.
"""

import collections
import datetime
import json
import logging
import logging.handlers
import os
import warnings

from src.alertes import classer_alerte
from src.config_modele import RACINE_DEPOT

# dossier par defaut du journal (sorties/ n'est pas versionne) et variable d'environnement qui le remplace
DOSSIER_JOURNAL = os.path.join(RACINE_DEPOT, "sorties", "journal")
VARIABLE_ENV_DOSSIER = "AERO_PREDICT_DOSSIER_JOURNAL"
NOM_EVENEMENTS = "evenements.jsonl"
NOM_BOITE_GMAO = "alertes_gmao.jsonl"

# les types d'evenements et leurs champs obligatoires (en plus de "horodatage" et "type")
CHAMPS_OBLIGATOIRES = {
    "chargement_modeles": ["sous_jeu", "modeles_charges", "modeles_indisponibles", "fichiers_artefacts", "duree_ms"],
    "prediction": ["sous_jeu", "moteur", "cycle", "modele", "rul_predite", "temps_modele_ms",
                   "temps_preparation_ms"],
    "alerte": ["sous_jeu", "moteur", "cycle", "modele", "rul_predite", "seuil", "statut"],
    "entree_refusee": ["message"],
}

# statut d'une alerte dont la vraie RUL n'est pas connue (fichier importe sans RUL)
STATUT_VERITE_INCONNUE = "vérité inconnue"

# un logger par fichier (cle : chemin) ; None si le fichier n'a pas pu etre ouvert (avertissement deja emis)
_loggers = {}


def dossier_journal():
    """
    Renvoie le dossier du journal : AERO_PREDICT_DOSSIER_JOURNAL s'il est defini et non vide, sinon sorties/journal.

    Returns
    -------
    str
        Le chemin absolu du dossier du journal.
    """
    valeur_env = os.environ.get(VARIABLE_ENV_DOSSIER, "")  # chaine vide si la variable n'existe pas
    if valeur_env.strip() != "":  # variable definie et non vide : elle l'emporte
        return os.path.abspath(valeur_env)
    return DOSSIER_JOURNAL


def chemin_evenements():
    """
    Renvoie le chemin du fichier du journal d'evenements (evenements.jsonl).

    Returns
    -------
    str
        Le chemin absolu du fichier.
    """
    return os.path.join(dossier_journal(), NOM_EVENEMENTS)


def chemin_boite_gmao():
    """
    Renvoie le chemin de la boite de reception de la GMAO simulee (alertes_gmao.jsonl).

    Returns
    -------
    str
        Le chemin absolu du fichier.
    """
    return os.path.join(dossier_journal(), NOM_BOITE_GMAO)


def logger_du_fichier(chemin):
    """
    Renvoie le logger qui ecrit dans ce fichier (cree au premier appel), ou None si le fichier est inscriptible nulle part.

    Parameters
    ----------
    chemin : str
        Le fichier .jsonl.

    Returns
    -------
    logging.Logger ou None
        None si le dossier n'a pas pu etre cree ou le fichier ouvert (un avertissement est alors emis, une fois).
    """
    if chemin in _loggers:  # deja ouvert (ou deja refuse : on n'avertit qu'une fois)
        return _loggers[chemin]
    logger = None
    try:
        os.makedirs(os.path.dirname(chemin), exist_ok=True)  # dossier cree a la demande
        logger = logging.getLogger("aero_predict.journal." + chemin)
        logger.setLevel(logging.INFO)
        logger.propagate = False  # rien dans la console ni dans le logger racine
        if len(logger.handlers) == 0:  # un seul gestionnaire par fichier (module recharge, deux sessions) : pas de doublon
            # WatchedFileHandler : rouvre le fichier s'il a ete supprime pendant que l'application tourne
            gestionnaire = logging.handlers.WatchedFileHandler(chemin, encoding="utf-8")
            gestionnaire.setFormatter(logging.Formatter("%(message)s"))  # le message EST la ligne JSON
            logger.addHandler(gestionnaire)
    except OSError as erreur:
        warnings.warn(f"Journal desactive : {chemin} n'est pas inscriptible ({erreur}).", RuntimeWarning)
        logger = None
    _loggers[chemin] = logger
    return logger


def enregistrer(type_evenement, champs, gmao=False):
    """
    Ecrit un evenement (une ligne JSON) dans le journal, et dans la boite de la GMAO si `gmao` est vrai.

    Ne leve jamais d'exception : un journal en panne ne doit pas faire echouer une prediction.

    Parameters
    ----------
    type_evenement : str
        Un des types de CHAMPS_OBLIGATOIRES.
    champs : dict
        Les champs propres au type (valeurs JSON : nombres, textes, listes, dictionnaires).
    gmao : bool, optionnel
        Vrai pour une alerte declenchee : la ligne est aussi ajoutee a alertes_gmao.jsonl.

    Returns
    -------
    None
    """
    try:
        evenement = {}
        evenement["horodatage"] = datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")
        evenement["type"] = type_evenement
        for cle in champs:
            evenement[cle] = champs[cle]
        ligne = json.dumps(evenement, ensure_ascii=False, default=str)  # default=str : jamais d'echec de serialisation
        fichiers = [chemin_evenements()]
        if gmao:
            fichiers.append(chemin_boite_gmao())
        for chemin in fichiers:
            logger = logger_du_fichier(chemin)
            if logger is not None:
                logger.info(ligne)
    except Exception as erreur:  # noqa: BLE001 : le journal ne doit jamais faire echouer l'appelant
        warnings.warn(f"Evenement non journalise : {erreur}", RuntimeWarning)


def enregistrer_alerte(sous_jeu, moteur, cycle, modele, rul_predite, rul_vraie, seuil):
    """
    Journalise l'alerte d'un modele a un cycle (journal + boite de la GMAO simulee) si la RUL predite <= seuil.

    Regle : l'appelant (page "Tester un moteur") l'appelle une seule fois par (moteur, cycle, modele), au moment
    ou la prediction est calculee, jamais a chaque rafraichissement de l'ecran. Le seuil est celui du curseur a ce
    moment : le changer ensuite ne rejoue pas les cycles deja calcules. Pas d'alerte : rien n'est ecrit.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    moteur : str ou int
        Le nom du moteur dans le journal.
    cycle : int
        Le cycle de la prediction.
    modele : str
        La cle du modele.
    rul_predite : float
        La RUL predite (en cycles).
    rul_vraie : float ou None
        La vraie RUL a ce cycle, None si elle est inconnue (statut STATUT_VERITE_INCONNUE).
    seuil : float
        Le seuil d'alerte (en cycles).

    Returns
    -------
    bool
        Vrai si une alerte a ete declenchee (et donc ecrite).
    """
    if float(rul_predite) > seuil:  # pas d'alerte
        return False
    statut = STATUT_VERITE_INCONNUE
    if rul_vraie is not None:
        alerte, statut = classer_alerte(rul_predite, rul_vraie, seuil)  # regle de src/alertes.py
    enregistrer("alerte", {
        "sous_jeu": sous_jeu,
        "moteur": moteur,
        "cycle": int(cycle),
        "modele": modele,
        "rul_predite": round(float(rul_predite), 2),
        "seuil": float(seuil),
        "statut": statut,
    }, gmao=True)
    return True


def lire_derniers(n=20, chemin=None):
    """
    Relit les n derniers evenements du journal, du plus ancien au plus recent.

    Parameters
    ----------
    n : int, optionnel
        Le nombre d'evenements voulus (20 par defaut).
    chemin : str ou None, optionnel
        Le fichier a lire (None : le journal d'evenements ; passer `chemin_boite_gmao()` pour la boite GMAO).

    Returns
    -------
    list de dict
        Les evenements ; liste vide si le fichier n'existe pas.
    """
    if chemin is None:
        chemin = chemin_evenements()
    if not os.path.exists(chemin):
        return []
    dernieres_lignes = collections.deque(maxlen=n)  # ne garde que les n dernieres lignes en memoire
    try:
        # errors="replace" : une ligne coupee au milieu d'un caractere accentue (ecriture en cours) ne leve rien
        with open(chemin, encoding="utf-8", errors="replace") as fichier:
            for ligne in fichier:
                dernieres_lignes.append(ligne)
    except OSError as erreur:  # fichier illisible : le journal ne doit pas faire echouer la page
        warnings.warn(f"Journal illisible : {chemin} ({erreur}).", RuntimeWarning)
        return []
    evenements = []
    for ligne in dernieres_lignes:
        try:
            evenements.append(json.loads(ligne))
        except ValueError:  # ligne vide ou a moitie ecrite (lecture pendant une ecriture) : ignoree
            continue
    return evenements
