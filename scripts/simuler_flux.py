"""
Flux simulé (exigence EX-22) : rejoue les cycles d'un moteur du jeu de test, à intervalle régulier, en appelant l'API.

Statut : le flux est SIMULÉ. Il rejoue un jeu de test déjà enregistré (NASA C-MAPSS) ; aucun avion réel n'envoie de
données. Le script le dit dans sa toute première ligne affichée.

Principe. Pour un moteur, à chaque cycle t (de --cycle-debut à la fin, par pas de --pas cycles, le dernier cycle du
suivi étant toujours envoyé), le script envoie à POST /predire les SEULES lignes des cycles début..t : le serveur ne voit
jamais le futur du moteur. Il note la réponse (RUL, alerte, intervalle de chaque modèle, fiabilité en mode sans origine,
et le dernier cycle et le nombre de cycles que le SERVEUR dit avoir reçus) et le temps de réponse HTTP mesuré côté client.

Règle EX-10 : le script ne lit AUCUN fichier du jeu de test. Les mesures viennent de l'API (GET /moteurs-test/{sous_jeu}/{numéro}),
qui lit son propre fichier ; la liste des moteurs (--tous) vient de GET /moteurs-test/{sous_jeu}.

Enregistrement. Chaque appel ajoute UNE ligne à un fichier JSON Lines (une ligne = un objet JSON) : horodatage, étape
(« prédiction » ou « lecture » des mesures), sous-jeu, moteur, cycle, mode, nombre de lignes envoyées, statut HTTP réel, temps
de réponse (ms), cycle_final et nb_cycles_recus renvoyés par l'API, id_moteur (identifiant en base), et par modèle : rul,
alerte, intervalle ; fiabilité (mode sans origine). Un fichier existant n'est jamais écrasé (option --ajouter pour y ajouter
des lignes). Ce fichier est la trace côté CLIENT.

Base de données (EX-21). Chaque envoi porte le champ « suivi » {origine : « flux_simule », référence : « <SOUS_JEU>-<numéro> »} :
l'API enregistre alors le moteur, ses lectures, ses prédictions et ses alertes dans sa base SQLite (src/base_donnees.py ;
rejouer le même moteur n'ajoute aucune ligne). À la fin, le script affiche l'identifiant en base de chaque moteur rejoué
(GET /historique/<id_moteur>). Sans --url, le service lancé en local écrit dans la base par défaut (sorties/base/aero_predict.sqlite3,
ou le fichier de la variable AERO_PREDICT_BASE) ; la remise à zéro est scripts/reinitialiser_base.py.

Usage :
    python scripts/simuler_flux.py --moteurs 1 2 --intervalle 0.2            # lance l'API en local, rejoue, l'arrête
    python scripts/simuler_flux.py --url http://localhost:7860 --tous --pas 10 # service déjà lancé, tous les moteurs
    python scripts/simuler_flux.py --mode sans_origine --cycle-debut 100 --max-cycles 20
Codes de sortie : 0 si tout a réussi ; 1 au moindre échec (lecture des mesures, prédiction, service injoignable, fichier
de sortie inutilisable : le message est affiché, jamais de trace brute) ; 130 si l'on interrompt par Ctrl+C (convention
« 128 + SIGINT » ; le fichier garde les appels déjà faits, le résumé est affiché quand il a un sens) ; 2 pour une erreur d'usage.
"""

import argparse
import datetime
import http.client
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(DOSSIER_SCRIPTS)
if DOSSIER_SCRIPTS not in sys.path:
    sys.path.insert(0, DOSSIER_SCRIPTS)  # pour "import verifier_api", quel que soit le dossier de lancement
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)  # pour "import src.base_donnees" (import paresseux : voir main)

import verifier_api as va  # noqa: E402  (après l'ajout du dossier des scripts au chemin d'import)

VARIABLE_ENV_CLE = "AERO_PREDICT_CLE_API"  # clé d'API lue ici si --cle n'est pas donnée
ENTETE_CLE = "X-API-Key"
INDEX_COLONNE_CYCLE = 1  # dans une ligne C-MAPSS : unit_number, time_cycles, ...
PHRASE_STATUT = "Flux SIMULÉ : rejeu d'un jeu de test enregistré, aucun avion réel."
SEUIL_MAX = 1000.0  # même borne que l'API (SEUIL_ALERTE_MAX)
CODES_QUI_ARRETENT_TOUT = [0, 401, 403, 429]  # service injoignable, clé refusée, limite atteinte : inutile de continuer avec un autre moteur
NB_ERREURS_DE_SUITE = 2  # une erreur identique répétée ce nombre de fois arrête le rejeu du moteur
CODE_INTERRUPTION = 130  # Ctrl+C : 128 + SIGINT
ATTENTE_429_MAX_S = 60.0  # attente maximale avant de réessayer après un 429
ATTENTE_429_DEFAUT_S = 5.0  # attente si la réponse 429 n'annonce pas de délai
ESSAIS_429_MAX = 3  # nombre maximal d'attentes (donc de nouveaux essais) après un 429, pour un même appel
dormir = time.sleep  # remplaçable par les tests : ils n'attendent pas vraiment
ETAPE_PREDICTION = "prédiction"
ORIGINE_SUIVI = "flux_simule"  # origine du moteur dans la base (champ « suivi » envoyé à l'API)
ETAPE_LECTURE = "lecture des mesures"


class ErreurLecture(RuntimeError):
    """La lecture des mesures d'un moteur (GET) a échoué ; garde le statut HTTP réel (0 : service injoignable)."""

    def __init__(self, message, code):
        """
        Mémorise le message et le statut HTTP.

        Parameters
        ----------
        message : str
            Le message affiché.
        code : int
            Le statut HTTP réel de la réponse (0 si le service est injoignable).
        """
        super().__init__(message)
        self.code = code


def afficher(texte):
    """Affiche une ligne et la vide aussitôt (le suivi reste lisible dans un tube ou un fichier de journal)."""
    print(texte, flush=True)


def seuil_valide(texte):
    """
    Convertit l'option --seuil et refuse ce que l'API refuserait (422) : zéro, négatif, supérieur à 1000, non numérique.

    Parameters
    ----------
    texte : str
        La valeur donnée en ligne de commande.

    Returns
    -------
    float
        Le seuil, strictement positif et au plus 1000.

    Raises
    ------
    argparse.ArgumentTypeError
        Si la valeur n'est pas dans ]0, 1000].
    """
    try:
        valeur = float(texte)
    except ValueError:
        raise argparse.ArgumentTypeError("« " + texte + " » n'est pas un nombre")
    if not (0.0 < valeur <= SEUIL_MAX):  # écrit ainsi, un NaN est refusé aussi
        raise argparse.ArgumentTypeError("le seuil doit être strictement positif et au plus " + format(SEUIL_MAX, "g") + " cycles")
    return valeur


def analyser_arguments(argv=None):
    """
    Lit les options de la ligne de commande.

    Parameters
    ----------
    argv : list, optional
        Les arguments (None : ceux de la ligne de commande).

    Returns
    -------
    argparse.Namespace
        Les options. Sans --moteurs ni --tous, le moteur 1 est rejoué.
    """
    analyseur = argparse.ArgumentParser(description="Rejoue les cycles d'un jeu de test en appelant l'API Aero Predict (flux simulé).")
    analyseur.add_argument("--url", default=None, help="adresse d'un service déjà lancé (sinon : lance l'API en local, puis l'arrête)")
    analyseur.add_argument("--sous-jeu", default="FD001", help="sous-jeu rejoué, FD001 à FD004 (défaut : FD001)")
    groupe = analyseur.add_mutually_exclusive_group()
    groupe.add_argument("--moteurs", type=int, nargs="+", default=None, help="numéros des moteurs à rejouer (défaut : 1)")
    groupe.add_argument("--tous", action="store_true", help="rejoue tous les moteurs du sous-jeu (GET /moteurs-test/{sous_jeu})")
    analyseur.add_argument("--intervalle", type=float, default=0.5, help="secondes entre deux envois (défaut : 0,5 ; 0 pour les tests)")
    analyseur.add_argument("--pas", type=int, default=1, help="cycles ajoutés entre deux envois (défaut : 1) ; le dernier cycle est toujours envoyé")
    analyseur.add_argument("--mode", choices=["origine_connue", "sans_origine"], default="sans_origine",
                           help="mode de l'API (défaut : sans_origine)")
    analyseur.add_argument("--cycle-debut", type=int, default=1,
                           help="sans origine : le suivi commence à ce cycle (défaut : 1) ; en origine connue, le suivi commence au cycle 1")
    analyseur.add_argument("--seuil", type=seuil_valide, default=None, help="seuil d'alerte en cycles, entre 0 (exclu) et 1000 (défaut : celui de l'API)")
    analyseur.add_argument("--cle", default=None, help="clé d'API envoyée dans l'en-tête X-API-Key (défaut : variable " + VARIABLE_ENV_CLE + ")")
    analyseur.add_argument("--sortie", default=None, help="fichier JSON Lines (défaut : sorties/flux/flux_<date>_<heure>.jsonl) ; refusé s'il existe déjà, sauf avec --ajouter")
    analyseur.add_argument("--ajouter", action="store_true", help="ajoute les lignes à la fin d'un fichier --sortie existant au lieu de refuser")
    analyseur.add_argument("--max-cycles", type=int, default=None, help="nombre maximal de cycles rejoués par moteur (essai court)")
    arguments = analyseur.parse_args(argv)

    # contrôles de cohérence : une erreur ici est une erreur d'usage (code 2, message de argparse)
    if arguments.pas < 1:
        analyseur.error("--pas doit valoir au moins 1")
    if arguments.cycle_debut < 1:
        analyseur.error("--cycle-debut doit valoir au moins 1")
    if arguments.intervalle < 0:
        analyseur.error("--intervalle ne peut pas être négatif")
    if arguments.max_cycles is not None and arguments.max_cycles < 1:
        analyseur.error("--max-cycles doit valoir au moins 1")
    if arguments.mode == "origine_connue" and arguments.cycle_debut != 1:
        analyseur.error("--cycle-debut n'a de sens qu'en mode sans_origine (en origine connue, le suivi commence au cycle 1)")
    if arguments.moteurs is None and not arguments.tous:
        arguments.moteurs = [1]
    return arguments


def entetes_de(arguments):
    """
    Construit les en-têtes HTTP à ajouter à chaque requête : la clé d'API si elle est donnée (option, sinon variable d'environnement).

    Parameters
    ----------
    arguments : argparse.Namespace
        Les options.

    Returns
    -------
    dict ou None
        {"X-API-Key": clé}, ou None s'il n'y a pas de clé.
    """
    cle = arguments.cle
    if cle is None:
        cle = os.environ.get(VARIABLE_ENV_CLE)
    if cle is None or cle == "":
        return None
    return {ENTETE_CLE: cle}


def chemin_sortie_par_defaut():
    """Renvoie sorties/flux/flux_<AAAA-MM-JJ_HHMMSS>.jsonl, dans le dépôt (dossier non versionné)."""
    horodatage = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    return os.path.join(RACINE, "sorties", "flux", "flux_" + horodatage + ".jsonl")


def verifier_sortie(chemin, ajouter):
    """
    Contrôle le fichier de sortie AVANT tout appel (et avant de lancer un serveur local) : ni dossier, ni fichier existant écrasé.

    Parameters
    ----------
    chemin : str
        Le fichier JSON Lines voulu.
    ajouter : bool
        Vrai si --ajouter est donné (un fichier existant est alors complété).

    Returns
    -------
    str ou None
        Le message d'échec, ou None si le fichier peut être écrit.
    """
    if os.path.isdir(chemin):
        return "--sortie désigne un dossier (" + chemin + ") : donner un nom de fichier."
    if os.path.exists(chemin) and not ajouter:
        return "Le fichier de sortie existe déjà (" + chemin + ") : il n'est jamais écrasé. Choisir un autre nom, ou --ajouter pour y ajouter des lignes."
    try:
        os.makedirs(os.path.dirname(os.path.abspath(chemin)), exist_ok=True)
    except OSError as erreur:
        return "Impossible de créer le dossier du fichier de sortie : " + str(erreur)
    return None


def message_erreur(texte):
    """
    Extrait le message d'une réponse d'erreur de l'API (champ « detail » du JSON), sinon le début du texte brut.

    Parameters
    ----------
    texte : str
        Corps de la réponse.

    Returns
    -------
    str
        Le message, sur 300 caractères au plus.
    """
    try:
        corps = json.loads(texte)
        detail = corps.get("detail", texte)
    except (ValueError, AttributeError):
        detail = texte
    return str(detail)[:300]


def decoder_json(texte):
    """
    Lit un texte JSON sans jamais lever d'exception.

    Parameters
    ----------
    texte : str
        Le corps d'une réponse 200.

    Returns
    -------
    tuple
        (objet, None) si le texte est du JSON ; (None, message) sinon.
    """
    try:
        return json.loads(texte), None
    except ValueError:
        return None, "réponse 200 qui n'est pas du JSON : " + texte[:100]


def appeler_sans_lever(appel, url, corps, entetes):
    """
    Appelle l'API ; une panne réseau ou une réponse HTTP mal formée est renvoyée comme un code 0, pas levée.

    Parameters
    ----------
    appel : callable
        Fonction (url, corps, entetes) -> (code HTTP, texte), comme `verifier_api.appeler`.
    url, corps, entetes : str, dict ou None, dict ou None
        La requête.

    Returns
    -------
    tuple
        (code HTTP ou 0 si le service est injoignable ou répond de travers, texte de la réponse ou de l'erreur).
    """
    try:
        return appel(url, corps, entetes)
    except (OSError, http.client.HTTPException, ValueError) as erreur:
        # OSError : service injoignable, délai dépassé, connexion coupée ; HTTPException : réponse HTTP mal formée ;
        # ValueError : adresse impossible (« exemple » sans http://)
        return 0, type(erreur).__name__ + " : " + str(erreur)


def delai_retry(texte):
    """
    Lit le délai d'attente annoncé par un 429 de l'API (champ « retry_apres_s » du corps, copie de l'en-tête Retry-After).

    Parameters
    ----------
    texte : str
        Corps de la réponse 429.

    Returns
    -------
    float
        Secondes à attendre : celles annoncées (au plus ATTENTE_429_MAX_S), ou ATTENTE_429_DEFAUT_S si le corps n'en annonce pas.
    """
    try:
        valeur = json.loads(texte).get("retry_apres_s")
    except (ValueError, AttributeError):
        return ATTENTE_429_DEFAUT_S
    if isinstance(valeur, bool) or not isinstance(valeur, (int, float)) or not math.isfinite(valeur) or valeur < 0:
        return ATTENTE_429_DEFAUT_S
    return min(float(valeur), ATTENTE_429_MAX_S)


def appeler_en_patientant(appel, url, corps, entetes):
    """
    Appelle l'API ; sur un 429 (limitation de débit), attend le délai annoncé puis réessaie, au plus ESSAIS_429_MAX fois.

    Parameters
    ----------
    appel, url, corps, entetes :
        Voir `appeler_sans_lever`.

    Returns
    -------
    tuple
        (code HTTP, texte, durée en ms du DERNIER essai seulement : l'attente n'entre pas dans la latence).
    """
    essais = 0
    while True:
        debut = time.perf_counter()
        code, texte = appeler_sans_lever(appel, url, corps, entetes)
        duree_ms = 1000.0 * (time.perf_counter() - debut)
        if code != 429 or essais >= ESSAIS_429_MAX:
            return code, texte, duree_ms
        attente = delai_retry(texte)
        afficher("429 (limite de débit) : attente de " + format(attente, ".0f") + " s avant de réessayer (" + str(essais + 1)
                 + "/" + str(ESSAIS_429_MAX) + ").")
        dormir(attente)
        essais = essais + 1


def lister_moteurs(appel, base, sous_jeu, entetes):
    """
    Demande à l'API la liste des moteurs du sous-jeu (GET /moteurs-test/{sous_jeu}, champ « moteurs »).

    Parameters
    ----------
    appel : callable
        Fonction d'appel HTTP (voir `appeler_sans_lever`).
    base : str
        Adresse de base du service.
    sous_jeu : str
        Sous-jeu, FD001 à FD004.
    entetes : dict ou None
        En-têtes HTTP supplémentaires.

    Returns
    -------
    list
        Les numéros de moteurs, dans l'ordre de l'API.

    Raises
    ------
    RuntimeError
        Si la route n'existe pas (404 : utiliser --moteurs), répond autre chose que 200, ou renvoie un corps inattendu.
    """
    code, texte, _ = appeler_en_patientant(appel, base + "/moteurs-test/" + sous_jeu, None, entetes)
    if code == 404:
        raise RuntimeError("Le service ne propose pas la liste des moteurs (GET /moteurs-test/" + sous_jeu
                           + " : 404, " + message_erreur(texte) + "). Utilisez --moteurs 1 2 3 à la place de --tous.")
    if code != 200:
        raise RuntimeError("GET /moteurs-test/" + sous_jeu + " : HTTP " + str(code) + " : " + message_erreur(texte))
    corps, probleme = decoder_json(texte)
    if probleme is not None:
        raise RuntimeError("GET /moteurs-test/" + sous_jeu + " : " + probleme)
    if not isinstance(corps, dict) or not isinstance(corps.get("moteurs"), list) or len(corps["moteurs"]) == 0:
        raise RuntimeError("GET /moteurs-test/" + sous_jeu + " : la réponse n'a pas de liste « moteurs » non vide.")
    return list(corps["moteurs"])


def cycle_numerique(valeur):
    """Dit si une valeur de la colonne des cycles est un nombre fini (ni texte, ni booléen, ni NaN)."""
    if isinstance(valeur, bool) or not isinstance(valeur, (int, float)):
        return False
    return math.isfinite(valeur)


def forme_reponse_invalide(reponse):
    """
    Contrôle la forme d'une réponse 200 de POST /predire.

    Parameters
    ----------
    reponse : dict
        La réponse décodée.

    Returns
    -------
    str ou None
        Le message qui dit ce qui cloche (par exemple un modèle qui n'est pas un objet), ou None si la forme est bonne.
    """
    modeles = reponse.get("modeles", {})
    if not isinstance(modeles, dict):
        return "« modeles » n'est pas un objet"
    for cle in modeles:
        if not isinstance(modeles[cle], dict):
            return "le modèle « " + str(cle) + " » n'est pas un objet"
    return None


def lire_mesures_moteur(appel, base, sous_jeu, numero, cycle_debut, entetes):
    """
    Demande à l'API les mesures brutes d'un moteur (GET /moteurs-test/{sous_jeu}/{numero}?cycle_debut=...).

    Parameters
    ----------
    appel : callable
        Fonction d'appel HTTP (voir `appeler_sans_lever`).
    base : str
        Adresse de base du service.
    sous_jeu : str
        Sous-jeu, FD001 à FD004.
    numero : int
        Numéro du moteur.
    cycle_debut : int
        Premier cycle renvoyé.
    entetes : dict ou None
        En-têtes HTTP supplémentaires.

    Returns
    -------
    list
        Les lignes de mesures (listes de 26 nombres), à partir de `cycle_debut`.

    Raises
    ------
    ErreurLecture
        Si l'API ne répond pas 200 (moteur inexistant, cycle de début trop grand...) ou renvoie un corps inutilisable :
        le message de l'API est repris et le statut HTTP réel est gardé.
    """
    url = base + "/moteurs-test/" + sous_jeu + "/" + str(numero) + "?cycle_debut=" + str(cycle_debut)
    debut_message = "moteur " + str(numero) + " de " + sous_jeu
    code, texte, _ = appeler_en_patientant(appel, url, None, entetes)
    if code != 200:
        raise ErreurLecture(debut_message + " : HTTP " + str(code) + " : " + message_erreur(texte), code)
    corps, probleme = decoder_json(texte)
    if probleme is not None:
        raise ErreurLecture(debut_message + " : " + probleme, code)
    mesures = None
    if isinstance(corps, dict):
        mesures = corps.get("mesures")
    valide = isinstance(mesures, list) and len(mesures) > 0
    if valide:
        for ligne in mesures:
            if not isinstance(ligne, list) or len(ligne) <= INDEX_COLONNE_CYCLE:
                valide = False
            elif not cycle_numerique(ligne[INDEX_COLONNE_CYCLE]):
                valide = False
    if not valide:
        raise ErreurLecture(debut_message + " : la réponse n'a pas de lignes de « mesures » exploitables.", code)
    return mesures


def construire_enregistrement(arguments, numero, cycle, nb_lignes, code, duree_ms, reponse, erreur, etape=ETAPE_PREDICTION):
    """
    Assemble la ligne JSON d'un appel (prédiction ou lecture des mesures).

    Parameters
    ----------
    arguments : argparse.Namespace
        Les options (sous-jeu et mode).
    numero, cycle, nb_lignes : int, int ou None, int ou None
        Moteur, cycle auquel la RUL est demandée, nombre de lignes envoyées (None pour une lecture qui a échoué : aucun cycle fictif).
    code : int
        Statut HTTP réel (0 : service injoignable).
    duree_ms : float ou None
        Temps de réponse HTTP mesuré côté client, en millisecondes (None : non mesuré).
    reponse : dict ou None
        La réponse JSON de l'API (None en cas d'échec).
    erreur : str ou None
        Le message d'erreur en cas d'échec.
    etape : str, optional
        « prédiction » (défaut) ou « lecture des mesures ».

    Returns
    -------
    dict
        L'enregistrement : horodatage, etape, sous_jeu, moteur, cycle, mode, nb_lignes, statut_http, temps_reponse_ms,
        cycle_final, nb_cycles_recus et id_moteur (renvoyés par l'API), modeles (rul, alerte, intervalle), fiabilite, erreur.
    """
    enregistrement = {}
    enregistrement["horodatage"] = datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")
    enregistrement["etape"] = etape
    enregistrement["sous_jeu"] = arguments.sous_jeu
    enregistrement["moteur"] = numero
    enregistrement["cycle"] = cycle
    enregistrement["mode"] = arguments.mode
    enregistrement["nb_lignes"] = nb_lignes
    enregistrement["statut_http"] = code
    if duree_ms is None:
        enregistrement["temps_reponse_ms"] = None
    else:
        enregistrement["temps_reponse_ms"] = round(duree_ms, 2)
    modeles = {}
    fiabilite = None
    cycle_final = None
    nb_cycles_recus = None
    id_moteur = None
    if reponse is not None:
        for cle in reponse.get("modeles", {}):
            un = reponse["modeles"][cle]
            modeles[cle] = {"rul": un.get("rul"), "alerte": un.get("alerte"), "intervalle": un.get("intervalle")}
        fiabilite = reponse.get("fiabilite")
        cycle_final = reponse.get("cycle_final")  # preuve côté serveur : ce que l'API dit avoir reçu
        nb_cycles_recus = reponse.get("nb_cycles_recus")
        id_moteur = reponse.get("id_moteur")  # identifiant du moteur dans la base de l'API (absent si rien n'a été enregistré)
    enregistrement["id_moteur"] = id_moteur
    enregistrement["cycle_final"] = cycle_final
    enregistrement["nb_cycles_recus"] = nb_cycles_recus
    enregistrement["modeles"] = modeles
    enregistrement["fiabilite"] = fiabilite
    enregistrement["erreur"] = erreur
    return enregistrement


def texte_fiabilite(fiabilite):
    """
    Dit si l'estimation sans origine est fiable, d'après le bloc « fiabilite » de l'API.

    Parameters
    ----------
    fiabilite : dict ou None
        Le champ « fiabilite » de la réponse (None en mode origine connue).

    Returns
    -------
    str
        « » (rien) sans fiabilité ; « fiable » ; ou « peu fiable (N vols sur M) » quand `fiable` est faux.
    """
    if not isinstance(fiabilite, dict):
        return ""
    if fiabilite.get("fiable"):
        return "fiable"
    return "peu fiable (" + str(fiabilite.get("nb_vols")) + " vols sur " + str(fiabilite.get("nb_vols_min")) + ")"


def ligne_affichee(enregistrement):
    """
    Construit la ligne affichée pour un appel : moteur, cycle, RUL de l'ensemble « lstm » s'il existe (sinon du premier modèle), alerte, fiabilité.

    Parameters
    ----------
    enregistrement : dict
        Un élément de `construire_enregistrement`.

    Returns
    -------
    str
        La ligne à afficher.
    """
    debut = "moteur " + str(enregistrement["moteur"]) + "  cycle " + str(enregistrement["cycle"])
    if enregistrement["erreur"] is not None:
        return debut + "  ÉCHEC HTTP " + str(enregistrement["statut_http"]) + " : " + enregistrement["erreur"]
    modeles = enregistrement["modeles"]
    cles = list(modeles.keys())
    if len(cles) == 0:
        return debut + "  aucun modèle dans la réponse"
    cle = cles[0]
    if "lstm" in modeles:
        cle = "lstm"
    rul = modeles[cle]["rul"]
    texte_rul = "indisponible"
    if isinstance(rul, (int, float)):
        texte_rul = format(rul, ".1f")
    texte_alerte = "non"
    if modeles[cle]["alerte"]:
        texte_alerte = "OUI"
    ligne = debut + "  RUL " + cle + " " + texte_rul + "  alerte " + texte_alerte
    fiabilite = texte_fiabilite(enregistrement["fiabilite"])
    if fiabilite != "":
        ligne = ligne + "  " + fiabilite
    return ligne


def positions_a_envoyer(nb_a_rejouer, pas):
    """
    Liste les positions (nombre de lignes envoyées) d'un rejeu : 1, 1 + pas, 1 + 2 pas... et TOUJOURS la dernière.

    Parameters
    ----------
    nb_a_rejouer : int
        Nombre de cycles du suivi (au moins 1).
    pas : int
        Cycles ajoutés entre deux envois.

    Returns
    -------
    list
        Les positions, par exemple [1, 11, 21, 31, 41, 49] pour 49 cycles et un pas de 10.
    """
    positions = []
    position = 1
    while position <= nb_a_rejouer:
        positions.append(position)
        position = position + pas
    if positions[-1] != nb_a_rejouer:
        positions.append(nb_a_rejouer)
    return positions


def ecrire_ligne(fichier, enregistrement):
    """Écrit un enregistrement en une ligne JSON et vide le tampon : un Ctrl+C ne perd aucun appel déjà fait."""
    fichier.write(json.dumps(enregistrement, ensure_ascii=False) + "\n")
    fichier.flush()


def rejouer_moteur(appel, base, arguments, numero, fichier, enregistrements, entetes):
    """
    Rejoue un moteur : à chaque position, envoie les lignes début..t à POST /predire, affiche et enregistre la réponse.

    Une même erreur HTTP répétée NB_ERREURS_DE_SUITE fois de suite (par exemple un 422 dû à un seuil refusé, un 401 ou un
    429) arrête le rejeu du moteur : inutile d'envoyer des centaines de requêtes vouées à l'échec.

    Parameters
    ----------
    appel : callable
        Fonction d'appel HTTP (voir `appeler_sans_lever`).
    base : str
        Adresse de base du service.
    arguments : argparse.Namespace
        Les options.
    numero : int
        Numéro du moteur.
    fichier : file
        Fichier JSON Lines ouvert en écriture.
    enregistrements : list
        Liste à laquelle chaque enregistrement est ajouté (pour le résumé final).
    entetes : dict ou None
        En-têtes HTTP supplémentaires.

    Returns
    -------
    str
        « » si le rejeu est allé au bout, « moteur » s'il a été arrêté par des erreurs répétées propres à ce moteur,
        « tout » si l'erreur répétée (service injoignable, 401, 403, 429) condamne aussi les moteurs suivants.
    """
    try:
        lignes = lire_mesures_moteur(appel, base, arguments.sous_jeu, numero, arguments.cycle_debut, entetes)
    except ErreurLecture as erreur:
        # échec de lecture : on le garde avec son vrai statut HTTP et sans cycle fictif ; le code de sortie sera 1
        afficher("ÉCHEC " + str(erreur))
        enregistrement = construire_enregistrement(arguments, numero, None, None, erreur.code, None, None, str(erreur), ETAPE_LECTURE)
        enregistrements.append(enregistrement)
        ecrire_ligne(fichier, enregistrement)
        if erreur.code in CODES_QUI_ARRETENT_TOUT:
            return "tout"
        return "moteur"

    nb_a_rejouer = len(lignes)
    if arguments.max_cycles is not None and arguments.max_cycles < nb_a_rejouer:
        nb_a_rejouer = arguments.max_cycles
    positions = positions_a_envoyer(nb_a_rejouer, arguments.pas)

    dernier_code_en_erreur = None
    nb_de_suite = 0
    premier = True
    for indice in range(len(positions)):
        position = positions[indice]
        envoyees = lignes[:position]
        cycle = int(envoyees[-1][INDEX_COLONNE_CYCLE])
        corps = {"sous_jeu": arguments.sous_jeu, "origine_connue": arguments.mode == "origine_connue", "mesures": envoyees,
                 "suivi": {"origine": ORIGINE_SUIVI, "reference": arguments.sous_jeu + "-" + str(numero)}}
        if arguments.seuil is not None:
            corps["seuil_alerte"] = arguments.seuil

        code, texte, duree_ms = appeler_en_patientant(appel, base + "/predire", corps, entetes)

        reponse = None
        erreur = None
        if code == 200:
            reponse, erreur = decoder_json(texte)
            if erreur is None and not isinstance(reponse, dict):
                reponse = None
                erreur = "réponse 200 inattendue (un objet JSON est attendu)"
            if erreur is None:
                probleme_forme = forme_reponse_invalide(reponse)
                if probleme_forme is not None:
                    reponse = None
                    erreur = "réponse 200 de forme inattendue : " + probleme_forme
        else:
            erreur = message_erreur(texte)
        enregistrement = construire_enregistrement(arguments, numero, cycle, len(envoyees), code, duree_ms, reponse, erreur)
        enregistrement["premier_appel_du_moteur"] = premier  # ce premier appel peut charger les modèles : à part dans les latences
        premier = False
        enregistrements.append(enregistrement)
        ecrire_ligne(fichier, enregistrement)
        afficher(ligne_affichee(enregistrement))

        if erreur is not None:
            if code == dernier_code_en_erreur:
                nb_de_suite = nb_de_suite + 1
            else:
                dernier_code_en_erreur = code
                nb_de_suite = 1
            if nb_de_suite >= NB_ERREURS_DE_SUITE:
                afficher("ARRÊT du moteur " + str(numero) + " : la même erreur (HTTP " + str(code) + ") s'est répétée "
                         + str(nb_de_suite) + " fois de suite.")
                if code in CODES_QUI_ARRETENT_TOUT:
                    return "tout"
                return "moteur"
        else:
            dernier_code_en_erreur = None
            nb_de_suite = 0

        if indice < len(positions) - 1 and arguments.intervalle > 0:
            time.sleep(arguments.intervalle)
    return ""


def resumer(enregistrements):
    """
    Calcule le résumé final, en séparant les lectures de mesures et les prédictions.

    Les latences ne comptent que les prédictions réussies, SANS le premier appel de chaque moteur (il peut déclencher le
    chargement des modèles côté serveur et fausserait le 95e centile) ; ces premiers appels sont résumés à part.

    Parameters
    ----------
    enregistrements : list
        Les enregistrements de `construire_enregistrement`.

    Returns
    -------
    dict
        "nb_predictions", "nb_erreurs_predictions", "nb_lectures_en_echec", "nb_alertes" (prédictions de modèle en alerte),
        "mediane_ms" et "p95_ms" (hors premiers appels ; None sans appel réussi), "nb_latences", "nb_premiers_appels" et
        "premiers_mediane_ms" (None s'il n'y en a pas).
    """
    nb_predictions = 0
    nb_erreurs_predictions = 0
    nb_lectures_en_echec = 0
    nb_alertes = 0
    durees = []
    durees_premiers = []
    for enregistrement in enregistrements:
        if enregistrement.get("etape") == ETAPE_LECTURE:
            nb_lectures_en_echec = nb_lectures_en_echec + 1
            continue
        nb_predictions = nb_predictions + 1
        if enregistrement["erreur"] is not None:
            nb_erreurs_predictions = nb_erreurs_predictions + 1
            continue
        if enregistrement.get("premier_appel_du_moteur"):
            durees_premiers.append(enregistrement["temps_reponse_ms"])
        else:
            durees.append(enregistrement["temps_reponse_ms"])
        for cle in enregistrement["modeles"]:
            if enregistrement["modeles"][cle]["alerte"]:
                nb_alertes = nb_alertes + 1
    resume = {"nb_predictions": nb_predictions, "nb_erreurs_predictions": nb_erreurs_predictions,
              "nb_lectures_en_echec": nb_lectures_en_echec, "nb_alertes": nb_alertes,
              "mediane_ms": None, "p95_ms": None, "nb_latences": len(durees),
              "nb_premiers_appels": len(durees_premiers), "premiers_mediane_ms": None}
    if len(durees) > 0:
        resume["mediane_ms"] = float(np.percentile(durees, 50))
        resume["p95_ms"] = float(np.percentile(durees, 95))
    if len(durees_premiers) > 0:
        resume["premiers_mediane_ms"] = float(np.percentile(durees_premiers, 50))
    return resume


def afficher_resume(resume):
    """Affiche le résumé de `resumer` : lectures et prédictions séparées, alertes, latences hors premiers appels puis premiers appels."""
    afficher("\nRésumé : " + str(resume["nb_predictions"]) + " prédiction(s) dont " + str(resume["nb_erreurs_predictions"])
             + " en erreur ; " + str(resume["nb_lectures_en_echec"]) + " lecture(s) de mesures en échec ; "
             + str(resume["nb_alertes"]) + " prédiction(s) de modèle en alerte.")
    if resume["mediane_ms"] is not None:
        afficher("Latence HTTP (hors premier appel de chaque moteur) : médiane " + format(resume["mediane_ms"], ".1f")
                 + " ms, 95e centile " + format(resume["p95_ms"], ".1f") + " ms sur " + str(resume["nb_latences"]) + " appel(s).")
    if resume["premiers_mediane_ms"] is not None:
        afficher("Premier appel de chaque moteur (peut charger les modèles) : médiane " + format(resume["premiers_mediane_ms"], ".1f")
                 + " ms sur " + str(resume["nb_premiers_appels"]) + " appel(s).")


def identifiants_en_base(enregistrements):
    """
    Relève, pour chaque moteur rejoué, l'identifiant que l'API a donné en base (dernier identifiant reçu).

    Parameters
    ----------
    enregistrements : list
        Les enregistrements de `construire_enregistrement`.

    Returns
    -------
    dict
        numéro de moteur -> id_moteur (None si aucune réponse n'en contenait : moteur non enregistré).
    """
    identifiants = {}
    for enregistrement in enregistrements:
        numero = enregistrement["moteur"]
        if numero not in identifiants:
            identifiants[numero] = None
        if enregistrement.get("id_moteur") is not None:
            identifiants[numero] = enregistrement["id_moteur"]
    return identifiants


def afficher_identifiants(identifiants, sous_jeu):
    """Affiche l'identifiant en base de chaque moteur rejoué (ou dit qu'il n'a pas été enregistré)."""
    for numero in identifiants:
        if identifiants[numero] is None:
            afficher("Moteur " + sous_jeu + "-" + str(numero) + " : non enregistré en base (aucune réponse avec id_moteur).")
        else:
            afficher("Moteur " + sous_jeu + "-" + str(numero) + " : id_moteur " + str(identifiants[numero])
                     + " en base (GET /historique/" + str(identifiants[numero]) + ").")


def executer(arguments, base, appel, chemin_sortie):
    """
    Rejoue les moteurs demandés sur le service `base`, écrit le fichier JSON Lines et affiche le résumé.

    Parameters
    ----------
    arguments : argparse.Namespace
        Les options.
    base : str
        Adresse de base du service (sans « / » final).
    appel : callable
        Fonction d'appel HTTP (url, corps, entetes) -> (code, texte).
    chemin_sortie : str
        Fichier JSON Lines à écrire (déjà contrôlé par `verifier_sortie`).

    Returns
    -------
    int
        Le code de sortie : 0 si tout a réussi, 1 sinon (route absente, moteur inexistant, appel en échec, fichier de sortie
        inutilisable), 130 après un Ctrl+C.
    """
    entetes = entetes_de(arguments)
    try:
        if arguments.tous:
            numeros = lister_moteurs(appel, base, arguments.sous_jeu, entetes)
        else:
            numeros = list(arguments.moteurs)
    except RuntimeError as erreur:
        afficher("ÉCHEC " + str(erreur))
        return 1

    mode_ouverture = "x"  # création exclusive : jamais d'écrasement, même si le fichier apparaît entre le contrôle et l'ouverture
    if arguments.ajouter:
        mode_ouverture = "a"
    enregistrements = []
    interrompu = False
    try:
        fichier = open(chemin_sortie, mode_ouverture, encoding="utf-8")
    except OSError as erreur:
        afficher("ÉCHEC Impossible d'ouvrir le fichier de sortie : " + str(erreur))
        return 1
    with fichier:
        afficher("Sous-jeu " + arguments.sous_jeu + ", mode " + arguments.mode + ", " + str(len(numeros)) + " moteur(s), pas de "
                 + str(arguments.pas) + " cycle(s), intervalle " + str(arguments.intervalle) + " s. Enregistrement : " + chemin_sortie)
        try:
            for numero in numeros:
                suite = rejouer_moteur(appel, base, arguments, numero, fichier, enregistrements, entetes)
                if suite == "tout":
                    afficher("Rejeu arrêté : le même refus concernerait tous les moteurs suivants.")
                    break
        except KeyboardInterrupt:
            interrompu = True
            afficher("Interrompu (Ctrl+C) : le fichier contient les appels déjà faits.")

    resume = resumer(enregistrements)
    afficher_resume(resume)
    afficher_identifiants(identifiants_en_base(enregistrements), arguments.sous_jeu)
    if interrompu:
        return CODE_INTERRUPTION
    if resume["nb_erreurs_predictions"] > 0 or resume["nb_lectures_en_echec"] > 0 or resume["nb_predictions"] == 0:
        return 1
    return 0


def main(argv=None, appel=None):
    """
    Point d'entrée : analyse les options, lance l'API en local si --url est absent (et l'arrête à la fin, Ctrl+C compris), rejoue.

    Parameters
    ----------
    argv : list, optional
        Les arguments (None : ceux de la ligne de commande).
    appel : callable, optional
        Fonction d'appel HTTP (url, corps, entetes) -> (code, texte), pour les tests ; None : `verifier_api.appeler`.

    Returns
    -------
    int
        Le code de sortie (0 : tout a réussi ; 1 : échec ; 130 : Ctrl+C).
    """
    arguments = analyser_arguments(argv)
    afficher(PHRASE_STATUT)  # première ligne affichée, avant tout lancement de serveur
    if appel is None:
        appel = va.appeler
    chemin_sortie = arguments.sortie
    if chemin_sortie is None:
        chemin_sortie = chemin_sortie_par_defaut()
    probleme = verifier_sortie(chemin_sortie, arguments.ajouter)
    if probleme is not None:
        afficher("ÉCHEC " + probleme)
        return 1

    processus = None
    dossier = None
    try:
        if arguments.url is not None:
            base = arguments.url.rstrip("/")
        else:
            port = va.port_libre()
            dossier = tempfile.TemporaryDirectory()
            from src import base_donnees as bd  # import paresseux : il tire sklearn, xgboost et lightgbm (inutiles sans serveur local)
            # le service local écrit dans la base par défaut (celle de AERO_PREDICT_BASE si elle est définie), pas dans une base jetable
            processus = va.lancer_serveur_local(port, dossier.name, niveau_journal="warning",
                                                environnement_supplementaire={"AERO_PREDICT_BASE": bd.chemin_base()})
            base = "http://127.0.0.1:" + str(port)
            va.attendre_sante(base, processus)
        return executer(arguments, base, appel, chemin_sortie)
    except KeyboardInterrupt:
        afficher("Interrompu (Ctrl+C) avant la fin du démarrage ou pendant l'arrêt : aucun résumé.")
        return CODE_INTERRUPTION
    except (RuntimeError, OSError) as erreur:
        afficher("ÉCHEC " + str(erreur))  # OSError : par exemple le serveur local qui ne peut pas démarrer
        return 1
    finally:
        if processus is not None:
            processus.terminate()  # arrêt propre (SIGTERM), puis force si le serveur ne s'arrête pas
            try:
                processus.wait(timeout=15)
            except subprocess.TimeoutExpired:
                processus.kill()
        if dossier is not None:
            dossier.cleanup()


if __name__ == "__main__":
    sys.exit(main())
