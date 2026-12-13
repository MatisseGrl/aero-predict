"""
Sécurité de l'API Aero Predict : origines autorisées (CORS), limitation de débit, clés d'API.

Architecture visée : l'API tourne sur un hébergeur (Azure Container Apps) et l'interface web statique sur un autre
(Vercel). La LECTURE reste ouverte (prédire, modèles, moteurs de test), protégée par une limitation de débit ; une clé
ne protège que les actions sensibles (la supervision : journal et alertes). La clé n'est jamais dans le JavaScript de
l'interface publique. En local, tout reste ouvert par défaut (démonstration hors ligne).

Variables d'environnement (lues à CHAQUE requête, sauf AERO_PREDICT_ORIGINES_CORS) :
  AERO_PREDICT_ORIGINES_CORS      origines exactes séparées par des virgules ; vide ou absente : aucun en-tête CORS.
                                  Lue UNE FOIS, à la construction du middleware (au démarrage du serveur) : la changer
                                  demande de redémarrer le service.
  AERO_PREDICT_LIMITE_PAR_MINUTE  nombre d'appels par minute et par adresse du client ; 0 ou absente : désactivée.
  AERO_PREDICT_CLE_API            si définie (déploiement privé), les routes de lecture et de prédiction exigent cette
                                  clé (ou la clé de supervision) dans l'en-tête X-API-Key.
  AERO_PREDICT_CLE_SUPERVISION    si définie, les routes /supervision/... l'exigent ; sinon elles ne sont ouvertes
                                  qu'en local.
  AERO_PREDICT_ENVIRONNEMENT      « local » (défaut si absente) ou autre mot (« production »...).

Aucune clé et aucune adresse IP n'est écrite dans le journal ni renvoyée par /sante.
"""

import collections
import hmac
import ipaddress
import math
import os
import threading
import time
from typing import Optional

from fastapi import HTTPException, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from src import journal

VARIABLE_ORIGINES_CORS = "AERO_PREDICT_ORIGINES_CORS"
VARIABLE_LIMITE = "AERO_PREDICT_LIMITE_PAR_MINUTE"
VARIABLE_CLE_API = "AERO_PREDICT_CLE_API"
VARIABLE_CLE_SUPERVISION = "AERO_PREDICT_CLE_SUPERVISION"
VARIABLE_ENVIRONNEMENT = "AERO_PREDICT_ENVIRONNEMENT"
ENTETE_CLE = "X-API-Key"
ENVIRONNEMENT_LOCAL = "local"
FENETRE_S = 60.0  # la limite compte les appels des 60 dernières secondes
ADRESSES_MAX = 10000  # nombre maximal d'adresses suivies en mémoire (au-delà, les plus anciennes sont oubliées)

# adresses jamais limitées : la sonde de santé de l'hébergeur, la page d'accueil, l'interface et la documentation
CHEMINS_EXEMPTES = ["/sante", "/", "/docs", "/openapi.json", "/redoc"]
PREFIXE_INTERFACE = "/interface"
LONGUEUR_CLE_MIN = 16  # une clé de supervision plus courte compte comme non configurée (trop facile à deviner)
ADRESSE_INVALIDE = "adresse invalide"  # clé de comptage unique des adresses qui ne sont pas des adresses IP

# schéma de sécurité de la documentation : le bouton « Authorize » de /docs demande la clé
schema_cle = APIKeyHeader(name=ENTETE_CLE, auto_error=False, description="Clé d'API (voir le déploiement).")


# ---------------------------------------------------------------------------------------------------
# Lecture de la configuration
# ---------------------------------------------------------------------------------------------------

def lire_texte_env(nom):
    """
    Lit une variable d'environnement et renvoie son texte sans espaces autour ('' si elle est absente).

    Parameters
    ----------
    nom : str
        Nom de la variable.

    Returns
    -------
    str
        Le texte nettoyé.
    """
    return os.environ.get(nom, "").strip()


def limite_par_minute():
    """
    Lit AERO_PREDICT_LIMITE_PAR_MINUTE.

    Returns
    -------
    int
        Le nombre d'appels autorisés par minute et par adresse ; 0 si la variable est absente, vide, négative ou
        n'est pas un entier (limitation désactivée).
    """
    texte = lire_texte_env(VARIABLE_LIMITE)
    try:
        valeur = int(texte)
    except ValueError:
        return 0
    if valeur < 0:
        return 0
    return valeur


def environnement():
    """
    Lit AERO_PREDICT_ENVIRONNEMENT.

    Returns
    -------
    str
        Le mot en minuscules ; « local » si la variable est absente ou vide.
    """
    texte = lire_texte_env(VARIABLE_ENVIRONNEMENT).lower()
    if texte == "":
        return ENVIRONNEMENT_LOCAL
    return texte


def liste_origines(texte):
    """
    Découpe une liste d'origines séparées par des virgules.

    Parameters
    ----------
    texte : str
        Par exemple « https://a.vercel.app, https://b.fr ».

    Returns
    -------
    list
        Les origines, sans espaces ni barre finale ; les morceaux vides sont ignorés.
    """
    origines = []
    for morceau in texte.split(","):
        origine = morceau.strip().rstrip("/")
        if origine != "":
            origines.append(origine)
    return origines


def origines_configurees():
    """Renvoie la liste des origines CORS de AERO_PREDICT_ORIGINES_CORS (liste vide si la variable est vide ou absente)."""
    return liste_origines(lire_texte_env(VARIABLE_ORIGINES_CORS))


# ---------------------------------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------------------------------

def ajouter_cors(application, origines):
    """
    Ajoute le middleware CORS à l'application : origines exactes, méthodes GET/POST/OPTIONS, en-têtes Content-Type et X-API-Key, sans cookies.

    Parameters
    ----------
    application : fastapi.FastAPI
        L'application.
    origines : list
        Les origines autorisées (adresses exactes, jamais « * »). Liste vide : rien n'est ajouté, aucun en-tête CORS n'est émis.

    Returns
    -------
    bool
        Vrai si le middleware a été ajouté.
    """
    if len(origines) == 0:
        return False
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origines,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", ENTETE_CLE],
        expose_headers=["Retry-After"],  # sans cela, une page d'une autre origine ne peut pas lire le délai d'un 429
        allow_credentials=False,
    )
    return True


# ---------------------------------------------------------------------------------------------------
# Limitation de débit
# ---------------------------------------------------------------------------------------------------

class LimiteDebit:
    """
    Fenêtre glissante d'une minute par adresse de client, avec verrou, mémoire bornée et horloge injectable.

    shortcut: l'état est dans la mémoire du processus ; avec plusieurs répliques, chacune compte pour elle seule (limite
    effective = limite x répliques). À remplacer par un compteur partagé si l'on met plus d'une réplique.
    """

    def __init__(self, horloge=None, adresses_max=ADRESSES_MAX):
        """
        Prépare un limiteur vide.

        Parameters
        ----------
        horloge : callable, optionnel
            Fonction sans argument qui renvoie l'heure en secondes (défaut : time.monotonic) ; les tests y mettent une fausse horloge.
        adresses_max : int, optionnel
            Nombre maximal d'adresses suivies à la fois.
        """
        if horloge is None:
            horloge = time.monotonic
        self.horloge = horloge
        self.adresses_max = adresses_max
        self.appels = {}  # adresse -> file (deque) des instants des appels des 60 dernières secondes
        self.verrou = threading.Lock()

    def reinitialiser(self):
        """Oublie tous les appels comptés (utile aux tests)."""
        with self.verrou:
            self.appels = {}

    def verifier(self, adresse, limite):
        """
        Compte un appel de cette adresse, sauf s'il dépasse la limite.

        Parameters
        ----------
        adresse : str
            L'adresse du client.
        limite : int
            Appels autorisés par minute (strictement positif).

        Returns
        -------
        tuple
            (autorise, attente_s) : autorise est faux au-delà de la limite ; attente_s est le nombre de secondes avant
            que le plus ancien appel sorte de la fenêtre (0 si autorisé).
        """
        with self.verrou:
            maintenant = self.horloge()
            file_appels = self.appels.get(adresse)
            if file_appels is None:
                self.faire_de_la_place()
                file_appels = collections.deque()
                self.appels[adresse] = file_appels
            # on retire les appels sortis de la fenêtre glissante
            while len(file_appels) > 0 and maintenant - file_appels[0] >= FENETRE_S:
                file_appels.popleft()
            if len(file_appels) >= limite:
                attente = FENETRE_S - (maintenant - file_appels[0])
                return False, max(attente, 0.0)
            file_appels.append(maintenant)
            return True, 0.0

    def faire_de_la_place(self):
        """Quand trop d'adresses sont suivies : oublie celles dont la fenêtre est vide, puis, si besoin, les plus anciennes (le verrou est déjà pris)."""
        if len(self.appels) < self.adresses_max:
            return
        maintenant = self.horloge()
        a_oublier = []
        for adresse in self.appels:
            file_appels = self.appels[adresse]
            if len(file_appels) == 0 or maintenant - file_appels[-1] >= FENETRE_S:
                a_oublier.append(adresse)
        for adresse in a_oublier:
            del self.appels[adresse]
        while len(self.appels) >= self.adresses_max:
            plus_ancienne = next(iter(self.appels))  # les dictionnaires gardent l'ordre d'insertion
            del self.appels[plus_ancienne]


LIMITEUR = LimiteDebit()


def cle_de_comptage(adresse):
    """
    Choisit la clé de comptage d'un client : son adresse IP si elle est valide, sinon une clé unique partagée.

    Pourquoi : un client peut fabriquer son adresse (en-tête X-Forwarded-For) ; sans ce contrôle, des valeurs absurdes
    ou énormes contourneraient la limite (une clé par requête) et rempliraient la mémoire.

    Parameters
    ----------
    adresse : str ou None
        L'adresse que voit l'application.

    Returns
    -------
    str
        L'adresse IP normalisée, ou « adresse invalide » (une seule clé pour toutes les adresses invalides).
    """
    if adresse is None:
        return ADRESSE_INVALIDE
    try:
        return str(ipaddress.ip_address(adresse))
    except ValueError:
        return ADRESSE_INVALIDE


class CorpsTropGros(HTTPException):
    """Le corps de la requête dépasse la taille maximale : 413, levée dès que la limite est franchie en cours de lecture."""

    def __init__(self, taille_max):
        """Prépare le 413 avec son message en français."""
        super().__init__(status_code=413, detail=f"Requête trop grosse (plus de {taille_max} octets) : un seul moteur attendu.")


class LimiteCorps:
    """
    Middleware ASGI pur : compte les octets du corps À MESURE qu'ils arrivent et répond 413 dès que la limite est franchie.

    Contrairement à l'en-tête Content-Length, il couvre aussi les corps envoyés par morceaux (Transfer-Encoding: chunked) ;
    le corps n'est jamais lu en entier au-delà de la limite.
    """

    def __init__(self, application, taille_max):
        """
        Mémorise l'application enveloppée et la taille maximale.

        Parameters
        ----------
        application : callable
            L'application ASGI intérieure.
        taille_max : int
            Octets de corps autorisés.
        """
        self.application = application
        self.taille_max = taille_max

    async def __call__(self, scope, receive, send):
        """Laisse passer les requêtes non HTTP ; sinon surveille la lecture du corps et envoie un 413 si besoin."""
        if scope["type"] != "http":
            await self.application(scope, receive, send)
            return
        etat = {"recus": 0, "reponse_commencee": False}

        async def recevoir():
            """Relaie le message suivant du client en comptant les octets du corps ; lève CorpsTropGros au-delà de la limite."""
            message = await receive()
            if message["type"] == "http.request":
                etat["recus"] = etat["recus"] + len(message.get("body", b""))
                if etat["recus"] > self.taille_max:
                    raise CorpsTropGros(self.taille_max)
            return message

        async def envoyer(message):
            """Relaie la réponse en notant qu'elle a commencé (on ne peut plus la remplacer par un 413)."""
            if message["type"] == "http.response.start":
                etat["reponse_commencee"] = True
            await send(message)

        try:
            await self.application(scope, recevoir, envoyer)
        except CorpsTropGros as erreur:
            if etat["reponse_commencee"]:
                raise
            reponse = JSONResponse(status_code=413, content={"detail": erreur.detail})
            await reponse(scope, receive, send)


def chemin_exempte(chemin):
    """
    Dit si une adresse est exemptée de la limitation de débit.

    Parameters
    ----------
    chemin : str
        Le chemin de la requête (sans la partie après « ? »).

    Returns
    -------
    bool
        Vrai pour /sante, /, /docs, /openapi.json, /redoc et tout ce qui est sous /interface.
    """
    if chemin in CHEMINS_EXEMPTES:
        return True
    if chemin == PREFIXE_INTERFACE or chemin.startswith(PREFIXE_INTERFACE + "/"):
        return True
    return False


async def appliquer_limite(requete: Request, suite):
    """
    Middleware HTTP : refuse (429) l'appel qui dépasse AERO_PREDICT_LIMITE_PAR_MINUTE pour cette adresse de client.

    Derrière le proxy d'Azure, uvicorn remplace l'adresse du client par la vraie quand FORWARDED_ALLOW_IPS est défini
    (--proxy-headers) : `requete.client.host` est alors l'adresse de l'utilisateur, pas celle du proxy. L'adresse sert de
    clé de comptage en mémoire ; elle n'est ni journalisée ni renvoyée.

    Parameters
    ----------
    requete : starlette.requests.Request
        La requête.
    suite : callable
        Le reste de la chaîne.

    Returns
    -------
    starlette.responses.Response
        La réponse de la route, ou un 429 avec l'en-tête Retry-After et un message en français.
    """
    limite = limite_par_minute()
    if limite == 0 or chemin_exempte(requete.scope["path"]):  # le chemin brut de l'ASGI, sans racine ni requête
        return await suite(requete)
    adresse = cle_de_comptage(None)
    if requete.client is not None:
        adresse = cle_de_comptage(requete.client.host)
    autorise, attente = LIMITEUR.verifier(adresse, limite)
    if autorise:
        return await suite(requete)
    secondes = int(math.ceil(attente))
    if secondes < 1:
        secondes = 1
    message = f"Trop d'appels : la limite est de {limite} par minute. Réessayez dans {secondes} seconde(s)."
    # retry_apres_s répète Retry-After dans le corps : un client simple (scripts/simuler_flux.py) ne lit que le corps
    journal.enregistrer("entree_refusee", {"message": "Limite d'appels par minute dépassée.", "source": "api", "mode": "limite_debit"})
    return JSONResponse(status_code=429, content={"detail": message, "retry_apres_s": secondes}, headers={"Retry-After": str(secondes)})


# ---------------------------------------------------------------------------------------------------
# Clés d'API : rôles « consultation » et « supervision »
# ---------------------------------------------------------------------------------------------------

def cle_correspond(cle_recue, cle_attendue):
    """
    Compare deux clés en temps constant (hmac.compare_digest), sans lever d'exception sur les caractères non ASCII.

    Parameters
    ----------
    cle_recue : str ou None
        La clé de l'en-tête X-API-Key (None si l'en-tête est absent).
    cle_attendue : str
        La clé configurée (non vide).

    Returns
    -------
    bool
        Vrai si les deux clés sont identiques.
    """
    if cle_recue is None or cle_attendue == "":
        return False
    return hmac.compare_digest(cle_recue.encode("utf-8"), cle_attendue.encode("utf-8"))


def refuser_cle(requete, code, message):
    """
    Journalise un refus d'authentification (sans la clé ni l'adresse du client) puis lève l'erreur HTTP.

    Parameters
    ----------
    requete : starlette.requests.Request
        La requête (seul son chemin est écrit).
    code : int
        Le code HTTP (401 ou 503).
    message : str
        Le message en français renvoyé au client.

    Raises
    ------
    fastapi.HTTPException
        Toujours.
    """
    journal.enregistrer("entree_refusee", {"message": message, "source": "api", "mode": "authentification",
                                           "chemin": requete.url.path})
    raise HTTPException(status_code=code, detail=message)


def exiger_consultation(requete: Request, cle: Optional[str] = Security(schema_cle)):
    """
    Dépendance des routes de lecture et de prédiction : ouvertes par défaut ; si AERO_PREDICT_CLE_API est définie, exige cette clé (ou celle de la supervision).

    Parameters
    ----------
    requete : starlette.requests.Request
        La requête.
    cle : str, optionnel
        La clé de l'en-tête X-API-Key.

    Raises
    ------
    fastapi.HTTPException
        401 si une clé est exigée et que la clé est absente ou fausse.
    """
    cle_api = lire_texte_env(VARIABLE_CLE_API)
    if cle_api == "":
        return
    if cle_correspond(cle, cle_api):
        return
    if cle_correspond(cle, cle_supervision_configuree()):
        return
    refuser_cle(requete, 401, "Clé d'API absente ou incorrecte (en-tête X-API-Key).")


def cle_supervision_configuree():
    """Renvoie la clé de supervision, ou '' si elle est absente ou trop courte (moins de LONGUEUR_CLE_MIN caractères : elle compte comme non configurée)."""
    cle = lire_texte_env(VARIABLE_CLE_SUPERVISION)
    if len(cle) < LONGUEUR_CLE_MIN:
        return ""
    return cle


def exiger_supervision(requete: Request, cle: Optional[str] = Security(schema_cle)):
    """
    Dépendance des routes de supervision : exige AERO_PREDICT_CLE_SUPERVISION si elle est définie ; sinon, ouvertes seulement en local.

    La clé de consultation ne donne PAS accès à la supervision.

    Parameters
    ----------
    requete : starlette.requests.Request
        La requête.
    cle : str, optionnel
        La clé de l'en-tête X-API-Key.

    Raises
    ------
    fastapi.HTTPException
        401 si la clé est absente ou fausse ; 503 si aucune clé n'est configurée alors que l'environnement n'est pas « local ».
    """
    cle_supervision = cle_supervision_configuree()
    if cle_supervision != "":
        if cle_correspond(cle, cle_supervision):
            return
        refuser_cle(requete, 401, "Clé de supervision absente ou incorrecte (en-tête X-API-Key).")
    if environnement() == ENVIRONNEMENT_LOCAL:
        return
    refuser_cle(requete, 503, "Clé de supervision non configurée : la supervision est fermée hors de l'environnement local.")


def etat_supervision():
    """
    Dit comment la supervision est protégée, sans révéler de secret.

    Returns
    -------
    str
        « clé exigée », « ouverte (local) », « non configurée (clé trop courte) » ou « non configurée » (fermée : environnement non local sans clé).
    """
    if cle_supervision_configuree() != "":
        return "clé exigée"
    if lire_texte_env(VARIABLE_CLE_SUPERVISION) != "":
        return "non configurée (clé trop courte)"
    if environnement() == ENVIRONNEMENT_LOCAL:
        return "ouverte (local)"
    return "non configurée"


def bloc_securite(origines_appliquees):
    """
    Construit le bloc « securite » de GET /sante : ni clé, ni adresse IP.

    Parameters
    ----------
    origines_appliquees : list
        Les origines CORS réellement appliquées (lues au démarrage du service), pas une relecture de la variable.

    Returns
    -------
    dict
        cle_consultation_active (booléen), supervision (texte), origines_cors (liste), limite_par_minute (0 : désactivée),
        environnement (texte).
    """
    bloc = {}
    bloc["cle_consultation_active"] = lire_texte_env(VARIABLE_CLE_API) != ""
    bloc["supervision"] = etat_supervision()
    bloc["origines_cors"] = list(origines_appliquees)
    bloc["limite_par_minute"] = limite_par_minute()
    bloc["environnement"] = environnement()
    return bloc
