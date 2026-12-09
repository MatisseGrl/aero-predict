"""
Tests de la sécurité de l'API (api/securite.py) avec `fastapi.testclient`, SANS serveur.

Lancement, depuis la racine du dépôt : python -m pytest -q -p no:cacheprovider tests/test_securite.py

Ce qui est vérifié : CORS (origine autorisée, refusée, requête préliminaire, réponse 429 qui garde ses en-têtes),
limitation de débit (429 après N appels, Retry-After, exemptions, fenêtre glissante avec une horloge injectée, désactivée
par défaut, mémoire bornée), rôles de clé (consultation ouverte par défaut, clé exigée si AERO_PREDICT_CLE_API, supervision
ouverte en local seulement, 401, 200, 503 en production sans clé, la clé de consultation n'ouvre pas la supervision),
/sante sans aucun secret, aucune clé ni adresse IP dans le journal, et le script de déploiement Azure (syntaxe et refus
sans variables, sans jamais appeler `az`).
"""

import asyncio
import json
import os
import stat
import subprocess
import sys
import tempfile

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import journal  # noqa: E402
from api import principal, securite  # noqa: E402

SCRIPT_AZURE = os.path.join(RACINE_DEPOT, "deploiement", "azure", "deployer_container_apps.sh")
VARIABLES = [securite.VARIABLE_ORIGINES_CORS, securite.VARIABLE_LIMITE, securite.VARIABLE_CLE_API,
             securite.VARIABLE_CLE_SUPERVISION, securite.VARIABLE_ENVIRONNEMENT]
ORIGINE = "https://exemple-interface.vercel.app"


@pytest.fixture(autouse=True)
def environnement_propre(monkeypatch):
    """Retire les variables de sécurité de l'environnement et remet à zéro le limiteur, avant chaque test."""
    for nom in VARIABLES:
        monkeypatch.delenv(nom, raising=False)
    securite.LIMITEUR.reinitialiser()
    yield
    securite.LIMITEUR.reinitialiser()


def client():
    """Un client de test de l'API (sans serveur, sans réseau)."""
    return TestClient(principal.app)


def petite_application(origines=None, avec_limite=False):
    """
    Construit une petite application FastAPI de test, avec les mêmes middlewares que l'API (limite, puis CORS en dernier).

    Parameters
    ----------
    origines : list, optional
        Origines CORS (None ou liste vide : pas de CORS).
    avec_limite : bool, optional
        Vrai pour poser le middleware de limitation de débit.

    Returns
    -------
    fastapi.FastAPI
        L'application, avec les routes /sante, /, /docs, /interface/page et /autre.
    """
    application = FastAPI()

    @application.get("/sante")
    def sante():
        """Route exemptée."""
        return {"ok": True}

    @application.get("/")
    def accueil():
        """Route exemptée."""
        return {"ok": True}

    @application.get("/interface/page")
    def interface():
        """Route exemptée (sous /interface)."""
        return {"ok": True}

    @application.get("/autre")
    def autre():
        """Route limitée."""
        return {"ok": True}

    if avec_limite:
        application.middleware("http")(securite.appliquer_limite)
    if origines is not None:
        securite.ajouter_cors(application, origines)
    return application


class FausseHorloge:
    """Horloge réglable à la main : sert à tester la fenêtre glissante sans attendre."""

    def __init__(self):
        """Démarre à l'instant 1000 secondes."""
        self.maintenant = 1000.0

    def __call__(self):
        """Renvoie l'instant courant."""
        return self.maintenant

    def avancer(self, secondes):
        """Avance l'horloge de ce nombre de secondes."""
        self.maintenant = self.maintenant + secondes


def texte_du_journal():
    """Renvoie tout le texte du journal d'événements du test (chaîne vide s'il n'existe pas)."""
    chemin = journal.chemin_evenements()
    if not os.path.exists(chemin):
        return ""
    with open(chemin, encoding="utf-8") as fichier:
        return fichier.read()


# ---------------------------------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------------------------------

def test_liste_origines_nettoie_les_espaces_et_les_barres():
    """« a, b/ ,, » donne deux origines exactes ; texte vide : aucune."""
    assert securite.liste_origines(" https://a.fr , https://b.fr/ ,, ") == ["https://a.fr", "https://b.fr"]
    assert securite.liste_origines("") == []


def test_cors_expose_retry_after_aux_pages_d_une_autre_origine():
    """Une reponse CORS annonce Retry-After dans access-control-expose-headers : une page d'une autre origine peut lire le delai d'un 429."""
    reponse = TestClient(petite_application([ORIGINE])).get("/autre", headers={"Origin": ORIGINE})
    assert "retry-after" in reponse.headers["access-control-expose-headers"].lower()


def test_cors_origine_autorisee_recoit_son_en_tete():
    """Une requête depuis l'origine autorisée reçoit access-control-allow-origin = cette origine, sans cookies."""
    reponse = TestClient(petite_application([ORIGINE])).get("/autre", headers={"Origin": ORIGINE})
    assert reponse.status_code == 200
    assert reponse.headers["access-control-allow-origin"] == ORIGINE
    assert "access-control-allow-credentials" not in reponse.headers


def test_cors_origine_refusee_ne_recoit_aucun_en_tete():
    """Une autre origine ne reçoit aucun en-tête CORS (le navigateur bloquera la lecture)."""
    reponse = TestClient(petite_application([ORIGINE])).get("/autre", headers={"Origin": "https://pirate.example"})
    assert "access-control-allow-origin" not in reponse.headers


def test_cors_requete_preliminaire():
    """OPTIONS depuis l'origine autorisée : méthodes GET, POST, OPTIONS et en-têtes Content-Type et X-API-Key acceptés ; autre origine : refusée."""
    http = TestClient(petite_application([ORIGINE]))
    demande = {"Origin": ORIGINE, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type,x-api-key"}
    reponse = http.options("/autre", headers=demande)
    assert reponse.status_code == 200
    assert reponse.headers["access-control-allow-origin"] == ORIGINE
    methodes = reponse.headers["access-control-allow-methods"]
    assert "GET" in methodes and "POST" in methodes and "OPTIONS" in methodes and "DELETE" not in methodes
    entetes = reponse.headers["access-control-allow-headers"].lower()
    assert "x-api-key" in entetes and "content-type" in entetes
    assert "access-control-allow-credentials" not in reponse.headers

    demande["Origin"] = "https://pirate.example"
    refusee = http.options("/autre", headers=demande)
    assert "access-control-allow-origin" not in refusee.headers


def test_cors_sans_origine_configuree_n_ajoute_rien():
    """Origines vides : ajouter_cors ne fait rien, aucun en-tête CORS même si le client envoie une origine."""
    application = petite_application(None)
    assert securite.ajouter_cors(application, []) is False
    reponse = TestClient(application).get("/autre", headers={"Origin": ORIGINE})
    assert "access-control-allow-origin" not in reponse.headers


def test_l_api_n_a_pas_de_cors_par_defaut():
    """Sans AERO_PREDICT_ORIGINES_CORS au démarrage, l'API réelle n'émet aucun en-tête CORS."""
    reponse = client().get("/docs", headers={"Origin": ORIGINE})
    assert reponse.status_code == 200
    assert "access-control-allow-origin" not in reponse.headers


def test_une_reponse_429_garde_les_en_tetes_cors(monkeypatch):
    """Le CORS est posé après la limite : même un 429 est lisible par le navigateur de l'origine autorisée."""
    monkeypatch.setenv(securite.VARIABLE_LIMITE, "1")
    http = TestClient(petite_application([ORIGINE], avec_limite=True))
    assert http.get("/autre", headers={"Origin": ORIGINE}).status_code == 200
    refusee = http.get("/autre", headers={"Origin": ORIGINE})
    assert refusee.status_code == 429
    assert refusee.headers["access-control-allow-origin"] == ORIGINE


# ---------------------------------------------------------------------------------------------------
# Limitation de débit
# ---------------------------------------------------------------------------------------------------

def test_limite_desactivee_par_defaut():
    """Sans AERO_PREDICT_LIMITE_PAR_MINUTE (ou avec 0, ou un texte absurde) : aucun appel n'est refusé."""
    http = TestClient(petite_application(None, avec_limite=True))
    for _ in range(50):
        assert http.get("/autre").status_code == 200
    assert securite.limite_par_minute() == 0


def test_limite_valeurs_absurdes_desactivent(monkeypatch):
    """Une valeur négative ou non entière désactive la limite au lieu de planter."""
    for valeur in ["-3", "abc", "1.5", " "]:
        monkeypatch.setenv(securite.VARIABLE_LIMITE, valeur)
        assert securite.limite_par_minute() == 0


def test_429_apres_n_appels_avec_retry_after_et_message_francais(monkeypatch):
    """Au-delà de N appels par minute : 429, en-tête Retry-After (entier >= 1) et message en français."""
    monkeypatch.setenv(securite.VARIABLE_LIMITE, "3")
    http = TestClient(petite_application(None, avec_limite=True))
    for _ in range(3):
        assert http.get("/autre").status_code == 200
    refusee = http.get("/autre")
    assert refusee.status_code == 429
    assert int(refusee.headers["retry-after"]) >= 1
    assert "Trop d'appels" in refusee.json()["detail"] and "3 par minute" in refusee.json()["detail"]


def test_les_adresses_exemptees_ne_sont_jamais_limitees(monkeypatch):
    """/sante, /, /interface/... ne sont jamais refusés, même quand la limite est épuisée ; /docs, /openapi.json et /redoc non plus."""
    monkeypatch.setenv(securite.VARIABLE_LIMITE, "1")
    http = TestClient(petite_application(None, avec_limite=True))
    assert http.get("/autre").status_code == 200
    assert http.get("/autre").status_code == 429
    for chemin in ["/sante", "/", "/interface/page"]:
        for _ in range(5):
            assert http.get(chemin).status_code == 200
    for chemin in ["/sante", "/", "/docs", "/openapi.json", "/redoc", "/interface", "/interface/x/y"]:
        assert securite.chemin_exempte(chemin) is True
    for chemin in ["/modeles", "/predire", "/moteurs-test/FD001/1", "/interface-pirate", "/supervision/journal"]:
        assert securite.chemin_exempte(chemin) is False


def test_la_limite_est_comptee_par_adresse_du_client(monkeypatch):
    """Deux adresses différentes ont chacune leur compteur."""
    monkeypatch.setenv(securite.VARIABLE_LIMITE, "1")
    application = petite_application(None, avec_limite=True)
    premier = TestClient(application, client=("10.0.0.1", 50000))
    second = TestClient(application, client=("10.0.0.2", 50000))
    assert premier.get("/autre").status_code == 200
    assert premier.get("/autre").status_code == 429
    assert second.get("/autre").status_code == 200


def test_fenetre_glissante_avec_horloge_injectee(monkeypatch):
    """Les appels sortent de la fenêtre une minute après : 429, puis de nouveau 200 après avancée de l'horloge."""
    horloge = FausseHorloge()
    monkeypatch.setattr(securite.LIMITEUR, "horloge", horloge)
    monkeypatch.setenv(securite.VARIABLE_LIMITE, "2")
    http = TestClient(petite_application(None, avec_limite=True))
    assert http.get("/autre").status_code == 200  # t = 0
    horloge.avancer(30)
    assert http.get("/autre").status_code == 200  # t = 30
    assert http.get("/autre").status_code == 429
    horloge.avancer(29)  # t = 59 : le premier appel est encore dans la fenêtre
    assert http.get("/autre").status_code == 429
    horloge.avancer(2)  # t = 61 : le premier appel est sorti, le deuxième reste
    assert http.get("/autre").status_code == 200
    assert http.get("/autre").status_code == 429


def test_limiteur_direct_attente_et_memoire_bornee():
    """LimiteDebit : l'attente annoncée est celle du plus ancien appel ; la mémoire ne dépasse pas adresses_max."""
    horloge = FausseHorloge()
    limiteur = securite.LimiteDebit(horloge=horloge, adresses_max=3)
    assert limiteur.verifier("a", 1) == (True, 0.0)
    horloge.avancer(10)
    autorise, attente = limiteur.verifier("a", 1)
    assert autorise is False and 49.0 <= attente <= 50.0
    for numero in range(10):
        limiteur.verifier("adresse-" + str(numero), 5)
    assert len(limiteur.appels) <= 3


def test_la_limite_sur_l_api_reelle_et_le_refus_est_journalise_sans_adresse(monkeypatch):
    """Sur l'API réelle : /docs reste ouvert, /modeles est limité ; le refus est journalisé sans l'adresse du client."""
    monkeypatch.setenv(securite.VARIABLE_LIMITE, "2")
    http = TestClient(principal.app, client=("203.0.113.77", 50000))
    for _ in range(5):
        assert http.get("/docs").status_code == 200
    assert http.get("/modeles").status_code == 200
    assert http.get("/modeles").status_code == 200
    assert http.get("/modeles").status_code == 429
    texte = texte_du_journal()
    assert '"mode": "limite_debit"' in texte and "entree_refusee" in texte
    assert "203.0.113.77" not in texte


# ---------------------------------------------------------------------------------------------------
# Rôles : consultation et supervision
# ---------------------------------------------------------------------------------------------------

def test_la_consultation_est_ouverte_par_defaut():
    """Sans AERO_PREDICT_CLE_API : /modeles répond 200 sans clé."""
    assert client().get("/modeles").status_code == 200


def test_la_consultation_exige_la_cle_quand_elle_est_definie(monkeypatch):
    """Avec AERO_PREDICT_CLE_API : sans clé ou avec une fausse, 401 ; avec la bonne, 200 ; la clé de supervision ouvre aussi la lecture."""
    monkeypatch.setenv(securite.VARIABLE_CLE_API, "cle-lecture-test")
    monkeypatch.setenv(securite.VARIABLE_CLE_SUPERVISION, "cle-supervision-test")
    http = client()
    assert http.get("/modeles").status_code == 401
    assert http.get("/modeles", headers={"X-API-Key": "fausse"}).status_code == 401
    assert http.get("/modeles", headers={"X-API-Key": "cle-lecture-test"}).status_code == 200
    assert http.get("/modeles", headers={"X-API-Key": "cle-supervision-test"}).status_code == 200


def test_la_cle_de_consultation_protege_aussi_la_prediction_et_les_moteurs(monkeypatch):
    """POST /predire, /predict, /predire/fichier et GET /moteurs-test/... répondent 401 sans clé ; avec la clé, la requête est traitée (ici refusée en 422)."""
    monkeypatch.setenv(securite.VARIABLE_CLE_API, "cle-lecture-test")
    http = client()
    assert http.post("/predire", json={}).status_code == 401
    assert http.post("/predict", json={}).status_code == 401
    assert http.post("/predire/fichier").status_code == 401
    assert http.get("/moteurs-test/FD001/1").status_code == 401
    assert http.post("/predire", json={}, headers={"X-API-Key": "cle-lecture-test"}).status_code == 422
    assert http.get("/moteurs-test/FD999/1", headers={"X-API-Key": "cle-lecture-test"}).status_code == 404


def test_la_supervision_est_ouverte_en_local_par_defaut():
    """Sans clé de supervision et en environnement local (défaut) : 200, avec les statuts (journal réel, boîte GMAO simulée)."""
    http = client()
    reponse = http.get("/supervision/journal")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["n"] == 50 and corps["nb"] == len(corps["evenements"])
    assert corps["statuts"][0]["statut"] == principal.STATUT_REEL
    alertes = http.get("/supervision/alertes").json()
    assert alertes["alertes"] == [] and alertes["statuts"][0]["statut"] == principal.STATUT_SIMULE


def test_la_supervision_renvoie_les_dernieres_alertes_et_evenements():
    """Une alerte écrite dans la boîte de la GMAO simulée apparaît dans /supervision/alertes et dans le journal ; n limite le nombre."""
    journal.enregistrer_alerte("FD001", "1", 100, "lstm", 12.0, None, 30.0)
    journal.enregistrer_alerte("FD001", "2", 101, "lstm", 11.0, None, 30.0)
    http = client()
    alertes = http.get("/supervision/alertes").json()
    assert alertes["nb"] == 2 and alertes["alertes"][-1]["moteur"] == "2"
    assert http.get("/supervision/alertes", params={"n": 1}).json()["nb"] == 1
    evenements = http.get("/supervision/journal", params={"n": 500}).json()
    types = []
    for evenement in evenements["evenements"]:
        types.append(evenement["type"])
    assert "alerte" in types


def test_n_est_borne_entre_1_et_500():
    """n = 0 ou 501 : 422 ; n = 1 et n = 500 : 200."""
    http = client()
    for chemin in ["/supervision/journal", "/supervision/alertes"]:
        assert http.get(chemin, params={"n": 0}).status_code == 422
        assert http.get(chemin, params={"n": 501}).status_code == 422
        assert http.get(chemin, params={"n": 1}).status_code == 200
        assert http.get(chemin, params={"n": 500}).status_code == 200


def test_la_supervision_exige_sa_cle_quand_elle_est_definie(monkeypatch):
    """Avec AERO_PREDICT_CLE_SUPERVISION : 401 sans clé ou avec une fausse, 200 avec la bonne ; vrai aussi en environnement local."""
    monkeypatch.setenv(securite.VARIABLE_CLE_SUPERVISION, "cle-supervision-test")
    http = client()
    for chemin in ["/supervision/journal", "/supervision/alertes"]:
        assert http.get(chemin).status_code == 401
        assert http.get(chemin, headers={"X-API-Key": "fausse"}).status_code == 401
        assert http.get(chemin, headers={"X-API-Key": "cle-supervision-test"}).status_code == 200


def test_la_cle_de_consultation_n_ouvre_pas_la_supervision(monkeypatch):
    """La clé de lecture ouvre /modeles mais pas /supervision/... (rôles séparés)."""
    monkeypatch.setenv(securite.VARIABLE_CLE_API, "cle-lecture-test")
    monkeypatch.setenv(securite.VARIABLE_CLE_SUPERVISION, "cle-supervision-test")
    http = client()
    assert http.get("/modeles", headers={"X-API-Key": "cle-lecture-test"}).status_code == 200
    assert http.get("/supervision/journal", headers={"X-API-Key": "cle-lecture-test"}).status_code == 401


def test_la_supervision_est_fermee_en_production_sans_cle(monkeypatch):
    """Environnement « production » sans clé de supervision : 503 avec un message qui dit que la clé n'est pas configurée."""
    monkeypatch.setenv(securite.VARIABLE_ENVIRONNEMENT, "production")
    reponse = client().get("/supervision/journal")
    assert reponse.status_code == 503
    assert "non configurée" in reponse.json()["detail"]
    # la clé de consultation ne change rien à cela
    monkeypatch.setenv(securite.VARIABLE_CLE_API, "cle-lecture-test")
    assert client().get("/supervision/journal", headers={"X-API-Key": "cle-lecture-test"}).status_code == 503


def test_la_supervision_en_production_avec_cle(monkeypatch):
    """Production avec une clé de supervision : 401 sans clé, 200 avec."""
    monkeypatch.setenv(securite.VARIABLE_ENVIRONNEMENT, "production")
    monkeypatch.setenv(securite.VARIABLE_CLE_SUPERVISION, "cle-supervision-test")
    http = client()
    assert http.get("/supervision/journal").status_code == 401
    assert http.get("/supervision/journal", headers={"X-API-Key": "cle-supervision-test"}).status_code == 200


def test_cle_non_ascii_ne_fait_pas_planter_la_comparaison(monkeypatch):
    """Une clé non ASCII (reçue ou configurée) donne un refus propre, pas une exception."""
    assert securite.cle_correspond("clé-éèà", "clé-éèà") is True
    assert securite.cle_correspond("clé-éèà", "autre") is False
    assert securite.cle_correspond(None, "x") is False and securite.cle_correspond("x", "") is False


def test_le_bouton_authorize_de_la_documentation(monkeypatch):
    """Le schéma OpenAPI déclare l'en-tête X-API-Key (bouton « Authorize » de /docs) et la balise Supervision."""
    schema = client().get("/openapi.json").json()
    schemes = schema["components"]["securitySchemes"]
    assert len(schemes) == 1
    un = list(schemes.values())[0]
    assert un["type"] == "apiKey" and un["in"] == "header" and un["name"] == "X-API-Key"
    assert "/supervision/journal" in schema["paths"] and "/supervision/alertes" in schema["paths"]


# ---------------------------------------------------------------------------------------------------
# /sante et journal : aucun secret
# ---------------------------------------------------------------------------------------------------

def test_le_bloc_securite_dit_l_etat_de_la_supervision(monkeypatch):
    """bloc_securite : « ouverte (local) », « non configurée » ou « clé exigée », selon la configuration."""
    assert securite.bloc_securite([]) == {"cle_consultation_active": False, "supervision": "ouverte (local)", "origines_cors": [],
                                        "limite_par_minute": 0, "environnement": "local"}
    monkeypatch.setenv(securite.VARIABLE_ENVIRONNEMENT, "Production")
    assert securite.bloc_securite([])["supervision"] == "non configurée"
    assert securite.bloc_securite([])["environnement"] == "production"
    monkeypatch.setenv(securite.VARIABLE_CLE_SUPERVISION, "x" * 20)
    monkeypatch.setenv(securite.VARIABLE_CLE_API, "y")
    monkeypatch.setenv(securite.VARIABLE_LIMITE, "600")
    monkeypatch.setenv(securite.VARIABLE_ORIGINES_CORS, ORIGINE)
    bloc = securite.bloc_securite([ORIGINE])
    assert bloc["supervision"] == "clé exigée" and bloc["cle_consultation_active"] is True
    assert bloc["limite_par_minute"] == 600 and bloc["origines_cors"] == [ORIGINE]


def test_sante_ne_contient_aucun_secret(monkeypatch):
    """/sante expose le bloc « securite » sans aucune clé : ni celle de consultation, ni celle de supervision."""
    monkeypatch.setenv(securite.VARIABLE_CLE_API, "secret-consultation-xyz")
    monkeypatch.setenv(securite.VARIABLE_CLE_SUPERVISION, "secret-supervision-xyz")
    monkeypatch.setattr(principal, "ORIGINES_CORS", ["https://appliquee.example"])
    reponse = client().get("/sante")
    assert reponse.status_code == 200
    assert "secret-consultation-xyz" not in reponse.text and "secret-supervision-xyz" not in reponse.text
    bloc = reponse.json()["securite"]
    assert bloc["cle_consultation_active"] is True and bloc["supervision"] == "clé exigée"
    assert bloc["origines_cors"] == ["https://appliquee.example"]  # celles appliquées au démarrage, pas une relecture
    assert set(bloc.keys()) == {"cle_consultation_active", "supervision", "origines_cors", "limite_par_minute", "environnement"}


def test_aucune_cle_ni_adresse_ip_dans_le_journal(monkeypatch):
    """Les refus d'authentification sont journalisés (mode « authentification ») sans la clé reçue, ni celle attendue, ni l'adresse du client."""
    monkeypatch.setenv(securite.VARIABLE_CLE_API, "attendue-secrete-xyz")
    monkeypatch.setenv(securite.VARIABLE_CLE_SUPERVISION, "supervision-secrete-xyz")
    http = TestClient(principal.app, client=("198.51.100.23", 50000))
    assert http.get("/modeles", headers={"X-API-Key": "recue-secrete-xyz"}).status_code == 401
    assert http.get("/supervision/journal", headers={"X-API-Key": "recue-secrete-xyz"}).status_code == 401
    texte = texte_du_journal()
    assert '"mode": "authentification"' in texte and "entree_refusee" in texte
    for interdit in ["attendue-secrete-xyz", "supervision-secrete-xyz", "recue-secrete-xyz", "198.51.100.23"]:
        assert interdit not in texte


# ---------------------------------------------------------------------------------------------------
# Docker et script de déploiement Azure
# ---------------------------------------------------------------------------------------------------

def faux_az(dossier):
    """
    Crée un faux `az` qui écrit un fichier témoin s'il est appelé, et renvoie (dossier du faux az, chemin du témoin).

    Parameters
    ----------
    dossier : str
        Dossier temporaire du test.

    Returns
    -------
    tuple
        (dossier à mettre en tête du PATH, chemin du fichier témoin créé si `az` est appelé).
    """
    temoin = os.path.join(dossier, "az_appele")
    chemin = os.path.join(dossier, "az")
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write('#!/bin/sh\necho appele > "' + temoin + '"\nexit 0\n')
    os.chmod(chemin, os.stat(chemin).st_mode | stat.S_IXUSR)
    return dossier, temoin


def lancer_script(variables, entree, dossier, arguments=None):
    """Lance le script Azure depuis la racine du dépôt, avec un faux `az` en tête du PATH ; renvoie le processus terminé."""
    faux, _ = faux_az(dossier)
    environnement = {"PATH": faux + os.pathsep + os.environ["PATH"], "HOME": dossier}
    for nom in variables:
        environnement[nom] = variables[nom]
    commande = ["bash", SCRIPT_AZURE]
    if arguments is not None:
        commande = commande + arguments
    return subprocess.run(commande, input=entree, capture_output=True, text=True, cwd=RACINE_DEPOT, env=environnement, timeout=60)


def test_le_script_azure_a_une_syntaxe_valide():
    """bash -n ne trouve aucune erreur de syntaxe dans le script de déploiement."""
    resultat = subprocess.run(["bash", "-n", SCRIPT_AZURE], capture_output=True, text=True, timeout=30)
    assert resultat.returncode == 0, resultat.stderr


def test_le_script_azure_refuse_sans_les_variables():
    """Sans les variables obligatoires : code 1, message qui les nomme, et `az` n'est jamais appelé."""
    with tempfile.TemporaryDirectory() as dossier:
        resultat = lancer_script({}, "", dossier)
        assert resultat.returncode == 1
        for nom in ["AZURE_GROUPE_RESSOURCES", "AZURE_REGION", "AZURE_APPLICATION", "ORIGINE_VERCEL", "AERO_PREDICT_CLE_SUPERVISION"]:
            assert nom in resultat.stderr
        assert not os.path.exists(os.path.join(dossier, "az_appele"))


def test_le_script_azure_refuse_une_origine_non_exacte_et_une_option_inconnue():
    """Une origine avec chemin, sans https:// ou avec joker est refusée ; une option inconnue donne le code 2 ; `az` n'est jamais appelé."""
    complet = {"AZURE_GROUPE_RESSOURCES": "g", "AZURE_REGION": "francecentral", "AZURE_APPLICATION": "app",
               "AERO_PREDICT_CLE_SUPERVISION": "valeur-de-test-non-secrete"}
    with tempfile.TemporaryDirectory() as dossier:
        for origine in ["https://a.vercel.app/chemin", "http://a.vercel.app", "https://*.vercel.app", "a.vercel.app"]:
            variables = dict(complet)
            variables["ORIGINE_VERCEL"] = origine
            resultat = lancer_script(variables, "", dossier)
            assert resultat.returncode == 1, origine
        resultat = lancer_script({}, "", dossier, arguments=["--bizarre"])
        assert resultat.returncode == 2
        assert not os.path.exists(os.path.join(dossier, "az_appele"))


def test_le_script_azure_s_arrete_a_la_confirmation():
    """Toutes les variables données mais réponse « n » à la confirmation : le plan est affiché, rien n'est déployé, `az` n'est jamais appelé."""
    variables = {"AZURE_GROUPE_RESSOURCES": "g", "AZURE_REGION": "francecentral", "AZURE_APPLICATION": "app",
                 "ORIGINE_VERCEL": ORIGINE, "AERO_PREDICT_CLE_SUPERVISION": "valeur-de-test-non-secrete"}
    with tempfile.TemporaryDirectory() as dossier:
        resultat = lancer_script(variables, "n\n", dossier)
        assert resultat.returncode == 1
        assert "Déploiement prévu" in resultat.stdout and "Abandon" in resultat.stdout
        assert ORIGINE in resultat.stdout
        assert "valeur-de-test-non-secrete" not in resultat.stdout + resultat.stderr  # la clé n'est jamais affichée
        assert not os.path.exists(os.path.join(dossier, "az_appele"))


def test_le_dockerfile_respecte_port_et_les_en_tetes_du_proxy():
    """La commande de l'image lit PORT (7860 par défaut) avec --proxy-headers, et la sonde de santé utilise le même port."""
    with open(os.path.join(RACINE_DEPOT, "Dockerfile"), encoding="utf-8") as fichier:
        texte = fichier.read()
    assert "ENV PORT=7860" in texte and "${PORT:-7860}" in texte and "--proxy-headers" in texte
    assert "(os.environ.get('PORT') or '7860')" in texte  # sonde correcte même si PORT est vide
    assert "ENV AERO_PREDICT_ENVIRONNEMENT=production" in texte  # supervision fermée dans toute image sans clé


# ---------------------------------------------------------------------------------------------------
# Adresses forgées, corps envoyés par morceaux, erreurs 500, ordre des middlewares, clé trop courte
# ---------------------------------------------------------------------------------------------------

def test_cle_de_comptage_n_accepte_que_les_adresses_ip():
    """Une adresse IP valide est gardée (normalisée) ; tout le reste (texte, valeur de 60 000 caractères, None) devient UNE clé partagée."""
    assert securite.cle_de_comptage("1.2.3.4") == "1.2.3.4"
    assert securite.cle_de_comptage("::1") == "::1"
    for valeur in ["testclient", "a" * 60000, "1.2.3.4, 5.6.7.8", "", None]:
        assert securite.cle_de_comptage(valeur) == securite.ADRESSE_INVALIDE


def test_des_adresses_forgees_partagent_un_seul_compteur(monkeypatch):
    """Deux « adresses » qui ne sont pas des IP (dont une énorme) comptent ensemble : la limite tient, la mémoire reste minuscule."""
    monkeypatch.setenv(securite.VARIABLE_LIMITE, "1")
    application = petite_application(None, avec_limite=True)
    assert TestClient(application, client=("forge-numero-un", 1)).get("/autre").status_code == 200
    assert TestClient(application, client=("f" * 60000, 1)).get("/autre").status_code == 429
    assert list(securite.LIMITEUR.appels.keys()) == [securite.ADRESSE_INVALIDE]


def test_un_en_tete_x_forwarded_for_forge_ne_contourne_pas_la_limite():
    """Vrai serveur uvicorn, FORWARDED_ALLOW_IPS en CIDR : l'élément de GAUCHE (écrit par le client) est ignoré, la limite de 3 tient."""
    import urllib.error
    import urllib.request
    sys.path.insert(0, os.path.join(RACINE_DEPOT, "scripts"))
    import verifier_api as va
    port = va.port_libre()
    with tempfile.TemporaryDirectory() as dossier:
        processus = va.lancer_serveur_local(port, dossier, "warning", {
            securite.VARIABLE_LIMITE: "3", "FORWARDED_ALLOW_IPS": "127.0.0.0/8"})
        base = "http://127.0.0.1:" + str(port)
        try:
            va.attendre_sante(base, processus)

            def appeler(entete):
                """Appelle /modeles avec cet en-tête X-Forwarded-For et renvoie le code HTTP."""
                requete = urllib.request.Request(base + "/modeles", headers={"X-Forwarded-For": entete})
                try:
                    with urllib.request.urlopen(requete, timeout=60) as reponse:
                        return reponse.status
                except urllib.error.HTTPError as erreur:
                    return erreur.code

            codes = []
            for numero in range(5):  # le client change l'élément de gauche à chaque requête ; le proxy a ajouté 9.9.9.9 à droite
                codes.append(appeler("10.1.1." + str(numero) + ", 9.9.9.9"))
            assert codes == [200, 200, 200, 429, 429]
            assert appeler("10.1.1.1, 8.8.8.8") == 200  # un autre client (autre élément de droite) a son propre compteur
        finally:
            processus.terminate()
            try:
                processus.wait(timeout=15)
            except subprocess.TimeoutExpired:
                processus.kill()


def appeler_asgi(application, morceaux):
    """
    Appelle une application ASGI à la main avec un corps envoyé par morceaux (sans Content-Length).

    Parameters
    ----------
    application : callable
        L'application ASGI.
    morceaux : list
        Les morceaux de corps (octets) que le « client » est prêt à envoyer.

    Returns
    -------
    tuple
        (code HTTP, corps de la réponse, nombre de morceaux réellement lus par l'application).
    """
    lus = {"n": 0}
    messages = []
    for indice in range(len(morceaux)):
        messages.append({"type": "http.request", "body": morceaux[indice], "more_body": indice < len(morceaux) - 1})
    recus = []

    async def receive():
        """Donne le morceau suivant au serveur, puis une déconnexion quand il n'y en a plus."""
        if lus["n"] < len(messages):
            lus["n"] = lus["n"] + 1
            return messages[lus["n"] - 1]
        return {"type": "http.disconnect"}

    async def send(message):
        """Garde les messages de réponse."""
        recus.append(message)

    en_tetes = [(b"host", b"test"), (b"content-type", b"application/json"), (b"transfer-encoding", b"chunked")]
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "path": "/predire",
             "raw_path": b"/predire", "query_string": b"", "headers": en_tetes, "client": ("203.0.113.9", 1),
             "server": ("test", 80), "scheme": "http", "root_path": ""}
    asyncio.run(application(scope, receive, send))
    code = 0
    corps = b""
    for message in recus:
        if message["type"] == "http.response.start":
            code = message["status"]
        if message["type"] == "http.response.body":
            corps = corps + message.get("body", b"")
    return code, corps, lus["n"]


def test_un_corps_envoye_par_morceaux_est_refuse_en_413_avant_d_etre_lu_en_entier():
    """Transfer-Encoding: chunked, 10 morceaux de 1 Mo, limite de 2 Mo : 413, et l'application n'a pas lu les 10 morceaux ; le refus est journalisé."""
    morceaux = []
    for _ in range(10):
        morceaux.append(b"x" * 1_000_000)
    code, corps, lus = appeler_asgi(principal.app, morceaux)
    assert code == 413
    assert "trop grosse" in json.loads(corps)["detail"]
    assert lus < 10
    assert '"statut": 413' in texte_du_journal()


def test_un_petit_corps_envoye_par_morceaux_passe():
    """Un corps de quelques octets en deux morceaux n'est pas refusé en 413 (ici 422 : le JSON est incomplet, mais il a bien été lu)."""
    code, corps, _ = appeler_asgi(principal.app, [b'{"sous_jeu": ', b'"FD001"}'])
    assert code == 422


def application_qui_plante(origines):
    """Petite application avec la chaîne de middlewares de l'API, une route qui plante et une route normale."""
    application = FastAPI()

    @application.get("/boum")
    def boum():
        """Lève une exception inattendue."""
        raise RuntimeError("détail interne secret")

    @application.get("/ok")
    def ok():
        """Répond normalement."""
        return {"ok": True}

    principal.installer_middlewares(application, origines)
    return application


def test_une_erreur_500_non_rattrapee_garde_les_en_tetes_cors_et_cache_le_detail():
    """Une exception inattendue : 500 générique AVEC les en-têtes CORS, le détail uniquement dans le journal (erreur_serveur)."""
    http = TestClient(application_qui_plante([ORIGINE]), raise_server_exceptions=False)
    reponse = http.get("/boum", headers={"Origin": ORIGINE})
    assert reponse.status_code == 500
    assert reponse.headers["access-control-allow-origin"] == ORIGINE
    assert "secret" not in reponse.text and "Erreur interne" in reponse.json()["detail"]
    texte = texte_du_journal()
    assert "erreur_serveur" in texte and "détail interne secret" in texte and '"statut": 500' in texte


def test_un_429_est_journalise_et_garde_ses_en_tetes_cors(monkeypatch):
    """Ordre CORS, journal, limiteur : le 429 laisse sa ligne « appel_api » (statut 429) et porte les en-têtes CORS."""
    monkeypatch.setenv(securite.VARIABLE_LIMITE, "1")
    http = TestClient(application_qui_plante([ORIGINE]), raise_server_exceptions=False)
    assert http.get("/ok", headers={"Origin": ORIGINE}).status_code == 200
    refusee = http.get("/ok", headers={"Origin": ORIGINE})
    assert refusee.status_code == 429
    assert refusee.headers["access-control-allow-origin"] == ORIGINE
    assert refusee.json()["retry_apres_s"] >= 1
    assert '"statut": 429' in texte_du_journal()


def test_une_cle_de_supervision_trop_courte_compte_comme_non_configuree(monkeypatch):
    """Moins de 16 caractères : en production, 503 même avec cette clé ; /sante dit « non configurée (clé trop courte) » sans la révéler."""
    monkeypatch.setenv(securite.VARIABLE_ENVIRONNEMENT, "production")
    monkeypatch.setenv(securite.VARIABLE_CLE_SUPERVISION, "courte-15-carac")  # 15 caractères
    assert client().get("/supervision/journal", headers={"X-API-Key": "courte-15-carac"}).status_code == 503
    bloc = securite.bloc_securite([])
    assert bloc["supervision"] == "non configurée (clé trop courte)"
    assert "courte-15-carac" not in json.dumps(bloc)
    monkeypatch.setenv(securite.VARIABLE_CLE_SUPERVISION, "exactement-16-car")  # 17 caractères : acceptée
    assert client().get("/supervision/journal", headers={"X-API-Key": "exactement-16-car"}).status_code == 200
    assert securite.bloc_securite([])["supervision"] == "clé exigée"
