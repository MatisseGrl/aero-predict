"""
Tests de l'interface web de demonstration (api/interface/) et des deux adresses ajoutees a l'API, SANS serveur.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_interface.py

Ce qui est verifie : la racine redirige vers /interface/, la page est en francais et tous ses fichiers (feuille de style,
modules JavaScript, imports) sont servis ; l'interface fonctionne HORS LIGNE (aucune adresse web ecrite dans ses
fichiers) ; chaque adresse de l'objet ADRESSES existe dans l'API ; aucun `innerHTML` (les messages d'erreur de l'API peuvent
citer le contenu d'un fichier) ; les quatre libelles de statut d'alerte de src/donnees_demo.py figurent dans le JavaScript ;
la liste des moteurs de test et la RUL vraie par cycle ; l'analyse des arguments du lanceur.
"""

import importlib.util
import mimetypes
import os
import re
import socket
import sys

from fastapi.testclient import TestClient

import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import inference as inf  # noqa: E402  (xgboost avant torch, voir src/deep_learning.py)
from src import donnees_demo as dd  # noqa: E402
from api import principal  # noqa: E402

DOSSIER_INTERFACE = os.path.join(RACINE_DEPOT, "api", "interface")
CHEMIN_LANCEUR = os.path.join(RACINE_DEPOT, "scripts", "lancer_interface.py")


def client():
    """Un client de test de l'API (sans serveur, sans reseau)."""
    return TestClient(principal.app)


def lister_fichiers_interface():
    """
    Liste tous les fichiers de api/interface/ (chemins complets), sous-dossiers compris.

    Returns
    -------
    list de str
        Les chemins.
    """
    chemins = []
    for dossier, _sous_dossiers, fichiers in os.walk(DOSSIER_INTERFACE):
        for nom in fichiers:
            chemins.append(os.path.join(dossier, nom))
    return chemins


def lire(chemin):
    """
    Lit un fichier texte en UTF-8.

    Parameters
    ----------
    chemin : str
        Le chemin du fichier.

    Returns
    -------
    str
        Son contenu.
    """
    with open(chemin, encoding="utf-8") as fichier:
        return fichier.read()


def lister_fichiers_js():
    """
    Liste les modules JavaScript de api/interface/js/.

    Returns
    -------
    list de str
        Les chemins complets.
    """
    chemins = []
    for chemin in lister_fichiers_interface():
        if chemin.endswith(".js"):
            chemins.append(chemin)
    return chemins


# ---------------------------------------------------------------------------------------------------
# Page et fichiers servis
# ---------------------------------------------------------------------------------------------------

def test_la_racine_redirige_vers_l_interface():
    """GET / renvoie une redirection vers /interface/ (et cette adresse n'est pas dans le schema OpenAPI)."""
    reponse = client().get("/", follow_redirects=False)
    assert reponse.status_code in (301, 302, 307, 308)
    assert reponse.headers["location"] == "/interface/"
    assert "/" not in client().get("/openapi.json").json()["paths"]


def test_la_page_est_du_html_en_francais():
    """GET /interface/ renvoie du HTML dont la balise <html> porte lang="fr"."""
    reponse = client().get("/interface/")
    assert reponse.status_code == 200
    assert "text/html" in reponse.headers["content-type"]
    assert re.search(r"<html[^>]*lang=\"fr\"", reponse.text)


def test_chaque_fichier_reference_est_servi():
    """Chaque fichier cite par index.html (href, src) et chaque import des modules JS existe et est servi (200, type JavaScript pour les .js)."""
    page = lire(os.path.join(DOSSIER_INTERFACE, "index.html"))
    adresses = []
    for adresse in re.findall(r'(?:href|src)="([^"#]+)"', page):
        adresses.append("/interface/" + adresse)
    for chemin in lister_fichiers_js():
        texte = lire(chemin)
        dossier = os.path.relpath(os.path.dirname(chemin), DOSSIER_INTERFACE)
        for importe in re.findall(r'from\s+"(\./[^"]+)"', texte):
            adresses.append("/interface/" + dossier + "/" + importe[2:])
    assert len(adresses) >= 8  # la feuille de style, le point d'entree et ses imports : l'analyse n'est pas aveugle
    clair = client()
    for adresse in adresses:
        reponse = clair.get(adresse)
        assert reponse.status_code == 200, adresse
        if adresse.endswith(".js"):
            assert "javascript" in reponse.headers["content-type"], adresse


# ---------------------------------------------------------------------------------------------------
# Hors ligne, sans innerHTML, libelles de statut
# ---------------------------------------------------------------------------------------------------

def test_aucune_ressource_externe():
    """Hors ligne : aucun fichier de api/interface/ ne contient d'adresse web, de @import ni de url() vers l'exterieur."""
    for chemin in lister_fichiers_interface():
        texte = lire(chemin)
        assert "http://" not in texte, chemin
        assert "https://" not in texte, chemin
        assert "@import" not in texte, chemin
        assert re.search(r"url\(\s*['\"]?(?:https?:)?//", texte) is None, chemin
        assert re.search(r"""(?:src|href)\s*=\s*["']?\s*(?:https?:)?//""", texte) is None, chemin  # adresses « //hote/... »


def test_les_adresses_appelees_existent_dans_l_api():
    """Chaque adresse de l'objet ADRESSES (js/appels.js) correspond a une route de l'application FastAPI, parametres de chemin compris."""
    texte = lire(os.path.join(DOSSIER_INTERFACE, "js", "appels.js"))
    bloc = texte[texte.index("export const ADRESSES"):]
    bloc = bloc[:bloc.index("};")]
    adresses = re.findall(r':\s*"(/[^"]*)"', bloc)
    assert len(adresses) >= 6
    routes = set()
    for route in principal.app.routes:
        routes.add(route.path)
    for adresse in adresses:
        assert adresse in routes, f"adresse appelee par la page mais absente de l'API : {adresse}"


def test_aucun_innerhtml_ni_code_compact_dans_le_js():
    """Aucun `innerHTML` (ni outerHTML, insertAdjacentHTML, document.write) dans le JS ; pas de chaines .map/.filter/.reduce (code lisible pour des etudiants)."""
    interdits = ["innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", ".map(", ".filter(", ".reduce(", "eval("]
    for chemin in lister_fichiers_js():
        texte = lire(chemin)
        for motif in interdits:
            assert motif not in texte, f"{motif} dans {chemin}"


def test_les_libelles_de_statut_d_alerte_sont_ceux_de_donnees_demo():
    """Les quatre libelles ET explications de LIBELLES_STATUTS / EXPLICATIONS_STATUTS (src/donnees_demo.py) figurent mot pour mot dans le JavaScript."""
    js = ""
    for chemin in lister_fichiers_js():
        js = js + lire(chemin)
    assert len(dd.LIBELLES_STATUTS) == 4
    for libelle in dd.LIBELLES_STATUTS.values():
        assert f'"{libelle}"' in js, libelle
    for explication in dd.EXPLICATIONS_STATUTS.values():
        assert explication in js, explication


# ---------------------------------------------------------------------------------------------------
# Adresses ajoutees a l'API
# ---------------------------------------------------------------------------------------------------

def test_liste_des_moteurs_de_test():
    """GET /moteurs-test/FD001 : les 100 moteurs de test, tries, avec un statut « preenregistre » ; un sous-jeu inconnu repond 404."""
    reponse = client().get("/moteurs-test/FD001")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["sous_jeu"] == "FD001"
    assert len(corps["moteurs"]) == 100
    assert corps["moteurs"] == sorted(corps["moteurs"])
    assert corps["statuts"][0]["statut"] == principal.STATUT_PREENREGISTRE
    assert client().get("/moteurs-test/FD009").status_code == 404


def test_rul_vraie_par_cycle_suit_les_cycles_renvoyes():
    """rul_vraie_par_cycle : une valeur par cycle renvoye, derniere valeur = rul_vraie_dernier_cycle = celle de inf.verite_moteur ; avec cycle_debut / cycle_fin la liste suit les cycles renvoyes."""
    moteur = inf.mesures_moteur_test("FD001", 1)
    verite = inf.verite_moteur(moteur["mesures"], moteur["rul_finale"])
    vraies = {}
    for _indice, ligne in verite.iterrows():
        vraies[int(ligne["time_cycles"])] = float(ligne["rul_vraie"])

    complet = client().get("/moteurs-test/FD001/1").json()
    assert len(complet["rul_vraie_par_cycle"]) == complet["nb_cycles"] == len(complet["mesures"])
    assert complet["rul_vraie_par_cycle"][-1] == complet["rul_vraie_dernier_cycle"] == vraies[complet["nb_cycles"]]

    partiel = client().get("/moteurs-test/FD001/1", params={"cycle_debut": 10, "cycle_fin": 20}).json()
    assert partiel["nb_cycles"] == 11
    assert len(partiel["rul_vraie_par_cycle"]) == 11
    attendu = []
    for cycle in range(10, 21):
        attendu.append(vraies[cycle])
    assert partiel["rul_vraie_par_cycle"] == attendu
    assert partiel["rul_vraie_dernier_cycle"] == vraies[20]


# ---------------------------------------------------------------------------------------------------
# Lanceur
# ---------------------------------------------------------------------------------------------------

def charger_lanceur():
    """
    Importe scripts/lancer_interface.py comme un module (scripts/ n'est pas un paquet), sans rien lancer.

    Returns
    -------
    module
        Le module du lanceur.
    """
    specification = importlib.util.spec_from_file_location("lancer_interface", CHEMIN_LANCEUR)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def test_le_lanceur_analyse_ses_arguments_et_construit_l_adresse():
    """L'analyse des arguments (port, --sans-navigateur) et la construction de l'adresse marchent, sans lancer ni serveur ni navigateur."""
    lanceur = charger_lanceur()
    par_defaut = lanceur.analyser_arguments([])
    assert par_defaut.port == 8000
    assert par_defaut.sans_navigateur is False
    choisi = lanceur.analyser_arguments(["--port", "8765", "--sans-navigateur"])
    assert choisi.port == 8765
    assert choisi.sans_navigateur is True
    assert lanceur.adresse_interface(8765) == "http://127.0.0.1:8765/"


def test_le_lanceur_refuse_un_port_deja_pris():
    """Port deja pris : `port_libre` le dit, et `main` renvoie 2 sans rien lancer (ni serveur, ni navigateur)."""
    lanceur = charger_lanceur()
    prise = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    prise.bind((lanceur.HOTE, 0))
    prise.listen(1)
    try:
        port = prise.getsockname()[1]
        assert lanceur.port_libre(port) is False
        assert lanceur.main(["--port", str(port), "--sans-navigateur"]) == 2
    finally:
        prise.close()
    assert lanceur.port_libre(port) is True


# ---------------------------------------------------------------------------------------------------
# Corrections de la relecture : type MIME, journal, hors ligne
# ---------------------------------------------------------------------------------------------------

def test_les_modules_js_sont_servis_en_text_javascript_meme_si_le_registre_dit_autre_chose():
    """Le type .js est impose avant le montage (Windows peut lire text/plain) : meme apres avoir force un autre type, le serveur annonce du JavaScript."""
    assert principal.mimetypes is mimetypes  # le module API pose bien le type
    assert mimetypes.guess_type("module.js")[0] in ("text/javascript", "application/javascript")
    reponse = client().get("/interface/js/principal.js")
    assert "javascript" in reponse.headers["content-type"]


def test_les_fichiers_de_la_page_ne_sont_pas_journalises_comme_appels_de_l_api(tmp_path, monkeypatch):
    """/interface/... n'ajoute aucune ligne « appel_api » au journal ; /sante en ajoute une (le reste du journal ne change pas)."""
    monkeypatch.setenv(journal_module().VARIABLE_ENV_DOSSIER, os.path.join(str(tmp_path), "journal"))
    clair = client()
    clair.get("/interface/")
    clair.get("/interface/js/principal.js")
    clair.get("/interface/style.css")
    adresses = []
    for evenement in journal_module().lire_derniers(50):
        if evenement.get("type") == "appel_api":
            adresses.append(evenement.get("adresse"))
    for adresse in adresses:
        assert not str(adresse).startswith("/interface"), adresses
    clair.get("/moteurs-test/FD001")
    adresses = []
    for evenement in journal_module().lire_derniers(50):
        if evenement.get("type") == "appel_api":
            adresses.append(evenement.get("adresse"))
    assert "/moteurs-test/FD001" in adresses


def journal_module():
    """
    Renvoie le module src.journal (importe ici : le test reste lisible).

    Returns
    -------
    module
        src.journal.
    """
    from src import journal

    return journal


def test_le_js_n_a_plus_de_fonction_inutilisee_de_mouvement_et_garde_aria_disabled():
    """Les controles du rejeu sont grises par aria-disabled (le focus reste) : le JS n'utilise plus `.disabled =` sur les boutons du rejeu."""
    texte = lire(os.path.join(DOSSIER_INTERFACE, "js", "suivi.js"))
    assert "aria-disabled" in texte
    assert ".disabled =" not in texte
