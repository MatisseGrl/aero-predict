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
import json
import mimetypes
import os
import re
import socket
import subprocess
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


# ---------------------------------------------------------------------------------------------------
# Configuration de l'adresse de l'API, deploiement Vercel, supervision
# ---------------------------------------------------------------------------------------------------

CHEMIN_SCRIPT_VERCEL = os.path.join(DOSSIER_INTERFACE, "construire_config_vercel.sh")


def lancer_script_vercel(tmp_path, url):
    """
    Lance construire_config_vercel.sh avec `sh`, dans un dossier temporaire, avec AERO_PREDICT_URL_API = url (None : variable absente).

    Parameters
    ----------
    tmp_path : pathlib.Path
        Dossier temporaire (le script y est copie : config.json s'ecrit a cote de lui).
    url : str ou None
        La valeur de la variable.

    Returns
    -------
    tuple (subprocess.CompletedProcess, str)
        Le resultat du processus et le chemin du config.json qu'il aurait ecrit.
    """
    import shutil

    dossier = str(tmp_path)
    shutil.copy(CHEMIN_SCRIPT_VERCEL, os.path.join(dossier, "construire_config_vercel.sh"))
    environnement = dict(os.environ)
    environnement.pop("AERO_PREDICT_URL_API", None)
    if url is not None:
        environnement["AERO_PREDICT_URL_API"] = url
    resultat = subprocess.run(["sh", "construire_config_vercel.sh"], cwd=dossier, env=environnement, capture_output=True, text=True, timeout=30)
    return resultat, os.path.join(dossier, "config.json")


def test_config_json_du_depot_est_vide_et_valide():
    """config.json du depot vaut {"adresse_api": ""} (meme serveur : le cas local, hors ligne) et il est servi."""
    contenu = json.loads(lire(os.path.join(DOSSIER_INTERFACE, "config.json")))
    assert contenu == {"adresse_api": ""}
    assert client().get("/interface/config.json").json() == {"adresse_api": ""}


def test_vercel_json_est_valide_et_sans_schema():
    """vercel.json : JSON valide, framework nul, dossier de sortie « . », commande de construction du script ; pas de $schema (adresse web)."""
    contenu = json.loads(lire(os.path.join(DOSSIER_INTERFACE, "vercel.json")))
    assert contenu["framework"] is None
    assert contenu["outputDirectory"] == "."
    assert contenu["buildCommand"] == "sh construire_config_vercel.sh"
    assert "$schema" not in contenu
    assert os.path.exists(CHEMIN_SCRIPT_VERCEL)


def test_le_script_vercel_ecrit_config_json_et_enleve_la_barre_finale(tmp_path):
    """Adresse valide (avec barres finales) : code 0, config.json avec l'adresse sans barre finale."""
    resultat, chemin = lancer_script_vercel(tmp_path, "https://api.exemple.io//")
    assert resultat.returncode == 0, resultat.stderr
    assert json.loads(lire(chemin)) == {"adresse_api": "https://api.exemple.io"}


def test_le_script_vercel_refuse_une_adresse_vide_http_ou_dangereuse(tmp_path):
    """Variable absente, vide, en http, sans serveur ou avec un guillemet : code 1, message sur la sortie d'erreur, config.json non ecrit."""
    cas = [None, "", "http://api.exemple.io", "ftp://api.exemple.io", "https://", 'https://api.exemple.io/"x', "https://api exemple.io",
           "https://api.exemple.io\n", "https://api.exemple.io\r", "https://api.exemple.io\t", "https://api.exemple.io\x01",
           "https://api.exemple.io\nhttps://autre.io", "https://u:mdp@api.exemple.io", "https://api.exemple.io/v1",
           "https://api.exemple.io?x=1", "https://api.exemple.io#x", "https://-api.exemple.io", "https://api.exemple.io:port"]
    numero_cas = 0
    for url in cas:
        sous_dossier = tmp_path / ("cas" + str(numero_cas))
        sous_dossier.mkdir()
        numero_cas = numero_cas + 1
        resultat, chemin = lancer_script_vercel(sous_dossier, url)
        assert resultat.returncode == 1, (url, resultat.stdout)
        assert "Erreur" in resultat.stderr, url
        assert not os.path.exists(chemin), url


def test_le_script_vercel_refuse_un_config_json_en_lecture_seule(tmp_path):
    """config.json deja present en lecture seule : le script ne peut pas l'ecrire, code 1 et message clair (jamais un faux succes)."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("l'utilisateur root peut ecrire dans un fichier en lecture seule : le cas ne se teste pas ici")
    chemin = os.path.join(str(tmp_path), "config.json")
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write('{"adresse_api": ""}\n')
    os.chmod(chemin, 0o444)
    resultat, _chemin = lancer_script_vercel(tmp_path, "https://api.exemple.io")
    assert resultat.returncode == 1 and "Erreur" in resultat.stderr
    assert json.loads(lire(chemin)) == {"adresse_api": ""}  # l'ancien fichier est intact


def test_les_fichiers_de_deploiement_ne_sont_pas_servis_en_local():
    """vercel.json et construire_config_vercel.sh ne servent pas en demonstration locale : 404 ; config.json reste servi."""
    clair = client()
    assert clair.get("/interface/vercel.json").status_code == 404
    assert clair.get("/interface/construire_config_vercel.sh").status_code == 404
    assert clair.get("/interface/config.json").status_code == 200


def test_les_adresses_de_supervision_sont_dans_adresses_et_dans_l_api():
    """ADRESSES contient les routes de supervision, et elles existent dans l'application."""
    texte = lire(os.path.join(DOSSIER_INTERFACE, "js", "appels.js"))
    for adresse in ["/supervision/alertes", "/supervision/journal"]:
        assert f'"{adresse}"' in texte
        chemins = []
        for route in principal.app.routes:
            chemins.append(route.path)
        assert adresse in chemins


def test_aucune_valeur_qui_ressemble_a_une_cle_dans_l_interface():
    """Regle : aucun fichier de l'interface n'affecte a une variable dont le nom contient « cle » un texte litteral d'au moins 16 caracteres avec au moins un chiffre (une vraie cle en a). Les noms d'entrees de sessionStorage n'ont pas de chiffre : ils ne comptent pas. Pas de localStorage."""
    motif = re.compile(r"""\b\w*[cC][lL][eE]\w*\s*[:=]\s*["']([A-Za-z0-9_\-]{16,})["']""")
    for chemin in lister_fichiers_interface():
        texte = lire(chemin)
        assert "localStorage" not in texte, chemin
        for trouve in motif.finditer(texte):
            assert re.search(r"[0-9]", trouve.group(1)) is None, f"valeur qui ressemble a une cle dans {chemin} : {trouve.group(0)[:40]}"
    # la regle n'est pas aveugle : elle reconnait une affectation du type cle = "abcd1234abcd1234abcd"
    assert motif.search('const cleSecrete = "abcd1234abcd1234abcd";') is not None
    appels = lire(os.path.join(DOSSIER_INTERFACE, "js", "appels.js"))
    assert "sessionStorage" in appels and "X-API-Key" in appels
    page = lire(os.path.join(DOSSIER_INTERFACE, "index.html"))
    for identifiant in ["sup-cle", "sup-cle-consultation"]:
        champ = re.search(r'<input[^>]*id="' + identifiant + r'"[^>]*>', page)
        assert champ is not None and 'type="password"' in champ.group(0) and 'autocomplete="new-password"' in champ.group(0)


# ---------------------------------------------------------------------------------------------------
# Structure de la page refondue : six onglets, quatre feuilles de style, jetons de couleur, adresses de l'historique
# ---------------------------------------------------------------------------------------------------

ONGLETS_ATTENDUS = ["suivi", "banc", "comparaison", "explication", "historique", "supervision"]
FEUILLES_ATTENDUES = ["style.css", "style-onglets.css", "style-banc.css", "style-historique.css"]


def test_la_page_a_six_onglets_dans_l_ordre_avec_leurs_panneaux():
    """Six onglets ARIA dans l'ordre Diagnostic, Banc d'essai, Modeles, Explication, Historique, Supervision ; chacun pointe vers son panneau, le panneau vers son onglet ; un seul onglet selectionne, les autres panneaux caches ; ids uniques."""
    page = lire(os.path.join(DOSSIER_INTERFACE, "index.html"))
    identifiants = re.findall(r'\bid="([^"]+)"', page)
    assert len(identifiants) == len(set(identifiants)), "identifiant en double dans index.html"
    boutons = re.findall(r'<button[^>]*role="tab"[^>]*>', page)
    assert len(boutons) == 6
    trouves = []
    selectionnes = 0
    for bouton in boutons:
        identifiant = re.search(r'\bid="onglet-([a-z]+)"', bouton).group(1)
        trouves.append(identifiant)
        assert f'aria-controls="panneau-{identifiant}"' in bouton
        if 'aria-selected="true"' in bouton:
            selectionnes = selectionnes + 1
        panneau = re.search(r'<section[^>]*id="panneau-' + identifiant + r'"[^>]*>', page)
        assert panneau is not None, identifiant
        assert 'role="tabpanel"' in panneau.group(0)
        assert f'aria-labelledby="onglet-{identifiant}"' in panneau.group(0)
        if identifiant != "suivi":
            assert "hidden" in panneau.group(0), f"le panneau {identifiant} devrait etre cache au chargement"
    assert trouves == ONGLETS_ATTENDUS
    assert selectionnes == 1
    noms = re.findall(r'role="tab"[^>]*>([^<]+)</button>', page)
    assert noms == ["Diagnostic", "Banc d'essai", "Modèles", "Explication", "Historique", "Supervision"]


def test_les_quatre_feuilles_de_style_sont_liees_et_servies_dans_l_ordre():
    """index.html lie style.css puis les trois feuilles d'onglets, et chacune est servie en text/css."""
    page = lire(os.path.join(DOSSIER_INTERFACE, "index.html"))
    liees = re.findall(r'<link rel="stylesheet" href="([^"]+)"', page)
    assert liees == FEUILLES_ATTENDUES
    clair = client()
    for nom in FEUILLES_ATTENDUES:
        reponse = clair.get("/interface/" + nom)
        assert reponse.status_code == 200 and "text/css" in reponse.headers["content-type"], nom


def test_chaque_identifiant_cherche_par_le_js_existe_dans_la_page():
    """Chaque getElementById("...") litteral et chaque id de la table des elements de suivi.js existe dans index.html (ou est pose par le JS)."""
    page = lire(os.path.join(DOSSIER_INTERFACE, "index.html"))
    identifiants = set(re.findall(r'\bid="([^"]+)"', page))
    cherches = set()
    for chemin in lister_fichiers_js():
        texte = lire(chemin)
        for trouve in re.findall(r'getElementById\(\s*"([^"]+)"\s*\)', texte):
            cherches.add(trouve)
    suivi = lire(os.path.join(DOSSIER_INTERFACE, "js", "suivi.js"))
    debut = suivi.index("heroCycle:")
    bloc = suivi[debut:debut + 3000]
    for trouve in re.findall(r':\s*"([a-z][a-z0-9-]+)"', bloc[:bloc.index("};")]):
        cherches.add(trouve)
    assert len(cherches) >= 20
    manquants = []
    for identifiant in sorted(cherches):
        if identifiant not in identifiants:
            manquants.append(identifiant)
    assert manquants == [], f"identifiants cherches par le JS et absents de la page : {manquants}"


def test_aucune_couleur_en_dur_ni_ombre_dans_les_feuilles_de_style():
    """Direction artistique : les couleurs sont des jetons de :root ; hors de :root, aucun #hex ni rgb()/hsl() ; pas d'ombre portee ; aucune couleur en dur non plus dans le JS."""
    for nom in FEUILLES_ATTENDUES:
        texte = re.sub(r"/\*.*?\*/", "", lire(os.path.join(DOSSIER_INTERFACE, nom)), flags=re.DOTALL)
        if nom == "style.css":
            texte = texte[texte.index("}", texte.index(":root")) + 1:]
        assert re.search(r"#[0-9a-fA-F]{3,8}\b", texte) is None, f"couleur en dur dans {nom}"
        assert re.search(r"\b(?:rgb|rgba|hsl|hsla)\(", texte) is None, f"couleur fonctionnelle dans {nom}"
        assert "box-shadow" not in texte and "text-shadow" not in texte, f"ombre dans {nom}"
        assert "text-transform" not in texte, f"libelle force en capitales dans {nom}"
    for chemin in lister_fichiers_js():
        brut = re.sub(r"//[^\n]*", "", lire(chemin))
        assert re.search(r"""["']#[0-9a-fA-F]{3,8}["']""", brut) is None, f"couleur en dur dans {chemin}"


def test_les_adresses_de_l_historique_sont_dans_adresses_et_dans_l_api():
    """ADRESSES contient GET /historique (liste) et GET /historique/{id_moteur} (detail), et l'API les expose."""
    texte = lire(os.path.join(DOSSIER_INTERFACE, "js", "appels.js"))
    chemins = []
    for route in principal.app.routes:
        chemins.append(route.path)
    for adresse in ["/historique", "/historique/{id_moteur}"]:
        assert f'"{adresse}"' in texte
        assert adresse in chemins


def test_la_cle_du_modele_retenu_et_les_cles_deep_learning_sont_identiques_dans_les_modules_purs():
    """pur.js, pur_banc.js et pur_onglets.js n'importent rien (Node les charge seuls) : les constantes qu'ils recopient doivent rester identiques."""
    pur = lire(os.path.join(DOSSIER_INTERFACE, "js", "pur.js"))
    banc = lire(os.path.join(DOSSIER_INTERFACE, "js", "pur_banc.js"))
    onglets = lire(os.path.join(DOSSIER_INTERFACE, "js", "pur_onglets.js"))
    retenu = 'export const CLE_MODELE_RETENU = "lstm";'
    assert retenu in pur and retenu in banc
    cles = re.search(r"CLES_DEEP\w* = (\[[^\]]*\]);", pur).group(1)
    assert re.search(r"CLES_DEEP\w* = (\[[^\]]*\]);", banc).group(1) == cles
    assert re.search(r"CLES_DEEP\w* = (\[[^\]]*\]);", onglets).group(1) == cles
    # les modules a DOM n'ont plus leur propre copie : ils importent la constante de pur.js
    for nom in ["suivi.js", "comparaison.js", "historique.js"]:
        texte = lire(os.path.join(DOSSIER_INTERFACE, "js", nom))
        assert 'const CLE_MODELE_RETENU' not in texte, nom
        assert re.search(r"import \{[^}]*CLE_MODELE_RETENU[^}]*\} from \"\./pur\.js\"", texte, re.DOTALL), nom


def test_les_constantes_recopiees_dans_le_js_valent_celles_du_serveur():
    """Le plafond de la RUL (125) et le seuil du banc d'essai (30) sont ecrits cote JS : ils doivent rester egaux a src/contrat_predictions.py et src/alertes.py."""
    from src.alertes import SEUIL_ALERTE_DEFAUT
    from src.contrat_predictions import PLAFOND_RUL
    dossier = os.path.join(DOSSIER_INTERFACE, "js")
    pur = lire(os.path.join(dossier, "pur.js"))
    banc = lire(os.path.join(dossier, "pur_banc.js"))
    historique = lire(os.path.join(dossier, "pur_historique.js"))
    assert int(re.search(r"export const RUL_PLAFOND = (\d+);", pur).group(1)) == PLAFOND_RUL
    assert float(re.search(r"export const SEUIL_BANC = (\d+);", banc).group(1)) == SEUIL_ALERTE_DEFAUT
    assert int(re.search(r"const PLAFOND_ECHELLE = (\d+);", historique).group(1)) == PLAFOND_RUL
    # une seule copie du plafond pour les modules a DOM : ils l'importent de pur.js
    for nom in ["suivi.js", "banc.js", "graphiques.js"]:
        texte = lire(os.path.join(dossier, nom))
        assert "const RUL_PLAFOND" not in texte, nom
    assert "const ECHELLE_RUBAN = RUL_PLAFOND;" in lire(os.path.join(dossier, "graphiques.js"))


def test_le_js_n_a_aucun_operateur_ternaire():
    """Regle du depot : code non condense, donc if/else explicite et jamais `a ? b : c` (les textes entre guillemets et les commentaires sont ignores)."""
    for chemin in lister_fichiers_js():
        for numero, ligne in enumerate(lire(chemin).split("\n"), start=1):
            code = re.sub(r'"(?:[^"\\]|\\.)*"', '""', ligne)
            code = re.sub(r"'(?:[^'\\]|\\.)*'", "''", code)
            code = re.sub(r"//.*$", "", code)
            code = re.sub(r"/\*.*?\*/", "", code)
            if code.strip().startswith("*"):
                continue
            assert " ? " not in code, f"operateur ternaire dans {chemin}:{numero}"


def test_chaque_script_node_de_l_interface_est_lance_par_un_test_python():
    """Chaque tests/test_interface_pur*.mjs est cite par un fichier de test Python : un script Node oublie ne serait jamais execute."""
    dossier = os.path.join(RACINE_DEPOT, "tests")
    textes = ""
    for nom in os.listdir(dossier):
        if nom.endswith(".py"):
            textes = textes + lire(os.path.join(dossier, nom))
    scripts = []
    for nom in os.listdir(dossier):
        if nom.startswith("test_interface_pur") and nom.endswith(".mjs"):
            scripts.append(nom)
    assert len(scripts) >= 4
    for nom in scripts:
        assert nom in textes, f"{nom} n'est lance par aucun test Python"
