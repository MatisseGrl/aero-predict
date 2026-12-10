"""
Verification de bout en bout de l'API Aero Predict : demarre le service, l'interroge comme un client, puis l'arrete.

Pourquoi ce script ? Les tests unitaires appellent l'API en memoire. Ici, on la lance vraiment (uvicorn dans un
sous-processus, sur un port libre) et on fait de vraies requetes HTTP, comme le fera un client en ligne. Le meme
script verifie aussi un service deja lance (une image Docker, un Space Hugging Face) avec --url.

Appels faits, sur le moteur 1 du jeu de test de FD001 (obtenu par GET /moteurs-test/FD001/1, le serveur lit son fichier : ce script
ne construit aucun chemin de fichier de test, regle EX-10) :
  1. GET /sante et GET /docs doivent repondre 200 ;
  2. POST /predire sans origine, sous-jeu FD001 ;
  3. POST /predire avec origine connue, sous-jeu FD001 (la reponse doit contenir xgboost_phase3 et lightgbm, sauf --sans-arbres) ;
  4. POST /predire en detection automatique du sous-jeu (sans origine) ;
  5. POST /predire sur un suivi qui commence au cycle 11 (le premier vol n'est pas connu), en detection automatique.
Chaque reponse doit contenir au moins un modele, et chaque RUL doit etre un nombre fini. Sinon, le script s'arrete avec le code 1.
Controles ajoutes : GET / redirige vers /interface/ et GET /interface/ repond 200 en HTML avec lang="fr" (option
--sans-interface pour une API sans interface) ; avec --securite : lecture ouverte sans cle (200), /supervision/journal
refuse sans cle (401) et accepte la cle de supervision (200), requete preliminaire CORS (OPTIONS) acceptee depuis
l'origine autorisee et refusee (aucun en-tete) depuis une autre.

Usage :
    python scripts/verifier_api.py                          # lance l'API en local, la verifie, l'arrete
    python scripts/verifier_api.py --url http://localhost:7860   # verifie un service deja lance
    python scripts/verifier_api.py --url https://... --securite --origine-autorisee https://mon-interface.vercel.app
        # la cle de supervision est lue dans --cle-supervision, sinon dans la variable AERO_PREDICT_CLE_SUPERVISION
Seule la bibliotheque standard est utilisee pour interroger le service : le script tourne aussi sur une machine
qui n'a pas installe les dependances du projet (a condition d'utiliser --url).
"""

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DELAI_DEMARRAGE_S = 120  # attente maximale de /sante (l'image ou uvicorn peut mettre du temps a demarrer)
DELAI_REQUETE_S = 120  # le premier appel de prediction charge les modeles


def lire_moteur_un(base):
    """
    Demande au service les mesures brutes du moteur 1 du jeu de test de FD001 (GET /moteurs-test/FD001/1).

    Parameters
    ----------
    base : str
        Adresse de base du service (sans « / » final).

    Returns
    -------
    list
        Une liste de lignes ; chaque ligne est une liste de 26 nombres, directement utilisable comme « mesures ».

    Raises
    ------
    RuntimeError
        Si le service ne repond pas 200.
    """
    code, texte = appeler(base + "/moteurs-test/FD001/1")
    if code != 200:
        raise RuntimeError("GET /moteurs-test/FD001/1 : HTTP " + str(code) + " : " + texte[:300])
    return json.loads(texte)["mesures"]


def port_libre():
    """Demande au systeme un port TCP libre sur la machine locale et le renvoie."""
    prise = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    prise.bind(("127.0.0.1", 0))
    port = prise.getsockname()[1]
    prise.close()
    return port


def appeler(url, corps=None, entetes=None):
    """
    Fait une requete HTTP (GET sans corps, POST JSON avec un corps) et renvoie le code et le texte de la reponse.

    Parameters
    ----------
    url : str
        Adresse complete.
    corps : dict, optional
        Corps JSON a envoyer ; absent : requete GET.
    entetes : dict, optional
        En-tetes HTTP supplementaires (par exemple la cle d'API « X-API-Key ») ; absent : aucun.

    Returns
    -------
    tuple
        (code HTTP, texte de la reponse). Un refus du serveur (4xx, 5xx) est renvoye, pas leve.
    """
    if corps is None:
        requete = urllib.request.Request(url)
    else:
        donnees = json.dumps(corps).encode("utf-8")
        requete = urllib.request.Request(url, data=donnees, headers={"Content-Type": "application/json"})
    if entetes is not None:
        for nom in entetes:
            requete.add_header(nom, entetes[nom])
    try:
        with urllib.request.urlopen(requete, timeout=DELAI_REQUETE_S) as reponse:
            return reponse.status, reponse.read().decode("utf-8")
    except urllib.error.HTTPError as erreur:
        return erreur.code, erreur.read().decode("utf-8")


class SansRedirection(urllib.request.HTTPRedirectHandler):
    """Gestionnaire qui ne suit AUCUNE redirection : la reponse 3xx est alors levee comme une HTTPError, avec son en-tete Location."""

    def redirect_request(self, requete, fichier, code, message, entetes, nouvelle_adresse):
        """Refuse de construire la requete suivante (None) : la redirection est rendue telle quelle a l'appelant."""
        return None


def requete_brute(url, methode="GET", entetes=None, suivre=True):
    """
    Fait une requete HTTP et renvoie aussi les en-tetes de la reponse (utile pour la redirection et le CORS).

    Parameters
    ----------
    url : str
        Adresse complete.
    methode : str, optional
        « GET » ou « OPTIONS ».
    entetes : dict, optional
        En-tetes de la requete.
    suivre : bool, optional
        Faux pour ne pas suivre les redirections (on veut voir le 3xx).

    Returns
    -------
    tuple
        (code HTTP, texte, en-tetes de la reponse avec des noms en minuscules). Un refus du serveur est renvoye, pas leve.
    """
    requete = urllib.request.Request(url, method=methode)
    if entetes is not None:
        for nom in entetes:
            requete.add_header(nom, entetes[nom])
    ouvreur = urllib.request.build_opener()
    if not suivre:
        ouvreur = urllib.request.build_opener(SansRedirection())
    try:
        with ouvreur.open(requete, timeout=DELAI_REQUETE_S) as reponse:
            code = reponse.status
            texte = reponse.read().decode("utf-8", errors="replace")
            en_tetes = reponse.headers
    except urllib.error.HTTPError as erreur:
        code = erreur.code
        texte = erreur.read().decode("utf-8", errors="replace")
        en_tetes = erreur.headers
    minuscules = {}
    for nom in en_tetes.keys():
        minuscules[nom.lower()] = en_tetes[nom]
    return code, texte, minuscules


def verifier_interface(base):
    """
    Controle l'interface web servie par l'API : GET / redirige vers /interface/, et GET /interface/ est une page HTML en francais.

    Parameters
    ----------
    base : str
        Adresse de base du service.

    Returns
    -------
    list
        Les problemes trouves (liste vide si tout passe).
    """
    problemes = []
    code, _, en_tetes = requete_brute(base + "/", suivre=False)
    destination = en_tetes.get("location", "")
    print("--- GET / : HTTP " + str(code) + ", redirection vers " + destination)
    if code not in (301, 302, 303, 307, 308) or not destination.rstrip("/").endswith("/interface"):
        problemes.append("GET / : redirection vers /interface/ attendue, recu HTTP " + str(code) + " " + destination)
    code, texte, _ = requete_brute(base + "/interface/")
    print("--- GET /interface/ : HTTP " + str(code))
    if code != 200:
        problemes.append("GET /interface/ : HTTP " + str(code) + " au lieu de 200")
    elif 'lang="fr"' not in texte:
        problemes.append('GET /interface/ : la page ne contient pas lang="fr"')
    return problemes


def verifier_securite(base, cle_supervision, origine_autorisee):
    """
    Controle la securite d'un service configure comme en production : lecture ouverte, supervision protegee, CORS.

    Parameters
    ----------
    base : str
        Adresse de base du service.
    cle_supervision : str ou None
        La cle de supervision du service ; None : les controles qui en ont besoin sont comptes comme des problemes.
    origine_autorisee : str ou None
        L'origine CORS autorisee par le service ; None : le controle CORS est compte comme un probleme.

    Returns
    -------
    list
        Les problemes trouves (liste vide si tout passe). Ni la cle ni sa valeur ne sont affichees.
    """
    problemes = []
    code, _ = appeler(base + "/modeles")
    print("--- securite : lecture ouverte sans cle (GET /modeles) : HTTP " + str(code))
    if code != 200:
        problemes.append("securite : GET /modeles sans cle : HTTP " + str(code) + " au lieu de 200 (la lecture doit rester ouverte)")

    code, _ = appeler(base + "/supervision/journal")
    print("--- securite : /supervision/journal sans cle : HTTP " + str(code))
    if code != 401:
        problemes.append("securite : /supervision/journal sans cle : HTTP " + str(code) + " au lieu de 401")
    if cle_supervision is None or cle_supervision == "":
        problemes.append("securite : aucune cle de supervision donnee (--cle-supervision ou AERO_PREDICT_CLE_SUPERVISION)")
    else:
        code, _ = appeler(base + "/supervision/journal", None, {"X-API-Key": cle_supervision})
        print("--- securite : /supervision/journal avec la cle : HTTP " + str(code))
        if code != 200:
            problemes.append("securite : /supervision/journal avec la cle : HTTP " + str(code) + " au lieu de 200")

    if origine_autorisee is None or origine_autorisee == "":
        problemes.append("securite : aucune origine autorisee donnee (--origine-autorisee)")
        return problemes
    demande = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type,x-api-key"}
    entetes_autorisee = dict(demande)
    entetes_autorisee["Origin"] = origine_autorisee
    code, _, en_tetes = requete_brute(base + "/predire", "OPTIONS", entetes_autorisee)
    recu = en_tetes.get("access-control-allow-origin")
    print("--- securite : requete preliminaire depuis l'origine autorisee : HTTP " + str(code) + ", allow-origin " + str(recu))
    if recu != origine_autorisee:
        problemes.append("securite : l'origine autorisee devrait recevoir access-control-allow-origin = " + origine_autorisee + ", recu " + str(recu))
    entetes_autre = dict(demande)
    entetes_autre["Origin"] = "https://autre-origine.invalid"
    code, _, en_tetes = requete_brute(base + "/predire", "OPTIONS", entetes_autre)
    recu = en_tetes.get("access-control-allow-origin")
    print("--- securite : requete preliminaire depuis une autre origine : HTTP " + str(code) + ", allow-origin " + str(recu))
    if recu is not None:
        problemes.append("securite : une autre origine ne doit recevoir aucun access-control-allow-origin, recu " + str(recu))
    return problemes


def attendre_sante(base, processus=None):
    """
    Attend que GET /sante reponde 200, jusqu'a DELAI_DEMARRAGE_S secondes.

    Parameters
    ----------
    base : str
        Adresse de base du service (sans « / » final).
    processus : subprocess.Popen, optional
        Le serveur lance par ce script : s'il s'arrete avant de repondre, on abandonne tout de suite.

    Returns
    -------
    dict
        Le corps JSON de /sante.

    Raises
    ------
    RuntimeError
        Si le service ne repond pas a temps ou s'est arrete.
    """
    debut = time.time()
    while time.time() - debut < DELAI_DEMARRAGE_S:
        if processus is not None and processus.poll() is not None:
            raise RuntimeError("Le serveur s'est arrete avant de repondre (code " + str(processus.returncode) + ").")
        try:
            code, texte = appeler(base + "/sante")
            if code == 200:
                return json.loads(texte)
        except (urllib.error.URLError, ConnectionError, OSError):
            pass  # le serveur n'ecoute pas encore : on reessaie
        time.sleep(1.0)
    raise RuntimeError("Pas de reponse de " + base + "/sante en " + str(DELAI_DEMARRAGE_S) + " s.")


def verifier_prediction(nom, base, corps, mode_attendu=None, modeles_attendus=None):
    """
    Envoie un POST /predire, affiche la reponse et verifie que chaque RUL est un nombre fini.

    Parameters
    ----------
    nom : str
        Nom du cas, pour l'affichage.
    base : str
        Adresse de base du service.
    corps : dict
        Corps JSON de la requete.
    mode_attendu : str, optional
        Si donne, le champ « mode » de la reponse doit lui etre egal.
    modeles_attendus : list de str, optional
        Si donne, chacune de ces cles de modele doit figurer dans « modeles » de la reponse (sinon : un probleme).

    Returns
    -------
    list
        Les problemes trouves (liste vide si le cas passe).
    """
    problemes = []
    debut = time.time()
    code, texte = appeler(base + "/predire", corps)
    duree = time.time() - debut
    print("--- " + nom + " : HTTP " + str(code) + " en " + format(duree, ".2f") + " s")
    if code != 200:
        problemes.append(nom + " : HTTP " + str(code) + " au lieu de 200 : " + texte[:300])
        print(texte[:300])
        return problemes
    reponse = json.loads(texte)
    print("    sous-jeu " + str(reponse.get("sous_jeu")) + " (" + str(reponse.get("raison_sous_jeu")) + "), mode "
          + str(reponse.get("mode")) + ", " + str(reponse.get("nb_cycles_recus")) + " cycles recus")
    if mode_attendu is not None and reponse.get("mode") != mode_attendu:
        problemes.append(nom + " : mode " + str(reponse.get("mode")) + " au lieu de " + mode_attendu)
    modeles = reponse.get("modeles", {})
    if len(modeles) == 0:
        problemes.append(nom + " : aucun modele dans la reponse")
    if modeles_attendus is not None:
        for cle in modeles_attendus:
            if cle not in modeles:
                problemes.append(nom + " : le modele « " + cle + " » est attendu et absent de la reponse")
    for cle in modeles:
        rul = modeles[cle].get("rul")
        print("    " + cle + " : RUL " + str(rul))
        valide = isinstance(rul, (int, float)) and math.isfinite(rul)
        if not valide:
            problemes.append(nom + " : RUL non finie pour " + cle + " (" + str(rul) + ")")
    return problemes


# modeles a arbres que l'image Docker embarque et doit servir en mode « origine connue » (le Random Forest, lourd, n'y est pas)
ARBRES_ATTENDUS_ORIGINE_CONNUE = ["xgboost_phase3", "lightgbm"]


def verifier(base, avec_interface=True, securite=False, cle_supervision=None, origine_autorisee=None, arbres_attendus=True):
    """
    Passe tous les controles sur le service qui repond a l'adresse `base`.

    Parameters
    ----------
    base : str
        Adresse de base du service (sans « / » final).
    avec_interface : bool, optional
        Vrai : controle aussi la redirection de / et la page /interface/.
    securite : bool, optional
        Vrai : controle aussi la lecture ouverte, la supervision protegee et le CORS (service configure comme en production).
    cle_supervision, origine_autorisee : str, optional
        La cle de supervision et l'origine CORS du service, pour les controles de securite.
    arbres_attendus : bool, optional
        Vrai (defaut) : le mode origine connue doit servir XGBoost et LightGBM (image Docker, depot complet). Faux pour un
        service lance sans ces modeles (option --sans-arbres).

    Returns
    -------
    list
        Les problemes trouves (liste vide si tout passe).
    """
    problemes = []
    attendus = None
    if arbres_attendus:
        attendus = ARBRES_ATTENDUS_ORIGINE_CONNUE
    sante = attendre_sante(base)
    print("--- /sante : " + json.dumps(sante, ensure_ascii=False)[:400])
    if sante.get("statut") not in ("ok", "degrade"):
        problemes.append("/sante : statut inattendu " + str(sante.get("statut")))
    code, _ = appeler(base + "/docs")
    print("--- /docs : HTTP " + str(code))
    if code != 200:
        problemes.append("/docs : HTTP " + str(code))
    lignes = lire_moteur_un(base)
    print("--- moteur 1 de FD001 : " + str(len(lignes)) + " cycles")
    problemes = problemes + verifier_prediction(
        "sans origine, FD001", base, {"sous_jeu": "FD001", "origine_connue": False, "mesures": lignes}, "sans_origine")
    problemes = problemes + verifier_prediction(
        "origine connue, FD001", base, {"sous_jeu": "FD001", "origine_connue": True, "mesures": lignes}, "origine_connue", attendus)
    problemes = problemes + verifier_prediction(
        "auto (sous-jeu detecte)", base, {"sous_jeu": "auto", "origine_connue": False, "mesures": lignes}, "sans_origine")
    problemes = problemes + verifier_prediction(
        "suivi qui commence au cycle 11, auto", base,
        {"sous_jeu": "auto", "origine_connue": False, "mesures": lignes[10:]}, "sans_origine")
    if avec_interface:
        problemes = problemes + verifier_interface(base)
    if securite:
        problemes = problemes + verifier_securite(base, cle_supervision, origine_autorisee)
    return problemes


def lancer_serveur_local(port, dossier_journal, niveau_journal="info", environnement_supplementaire=None):
    """
    Lance uvicorn (api.principal:app) dans un sous-processus, depuis la racine du depot.

    Parameters
    ----------
    port : int
        Port d'ecoute (127.0.0.1).
    dossier_journal : str
        Dossier du journal : temporaire, pour ne rien ecrire dans sorties/ (la base SQLite y est creee aussi).
    niveau_journal : str, optional
        Niveau de journal d'uvicorn (« info » par defaut ; « warning » pour un serveur silencieux).
    environnement_supplementaire : dict, optional
        Variables d'environnement ajoutees au serveur (par exemple la configuration de securite d'un essai).

    Returns
    -------
    subprocess.Popen
        Le processus du serveur.
    """
    environnement = dict(os.environ)
    environnement["AERO_PREDICT_DOSSIER_JOURNAL"] = dossier_journal
    # la base SQLite (src/base_donnees.py) est jetable comme le journal : un essai n'ecrit rien dans sorties/base/
    environnement["AERO_PREDICT_BASE"] = os.path.join(dossier_journal, "aero_predict.sqlite3")
    if environnement_supplementaire is not None:
        for nom in environnement_supplementaire:
            environnement[nom] = environnement_supplementaire[nom]
    commande = [sys.executable, "-m", "uvicorn", "api.principal:app", "--host", "127.0.0.1", "--port", str(port),
                "--log-level", niveau_journal]
    return subprocess.Popen(commande, cwd=RACINE, env=environnement)


def main():
    """Point d'entree : verifie un service existant (--url) ou lance l'API en local, puis rend le code de sortie (0 = tout passe)."""
    analyseur = argparse.ArgumentParser(description="Verifie l'API Aero Predict de bout en bout.")
    analyseur.add_argument("--url", default=None, help="adresse d'un service deja lance (sinon : lance l'API en local)")
    analyseur.add_argument("--sans-interface", action="store_true",
                           help="par defaut, controle aussi que / redirige vers /interface/ et que /interface/ est la page web de l'API (HTML, lang=fr) ; cette option saute ce controle (API sans interface web)")
    analyseur.add_argument("--sans-arbres", action="store_true",
                           help="par defaut, exige que le mode origine connue serve XGBoost et LightGBM ; cette option saute ce controle (service lance sans ces modeles)")
    analyseur.add_argument("--securite", action="store_true",
                           help="controle aussi la lecture ouverte, la supervision protegee par cle et le CORS")
    analyseur.add_argument("--cle-supervision", default=None,
                           help="cle de supervision du service (defaut : variable AERO_PREDICT_CLE_SUPERVISION)")
    analyseur.add_argument("--origine-autorisee", default=None, help="origine CORS que le service autorise (avec --securite)")
    arguments = analyseur.parse_args()

    cle = arguments.cle_supervision
    if cle is None:
        cle = os.environ.get("AERO_PREDICT_CLE_SUPERVISION")
    if arguments.securite and arguments.origine_autorisee is None:
        analyseur.error("--securite demande --origine-autorisee")

    processus = None
    dossier = None
    try:
        if arguments.url is not None:
            base = arguments.url.rstrip("/")
        else:
            port = port_libre()
            dossier = tempfile.TemporaryDirectory()
            supplement = None
            if arguments.securite:
                # service local configure comme en production, pour l'essai : la cle et l'origine sont celles du controle
                supplement = {"AERO_PREDICT_ENVIRONNEMENT": "production", "AERO_PREDICT_CLE_SUPERVISION": cle or "",
                              "AERO_PREDICT_ORIGINES_CORS": arguments.origine_autorisee}
            processus = lancer_serveur_local(port, dossier.name, environnement_supplementaire=supplement)
            base = "http://127.0.0.1:" + str(port)
            attendre_sante(base, processus)
        problemes = verifier(base, not arguments.sans_interface, arguments.securite, cle, arguments.origine_autorisee,
                             not arguments.sans_arbres)
    except (RuntimeError, OSError, ValueError) as erreur:
        problemes = ["echec : " + str(erreur)]
    finally:
        if processus is not None:
            processus.terminate()  # arret propre (SIGTERM), puis forcé si le serveur ne s'arrete pas
            try:
                processus.wait(timeout=15)
            except subprocess.TimeoutExpired:
                processus.kill()
        if dossier is not None:
            dossier.cleanup()

    if len(problemes) > 0:
        print("\nECHEC (" + str(len(problemes)) + " probleme(s)) :")
        for probleme in problemes:
            print(" - " + probleme)
        return 1
    print("\nOK : tous les controles passent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
