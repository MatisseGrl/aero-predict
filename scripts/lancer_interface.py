"""
Lance l'interface web de demonstration en une commande : demarre l'API, attend qu'elle reponde, ouvre le navigateur.

Lancement, depuis la racine du depot :
    python scripts/lancer_interface.py                     (port 8000, ouvre le navigateur)
    python scripts/lancer_interface.py --port 8765         (autre port)
    python scripts/lancer_interface.py --sans-navigateur   (n'ouvre rien : utile en salle ou sur un serveur)

L'interface (api/interface/) est servie par l'API elle-meme (api/principal.py) a l'adresse /interface/ ; la racine du
site y redirige. Rien n'est charge depuis Internet. Ctrl+C arrete le serveur. Seuls la bibliotheque standard et uvicorn
(deja installe pour l'API) sont utilises.
"""

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

# racine du depot = dossier parent de scripts/ : c'est depuis la que uvicorn doit importer "api.principal"
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HOTE = "127.0.0.1"  # le serveur n'ecoute que sur cette machine : rien n'est expose sur le reseau
PORT_PAR_DEFAUT = 8000
DELAI_ATTENTE_S = 180.0  # le premier appel de /sante charge tous les modeles : compter quelques dizaines de secondes


def analyser_arguments(arguments):
    """
    Lit les options de la ligne de commande.

    Parameters
    ----------
    arguments : list de str
        Les arguments, sans le nom du programme (par exemple ["--port", "8765"]).

    Returns
    -------
    argparse.Namespace
        Les champs "port" (int) et "sans_navigateur" (bool).
    """
    analyseur = argparse.ArgumentParser(description="Lance l'interface web Aero Predict (API + navigateur).")
    analyseur.add_argument("--port", type=int, default=PORT_PAR_DEFAUT, help="port du serveur (8000 par defaut)")
    analyseur.add_argument("--sans-navigateur", action="store_true", help="ne pas ouvrir le navigateur")
    return analyseur.parse_args(arguments)


def adresse_interface(port):
    """
    Construit l'adresse de la page d'accueil de l'interface.

    Parameters
    ----------
    port : int
        Le port du serveur.

    Returns
    -------
    str
        Par exemple "http://127.0.0.1:8000/".
    """
    return "http://" + HOTE + ":" + str(port) + "/"


def port_libre(port):
    """
    Dit si on peut ecouter sur ce port (sinon un autre serveur l'utilise deja, et on ouvrirait SON interface).

    Parameters
    ----------
    port : int
        Le port a tester.

    Returns
    -------
    bool
        Vrai si le port est libre, faux s'il est deja pris.
    """
    prise = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        prise.bind((HOTE, port))
    except OSError:
        return False
    finally:
        prise.close()
    return True


def attendre_sante(port, processus, delai_s=DELAI_ATTENTE_S):
    """
    Interroge /sante jusqu'a ce que l'API reponde (le serveur met quelques secondes a demarrer et a charger les modeles).

    Parameters
    ----------
    port : int
        Le port du serveur.
    processus : subprocess.Popen
        Le serveur lance : si il s'arrete avant de repondre, on abandonne tout de suite.
    delai_s : float, optionnel
        Duree maximale d'attente, en secondes.

    Returns
    -------
    bool
        Vrai si /sante a repondu, faux si le serveur s'est arrete ou si le delai est ecoule.
    """
    adresse = "http://" + HOTE + ":" + str(port) + "/sante"
    fin = time.time() + delai_s
    while time.time() < fin:
        if processus.poll() is not None:  # le serveur s'est arrete (port deja pris, erreur d'import...)
            return False
        try:
            with urllib.request.urlopen(adresse, timeout=60) as reponse:
                if reponse.status == 200:
                    return True
        except (urllib.error.URLError, OSError):  # pas encore pret : on reessaie
            pass
        time.sleep(0.5)
    return False


def main(arguments=None):
    """
    Demarre uvicorn, attend /sante, ouvre le navigateur, puis attend Ctrl+C.

    Parameters
    ----------
    arguments : list de str ou None, optionnel
        Les arguments de la ligne de commande (None : ceux du programme).

    Returns
    -------
    int
        Le code de sortie : 2 si le port est deja pris, 1 si le serveur n'a pas demarre, sinon le code d'uvicorn
        (0 apres Ctrl+C).
    """
    options = analyser_arguments(arguments)
    if not port_libre(options.port):
        print("Le port " + str(options.port) + " est deja utilise par un autre programme : rien n'est lance, pour ne pas "
              "ouvrir l'interface d'un autre serveur. Choisissez un autre port avec --port.")
        return 2
    environnement = dict(os.environ)
    # PyTorch, XGBoost et LightGBM tournent dans le meme processus : OMP_NUM_THREADS=1 evite l'interblocage de leurs
    # deux bibliotheques OpenMP (meme reglage que app/tableau_de_bord.py, voir src/inference.py)
    environnement["OMP_NUM_THREADS"] = "1"
    commande = [sys.executable, "-m", "uvicorn", "api.principal:app", "--host", HOTE, "--port", str(options.port)]
    print("Demarrage du serveur : " + " ".join(commande))
    processus = subprocess.Popen(commande, cwd=RACINE_DEPOT, env=environnement)
    code = 0
    try:
        if not attendre_sante(options.port, processus):
            print("Le serveur n'a pas repondu (port deja utilise ? essayez --port). Arret.")
            processus.terminate()
            return 1
        adresse = adresse_interface(options.port)
        print("Interface prete : " + adresse + "  (Ctrl+C pour arreter)")
        if not options.sans_navigateur:
            webbrowser.open(adresse)
        code = processus.wait()  # le vrai code d'uvicorn (0 : arret propre)
    except KeyboardInterrupt:
        print("Arret du serveur.")
        processus.terminate()
    finally:
        if processus.poll() is None:
            processus.terminate()
            processus.wait()
    return code


if __name__ == "__main__":
    sys.exit(main())
