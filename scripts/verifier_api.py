"""
Verification de bout en bout de l'API Aero Predict : demarre le service, l'interroge comme un client, puis l'arrete.

Pourquoi ce script ? Les tests unitaires appellent l'API en memoire. Ici, on la lance vraiment (uvicorn dans un
sous-processus, sur un port libre) et on fait de vraies requetes HTTP, comme le fera un client en ligne. Le meme
script verifie aussi un service deja lance (une image Docker, un Space Hugging Face) avec --url.

Appels faits, sur le moteur 1 du jeu de test de FD001 (obtenu par GET /moteurs-test/FD001/1, le serveur lit son fichier : ce script
ne construit aucun chemin de fichier de test, regle EX-10) :
  1. GET /sante et GET /docs doivent repondre 200 ;
  2. POST /predire sans origine, sous-jeu FD001 ;
  3. POST /predire avec origine connue, sous-jeu FD001 ;
  4. POST /predire en detection automatique du sous-jeu (sans origine) ;
  5. POST /predire sur un suivi qui commence au cycle 11 (le premier vol n'est pas connu), en detection automatique.
Chaque reponse doit contenir au moins un modele, et chaque RUL doit etre un nombre fini. Sinon, le script s'arrete avec le code 1.

Usage :
    python scripts/verifier_api.py                          # lance l'API en local, la verifie, l'arrete
    python scripts/verifier_api.py --url http://localhost:7860   # verifie un service deja lance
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


def verifier_fiche_space():
    """
    Controle la fiche du Space Hugging Face (deploiement/huggingface/README.md) : short_description <= 60 caracteres.

    La limite de 60 caracteres n'est pas dans la page de reference officielle mais Hugging Face la fait respecter.

    Returns
    -------
    list
        Les problemes trouves (liste vide si la fiche est correcte ou absente).
    """
    chemin = os.path.join(RACINE, "deploiement", "huggingface", "README.md")
    problemes = []
    if not os.path.exists(chemin):
        return problemes
    with open(chemin, encoding="utf-8") as fichier:
        lignes = fichier.read().split("\n")
    for ligne in lignes:
        if ligne.startswith("short_description:"):
            texte = ligne.split(":", 1)[1].strip()
            print("--- fiche du Space : short_description de " + str(len(texte)) + " caracteres")
            if len(texte) > 60:
                problemes.append("fiche du Space : short_description de " + str(len(texte)) + " caracteres (maximum 60)")
    return problemes


def port_libre():
    """Demande au systeme un port TCP libre sur la machine locale et le renvoie."""
    prise = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    prise.bind(("127.0.0.1", 0))
    port = prise.getsockname()[1]
    prise.close()
    return port


def appeler(url, corps=None):
    """
    Fait une requete HTTP (GET sans corps, POST JSON avec un corps) et renvoie le code et le texte de la reponse.

    Parameters
    ----------
    url : str
        Adresse complete.
    corps : dict, optional
        Corps JSON a envoyer ; absent : requete GET.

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
    try:
        with urllib.request.urlopen(requete, timeout=DELAI_REQUETE_S) as reponse:
            return reponse.status, reponse.read().decode("utf-8")
    except urllib.error.HTTPError as erreur:
        return erreur.code, erreur.read().decode("utf-8")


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


def verifier_prediction(nom, base, corps, mode_attendu=None):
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
    for cle in modeles:
        rul = modeles[cle].get("rul")
        print("    " + cle + " : RUL " + str(rul))
        valide = isinstance(rul, (int, float)) and math.isfinite(rul)
        if not valide:
            problemes.append(nom + " : RUL non finie pour " + cle + " (" + str(rul) + ")")
    return problemes


def verifier(base):
    """
    Passe tous les controles sur le service qui repond a l'adresse `base`.

    Parameters
    ----------
    base : str
        Adresse de base du service (sans « / » final).

    Returns
    -------
    list
        Les problemes trouves (liste vide si tout passe).
    """
    problemes = verifier_fiche_space()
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
        "origine connue, FD001", base, {"sous_jeu": "FD001", "origine_connue": True, "mesures": lignes}, "origine_connue")
    problemes = problemes + verifier_prediction(
        "auto (sous-jeu detecte)", base, {"sous_jeu": "auto", "origine_connue": False, "mesures": lignes}, "sans_origine")
    problemes = problemes + verifier_prediction(
        "suivi qui commence au cycle 11, auto", base,
        {"sous_jeu": "auto", "origine_connue": False, "mesures": lignes[10:]}, "sans_origine")
    return problemes


def lancer_serveur_local(port, dossier_journal):
    """
    Lance uvicorn (api.principal:app) dans un sous-processus, depuis la racine du depot.

    Parameters
    ----------
    port : int
        Port d'ecoute (127.0.0.1).
    dossier_journal : str
        Dossier du journal : temporaire, pour ne rien ecrire dans sorties/.

    Returns
    -------
    subprocess.Popen
        Le processus du serveur.
    """
    environnement = dict(os.environ)
    environnement["AERO_PREDICT_DOSSIER_JOURNAL"] = dossier_journal
    commande = [sys.executable, "-m", "uvicorn", "api.principal:app", "--host", "127.0.0.1", "--port", str(port)]
    return subprocess.Popen(commande, cwd=RACINE, env=environnement)


def main():
    """Point d'entree : verifie un service existant (--url) ou lance l'API en local, puis rend le code de sortie (0 = tout passe)."""
    analyseur = argparse.ArgumentParser(description="Verifie l'API Aero Predict de bout en bout.")
    analyseur.add_argument("--url", default=None, help="adresse d'un service deja lance (sinon : lance l'API en local)")
    arguments = analyseur.parse_args()

    processus = None
    dossier = None
    try:
        if arguments.url is not None:
            base = arguments.url.rstrip("/")
        else:
            port = port_libre()
            dossier = tempfile.TemporaryDirectory()
            processus = lancer_serveur_local(port, dossier.name)
            base = "http://127.0.0.1:" + str(port)
            attendre_sante(base, processus)
        problemes = verifier(base)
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
