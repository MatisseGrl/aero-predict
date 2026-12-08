"""
Genere les PDF des documents a deposer a partir des sources Markdown de docs/livrables/.

Utilisation, depuis la racine du depot :

    python scripts/generer_livrables.py              # genere tous les documents de docs/livrables/
    python scripts/generer_livrables.py 310 204      # genere seulement les documents 310 et 204

Chaine : en-tete YAML lu ici, corps converti en HTML par pandoc (feuille de style docs/livrables/_style.css incorporee),
puis HTML imprime en PDF par Chrome sans interface. Le PDF est ecrit dans docs/livrables/pdf/ sous le nom impose par la
consigne de depot : AAAAMMJJ-#PPE27-P-3462-#NNN.pdf (AAAAMMJJ = date_redaction). Le nombre de pages est lu avec pdfinfo et
compare a pages_max : un document hors format n'est pas comptabilise par le jury.

En-tete attendu (convention complete dans docs/livrables/README.md) :

    ---
    numero: 310
    titre: Cahier de recette et matrice de conformite
    pages_max: 3
    date_redaction: 2026-12-08
    orientation: portrait        (facultatif : portrait ou paysage, portrait par defaut)
    ---

Le script sort avec le code 1 si un document depasse son nombre de pages, si un en-tete est invalide ou si un outil
(pandoc, Chrome, pdfinfo) manque. Bibliotheque standard seulement.
"""

import datetime
import glob
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

# racine du depot = dossier parent de scripts/
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)

DOSSIER_LIVRABLES = os.path.join(RACINE_DEPOT, "docs", "livrables")
DOSSIER_PDF = os.path.join(DOSSIER_LIVRABLES, "pdf")
CHEMIN_CSS = os.path.join(DOSSIER_LIVRABLES, "_style.css")

# index des empreintes, ecrit a cote des PDF : il dit de quelle version de la source et du style chaque PDF est issu
NOM_INDEX = "_empreintes.json"

NUMERO_PROJET = "#PPE27-P-3462"
NOM_PROJET = "Aero Predict"

# liste officielle des 15 numeros de documents (consigne de depot)
NUMEROS_OFFICIELS = [101, 102, 103, 204, 205, 206, 207, 208, 209, 310, 311, 312, 313, 314, 315]

ORIENTATIONS = ["portrait", "paysage"]
CLES_OBLIGATOIRES = ["numero", "titre", "pages_max", "date_redaction"]

# outil -> chemins essayes dans l'ordre, puis conseil d'installation
CHROME_MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DELAI_OUTIL = 180  # secondes accordees a pandoc ou a Chrome pour un document

# gabarit HTML minimal : le gabarit par defaut de pandoc impose sa propre mise en page (colonne etroite, coupures de mots)
GABARIT_HTML = """<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8"><title>$pagetitle$</title>
$for(css)$<link rel="stylesheet" href="$css$">
$endfor$</head><body>
$for(include-before)$$include-before$
$endfor$$body$
</body></html>
"""


class ErreurLivrable(Exception):
    """Erreur sur un document ou un outil : message destine a etre affiche tel quel."""


def trouver_outils():
    """Retourne le dictionnaire des chemins de pandoc, pdfinfo et Chrome ; leve ErreurLivrable si l'un manque."""
    manquants = []
    chemins = {}

    # pandoc et pdfinfo se trouvent par le PATH, avec le dossier Homebrew en secours
    for nom, conseil in [("pandoc", "brew install pandoc"), ("pdfinfo", "brew install poppler")]:
        chemin = shutil.which(nom)
        if chemin is None:
            candidat = os.path.join("/opt/homebrew/bin", nom)
            if os.path.exists(candidat):
                chemin = candidat
        if chemin is None:
            manquants.append(nom + " (installer avec : " + conseil + ")")
        chemins[nom] = chemin

    # Chrome : variable d'environnement, puis emplacement macOS, puis noms usuels sous Linux
    chrome = os.environ.get("CHROME_BIN")
    if chrome is None or not os.path.exists(chrome):
        chrome = None
        if os.path.exists(CHROME_MAC):
            chrome = CHROME_MAC
        else:
            for nom in ["google-chrome", "chromium", "chromium-browser"]:
                trouve = shutil.which(nom)
                if trouve is not None:
                    chrome = trouve
                    break
    if chrome is None:
        manquants.append("Google Chrome (installer Chrome, ou renseigner la variable CHROME_BIN)")
    chemins["chrome"] = chrome

    if len(manquants) > 0:
        raise ErreurLivrable("outil manquant : " + " ; ".join(manquants))
    return chemins


def lire_document(chemin):
    """Lit un document Markdown : retourne (en-tete valide sous forme de dictionnaire, corps Markdown).

    Leve ErreurLivrable si l'en-tete est absent, incomplet ou invalide, ou si le nom du fichier ne suit pas la
    convention <NNN>_<nom_court>.md avec NNN egal au numero de l'en-tete.
    """
    with open(chemin, encoding="utf-8") as fichier:
        lignes = fichier.read().split("\n")

    # l'en-tete commence a la premiere ligne par --- et se termine au --- suivant
    if len(lignes) == 0 or lignes[0].strip() != "---":
        raise ErreurLivrable("en-tete YAML absent (le fichier doit commencer par ---)")
    fin = -1
    for position in range(1, len(lignes)):
        if lignes[position].strip() == "---":
            fin = position
            break
    if fin == -1:
        raise ErreurLivrable("en-tete YAML non ferme (second --- manquant)")

    # une cle par ligne, de la forme cle: valeur
    entete = {}
    for ligne in lignes[1:fin]:
        if ligne.strip() == "" or ligne.strip().startswith("#"):
            continue
        if ":" not in ligne:
            raise ErreurLivrable("ligne d'en-tete illisible : " + ligne)
        cle, valeur = ligne.split(":", 1)
        valeur = valeur.strip()
        # guillemets facultatifs autour de la valeur
        if len(valeur) >= 2 and valeur[0] == valeur[-1] and valeur[0] in "\"'":
            valeur = valeur[1:-1]
        entete[cle.strip()] = valeur

    for cle in CLES_OBLIGATOIRES:
        if cle not in entete or entete[cle] == "":
            raise ErreurLivrable("cle d'en-tete manquante ou vide : " + cle)

    # numero : entier de la liste officielle
    if not entete["numero"].isdigit():
        raise ErreurLivrable("numero non entier : " + entete["numero"])
    entete["numero"] = int(entete["numero"])
    if entete["numero"] not in NUMEROS_OFFICIELS:
        raise ErreurLivrable("numero hors liste officielle : " + str(entete["numero"]))

    # pages_max : entier strictement positif
    if not entete["pages_max"].isdigit() or int(entete["pages_max"]) < 1:
        raise ErreurLivrable("pages_max doit etre un entier positif : " + entete["pages_max"])
    entete["pages_max"] = int(entete["pages_max"])

    # date_redaction : AAAA-MM-JJ, date reelle
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", entete["date_redaction"]) is None:
        raise ErreurLivrable("date_redaction doit etre au format AAAA-MM-JJ : " + entete["date_redaction"])
    try:
        datetime.date.fromisoformat(entete["date_redaction"])
    except ValueError:
        raise ErreurLivrable("date_redaction n'est pas une date valide : " + entete["date_redaction"])

    # orientation : portrait par defaut
    if "orientation" not in entete or entete["orientation"] == "":
        entete["orientation"] = "portrait"
    if entete["orientation"] not in ORIENTATIONS:
        raise ErreurLivrable("orientation doit valoir portrait ou paysage : " + entete["orientation"])

    # nom de fichier : <NNN>_<nom_court>.md
    nom = os.path.basename(chemin)
    correspondance = re.fullmatch(r"(\d{3})_[a-z0-9_]+\.md", nom)
    if correspondance is None:
        raise ErreurLivrable("nom de fichier attendu : <NNN>_<nom_court>.md (minuscules, chiffres, _), obtenu " + nom)
    if int(correspondance.group(1)) != entete["numero"]:
        raise ErreurLivrable("le numero du nom de fichier (" + correspondance.group(1) + ") differe de l'en-tete")

    corps = "\n".join(lignes[fin + 1:])
    return entete, corps


def nom_pdf(entete):
    """Retourne le nom du PDF impose : AAAAMMJJ-#PPE27-P-3462-#NNN.pdf."""
    date_compacte = entete["date_redaction"].replace("-", "")
    return date_compacte + "-" + NUMERO_PROJET + "-#" + str(entete["numero"]) + ".pdf"


def construire_bandeau(entete):
    """Retourne le HTML du bandeau compact place en tete du document (et l'orientation de page si paysage)."""
    titre = html.escape(entete["titre"])
    morceaux = []
    if entete["orientation"] == "paysage":
        morceaux.append("<style>@page { size: A4 landscape; margin: 14mm; }</style>")
    morceaux.append('<div class="bandeau">')
    morceaux.append('<div><div class="projet">Projet ' + NOM_PROJET + " " + NUMERO_PROJET + "</div>")
    morceaux.append('<div class="titre">Document #' + str(entete["numero"]) + " : " + titre + "</div></div>")
    morceaux.append('<div class="meta">Rédigé le ' + entete["date_redaction"] + "<br>Document de travail de l'équipe</div>")
    morceaux.append("</div>")
    return "\n".join(morceaux)


def empreinte_fichier(chemin):
    """Retourne l'empreinte SHA-256 (hexadecimale) du contenu d'un fichier : elle ne depend pas de sa date de modification."""
    hachage = hashlib.sha256()
    with open(chemin, "rb") as fichier:
        hachage.update(fichier.read())
    return hachage.hexdigest()


def lire_index(dossier_sortie):
    """Retourne l'index des empreintes d'un dossier de PDF (dictionnaire vide s'il n'existe pas encore)."""
    chemin_index = os.path.join(dossier_sortie, NOM_INDEX)
    if not os.path.exists(chemin_index):
        return {}
    with open(chemin_index, encoding="utf-8") as fichier:
        return json.load(fichier)


def enregistrer_empreintes(dossier_sortie, chemin_source, fichier_pdf, verdict):
    """Note dans l'index les empreintes de la source, du style, du script et du PDF qui vient d'etre ecrit, et le verdict.

    Le verdict est note aussi : un PDF trop long n'est jamais repute a jour par le test.
    """
    index = lire_index(dossier_sortie)
    index[os.path.basename(chemin_source)] = {
        "pdf": fichier_pdf,
        "verdict": verdict,
        "source_sha256": empreinte_fichier(chemin_source),
        "style_sha256": empreinte_fichier(CHEMIN_CSS),
        "script_sha256": empreinte_fichier(os.path.abspath(__file__)),
        "pdf_sha256": empreinte_fichier(os.path.join(dossier_sortie, fichier_pdf)),
    }
    with open(os.path.join(dossier_sortie, NOM_INDEX), "w", encoding="utf-8") as fichier:
        json.dump(index, fichier, indent=2, sort_keys=True, ensure_ascii=False)
        fichier.write("\n")


def generer_document(chemin, outils, dossier_sortie=None):
    """Genere le PDF d'un document ; retourne un dictionnaire (numero, titre, pages, maximum, fichier, verdict).

    dossier_sortie est facultatif : par defaut docs/livrables/pdf/ ; les tests passent un dossier temporaire pour ne
    rien ecrire dans le depot.
    """
    if dossier_sortie is None:
        dossier_sortie = DOSSIER_PDF
    entete, corps = lire_document(chemin)
    fichier_pdf = nom_pdf(entete)
    chemin_pdf = os.path.join(dossier_sortie, fichier_pdf)
    os.makedirs(dossier_sortie, exist_ok=True)

    # un seul PDF par numero : les anciens (autre date de redaction) sont retires pour ne laisser qu'un fichier a deposer
    for ancien in glob.glob(os.path.join(dossier_sortie, "*-" + NUMERO_PROJET + "-#" + str(entete["numero"]) + ".pdf")):
        if ancien != chemin_pdf:
            os.remove(ancien)

    # dossier temporaire hors du depot (le Bureau est synchronise par iCloud)
    with tempfile.TemporaryDirectory() as temporaire:
        chemin_bandeau = os.path.join(temporaire, "bandeau.html")
        chemin_html = os.path.join(temporaire, "document.html")
        chemin_gabarit = os.path.join(temporaire, "gabarit.html")
        profil_chrome = os.path.join(temporaire, "profil")

        with open(chemin_bandeau, "w", encoding="utf-8") as fichier:
            fichier.write(construire_bandeau(entete))
        with open(chemin_gabarit, "w", encoding="utf-8") as fichier:
            fichier.write(GABARIT_HTML)

        # Markdown -> HTML autonome (gabarit minimal, feuille de style incorporee)
        commande_pandoc = [
            outils["pandoc"], "-f", "markdown", "-t", "html5", "--standalone", "--embed-resources",
            "--template", chemin_gabarit, "--css", CHEMIN_CSS, "--wrap=none",
            "--metadata", "pagetitle=" + entete["titre"], "--metadata", "lang=fr",
            "--include-before-body", chemin_bandeau,
            "--resource-path", DOSSIER_LIVRABLES, "-o", chemin_html,
        ]
        resultat = subprocess.run(
            commande_pandoc, input=corps, capture_output=True, text=True, timeout=DELAI_OUTIL, cwd=DOSSIER_LIVRABLES
        )
        if resultat.returncode != 0:
            raise ErreurLivrable("pandoc a echoue : " + resultat.stderr.strip())

        # HTML -> PDF avec Chrome sans interface (profil temporaire : pas de conflit avec un Chrome deja ouvert)
        commande_chrome = [
            outils["chrome"], "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
            "--user-data-dir=" + profil_chrome, "--print-to-pdf=" + chemin_pdf, "file://" + chemin_html,
        ]
        if os.path.exists(chemin_pdf):
            os.remove(chemin_pdf)
        resultat = subprocess.run(commande_chrome, capture_output=True, text=True, timeout=DELAI_OUTIL)
        if not os.path.exists(chemin_pdf):
            raise ErreurLivrable("Chrome n'a pas produit le PDF : " + resultat.stderr.strip()[-300:])

    # pages comptees, puis empreintes notees apres l'ecriture du PDF : un test peut dire si le PDF est perime
    pages = compter_pages(chemin_pdf, outils)
    verdict = "OK"
    if pages > entete["pages_max"]:
        verdict = "DÉPASSE"
    enregistrer_empreintes(dossier_sortie, chemin, fichier_pdf, verdict)
    return {
        "numero": str(entete["numero"]), "titre": entete["titre"], "pages": str(pages),
        "maximum": str(entete["pages_max"]), "fichier": fichier_pdf, "verdict": verdict,
    }


def compter_pages(chemin_pdf, outils):
    """Retourne le nombre de pages d'un PDF, lu avec pdfinfo."""
    resultat = subprocess.run([outils["pdfinfo"], chemin_pdf], capture_output=True, text=True, timeout=60)
    if resultat.returncode != 0:
        raise ErreurLivrable("pdfinfo a echoue : " + resultat.stderr.strip())
    for ligne in resultat.stdout.split("\n"):
        if ligne.startswith("Pages:"):
            return int(ligne.split(":", 1)[1].strip())
    raise ErreurLivrable("pdfinfo n'indique pas le nombre de pages")


def lister_sources():
    """Retourne la liste triee des sources Markdown de docs/livrables/ (hors README et fichiers commencant par _)."""
    sources = []
    for chemin in sorted(glob.glob(os.path.join(DOSSIER_LIVRABLES, "*.md"))):
        nom = os.path.basename(chemin)
        if nom == "README.md" or nom.startswith("_"):
            continue
        sources.append(chemin)
    return sources


def afficher_tableau(lignes):
    """Affiche le tableau recapitulatif (numero, titre, pages, maximum, fichier, verdict)."""
    colonnes = ["numero", "titre", "pages", "maximum", "fichier", "verdict"]
    largeurs = {}
    for colonne in colonnes:
        largeurs[colonne] = len(colonne)
        for ligne in lignes:
            largeurs[colonne] = max(largeurs[colonne], len(ligne[colonne]))
    entete = []
    for colonne in colonnes:
        entete.append(colonne.ljust(largeurs[colonne]))
    print("  ".join(entete))
    for ligne in lignes:
        cellules = []
        for colonne in colonnes:
            cellules.append(ligne[colonne].ljust(largeurs[colonne]))
        print("  ".join(cellules))


def principal(arguments):
    """Point d'entree : retourne le code de sortie (0 si tout est conforme, 1 sinon)."""
    try:
        outils = trouver_outils()
    except ErreurLivrable as erreur:
        print("ERREUR : " + str(erreur))
        return 1

    # sources a traiter : toutes, ou celles dont le numero est donne en argument
    sources = lister_sources()
    if len(arguments) > 0:
        retenues = []
        for argument in arguments:
            if not argument.isdigit():
                print("ERREUR : argument non numerique : " + argument)
                return 1
            trouvee = None
            for chemin in sources:
                if os.path.basename(chemin).startswith(argument + "_"):
                    trouvee = chemin
            if trouvee is None:
                print("ERREUR : aucun document source pour le numero " + argument)
                return 1
            retenues.append(trouvee)
        sources = retenues

    if len(sources) == 0:
        print("Aucun document dans docs/livrables/ : rien a generer.")
        return 0

    lignes = []
    code = 0
    nombre_generes = 0  # documents dont le PDF a ete (re)ecrit, quel que soit le verdict de pages
    for chemin in sources:
        nom = os.path.basename(chemin)
        try:
            ligne = generer_document(chemin, outils)
        except ErreurLivrable as erreur:
            print("ERREUR " + nom + " : " + str(erreur))
            numero = nom.split("_")[0]
            ligne = {"numero": numero, "titre": "-", "pages": "-", "maximum": "-", "fichier": "-", "verdict": "ERREUR"}
            code = 1
        except subprocess.TimeoutExpired:
            print("ERREUR " + nom + " : delai depasse (" + str(DELAI_OUTIL) + " s)")
            ligne = {"numero": nom.split("_")[0], "titre": "-", "pages": "-", "maximum": "-", "fichier": "-", "verdict": "ERREUR"}
            code = 1
        if ligne["verdict"] == "DÉPASSE":
            code = 1
        if ligne["verdict"] in ["OK", "DÉPASSE"]:
            nombre_generes = nombre_generes + 1
        lignes.append(ligne)

    afficher_tableau(lignes)
    if nombre_generes > 0:
        print("PDF regeneres : a committer avec leurs sources")
    return code


if __name__ == "__main__":
    sys.exit(principal(sys.argv[1:]))
