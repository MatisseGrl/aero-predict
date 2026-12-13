"""
Tests des documents a deposer (docs/livrables/) et du script scripts/generer_livrables.py.

Les controles de contenu portent sur chaque document present : quand le dossier n'en contient encore aucun, ils passent
sans rien verifier. Le controle du nombre de pages exige pandoc, Chrome et pdfinfo : sans eux, il se saute proprement.
"""

import importlib.util
import json
import os
import re
import shutil
import subprocess

import pytest

RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# le script n'est pas dans un paquet : chargement direct depuis son chemin
_spec = importlib.util.spec_from_file_location("generer_livrables", os.path.join(RACINE_DEPOT, "scripts", "generer_livrables.py"))
generer_livrables = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generer_livrables)

TEXTES_D_ATTENTE = ["todo", "à compléter", "a completer", "à completer", "xxx", "lorem"]


def _sources():
    """Retourne la liste des sources Markdown presentes dans docs/livrables/."""
    return generer_livrables.lister_sources()


def test_entete_valide_pour_chaque_document():
    """Chaque document a un en-tete valide, un numero officiel et un nom de fichier coherent (lire_document le controle)."""
    for chemin in _sources():
        entete, _corps = generer_livrables.lire_document(chemin)
        assert entete["numero"] in generer_livrables.NUMEROS_OFFICIELS, chemin
        assert os.path.basename(chemin).startswith(str(entete["numero"]) + "_"), chemin


def test_pas_de_texte_d_attente():
    """Aucun document ne contient de texte d'attente (TODO, a completer, XXX, lorem)."""
    for chemin in _sources():
        with open(chemin, encoding="utf-8") as fichier:
            contenu = fichier.read().lower()
        for motif in TEXTES_D_ATTENTE:
            assert motif not in contenu, os.path.basename(chemin) + " contient : " + motif


def test_liens_relatifs_existent():
    """Chaque lien relatif (Markdown, href ou src HTML) pointe vers un fichier qui existe."""
    for chemin in _sources():
        with open(chemin, encoding="utf-8") as fichier:
            contenu = fichier.read()
        # les blocs de code sont ignores : ils montrent des exemples, pas de vrais liens
        contenu = re.sub(r"```.*?```", "", contenu, flags=re.DOTALL)
        cibles = re.findall(r"\]\(([^)\s]+)", contenu)
        cibles = cibles + re.findall(r'href="([^"]+)"', contenu)
        # les figures sont incorporees par <img src="figures/x.png"> : une image renommee ou absente doit etre vue
        cibles = cibles + re.findall(r'src="([^"]+)"', contenu)
        for cible in cibles:
            if re.match(r"^(https?:|mailto:|#)", cible):
                continue
            cible_fichier = re.split(r"[#?]", cible)[0]
            chemin_cible = os.path.normpath(os.path.join(os.path.dirname(chemin), cible_fichier))
            assert os.path.exists(chemin_cible), os.path.basename(chemin) + " : lien casse " + cible


def _trouver_pdftotext():
    """Retourne le chemin de pdftotext (livre avec poppler, comme pdfinfo), ou None s'il est absent."""
    chemin = shutil.which("pdftotext")
    if chemin is None and os.path.exists("/opt/homebrew/bin/pdftotext"):
        chemin = "/opt/homebrew/bin/pdftotext"
    return chemin


def _fragments_de_code(chemin):
    """Retourne les fragments `code` d'une source, hors blocs ```, sans blancs ni traits d'union (un fragment par element).

    Les traits d'union sont retires comme les blancs : pdftotext recolle un mot coupe en fin de ligne sur son trait
    d'union et retire ce trait (« requirements-lock.txt » coupe apres « requirements- » devient « requirementslock.txt »).
    Le controle reste valable : un rognage coupe la FIN d'un code, ce que la comparaison voit toujours.
    """
    with open(chemin, encoding="utf-8") as fichier:
        contenu = fichier.read()
    # les blocs ``` sont retires : ils sont mis en forme par pandoc et ne sont pas des fragments en ligne
    contenu = re.sub(r"```.*?```", "", contenu, flags=re.DOTALL)
    fragments = []
    for fragment in re.findall(r"`([^`\n]+)`", contenu):
        fragments.append(re.sub(r"[\s\-]+", "", fragment))
    return fragments


def test_documents_tiennent_dans_leurs_pages(tmp_path):
    """Si pandoc, Chrome et pdfinfo sont presents, chaque document tient dans pages_max et ne rogne aucun code.

    Rognage : un code trop long dans une cellule de tableau sort de la page et Chrome en coupe la fin sans erreur ;
    le nombre de pages reste bon. On verifie donc que chaque fragment `code` de la source se retrouve en entier dans le
    texte du PDF (comparaison blancs retires, car une coupure de ligne ajoute des blancs).
    """
    try:
        generer_livrables.trouver_outils()
    except generer_livrables.ErreurLivrable as erreur:
        pytest.skip(str(erreur))
    pdftotext = _trouver_pdftotext()
    if pdftotext is None:
        pytest.skip("pdftotext absent (installer avec : brew install poppler)")
    outils = generer_livrables.trouver_outils()
    # sortie dans un dossier temporaire : lancer pytest ne doit rien ecrire sous docs/
    dossier_sortie = str(tmp_path / "pdf")
    for chemin in _sources():
        resultat = generer_livrables.generer_document(chemin, outils, dossier_sortie)
        assert resultat["verdict"] == "OK", resultat
        # texte du PDF, blancs et traits d'union retires (meme normalisation que les fragments)
        extraction = subprocess.run(
            [pdftotext, os.path.join(dossier_sortie, resultat["fichier"]), "-"], capture_output=True, text=True, timeout=60
        )
        texte_pdf = re.sub(r"[\s\-]+", "", extraction.stdout)
        # chaque fragment de code doit y figurer en entier
        for fragment in _fragments_de_code(chemin):
            assert fragment in texte_pdf, os.path.basename(chemin) + " : code rogne ou absent du PDF : " + fragment


# caracteres invisibles ou pieges, ecrits par leur code pour que ce fichier de test n'en contienne aucun lui-meme
CARACTERES_INTERDITS = {
    "\u200b": "espace de largeur nulle U+200B",
    "\u00ad": "tiret conditionnel U+00AD",
    "\u2014": "tiret cadratin U+2014",
    "\u200c": "antiliant de largeur nulle U+200C",
    "\u200d": "liant de largeur nulle U+200D",
    "\u2060": "mot-liant U+2060",
    "\ufeff": "marque d'ordre des octets U+FEFF",
    "\u202e": "inversion du sens d'ecriture U+202E",
}


def test_pas_de_caractere_invisible_ou_piege():
    """Aucune source (ni le README du dossier) ne contient de caractere invisible ou de tiret cadratin."""
    chemins = _sources() + [os.path.join(generer_livrables.DOSSIER_LIVRABLES, "README.md")]
    for chemin in chemins:
        with open(chemin, encoding="utf-8") as fichier:
            contenu = fichier.read()
        for caractere, description in CARACTERES_INTERDITS.items():
            assert caractere not in contenu, os.path.basename(chemin) + " contient : " + description


def test_chaque_document_a_son_pdf_a_jour():
    """Chaque source a son PDF au nom attendu, et ce PDF vient de la version actuelle de la source et du style.

    La comparaison porte sur les empreintes SHA-256 notees par le script a la generation (index _empreintes.json),
    pas sur les dates de fichiers : un PDF perime echoue avec la commande a lancer.
    """
    for chemin in _sources():
        entete, _corps = generer_livrables.lire_document(chemin)
        nom_source = os.path.basename(chemin)
        commande = "python scripts/generer_livrables.py " + str(entete["numero"])
        chemin_pdf = os.path.join(generer_livrables.DOSSIER_PDF, generer_livrables.nom_pdf(entete))
        assert os.path.exists(chemin_pdf), nom_source + " : PDF absent, lancer : " + commande
        verifier_empreintes(chemin, generer_livrables.DOSSIER_PDF, commande)


def verifier_empreintes(chemin_source, dossier_pdf, commande):
    """Echoue (assert) si le PDF ne correspond pas au contenu actuel de la source, du style et du script.

    Controle aussi que le PDF n'a pas ete retouche ou remplace (empreinte du PDF) et que son verdict de pages est OK.
    """
    nom_source = os.path.basename(chemin_source)
    index = generer_livrables.lire_index(dossier_pdf)
    assert nom_source in index, nom_source + " : absent de l'index des empreintes, lancer : " + commande
    notees = index[nom_source]
    assert notees["source_sha256"] == generer_livrables.empreinte_fichier(chemin_source), (
        nom_source + " : PDF perime par rapport a sa source, lancer : " + commande
    )
    assert notees["style_sha256"] == generer_livrables.empreinte_fichier(generer_livrables.CHEMIN_CSS), (
        nom_source + " : PDF perime par rapport a _style.css, lancer : python scripts/generer_livrables.py"
    )
    assert notees["script_sha256"] == generer_livrables.empreinte_fichier(generer_livrables.__file__), (
        nom_source + " : PDF perime par rapport a scripts/generer_livrables.py, lancer : python scripts/generer_livrables.py"
    )
    chemin_pdf = os.path.join(dossier_pdf, notees["pdf"])
    assert os.path.exists(chemin_pdf), nom_source + " : PDF absent, lancer : " + commande
    assert notees["pdf_sha256"] == generer_livrables.empreinte_fichier(chemin_pdf), (
        nom_source + " : PDF modifie ou remplace a la main (perime), lancer : " + commande
    )
    assert notees["verdict"] == "OK", nom_source + " : le PDF depasse son nombre de pages, corriger la source puis lancer : " + commande


def test_pdf_du_dossier_ne_contient_que_les_pdf_attendus():
    """docs/livrables/pdf/ contient exactement un PDF par source presente, et l'index n'a pas d'entree en trop."""
    attendus = set()
    noms_sources = set()
    for chemin in _sources():
        entete, _corps = generer_livrables.lire_document(chemin)
        attendus.add(generer_livrables.nom_pdf(entete))
        noms_sources.add(os.path.basename(chemin))
    presents = set()
    for nom in os.listdir(generer_livrables.DOSSIER_PDF):
        if nom.endswith(".pdf"):
            presents.add(nom)
    assert presents == attendus, "PDF en trop : " + str(sorted(presents - attendus)) + ", PDF manquants : " + str(sorted(attendus - presents))
    index = generer_livrables.lire_index(generer_livrables.DOSSIER_PDF)
    assert set(index.keys()) == noms_sources, "index en trop : " + str(sorted(set(index.keys()) - noms_sources))


def test_pdf_perime_detecte(tmp_path):
    """Sur une copie : source modifiee, PDF retouche ou verdict hors format rendent le PDF perime ; la commande est donnee."""
    source = tmp_path / "310_essai.md"
    source.write_text("---\nnumero: 310\n---\nCorps\n", encoding="utf-8")
    dossier_pdf = tmp_path / "pdf"
    dossier_pdf.mkdir()
    pdf = dossier_pdf / "x.pdf"
    pdf.write_bytes(b"pdf d'essai")
    # index simule : empreintes telles qu'a la generation
    notees = {
        "pdf": "x.pdf",
        "verdict": "OK",
        "source_sha256": generer_livrables.empreinte_fichier(str(source)),
        "style_sha256": generer_livrables.empreinte_fichier(generer_livrables.CHEMIN_CSS),
        "script_sha256": generer_livrables.empreinte_fichier(generer_livrables.__file__),
        "pdf_sha256": generer_livrables.empreinte_fichier(str(pdf)),
    }
    chemin_index = dossier_pdf / generer_livrables.NOM_INDEX
    chemin_index.write_text(json.dumps({"310_essai.md": notees}), encoding="utf-8")
    commande = "python scripts/generer_livrables.py 310"
    verifier_empreintes(str(source), str(dossier_pdf), commande)

    # 1. source modifiee
    source.write_text("---\nnumero: 310\n---\nCorps modifie\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="perime par rapport a sa source.*" + re.escape(commande)):
        verifier_empreintes(str(source), str(dossier_pdf), commande)
    source.write_text("---\nnumero: 310\n---\nCorps\n", encoding="utf-8")

    # 2. PDF remplace a la main
    pdf.write_bytes(b"autre contenu")
    with pytest.raises(AssertionError, match="modifie ou remplace"):
        verifier_empreintes(str(source), str(dossier_pdf), commande)
    pdf.write_bytes(b"pdf d'essai")

    # 3. script modifie depuis la generation
    notees["script_sha256"] = "0" * 64
    chemin_index.write_text(json.dumps({"310_essai.md": notees}), encoding="utf-8")
    with pytest.raises(AssertionError, match="scripts/generer_livrables.py"):
        verifier_empreintes(str(source), str(dossier_pdf), commande)
    notees["script_sha256"] = generer_livrables.empreinte_fichier(generer_livrables.__file__)

    # 4. verdict hors format
    notees["verdict"] = "DÉPASSE"
    chemin_index.write_text(json.dumps({"310_essai.md": notees}), encoding="utf-8")
    with pytest.raises(AssertionError, match="depasse"):
        verifier_empreintes(str(source), str(dossier_pdf), commande)


def test_tableau_du_readme_cite_exactement_les_fichiers_presents():
    """Les noms de fichiers source cites dans le tableau du README sont exactement les sources presentes."""
    with open(os.path.join(generer_livrables.DOSSIER_LIVRABLES, "README.md"), encoding="utf-8") as fichier:
        lignes = fichier.read().split("\n")
    cites = set()
    for ligne in lignes:
        # lignes du tableau des documents : elles commencent par | puis le numero a 3 chiffres
        if re.match(r"^\|\s*\d{3}\s*\|", ligne) is None:
            continue
        # avec ou sans accents graves : un nom invente ecrit nu serait aussi releve
        cites.update(re.findall(r"\d{3}_[a-z0-9_]+\.md", ligne))
    presents = set()
    for chemin in _sources():
        presents.add(os.path.basename(chemin))
    assert cites == presents, "README en trop : " + str(sorted(cites - presents)) + ", README manquants : " + str(sorted(presents - cites))


def test_nom_pdf_suit_la_convention():
    """Le nom du PDF est AAAAMMJJ-#PPE27-P-3462-#NNN.pdf avec la date de redaction."""
    entete = {"numero": 204, "date_redaction": "2026-12-08"}
    assert generer_livrables.nom_pdf(entete) == "20261208-#PPE27-P-3462-#204.pdf"


def test_lire_document_refuse_les_entetes_invalides(tmp_path):
    """Un en-tete incomplet, un numero hors liste ou un nom de fichier incoherent sont refuses."""
    erreur = generer_livrables.ErreurLivrable

    valide = "---\nnumero: 310\ntitre: Essai\npages_max: 3\ndate_redaction: 2026-12-08\n---\nCorps\n"
    fichier = tmp_path / "310_essai.md"
    fichier.write_text(valide, encoding="utf-8")
    entete, corps = generer_livrables.lire_document(str(fichier))
    assert entete["pages_max"] == 3 and entete["orientation"] == "portrait" and corps.strip() == "Corps"

    cas_invalides = {
        "310_sans_titre.md": "---\nnumero: 310\npages_max: 3\ndate_redaction: 2026-12-08\n---\n",
        "999_hors_liste.md": "---\nnumero: 999\ntitre: X\npages_max: 3\ndate_redaction: 2026-12-08\n---\n",
        "311_numero_incoherent.md": "---\nnumero: 310\ntitre: X\npages_max: 3\ndate_redaction: 2026-12-08\n---\n",
        "310_date.md": "---\nnumero: 310\ntitre: X\npages_max: 3\ndate_redaction: 2026-13-45\n---\n",
        "310_orientation.md": "---\nnumero: 310\ntitre: X\npages_max: 3\ndate_redaction: 2026-12-08\norientation: diagonale\n---\n",
        "310_sans_entete.md": "Corps sans en-tete\n",
    }
    for nom, contenu in cas_invalides.items():
        chemin = tmp_path / nom
        chemin.write_text(contenu, encoding="utf-8")
        with pytest.raises(erreur):
            generer_livrables.lire_document(str(chemin))
