"""
Genere la matrice de conformite (docs/recette/matrice_conformite.md) a partir de la table des exigences.

Utilisation, depuis la racine du depot :

    python scripts/generer_matrice_conformite.py                 # lance pytest sur tests/ une fois, puis ecrit la matrice
    python scripts/generer_matrice_conformite.py rapport.xml     # relit un rapport JUnit deja produit (pytest --junitxml=rapport.xml)

Entree : docs/exigences/exigences.csv (separateur point-virgule, UTF-8), la source unique des exigences.

Statut de chaque exigence (quatre valeurs : satisfaite, partiellement satisfaite, non satisfaite, non testee) :
1. un test lie qui ECHOUE donne « non satisfaite », meme si un statut est declare ;
2. sinon, un statut declare dans le CSV (statut_declare) l'emporte ;
3. sinon, sans test lie : « non testee » ;
4. sinon, tous les tests lies reussis : « satisfaite » ; un test saute (artefacts absents) ou « xfail » : « non testee ».
Un identifiant de test sans crochets couvre toutes ses variantes parametrees ; l'identifiant « tests/ » designe toute la
suite (reussie si 0 echec et 0 test saute).

Le script sort avec le code 1 (la matrice n'est alors pas ecrite) si : une ligne a un statut declare sans ecart ou sans
action ; un identifiant de test du CSV n'existe pas dans le rapport ; le rapport JUnit donne n'existe pas ; ou une
exigence devient « non satisfaite » parce qu'un test lie echoue alors que le CSV n'ecrit ni cause ni consequence (ecart
vide) : cause, consequence et action doivent etre ecrites a la main dans le CSV, pas deduites. Un test SAUTE ne bloque pas
(un clone sans artefacts doit pouvoir generer la matrice) : la ligne passe « non testee ». Bibliotheque standard seulement.
"""

import csv
import datetime
import os
import platform
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from importlib import metadata

# racine du depot = dossier parent de scripts/ (les commandes sont lancees depuis ce dossier)
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)

CHEMIN_CSV = os.path.join(RACINE_DEPOT, "docs", "exigences", "exigences.csv")
CHEMIN_MATRICE = os.path.join(RACINE_DEPOT, "docs", "recette", "matrice_conformite.md")

# paquets dont la version est notee dans la matrice (la version testee ne se limite pas au commit)
PAQUETS = ["pandas", "numpy", "scikit-learn", "xgboost", "lightgbm", "torch", "streamlit", "optuna", "pytest"]

STATUT_OK = "satisfaite"
STATUT_PARTIEL = "partiellement satisfaite"
STATUT_KO = "non satisfaite"
STATUT_NON_TESTE = "non testée"
STATUTS = [STATUT_OK, STATUT_PARTIEL, STATUT_KO, STATUT_NON_TESTE]

SUITE_ENTIERE = "tests/"


def lire_exigences(chemin):
    """
    Lit la table des exigences (separateur point-virgule, UTF-8).

    Parameters
    ----------
    chemin : str
        Le chemin de exigences.csv.

    Returns
    -------
    list de dict
        Une entree par exigence, cles = noms de colonnes ; les espaces de bord sont retires.
    """
    lignes = []
    with open(chemin, encoding="utf-8", newline="") as fichier:
        lecteur = csv.DictReader(fichier, delimiter=";")
        for brute in lecteur:
            ligne = {}
            for cle in brute:
                ligne[cle] = (brute[cle] or "").strip()
            lignes.append(ligne)
    return lignes


def verifier_table(lignes):
    """
    Cherche les defauts de la table elle-meme (avant toute execution de pytest).

    Parameters
    ----------
    lignes : list de dict
        Le resultat de `lire_exigences`.

    Returns
    -------
    list de str
        Un message par defaut : statut declare inconnu, ou statut declare sans ecart ni action.
    """
    erreurs = []
    for ligne in lignes:
        declare = ligne["statut_declare"]
        if declare != "" and declare not in STATUTS:
            erreurs.append(f"{ligne['id']} : statut declare inconnu {declare!r}")
        if declare != "" and ligne["ecart"] == "":
            erreurs.append(f"{ligne['id']} : statut declare sans ecart")
        if declare != "" and ligne["action"] == "":
            erreurs.append(f"{ligne['id']} : statut declare sans action")
    return erreurs


def lancer_pytest(chemin_junit):
    """
    Lance pytest sur tests/ (une seule fois) et ecrit le rapport JUnit.

    Parameters
    ----------
    chemin_junit : str
        Le fichier XML a ecrire.

    Returns
    -------
    int
        Le code de sortie de pytest (0 : tout passe, 1 : au moins un echec ; les autres sont des erreurs d'usage).
    """
    commande = [sys.executable, "-m", "pytest", "tests", "-p", "no:cacheprovider", "-q", "--junitxml", chemin_junit]
    print("Lancement de pytest :", " ".join(commande), flush=True)
    execution = subprocess.run(commande, cwd=RACINE_DEPOT)  # sortie affichee en direct
    return execution.returncode


def lire_junit(chemin):
    """
    Lit un rapport JUnit de pytest.

    Parameters
    ----------
    chemin : str
        Le fichier XML.

    Returns
    -------
    dict
        identifiant du test (« tests/fichier.py::nom[param] ») -> (resultat, message), avec resultat parmi
        « passed », « failed », « skipped », « xfail ».
    """
    resultats = {}
    arbre = ET.parse(chemin)
    for cas in arbre.getroot().iter("testcase"):
        identifiant = cas.get("classname", "").replace(".", "/") + ".py::" + cas.get("name", "")
        resultat = "passed"
        message = ""
        for enfant in cas:
            if enfant.tag in ("failure", "error"):
                resultat = "failed"
                message = (enfant.get("message") or "")[:200]
            elif enfant.tag == "skipped":
                if enfant.get("type") == "pytest.xfail":
                    resultat = "xfail"
                else:
                    resultat = "skipped"
                message = (enfant.get("message") or "")[:200]
        resultats[identifiant] = (resultat, message)
    return resultats


def resultats_du_test(identifiant, resultats):
    """
    Retrouve les resultats d'un identifiant de test (avec toutes ses variantes parametrees).

    Parameters
    ----------
    identifiant : str
        « tests/fichier.py::nom », ou « tests/ » pour toute la suite.
    resultats : dict
        Le resultat de `lire_junit`.

    Returns
    -------
    list de (str, str, str)
        Des triplets (identifiant complet, resultat, message) ; vide si le test n'existe pas.
    """
    trouves = []
    for complet in sorted(resultats):
        if identifiant == SUITE_ENTIERE or complet == identifiant or complet.startswith(identifiant + "["):
            trouves.append((complet, resultats[complet][0], resultats[complet][1]))
    return trouves


def calculer_statut(ligne, resultats):
    """
    Calcule le statut d'une exigence d'apres ses tests et son statut declare.

    Parameters
    ----------
    ligne : dict
        Une ligne de la table.
    resultats : dict
        Le resultat de `lire_junit`.

    Returns
    -------
    tuple (str, str, list de str)
        Le statut, une explication automatique (vide si le CSV suffit) et les identifiants de test introuvables.
    """
    identifiants = ligne["tests"].split()
    introuvables = []
    tous = []  # (identifiant complet, resultat, message) de tous les tests lies
    for identifiant in identifiants:
        trouves = resultats_du_test(identifiant, resultats)
        if len(trouves) == 0:
            introuvables.append(identifiant)
        tous.extend(trouves)

    echecs = []
    sautes = []
    xfails = []
    for complet, resultat, message in tous:
        if resultat == "failed":
            echecs.append(complet)
        elif resultat == "skipped":
            sautes.append(complet + " (" + message + ")")
        elif resultat == "xfail":
            xfails.append(complet)

    declare = ligne["statut_declare"]
    if len(echecs) > 0:
        return STATUT_KO, "Test en échec : " + ", ".join(echecs), introuvables
    if declare != "":
        return declare, "", introuvables
    if len(identifiants) == 0:
        return STATUT_NON_TESTE, "Aucun test lié.", introuvables
    if len(sautes) > 0:
        return STATUT_NON_TESTE, "Test sauté (artefacts absents ?) : " + sautes[0], introuvables
    if len(xfails) > 0 and SUITE_ENTIERE not in identifiants:
        return STATUT_NON_TESTE, "Échec attendu (xfail) : " + xfails[0], introuvables
    return STATUT_OK, "", introuvables


def commande_git(arguments):
    """
    Lance une commande git en lecture seule et renvoie sa sortie.

    Parameters
    ----------
    arguments : list de str
        Les arguments apres « git ».

    Returns
    -------
    str
        La sortie standard sans espaces de bord (chaine vide si git echoue).
    """
    try:
        execution = subprocess.run(["git"] + arguments, cwd=RACINE_DEPOT, capture_output=True, text=True)
    except OSError:
        return ""
    return execution.stdout.strip()


def version_testee():
    """
    Decrit la version testee : commit court, avec la mention des modifications locales si l'arbre n'est pas propre.

    Returns
    -------
    str
        Par exemple « c77bf83 + modifications locales ».
    """
    commit = commande_git(["rev-parse", "--short", "HEAD"])
    if commit == "":
        return "commit inconnu (git indisponible)"
    if commande_git(["status", "--porcelain"]) != "":
        return commit + " + modifications locales"
    return commit


def versions_des_paquets():
    """
    Releve les versions de Python et des paquets principaux.

    Returns
    -------
    str
        Une ligne, par exemple « Python 3.13.1, pandas 2.3.0, ... ».
    """
    morceaux = ["Python " + platform.python_version()]
    for paquet in PAQUETS:
        try:
            morceaux.append(paquet + " " + metadata.version(paquet))
        except metadata.PackageNotFoundError:
            morceaux.append(paquet + " (absent)")
    return ", ".join(morceaux)


def nettoyer(texte):
    """
    Prepare un texte pour une cellule de tableau Markdown (pas de barre verticale).

    Parameters
    ----------
    texte : str
        Le texte brut.

    Returns
    -------
    str
        Le texte sans barre verticale.
    """
    return texte.replace("|", "/")


def cellule_preuve(ligne):
    """
    Construit la cellule « preuve » : fichiers de tests et fichiers de preuve en liens cliquables.

    Parameters
    ----------
    ligne : dict
        Une ligne de la table.

    Returns
    -------
    str
        Du Markdown : les fichiers de tests cites (lien) avec le nom de chaque test, puis le texte de la colonne preuve (chaque chemin existant devient un lien).
    """
    morceaux = []
    deja = []
    noms_par_fichier = {}  # fichier de tests -> noms courts des tests cites (la partie apres « :: »)
    for identifiant in ligne["tests"].split():
        fichier = identifiant.split("::")[0]
        if fichier not in deja:
            deja.append(fichier)
            noms_par_fichier[fichier] = []
        if "::" in identifiant:
            noms_par_fichier[fichier].append(identifiant.split("::")[1])
    for fichier in deja:
        lien = f"[{fichier}](../../{fichier})"
        if len(noms_par_fichier[fichier]) > 0:
            lien = lien + " : " + ", ".join(noms_par_fichier[fichier])
        morceaux.append(lien)
    texte = []
    for mot in ligne["preuve"].split():
        nu = mot.strip(",;()«»")  # le mot sans ponctuation de bord
        if "/" in nu and os.path.exists(os.path.join(RACINE_DEPOT, nu)):
            texte.append(mot.replace(nu, f"[{nu}](../../{nu})"))
        else:
            texte.append(mot)
    if len(texte) > 0:
        morceaux.append(" ".join(texte))
    return nettoyer("<br>".join(morceaux))


def taux(compte, total):
    """
    Formate un taux de conformite.

    Parameters
    ----------
    compte : float
        Le nombre d'exigences comptees comme satisfaites (les partielles pesant 0 ou 0,5).
    total : int
        Le nombre d'exigences du perimetre.

    Returns
    -------
    str
        Par exemple « 30 / 60 = 50 % ».
    """
    if total == 0:
        return "0 / 0"
    pourcentage = 100.0 * compte / total
    return f"{compte:g} / {total} = {pourcentage:.0f} %".replace(".", ",")


def lignes_tableau(entrees):
    """
    Ecrit les lignes d'un tableau Markdown d'exigences.

    Parameters
    ----------
    entrees : list de (dict, str, str)
        Des triplets (ligne de la table, statut, explication automatique).

    Returns
    -------
    list de str
        L'en-tete du tableau puis une ligne par exigence.
    """
    sortie = ["| ID | Description | Critère d'acceptation | Méthode | Preuve | Statut |", "|---|---|---|---|---|---|"]
    for ligne, statut, auto in entrees:
        cellules = [ligne["id"], nettoyer(ligne["description"]), nettoyer(ligne["critere_acceptation"]),
                    ligne["methode"], cellule_preuve(ligne), statut]
        sortie.append("| " + " | ".join(cellules) + " |")
    return sortie


def ecrire_matrice(lignes, statuts, autos, resultats, duree):
    """
    Ecrit docs/recette/matrice_conformite.md.

    Parameters
    ----------
    lignes : list de dict
        La table des exigences.
    statuts : dict
        identifiant -> statut calcule.
    autos : dict
        identifiant -> explication automatique (test en echec, test saute...).
    resultats : dict
        Le resultat de `lire_junit` (pour le bilan du run).
    duree : float ou None
        La duree de pytest en secondes (None si le rapport etait deja fait).
    """
    hors_bonus = []
    bonus = []
    for ligne in lignes:
        entree = (ligne, statuts[ligne["id"]], autos[ligne["id"]])
        if ligne["priorite"] == "bonus":
            bonus.append(entree)
        else:
            hors_bonus.append(entree)

    # decomptes par statut, sur les deux perimetres
    compte_initial = {}
    compte_hors_bonus = {}
    for statut in STATUTS:
        compte_initial[statut] = 0
        compte_hors_bonus[statut] = 0
    for ligne in lignes:
        statut = statuts[ligne["id"]]
        compte_initial[statut] = compte_initial[statut] + 1
        if ligne["priorite"] != "bonus":
            compte_hors_bonus[statut] = compte_hors_bonus[statut] + 1

    # bilan du run : nombre de tests par resultat
    bilan = {"passed": 0, "failed": 0, "skipped": 0, "xfail": 0}
    for identifiant in resultats:
        bilan[resultats[identifiant][0]] = bilan[resultats[identifiant][0]] + 1

    maintenant = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    texte = []
    texte.append("# Matrice de conformité")
    texte.append("")
    texte.append("Fichier **généré** par `scripts/generer_matrice_conformite.py` : ne pas le modifier à la main. "
                 "Source des exigences : [`docs/exigences/exigences.csv`](../exigences/exigences.csv).")
    texte.append("")
    texte.append(f"- Date de génération : {maintenant}")
    texte.append(f"- Commit testé : {version_testee()}")
    texte.append(f"- Environnement : {versions_des_paquets()}")
    texte.append("- Pour la régénérer (lance pytest sur `tests/`, de 3 à 8 minutes selon la machine) : "
                 "`python scripts/generer_matrice_conformite.py`")
    texte.append("- Sans relancer pytest : `python scripts/generer_matrice_conformite.py rapport.xml`, "
                 "avec un rapport produit par `pytest tests --junitxml=rapport.xml`")
    if duree is None:
        texte.append(f"- Rapport JUnit relu (pytest non relancé) : la ligne « tests/ » (EX-17) est calculée sur ce rapport "
                     f"seul, qui compte {len(resultats)} tests ; s'il ne couvre pas toute la suite, EX-17 ne le dit pas")
    else:
        texte.append(f"- Durée de pytest : {duree:.0f} s")
    texte.append(f"- Bilan du run : {bilan['passed']} réussis, {bilan['failed']} échoués, "
                 f"{bilan['skipped']} sautés, {bilan['xfail']} échecs attendus (xfail), sur {len(resultats)} tests collectés")
    texte.append("")
    texte.append("Statuts : « satisfaite » = tous les tests liés réussissent ; « partiellement satisfaite », « non satisfaite » "
                 "et « non testée » viennent soit du CSV (statut déclaré, avec écart et action), soit du run (test en échec : "
                 "non satisfaite ; test sauté faute d'artefacts : non testée). Un test sauté ne prouve rien.")
    texte.append("")

    texte.append("## Taux de conformité")
    texte.append("")
    texte.append("| Statut | Périmètre initial (toutes les lignes) | Périmètre hors bonus |")
    texte.append("|---|---|---|")
    for statut in STATUTS:
        texte.append(f"| {statut} | {compte_initial[statut]} | {compte_hors_bonus[statut]} |")
    texte.append(f"| **Total** | {len(lignes)} | {len(hors_bonus)} |")
    texte.append("")
    initial_strict = compte_initial[STATUT_OK]
    initial_large = compte_initial[STATUT_OK] + 0.5 * compte_initial[STATUT_PARTIEL]
    hors_strict = compte_hors_bonus[STATUT_OK]
    hors_large = compte_hors_bonus[STATUT_OK] + 0.5 * compte_hors_bonus[STATUT_PARTIEL]
    texte.append("| Taux | Périmètre initial | Périmètre hors bonus |")
    texte.append("|---|---|---|")
    texte.append(f"| Strict (seules les « satisfaites » comptent) | {taux(initial_strict, len(lignes))} | "
                 f"{taux(hors_strict, len(hors_bonus))} |")
    texte.append(f"| Indicatif (les « partiellement satisfaites » comptent 0,5) | {taux(initial_large, len(lignes))} | "
                 f"{taux(hors_large, len(hors_bonus))} |")
    texte.append("")
    texte.append("Le périmètre initial est l'engagement de la soutenance 1 (54 services) et du rapport de prototypage "
                 "(EX-01 à EX-24), plus deux critères de réussite de la slide 1 (SC-01, SC-02). Les lignes « bonus » sont "
                 "la Phase 6 (plateforme) et le Transformer, optionnels dans le cahier des charges.")
    texte.append("")

    texte.append("## Exigences indispensables et souhaitables")
    texte.append("")
    texte.extend(lignes_tableau(hors_bonus))
    texte.append("")
    texte.append("## Exigences bonus")
    texte.append("")
    texte.extend(lignes_tableau(bonus))
    texte.append("")

    texte.append("## Écarts : cause, conséquence, action")
    texte.append("")
    texte.append("| ID | Statut | Écart (cause et conséquence) | Action |")
    texte.append("|---|---|---|---|")
    for ligne in lignes:
        statut = statuts[ligne["id"]]
        if statut == STATUT_OK:
            continue
        ecart = ligne["ecart"]
        if autos[ligne["id"]] != "":
            ecart = (ecart + " " + autos[ligne["id"]]).strip()
        action = ligne["action"]
        if action == "":
            action = "Voir l'écart."
        texte.append(f"| {ligne['id']} | {statut} | {nettoyer(ecart)} | {nettoyer(action)} |")
    texte.append("")

    os.makedirs(os.path.dirname(CHEMIN_MATRICE), exist_ok=True)
    with open(CHEMIN_MATRICE, "w", encoding="utf-8") as fichier:
        fichier.write("\n".join(texte))


def main():
    """
    Point d'entree : lit la table, obtient le rapport JUnit (pytest ou fichier donne), ecrit la matrice.

    Returns
    -------
    int
        0 si la matrice est ecrite, 1 si la table est incoherente, si un test cite ou le rapport n'existe pas, ou si une
        exigence echoue sans ecart ecrit.
    """
    lignes = lire_exigences(CHEMIN_CSV)
    erreurs = verifier_table(lignes)
    if len(erreurs) > 0:
        print("Table des exigences incoherente :", file=sys.stderr)
        for erreur in erreurs:
            print("  - " + erreur, file=sys.stderr)
        return 1

    duree = None
    if len(sys.argv) > 1:
        chemin_junit = sys.argv[1]
        if not os.path.exists(chemin_junit):
            print(f"Rapport JUnit introuvable : {chemin_junit}", file=sys.stderr)
            return 1
    else:
        dossier_temporaire = tempfile.mkdtemp(prefix="matrice_conformite_")
        chemin_junit = os.path.join(dossier_temporaire, "junit.xml")
        debut = time.time()
        code = lancer_pytest(chemin_junit)
        duree = time.time() - debut
        if code not in (0, 1) or not os.path.exists(chemin_junit):
            print(f"pytest a echoue avec le code {code} sans produire de rapport", file=sys.stderr)
            return 1
    resultats = lire_junit(chemin_junit)

    statuts = {}
    autos = {}
    introuvables = []
    sans_ecart = []  # lignes devenues « non satisfaites » par un test en echec, sans ecart ecrit dans le CSV
    for ligne in lignes:
        statut, auto, manquants = calculer_statut(ligne, resultats)
        statuts[ligne["id"]] = statut
        autos[ligne["id"]] = auto
        for identifiant in manquants:
            introuvables.append(f"{ligne['id']} : {identifiant}")
        if statut == STATUT_KO and ligne["ecart"] == "" and auto.startswith("Test en échec"):
            sans_ecart.append(f"{ligne['id']} : {auto}")
    if len(introuvables) > 0:
        print("Tests cites par le CSV introuvables dans le rapport :", file=sys.stderr)
        for message in introuvables:
            print("  - " + message, file=sys.stderr)
        return 1

    if len(sans_ecart) > 0:
        print("Exigences en echec sans ecart ecrit dans le CSV (cause, consequence et action a ajouter) :", file=sys.stderr)
        for message in sans_ecart:
            print("  - " + message, file=sys.stderr)
        return 1

    ecrire_matrice(lignes, statuts, autos, resultats, duree)
    repartition = {}
    for statut in STATUTS:
        repartition[statut] = 0
    for identifiant in statuts:
        repartition[statuts[identifiant]] = repartition[statuts[identifiant]] + 1
    print(f"Matrice ecrite : {CHEMIN_MATRICE}")
    print(f"{len(lignes)} exigences : {repartition}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
