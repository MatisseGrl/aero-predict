"""
Mesure l'incertitude d'echantillonnage des chiffres de test (bootstrap sur les moteurs) et archive les donnees brutes.

Pourquoi ce script ? Le jeu de test officiel compte 100 a 259 moteurs par sous-jeu : un RMSE sur 100 moteurs est une
estimation, pas une constante. Ce script publie, pour chaque sous-jeu et chaque modele, la valeur ponctuelle et un
intervalle de confiance a 95 % (RMSE, score NASA, surestimes de plus de 20 cycles, alertes manquees), puis la
difference appariee de l'ensemble LSTM (5 reseaux) contre XGBoost, contre LightGBM et contre le LSTM a 1 reseau.

C'est une MESURE sur le jeu de test, faite une fois : rien n'est choisi ni regle d'apres ces chiffres (EX-10).

Sorties, dans le dossier de sortie (docs/resultats/incertitude/ par defaut, option --sortie pour un autre) :
- incertitude_<SOUS_JEU>_brut.csv : une ligne par moteur et par modele (vraie RUL, prediction au dernier cycle) ;
  ces fichiers suffisent a refaire tout le calcul sans les fichiers de predictions non versionnes ;
- incertitude.json : les resultats et les conditions (date, commit, graine, nombre de tirages, methode) ;
- README.md : les memes resultats en tableaux lisibles.

Garde-fou : la prediction lue est celle du DERNIER cycle observe de chaque moteur (celle des metriques publiees) ;
si le RMSE recalcule differe du RMSE du JSON du contrat (metriques_test.rmse), le script s'arrete en erreur.

Utilisation, depuis la racine du depot :
    python scripts/mesurer_incertitude.py
    python scripts/mesurer_incertitude.py --sortie /un/autre/dossier --nb-tirages 500
"""

import argparse
import csv
import datetime
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata

import numpy as np

# racine du depot = dossier parent de scripts/ ; elle est ajoutee au chemin d'import pour "import src..."
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src.contrat_predictions import (  # noqa: E402
    MODELES_CONNUS,
    SOUS_JEUX,
    extraire_dernier_cycle,
    lire_predictions,
    lister_predictions,
    metriques_dernier_cycle,
)
from src.incertitude import (  # noqa: E402
    GRAINE_DEFAUT,
    METRIQUES,
    NB_TIRAGES_DEFAUT,
    difference_appariee,
    intervalle_bootstrap,
)

DOSSIER_SORTIE_DEFAUT = os.path.join(RACINE_DEPOT, "docs", "resultats", "incertitude")

# modele de reference des comparaisons (l'ensemble de 5 LSTM) et ses trois adversaires
MODELE_REFERENCE = "lstm"
ADVERSAIRES = ["xgboost_phase3", "lightgbm", "lstm_1_reseau"]

# tolerance relative entre le RMSE recalcule et celui du JSON du contrat (arrondis d'ecriture du CSV)
TOLERANCE_RELATIVE = 1e-4

METHODE = (
    "Bootstrap sur les MOTEURS (pas sur les cycles) : a chaque tirage, autant de moteurs que dans le jeu de test sont "
    "tires avec remise, les metriques sont recalculees avec les fonctions de src/evaluation.py, et l'intervalle a 95 % "
    "est la methode des percentiles (2,5 % et 97,5 %). La comparaison de deux modeles est APPARIEE : memes moteurs "
    "tires pour les deux, intervalle de la difference (A moins B) ; une difference negative veut dire que A fait mieux."
)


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
    Decrit la version mesuree : commit court, avec la mention des modifications locales si l'arbre n'est pas propre.

    Returns
    -------
    str
        Par exemple « eeb8a77 + modifications locales ».
    """
    commit = commande_git(["rev-parse", "--short", "HEAD"])
    if commit == "":
        return "commit inconnu (git indisponible)"
    if commande_git(["status", "--porcelain"]) != "":
        return commit + " + modifications locales"
    return commit


def version_paquet(nom):
    """
    Donne la version installee d'un paquet Python.

    Parameters
    ----------
    nom : str
        Nom du paquet (par exemple « xgboost »).

    Returns
    -------
    str
        La version, ou « inconnue » si le paquet n'est pas installe.
    """
    try:
        return metadata.version(nom)
    except metadata.PackageNotFoundError:
        return "inconnue"


def lire_dernier_cycle(sous_jeu, modele):
    """
    Lit la prediction au dernier cycle de chaque moteur et verifie le RMSE contre le JSON du contrat.

    Le jeu de test sert ici a MESURER l'incertitude, jamais a choisir quoi que ce soit (EX-10).

    Parameters
    ----------
    sous_jeu : str
        FD001 a FD004.
    modele : str
        Cle du modele (cle de MODELES_CONNUS).

    Returns
    -------
    tuple (pandas.DataFrame, float)
        Une ligne par moteur (unit_number, rul_vraie, rul_predite), triee par moteur ; puis le RMSE publie
        (metriques_test.rmse du JSON du contrat), pour re-verifier plus tard la valeur ecrite.
    """
    predictions, metadonnees = lire_predictions(sous_jeu, modele)  # DataFrame valide et ses metadonnees
    recalcule = metriques_dernier_cycle(predictions)["rmse"]  # fonction du depot, protocole des metriques publiees
    publie = float(metadonnees["metriques_test"]["rmse"])
    limite = TOLERANCE_RELATIVE * max(1.0, abs(publie))
    if abs(recalcule - publie) > limite:
        raise SystemExit(
            "Arret : RMSE recalcule " + str(recalcule) + " different du RMSE du JSON du contrat " + str(publie)
            + " pour " + sous_jeu + " / " + modele + " : la prediction lue n'est pas celle des metriques publiees."
        )
    derniers = extraire_dernier_cycle(predictions)
    return derniers[["unit_number", "rul_vraie", "rul_predite"]], publie


def ecrire_csv_brut(chemin, lignes):
    """
    Ecrit le CSV brut d'un sous-jeu : une ligne par moteur et par modele.

    Parameters
    ----------
    chemin : str
        Chemin du fichier a ecrire.
    lignes : list de tuple
        (modele, unit_number, rul_vraie, rul_predite).
    """
    with open(chemin, "w", encoding="utf-8", newline="") as fichier:
        ecrivain = csv.writer(fichier)
        ecrivain.writerow(["modele", "unit_number", "rul_vraie", "rul_predite"])
        for ligne in lignes:
            ecrivain.writerow([ligne[0], int(ligne[1]), repr(float(ligne[2])), repr(float(ligne[3]))])


def mesurer_sous_jeu(sous_jeu, modeles, nb_tirages, graine):
    """
    Mesure tous les modeles d'un sous-jeu : intervalles et comparaisons appariees. N'ecrit RIEN sur le disque.

    Parameters
    ----------
    sous_jeu : str
        FD001 a FD004.
    modeles : list de str
        Les modeles disponibles pour ce sous-jeu.
    nb_tirages : int
        Nombre de tirages bootstrap.
    graine : int
        Graine du generateur.

    Returns
    -------
    tuple (dict, list, list)
        Les resultats par modele, la liste des comparaisons appariees, puis les lignes du CSV brut
        (modele, unit_number, rul_vraie, rul_predite).
    """
    donnees = {}
    lignes_csv = []
    resultats = {}
    for modele in modeles:
        derniers, publie = lire_dernier_cycle(sous_jeu, modele)
        donnees[modele] = derniers
        for i in range(len(derniers)):
            ligne = derniers.iloc[i]
            lignes_csv.append((modele, ligne["unit_number"], ligne["rul_vraie"], ligne["rul_predite"]))
        vrais = derniers["rul_vraie"].to_numpy(dtype=float)
        predits = derniers["rul_predite"].to_numpy(dtype=float)
        entree = {}
        entree["nom_affiche"] = MODELES_CONNUS[modele]
        entree["nb_moteurs"] = int(len(derniers))
        entree["metriques"] = intervalle_bootstrap(vrais, predits, nb_tirages, graine)
        # 2e controle : la valeur ponctuelle reellement ecrite (autre chemin de code) egale le RMSE publie
        ecrit = entree["metriques"]["rmse"]["valeur"]
        if abs(ecrit - publie) > TOLERANCE_RELATIVE * max(1.0, abs(publie)):
            raise SystemExit(
                "Arret : valeur ponctuelle du RMSE " + str(ecrit) + " differente du RMSE publie " + str(publie)
                + " pour " + sous_jeu + " / " + modele + "."
            )
        resultats[modele] = entree

    comparaisons = []
    a = donnees[MODELE_REFERENCE]
    for adversaire in ADVERSAIRES:
        b = donnees[adversaire]
        # appariement : memes moteurs ET meme RUL vraie des deux cotes (celle de A sert pour les deux)
        if list(a["unit_number"]) != list(b["unit_number"]):
            raise SystemExit("Arret : les moteurs de " + MODELE_REFERENCE + " et " + adversaire + " different (" + sous_jeu + ").")
        if not np.array_equal(a["rul_vraie"].to_numpy(dtype=float), b["rul_vraie"].to_numpy(dtype=float)):
            raise SystemExit("Arret : la RUL vraie de " + MODELE_REFERENCE + " et de " + adversaire + " differe (" + sous_jeu + ").")
        vrais = a["rul_vraie"].to_numpy(dtype=float)
        comparaison = difference_appariee(
            vrais, a["rul_predite"].to_numpy(dtype=float), b["rul_predite"].to_numpy(dtype=float), nb_tirages, graine
        )
        entree = {"modele_a": MODELE_REFERENCE, "modele_b": adversaire}
        entree["rmse"] = comparaison["rmse"]
        entree["score_nasa"] = comparaison["score_nasa"]
        comparaisons.append(entree)
    return resultats, comparaisons, lignes_csv


def modeles_par_sous_jeu(disponibles):
    """
    Regroupe les modeles disponibles par sous-jeu et verifie qu'il ne manque rien pour la mesure.

    S'arrete en erreur (SystemExit) si un sous-jeu n'a aucun modele, ou s'il manque le modele de reference
    ou l'un de ses adversaires : sans cela le script ecrirait un resultat vide ou partiel.

    Parameters
    ----------
    disponibles : pandas.DataFrame
        Sortie de lister_predictions (colonnes sous_jeu et modele).

    Returns
    -------
    dict
        {sous_jeu: [modeles]} pour les 4 sous-jeux.
    """
    par_sous_jeu = {}
    for sous_jeu in SOUS_JEUX:
        modeles = []
        for i in range(len(disponibles)):
            if disponibles.iloc[i]["sous_jeu"] == sous_jeu:
                modeles.append(disponibles.iloc[i]["modele"])
        if len(modeles) == 0:
            raise SystemExit("Arret : aucune prediction pour " + sous_jeu + " (sorties/predictions/ absent ou vide ?).")
        for requis in [MODELE_REFERENCE] + ADVERSAIRES:
            if requis not in modeles:
                raise SystemExit("Arret : le modele " + requis + " manque pour " + sous_jeu + " (comparaisons impossibles).")
        par_sous_jeu[sous_jeu] = modeles
    return par_sous_jeu


def formater(valeur, metrique):
    """
    Met un nombre en forme : entier pour les comptes, une decimale pour le RMSE, entier arrondi pour le score NASA.

    Parameters
    ----------
    valeur : float
        Le nombre a afficher.
    metrique : str
        Nom de la metrique.

    Returns
    -------
    str
        Le texte a ecrire dans le tableau.
    """
    if metrique == "rmse":
        return format(valeur, ".2f")
    return format(valeur, ".0f")


def ecrire_readme(chemin, rapport):
    """
    Ecrit le README lisible a partir du dictionnaire de resultats.

    Parameters
    ----------
    chemin : str
        Chemin du README a ecrire.
    rapport : dict
        Le contenu de incertitude.json.
    """
    texte = []
    texte.append("# Incertitude des chiffres de test (bootstrap sur les moteurs)\n")
    texte.append("Fichier genere par `scripts/mesurer_incertitude.py`, ne pas modifier a la main.\n")
    texte.append("- Date : " + rapport["date"])
    texte.append("- Version : " + rapport["commit"])
    texte.append("- Plateforme : " + rapport["plateforme"] + ", numpy " + rapport["version_numpy"] + ", xgboost " + rapport["version_xgboost"])
    texte.append("- XGBoost depend de la plateforme (ADR-0011) : sa valeur ponctuelle est celle du fichier de contrat de CETTE machine, elle peut differer du chiffre publie ailleurs.")
    texte.append("- Graine : " + str(rapport["graine"]) + ", tirages : " + str(rapport["nb_tirages"]))
    texte.append("- Methode : " + rapport["methode"])
    texte.append("- Statut : mesure sur le jeu de test officiel, faite une fois ; rien n'est choisi d'apres (EX-10).")
    texte.append("- Donnees brutes : `incertitude_FD00X_brut.csv` (une ligne par moteur et par modele).\n")

    for sous_jeu in SOUS_JEUX:
        if sous_jeu not in rapport["resultats"]:
            continue
        texte.append("## " + sous_jeu + "\n")
        texte.append("Chaque case : valeur ponctuelle [intervalle a 95 %].\n")
        texte.append("| Modele | Moteurs | RMSE | Score NASA | Surestimes > 20 cycles | Alertes manquees |")
        texte.append("|---|---|---|---|---|---|")
        for modele in rapport["resultats"][sous_jeu]:
            entree = rapport["resultats"][sous_jeu][modele]
            cases = [entree["nom_affiche"], str(entree["nb_moteurs"])]
            for metrique in METRIQUES:
                m = entree["metriques"][metrique]
                cases.append(
                    formater(m["valeur"], metrique) + " [" + formater(m["bas"], metrique) + " ; " + formater(m["haut"], metrique) + "]"
                )
            texte.append("| " + " | ".join(cases) + " |")
        texte.append("")
        comparaisons = rapport["comparaisons"][sous_jeu]
        if len(comparaisons) > 0:
            texte.append("Comparaisons appariees (A moins B ; negatif = A meilleur) :\n")
            texte.append("| A contre B | Difference de RMSE [95 %] | A meilleur (RMSE) | Difference de score NASA [95 %] | A meilleur (score) |")
            texte.append("|---|---|---|---|---|")
            for c in comparaisons:
                r = c["rmse"]
                s = c["score_nasa"]
                texte.append(
                    "| " + MODELES_CONNUS[c["modele_a"]] + " contre " + MODELES_CONNUS[c["modele_b"]]
                    + " | " + format(r["difference"], "+.2f") + " [" + format(r["bas"], "+.2f") + " ; " + format(r["haut"], "+.2f") + "]"
                    + " | " + format(100 * r["part_a_meilleur"], ".1f") + " % des tirages"
                    + " | " + format(s["difference"], "+.0f") + " [" + format(s["bas"], "+.0f") + " ; " + format(s["haut"], "+.0f") + "]"
                    + " | " + format(100 * s["part_a_meilleur"], ".1f") + " % des tirages |"
                )
            texte.append("")
    texte.append("## Limites\n")
    texte.append("- Le bootstrap mesure la dispersion due au choix des moteurs du jeu de test, PAS celle de l'entrainement (graines, reglages).")
    texte.append("- Un intervalle de difference qui contient 0 veut dire que l'ecart observe ne se distingue pas du bruit d'echantillonnage de ce jeu de test ; il ne prouve pas que les deux modeles sont equivalents.")
    texte.append("- Les seuils (20 cycles de surestimation, 30 cycles d'alerte) sont ceux du depot, le seuil d'alerte est une hypothese de travail de l'equipe.")
    texte.append("- Sur de petits nombres (surestimes, alertes manquees), l'intervalle bootstrap est grossier : peu de valeurs possibles.")
    texte.append("- Quand aucun cas n'est observe, le bootstrap donne [0 ; 0] : cela ne veut PAS dire risque nul. Avec n moteurs et aucun cas, la regle de trois donne une borne haute d'environ 3/n de la flotte (3 % pour 100 moteurs).")
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write("\n".join(texte) + "\n")


def principal():
    """
    Point d'entree : mesure les 4 sous-jeux en memoire, puis seulement ensuite ecrit CSV bruts, JSON et README.
    """
    analyseur = argparse.ArgumentParser(description="Intervalles de confiance bootstrap des chiffres de test.")
    analyseur.add_argument("--sortie", default=DOSSIER_SORTIE_DEFAUT, help="dossier de sortie")
    analyseur.add_argument("--nb-tirages", type=int, default=NB_TIRAGES_DEFAUT)
    analyseur.add_argument("--graine", type=int, default=GRAINE_DEFAUT)
    arguments = analyseur.parse_args()
    if arguments.nb_tirages < 1:
        analyseur.error("--nb-tirages doit valoir au moins 1")

    debut = time.time()
    par_sous_jeu = modeles_par_sous_jeu(lister_predictions())  # s'arrete ici si quelque chose manque

    rapport = {}
    rapport["date"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    rapport["commit"] = version_testee()
    rapport["plateforme"] = platform.system() + " " + platform.machine()
    rapport["version_numpy"] = version_paquet("numpy")
    rapport["version_xgboost"] = version_paquet("xgboost")
    rapport["graine"] = arguments.graine
    rapport["nb_tirages"] = arguments.nb_tirages
    rapport["methode"] = METHODE
    rapport["resultats"] = {}
    rapport["comparaisons"] = {}
    csv_par_sous_jeu = {}

    # tout est mesure et verifie AVANT la moindre ecriture : un arret ne laisse pas un dossier a moitie ecrit
    for sous_jeu in SOUS_JEUX:
        debut_sous_jeu = time.time()
        resultats, comparaisons, lignes_csv = mesurer_sous_jeu(sous_jeu, par_sous_jeu[sous_jeu], arguments.nb_tirages, arguments.graine)
        rapport["resultats"][sous_jeu] = resultats
        rapport["comparaisons"][sous_jeu] = comparaisons
        csv_par_sous_jeu[sous_jeu] = lignes_csv
        print(sous_jeu + " : " + str(len(par_sous_jeu[sous_jeu])) + " modeles, " + format(time.time() - debut_sous_jeu, ".1f") + " s")

    os.makedirs(arguments.sortie, exist_ok=True)
    for sous_jeu in SOUS_JEUX:
        ecrire_csv_brut(os.path.join(arguments.sortie, "incertitude_" + sous_jeu + "_brut.csv"), csv_par_sous_jeu[sous_jeu])
    with open(os.path.join(arguments.sortie, "incertitude.json"), "w", encoding="utf-8") as fichier:
        json.dump(rapport, fichier, indent=2, ensure_ascii=False)
        fichier.write("\n")
    ecrire_readme(os.path.join(arguments.sortie, "README.md"), rapport)
    print("Ecrit dans " + arguments.sortie + " en " + format(time.time() - debut, ".1f") + " s")


if __name__ == "__main__":
    principal()
