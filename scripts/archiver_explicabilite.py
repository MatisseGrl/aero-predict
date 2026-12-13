"""
Archive le classement GLOBAL des capteurs de chaque modele explicable, pour les quatre sous-jeux.

REGLE DE CE SCRIPT (a lire en premier) : c'est une DESCRIPTION de modeles deja entraines, pas un reglage. Le jeu de
test officiel est lu ici pour decrire ce que chaque modele final utilise, une fois ; RIEN n'est choisi, regle ni
modifie d'apres ce qu'on y voit (exigence EX-10 : le jeu de test ne sert jamais a choisir).

Ce que le script calcule, pour FD001 a FD004 : l'importance de chaque capteur = moyenne, sur les moteurs de test, de la
valeur absolue de la contribution du capteur a la prediction du DERNIER cycle observe de chaque moteur (en cycles),
pour cinq modeles :

- xgboost_phase3 et lightgbm (modele « origine connue ») : valeurs de Shapley des arbres, natives (src/explicabilite.py) ;
- xgboost_sans_origine et lightgbm_sans_origine (modele « sans origine ») : memes valeurs de Shapley des arbres ;
- lstm (l'ensemble de 5 LSTM, modele retenu) : GRADIENTS INTEGRES (src/explicabilite_reseaux.py), PAS des valeurs de
  Shapley ; reference = « moteur neuf moyen » du train, 64 pas par defaut.

Sorties, dans docs/resultats/explicabilite/ (jamais de .md) :

- importance_capteurs.csv : sous_jeu, mode, modele, methode, rang, capteur, libelle, importance_cycles, nb_moteurs,
  contribution_moyenne_cycles (moyenne SIGNEE), part_moteurs_positifs (part des moteurs ou la contribution allonge la
  RUL predite) et reference_cycles (le point de depart des contributions : valeur de base des arbres, sortie du reseau
  pour le moteur neuf moyen). Les references different d'un modele a l'autre : les classements ne sont pas comparables
  chiffre a chiffre ;
- conditions.json : commit, date, versions des bibliotheques, nombre de pas, definition de la reference, ecarts de
  completude des gradients integres, duree du calcul ;
- importance_<sous-jeu>.png : une figure par sous-jeu (si matplotlib est installe ; sinon aucune figure, et le script le dit).

Utilisation, depuis la racine du depot (calcul sur un cœur, quelques minutes) :

    python scripts/archiver_explicabilite.py
    python scripts/archiver_explicabilite.py --sous-jeux FD001 --dossier-sortie /chemin/brouillon
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

# un seul coeur, comme l'application (voir src/inference.py) : a regler AVANT les imports de calcul
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

# racine du depot = dossier parent de scripts/ ; ajoutee au chemin d'import pour "import src..."
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

# src.explicabilite d'abord : xgboost et lightgbm sont importes AVANT torch (ordre voulu, voir src/inference.py)
from src import explicabilite as ex  # noqa: E402
from src import explicabilite_reseaux as er  # noqa: E402
from src import inference as inf  # noqa: E402
from src import sans_origine as so  # noqa: E402

SOUS_JEUX = ["FD001", "FD002", "FD003", "FD004"]
DOSSIER_SORTIE_DEFAUT = os.path.join(RACINE_DEPOT, "docs", "resultats", "explicabilite")
MODELES_ARBRES_ORIGINE = ["xgboost_phase3", "lightgbm"]  # modeles a arbres « origine connue »
MODE_ORIGINE = "origine_connue"
MODE_SANS_ORIGINE = "sans_origine"
METHODE_ARBRES = "valeurs_de_shapley_arbres"
NB_CAPTEURS_FIGURE = 8  # capteurs montres par panneau des figures
COLONNES_CSV = ["sous_jeu", "mode", "modele", "methode", "rang", "capteur", "libelle", "importance_cycles", "nb_moteurs",
                "contribution_moyenne_cycles", "part_moteurs_positifs", "reference_cycles"]


def lire_commit():
    """
    Commit git courant et indication de modifications non commitees (tracabilite du calcul).

    Returns
    -------
    (str, bool)
        L'identifiant du commit ("inconnu" si git est indisponible) et vrai si des fichiers sont modifies OU nouveaux
        (non suivis) : un script ou un module non commite ferait mentir le commit enregistre.
    """
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=RACINE_DEPOT, capture_output=True, text=True,
                                check=True).stdout.strip()
        etat = subprocess.run(["git", "status", "--porcelain"], cwd=RACINE_DEPOT,
                              capture_output=True, text=True, check=True).stdout.strip()  # fichiers nouveaux compris
    except (OSError, subprocess.CalledProcessError):
        return "inconnu", False
    return commit, etat != ""


def lire_versions():
    """
    Versions de Python et des bibliotheques qui produisent les chiffres.

    Returns
    -------
    dict
        Nom -> version (texte).
    """
    import lightgbm
    import sklearn
    import torch
    import xgboost
    versions = {}
    versions["python"] = platform.python_version()
    versions["numpy"] = np.__version__
    versions["pandas"] = pd.__version__
    versions["scikit-learn"] = sklearn.__version__
    versions["torch"] = torch.__version__
    versions["xgboost"] = xgboost.__version__
    versions["lightgbm"] = lightgbm.__version__
    try:
        import matplotlib
        versions["matplotlib"] = matplotlib.__version__
    except ImportError:
        versions["matplotlib"] = "absent"
    return versions


def lignes_du_classement(sous_jeu, mode, modele, methode, resultat):
    """
    Transforme le resultat d'une importance globale en lignes du CSV (rang 1 = capteur le plus influent).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    mode : str
        MODE_ORIGINE ou MODE_SANS_ORIGINE.
    modele : str
        La cle du modele.
    methode : str
        METHODE_ARBRES ou `er.METHODE`.
    resultat : dict
        Un resultat `importance_globale*` (disponible, avec "importance", "nb_moteurs" et "reference").

    Returns
    -------
    list de dict
        Une ligne par capteur, dans l'ordre des colonnes COLONNES_CSV.

    Raises
    ------
    RuntimeError
        Si l'importance n'est pas disponible : l'archive doit etre complete.
    """
    if not resultat["disponible"]:
        raise RuntimeError(f"{sous_jeu} {modele} : {resultat['message']}")
    lignes = []
    rang = 0
    for position in range(len(resultat["importance"])):
        rang = rang + 1
        capteur = str(resultat["importance"]["capteur"].iloc[position])
        ligne = {}
        ligne["sous_jeu"] = sous_jeu
        ligne["mode"] = mode
        ligne["modele"] = modele
        ligne["methode"] = methode
        ligne["rang"] = rang
        ligne["capteur"] = capteur
        ligne["libelle"] = ex.libelle_groupe(capteur)
        ligne["importance_cycles"] = round(float(resultat["importance"]["importance"].iloc[position]), 6)
        ligne["nb_moteurs"] = int(resultat["nb_moteurs"])
        ligne["contribution_moyenne_cycles"] = round(float(resultat["importance"]["contribution_moyenne"].iloc[position]), 6)
        ligne["part_moteurs_positifs"] = round(float(resultat["importance"]["part_positive"].iloc[position]), 4)
        ligne["reference_cycles"] = round(float(resultat["reference"]), 4)
        lignes.append(ligne)
    return lignes


def resumer_age(par_moteur):
    """
    Resume l'attribution de l'age du moteur ("time_cycles") face a celle de la somme des capteurs, moteur par moteur.

    Parameters
    ----------
    par_moteur : pandas.DataFrame
        Une ligne par moteur de test, une colonne par capteur (et "time_cycles") : attributions signees en cycles.

    Returns
    -------
    dict
        "nb_moteurs_positifs", "nb_moteurs", "moyenne_age", "moyenne_somme_capteurs", "correlation_age_capteurs".
    """
    age = par_moteur["time_cycles"].to_numpy(dtype=float)
    somme_capteurs = par_moteur.drop(columns=["time_cycles"]).sum(axis=1).to_numpy(dtype=float)
    resume = {}
    resume["nb_moteurs_positifs"] = int(np.sum(age > 0.0))
    resume["nb_moteurs"] = int(len(age))
    resume["moyenne_age"] = round(float(np.mean(age)), 2)
    resume["moyenne_somme_capteurs"] = round(float(np.mean(somme_capteurs)), 2)
    resume["correlation_age_capteurs"] = round(float(np.corrcoef(age, somme_capteurs)[0, 1]), 3)
    return resume


def calculer_sous_jeu(sous_jeu, nb_pas):
    """
    Calcule les cinq classements d'un sous-jeu (arbres origine connue, arbres sans origine, ensemble LSTM).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    nb_pas : int
        Nombre de pas des gradients integres.

    Returns
    -------
    tuple (list de dict, dict)
        (les lignes du CSV ; un resume du LSTM : "duree_s", "completude_max", "completude_moyenne", "nb_moteurs",
        "reference_cycles" et "age" = l'attribution de l'age du moteur, voir `resumer_age`).

    Raises
    ------
    RuntimeError
        Si un modele est indisponible (poids ou artefacts absents).
    """
    lignes = []
    # arbres « origine connue » + ensemble LSTM : un seul objet d'inference, rien n'est entraine ni sauvegarde
    modeles = MODELES_ARBRES_ORIGINE + ["lstm"]
    inference = inf.charger_modeles(sous_jeu, modeles=modeles, entrainer_si_absent=False, sauvegarder=False)
    for modele in modeles:
        if modele not in inference["modeles"]:
            raise RuntimeError(f"{sous_jeu} : modele {modele} indisponible ({inference['indisponibles'].get(modele)}).")

    for modele in MODELES_ARBRES_ORIGINE:
        debut = time.perf_counter()
        resultat = ex.importance_globale(inference, modele)
        lignes = lignes + lignes_du_classement(sous_jeu, MODE_ORIGINE, modele, METHODE_ARBRES, resultat)
        print(f"  {sous_jeu} {modele} : {time.perf_counter() - debut:.1f} s")

    modeles_so = so.charger_modeles_sans_origine(sous_jeu)
    for modele in so.MODELES_SANS_ORIGINE:
        if modele not in modeles_so["modeles"]:
            raise RuntimeError(f"{sous_jeu} : modele {modele} indisponible ({modeles_so['indisponibles'].get(modele)}).")
        debut = time.perf_counter()
        resultat = ex.importance_globale_sans_origine(modeles_so, modele)
        lignes = lignes + lignes_du_classement(sous_jeu, MODE_SANS_ORIGINE, modele, METHODE_ARBRES, resultat)
        print(f"  {sous_jeu} {modele} : {time.perf_counter() - debut:.1f} s")

    debut = time.perf_counter()
    resultat = er.importance_globale_reseau(inference, "lstm", nb_pas=nb_pas)
    duree = time.perf_counter() - debut
    lignes = lignes + lignes_du_classement(sous_jeu, MODE_ORIGINE, "lstm", er.METHODE, resultat)
    print(f"  {sous_jeu} lstm (gradients integres, {nb_pas} pas) : {duree:.1f} s, "
          f"completude max {resultat['ecart_completude_max']:.4f} cycle")
    resume = {}
    resume["duree_s"] = round(duree, 1)
    resume["completude_max"] = round(resultat["ecart_completude_max"], 6)
    resume["completude_moyenne"] = round(resultat["ecart_completude_moyen"], 6)
    resume["nb_moteurs"] = int(resultat["nb_moteurs"])
    resume["reference_cycles"] = round(float(resultat["reference"]), 4)
    resume["age"] = resumer_age(resultat["par_moteur"])
    resume["longueur_fenetre"] = int(inference["modeles"]["lstm"]["longueur_fenetre"])
    resume["nb_entrees"] = int(len(inference["modeles"]["lstm"]["colonnes_entree"]))
    return lignes, resume


def ecrire_figure(plt, tableau, sous_jeu, dossier):
    """
    Ecrit la figure d'un sous-jeu : un panneau par modele, les variables les plus influentes en barres horizontales.

    La longueur d'une barre est l'importance (moyenne de |contribution|) ; sa COULEUR donne le signe de la contribution
    moyenne (bleu : elle allonge la RUL predite en moyenne, orange : elle la raccourcit) ; le texte donne la moyenne
    signee et la part de moteurs ou la contribution est positive. L'age du moteur ("time_cycles") est marque comme tel.
    Chaque panneau dit sa reference : les panneaux ne sont pas comparables chiffre a chiffre.

    Parameters
    ----------
    plt : module
        `matplotlib.pyplot` (moteur sans fenetre).
    tableau : pandas.DataFrame
        Les lignes du CSV (tous les sous-jeux ; on garde celles de `sous_jeu`).
    sous_jeu : str
        "FD001" a "FD004".
    dossier : str
        Dossier de sortie.

    Returns
    -------
    str
        Le chemin du fichier PNG ecrit.
    """
    du_sous_jeu = tableau[tableau["sous_jeu"] == sous_jeu]
    ordre = MODELES_ARBRES_ORIGINE + ["lstm"] + list(so.MODELES_SANS_ORIGINE)
    figure, axes = plt.subplots(1, len(ordre), figsize=(5.4 * len(ordre), 4.8), constrained_layout=True)
    for position in range(len(ordre)):
        modele = ordre[position]
        bloc = du_sous_jeu[du_sous_jeu["modele"] == modele].head(NB_CAPTEURS_FIGURE)
        axe = axes[position]
        noms = []
        couleurs = []
        for ligne in range(len(bloc)):
            nom = str(bloc["capteur"].iloc[ligne])
            if nom == ex.GROUPE_CYCLE:
                nom = "time_cycles (âge du moteur)"  # l'age n'est pas un capteur : on le dit
            noms.append(nom)
            if float(bloc["contribution_moyenne_cycles"].iloc[ligne]) >= 0.0:
                couleurs.append("#2a6f97")  # contribution moyenne positive : allonge la RUL predite
            else:
                couleurs.append("#d1782f")  # contribution moyenne negative : la raccourcit
        importances = list(bloc["importance_cycles"])
        axe.barh(noms, importances, color=couleurs)
        axe.invert_yaxis()  # la variable de rang 1 en haut
        for ligne in range(len(bloc)):
            texte = (f" moy. {float(bloc['contribution_moyenne_cycles'].iloc[ligne]):+.1f}, "
                     f"{100.0 * float(bloc['part_moteurs_positifs'].iloc[ligne]):.0f} % > 0")
            axe.text(importances[ligne], ligne, texte, va="center", fontsize=7)
        axe.set_xlim(0.0, 1.7 * max(importances))  # place pour le texte
        axe.set_xlabel("importance : moyenne de |contribution| (cycles)")
        if modele == "lstm":
            methode = "gradients intégrés"
            reference = "moteur neuf moyen"
        else:
            methode = "valeurs de Shapley des arbres"
            reference = "valeur de base"
        valeur = float(bloc["reference_cycles"].iloc[0])
        axe.set_title(f"{modele}\n{methode}\nréférence : {reference}, {valeur:.1f} cycles", fontsize=9)
    figure.suptitle(f"{sous_jeu} : variables les plus influentes (capteurs et âge du moteur), au dernier cycle des moteurs de test. "
                    "Bleu : allonge la RUL prédite en moyenne ; orange : la raccourcit. "
                    "Références différentes : panneaux non comparables chiffre à chiffre.", fontsize=10)
    chemin = os.path.join(dossier, f"importance_{sous_jeu}.png")
    figure.savefig(chemin, dpi=110)
    plt.close(figure)
    return chemin


def references_du_csv(tableau):
    """
    Reference (point de depart des contributions) de chaque (sous-jeu, modele), lue dans les lignes du CSV.

    Parameters
    ----------
    tableau : pandas.DataFrame
        Les lignes du CSV.

    Returns
    -------
    dict
        "<sous-jeu>/<mode>/<modele>" -> {"methode", "reference_cycles"}.
    """
    references = {}
    for cle, bloc in tableau.groupby(["sous_jeu", "mode", "modele"], sort=False):
        valeur = {}
        valeur["methode"] = str(bloc["methode"].iloc[0])
        valeur["reference_cycles"] = float(bloc["reference_cycles"].iloc[0])
        references[cle[0] + "/" + cle[1] + "/" + cle[2]] = valeur
    return references


def main(argv=None):
    """
    Point d'entree : calcule les classements, ecrit le CSV, les conditions et les figures.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Arguments de la ligne de commande (None : ceux de `sys.argv`).

    Returns
    -------
    int
        0 si tout est ecrit.
    """
    parseur = argparse.ArgumentParser(description="Archive l'importance globale des capteurs (arbres : valeurs de Shapley ; "
                                                  "LSTM : gradients integres).")
    parseur.add_argument("--sous-jeux", nargs="+", default=SOUS_JEUX, choices=SOUS_JEUX, help="sous-jeux a calculer")
    parseur.add_argument("--nb-pas", type=int, default=er.NB_PAS_DEFAUT, help="pas du chemin des gradients integres")
    parseur.add_argument("--dossier-sortie", default=DOSSIER_SORTIE_DEFAUT, help="dossier d'ecriture")
    arguments = parseur.parse_args(argv)

    inf.configurer_calcul_un_coeur()
    os.makedirs(arguments.dossier_sortie, exist_ok=True)
    debut_total = time.perf_counter()
    toutes_les_lignes = []
    resumes = {}
    for sous_jeu in arguments.sous_jeux:
        print(f"{sous_jeu} ...")
        lignes, resume = calculer_sous_jeu(sous_jeu, arguments.nb_pas)
        toutes_les_lignes = toutes_les_lignes + lignes
        resumes[sous_jeu] = resume
    duree_totale = time.perf_counter() - debut_total

    tableau = pd.DataFrame(toutes_les_lignes, columns=COLONNES_CSV)
    chemin_csv = os.path.join(arguments.dossier_sortie, "importance_capteurs.csv")
    tableau.to_csv(chemin_csv, index=False)

    # figures, seulement si matplotlib est installe
    figures = []
    try:
        import matplotlib
        matplotlib.use("Agg")  # ecrit dans des fichiers, jamais de fenetre
        import matplotlib.pyplot as plt
        for sous_jeu in arguments.sous_jeux:
            figures.append(os.path.relpath(ecrire_figure(plt, tableau, sous_jeu, arguments.dossier_sortie), RACINE_DEPOT))
    except ImportError:
        print("matplotlib n'est pas installe : aucune figure n'est ecrite.")

    commit, modifie = lire_commit()
    conditions = {}
    conditions["commit"] = commit
    conditions["modifications_non_commitees"] = modifie
    conditions["date"] = datetime.datetime.now().isoformat(timespec="seconds")
    conditions["versions"] = lire_versions()
    conditions["sous_jeux"] = list(arguments.sous_jeux)
    conditions["nb_pas"] = int(arguments.nb_pas)
    conditions["definition_importance"] = ("moyenne, sur les moteurs de test, de |somme des contributions du capteur| a "
                                           "la prediction du dernier cycle observe de chaque moteur (en cycles)")
    conditions["methodes"] = {
        METHODE_ARBRES: "valeurs de Shapley des arbres, natives (XGBoost pred_contribs, LightGBM pred_contrib)",
        er.METHODE: er.NOM_METHODE + " : Sundararajan, Taly et Yan (2017), somme de Riemann aux points milieux",
    }
    conditions["reference_gradients_integres"] = er.DEFINITION_REFERENCE
    conditions["gradients_integres_par_sous_jeu"] = resumes
    conditions["references_par_modele"] = references_du_csv(tableau)
    conditions["references_non_comparables"] = (
        "les gradients integres mesurent l'ecart au moteur neuf moyen (sortie du reseau pour lui : voir "
        "references_par_modele, environ 125 cycles) ; les valeurs de Shapley des arbres, l'ecart a la valeur de base "
        "(voir references_par_modele). Les importances des deux methodes ne se comparent pas chiffre a chiffre.")
    conditions["limite_age_du_moteur"] = (
        "Classement du LSTM : l'age du moteur (time_cycles) est premier surtout parce qu'il compense les capteurs, pas "
        "parce qu'il serait un signe d'usure. Voir gradients_integres_par_sous_jeu[sous-jeu].age : nombre de moteurs "
        "de test ou l'attribution de l'age est positive, sa moyenne, la moyenne de la somme des attributions des "
        "capteurs, et leur correlation. La reference est un moteur au cycle L (age 0,01 a 0,30) : un moteur observe "
        "plus tard s'en ecarte beaucoup sur cette variable. Ce n'est pas une cause physique.")
    conditions["calcul"] = inf.configurer_calcul_un_coeur()
    conditions["duree_totale_s"] = round(duree_totale, 1)
    conditions["figures"] = figures
    conditions["regle_ex10"] = ("description de modeles deja entraines : le jeu de test ne sert a choisir ni a regler "
                                "quoi que ce soit")
    chemin_conditions = os.path.join(arguments.dossier_sortie, "conditions.json")
    with open(chemin_conditions, "w", encoding="utf-8") as fichier:
        json.dump(conditions, fichier, indent=2, ensure_ascii=False)
        fichier.write("\n")
    print(f"Ecrit : {chemin_csv}, {chemin_conditions}, {len(figures)} figure(s). Duree : {duree_totale:.0f} s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
