"""
Tests de la table des exigences (docs/exigences/exigences.csv) et verifications automatiques qu'elle cite.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_exigences.py

Deux familles de tests :
- coherence du CSV : identifiants uniques, les 54 services de la slide 2 du support de la soutenance 1 sont tous
  presents, valeurs dans les listes autorisees, ecart et action pour toute ligne qui n'est pas satisfaite, chaque
  test cite existe vraiment (une seule collecte pytest) ;
- preuves automatiques d'exigences qui n'en avaient pas : EX-10 (le test officiel ne sert jamais a choisir,
  analyse du code avec le module ast), EX-01 (donnees), CO-11 (plis par moteur), EX-09 (decisions Optuna),
  EX-06 / EX-07 / EX-11 / EX-12 (chiffres versionnes), EX-18 (docstrings).

Aucun test ne lit models/ ni sorties/ : ils ne dependent que de data/, de docs/resultats/ et du code (versionnes).
"""

import ast
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src.evaluation import calculer_plis, nb_surestimes, rmse, score_nasa  # noqa: E402
from src.preprocessing import find_constant_sensors, get_sensor_columns  # noqa: E402
from src.sous_jeux import (  # noqa: E402
    COLONNES_REGLAGES,
    DESCRIPTION_SOUS_JEUX,
    attribuer_regimes,
    charger_rul_sous_jeu,
    charger_sous_jeu,
    creer_kmeans,
    preparer_sous_jeu,
)

CHEMIN_CSV = os.path.join(RACINE_DEPOT, "docs", "exigences", "exigences.csv")

# les 54 services de la slide 2 du support de la soutenance 1, recopies du support (IHM, partenaires, securite,
# donnees, coeur de metier) : aucun ne doit disparaitre de la table, meme non livre
SERVICES_SLIDE_2 = [
    "IH-01", "IH-02", "IH-03", "IH-04", "IH-05", "IH-06", "IH-07", "IH-08", "IH-09",
    "PA-01", "PA-02", "PA-03",
    "SE-01", "SE-02", "SE-03", "SE-04", "SE-05",
    "DO-01", "DO-02", "DO-03", "DO-04", "DO-05", "DO-06",
    "CO-01", "CO-02", "CO-03", "CO-04", "CO-05", "CO-06", "CO-07", "CO-08", "CO-09", "CO-10",
    "CO-11", "CO-12", "CO-13", "CO-14", "CO-15", "CO-16", "CO-17", "CO-18", "CO-19", "CO-20",
    "CO-21", "CO-22", "CO-23", "CO-24", "CO-25", "CO-26", "CO-27", "CO-28", "CO-29", "CO-30",
    "CO-31",
]

TYPES_AUTORISES = ["fonctionnelle", "non fonctionnelle"]
PRIORITES_AUTORISEES = ["indispensable", "souhaitable", "bonus"]
METHODES_AUTORISEES = ["test automatique", "mesure", "revue", "demonstration"]
STATUTS_DECLARES_AUTORISES = ["", "partiellement satisfaite", "non satisfaite", "non testée"]

# ---------------------------------------------------------------------------------------------------
# EX-10 : analyse du code (module ast)
# ---------------------------------------------------------------------------------------------------

# les quatre fonctions qui lisent un fichier du jeu de TEST officiel (test_FD00X.txt ou RUL_FD00X.txt) :
# - charger_rul_test (src/features.py) et charger_rul_sous_jeu (src/sous_jeux.py) : RUL_FD00X.txt, la verite du test ;
# - charger_sous_jeu (src/sous_jeux.py) et load_fd001 (src/preprocessing.py) : train OU test selon l'argument.
LECTEURS_DU_TEST = ["charger_rul_test", "charger_rul_sous_jeu", "charger_sous_jeu", "load_fd001"]

# parmi elles, celles dont l'argument donne le fichier lu : un appel avec "train" ne lit pas le test
LECTEURS_A_ARGUMENT = ["charger_sous_jeu", "load_fd001"]

# Liste blanche : les seules fonctions qui APPELLENT directement un lecteur du test. Toute nouvelle fonction
# qui lit le test doit etre ajoutee ici, avec sa raison, apres avoir verifie qu'elle ne sert pas a choisir.
LISTE_BLANCHE_APPELANTS = {
    # evaluation finale : preparation du jeu de test de FD001, memes transformations que le train
    "src/features.py::preparer_test": "evaluation finale (FD001)",
    # evaluation finale : ajoute le test d'un sous-jeu a un contexte deja appris sur le train (preparer_sous_jeu_train)
    "src/sous_jeux.py::ajouter_test_au_contexte": "evaluation finale et generation des predictions de test",
    # evaluation finale : plancher du RMSE sur la RUL brute (comptage des moteurs dont la RUL depasse 125)
    "src/evaluation_sous_jeu.py::plancher_rmse_rul_brute": "evaluation finale (notebooks de resultats)",
    # demonstration : rejeu d'un moteur du jeu de test dans l'application
    "src/inference.py::mesures_moteur_test": "demonstration (rejeu d'un moteur de test)",
    "src/inference.py::lister_moteurs_test": "demonstration (liste des moteurs de test)",
    # explicabilite : l'importance globale decrit un modele deja entraine sur les moteurs de test, ne regle rien
    "src/explicabilite.py::importance_globale": "explicabilite (description d'un modele deja entraine)",
    # explicabilite : mesures de tous les moteurs de test, pour l'importance globale des modeles sans origine et des reseaux
    "src/explicabilite.py::mesures_de_la_flotte_de_test": "explicabilite (description d'un modele deja entraine)",
}

# Noms qu'aucun import ne doit renommer ni aucun texte designer : les lecteurs, et les fonctions qui chargent le
# test pour les autres (si l'une etait appelee sous un alias, le parcours des appels ne verrait plus le chemin).
NOMS_SURVEILLES = LECTEURS_DU_TEST + [
    "preparer_test", "preparer_sous_jeu", "ajouter_test_au_contexte", "preparer_tableaux", "preparer_fenetres",
    "preparer_donnees", "ajouter_test_aux_donnees", "predictions_test_dernier_cycle",
    "mesures_de_la_flotte_de_test",  # charge le test pour l'explicabilite (liste blanche ci-dessus)
]

# Points d'entree du code de SELECTION (choix de reglages, de variables, de preparation) : ils ne devraient
# jamais atteindre un lecteur du test, meme indirectement. Chaque ligne : (fichier, fonction).
RACINES_DE_SELECTION = [
    ("scripts/optimiser_reseaux.py", "etape_ensemble"),  # choix des ensembles de reseaux (decoupages neufs)
    ("scripts/entrainer_deep_learning.py", "etape_candidats"),  # choix des versions des reseaux (A, B, A+B)
    ("scripts/optimiser_reseaux.py", "objectif"),  # fonction minimisee par Optuna (un essai)
    ("scripts/optimiser_reseaux.py", "etape_optuna"),  # recherche des reglages des reseaux
    ("scripts/optimiser_reseaux.py", "etape_confirmer"),  # confirmation sur 3 decoupages neufs
    ("scripts/optimiser_reseaux.py", "etape_ablation"),  # choix des variables d'entree
    ("scripts/generer_predictions_arbres.py", "lancer_ablations"),  # choix de la preparation (FD002, FD004)
    ("scripts/generer_predictions_arbres.py", "choisir_jeux_features"),  # choix du jeu de features (CV sur le train)
    ("scripts/entrainer_deep_learning.py", "etape_choix_entrees"),  # choix des entrees des reseaux
    ("scripts/entrainer_sans_origine.py", "etape_choix"),  # choix de la fenetre W et des variables (modele sans origine)
    ("scripts/entrainer_sans_origine.py", "etape_optuna_sans_origine"),  # recherche des reglages (sans origine)
    ("scripts/entrainer_sans_origine.py", "objectif_optuna_sans_origine"),  # fonction minimisee par Optuna (sans origine)
    ("scripts/entrainer_sans_origine.py", "etape_courbe_apprentissage_sans_origine"),  # courbe d'apprentissage
    ("scripts/entrainer_sans_origine.py", "choisir_seuil_classifieur"),  # seuil de probabilite du classifieur dedie (validation)
    ("scripts/entrainer_sans_origine.py", "etape_classifieur_sans_origine"),  # classifieur dedie : plis, seuils (sans le test)
    ("scripts/entrainer_sans_origine.py", "etape_suivi_court_validation_sans_origine"),  # seuil de fiabilite (CV)
    ("scripts/entrainer_sans_origine.py", "mesurer_nb_vols_min_global"),  # nombre minimal de vols, tous sous-jeux
    ("scripts/entrainer_sans_origine.py", "traiter_sous_jeu"),  # enchainement des choix d'un sous-jeu (sans le test)
    ("src/sans_origine.py", "choisir_nb_vols_min"),  # regle du nombre minimal de vols observes
    ("scripts/completer_protocole_reseaux.py", "choisir_seuils_validation"),  # seuil d'alerte des reseaux (predictions hors pli, sans le test)
    ("scripts/completer_protocole_reseaux.py", "etape_courbe_apprentissage_reseaux"),  # lecture de la courbe d'apprentissage des reseaux
    ("scripts/completer_protocole_reseaux.py", "executer_tache_protocole"),  # un entrainement de pli (hors pli, courbe), sans le test
    ("scripts/completer_protocole_reseaux.py", "assembler_hors_pli"),  # predictions hors pli de l'ensemble de reseaux
]


def lister_fichiers_du_code(avec_api=False):
    """
    Liste les fichiers Python du code de production : src/, app/ et scripts/ (pas tests/, pas les notebooks).

    Parameters
    ----------
    avec_api : bool, optionnel
        Vrai : ajoute api/ (controles de style : docstrings, code condense). Faux (defaut) : l'analyse des appels
        d'EX-10 relie les fonctions par leur NOM, et l'API definit des fonctions de memes noms que src/ (predire,
        estimer) : l'inclure creerait des chemins qui n'existent pas (aucun script de selection n'importe api/).

    Returns
    -------
    list de str
        Les chemins absolus, triees par ordre alphabetique.
    """
    fichiers = []  # on part d'une liste vide
    dossiers = ["src", "app", "scripts"]
    if avec_api:
        dossiers.append("api")
    for dossier in dossiers:
        for racine, sous_dossiers, noms in os.walk(os.path.join(RACINE_DEPOT, dossier)):
            for nom in noms:
                if nom.endswith(".py"):
                    fichiers.append(os.path.join(racine, nom))
    fichiers.sort()
    return fichiers


def nom_du_noeud(noeud):
    """
    Donne le nom qu'un noeud ast designe : l'identifiant d'un Name, l'attribut d'un Attribute (sinon None).

    Parameters
    ----------
    noeud : ast.AST
        Un noeud de l'arbre syntaxique.

    Returns
    -------
    str ou None
        Le nom designe, par exemple "charger_sous_jeu" pour `charger_sous_jeu(...)` ou `module.charger_sous_jeu`.
    """
    if isinstance(noeud, ast.Name):
        return noeud.id
    if isinstance(noeud, ast.Attribute):
        return noeud.attr
    return None


def noms_references(fonction):
    """
    Liste les noms qu'une fonction designe (appels ET simples references, comme `study.optimize(objectif)`).

    Un appel a `charger_sous_jeu(...)` ou `load_fd001(...)` avec l'argument litteral "train" est ignore : il
    ne lit pas le jeu de test.

    Parameters
    ----------
    fonction : ast.FunctionDef
        La fonction a analyser (ses fonctions imbriquees comprises).

    Returns
    -------
    set de str
        Les noms designes dans le corps de la fonction.
    """
    ignores = set()  # identifiants (id Python) des noeuds a ne pas compter
    for noeud in ast.walk(fonction):
        if isinstance(noeud, ast.Call):
            if nom_du_noeud(noeud.func) in LECTEURS_A_ARGUMENT:
                for argument in noeud.args:
                    if isinstance(argument, ast.Constant) and argument.value == "train":
                        ignores.add(id(noeud.func))  # lecture du train : on ne compte pas ce nom

    noms = set()
    for noeud in ast.walk(fonction):
        if id(noeud) in ignores:
            continue
        nom = nom_du_noeud(noeud)
        if nom is not None:
            noms.add(nom)
    return noms


def analyser_code():
    """
    Analyse le code de production avec ast : ce que chaque fonction designe.

    Raccourci assume : les fonctions homonymes de fichiers differents sont fusionnees pour le suivi des appels
    (le resultat est alors une sur-approximation : il peut signaler un chemin qui n'existe pas, jamais en
    manquer un). Les chemins trouves sont affiches en entier, pour etre verifies a la main.

    Limites assumees (raccourcis) : l'analyse suit les noms, pas les valeurs ; un alias d'import, un nom de
    lecteur ou de preparation du test ecrit comme texte (`getattr(module, "charger_sous_jeu")`) et un chemin de
    test construit hors des 3 modules des lecteurs sont refuses par `test_aucun_alias_ni_chemin_du_test_hors_des_lecteurs`,
    mais un lecteur qui construirait son chemin d'une autre facon (os.path.join, pathlib) passerait, et un nom
    construit par calcul (`"charger_" + "sous_jeu"`) aussi. Les chemins indirects, eux, sont attrapes par
    `test_le_code_de_selection_ne_charge_jamais_le_test` (parcours en largeur sur tous les appels).

    Returns
    -------
    tuple (dict, dict)
        - par_fonction : "fichier::fonction" -> set des noms designes ;
        - par_nom : "fonction" -> set des noms designes (union des fonctions de meme nom).
    """
    par_fonction = {}
    par_nom = {}
    for chemin in lister_fichiers_du_code():
        relatif = os.path.relpath(chemin, RACINE_DEPOT).replace(os.sep, "/")
        with open(chemin, encoding="utf-8") as fichier:
            arbre = ast.parse(fichier.read())
        for noeud in ast.walk(arbre):
            if isinstance(noeud, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cle = relatif + "::" + noeud.name
                noms = noms_references(noeud)
                if cle not in par_fonction:
                    par_fonction[cle] = set()
                par_fonction[cle].update(noms)
                if noeud.name not in par_nom:
                    par_nom[noeud.name] = set()
                par_nom[noeud.name].update(noms)
    return par_fonction, par_nom


def chemin_vers_un_lecteur(depart, par_nom):
    """
    Cherche, en largeur, un chemin d'appels qui va d'une fonction jusqu'a un lecteur du test.

    Parameters
    ----------
    depart : str
        Le nom de la fonction de depart.
    par_nom : dict
        "fonction" -> set des noms designes (resultat de `analyser_code`).

    Returns
    -------
    list de str ou None
        Les noms le long du chemin (depart en premier, lecteur en dernier), ou None s'il n'y en a pas.
    """
    parents = {depart: None}  # nom -> le nom par lequel on y est arrive
    file_attente = [depart]
    while len(file_attente) > 0:
        courant = file_attente.pop(0)
        if courant in LECTEURS_DU_TEST:  # trouve : on remonte les parents pour reconstruire le chemin
            chemin = []
            noeud = courant
            while noeud is not None:
                chemin.insert(0, noeud)
                noeud = parents[noeud]
            return chemin
        suivants = sorted(par_nom.get(courant, set()))
        for suivant in suivants:
            if suivant not in parents:
                parents[suivant] = courant
                file_attente.append(suivant)
    return None


# Modules ou vivent les 4 lecteurs : seuls endroits ou le chemin d'un fichier du TEST peut etre construit.
MODULES_DES_LECTEURS = ["src/features.py", "src/sous_jeux.py", "src/preprocessing.py"]

# Morceaux de chemin qui trahissent la construction du chemin d'un fichier de TEST hors de ces modules, et les
# seuls cas connus : de simples etiquettes d'affichage, qui ne lisent rien.
MOTIFS_DE_CHEMIN_DU_TEST = ["test_FD", "RUL_FD", "data/test_", "data/RUL_", "/RUL_"]
ETIQUETTES_SANS_LECTURE = {
    "app/vues/prediction_en_direct.py": "etiquette affichee : nom du fichier d'ou vient le moteur rejoue",
    "scripts/calibrer_intervalles.py": "texte du rapport : decrit la mesure de couverture, cite RUL_FD00X.txt, ne lit rien",
    "app/vues/influence.py": "legende affichee : cite data/test_FD00X.txt d'ou viennent les moteurs decrits, ne lit rien",
    "scripts/generer_predictions_arbres.py": "texte de description de la methode : cite RUL_FD00X.txt, ne lit rien",
    "src/evaluation_sous_jeu.py": "texte du pied de page des notebooks : liste les fichiers lus, ne lit rien",
}


def lister_alias_de_lecteurs():
    """
    Cherche les imports qui renomment un lecteur du test ou une fonction qui prepare le test
    (`from ... import charger_sous_jeu as lire`), et les textes qui designent un de ces noms (`getattr`).

    Un alias rendrait l'analyse des appels aveugle : le nom appele ne serait plus celui du lecteur.

    Returns
    -------
    list de str
        Un message "fichier:ligne nom as alias" par alias trouve (vide si le code n'en contient aucun).
    """
    trouves = []
    for chemin in lister_fichiers_du_code():
        relatif = os.path.relpath(chemin, RACINE_DEPOT).replace(os.sep, "/")
        with open(chemin, encoding="utf-8") as fichier:
            arbre = ast.parse(fichier.read())
        for noeud in ast.walk(arbre):
            if isinstance(noeud, (ast.Import, ast.ImportFrom)):
                for alias in noeud.names:
                    if alias.name in NOMS_SURVEILLES and alias.asname is not None:
                        trouves.append(f"{relatif}:{noeud.lineno} {alias.name} as {alias.asname}")
            if isinstance(noeud, ast.Constant) and isinstance(noeud.value, str) and noeud.value in NOMS_SURVEILLES:
                trouves.append(f"{relatif}:{noeud.lineno} texte {noeud.value!r} (appel indirect ?)")
    return trouves


def lister_chemins_du_test_hors_des_lecteurs():
    """
    Cherche, hors des modules des lecteurs, les chaines de texte qui construisent le chemin d'un fichier de TEST.

    Les docstrings sont ignorees (elles decrivent, elles ne lisent rien).

    Returns
    -------
    list de str
        Un message "fichier:ligne motif" par chaine trouvee, sauf les etiquettes connues de ETIQUETTES_SANS_LECTURE.
    """
    trouves = []
    for chemin in lister_fichiers_du_code():
        relatif = os.path.relpath(chemin, RACINE_DEPOT).replace(os.sep, "/")
        if relatif in MODULES_DES_LECTEURS or relatif in ETIQUETTES_SANS_LECTURE:
            continue
        with open(chemin, encoding="utf-8") as fichier:
            arbre = ast.parse(fichier.read())
        docstrings = set()  # identifiants (id Python) des noeuds qui sont des docstrings
        for noeud in ast.walk(arbre):
            if isinstance(noeud, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if len(noeud.body) > 0 and isinstance(noeud.body[0], ast.Expr):
                    docstrings.add(id(noeud.body[0].value))
        for noeud in ast.walk(arbre):
            if isinstance(noeud, ast.Constant) and isinstance(noeud.value, str) and id(noeud) not in docstrings:
                for motif in MOTIFS_DE_CHEMIN_DU_TEST:
                    if motif in noeud.value:
                        trouves.append(f"{relatif}:{noeud.lineno} {motif}")
    return trouves


def test_aucun_alias_ni_chemin_du_test_hors_des_lecteurs():
    """EX-10 (garde-fou) : aucun lecteur ni aucune preparation du test n'est renomme a l'import ou designe par un texte, et aucun chemin de fichier de test n'est construit hors des 3 modules des lecteurs."""
    assert lister_alias_de_lecteurs() == [], "alias de lecteur du test (l'analyse des appels ne le voit plus)"
    assert lister_chemins_du_test_hors_des_lecteurs() == [], "chemin de fichier de test construit hors des lecteurs"


def test_les_lecteurs_du_test_et_les_racines_de_selection_sont_connus():
    """EX-10 (garde-fou) : les 4 lecteurs du test sont les seules fonctions qui lisent data/, et les racines de selection existent."""
    par_fonction, par_nom = analyser_code()
    # les fonctions qui designent DATA_DIR (le dossier des fichiers bruts) sont exactement les 4 lecteurs connus
    lecteurs_trouves = set()
    for cle in par_fonction:
        if "DATA_DIR" in par_fonction[cle]:
            lecteurs_trouves.add(cle.split("::")[1])
    assert lecteurs_trouves == set(LECTEURS_DU_TEST), (
        f"fonctions qui lisent data/ : {sorted(lecteurs_trouves)} ; attendu {sorted(LECTEURS_DU_TEST)} "
        "(un nouveau lecteur doit etre classe : l'ajouter a LECTEURS_DU_TEST)")
    # chaque point d'entree de selection existe encore (sinon le test de selection ne prouverait rien)
    for fichier, nom in RACINES_DE_SELECTION:
        assert fichier + "::" + nom in par_fonction, f"racine de selection introuvable : {fichier}::{nom}"
    # l'analyse n'est pas aveugle : depuis l'evaluation finale (qui, elle, a le droit de lire le test) elle trouve un chemin
    assert chemin_vers_un_lecteur("etape_final", par_nom) is not None, "l'analyse ne voit plus le test depuis l'evaluation finale"
    assert chemin_vers_un_lecteur("predictions_test_dernier_cycle", par_nom) is not None, "l'analyse ne voit plus le test depuis les predictions de test"


def test_seules_les_fonctions_de_la_liste_blanche_appellent_un_lecteur_du_test():
    """EX-10 : toute fonction qui appelle directement un lecteur du test est dans la liste blanche (evaluation finale, predictions de test, demonstration)."""
    par_fonction, par_nom = analyser_code()
    appelants = set()
    for cle in par_fonction:
        nom = cle.split("::")[1]
        if nom in LECTEURS_DU_TEST:
            continue  # la definition d'un lecteur n'est pas un appel
        for lecteur in LECTEURS_DU_TEST:
            if lecteur in par_fonction[cle]:
                appelants.add(cle)
    inconnus = sorted(appelants - set(LISTE_BLANCHE_APPELANTS))
    perimes = sorted(set(LISTE_BLANCHE_APPELANTS) - appelants)
    assert inconnus == [], f"appelants d'un lecteur du test hors liste blanche : {inconnus}"
    assert perimes == [], f"entrees de la liste blanche qui n'appellent plus de lecteur : {perimes}"


def test_le_code_de_selection_ne_charge_jamais_le_test():
    """EX-10 : aucun point d'entree de selection (Optuna, ablations, choix des entrees, candidats, ensembles) n'atteint, directement ou par un appel indirect, un lecteur du test."""
    par_fonction, par_nom = analyser_code()
    chemins_trouves = []
    for fichier, nom in RACINES_DE_SELECTION:
        chemin = chemin_vers_un_lecteur(nom, par_nom)
        if chemin is not None:
            chemins_trouves.append(fichier + "::" + " -> ".join(chemin))
    assert chemins_trouves == [], "le code de selection atteint un lecteur du test :\n" + "\n".join(chemins_trouves)


def test_les_valeurs_de_k_figees_sont_celles_de_la_regle_sur_les_donnees():
    """EX-10 : la table VALEURS_ECART_INITIAL_PAR_SOUS_JEU (qui evite de lire le test dans la selection) redonne, pour les 4 sous-jeux, la regle d'origine : k strictement plus petit que le plus court moteur test, ou [20] si aucun ne passe."""
    from src.optimisation_reseaux import VALEURS_ECART_INITIAL_PAR_SOUS_JEU, valeurs_ecart_initial

    for sous_jeu in DESCRIPTION_SOUS_JEUX:
        test = charger_sous_jeu(sous_jeu, "test")  # un test peut lire le test : il ne sert pas a choisir
        plus_court = int(test.groupby("unit_number")["time_cycles"].max().min())  # cycles du plus court moteur test
        attendu = []
        for k in [20, 25, 30]:
            if k < plus_court:
                attendu.append(k)
        if len(attendu) == 0:
            attendu.append(20)
        assert VALEURS_ECART_INITIAL_PAR_SOUS_JEU[sous_jeu] == attendu, sous_jeu
        assert valeurs_ecart_initial(sous_jeu) == attendu, sous_jeu


# ---------------------------------------------------------------------------------------------------
# Preuves automatiques d'autres exigences
# ---------------------------------------------------------------------------------------------------

def test_quatre_sous_jeux_sans_valeur_manquante_et_aux_bonnes_dimensions():
    """EX-01, CO-01, PA-01, CO-03, CO-04 : les 4 sous-jeux se chargent sans NaN, avec les comptes attendus ; FD001 : 6 capteurs constants sur 21."""
    for sous_jeu in DESCRIPTION_SOUS_JEUX:
        description = DESCRIPTION_SOUS_JEUX[sous_jeu]
        train = charger_sous_jeu(sous_jeu, "train")
        test = charger_sous_jeu(sous_jeu, "test")
        rul = charger_rul_sous_jeu(sous_jeu)
        assert train.shape[1] == 26 and test.shape[1] == 26, sous_jeu  # 2 identifiants + 3 reglages + 21 capteurs
        assert int(train.isna().sum().sum()) == 0, f"{sous_jeu} : valeurs manquantes dans le train"
        assert int(test.isna().sum().sum()) == 0, f"{sous_jeu} : valeurs manquantes dans le test"
        assert train["unit_number"].nunique() == description["nb_moteurs_train"], sous_jeu
        assert test["unit_number"].nunique() == description["nb_moteurs_test"], sous_jeu
        assert len(train) == description["nb_lignes_train"], sous_jeu
        assert len(test) == description["nb_lignes_test"], sous_jeu
        assert len(rul) == description["nb_moteurs_test"], sous_jeu  # une RUL vraie par moteur de test
    # FD001 : 21 capteurs, dont 6 ne prennent qu'une seule valeur (donc 15 gardes)
    train_fd001 = charger_sous_jeu("FD001", "train")
    capteurs = get_sensor_columns(train_fd001.columns)
    assert len(capteurs) == 21
    assert len(find_constant_sensors(train_fd001, capteurs)) == 6


def test_plis_de_validation_croisee_separes_par_moteur():
    """CO-11, EX-03 : sur 12 moteurs, chaque pli separe les moteurs (aucun des deux cotes) et chaque moteur est en validation une seule fois."""
    groupes = np.repeat(np.arange(1, 13), 3)  # 12 moteurs de 3 cycles
    X = np.zeros((len(groupes), 1))
    y = np.zeros(len(groupes))
    plis = calculer_plis(X, y, groupes)
    assert len(plis) == 5
    passages = {}  # moteur -> nombre de fois en validation
    for idx_train, idx_val in plis:
        moteurs_train = set(groupes[idx_train])
        moteurs_val = set(groupes[idx_val])
        assert moteurs_train & moteurs_val == set()  # aucun moteur des deux cotes
        for moteur in moteurs_val:
            passages[moteur] = passages.get(moteur, 0) + 1
    for moteur in range(1, 13):
        assert passages[moteur] == 1, moteur


def test_decisions_de_confirmation_optuna_suivent_la_regle():
    """EX-09, CO-23 : dans les 8 fichiers de confirmation, "retenu" vaut vrai si et seulement si gain >= 0,3, 3 decoupages sur 3 gagnes et p de Wilcoxon < 0,05."""
    dossier = os.path.join(RACINE_DEPOT, "docs", "resultats", "04h")
    noms = []
    for nom in sorted(os.listdir(dossier)):
        if "confirmation_" in nom and nom.endswith(".json"):
            noms.append(nom)
    assert len(noms) == 8  # 4 sous-jeux x 2 reseaux (LSTM, CNN 1D)
    nb_retenus = 0
    for nom in noms:
        with open(os.path.join(dossier, nom), encoding="utf-8") as fichier:
            comparaison = json.load(fichier)["comparaison"]
        regle_tenue = (comparaison["gain_moyen"] >= 0.3 and comparaison["nb_decoupages_gagnes"] == 3
                       and comparaison["p_wilcoxon"] < 0.05)
        assert comparaison["retenu"] == regle_tenue, nom
        if comparaison["retenu"]:
            nb_retenus += 1
    assert nb_retenus >= 1  # le test n'est pas vide de sens : au moins un reglage a ete retenu


def test_chiffres_de_test_versionnes_tiennent_les_seuils():
    """EX-06, EX-07, EX-11, EX-12 : LSTM (5 graines) FD001 : RMSE < 12,73 et score NASA < 1082,6 ; les 4 sous-jeux ont RMSE, score NASA et surestimations."""
    dossier = os.path.join(RACINE_DEPOT, "docs", "resultats", "04h")
    prefixes = {"FD001": "04h_", "FD002": "04h_fd002_", "FD003": "04h_fd003_", "FD004": "04h_fd004_"}
    for sous_jeu in prefixes:
        tableau = pd.read_csv(os.path.join(dossier, prefixes[sous_jeu] + "test_dernier_cycle.csv"))
        assert len(tableau) == DESCRIPTION_SOUS_JEUX[sous_jeu]["nb_moteurs_test"], sous_jeu
        vrai = tableau["rul_vraie"].to_numpy(dtype=float)
        # la verite du CSV versionne doit etre celle du fichier officiel RUL_FD00X.txt, dans l'ordre des moteurs
        officielle = charger_rul_sous_jeu(sous_jeu).astype(float)
        assert np.array_equal(vrai, officielle), f"{sous_jeu} : rul_vraie du CSV differente de RUL_{sous_jeu}.txt"
        predit = tableau["lstm_5_graines"].to_numpy(dtype=float)
        valeur_rmse = rmse(vrai, predit)
        valeur_nasa = score_nasa(vrai, predit)
        valeur_surestimes = nb_surestimes(vrai, predit)
        assert np.isfinite(valeur_rmse) and np.isfinite(valeur_nasa), sous_jeu
        assert valeur_surestimes >= 0, sous_jeu
        if sous_jeu == "FD001":
            assert valeur_rmse < 12.73  # le XGBoost final de la Phase 3 (12,73), lui-meme sous 18,97 et 18,91
            assert valeur_nasa < 1082.6  # critere de la slide 1 de la soutenance 1


def test_preparation_fd004_apprise_sur_le_train():
    """CO-05, CO-06, EX-04 : FD004 (6 regimes), le K-Means et chaque min-max par regime sont appris sur le train seul (comme FD002 dans test_anti_triche)."""
    contexte = preparer_sous_jeu("FD004")
    train_brut = charger_sous_jeu("FD004", "train")
    test_brut = charger_sous_jeu("FD004", "test")
    # un K-Means appris sur le train seul donne les memes centres (a 1e-9 pres) et les memes regimes sur le test
    kmeans_train_seul = creer_kmeans(6)
    kmeans_train_seul.fit(train_brut[COLONNES_REGLAGES])
    assert np.allclose(contexte["kmeans"].cluster_centers_, kmeans_train_seul.cluster_centers_, rtol=0, atol=1e-9)
    regimes_test_attendus = kmeans_train_seul.predict(test_brut[COLONNES_REGLAGES])
    assert np.array_equal(contexte["test"]["regime"].to_numpy(), regimes_test_attendus)
    # chaque scaler de regime a vu exactement les lignes TRAIN de ce regime (aucune ligne test)
    regimes_train = attribuer_regimes(train_brut, contexte["kmeans"])
    for regime in range(6):
        lignes_regime = train_brut.loc[regimes_train == regime, contexte["capteurs"]]
        scaler_regime = contexte["scalers"][regime]
        assert scaler_regime.n_samples_seen_ == len(lignes_regime), regime
        assert np.array_equal(scaler_regime.data_min_, lignes_regime.min().to_numpy()), regime
        assert np.array_equal(scaler_regime.data_max_, lignes_regime.max().to_numpy()), regime


def test_page_comparer_affiche_les_colonnes_rmse_et_score_nasa():
    """IH-09 : le tableau affiche par la page "Comparer les modeles" a les colonnes RMSE test et Score NASA test, remplies de nombres finis."""
    from tests.test_application import CHEMIN_APPLICATION, DELAI_S, sauter_si_artefacts_absents  # import ici : il charge streamlit
    from streamlit.testing.v1 import AppTest
    sauter_si_artefacts_absents()  # saute, avec la commande a lancer, quand models/ ou sorties/ manquent
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.switch_page("vues/comparaison.py").run()
    assert len(application.exception) == 0
    tableau = application.dataframe[0].value
    assert "RMSE test (cycles)" in tableau.columns
    assert "Score NASA test" in tableau.columns
    assert len(tableau) >= 1
    assert bool(np.isfinite(tableau["RMSE test (cycles)"].to_numpy(dtype=float)).all())
    assert bool(np.isfinite(tableau["Score NASA test"].to_numpy(dtype=float)).all())


def test_gitignore_exclut_les_fichiers_de_secrets():
    """SE-05 : .gitignore exclut .env et .streamlit/secrets.toml, donc aucun secret de configuration n'est versionne."""
    with open(os.path.join(RACINE_DEPOT, ".gitignore"), encoding="utf-8") as fichier:
        lignes = []
        for ligne in fichier:
            lignes.append(ligne.strip())
    assert ".env" in lignes
    assert ".streamlit/secrets.toml" in lignes


def test_toute_fonction_et_classe_a_une_docstring():
    """EX-18 : chaque fonction et chaque classe de src/, app/, scripts/, api/ et tests/ a une docstring."""
    manquantes = []
    chemins = lister_fichiers_du_code(avec_api=True)
    for racine, sous_dossiers, noms in os.walk(os.path.join(RACINE_DEPOT, "tests")):
        for nom in noms:
            if nom.endswith(".py"):
                chemins.append(os.path.join(racine, nom))
    for chemin in chemins:
        with open(chemin, encoding="utf-8") as fichier:
            arbre = ast.parse(fichier.read())
        for noeud in ast.walk(arbre):
            if isinstance(noeud, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not ast.get_docstring(noeud):
                    manquantes.append(f"{os.path.relpath(chemin, RACINE_DEPOT)}:{noeud.lineno} {noeud.name}")
    assert manquantes == [], "sans docstring : " + ", ".join(manquantes)


# types de noeuds ast qui sont du code condense (convention AGENTS.md, regle 3 : boucles explicites, pas de one-liners)
NOEUDS_CONDENSES = {
    ast.ListComp: "comprehension de liste",
    ast.DictComp: "comprehension de dictionnaire",
    ast.SetComp: "comprehension d'ensemble",
    ast.GeneratorExp: "expression generatrice",
    ast.IfExp: "expression conditionnelle sur une ligne (x if c else y)",
}


def lister_code_condense(chemins):
    """
    Cherche, par analyse syntaxique, le code condense interdit par la convention du depot (AGENTS.md, regle 3).

    Parameters
    ----------
    chemins : list de str
        Les fichiers Python a analyser.

    Returns
    -------
    list de str
        Une entree "fichier:ligne type" par occurrence, fichier relatif a la racine du depot.
    """
    trouves = []  # on part d'une liste vide
    for chemin in chemins:
        with open(chemin, encoding="utf-8") as fichier:
            arbre = ast.parse(fichier.read())
        for noeud in ast.walk(arbre):  # ast.walk parcourt tous les noeuds, y compris ceux imbriques
            for type_noeud in NOEUDS_CONDENSES:
                if isinstance(noeud, type_noeud):
                    trouves.append(f"{os.path.relpath(chemin, RACINE_DEPOT)}:{noeud.lineno} {NOEUDS_CONDENSES[type_noeud]}")
    trouves.sort()
    return trouves


def test_pas_de_code_condense_dans_src_app_scripts():
    """
    Convention de lisibilite (AGENTS.md, regle 3) : aucune comprehension, expression generatrice ni expression
    conditionnelle sur une ligne dans src/, app/, scripts/ et api/. tests/ n'est pas controle pour l'instant.
    """
    trouves = lister_code_condense(lister_fichiers_du_code(avec_api=True))
    assert trouves == [], "code condense (a ecrire en boucles explicites) : " + ", ".join(trouves)


# ---------------------------------------------------------------------------------------------------
# Coherence du CSV des exigences
# ---------------------------------------------------------------------------------------------------

def lire_exigences():
    """
    Lit docs/exigences/exigences.csv (separateur point-virgule, UTF-8).

    Returns
    -------
    list de dict
        Une entree par ligne, cles = noms de colonnes.
    """
    lignes = []
    with open(CHEMIN_CSV, encoding="utf-8", newline="") as fichier:
        lecteur = csv.DictReader(fichier, delimiter=";")
        for ligne in lecteur:
            lignes.append(ligne)
    return lignes


def test_identifiants_uniques():
    """La table n'a aucun doublon : chaque identifiant n'apparait qu'une fois."""
    vus = set()
    doublons = []
    for ligne in lire_exigences():
        if ligne["id"] in vus:
            doublons.append(ligne["id"])
        vus.add(ligne["id"])
    assert doublons == [], f"identifiants en double : {doublons}"


def test_les_54_services_de_la_slide_2_sont_presents():
    """Aucun des 54 services promis a la soutenance 1 (slide 2) ne disparait de la table, meme s'il n'est pas livre."""
    assert len(SERVICES_SLIDE_2) == 54
    presents = set()
    for ligne in lire_exigences():
        presents.add(ligne["id"])
    manquants = []
    for identifiant in SERVICES_SLIDE_2:
        if identifiant not in presents:
            manquants.append(identifiant)
    assert manquants == [], f"services de la slide 2 absents de la table : {manquants}"
    # les 24 exigences du rapport de prototypage, une ligne chacune (EX-20 a EX-24 decomposees)
    for numero in range(1, 25):
        identifiant = f"EX-{numero:02d}"
        assert identifiant in presents, identifiant


def test_valeurs_dans_les_listes_autorisees():
    """Les colonnes type, priorite, methode et statut_declare n'ont que des valeurs autorisees ; description et critere ne sont jamais vides."""
    for ligne in lire_exigences():
        identifiant = ligne["id"]
        assert ligne["type"] in TYPES_AUTORISES, identifiant
        assert ligne["priorite"] in PRIORITES_AUTORISEES, identifiant
        assert ligne["methode"] in METHODES_AUTORISEES, identifiant
        assert ligne["statut_declare"] in STATUTS_DECLARES_AUTORISES, f"{identifiant} : {ligne['statut_declare']!r}"
        assert ligne["description"].strip() != "", identifiant
        assert ligne["critere_acceptation"].strip() != "", identifiant
        assert ligne["origine"].strip() != "", identifiant


def test_toute_ligne_non_satisfaite_ou_non_testee_a_un_ecart_et_une_action():
    """Un statut declare (partiel, non satisfait, non teste) exige un ecart et une action ; une ligne sans test exige un statut declare."""
    for ligne in lire_exigences():
        identifiant = ligne["id"]
        a_des_tests = ligne["tests"].strip() != ""
        if ligne["statut_declare"] != "":
            assert ligne["ecart"].strip() != "", f"{identifiant} : statut declare sans ecart"
            assert ligne["action"].strip() != "", f"{identifiant} : statut declare sans action"
        if not a_des_tests:
            assert ligne["statut_declare"] != "", f"{identifiant} : ni test ni statut declare"


def lister_tests_collectes():
    """
    Collecte les identifiants de tous les tests du depot, avec une seule collecte pytest (sans rien executer).

    Returns
    -------
    list de str
        Les identifiants complets, par exemple "tests/test_alertes.py::test_seuil_personnalise".
    """
    resultat = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"],
        cwd=RACINE_DEPOT, capture_output=True, text=True, timeout=600)
    identifiants = []
    for ligne in resultat.stdout.splitlines():
        if "::" in ligne:
            identifiants.append(ligne.strip())
    return identifiants


def test_chaque_test_cite_existe():
    """Chaque identifiant de la colonne tests existe (un test sans crochets couvre toutes ses variantes parametrees ; "tests/" = toute la suite)."""
    collectes = lister_tests_collectes()
    assert len(collectes) > 100  # la collecte a bien eu lieu
    introuvables = []
    for ligne in lire_exigences():
        for identifiant in ligne["tests"].split():
            if identifiant == "tests/":
                continue
            trouve = False
            for collecte in collectes:
                if collecte == identifiant or collecte.startswith(identifiant + "["):
                    trouve = True
            if not trouve:
                introuvables.append(f"{ligne['id']} : {identifiant}")
    assert introuvables == [], "tests cites introuvables : " + ", ".join(introuvables)
