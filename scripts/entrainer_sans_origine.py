"""
Entraine, evalue et publie les modeles « sans origine » (src/sans_origine.py) : tout le protocole, sur les 4 sous-jeux.

Pourquoi ? Les modeles actuels supposent d'avoir vu le moteur neuf (ecart a l'etat initial, numero de cycle). Ces
modeles-ci ne lisent que les W derniers cycles observes : ils estiment la RUL d'un moteur suivi en cours de vie.
La methode et la propriete garantie (invariance, causalite) sont decrites en tete de src/sans_origine.py.

REGLE DE CE SCRIPT (a lire en premier). Tout ce qui CHOISIT (taille de fenetre W, familles de variables) se decide
en VALIDATION CROISEE sur le train seulement, par la regle ecrite ci-dessous AVANT la mesure. Le jeu de test officiel
n'est lu qu'a la fin, UNE fois, avec les modeles finaux deja ecrits sur le disque : rien n'est choisi d'apres lui
(exigence EX-10). Le test passe par les fonctions de la demonstration (`inf.lister_moteurs_test`,
`inf.mesures_moteur_test`), comme scripts/mesurer_robustesse.py.

Etapes, dans l'ordre (pour chaque sous-jeu, puis transversales) :
 A. choix de W puis des familles de variables par ablation en validation croisee (XGBoost, reglages finaux du projet) ;
 B. validation croisee finale des deux modeles et des references naives (memes plis), erreur par tranche, alerte,
    erreur d'entrainement contre validation (sur ou sous-apprentissage), intervalle calibre par tranche ;
 C. entrainement sur tout le train et ecriture de models/sans_origine/<SOUS_JEU>__<modele>.joblib ;
 D. verification du choix automatique du sous-jeu SANS le test : modele de FD003 sur les moteurs d'entrainement de
    FD001, modele de FD004 sur ceux de FD002, et le repli FD004 sur ceux de FD001 et de FD003 (cas ambigu), contre
    le modele du sous-jeu lui-meme en validation croisee ;
    detection du sous-jeu sur les moteurs d'entrainement des quatre sous-jeux, selon le nombre de cycles vus ;
 E. test officiel, une fois, au dernier cycle observe, K = 0, 10, 25, 50, 100 premiers cycles retires
    (src/robustesse.py importe sans modification), face aux modeles actuels (docs/resultats/robustesse/robustesse.json).

Utilisation, depuis la racine du depot :

    python scripts/entrainer_sans_origine.py                                   # tout, ecrit models/sans_origine/ et docs/resultats/sans_origine/
    python scripts/entrainer_sans_origine.py --sous-jeux FD001                 # un seul sous-jeu (pas de verification du choix)
    python scripts/entrainer_sans_origine.py --dossier-sortie /brouillon/sortie --dossier-modeles /brouillon/modeles
    python scripts/entrainer_sans_origine.py --sans-test                       # s'arrete avant le test officiel
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge

# racine du depot = dossier parent de scripts/ ; ajoutee au chemin d'import pour "import src..."
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import inference as inf  # noqa: E402 (xgboost avant torch, voir src/deep_learning.py)
from src import intervalle as calcul_intervalle  # noqa: E402
from src import robustesse  # noqa: E402
from src import sans_origine as so  # noqa: E402
from src.alertes import SEUIL_ALERTE_DEFAUT  # noqa: E402
from src.config_modele import CONFIG_REFERENCE_NAIVE, construire_fabrique_depuis_config, convertir_en_types_python  # noqa: E402
from src.contrat_predictions import extraire_dernier_cycle, lire_predictions  # noqa: E402
from src.evaluation import (  # noqa: E402
    alertes_manquees,
    calculer_plis,
    comparer_apparie,
    erreurs_par_moteur,
    erreurs_par_tranche_rul,
    evaluer_en_validation_croisee,
    fausses_alertes,
    mae,
    metriques_classification_alerte,
    metriques_regression,
    metriques_regression_par_pli,
    nb_surestimes,
    resumer_plis,
    rmse,
    score_nasa,
)
from src.sous_jeux import SOUS_JEUX, appliquer_preparation, charger_sous_jeu  # noqa: E402

# ---------------------------------------------------------------------------------------------------
# Constantes de la mesure (toutes fixees AVANT de regarder un resultat)
# ---------------------------------------------------------------------------------------------------

DOSSIER_SORTIE_DEFAUT = os.path.join(RACINE_DEPOT, "docs", "resultats", "sans_origine")
DOSSIER_MODELES_DEFAUT = os.path.join(RACINE_DEPOT, "models", "sans_origine")
CHEMIN_ROBUSTESSE = os.path.join(RACINE_DEPOT, "docs", "resultats", "robustesse", "robustesse.json")

N_PLIS = 5  # validation croisee par moteur : GroupKFold, 5 plis
GRAINE_PLIS = 42  # graine du melange des moteurs entre plis (comme scripts/generer_predictions_arbres.py)
GRAINE_TIRAGE = 42  # graine de la reference « tirage uniforme »
SEUIL_SURESTIMATION = 20  # cycles : surestimation comptee comme dangereuse (choix de la Phase 3)

# regle de choix de W et des familles, ecrite AVANT la mesure, meme logique que scripts/generer_predictions_arbres.py
SEUIL_BAISSE_RMSE_CV = 0.3  # cycles : le RMSE moyen de validation doit baisser d'au moins 0,3
SEUIL_P_VALEUR = 0.05  # et le test de Wilcoxon apparie par moteur doit donner p < 0,05 en faveur du candidat
REGLE_DE_DECISION = (
    "Un candidat remplace la variante courante si, sur les memes 5 plis par moteur, (a) le RMSE moyen de validation "
    "baisse d'au moins 0,3 cycle ET (b) le test de Wilcoxon apparie sur le RMSE par moteur (prediction hors pli) donne "
    "p < 0,05 en faveur du candidat (difference moyenne negative). Sinon on garde la variante la plus simple. "
    "Choix de W : on part de W = 10 (le plus simple : le moins de cycles exiges) avec les quatre familles de variables, "
    "puis on teste W = 20 contre W = 10, puis W = 30 contre le W retenu. Choix des familles : on part de la seule "
    "derniere valeur lissee, puis on ajoute, une a une, la famille (moyenne, ecart-type, pente) qui satisfait la regle "
    "avec le plus grand gain, jusqu'a ce qu'aucune ne la satisfasse. Le choix est fait par sous-jeu, avec XGBoost "
    "(reglages finaux du projet), et applique tel quel a LightGBM. Le jeu de test n'intervient jamais."
)

TRONCATURES = (0, 10, 25, 50, 100)  # K = nombre de premiers cycles retires (0 : aucun)
# cycles minimaux gardes apres troncature (K > 0) : meme valeur que CYCLES_MIN_DEFAUT de scripts/mesurer_robustesse.py,
# pour mesurer les memes moteurs que docs/resultats/robustesse/robustesse.json (verifie par le nombre de moteurs)
CYCLES_MIN_TRONCATURE = 30
HORIZONS_CLASSIFICATION = (15, 30, 50)  # N de la section 4 du protocole
LONGUEURS_DETECTION = (1, 2, 3, 5, 9, 10, 20, 50)  # nombre de premiers cycles vus par le detecteur de sous-jeu
MODELES_ACTUELS = ("xgboost_phase3", "lightgbm", "lstm")  # modeles de robustesse.json (comparaison)
# (sous-jeu cible, sous-jeu dont on applique le modele) : les deux choix automatiques, puis le repli FD004 (cas ambigu)
# applique a des moteurs a un seul regime
PAIRES_VERIFICATION = (("FD001", "FD003"), ("FD002", "FD004"), ("FD001", "FD004"), ("FD003", "FD004"))
PLAFOND_RUL = so.PLAFOND_RUL


# ---------------------------------------------------------------------------------------------------
# Petites aides (git, ecriture, metriques)
# ---------------------------------------------------------------------------------------------------

def lire_git(arguments):
    """
    Lance une commande git en lecture seule dans le depot et renvoie sa sortie, ou "" en cas d'echec.

    Parameters
    ----------
    arguments : list de str
        Les arguments apres "git".

    Returns
    -------
    str
        La sortie standard sans espaces de bord.
    """
    try:
        sortie = subprocess.run(["git"] + arguments, cwd=RACINE_DEPOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return sortie.stdout.strip()


def afficher(message):
    """
    Affiche un message de progression tout de suite (meme si la sortie est redirigee vers un fichier).

    Parameters
    ----------
    message : str
        Le texte a afficher.
    """
    print(message, flush=True)


def calculer_metriques(vrais, predits):
    """
    Les metriques d'un jeu de predictions : celles du protocole (RMSE, MAE, NASA, surestimes, alertes).

    Parameters
    ----------
    vrais : array-like
        Les RUL vraies.
    predits : array-like
        Les RUL predites (deja ramenees a >= 0), dans le meme ordre.

    Returns
    -------
    dict
        "n", "rmse", "mae", "score_nasa", "nb_surestimes", "alertes_manquees", "fausses_alertes", "biais".
    """
    vrais = np.asarray(vrais, dtype=float)
    predits = np.asarray(predits, dtype=float)
    metriques = {}
    metriques["n"] = int(len(vrais))
    metriques["rmse"] = rmse(vrais, predits)
    metriques["mae"] = mae(vrais, predits)
    metriques["score_nasa"] = score_nasa(vrais, predits)
    metriques["nb_surestimes"] = nb_surestimes(vrais, predits, seuil=SEUIL_SURESTIMATION)
    metriques["alertes_manquees"] = alertes_manquees(vrais, predits, seuil_alerte=SEUIL_ALERTE_DEFAUT)
    metriques["fausses_alertes"] = fausses_alertes(vrais, predits, seuil_alerte=SEUIL_ALERTE_DEFAUT)
    metriques["biais"] = float(np.mean(predits - vrais))
    return metriques


class TirageUniforme:
    """
    Reference « modele complet raté » du protocole : predit un tirage uniforme entre 0 et 125, graine fixe.

    Meme interface que les modeles scikit-learn (fit, predict) pour passer dans `evaluer_en_validation_croisee`.
    """

    def __init__(self, graine=GRAINE_TIRAGE):
        """
        Enregistre la graine du tirage.

        Parameters
        ----------
        graine : int, optionnel
            Graine du generateur numpy.
        """
        self.graine = graine

    def fit(self, X, y):
        """
        N'apprend rien (le tirage ne depend pas des donnees) ; renvoie l'objet comme scikit-learn.

        Parameters
        ----------
        X : array-like
            Les variables (ignorees).
        y : array-like
            La cible (ignoree).

        Returns
        -------
        TirageUniforme
            L'objet lui-meme.
        """
        self.generateur_ = np.random.default_rng(self.graine)
        return self

    def predict(self, X):
        """
        Une valeur tiree uniformement entre 0 et le plafond de la RUL, par ligne.

        Parameters
        ----------
        X : array-like
            Les variables (seul le nombre de lignes compte).

        Returns
        -------
        numpy.ndarray
            Une prediction par ligne.
        """
        return self.generateur_.uniform(0.0, float(PLAFOND_RUL), size=len(X))


def fabrique_reference(nom):
    """
    Fabrique d'un modele de reference du protocole (section 2), a passer a `evaluer_en_validation_croisee`.

    Parameters
    ----------
    nom : str
        "moyenne", "mediane", "plafond", "tirage" ou "ridge".

    Returns
    -------
    callable
        Fonction sans argument qui renvoie un modele neuf.

    Raises
    ------
    ValueError
        Si le nom est inconnu.
    """
    def fabrique_moyenne():
        """Modele qui predit la RUL moyenne du train."""
        return construire_fabrique_depuis_config(CONFIG_REFERENCE_NAIVE)()

    def fabrique_mediane():
        """Modele qui predit la RUL mediane du train."""
        return DummyRegressor(strategy="median")

    def fabrique_plafond():
        """Modele qui predit toujours le plafond de 125 cycles (« le moteur est toujours en bonne sante »)."""
        return DummyRegressor(strategy="constant", constant=float(PLAFOND_RUL))

    def fabrique_tirage():
        """Modele qui tire un nombre au hasard entre 0 et 125."""
        return TirageUniforme()

    def fabrique_ridge():
        """Regression lineaire regularisee sur les memes variables."""
        return Ridge()

    fabriques = {}
    fabriques["moyenne"] = fabrique_moyenne
    fabriques["mediane"] = fabrique_mediane
    fabriques["plafond"] = fabrique_plafond
    fabriques["tirage"] = fabrique_tirage
    fabriques["ridge"] = fabrique_ridge
    if nom not in fabriques:
        raise ValueError(f"Reference inconnue : {nom!r} (possibles : {sorted(fabriques)}).")
    return fabriques[nom]


# ---------------------------------------------------------------------------------------------------
# Etape A : choix de W et des familles de variables (validation croisee, train seulement)
# ---------------------------------------------------------------------------------------------------

def evaluer_variante(cache, tableaux, capteurs, fenetre, familles, y, groups, plis):
    """
    Evalue en validation croisee XGBoost (reglages finaux) sur une variante de variables, sans refaire un calcul deja fait.

    Parameters
    ----------
    cache : dict
        Resultats deja calcules, cle (fenetre, familles triees) ; complete ici.
    tableaux : dict
        fenetre -> DataFrame des quatre familles de variables (toutes les lignes du train).
    capteurs : list de str
        Les capteurs gardes du sous-jeu.
    fenetre : int
        W de la variante.
    familles : list de str
        Familles facultatives de la variante.
    y, groups : pandas.Series
        La RUL plafonnee et le numero de moteur de chaque ligne.
    plis : list de (numpy.ndarray, numpy.ndarray)
        Les plis de `calculer_plis`, les memes pour toutes les variantes.

    Returns
    -------
    dict
        "fenetre", "familles", "nb_variables", "rmse_moyen", "rmse_ecart_type", "nasa_moyen", "surestimes_moyen",
        "rmse_par_moteur" (numpy.ndarray, ordre des moteurs croissant).
    """
    cle = (int(fenetre), tuple(sorted(familles)))
    if cle in cache:
        return cache[cle]
    colonnes = so.colonnes_variables(capteurs, fenetre, familles)
    fabrique = construire_fabrique_depuis_config(so.configuration_sans_origine("xgboost_sans_origine"))
    resultats = evaluer_en_validation_croisee(fabrique, tableaux[fenetre][colonnes], y, groups, plis)
    par_moteur = erreurs_par_moteur(y, resultats["predictions_oof"], groups)

    fiche = {}
    fiche["fenetre"] = int(fenetre)
    fiche["familles"] = list(familles)
    fiche["nb_variables"] = int(len(colonnes))
    fiche["rmse_moyen"] = resultats["rmse_moyen"]
    fiche["rmse_ecart_type"] = resultats["rmse_ecart_type"]
    fiche["nasa_moyen"] = resultats["nasa_moyen"]
    fiche["surestimes_moyen"] = resultats["surestimes_moyen"]
    fiche["rmse_par_moteur"] = par_moteur["rmse"].to_numpy(dtype=float)
    cache[cle] = fiche
    return fiche


def comparer_candidat(candidat, reference):
    """
    Applique la regle de decision : le candidat bat-il la reference (gain >= 0,3 cycle ET Wilcoxon p < 0,05) ?

    Parameters
    ----------
    candidat, reference : dict
        Deux resultats de `evaluer_variante`.

    Returns
    -------
    dict
        "gain_rmse" (RMSE reference - RMSE candidat, positif = candidat meilleur), "p_wilcoxon",
        "difference_moyenne_par_moteur" (candidat - reference), "retenu" (bool).
    """
    gain = reference["rmse_moyen"] - candidat["rmse_moyen"]
    test = comparer_apparie(candidat["rmse_par_moteur"], reference["rmse_par_moteur"])
    comparaison = {}
    comparaison["gain_rmse"] = float(gain)
    comparaison["p_wilcoxon"] = test["p_valeur_wilcoxon"]
    comparaison["difference_moyenne_par_moteur"] = test["difference_moyenne"]
    comparaison["retenu"] = bool(
        gain >= SEUIL_BAISSE_RMSE_CV and test["p_valeur_wilcoxon"] < SEUIL_P_VALEUR and test["difference_moyenne"] < 0
    )
    return comparaison


def ligne_ablation(sous_jeu, etape, variante, fiche, comparaison, reference):
    """
    Une ligne du tableau d'ablation (CSV) : la variante, ses chiffres de validation, sa comparaison et la decision.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    etape : str
        "fenetre" ou "familles".
    variante : str
        Texte lisible de la variante (ex. "W=20, familles=moyenne+pente").
    fiche : dict
        Resultat de `evaluer_variante`.
    comparaison : dict ou None
        Resultat de `comparer_candidat` (None pour la variante de depart).
    reference : str
        Texte de la variante a laquelle elle est comparee ("" pour la variante de depart).

    Returns
    -------
    dict
        Une ligne du tableau.
    """
    ligne = {}
    ligne["sous_jeu"] = sous_jeu
    ligne["etape"] = etape
    ligne["variante"] = variante
    ligne["comparee_a"] = reference
    ligne["nb_variables"] = fiche["nb_variables"]
    ligne["rmse_cv_moyen"] = fiche["rmse_moyen"]
    ligne["rmse_cv_ecart_type"] = fiche["rmse_ecart_type"]
    ligne["score_nasa_cv_moyen"] = fiche["nasa_moyen"]
    ligne["surestimes_cv_moyen"] = fiche["surestimes_moyen"]
    if comparaison is None:
        ligne["gain_rmse"] = np.nan
        ligne["p_wilcoxon"] = np.nan
        ligne["retenu"] = ""
    else:
        ligne["gain_rmse"] = comparaison["gain_rmse"]
        ligne["p_wilcoxon"] = comparaison["p_wilcoxon"]
        ligne["retenu"] = "non"
        if comparaison["retenu"]:
            ligne["retenu"] = "oui"
    return ligne


def texte_variante(fenetre, familles):
    """
    Texte lisible d'une variante : « W=20, derniere + moyenne + pente ».

    Parameters
    ----------
    fenetre : int
        W.
    familles : list de str
        Familles facultatives.

    Returns
    -------
    str
        Le texte.
    """
    texte = f"W={fenetre}, derniere"
    for famille in so.FAMILLES_FACULTATIVES:  # ordre canonique
        if famille in familles:
            texte = texte + " + " + famille
    return texte


def etape_choix(sous_jeu, tableaux, capteurs, y, groups, plis):
    """
    Etape A : choisit W puis les familles de variables par la regle de decision, en validation croisee seulement.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu (pour les lignes du tableau).
    tableaux : dict
        fenetre -> DataFrame des quatre familles de variables du train.
    capteurs : list de str
        Les capteurs gardes du sous-jeu.
    y, groups : pandas.Series
        La RUL plafonnee et le numero de moteur.
    plis : list
        Les plis de validation croisee.

    Returns
    -------
    (int, list de str, list de dict)
        W retenu, familles retenues, lignes du tableau d'ablation.
    """
    cache = {}
    lignes = []
    toutes = list(so.FAMILLES_FACULTATIVES)

    # --- choix de W, avec les quatre familles ---
    fenetre_courante = so.FENETRES_CANDIDATES[0]
    fiche_courante = evaluer_variante(cache, tableaux, capteurs, fenetre_courante, toutes, y, groups, plis)
    lignes.append(ligne_ablation(sous_jeu, "fenetre", texte_variante(fenetre_courante, toutes), fiche_courante, None, ""))
    for candidate in so.FENETRES_CANDIDATES[1:]:
        fiche = evaluer_variante(cache, tableaux, capteurs, candidate, toutes, y, groups, plis)
        comparaison = comparer_candidat(fiche, fiche_courante)
        lignes.append(ligne_ablation(sous_jeu, "fenetre", texte_variante(candidate, toutes), fiche, comparaison,
                                     texte_variante(fenetre_courante, toutes)))
        afficher(f"    W={candidate} contre W={fenetre_courante} : gain {comparaison['gain_rmse']:+.3f}, "
                 f"p={comparaison['p_wilcoxon']:.3g}, retenu={comparaison['retenu']}")
        if comparaison["retenu"]:
            fenetre_courante = candidate
            fiche_courante = fiche

    # --- choix des familles, a W fixe : on part de la derniere valeur lissee seule, on ajoute une famille a la fois ---
    familles = []
    reference = evaluer_variante(cache, tableaux, capteurs, fenetre_courante, familles, y, groups, plis)
    lignes.append(ligne_ablation(sous_jeu, "familles", texte_variante(fenetre_courante, familles), reference, None, ""))
    restantes = list(toutes)
    while len(restantes) > 0:
        meilleure = None
        meilleure_fiche = None
        meilleure_comparaison = None
        for famille in restantes:
            essai = familles + [famille]
            fiche = evaluer_variante(cache, tableaux, capteurs, fenetre_courante, essai, y, groups, plis)
            comparaison = comparer_candidat(fiche, reference)
            lignes.append(ligne_ablation(sous_jeu, "familles", texte_variante(fenetre_courante, essai), fiche,
                                         comparaison, texte_variante(fenetre_courante, familles)))
            afficher(f"    + {famille} : gain {comparaison['gain_rmse']:+.3f}, p={comparaison['p_wilcoxon']:.3g}, "
                     f"retenu={comparaison['retenu']}")
            if comparaison["retenu"] and (meilleure is None or comparaison["gain_rmse"] > meilleure_comparaison["gain_rmse"]):
                meilleure = famille
                meilleure_fiche = fiche
                meilleure_comparaison = comparaison
        if meilleure is None:
            break  # aucune famille ne satisfait la regle : on s'arrete
        familles.append(meilleure)
        restantes.remove(meilleure)
        reference = meilleure_fiche
    return int(fenetre_courante), familles, lignes


# ---------------------------------------------------------------------------------------------------
# Etapes B et C : validation croisee finale, diagnostic, entrainement final, ecriture
# ---------------------------------------------------------------------------------------------------

def resume_cv(sous_jeu, nom, resultats_cv, y, plis, colonne_famille):
    """
    Une ligne de synthese de validation croisee : moyenne et ecart-type entre plis, plus les metriques sur tous les hors-pli.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    nom : str
        Le nom du modele ou de la reference.
    resultats_cv : dict
        Le resultat de `evaluer_en_validation_croisee`.
    y : pandas.Series
        La RUL plafonnee (ordre de X).
    plis : list
        Les plis utilises.
    colonne_famille : str
        "modele" ou "reference" (texte de la colonne « famille »).

    Returns
    -------
    dict
        Une ligne : metriques de regression par pli (moyenne et ecart-type), alertes et surestimes hors pli.
    """
    oof = np.clip(resultats_cv["predictions_oof"], 0.0, None)
    par_pli = metriques_regression_par_pli(y, oof, plis)
    ligne = {"sous_jeu": sous_jeu, "modele": nom, "famille": colonne_famille}
    resume = resumer_plis(par_pli)
    for cle in ["rmse", "mae", "r2", "erreur_absolue_mediane", "erreur_max", "biais", "nasa_somme", "nasa_moyen",
                "surestimes", "mape"]:
        ligne[cle + "_cv_moyenne"] = resume[cle + "_moyenne"]
        ligne[cle + "_cv_ecart_type"] = resume[cle + "_ecart_type"]
    ligne["alertes_manquees_hors_pli"] = alertes_manquees(y, oof, seuil_alerte=SEUIL_ALERTE_DEFAUT)
    ligne["fausses_alertes_hors_pli"] = fausses_alertes(y, oof, seuil_alerte=SEUIL_ALERTE_DEFAUT)
    ligne["rmse_hors_pli_total"] = rmse(y, oof)
    return ligne


def etape_modeles(sous_jeu, contexte, tableaux, fenetre, familles, plis, dossier_modeles):
    """
    Etapes B et C pour un sous-jeu : validation croisee finale, references, diagnostic, intervalle, entrainement, ecriture.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    contexte : dict
        Le contexte d'entrainement (`so.preparer_contexte_sans_origine`).
    tableaux : dict
        fenetre -> DataFrame des quatre familles de variables du train.
    fenetre : int
        W retenu a l'etape A.
    familles : list de str
        Familles retenues a l'etape A.
    plis : list
        Les plis de validation croisee.
    dossier_modeles : str
        Dossier ou ecrire les artefacts.

    Returns
    -------
    dict
        "cv" (lignes de synthese, modeles et references), "tranches" (erreur par tranche hors pli), "classification"
        (alerte hors pli), "diagnostic" (entrainement contre validation), "intervalles", "oof" (modele -> predictions
        hors pli), "fichiers" (chemins et tailles), "duree_s".
    """
    debut = time.perf_counter()
    y = contexte["y"]
    groups = contexte["groups"]
    capteurs = contexte["capteurs"]
    colonnes = so.colonnes_variables(capteurs, fenetre, familles)
    X = tableaux[fenetre][colonnes]

    sortie = {"cv": [], "tranches": [], "classification": [], "diagnostic": [], "intervalles": {}, "oof": {}, "fichiers": []}

    # --- references du protocole (section 2), memes plis ---
    for nom in ["moyenne", "mediane", "plafond", "tirage", "ridge"]:
        resultats = evaluer_en_validation_croisee(fabrique_reference(nom), X, y, groups, plis)
        sortie["cv"].append(resume_cv(sous_jeu, "reference_" + nom, resultats, y, plis, "reference"))

    # --- les deux modeles ---
    for modele in so.MODELES_SANS_ORIGINE:
        fabrique = construire_fabrique_depuis_config(so.configuration_sans_origine(modele))
        resultats = evaluer_en_validation_croisee(fabrique, X, y, groups, plis)
        oof = np.clip(resultats["predictions_oof"], 0.0, None)
        sortie["oof"][modele] = oof
        ligne = resume_cv(sous_jeu, modele, resultats, y, plis, "sans_origine")
        sortie["cv"].append(ligne)
        afficher(f"    {modele} : RMSE CV {ligne['rmse_cv_moyenne']:.2f} +- {ligne['rmse_cv_ecart_type']:.2f}")

        # erreur par tranche de RUL (vraie plafonnee) hors pli
        tranches = erreurs_par_tranche_rul(y, oof)
        for position in range(len(tranches)):
            fiche = tranches.iloc[position].to_dict()
            fiche["sous_jeu"] = sous_jeu
            fiche["modele"] = modele
            sortie["tranches"].append(fiche)
        # alerte vue comme une classification, a plusieurs horizons (section 4 du protocole, methode 1)
        for horizon in HORIZONS_CLASSIFICATION:
            fiche = metriques_classification_alerte(y, oof, horizon=horizon)
            fiche["sous_jeu"] = sous_jeu
            fiche["modele"] = modele
            sortie["classification"].append(fiche)

        # intervalle calibre par tranche de RUL predite (erreurs hors pli)
        calibration = so.calibrer_intervalle(oof, y)
        sortie["intervalles"][modele] = calibration

        # --- entrainement sur tout le train, diagnostic sur ou sous-apprentissage, ecriture ---
        estimateur, duree = so.entrainer_estimateur(modele, X, y)
        predictions_train = np.clip(np.asarray(estimateur.predict(X), dtype=float), 0.0, None)
        metriques_train = metriques_regression(y, predictions_train)
        diagnostic = {}
        diagnostic["sous_jeu"] = sous_jeu
        diagnostic["modele"] = modele
        diagnostic["rmse_entrainement"] = metriques_train["rmse"]
        diagnostic["mae_entrainement"] = metriques_train["mae"]
        diagnostic["r2_entrainement"] = metriques_train["r2"]
        diagnostic["rmse_validation_moyen"] = ligne["rmse_cv_moyenne"]
        diagnostic["mae_validation_moyen"] = ligne["mae_cv_moyenne"]
        diagnostic["r2_validation_moyen"] = ligne["r2_cv_moyenne"]
        diagnostic["rapport_rmse_validation_sur_entrainement"] = ligne["rmse_cv_moyenne"] / metriques_train["rmse"]
        sortie["diagnostic"].append(diagnostic)

        resume_artefact = {}
        resume_artefact["rmse_cv_moyen"] = ligne["rmse_cv_moyenne"]
        resume_artefact["rmse_cv_ecart_type"] = ligne["rmse_cv_ecart_type"]
        resume_artefact["nb_plis"] = N_PLIS
        artefact = so.construire_artefact(contexte, modele, fenetre, familles, estimateur, calibration, duree, resume_artefact)
        chemin = so.sauvegarder_artefact(artefact, dossier_modeles)
        fichier = {"sous_jeu": sous_jeu, "modele": modele, "chemin": inf.chemin_lisible(chemin),
                   "taille_octets": int(os.path.getsize(chemin))}
        sortie["fichiers"].append(fichier)
        afficher(f"    {modele} ecrit : {fichier['taille_octets'] / 1e6:.2f} Mo")

    sortie["duree_s"] = float(time.perf_counter() - debut)
    return sortie


# ---------------------------------------------------------------------------------------------------
# Etape D : verification du choix automatique du sous-jeu (sans le test)
# ---------------------------------------------------------------------------------------------------

def etape_verification_choix(etats, dossier_modeles):
    """
    Etape D : applique le modele de FD003 aux moteurs d'entrainement de FD001, celui de FD004 a ceux de FD002.

    Ces moteurs n'ont JAMAIS ete vus par ces modeles. La reference est le modele du sous-jeu lui-meme, en validation
    croisee (predictions hors pli, donc lui non plus ne les a pas vus). Le test officiel n'est pas lu.

    Parameters
    ----------
    etats : dict
        sous-jeu -> resultat de `traiter_sous_jeu` (on y lit "y", "oof" et "reference_moyenne").
    dossier_modeles : str
        Dossier des artefacts ecrits a l'etape C.

    Returns
    -------
    list de dict
        Une ligne par (paire, modele, source des predictions).
    """
    lignes = []
    references_ecrites = []  # (cible, modele) dont la reference hors pli est deja dans le tableau (une seule fois)
    for cible, source in PAIRES_VERIFICATION:
        if cible not in etats or source not in etats:
            afficher(f"  verification {source} sur {cible} : ignoree (sous-jeu non traite dans cette execution)")
            continue
        afficher(f"  verification : modeles de {source} sur les moteurs d'entrainement de {cible}")
        brut = charger_sous_jeu(cible, "train")
        modeles_source = so.charger_modeles_sans_origine(source, dossier_modeles)
        y = etats[cible]["y"]
        if len(brut) != len(y):
            raise RuntimeError(f"{cible} : {len(brut)} lignes brutes pour {len(y)} cibles, alignement impossible")
        preparees = appliquer_preparation(modeles_source["contexte"], brut)
        capteurs = modeles_source["contexte"]["capteurs"]

        variables_par_modele = {}
        for modele in so.MODELES_SANS_ORIGINE:
            entree = modeles_source["modeles"][modele]
            variables = so.calculer_variables(preparees, capteurs, entree["fenetre_variables"])
            variables_par_modele[modele] = variables[entree["feature_cols"]]
            predictions = np.clip(np.asarray(entree["objet"].predict(variables_par_modele[modele]), dtype=float), 0.0, None)
            sources = {}
            sources["modele_de_" + source + "_sur_" + cible] = predictions
            sources["modele_de_" + cible + "_hors_pli"] = etats[cible]["oof"][modele]
            for nom_source in sources:
                if nom_source == "modele_de_" + cible + "_hors_pli":
                    if (cible, modele) in references_ecrites:
                        continue
                    references_ecrites.append((cible, modele))
                ligne = calculer_metriques(y, sources[nom_source])
                ligne["cible"] = cible
                ligne["source_du_modele"] = source
                ligne["modele"] = modele
                ligne["predictions"] = nom_source
                # zone de decision : les lignes dont la vraie RUL (plafonnee) est <= 30 cycles
                masque = np.asarray(y, dtype=float) <= SEUIL_ALERTE_DEFAUT
                ligne["rmse_rul_vraie_au_plus_30"] = rmse(np.asarray(y, dtype=float)[masque], sources[nom_source][masque])
                lignes.append(ligne)

        # controle de coherence du chemin complet : predire_sans_origine, cycle par cycle, donne la meme valeur que
        # le calcul par lots ci-dessus (3 moteurs, 2 cycles chacun)
        ecart_max = 0.0
        nb_controles = 0
        groupes = np.asarray(etats[cible]["groups"])
        moteurs = np.unique(groupes)
        for moteur in moteurs[:3]:
            lignes_moteur = np.flatnonzero(groupes == moteur)
            mesures_moteur = brut.iloc[lignes_moteur].reset_index(drop=True)
            for nb_cycles in [60, len(mesures_moteur)]:
                tronquees = mesures_moteur.iloc[:nb_cycles]
                resultat = so.predire_sans_origine(tronquees, source, modeles_source)
                for modele in so.MODELES_SANS_ORIGINE:
                    entree = modeles_source["modeles"][modele]
                    ligne_attendue = variables_par_modele[modele].iloc[[lignes_moteur[nb_cycles - 1]]]
                    attendu = float(max(entree["objet"].predict(ligne_attendue)[0], 0.0))
                    ecart_max = max(ecart_max, abs(attendu - resultat["predictions"][modele]))
                    nb_controles = nb_controles + 1
        afficher(f"    coherence predire_sans_origine / calcul par lots : ecart max {ecart_max:.2e} sur {nb_controles} controles")
        lignes.append({"cible": cible, "source_du_modele": source, "modele": "coherence", "predictions": "ecart_max_absolu",
                       "rmse": ecart_max, "n": nb_controles})
    return lignes


def etape_detection():
    """
    Etape D (suite) : le detecteur de sous-jeu, applique aux moteurs d'ENTRAINEMENT des quatre sous-jeux.

    Pour chaque moteur et chaque nombre de premiers cycles vus (1 a 50, puis toute la serie), on regarde quel sous-jeu
    est propose et si la detection est ambigue. Bonne reponse : FD003 pour FD001 et FD003 (un regime), FD004 pour FD002
    et FD004 (six regimes).

    Returns
    -------
    list de dict
        Une ligne par (sous-jeu reel, nombre de cycles vus) : effectifs, part de bonnes reponses, part ambigue.
    """
    centres = so.centres_regimes_reference()
    lignes = []
    for sous_jeu in SOUS_JEUX:
        brut = charger_sous_jeu(sous_jeu, "train")
        if sous_jeu in ("FD001", "FD003"):
            attendu = so.SOUS_JEU_UN_REGIME
        else:
            attendu = so.SOUS_JEU_SIX_REGIMES
        moteurs = np.sort(brut["unit_number"].unique())
        for longueur in list(LONGUEURS_DETECTION) + [0]:  # 0 : toute la serie
            nb_moteurs = 0
            nb_bonnes = 0
            nb_ambigus = 0
            nb_bonnes_non_ambigues = 0
            nb_fausses_non_ambigues = 0
            for moteur in moteurs:
                mesures_moteur = brut[brut["unit_number"] == moteur]
                if longueur > 0:
                    mesures_moteur = mesures_moteur.iloc[:longueur]
                detection = so.detecter_sous_jeu(mesures_moteur, centres=centres)
                nb_moteurs = nb_moteurs + 1
                if detection["sous_jeu"] == attendu:
                    nb_bonnes = nb_bonnes + 1
                if detection["ambigu"]:
                    nb_ambigus = nb_ambigus + 1
                elif detection["sous_jeu"] == attendu:
                    nb_bonnes_non_ambigues = nb_bonnes_non_ambigues + 1
                else:
                    nb_fausses_non_ambigues = nb_fausses_non_ambigues + 1
            ligne = {}
            ligne["sous_jeu_reel"] = sous_jeu
            ligne["sous_jeu_attendu"] = attendu
            ligne["cycles_vus"] = int(longueur)
            if longueur == 0:
                ligne["cycles_vus"] = "tous"
            ligne["nb_moteurs"] = nb_moteurs
            ligne["bonne_reponse"] = nb_bonnes
            ligne["ambigus"] = nb_ambigus
            ligne["bonnes_non_ambigues"] = nb_bonnes_non_ambigues
            ligne["fausses_non_ambigues"] = nb_fausses_non_ambigues
            lignes.append(ligne)
    return lignes


# ---------------------------------------------------------------------------------------------------
# Etape E : test officiel, une fois
# ---------------------------------------------------------------------------------------------------

def lire_robustesse():
    """
    Lit docs/resultats/robustesse/robustesse.json : les chiffres des modeles ACTUELS sous troncature.

    Returns
    -------
    dict ou None
        Le JSON, ou None si le fichier est absent ou illisible (la comparaison est alors sautee et le dit).
    """
    if not os.path.exists(CHEMIN_ROBUSTESSE):
        return None
    try:
        with open(CHEMIN_ROBUSTESSE, "r", encoding="utf-8") as fichier:
            return json.load(fichier)
    except (OSError, ValueError):
        return None


def lignes_modeles_actuels(robustesse_json, sous_jeu, k):
    """
    Les lignes de robustesse.json d'un sous-jeu et d'une troncature K, une par modele actuel.

    Parameters
    ----------
    robustesse_json : dict
        Le JSON lu par `lire_robustesse`.
    sous_jeu : str
        Le sous-jeu.
    k : int
        Nombre de premiers cycles retires (0 : scenario « reference »).

    Returns
    -------
    dict
        modele -> ligne du JSON (cles "rmse", "mae", "score_nasa", "nb_surestimes", "alertes_manquees",
        "fausses_alertes", "nb_moteurs_mesures", "rmse_reference_memes_moteurs"...).
    """
    if k == 0:
        scenario = "reference"
    else:
        scenario = f"troncature_K{k}"
    trouvees = {}
    for ligne in robustesse_json["resume"]:
        if ligne["sous_jeu"] == sous_jeu and ligne["scenario"] == scenario and ligne["modele"] in MODELES_ACTUELS:
            trouvees[ligne["modele"]] = ligne
    return trouvees


def predictions_actuelles_dernier_cycle(sous_jeu, modele):
    """
    Predictions au dernier cycle d'un modele actuel, lues dans sorties/predictions/ (contrat de predictions), ou None.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    modele : str
        "xgboost_phase3", "lstm"...

    Returns
    -------
    pandas.DataFrame ou None
        Une ligne par moteur (colonnes unit_number, rul_predite, rul_vraie), ou None si le fichier est absent.
    """
    try:
        predictions, _ = lire_predictions(sous_jeu, modele)
    except (FileNotFoundError, ValueError):
        return None
    return extraire_dernier_cycle(predictions)


def etape_test(sous_jeu, dossier_modeles, etat, robustesse_json):
    """
    Etape E pour un sous-jeu : test officiel au dernier cycle observe, pour K = 0, 10, 25, 50, 100.

    Chaque moteur de test passe par `so.predire_sans_origine` (le chemin du produit : tri, preparation, variables,
    modeles, intervalle). Les moteurs de moins de 30 cycles apres troncature sont ecartes (meme regle que
    scripts/mesurer_robustesse.py, pour mesurer les memes moteurs que les modeles actuels).

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    dossier_modeles : str
        Dossier des artefacts.
    etat : dict
        Le resultat de `traiter_sous_jeu` (on y lit les constantes des references).
    robustesse_json : dict ou None
        Les chiffres des modeles actuels (None : comparaison sautee).

    Returns
    -------
    dict
        "brut" (lignes par moteur, K et modele), "resume" (lignes par K et modele, face aux modeles actuels),
        "intervalles", "classification", "tranches", "comparaison_actuels" (test apparie a K = 0), "duree_s".
    """
    debut = time.perf_counter()
    modeles = so.charger_modeles_sans_origine(sous_jeu, dossier_modeles)
    if len(modeles["modeles"]) != len(so.MODELES_SANS_ORIGINE):
        raise RuntimeError(f"{sous_jeu} : modeles indisponibles {modeles['indisponibles']}")
    moteurs = inf.lister_moteurs_test(sous_jeu)

    lignes_brutes = []
    for moteur in moteurs:
        donnees = inf.mesures_moteur_test(sous_jeu, moteur)
        mesures = donnees["mesures"]
        for k in TRONCATURES:
            if k > 0 and len(mesures) - k < CYCLES_MIN_TRONCATURE:
                continue  # trop peu de cycles apres troncature : moteur ecarte
            if k > 0:
                observees = robustesse.tronquer_historique(mesures, k)
            else:
                observees = mesures
            resultat = so.predire_sans_origine(observees, sous_jeu, modeles)
            for modele in so.MODELES_SANS_ORIGINE:
                ligne = {}
                ligne["sous_jeu"] = sous_jeu
                ligne["k"] = int(k)
                ligne["moteur"] = int(moteur)
                ligne["nb_cycles_observes"] = int(resultat["nb_cycles_recus"])
                ligne["modele"] = modele
                ligne["rul_vraie"] = float(donnees["rul_finale"])
                ligne["rul_predite"] = float(resultat["predictions"][modele])
                ligne["borne_basse"] = float(resultat["intervalles"][modele]["bas"])
                ligne["borne_haute"] = float(resultat["intervalles"][modele]["haut"])
                ligne["alerte"] = bool(resultat["alertes"][modele])
                ligne["nb_avertissements"] = int(len(resultat["avertissements"]))
                lignes_brutes.append(ligne)
    brut = pd.DataFrame(lignes_brutes)

    # --- tableaux de mesures : par K et par modele, sur les moteurs gardes ---
    resume = []
    intervalles = []
    for k in TRONCATURES:
        actuels = None
        if robustesse_json is not None:
            actuels = lignes_modeles_actuels(robustesse_json, sous_jeu, k)
        for modele in so.MODELES_SANS_ORIGINE:
            sous_tableau = brut[(brut["k"] == k) & (brut["modele"] == modele)]
            vrais = sous_tableau["rul_vraie"].to_numpy()
            predits = sous_tableau["rul_predite"].to_numpy()
            ligne = calculer_metriques(vrais, predits)
            ligne["sous_jeu"] = sous_jeu
            ligne["k"] = int(k)
            ligne["modele"] = modele
            ligne["famille"] = "sans_origine"
            # le meme modele a K = 0 sur les memes moteurs (courbe plate = aucune perte quand l'origine disparait)
            moteurs_gardes = set(sous_tableau["moteur"].tolist())
            reference = brut[(brut["k"] == 0) & (brut["modele"] == modele) & (brut["moteur"].isin(moteurs_gardes))]
            ligne["rmse_k0_memes_moteurs"] = rmse(reference["rul_vraie"].to_numpy(), reference["rul_predite"].to_numpy())
            resume.append(ligne)

            bas = sous_tableau["borne_basse"].to_numpy()
            haut = sous_tableau["borne_haute"].to_numpy()
            fiche = {"sous_jeu": sous_jeu, "k": int(k), "modele": modele, "n": int(len(vrais))}
            fiche["couverture"] = calcul_intervalle.couverture(vrais, bas, haut)
            fiche["largeur_moyenne"] = float(np.mean(haut - bas))
            strates = calcul_intervalle.couverture_par_strate(vrais, bas, haut, PLAFOND_RUL)
            fiche["nb_rul_au_plus_125"] = strates["au_plus_plafond"]["nb"]
            fiche["couverture_rul_au_plus_125"] = strates["au_plus_plafond"]["couverture"]
            fiche["nb_rul_au_dessus_125"] = strates["au_dessus_plafond"]["nb"]
            fiche["couverture_rul_au_dessus_125"] = strates["au_dessus_plafond"]["couverture"]
            intervalles.append(fiche)

        # modeles actuels, sur les memes moteurs (robustesse.json) : verification du nombre de moteurs
        if actuels is not None:
            nb_mes = int(len(brut[(brut["k"] == k) & (brut["modele"] == so.MODELES_SANS_ORIGINE[0])]))
            for modele in actuels:
                source = actuels[modele]
                if int(source["nb_moteurs_mesures"]) != nb_mes:
                    raise RuntimeError(f"{sous_jeu} K={k} : {nb_mes} moteurs ici, {source['nb_moteurs_mesures']} dans "
                                       f"robustesse.json pour {modele} : les moteurs mesures different")
                ligne = {}
                ligne["n"] = int(source["nb_moteurs_mesures"])
                ligne["rmse"] = float(source["rmse"])
                ligne["mae"] = float(source["mae"])
                ligne["score_nasa"] = float(source["score_nasa"])
                ligne["nb_surestimes"] = float(source["nb_surestimes"])
                ligne["alertes_manquees"] = float(source["alertes_manquees"])
                ligne["fausses_alertes"] = float(source["fausses_alertes"])
                ligne["biais"] = np.nan
                ligne["sous_jeu"] = sous_jeu
                ligne["k"] = int(k)
                ligne["modele"] = modele
                ligne["famille"] = "actuel"
                ligne["rmse_k0_memes_moteurs"] = float(source["rmse_reference_memes_moteurs"])
                resume.append(ligne)

    # --- references constantes au test (K = 0) : moyenne, mediane, plafond, tirage ---
    reference_k0 = brut[(brut["k"] == 0) & (brut["modele"] == so.MODELES_SANS_ORIGINE[0])]
    vrais_k0 = reference_k0["rul_vraie"].to_numpy()
    constantes = {}
    constantes["reference_moyenne"] = np.full(len(vrais_k0), etat["moyenne_y"])
    constantes["reference_mediane"] = np.full(len(vrais_k0), etat["mediane_y"])
    constantes["reference_plafond"] = np.full(len(vrais_k0), float(PLAFOND_RUL))
    constantes["reference_tirage"] = np.random.default_rng(GRAINE_TIRAGE).uniform(0.0, float(PLAFOND_RUL), size=len(vrais_k0))
    for nom in constantes:
        ligne = calculer_metriques(vrais_k0, constantes[nom])
        ligne["sous_jeu"] = sous_jeu
        ligne["k"] = 0
        ligne["modele"] = nom
        ligne["famille"] = "reference"
        ligne["rmse_k0_memes_moteurs"] = ligne["rmse"]
        resume.append(ligne)

    # --- classification (alerte) et erreur par tranche, K = 0, XGBoost sans origine ---
    classification = []
    tranches = []
    for modele in so.MODELES_SANS_ORIGINE:
        sous_tableau = brut[(brut["k"] == 0) & (brut["modele"] == modele)]
        for horizon in HORIZONS_CLASSIFICATION:
            fiche = metriques_classification_alerte(sous_tableau["rul_vraie"], sous_tableau["rul_predite"], horizon=horizon)
            fiche["sous_jeu"] = sous_jeu
            fiche["modele"] = modele
            classification.append(fiche)
        tableau_tranches = erreurs_par_tranche_rul(sous_tableau["rul_vraie"], sous_tableau["rul_predite"])
        for position in range(len(tableau_tranches)):
            fiche = tableau_tranches.iloc[position].to_dict()
            fiche["sous_jeu"] = sous_jeu
            fiche["modele"] = modele
            tranches.append(fiche)

    # --- test apparie, K = 0, contre les modeles actuels (erreur absolue par moteur), si leurs predictions existent ---
    comparaison_actuels = []
    for actuel in ("xgboost_phase3", "lstm"):
        derniers = predictions_actuelles_dernier_cycle(sous_jeu, actuel)
        if derniers is None:
            comparaison_actuels.append({"sous_jeu": sous_jeu, "actuel": actuel, "fait": False,
                                        "raison": "sorties/predictions/ absent (non versionne : lancer scripts/generer_predictions_arbres.py)"})
            continue
        for modele in so.MODELES_SANS_ORIGINE:
            nouveau = brut[(brut["k"] == 0) & (brut["modele"] == modele)].sort_values("moteur")
            fusion = nouveau.merge(derniers[["unit_number", "rul_predite", "rul_vraie"]], left_on="moteur", right_on="unit_number",
                                   suffixes=("", "_actuel"))
            if len(fusion) != len(nouveau) or not np.allclose(fusion["rul_vraie"], fusion["rul_vraie_actuel"]):
                comparaison_actuels.append({"sous_jeu": sous_jeu, "actuel": actuel, "modele": modele, "fait": False,
                                            "raison": "moteurs ou RUL vraies non alignes avec le fichier de predictions"})
                continue
            erreur_nouveau = np.abs(fusion["rul_predite"].to_numpy() - fusion["rul_vraie"].to_numpy())
            erreur_actuel = np.abs(fusion["rul_predite_actuel"].to_numpy() - fusion["rul_vraie"].to_numpy())
            test = comparer_apparie(erreur_nouveau, erreur_actuel)
            test["sous_jeu"] = sous_jeu
            test["actuel"] = actuel
            test["modele"] = modele
            test["fait"] = True
            test["mesure"] = "erreur absolue par moteur, dernier cycle, K = 0 (difference = sans origine - actuel)"
            comparaison_actuels.append(test)

    resultat = {}
    resultat["brut"] = brut
    resultat["resume"] = resume
    resultat["intervalles"] = intervalles
    resultat["classification"] = classification
    resultat["tranches"] = tranches
    resultat["comparaison_actuels"] = comparaison_actuels
    resultat["duree_s"] = float(time.perf_counter() - debut)
    return resultat


# ---------------------------------------------------------------------------------------------------
# Un sous-jeu de bout en bout (etapes A, B, C)
# ---------------------------------------------------------------------------------------------------

def traiter_sous_jeu(sous_jeu, dossier_modeles):
    """
    Etapes A, B et C pour un sous-jeu : choix en validation croisee, validation finale, entrainement, ecriture.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    dossier_modeles : str
        Dossier ou ecrire les artefacts.

    Returns
    -------
    dict
        "fenetre", "familles", "ablation", les cles de `etape_modeles`, plus "y", "groups", "moyenne_y", "mediane_y".
    """
    afficher(f"=== {sous_jeu} ===")
    debut = time.perf_counter()
    contexte = so.preparer_contexte_sans_origine(sous_jeu)
    y = contexte["y"]
    groups = contexte["groups"]
    tableaux = {}
    for fenetre in so.FENETRES_CANDIDATES:
        tableaux[fenetre] = so.calculer_variables(contexte["train"], contexte["capteurs"], fenetre)
    # les plis ne dependent que du nombre de lignes et des moteurs : les memes pour toutes les variantes et tous les modeles
    plis = calculer_plis(tableaux[so.FENETRES_CANDIDATES[0]], y, groups, n_splits=N_PLIS, random_state=GRAINE_PLIS)
    afficher(f"  {len(y)} lignes, {groups.nunique()} moteurs, {len(contexte['capteurs'])} capteurs gardes")

    afficher("  A. choix de W et des familles (validation croisee, XGBoost)")
    debut_choix = time.perf_counter()
    fenetre, familles, ablation = etape_choix(sous_jeu, tableaux, contexte["capteurs"], y, groups, plis)
    duree_choix = time.perf_counter() - debut_choix
    afficher(f"  retenu : {texte_variante(fenetre, familles)} ({duree_choix:.0f} s)")

    afficher("  B et C. validation croisee finale, references, entrainement, ecriture")
    etat = etape_modeles(sous_jeu, contexte, tableaux, fenetre, familles, plis, dossier_modeles)
    etat["fenetre"] = fenetre
    etat["familles"] = familles
    etat["ablation"] = ablation
    etat["duree_choix_s"] = float(duree_choix)
    etat["y"] = y.to_numpy(dtype=float)
    etat["groups"] = groups.to_numpy()
    etat["moyenne_y"] = float(np.mean(y))
    etat["mediane_y"] = float(np.median(y))
    etat["nb_lignes_train"] = int(len(y))
    etat["nb_moteurs_train"] = int(groups.nunique())
    etat["capteurs"] = list(contexte["capteurs"])
    etat["duree_totale_s"] = float(time.perf_counter() - debut)
    return etat


# ---------------------------------------------------------------------------------------------------
# Ecriture des resultats
# ---------------------------------------------------------------------------------------------------

def ecrire_csv(lignes, chemin):
    """
    Ecrit une liste de dictionnaires dans un CSV (colonnes dans l'ordre de leur premiere apparition).

    Parameters
    ----------
    lignes : list de dict
        Les lignes.
    chemin : str
        Le fichier a ecrire ; ".gz" en extension le compresse.
    """
    pd.DataFrame(lignes).to_csv(chemin, index=False)


def pourcentage(valeur):
    """
    Un nombre entre 0 et 1 en pourcentage a une decimale, virgule francaise.

    Parameters
    ----------
    valeur : float ou None
        La part.

    Returns
    -------
    str
        Par exemple "79,0 %", ou "n/a" si la valeur est absente.
    """
    if valeur is None or (isinstance(valeur, float) and np.isnan(valeur)):
        return "n/a"
    return f"{100.0 * valeur:.1f} %".replace(".", ",")


def virgule(valeur, decimales=2):
    """
    Un nombre avec une virgule decimale (lecture francaise).

    Parameters
    ----------
    valeur : float
        Le nombre.
    decimales : int, optionnel
        Nombre de decimales.

    Returns
    -------
    str
        Par exemple "12,34".
    """
    return f"{valeur:.{decimales}f}".replace(".", ",")


def ligne_resume(tableau, sous_jeu, k, modele):
    """
    Trouve la ligne d'un tableau de resume pour un sous-jeu, un K et un modele (None si absente).

    Parameters
    ----------
    tableau : list de dict
        Les lignes de resume du test.
    sous_jeu, k, modele : str, int, str
        La ligne voulue.

    Returns
    -------
    dict ou None
        La ligne, ou None.
    """
    for ligne in tableau:
        if ligne["sous_jeu"] == sous_jeu and ligne["k"] == k and ligne["modele"] == modele:
            return ligne
    return None


def ecrire_readme(chemin, contexte):
    """
    Ecrit le README genere : etape par etape du protocole, ce qui est fait et ce qui ne l'est pas, avec les chiffres.

    Parameters
    ----------
    chemin : str
        Le fichier README.md a ecrire.
    contexte : dict
        Tout ce que le script a mesure (voir `main`).
    """
    etats = contexte["etats"]
    test = contexte["test"]
    verification = contexte["verification"]
    detection = contexte["detection"]
    sous_jeux = contexte["sous_jeux"]
    texte = []
    texte.append("# Estimer la RUL sans connaître le premier vol (modèles « sans origine »)")
    texte.append("")
    texte.append("Fichier GÉNÉRÉ par `scripts/entrainer_sans_origine.py` : ne pas le modifier à la main.")
    texte.append("")
    texte.append("**Règle : le test officiel ne sert jamais à choisir (EX-10).** W et les familles de variables sont choisis en "
                 "validation croisée sur le train ; le test est lu une seule fois, à la fin, avec les modèles finaux déjà écrits.")
    texte.append("")
    mention_code = "."
    if contexte["modifications_locales"]:
        mention_code = " (modifications locales non commitées)."
    texte.append(f"- Date : {contexte['date']} ; code : commit {contexte['commit']}" + mention_code)
    texte.append(f"- Sous-jeux traités : {', '.join(sous_jeux)} ; durée totale : {virgule(contexte['duree_s'], 0)} s "
                 "(machine chargée, pas une référence de vitesse).")
    texte.append("- Fichiers : `sans_origine.json` (tout, en valeurs agrégées), CSV bruts (une ligne par essai, par modèle, par moteur) ; "
                 "modèles dans `models/sans_origine/<SOUS_JEU>__<modele>.joblib`.")
    texte.append(f"- Versions : {contexte['versions']}.")
    texte.append("")
    texte.append("## Méthode")
    texte.append("")
    texte.append("Variables : seulement les W derniers cycles observés, après la préparation du projet (capteurs constants retirés, "
                 "normalisation par régime apprise sur le train, lissage causal sur 5 cycles). Par capteur : dernière valeur lissée "
                 "(toujours), puis moyenne, écart-type, pente (facultatifs). **Aucun numéro de cycle, aucun écart à l'état initial.** "
                 "Invariance (renumérotation, retrait des K premiers cycles) et causalité sont prouvées par `tests/test_sans_origine.py` "
                 "à 1e-9 près. Cible : RUL plafonnée à 125. Modèles : XGBoost et LightGBM, réglages finaux du projet "
                 "(`src/config_modele.py`).")
    texte.append("")
    texte.append("**Règle de choix (écrite avant la mesure).** " + REGLE_DE_DECISION)
    texte.append("")

    # --- etape par etape du protocole ---
    texte.append("## Protocole d'évaluation, étape par étape")
    texte.append("")
    texte.append("| Étape (docs/protocole_evaluation.md) | État | Détail |")
    texte.append("|---|---|---|")
    texte.append("| §1 Cadre : validation croisée par moteur, mêmes plis | Fait, avec un écart à §1.3 | GroupKFold 5 plis, mélange, graine 42 (`calculer_plis` vérifie qu'aucun moteur n'est des deux côtés) ; mêmes plis pour toutes les variantes, tous les modèles et toutes les références. **Écart** : la préparation (K-Means des régimes, normalisation, capteurs retirés) est apprise sur tout le train du sous-jeu AVANT la validation croisée, comme le reste du projet (voir `PROTOCOLE_VALIDATION` de `scripts/generer_predictions_arbres.py`), et non refaite dans chaque pli : la validation est très légèrement optimiste. |")
    texte.append("| §1 Test officiel jamais utilisé pour choisir | Fait | Le test n'est lu qu'à l'étape E, après l'écriture des modèles. |")
    texte.append("| §2 Références | Fait (validation croisée) ; test : sauf Ridge | Moyenne, médiane, constante 125, tirage uniforme (graine 42), Ridge sur les mêmes variables. Au test : les quatre premières seulement (Ridge n'est pas entraîné au-delà de la validation croisée). |")
    texte.append("| §3 Métriques de régression | Partiel | Validation croisée (`cv_resume.csv`, moyenne ± écart-type entre plis) : RMSE, MAE, R², erreur absolue médiane, erreur max, biais, score NASA (somme et moyenne), surestimés de plus de 20 cycles, MAPE (publiée mais peu informative : la RUL vraie vaut 0 au dernier cycle d'un moteur d'entraînement). Entraînement (`diagnostic_sur_sous_apprentissage.csv`) : RMSE, MAE, R² seulement. Test (`test_resume.csv`) : RMSE, MAE, score NASA, surestimés, alertes manquées, fausses alertes, biais ; **pas de R², d'erreur médiane, d'erreur max ni de MSE au test**. |")
    texte.append("| §3 Erreur par tranche de RUL | Fait | Hors pli (`cv_tranches.csv`) et au test à K = 0 (`test_tranches.csv`). |")
    texte.append("| §4 Classification « panne dans N cycles » | Partiel | Méthode 1 (alerte si RUL prédite ≤ N) pour N = 15, 30, 50, hors pli et au test (`cv_classification.csv`, `test_classification.csv`). **Non fait** : classifieur dédié (méthode 2) ; seuil d'alerte choisi sur la validation (on garde le seuil de 30 cycles du projet, hypothèse de travail). |")
    texte.append("| §5 Erreur d'entraînement contre validation | Fait (global) | Modèle entraîné sur tout le train, erreur sur le train contre RMSE de validation croisée (`diagnostic_sur_sous_apprentissage.csv`) ; pas pli par pli. |")
    texte.append("| §5 Courbe de validation, courbe d'apprentissage | **Non fait** | Aucune des deux pour ces modèles. |")
    texte.append("| §6 Optimisation des hyperparamètres | **Non fait** | Réglages finaux du projet repris tels quels (Optuna de Matisse sur FD001, 31 variables « écart à l'état initial » : ce n'est pas le jeu de variables de ces modèles). Non fait dans ce lot (temps de calcul) ; Optuna est pourtant disponible dans l'environnement du projet (`requirements.txt`, `scripts/optimiser_reseaux.py`) : une recherche en validation croisée seulement reste à faire. Limite : les réglages ne sont pas optimaux pour ces variables. |")
    texte.append("| §7 Choix de variables par ablation | Fait | W ∈ {10, 20, 30} puis familles, en validation croisée (`ablation_choix.csv`). **Non essayé** : EWMA, autres lissages que 5 cycles. |")
    texte.append("| §7 Importance des variables après sélection (gain, permutation) | **Non fait** | Seule l'ablation par famille et par W est faite ; aucune importance par variable n'est calculée. |")
    texte.append("| §8 Comparaison significative | Fait | Wilcoxon apparié par moteur en validation croisée pour chaque choix ; au test, test apparié (erreur absolue par moteur, K = 0) contre XGBoost et LSTM actuels si leurs prédictions sont présentes (`test_compare_actuels.csv`). |")
    texte.append("| §9 Figures (prédite contre vraie, résidus, ROC, matrice de confusion) | **Non fait** | Aucune figure n'est produite par ce script ; seuls des tableaux (CSV, README). |")
    texte.append("| Réseau sans origine (LSTM, CNN 1D) | **Non fait** | Coût d'entraînement : limite assumée. Seuls les arbres sont « sans origine ». |")
    texte.append("")

    # --- choix ---
    texte.append("## Choix de W et des familles (validation croisée, XGBoost)")
    texte.append("")
    texte.append("| Sous-jeu | W retenu | Familles retenues | RMSE CV (XGBoost) |")
    texte.append("|---|---|---|---|")
    for sous_jeu in sous_jeux:
        etat = etats[sous_jeu]
        familles = "dernière valeur lissée"
        for famille in etat["familles"]:
            familles = familles + " + " + famille
        rmse_cv = ""
        for ligne in etat["cv"]:
            if ligne["modele"] == "xgboost_sans_origine":
                rmse_cv = f"{virgule(ligne['rmse_cv_moyenne'])} ± {virgule(ligne['rmse_cv_ecart_type'])}"
        texte.append(f"| {sous_jeu} | {etat['fenetre']} | {familles} | {rmse_cv} |")
    texte.append("")
    texte.append("Chaque essai (gain de RMSE, p de Wilcoxon, décision) est dans `ablation_choix.csv`.")
    texte.append("")

    # --- validation croisee ---
    texte.append("## Validation croisée (hors pli) et références")
    texte.append("")
    texte.append("RMSE moyen ± écart-type entre les 5 plis ; score NASA moyen par prédiction ; alertes manquées et fausses alertes sur toutes les prédictions hors pli (seuil 30 cycles). Cible : RUL plafonnée à 125, tous les cycles.")
    texte.append("")
    texte.append("| Sous-jeu | Modèle | RMSE | MAE | R² | Score NASA moyen | Surestimés > 20 (moy. par pli) | Alertes manquées | Fausses alertes |")
    texte.append("|---|---|---|---|---|---|---|---|---|")
    for sous_jeu in sous_jeux:
        for ligne in etats[sous_jeu]["cv"]:
            texte.append(f"| {sous_jeu} | {ligne['modele']} | {virgule(ligne['rmse_cv_moyenne'])} ± {virgule(ligne['rmse_cv_ecart_type'])} | "
                         f"{virgule(ligne['mae_cv_moyenne'])} | {virgule(ligne['r2_cv_moyenne'])} | {virgule(ligne['nasa_moyen_cv_moyenne'], 1)} | "
                         f"{virgule(ligne['surestimes_cv_moyenne'], 0)} | {int(ligne['alertes_manquees_hors_pli'])} | "
                         f"{int(ligne['fausses_alertes_hors_pli'])} |")
    texte.append("")
    texte.append("### Sur ou sous-apprentissage (entraînement contre validation)")
    texte.append("")
    texte.append("| Sous-jeu | Modèle | RMSE entraînement | RMSE validation | Rapport | R² entraînement | R² validation |")
    texte.append("|---|---|---|---|---|---|---|")
    for sous_jeu in sous_jeux:
        for ligne in etats[sous_jeu]["diagnostic"]:
            texte.append(f"| {sous_jeu} | {ligne['modele']} | {virgule(ligne['rmse_entrainement'])} | {virgule(ligne['rmse_validation_moyen'])} | "
                         f"{virgule(ligne['rapport_rmse_validation_sur_entrainement'])} | {virgule(ligne['r2_entrainement'], 3)} | "
                         f"{virgule(ligne['r2_validation_moyen'], 3)} |")
    texte.append("")
    texte.append("Lecture : un rapport proche de 1 = bon ajustement ; nettement au-dessus de 1 (par exemple 1,5 et plus) = écart entre entraînement et validation, signe de variance (sur-apprentissage). Le diagnostic n'est pas fait pli par pli.")
    texte.append("")

    # --- test ---
    if test is None:
        texte.append("## Test officiel")
        texte.append("")
        texte.append("**Non mesuré dans cette exécution** (option `--sans-test`).")
        texte.append("")
    else:
        resume = test["resume"]
        texte.append("## Test officiel (une fois, dernier cycle observé), K premiers cycles retirés")
        texte.append("")
        texte.append("K = nombre de premiers cycles retirés (suivi qui commence en cours de vie) ; les cycles restants sont renumérotés à partir de 1. "
                     f"Pour K > 0, seuls les moteurs qui gardent au moins {CYCLES_MIN_TRONCATURE} cycles sont mesurés, **les mêmes que dans "
                     "`docs/resultats/robustesse/robustesse.json`** (nombre de moteurs vérifié égal). RMSE contre la RUL vraie NON plafonnée du fichier de vérité du test.")
        texte.append("")
        for sous_jeu in sous_jeux:
            texte.append(f"### {sous_jeu} : RMSE au test selon K")
            texte.append("")
            texte.append("| K | Moteurs | XGBoost sans origine | LightGBM sans origine | XGBoost actuel | LightGBM actuel | Ensemble LSTM actuel |")
            texte.append("|---|---|---|---|---|---|---|")
            for k in TRONCATURES:
                xgb = ligne_resume(resume, sous_jeu, k, "xgboost_sans_origine")
                lgb = ligne_resume(resume, sous_jeu, k, "lightgbm_sans_origine")
                if xgb is None:
                    continue
                cellules = []
                for modele in MODELES_ACTUELS:
                    ligne = ligne_resume(resume, sous_jeu, k, modele)
                    if ligne is None:
                        cellules.append("n/a")
                    else:
                        cellules.append(virgule(ligne["rmse"]))
                texte.append(f"| {k} | {xgb['n']} | {virgule(xgb['rmse'])} | {virgule(lgb['rmse'])} | {cellules[0]} | {cellules[1]} | {cellules[2]} |")
            texte.append("")
        texte.append("**Lecture.** Les RMSE d'une même colonne ne se comparent pas d'un K à l'autre : plus K est grand, moins il reste de moteurs (les plus longs), "
                     "et ces moteurs sont plus faciles. La comparaison honnête est « à moteurs constants » : la colonne `rmse_k0_memes_moteurs` de `test_resume.csv` "
                     "donne, pour chaque K, le RMSE du MÊME modèle à K = 0 sur les mêmes moteurs. Écart maximal entre les deux (tous sous-jeux, tous modèles de la famille), "
                     "calculé à partir de `test_resume.csv` :")
        texte.append("")
        texte.append("")
        texte.append("| K | Écart max, sans origine (cycles) | Écart max, modèles actuels (cycles) |")
        texte.append("|---|---|---|")
        for k in TRONCATURES:
            if k == 0:
                continue
            ecart_nouveau = 0.0
            ecart_actuel = 0.0
            for ligne in resume:
                if ligne["k"] != k:
                    continue
                ecart = abs(float(ligne["rmse"]) - float(ligne["rmse_k0_memes_moteurs"]))
                if ligne["famille"] == "sans_origine":
                    ecart_nouveau = max(ecart_nouveau, ecart)
                if ligne["famille"] == "actuel":
                    ecart_actuel = max(ecart_actuel, ecart)
            texte.append(f"| {k} | {virgule(ecart_nouveau, 3)} | {virgule(ecart_actuel, 2)} |")
        texte.append("")
        texte.append("### Ce que le sans origine perd à K = 0 (dernier cycle, tous les moteurs)")
        texte.append("")
        texte.append("| Sous-jeu | XGBoost sans origine | XGBoost actuel | Écart | Score NASA sans origine | Score NASA actuel |")
        texte.append("|---|---|---|---|---|---|")
        for sous_jeu in sous_jeux:
            nouveau = ligne_resume(resume, sous_jeu, 0, "xgboost_sans_origine")
            actuel = ligne_resume(resume, sous_jeu, 0, "xgboost_phase3")
            if actuel is None:
                texte.append(f"| {sous_jeu} | {virgule(nouveau['rmse'])} | n/a | n/a | {virgule(nouveau['score_nasa'], 1)} | n/a |")
            else:
                texte.append(f"| {sous_jeu} | {virgule(nouveau['rmse'])} | {virgule(actuel['rmse'])} | {nouveau['rmse'] - actuel['rmse']:+.2f} | "
                             f"{virgule(nouveau['score_nasa'], 1)} | {virgule(actuel['score_nasa'], 1)} |")
        texte.append("")
        texte.append("### Test apparié, K = 0 (erreur absolue par moteur, Wilcoxon)")
        texte.append("")
        faits = 0
        for fiche in test["comparaison_actuels"]:
            if fiche["fait"]:
                faits = faits + 1
                texte.append(f"- {fiche['sous_jeu']} : {fiche['modele']} contre {fiche['actuel']} : différence moyenne {fiche['difference_moyenne']:+.2f} cycle, "
                             f"p (Wilcoxon) = {fiche['p_valeur_wilcoxon']:.3g}.")
        if faits == 0:
            texte.append("- Non fait : `sorties/predictions/` absent (non versionné), donc pas de prédictions par moteur des modèles actuels.")
        texte.append("")
        texte.append("### Intervalle (quantile à 90 % des erreurs hors pli, par tranche de RUL prédite), couverture mesurée au test")
        texte.append("")
        texte.append("| Sous-jeu | K | Modèle | Couverture | Largeur moyenne | Couverture si RUL vraie ≤ 125 | Couverture si RUL vraie > 125 |")
        texte.append("|---|---|---|---|---|---|---|")
        for fiche in test["intervalles"]:
            if fiche["k"] not in (0, 100):
                continue
            texte.append(f"| {fiche['sous_jeu']} | {fiche['k']} | {fiche['modele']} | {pourcentage(fiche['couverture'])} | "
                         f"{virgule(fiche['largeur_moyenne'], 1)} | {pourcentage(fiche['couverture_rul_au_plus_125'])} (n = {fiche['nb_rul_au_plus_125']}) | "
                         f"{pourcentage(fiche['couverture_rul_au_dessus_125'])} (n = {fiche['nb_rul_au_dessus_125']}) |")
        texte.append("")
        texte.append("Visée : 90 %. La couverture au test est publiée telle quelle, rien n'a été réglé dessus ; la sous-couverture est attendue pour les moteurs dont la vraie RUL dépasse 125 (la cible d'entraînement est plafonnée).")
        texte.append("")

    # --- verification du choix automatique ---
    texte.append("## Choix automatique du sous-jeu : vérification sans toucher au test")
    texte.append("")
    texte.append("Règle (`src.sans_origine.detecter_sous_jeu`) : chaque ligne est rangée dans le régime de vol le plus proche (six centres appris par la préparation du projet sur FD004) ; au moins 2 régimes visités : **FD004** (six régimes, deux modes de panne) ; un seul régime et au moins 10 cycles : **FD003** (un régime, deux modes de panne) ; un seul régime et moins de 10 cycles, ou plus de 10 % de lignes loin de tout régime connu : **ambigu**, FD004 proposé (le plus général).")
    texte.append("")
    if len(verification) == 0:
        texte.append("Vérification des modèles non faite dans cette exécution (FD001 et FD003, ou FD002 et FD004, pas tous traités).")
    else:
        texte.append("Modèle de FD003 sur les moteurs d'ENTRAÎNEMENT de FD001 (jamais vus), de FD004 sur ceux de FD002 (les deux choix automatiques), puis le repli « ambigu » : modèle de FD004 sur les moteurs de FD001 et de FD003 (un seul régime). Référence : le modèle du sous-jeu lui-même en validation croisée (hors pli). Toutes les lignes (tous les cycles), cible plafonnée à 125. La colonne « Prédictions » dit d'où viennent les prédictions (`modele_de_X_sur_Y` : le modèle de X appliqué aux moteurs de Y ; `modele_de_Y_hors_pli` : la référence) :")
        texte.append("")
        texte.append("| Moteurs | Modèle | Prédictions | RMSE | MAE | Score NASA | Surestimés > 20 | RMSE si RUL ≤ 30 |")
        texte.append("|---|---|---|---|---|---|---|---|")
        for ligne in verification:
            if ligne["modele"] == "coherence":
                continue
            texte.append(f"| {ligne['cible']} | {ligne['modele']} | {ligne['predictions']} | {virgule(ligne['rmse'])} | {virgule(ligne['mae'])} | "
                         f"{virgule(ligne['score_nasa'], 0)} | {ligne['nb_surestimes']} | {virgule(ligne['rmse_rul_vraie_au_plus_30'])} |")
    texte.append("")
    texte.append("### Détection du sous-jeu sur les moteurs d'entraînement, selon le nombre de premiers cycles vus")
    texte.append("")
    texte.append("| Sous-jeu réel | Réponse attendue | Cycles vus | Moteurs | Bonne réponse | Ambigus | Fausses (non ambiguës) |")
    texte.append("|---|---|---|---|---|---|---|")
    for ligne in detection:
        texte.append(f"| {ligne['sous_jeu_reel']} | {ligne['sous_jeu_attendu']} | {ligne['cycles_vus']} | {ligne['nb_moteurs']} | "
                     f"{ligne['bonne_reponse']} | {ligne['ambigus']} | {ligne['fausses_non_ambigues']} |")
    texte.append("")
    texte.append("**Limites de la règle.** (1) Moins de 10 cycles : impossible de compter les régimes, la détection est ambiguë et FD004 est proposé. "
                 "(2) Elle ne voit que les réglages de vol : le mode de panne (HPC ou ventilateur) n'est pas détectable, donc FD001 et FD002 (un seul mode de panne) ne sont jamais proposés, au profit de FD003 et FD004 qui contiennent les deux modes. "
                 "(3) Un moteur de FD002 ou FD004 qui n'a visité qu'un régime sur plus de 10 cycles serait pris pour FD003 : la probabilité est négligeable avec des régimes tirés au hasard (6 × (1/6)^10), mais non nulle si un moteur reste longtemps dans un régime. "
                 "(4) Les centres viennent de FD004 : des réglages d'un autre appareil sortent des six régimes (lignes « inconnues »). "
                 "(5) La vérification porte sur les moteurs d'entraînement (cible plafonnée à 125, tous les cycles), pas sur le test officiel. "
                 "(6) La comparaison n'est pas tout à fait équitable : le modèle de FD003 (ou de FD004) est entraîné sur tous les moteurs de son train (100 pour FD003), alors que la référence « modèle du sous-jeu hors pli » l'est sur environ 80 % des moteurs du sien : le coût du choix automatique est donc légèrement SOUS-estimé.")
    texte.append("")

    # --- fichiers ---
    texte.append("## Fichiers des modèles")
    texte.append("")
    texte.append("| Fichier | Taille |")
    texte.append("|---|---|")
    for sous_jeu in sous_jeux:
        for fichier in etats[sous_jeu]["fichiers"]:
            texte.append(f"| `{fichier['chemin']}` | {virgule(fichier['taille_octets'] / 1e6, 2)} Mo |")
    texte.append("")
    texte.append("## Limites et ce qui n'est pas fait")
    texte.append("")
    texte.append("- Un suivi de moins de W + 4 cycles donne des fenêtres incomplètes ; `predire_sans_origine` l'écrit dans `avertissements`. À l'entraînement les fenêtres incomplètes n'existent qu'en début de vie : un moteur déjà usé observé depuis 3 cycles est hors de ce que le modèle a vu. Le test à K > 0 ne couvre que les suivis d'au moins 30 cycles.")
    texte.append("- Aucun réseau (LSTM, CNN 1D) sans origine ; pas d'optimisation d'hyperparamètres ; pas de courbe d'apprentissage ni de validation ; pas de classifieur d'alerte dédié.")
    texte.append("- W = 30, le plus grand candidat, est retenu dans les sous-jeux où l'ablation le préfère : un W plus grand n'a pas été essayé (la grille s'arrêtait à 30), le gain pourrait continuer.")
    texte.append("- À K = 0 le sans origine perd face aux modèles actuels (voir le tableau « Ce que le sans origine perd ») : c'est le prix de ne pas connaître l'état neuf. La couverture de l'intervalle au test est inférieure à 90 % dans plusieurs sous-jeux (surtout quand la vraie RUL dépasse 125).")
    texte.append("- Le choix de W et des familles est fait avec XGBoost seul puis appliqué à LightGBM ; il est fait sous-jeu par sous-jeu, une seule fois, W avant les familles.")
    texte.append("- Les modèles XGBoost peuvent donner des chiffres légèrement différents selon la machine et le nombre de coeurs (sous-échantillonnage ; voir le commentaire de `configuration_version_retenue` dans `scripts/generer_predictions_arbres.py`).")
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write("\n".join(texte) + "\n")


# ---------------------------------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------------------------------

def main(argv=None):
    """
    Lance tout le protocole et ecrit les modeles et les resultats.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Arguments de la ligne de commande (None : sys.argv).

    Returns
    -------
    int
        0 si tout s'est bien passe.
    """
    parseur = argparse.ArgumentParser(description="Entraine et evalue les modeles sans origine (RUL sans le premier vol).")
    parseur.add_argument("--sous-jeux", nargs="+", default=list(SOUS_JEUX), choices=list(SOUS_JEUX), help="sous-jeux a traiter (defaut : les quatre)")
    parseur.add_argument("--dossier-sortie", default=DOSSIER_SORTIE_DEFAUT, help="dossier des resultats (JSON, CSV, README)")
    parseur.add_argument("--dossier-modeles", default=DOSSIER_MODELES_DEFAUT, help="dossier des artefacts .joblib")
    parseur.add_argument("--sans-test", action="store_true", help="s'arrete avant le test officiel")
    arguments = parseur.parse_args(argv)

    debut = time.perf_counter()
    os.makedirs(arguments.dossier_sortie, exist_ok=True)
    sous_jeux = list(arguments.sous_jeux)

    # --- etapes A, B, C par sous-jeu ---
    etats = {}
    for sous_jeu in sous_jeux:
        etats[sous_jeu] = traiter_sous_jeu(sous_jeu, arguments.dossier_modeles)

    # --- etape D : verification du choix automatique (train seulement) ---
    afficher("=== D. choix automatique du sous-jeu ===")
    verification = etape_verification_choix(etats, arguments.dossier_modeles)
    detection = etape_detection()

    # --- etape E : test officiel, une seule fois ---
    test = None
    if not arguments.sans_test:
        afficher("=== E. test officiel ===")
        robustesse_json = lire_robustesse()
        if robustesse_json is None:
            afficher("  robustesse.json absent : la comparaison aux modeles actuels sera sautee")
        test = {"resume": [], "intervalles": [], "classification": [], "tranches": [], "comparaison_actuels": [], "brut": []}
        for sous_jeu in sous_jeux:
            afficher(f"  {sous_jeu}")
            mesure = etape_test(sous_jeu, arguments.dossier_modeles, etats[sous_jeu], robustesse_json)
            test["resume"] = test["resume"] + mesure["resume"]
            test["intervalles"] = test["intervalles"] + mesure["intervalles"]
            test["classification"] = test["classification"] + mesure["classification"]
            test["tranches"] = test["tranches"] + mesure["tranches"]
            test["comparaison_actuels"] = test["comparaison_actuels"] + mesure["comparaison_actuels"]
            test["brut"].append(mesure["brut"])
            ligne = ligne_resume(mesure["resume"], sous_jeu, 0, "xgboost_sans_origine")
            afficher(f"    K=0 : RMSE XGBoost sans origine {ligne['rmse']:.2f}, score NASA {ligne['score_nasa']:.1f} ({mesure['duree_s']:.0f} s)")

    # --- ecriture ---
    duree = time.perf_counter() - debut
    sortie = arguments.dossier_sortie
    ablation = []
    cv = []
    tranches = []
    classification = []
    diagnostic = []
    fichiers = []
    for sous_jeu in sous_jeux:
        ablation = ablation + etats[sous_jeu]["ablation"]
        cv = cv + etats[sous_jeu]["cv"]
        tranches = tranches + etats[sous_jeu]["tranches"]
        classification = classification + etats[sous_jeu]["classification"]
        diagnostic = diagnostic + etats[sous_jeu]["diagnostic"]
        fichiers = fichiers + etats[sous_jeu]["fichiers"]
    ecrire_csv(ablation, os.path.join(sortie, "ablation_choix.csv"))
    ecrire_csv(cv, os.path.join(sortie, "cv_resume.csv"))
    ecrire_csv(tranches, os.path.join(sortie, "cv_tranches.csv"))
    ecrire_csv(classification, os.path.join(sortie, "cv_classification.csv"))
    ecrire_csv(diagnostic, os.path.join(sortie, "diagnostic_sur_sous_apprentissage.csv"))
    ecrire_csv(verification, os.path.join(sortie, "verification_choix_sous_jeu.csv"))
    ecrire_csv(detection, os.path.join(sortie, "detection_sous_jeu.csv"))
    if test is not None:
        ecrire_csv(test["resume"], os.path.join(sortie, "test_resume.csv"))
        ecrire_csv(test["intervalles"], os.path.join(sortie, "test_intervalles.csv"))
        ecrire_csv(test["classification"], os.path.join(sortie, "test_classification.csv"))
        ecrire_csv(test["tranches"], os.path.join(sortie, "test_tranches.csv"))
        ecrire_csv(test["comparaison_actuels"], os.path.join(sortie, "test_compare_actuels.csv"))
        pd.concat(test["brut"], ignore_index=True).to_csv(os.path.join(sortie, "test_brut.csv.gz"), index=False)

    commit = lire_git(["rev-parse", "--short", "HEAD"])
    modifications = lire_git(["status", "--porcelain"]) != ""
    contexte = {}
    contexte["date"] = datetime.date.today().isoformat()
    contexte["commit"] = commit
    contexte["modifications_locales"] = modifications
    contexte["versions"] = inf.lire_versions()
    contexte["duree_s"] = duree
    contexte["sous_jeux"] = sous_jeux
    contexte["etats"] = etats
    contexte["test"] = test
    contexte["verification"] = verification
    contexte["detection"] = detection

    resume_json = {}
    resume_json["date"] = contexte["date"]
    resume_json["commit"] = commit
    resume_json["modifications_locales"] = modifications
    resume_json["versions"] = contexte["versions"]
    resume_json["duree_s"] = duree
    resume_json["regle_de_decision"] = REGLE_DE_DECISION
    resume_json["seuil_baisse_rmse_cv"] = SEUIL_BAISSE_RMSE_CV
    resume_json["seuil_p_valeur"] = SEUIL_P_VALEUR
    resume_json["troncatures"] = list(TRONCATURES)
    resume_json["cycles_min_troncature"] = CYCLES_MIN_TRONCATURE
    resume_json["seuil_alerte"] = SEUIL_ALERTE_DEFAUT
    resume_json["sous_jeux"] = sous_jeux
    par_sous_jeu = {}
    for sous_jeu in sous_jeux:
        fiche = {}
        fiche["fenetre"] = etats[sous_jeu]["fenetre"]
        fiche["familles"] = etats[sous_jeu]["familles"]
        fiche["nb_lignes_train"] = etats[sous_jeu]["nb_lignes_train"]
        fiche["nb_moteurs_train"] = etats[sous_jeu]["nb_moteurs_train"]
        fiche["capteurs"] = etats[sous_jeu]["capteurs"]
        fiche["intervalles"] = etats[sous_jeu]["intervalles"]
        fiche["duree_choix_s"] = etats[sous_jeu]["duree_choix_s"]
        fiche["duree_totale_s"] = etats[sous_jeu]["duree_totale_s"]
        par_sous_jeu[sous_jeu] = fiche
    resume_json["par_sous_jeu"] = par_sous_jeu
    resume_json["cv"] = cv
    resume_json["diagnostic"] = diagnostic
    resume_json["verification_choix_sous_jeu"] = verification
    resume_json["detection_sous_jeu"] = detection
    resume_json["fichiers_modeles"] = fichiers
    if test is not None:
        resume_json["test"] = {"resume": test["resume"], "intervalles": test["intervalles"], "classification": test["classification"],
                               "tranches": test["tranches"], "comparaison_actuels": test["comparaison_actuels"]}
    with open(os.path.join(sortie, "sans_origine.json"), "w", encoding="utf-8") as fichier:
        json.dump(convertir_en_types_python(resume_json), fichier, ensure_ascii=False, indent=1)
    ecrire_readme(os.path.join(sortie, "README.md"), contexte)
    afficher(f"Termine en {duree:.0f} s. Resultats : {sortie} ; modeles : {arguments.dossier_modeles}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
