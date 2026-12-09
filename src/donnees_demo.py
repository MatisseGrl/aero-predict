"""
Couche d'acces aux donnees de l'application de demo (app/tableau_de_bord.py), sans Streamlit ni Plotly.

Pourquoi ce module existe : l'application ne doit contenir que de l'affichage. Ce qui lit un fichier ou
recalcule une metrique est ici, dans des fonctions simples :

- fichiers de predictions precalcules (page "Comparer les modeles") : contrat `src/contrat_predictions.py` ;
- encadre « LSTM : 1 reseau ou 5 ? » (meme page) : resultats de test du notebook 04h, graine par graine
  (docs/resultats/04h/04h*_test.json) ;
- decision d'alerte (page "Tester un moteur") : `classer_alerte` de `src/alertes.py`, libelles affiches ici ;
- signatures de fichiers : cles de cache de l'application (un fichier reecrit est relu automatiquement).

L'inference en direct elle-meme est dans `src/inference.py`. Aucun chiffre affiche par l'application n'est
ecrit en dur : ils sont lus dans les fichiers ou recalcules par ces fonctions.
"""

import inspect
import json
import os

import pandas as pd

from src.alertes import STATUT_ALERTE_CORRECTE, STATUT_ALERTE_MANQUEE, STATUT_FAUSSE_ALERTE, STATUT_RIEN_A_SIGNALER
from src.contrat_predictions import (
    MODELES_CONNUS,
    SOUS_JEUX,
    dossier_par_defaut,
    lire_metadonnees,
    lire_predictions,
    lister_predictions,
    metriques_dernier_cycle,
    verifier_coherence,
)
from src.config_modele import RACINE_DEPOT
from src.sous_jeux import DESCRIPTION_SOUS_JEUX

# ---------------------------------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------------------------------

# les modeles affiches par l'application, dans l'ordre d'affichage : tous les modeles du contrat
# (src/contrat_predictions.py), dans le meme ordre ; un fichier d'un autre modele serait ignore
MODELES_AFFICHES = []
for _cle_modele in MODELES_CONNUS:
    MODELES_AFFICHES.append(_cle_modele)

# libelles affiches a l'ecran (avec accents) pour chaque statut de src/alertes.py
LIBELLES_STATUTS = {
    STATUT_ALERTE_MANQUEE: "ALERTE MANQUÉE",
    STATUT_ALERTE_CORRECTE: "Alerte correcte",
    STATUT_FAUSSE_ALERTE: "Fausse alerte",
    STATUT_RIEN_A_SIGNALER: "Rien à signaler",
}

# explication courte de chaque statut (info-bulle des badges)
EXPLICATIONS_STATUTS = {
    STATUT_ALERTE_MANQUEE: "Moteur proche de la panne, pas d'alerte : le cas dangereux.",
    STATUT_ALERTE_CORRECTE: "Moteur proche de la panne, alerte émise.",
    STATUT_FAUSSE_ALERTE: "Alerte alors que le moteur a de la marge : maintenance trop tôt, sans risque.",
    STATUT_RIEN_A_SIGNALER: "Moteur avec de la marge, pas d'alerte.",
}

# colonnes du tableau de comparaison, dans l'ordre d'affichage (cle de metriques_test -> cle du tableau)
METRIQUES_COMPAREES = ["rmse", "score_nasa", "nb_surestimes", "alertes_manquees"]

# Encadre « LSTM : 1 reseau ou 5 ? » : resultats de test du calcul de nuit du notebook 04h (copie versionnee),
# un fichier par sous-jeu : docs/resultats/04h/04h_test.json (FD001), 04h_fd00X_test.json (les autres)
DOSSIER_RESULTATS_04H = os.path.join(RACINE_DEPOT, "docs", "resultats", "04h")
# dans "metriques_test" de ces fichiers : "lstm_g<graine>" = un LSTM seul, "lstm_5_graines" = moyenne des 5
PREFIXE_LSTM_SEUL = "lstm_g"
CLE_MOYENNE_LSTM = "lstm_5_graines"
# metriques montrees dans l'encadre, dans l'ordre d'affichage
METRIQUES_LSTM_GRAINES = ["rmse", "score_nasa", "alertes_manquees"]


# ---------------------------------------------------------------------------------------------------
# Emplacements et signatures de fichiers (pour que le cache de l'application voie les nouveaux fichiers)
# ---------------------------------------------------------------------------------------------------

def dossier_predictions():
    """
    Renvoie le dossier des fichiers de predictions utilise par l'application.

    C'est celui du contrat (`dossier_par_defaut`) : <racine>/sorties/predictions, ou le dossier donne
    par la variable d'environnement AERO_PREDICT_DOSSIER_PREDICTIONS si elle est definie.

    Returns
    -------
    str
        Le chemin absolu du dossier.
    """
    return dossier_par_defaut()


def signature_fichier(chemin):
    """
    Resume l'etat d'un fichier en un petit tuple (chemin, date de modification, taille).

    Sert de cle de cache : si le fichier est reecrit (nouvelle date ou nouvelle taille), la cle change
    et l'application relit le fichier au lieu de garder l'ancienne version en memoire.

    Parameters
    ----------
    chemin : str
        Le fichier.

    Returns
    -------
    tuple
        (chemin, date de modification en nanosecondes, taille en octets), ou (chemin, None, None)
        si le fichier n'existe pas.
    """
    if not os.path.isfile(chemin):
        return (chemin, None, None)
    informations = os.stat(chemin)
    return (chemin, informations.st_mtime_ns, informations.st_size)


def signature_dossier(dossier):
    """
    Resume l'etat de tous les fichiers d'un dossier (nom, date, taille), trie par nom.

    Parameters
    ----------
    dossier : str
        Le dossier (par exemple celui des predictions).

    Returns
    -------
    tuple
        Un tuple de signatures de fichiers ; vide si le dossier n'existe pas.
    """
    if not os.path.isdir(dossier):
        return tuple()
    signatures = []
    for nom in sorted(os.listdir(dossier)):  # tri : meme ordre a chaque appel
        chemin = os.path.join(dossier, nom)
        if os.path.isfile(chemin):
            signatures.append(signature_fichier(chemin))
    return tuple(signatures)


# ---------------------------------------------------------------------------------------------------
# Inventaire des fichiers de predictions
# ---------------------------------------------------------------------------------------------------

def inventaire_predictions(dossier=None):
    """
    Liste les couples (sous-jeu, modele) dont les fichiers de predictions sont presents et valides.

    Parameters
    ----------
    dossier : str ou None, optionnel
        Dossier des predictions ; None pour le dossier par defaut.

    Returns
    -------
    pandas.DataFrame
        Le resultat de `lister_predictions` (colonnes sous_jeu, modele, nom_affiche, famille,
        chemin_predictions, chemin_metadonnees), vide si aucun fichier. TOUS les modeles du contrat.
    """
    return lister_predictions(dossier)


def sous_jeux_disponibles(inventaire):
    """
    Renvoie les sous-jeux qui ont au moins un fichier d'un modele affiche, dans l'ordre de SOUS_JEUX.

    Parameters
    ----------
    inventaire : pandas.DataFrame
        Le resultat de `inventaire_predictions`.

    Returns
    -------
    list de str
        Par exemple ["FD001", "FD003"].
    """
    presents = []
    for sous_jeu in SOUS_JEUX:  # ordre officiel FD001 -> FD004
        if len(modeles_disponibles(inventaire, sous_jeu)) > 0:
            presents.append(sous_jeu)
    return presents


def modeles_disponibles(inventaire, sous_jeu):
    """
    Renvoie les modeles AFFICHES (MODELES_AFFICHES) qui ont un fichier pour ce sous-jeu, dans cet ordre.

    Parameters
    ----------
    inventaire : pandas.DataFrame
        Le resultat de `inventaire_predictions`.
    sous_jeu : str
        Le sous-jeu (ex. "FD001").

    Returns
    -------
    list de str
        Les cles de modeles (ex. ["xgboost_phase3", "lstm"]) ; les autres modeles du contrat sont ignores.
    """
    lignes = inventaire[inventaire["sous_jeu"] == sous_jeu]
    valeurs = lignes["modele"].tolist()
    presents = []
    for modele in MODELES_AFFICHES:  # filtre explicite ET ordre d'affichage
        if modele in valeurs:
            presents.append(modele)
    return presents


def nom_modele(modele):
    """
    Donne le nom lisible d'un modele (ex. "xgboost_phase3" -> "XGBoost").

    Parameters
    ----------
    modele : str
        La cle du modele.

    Returns
    -------
    str
        Le nom affiche du contrat, ou la cle elle-meme si elle est inconnue.
    """
    return MODELES_CONNUS.get(modele, modele)


def description_sous_jeu(sous_jeu):
    """
    Une ligne de description d'un sous-jeu : regimes de vol, modes de panne, moteurs (src/sous_jeux.py).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    str
        Par exemple "FD001 — 1 régime de vol, 1 mode de panne (HPC), 100 moteurs test".
    """
    description = DESCRIPTION_SOUS_JEUX[sous_jeu]
    nb_regimes = int(description["nb_regimes"])
    modes = []
    for mode in description["modes_de_panne"]:
        modes.append(mode.replace(" Degradation", ""))  # "HPC Degradation" -> "HPC"
    texte_regimes = f"{nb_regimes} régime de vol"
    if nb_regimes > 1:
        texte_regimes = f"{nb_regimes} régimes de vol"
    texte_modes = f"{len(modes)} mode de panne"
    if len(modes) > 1:
        texte_modes = f"{len(modes)} modes de panne"
    return (f"{sous_jeu} — {texte_regimes}, {texte_modes} ({', '.join(modes)}), "
            f"{description['nb_moteurs_test']} moteurs test")


# ---------------------------------------------------------------------------------------------------
# Comparaison des modeles d'un sous-jeu (metriques de test au dernier cycle)
# ---------------------------------------------------------------------------------------------------

def seuils_metriques():
    """
    Lit les seuils utilises par les metriques de test (valeurs par defaut de `metriques_dernier_cycle`).

    Returns
    -------
    dict
        "seuil_surestimation" et "seuil_alerte" (cycles), lus dans le code du contrat (rien n'est recopie).
    """
    parametres = inspect.signature(metriques_dernier_cycle).parameters
    seuils = {}
    seuils["seuil_surestimation"] = parametres["seuil_surestimation"].default
    seuils["seuil_alerte"] = parametres["seuil_alerte"].default
    return seuils


def tableau_comparaison_sous_jeu(inventaire, sous_jeu, dossier=None):
    """
    Une ligne par modele affiche du sous-jeu : RMSE, score NASA, surestimes, alertes manquees (test).

    Les metriques sont celles des metadonnees (calculees au dernier cycle observe de chaque moteur test,
    voir le contrat) ; `controle_coherent` dit si elles se recalculent a l'identique depuis le fichier.

    Parameters
    ----------
    inventaire : pandas.DataFrame
        Le resultat de `inventaire_predictions`.
    sous_jeu : str
        Le sous-jeu.
    dossier : str ou None, optionnel
        Dossier des predictions ; None pour le dossier par defaut.

    Returns
    -------
    pandas.DataFrame
        Colonnes : modele, nom_affiche, nb_moteurs, rmse, score_nasa, nb_surestimes, alertes_manquees,
        controle_coherent. Vide si aucun fichier.
    """
    colonnes = ["modele", "nom_affiche", "nb_moteurs"]
    for metrique in METRIQUES_COMPAREES:
        colonnes.append(metrique)
    colonnes.append("controle_coherent")

    lignes = []
    for modele in modeles_disponibles(inventaire, sous_jeu):
        df, meta = lire_predictions(sous_jeu, modele, dossier)
        metriques = meta["metriques_test"]
        ligne = {}
        ligne["modele"] = modele
        ligne["nom_affiche"] = meta["nom_affiche"]
        ligne["nb_moteurs"] = int(df["unit_number"].nunique())
        for metrique in METRIQUES_COMPAREES:
            ligne[metrique] = float(metriques[metrique])
        ligne["controle_coherent"] = controler_coherence(df, meta)["coherent"]
        lignes.append(ligne)
    return pd.DataFrame(lignes, columns=colonnes)


def controler_coherence(df, metadonnees):
    """
    Recalcule les metriques de test depuis le fichier et les compare aux metadonnees.

    Parameters
    ----------
    df : pandas.DataFrame
        Le fichier de predictions.
    metadonnees : dict
        Ses metadonnees.

    Returns
    -------
    dict
        - "tableau" : pandas.DataFrame de `verifier_coherence` (metrique, metadonnees, recalculee,
          ecart, coherent) ;
        - "coherent" : bool, Vrai si toutes les metriques concordent ;
        - "ecart_max" : float, le plus grand ecart absolu constate ;
        - "nb_metriques" : int.
    """
    tableau = verifier_coherence(df, metadonnees)
    ecart_max = 0.0
    for valeur in tableau["ecart"].tolist():
        if abs(float(valeur)) > ecart_max:
            ecart_max = abs(float(valeur))
    resultat = {}
    resultat["tableau"] = tableau
    resultat["coherent"] = bool(tableau["coherent"].all())
    resultat["ecart_max"] = ecart_max
    resultat["nb_metriques"] = int(len(tableau))
    return resultat


# ---------------------------------------------------------------------------------------------------
# Encadre « LSTM : 1 reseau ou 5 ? » (graines du notebook 04h, prises seules, et leur moyenne)
# ---------------------------------------------------------------------------------------------------

def chemin_resultats_test_04h(sous_jeu):
    """
    Chemin du fichier de resultats de test du notebook 04h pour un sous-jeu (copie versionnee dans docs/).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    str
        docs/resultats/04h/04h_test.json pour FD001, docs/resultats/04h/04h_fd00X_test.json pour les autres.
    """
    if sous_jeu == "FD001":
        nom = "04h_test.json"  # FD001 : fichier sans numero de sous-jeu (le premier calcul de nuit)
    else:
        nom = "04h_" + sous_jeu.lower() + "_test.json"  # ex. "04h_fd004_test.json"
    return os.path.join(DOSSIER_RESULTATS_04H, nom)


def graines_lstm_seul_demo(sous_jeu, dossier=None):
    """
    Graines du LSTM seul de la demo ("lstm_1_reseau"), lues dans les metadonnees de son fichier de predictions.

    On les lit dans le fichier (cle "graines", ecrite par scripts/publier_reseaux_04h.py) plutot que de les
    recopier ici : ce module n'importe pas src/inference.py (qui charge PyTorch).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    dossier : str ou None, optionnel
        Dossier des predictions ; None pour le dossier par defaut.

    Returns
    -------
    list de int
        Les graines (ex. [42]) ; vide si le fichier est absent ou illisible.
    """
    try:
        meta = lire_metadonnees(sous_jeu, "lstm_1_reseau", dossier)
    except (FileNotFoundError, ValueError):
        return []  # pas de LSTM seul publie pour ce sous-jeu : aucune graine a mettre en evidence
    graines = []
    for graine in meta.get("graines", []):
        graines.append(int(graine))
    return graines


def tableau_lstm_par_graine(sous_jeu, dossier=None):
    """
    Une ligne par LSTM seul (une graine) et une ligne pour la moyenne des 5 : metriques de test du notebook 04h.

    Les chiffres sont LUS dans docs/resultats/04h/04h*_test.json (cle "metriques_test", calcul de nuit du 04h,
    au dernier cycle de chaque moteur test), jamais ecrits ici. Les graines sont celles presentes dans le
    fichier (cles "lstm_g<graine>"), triees.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    dossier : str ou None, optionnel
        Dossier des predictions (pour savoir quelle graine est le LSTM seul de la demo) ; None : par defaut.

    Returns
    -------
    pandas.DataFrame
        Colonnes : cle ("lstm_g42"..., "lstm_5_graines"), libelle ("graine 42"..., "moyenne des 5"), graine
        (int, ou None pour la moyenne), est_moyenne (bool), dans_la_demo (nom du modele de la demo
        correspondant, ou ""), rmse, score_nasa, alertes_manquees. Les graines d'abord, la moyenne en
        dernier. Vide (avec ces colonnes) si le fichier n'existe pas.
    """
    colonnes = ["cle", "libelle", "graine", "est_moyenne", "dans_la_demo"]
    for metrique in METRIQUES_LSTM_GRAINES:
        colonnes.append(metrique)

    chemin = chemin_resultats_test_04h(sous_jeu)
    if not os.path.isfile(chemin):
        return pd.DataFrame([], columns=colonnes)  # pas de resultat du 04h pour ce sous-jeu
    with open(chemin, encoding="utf-8") as fichier:
        metriques_test = json.load(fichier)["metriques_test"]

    # les graines presentes dans le fichier : cles "lstm_g<nombre>", triees par graine
    graines = []
    for cle in metriques_test:
        if cle.startswith(PREFIXE_LSTM_SEUL):
            suffixe = cle[len(PREFIXE_LSTM_SEUL):]  # "42"
            if suffixe.isdigit():
                graines.append(int(suffixe))
    graines.sort()

    # quelle graine est le LSTM seul de la demo (lu dans ses metadonnees ; [] si non publie)
    graines_demo = graines_lstm_seul_demo(sous_jeu, dossier)

    lignes = []
    # une ligne par graine, prise seule
    for graine in graines:
        cle = PREFIXE_LSTM_SEUL + str(graine)
        ligne = {}
        ligne["cle"] = cle
        ligne["libelle"] = f"graine {graine}"
        ligne["graine"] = graine
        ligne["est_moyenne"] = False
        ligne["dans_la_demo"] = ""
        if graine in graines_demo:
            ligne["dans_la_demo"] = nom_modele("lstm_1_reseau")  # « LSTM (1 réseau) »
        for metrique in METRIQUES_LSTM_GRAINES:
            ligne[metrique] = float(metriques_test[cle][metrique])
        lignes.append(ligne)

    # la moyenne des 5 LSTM : le modele "lstm" de la demo
    if CLE_MOYENNE_LSTM in metriques_test:
        ligne = {}
        ligne["cle"] = CLE_MOYENNE_LSTM
        ligne["libelle"] = f"moyenne des {len(graines)}"
        ligne["graine"] = None
        ligne["est_moyenne"] = True
        ligne["dans_la_demo"] = nom_modele("lstm")  # « LSTM (5 réseaux) »
        for metrique in METRIQUES_LSTM_GRAINES:
            ligne[metrique] = float(metriques_test[CLE_MOYENNE_LSTM][metrique])
        lignes.append(ligne)
    return pd.DataFrame(lignes, columns=colonnes)


def resume_lstm_par_graine(tableau):
    """
    Les chiffres de la legende de l'encadre, calcules depuis `tableau_lstm_par_graine` (rien d'ecrit en dur).

    Parameters
    ----------
    tableau : pandas.DataFrame
        Le resultat de `tableau_lstm_par_graine` (non vide, avec une ligne de moyenne).

    Returns
    -------
    dict
        "nb_graines", "rmse_moyenne", "alertes_moyenne", "rang_moyenne" (1 = meilleure RMSE parmi les graines
        et la moyenne), "meilleure" et "pire" (dict "graine", "rmse", "alertes_manquees" : la graine seule de
        plus petite et de plus grande RMSE), "graine_demo" (meme dict pour la graine du LSTM seul de la demo,
        ou None s'il n'est pas publie).
    """
    graines = tableau[~tableau["est_moyenne"]]
    moyenne = tableau[tableau["est_moyenne"]].iloc[0]

    # rang de la moyenne en RMSE : 1 + nombre de graines seules strictement meilleures qu'elle
    nb_meilleures = 0
    for valeur in graines["rmse"].tolist():
        if valeur < float(moyenne["rmse"]):
            nb_meilleures = nb_meilleures + 1

    # la graine seule la meilleure et la pire (en RMSE de test)
    position_min = graines["rmse"].idxmin()
    position_max = graines["rmse"].idxmax()
    meilleure = {}
    meilleure["graine"] = int(graines.loc[position_min, "graine"])
    meilleure["rmse"] = float(graines.loc[position_min, "rmse"])
    meilleure["alertes_manquees"] = int(graines.loc[position_min, "alertes_manquees"])
    pire = {}
    pire["graine"] = int(graines.loc[position_max, "graine"])
    pire["rmse"] = float(graines.loc[position_max, "rmse"])
    pire["alertes_manquees"] = int(graines.loc[position_max, "alertes_manquees"])

    resume = {}
    resume["nb_graines"] = int(len(graines))
    resume["rmse_moyenne"] = float(moyenne["rmse"])
    resume["alertes_moyenne"] = int(moyenne["alertes_manquees"])
    resume["rang_moyenne"] = 1 + nb_meilleures
    resume["meilleure"] = meilleure
    resume["pire"] = pire

    # la graine du LSTM seul de la demo (colonne "dans_la_demo" remplie), s'il est publie
    resume["graine_demo"] = None
    for position in graines.index:
        if str(graines.loc[position, "dans_la_demo"]) != "":
            graine_demo = {}
            graine_demo["graine"] = int(graines.loc[position, "graine"])
            graine_demo["rmse"] = float(graines.loc[position, "rmse"])
            graine_demo["alertes_manquees"] = int(graines.loc[position, "alertes_manquees"])
            resume["graine_demo"] = graine_demo
    return resume
