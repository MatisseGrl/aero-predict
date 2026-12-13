"""
Estimer la RUL d'un moteur SANS connaitre son premier vol : modeles « sans origine ».

LE PROBLEME. Les modeles actuels du projet supposent que le suivi commence au premier vol du moteur :
- les variables « ecart a l'etat initial » (src/features.py) comparent le moteur a ses k PREMIERS cycles observes ;
- le numero de cycle (time_cycles) est une variable des arbres et des reseaux.
Si un moteur est suivi en cours de vie (cas normal dans la vraie vie : personne ne branche un enregistreur sur
un moteur neuf), ces deux informations n'ont plus de sens. Mesure : docs/resultats/robustesse/README.md (un suivi
qui commence 100 cycles apres le debut de vie fait passer le RMSE de l'ensemble LSTM de 6,09 a 18,04 sur FD001).

LA METHODE. Un modele dont les variables ne dependent NI du numero de cycle NI des premiers cycles observes :
seulement les mesures des W derniers cycles observes, apres la meme preparation que le reste du projet.

1. Preparation (reutilisee, jamais recopiee : src/sous_jeux.py `appliquer_preparation`, la meme que celle de
   src/inference.py) : capteurs constants retires, normalisation min-max par regime de vol apprise sur le TRAIN du
   sous-jeu, lissage par moyenne mobile CAUSALE de 5 cycles. Le lissage au cycle t n'utilise que les cycles <= t.
2. Variables : pour chaque capteur garde, sur les W derniers cycles lisses (moins de W cycles si le suivi est plus
   court : on prend ceux qui existent) :
   - la DERNIERE valeur lissee (toujours presente) ;
   - la MOYENNE, l'ECART-TYPE et la PENTE (droite des moindres carres) : familles facultatives, gardees seulement
     si l'ablation en validation croisee les justifie (scripts/entrainer_sans_origine.py).
   Aucune variable time_cycles, aucun ecart a l'etat initial.
3. Cible : RUL plafonnee a 125, comme le reste du projet. Modeles : XGBoost et LightGBM avec les reglages finaux
   du projet (src/config_modele.py). Limite assumee : aucun reseau (LSTM, CNN 1D) « sans origine » n'est entraine,
   le cout d'entrainement n'etait pas justifie pour ce lot.

CE QUE CA GARANTIT (prouve par tests/test_sans_origine.py, a 1e-9 pres) :
- INVARIANCE : la prediction au dernier cycle ne change pas si l'on renumerote les cycles (+500) ou si l'on retire
  les K premiers cycles, tant que la fenetre de lissage (5 cycles) et la fenetre de W cycles ne changent pas, c'est
  a dire tant qu'il reste au moins W + 4 cycles (W cycles de fenetre, plus 4 cycles pour lisser le premier d'entre
  eux). Exemple : W = 10, un moteur de 100 cycles ; on retire les 50 premiers : il en reste 50 >= 14, meme prediction.
- CAUSALITE : modifier les cycles posterieurs a t ne change pas la prediction a t.
Le numero de cycle n'est jamais lu : seul l'ORDRE des lignes compte (elles sont triees par time_cycles).

LIMITES (dites, pas cachees) :
- Un suivi de moins de W + 4 cycles donne des fenetres incompletes. A l'entrainement, les fenetres incompletes
  n'existent qu'en tout debut de vie (moteur sain) : un moteur use observe depuis 3 cycles seulement est hors de ce
  que le modele a vu. La fonction `predire_sans_origine` le signale dans « avertissements » ET dans « fiabilite » :
  sous NB_VOLS_MIN_FIABLE vols observes, l'estimation est marquee « peu fiable ». Cette valeur est MESUREE en
  validation croisee par une regle ecrite avant la mesure (`choisir_nb_vols_min` et les constantes qui la precedent) ;
  le balayage sur le test officiel est ensuite archive tel quel, sans rien en choisir (docs/resultats/sans_origine/).
- Moins d'informations qu'avec l'origine : le modele actuel connait l'ecart a l'etat neuf. Le cout est mesure
  (scripts/entrainer_sans_origine.py, docs/resultats/sans_origine/).
- Un modele par sous-jeu : il faut savoir quel sous-jeu s'applique. `detecter_sous_jeu` compte les regimes de vol
  (un seul : FD003 ; plusieurs : FD004) mais ne reconnait pas les modes de panne.

Interface (utilisee par d'autres lots) :
- charger_modeles_sans_origine(sous_jeu, dossier=None) -> dict (modeles disponibles et indisponibles + raison) ;
- predire_sans_origine(mesures, sous_jeu, modeles=None) -> dict "sous_jeu", "nb_cycles_recus", "predictions",
  "intervalles", "alertes", "avertissements", "fiabilite" ({"fiable", "nb_vols", "nb_vols_min", "raison"}), "mode" ;
- detecter_sous_jeu(mesures) -> dict "sous_jeu", "nb_regimes", "raison" (et "ambigu").
"""

import copy
import datetime
import os
import pickle
import time

import joblib
import numpy as np
import pandas as pd

# src.inference d'abord : xgboost est importe AVANT torch (ordre voulu, voir src/deep_learning.py)
from src import inference as inf
from src import intervalle as calcul_intervalle
from src.alertes import SEUIL_ALERTE_DEFAUT
from src.config_modele import (
    CONFIG_LIGHTGBM_FINAL,
    CONFIG_XGBOOST_FINAL,
    construire_fabrique_depuis_config,
    convertir_en_types_python,
    decrire_config,
)
from src.preprocessing import COLUMNS
from src.sous_jeux import (
    COLONNES_REGLAGES,
    DESCRIPTION_SOUS_JEUX,
    appliquer_preparation,
    apprendre_regimes,
    attribuer_regimes,
    charger_sous_jeu,
    normaliser_par_regime,
    positions_par_moteur,
    preparer_sous_jeu_train,
    verifier_sous_jeu,
)

# ---------------------------------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------------------------------

MODE = "sans_origine"  # valeur de la cle "mode" du resultat de predire_sans_origine
FENETRE_LISSAGE = 5  # cycles de la moyenne mobile causale (meme valeur que le reste du projet)
PLAFOND_RUL = 125  # plafond de la RUL (Phase 2)
FENETRES_CANDIDATES = (10, 20, 30, 40, 50)  # tailles W comparees par l'ablation (la plus simple d'abord) ; 40 et 50 ajoutees le 2026-12-09 : W = 30 etait au bord de la grille
FAMILLES_FACULTATIVES = ("moyenne", "ecart_type", "pente")  # la derniere valeur lissee est toujours presente
NB_COEURS_ENTRAINEMENT = 4  # coeurs de XGBoost / LightGBM a l'entrainement (vitesse ; ne change pas la definition)

# les deux modeles, avec les reglages FINAUX du projet (src/config_modele.py)
MODELES_SANS_ORIGINE = ("xgboost_sans_origine", "lightgbm_sans_origine")
CONFIGS_SANS_ORIGINE = {
    "xgboost_sans_origine": CONFIG_XGBOOST_FINAL,
    "lightgbm_sans_origine": CONFIG_LIGHTGBM_FINAL,
}
LIBELLES = {
    "xgboost_sans_origine": "XGBoost sans origine",
    "lightgbm_sans_origine": "LightGBM sans origine",
}

# ---------------------------------------------------------------------------------------------------
# Suivi court : REGLE ECRITE AVANT LA MESURE (2026-12-09), appliquee par scripts/entrainer_sans_origine.py
# ---------------------------------------------------------------------------------------------------
# Question : en dessous de combien de vols observes une estimation sans origine est-elle « peu fiable » ?
# Mesure (validation croisee par moteur, train seulement) : chaque moteur de validation est coupe a ses L derniers vols
# observes (on predit au cycle t avec seulement les cycles t - L + 1 a t, tout le reste du suivi est inconnu), pour
# chaque cycle t >= L, et chaque prediction est comparee a celle de la fenetre complete (tout le suivi) sur les MEMES lignes.
# Regle, pour une taille L de la grille VOLS_CANDIDATS (une valeur par sous-jeu, avec XGBoost) :
#   (a) rappel des alertes au seuil par defaut (alerte si RUL predite <= SEUIL_ALERTE_DEFAUT, positif si RUL vraie
#       plafonnee <= SEUIL_ALERTE_DEFAUT) >= min(RAPPEL_MIN_PROTOCOLE, rappel de la fenetre complete - TOLERANCE_RAPPEL) ;
#       le plafond RAPPEL_MIN_PROTOCOLE = 0,95 est l'exemple de docs/protocole_evaluation.md section 4 (« par exemple
#       >= 0,95 ») ; le terme « fenetre complete - TOLERANCE_RAPPEL » evite l'impossible : si le modele lui-meme,
#       avec tout le suivi, n'atteint pas 0,95, aucune taille de suivi ne pourrait jamais le faire ;
#   (b) RMSE <= (1 + ECART_RELATIF_RMSE_MAX) x RMSE de la fenetre complete.
# Le plus petit L tel que (a) et (b) valent pour L ET POUR TOUTES les tailles plus grandes de la grille (une valeur
# isolee qui passe par hasard ne compte pas). NB_VOLS_MIN_FIABLE = le plus grand des quatre L de sous-jeu (le plus
# prudent). Le test officiel ne sert pas a choisir : il est balaye ensuite, une fois, et archive tel quel.
VOLS_CANDIDATS = (3, 5, 10, 15, 20, 25, 30, 34, 40, 44, 54, 60)  # L : 34, 44, 54 = W + 4 pour W = 30, 40, 50
RAPPEL_MIN_PROTOCOLE = 0.95  # docs/protocole_evaluation.md section 4 (exemple ; l'equipe n'a pas tranche : voir ADR-0012)
TOLERANCE_RAPPEL = 0.02  # le rappel peut etre inferieur de 0,02 a celui de la fenetre complete
ECART_RELATIF_RMSE_MAX = 0.10  # le RMSE peut depasser de 10 % celui de la fenetre complete
# VALEUR MESUREE en validation croisee le 2026-12-09 par scripts/entrainer_sans_origine.py (etape « suivi court », sans lire
# le test) : L minimal par sous-jeu FD001 44, FD002 54, FD003 44, FD004 54 (XGBoost) ; la constante est le plus grand, 54
# (= W + 4 pour W = 50). Ecrite ICI avant la lecture du test officiel ; le script verifie que la constante redonne la mesure.
NB_VOLS_MIN_FIABLE = 54

VERSION_FORMAT_SANS_ORIGINE = 1  # change si le contenu d'un artefact change
SOUS_DOSSIER_MODELES = "sans_origine"  # models/sans_origine/<SOUS_JEU>__<modele>.joblib

# detection du sous-jeu : un regime de vol est « connu » si sa ligne est a moins de cette distance d'un centre
# (mesure sur les 8 fichiers train et test de FD001 a FD004 : les centres sont separes d'au moins 7 dans l'espace
# des 3 reglages ; la dispersion a l'interieur d'un regime est de l'ordre de 0,01, 0,0102 au plus)
DISTANCE_MAX_CENTRE = 2.5
PART_MAX_LIGNES_INCONNUES = 0.10  # au-dela, le fichier ne ressemble pas aux regimes appris : detection ambigue
NB_MIN_CYCLES_REGIMES = inf.NB_MIN_CYCLES_SIX_REGIMES  # moins de cycles : impossible de compter les regimes (10)
SOUS_JEU_UN_REGIME = "FD003"  # le plus general des sous-jeux a un regime (deux modes de panne)
SOUS_JEU_SIX_REGIMES = "FD004"  # le plus general des sous-jeux a six regimes (deux modes de panne)

# cache des six centres de regimes (appris une fois par processus)
_CENTRES_REGIMES = {}


# ---------------------------------------------------------------------------------------------------
# Variables : les W derniers cycles lisses
# ---------------------------------------------------------------------------------------------------

def noms_colonnes_famille(capteurs, famille, fenetre):
    """
    Noms des colonnes d'une famille de variables, un nom par capteur, dans l'ordre des capteurs.

    Exemple : capteurs ["sensor_2"], famille "pente", fenetre 20 -> ["sensor_2_pente20"].

    Parameters
    ----------
    capteurs : list de str
        Les capteurs gardes (apres suppression des capteurs constants).
    famille : str
        "derniere", "moyenne", "ecart_type" ou "pente".
    fenetre : int
        W, le nombre de cycles de la fenetre (absent du nom de la derniere valeur : elle n'en depend pas).

    Returns
    -------
    list de str
        Les noms de colonnes.

    Raises
    ------
    ValueError
        Si la famille est inconnue.
    """
    suffixes = {}
    suffixes["derniere"] = "_derniere"
    suffixes["moyenne"] = "_moy" + str(int(fenetre))
    suffixes["ecart_type"] = "_std" + str(int(fenetre))
    suffixes["pente"] = "_pente" + str(int(fenetre))
    if famille not in suffixes:
        raise ValueError(f"Famille de variables inconnue : {famille!r} (possibles : {sorted(suffixes)}).")
    noms = []
    for capteur in capteurs:
        noms.append(capteur + suffixes[famille])
    return noms


def colonnes_variables(capteurs, fenetre, familles):
    """
    Colonnes d'un jeu de variables : la derniere valeur lissee, puis les familles demandees (ordre canonique).

    Parameters
    ----------
    capteurs : list de str
        Les capteurs gardes.
    fenetre : int
        W, la taille de la fenetre.
    familles : list de str
        Familles facultatives gardees, parmi FAMILLES_FACULTATIVES (l'ordre donne n'a pas d'importance).

    Returns
    -------
    list de str
        Les noms de colonnes : d'abord "derniere", puis moyenne, ecart_type, pente si elles sont demandees.

    Raises
    ------
    ValueError
        Si une famille n'est pas facultative.
    """
    for famille in familles:
        if famille not in FAMILLES_FACULTATIVES:
            raise ValueError(f"Famille facultative inconnue : {famille!r} (possibles : {list(FAMILLES_FACULTATIVES)}).")
    colonnes = noms_colonnes_famille(capteurs, "derniere", fenetre)
    for famille in FAMILLES_FACULTATIVES:  # ordre canonique, pas celui de l'appelant
        if famille in familles:
            colonnes = colonnes + noms_colonnes_famille(capteurs, famille, fenetre)
    return colonnes


def statistiques_fenetre(valeurs):
    """
    Les quatre statistiques d'une fenetre de cycles lisses : derniere valeur, moyenne, ecart-type, pente.

    Exemple : un capteur qui vaut 1, 2, 3 sur trois cycles -> derniere 3, moyenne 2, ecart-type (population) 0,816,
    pente 1 par cycle. Une fenetre d'UN seul cycle donne ecart-type 0 et pente 0 (rien ne varie encore).

    Parameters
    ----------
    valeurs : numpy.ndarray
        Tableau (nombre de cycles de la fenetre x nombre de capteurs), cycles dans l'ordre, au moins une ligne.

    Returns
    -------
    tuple de 4 numpy.ndarray
        (derniere, moyenne, ecart_type, pente), chacun de longueur = nombre de capteurs.
    """
    nb_cycles = valeurs.shape[0]
    derniere = valeurs[nb_cycles - 1]  # le cycle le plus recent
    moyenne = valeurs.mean(axis=0)
    ecart_type = valeurs.std(axis=0)  # ddof = 0 : une seule valeur donne 0 et non NaN
    pente = np.zeros(valeurs.shape[1])  # fenetre d'un cycle : pente nulle
    if nb_cycles >= 2:
        positions = np.arange(nb_cycles, dtype=float)  # 0, 1, 2, ... : le temps dans la fenetre
        positions_centrees = positions - positions.mean()
        ecarts = valeurs - moyenne  # ecart de chaque capteur a sa moyenne de fenetre
        # pente des moindres carres : somme((x - x_moyen) * (y - y_moyen)) / somme((x - x_moyen)^2)
        numerateur = (positions_centrees.reshape(-1, 1) * ecarts).sum(axis=0)
        denominateur = float((positions_centrees * positions_centrees).sum())
        pente = numerateur / denominateur
    return derniere, moyenne, ecart_type, pente


def calculer_variables(lisses, capteurs, fenetre, derniers_seulement=False):
    """
    Variables « W derniers cycles » de toutes les lignes (ou du dernier cycle de chaque moteur).

    La ligne du cycle t ne lit que les lignes t - W + 1 a t du MEME moteur (ou celles qui existent) : jamais un
    cycle futur, jamais un autre moteur, jamais le numero de cycle. Les moteurs sont lus dans l'ordre des lignes ;
    les lignes d'un moteur doivent etre dans l'ordre des cycles.

    Parameters
    ----------
    lisses : pandas.DataFrame
        Les mesures PREPAREES (normalisees par regime puis lissees : sortie de `appliquer_preparation`), avec la
        colonne "unit_number" et les colonnes capteurs.
    capteurs : list de str
        Les capteurs gardes (colonnes a lire).
    fenetre : int
        W, la taille de la fenetre en cycles (>= 1).
    derniers_seulement : bool, optionnel
        Vrai : une seule ligne par moteur (son dernier cycle), plus rapide a l'inference. Faux (defaut) : toutes
        les lignes, dans l'ordre et avec l'index de `lisses`.

    Returns
    -------
    pandas.DataFrame
        Les quatre familles, colonnes de `colonnes_variables(capteurs, fenetre, FAMILLES_FACULTATIVES)`.

    Raises
    ------
    ValueError
        Si la fenetre est inferieure a 1 ou si une colonne capteur manque.
    """
    if int(fenetre) < 1:
        raise ValueError(f"La fenetre doit etre >= 1 cycle, recu {fenetre!r}.")
    for capteur in capteurs:
        if capteur not in lisses.columns:
            raise ValueError(f"Colonne capteur absente des mesures preparees : {capteur}.")
    fenetre = int(fenetre)
    nb_capteurs = len(capteurs)
    tableau = lisses[capteurs].to_numpy(dtype=float)
    positions = positions_par_moteur(lisses)  # numero de moteur -> positions de ses lignes, dans l'ordre

    sortie = np.zeros((len(lisses), 4 * nb_capteurs))  # derniere | moyenne | ecart-type | pente
    lignes_ecrites = []  # positions des lignes remplies (utile si derniers_seulement)
    for moteur in positions:
        lignes_moteur = positions[moteur]
        valeurs_moteur = tableau[lignes_moteur]  # les cycles de ce moteur, dans l'ordre
        nb_cycles = valeurs_moteur.shape[0]
        if derniers_seulement:
            cycles_a_calculer = [nb_cycles - 1]
        else:
            cycles_a_calculer = list(range(nb_cycles))
        for cycle in cycles_a_calculer:
            debut = max(0, cycle - fenetre + 1)  # le debut de la fenetre (moins de W cycles au tout debut)
            fenetre_valeurs = valeurs_moteur[debut:cycle + 1]
            derniere, moyenne, ecart_type, pente = statistiques_fenetre(fenetre_valeurs)
            ligne = lignes_moteur[cycle]
            sortie[ligne, 0:nb_capteurs] = derniere
            sortie[ligne, nb_capteurs:2 * nb_capteurs] = moyenne
            sortie[ligne, 2 * nb_capteurs:3 * nb_capteurs] = ecart_type
            sortie[ligne, 3 * nb_capteurs:4 * nb_capteurs] = pente
            lignes_ecrites.append(ligne)

    noms = colonnes_variables(capteurs, fenetre, FAMILLES_FACULTATIVES)
    resultat = pd.DataFrame(sortie, columns=noms, index=lisses.index)
    if derniers_seulement:
        resultat = resultat.iloc[sorted(lignes_ecrites)]
    return resultat


def normaliser_sans_lissage(contexte, brut):
    """
    Les mesures BRUTES, normalisees par regime comme `appliquer_preparation` (etapes 2 a 4), mais NON lissees.

    Sert a simuler un suivi coupe (`variables_apres_coupe`) : le lissage causal doit alors repartir du debut du suivi
    coupe, ce qu'une colonne deja lissee sur tout le moteur ne permet pas. Rien n'est reappris : capteurs retires,
    regimes et scalers sont ceux du train du sous-jeu.

    Parameters
    ----------
    contexte : dict
        Le contexte de `preparer_contexte_sans_origine` (ou le contexte leger d'un artefact).
    brut : pandas.DataFrame
        Des mesures brutes (colonnes de src/preprocessing.COLUMNS), index sans doublon, cycles dans l'ordre par moteur.

    Returns
    -------
    pandas.DataFrame
        Les lignes de `brut` (meme ordre et meme index), capteurs normalises non lisses.
    """
    colonnes_a_retirer = []
    for capteur in contexte["capteurs_retires"]:
        if capteur in brut.columns:
            colonnes_a_retirer.append(capteur)
    donnees = brut.drop(columns=colonnes_a_retirer)
    position_regime = list(donnees.columns).index("op_setting_3") + 1
    donnees.insert(position_regime, "regime", attribuer_regimes(donnees, contexte["kmeans"]))
    return normaliser_par_regime(donnees, contexte["capteurs"], contexte["scalers"])


def lisser_apres_coupe(bloc, fenetre_lissage=FENETRE_LISSAGE):
    """
    Moyenne mobile CAUSALE d'un bloc de cycles, comme si le bloc etait tout ce que l'on connaissait du moteur.

    Meme definition que `lisser_par_moteur` de src/sous_jeux.py (rolling(fenetre, min_periods=1).mean()) : la ligne j
    est la moyenne des lignes max(0, j - fenetre + 1) a j. Ecrite avec des sommes cumulees pour aller vite.

    Parameters
    ----------
    bloc : numpy.ndarray
        Tableau (nombre de cycles x nombre de capteurs) de mesures normalisees, non lissees, cycles dans l'ordre.
    fenetre_lissage : int, optionnel
        Longueur de la moyenne mobile (5 cycles).

    Returns
    -------
    numpy.ndarray
        Le bloc lisse, meme forme.
    """
    sommes = np.cumsum(bloc, axis=0)
    lisse = np.zeros(bloc.shape)
    for ligne in range(bloc.shape[0]):
        if ligne < fenetre_lissage:
            lisse[ligne] = sommes[ligne] / float(ligne + 1)  # le debut du bloc : moins de cycles que la fenetre
        else:
            lisse[ligne] = (sommes[ligne] - sommes[ligne - fenetre_lissage]) / float(fenetre_lissage)
    return lisse


def variables_apres_coupe(normalisees, capteurs, fenetre, nb_vols):
    """
    Variables « W derniers cycles » de TOUS les suivis qui se terminent en un cycle t et ne gardent que les nb_vols derniers vols.

    Pour chaque cycle t >= nb_vols - 1 (position, a partir de 0) d'UN moteur, on fait comme `predire_sans_origine` sur
    un suivi qui ne contiendrait que les lignes t - nb_vols + 1 a t : le lissage causal repart du debut de ce suivi
    (les premieres lignes sont lissees sur moins de 5 cycles), puis les statistiques portent sur les W derniers cycles
    lisses (ou tous ceux qui existent). Si nb_vols >= W + 4, le resultat est identique aux variables de
    `calculer_variables` (prouve par tests/test_sans_origine.py).

    Parameters
    ----------
    normalisees : pandas.DataFrame
        Les mesures d'UN moteur, NORMALISEES par regime mais NON lissees (cycles dans l'ordre), colonnes capteurs.
    capteurs : list de str
        Les capteurs gardes.
    fenetre : int
        W.
    nb_vols : int
        Nombre de vols observes gardes (>= 1).

    Returns
    -------
    (numpy.ndarray, pandas.DataFrame)
        Les positions t (dans `normalisees`) et les quatre familles de variables, une ligne par position.

    Raises
    ------
    ValueError
        Si nb_vols ou fenetre est inferieur a 1.
    """
    if int(nb_vols) < 1 or int(fenetre) < 1:
        raise ValueError(f"nb_vols et fenetre doivent etre >= 1, recu {nb_vols!r} et {fenetre!r}.")
    nb_vols = int(nb_vols)
    fenetre = int(fenetre)
    valeurs = normalisees[capteurs].to_numpy(dtype=float)
    nb_cycles = valeurs.shape[0]
    nb_capteurs = len(capteurs)
    positions = np.arange(nb_vols - 1, nb_cycles)
    sortie = np.zeros((len(positions), 4 * nb_capteurs))
    cycles_utiles = fenetre + FENETRE_LISSAGE - 1  # au-dela, les premiers cycles du suivi ne changent plus rien
    for rang in range(len(positions)):
        fin = int(positions[rang])
        debut = max(fin - nb_vols + 1, fin - cycles_utiles + 1)
        lisse = lisser_apres_coupe(valeurs[debut:fin + 1])
        derniere, moyenne, ecart_type, pente = statistiques_fenetre(lisse[-fenetre:])
        sortie[rang, 0:nb_capteurs] = derniere
        sortie[rang, nb_capteurs:2 * nb_capteurs] = moyenne
        sortie[rang, 2 * nb_capteurs:3 * nb_capteurs] = ecart_type
        sortie[rang, 3 * nb_capteurs:4 * nb_capteurs] = pente
    noms = colonnes_variables(capteurs, fenetre, FAMILLES_FACULTATIVES)
    return positions, pd.DataFrame(sortie, columns=noms)


def condition_fiable(ligne):
    """
    Les deux conditions de la regle du suivi court pour UNE taille L : rappel (a) et RMSE (b).

    Parameters
    ----------
    ligne : dict
        "rappel", "rappel_complet", "rmse", "rmse_complet" pour cette taille L (rappel NaN : aucun positif).

    Returns
    -------
    bool
        Vrai si (a) et (b) valent.
    """
    rappel = float(ligne["rappel"])
    rappel_complet = float(ligne["rappel_complet"])
    if np.isnan(rappel) or np.isnan(rappel_complet):
        return False  # aucun positif mesure : rien ne prouve que les alertes sont detectees
    cible_rappel = min(RAPPEL_MIN_PROTOCOLE, rappel_complet - TOLERANCE_RAPPEL)
    rappel_ok = rappel >= cible_rappel
    rmse_ok = float(ligne["rmse"]) <= (1.0 + ECART_RELATIF_RMSE_MAX) * float(ligne["rmse_complet"])
    return bool(rappel_ok and rmse_ok)


def choisir_nb_vols_min(lignes):
    """
    REGLE du nombre minimal de vols fiable pour UN sous-jeu : le plus petit L tel que (a) et (b) valent pour L et pour tous les L plus grands.

    (a) rappel >= min(RAPPEL_MIN_PROTOCOLE, rappel de la fenetre complete - TOLERANCE_RAPPEL) ;
    (b) RMSE <= (1 + ECART_RELATIF_RMSE_MAX) x RMSE de la fenetre complete.
    Le rappel et le RMSE de la fenetre complete sont mesures sur les MEMES lignes que ceux de L.

    PORTEE : des W + 4 vols (W + FENETRE_LISSAGE - 1), la prediction du suivi coupe est identique a celle de la fenetre complete ;
    (a) et (b) valent alors par construction, donc le resultat ne depasse jamais W + 4 (la plus petite taille de la grille qui
    est >= W + 4 convient toujours). Le plafond RAPPEL_MIN_PROTOCOLE ne joue que si le rappel de la fenetre complete est au moins
    RAPPEL_MIN_PROTOCOLE + TOLERANCE_RAPPEL ; sinon c'est « rappel complet - TOLERANCE_RAPPEL » qui s'applique. « Fiable » veut donc
    dire « proche de la fenetre complete », PAS « rappel du protocole atteint ».

    Parameters
    ----------
    lignes : list de dict
        Une ligne par taille L testee : "nb_vols", "rappel", "rappel_complet", "rmse", "rmse_complet".

    Returns
    -------
    int ou None
        Le plus petit L qui convient ; None si meme la plus grande taille testee ne convient pas.
    """
    ordonnees = sorted(lignes, key=_cle_nb_vols)
    resultat = None
    position = len(ordonnees) - 1
    while position >= 0:
        if not condition_fiable(ordonnees[position]):
            break  # une taille plus grande qui echoue : les plus petites ne comptent plus
        resultat = int(ordonnees[position]["nb_vols"])
        position = position - 1
    return resultat


def _cle_nb_vols(ligne):
    """Cle de tri d'une ligne de la regle du suivi court : sa taille L."""
    return int(ligne["nb_vols"])


def evaluer_fiabilite(nb_vols):
    """
    Dit si un suivi de nb_vols vols est assez long pour une estimation « fiable » (mesure : NB_VOLS_MIN_FIABLE).

    Parameters
    ----------
    nb_vols : int
        Nombre de vols (lignes) effectivement recus.

    Returns
    -------
    dict
        "fiable" (bool), "nb_vols" (int), "nb_vols_min" (int, NB_VOLS_MIN_FIABLE), "raison" (phrase).
    """
    fiabilite = {}
    fiabilite["nb_vols"] = int(nb_vols)
    fiabilite["nb_vols_min"] = int(NB_VOLS_MIN_FIABLE)
    fiabilite["fiable"] = bool(int(nb_vols) >= int(NB_VOLS_MIN_FIABLE))
    if fiabilite["fiable"]:
        fiabilite["raison"] = (f"{int(nb_vols)} vols observés, au moins {int(NB_VOLS_MIN_FIABLE)} : suivi assez long "
                               f"(seuil mesuré en validation croisée).")
    else:
        fiabilite["raison"] = (f"Estimation peu fiable : {int(nb_vols)} vols observés, moins de {int(NB_VOLS_MIN_FIABLE)} "
                               f"(seuil mesuré en validation croisée). Ne pas décider d'un retrait sur cette estimation seule : "
                               f"attendre plus de vols.")
    return fiabilite


# ---------------------------------------------------------------------------------------------------
# Preparation et entrainement (a partir du train du sous-jeu)
# ---------------------------------------------------------------------------------------------------

def preparer_contexte_sans_origine(sous_jeu):
    """
    Apprend la preparation du sous-jeu sur son TRAIN (la meme que celle du reste du projet, sans ecart initial).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    dict
        Le contexte de `preparer_sous_jeu_train` : "train" (mesures preparees avec RUL), "y" (RUL plafonnee),
        "groups" (numero de moteur), "capteurs", "kmeans", "scalers", etc.
    """
    verifier_sous_jeu(sous_jeu)
    return preparer_sous_jeu_train(sous_jeu, fenetre=FENETRE_LISSAGE, plafond=PLAFOND_RUL)


def configuration_sans_origine(modele, hyperparametres=None):
    """
    Configuration d'un des deux modeles : les reglages FINAUX du projet, avec 4 coeurs, ou des reglages adoptes.

    Parameters
    ----------
    modele : str
        "xgboost_sans_origine" ou "lightgbm_sans_origine".
    hyperparametres : dict ou None, optionnel
        Hyperparametres qui REMPLACENT ceux du projet (recherche Optuna adoptee par la regle du script
        d'entrainement) ; seules les cles donnees changent. None : les reglages finaux du projet, tels quels.

    Returns
    -------
    dict
        Une copie independante de la configuration (format de src/config_modele.py).

    Raises
    ------
    ValueError
        Si le modele est inconnu.
    """
    if modele not in CONFIGS_SANS_ORIGINE:
        raise ValueError(f"Modele inconnu : {modele!r} (possibles : {list(MODELES_SANS_ORIGINE)}).")
    config = copy.deepcopy(CONFIGS_SANS_ORIGINE[modele])  # la configuration d'origine reste intacte
    if hyperparametres is not None:
        for cle in hyperparametres:
            config["hyperparametres"][cle] = hyperparametres[cle]
        # le nom d'origine (« reglages finaux 04f ») ne decrit plus ces reglages : on le remplace
        config["nom"] = LIBELLES[modele] + " (reglages Optuna adoptes en validation croisee)"
    config["hyperparametres"]["n_jobs"] = NB_COEURS_ENTRAINEMENT
    return config


def calibrer_intervalle(predictions_hors_pli, vrais):
    """
    Demi-largeurs de l'intervalle par tranche de RUL predite, d'apres les erreurs hors pli de la validation croisee.

    Meme methode que src/intervalle.py (utilisee pour les modeles actuels) : on ne reinvente rien.

    Parameters
    ----------
    predictions_hors_pli : array-like
        Les predictions de validation croisee (un moteur n'est jamais predit par un modele qui l'a appris).
    vrais : array-like
        La RUL plafonnee vraie, dans le meme ordre.

    Returns
    -------
    dict
        "bornes_tranches", "niveau_vise", "demi_largeurs" (une par tranche), "nb_residus" (erreurs par tranche).
    """
    predites = np.clip(np.asarray(predictions_hors_pli, dtype=float), 0.0, None)  # comme l'application : jamais < 0
    demi_largeurs, effectifs = calcul_intervalle.demi_largeurs_par_tranche(predites, vrais)
    calibration = {}
    calibration["bornes_tranches"] = list(calcul_intervalle.BORNES_TRANCHES)
    calibration["niveau_vise"] = float(calcul_intervalle.NIVEAU_VISE)
    calibration["demi_largeurs"] = demi_largeurs
    calibration["nb_residus"] = effectifs
    return calibration


def construire_artefact(contexte, modele, fenetre, familles, estimateur, calibration, duree_entrainement, metriques_cv,
                        hyperparametres=None):
    """
    Rassemble tout ce qu'il faut pour predire sans le train : modele, colonnes, preparation apprise, intervalle.

    Parameters
    ----------
    contexte : dict
        Le contexte COMPLET de `preparer_contexte_sans_origine` (on n'en garde que la partie legere).
    modele : str
        "xgboost_sans_origine" ou "lightgbm_sans_origine".
    fenetre : int
        W retenu.
    familles : list de str
        Les familles facultatives retenues.
    estimateur : estimateur scikit-learn
        Le modele ENTRAINE sur tout le train.
    calibration : dict
        Le resultat de `calibrer_intervalle`.
    duree_entrainement : float
        Secondes d'entrainement du modele final.
    metriques_cv : dict
        Resume des mesures de validation croisee a garder dans l'artefact (types simples).
    hyperparametres : dict ou None, optionnel
        Hyperparametres adoptes en remplacement de ceux du projet (None : ceux du projet).

    Returns
    -------
    dict
        L'artefact (cle "modele" : l'estimateur ; le reste en types simples ou en objets scikit-learn).
    """
    config = configuration_sans_origine(modele, hyperparametres)
    colonnes = colonnes_variables(contexte["capteurs"], fenetre, familles)
    artefact = {}
    artefact["version_format_sans_origine"] = VERSION_FORMAT_SANS_ORIGINE
    artefact["sous_jeu"] = contexte["sous_jeu"]
    artefact["cle_modele"] = modele
    artefact["modele"] = estimateur
    artefact["config"] = convertir_en_types_python(config)
    artefact["description_modele"] = decrire_config(config)
    artefact["fenetre_variables"] = int(fenetre)
    artefact["familles"] = list(familles)
    artefact["feature_cols"] = colonnes
    artefact["contexte"] = inf.contexte_leger(contexte)  # kmeans, scalers, capteurs, capteurs retires, lissage
    artefact["calibration_intervalle"] = calibration
    artefact["metriques_cv"] = metriques_cv
    artefact["nb_lignes_train"] = int(len(contexte["X"]))
    artefact["nb_moteurs_train"] = int(contexte["groups"].nunique())
    artefact["date_entrainement"] = datetime.datetime.now().isoformat(timespec="seconds")
    artefact["duree_entrainement_s"] = float(duree_entrainement)
    artefact["versions"] = inf.lire_versions()
    return artefact


def entrainer_estimateur(modele, X, y, hyperparametres=None):
    """
    Entraine un modele neuf sur toutes les lignes de X (le train du sous-jeu).

    Parameters
    ----------
    modele : str
        "xgboost_sans_origine" ou "lightgbm_sans_origine".
    X : pandas.DataFrame
        Les variables (colonnes de `colonnes_variables`).
    y : pandas.Series
        La RUL plafonnee.
    hyperparametres : dict ou None, optionnel
        Hyperparametres adoptes en remplacement de ceux du projet (None : ceux du projet).

    Returns
    -------
    (estimateur, float)
        Le modele entraine et la duree de l'entrainement en secondes.
    """
    fabrique = construire_fabrique_depuis_config(configuration_sans_origine(modele, hyperparametres))
    estimateur = fabrique()
    debut = time.perf_counter()
    estimateur.fit(X, y)
    duree = time.perf_counter() - debut
    return estimateur, duree


def dossier_artefacts(dossier=None):
    """
    Dossier des artefacts sans origine : celui donne, sinon <dossier des modeles>/sans_origine.

    Parameters
    ----------
    dossier : str ou None, optionnel
        Un dossier explicite qui CONTIENT les fichiers <SOUS_JEU>__<modele>.joblib.

    Returns
    -------
    str
        Le chemin (models/sans_origine par defaut ; AERO_PREDICT_DOSSIER_MODELES change le dossier parent).
    """
    if dossier is not None:
        return str(dossier)
    return os.path.join(inf.dossier_modeles(), SOUS_DOSSIER_MODELES)


def chemin_artefact(sous_jeu, modele, dossier=None):
    """
    Chemin du fichier d'un modele : <dossier>/<SOUS_JEU>__<modele>.joblib.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    modele : str
        "xgboost_sans_origine" ou "lightgbm_sans_origine".
    dossier : str ou None, optionnel
        Voir `dossier_artefacts`.

    Returns
    -------
    str
        Le chemin du fichier.
    """
    return os.path.join(dossier_artefacts(dossier), f"{sous_jeu}__{modele}.joblib")


def sauvegarder_artefact(artefact, dossier=None):
    """
    Ecrit un artefact dans son fichier (modele serialise par cloudpickle, comme les modeles a arbres du projet).

    Parameters
    ----------
    artefact : dict
        Le resultat de `construire_artefact`.
    dossier : str ou None, optionnel
        Voir `dossier_artefacts` (cree s'il manque).

    Returns
    -------
    str
        Le chemin ecrit.
    """
    chemin = chemin_artefact(artefact["sous_jeu"], artefact["cle_modele"], dossier)
    return inf.sauvegarder_artefact_arbres(artefact, chemin)


def lire_artefact(chemin):
    """
    Relit un artefact ecrit par `sauvegarder_artefact`.

    Parameters
    ----------
    chemin : str
        Le fichier .joblib.

    Returns
    -------
    dict
        L'artefact, estimateur entraine sous la cle "modele".

    Raises
    ------
    ValueError
        Si le fichier n'est pas un artefact de ce format.
    """
    contenu = joblib.load(chemin)
    if not isinstance(contenu, dict) or contenu.get("version_format_sans_origine") != VERSION_FORMAT_SANS_ORIGINE:
        raise ValueError(f"Artefact d'un autre format : {inf.chemin_lisible(chemin)}.")
    artefact = {}
    for cle in contenu:
        artefact[cle] = contenu[cle]
    artefact["modele"] = pickle.loads(contenu["modele"])  # octets cloudpickle
    return artefact


# ---------------------------------------------------------------------------------------------------
# Chargement et prediction
# ---------------------------------------------------------------------------------------------------

def charger_modeles_sans_origine(sous_jeu, dossier=None):
    """
    Charge les modeles sans origine d'un sous-jeu ; ne leve jamais d'erreur pour un fichier absent ou illisible.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    dossier : str ou None, optionnel
        Dossier qui contient les fichiers (voir `dossier_artefacts`).

    Returns
    -------
    dict
        - "sous_jeu" : str ;
        - "modeles" : dict cle -> description du modele disponible ("objet" pret a predire, "feature_cols",
          "fenetre_variables", "familles", "calibration_intervalle", "chemin", "date", "description",
          "metriques_cv") ;
        - "indisponibles" : dict cle -> raison (fichier absent, illisible, d'un autre format, preparation differente) ;
        - "contexte" : la preparation apprise sur le train (None si aucun modele n'est disponible) ;
        - "messages" : list de str ;
        - "duree_chargement_s" : float.

    Raises
    ------
    ValueError
        Si le sous-jeu est inconnu.
    """
    verifier_sous_jeu(sous_jeu)
    debut = time.perf_counter()
    disponibles = {}
    indisponibles = {}
    contexte = None
    for modele in MODELES_SANS_ORIGINE:
        chemin = chemin_artefact(sous_jeu, modele, dossier)
        if not os.path.exists(chemin):
            indisponibles[modele] = (f"{inf.chemin_lisible(chemin)} est absent "
                                     f"(lancer python scripts/entrainer_sans_origine.py).")
            continue
        try:
            artefact = lire_artefact(chemin)
        except Exception as erreur:  # noqa: BLE001 : un .joblib corrompu peut lever presque n'importe quoi
            indisponibles[modele] = f"{inf.chemin_lisible(chemin)} est illisible ({type(erreur).__name__} {erreur})."
            continue
        if artefact.get("sous_jeu") != sous_jeu or artefact.get("cle_modele") != modele:
            indisponibles[modele] = f"{inf.chemin_lisible(chemin)} contient un autre sous-jeu ou un autre modele."
            continue
        # tous les modeles d'un sous-jeu partagent UNE preparation : on garde celle du premier, on verifie les autres
        if contexte is None:
            contexte = artefact["contexte"]
        else:
            memes_capteurs = list(artefact["contexte"]["capteurs"]) == list(contexte["capteurs"])
            meme_lissage = int(artefact["contexte"]["fenetre"]) == int(contexte["fenetre"])
            if not (memes_capteurs and meme_lissage):
                indisponibles[modele] = "preparation differente de celle du premier modele charge"
                continue
        entree = {}
        entree["famille"] = "arbres_sans_origine"
        entree["objet"] = inf.regler_un_coeur(artefact["modele"])  # une ligne par appel : un seul coeur suffit
        entree["feature_cols"] = list(artefact["feature_cols"])
        entree["fenetre_variables"] = int(artefact["fenetre_variables"])
        entree["familles"] = list(artefact["familles"])
        entree["calibration_intervalle"] = artefact["calibration_intervalle"]
        entree["chemin"] = chemin
        entree["date"] = artefact["date_entrainement"]
        description = f"{LIBELLES[modele]}, {artefact['fenetre_variables']} derniers cycles, variables : derniere valeur lissee"
        for famille in artefact["familles"]:
            description = description + ", " + famille
        entree["description"] = description
        entree["metriques_cv"] = artefact.get("metriques_cv", {})
        disponibles[modele] = entree

    resultat = {}
    resultat["sous_jeu"] = sous_jeu
    resultat["modeles"] = disponibles
    resultat["indisponibles"] = indisponibles
    resultat["contexte"] = contexte
    resultat["messages"] = []
    resultat["duree_chargement_s"] = float(time.perf_counter() - debut)
    return resultat


def verifier_mesures_sans_origine(mesures):
    """
    Verifie et met en ordre les mesures d'UN moteur : le numero de cycle sert seulement a ordonner les lignes.

    Contrairement a src/inference.verifier_mesures, les cycles n'ont pas a partir de 1 ni a etre consecutifs : un
    moteur suivi en cours de vie commence a son age reel.

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures brutes au format C-MAPSS (colonnes de src/preprocessing.COLUMNS).

    Returns
    -------
    pandas.DataFrame
        Une copie triee par time_cycles, index 0..n-1.

    Raises
    ------
    ValueError
        Si une colonne manque, s'il n'y a aucune ligne, plus de inf.NB_MAX_CYCLES_FICHIER lignes ni plus d'un moteur,
        si une valeur manque ou n'est pas finie, ou si deux lignes ont le meme numero de cycle.
    """
    manquantes = []
    for colonne in COLUMNS:
        if colonne not in mesures.columns:
            manquantes.append(colonne)
    if len(manquantes) > 0:
        raise ValueError(f"Colonnes manquantes dans les mesures : {', '.join(manquantes)}.")
    if len(mesures) == 0:
        raise ValueError("Aucune mesure.")
    if len(mesures) > inf.NB_MAX_CYCLES_FICHIER:
        raise ValueError(f"{len(mesures)} lignes : au plus {inf.NB_MAX_CYCLES_FICHIER} cycles attendus pour un moteur.")
    if mesures["unit_number"].nunique() != 1:
        raise ValueError("Les mesures doivent décrire un seul moteur.")
    valeurs = mesures[COLUMNS].to_numpy(dtype=float)
    if not np.all(np.isfinite(valeurs)):
        raise ValueError("Les mesures contiennent une valeur manquante ou non finie.")
    triees = mesures.sort_values("time_cycles", kind="stable").reset_index(drop=True)
    if triees["time_cycles"].duplicated().any():
        raise ValueError("Deux lignes ont le même numéro de cycle.")
    return triees


def nb_regimes_et_inconnues(mesures, centres):
    """
    Nombre de regimes de vol distincts visites par un moteur, et nombre de lignes qui ne ressemblent a aucun regime.

    Chaque ligne est affectee au centre de regime le plus proche (distance euclidienne sur op_setting_1 a 3) ; si
    ce centre est a plus de DISTANCE_MAX_CENTRE, la ligne est « inconnue » et ne compte dans aucun regime.

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures brutes (colonnes de reglages operatoires).
    centres : numpy.ndarray
        Les centres des regimes (nombre de regimes x 3), appris par la preparation du projet.

    Returns
    -------
    (int, int)
        Le nombre de regimes connus visites, et le nombre de lignes inconnues.
    """
    reglages = mesures[COLONNES_REGLAGES].to_numpy(dtype=float)
    regimes_vus = set()
    nb_inconnues = 0
    for ligne in reglages:
        distances = np.sqrt(((centres - ligne) ** 2).sum(axis=1))  # distance de la ligne a chaque centre
        plus_proche = int(np.argmin(distances))
        if float(distances[plus_proche]) <= DISTANCE_MAX_CENTRE:
            regimes_vus.add(plus_proche)
        else:
            nb_inconnues = nb_inconnues + 1
    return len(regimes_vus), nb_inconnues


def centres_regimes_reference():
    """
    Les six centres de regimes de vol appris par la preparation du projet (K-Means, graine 42) sur FD004.

    Ce sont les centres que les modeles de FD004 utilisent. On les LIT d'abord dans l'artefact FD004 versionne
    (contexte["kmeans"] : identiques a 1e-14 pres a un nouvel apprentissage) ; seulement si cet artefact est absent
    ou illisible, on les reapprend avec la meme fonction et la meme graine que la preparation (src/sous_jeux.py
    `apprendre_regimes`, environ une seconde, et il faut alors data/ sur le disque). Gardes une fois par processus.

    Returns
    -------
    numpy.ndarray
        Tableau 6 x 3 des centres (op_setting_1, 2 et 3).
    """
    if "centres" not in _CENTRES_REGIMES:
        kmeans = None
        modeles_six = charger_modeles_sans_origine(SOUS_JEU_SIX_REGIMES)
        if modeles_six["contexte"] is not None:
            kmeans = modeles_six["contexte"]["kmeans"]
        if kmeans is None:
            nb_regimes = DESCRIPTION_SOUS_JEUX[SOUS_JEU_SIX_REGIMES]["nb_regimes"]
            kmeans = apprendre_regimes(charger_sous_jeu(SOUS_JEU_SIX_REGIMES, "train"), nb_regimes)
        _CENTRES_REGIMES["centres"] = np.array(kmeans.cluster_centers_, dtype=float)
    return _CENTRES_REGIMES["centres"]


def detecter_sous_jeu(mesures, centres=None):
    """
    Propose le modele le plus general compatible avec des mesures quelconques, en comptant les regimes de vol.

    REGLE. On range chaque ligne dans le regime de vol le plus proche (les six regimes de la preparation du projet :
    reglages op_setting_1 a 3). Puis :
    - au moins 2 regimes visites -> FD004 (six regimes, deux modes de panne) ;
    - un seul regime visite et au moins 10 cycles -> FD003 (un regime, deux modes de panne) ;
    - un seul regime visite et moins de 10 cycles -> AMBIGU : un moteur a six regimes peut n'en avoir encore visite
      qu'un seul (avec 5 cycles, 1 fois sur 1300 environ ; avec 2 cycles, 1 fois sur 6). On propose FD004, le plus
      general, et on le dit (son cout sur un moteur a un seul regime est mesure : scripts/entrainer_sans_origine.py,
      paires FD004 sur FD001 et FD004 sur FD003) ;
    - plus de 10 % de lignes loin de tout regime connu -> AMBIGU aussi (reglages hors de ce que le projet a vu).
    LIMITES : le mode de panne n'est pas detectable ici ; FD001 et FD002 (un seul mode de panne) ne sont jamais
    proposes, parce que FD003 et FD004 les contiennent (a verifier : scripts/entrainer_sans_origine.py).

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures brutes d'un moteur ou d'une flotte (colonnes de reglages operatoires), au moins une ligne.
    centres : numpy.ndarray ou None, optionnel
        Les centres des regimes (None : `centres_regimes_reference`). Sert surtout aux tests.

    Returns
    -------
    dict
        "sous_jeu" ("FD003" ou "FD004"), "nb_regimes" (regimes connus visites), "raison" (phrase), "ambigu" (bool).

    Raises
    ------
    ValueError
        Si les mesures sont vides ou sans colonnes de reglages.
    """
    for colonne in COLONNES_REGLAGES:
        if colonne not in mesures.columns:
            raise ValueError(f"Colonne de reglage absente : {colonne}.")
    if len(mesures) == 0:
        raise ValueError("Aucune mesure : impossible de compter les régimes de vol.")
    if centres is None:
        centres = centres_regimes_reference()
    nb_cycles = int(len(mesures))
    nb_regimes, nb_inconnues = nb_regimes_et_inconnues(mesures, np.asarray(centres, dtype=float))

    resultat = {}
    resultat["nb_regimes"] = int(nb_regimes)
    resultat["ambigu"] = False
    part_inconnues = nb_inconnues / nb_cycles
    if part_inconnues > PART_MAX_LIGNES_INCONNUES:
        resultat["sous_jeu"] = SOUS_JEU_SIX_REGIMES
        resultat["ambigu"] = True
        resultat["raison"] = (f"{nb_inconnues} lignes sur {nb_cycles} ont des réglages de vol qui ne ressemblent à aucun "
                              f"des six régimes connus : détection ambiguë, {SOUS_JEU_SIX_REGIMES} proposé (le plus général).")
    elif nb_regimes >= 2:
        resultat["sous_jeu"] = SOUS_JEU_SIX_REGIMES
        resultat["raison"] = (f"{nb_regimes} régimes de vol distincts sur {nb_cycles} cycles : "
                              f"{SOUS_JEU_SIX_REGIMES} (six régimes, deux modes de panne).")
    elif nb_cycles >= NB_MIN_CYCLES_REGIMES:
        resultat["sous_jeu"] = SOUS_JEU_UN_REGIME
        resultat["raison"] = (f"un seul régime de vol sur {nb_cycles} cycles : "
                              f"{SOUS_JEU_UN_REGIME} (un régime, deux modes de panne).")
    else:
        resultat["sous_jeu"] = SOUS_JEU_SIX_REGIMES
        resultat["ambigu"] = True
        resultat["raison"] = (f"un seul régime de vol vu, mais seulement {nb_cycles} cycles (moins de "
                              f"{NB_MIN_CYCLES_REGIMES}) : un moteur à six régimes peut n'en avoir visité qu'un. "
                              f"{SOUS_JEU_SIX_REGIMES} proposé (le plus général ; son coût sur un moteur à un seul "
                              f"régime est mesuré dans docs/resultats/sans_origine/, étape « vérification »).")
    return resultat


def avertissements_regimes(mesures, sous_jeu):
    """
    Avertit si le nombre de regimes de vol du fichier ne correspond pas au sous-jeu choisi.

    Conseil seulement : le fichier n'est jamais refuse ici. Aucun avertissement si le fichier a moins de 10 cycles
    (regimes non comptables) ou si les centres de reference ne sont pas lisibles (fichiers du train absents).

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures brutes d'un moteur.
    sous_jeu : str
        Le sous-jeu choisi par l'appelant.

    Returns
    -------
    list de str
        Zero ou un message.
    """
    if len(mesures) < NB_MIN_CYCLES_REGIMES:
        return []
    try:
        detection = detecter_sous_jeu(mesures)
    except (OSError, ValueError):  # fichiers du train absents : on ne conseille rien
        return []
    nb_regimes_attendu = DESCRIPTION_SOUS_JEUX[sous_jeu]["nb_regimes"]
    message = []
    if detection["ambigu"]:
        return message
    if nb_regimes_attendu == 1 and detection["nb_regimes"] >= 2:
        message.append(f"Le fichier visite {detection['nb_regimes']} régimes de vol alors que {sous_jeu} n'en a qu'un : "
                       f"essayer {SOUS_JEU_SIX_REGIMES}.")
    if nb_regimes_attendu > 1 and detection["nb_regimes"] == 1:
        message.append(f"Le fichier reste dans un seul régime de vol sur {len(mesures)} cycles alors que {sous_jeu} en a "
                       f"six : essayer {SOUS_JEU_UN_REGIME}.")
    return message


def ligne_variables_dernier_cycle(preparees, capteurs, entree, cache=None):
    """
    Variables lues par UN modele sans origine au dernier cycle de chaque moteur des mesures preparees.

    C'est la construction de `predire_sans_origine`, extraite pour que l'explication des arbres sans origine
    (src/explicabilite.py) decrive EXACTEMENT la ligne qui produit la prediction.

    Parameters
    ----------
    preparees : pandas.DataFrame
        Les mesures preparees par `appliquer_preparation` (un ou plusieurs moteurs, cycles dans l'ordre).
    capteurs : list de str
        Les capteurs gardes (`contexte["capteurs"]`).
    entree : dict
        La description du modele (`charger_modeles_sans_origine`, cle "modeles") : "fenetre_variables", "feature_cols".
    cache : dict ou None, optionnel
        Taille de fenetre -> variables deja calculees ; rempli ici. Evite de recalculer les variables quand
        plusieurs modeles partagent la meme fenetre. None : rien n'est garde.

    Returns
    -------
    pandas.DataFrame
        Une ligne par moteur (son dernier cycle), colonnes = `entree["feature_cols"]` dans l'ordre du modele.
    """
    if cache is None:
        cache = {}
    fenetre = entree["fenetre_variables"]
    if fenetre not in cache:
        cache[fenetre] = calculer_variables(preparees, capteurs, fenetre, derniers_seulement=True)
    return cache[fenetre][entree["feature_cols"]]


def predire_sans_origine(mesures, sous_jeu, modeles=None):
    """
    RUL predite au DERNIER cycle observe de mesures quelconques, sans savoir quand le moteur a commence a voler.

    Etapes : (1) mesures triees par time_cycles (le numero n'est jamais lu ensuite) ; (2) preparation apprise sur
    le train du sous-jeu (regime, normalisation, lissage causal) ; (3) variables des W derniers cycles lisses ;
    (4) chaque modele predit (RUL ramenee a >= 0) ; (5) intervalle calibre par tranche et alerte.

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures brutes d'UN moteur au format C-MAPSS (unit_number, time_cycles, op_setting_1..3, sensor_1..21),
        deja validees par src/inference.lire_fichier_mesures (les cycles n'ont pas a partir de 1).
    sous_jeu : str
        "FD001" a "FD004" : le modele a utiliser (voir `detecter_sous_jeu` pour un fichier de sous-jeu inconnu).
    modeles : dict ou None, optionnel
        Le resultat de `charger_modeles_sans_origine` (None : charge ici, a eviter dans une boucle).

    Returns
    -------
    dict
        "sous_jeu", "nb_cycles_recus" (int), "predictions" (cle -> RUL en cycles), "intervalles" (cle ->
        {"bas", "haut", "nature": "calibre"}), "alertes" (cle -> bool : RUL predite <= SEUIL_ALERTE_DEFAUT, 30 cycles),
        "avertissements" (list de str), "fiabilite" ({"fiable", "nb_vols", "nb_vols_min", "raison"} : « peu fiable »
        sous NB_VOLS_MIN_FIABLE vols observes, voir `evaluer_fiabilite`), "mode" ("sans_origine"), et "temps_ms" (float).

    Raises
    ------
    ValueError
        Erreur du CLIENT : mesures invalides, sous-jeu inconnu ou different de celui des modeles, prediction non finie.
    RuntimeError
        Erreur du SERVEUR : aucun modele disponible pour ce sous-jeu. Le message ne contient aucun chemin ; le detail
        est dans modeles["indisponibles"] (et "chemin" dans chaque modele charge) : ces deux informations ne
        doivent JAMAIS etre renvoyees a un client, seulement ecrites dans le journal du serveur.
    """
    debut = time.perf_counter()
    verifier_sous_jeu(sous_jeu)
    if modeles is None:
        modeles = charger_modeles_sans_origine(sous_jeu)
    if modeles["sous_jeu"] != sous_jeu:
        raise ValueError(f"Modèles chargés pour {modeles['sous_jeu']}, pas pour {sous_jeu}.")
    if len(modeles["modeles"]) == 0:
        # le detail (avec des chemins) reste dans modeles["indisponibles"], pour le journal du serveur seulement
        raise RuntimeError(f"Modèles sans origine indisponibles pour {sous_jeu}.")

    propres = verifier_mesures_sans_origine(mesures)
    avertissements = []

    # preparation du moteur : exactement celle du projet (regime, normalisation, lissage causal), transform seul
    preparees = appliquer_preparation(modeles["contexte"], propres)
    capteurs = modeles["contexte"]["capteurs"]

    predictions = {}
    intervalles = {}
    alertes = {}
    variables_par_fenetre = {}  # une seule fois par taille de fenetre
    fenetre_max = 0
    for cle in modeles["modeles"]:
        entree = modeles["modeles"][cle]
        fenetre = entree["fenetre_variables"]
        fenetre_max = max(fenetre_max, fenetre)
        ligne = ligne_variables_dernier_cycle(preparees, capteurs, entree, variables_par_fenetre)
        sortie = np.asarray(entree["objet"].predict(ligne), dtype=float)
        if sortie.shape != (1,) or not np.isfinite(sortie[0]):
            raise ValueError(f"Prédiction inexploitable de {LIBELLES[cle]} : {sortie}.")
        prediction = float(max(sortie[0], 0.0))
        predictions[cle] = prediction
        calibration = entree["calibration_intervalle"]
        bas, haut = calcul_intervalle.intervalle_arbres(prediction, calibration["demi_largeurs"],
                                                         tuple(calibration["bornes_tranches"]))
        intervalles[cle] = {"bas": bas, "haut": haut, "nature": "calibre"}
        alertes[cle] = bool(prediction <= SEUIL_ALERTE_DEFAUT)

    nb_cycles = int(len(propres))
    # le numero de cycle ne sert qu'a ordonner : des cycles manquants ne changent pas le calcul (la pente est par
    # ligne, pas par cycle), mais le moteur n'a alors pas ete suivi a chaque vol : on le dit
    ecarts_cycles = np.diff(propres["time_cycles"].to_numpy(dtype=float))
    if len(ecarts_cycles) > 0 and np.any(ecarts_cycles != 1.0):
        avertissements.append("Des numéros de cycle manquent (écart différent de 1) : les variables sont calculées ligne "
                              "par ligne, comme si les cycles reçus étaient consécutifs.")
    cycles_utiles = fenetre_max + FENETRE_LISSAGE - 1
    if nb_cycles < cycles_utiles:
        avertissements.append(
            f"Seulement {nb_cycles} cycles reçus : les variables des {fenetre_max} derniers cycles (lissés sur "
            f"{FENETRE_LISSAGE}) demandent {cycles_utiles} cycles pour être complètes. Avec un suivi aussi court, "
            f"un moteur déjà usé est hors de ce que le modèle a vu : prudence."
        )
    fiabilite = evaluer_fiabilite(nb_cycles)
    if not fiabilite["fiable"]:
        avertissements.append(fiabilite["raison"])  # le texte reste dans « avertissements » : les lecteurs actuels le voient
    for message in avertissements_regimes(propres, sous_jeu):
        avertissements.append(message)

    resultat = {}
    resultat["sous_jeu"] = sous_jeu
    resultat["nb_cycles_recus"] = nb_cycles
    resultat["predictions"] = predictions
    resultat["intervalles"] = intervalles
    resultat["alertes"] = alertes
    resultat["avertissements"] = avertissements
    resultat["fiabilite"] = fiabilite
    resultat["mode"] = MODE
    resultat["temps_ms"] = float(1000.0 * (time.perf_counter() - debut))
    return resultat

