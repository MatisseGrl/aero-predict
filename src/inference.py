"""
Inference EN DIRECT : la RUL d'UN moteur, au cycle t, calculee a partir de ses seules mesures brutes 1..t.

Pourquoi ce module ? Les fichiers sorties/predictions/ contiennent des predictions calculees a l'avance pour
tous les cycles de tous les moteurs test. Pour une demonstration, on veut au contraire montrer le modele en
train de travailler : on lui donne un moteur qu'il n'a jamais vu (jeu de TEST), les mesures arrivent cycle
par cycle, et a chaque cycle t on prepare les mesures 1..t avec ce qui a ete appris sur le TRAIN, puis on
predit. Rien n'est lu dans un fichier de predictions, rien n'est reappris.

Interface publique (utilisee par l'application et par le notebook 05) :

- `charger_modeles(sous_jeu)` : prepare le sous-jeu (parametres appris sur train_FD00X : regimes, capteurs
  retires, min / max des capteurs), recharge les modeles a une ligne par cycle (reference naive, Random Forest,
  XGBoost, LightGBM : models/<SOUS_JEU>__<modele>.joblib, entraines et sauvegardes s'ils manquent,
  exactement comme les modeles finaux de scripts/generer_predictions_arbres.py) et les deux reseaux du
  notebook 04h (models/04h/<SOUS_JEU>__<lstm|cnn1d>_g<graine>.pt, reglages Optuna confirmes ; le LSTM est la
  moyenne de 5 reseaux, graines 42 a 46, le modele retenu ; jamais reentraines ici : un fichier absent rend
  seulement le modele indisponible, avec un message clair). Sur demande (`modeles=MODELES_DEMO`, ce que fait
  la demo Streamlit), aussi le LSTM seul "lstm_1_reseau" (graine 42, meme fichier de poids que la graine 42 de
  l'ensemble ; correspondance cle -> type de reseau et graines : RESEAUX_DEMO) ;
- `mesures_moteur_test(sous_jeu, moteur)` et `tirer_moteur_test(sous_jeu, graine)` : les mesures brutes d'un
  moteur du jeu de test, et sa RUL vraie au dernier cycle (RUL_FD00X.txt) ;
- `lire_fichier_mesures(contenu, sous_jeu=None)` : lit et valide un fichier de mesures importe (format C-MAPSS
  brut ou CSV) ; avec `sous_jeu`, refuse toute mesure hors de la plage du train elargie de
  MARGE_PLAGE_ENTRAINEMENT ;
- `predire_au_cycle(inference, mesures, cycle, modeles=None, moteur=None)` : la RUL predite par chaque modele au
  cycle t, et le temps de calcul en millisecondes ; avec `moteur`, un evenement "prediction" par modele est ecrit
  dans le journal (src/journal.py ; `charger_modeles` y ecrit aussi un evenement "chargement_modeles") ;
  Le resultat porte aussi "intervalles" : pour chaque modele qui en a un, l'intervalle autour de sa prediction
  (arbres : demi-largeurs calibrees en validation croisee, lues dans docs/resultats/intervalles/ par
  `lire_calibration_intervalles` ; ensemble de 5 LSTM : meme methode, calibree sur ses predictions hors pli ; voir
  src/intervalle.py). Sans fichier de calibration, pas d'intervalle calibre : les arbres n'en ont aucun, le LSTM garde
  l'enveloppe de ses 5 reseaux, non calibree ; un message clair ("message_intervalle"), jamais d'erreur ;
- `predire_trajectoire(inference, mesures)` : `predire_au_cycle` repete a chaque cycle (une troncature par cycle) ;
- `verite_moteur(mesures, rul_finale)` : la RUL vraie a chaque cycle (connue apres coup seulement) ;
- `ecarts_aux_predictions_precalculees(...)` : compare l'inference en direct aux fichiers precalcules ;
- `preuve_anti_triche(inference, mesures, cycle, moteur)` : au cycle t, la prediction avec les vraies mesures,
  avec les vols futurs multiplies par 1000, avec les vols futurs effaces, et la valeur du fichier precalcule
  (bouton "Saboter les vols futurs" de la demo ET test `test_cycles_futurs_sans_effet` : la meme fonction).

Calcul sur un seul coeur. Charger PyTorch et XGBoost / LightGBM dans le meme processus a deja bloque la suite
de tests (deux bibliotheques OpenMP de calcul parallele, attente infinie dans __kmp_join_barrier, voir
src/deep_learning.py). Ici : (1) xgboost est toujours importe AVANT torch (ordre des imports ci-dessous) ;
(2) PyTorch calcule sur 1 coeur, avec 1 fil "inter-operations" (`configurer_calcul_un_coeur`) ; (3) les modeles a
arbres predisent sur 1 coeur (`n_jobs=1` apres chargement : une prediction ligne a ligne ne change pas avec le nombre
de coeurs). Aucune region parallele OpenMP n'est donc ouverte par
l'inference en direct. L'application fixe en plus OMP_NUM_THREADS=1 au demarrage (app/tableau_de_bord.py).
"""

import datetime
import hashlib
import importlib.util
import json
import os
import pickle
import platform
import random
import time

import cloudpickle
import joblib
import numpy as np
import pandas as pd
import lightgbm
import sklearn
import xgboost

# ORDRE DES IMPORTS VOULU (ne pas le "ranger") : les modules du projet chargent xgboost et lightgbm (donc leur
# bibliotheque OpenMP) AVANT PyTorch ; dans l'ordre inverse, un XGBoost multi-coeurs lance ensuite dans le
# meme processus peut planter (constate le 2026-11-04, voir src/deep_learning.py).
from src.config_modele import RACINE_DEPOT, construire_fabrique_depuis_config, convertir_en_types_python, decrire_config
from src.contrat_predictions import MODELES_CONNUS, SOUS_JEUX, calculer_rul_vraie, lire_predictions
from src import intervalle as calcul_intervalle
from src import journal
from src.features import ajouter_ecart_etat_initial, construire_liste_features
from src.preprocessing import COLUMNS
from src.sous_jeux import appliquer_preparation, charger_rul_sous_jeu, charger_sous_jeu, preparer_sous_jeu

# src.deep_learning importe torch (apres xgboost, voir ci-dessus) et regle deja PyTorch sur 1 coeur
from src.deep_learning import (  # noqa: E402
    NOM_COLONNE_TIME_CYCLES_ECHELLE,
    ajouter_time_cycles_echelle,
    appliquer_min_max,
    charger_modele,
    construire_fenetres,
    predire,
)
from src.optimisation_reseaux import ENSEMBLES_RETENUS  # noqa: E402  (reseaux retenus au notebook 04h)

import torch  # noqa: E402  (apres les modules du projet, voir ci-dessus)

# ---------------------------------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------------------------------

# les six modeles EVALUES (Phase 4), dans l'ordre d'affichage (memes cles et meme ordre que src/contrat_predictions.py)
# modeles a une ligne de features par cycle (scripts/generer_predictions_arbres.py) : reentraines ici s'ils manquent
MODELES_ARBRES = ["reference_naive", "random_forest", "xgboost_phase3", "lightgbm"]
# les deux reseaux evalues (notebooks de resultats, src/evaluation_sous_jeu.py) ; jamais reentraines ici (poids
# produits par scripts/sauvegarder_poids_04h.py). Cette liste ne change pas : les notebooks de resultats lisent,
# pour chacun, un fichier docs/resultats/04h/..._confirmation_<cle>.json
MODELES_RESEAUX = ["lstm", "cnn1d"]
# reseau montre SEULEMENT par la demo, pour comparer « 1 LSTM » et « 5 LSTM » (ajoute le 2026-11-11) : un seul des
# 5 LSTM de l'ensemble, sans nouvel entrainement. Il n'entre pas dans l'evaluation de la Phase 4 (ce n'est pas un
# modele retenu : l'ensemble l'a battu en validation croisee, notebook 04h)
MODELES_RESEAUX_COMPARAISON = ["lstm_1_reseau"]

# Reseaux de la demo : ceux du notebook 04h (reglages Optuna confirmes), dans models/04h/. Le LSTM affiche est la
# moyenne simple des 5 graines retenues (ENSEMBLES_RETENUS, src/optimisation_reseaux.py) ; le CNN 1D est la
# configuration retenue avec la graine 42 (celle que la regle de confirmation a comparee). Les anciens reseaux du
# notebook 03b ne sont plus utilises (archives dans models/archive_03b/ et sorties/predictions_archive_03b/).
SOUS_DOSSIER_RESEAUX = "04h"
GRAINES_CNN_DEMO = [42]
# le LSTM seul de la demo : la graine 42, celle que la regle de l'ensemble a comparee a la moyenne des 5
# (docs/resultats/04h/04h*_ensemble.json, "membres" / "lstm_g42") ; son fichier de poids existe deja
GRAINES_LSTM_1_RESEAU = [42]

# Correspondance EXPLICITE (le seul endroit ou elle est ecrite) : cle d'un reseau de la demo -> type de reseau
# reellement charge et graines moyennees.
# - "type_reseau" : l'architecture ("lstm" ou "cnn1d" de src/deep_learning.py), donc aussi le nom des fichiers de
#   poids models/04h/<SOUS_JEU>__<type_reseau>_g<graine>.pt et la configuration de src/optimisation_reseaux.py
#   (CONFIGS_RESEAUX_RETENUES). Exemple : "lstm_1_reseau" charge FD001__lstm_g42.pt, PAS un fichier
#   FD001__lstm_1_reseau_g42.pt (qui n'existe pas) ;
# - "graines" : la liste des graines moyennees ; None veut dire « celles de ENSEMBLES_RETENUS pour ce sous-jeu ».
RESEAUX_DEMO = {}
RESEAUX_DEMO["lstm"] = {"type_reseau": "lstm", "graines": None}  # moyenne des 5 LSTM retenus
RESEAUX_DEMO["lstm_1_reseau"] = {"type_reseau": "lstm", "graines": GRAINES_LSTM_1_RESEAU}  # un seul LSTM
RESEAUX_DEMO["cnn1d"] = {"type_reseau": "cnn1d", "graines": GRAINES_CNN_DEMO}  # un seul CNN 1D

# tous les reseaux que la demo sait charger, dans l'ordre d'affichage du contrat (lstm, lstm_1_reseau, cnn1d)
MODELES_RESEAUX_DEMO = []
for _cle in MODELES_CONNUS:  # ordre de src/contrat_predictions.py
    if _cle in RESEAUX_DEMO:
        MODELES_RESEAUX_DEMO.append(_cle)

# les six modeles evalues : valeur par defaut de `charger_modeles` (notebooks de resultats, evaluation)
MODELES_INFERENCE = []
for _cle in MODELES_ARBRES:
    MODELES_INFERENCE.append(_cle)
for _cle in MODELES_RESEAUX:
    MODELES_INFERENCE.append(_cle)

# tous les modeles de la demo Streamlit (les six evalues + le LSTM seul), dans l'ordre d'affichage
MODELES_DEMO = []
for _cle in MODELES_ARBRES:
    MODELES_DEMO.append(_cle)
for _cle in MODELES_RESEAUX_DEMO:
    MODELES_DEMO.append(_cle)

# dossier des modeles entraines (fichiers ignores par git) ; une variable d'environnement peut le remplacer
# (utile aux tests automatiques, qui ecrivent des modeles legers dans un dossier temporaire)
DOSSIER_MODELES_DEFAUT = os.path.join(RACINE_DEPOT, "models")
VARIABLE_ENV_DOSSIER_MODELES = "AERO_PREDICT_DOSSIER_MODELES"

# le script qui produit les predictions precalculees des arbres : on lui emprunte sa recette d'entrainement
CHEMIN_SCRIPT_ARBRES = os.path.join(RACINE_DEPOT, "scripts", "generer_predictions_arbres.py")

# Copie versionnee (4 lignes) du choix des features sur FD001 : sorties/ n'est pas versionne, donc absent d'une image Docker.
# Elle ne sert qu'EN SECOURS, quand sorties/resultats/05_arbres_choix_features.csv n'existe pas ; ce dernier garde la priorite.
CHEMIN_CHOIX_FEATURES_SECOURS = os.path.join(RACINE_DEPOT, "models", "origine_connue", "05_arbres_choix_features.csv")

# format des artefacts des modeles a arbres : a incrementer si leur contenu change (un ancien sera reentraine)
VERSION_FORMAT_ARTEFACT = 1

# limites d'un fichier de mesures importe (protection contre un fichier enorme ou qui n'est pas un moteur)
TAILLE_MAX_FICHIER_OCTETS = 1_000_000  # 1 Mo : un moteur C-MAPSS fait au plus quelques dizaines de ko
NB_MAX_CYCLES_FICHIER = 1000  # le plus long moteur des quatre jeux d'entrainement a 543 cycles

# Garde-fou d'entree : une mesure importee doit rester dans la plage observee a l'entrainement du sous-jeu, elargie
# de cette marge (part de l'etendue max - min du train, de chaque cote). Mesure du 2026-12-08 sur les 707 moteurs de
# test des 4 sous-jeux : la pire sortie de plage d'une mesure de test est 9,1 % de l'etendue (FD003, sensor_17),
# donc 50 % ne rejette aucun moteur de test et rejette pourtant un capteur x 1000 (1 000 fois l'etendue).
MARGE_PLAGE_ENTRAINEMENT = 0.5
# colonnes verifiees : les 3 reglages de vol et les 21 capteurs (une colonne constante sur le train n'a pas de plage)
COLONNES_PLAGE = COLUMNS[2:]  # apres unit_number et time_cycles

# tolerance des comparaisons d'empreinte de preparation (reels recalcules : K-Means peut varier au dernier chiffre)
TOLERANCE_EMPREINTE = 1e-9

# Les reseaux calculent en float32. Le meme reseau, sur la meme fenetre, ne donne pas exactement le meme
# resultat au dernier chiffre selon le NOMBRE de fenetres calculees ensemble : pour un petit lot, la
# bibliotheque de calcul de PyTorch decoupe autrement les multiplications, donc additionne dans un autre
# ordre. Mesure du 2026-11-04 sur cette machine (500 fenetres par sous-jeu et par reseau) : une fenetre
# seule s'ecarte des fichiers precalcules (calcules par lots de 2048) de 9e-5 cycle au plus ; des lots de 32
# ou 48 fenetres, de 1,5e-5 au plus ; des lots de 64 fenetres ou plus donnent le meme resultat (ecart de
# 3e-14, l'arrondi d'ecriture du CSV). On calcule donc la fenetre du cycle t dans un lot de TAILLE_LOT_RESEAU
# COPIES D'ELLE-MEME : aucune autre donnee n'entre dans le calcul (ni autre moteur, ni futur) et le resultat
# est exactement celui du calcul en lot (verifie par tests/test_anti_triche.py). Cout mesure : 2,5 ms (LSTM)
# et 13 ms (CNN 1D) par cycle, au lieu de 0,4 et 0,2 ms pour une fenetre seule.
TAILLE_LOT_RESEAU = 64

# les tests automatiques qui prouvent l'absence de triche (noms affiches par l'application)
TEST_EGALITE_PRECALCULE = "tests/test_anti_triche.py::test_direct_egal_precalcule"
TEST_CYCLES_FUTURS = "tests/test_anti_triche.py::test_cycles_futurs_sans_effet"

# Preuve anti-triche (`preuve_anti_triche`) : la MEME fonction sert a la demo (bouton "Saboter les vols futurs") et
# au test TEST_CYCLES_FUTURS : ce que le jury voit a l'ecran est exactement ce que le test verifie.
# colonnes sabotees : les 3 reglages et les 21 capteurs (unit_number et time_cycles restent intacts, sinon on ne
# saurait plus quel vol est "le futur")
COLONNES_SABOTEES = []
for _colonne in COLUMNS:  # ordre du fichier brut (src/preprocessing.py)
    if _colonne.startswith("op_setting_") or _colonne.startswith("sensor_"):
        COLONNES_SABOTEES.append(_colonne)
# premier sabotage : les vols futurs multiplies par 1000 (un modele qui les lirait changerait completement d'avis)
FACTEUR_SABOTAGE = 1000.0
# les deux sabotages, dans l'ordre d'affichage : "x1000" (multiplies par FACTEUR_SABOTAGE) et "efface" (NaN)
MODES_SABOTAGE = ["x1000", "efface"]
# ecart maximal admis entre la prediction en direct et le fichier precalcule (en cycles ; voir TAILLE_LOT_RESEAU)
TOLERANCE_PRECALCULE = 1e-4

# capteur trace par le graphique de la preuve : le premier de cette liste qui est garde par la preparation du
# sous-jeu (un capteur constant, retire par la Phase 1, ne montrerait rien). sensor_11 (pression en sortie du
# compresseur haute pression) monte nettement avec l'usure sur FD001 (docs/01_eda_preparation.md, figure du lissage)
CAPTEURS_PREUVE_PREFERES = ["sensor_11", "sensor_4", "sensor_15", "sensor_7", "sensor_12", "sensor_2", "sensor_3"]
# nom affiche des capteurs de la liste ci-dessus (grandeurs physiques de Saxena et al. 2008, tableau 2)
LIBELLES_CAPTEURS = {
    "sensor_2": "température en sortie du compresseur basse pression",
    "sensor_3": "température en sortie du compresseur haute pression",
    "sensor_4": "température en sortie de la turbine basse pression",
    "sensor_7": "pression totale en sortie du compresseur haute pression",
    "sensor_11": "pression statique en sortie du compresseur haute pression",
    "sensor_12": "rapport débit de carburant / pression",
    "sensor_15": "taux de dilution du moteur",
}

# Intervalle autour de la RUL predite (src/intervalle.py, scripts/calibrer_intervalles.py) : les demi-largeurs des
# modeles a arbres sont LUES dans ces fichiers versionnes (ce sont les donnees brutes de la mesure), jamais recalculees ici
DOSSIER_INTERVALLES = os.path.join(RACINE_DEPOT, "docs", "resultats", "intervalles")
# modeles a arbres qui ont un intervalle calibre (pas la reference naive : une moyenne constante n'a rien a calibrer)
MODELES_INTERVALLE_ARBRES = ["random_forest", "xgboost_phase3", "lightgbm"]
# modeles dont l'intervalle est calibre (les arbres, plus l'ensemble de 5 LSTM calibre sur ses predictions hors pli)
MODELES_INTERVALLE_CALIBRE = MODELES_INTERVALLE_ARBRES + ["lstm"]

# cache du module "script des arbres" (charge une seule fois)
_MODULE_SCRIPT_ARBRES = None

# cache des plages d'entrainement : sous-jeu -> {colonne -> (minimum train, maximum train)}
_PLAGES_ENTRAINEMENT = {}

# cache des colonnes constantes a l'entrainement : sous-jeu -> {colonne -> valeur constante}
_CONSTANTES_ENTRAINEMENT = {}

# une colonne constante a l'entrainement n'est pas refusee ; elle donne un avertissement si la valeur s'ecarte
# de la constante de plus de cette fraction de max(|constante|, 1). Valeur choisie a priori (comme la marge de
# 50 % des plages), pas d'apres le jeu de test : celui-ci ne sert qu'a verifier l'absence de faux avertissement.
SEUIL_ECART_CONSTANTE = 0.05  # 5 % (sensor_1 : +-26 autour de 518,67 ; sensor_16 : +-0,05 autour de 0,03)

# sous-jeux a six regimes de vol (les reglages op_setting_1 et 2 prennent six couples de valeurs) ; FD001 et FD003
# n'ont qu'un regime (op_setting_1 reste a +-0,01 de 0)
SOUS_JEUX_SIX_REGIMES = ("FD002", "FD004")
# un fichier de FD002/FD004 d'au moins ce nombre de cycles doit montrer plusieurs regimes (etendue de op_setting_1
# d'au moins ETENDUE_MIN_SIX_REGIMES). Seuil fixe a priori (6 regimes tires au hasard : 10 cycles tous dans le meme
# regime, environ une chance sur 10 millions) ; verifie ensuite sur les premiers 10 cycles de chaque moteur des
# quatre fichiers FD002/FD004 : aucun faux rejet. Avec 3 cycles, 6 a 9 moteurs sur 250 seraient rejetes a tort.
NB_MIN_CYCLES_SIX_REGIMES = 10
ETENDUE_MIN_SIX_REGIMES = 1.0


class ErreurFichierMesures(ValueError):
    """
    Fichier de mesures importe invalide : le message (en francais) dit quoi corriger.

    C'est une ValueError : le code qui attrape deja les ValueError l'attrape aussi.
    """


# ---------------------------------------------------------------------------------------------------
# Calcul sur un seul coeur (torch + xgboost dans le meme processus, sans blocage)
# ---------------------------------------------------------------------------------------------------

def configurer_calcul_un_coeur():
    """
    Regle PyTorch sur 1 coeur de calcul et 1 fil "inter-operations", et renvoie les reglages en vigueur.

    `torch.set_num_threads(1)` : aucune operation PyTorch n'ouvre de region parallele OpenMP (c'est ce qui
    bloquait quand xgboost avait deja calcule dans le meme processus). `torch.set_num_interop_threads(1)` :
    pas de reserve de fils pour executer plusieurs operations en meme temps (PyTorch refuse ce reglage s'il a
    deja ete fait ou si un calcul parallele a deja commence : on garde alors la valeur en place).

    Returns
    -------
    dict
        "torch_coeurs", "torch_fils_inter_operations" (entiers) et "omp_num_threads" (texte ou None).
    """
    torch.set_num_threads(1)  # calculs a l'interieur d'une operation : 1 coeur
    try:
        torch.set_num_interop_threads(1)  # calculs de plusieurs operations en parallele : 1 fil
    except RuntimeError:
        pass  # deja regle (ou deja utilise) dans ce processus : PyTorch interdit de le changer ensuite
    reglages = {}
    reglages["torch_coeurs"] = int(torch.get_num_threads())
    reglages["torch_fils_inter_operations"] = int(torch.get_num_interop_threads())
    reglages["omp_num_threads"] = os.environ.get("OMP_NUM_THREADS")
    return reglages


configurer_calcul_un_coeur()  # des l'import du module


def regler_un_coeur(modele):
    """
    Fait predire un modele a arbres (XGBoost, LightGBM, Random Forest, eventuellement enveloppe dans
    RegresseurCentre) sur un seul coeur ; sans effet sur un modele sans reglage n_jobs (reference naive).

    Pour XGBoost et LightGBM, la prediction d'une ligne est une somme sur les arbres, toujours dans le meme
    ordre : elle ne depend pas du nombre de coeurs (n_jobs ne fait que repartir les LIGNES entre coeurs). Pour
    la Random Forest, 1 coeur additionne les arbres dans un ordre fixe. Pour une seule ligne par cycle,
    plusieurs coeurs n'apportent rien et ouvriraient une region de calcul parallele.

    Parameters
    ----------
    modele : estimateur
        Le modele, ou RegresseurCentre (src/modeles.py) dont l'attribut `modele_` est le vrai modele.
        Modifie sur place.

    Returns
    -------
    estimateur
        Le meme objet (pour enchainer les appels).
    """
    interieur = modele
    if hasattr(modele, "modele_"):  # RegresseurCentre : le vrai modele est dans modele_
        interieur = modele.modele_
    if hasattr(interieur, "set_params") and "n_jobs" in interieur.get_params():
        interieur.set_params(n_jobs=1)  # pour XGBoost, met aussi a jour le "booster" interne
    return modele


# ---------------------------------------------------------------------------------------------------
# Emplacements des fichiers
# ---------------------------------------------------------------------------------------------------

def dossier_modeles(dossier=None):
    """
    Renvoie le dossier des modeles entraines : celui donne, sinon la variable d'environnement, sinon models/.

    Parameters
    ----------
    dossier : str ou None, optionnel
        Un dossier explicite (prioritaire).

    Returns
    -------
    str
        Le chemin du dossier.
    """
    if dossier is not None:
        return str(dossier)
    valeur = os.environ.get(VARIABLE_ENV_DOSSIER_MODELES, "")
    if valeur != "":
        return valeur
    return DOSSIER_MODELES_DEFAUT


def chemin_artefact_arbres(sous_jeu, modele, dossier=None):
    """
    Chemin de l'artefact d'un modele a arbres : <dossier des modeles>/<SOUS_JEU>__<modele>.joblib.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    modele : str
        Un modele de MODELES_ARBRES (ex. "xgboost_phase3").
    dossier : str ou None, optionnel
        Dossier des modeles (None : `dossier_modeles()`).

    Returns
    -------
    str
        Le chemin du fichier .joblib.
    """
    return os.path.join(dossier_modeles(dossier), f"{sous_jeu}__{modele}.joblib")


def type_reseau(modele):
    """
    Type de reseau (architecture) reellement charge pour une cle de reseau de la demo (voir RESEAUX_DEMO).

    Exemple : "lstm" -> "lstm", "lstm_1_reseau" -> "lstm", "cnn1d" -> "cnn1d".

    Parameters
    ----------
    modele : str
        Une cle de RESEAUX_DEMO.

    Returns
    -------
    str
        "lstm" ou "cnn1d" : le type de src/deep_learning.py, le nom des fichiers de poids et la cle de la
        configuration dans src/optimisation_reseaux.py (CONFIGS_RESEAUX_RETENUES).

    Raises
    ------
    ValueError
        Si la cle n'est pas un reseau de la demo.
    """
    if modele not in RESEAUX_DEMO:
        raise ValueError(f"Réseau inconnu de la démo : {modele!r} (possibles : {', '.join(RESEAUX_DEMO)}).")
    return RESEAUX_DEMO[modele]["type_reseau"]


def graines_reseau(sous_jeu, modele):
    """
    Graines des reseaux moyennes par la demo (RESEAUX_DEMO) : les 5 du LSTM retenu (ENSEMBLES_RETENUS), la graine
    42 du LSTM seul, la graine 42 du CNN.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    modele : str
        Une cle de RESEAUX_DEMO ("lstm", "lstm_1_reseau" ou "cnn1d").

    Returns
    -------
    list de int
        Les graines.

    Raises
    ------
    ValueError
        Si la cle n'est pas un reseau de la demo.
    """
    type_reseau(modele)  # leve ValueError si la cle est inconnue
    graines = RESEAUX_DEMO[modele]["graines"]
    if graines is not None:
        return list(graines)  # graines ecrites dans RESEAUX_DEMO (LSTM seul, CNN 1D)
    # graines None : l'ensemble retenu au notebook 04h pour ce sous-jeu
    if sous_jeu in ENSEMBLES_RETENUS:
        return list(ENSEMBLES_RETENUS[sous_jeu]["graines"])
    return list(GRAINES_CNN_DEMO)  # sous-jeu sans ensemble retenu : la graine 42 seule (comportement d'avant)


def chemins_poids_reseau(sous_jeu, modele, dossier=None):
    """
    Chemins des poids d'un reseau de la demo : <dossier des modeles>/04h/<SOUS_JEU>__<type_reseau>_g<graine>.pt,
    un fichier par graine (src.deep_learning.sauvegarder_modele, scripts/sauvegarder_poids_04h.py).

    Le nom du fichier porte le TYPE de reseau, pas la cle de la demo : "lstm_1_reseau" lit
    FD001__lstm_g42.pt, le meme fichier que la graine 42 de l'ensemble "lstm".

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    modele : str
        Une cle de RESEAUX_DEMO ("lstm", "lstm_1_reseau" ou "cnn1d").
    dossier : str ou None, optionnel
        Dossier des modeles (None : `dossier_modeles()`).

    Returns
    -------
    list de str
        Les chemins des fichiers .pt.
    """
    architecture = type_reseau(modele)  # "lstm" ou "cnn1d" : c'est lui qui nomme les fichiers de poids
    chemins = []
    for graine in graines_reseau(sous_jeu, modele):  # un fichier par graine
        nom_fichier = f"{sous_jeu}__{architecture}_g{graine}.pt"
        chemins.append(os.path.join(dossier_modeles(dossier), SOUS_DOSSIER_RESEAUX, nom_fichier))
    return chemins


def chemin_poids_reseau(sous_jeu, modele, dossier=None):
    """
    Chemin du premier fichier de poids d'un reseau de la demo (voir `chemins_poids_reseau`).

    Parameters
    ----------
    sous_jeu, modele, dossier :
        Comme `chemins_poids_reseau`.

    Returns
    -------
    str
        Le chemin du fichier .pt de la premiere graine.
    """
    return chemins_poids_reseau(sous_jeu, modele, dossier)[0]


def chemin_lisible(chemin):
    """
    Raccourcit un chemin pour les messages : relatif a la racine du depot s'il est dedans.

    Parameters
    ----------
    chemin : str
        Le chemin.

    Returns
    -------
    str
        Par exemple "models/FD001__lstm.pt".
    """
    chemin_absolu = os.path.abspath(chemin)
    if chemin_absolu.startswith(RACINE_DEPOT + os.sep):
        return os.path.relpath(chemin_absolu, RACINE_DEPOT)
    return chemin_absolu


def verifier_sous_jeu(sous_jeu):
    """
    Verifie qu'un nom de sous-jeu est connu.

    Parameters
    ----------
    sous_jeu : str
        Le nom (ex. "FD002").

    Raises
    ------
    ValueError
        Si le sous-jeu est inconnu.
    """
    if sous_jeu not in SOUS_JEUX:
        raise ValueError(f"Sous-jeu inconnu : {sous_jeu!r} (possibles : {', '.join(SOUS_JEUX)}).")


# ---------------------------------------------------------------------------------------------------
# Preparation apprise sur le train
# ---------------------------------------------------------------------------------------------------

def module_script_arbres():
    """
    Charge (une fois) le module scripts/generer_predictions_arbres.py, pour reutiliser sa recette d'entrainement.

    Pourquoi ? Les predictions precalculees des arbres viennent de ce script (configuration de chaque modele,
    nombre de coeurs, fenetre, plafond). Lire la configuration DANS le script garantit que l'artefact de ce
    module est entraine exactement de la meme facon (le test d'egalite le verifie). Le chargement par chemin
    explicite evite toute confusion avec un autre paquet nomme "scripts".

    Returns
    -------
    module
        Le module Python du script (sa fonction main n'est pas lancee).
    """
    global _MODULE_SCRIPT_ARBRES
    if _MODULE_SCRIPT_ARBRES is None:
        specification = importlib.util.spec_from_file_location("generer_predictions_arbres", CHEMIN_SCRIPT_ARBRES)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)  # execute seulement les imports et les constantes du script
        _MODULE_SCRIPT_ARBRES = module
    return _MODULE_SCRIPT_ARBRES


def configuration_arbres(modele):
    """
    Configuration du modele FINAL d'un modele de MODELES_ARBRES, telle que l'utilise scripts/generer_predictions_arbres.py.

    Reglages finaux des notebooks 04f et 04g si le jeu ecart_initial_20 est retenu, reglages de base sinon
    (`configuration_version_retenue` du script) : la demo entraine le meme modele que les fichiers du contrat.

    Parameters
    ----------
    modele : str
        Un modele de MODELES_ARBRES (configurations de src/config_modele.py).

    Returns
    -------
    dict
        La configuration (format de src/config_modele.py), nombre de coeurs du script compris.

    Raises
    ------
    ValueError
        Si le choix des features est introuvable (script des arbres pas encore lance).
    """
    script = module_script_arbres()
    try:
        choix = lire_choix_features(script)  # jeu de features retenu sur FD001, modele par modele
    except FileNotFoundError as erreur:
        raise ValueError(str(erreur)) from erreur
    return script.configuration_version_retenue(modele, choix[modele], n_jobs=script.N_JOBS_DEFAUT)


def preparer_contexte(sous_jeu):
    """
    Apprend la preparation sur train_FD00X (`preparer_sous_jeu`) avec les reglages du script des arbres.

    Les colonnes d'ecart a l'etat initial (jeu candidat du script) sont toujours calculees, en plus des
    features de la Phase 3 : elles s'ajoutent apres les autres colonnes et ne changent aucune d'elles.
    Chaque modele a arbres prend ensuite SES colonnes (`colonnes_features_arbres`), celles de la version
    retenue par le script ; les reseaux ne lisent que les capteurs lisses, inchanges.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    dict
        Le contexte complet de `preparer_sous_jeu` (train prepare et y compris : utiles pour entrainer un XGBoost).
    """
    verifier_sous_jeu(sous_jeu)
    script = module_script_arbres()
    ecart_initial = script.JEUX_FEATURES[script.JEU_CANDIDAT]  # k du jeu candidat (20)
    return preparer_sous_jeu(sous_jeu, fenetre=script.FENETRE, plafond=script.PLAFOND_RUL, ecart_initial=ecart_initial)


def lire_choix_features(script):
    """
    Relit le jeu de features retenu sur FD001 pour chaque modele a arbres : le fichier de sorties/ d'abord, sa copie versionnee en secours.

    Parameters
    ----------
    script : module
        Le module de `module_script_arbres` (sa fonction `lire_choix_fd001` lit sorties/resultats/05_arbres_choix_features.csv).

    Returns
    -------
    dict
        Cle de modele -> jeu de features retenu ("base" ou "ecart_initial_20").

    Raises
    ------
    FileNotFoundError
        Si ni le fichier de sorties/ ni la copie de secours ne donnent le choix de chaque modele.
    """
    try:
        return script.lire_choix_fd001()  # machine preparee : ce fichier garde la priorite, rien ne change
    except FileNotFoundError:
        if not os.path.exists(CHEMIN_CHOIX_FEATURES_SECOURS):
            raise  # ni l'un ni l'autre : le message du script dit quoi lancer
    tableau = pd.read_csv(CHEMIN_CHOIX_FEATURES_SECOURS)
    choix = {}
    for cle_modele in MODELES_ARBRES:
        lignes = tableau[(tableau["sous_jeu"] == "FD001") & (tableau["modele"] == cle_modele)]
        if len(lignes) != 1:
            raise FileNotFoundError(f"Copie de secours du choix des features incomplete (modele {cle_modele}) : "
                                    f"{os.path.relpath(CHEMIN_CHOIX_FEATURES_SECOURS, RACINE_DEPOT)}.")
        choix[cle_modele] = str(lignes["jeu_retenu"].iloc[0])
    return choix


def colonnes_features_arbres(contexte, modele):
    """
    Colonnes de features d'un modele a arbres : celles de la version retenue par le script des arbres.

    Le choix (jeu de base ou ecart a l'etat initial) est fait sur FD001 par le script et relu dans
    sorties/resultats/05_arbres_choix_features.csv (`lire_choix_fd001`), pour que l'inference en direct
    utilise exactement les colonnes des predictions precalculees.

    Parameters
    ----------
    contexte : dict
        Le contexte COMPLET de `preparer_contexte`.
    modele : str
        Un modele de MODELES_ARBRES.

    Returns
    -------
    list de str
        Les colonnes, dans l'ordre du train.

    Raises
    ------
    ValueError
        Si le choix des features est introuvable (script des arbres pas encore lance) ou incoherent.
    """
    script = module_script_arbres()
    try:
        choix = lire_choix_features(script)
    except FileNotFoundError as erreur:
        raise ValueError(str(erreur)) from erreur
    ecart_initial = script.JEUX_FEATURES[choix[modele]]

    if ecart_initial is None:
        # jeu de base : features de la Phase 3, dans l'ordre de preparer_sous_jeu (one-hot du regime a la fin)
        colonnes = construire_liste_features(contexte["capteurs"], contexte["colonnes_moyenne"],
                                             contexte["colonnes_ecart_type"])
        for colonne in contexte["colonnes_regime"]:
            colonnes.append(colonne)
        return colonnes

    # jeu candidat : c'est la liste du contexte, a condition qu'il ait ete prepare avec le meme k
    if contexte["ecart_initial"] != ecart_initial:
        raise ValueError(f"Contexte prepare avec ecart_initial={contexte['ecart_initial']}, attendu {ecart_initial}.")
    return list(contexte["feature_cols"])


def contexte_leger(contexte):
    """
    Garde du contexte complet seulement ce qui sert a preparer de NOUVELLES mesures, plus quelques faits.

    Les grands tableaux (train et test prepares) sont laisses de cote : l'inference en direct n'en a pas
    besoin, et l'application garde ce contexte en memoire pour toute la session.

    Parameters
    ----------
    contexte : dict
        Le resultat de `preparer_sous_jeu`.

    Returns
    -------
    dict
        Cles lues par `appliquer_preparation` (kmeans, scalers, capteurs, capteurs_retires, fenetre,
        nb_regimes, regime_en_feature, ecart_initial), plus sous_jeu, normalisation, plafond, feature_cols,
        nb_lignes_train, nb_moteurs_train, nb_lignes_vues_par_scaler (lignes du train vues par chaque scaler).
    """
    leger = {}
    for cle in ["sous_jeu", "nb_regimes", "normalisation", "regime_en_feature", "kmeans", "scalers",
                "capteurs_retires", "fenetre", "plafond"]:
        leger[cle] = contexte[cle]
    leger["ecart_initial"] = contexte.get("ecart_initial")  # colonnes d'ecart a l'etat initial (None : aucune)
    leger["capteurs"] = list(contexte["capteurs"])
    leger["feature_cols"] = list(contexte["feature_cols"])
    leger["nb_lignes_train"] = int(len(contexte["X"]))
    leger["nb_moteurs_train"] = int(contexte["groups"].nunique())

    # nombre de lignes du TRAIN vues par chaque scaler (preuve que les min / max viennent du train)
    vues = {}
    for regime in contexte["scalers"]:
        vues[int(regime)] = int(contexte["scalers"][regime].n_samples_seen_)
    leger["nb_lignes_vues_par_scaler"] = vues
    return leger


def empreinte_preparation(contexte, feature_cols=None):
    """
    Resume en types simples ce que la preparation a appris sur le train (pour reconnaitre un artefact perime).

    Parameters
    ----------
    contexte : dict
        Un contexte complet ou leger.
    feature_cols : list de str ou None, optionnel
        Les colonnes du modele (None : celles du contexte).

    Returns
    -------
    dict
        capteurs, capteurs_retires, feature_cols, normalisation, nb_regimes, regime_en_feature, fenetre,
        plafond, min et max de chaque scaler, centres des regimes (None si un seul regime).
    """
    empreinte = {}
    empreinte["capteurs"] = list(contexte["capteurs"])
    empreinte["capteurs_retires"] = list(contexte["capteurs_retires"])
    if feature_cols is None:
        feature_cols = contexte["feature_cols"]
    empreinte["feature_cols"] = list(feature_cols)  # les colonnes que le modele lit, dans l'ordre
    empreinte["normalisation"] = contexte["normalisation"]
    empreinte["nb_regimes"] = int(contexte["nb_regimes"])
    empreinte["regime_en_feature"] = bool(contexte["regime_en_feature"])
    empreinte["fenetre"] = int(contexte["fenetre"])
    empreinte["plafond"] = int(contexte["plafond"])
    minimums = {}
    maximums = {}
    for regime in contexte["scalers"]:
        minimums[str(int(regime))] = convertir_en_types_python(contexte["scalers"][regime].data_min_)
        maximums[str(int(regime))] = convertir_en_types_python(contexte["scalers"][regime].data_max_)
    empreinte["minimums"] = minimums
    empreinte["maximums"] = maximums
    if contexte["kmeans"] is None:
        empreinte["centres_regimes"] = None
    else:
        empreinte["centres_regimes"] = convertir_en_types_python(contexte["kmeans"].cluster_centers_)
    return empreinte


def valeurs_proches(a, b):
    """
    Compare deux valeurs en types simples (dict, list, nombre, texte), les reels a TOLERANCE_EMPREINTE pres.

    Parameters
    ----------
    a, b : object
        Les deux valeurs.

    Returns
    -------
    bool
        Vrai si elles sont egales (reels : ecart relatif ou absolu <= TOLERANCE_EMPREINTE).
    """
    if isinstance(a, dict) and isinstance(b, dict):
        if sorted(a.keys()) != sorted(b.keys()):
            return False
        for cle in a:
            if not valeurs_proches(a[cle], b[cle]):
                return False
        return True
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        for position in range(len(a)):
            if not valeurs_proches(a[position], b[position]):
                return False
        return True
    if isinstance(a, bool) or isinstance(b, bool):  # bool avant les nombres (True vaut 1 en Python)
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return bool(np.isclose(float(a), float(b), rtol=TOLERANCE_EMPREINTE, atol=TOLERANCE_EMPREINTE))
    return a == b


# ---------------------------------------------------------------------------------------------------
# Les modeles a arbres : entrainement, sauvegarde, chargement
# ---------------------------------------------------------------------------------------------------

def entrainer_modele_arbres(contexte, modele):
    """
    Entraine un modele a arbres sur TOUT le train du sous-jeu, comme le modele final du script des arbres.

    Meme recette que `evaluer_version_finale` (scripts/generer_predictions_arbres.py, etape 1) :
    configuration du script, modele neuf, fit sur les colonnes de la version retenue (`colonnes_features_arbres`)
    et y du train (RUL plafonnee).

    Parameters
    ----------
    contexte : dict
        Le contexte COMPLET de `preparer_contexte` (avec X et y).
    modele : str
        Un modele de MODELES_ARBRES (ex. "xgboost_phase3").

    Returns
    -------
    dict
        L'artefact : "version_format", "sous_jeu", "cle_modele", "modele" (l'estimateur entraine), "config",
        "description_modele", "empreinte_preparation", "fichier_entrainement", "nb_lignes_train",
        "nb_moteurs_train", "date_entrainement", "duree_entrainement_s", "versions".

    Raises
    ------
    ValueError
        Si le modele n'est pas dans MODELES_ARBRES.
    """
    if modele not in MODELES_ARBRES:
        raise ValueError(f"Modele a arbres inconnu : {modele!r} (possibles : {', '.join(MODELES_ARBRES)}).")
    config = configuration_arbres(modele)
    colonnes = colonnes_features_arbres(contexte, modele)  # jeu de features retenu par le script
    estimateur = construire_fabrique_depuis_config(config)()  # un modele neuf, non entraine
    debut = time.perf_counter()
    estimateur.fit(contexte["train"][colonnes], contexte["y"])  # tout le train du sous-jeu
    duree = time.perf_counter() - debut

    artefact = {}
    artefact["version_format"] = VERSION_FORMAT_ARTEFACT
    artefact["sous_jeu"] = contexte["sous_jeu"]
    artefact["cle_modele"] = modele
    artefact["modele"] = estimateur
    artefact["config"] = convertir_en_types_python(config)
    artefact["description_modele"] = decrire_config(config)
    artefact["empreinte_preparation"] = empreinte_preparation(contexte, colonnes)
    artefact["fichier_entrainement"] = f"data/train_{contexte['sous_jeu']}.txt"
    artefact["nb_lignes_train"] = int(len(contexte["X"]))
    artefact["nb_moteurs_train"] = int(contexte["groups"].nunique())
    artefact["date_entrainement"] = datetime.datetime.now().isoformat(timespec="seconds")
    artefact["duree_entrainement_s"] = float(duree)
    artefact["versions"] = lire_versions()
    return artefact


def lire_versions():
    """
    Releve les versions de Python et des bibliotheques de l'entrainement (tracabilite de l'artefact).

    Returns
    -------
    dict
        Nom -> numero de version (texte).
    """
    versions = {}
    versions["python"] = platform.python_version()
    versions["numpy"] = np.__version__
    versions["pandas"] = pd.__version__
    versions["scikit-learn"] = sklearn.__version__
    versions["xgboost"] = xgboost.__version__
    versions["lightgbm"] = lightgbm.__version__
    return versions


def sauvegarder_artefact_arbres(artefact, chemin):
    """
    Ecrit un artefact de modele a arbres avec joblib, le modele etant serialise par cloudpickle (dossier cree si besoin).

    Pourquoi cloudpickle ? Une perte sur mesure (src/modeles.py) est une fonction definie dans une autre
    fonction : le module pickle standard ne sait pas l'ecrire, cloudpickle si.

    Parameters
    ----------
    artefact : dict
        L'artefact de `entrainer_modele_arbres` (n'est pas modifie).
    chemin : str
        Le fichier .joblib a ecrire.

    Returns
    -------
    str
        Le chemin ecrit.
    """
    os.makedirs(os.path.dirname(os.path.abspath(chemin)), exist_ok=True)
    a_ecrire = {}
    for cle in artefact:  # copie superficielle : seul le modele est remplace par ses octets
        a_ecrire[cle] = artefact[cle]
    a_ecrire["modele"] = cloudpickle.dumps(artefact["modele"])
    a_ecrire["format_modele"] = "cloudpickle"
    joblib.dump(a_ecrire, chemin, compress=3)
    return chemin


def charger_artefact_arbres(chemin):
    """
    Relit un artefact de modele a arbres ecrit par `sauvegarder_artefact_arbres` (modele serialise par cloudpickle).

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
        Si le fichier n'a pas le format attendu.
    """
    contenu = joblib.load(chemin)
    if not isinstance(contenu, dict) or contenu.get("version_format") != VERSION_FORMAT_ARTEFACT:
        raise ValueError(f"Artefact d'un autre format : {chemin_lisible(chemin)}.")
    artefact = {}
    for cle in contenu:
        artefact[cle] = contenu[cle]
    artefact["modele"] = pickle.loads(contenu["modele"])  # octets cloudpickle (perte sur mesure comprise)
    return artefact


def raison_artefact_perime(artefact, contexte, modele):
    """
    Dit pourquoi un artefact ne correspond plus a la recette actuelle (texte vide s'il est a jour).

    Parameters
    ----------
    artefact : dict
        L'artefact relu.
    contexte : dict
        Le contexte de preparation actuel.
    modele : str
        La cle du modele attendu.

    Returns
    -------
    str
        "" si l'artefact est a jour ; sinon la raison (configuration ou preparation differente).
    """
    if artefact.get("cle_modele") != modele or artefact.get("sous_jeu") != contexte["sous_jeu"]:
        return "artefact d'un autre modèle ou d'un autre sous-jeu"
    if not valeurs_proches(artefact.get("config"), convertir_en_types_python(configuration_arbres(modele))):
        return "configuration modifiée depuis l'entraînement"
    colonnes = colonnes_features_arbres(contexte, modele)  # jeu de features retenu par le script
    if not valeurs_proches(artefact.get("empreinte_preparation"), empreinte_preparation(contexte, colonnes)):
        return "préparation des données modifiée depuis l'entraînement"
    return ""


def obtenir_modele_arbres(contexte, modele, dossier=None, entrainer_si_absent=True, sauvegarder=True, forcer=False):
    """
    Recharge l'artefact d'un modele a arbres ; l'entraine (et le sauvegarde) s'il manque ou s'il est perime.

    Parameters
    ----------
    contexte : dict
        Le contexte COMPLET de `preparer_contexte`.
    modele : str
        Un modele de MODELES_ARBRES (ex. "xgboost_phase3").
    dossier : str ou None, optionnel
        Dossier des modeles.
    entrainer_si_absent : bool, optionnel
        Faux : un artefact absent ou perime rend le modele indisponible (ValueError).
    sauvegarder : bool, optionnel
        Faux : un modele entraine ici reste en memoire (rien n'est ecrit sur le disque).
    forcer : bool, optionnel
        Vrai : reentraine meme si l'artefact existe et semble a jour (apres une regeneration des predictions).

    Returns
    -------
    (dict, str)
        L'artefact pret a predire (sur 1 coeur) et un message ("" si l'artefact a simplement ete relu).

    Raises
    ------
    ValueError
        Si l'artefact manque ou est perime et que `entrainer_si_absent` est Faux.
    """
    chemin = chemin_artefact_arbres(contexte["sous_jeu"], modele, dossier)
    raison = ""
    artefact = None
    if forcer:
        raison = "réentraînement demandé"
    elif os.path.exists(chemin):
        try:
            artefact = charger_artefact_arbres(chemin)
        except Exception as erreur:  # noqa: BLE001 : un .joblib corrompu peut lever presque n'importe quoi
            # mesure : EOFError (tronque, vide), ModuleNotFoundError (texte), plus zlib.error, OSError, ValueError...
            raison = f"fichier illisible ({type(erreur).__name__} {erreur})"
            artefact = None
        if artefact is not None:
            # hors du except large : un defaut de code ici ne doit pas passer pour un fichier illisible
            try:
                raison = raison_artefact_perime(artefact, contexte, modele)
            except (ValueError, KeyError) as erreur:
                raison = f"péremption non vérifiable ({type(erreur).__name__} {erreur})"
            if raison != "":
                artefact = None
    else:
        raison = "artefact absent"

    message = ""
    if artefact is None:
        if not entrainer_si_absent:
            raise ValueError(f"{chemin_lisible(chemin)} : {raison} (lancer python scripts/preparer_demo.py).")
        artefact = entrainer_modele_arbres(contexte, modele)
        if sauvegarder:
            sauvegarder_artefact_arbres(artefact, chemin)  # le modele est ecrit par cloudpickle
            message = (f"{nom_modele(modele)} : {raison}, entraîné sur train_{contexte['sous_jeu']} en "
                       f"{artefact['duree_entrainement_s']:.1f} s et sauvegardé ({chemin_lisible(chemin)}).")
        else:
            message = f"{nom_modele(modele)} : {raison}, entraîné en mémoire (non sauvegardé)."
    artefact["chemin"] = chemin
    # provenance : le fichier a-t-il servi (relu ou ecrit) ou le modele n'existe-t-il qu'en memoire ?
    artefact["en_memoire"] = (message != "" and not sauvegarder)
    regler_un_coeur(artefact["modele"])
    return artefact, message


# ---------------------------------------------------------------------------------------------------
# Les deux reseaux : chargement seulement
# ---------------------------------------------------------------------------------------------------

def lire_poids_reseau(chemin):
    """
    Relit un fichier de poids .pt (src/deep_learning.py) en transformant toute erreur de lecture en ValueError claire.

    Un fichier tronque, vide ou qui n'est pas un fichier torch leve des erreurs de types differents selon le
    cas (mesure sur torch du venv : RuntimeError pour un zip tronque, EOFError pour un fichier vide,
    pickle.UnpicklingError pour du texte ou des octets quelconques). Sans cette traduction, la page "Tester un
    moteur" planterait avec une trace torch au lieu de declarer le reseau indisponible.

    Parameters
    ----------
    chemin : str
        Le fichier .pt.

    Returns
    -------
    (torch.nn.Module, dict)
        Le reseau en mode prediction et le contenu du fichier (comme `charger_modele`).

    Raises
    ------
    ValueError
        Si le fichier est illisible ou n'a pas le contenu attendu ; le message nomme le fichier et dit quoi faire.
    """
    try:
        return charger_modele(chemin)
    except Exception as erreur:  # noqa: BLE001 : un .pt abime peut lever presque n'importe quoi
        # mesure : RuntimeError, EOFError, UnpicklingError, mais aussi IndexError (un .pt qui contient un simple
        # tenseur) et ValueError (type de modele inconnu de creer_modele) : tous deviennent une ValueError qui nomme le fichier
        raise ValueError(
            f"{chemin_lisible(chemin)} : poids illisibles ({type(erreur).__name__}). "
            "Restaurer le fichier avec : git checkout -- models/04h/ (ou relancer python scripts/sauvegarder_poids_04h.py)."
        )


def obtenir_reseau(contexte, modele, dossier=None):
    """
    Recharge les poids d'un reseau (jamais reentraine ici) et verifie qu'il attend la preparation actuelle.

    Le reseau de la demo peut etre un ensemble : plusieurs fichiers de poids (un par graine, meme configuration),
    dont la prediction est la moyenne simple (`predire_un_modele`). Tous doivent attendre les memes entrees.

    Parameters
    ----------
    contexte : dict
        Le contexte de preparation (complet ou leger).
    modele : str
        Une cle de RESEAUX_DEMO ("lstm", "lstm_1_reseau" ou "cnn1d") ; les fichiers lus sont ceux de
        `chemins_poids_reseau` (nommes d'apres le type de reseau).
    dossier : str ou None, optionnel
        Dossier des modeles.

    Returns
    -------
    dict
        "modeles" (les torch.nn.Module en mode prediction, un par graine), "modele" (le premier),
        "chemins", "colonnes_entree", "longueur_fenetre", "chemin" (le premier fichier),
        "informations" (informations du fichier .pt), "date_fichier", et pour l'ecart a l'etat initial
        (scripts/entrainer_deep_learning.py, configuration "A") : "ecart_initial" (k ou None),
        "min_max_ecart_initial" (bornes apprises sur le train, ou None), "capteurs".

    Raises
    ------
    ValueError
        Fichier absent, ou entrees du reseau differentes des capteurs de la preparation actuelle.
    """
    sous_jeu = contexte["sous_jeu"]
    chemins = chemins_poids_reseau(sous_jeu, modele, dossier)
    for chemin in chemins:
        if not os.path.exists(chemin):
            raise ValueError(f"{chemin_lisible(chemin)} absent : lancer python scripts/sauvegarder_poids_04h.py.")
    reseaux = []
    informations_premier = None
    for chemin in chemins:  # un fichier par graine, meme configuration
        reseau, contenu = lire_poids_reseau(chemin)  # poids + hyperparametres, mode prediction ; ValueError si illisible
        informations_reseau = contenu.get("informations", {})
        if informations_premier is None:
            informations_premier = informations_reseau
        for cle in ["colonnes_entree", "longueur", "ecart_initial", "min_max_ecart_initial", "sous_jeu"]:
            if informations_reseau.get(cle) != informations_premier.get(cle):
                raise ValueError(f"{chemin_lisible(chemin)} : {cle} different des autres graines du meme reseau.")
        reseaux.append(reseau)
    chemin = chemins[0]
    informations = informations_premier
    colonnes_entree = list(informations.get("colonnes_entree", []))
    # longueur de fenetre : cle "longueur" (scripts/sauvegarder_poids_04h.py) ou "longueur_fenetre" (ancien 03b)
    longueur = int(informations.get("longueur", informations.get("longueur_fenetre", 0)))
    ecart_initial = informations.get("ecart_initial")  # None : le reseau n'utilise pas l'ecart a l'etat initial
    min_max_ecart = informations.get("min_max_ecart_initial")  # bornes min-max apprises sur le train

    # colonnes d'ecart a l'etat initial mises a l'echelle attendues : "<capteur>_ecartinit_<k>_mm", dans l'ordre
    # des capteurs (meme nommage que scripts/entrainer_deep_learning.py et src.deep_learning.appliquer_min_max)
    colonnes_ecart_attendues = []
    if ecart_initial is not None:
        for capteur in contexte["capteurs"]:
            colonnes_ecart_attendues.append(capteur + "_ecartinit_" + str(int(ecart_initial)) + "_mm")

    # les entrees attendues : les capteurs prepares de ce sous-jeu, dans le meme ordre (+ ecarts, + time_cycles)
    capteurs_reseau = []
    ecarts_reseau = []
    for colonne in colonnes_entree:
        if colonne == NOM_COLONNE_TIME_CYCLES_ECHELLE:
            continue  # time_cycles / 100 : recalcule a la prediction, constante fixe
        if colonne in colonnes_ecart_attendues:
            ecarts_reseau.append(colonne)
        else:
            capteurs_reseau.append(colonne)
    if informations.get("sous_jeu") not in [None, sous_jeu]:
        raise ValueError(f"{chemin_lisible(chemin)} a été entraîné sur {informations.get('sous_jeu')}, pas {sous_jeu}.")
    if capteurs_reseau != list(contexte["capteurs"]) or ecarts_reseau != colonnes_ecart_attendues or longueur < 1:
        raise ValueError(f"{chemin_lisible(chemin)} : entrées du réseau différentes de la préparation actuelle.")
    if ecart_initial is not None and min_max_ecart is None:
        raise ValueError(f"{chemin_lisible(chemin)} : bornes min-max de l'écart à l'état initial absentes.")

    entree = {}
    entree["modeles"] = reseaux
    entree["modele"] = reseaux[0]
    entree["chemins"] = chemins
    entree["colonnes_entree"] = colonnes_entree
    entree["longueur_fenetre"] = longueur
    entree["chemin"] = chemin
    entree["informations"] = informations
    entree["ecart_initial"] = ecart_initial
    entree["min_max_ecart_initial"] = min_max_ecart
    entree["capteurs"] = list(contexte["capteurs"])
    entree["date_fichier"] = datetime.datetime.fromtimestamp(os.path.getmtime(chemin)).isoformat(timespec="seconds")
    return entree


# ---------------------------------------------------------------------------------------------------
# Chargement de tous les modeles d'un sous-jeu
# ---------------------------------------------------------------------------------------------------

def nom_modele(modele):
    """
    Nom lisible d'un modele (ex. "lstm" -> "LSTM"), celui du contrat de predictions.

    Parameters
    ----------
    modele : str
        La cle du modele.

    Returns
    -------
    str
        Le nom affiche.
    """
    return MODELES_CONNUS.get(modele, modele)


def empreinte_fichier(chemin):
    """
    Empreinte courte d'un fichier : les 8 premiers caracteres de son SHA-256 (lu par blocs de 1 Mo).

    Parameters
    ----------
    chemin : str
        Le fichier.

    Returns
    -------
    str
        8 caracteres hexadecimaux ; "illisible" si le fichier ne peut pas etre lu (le journal ne doit rien casser).
    """
    calcul = hashlib.sha256()
    try:
        with open(chemin, "rb") as fichier:
            bloc = fichier.read(1024 * 1024)
            while len(bloc) > 0:
                calcul.update(bloc)
                bloc = fichier.read(1024 * 1024)
    except OSError:
        return "illisible"
    return calcul.hexdigest()[:8]


def lister_artefacts_lus(disponibles):
    """
    Liste les fichiers d'artefacts lus pour les modeles disponibles, avec l'empreinte courte de chacun.

    Parameters
    ----------
    disponibles : dict
        cle du modele -> description (cles "chemin" et, pour un ensemble de reseaux, "chemins").

    Returns
    -------
    list de dict
        Un dict par fichier : "modele", "fichier" (chemin lisible, relatif au depot) et "sha256_8".
    """
    artefacts = []
    for modele in disponibles:
        chemins = disponibles[modele].get("chemins")  # un fichier par graine pour un ensemble de reseaux
        if chemins is None:
            chemins = [disponibles[modele]["chemin"]]
        for chemin in chemins:
            ligne = {}
            ligne["modele"] = modele
            ligne["fichier"] = chemin_lisible(chemin)
            if disponibles[modele].get("en_memoire", False):
                # modele entraine en memoire : le fichier (absent ou perime) n'a pas servi, son empreinte mentirait
                ligne["sha256_8"] = "entraîné en mémoire"
            else:
                ligne["sha256_8"] = empreinte_fichier(chemin)
            artefacts.append(ligne)
    return artefacts


def charger_modeles(sous_jeu, modeles=None, dossier=None, entrainer_si_absent=True, sauvegarder=True):
    """
    Prepare tout ce qu'il faut pour predire en direct sur un sous-jeu : preparation apprise sur le train + modeles.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    modeles : list de str ou None, optionnel
        Les modeles voulus, parmi MODELES_DEMO (None : MODELES_INFERENCE, les six modeles evalues ; la demo
        Streamlit demande MODELES_DEMO, qui ajoute le LSTM seul "lstm_1_reseau").
    dossier : str ou None, optionnel
        Dossier des modeles (None : `dossier_modeles()`, models/ par defaut).
    entrainer_si_absent : bool, optionnel
        Vrai (defaut) : un modele a arbres absent ou perime est entraine.
    sauvegarder : bool, optionnel
        Vrai (defaut) : un modele a arbres entraine ici est sauvegarde dans le dossier des modeles.

    Returns
    -------
    dict
        L'objet "inference", a passer a `predire_au_cycle` :

        - "sous_jeu" : str ;
        - "contexte" : la preparation apprise sur train_FD00X (voir `contexte_leger`) ;
        - "modeles" : dict cle -> description du modele disponible ("famille" "arbres" ou "sequentiel",
          "objet" pret a predire, "chemin", "date", "description", et pour un reseau "colonnes_entree" et
          "longueur_fenetre") ;
        - "indisponibles" : dict cle -> raison (ex. fichier de poids absent) ;
        - "messages" : list de str (ex. un modele a arbres entraine a l'instant) ;
        - "duree_chargement_s" : float ;
        - "duree_empreintes_s" : float, temps du calcul des empreintes SHA-256 du journal (hors duree_chargement_s).
    """
    verifier_sous_jeu(sous_jeu)
    if modeles is None:
        modeles = list(MODELES_INFERENCE)
    debut = time.perf_counter()
    contexte = preparer_contexte(sous_jeu)  # appris sur train_FD00X uniquement

    disponibles = {}
    indisponibles = {}
    messages = []
    for modele in modeles:
        if modele not in MODELES_DEMO:  # les six modeles evalues et le LSTM seul de la demo
            indisponibles[modele] = "modèle inconnu de l'inférence en direct"
            continue
        try:
            if modele in MODELES_ARBRES:
                artefact, message = obtenir_modele_arbres(contexte, modele, dossier, entrainer_si_absent, sauvegarder)
                if message != "":
                    messages.append(message)
                entree = {}
                entree["famille"] = "arbres"
                entree["objet"] = artefact["modele"]
                entree["chemin"] = artefact["chemin"]
                entree["en_memoire"] = artefact["en_memoire"]  # vrai : entraine ici, le fichier n'a pas servi
                entree["date"] = artefact["date_entrainement"]
                entree["description"] = artefact["description_modele"]
                entree["nb_lignes_train"] = artefact["nb_lignes_train"]
                entree["nb_moteurs_train"] = artefact["nb_moteurs_train"]
                # colonnes lues par ce modele (verifiees a jour par l'empreinte de son artefact)
                entree["feature_cols"] = list(artefact["empreinte_preparation"]["feature_cols"])
            else:
                reseau = obtenir_reseau(contexte, modele, dossier)
                entree = {}
                entree["famille"] = "sequentiel"
                entree["objet"] = reseau["modele"]
                entree["objets"] = reseau["modeles"]  # prediction = moyenne simple de ces reseaux
                entree["chemin"] = reseau["chemin"]
                entree["chemins"] = reseau["chemins"]
                entree["date"] = reseau["date_fichier"]
                entree["description"] = f"{nom_modele(modele)}, fenêtre de {reseau['longueur_fenetre']} cycles"
                if len(reseau["modeles"]) > 1:
                    graines = graines_reseau(sous_jeu, modele)
                    entree["description"] = (f"{nom_modele(modele)}, moyenne de {len(reseau['modeles'])} réseaux "
                                             f"(graines {graines[0]} à {graines[-1]}), fenêtre de "
                                             f"{reseau['longueur_fenetre']} cycles")
                if modele in MODELES_RESEAUX_COMPARAISON:
                    # le LSTM seul : on dit quelle graine de l'ensemble il reprend (rien n'est reentraine)
                    graines = graines_reseau(sous_jeu, modele)
                    entree["description"] = (f"{nom_modele(modele)}, graine {graines[0]} (un des réseaux de "
                                             f"l'ensemble), fenêtre de {reseau['longueur_fenetre']} cycles")
                entree["colonnes_entree"] = reseau["colonnes_entree"]
                entree["longueur_fenetre"] = reseau["longueur_fenetre"]
                entree["ecart_initial"] = reseau["ecart_initial"]
                entree["min_max_ecart_initial"] = reseau["min_max_ecart_initial"]
                entree["capteurs"] = reseau["capteurs"]
                if reseau["ecart_initial"] is not None:
                    entree["description"] = entree["description"] + f", + écart à l'état initial (k = {reseau['ecart_initial']})"
            disponibles[modele] = entree
        except ValueError as erreur:
            indisponibles[modele] = str(erreur)

    inference = {}
    inference["sous_jeu"] = sous_jeu
    inference["contexte"] = contexte_leger(contexte)  # les grands tableaux du train ne sont pas gardes
    inference["modeles"] = disponibles
    inference["indisponibles"] = indisponibles
    inference["messages"] = messages
    inference["duree_chargement_s"] = float(time.perf_counter() - debut)
    # trace du chargement (src/journal.py) : quels modeles sont prets, lesquels manquent et pourquoi, et quels
    # fichiers ont ete lus (empreinte courte : prouve quelle version des poids a servi la prediction)
    debut_empreintes = time.perf_counter()
    artefacts_lus = lister_artefacts_lus(disponibles)
    inference["duree_empreintes_s"] = float(time.perf_counter() - debut_empreintes)
    journal.enregistrer("chargement_modeles", {
        "sous_jeu": sous_jeu,
        "modeles_charges": list(disponibles.keys()),
        "modeles_indisponibles": indisponibles,
        "fichiers_artefacts": artefacts_lus,
        "duree_ms": round(1000.0 * inference["duree_chargement_s"], 1),
    })
    return inference


# ---------------------------------------------------------------------------------------------------
# Mesures d'un moteur : jeu de test, tirage au hasard, fichier importe
# ---------------------------------------------------------------------------------------------------

def lister_moteurs_test(sous_jeu):
    """
    Numeros des moteurs du jeu de test d'un sous-jeu (test_FD00X.txt), tries.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    list de int
        Les numeros de moteurs.
    """
    verifier_sous_jeu(sous_jeu)
    test = charger_sous_jeu(sous_jeu, "test")
    moteurs = []
    for moteur in np.sort(test["unit_number"].unique()):
        moteurs.append(int(moteur))
    return moteurs


def mesures_moteur_test(sous_jeu, moteur):
    """
    Mesures brutes d'un moteur du jeu de test et sa RUL vraie au dernier cycle observe.

    Les moteurs de test_FD00X.txt ne servent jamais a l'entrainement (train_FD00X.txt) ; d'apres
    data/readme.txt, chaque serie temporelle vient d'un moteur different.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    moteur : int
        Le numero du moteur test.

    Returns
    -------
    dict
        "sous_jeu", "moteur" (int), "mesures" (DataFrame brut, 26 colonnes, cycles 1..n, index 0..n-1),
        "rul_finale" (float, ligne `moteur` de RUL_FD00X.txt), "nb_cycles" (int).

    Raises
    ------
    ValueError
        Si le moteur n'existe pas dans le jeu de test.
    """
    verifier_sous_jeu(sous_jeu)
    test = charger_sous_jeu(sous_jeu, "test")
    moteurs = np.sort(test["unit_number"].unique())
    if int(moteur) not in moteurs:
        raise ValueError(f"Le moteur {moteur} n'existe pas dans test_{sous_jeu}.txt (moteurs 1 à {int(moteurs.max())}).")
    mesures = test[test["unit_number"] == int(moteur)].sort_values("time_cycles").reset_index(drop=True)
    rul_finales = charger_rul_sous_jeu(sous_jeu)  # ligne i = i-eme plus petit numero de moteur
    position = int(np.flatnonzero(moteurs == int(moteur))[0])

    resultat = {}
    resultat["sous_jeu"] = sous_jeu
    resultat["moteur"] = int(moteur)
    resultat["mesures"] = mesures
    resultat["rul_finale"] = float(rul_finales[position])
    resultat["nb_cycles"] = int(len(mesures))
    return resultat


def tirer_moteur_test(sous_jeu, graine=None):
    """
    Tire un moteur du jeu de test au hasard (chaque moteur a la meme chance).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    graine : int ou None, optionnel
        Graine du tirage (tests reproductibles) ; None : tirage different a chaque appel.

    Returns
    -------
    dict
        Comme `mesures_moteur_test`.
    """
    moteurs = lister_moteurs_test(sous_jeu)
    generateur = random.Random(graine)  # graine None : le systeme fournit l'alea
    moteur = generateur.choice(moteurs)
    return mesures_moteur_test(sous_jeu, moteur)


def verite_moteur(mesures, rul_finale):
    """
    RUL vraie a chaque cycle d'un moteur test : RUL au dernier cycle + cycles restants (src/contrat_predictions.py).

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures du moteur (unit_number, time_cycles).
    rul_finale : float
        La RUL vraie au dernier cycle observe (RUL_FD00X.txt).

    Returns
    -------
    pandas.DataFrame
        "time_cycles", "rul_vraie", "rul_vraie_cappee" (plafonnee a 125), un cycle par ligne.
    """
    tableau = mesures[["unit_number", "time_cycles"]].copy()
    tableau = calculer_rul_vraie(tableau, [float(rul_finale)])  # un seul moteur : une seule RUL finale
    return tableau[["time_cycles", "rul_vraie", "rul_vraie_cappee"]].reset_index(drop=True)


def decoder_contenu(contenu):
    """
    Transforme le contenu d'un fichier importe (octets ou texte) en texte, avec des erreurs claires.

    Parameters
    ----------
    contenu : bytes ou str
        Le contenu du fichier.

    Returns
    -------
    str
        Le texte.

    Raises
    ------
    ErreurFichierMesures
        Fichier trop gros ou qui n'est pas du texte.
    """
    if isinstance(contenu, str):
        octets = contenu.encode("utf-8")
    else:
        octets = bytes(contenu)
    if len(octets) > TAILLE_MAX_FICHIER_OCTETS:
        raise ErreurFichierMesures(
            f"Fichier trop gros ({len(octets)} octets ; maximum {TAILLE_MAX_FICHIER_OCTETS}) : un seul moteur attendu."
        )
    try:
        return octets.decode("utf-8-sig")  # "-sig" : ignore la marque d'ordre des octets ajoutee par Excel
    except UnicodeDecodeError:
        raise ErreurFichierMesures("Le fichier n'est pas un fichier texte (encodage UTF-8 attendu).")


def convertir_en_reel(valeur, numero_ligne, colonne):
    """
    Convertit une valeur lue dans le fichier en nombre reel fini, avec un message d'erreur precis.

    Parameters
    ----------
    valeur : str
        Le texte de la case.
    numero_ligne : int
        Le numero de ligne dans le fichier (a partir de 1), pour le message.
    colonne : str
        Le nom de la colonne, pour le message.

    Returns
    -------
    float
        La valeur.

    Raises
    ------
    ErreurFichierMesures
        Si ce n'est pas un nombre fini.
    """
    try:
        nombre = float(valeur)
    except ValueError:
        message = f"Ligne {numero_ligne}, colonne {colonne} : {valeur!r} n'est pas un nombre"
        if "," in valeur:  # CSV d'un Excel francais : 0,0023 au lieu de 0.0023
            message = message + " (séparateur décimal : utiliser le point)"
        raise ErreurFichierMesures(message + ".")
    if not np.isfinite(nombre):
        raise ErreurFichierMesures(f"Ligne {numero_ligne}, colonne {colonne} : valeur non finie ({valeur!r}).")
    return nombre


def plages_entrainement(sous_jeu):
    """
    Plage (minimum, maximum) observee sur le train brut du sous-jeu, pour chaque reglage et capteur variable.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    dict
        colonne -> (minimum, maximum). Une colonne constante sur le train (capteur inutilise) est absente.
    """
    if sous_jeu not in _PLAGES_ENTRAINEMENT:
        train = charger_sous_jeu(sous_jeu, "train")
        plages = {}
        constantes = {}
        for colonne in COLONNES_PLAGE:
            minimum = float(train[colonne].min())
            maximum = float(train[colonne].max())
            if maximum > minimum:
                plages[colonne] = (minimum, maximum)
            else:  # constante : pas de plage, mais on garde sa valeur pour reperer une valeur aberrante
                constantes[colonne] = minimum
        _PLAGES_ENTRAINEMENT[sous_jeu] = plages
        _CONSTANTES_ENTRAINEMENT[sous_jeu] = constantes
    return _PLAGES_ENTRAINEMENT[sous_jeu]


def colonnes_constantes(sous_jeu):
    """
    Valeur des colonnes constantes sur le train brut du sous-jeu (reglages et capteurs que les modeles n'utilisent pas).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    dict
        colonne -> valeur constante (ex. sensor_1 -> 518.67 sur FD001).
    """
    plages_entrainement(sous_jeu)  # remplit aussi le cache des constantes
    return _CONSTANTES_ENTRAINEMENT[sous_jeu]


def ecart_constante_inhabituel(valeur, constante):
    """
    Dit si une valeur s'eloigne beaucoup de la constante observee a l'entrainement pour cette colonne.

    Parameters
    ----------
    valeur : float
        La mesure lue.
    constante : float
        La valeur constante du train.

    Returns
    -------
    bool
        Vrai si l'ecart depasse SEUIL_ECART_CONSTANTE * max(|constante|, 1).
    """
    echelle = max(abs(constante), 1.0)  # plancher de 1 : une constante proche de 0 ne rend pas le test trop strict
    return abs(valeur - constante) > SEUIL_ECART_CONSTANTE * echelle


def verifier_plage(valeur, numero_ligne, colonne, sous_jeu, plages):
    """
    Refuse une mesure hors de la plage d'entrainement du sous-jeu, elargie de MARGE_PLAGE_ENTRAINEMENT.

    Parameters
    ----------
    valeur : float
        La mesure lue.
    numero_ligne : int
        Le numero de ligne dans le fichier (a partir de 1), pour le message.
    colonne : str
        Le nom de la colonne.
    sous_jeu : str
        Le sous-jeu selectionne (pour le message).
    plages : dict
        Le resultat de `plages_entrainement`.

    Raises
    ------
    ErreurFichierMesures
        Si la valeur sort de la plage admise.
    """
    if colonne not in plages:
        return
    minimum, maximum = plages[colonne]
    marge = MARGE_PLAGE_ENTRAINEMENT * (maximum - minimum)
    if minimum - marge <= valeur <= maximum + marge:
        return
    message = (f"Ligne {numero_ligne}, colonne {colonne} : valeur {valeur:g} hors de la plage admise "
               f"[{minimum - marge:g} ; {maximum + marge:g}] (plage observée à l'entraînement de {sous_jeu} : "
               f"[{minimum:g} ; {maximum:g}], marge de {MARGE_PLAGE_ENTRAINEMENT:.0%}).")
    if colonne.startswith("op_setting_"):
        message = message + f" Ce fichier ne semble pas venir du sous-jeu {sous_jeu} sélectionné."
    raise ErreurFichierMesures(message)


def ligne_numerique(cases):
    """
    Dit si toutes les cases d'une ligne lue sont des nombres (c'est alors une ligne de mesures, pas un en-tete).

    Parameters
    ----------
    cases : list de str
        Les cases de la ligne.

    Returns
    -------
    bool
        Vrai si chaque case se convertit en nombre.
    """
    for case in cases:
        try:
            float(case.strip().strip('"'))
        except ValueError:
            return False
    return True


def verifier_regimes(mesures, sous_jeu):
    """
    Refuse un fichier a un seul regime de vol quand le sous-jeu selectionne en a six (FD002, FD004).

    Un moteur de FD001 ou FD003 reste a un regime : op_setting_1 varie de 0,01 environ sur tout le moteur. Un
    moteur de FD002 ou FD004 passe sans cesse d'un regime a l'autre (op_setting_1 entre 0 et 42). Sans cette
    regle, un fichier de FD001 passait la verification de plage de FD002 (son regime unique est l'un des six).
    Limite : sous NB_MIN_CYCLES_SIX_REGIMES cycles, un vrai moteur de FD002 peut n'avoir encore vu qu'un regime,
    donc le controle ne s'applique pas (un fichier court d'un autre sous-jeu n'est alors pas repere).

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures lues (colonnes de COLUMNS).
    sous_jeu : str ou None
        Le sous-jeu selectionne ; None : pas de controle.

    Raises
    ------
    ErreurFichierMesures
        Si le sous-jeu a six regimes et que le fichier n'en montre qu'un.
    """
    if sous_jeu not in SOUS_JEUX_SIX_REGIMES or len(mesures) < NB_MIN_CYCLES_SIX_REGIMES:
        return
    minimum = float(mesures["op_setting_1"].min())
    maximum = float(mesures["op_setting_1"].max())
    if maximum - minimum >= ETENDUE_MIN_SIX_REGIMES:
        return
    raise ErreurFichierMesures(
        f"Les réglages de vol de ce fichier restent dans un seul régime (op_setting_1 entre {minimum:g} et "
        f"{maximum:g} sur {len(mesures)} cycles), alors qu'un moteur de {sous_jeu} passe par six régimes "
        f"(op_setting_1 de 0 à 42). Ce fichier ressemble à un sous-jeu à un seul régime (FD001 ou FD003) : "
        f"changer le sous-jeu sélectionné."
    )


def lire_fichier_mesures(contenu, sous_jeu=None):
    """
    Lit et valide un fichier de mesures d'UN moteur, au format C-MAPSS brut ou CSV.

    Formats acceptes :
    - C-MAPSS brut (comme data/test_FD00X.txt) : une ligne par cycle, 26 nombres separes par des espaces
      (unit_number, time_cycles, 3 reglages, 21 capteurs), sans en-tete ;
    - CSV avec en-tete : les 26 noms de src/preprocessing.COLUMNS (dans n'importe quel ordre), separes
      par des virgules (ou des points-virgules).
    Regles : un seul moteur ; cycles consecutifs 1, 2, 3, ... dans l'ordre ; uniquement des nombres finis ;
    si `sous_jeu` est donne, chaque reglage et capteur reste dans la plage du train de ce sous-jeu (`verifier_plage`).

    Parameters
    ----------
    contenu : bytes ou str
        Le contenu du fichier.
    sous_jeu : str ou None, optionnel
        Le sous-jeu selectionne ("FD001" a "FD004") ; None : pas de controle de plage.

    Returns
    -------
    pandas.DataFrame
        Les mesures, colonnes dans l'ordre de COLUMNS, unit_number et time_cycles entiers, index 0..n-1.
        `mesures.attrs["avertissements"]` : liste de textes (vide s'il n'y en a pas), un par colonne constante
        a l'entrainement dont une valeur est tres eloignee (non refusee : les modeles ne lisent pas ces colonnes).

    Raises
    ------
    ErreurFichierMesures
        Avec un message en francais qui dit quoi corriger.
    """
    texte = decoder_contenu(contenu)
    plages = {}  # vide : pas de controle de plage
    constantes = {}  # vide : pas de controle des colonnes constantes
    if sous_jeu is not None:
        plages = plages_entrainement(sous_jeu)
        constantes = colonnes_constantes(sous_jeu)
    inhabituelles = {}  # colonne constante -> [premiere ligne fautive, valeur, nombre de lignes fautives]

    # lignes non vides (les fichiers NASA finissent souvent par des espaces et une ligne vide)
    lignes = []
    numeros_lignes = []
    morceaux_texte = texte.splitlines()
    for position in range(len(morceaux_texte)):
        ligne = morceaux_texte[position].strip()
        if ligne != "":
            lignes.append(ligne)
            numeros_lignes.append(position + 1)  # numero de ligne dans le fichier, pour les messages
    if len(lignes) == 0:
        raise ErreurFichierMesures("Le fichier est vide.")

    # format : CSV avec en-tete si la premiere ligne contient le nom de la premiere colonne
    avec_en_tete = COLUMNS[0] in lignes[0].lower()  # sans tenir compte de la casse (UNIT_NUMBER, Unit_Number...)
    separateur = None  # None : espaces de largeur variable (format C-MAPSS brut)
    noms = list(COLUMNS)
    lignes_donnees = lignes
    numeros_donnees = numeros_lignes
    if avec_en_tete:
        separateur = ","
        if ";" in lignes[0] and "," not in lignes[0]:
            separateur = ";"
        noms = []
        for nom in lignes[0].split(separateur):
            noms.append(nom.strip().strip('"').lower())  # noms normalises en minuscules
        inconnus = []
        for nom in noms:
            if nom not in COLUMNS:
                inconnus.append(nom)
        manquants = []
        for nom in COLUMNS:
            if nom not in noms:
                manquants.append(nom)
        if len(inconnus) > 0:
            raise ErreurFichierMesures(f"Colonnes inconnues dans l'en-tête : {', '.join(inconnus)}.")
        if len(manquants) > 0:
            raise ErreurFichierMesures(f"Colonnes manquantes dans l'en-tête : {', '.join(manquants)}.")
        if len(set(noms)) != len(noms):
            raise ErreurFichierMesures("Une colonne apparaît deux fois dans l'en-tête.")
        lignes_donnees = lignes[1:]
        numeros_donnees = numeros_lignes[1:]
    if len(lignes_donnees) == 0:
        raise ErreurFichierMesures("Aucune ligne de mesures après l'en-tête.")
    if len(lignes_donnees) > NB_MAX_CYCLES_FICHIER:
        raise ErreurFichierMesures(
            f"{len(lignes_donnees)} lignes : au plus {NB_MAX_CYCLES_FICHIER} cycles attendus pour un moteur."
        )

    # conversion case par case (message precis a la premiere erreur)
    valeurs = []
    for position in range(len(lignes_donnees)):
        numero = numeros_donnees[position]
        if separateur is None:
            cases = lignes_donnees[position].split()  # espaces de largeur variable
        else:
            cases = lignes_donnees[position].split(separateur)
        if len(cases) != len(noms):
            message = f"Ligne {numero} : {len(cases)} valeurs au lieu de {len(noms)}."
            if position == 0 and not avec_en_tete and len(cases) == 1 and (";" in cases[0] or "," in cases[0]):
                # une seule case contenant ; ou , : fichier CSV (souvent Excel francais) sans ligne d'en-tete
                message = (message + " Séparateur ';' ou ',' sans en-tête : ajouter la ligne d'en-tête "
                           "unit_number;time_cycles;... ou séparer les valeurs par des espaces ; "
                           "séparateur décimal : utiliser le point.")
            elif position == 0 and not avec_en_tete and not ligne_numerique(cases):
                # premiere ligne sans nombre et sans nom de colonne connu : c'est probablement un en-tete mal ecrit
                message = (message + " En-tête non reconnu : noms attendus " + ", ".join(COLUMNS[:6]) + "... "
                           "(les 26 noms de src/preprocessing.COLUMNS).")
            raise ErreurFichierMesures(message)
        ligne_valeurs = []
        for indice in range(len(cases)):
            valeur = convertir_en_reel(cases[indice].strip().strip('"'), numero, noms[indice])
            verifier_plage(valeur, numero, noms[indice], sous_jeu, plages)  # sans effet si plages est vide
            if noms[indice] in constantes and ecart_constante_inhabituel(valeur, constantes[noms[indice]]):
                if noms[indice] not in inhabituelles:
                    inhabituelles[noms[indice]] = [numero, valeur, 0]
                inhabituelles[noms[indice]][2] = inhabituelles[noms[indice]][2] + 1
            ligne_valeurs.append(valeur)
        valeurs.append(ligne_valeurs)
    mesures = pd.DataFrame(valeurs, columns=noms)
    mesures = mesures[list(COLUMNS)]  # ordre de src/preprocessing.COLUMNS

    # un seul moteur, numero entier
    moteurs = mesures["unit_number"].unique()
    if len(moteurs) != 1:
        apercu = []
        for moteur in moteurs[:5]:
            apercu.append(f"{moteur:g}")
        raise ErreurFichierMesures(
            f"Le fichier contient {len(moteurs)} moteurs (unit_number {', '.join(apercu)}...) : un seul attendu."
        )
    if float(moteurs[0]) != float(int(moteurs[0])):
        raise ErreurFichierMesures(f"unit_number doit être un entier (lu : {moteurs[0]:g}).")

    # cycles : 1, 2, 3, ... dans l'ordre, sans trou ni doublon
    cycles = mesures["time_cycles"].to_numpy(dtype=float)
    for position in range(len(cycles)):
        attendu = position + 1
        if cycles[position] != attendu:
            raise ErreurFichierMesures(
                f"Ligne {numeros_donnees[position]} : cycle {cycles[position]:g} au lieu de {attendu} "
                "(cycles consécutifs à partir de 1 attendus)."
            )

    mesures["unit_number"] = mesures["unit_number"].astype(int)
    mesures["time_cycles"] = mesures["time_cycles"].astype(int)
    mesures = mesures.reset_index(drop=True)

    # avertissements (rien n'est refuse : les modeles n'utilisent pas ces colonnes) : un message par colonne
    avertissements = []
    for colonne in inhabituelles:
        ligne_fautive, valeur_fautive, nombre = inhabituelles[colonne]
        avertissements.append(
            f"colonne {colonne} ignorée par les modèles, valeur inhabituelle : {valeur_fautive:g} à la ligne "
            f"{ligne_fautive} ({nombre} ligne(s) concernée(s) ; valeur constante à l'entraînement de {sous_jeu} : "
            f"{constantes[colonne]:g}). La prédiction n'est pas modifiée."
        )
    verifier_regimes(mesures, sous_jeu)  # un fichier a un seul regime n'est pas un moteur de FD002/FD004
    mesures.attrs["avertissements"] = avertissements  # lu par l'application : mesures.attrs.get("avertissements", [])
    return mesures


# ---------------------------------------------------------------------------------------------------
# Prediction en direct
# ---------------------------------------------------------------------------------------------------

def verifier_mesures(mesures):
    """
    Verifie que des mesures decrivent UN moteur, avec des cycles consecutifs a partir de 1.

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures brutes (colonnes de src/preprocessing.COLUMNS).

    Raises
    ------
    ValueError
        Sinon.
    """
    if len(mesures) == 0:
        raise ValueError("Aucune mesure.")
    if mesures["unit_number"].nunique() != 1:
        raise ValueError("Les mesures doivent décrire un seul moteur.")
    cycles = mesures["time_cycles"].to_numpy()
    attendus = np.arange(1, len(cycles) + 1)
    if not np.array_equal(cycles, attendus):
        raise ValueError("Les cycles doivent être 1, 2, 3, ... dans l'ordre.")


def chemin_calibration_intervalles(sous_jeu, dossier=None):
    """
    Chemin du fichier versionne des demi-largeurs d'intervalle d'un sous-jeu (ecrit par scripts/calibrer_intervalles.py).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    dossier : str ou None, optionnel
        Dossier des fichiers (None : DOSSIER_INTERVALLES).

    Returns
    -------
    str
        Le chemin de docs/resultats/intervalles/intervalles_<SOUS_JEU>.json.
    """
    if dossier is None:
        dossier = DOSSIER_INTERVALLES
    return os.path.join(dossier, f"intervalles_{sous_jeu}.json")


def lire_calibration_intervalles(sous_jeu, dossier=None):
    """
    Lit le fichier des demi-largeurs d'intervalle d'un sous-jeu. Ne leve jamais d'erreur : sans fichier, pas d'intervalle.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    dossier : str ou None, optionnel
        Dossier des fichiers (None : DOSSIER_INTERVALLES).

    Returns
    -------
    (dict ou None, str)
        Le contenu du fichier (cles "bornes_tranches", "niveau_vise", "modeles"...) et "" ; ou None et un
        message qui dit pourquoi il n'y a pas d'intervalle et quelle commande lancer.
    """
    chemin = chemin_calibration_intervalles(sous_jeu, dossier)
    commande = "python scripts/calibrer_intervalles.py"
    if not os.path.exists(chemin):
        return None, f"Pas d'intervalle calibré : {chemin_lisible(chemin)} est absent (lancer {commande})."
    try:
        with open(chemin, "r", encoding="utf-8") as fichier:
            calibration = json.load(fichier)
        # contenu minimal attendu : les bornes des tranches et un dictionnaire de modeles
        if not isinstance(calibration["bornes_tranches"], list) or not isinstance(calibration["modeles"], dict):
            raise ValueError("bornes_tranches ou modeles mal formes")
        # chaque modele doit avoir une demi-largeur par tranche (nombre de bornes + 1)
        nb_tranches = len(calibration["bornes_tranches"]) + 1
        for modele in calibration["modeles"]:
            demi_largeurs = calibration["modeles"][modele]["demi_largeurs"]
            if not isinstance(demi_largeurs, list) or len(demi_largeurs) != nb_tranches:
                raise ValueError(f"demi_largeurs de {modele} : {nb_tranches} valeurs attendues")
    except (OSError, ValueError, KeyError, TypeError) as erreur:  # JSON invalide, cle absente, fichier illisible
        return None, f"Pas d'intervalle calibré : {chemin_lisible(chemin)} est illisible ({erreur}) ; relancer {commande}."
    return calibration, ""


def intervalle_modele(calibration, modele, prediction, membres):
    """
    Intervalle d'un modele au cycle t : demi-largeur calibree (arbres, ensemble de 5 LSTM), sinon enveloppe des reseaux.

    Ordre : (a) si le fichier de calibration a une entree pour ce modele (MODELES_INTERVALLE_CALIBRE), intervalle
    calibre ; (b) sinon, pour un ensemble de reseaux, l'enveloppe (repli, non calibree) ; (c) sinon, aucun intervalle.

    Parameters
    ----------
    calibration : dict ou None
        Le contenu de `lire_calibration_intervalles` (None : pas de fichier, donc pas d'intervalle calibre).
    modele : str
        La cle du modele.
    prediction : float
        La RUL predite par le modele au cycle t.
    membres : list ou None
        Les predictions de chaque reseau d'un ensemble (None ou une seule valeur : pas d'ensemble).

    Returns
    -------
    dict ou None
        "bas", "haut" (cycles) et "nature" ("calibre" : quantile des erreurs de validation croisee ; "dispersion" :
        enveloppe non calibree des reseaux, repli) ; None si ce modele n'a pas d'intervalle.
    """
    # (a) intervalle calibre : le fichier de calibration a une entree pour ce modele
    if calibration is not None and modele in MODELES_INTERVALLE_CALIBRE and modele in calibration["modeles"]:
        demi_largeurs = calibration["modeles"][modele]["demi_largeurs"]
        bas, haut = calcul_intervalle.intervalle_arbres(prediction, demi_largeurs, tuple(calibration["bornes_tranches"]))
        return {"bas": bas, "haut": haut, "nature": "calibre"}
    # (b) repli : enveloppe des reseaux d'un ensemble, non calibree
    if membres is not None and len(membres) > 1:
        bas, haut = calcul_intervalle.enveloppe(membres)
        return {"bas": bas, "haut": haut, "nature": "dispersion"}
    # (c) pas d'intervalle pour ce modele
    return None


def fenetres_reseau(entree, preparees):
    """
    Fenetres d'entree d'un reseau : une par ligne des mesures preparees, telles que le reseau les lit.

    C'est la construction de `predire_un_modele`, extraite pour que l'explication des reseaux
    (src/explicabilite_reseaux.py) explique EXACTEMENT la fenetre qui produit la prediction.

    Parameters
    ----------
    entree : dict
        La description d'un reseau (`charger_modeles`, cle "modeles", famille "sequentiel").
    preparees : pandas.DataFrame
        Les mesures preparees par `appliquer_preparation` (un ou plusieurs moteurs, cycles dans l'ordre).

    Returns
    -------
    numpy.ndarray
        float32, forme (nb_lignes, longueur, nb_entrees) ; la derniere fenetre d'un moteur est celle de son
        dernier cycle (cycles 1..t seulement : jamais de futur).
    """
    avec_age = ajouter_time_cycles_echelle(preparees)  # time_cycles / 100, constante fixe
    if entree.get("ecart_initial") is not None:
        # ecart a l'etat initial : calcule sur les seuls cycles 1..t de ce moteur (src/features.py, causal), puis
        # mis a l'echelle avec les bornes min-max apprises sur le train (lues dans le fichier .pt, rien n'est reappris)
        k = int(entree["ecart_initial"])
        avec_age, colonnes_ecart = ajouter_ecart_etat_initial(avec_age, entree["capteurs"], k)
        avec_age, _ = appliquer_min_max(avec_age, colonnes_ecart, entree["min_max_ecart_initial"])
    fenetres, _, _, _ = construire_fenetres(avec_age, entree["colonnes_entree"], longueur=entree["longueur_fenetre"])
    return fenetres


def predire_un_modele(entree, preparees, membres=None):
    """
    RUL predite par UN modele au DERNIER cycle des mesures preparees (>= 0, en cycles).

    Parameters
    ----------
    entree : dict
        La description du modele (`charger_modeles`, cle "modeles").
    preparees : pandas.DataFrame
        Les mesures 1..t preparees par `appliquer_preparation` (dernier cycle = t).
    membres : list ou None, optionnel
        Pour un ensemble de reseaux : liste VIDE a remplir avec la prediction de chaque reseau (dans l'ordre des
        graines), pour l'enveloppe de l'intervalle. None (defaut) : rien n'est garde ; la valeur renvoyee ne change pas.

    Returns
    -------
    float
        La RUL predite au cycle t.
    """
    if entree["famille"] == "arbres":
        # une ligne : les features du cycle t (meme ordre que le train), RUL negative ramenee a 0
        ligne = preparees[entree["feature_cols"]].iloc[[-1]]
        prediction = np.asarray(entree["objet"].predict(ligne), dtype=float)
        # une ligne en entree : une seule valeur attendue en sortie ; toute autre forme (valeurs en trop, plusieurs
        # colonnes) viole l'interface d'un modele et ne doit pas passer en silence (tests/test_remplacement.py)
        if prediction.shape != (1,):
            raise ValueError(f"Prédiction inexploitable : le modèle a rendu une sortie de forme {prediction.shape} "
                             f"pour une seule ligne, une valeur attendue.")
        return float(np.clip(prediction, a_min=0.0, a_max=None)[0])

    # reseau : fenetre des `longueur` derniers cycles (1..t seulement, remplissage par le cycle 1 au debut)
    fenetre_t = fenetres_reseau(entree, preparees)[-1:]  # la fenetre du cycle t (forme 1 x longueur x entrees)
    lot = np.repeat(fenetre_t, TAILLE_LOT_RESEAU, axis=0)  # copies de la MEME fenetre (voir TAILLE_LOT_RESEAU)
    reseaux = entree.get("objets", [entree["objet"]])
    somme = 0.0
    for reseau in reseaux:  # ensemble : moyenne simple des predictions des reseaux (poids egaux)
        valeur = float(predire(reseau, lot)[0])  # src/deep_learning.py : x 125 puis clip a 0
        if membres is not None:
            membres.append(valeur)  # prediction individuelle gardee pour l'enveloppe de l'intervalle
        somme = somme + valeur
    return somme / len(reseaux)


def predire_au_cycle(inference, mesures, cycle, modeles=None, moteur=None):
    """
    RUL predite par chaque modele au cycle t, a partir des SEULES mesures brutes des cycles 1..t.

    Etapes : (1) on garde les lignes de cycle <= t (copie : rien d'autre n'est transmis) ; (2) preparation
    de ces lignes avec les parametres appris sur le train (`appliquer_preparation` : regime par K-Means,
    min / max du train, lissage et statistiques glissantes causales ; rien n'est reappris) ; (3) chaque modele
    predit au cycle t (arbres : la ligne du cycle t ; reseau : la fenetre des 30 derniers cycles).

    Parameters
    ----------
    inference : dict
        Le resultat de `charger_modeles`.
    mesures : pandas.DataFrame
        Les mesures brutes du moteur (cycles 1..n, n >= t) ; les cycles > t ne sont jamais lus.
    cycle : int
        Le cycle t ("present").
    modeles : list de str ou None, optionnel
        Les modeles a faire predire (None : tous les modeles disponibles).
    moteur : str ou int ou None, optionnel
        Le nom du moteur dans le journal (src/journal.py). None (defaut) : rien n'est journalise ; la page
        "Tester un moteur" le donne, une fois par (moteur, cycle, modele) calcule. Les autres appelants (preuve
        anti-triche, evaluation, tests) ne le donnent pas : ils ne remplissent pas le journal.

    Returns
    -------
    dict
        "cycle" (int), "nb_cycles_recus" (int, = t), "predictions" (dict cle -> RUL predite), "intervalles"
        (dict cle -> {"bas", "haut", "nature"} : pour les arbres, l'intervalle calibre lu dans
        docs/resultats/intervalles/ ; pour l'ensemble de 5 LSTM, de meme, ou, a defaut d'entree "lstm", l'enveloppe de
        ses reseaux ; les autres modeles n'y figurent pas), "message_intervalle" ("" ou pourquoi il n'y a pas
        d'intervalle calibre), "temps_ms"
        (dict cle -> millisecondes du modele seul), "temps_preparation_ms" (preparation commune),
        "temps_total_ms" (preparation + tous les modeles).

    Raises
    ------
    ValueError
        Cycle hors des mesures, mesures invalides, ou modele indisponible.
    ErreurFichierMesures
        Prediction non finie ou negative (sous-classe de ValueError).
    """
    debut_total = time.perf_counter()
    cycle = int(cycle)
    if modeles is None:
        modeles = list(inference["modeles"].keys())
    for modele in modeles:
        if modele not in inference["modeles"]:
            raise ValueError(f"Modèle indisponible : {modele!r}.")

    # 1. les seules mesures transmises : cycles 1..t (copie independante)
    recues = mesures[mesures["time_cycles"] <= cycle].reset_index(drop=True)
    verifier_mesures(recues)
    if int(recues["time_cycles"].iloc[-1]) != cycle:
        raise ValueError(f"Cycle {cycle} absent des mesures (dernier cycle : {int(mesures['time_cycles'].max())}).")

    # 2. preparation avec les parametres appris sur le train (transform seul)
    debut = time.perf_counter()
    preparees = appliquer_preparation(inference["contexte"], recues)
    temps_preparation = 1000.0 * (time.perf_counter() - debut)

    # 3. une prediction par modele, chronometree
    predictions = {}
    temps = {}
    tous_les_membres = {}  # pour un ensemble de reseaux : la prediction de chaque reseau (enveloppe de l'intervalle)
    for modele in modeles:
        entree = inference["modeles"][modele]  # un modele a arbres porte ses colonnes ("feature_cols")
        debut = time.perf_counter()
        if entree.get("famille") == "sequentiel" and len(entree.get("objets", [])) > 1:
            membres = []  # rempli par predire_un_modele : les 5 predictions que le code calcule deja avant la moyenne
            predictions[modele] = predire_un_modele(entree, preparees, membres)
            tous_les_membres[modele] = membres
        else:
            predictions[modele] = predire_un_modele(entree, preparees)
        # derniere barriere : jamais de RUL non finie ou negative affichee comme une RUL valide
        if not np.isfinite(predictions[modele]) or predictions[modele] < 0:
            raise ErreurFichierMesures(f"Prédiction inexploitable de {nom_modele(modele)} au cycle {cycle} "
                                       f"({predictions[modele]}) : les mesures sortent du domaine d'apprentissage.")
        temps[modele] = 1000.0 * (time.perf_counter() - debut)

    # temps total fige ici : il ne compte pas la lecture du fichier d'intervalles de l'etape 4
    temps_total = float(1000.0 * (time.perf_counter() - debut_total))

    # 4. intervalle de chaque modele qui en a un (hors chronometrage : les temps affiches restent ceux des modeles)
    calibration = None
    message_intervalle = ""
    for modele in modeles:
        if modele in MODELES_INTERVALLE_CALIBRE and calibration is None and message_intervalle == "":
            calibration, message_intervalle = lire_calibration_intervalles(inference.get("sous_jeu", ""))  # objet sans sous-jeu : pas de fichier, pas d'erreur
    intervalles = {}
    for modele in modeles:
        membres = tous_les_membres.get(modele)
        un_intervalle = intervalle_modele(calibration, modele, predictions[modele], membres)
        if un_intervalle is not None:
            intervalles[modele] = un_intervalle

    resultat = {}
    resultat["cycle"] = cycle
    resultat["nb_cycles_recus"] = int(len(recues))
    resultat["predictions"] = predictions
    resultat["intervalles"] = intervalles  # modele -> {"bas", "haut", "nature"} ; absent si le modele n'a pas d'intervalle
    resultat["message_intervalle"] = message_intervalle  # "" ou la raison de l'absence d'intervalle calibre
    resultat["temps_ms"] = temps
    resultat["temps_preparation_ms"] = float(temps_preparation)
    resultat["temps_total_ms"] = temps_total  # mesure AVANT l'intervalle et le journal

    # trace : un evenement par modele predit (apres le chronometrage, le journal n'alourdit pas les temps affiches)
    if moteur is not None:
        for modele in modeles:
            journal.enregistrer("prediction", {
                "sous_jeu": inference["sous_jeu"],
                "moteur": moteur,
                "cycle": cycle,
                "modele": modele,
                "rul_predite": round(float(predictions[modele]), 2),
                "temps_modele_ms": round(float(temps[modele]), 2),
                "temps_preparation_ms": round(float(temps_preparation), 2),
            })
    return resultat


def predire_trajectoire(inference, mesures, cycles=None, modeles=None):
    """
    Repete `predire_au_cycle` a plusieurs cycles : une troncature et une preparation par cycle.

    Parameters
    ----------
    inference : dict
        Le resultat de `charger_modeles`.
    mesures : pandas.DataFrame
        Les mesures brutes du moteur.
    cycles : list de int ou None, optionnel
        Les cycles voulus (None : tous, de 1 au dernier).
    modeles : list de str ou None, optionnel
        Les modeles (None : tous les modeles disponibles).

    Returns
    -------
    pandas.DataFrame
        Une ligne par cycle : "time_cycles", une colonne par modele (RUL predite), "temps_total_ms".
    """
    if cycles is None:
        cycles = []
        for cycle in mesures["time_cycles"].tolist():
            cycles.append(int(cycle))
    lignes = []
    for cycle in cycles:
        resultat = predire_au_cycle(inference, mesures, cycle, modeles)
        ligne = {}
        ligne["time_cycles"] = int(cycle)
        for modele in resultat["predictions"]:
            ligne[modele] = resultat["predictions"][modele]
        ligne["temps_total_ms"] = resultat["temps_total_ms"]
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def ecarts_aux_predictions_precalculees(inference, moteur, cycles, mesures=None, modeles=None, dossier_predictions=None):
    """
    Compare l'inference en direct d'un moteur test aux fichiers precalcules sorties/predictions/<SJ>__<modele>.csv.gz.

    Parameters
    ----------
    inference : dict
        Le resultat de `charger_modeles`.
    moteur : int
        Le numero du moteur test.
    cycles : list de int
        Les cycles a comparer.
    mesures : pandas.DataFrame ou None, optionnel
        Les mesures du moteur (None : lues dans test_FD00X.txt).
    modeles : list de str ou None, optionnel
        Les modeles (None : tous les modeles disponibles).
    dossier_predictions : str ou None, optionnel
        Dossier des fichiers precalcules (None : celui du contrat).

    Returns
    -------
    (pandas.DataFrame, dict)
        Le tableau "modele", "time_cycles", "rul_directe", "rul_precalculee", "ecart_absolu", et les modeles
        sans fichier precalcule (cle -> raison).
    """
    sous_jeu = inference["sous_jeu"]
    if mesures is None:
        mesures = mesures_moteur_test(sous_jeu, moteur)["mesures"]
    if modeles is None:
        modeles = list(inference["modeles"].keys())

    # fichiers precalcules : une serie (moteur, cycle) -> RUL predite par modele (meme lecture que la preuve
    # affichee par la demo, `preuve_anti_triche`)
    references, absents = predictions_precalculees_moteur(sous_jeu, moteur, modeles, dossier_predictions)

    lignes = []
    for cycle in cycles:
        modeles_compares = []
        for modele in modeles:
            if modele in references:
                modeles_compares.append(modele)
        if len(modeles_compares) == 0:
            break
        resultat = predire_au_cycle(inference, mesures, cycle, modeles_compares)
        for modele in modeles_compares:
            ligne = {}
            ligne["modele"] = modele
            ligne["time_cycles"] = int(cycle)
            ligne["rul_directe"] = resultat["predictions"][modele]
            ligne["rul_precalculee"] = float(references[modele].loc[int(cycle)])
            ligne["ecart_absolu"] = abs(ligne["rul_directe"] - ligne["rul_precalculee"])
            lignes.append(ligne)
    return pd.DataFrame(lignes, columns=["modele", "time_cycles", "rul_directe", "rul_precalculee", "ecart_absolu"]), absents


# ---------------------------------------------------------------------------------------------------
# Preuve en direct que la demo ne triche pas (bouton de la page "Tester un moteur" ET tests/test_anti_triche.py)
# ---------------------------------------------------------------------------------------------------

def predictions_precalculees_moteur(sous_jeu, moteur, modeles, dossier_predictions=None):
    """
    Lit, pour un moteur test, la RUL predite a l'avance par chaque modele (fichiers sorties/predictions/).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    moteur : int
        Le numero du moteur test.
    modeles : list de str
        Les modeles.
    dossier_predictions : str ou None, optionnel
        Dossier des fichiers precalcules (None : celui du contrat).

    Returns
    -------
    (dict, dict)
        modele -> serie pandas (index "time_cycles", valeur : RUL predite a l'avance), et les modeles sans
        fichier precalcule lisible (modele -> raison).
    """
    references = {}
    absents = {}
    for modele in modeles:
        # fichier <SOUS_JEU>__<modele>.csv.gz : absent ou invalide -> raison notee, jamais d'erreur bloquante
        try:
            df, _ = lire_predictions(sous_jeu, modele, dossier_predictions)
        except (FileNotFoundError, ValueError) as erreur:
            absents[modele] = f"fichier précalculé absent ou invalide ({erreur})"
            continue
        # les lignes de ce moteur seulement, rangees par cycle
        lignes_moteur = df[df["unit_number"] == int(moteur)]
        references[modele] = lignes_moteur.set_index("time_cycles")["rul_predite"]
    return references, absents


def saboter_futur(mesures, cycle, mode):
    """
    Copie des mesures dont les vols APRES le cycle t sont sabotes ; les vols 1..t restent intacts.

    Exemple : t = 50, mode "x1000" -> les capteurs et reglages des vols 51, 52, ... sont multiplies par 1000 ;
    mode "efface" -> ils sont remplaces par NaN (valeur manquante). Les colonnes sabotees sont COLONNES_SABOTEES.

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures brutes du moteur (colonnes de src/preprocessing.COLUMNS).
    cycle : int
        Le cycle t ("maintenant") : les vols de numero > t sont sabotes.
    mode : str
        "x1000" ou "efface" (MODES_SABOTAGE).

    Returns
    -------
    pandas.DataFrame
        Une copie sabotee (les mesures d'origine ne sont pas modifiees).

    Raises
    ------
    ValueError
        Si le mode est inconnu.
    """
    if mode not in MODES_SABOTAGE:
        raise ValueError(f"Sabotage inconnu : {mode!r} (attendu : {MODES_SABOTAGE}).")

    # copie : les vraies mesures restent intactes pour la prediction de reference
    sabotees = mesures.copy()
    # colonnes de mesure en reels : certains capteurs sont des entiers dans le fichier brut, et un entier ne peut
    # pas recevoir de NaN (la valeur des vols 1..t ne change pas : 392 devient 392.0)
    for colonne in COLONNES_SABOTEES:
        sabotees[colonne] = sabotees[colonne].astype(float)

    # les vols du futur : numero de cycle strictement plus grand que t
    masque_futur = sabotees["time_cycles"] > int(cycle)
    if mode == "x1000":
        # futur multiplie par 1000 : un modele qui lirait le futur changerait completement d'avis
        sabotees.loc[masque_futur, COLONNES_SABOTEES] = sabotees.loc[masque_futur, COLONNES_SABOTEES] * FACTEUR_SABOTAGE
    else:
        # futur efface : la preparation refuserait des NaN si elle les recevait
        sabotees.loc[masque_futur, COLONNES_SABOTEES] = np.nan
    return sabotees


def choisir_capteur_preuve(inference, mesures):
    """
    Le capteur trace par le graphique de la preuve : un capteur garde par la preparation, et qui varie.

    Parameters
    ----------
    inference : dict
        Le resultat de `charger_modeles` (cle "contexte" : capteurs gardes apres retrait des capteurs constants).
    mesures : pandas.DataFrame
        Les mesures brutes du moteur.

    Returns
    -------
    str
        Le nom de colonne du capteur (ex. "sensor_11").
    """
    capteurs_gardes = inference["contexte"]["capteurs"]

    # candidats : d'abord les capteurs preferes (CAPTEURS_PREUVE_PREFERES), puis les autres capteurs gardes
    candidats = []
    for capteur in CAPTEURS_PREUVE_PREFERES:
        if capteur in capteurs_gardes:
            candidats.append(capteur)
    for capteur in capteurs_gardes:
        if capteur not in candidats:
            candidats.append(capteur)

    # le premier candidat qui prend au moins deux valeurs sur ce moteur (sinon la courbe serait plate)
    for capteur in candidats:
        if mesures[capteur].nunique() > 1:
            return capteur
    if len(candidats) > 0:
        return candidats[0]
    return CAPTEURS_PREUVE_PREFERES[0]


def preuve_anti_triche(inference, mesures, cycle, moteur=None, modeles=None, dossier_predictions=None):
    """
    Preuve en direct, au cycle t : le modele ne lit pas le futur, et le calcul en direct = le fichier precalcule.

    C'est la fonction appelee par le bouton "Saboter les vols futurs" de la demo ET par le test
    `test_cycles_futurs_sans_effet` (tests/test_anti_triche.py) : l'ecran montre exactement ce que le test verifie.

    Pour chaque modele, quatre predictions au cycle t :
    1. "rul_normale" : avec les vraies mesures (meme calcul que la page, `predire_au_cycle`) ;
    2. "rul_futur_x1000" : avec les mesures des vols > t multipliees par 1000 (`saboter_futur`) ;
    3. "rul_futur_efface" : avec les mesures des vols > t effacees (NaN) ;
    4. "rul_precalculee" : la valeur du fichier sorties/predictions/<SOUS_JEU>__<modele>.csv.gz pour ce moteur
       et ce cycle (seulement pour un moteur du jeu de test : un fichier importe n'a pas de fichier precalcule).
    Verdicts : 2 et 3 doivent etre EXACTEMENT egales a 1 (au dernier chiffre pres) ; 4 a TOLERANCE_PRECALCULE pres.

    Parameters
    ----------
    inference : dict
        Le resultat de `charger_modeles`.
    mesures : pandas.DataFrame
        Les mesures brutes du moteur (cycles 1..n).
    cycle : int
        Le cycle t ("maintenant").
    moteur : int ou None, optionnel
        Le numero du moteur dans test_FD00X.txt ; None pour un fichier importe (pas de comparaison au fichier
        precalcule : un numero de moteur importe ne designe pas un moteur test).
    modeles : list de str ou None, optionnel
        Les modeles (None : tous les modeles disponibles).
    dossier_predictions : str ou None, optionnel
        Dossier des fichiers precalcules (None : celui du contrat).

    Returns
    -------
    dict
        "cycle" (t), "dernier_cycle" (n), "a_un_futur" (Vrai si t < n : il y a des vols a saboter),
        "nb_cycles_recus" (cycles transmis aux modeles, = t), "mesures_x1000" et "mesures_effacees" (les mesures
        sabotees, pour le graphique), "tableau" (DataFrame, une ligne par modele : modele, rul_normale,
        rul_futur_x1000, rul_futur_efface, rul_precalculee, ecart_x1000, ecart_efface, ecart_precalcule,
        identique_x1000, identique_efface, egal_precalcule), "precalcule_absent" (modele -> raison),
        "verdict_futur" (bool : tous identiques), "verdict_precalcule" (bool, ou None si aucune comparaison).
    """
    cycle = int(cycle)
    if modeles is None:
        modeles = list(inference["modeles"].keys())
    dernier_cycle = int(mesures["time_cycles"].max())

    # 1. prediction de reference : les vraies mesures
    normale = predire_au_cycle(inference, mesures, cycle, modeles)

    # 2. futur multiplie par 1000
    mesures_x1000 = saboter_futur(mesures, cycle, "x1000")
    avec_x1000 = predire_au_cycle(inference, mesures_x1000, cycle, modeles)

    # 3. futur efface
    mesures_effacees = saboter_futur(mesures, cycle, "efface")
    avec_effacees = predire_au_cycle(inference, mesures_effacees, cycle, modeles)

    # 4. fichier precalcule : seulement pour un moteur du jeu de test
    references = {}
    absents = {}
    if moteur is None:
        for modele in modeles:
            absents[modele] = "fichier importé : aucune prédiction calculée à l'avance pour ce moteur"
    else:
        references, absents = predictions_precalculees_moteur(inference["sous_jeu"], moteur, modeles,
                                                              dossier_predictions)

    # 5. une ligne par modele : les quatre predictions, les ecarts et les verdicts
    lignes = []
    for modele in modeles:
        rul_normale = float(normale["predictions"][modele])
        rul_x1000 = float(avec_x1000["predictions"][modele])
        rul_efface = float(avec_effacees["predictions"][modele])

        ligne = {}
        ligne["modele"] = modele
        ligne["rul_normale"] = rul_normale
        ligne["rul_futur_x1000"] = rul_x1000
        ligne["rul_futur_efface"] = rul_efface
        ligne["ecart_x1000"] = abs(rul_x1000 - rul_normale)
        ligne["ecart_efface"] = abs(rul_efface - rul_normale)
        # egalite STRICTE : le futur ne doit rien changer, pas meme le dernier chiffre
        ligne["identique_x1000"] = bool(rul_x1000 == rul_normale)
        ligne["identique_efface"] = bool(rul_efface == rul_normale)

        # comparaison au fichier precalcule (valeur manquante si le fichier ou le cycle manque)
        ligne["rul_precalculee"] = np.nan
        ligne["ecart_precalcule"] = np.nan
        ligne["egal_precalcule"] = None
        if modele in references:
            serie = references[modele]
            if cycle in serie.index:
                rul_precalculee = float(serie.loc[cycle])
                ligne["rul_precalculee"] = rul_precalculee
                ligne["ecart_precalcule"] = abs(rul_normale - rul_precalculee)
                ligne["egal_precalcule"] = bool(ligne["ecart_precalcule"] <= TOLERANCE_PRECALCULE)
            else:
                absents[modele] = f"moteur ou cycle {cycle} absent du fichier précalculé"
        lignes.append(ligne)

    colonnes = ["modele", "rul_normale", "rul_futur_x1000", "rul_futur_efface", "rul_precalculee", "ecart_x1000",
                "ecart_efface", "ecart_precalcule", "identique_x1000", "identique_efface", "egal_precalcule"]
    tableau = pd.DataFrame(lignes, columns=colonnes)

    # verdicts d'ensemble : la preuve du futur vaut pour TOUS les modeles ; celle du fichier, pour ceux compares
    verdict_futur = True
    verdict_precalcule = None
    for ligne in lignes:
        if not ligne["identique_x1000"] or not ligne["identique_efface"]:
            verdict_futur = False
        if ligne["egal_precalcule"] is not None:
            if verdict_precalcule is None:
                verdict_precalcule = True
            if not ligne["egal_precalcule"]:
                verdict_precalcule = False

    resultat = {}
    resultat["cycle"] = cycle
    resultat["dernier_cycle"] = dernier_cycle
    resultat["a_un_futur"] = bool(cycle < dernier_cycle)
    resultat["nb_cycles_recus"] = int(normale["nb_cycles_recus"])
    resultat["mesures_x1000"] = mesures_x1000
    resultat["mesures_effacees"] = mesures_effacees
    resultat["tableau"] = tableau
    resultat["precalcule_absent"] = absents
    resultat["verdict_futur"] = verdict_futur
    resultat["verdict_precalcule"] = verdict_precalcule
    return resultat


# ---------------------------------------------------------------------------------------------------
# Ligne de commande : construire les artefacts des modeles a arbres et verifier l'egalite avec les fichiers precalcules
# ---------------------------------------------------------------------------------------------------

def construire_artefacts(sous_jeux=None, forcer=False):
    """
    Construit (ou relit) les artefacts des modeles a arbres de chaque sous-jeu et verifie l'inference en direct.

    Appele par scripts/preparer_demo.py (dans un sous-processus : ce module charge PyTorch). Verification :
    pour le premier moteur test, aux cycles 1, milieu et dernier, ecart maximal entre l'inference en direct
    et chaque fichier precalcule present.

    Parameters
    ----------
    sous_jeux : list de str ou None, optionnel
        Les sous-jeux (None : les quatre).
    forcer : bool, optionnel
        Vrai : reentraine les modeles a arbres meme si leur artefact semble a jour.

    Returns
    -------
    pandas.DataFrame
        Une ligne par (sous-jeu, modele) : "sous_jeu", "modele", "etat" (disponible ou raison),
        "ecart_max_precalcule" (NaN si pas de fichier).
    """
    if sous_jeux is None:
        sous_jeux = list(SOUS_JEUX)
    lignes = []
    for sous_jeu in sous_jeux:
        contexte = preparer_contexte(sous_jeu)
        for modele in MODELES_ARBRES:  # entraine si absent, perime ou si forcer est demande
            artefact, message = obtenir_modele_arbres(contexte, modele, None, True, True, forcer)  # models/
            if message != "":
                print(f"  {sous_jeu} : {message}", flush=True)
        # tous les modeles de la demo (le LSTM seul compris) : chacun est compare a son fichier precalcule
        inference = charger_modeles(sous_jeu, modeles=MODELES_DEMO, entrainer_si_absent=False)
        moteur = lister_moteurs_test(sous_jeu)[0]
        mesures = mesures_moteur_test(sous_jeu, moteur)["mesures"]
        dernier = int(mesures["time_cycles"].max())
        ecarts, absents = ecarts_aux_predictions_precalculees(inference, moteur, [1, (dernier + 1) // 2, dernier],
                                                               mesures=mesures)
        for modele in MODELES_DEMO:
            ligne = {}
            ligne["sous_jeu"] = sous_jeu
            ligne["modele"] = modele
            ligne["ecart_max_precalcule"] = np.nan
            if modele in inference["modeles"]:
                ligne["etat"] = "disponible"
                if modele not in absents:
                    lignes_modele = ecarts[ecarts["modele"] == modele]
                    if len(lignes_modele) > 0:
                        ligne["ecart_max_precalcule"] = float(lignes_modele["ecart_absolu"].max())
            else:
                ligne["etat"] = inference["indisponibles"].get(modele, "indisponible")
            lignes.append(ligne)
            print(f"  {sous_jeu} {modele:<15} {ligne['etat']:<12} ecart max au precalcule : "
                  f"{ligne['ecart_max_precalcule']:.3g}", flush=True)
    return pd.DataFrame(lignes)


def main(argv=None):
    """
    Point d'entree : python -m src.inference [--sous-jeux FD001 ...] [--forcer].

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Les arguments (None : ceux de la ligne de commande).

    Returns
    -------
    int
        0 si tous les ecarts mesures sont <= 1e-4 cycle, 1 sinon.
    """
    import argparse

    parseur = argparse.ArgumentParser(
        prog="python -m src.inference",
        description="Construit les artefacts des modeles a arbres et verifie l'egalite avec les fichiers precalcules.",
    )
    parseur.add_argument("--sous-jeux", nargs="+", choices=SOUS_JEUX, default=list(SOUS_JEUX))
    parseur.add_argument("--forcer", action="store_true", help="reentraine les modeles a arbres meme si leur artefact est a jour")
    arguments = parseur.parse_args(argv)
    tableau = construire_artefacts(arguments.sous_jeux, arguments.forcer)
    ecarts = tableau["ecart_max_precalcule"].dropna()
    if len(ecarts) > 0 and float(ecarts.max()) > 1e-4:
        print("  ECART > 1e-4 cycle entre inference en direct et fichier precalcule.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
