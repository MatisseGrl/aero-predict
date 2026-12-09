"""
Explicabilite des reseaux de neurones (LSTM, CNN 1D) par les gradients integres.

ATTENTION : ce ne sont PAS des valeurs de Shapley (ni des valeurs SHAP). C'est une autre methode, avec une autre
garantie (la completude, voir plus bas). Ne jamais l'appeler "SHAP" dans un texte, une figure ou une reponse.

Methode (Sundararajan, Taly et Yan, 2017, "Axiomatic Attribution for Deep Networks")
-----------------------------------------------------------------------------------
Le reseau lit une fenetre de L cycles x F variables (capteurs lisses, leur ecart a l'etat initial, age du moteur). Les
valeurs de L et F dependent du sous-jeu : le LSTM de FD001 a L = 20 et F = 31, celui de FD002 L = 20 et F = 35, celui de
FD003 L = 25 et F = 33, celui de FD004 L = 30 et F = 35. On veut savoir, pour la prediction d'UN moteur, ce que chaque variable de chaque cycle de la fenetre a apporte.

1. On choisit une REFERENCE x' : la fenetre d'un "moteur neuf moyen" (moyenne, sur les moteurs du train, de la
   premiere fenetre complete, celle du cycle L). C'est le "point de depart" de la comparaison.
2. On trace une ligne droite de x' (moteur neuf) jusqu'a x (le moteur observe) et on la parcourt en 64 petits pas.
3. A chaque pas, on mesure la pente du reseau par rapport a chaque entree (le gradient : de combien la RUL predite
   bouge si cette entree bouge un peu). On fait la moyenne des 64 pentes.
4. Attribution de la variable i au cycle j = (x_ij - x'_ij) x pente moyenne. Autrement dit : "de combien cette
   entree a change par rapport au moteur neuf" x "a quel point le reseau y est sensible, en moyenne sur le chemin".

Propriete qui rend l'explication VERIFIABLE (la completude) :

    somme de toutes les attributions = f(x) - f(x')    (a l'erreur de discretisation du chemin pres)

ou f est la sortie du reseau en cycles. C'est l'equivalent de l'additivite des arbres, mais approchee : le chemin est
coupe en 64 pas (somme de Riemann aux points milieux), donc l'egalite n'est pas exacte. On mesure et on renvoie
l'ecart (`ecart_completude`) ; il diminue quand on augmente le nombre de pas.

Petit exemple chiffre, avec un "reseau" lineaire f = 2a - b (a et b : deux entrees d'un seul cycle).
Reference x' : a' = 1, b' = 4, donc f(x') = 2 - 4 = -2. Moteur observe x : a = 3, b = 1, donc f(x) = 6 - 1 = 5.
Les pentes sont partout 2 (pour a) et -1 (pour b). Attribution de a = (3 - 1) x 2 = +4 ; attribution de b =
(1 - 4) x (-1) = +3. Somme = 7 = f(x) - f(x') = 5 - (-2). Pour un vrai reseau les pentes changent le long du chemin :
c'est pour cela qu'on en moyenne 64.

Les attributions sont ensuite additionnees : sur les L cycles de la fenetre (une valeur par variable), puis par
capteur (le capteur lisse et son ecart a l'etat initial ensemble ; l'age du moteur forme le groupe "time_cycles"),
ou sur les variables d'un meme cycle (une valeur par pas de la fenetre : quels cycles recents pesent). Pour
l'ensemble de 5 reseaux, on moyenne les attributions des 5 reseaux (la methode est lineaire dans le modele : la
completude de la moyenne est la moyenne des completudes).

Limites a connaitre (a dire au jury) :
(1) le resultat DEPEND du choix de la reference : avec un autre point de depart que le "moteur neuf moyen", les
    attributions changent (leur somme change aussi : c'est f(x) - f(x')) ;
(2) l'explication dit ce que le reseau UTILISE, pas la cause physique de la panne : deux capteurs qui derivent
    ensemble se partagent l'attribution ;
(3) la prediction brute (sortie du reseau x 125) et la prediction affichee (ramenee a 0 si negative, comme
    `predire_au_cycle`) different quand un reseau sort une valeur negative, ce qui arrive en fin de vie : la
    completude porte sur la sortie BRUTE ;
(4) la completude est approchee (64 pas pour le LSTM, 256 pour le CNN 1D, qui converge plus lentement : voir
    NB_PAS_PAR_TYPE) et l'ecart n'est pas garanti nul : il est mesure a chaque appel ;
(5) la reference est calculee sur le train seulement ; le jeu de test ne sert qu'a decrire un reseau deja entraine
    (importance globale), jamais a le choisir ni a le regler (exigence EX-10) ;
(6) l'AGE DU MOTEUR (groupe "time_cycles") ressort premier du classement global du LSTM, mais son signe n'est pas
    celui d'un capteur d'usure : il compense les capteurs. Mesure du 2026-12-09 sur les moteurs de test, au dernier
    cycle observe, attribution de l'age : FD001, positive pour 86 moteurs sur 100, moyenne +32,0 cycles, alors que la
    somme des attributions des capteurs vaut en moyenne -80,5 cycles (correlation age / capteurs : -0,64) ; FD002 :
    101 moteurs sur 259, moyenne +4,0 contre -54,0 (-0,25) ; FD003 : 47 sur 100, +10,2 contre -57,2 (-0,45) ; FD004 :
    131 sur 248, +6,4 contre -54,0 (-0,40). La reference est un moteur au cycle L, donc d'age 0,01 a 0,30 (age / 100) :
    un moteur observe plus tard s'en ecarte beaucoup sur cette variable, et le reseau lui fait corriger l'effet des
    capteurs. Lire l'importance de l'age comme "le reseau s'en sert pour se recaler", pas comme "l'age fait tomber le
    moteur en panne" : ce n'est pas une cause physique. Le CSV archive donne, pour chaque ligne, la contribution
    moyenne signee et la part de moteurs ou elle est positive ;
(7) les references different d'un modele a l'autre : les gradients integres mesurent l'ecart au moteur neuf moyen (sortie
    du reseau pour lui : environ 125 cycles), les valeurs de Shapley des arbres l'ecart a la valeur de base (environ 87 a
    93 cycles selon le modele et le sous-jeu). Les classements ne sont donc pas comparables chiffre a chiffre.
"""

import numpy as np
import pandas as pd
import torch

# src.explicabilite importe xgboost et lightgbm AVANT les modules qui chargent torch : meme ordre voulu que dans src/inference.py
from src import explicabilite as ex
from src import inference as inf
from src.deep_learning import ECHELLE_CIBLE, appareil_du_modele, predire_echelle
from src.sous_jeux import charger_sous_jeu

# un seul coeur de calcul pour torch (voir src/inference.py) : deja regle a l'import de src.inference, rappele ici
inf.configurer_calcul_un_coeur()

# nombre de pas du chemin de la reference a la fenetre observee (somme de Riemann aux points milieux)
NB_PAS_DEFAUT = 64

# nombre de pas par defaut selon l'architecture. Le CNN 1D (couches ReLU, un seul reseau) converge plus lentement que le
# LSTM : mesure du 2026-12-09 sur des moteurs d'ENTRAINEMENT (FD001 et FD004, 6 moteurs x 3 cycles, jamais le test), ecart
# de completude maximal a 64 / 128 / 256 / 512 pas : LSTM 0,077 / 0,003 / 0,001 / 0,0002 cycle ; CNN 1D 1,19 / 0,48 /
# 0,26 / 0,11 cycle. On garde 64 pas pour le LSTM et 256 pour le CNN 1D (limite restante : environ 0,3 cycle).
NB_PAS_PAR_TYPE = {"lstm": 64, "cnn1d": 256}

# identifiant et nom affichable de la methode (jamais "SHAP")
METHODE = "gradients_integres"
NOM_METHODE = "Gradients intégrés (pas des valeurs de Shapley)"

# texte qui definit la reference, pour les rapports (scripts/archiver_explicabilite.py)
DEFINITION_REFERENCE = ("moteur neuf moyen : moyenne, sur les moteurs du train du sous-jeu, de la fenetre construite "
                        "au cycle L (premiere fenetre complete, L = longueur de fenetre du reseau), avec la meme "
                        "preparation (parametres appris sur le train) et les memes colonnes que la fenetre expliquee")

# references deja calculees : (sous-jeu, modele) -> fenetre de reference. Une par sous-jeu et par modele, gardee en memoire.
_REFERENCES = {}


def nb_pas_par_defaut(modele):
    """
    Nombre de pas du chemin choisi par defaut pour un reseau (voir NB_PAS_PAR_TYPE).

    Parameters
    ----------
    modele : str
        La cle d'un reseau ("lstm", "cnn1d", "lstm_1_reseau").

    Returns
    -------
    int
        64 pour un LSTM, 256 pour un CNN 1D ; NB_PAS_DEFAUT pour une cle inconnue.
    """
    try:
        type_reseau = inf.type_reseau(modele)
    except ValueError:
        return NB_PAS_DEFAUT
    return int(NB_PAS_PAR_TYPE.get(type_reseau, NB_PAS_DEFAUT))


def message_non_disponible_reseau(modele):
    """
    Message affiche quand un modele n'est pas un reseau charge (arbres, reference naive, reseau absent).

    Parameters
    ----------
    modele : str
        La cle du modele (ex. "random_forest").

    Returns
    -------
    str
        "<Nom du modele> : non disponible pour ce modèle (...)" avec la raison en une phrase.
    """
    nom = inf.nom_modele(modele)
    return (f"{nom} : non disponible pour ce modèle. Les gradients intégrés se calculent ici sur les réseaux de "
            f"neurones chargés (LSTM, CNN 1D).")


def cle_reference(inference, modele):
    """
    Cle du cache des references : tout ce qui definit la fenetre de reference, pas seulement le sous-jeu et le modele.

    Deux objets d'inference qui different par les colonnes d'entree, la longueur de fenetre, l'ecart a l'etat initial
    (et ses bornes) ou la preparation apprise sur le train ne partagent jamais une reference.

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    modele : str
        La cle d'un reseau charge.

    Returns
    -------
    tuple
        Une cle hachable.
    """
    entree = inference["modeles"][modele]
    empreinte = inf.empreinte_preparation(inference["contexte"])  # min / max / regimes appris sur le train
    cle = (inference["sous_jeu"], modele, int(entree["longueur_fenetre"]), tuple(entree["colonnes_entree"]),
           repr(entree.get("ecart_initial")), repr(entree.get("min_max_ecart_initial")), tuple(entree["capteurs"]),
           repr(empreinte))
    return cle


def fenetre_reference(inference, modele):
    """
    Fenetre de reference x' d'un reseau : le "moteur neuf moyen" du train du sous-jeu.

    Pour chaque moteur du train qui a au moins L cycles (L = longueur de fenetre du reseau), on prepare ses L
    premiers cycles avec les parametres appris sur le train, on construit la fenetre du cycle L (la premiere
    fenetre complete : aucun remplissage) avec la meme fonction que la prediction (`src.inference.fenetres_reseau`),
    puis on fait la moyenne de ces fenetres. Calculee une fois par (sous-jeu, modele) et gardee en memoire. Ne lit
    que le train.

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    modele : str
        La cle d'un reseau charge.

    Returns
    -------
    numpy.ndarray
        float32, forme (longueur, nb_entrees) : la fenetre moyenne.
    """
    entree = inference["modeles"][modele]
    cle = cle_reference(inference, modele)
    if cle in _REFERENCES:
        return _REFERENCES[cle]
    longueur = int(entree["longueur_fenetre"])

    # les L premiers cycles de chaque moteur du TRAIN (jamais le test)
    train = charger_sous_jeu(inference["sous_jeu"], "train")
    debuts = train[train["time_cycles"] <= longueur]
    debuts = debuts.sort_values(["unit_number", "time_cycles"], kind="stable").reset_index(drop=True)
    preparees = inf.appliquer_preparation(inference["contexte"], debuts)
    fenetres = inf.fenetres_reseau(entree, preparees)  # une fenetre par ligne

    # on garde la fenetre du cycle L de chaque moteur (les moteurs plus courts que L n'en ont pas)
    positions = np.flatnonzero(preparees["time_cycles"].to_numpy() == longueur)
    if len(positions) == 0:
        raise ValueError(f"Aucun moteur du train n'a {longueur} cycles : reference impossible.")
    reference = fenetres[positions].mean(axis=0).astype(np.float32)
    _REFERENCES[cle] = reference
    return reference


def valeurs_reseau(reseau, fenetre, echelle=ECHELLE_CIBLE):
    """
    Sortie BRUTE d'un reseau pour une fenetre, en cycles (sortie x echelle, SANS le clip a 0).

    Calculee dans un lot de `TAILLE_LOT_RESEAU` copies de la meme fenetre, comme `predire_un_modele` : meme
    arrondi, donc la meme valeur que la prediction affichee (voir le commentaire de TAILLE_LOT_RESEAU dans
    src/inference.py).

    Parameters
    ----------
    reseau : torch.nn.Module
        Le reseau entraine.
    fenetre : numpy.ndarray
        Une fenetre, forme (longueur, nb_entrees).
    echelle : float, optionnel
        Echelle de la cible (125 par defaut).

    Returns
    -------
    float
        La sortie brute du reseau, en cycles.
    """
    lot = np.repeat(np.asarray(fenetre, dtype=np.float32)[np.newaxis, :, :], inf.TAILLE_LOT_RESEAU, axis=0)
    return float(predire_echelle(reseau, lot)[0]) * float(echelle)


def gradients_integres(reseaux, fenetre, reference, nb_pas=NB_PAS_DEFAUT, echelle=ECHELLE_CIBLE):
    """
    Gradients integres d'un ou plusieurs reseaux pour une fenetre : une attribution par variable et par cycle.

    Pour chaque reseau : les `nb_pas` points du chemin droit de la reference a la fenetre (aux milieux des
    intervalles, alpha = (k + 0,5) / nb_pas) passent en UN seul lot ; le gradient de la sortie (x echelle) par
    rapport a l'entree est moyenne sur le chemin, puis multiplie par (fenetre - reference). Plusieurs reseaux
    (l'ensemble) : moyenne des attributions. Les reseaux sont mis en mode evaluation (dropout eteint).

    Parameters
    ----------
    reseaux : list de torch.nn.Module
        Les reseaux (un seul, ou l'ensemble des 5).
    fenetre : numpy.ndarray
        La fenetre expliquee, forme (longueur, nb_entrees).
    reference : numpy.ndarray
        La fenetre de reference x', meme forme.
    nb_pas : int, optionnel
        Nombre de pas du chemin (64 par defaut) ; plus il est grand, plus la completude est precise.
    echelle : float, optionnel
        Facteur applique a la sortie du reseau (125 : la RUL en cycles ; 1 pour un reseau de test).

    Returns
    -------
    dict
        "attributions" (numpy.ndarray float64 (longueur, nb_entrees), en cycles, moyenne des reseaux),
        "valeur_fenetre" (float : moyenne des sorties brutes sur la fenetre), "valeur_reference" (float : idem
        sur la reference), "valeurs_fenetre" (liste des sorties brutes, une par reseau), "valeurs_reference".

    Raises
    ------
    ValueError
        Si la fenetre et la reference n'ont pas la meme forme, si nb_pas < 1 ou s'il n'y a aucun reseau.
    """
    if nb_pas < 1:
        raise ValueError(f"nb_pas doit etre >= 1 (recu : {nb_pas}).")
    if len(reseaux) == 0:
        raise ValueError("Aucun reseau a expliquer.")
    fenetre = np.asarray(fenetre, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if fenetre.shape != reference.shape:
        raise ValueError(f"Fenetre {fenetre.shape} et reference {reference.shape} de formes differentes.")

    ecart = fenetre.astype(np.float64) - reference.astype(np.float64)  # x - x' (en double : pas de perte)
    alphas = (np.arange(nb_pas, dtype=np.float32) + 0.5) / float(nb_pas)  # milieux des intervalles du chemin
    somme_attributions = np.zeros(fenetre.shape, dtype=np.float64)
    valeurs_fenetre = []
    valeurs_reference = []
    for reseau in reseaux:
        reseau.eval()  # mode evaluation : dropout eteint, BatchNorm sur ses statistiques apprises
        appareil = appareil_du_modele(reseau)
        # les nb_pas points du chemin, en un seul lot : x' + alpha (x - x')
        x_ref = torch.as_tensor(reference, dtype=torch.float32)
        x_obs = torch.as_tensor(fenetre, dtype=torch.float32)
        # enable_grad : le calcul marche meme si l'appelant est dans un bloc torch.no_grad() (ex. un serveur d'inference)
        with torch.enable_grad():
            points = x_ref.unsqueeze(0) + torch.as_tensor(alphas).reshape(-1, 1, 1) * (x_obs - x_ref).unsqueeze(0)
            points = points.detach().to(appareil).requires_grad_(True)
            sorties = reseau(points) * float(echelle)  # (nb_pas,) : la RUL brute en cycles a chaque point du chemin
            # gradient de la somme des sorties par rapport aux points : chaque point n'influence que sa propre sortie
            gradients = torch.autograd.grad(sorties.sum(), points)[0]
        pente_moyenne = gradients.detach().cpu().numpy().astype(np.float64).mean(axis=0)  # (longueur, nb_entrees)
        somme_attributions = somme_attributions + ecart * pente_moyenne
        valeurs_fenetre.append(valeurs_reseau(reseau, fenetre, echelle))
        valeurs_reference.append(valeurs_reseau(reseau, reference, echelle))

    resultat = {}
    resultat["attributions"] = somme_attributions / float(len(reseaux))
    resultat["valeur_fenetre"] = float(np.mean(valeurs_fenetre))
    resultat["valeur_reference"] = float(np.mean(valeurs_reference))
    resultat["valeurs_fenetre"] = valeurs_fenetre
    resultat["valeurs_reference"] = valeurs_reference
    return resultat


def _entree_reseau(inference, modele):
    """
    Description d'un reseau charge, ou None si le modele n'en est pas un (arbres, absent, reference naive).

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    modele : str
        La cle du modele.

    Returns
    -------
    dict ou None
        L'entree de `inference["modeles"]` si c'est un reseau ("sequentiel"), sinon None.
    """
    entree = inference["modeles"].get(modele)
    if entree is None or entree.get("famille") != "sequentiel":
        return None
    return entree


def _resumer_attributions(attributions, entree):
    """
    Regroupe une matrice d'attributions (longueur x variables) : par variable, par capteur et par cycle de la fenetre.

    Parameters
    ----------
    attributions : numpy.ndarray
        Forme (longueur, nb_entrees), en cycles.
    entree : dict
        La description du reseau (colonnes d'entree dans "colonnes_entree").

    Returns
    -------
    tuple (dict, dict, list)
        (variable -> somme sur la fenetre ; capteur -> somme ; une somme par pas de la fenetre, du plus ancien au
        plus recent). Les trois totaux sont egaux.
    """
    par_variable = {}
    for position in range(len(entree["colonnes_entree"])):
        variable = entree["colonnes_entree"][position]
        par_variable[variable] = float(attributions[:, position].sum())
    par_capteur = ex.regrouper_par_capteur(par_variable)
    par_pas = []
    for pas in range(attributions.shape[0]):
        par_pas.append(float(attributions[pas, :].sum()))
    return par_variable, par_capteur, par_pas


def expliquer_reseau(inference, mesures, cycle, modele="lstm", nb_pas=None):
    """
    Explique la prediction d'un reseau au cycle t par les gradients integres (PAS des valeurs de Shapley).

    La fenetre expliquee est exactement celle que `predire_un_modele` donne au reseau au cycle t (fonction commune
    `src.inference.fenetres_reseau`, calculee avec les seules mesures des cycles 1..t). La reference est le moteur
    neuf moyen du train (`fenetre_reference`).

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    mesures : pandas.DataFrame
        Les mesures brutes du moteur (cycles 1..n, n >= t) ; les cycles > t ne sont jamais lus.
    cycle : int
        Le cycle t.
    modele : str, optionnel
        La cle du reseau ("lstm" par defaut ; "cnn1d" marche aussi, meme forme d'entree).
    nb_pas : int ou None, optionnel
        Nombre de pas du chemin (None : `nb_pas_par_defaut`, 64 pour le LSTM, 256 pour le CNN 1D).

    Returns
    -------
    dict
        Si le modele n'est pas un reseau charge : {"disponible": False, "message": str}. Sinon :
        "disponible" (True), "methode" ("gradients_integres"), "nom_methode" (texte affichable), "reference" (float :
        sortie moyenne de l'ensemble pour le moteur neuf moyen, en cycles), "contributions" (dict variable ->
        cycles, sommees sur la fenetre), "par_capteur" (dict capteur ou "time_cycles" -> cycles), "par_pas_de_fenetre"
        (liste de `longueur` valeurs, du cycle le plus ancien au plus recent de la fenetre), "cycles_fenetre"
        (le numero de cycle de chaque pas ; les premiers pas repetent le cycle 1 si le moteur est court),
        "prediction_modele" (float : moyenne des sorties brutes), "predictions_reseaux" (liste : la sortie brute de chaque
        reseau), "prediction_affichee" (float : la valeur de
        `predire_au_cycle`, moyenne des sorties ramenees a 0), "ecart_completude" (float : |somme des attributions
        - (prediction_modele - reference)|, en cycles), "nb_pas" (int), "nb_reseaux" (int).

    Raises
    ------
    ValueError
        Mesures invalides, cycle absent des mesures ou nb_pas < 1.
    """
    entree = _entree_reseau(inference, modele)
    if entree is None:
        return {"disponible": False, "message": message_non_disponible_reseau(modele)}
    if nb_pas is None:
        nb_pas = nb_pas_par_defaut(modele)
    preparees = ex.mesures_preparees(inference, mesures, cycle)
    fenetre = inf.fenetres_reseau(entree, preparees)[-1]  # la fenetre du cycle t
    reference = fenetre_reference(inference, modele)
    calcul = gradients_integres(entree["objets"], fenetre, reference, nb_pas)

    par_variable, par_capteur, par_pas = _resumer_attributions(calcul["attributions"], entree)
    somme = float(calcul["attributions"].sum())
    prediction_modele = calcul["valeur_fenetre"]
    # prediction affichee : chaque reseau ramene a 0 si negatif, puis moyenne (comme `predire_un_modele`)
    somme_clippee = 0.0
    for valeur in calcul["valeurs_fenetre"]:
        somme_clippee = somme_clippee + max(valeur, 0.0)

    longueur = int(entree["longueur_fenetre"])
    cycles_fenetre = []
    for pas in range(longueur):
        cycles_fenetre.append(max(1, int(cycle) - longueur + 1 + pas))

    resultat = {}
    resultat["disponible"] = True
    resultat["methode"] = METHODE
    resultat["nom_methode"] = NOM_METHODE
    resultat["reference"] = calcul["valeur_reference"]
    resultat["contributions"] = par_variable
    resultat["par_capteur"] = par_capteur
    resultat["par_pas_de_fenetre"] = par_pas
    resultat["cycles_fenetre"] = cycles_fenetre
    resultat["prediction_modele"] = prediction_modele
    resultat["predictions_reseaux"] = list(calcul["valeurs_fenetre"])
    resultat["prediction_affichee"] = somme_clippee / float(len(calcul["valeurs_fenetre"]))
    resultat["ecart_completude"] = abs(somme - (prediction_modele - calcul["valeur_reference"]))
    resultat["nb_pas"] = int(nb_pas)
    resultat["nb_reseaux"] = int(len(entree["objets"]))
    return resultat


def importance_globale_reseau(inference, modele="lstm", nb_pas=None, numeros_moteurs=None):
    """
    Importance de chaque capteur pour un reseau : moyenne de |attribution| sur les moteurs de test, au dernier cycle.

    Meme definition que `src.explicabilite.importance_globale` (attribution par capteur de chaque moteur au dernier
    cycle observe, valeur absolue, moyenne sur les moteurs), avec les gradients integres. Les moteurs sont prepares
    en une fois (la preparation est causale et moteur par moteur : meme resultat que moteur par moteur), puis chaque
    moteur est explique avec la meme fonction que `expliquer_reseau`. Le jeu de test ne sert qu'a decrire le reseau
    deja entraine : rien n'est choisi ni regle avec lui (EX-10).

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    modele : str, optionnel
        La cle du reseau ("lstm" par defaut).
    nb_pas : int ou None, optionnel
        Nombre de pas du chemin (None : `nb_pas_par_defaut`, 64 pour le LSTM, 256 pour le CNN 1D).
    numeros_moteurs : list de int ou None, optionnel
        Ne garder que ces moteurs de test (None : tous). Sert aux tests et aux essais rapides.

    Returns
    -------
    dict
        {"disponible": False, "message": str} si le modele n'est pas un reseau charge ; sinon {"disponible": True,
        "methode", "nom_methode", "importance" (DataFrame : colonnes "capteur", "importance" en cycles,
        "contribution_moyenne" signee et "part_positive", voir `src.explicabilite.tableau_importance`, triee de la plus
        forte importance a la plus faible), "par_moteur" (DataFrame : une ligne par moteur, une colonne par capteur,
        l'attribution signee en cycles), "reference" (float : sortie moyenne du reseau pour le moteur neuf moyen, le
        point de depart des attributions), "nb_moteurs" (int), "nb_pas" (int), "ecart_completude_max" et
        "ecart_completude_moyen" (floats, en cycles, sur les moteurs expliques)}.

    Raises
    ------
    ValueError
        Si `numeros_moteurs` contient un moteur absent du jeu de test, ou est vide.
    """
    entree = _entree_reseau(inference, modele)
    if entree is None:
        return {"disponible": False, "message": message_non_disponible_reseau(modele)}
    flotte = ex.mesures_de_la_flotte_de_test(inference["sous_jeu"])
    if nb_pas is None:
        nb_pas = nb_pas_par_defaut(modele)
    if numeros_moteurs is not None:
        existants = set()
        for numero in flotte["unit_number"].unique():
            existants.add(int(numero))
        absents = []
        for numero in numeros_moteurs:
            if int(numero) not in existants:
                absents.append(int(numero))
        if len(numeros_moteurs) == 0 or len(absents) > 0:
            raise ValueError(f"Moteur(s) absent(s) du jeu de test de {inference['sous_jeu']} : {absents} "
                             f"(numeros attendus de {min(existants)} a {max(existants)}, au moins un moteur demande).")
        garder = flotte["unit_number"].isin(list(numeros_moteurs))
        flotte = flotte[garder].reset_index(drop=True)
    preparees = inf.appliquer_preparation(inference["contexte"], flotte)
    fenetres = inf.fenetres_reseau(entree, preparees)
    reference = fenetre_reference(inference, modele)

    # dernier cycle observe de chaque moteur : position de sa derniere ligne dans la flotte
    positions_derniers = flotte.groupby("unit_number")["time_cycles"].idxmax().to_numpy()
    sommes = {}  # capteur -> liste des attributions du capteur, une par moteur
    ecarts = []
    valeurs_reference = []
    for position in positions_derniers:
        calcul = gradients_integres(entree["objets"], fenetres[position], reference, nb_pas)
        _, par_capteur, _ = _resumer_attributions(calcul["attributions"], entree)
        for capteur in par_capteur:
            if capteur not in sommes:
                sommes[capteur] = []
            sommes[capteur].append(par_capteur[capteur])
        ecarts.append(abs(float(calcul["attributions"].sum()) - (calcul["valeur_fenetre"] - calcul["valeur_reference"])))
        valeurs_reference.append(calcul["valeur_reference"])

    tableau = ex.tableau_importance(sommes)  # importance, moyenne signee et part positive, meme calcul que les arbres
    par_moteur = pd.DataFrame(sommes)  # une ligne par moteur (dans l'ordre des numeros), une colonne par capteur
    par_moteur.index = flotte["unit_number"].iloc[positions_derniers].to_numpy()

    resultat = {}
    resultat["disponible"] = True
    resultat["methode"] = METHODE
    resultat["nom_methode"] = NOM_METHODE
    resultat["importance"] = tableau
    resultat["par_moteur"] = par_moteur
    resultat["reference"] = float(np.mean(valeurs_reference))
    resultat["nb_moteurs"] = int(len(positions_derniers))
    resultat["nb_pas"] = int(nb_pas)
    resultat["ecart_completude_max"] = float(np.max(ecarts))
    resultat["ecart_completude_moyen"] = float(np.mean(ecarts))
    return resultat
