"""
Perturbations des MESURES BRUTES d'un moteur, pour mesurer la robustesse des modeles (fonctions pures).

Pourquoi ce module ? Les hypotheses les plus risquees de la demonstration n'avaient aucun scenario mesure :
suivi qui commence en cours de vie (historique tronque), capteur bruite, capteur fige. Ces trois fonctions
fabriquent le moteur perturbe ; il passe ensuite par le MEME chemin que la demonstration
(`src.inference.predire_au_cycle`), sans aucune reimplementation de la preparation (voir
scripts/mesurer_robustesse.py).

Chaque fonction : ne modifie jamais le tableau recu (elle renvoie une copie), ne touche que ce qu'elle annonce,
n'utilise aucun hasard cache (le bruit prend une graine). Une perturbation nulle (K = 0, k = 0) rend des
mesures identiques.

Exemple chiffre : un moteur de 10 cycles, `tronquer_historique(m, 4)` rend 6 lignes ; les anciens cycles 5 a 10
deviennent les cycles 1 a 6 (la demonstration exige des cycles 1, 2, 3... : un suivi qui demarre a l'ancien
cycle 5 voit son premier cycle comme le cycle 1).
"""

import math

import numpy as np


def tronquer_historique(mesures, nb_cycles_retires):
    """
    Retire les K premiers cycles observes : le suivi commence en cours de vie du moteur.

    Les cycles restants sont renumerotes 1, 2, 3... dans l'ordre (c'est ce que la preparation de la demonstration
    exige : `verifier_mesures` refuse des cycles qui ne partent pas de 1). Consequence voulue : le « numero de
    cycle » vu par le modele est celui du suivi, pas l'age reel du moteur, et l'ecart a l'etat initial se calcule
    sur les premiers cycles du suivi.

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures brutes d'UN moteur (colonnes unit_number, time_cycles, ...), cycles 1..n dans l'ordre.
    nb_cycles_retires : int
        K, le nombre de premiers cycles retires (0 : rien n'est retire).

    Returns
    -------
    pandas.DataFrame
        Une copie avec n - K lignes, index 0..n-K-1, time_cycles renumerotes a partir de 1.

    Raises
    ------
    ValueError
        Si K n'est pas un entier, est negatif ou ne laisse aucun cycle.
    """
    k = int(nb_cycles_retires)
    if k != nb_cycles_retires:
        # un K non entier (2.9) serait tronque en silence a 2 : on le refuse
        raise ValueError(f"Le nombre de cycles retires doit etre un entier, recu {nb_cycles_retires!r}.")
    if k < 0:
        raise ValueError("Le nombre de cycles retires ne peut pas etre negatif.")
    if k >= len(mesures):
        raise ValueError(f"Retirer {k} cycles ne laisse rien sur {len(mesures)} cycles.")
    # on garde les lignes apres les K premieres, dans l'ordre d'origine
    gardees = mesures.iloc[k:].reset_index(drop=True).copy()
    # renumerotation : 1, 2, 3, ... (un suivi qui demarre est a son cycle 1)
    gardees["time_cycles"] = np.arange(1, len(gardees) + 1)
    return gardees


def ajouter_bruit(mesures, capteur, nb_ecarts_types, ecart_type, graine):
    """
    Ajoute un bruit gaussien centre sur UN seul capteur, a tous ses cycles.

    Le bruit a pour ecart-type `nb_ecarts_types` x `ecart_type` (l'ecart-type du capteur sur l'entrainement du
    sous-jeu, fourni par l'appelant). Tirage reproductible : meme graine, meme bruit.

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures brutes d'un moteur.
    capteur : str
        La colonne bruitee (ex. "sensor_11").
    nb_ecarts_types : float
        k : amplitude du bruit en ecarts-types du capteur (0 : aucun bruit, mesures identiques).
    ecart_type : float
        L'ecart-type de reference du capteur (lu sur le train, pas sur ce moteur).
    graine : int ou list de int
        Graine du generateur (numpy.random.default_rng).

    Returns
    -------
    pandas.DataFrame
        Une copie ; seule la colonne `capteur` change.

    Raises
    ------
    ValueError
        Si le capteur n'existe pas, ou si k ou l'ecart-type n'est pas un nombre fini >= 0.
    """
    if capteur not in mesures.columns:
        raise ValueError(f"Capteur inconnu : {capteur!r}.")
    # un NaN ou un infini donnerait une colonne entierement NaN sans erreur : on les refuse
    if not math.isfinite(float(nb_ecarts_types)) or float(nb_ecarts_types) < 0:
        raise ValueError(f"Le nombre d'ecarts-types du bruit doit etre fini et >= 0, recu {nb_ecarts_types!r}.")
    if not math.isfinite(float(ecart_type)) or float(ecart_type) < 0:
        raise ValueError(f"L'ecart-type du capteur doit etre fini et >= 0, recu {ecart_type!r}.")
    resultat = mesures.copy()
    if nb_ecarts_types == 0:
        return resultat  # perturbation nulle : mesures identiques, aucun tirage
    # generateur reproductible : meme graine, meme bruit
    generateur = np.random.default_rng(graine)
    # un tirage gaussien centre par cycle, d'ecart-type k x ecart-type du capteur
    bruit = generateur.normal(loc=0.0, scale=float(nb_ecarts_types) * float(ecart_type), size=len(resultat))
    # on ajoute le bruit a la seule colonne visee (les autres colonnes restent telles quelles)
    resultat[capteur] = resultat[capteur].to_numpy(dtype=float) + bruit
    return resultat


def figer_capteur(mesures, capteur, cycle_debut):
    """
    Fige un capteur : a partir du cycle donne (inclus), il garde la valeur qu'il avait a ce cycle, jusqu'a la fin.

    Exemple : valeurs 5, 6, 7, 8, 9 et cycle_debut = 3 -> 5, 6, 7, 7, 7. Pour figer les 30 derniers cycles d'un
    moteur de n cycles, on prend cycle_debut = n - 30 (le dernier cycle encore vivant, les 30 suivants sont figes).

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures brutes d'un moteur (cycles 1..n).
    capteur : str
        La colonne figee.
    cycle_debut : int
        Le cycle (numero time_cycles) dont la valeur est gardee ; un cycle >= n ne change rien.

    Returns
    -------
    pandas.DataFrame
        Une copie ; seule la colonne `capteur` change, et seulement apres `cycle_debut`.

    Raises
    ------
    ValueError
        Si le capteur n'existe pas ou si le cycle est hors des mesures (< 1).
    """
    if capteur not in mesures.columns:
        raise ValueError(f"Capteur inconnu : {capteur!r}.")
    if int(cycle_debut) < 1:
        raise ValueError("Le cycle de debut doit etre >= 1.")
    resultat = mesures.copy()
    # numeros de cycle de toutes les lignes, pour reperer les lignes a figer
    cycles = resultat["time_cycles"].to_numpy()
    # lignes dont le cycle depasse le cycle de debut : elles recoivent la valeur du cycle de debut
    lignes_figees = cycles > int(cycle_debut)
    # la ligne du cycle de debut : c'est elle qui donne la valeur gardee
    lignes_depart = cycles == int(cycle_debut)
    if not lignes_depart.any() or not lignes_figees.any():
        return resultat  # cycle hors des mesures (ou dernier cycle) : rien a figer
    valeur_gardee = float(resultat.loc[lignes_depart, capteur].iloc[0])
    # copie de la colonne en reels, puis remplacement des seules lignes figees par la valeur gardee
    colonne = resultat[capteur].to_numpy(dtype=float).copy()
    colonne[lignes_figees] = valeur_gardee
    resultat[capteur] = colonne
    return resultat
