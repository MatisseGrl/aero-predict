"""
Incertitude d'echantillonnage des chiffres de test : bootstrap sur les MOTEURS.

Pourquoi ce module existe : le jeu de test officiel compte 100 a 259 moteurs par sous-jeu. Un RMSE calcule sur
100 moteurs est une estimation : avec 100 autres moteurs tires de la meme flotte, on aurait obtenu un autre
chiffre. Le bootstrap mesure cette dispersion sans hypothese sur la forme des erreurs.

Principe, avec un exemple chiffre. Cinq moteurs, erreurs de prediction (en cycles) : 0, 2, -2, 4, -4.
On tire 5 moteurs AVEC remise parmi ces 5 (par exemple les moteurs 1, 1, 3, 4, 5), on recalcule le RMSE sur
ce tirage, et on recommence 2000 fois. Les 2,5 % et 97,5 % des 2000 RMSE donnent l'intervalle a 95 %
(methode des percentiles). On tire des MOTEURS et non des cycles : un moteur du jeu de test ne contribue
qu'une ligne (son dernier cycle observe), et deux cycles d'un meme moteur ne sont pas independants.

Comparaison de deux modeles : le bootstrap APPARIE utilise les MEMES moteurs tires pour les deux modeles, puis
regarde la difference des metriques sur chaque tirage. Si l'intervalle de la difference contient 0, l'ecart
observe entre les deux modeles ne se distingue pas du bruit d'echantillonnage de ce jeu de test.

Regle du projet (EX-10) : le jeu de test ne sert jamais a CHOISIR. Ici il sert a MESURER, une fois : rien
n'est regle d'apres ces intervalles. Les metriques elles-memes viennent de src/evaluation.py (aucune recodee).
"""

import numpy as np

from src.evaluation import alertes_manquees, nb_surestimes, rmse, score_nasa

# graine par defaut : fixee pour que deux executions donnent exactement les memes intervalles
GRAINE_DEFAUT = 42

# nombre de tirages bootstrap par defaut
NB_TIRAGES_DEFAUT = 2000

# niveau de confiance de l'intervalle (percentiles 2,5 et 97,5)
NIVEAU_CONFIANCE = 0.95

# les quatre metriques de l'etude, dans l'ordre d'affichage
METRIQUES = ["rmse", "score_nasa", "nb_surestimes", "alertes_manquees"]


def tirer_indices_moteurs(nb_moteurs, nb_tirages=NB_TIRAGES_DEFAUT, graine=GRAINE_DEFAUT):
    """
    Tire les moteurs de chaque tirage bootstrap : `nb_moteurs` indices avec remise, `nb_tirages` fois.

    Le resultat ne depend que de (nb_moteurs, nb_tirages, graine) : deux modeles evalues sur les memes
    moteurs avec les memes parametres recoivent donc les MEMES tirages (c'est ce qui rend le bootstrap apparie).

    Parameters
    ----------
    nb_moteurs : int
        Nombre de moteurs du jeu de test.
    nb_tirages : int, optionnel
        Nombre de tirages bootstrap (2000 par defaut).
    graine : int, optionnel
        Graine du generateur aleatoire (42 par defaut).

    Returns
    -------
    numpy.ndarray
        Tableau d'entiers de forme (nb_tirages, nb_moteurs) : une ligne = un tirage.
    """
    if nb_tirages < 1:
        raise ValueError("nb_tirages doit valoir au moins 1")
    generateur = np.random.default_rng(graine)  # generateur reproductible
    return generateur.integers(0, nb_moteurs, size=(nb_tirages, nb_moteurs))


def metriques_des_moteurs(vrais, predits):
    """
    Calcule les quatre metriques sur un ensemble de moteurs (une valeur par moteur : le dernier cycle).

    Meme protocole que `src.contrat_predictions.metriques_dernier_cycle` : prediction clippee a 0, comparee a
    la RUL vraie brute ; fonctions de src/evaluation.py avec leurs seuils par defaut (20 cycles, 30 cycles).

    Parameters
    ----------
    vrais : numpy.ndarray
        RUL vraie brute de chaque moteur.
    predits : numpy.ndarray
        RUL predite de chaque moteur (avant clippage a 0).

    Returns
    -------
    dict
        Cles : rmse, score_nasa, nb_surestimes, alertes_manquees.
    """
    predits_clippes = np.clip(predits, a_min=0, a_max=None)  # une RUL negative n'a pas de sens
    resultat = {}
    resultat["rmse"] = rmse(vrais, predits_clippes)
    resultat["score_nasa"] = score_nasa(vrais, predits_clippes)
    resultat["nb_surestimes"] = float(nb_surestimes(vrais, predits_clippes))
    resultat["alertes_manquees"] = float(alertes_manquees(vrais, predits_clippes))
    return resultat


def metriques_par_tirage(vrais, predits, indices):
    """
    Recalcule les quatre metriques sur chaque tirage bootstrap.

    Parameters
    ----------
    vrais : numpy.ndarray
        RUL vraie brute, un moteur par case.
    predits : numpy.ndarray
        RUL predite, dans le meme ordre de moteurs.
    indices : numpy.ndarray
        Les tirages (sortie de `tirer_indices_moteurs`), forme (nb_tirages, nb_moteurs).

    Returns
    -------
    dict
        Pour chaque metrique, un tableau de longueur nb_tirages.
    """
    nb_tirages = indices.shape[0]
    resultat = {}
    for nom in METRIQUES:
        resultat[nom] = np.zeros(nb_tirages)  # une case par tirage

    for numero in range(nb_tirages):
        choisis = indices[numero]  # les moteurs de ce tirage (avec repetitions possibles)
        valeurs = metriques_des_moteurs(vrais[choisis], predits[choisis])
        for nom in METRIQUES:
            resultat[nom][numero] = valeurs[nom]
    return resultat


def bornes_percentile(valeurs, niveau=NIVEAU_CONFIANCE):
    """
    Donne les bornes de l'intervalle par la methode des percentiles.

    Parameters
    ----------
    valeurs : numpy.ndarray
        Les valeurs d'une metrique sur les tirages bootstrap.
    niveau : float, optionnel
        Niveau de confiance (0,95 par defaut : percentiles 2,5 et 97,5).

    Returns
    -------
    tuple de float
        (borne basse, borne haute).
    """
    queue = (1.0 - niveau) / 2.0 * 100.0  # 2,5 pour 95 %
    bas = float(np.percentile(valeurs, queue))
    haut = float(np.percentile(valeurs, 100.0 - queue))
    return bas, haut


def intervalle_bootstrap(vrais, predits, nb_tirages=NB_TIRAGES_DEFAUT, graine=GRAINE_DEFAUT):
    """
    Valeur ponctuelle et intervalle a 95 % des quatre metriques d'UN modele (bootstrap sur les moteurs).

    Parameters
    ----------
    vrais : array-like
        RUL vraie brute de chaque moteur (dernier cycle).
    predits : array-like
        RUL predite de chaque moteur, meme ordre.
    nb_tirages : int, optionnel
        Nombre de tirages bootstrap (2000 par defaut).
    graine : int, optionnel
        Graine du generateur (42 par defaut).

    Returns
    -------
    dict
        {metrique: {"valeur": ..., "bas": ..., "haut": ...}} pour rmse, score_nasa, nb_surestimes, alertes_manquees.
    """
    vrais = np.asarray(vrais, dtype=float)
    predits = np.asarray(predits, dtype=float)
    indices = tirer_indices_moteurs(len(vrais), nb_tirages, graine)
    ponctuelles = metriques_des_moteurs(vrais, predits)  # le chiffre publie, sur tous les moteurs
    tirages = metriques_par_tirage(vrais, predits, indices)

    resultat = {}
    for nom in METRIQUES:
        bas, haut = bornes_percentile(tirages[nom])
        resultat[nom] = {"valeur": float(ponctuelles[nom]), "bas": bas, "haut": haut}
    return resultat


def difference_appariee(vrais, predits_a, predits_b, nb_tirages=NB_TIRAGES_DEFAUT, graine=GRAINE_DEFAUT):
    """
    Bootstrap APPARIE de la difference (modele A moins modele B) du RMSE et du score NASA.

    Les deux modeles sont evalues sur les memes moteurs tires a chaque tirage. Une difference negative veut
    dire que A fait mieux (RMSE et score plus bas = meilleur).

    Parameters
    ----------
    vrais : array-like
        RUL vraie brute de chaque moteur (dernier cycle).
    predits_a : array-like
        Predictions du premier modele.
    predits_b : array-like
        Predictions du second modele, memes moteurs dans le meme ordre.
    nb_tirages : int, optionnel
        Nombre de tirages bootstrap (2000 par defaut).
    graine : int, optionnel
        Graine du generateur (42 par defaut).

    Returns
    -------
    dict
        Pour "rmse" et "score_nasa" : {"difference": A - B sur tous les moteurs, "bas", "haut", "part_a_meilleur"}
        ou part_a_meilleur est la part des tirages ou A a une metrique strictement plus basse que B.
    """
    vrais = np.asarray(vrais, dtype=float)
    predits_a = np.asarray(predits_a, dtype=float)
    predits_b = np.asarray(predits_b, dtype=float)
    indices = tirer_indices_moteurs(len(vrais), nb_tirages, graine)  # memes tirages pour A et B
    points_a = metriques_des_moteurs(vrais, predits_a)
    points_b = metriques_des_moteurs(vrais, predits_b)
    tirages_a = metriques_par_tirage(vrais, predits_a, indices)
    tirages_b = metriques_par_tirage(vrais, predits_b, indices)

    resultat = {}
    for nom in ["rmse", "score_nasa"]:
        differences = tirages_a[nom] - tirages_b[nom]  # difference sur chaque tirage
        bas, haut = bornes_percentile(differences)
        part = float(np.mean(tirages_a[nom] < tirages_b[nom]))  # part des tirages ou A fait mieux
        resultat[nom] = {
            "difference": float(points_a[nom] - points_b[nom]),
            "bas": bas,
            "haut": haut,
            "part_a_meilleur": part,
        }
    return resultat
