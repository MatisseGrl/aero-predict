"""
Intervalle autour de la RUL predite : deux methodes simples, et la mesure honnete de leur couverture.

Pourquoi ? Une RUL predite "113,7 cycles" ne dit pas a quel point on peut s'y fier. On affiche donc, a cote,
une fourchette "entre 98 et 129 cycles". Deux methodes, selon le modele :

A. MODELES A ARBRES (XGBoost, LightGBM, Random Forest) : intervalle EMPIRIQUE, calibre sur la validation croisee.
   Principe : on regarde de combien le modele s'est trompe sur des moteurs qu'il n'avait JAMAIS vus (les
   predictions "hors pli" de la validation croisee par moteur : chaque moteur d'entrainement est predit par un
   modele qui ne l'a pas appris). On range ces erreurs (en valeur absolue) par TRANCHE de RUL predite, parce que
   le modele se trompe plus loin de la panne qu'a son approche, puis on garde, dans chaque tranche, l'erreur
   que 9 predictions sur 10 ne depassent pas : c'est la DEMI-LARGEUR de la tranche. L'intervalle est
   "prediction moins la demi-largeur, prediction plus la demi-largeur", borne a 0 en bas (une RUL negative
   n'a pas de sens).

   Exemple chiffre. Tranche "de 30 a 60 cycles predits", 10 erreurs absolues en validation :
   1, 2, 2, 3, 4, 5, 6, 8, 9, 20. Neuf erreurs sur dix sont <= 9 : la demi-largeur est 9. Une prediction de
   45 cycles donne l'intervalle [36 ; 54]. Phrase pour le jury : "sur les moteurs de validation, 9 fois sur 10
   l'erreur etait inferieure a 9 cycles dans cette tranche".

   Choix des tranches (BORNES_TRANCHES = 30, 60, 100 cycles) : moins de 30 (la zone d'alerte du projet, voir
   src/alertes.py), de 30 a 60, de 60 a 100, 100 et plus (le plateau de la RUL plafonnee a 125). Quatre
   tranches : assez pour voir l'erreur grandir quand on s'eloigne de la panne jusqu'a 100 cycles, assez peu pour
   que chacune garde des milliers d'erreurs a quantiler. Elles ont ete fixees en regardant les erreurs de
   validation croisee seulement, jamais le jeu de test.

   Attention a la derniere tranche (100 et plus) : sa demi-largeur est PLUS PETITE que celle de 60 a 100, parce que
   la cible de validation y est plafonnee a 125 (un moteur neuf a une RUL d'entrainement de 125, pas de 300) et
   que ces predictions sont surtout des debuts de vie, faciles a predire. De meme, l'erreur citee au jury
   ("9 fois sur 10 inferieure a X cycles") est mesuree contre la RUL PLAFONNEE de la validation, pas contre la
   vraie RUL non plafonnee du test.

B. ENSEMBLE DE 5 LSTM : le MEME intervalle calibre que les arbres (fonctions `demi_largeurs_par_tranche` et
   `intervalle_arbres`, dont le nom reste). Les demi-largeurs sont calibrees sur les predictions HORS PLI de
   l'ensemble (moyenne des 5 reseaux), versionnees dans docs/resultats/protocole_reseaux/<SOUS_JEU>_plis2000/ :
   validation croisee 5 plis par moteur, graine de decoupage 2000, qui n'a servi a aucun choix de configuration du reseau. Chaque cycle de
   chaque moteur d'entrainement y est predit par des reseaux qui ne l'ont pas vu.

   Exemple chiffre. FD001, demi-largeurs 3,4 / 6,5 / 18,1 / 13,8 (tranches < 30, 30 a 60, 60 a 100, >= 100) :
   une prediction de 45 cycles tombe dans la tranche 30 a 60, donc l'intervalle est [38,5 ; 51,5].

   RESERVE. Ces predictions hors pli viennent de reseaux entraines avec arret precoce sur 4/5 des moteurs
   d'entrainement de chaque pli, alors que les modeles finaux de la demo tournent a nombre d'epoques fixe sur
   tous les moteurs. Les deux regimes n'ont peut-etre pas la meme echelle d'erreur : seule la couverture mesuree
   sur le test le dit, apres coup.

   L'enveloppe des 5 reseaux (`enveloppe` : minimum et maximum de leurs predictions au cycle t, par exemple
   110, 112, 114, 115, 119 donnent [110 ; 119]) ne sert plus que de repli, quand le fichier de calibration n'a pas
   d'entree "lstm". Elle ne mesure que l'effet de la graine : ce n'est PAS un intervalle calibre, l'ecran doit
   alors la presenter comme « non calibree ».

C. COUVERTURE. Dans tous les cas, on mesure sur le jeu de TEST officiel la part des moteurs dont la vraie RUL,
   au dernier cycle observe, tombe dans l'intervalle (`couverture`). On la publie telle quelle, a cote de la
   valeur visee (90 %). Le test ne sert qu'a cette mesure : aucune demi-largeur, tranche ou niveau n'est regle dessus.
   HONNETETE pour le LSTM : l'enveloppe des 5 reseaux a d'abord ete mesuree sur le test (couverture de 48 / 38 / 19 / 45 %
   sur FD001 a FD004) ; c'est APRES avoir vu ce chiffre qu'on a decide de la remplacer par l'intervalle calibre. La
   methode n'est pas nouvelle (celle des arbres, fixee avant) et les demi-largeurs du LSTM ne dependent que de la
   validation, mais le CHOIX de remplacer a suivi une mesure sur le test : c'est un deuxieme regard sur le meme jeu de
   test, donc la couverture publiee du LSTM est un peu moins « neuve » que celle des arbres.

Toutes les fonctions sont pures (pas de fichier, pas d'etat) : elles se verifient a la main sur de petits tableaux.
"""

import numpy as np

# part des erreurs que l'intervalle doit couvrir en validation : 9 fois sur 10
NIVEAU_VISE = 0.9

# bornes basses (en cycles de RUL predite) des tranches 2, 3 et 4 ; la tranche 1 commence a 0.
# Tranches : [0 ; 30[, [30 ; 60[, [60 ; 100[, [100 ; infini[
BORNES_TRANCHES = (30.0, 60.0, 100.0)


def indice_tranche(prediction, bornes=BORNES_TRANCHES):
    """
    Numero de la tranche (0, 1, 2...) d'une RUL predite.

    Exemple : avec les bornes (30, 60, 100), 29,9 -> 0 ; 30 -> 1 ; 59 -> 1 ; 60 -> 2 ; 130 -> 3.

    Parameters
    ----------
    prediction : float
        La RUL predite (>= 0).
    bornes : tuple de float, optionnel
        Les bornes basses des tranches 2, 3, ... (croissantes).

    Returns
    -------
    int
        0 si la prediction est sous la premiere borne, 1 entre la premiere et la deuxieme, etc.
    """
    # searchsorted(side="right") compte les bornes <= prediction : une prediction egale a la borne passe au-dessus
    return int(np.searchsorted(np.asarray(bornes, dtype=float), float(prediction), side="right"))


def demi_largeurs_par_tranche(predictions, vrais, bornes=BORNES_TRANCHES, niveau=NIVEAU_VISE):
    """
    Demi-largeur de l'intervalle dans chaque tranche : l'erreur absolue que `niveau` des predictions ne depassent pas.

    On prend le plus petit ecart observe tel qu'au moins `niveau` des erreurs de la tranche lui soient inferieures
    ou egales (quantile de methode "inverted_cdf" de numpy). Exemple : 10 erreurs triees, niveau 0,9 : c'est la
    9e plus petite, donc 9 erreurs sur 10 sont couvertes (jamais moins que le niveau vise).

    Parameters
    ----------
    predictions : array-like
        Les predictions hors pli (en cycles, deja ramenees a >= 0).
    vrais : array-like
        Les vraies valeurs de la cible (RUL plafonnee), dans le meme ordre.
    bornes : tuple de float, optionnel
        Les bornes basses des tranches 2, 3, ... (voir BORNES_TRANCHES).
    niveau : float, optionnel
        La part des erreurs a couvrir (0,9 par defaut).

    Returns
    -------
    (list de float, list de int)
        La demi-largeur de chaque tranche, et le nombre d'erreurs sur lesquelles elle est calculee.

    Raises
    ------
    ValueError
        Si une tranche ne contient aucune prediction (aucune erreur a quantiler) ou si les tailles different.
    """
    predites = np.asarray(predictions, dtype=float)
    reelles = np.asarray(vrais, dtype=float)
    if len(predites) != len(reelles):
        raise ValueError(f"{len(predites)} predictions pour {len(reelles)} vraies valeurs.")
    erreurs = np.abs(predites - reelles)  # erreur absolue de chaque prediction hors pli

    # tranche de chaque prediction (un numero par ligne)
    tranches = np.searchsorted(np.asarray(bornes, dtype=float), predites, side="right")

    demi_largeurs = []
    effectifs = []
    for numero in range(len(bornes) + 1):
        erreurs_tranche = erreurs[tranches == numero]  # les erreurs des predictions de cette tranche
        if len(erreurs_tranche) == 0:
            raise ValueError(f"La tranche {numero} (bornes {tuple(bornes)}) ne contient aucune prediction.")
        demi_largeurs.append(float(np.quantile(erreurs_tranche, niveau, method="inverted_cdf")))
        effectifs.append(int(len(erreurs_tranche)))
    return demi_largeurs, effectifs


def intervalle_arbres(prediction, demi_largeurs, bornes=BORNES_TRANCHES):
    """
    Intervalle d'une prediction : prediction moins / plus la demi-largeur de sa tranche, borne a 0 en bas.

    Exemple : bornes (30, 60, 100), demi-largeurs (5, 9, 20, 12) ; prediction 45 -> tranche 1, demi-largeur 9,
    intervalle [36 ; 54]. Prediction 3 -> tranche 0, demi-largeur 5 : [0 ; 8] (et non [-2 ; 8]).

    Parameters
    ----------
    prediction : float
        La RUL predite (>= 0).
    demi_largeurs : list de float
        Une demi-largeur par tranche (`demi_largeurs_par_tranche`).
    bornes : tuple de float, optionnel
        Les bornes basses des tranches 2, 3, ...

    Returns
    -------
    (float, float)
        La borne basse (>= 0) et la borne haute.
    """
    demi = float(demi_largeurs[indice_tranche(prediction, bornes)])  # demi-largeur de la tranche de la prediction
    bas = max(0.0, float(prediction) - demi)  # une RUL negative n'a pas de sens
    haut = float(prediction) + demi
    return bas, haut


def enveloppe(predictions_membres):
    """
    Enveloppe d'un ensemble : le minimum et le maximum des predictions de ses membres.

    Exemple : 110, 112, 114, 115, 119 -> (110, 119). La moyenne de l'ensemble y est toujours comprise.

    Parameters
    ----------
    predictions_membres : array-like
        La prediction de chaque reseau au meme cycle (au moins une valeur).

    Returns
    -------
    (float, float)
        Le minimum et le maximum.
    """
    valeurs = np.asarray(predictions_membres, dtype=float)
    return float(np.min(valeurs)), float(np.max(valeurs))


def couverture(vrais, bas, haut):
    """
    Part des cas dont la vraie valeur tombe dans l'intervalle (bornes comprises).

    Exemple : vraies valeurs 10, 20, 30 ; intervalles [8 ; 12], [25 ; 35], [28 ; 32] -> 20 est hors du
    deuxieme intervalle, les deux autres sont dedans : couverture 2 / 3.

    Parameters
    ----------
    vrais : array-like
        Les vraies valeurs (un moteur par ligne).
    bas, haut : array-like
        Les bornes basse et haute de l'intervalle de chaque moteur.

    Returns
    -------
    float
        La couverture, entre 0 et 1.

    Raises
    ------
    ValueError
        Si les tableaux sont vides ou de tailles differentes.
    """
    reelles = np.asarray(vrais, dtype=float)
    bornes_basses = np.asarray(bas, dtype=float)
    bornes_hautes = np.asarray(haut, dtype=float)
    if len(reelles) == 0 or len(reelles) != len(bornes_basses) or len(reelles) != len(bornes_hautes):
        raise ValueError("Il faut le meme nombre (non nul) de vraies valeurs, de bornes basses et de bornes hautes.")
    dedans = (reelles >= bornes_basses) & (reelles <= bornes_hautes)  # vrai si la vraie valeur est dans l'intervalle
    return float(np.mean(dedans))


def couverture_par_strate(vrais, bas, haut, plafond):
    """
    Couverture separee selon que la vraie valeur depasse ou non un plafond (ici : le plafond de 125 de la RUL d'entrainement).

    Exemple : plafond 125, vraies valeurs 50, 100, 130, 140 ; intervalles qui contiennent les deux premieres valeurs mais
    pas les deux dernieres -> strate « <= 125 » : 2 moteurs, couverture 1,0 ; strate « > 125 » : 2 moteurs, couverture 0,0.

    C'est une MESURE descriptive sur un jeu deja fige : rien n'est regle d'apres elle.

    Parameters
    ----------
    vrais : array-like
        Les vraies valeurs (un moteur par ligne).
    bas, haut : array-like
        Les bornes basse et haute de l'intervalle de chaque moteur.
    plafond : float
        Le plafond : la strate « au plus » regroupe les vraies valeurs <= plafond, l'autre celles > plafond.

    Returns
    -------
    dict
        {"au_plus_plafond": {"nb": int, "couverture": float ou None}, "au_dessus_plafond": {...}}. La couverture est
        None quand la strate est vide (une couverture de zero moteur n'existe pas ; ce n'est pas 0 %).
    """
    reelles = np.asarray(vrais, dtype=float)
    bornes_basses = np.asarray(bas, dtype=float)
    bornes_hautes = np.asarray(haut, dtype=float)
    masques = {}
    masques["au_plus_plafond"] = reelles <= plafond
    masques["au_dessus_plafond"] = reelles > plafond

    resultat = {}
    for nom in masques:
        masque = masques[nom]
        fiche = {}
        fiche["nb"] = int(np.sum(masque))
        fiche["couverture"] = None
        if fiche["nb"] > 0:
            fiche["couverture"] = couverture(reelles[masque], bornes_basses[masque], bornes_hautes[masque])
        resultat[nom] = fiche
    return resultat
