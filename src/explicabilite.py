"""
Explicabilite : quels capteurs font monter ou descendre la RUL predite par un modele a arbres ?

Methode (valeurs de Shapley des arbres, calculees par XGBoost et LightGBM eux-memes, sans le paquet `shap`)
---------------------------------------------------------------------------------------------------------
Pour UNE prediction, le modele part d'une "valeur de base" (la RUL qu'il predirait sans rien savoir du moteur, en
gros la RUL moyenne de l'entrainement), puis chaque variable pousse la prediction vers le haut (elle allonge la RUL
predite) ou vers le bas (elle la raccourcit). Cette poussee s'appelle la contribution de la variable, en cycles.

Propriete qui rend l'explication VERIFIABLE (l'additivite) :

    valeur de base + somme de toutes les contributions = prediction du modele (exactement)

Petit exemple chiffre : base = 100 cycles ; sensor_11 contribue -30 ; sensor_4 contribue -12 ; le numero de cycle
contribue +5 ; les autres variables, ensemble, +2. Total : 100 - 30 - 12 + 5 + 2 = 65 cycles = la RUL predite.
On peut donc dire au jury : "ce moteur est predit a 65 cycles surtout parce que sensor_11 et sensor_4 ont derive".

Les variables du modele derivent des capteurs : la valeur lissee (`sensor_11`), son ecart a l'etat initial du moteur
(`sensor_11_ecartinit_20`) et le numero de cycle (`time_cycles`). Pour parler simplement, on additionne les
contributions des variables issues du meme capteur : l'additivite est conservee (une somme de sommes).

Importance globale d'un sous-jeu : pour chaque capteur, moyenne de la valeur absolue de sa contribution sur les
moteurs de test, au dernier cycle observe. Exemple : contributions de sensor_11 sur 3 moteurs = -30, +10, -20 ->
importance = (30 + 10 + 20) / 3 = 20 cycles. Le test sert ici a DECRIRE le modele deja entraine, jamais a le choisir
ni a le regler (exigence EX-10).

Limites : (1) ceci explique les modeles a arbres ; le reseau LSTM a sa propre methode, les gradients integres
(src/explicabilite_reseaux.py), qui n'est PAS une valeur de Shapley ; (2) une contribution dit ce que le modele a
utilise, pas ce qui cause la panne : deux capteurs qui derivent ensemble se partagent la contribution ; (3) pour les
modeles sans valeurs de Shapley natives (Random Forest, reseaux), on renvoie le message "non disponible pour ce
modele", jamais une erreur.
"""

import numpy as np
import pandas as pd

# xgboost et lightgbm AVANT les modules du projet qui chargent torch : meme ordre voulu que dans src/inference.py
import lightgbm
import xgboost

from src import inference as inf
from src import sans_origine as so
from src.sous_jeux import charger_sous_jeu

# modeles dont les bibliotheques savent calculer les contributions (cles de src/contrat_predictions.py)
MODELES_EXPLICABLES = ["xgboost_phase3", "lightgbm"]

# nom du groupe du numero de cycle (variable `time_cycles`, l'age du moteur) : ce n'est pas un capteur
GROUPE_CYCLE = "time_cycles"

# grandeur physique mesuree par chaque capteur (Saxena et al. 2008, tableau 2), pour parler au jury
LIBELLES_GROUPES = {
    "sensor_1": "température à l'entrée de la soufflante",
    "sensor_2": "température en sortie du compresseur basse pression",
    "sensor_3": "température en sortie du compresseur haute pression",
    "sensor_4": "température en sortie de la turbine basse pression",
    "sensor_5": "pression à l'entrée de la soufflante",
    "sensor_6": "pression totale dans le conduit de dérivation",
    "sensor_7": "pression totale en sortie du compresseur haute pression",
    "sensor_8": "vitesse physique de la soufflante",
    "sensor_9": "vitesse physique du cœur du moteur",
    "sensor_10": "rapport de pression du moteur",
    "sensor_11": "pression statique en sortie du compresseur haute pression",
    "sensor_12": "rapport débit de carburant / pression",
    "sensor_13": "vitesse corrigée de la soufflante",
    "sensor_14": "vitesse corrigée du cœur du moteur",
    "sensor_15": "taux de dilution du moteur",
    "sensor_16": "rapport carburant / air de la chambre de combustion",
    "sensor_17": "enthalpie de l'air de purge",
    "sensor_20": "débit d'air de refroidissement de la turbine haute pression",
    "sensor_21": "débit d'air de refroidissement de la turbine basse pression",
    GROUPE_CYCLE: "numéro de cycle (âge du moteur)",
}


def message_non_disponible(modele):
    """
    Message affiche quand un modele n'a pas de contributions natives (Random Forest, reseaux, reference naive).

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
    return (f"{nom} : non disponible pour ce modèle. Les contributions se calculent ici sur XGBoost et LightGBM, "
            f"dont les bibliothèques les fournissent directement.")


def groupe_de_variable(variable):
    """
    Capteur dont derive une variable du modele ("sensor_11_ecartinit_20" -> "sensor_11").

    Parameters
    ----------
    variable : str
        Le nom de la colonne de features (capteur lisse, ecart a l'etat initial, numero de cycle...).

    Returns
    -------
    str
        Le capteur ("sensor_N") ; le nom lui-meme pour toute variable qui ne vient pas d'un capteur
        (par exemple "time_cycles"). La colonne d'age des reseaux, "time_cycles_echelle" (numero de cycle / 100),
        donne le groupe "time_cycles".
    """
    if variable == "time_cycles_echelle":
        return GROUPE_CYCLE
    if variable.startswith("sensor_"):
        morceaux = variable.split("_")  # ["sensor", "11", "ecartinit", "20"]
        return morceaux[0] + "_" + morceaux[1]
    return variable


def libelle_groupe(groupe):
    """
    Texte lisible d'un capteur ("sensor_11" -> "sensor_11 (pression statique en sortie du ...)").

    Parameters
    ----------
    groupe : str
        Le nom d'un groupe (capteur ou numero de cycle).

    Returns
    -------
    str
        Le groupe suivi de la grandeur mesuree entre parentheses (le groupe seul s'il est inconnu).
    """
    if groupe not in LIBELLES_GROUPES:
        return groupe
    if groupe == GROUPE_CYCLE:
        return LIBELLES_GROUPES[groupe]
    return f"{groupe} ({LIBELLES_GROUPES[groupe]})"


def contributions_brutes(estimateur, lignes):
    """
    Contributions de chaque variable pour chaque ligne, calculees par la bibliotheque du modele.

    XGBoost : `booster.predict(DMatrix, pred_contribs=True)` ; LightGBM : `predict(X, pred_contrib=True)`. Les deux
    renvoient une colonne par variable plus une derniere colonne, la valeur de base.

    Parameters
    ----------
    estimateur : xgboost.XGBRegressor ou lightgbm.LGBMRegressor ou autre
        Le modele entraine.
    lignes : pandas.DataFrame
        Les features (une ligne par prediction, memes colonnes et meme ordre qu'a l'entrainement).

    Returns
    -------
    tuple (pandas.DataFrame, numpy.ndarray) ou None
        (contributions : une colonne par variable, en cycles ; base : une valeur par ligne), ou None si le modele
        n'a pas de contributions natives (Random Forest, etc.).
    """
    # chaque bibliotheque a sa propre methode ; tout autre modele n'a pas de contributions natives
    if isinstance(estimateur, xgboost.XGBRegressor):
        matrice = estimateur.get_booster().predict(xgboost.DMatrix(lignes), pred_contribs=True)
    elif isinstance(estimateur, lightgbm.LGBMRegressor):
        matrice = estimateur.predict(lignes, pred_contrib=True)
    else:
        return None
    # la derniere colonne de la matrice est la valeur de base, les autres une contribution par variable
    matrice = np.asarray(matrice, dtype=float)
    nb_variables = len(lignes.columns)
    contributions = pd.DataFrame(matrice[:, :nb_variables], columns=list(lignes.columns), index=lignes.index)
    base = matrice[:, nb_variables]  # derniere colonne : la valeur de base
    return contributions, base


def regrouper_par_capteur(contributions):
    """
    Additionne les contributions des variables issues d'un meme capteur (la somme totale est conservee).

    Parameters
    ----------
    contributions : dict ou pandas.Series
        Nom de variable -> contribution en cycles.

    Returns
    -------
    dict
        Nom du capteur (ou "time_cycles") -> somme des contributions de ses variables.
    """
    groupes = {}
    for variable in contributions.keys():
        groupe = groupe_de_variable(variable)
        if groupe not in groupes:
            groupes[groupe] = 0.0
        groupes[groupe] = groupes[groupe] + float(contributions[variable])
    return groupes


def _taille_contribution(couple):
    """
    Cle de tri : valeur absolue de la contribution d'un couple (capteur, contribution).

    Parameters
    ----------
    couple : tuple (str, float)
        Un capteur et sa contribution en cycles.

    Returns
    -------
    float
        La valeur absolue de la contribution.
    """
    return abs(couple[1])


def plus_fortes_contributions(par_capteur, nombre=8):
    """
    Les `nombre` contributions les plus fortes en valeur absolue, et la somme de toutes les autres.

    Parameters
    ----------
    par_capteur : dict
        Capteur -> contribution (resultat de `regrouper_par_capteur`).
    nombre : int, optionnel
        Combien de capteurs garder (8 par defaut).

    Returns
    -------
    tuple (list, float)
        (liste de couples (capteur, contribution), triee de la plus forte a la plus faible en valeur absolue ;
        somme des contributions des capteurs non gardes).
    """
    couples = []
    for groupe in par_capteur:
        couples.append((groupe, par_capteur[groupe]))
    couples.sort(key=_taille_contribution, reverse=True)  # tri par valeur absolue decroissante
    gardes = couples[:nombre]
    autres = 0.0
    for couple in couples[nombre:]:
        autres = autres + couple[1]
    return gardes, autres


def lignes_de_features(inference, modele, mesures, cycle):
    """
    Features du modele au cycle t, calculees avec les SEULES mesures des cycles 1..t (comme `predire_au_cycle`).

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    modele : str
        La cle d'un modele a arbres charge.
    mesures : pandas.DataFrame
        Les mesures brutes du moteur (cycles 1..n, n >= t) ; les cycles > t ne sont jamais lus.
    cycle : int
        Le cycle t.

    Returns
    -------
    pandas.DataFrame
        Une ligne : les features du cycle t, dans l'ordre des colonnes du modele.

    Raises
    ------
    ValueError
        Mesures invalides ou cycle absent des mesures.
    """
    preparees = mesures_preparees(inference, mesures, cycle)
    colonnes = inference["modeles"][modele]["feature_cols"]
    return preparees[colonnes].iloc[[-1]]


def mesures_preparees(inference, mesures, cycle):
    """
    Mesures des cycles 1..t, preparees avec les parametres appris sur le train (comme `predire_au_cycle`).

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    mesures : pandas.DataFrame
        Les mesures brutes du moteur (cycles 1..n, n >= t) ; les cycles > t ne sont jamais lus.
    cycle : int
        Le cycle t.

    Returns
    -------
    pandas.DataFrame
        Les mesures preparees (`appliquer_preparation`), dernier cycle = t.

    Raises
    ------
    ValueError
        Mesures invalides ou cycle absent des mesures.
    """
    recues = mesures[mesures["time_cycles"] <= int(cycle)].reset_index(drop=True)  # cycles 1..t seulement
    inf.verifier_mesures(recues)
    if int(recues["time_cycles"].iloc[-1]) != int(cycle):
        raise ValueError(f"Cycle {cycle} absent des mesures (dernier cycle : {int(mesures['time_cycles'].max())}).")
    return inf.appliquer_preparation(inference["contexte"], recues)  # parametres appris sur le train


def decomposer_prediction(inference, modele, mesures, cycle):
    """
    Decompose la prediction d'un modele au cycle t : valeur de base + une contribution par variable.

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    modele : str
        La cle du modele (ex. "xgboost_phase3").
    mesures : pandas.DataFrame
        Les mesures brutes du moteur.
    cycle : int
        Le cycle t.

    Returns
    -------
    dict
        Si le modele n'a pas de contributions natives (ou n'est pas charge) : {"disponible": False, "message": str}.
        Sinon {"disponible": True, "base" (float), "contributions" (dict variable -> cycles), "par_capteur"
        (dict capteur -> cycles), "prediction_modele" (float, sortie brute du modele), "prediction_affichee" (float,
        la meme ramenee a 0 si negative, comme `predire_au_cycle`), "ecart_additivite" (float, |base + somme -
        prediction_modele|, de l'ordre de 1e-5 cycle)}.
    """
    entree = inference["modeles"].get(modele)
    if entree is None or entree["famille"] != "arbres":
        return {"disponible": False, "message": message_non_disponible(modele)}
    lignes = lignes_de_features(inference, modele, mesures, cycle)
    resultat = decomposition_depuis_lignes(entree["objet"], lignes)
    if resultat is None:
        return {"disponible": False, "message": message_non_disponible(modele)}
    return resultat


def decomposition_depuis_lignes(estimateur, lignes):
    """
    Decompose la prediction d'UNE ligne de features : valeur de base + une contribution par variable.

    Parameters
    ----------
    estimateur : xgboost.XGBRegressor ou lightgbm.LGBMRegressor ou autre
        Le modele entraine.
    lignes : pandas.DataFrame
        Une seule ligne : les features du moteur, memes colonnes et meme ordre qu'a l'entrainement.

    Returns
    -------
    dict ou None
        None si le modele n'a pas de contributions natives ; sinon le dict decrit dans `decomposer_prediction`
        (avec "disponible" a True).
    """
    resultat_brut = contributions_brutes(estimateur, lignes)
    if resultat_brut is None:
        return None
    contributions, base = resultat_brut

    # contribution de chaque variable pour l'unique ligne
    par_variable = {}
    for variable in contributions.columns:
        par_variable[variable] = float(contributions[variable].iloc[0])
    # sortie brute du modele, puis total base + contributions : les deux doivent coincider (additivite)
    prediction_modele = float(np.asarray(estimateur.predict(lignes), dtype=float)[0])
    total = float(base[0]) + sum(par_variable.values())

    # resultat : la prediction affichee est la sortie ramenee a 0 si negative, comme `predire_au_cycle`
    resultat = {}
    resultat["disponible"] = True
    resultat["base"] = float(base[0])
    resultat["contributions"] = par_variable
    resultat["par_capteur"] = regrouper_par_capteur(par_variable)
    resultat["prediction_modele"] = prediction_modele
    resultat["prediction_affichee"] = max(prediction_modele, 0.0)
    resultat["ecart_additivite"] = abs(total - prediction_modele)
    return resultat


def importance_globale(inference, modele):
    """
    Importance de chaque capteur pour un modele : moyenne de |contribution| sur les moteurs de test, au dernier cycle.

    Un seul appel a la bibliotheque du modele pour tous les moteurs (une ligne par moteur). Le jeu de test ne sert
    qu'a decrire le modele deja entraine : rien n'est choisi ni regle avec lui (EX-10).

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    modele : str
        La cle du modele.

    Returns
    -------
    dict
        {"disponible": False, "message": str} si le modele n'a pas de contributions natives ; sinon
        {"disponible": True, "importance" (DataFrame : colonnes "capteur", "importance" en cycles, "contribution_moyenne"
        signee et "part_positive", triee de la plus forte importance a la plus faible), "nb_moteurs" (int), "reference"
        (float : valeur de base moyenne, en cycles, le point de depart des contributions)}.
    """
    entree = inference["modeles"].get(modele)
    if entree is None or entree["famille"] != "arbres":
        return {"disponible": False, "message": message_non_disponible(modele)}
    sous_jeu = inference["sous_jeu"]
    test = charger_sous_jeu(sous_jeu, "test")

    # une ligne de features par moteur de test : celle de son dernier cycle observe
    lignes_moteurs = []
    for numero in np.sort(test["unit_number"].unique()):
        mesures = test[test["unit_number"] == numero].sort_values("time_cycles").reset_index(drop=True)
        dernier_cycle = int(mesures["time_cycles"].iloc[-1])
        lignes_moteurs.append(lignes_de_features(inference, modele, mesures, dernier_cycle))
    lignes = pd.concat(lignes_moteurs, ignore_index=True)

    resultat_brut = contributions_brutes(entree["objet"], lignes)
    if resultat_brut is None:
        return {"disponible": False, "message": message_non_disponible(modele)}
    contributions, base = resultat_brut

    # somme des contributions par capteur, ligne par ligne, puis moyenne de la valeur absolue (trie du plus influent
    # au moins influent) : meme calcul que pour les modeles sans origine
    tableau = importance_depuis_contributions(contributions)

    # resultat : le tableau et le nombre de moteurs de test utilises pour la moyenne
    resultat = {}
    resultat["disponible"] = True
    resultat["importance"] = tableau
    resultat["nb_moteurs"] = int(len(lignes))
    resultat["reference"] = float(np.mean(base))  # valeur de base moyenne : le point de depart des contributions
    return resultat


def message_non_disponible_sans_origine(cle):
    """
    Message affiche quand un modele sans origine n'est pas charge ou n'a pas de contributions natives.

    Parameters
    ----------
    cle : str
        La cle du modele (ex. "xgboost_sans_origine").

    Returns
    -------
    str
        "<Nom du modele> : non disponible pour ce modèle (...)".
    """
    nom = so.LIBELLES.get(cle, cle)
    return (f"{nom} : non disponible pour ce modèle. Les contributions se calculent ici sur XGBoost et LightGBM, "
            f"dont les bibliothèques les fournissent directement.")


def decomposer_prediction_sans_origine(modeles_so, cle, mesures):
    """
    Decompose la prediction d'un modele « sans origine » au dernier cycle observe : base + une contribution par variable.

    Memes valeurs de Shapley des arbres, memes champs et meme additivite que `decomposer_prediction`. La ligne de
    variables est celle que `src.sans_origine.predire_sans_origine` donne au modele (fonction commune
    `ligne_variables_dernier_cycle`), jamais une copie. Les variables s'appellent par exemple
    "sensor_11_derniere", "sensor_11_moy30", "sensor_11_pente30" : `groupe_de_variable` les regroupe par capteur.

    Parameters
    ----------
    modeles_so : dict
        Le resultat de `src.sans_origine.charger_modeles_sans_origine`.
    cle : str
        La cle du modele ("xgboost_sans_origine" ou "lightgbm_sans_origine").
    mesures : pandas.DataFrame
        Les mesures brutes d'UN moteur (le dernier cycle est celui qui est decrit).

    Returns
    -------
    dict
        {"disponible": False, "message": str} si le modele n'est pas charge ou n'a pas de contributions natives ;
        sinon les memes champs que `decomposer_prediction`.

    Raises
    ------
    ValueError
        Mesures invalides (voir `src.sans_origine.verifier_mesures_sans_origine`).
    """
    entree = modeles_so["modeles"].get(cle)
    if entree is None:
        return {"disponible": False, "message": message_non_disponible_sans_origine(cle)}
    propres = so.verifier_mesures_sans_origine(mesures)
    preparees = so.appliquer_preparation(modeles_so["contexte"], propres)  # parametres appris sur le train
    ligne = so.ligne_variables_dernier_cycle(preparees, modeles_so["contexte"]["capteurs"], entree)
    resultat = decomposition_depuis_lignes(entree["objet"], ligne)
    if resultat is None:
        return {"disponible": False, "message": message_non_disponible_sans_origine(cle)}
    return resultat


def mesures_de_la_flotte_de_test(sous_jeu):
    """
    Mesures brutes de TOUS les moteurs de test d'un sous-jeu, triees par moteur puis par cycle (index 0..n-1).

    Sert uniquement a DECRIRE un modele deja entraine (importance globale), jamais a le choisir ni a le regler
    (exigence EX-10 : cette fonction est dans la liste blanche de tests/test_exigences.py).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    pandas.DataFrame
        Les lignes brutes du fichier de test (colonnes de src/preprocessing.COLUMNS).
    """
    test = charger_sous_jeu(sous_jeu, "test")
    return test.sort_values(["unit_number", "time_cycles"], kind="stable").reset_index(drop=True)


def sommes_par_capteur(contributions):
    """
    Somme, ligne par ligne, des contributions des variables issues d'un meme capteur.

    Parameters
    ----------
    contributions : pandas.DataFrame
        Une colonne par variable, une ligne par moteur (resultat de `contributions_brutes`).

    Returns
    -------
    dict
        Capteur (ou "time_cycles") -> numpy.ndarray des sommes, une valeur par ligne.
    """
    sommes = {}
    for variable in contributions.columns:
        groupe = groupe_de_variable(variable)
        if groupe not in sommes:
            sommes[groupe] = np.zeros(len(contributions))
        sommes[groupe] = sommes[groupe] + contributions[variable].to_numpy()
    return sommes


def tableau_importance(sommes):
    """
    Tableau d'importance a partir des contributions par capteur de chaque moteur.

    Parameters
    ----------
    sommes : dict
        Capteur (ou "time_cycles") -> liste ou tableau des contributions, une valeur par moteur (en cycles).

    Returns
    -------
    pandas.DataFrame
        Colonnes "capteur", "importance" (moyenne de |contribution|), "contribution_moyenne" (moyenne SIGNEE : une
        importance forte avec une moyenne signee proche de 0 veut dire que le signe change d'un moteur a l'autre) et
        "part_positive" (part des moteurs, entre 0 et 1, ou la contribution est strictement positive, c'est-a-dire
        allonge la RUL predite). Triee de la plus forte importance a la plus faible.
    """
    capteurs = []
    importances = []
    moyennes = []
    parts = []
    for groupe in sommes:
        valeurs = np.asarray(sommes[groupe], dtype=float)
        capteurs.append(groupe)
        importances.append(float(np.mean(np.abs(valeurs))))
        moyennes.append(float(np.mean(valeurs)))
        parts.append(float(np.mean(valeurs > 0.0)))
    tableau = pd.DataFrame({"capteur": capteurs, "importance": importances, "contribution_moyenne": moyennes,
                            "part_positive": parts})
    return tableau.sort_values("importance", ascending=False).reset_index(drop=True)


def importance_depuis_contributions(contributions):
    """
    Importance par capteur : moyenne de |somme des contributions du capteur| sur les lignes (une ligne = un moteur).

    Parameters
    ----------
    contributions : pandas.DataFrame
        Une colonne par variable, une ligne par moteur (resultat de `contributions_brutes`).

    Returns
    -------
    pandas.DataFrame
        Voir `tableau_importance` : colonnes "capteur", "importance" (en cycles), "contribution_moyenne",
        "part_positive" ; triee de la plus forte importance a la plus faible.
    """
    return tableau_importance(sommes_par_capteur(contributions))


def importance_globale_sans_origine(modeles_so, cle):
    """
    Importance de chaque capteur pour un modele sans origine : moyenne de |contribution| sur les moteurs de test.

    Meme definition que `importance_globale` (dernier cycle observe de chaque moteur de test). Tous les moteurs
    sont prepares en une fois : la preparation et les variables se calculent moteur par moteur, le resultat est
    celui qu'on obtiendrait moteur par moteur. Le jeu de test ne sert qu'a decrire le modele deja entraine (EX-10).

    Parameters
    ----------
    modeles_so : dict
        Le resultat de `src.sans_origine.charger_modeles_sans_origine`.
    cle : str
        La cle du modele ("xgboost_sans_origine" ou "lightgbm_sans_origine").

    Returns
    -------
    dict
        {"disponible": False, "message": str} si le modele n'est pas charge ou n'a pas de contributions natives ;
        sinon {"disponible": True, "importance" (DataFrame, voir `tableau_importance`), "nb_moteurs" (int), "reference"
        (float : valeur de base moyenne, en cycles)}.
    """
    entree = modeles_so["modeles"].get(cle)
    if entree is None:
        return {"disponible": False, "message": message_non_disponible_sans_origine(cle)}
    flotte = mesures_de_la_flotte_de_test(modeles_so["sous_jeu"])
    preparees = so.appliquer_preparation(modeles_so["contexte"], flotte)
    lignes = so.ligne_variables_dernier_cycle(preparees, modeles_so["contexte"]["capteurs"], entree)
    resultat_brut = contributions_brutes(entree["objet"], lignes)
    if resultat_brut is None:
        return {"disponible": False, "message": message_non_disponible_sans_origine(cle)}
    contributions, base = resultat_brut

    resultat = {}
    resultat["disponible"] = True
    resultat["importance"] = importance_depuis_contributions(contributions)
    resultat["nb_moteurs"] = int(len(lignes))
    resultat["reference"] = float(np.mean(base))  # valeur de base moyenne : le point de depart des contributions
    return resultat
