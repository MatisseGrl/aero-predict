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

Limites : (1) ceci explique le modele a arbres, pas le reseau LSTM ; (2) une contribution dit ce que le modele a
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
        (par exemple "time_cycles").
    """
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
    recues = mesures[mesures["time_cycles"] <= int(cycle)].reset_index(drop=True)  # cycles 1..t seulement
    inf.verifier_mesures(recues)
    if int(recues["time_cycles"].iloc[-1]) != int(cycle):
        raise ValueError(f"Cycle {cycle} absent des mesures (dernier cycle : {int(mesures['time_cycles'].max())}).")
    preparees = inf.appliquer_preparation(inference["contexte"], recues)  # parametres appris sur le train
    colonnes = inference["modeles"][modele]["feature_cols"]
    return preparees[colonnes].iloc[[-1]]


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
    resultat_brut = contributions_brutes(entree["objet"], lignes)
    if resultat_brut is None:
        return {"disponible": False, "message": message_non_disponible(modele)}
    contributions, base = resultat_brut

    # contribution de chaque variable pour l'unique ligne
    par_variable = {}
    for variable in contributions.columns:
        par_variable[variable] = float(contributions[variable].iloc[0])
    # sortie brute du modele, puis total base + contributions : les deux doivent coincider (additivite)
    prediction_modele = float(np.asarray(entree["objet"].predict(lignes), dtype=float)[0])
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
        {"disponible": True, "importance" (DataFrame : colonnes "capteur" et "importance" en cycles, triee de la
        plus forte a la plus faible), "nb_moteurs" (int)}.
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
    contributions, _ = resultat_brut

    # somme des contributions par capteur, ligne par ligne, puis moyenne de la valeur absolue
    sommes = {}
    for variable in contributions.columns:
        groupe = groupe_de_variable(variable)
        if groupe not in sommes:
            sommes[groupe] = np.zeros(len(contributions))
        sommes[groupe] = sommes[groupe] + contributions[variable].to_numpy()
    # tableau a deux colonnes (capteur, importance), trie du plus influent au moins influent
    capteurs = []
    importances = []
    for groupe in sommes:
        capteurs.append(groupe)
        importances.append(float(np.mean(np.abs(sommes[groupe]))))
    tableau = pd.DataFrame({"capteur": capteurs, "importance": importances})
    tableau = tableau.sort_values("importance", ascending=False).reset_index(drop=True)

    # resultat : le tableau et le nombre de moteurs de test utilises pour la moyenne
    resultat = {}
    resultat["disponible"] = True
    resultat["importance"] = tableau
    resultat["nb_moteurs"] = int(len(lignes))
    return resultat
