"""
Tests de src/explicabilite.py et de la page "Expliquer une prediction" (valeurs de Shapley des arbres, natives).

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_explicabilite.py

Propriete centrale prouvee : l'ADDITIVITE. Pour une prediction, valeur de base + somme des contributions des
variables = sortie du modele, a 1e-3 cycle pres. Elle est prouvee de deux facons : sur les vrais modeles de models/
(XGBoost et LightGBM, les 4 sous-jeux, plusieurs moteurs et cycles) et sur un petit modele entraine dans le test
(quelques lignes, aucun artefact : un clone neuf du depot la verifie aussi). Les tests qui lisent models/ se sautent,
avec la commande a lancer, quand les modeles manquent.
"""

import os
import sys

import lightgbm
import numpy as np
import pandas as pd
import pytest
import xgboost
from sklearn.ensemble import RandomForestRegressor

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import explicabilite as ex  # noqa: E402  (importe xgboost et lightgbm avant torch)
from src import inference as inf  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

CHEMIN_APPLICATION = os.path.join(RACINE_DEPOT, "app", "tableau_de_bord.py")
COMMANDE_PREPARATION = "python scripts/preparer_demo.py"
TOLERANCE_ADDITIVITE = 1e-3  # en cycles
SOUS_JEUX = ["FD001", "FD002", "FD003", "FD004"]
DELAI_S = 180


def charger_ou_sauter(sous_jeu, modeles):
    """
    Charge les modeles a arbres d'un sous-jeu sans rien entrainer, ou saute le test s'ils manquent.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    modeles : list de str
        Les cles des modeles a arbres voulus.

    Returns
    -------
    dict
        Le resultat de `src.inference.charger_modeles`.
    """
    for modele in modeles:
        if not os.path.exists(inf.chemin_artefact_arbres(sous_jeu, modele)):
            pytest.skip(f"modele {modele} de {sous_jeu} absent (lancer {COMMANDE_PREPARATION})")
    inference = inf.charger_modeles(sous_jeu, modeles=modeles, entrainer_si_absent=False, sauvegarder=False)
    for modele in modeles:
        if modele not in inference["modeles"]:
            pytest.skip(f"modele {modele} de {sous_jeu} indisponible (lancer {COMMANDE_PREPARATION})")
    return inference


def petit_jeu():
    """
    Petit jeu de donnees synthetique : 200 lignes, 4 variables nommees comme celles du projet, cible lineaire bruitee.

    Returns
    -------
    tuple (pandas.DataFrame, numpy.ndarray)
        Les features et la cible.
    """
    generateur = np.random.RandomState(0)
    lignes = generateur.uniform(0.0, 1.0, size=(200, 4))
    colonnes = ["sensor_2", "sensor_2_ecartinit_20", "sensor_3", "time_cycles"]
    features = pd.DataFrame(lignes, columns=colonnes)
    cible = 100.0 - 60.0 * lignes[:, 0] + 20.0 * lignes[:, 2] + 5.0 * generateur.normal(size=200)
    return features, cible


@pytest.mark.parametrize("nom_modele", ["xgboost", "lightgbm"])
def test_additivite_sur_un_petit_modele_entraine_ici(nom_modele):
    """Sur un modele entraine dans le test (sans artefact) : base + somme des contributions = prediction, a 1e-3 pres."""
    features, cible = petit_jeu()
    if nom_modele == "xgboost":
        estimateur = xgboost.XGBRegressor(n_estimators=20, max_depth=3, n_jobs=1, random_state=0)
    else:
        estimateur = lightgbm.LGBMRegressor(n_estimators=20, num_leaves=7, n_jobs=1, random_state=0, verbose=-1)
    estimateur.fit(features, cible)

    contributions, base = ex.contributions_brutes(estimateur, features)
    predictions = np.asarray(estimateur.predict(features), dtype=float)
    # plus grand ecart, sur les 200 lignes, entre (base + somme des contributions) et la prediction du modele
    ecart_maximal = 0.0
    for position in range(len(features)):
        total = base[position] + contributions.iloc[position].sum()
        ecart = abs(total - predictions[position])
        if ecart > ecart_maximal:
            ecart_maximal = ecart
    assert ecart_maximal < TOLERANCE_ADDITIVITE, ecart_maximal

    # le regroupement par capteur conserve la somme : sensor_2 et sensor_2_ecartinit_20 forment un seul groupe
    par_variable = {}
    for variable in contributions.columns:
        par_variable[variable] = float(contributions[variable].iloc[0])
    par_capteur = ex.regrouper_par_capteur(par_variable)
    assert sorted(par_capteur.keys()) == ["sensor_2", "sensor_3", "time_cycles"]
    assert sum(par_capteur.values()) == pytest.approx(sum(par_variable.values()), abs=1e-9)


def test_modele_sans_contributions_donne_un_message_et_pas_une_exception():
    """Un Random Forest (sans contributions natives) donne None au niveau bas et le message au niveau haut, sans exception."""
    features, cible = petit_jeu()
    foret = RandomForestRegressor(n_estimators=5, max_depth=3, n_jobs=1, random_state=0).fit(features, cible)
    assert ex.contributions_brutes(foret, features) is None

    # modeles absents de l'objet d'inference (reseaux, forets non chargees) : message, jamais d'exception
    inference_vide = {"sous_jeu": "FD001", "modeles": {}}
    for modele in ["random_forest", "lstm", "cnn1d", "reference_naive"]:
        decomposition = ex.decomposer_prediction(inference_vide, modele, None, 5)
        assert decomposition["disponible"] is False
        assert "non disponible pour ce modèle" in decomposition["message"]
        importance = ex.importance_globale(inference_vide, modele)
        assert importance["disponible"] is False
        assert "non disponible pour ce modèle" in importance["message"]


def test_regroupement_par_capteur_et_plus_fortes_contributions():
    """Regroupement a la main : variables d'un meme capteur additionnees, somme totale conservee, "autres" = le reste."""
    contributions = {
        "sensor_11": -10.0,
        "sensor_11_ecartinit_20": -5.0,
        "sensor_4": 3.0,
        "sensor_4_ecartinit_20": 1.0,
        "time_cycles": 2.0,
        "sensor_9": 0.5,
    }
    par_capteur = ex.regrouper_par_capteur(contributions)
    assert par_capteur["sensor_11"] == pytest.approx(-15.0)
    assert par_capteur["sensor_4"] == pytest.approx(4.0)
    assert par_capteur["time_cycles"] == pytest.approx(2.0)
    assert sum(par_capteur.values()) == pytest.approx(sum(contributions.values()))
    gardes, autres = ex.plus_fortes_contributions(par_capteur, nombre=2)
    assert gardes[0][0] == "sensor_11"
    assert gardes[1][0] == "sensor_4"
    assert autres == pytest.approx(2.5)  # time_cycles (2.0) + sensor_9 (0.5)


def moteurs_et_cycles(sous_jeu):
    """
    Quelques (moteur, cycle) a verifier : deux moteurs, au cycle 1 (cas limite), au cycle 5, au milieu et au dernier.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    list de tuple
        (mesures du moteur, cycle).
    """
    couples = []
    for numero in [1, 20]:
        donnees = inf.mesures_moteur_test(sous_jeu, numero)
        nb_cycles = donnees["nb_cycles"]
        for cycle in [1, min(5, nb_cycles), nb_cycles // 2, nb_cycles]:
            couples.append((donnees["mesures"], cycle))
    return couples


@pytest.mark.parametrize("sous_jeu", SOUS_JEUX)
@pytest.mark.parametrize("modele", ex.MODELES_EXPLICABLES)
def test_additivite_sur_les_vrais_modeles(sous_jeu, modele):
    """Vrais modeles de models/, 2 moteurs x 4 cycles par sous-jeu : base + somme des contributions = sortie du modele (1e-3)."""
    inference = charger_ou_sauter(sous_jeu, [modele])
    for mesures, cycle in moteurs_et_cycles(sous_jeu):
        decomposition = ex.decomposer_prediction(inference, modele, mesures, cycle)
        assert decomposition["disponible"] is True
        assert decomposition["ecart_additivite"] < TOLERANCE_ADDITIVITE, (sous_jeu, modele, cycle)
        # somme recalculee ici, independamment du champ "ecart_additivite"
        total = decomposition["base"] + sum(decomposition["contributions"].values())
        assert total == pytest.approx(decomposition["prediction_modele"], abs=TOLERANCE_ADDITIVITE)
        # le regroupement par capteur conserve la somme
        assert sum(decomposition["par_capteur"].values()) == pytest.approx(sum(decomposition["contributions"].values()),
                                                                           abs=1e-6)


def test_importance_globale_triee_et_positive():
    """Importance globale de FD001 : une ligne par capteur, positive, triee de la plus forte a la plus faible."""
    inference = charger_ou_sauter("FD001", ["xgboost_phase3"])
    resultat = ex.importance_globale(inference, "xgboost_phase3")
    assert resultat["disponible"] is True
    assert resultat["nb_moteurs"] == 100  # les 100 moteurs de test de FD001
    valeurs = list(resultat["importance"]["importance"])
    capteurs = list(resultat["importance"]["capteur"])
    assert len(capteurs) == len(set(capteurs))  # un capteur = une ligne
    for valeur in valeurs:
        assert valeur > 0.0
    assert valeurs == sorted(valeurs, reverse=True)


def test_random_forest_charge_donne_le_message():
    """Avec le vrai Random Forest charge, la decomposition et l'importance renvoient le message, sans exception."""
    inference = charger_ou_sauter("FD001", ["random_forest"])
    donnees = inf.mesures_moteur_test("FD001", 1)
    decomposition = ex.decomposer_prediction(inference, "random_forest", donnees["mesures"], 10)
    assert decomposition["disponible"] is False
    assert "non disponible pour ce modèle" in decomposition["message"]
    assert ex.importance_globale(inference, "random_forest")["disponible"] is False


def test_page_expliquer_une_prediction():
    """La page s'ouvre sans exception, affiche 2 graphiques pour XGBoost, puis le message pour le Random Forest."""
    for modele in ex.MODELES_EXPLICABLES:
        if not os.path.exists(inf.chemin_artefact_arbres("FD001", modele)):
            pytest.skip(f"modele {modele} de FD001 absent (lancer {COMMANDE_PREPARATION})")
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.switch_page("vues/influence.py").run()
    assert len(application.exception) == 0
    assert application.title[0].value == "Expliquer une prédiction"
    application.selectbox(key="influence_sous_jeu").select("FD001").run()
    assert len(application.exception) == 0
    assert len(application.error) == 0
    assert len(application.get("plotly_chart")) == 2  # classement global + decomposition
    # un autre modele a arbres, puis un modele sans contributions natives
    application.selectbox(key="influence_modele").select("lightgbm").run()
    assert len(application.exception) == 0
    assert len(application.get("plotly_chart")) == 2
    application.selectbox(key="influence_modele").select("random_forest").run()
    assert len(application.exception) == 0
    messages = []
    for info in application.info:
        messages.append(info.value)
    trouve = False
    for message in messages:
        if "non disponible pour ce modèle" in message:
            trouve = True
    assert trouve, messages
