"""
Tests des modeles « sans origine » (src/sans_origine.py) : la RUL d'un moteur suivi en cours de vie.

La propriete a prouver (c'est la reponse a la demande de l'equipe) : pour un moteur donne, la prediction au dernier
cycle est IDENTIQUE (a 1e-9 pres) si l'on renumerote ses cycles (+500) ou si l'on retire ses K premiers cycles, tant
que la fenetre de lissage (5 cycles) et la fenetre de W cycles ne changent pas (au moins W + 4 cycles restants) ; et
modifier les cycles posterieurs a t ne change pas la prediction a t.

Trois familles de tests :
1. sans artefact ni donnees : statistiques d'une fenetre, variables, detection du sous-jeu sur des cas construits ;
2. avec le train de FD001 (versionne dans data/) et un petit modele entraine ici dans un dossier temporaire :
   invariance, causalite, ecriture et relecture ;
3. avec les modeles versionnes de models/sans_origine/ : ils se SAUTENT proprement s'ils sont absents.
"""

import copy
import os

import numpy as np
import pandas as pd
import pytest

from src import sans_origine as so
from src.sous_jeux import COLONNES_REGLAGES, appliquer_preparation, charger_sous_jeu

DOSSIER_MODELES_VERSIONNES = os.path.join(so.inf.DOSSIER_MODELES_DEFAUT, so.SOUS_DOSSIER_MODELES)
TAILLE_MAX_OCTETS = 10 * 1000 * 1000  # un fichier versionne reste sous 10 Mo
TOLERANCE = 1e-9

# six centres de regimes construits a la main (op_setting_1, 2, 3), separes d'au moins 5 : comme FD002 / FD004
CENTRES_CONSTRUITS = np.array([
    [0.0, 0.0, 100.0],
    [10.0, 0.25, 100.0],
    [20.0, 0.70, 100.0],
    [25.0, 0.62, 60.0],
    [35.0, 0.84, 100.0],
    [42.0, 0.84, 40.0],
])


# ---------------------------------------------------------------------------------------------------
# Aides
# ---------------------------------------------------------------------------------------------------

def reglages_construits(regimes):
    """
    Construit un tableau de mesures brutes dont seuls les reglages de vol comptent, un regime par ligne.

    Parameters
    ----------
    regimes : list de int
        Numero de regime (0 a 5) de chaque cycle.

    Returns
    -------
    pandas.DataFrame
        Les colonnes unit_number, time_cycles et les trois reglages.
    """
    lignes = []
    cycle = 0
    for regime in regimes:
        cycle = cycle + 1
        ligne = {"unit_number": 1, "time_cycles": cycle}
        for position in range(3):
            ligne[COLONNES_REGLAGES[position]] = float(CENTRES_CONSTRUITS[regime][position])
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def moteur_prepare_construit(nb_cycles, graine=0):
    """
    Un moteur « deja prepare » (valeurs entre 0 et 1) avec 3 capteurs, pour tester les variables sans donnees reelles.

    Parameters
    ----------
    nb_cycles : int
        Nombre de cycles.
    graine : int, optionnel
        Graine du bruit.

    Returns
    -------
    pandas.DataFrame
        unit_number et sensor_a, sensor_b, sensor_c (une derive lente plus du bruit).
    """
    generateur = np.random.default_rng(graine)
    tableau = pd.DataFrame({"unit_number": np.ones(nb_cycles, dtype=int)})
    for nom, pente in [("sensor_a", 0.002), ("sensor_b", -0.001), ("sensor_c", 0.0)]:
        tableau[nom] = pente * np.arange(nb_cycles) + 0.01 * generateur.normal(size=nb_cycles)
    return tableau


def petite_configuration(config):
    """
    Copie d'une configuration de modele avec 30 arbres et un grand pas d'apprentissage (tests rapides, mais des
    predictions dans toutes les tranches de RUL, ce que demande la calibration de l'intervalle).

    Parameters
    ----------
    config : dict
        Une configuration de src/config_modele.py.

    Returns
    -------
    dict
        La copie, `n_estimators` ramene a 30 et `learning_rate` a 0,5.
    """
    petite = copy.deepcopy(config)
    petite["hyperparametres"]["n_estimators"] = 30
    petite["hyperparametres"]["learning_rate"] = 0.5
    return petite


@pytest.fixture(scope="module")
def modeles_temporaires(tmp_path_factory):
    """
    Entraine, dans un dossier temporaire, deux petits modeles de FD001 (30 arbres, W = 10, trois familles) et les recharge.

    Returns
    -------
    dict
        "modeles" (resultat de `charger_modeles_sans_origine`), "dossier", "mesures" (un moteur d'entrainement brut),
        "contexte" (le contexte d'entrainement complet).
    """
    dossier = str(tmp_path_factory.mktemp("sans_origine"))
    configs_d_origine = so.CONFIGS_SANS_ORIGINE
    petites = {}
    for cle in configs_d_origine:
        petites[cle] = petite_configuration(configs_d_origine[cle])
    so.CONFIGS_SANS_ORIGINE = petites  # remplacement temporaire, rendu en fin de fixture
    try:
        contexte = so.preparer_contexte_sans_origine("FD001")
        fenetre = 10
        familles = ["moyenne", "ecart_type", "pente"]
        variables = so.calculer_variables(contexte["train"], contexte["capteurs"], fenetre)
        colonnes = so.colonnes_variables(contexte["capteurs"], fenetre, familles)
        for modele in so.MODELES_SANS_ORIGINE:
            estimateur, duree = so.entrainer_estimateur(modele, variables[colonnes], contexte["y"])
            calibration = so.calibrer_intervalle(estimateur.predict(variables[colonnes]), contexte["y"])
            artefact = so.construire_artefact(contexte, modele, fenetre, familles, estimateur, calibration, duree, {})
            so.sauvegarder_artefact(artefact, dossier)
    finally:
        so.CONFIGS_SANS_ORIGINE = configs_d_origine
    brut = charger_sous_jeu("FD001", "train")
    moteur = brut[brut["unit_number"] == 1].reset_index(drop=True)
    resultat = {}
    resultat["modeles"] = so.charger_modeles_sans_origine("FD001", dossier)
    resultat["dossier"] = dossier
    resultat["mesures"] = moteur
    resultat["contexte"] = contexte
    return resultat


# ---------------------------------------------------------------------------------------------------
# 1. Sans artefact ni donnees : variables et detection
# ---------------------------------------------------------------------------------------------------

def test_statistiques_fenetre_exemple_de_la_docstring():
    """Un capteur qui vaut 1, 2, 3 : derniere 3, moyenne 2, ecart-type 0,8165, pente 1 ; un seul cycle : ecart-type et pente nuls."""
    derniere, moyenne, ecart_type, pente = so.statistiques_fenetre(np.array([[1.0], [2.0], [3.0]]))
    assert derniere[0] == 3.0
    assert moyenne[0] == 2.0
    assert ecart_type[0] == pytest.approx(np.sqrt(2.0 / 3.0), abs=1e-12)
    assert pente[0] == pytest.approx(1.0, abs=1e-12)
    derniere, moyenne, ecart_type, pente = so.statistiques_fenetre(np.array([[5.0, 7.0]]))
    assert list(derniere) == [5.0, 7.0]
    assert list(ecart_type) == [0.0, 0.0]
    assert list(pente) == [0.0, 0.0]


def test_colonnes_variables_ordre_canonique_et_erreurs():
    """La derniere valeur vient toujours en premier ; l'ordre des familles est canonique ; une famille inconnue est refusee."""
    colonnes = so.colonnes_variables(["sensor_2", "sensor_3"], 20, ["pente", "moyenne"])
    assert colonnes == ["sensor_2_derniere", "sensor_3_derniere", "sensor_2_moy20", "sensor_3_moy20", "sensor_2_pente20", "sensor_3_pente20"]
    assert so.colonnes_variables(["sensor_2"], 10, []) == ["sensor_2_derniere"]
    with pytest.raises(ValueError):
        so.colonnes_variables(["sensor_2"], 10, ["mediane"])
    with pytest.raises(ValueError):
        so.noms_colonnes_famille(["sensor_2"], "inconnue", 10)


def test_aucune_variable_ne_depend_du_numero_de_cycle_ni_de_l_etat_initial():
    """Aucun nom de variable ne contient time_cycles ni ecartinit : le numero de cycle et l'etat initial ne sont pas lus."""
    colonnes = so.colonnes_variables(["sensor_2", "sensor_3"], 30, so.FAMILLES_FACULTATIVES)
    for nom in colonnes:
        assert "time_cycles" not in nom
        assert "ecartinit" not in nom


def test_variables_causales_et_independantes_des_premiers_cycles():
    """Les variables de la ligne t ne changent pas si l'on modifie les cycles APRES t, ni si l'on retire des cycles AVANT la fenetre."""
    capteurs = ["sensor_a", "sensor_b", "sensor_c"]
    fenetre = 10
    moteur = moteur_prepare_construit(80)
    reference = so.calculer_variables(moteur, capteurs, fenetre)

    # causalite : on bouleverse les cycles 41 a 80 ; les lignes 0 a 39 (cycles 1 a 40) gardent exactement les memes variables
    modifie = moteur.copy()
    for nom in capteurs:
        modifie.loc[40:, nom] = 5.0 + modifie.loc[40:, nom]
    apres = so.calculer_variables(modifie, capteurs, fenetre)
    np.testing.assert_allclose(apres.iloc[:40].to_numpy(), reference.iloc[:40].to_numpy(), rtol=0, atol=0)

    # independance des premiers cycles : retirer 25 cycles ne change pas la derniere ligne (il en reste 55 >= W)
    sans_debut = moteur.iloc[25:].reset_index(drop=True)
    reduit = so.calculer_variables(sans_debut, capteurs, fenetre)
    np.testing.assert_allclose(reduit.iloc[-1].to_numpy(), reference.iloc[-1].to_numpy(), rtol=0, atol=TOLERANCE)

    # derniers_seulement : une ligne par moteur, la meme que la derniere ligne du calcul complet
    dernier = so.calculer_variables(moteur, capteurs, fenetre, derniers_seulement=True)
    assert len(dernier) == 1
    np.testing.assert_allclose(dernier.iloc[0].to_numpy(), reference.iloc[-1].to_numpy(), rtol=0, atol=0)


def test_variables_debut_de_suivi_fenetre_incomplete():
    """Avec moins de W cycles, la fenetre prend ceux qui existent : au cycle 1, ecart-type et pente nuls ; au cycle 3, 3 valeurs."""
    capteurs = ["sensor_a", "sensor_b", "sensor_c"]
    moteur = moteur_prepare_construit(30)
    variables = so.calculer_variables(moteur, capteurs, 20)
    premiere = variables.iloc[0]
    assert premiere["sensor_a_std20"] == 0.0
    assert premiere["sensor_a_pente20"] == 0.0
    troisieme = variables.iloc[2]
    attendu = moteur["sensor_a"].iloc[:3].mean()
    assert troisieme["sensor_a_moy20"] == pytest.approx(attendu, abs=1e-12)
    with pytest.raises(ValueError):
        so.calculer_variables(moteur, capteurs, 0)
    with pytest.raises(ValueError):
        so.calculer_variables(moteur, ["sensor_z"], 10)


def test_detecter_sous_jeu_cas_construits():
    """Un regime sur 20 cycles : FD003 ; plusieurs regimes : FD004 ; un regime sur 5 cycles : ambigu, FD004 ; reglages inconnus : ambigu."""
    un_regime = so.detecter_sous_jeu(reglages_construits([0] * 20), centres=CENTRES_CONSTRUITS)
    assert un_regime["sous_jeu"] == "FD003"
    assert un_regime["nb_regimes"] == 1
    assert un_regime["ambigu"] is False
    assert "FD003" in un_regime["raison"]

    six_regimes = so.detecter_sous_jeu(reglages_construits([0, 1, 2, 3, 4, 5] * 4), centres=CENTRES_CONSTRUITS)
    assert six_regimes["sous_jeu"] == "FD004"
    assert six_regimes["nb_regimes"] == 6
    assert six_regimes["ambigu"] is False

    deux_regimes = so.detecter_sous_jeu(reglages_construits([2] * 12 + [4] * 8), centres=CENTRES_CONSTRUITS)
    assert deux_regimes["sous_jeu"] == "FD004"
    assert deux_regimes["nb_regimes"] == 2

    court = so.detecter_sous_jeu(reglages_construits([0] * 5), centres=CENTRES_CONSTRUITS)
    assert court["sous_jeu"] == "FD004"
    assert court["ambigu"] is True
    assert "moins de 10" in court["raison"]

    inconnus = reglages_construits([0] * 20)
    inconnus["op_setting_1"] = 500.0  # tres loin de tous les regimes connus
    hors_domaine = so.detecter_sous_jeu(inconnus, centres=CENTRES_CONSTRUITS)
    assert hors_domaine["ambigu"] is True
    assert hors_domaine["nb_regimes"] == 0


def test_detecter_sous_jeu_entrees_invalides():
    """Des mesures vides ou sans colonnes de reglages sont refusees avec un message."""
    with pytest.raises(ValueError):
        so.detecter_sous_jeu(reglages_construits([0] * 3).iloc[0:0], centres=CENTRES_CONSTRUITS)
    with pytest.raises(ValueError):
        so.detecter_sous_jeu(pd.DataFrame({"unit_number": [1]}), centres=CENTRES_CONSTRUITS)


def test_detecter_sous_jeu_avec_les_vrais_centres_du_projet():
    """Avec les six centres appris sur FD004 : un moteur de FD001 est reconnu FD003, un moteur de FD002 est reconnu FD004."""
    fd001 = charger_sous_jeu("FD001", "train")
    moteur_un_regime = fd001[fd001["unit_number"] == 1]
    assert so.detecter_sous_jeu(moteur_un_regime)["sous_jeu"] == "FD003"
    fd002 = charger_sous_jeu("FD002", "train")
    moteur_six_regimes = fd002[fd002["unit_number"] == 1]
    detection = so.detecter_sous_jeu(moteur_six_regimes)
    assert detection["sous_jeu"] == "FD004"
    assert detection["nb_regimes"] >= 2


def test_verifier_mesures_tri_renumerotation_et_refus():
    """Les cycles n'ont pas a partir de 1 (ni a etre dans l'ordre) ; deux moteurs, un doublon, une valeur manquante sont refuses."""
    moteur = charger_sous_jeu("FD001", "train")
    moteur = moteur[moteur["unit_number"] == 1].head(15).reset_index(drop=True)
    decale = moteur.copy()
    decale["time_cycles"] = decale["time_cycles"] + 500
    melange = decale.iloc[::-1].reset_index(drop=True)  # cycles dans l'ordre inverse
    propres = so.verifier_mesures_sans_origine(melange)
    assert list(propres["time_cycles"]) == list(range(501, 516))

    deux_moteurs = pd.concat([moteur, moteur.assign(unit_number=2)], ignore_index=True)
    with pytest.raises(ValueError):
        so.verifier_mesures_sans_origine(deux_moteurs)
    doublon = moteur.copy()
    doublon.loc[3, "time_cycles"] = 2
    with pytest.raises(ValueError):
        so.verifier_mesures_sans_origine(doublon)
    manquante = moteur.copy()
    manquante.loc[4, "sensor_2"] = np.nan
    with pytest.raises(ValueError):
        so.verifier_mesures_sans_origine(manquante)
    with pytest.raises(ValueError):
        so.verifier_mesures_sans_origine(moteur.drop(columns=["sensor_2"]))
    with pytest.raises(ValueError):
        so.verifier_mesures_sans_origine(moteur.iloc[0:0])


def test_modeles_absents_sont_indisponibles_avec_la_raison(tmp_path):
    """Sans fichier, `charger_modeles_sans_origine` ne leve rien et donne la raison ; `predire_sans_origine` refuse avec un message."""
    modeles = so.charger_modeles_sans_origine("FD001", str(tmp_path))
    assert modeles["modeles"] == {}
    assert set(modeles["indisponibles"]) == set(so.MODELES_SANS_ORIGINE)
    assert "absent" in modeles["indisponibles"]["xgboost_sans_origine"]
    mesures = charger_sous_jeu("FD001", "train")
    mesures = mesures[mesures["unit_number"] == 1].head(40)
    with pytest.raises(RuntimeError, match="indisponibles"):
        so.predire_sans_origine(mesures, "FD001", modeles)
    with pytest.raises(ValueError):
        so.charger_modeles_sans_origine("FD009", str(tmp_path))


def test_fichier_illisible_est_indisponible(tmp_path):
    """Un fichier qui n'est pas un artefact (texte, autre format) est signale indisponible, sans exception."""
    chemin = so.chemin_artefact("FD001", "xgboost_sans_origine", str(tmp_path))
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write("ceci n'est pas un modele")
    modeles = so.charger_modeles_sans_origine("FD001", str(tmp_path))
    assert "xgboost_sans_origine" in modeles["indisponibles"]
    assert "illisible" in modeles["indisponibles"]["xgboost_sans_origine"]


# ---------------------------------------------------------------------------------------------------
# 2. Avec le train de FD001 et un petit modele entraine dans un dossier temporaire
# ---------------------------------------------------------------------------------------------------

def test_ecriture_et_relecture_donnent_la_meme_prediction(modeles_temporaires):
    """Un modele ecrit puis relu predit comme le modele d'origine ; l'interface de sortie est respectee."""
    modeles = modeles_temporaires["modeles"]
    assert set(modeles["modeles"]) == set(so.MODELES_SANS_ORIGINE)
    assert modeles["indisponibles"] == {}
    resultat = so.predire_sans_origine(modeles_temporaires["mesures"], "FD001", modeles)
    assert set(resultat) >= {"sous_jeu", "nb_cycles_recus", "predictions", "intervalles", "alertes", "avertissements", "mode"}
    assert resultat["mode"] == "sans_origine"
    assert resultat["sous_jeu"] == "FD001"
    assert resultat["nb_cycles_recus"] == len(modeles_temporaires["mesures"])
    for cle in so.MODELES_SANS_ORIGINE:
        prediction = resultat["predictions"][cle]
        assert 0.0 <= prediction <= 200.0
        intervalle = resultat["intervalles"][cle]
        assert 0.0 <= intervalle["bas"] <= prediction <= intervalle["haut"]
        assert intervalle["nature"] == "calibre"
        assert isinstance(resultat["alertes"][cle], bool)

    # le modele relu predit comme un calcul direct avec les variables du dernier cycle
    contexte = modeles_temporaires["contexte"]
    preparees = appliquer_preparation(contexte, modeles_temporaires["mesures"])
    entree = modeles["modeles"]["xgboost_sans_origine"]
    variables = so.calculer_variables(preparees, contexte["capteurs"], entree["fenetre_variables"], derniers_seulement=True)
    direct = float(max(entree["objet"].predict(variables[entree["feature_cols"]])[0], 0.0))
    assert resultat["predictions"]["xgboost_sans_origine"] == pytest.approx(direct, abs=TOLERANCE)


def test_invariance_renumerotation_et_retrait_des_premiers_cycles(modeles_temporaires):
    """LA PROPRIETE : meme prediction (1e-9) si l'on renumerote (+500) ou si l'on retire K premiers cycles (il reste >= W + 4 cycles)."""
    modeles = modeles_temporaires["modeles"]
    mesures = modeles_temporaires["mesures"]
    fenetre = modeles["modeles"]["xgboost_sans_origine"]["fenetre_variables"]
    reference = so.predire_sans_origine(mesures, "FD001", modeles)["predictions"]

    decalees = mesures.copy()
    decalees["time_cycles"] = decalees["time_cycles"] + 500
    renumerotees = so.predire_sans_origine(decalees, "FD001", modeles)["predictions"]
    for cle in reference:
        assert renumerotees[cle] == pytest.approx(reference[cle], abs=TOLERANCE)

    nb_cycles_restants_minimum = fenetre + so.FENETRE_LISSAGE - 1  # 14 cycles pour W = 10
    for retires in [10, 50, 100, len(mesures) - nb_cycles_restants_minimum]:
        tronquees = mesures.iloc[retires:].reset_index(drop=True)
        assert len(tronquees) >= nb_cycles_restants_minimum
        predictions = so.predire_sans_origine(tronquees, "FD001", modeles)["predictions"]
        for cle in reference:
            assert predictions[cle] == pytest.approx(reference[cle], abs=TOLERANCE), f"K = {retires}, {cle}"

    # un decalage ET un retrait ensemble (suivi qui commence en cours de vie, avec son age reel)
    combinees = mesures.iloc[40:].reset_index(drop=True)
    combinees["time_cycles"] = combinees["time_cycles"] + 540
    predictions = so.predire_sans_origine(combinees, "FD001", modeles)["predictions"]
    for cle in reference:
        assert predictions[cle] == pytest.approx(reference[cle], abs=TOLERANCE)


def test_causalite_la_prediction_a_t_ne_depend_pas_du_futur(modeles_temporaires):
    """Modifier les cycles posterieurs a t ne change ni la preparation, ni les variables, ni la prediction a t."""
    modeles = modeles_temporaires["modeles"]
    contexte = modeles_temporaires["contexte"]
    mesures = modeles_temporaires["mesures"]
    cycle = 100
    futur_bouleverse = mesures.copy()
    for capteur in contexte["capteurs"]:
        futur_bouleverse.loc[cycle:, capteur] = 3.0 * futur_bouleverse.loc[cycle:, capteur] + 7.0

    # preparation et variables : les lignes 0 a cycle - 1 sont strictement identiques
    preparees = appliquer_preparation(contexte, mesures)
    preparees_bouleversees = appliquer_preparation(contexte, futur_bouleverse)
    np.testing.assert_allclose(preparees_bouleversees[contexte["capteurs"]].iloc[:cycle].to_numpy(),
                               preparees[contexte["capteurs"]].iloc[:cycle].to_numpy(), rtol=0, atol=0)
    variables = so.calculer_variables(preparees, contexte["capteurs"], 10)
    variables_bouleversees = so.calculer_variables(preparees_bouleversees, contexte["capteurs"], 10)
    np.testing.assert_allclose(variables_bouleversees.iloc[:cycle].to_numpy(), variables.iloc[:cycle].to_numpy(), rtol=0, atol=0)

    # prediction : celle que l'API donne en ne recevant que les cycles 1..t est celle du calcul sur le moteur entier, ligne t
    entree = modeles["modeles"]["xgboost_sans_origine"]
    sur_le_moteur_entier = float(max(entree["objet"].predict(variables[entree["feature_cols"]].iloc[[cycle - 1]])[0], 0.0))
    au_cycle_t = so.predire_sans_origine(mesures.iloc[:cycle], "FD001", modeles)["predictions"]["xgboost_sans_origine"]
    assert au_cycle_t == pytest.approx(sur_le_moteur_entier, abs=TOLERANCE)
    au_cycle_t_futur_bouleverse = so.predire_sans_origine(futur_bouleverse.iloc[:cycle], "FD001", modeles)
    assert au_cycle_t_futur_bouleverse["predictions"]["xgboost_sans_origine"] == pytest.approx(au_cycle_t, abs=0)


def test_suivi_trop_court_est_signale(modeles_temporaires):
    """Moins de W + 4 cycles : un avertissement ; le nombre de cycles recus est celui des lignes, pas celui du dernier numero de cycle."""
    modeles = modeles_temporaires["modeles"]
    court = modeles_temporaires["mesures"].iloc[100:106].reset_index(drop=True)
    court["time_cycles"] = court["time_cycles"] + 400
    resultat = so.predire_sans_origine(court, "FD001", modeles)
    assert resultat["nb_cycles_recus"] == 6
    assert "Seulement 6 cycles" in " ".join(resultat["avertissements"])
    long = so.predire_sans_origine(modeles_temporaires["mesures"], "FD001", modeles)
    assert "Seulement" not in " ".join(long["avertissements"])


def test_mauvais_sous_jeu_refuse(modeles_temporaires):
    """Des modeles charges pour FD001 ne servent pas a predire pour FD003."""
    with pytest.raises(ValueError, match="pas pour FD003"):
        so.predire_sans_origine(modeles_temporaires["mesures"], "FD003", modeles_temporaires["modeles"])


# ---------------------------------------------------------------------------------------------------
# 3. Avec les modeles versionnes de models/sans_origine/ (sautes s'ils sont absents)
# ---------------------------------------------------------------------------------------------------

def liste_fichiers_versionnes():
    """
    Les 8 fichiers attendus de models/sans_origine/ (4 sous-jeux x 2 modeles), tels qu'ils existent sur le disque.

    Returns
    -------
    list de str
        Les chemins des fichiers presents.
    """
    presents = []
    for sous_jeu in so.DESCRIPTION_SOUS_JEUX:
        for modele in so.MODELES_SANS_ORIGINE:
            chemin = so.chemin_artefact(sous_jeu, modele, DOSSIER_MODELES_VERSIONNES)
            if os.path.exists(chemin):
                presents.append(chemin)
    return presents


def test_modeles_versionnes_sous_la_limite_de_taille():
    """Chaque fichier de models/sans_origine/ fait moins de 10 Mo (condition pour le versionner)."""
    fichiers = liste_fichiers_versionnes()
    if len(fichiers) == 0:
        pytest.skip("models/sans_origine/ absent : lancer python scripts/entrainer_sans_origine.py")
    for chemin in fichiers:
        assert os.path.getsize(chemin) < TAILLE_MAX_OCTETS, chemin


@pytest.mark.parametrize("sous_jeu", ["FD001", "FD002", "FD003", "FD004"])
def test_modeles_versionnes_invariance_et_interface(sous_jeu):
    """Pour chaque sous-jeu : les deux modeles versionnes se chargent, predisent, et sont invariants au retrait des 40 premiers cycles."""
    fichiers = []
    for modele in so.MODELES_SANS_ORIGINE:
        fichiers.append(so.chemin_artefact(sous_jeu, modele, DOSSIER_MODELES_VERSIONNES))
    for chemin in fichiers:
        if not os.path.exists(chemin):
            pytest.skip(f"{chemin} absent : lancer python scripts/entrainer_sans_origine.py")
    modeles = so.charger_modeles_sans_origine(sous_jeu, DOSSIER_MODELES_VERSIONNES)
    assert set(modeles["modeles"]) == set(so.MODELES_SANS_ORIGINE), modeles["indisponibles"]
    brut = charger_sous_jeu(sous_jeu, "train")
    moteur = brut[brut["unit_number"] == 3].reset_index(drop=True)
    reference = so.predire_sans_origine(moteur, sous_jeu, modeles)
    tronque = moteur.iloc[40:].reset_index(drop=True)
    tronque["time_cycles"] = tronque["time_cycles"] + 1000
    apres = so.predire_sans_origine(tronque, sous_jeu, modeles)
    for cle in so.MODELES_SANS_ORIGINE:
        fenetre = modeles["modeles"][cle]["fenetre_variables"]
        assert len(tronque) >= fenetre + so.FENETRE_LISSAGE - 1
        assert apres["predictions"][cle] == pytest.approx(reference["predictions"][cle], abs=TOLERANCE)
        assert reference["intervalles"][cle]["bas"] <= reference["predictions"][cle] <= reference["intervalles"][cle]["haut"]
    assert reference["mode"] == "sans_origine"


def test_trop_de_lignes_est_refuse():
    """Plus de inf.NB_MAX_CYCLES_FICHIER lignes : refus avec un message en francais (borne de l'API)."""
    mesures = charger_sous_jeu("FD001", "train")
    moteur = mesures[mesures["unit_number"] == 1]
    longues = pd.concat([moteur] * 6, ignore_index=True)
    assert len(longues) > so.inf.NB_MAX_CYCLES_FICHIER
    with pytest.raises(ValueError, match="au plus"):
        so.verifier_mesures_sans_origine(longues)


def test_cycles_manquants_sont_signales(modeles_temporaires):
    """Des cycles multiplies par 3 (trous) donnent une prediction ET un avertissement ; des cycles consecutifs, aucun."""
    mesures = modeles_temporaires["mesures"]
    avec_trous = mesures.copy()
    avec_trous["time_cycles"] = avec_trous["time_cycles"] * 3
    resultat_trous = so.predire_sans_origine(avec_trous, "FD001", modeles_temporaires["modeles"])
    textes = " ".join(resultat_trous["avertissements"])
    assert "manquent" in textes
    resultat_normal = so.predire_sans_origine(mesures, "FD001", modeles_temporaires["modeles"])
    assert "manquent" not in " ".join(resultat_normal["avertissements"])


def test_erreur_serveur_sans_chemin(tmp_path):
    """Aucun modele : RuntimeError (erreur serveur), et son message ne contient ni chemin ni nom de dossier."""
    modeles = so.charger_modeles_sans_origine("FD001", str(tmp_path))
    mesures = charger_sous_jeu("FD001", "train")
    mesures = mesures[mesures["unit_number"] == 1].head(40)
    with pytest.raises(RuntimeError) as erreur:
        so.predire_sans_origine(mesures, "FD001", modeles)
    assert str(tmp_path) not in str(erreur.value)
    assert ".joblib" not in str(erreur.value)
