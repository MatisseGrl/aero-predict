"""
Tests des modeles « sans origine » (src/sans_origine.py) : la RUL d'un moteur suivi en cours de vie.

La propriete a prouver (c'est la reponse a la demande de l'equipe) : pour un moteur donne, la prediction au dernier
cycle est IDENTIQUE (a 1e-9 pres) si l'on renumerote ses cycles (+500) ou si l'on retire ses K premiers cycles, tant
que la fenetre de lissage (5 cycles) et la fenetre de W cycles ne changent pas (au moins W + 4 cycles restants) ; et
modifier les cycles posterieurs a t ne change pas la prediction a t.

Quatre familles de tests :
1. sans artefact ni donnees : statistiques d'une fenetre, variables, detection du sous-jeu sur des cas construits, regle du
   suivi court (NB_VOLS_MIN_FIABLE), chemins relatifs et empreintes du rapport ;
2. avec le train de FD001 (versionne dans data/) et un petit modele entraine ici dans un dossier temporaire :
   invariance, causalite, ecriture et relecture ;
3. avec les modeles versionnes de models/sans_origine/ : ils se SAUTENT proprement s'ils sont absents.
"""

import copy
import hashlib
import os
import sys

import numpy as np
import pandas as pd
import pytest

from src import sans_origine as so
from src.sous_jeux import COLONNES_REGLAGES, appliquer_preparation, charger_sous_jeu, lisser_par_moteur

RACINE_DEPOT = so.inf.RACINE_DEPOT
if os.path.join(RACINE_DEPOT, "scripts") not in sys.path:
    sys.path.insert(0, os.path.join(RACINE_DEPOT, "scripts"))
import entrainer_sans_origine as script  # noqa: E402 (le script d'entrainement : regles de rapport et de diagnostic)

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


# ---------------------------------------------------------------------------------------------------
# 4. Suivi court : regle de NB_VOLS_MIN_FIABLE, champ « fiabilite », variables apres coupe, rapport
# ---------------------------------------------------------------------------------------------------

def ligne_de_regle(nb_vols, rappel, rmse, rappel_complet=0.90, rmse_complet=10.0):
    """
    Une ligne d'entree de `so.choisir_nb_vols_min` (une taille L), avec des valeurs de la fenetre complete par defaut.

    Parameters
    ----------
    nb_vols : int
        La taille L.
    rappel, rmse : float
        Rappel des alertes et RMSE a cette taille.
    rappel_complet, rmse_complet : float, optionnel
        Rappel et RMSE avec tout le suivi, sur les memes lignes.

    Returns
    -------
    dict
        La ligne.
    """
    return {"nb_vols": nb_vols, "rappel": rappel, "rmse": rmse, "rappel_complet": rappel_complet, "rmse_complet": rmse_complet}


def test_regle_du_suivi_court_plus_petit_l_qui_convient_pour_lui_et_les_plus_grands():
    """La regle rend le plus petit L tel que (a) rappel et (b) RMSE valent pour L et pour toutes les tailles plus grandes."""
    lignes = [
        ligne_de_regle(3, 0.30, 25.0),
        ligne_de_regle(10, 0.60, 18.0),
        ligne_de_regle(20, 0.86, 10.5),  # rappel 0,86 >= 0,90 - 0,02 = 0,88 ? non : 0,86 < 0,88
        ligne_de_regle(30, 0.88, 10.9),  # rappel 0,88 >= 0,88, RMSE 10,9 <= 11,0 : convient
        ligne_de_regle(34, 0.90, 10.0),
        ligne_de_regle(40, 0.90, 10.0),
    ]
    assert so.choisir_nb_vols_min(lignes) == 30
    # l'ordre des lignes n'a pas d'importance
    assert so.choisir_nb_vols_min(list(reversed(lignes))) == 30


def test_regle_du_suivi_court_une_taille_isolee_qui_passe_par_hasard_ne_compte_pas():
    """Un L petit qui convient alors qu'un L plus grand ne convient pas n'est pas retenu."""
    lignes = [
        ligne_de_regle(5, 0.90, 10.0),  # convient, mais...
        ligne_de_regle(10, 0.50, 10.0),  # ... ne convient pas (rappel), donc 5 ne compte pas
        ligne_de_regle(20, 0.90, 10.0),
        ligne_de_regle(30, 0.90, 10.0),
    ]
    assert so.choisir_nb_vols_min(lignes) == 20


def test_regle_du_suivi_court_le_plafond_du_protocole_et_le_repli_sur_la_fenetre_complete():
    """Cible de rappel = min(0,95 ; rappel de la fenetre complete - 0,02) : 0,95 si la fenetre complete le depasse, sinon un peu moins."""
    # fenetre complete a 0,99 : la cible est 0,95 (0,97 serait plus haut que le plafond)
    haut = [ligne_de_regle(10, 0.94, 10.0, rappel_complet=0.99), ligne_de_regle(20, 0.95, 10.0, rappel_complet=0.99)]
    assert so.choisir_nb_vols_min(haut) == 20
    # fenetre complete a 0,88 (le modele n'atteint jamais 0,95) : la cible est 0,86
    bas = [ligne_de_regle(10, 0.85, 10.0, rappel_complet=0.88), ligne_de_regle(20, 0.86, 10.0, rappel_complet=0.88)]
    assert so.choisir_nb_vols_min(bas) == 20


def test_regle_du_suivi_court_rmse_trop_haut_aucun_rappel_et_aucune_taille():
    """Un RMSE de plus de 10 % au-dessus de la fenetre complete, un rappel inconnu (aucun positif) ou une liste qui ne convient nulle part : pas de L."""
    assert so.choisir_nb_vols_min([ligne_de_regle(60, 0.95, 11.1)]) is None  # 11,1 > 1,1 x 10
    assert so.choisir_nb_vols_min([ligne_de_regle(60, float("nan"), 10.0)]) is None
    assert so.choisir_nb_vols_min([ligne_de_regle(60, 0.95, 11.0)]) == 60  # 11,0 = 1,1 x 10 : convient (inclus)
    assert so.choisir_nb_vols_min([]) is None


def test_nb_vols_min_fiable_est_une_taille_de_la_grille():
    """La constante publique NB_VOLS_MIN_FIABLE est un entier positif de la grille VOLS_CANDIDATS (elle sort de la regle)."""
    assert isinstance(so.NB_VOLS_MIN_FIABLE, int)
    assert so.NB_VOLS_MIN_FIABLE in so.VOLS_CANDIDATS


def test_evaluer_fiabilite_autour_de_la_constante():
    """Un vol de moins que la constante : peu fiable, avec la raison ; exactement la constante : fiable. Le champ a les quatre cles attendues."""
    sous = so.evaluer_fiabilite(so.NB_VOLS_MIN_FIABLE - 1)
    assert set(sous) == {"fiable", "nb_vols", "nb_vols_min", "raison"}
    assert sous["fiable"] is False
    assert sous["nb_vols"] == so.NB_VOLS_MIN_FIABLE - 1
    assert sous["nb_vols_min"] == so.NB_VOLS_MIN_FIABLE
    assert "peu fiable" in sous["raison"]
    egal = so.evaluer_fiabilite(so.NB_VOLS_MIN_FIABLE)
    assert egal["fiable"] is True
    assert "peu fiable" not in egal["raison"]


def test_predire_renvoie_le_champ_fiabilite_et_le_texte_d_avertissement(modeles_temporaires):
    """Un suivi court : fiabilite non fiable ET l'avertissement de texte ; un suivi long : fiable et pas d'avertissement de fiabilite ; la frontiere est la constante."""
    modeles = modeles_temporaires["modeles"]
    mesures = modeles_temporaires["mesures"]
    court = so.predire_sans_origine(mesures.iloc[100:106].reset_index(drop=True), "FD001", modeles)
    assert court["fiabilite"]["fiable"] is False
    assert court["fiabilite"]["nb_vols"] == 6
    assert court["fiabilite"]["nb_vols_min"] == so.NB_VOLS_MIN_FIABLE
    assert court["fiabilite"]["raison"] in court["avertissements"]
    long = so.predire_sans_origine(mesures, "FD001", modeles)
    assert long["fiabilite"]["fiable"] is True
    assert long["fiabilite"]["raison"] not in long["avertissements"]
    assert long["fiabilite"]["nb_vols"] == long["nb_cycles_recus"]
    nb = so.NB_VOLS_MIN_FIABLE
    assert len(mesures) > nb
    juste = so.predire_sans_origine(mesures.iloc[:nb].reset_index(drop=True), "FD001", modeles)
    sous = so.predire_sans_origine(mesures.iloc[:nb - 1].reset_index(drop=True), "FD001", modeles)
    assert juste["fiabilite"]["fiable"] is True
    assert sous["fiabilite"]["fiable"] is False


def moteur_normalise_construit(nb_cycles, graine=3):
    """
    Un moteur « normalise, non lisse » construit a la main (3 capteurs, du bruit et une derive) avec la colonne unit_number.

    Parameters
    ----------
    nb_cycles : int
        Nombre de cycles.
    graine : int, optionnel
        Graine du bruit.

    Returns
    -------
    pandas.DataFrame
        unit_number et sensor_a, sensor_b, sensor_c.
    """
    generateur = np.random.default_rng(graine)
    tableau = pd.DataFrame({"unit_number": np.ones(nb_cycles, dtype=int)})
    for nom, pente in [("sensor_a", 0.01), ("sensor_b", -0.02), ("sensor_c", 0.0)]:
        tableau[nom] = pente * np.arange(nb_cycles) + 0.3 * generateur.normal(size=nb_cycles)
    return tableau


@pytest.mark.parametrize("fenetre", [3, 10])
@pytest.mark.parametrize("nb_vols", [1, 3, 10, 14, 40])
def test_variables_apres_coupe_egales_au_chemin_du_produit(fenetre, nb_vols):
    """Pour un suivi coupe aux nb_vols derniers vols, les variables rapides egalent (a 1e-9) lissage du suivi coupe puis `calculer_variables` du dernier cycle."""
    capteurs = ["sensor_a", "sensor_b", "sensor_c"]
    moteur = moteur_normalise_construit(60)
    positions, variables = so.variables_apres_coupe(moteur, capteurs, fenetre, nb_vols)
    assert list(positions) == list(range(nb_vols - 1, 60))
    for fin in [nb_vols - 1, nb_vols + 5, 59]:
        if fin >= 60:
            continue
        coupe = moteur.iloc[fin - nb_vols + 1:fin + 1].reset_index(drop=True)
        lisse = lisser_par_moteur(coupe, capteurs, so.FENETRE_LISSAGE)
        attendu = so.calculer_variables(lisse, capteurs, fenetre, derniers_seulement=True)
        obtenu = variables.iloc[list(positions).index(fin)]
        assert np.abs(attendu.to_numpy()[0] - obtenu.to_numpy()).max() < TOLERANCE


def test_variables_apres_coupe_identiques_a_la_fenetre_complete_des_w_plus_4_vols():
    """Avec au moins W + 4 vols gardes, couper n'change rien : memes variables que le lissage et `calculer_variables` du moteur entier."""
    capteurs = ["sensor_a", "sensor_b", "sensor_c"]
    moteur = moteur_normalise_construit(80)
    fenetre = 10
    entier = so.calculer_variables(lisser_par_moteur(moteur, capteurs, so.FENETRE_LISSAGE), capteurs, fenetre)
    positions, coupees = so.variables_apres_coupe(moteur, capteurs, fenetre, fenetre + so.FENETRE_LISSAGE - 1)
    ecart = np.abs(entier.iloc[positions].to_numpy() - coupees.to_numpy()).max()
    assert ecart < TOLERANCE
    with pytest.raises(ValueError, match=">= 1"):
        so.variables_apres_coupe(moteur, capteurs, fenetre, 0)


@pytest.fixture(scope="module")
def contextes_par_sous_jeu():
    """
    Cache des contextes d'entrainement par sous-jeu (FD001 et FD002 : un et six regimes de vol), construits a la demande.

    Returns
    -------
    dict
        sous-jeu -> contexte de `preparer_contexte_sans_origine` (rempli au premier appel de `obtenir`), cle "obtenir".
    """
    cache = {}

    def obtenir(sous_jeu):
        """Le contexte du sous-jeu, construit une seule fois."""
        if sous_jeu not in cache:
            cache[sous_jeu] = so.preparer_contexte_sans_origine(sous_jeu)
        return cache[sous_jeu]

    return {"obtenir": obtenir}


@pytest.mark.parametrize("sous_jeu", ["FD001", "FD002"])
def test_normaliser_sans_lissage_puis_lisser_redonne_la_preparation_du_projet(sous_jeu, contextes_par_sous_jeu):
    """Les mesures normalisees non lissees, lissees sur 5 cycles, egalent les capteurs prepares de l'entrainement ; FD002 exerce l'attribution et la normalisation par regime (six regimes)."""
    contexte = contextes_par_sous_jeu["obtenir"](sous_jeu)
    brut = charger_sous_jeu(sous_jeu, "train")
    normalisees = so.normaliser_sans_lissage(contexte, brut)
    lisses = lisser_par_moteur(normalisees, contexte["capteurs"], so.FENETRE_LISSAGE)
    ecart = np.abs(lisses[contexte["capteurs"]].to_numpy() - contexte["train"][contexte["capteurs"]].to_numpy()).max()
    assert ecart < TOLERANCE


def test_variables_apres_coupe_egales_a_appliquer_preparation_sur_fd002(contextes_par_sous_jeu):
    """Sur un moteur de FD002 (six regimes), couper le brut puis `appliquer_preparation` + `calculer_variables` (chemin du produit) egale `variables_apres_coupe` a 1e-9."""
    contexte = contextes_par_sous_jeu["obtenir"]("FD002")
    capteurs = contexte["capteurs"]
    brut = charger_sous_jeu("FD002", "train")
    moteur = brut[brut["unit_number"] == 1].reset_index(drop=True)
    normalisees = so.normaliser_sans_lissage(contexte, moteur)
    fenetre = 10
    nb_vols = 12
    positions, variables = so.variables_apres_coupe(normalisees, capteurs, fenetre, nb_vols)
    for fin in [nb_vols - 1, nb_vols + 7, len(moteur) - 1]:
        coupe = moteur.iloc[fin - nb_vols + 1:fin + 1].reset_index(drop=True)
        preparee = appliquer_preparation(contexte, coupe)
        attendu = so.calculer_variables(preparee, capteurs, fenetre, derniers_seulement=True)
        obtenu = variables.iloc[list(positions).index(fin)]
        assert np.abs(attendu.to_numpy()[0] - obtenu.to_numpy()).max() < TOLERANCE


def test_configuration_avec_hyperparametres_adoptes_ne_touche_pas_la_configuration_d_origine():
    """Les hyperparametres adoptes remplacent ceux du projet dans une COPIE ; sans eux, la configuration du projet est inchangee (n_jobs = 4 dans les deux cas)."""
    d_origine = copy.deepcopy(so.CONFIGS_SANS_ORIGINE["xgboost_sans_origine"])
    adoptee = so.configuration_sans_origine("xgboost_sans_origine", {"max_depth": 7, "learning_rate": 0.1})
    assert adoptee["hyperparametres"]["max_depth"] == 7
    assert adoptee["hyperparametres"]["learning_rate"] == 0.1
    assert adoptee["hyperparametres"]["n_estimators"] == d_origine["hyperparametres"]["n_estimators"]
    assert so.CONFIGS_SANS_ORIGINE["xgboost_sans_origine"] == d_origine
    standard = so.configuration_sans_origine("xgboost_sans_origine")
    assert standard["hyperparametres"]["max_depth"] == d_origine["hyperparametres"]["max_depth"]
    assert standard["hyperparametres"]["n_jobs"] == so.NB_COEURS_ENTRAINEMENT


def test_grille_de_w_etendue_au_dela_de_30():
    """La grille de W contient au moins 10, 20, 30, 40 et 50 (30 n'est plus au bord de la grille), et la grille du suivi court contient W + 4 pour ces W."""
    for fenetre in [10, 20, 30, 40, 50]:
        assert fenetre in so.FENETRES_CANDIDATES
    assert so.FENETRES_CANDIDATES == tuple(sorted(so.FENETRES_CANDIDATES))
    for fenetre in [30, 40, 50]:
        assert fenetre + so.FENETRE_LISSAGE - 1 in so.VOLS_CANDIDATS


def test_diagnostic_par_pli_regle_ecrite_avant_la_mesure():
    """La regle du diagnostic par pli : biais si R2 d'entrainement < 0,80 ; sinon variance si rapport >= 1,5 ; sinon bon ajustement."""
    assert script.diagnostiquer(20.0, 22.0, 0.70) == "biais (sous-apprentissage)"
    assert script.diagnostiquer(8.0, 12.0, 0.96) == "variance (sur-apprentissage)"  # rapport 1,5 : inclus
    assert script.diagnostiquer(8.0, 11.9, 0.96) == "bon ajustement"  # rapport 1,4875
    assert script.diagnostiquer(10.0, 10.0, 0.80) == "bon ajustement"  # R2 = 0,80 : pas de biais


def test_compter_alertes_cas_construit():
    """Positifs = RUL vraie <= 30 ; alerte manquee = positif non alerte ; fausse alerte = alerte sur un non-positif ; rappel NaN sans positif."""
    vrais = [10, 20, 30, 31, 100]
    predits = [5, 40, 30, 20, 90]
    fiche = script.compter_alertes(vrais, predits)
    assert fiche["nb_positifs"] == 3
    assert fiche["alertes_manquees"] == 1  # 20 predit 40
    assert fiche["fausses_alertes"] == 1  # 31 predit 20
    assert fiche["rappel"] == pytest.approx(2.0 / 3.0)
    sans_positif = script.compter_alertes([50, 60], [10, 70])
    assert np.isnan(sans_positif["rappel"])


def test_holm_cas_construit():
    """Holm : p triees (0,01 ; 0,02 ; 0,04 ; 0,5) sur 4 comparaisons -> 0,04 ; 0,06 ; 0,08 ; 0,5 ; les comparaisons non faites sont ignorees."""
    comparaisons = [
        {"fait": True, "p_valeur_wilcoxon": 0.04},
        {"fait": False},
        {"fait": True, "p_valeur_wilcoxon": 0.01},
        {"fait": True, "p_valeur_wilcoxon": 0.5},
        {"fait": True, "p_valeur_wilcoxon": 0.02},
    ]
    taille = script.corriger_holm(comparaisons)
    assert taille == 4
    assert comparaisons[2]["p_wilcoxon_holm"] == pytest.approx(0.04)
    assert comparaisons[4]["p_wilcoxon_holm"] == pytest.approx(0.06)
    assert comparaisons[0]["p_wilcoxon_holm"] == pytest.approx(0.08)
    assert comparaisons[3]["p_wilcoxon_holm"] == pytest.approx(0.5)
    assert "p_wilcoxon_holm" not in comparaisons[1]


# --- rapport : chemins relatifs au depot, empreintes SHA-256, arbre non propre ---

def test_chemin_relatif_depot_jamais_absolu(tmp_path):
    """Un fichier du depot est cite relatif a la racine ; un fichier hors du depot n'est jamais cite par son chemin."""
    dedans = os.path.join(RACINE_DEPOT, "models", "sans_origine", "FD001__xgboost_sans_origine.joblib")
    assert script.chemin_relatif_depot(dedans) == "models/sans_origine/FD001__xgboost_sans_origine.joblib"
    dehors = os.path.join(str(tmp_path), "FD001__xgboost_sans_origine.joblib")
    avec_nom = script.chemin_relatif_depot(dehors, "models/sans_origine/FD001__xgboost_sans_origine.joblib")
    assert avec_nom == "models/sans_origine/FD001__xgboost_sans_origine.joblib"
    sans_nom = script.chemin_relatif_depot(dehors)
    assert sans_nom == "FD001__xgboost_sans_origine.joblib"
    assert str(tmp_path) not in avec_nom + sans_nom


def test_empreintes_des_modeles_ecrits_hors_du_depot(tmp_path):
    """Les empreintes sont les SHA-256 des octets ; le chemin cite est celui du fichier VERSIONNE, relatif, sans dossier temporaire."""
    nom = "FD001__xgboost_sans_origine.joblib"
    with open(os.path.join(str(tmp_path), nom), "wb") as fichier:
        fichier.write(b"contenu de test")
    lignes = script.lignes_empreintes_modeles(["FD001"], str(tmp_path))
    assert len(lignes) == len(so.MODELES_SANS_ORIGINE)
    ecrite = lignes[0]
    assert ecrite["chemin"] == "models/sans_origine/" + nom
    assert ecrite["ecrit_dans_le_depot"] is False
    assert ecrite["sha256_ecrit"] == hashlib.sha256(b"contenu de test").hexdigest()
    assert ecrite["taille_octets"] == len(b"contenu de test")
    absente = lignes[1]  # le second modele n'a pas ete ecrit
    assert absente["sha256_ecrit"] is None
    assert absente["taille_octets"] is None
    for ligne in lignes:
        assert not os.path.isabs(ligne["chemin"])
        assert str(tmp_path) not in ligne["chemin"]


def test_section_fichiers_du_rapport_sans_chemin_absolu_ni_dossier_temporaire(tmp_path):
    """La section « Fichiers des modeles » du README cite des chemins relatifs et des SHA-256, liste `git status --porcelain` s'il y a des modifications, et ne cite aucun dossier temporaire."""
    nom = "FD001__xgboost_sans_origine.joblib"
    with open(os.path.join(str(tmp_path), nom), "wb") as fichier:
        fichier.write(b"abc")
    contexte = {"empreintes": script.lignes_empreintes_modeles(["FD001"], str(tmp_path)),
                "arbre_non_propre": [" M src/sans_origine.py", "?? scripts/nouveau.py"]}
    texte = "\n".join(script.lignes_fichiers_modeles(contexte))
    assert "models/sans_origine/" + nom in texte
    assert hashlib.sha256(b"abc").hexdigest() in texte
    assert " M src/sans_origine.py" in texte and "?? scripts/nouveau.py" in texte
    assert str(tmp_path) not in texte
    assert "/private" not in texte and "/tmp" not in texte and "/var/" not in texte and RACINE_DEPOT not in texte
    propre = "\n".join(script.lignes_fichiers_modeles({"empreintes": contexte["empreintes"], "arbre_non_propre": []}))
    assert "arbre propre" in propre


def test_le_rapport_du_script_ne_cite_aucun_chemin_absolu():
    """Le tableau du protocole et le texte du suivi court, construits sans mesure, ne contiennent ni chemin absolu ni dossier temporaire ; chaque ligne dit son etat (fait / partiel / non fait)."""
    contexte = {"test": None, "nb_essais_optuna": 0}
    lignes = script.lignes_tableau_protocole(contexte)
    texte = "\n".join(lignes)
    assert RACINE_DEPOT not in texte and "/private" not in texte and "/tmp" not in texte
    assert "Non fait dans cette exécution" in texte  # Optuna a 0 essai : le dit, sans annoncer une recherche faite
    assert "Fait (Optuna seulement)" not in texte
    for ligne in lignes[2:]:
        etat = ligne.split("|")[2]
        assert ("Fait" in etat) or ("Partiel" in etat) or ("Non fait" in etat), ligne


# --- defauts du jury : git indisponible, espace Optuna, formats, phrases du rapport, reprise ---

class FauxEssai:
    """Un faux essai Optuna qui note chaque tirage demande (nom, genre, bornes, echelle) et renvoie la borne basse."""

    def __init__(self):
        """Prepare la liste des tirages demandes."""
        self.tirages = []

    def suggest_int(self, nom, bas, haut):
        """Note un tirage entier et renvoie la borne basse."""
        self.tirages.append((nom, "int", bas, haut, False))
        return bas

    def suggest_float(self, nom, bas, haut, log=False):
        """Note un tirage flottant et renvoie la borne basse."""
        self.tirages.append((nom, "float", bas, haut, bool(log)))
        return bas


@pytest.mark.parametrize("modele", ["xgboost_sans_origine", "lightgbm_sans_origine"])
def test_suggerer_hyperparametres_suit_l_espace_ecrit_dans_la_constante(modele):
    """Les tirages d'Optuna (noms, types, bornes, echelle log, ordre) sont exactement ceux de ESPACE_OPTUNA, qui est ce que le rapport publie."""
    essai = FauxEssai()
    reglages = script.suggerer_hyperparametres(essai, modele)
    assert tuple(essai.tirages) == tuple(script.ESPACE_OPTUNA[modele])
    assert list(reglages) == [ligne[0] for ligne in script.ESPACE_OPTUNA[modele]]


def test_la_reference_du_projet_est_dans_l_espace_de_recherche():
    """Les reglages finaux du projet sont a l'interieur des bornes de l'espace (la reference fait partie de la recherche)."""
    for modele in so.MODELES_SANS_ORIGINE:
        reference = script.hyperparametres_de_reference(modele)
        for nom, genre, bas, haut, echelle_log in script.ESPACE_OPTUNA[modele]:
            assert bas <= reference[nom] <= haut, (modele, nom, reference[nom])


def test_lire_git_renvoie_none_si_git_echoue(monkeypatch):
    """Git absent ou en erreur donne None (pas ""), et l'arbre est alors « inconnu », pas « propre »."""
    def git_absent(*arguments, **options):
        """Simule git introuvable."""
        raise FileNotFoundError("git")

    class Resultat:
        """Un resultat de sous-processus en erreur."""
        returncode = 128
        stdout = ""

    def git_en_erreur(*arguments, **options):
        """Simule git qui repond « pas un depot »."""
        return Resultat()

    monkeypatch.setattr(script.subprocess, "run", git_absent)
    assert script.lire_git(["status"]) is None
    assert script.lister_arbre_non_propre() is None
    monkeypatch.setattr(script.subprocess, "run", git_en_erreur)
    assert script.lire_git(["rev-parse", "HEAD"]) is None
    assert script.lister_arbre_non_propre() is None


def test_rapport_dit_etat_git_inconnu_et_non_arbre_propre(tmp_path):
    """Sans reponse de git, la section « Fichiers des modeles » ne dit pas « arbre propre »."""
    contexte = {"empreintes": script.lignes_empreintes_modeles(["FD001"], str(tmp_path)), "arbre_non_propre": None}
    texte = "\n".join(script.lignes_fichiers_modeles(contexte))
    assert "inconnu" in texte
    assert "arbre propre" not in texte


def test_formats_a_virgule_francaise():
    """Gains signes et p-valeurs s'ecrivent avec une virgule decimale, jamais un point."""
    assert script.virgule_signee(0.3834, 3) == "+0,383"
    assert script.virgule_signee(-1.2, 2) == "-1,20"
    assert script.texte_p_valeur(0.04192) == "0,0419"
    assert script.texte_p_valeur(1.0076e-6) == "1,01e-06"
    assert "." not in script.texte_p_valeur(0.5)


def etat_construit(fenetre, hyperparametres, rappel_complet, nb_vols_min):
    """
    Un etat de sous-jeu minimal pour les phrases du rapport (fenetre, reglages adoptes, une ligne de suivi court XGBoost).

    Parameters
    ----------
    fenetre : int
        W.
    hyperparametres : dict
        modele -> reglages adoptes (vide si aucun).
    rappel_complet : float
        Rappel de la fenetre complete a la plus grande taille testee.
    nb_vols_min : int
        L minimal mesure.

    Returns
    -------
    dict
        L'etat construit.
    """
    lignes = []
    for nb_vols, rappel in [(10, 0.2), (60, rappel_complet)]:
        lignes.append({"modele": "xgboost_sans_origine", "nb_vols": nb_vols, "rappel": rappel, "rappel_complet": rappel_complet})
    return {"fenetre": fenetre, "hyperparametres": hyperparametres, "suivi_court": {"lignes": lignes, "nb_vols_min": nb_vols_min}}


def test_phrase_des_reglages_utilises_vient_des_etats():
    """Aucun reglage adopte : reglages finaux du projet ; tous adoptes : Optuna ; un sur deux : le dit. Jamais « reglages finaux » pour des modeles Optuna."""
    aucun = {"FD001": etat_construit(30, {}, 0.88, 44)}
    tous = {"FD001": etat_construit(30, {"xgboost_sans_origine": {"max_depth": 5}, "lightgbm_sans_origine": {"num_leaves": 9}}, 0.88, 44)}
    un = {"FD001": etat_construit(30, {"xgboost_sans_origine": {"max_depth": 5}}, 0.88, 44)}
    assert "aucun réglage Optuna adopté" in script.phrase_reglages_utilises(aucun, ["FD001"])
    phrase_tous = script.phrase_reglages_utilises(tous, ["FD001"])
    assert "adoptés par la recherche Optuna pour les 2 modèles" in phrase_tous
    assert "aucun réglage Optuna adopté" not in phrase_tous
    assert "1 modèles sur 2" in script.phrase_reglages_utilises(un, ["FD001"])


def test_phrase_du_plancher_de_rappel_dit_s_il_est_actif_ou_non():
    """Rappel complet 0,88 : le plafond 0,95 n'est actif pour aucun sous-jeu ; rappel complet 0,99 : actif. La phrase est calculee, pas ecrite en dur."""
    inactif = {"FD001": etat_construit(30, {}, 0.88, 44)}
    actif = {"FD001": etat_construit(30, {}, 0.99, 44)}
    phrase_inactive = script.phrase_plancher_rappel(inactif, ["FD001"])
    assert "N'EST ACTIF POUR AUCUN" in phrase_inactive
    assert "86,0 %" in phrase_inactive  # 0,88 - 0,02
    phrase_active = script.phrase_plancher_rappel(actif, ["FD001"])
    assert "est actif" in phrase_active and "N'EST ACTIF" not in phrase_active
    assert "95,0 %" in phrase_active


def test_portee_de_la_regle_du_suivi_court_est_ecrite():
    """Le README dit que la regle est satisfaite par construction des W + 4 vols et que « fiable » ne veut pas dire rappel du protocole atteint."""
    etats = {"FD001": etat_construit(50, {}, 0.88, 54)}
    texte = "\n".join(script.lignes_portee_suivi_court(etats, ["FD001"]))
    assert "PAR CONSTRUCTION" in texte
    assert "W + 4 = 54" in texte
    assert "pas « rappel du protocole atteint »" in texte


def ligne_de_test(sous_jeu, k, modele, rmse, rmse_k0, famille="sans_origine"):
    """Une ligne de test_resume construite (cles lues par les phrases du rapport)."""
    return {"sous_jeu": sous_jeu, "k": k, "modele": modele, "famille": famille, "rmse": rmse, "rmse_k0_memes_moteurs": rmse_k0}


def test_ecart_max_par_k_ignore_k0_et_les_modeles_actuels():
    """L'ecart maximal par K est calcule sur la famille sans origine seulement, hors K = 0, avec l'endroit ou il se produit."""
    resume = [
        ligne_de_test("FD001", 0, "xgboost_sans_origine", 13.0, 13.0),
        ligne_de_test("FD001", 100, "xgboost_sans_origine", 14.5, 12.5),
        ligne_de_test("FD002", 100, "lightgbm_sans_origine", 20.0, 19.0),
        ligne_de_test("FD001", 100, "xgboost_phase3", 99.0, 1.0, famille="actuel"),
        ligne_de_test("FD001", 10, "xgboost_sans_origine", 13.1, 13.0),
    ]
    ecarts = script.ecart_max_sans_origine_par_k(resume)
    assert sorted(ecarts) == [10, 100]
    assert ecarts[100]["ecart"] == pytest.approx(2.0)
    assert ecarts[100]["sous_jeu"] == "FD001"
    assert ecarts[10]["ecart"] == pytest.approx(0.1)


def test_moteurs_sous_w_plus_4_cas_construit():
    """Un moteur dont le suivi observe est inferieur a W + 4 est compte ; W + 4 pile ne l'est pas ; seul le premier modele est lu (un moteur = une fois)."""
    lignes = []
    for modele in so.MODELES_SANS_ORIGINE:
        for moteur, cycles in [(1, 53), (2, 54), (3, 120)]:
            lignes.append({"sous_jeu": "FD001", "k": 0, "moteur": moteur, "nb_cycles_observes": cycles, "modele": modele})
    test = {"brut": [pd.DataFrame(lignes)]}
    comptes = script.moteurs_sous_w_plus_4(test, {"FD001": {"fenetre": 50}}, ["FD001"])
    assert comptes[("FD001", 0)] == (1, 3)
    assert comptes[("FD001", 10)] == (0, 0)


def test_paragraphe_de_robustesse_au_suivi_tardif_cite_l_ancien_ecart_et_la_decision():
    """Le paragraphe des limites chiffre l'ecart maximal mesure, le compare a l'ancien (W = 30) et pose la decision d'equipe."""
    resume = [ligne_de_test("FD001", 100, "xgboost_sans_origine", 14.5, 12.5), ligne_de_test("FD001", 10, "xgboost_sans_origine", 13.1, 13.0)]
    brut = pd.DataFrame([{"sous_jeu": "FD001", "k": 0, "moteur": 1, "nb_cycles_observes": 40, "modele": "xgboost_sans_origine"}])
    contexte = {"test": {"resume": resume, "brut": [brut]}, "etats": {"FD001": {"fenetre": 50}}, "sous_jeux": ["FD001"]}
    texte = "\n".join(script.lignes_robustesse_suivi_tardif(contexte))
    assert "2,000" in texte and "K = 100" in texte
    assert script.virgule(script.ECART_MAX_ANCIEN_W30, 3) in texte
    assert "Décision d'équipe" in texte
    assert "FD001 (K = 0 : 1/1" in texte
    assert script.lignes_robustesse_suivi_tardif({"test": None}) == []


def test_fichier_d_etats_ancien_et_nouveau_format(tmp_path):
    """L'ancien format (etats seuls) donne une provenance None ; le nouveau rend etats et provenance."""
    import pickle
    ancien = os.path.join(str(tmp_path), "ancien.pkl")
    nouveau = os.path.join(str(tmp_path), "nouveau.pkl")
    etats = {"FD001": {"fenetre": 30}}
    with open(ancien, "wb") as fichier:
        pickle.dump(etats, fichier)
    with open(nouveau, "wb") as fichier:
        pickle.dump({"etats": etats, "provenance": {"empreinte_code": {"script": "a", "src": "b"}}}, fichier)
    assert script.lire_fichier_etats(ancien) == (etats, None)
    lus, provenance = script.lire_fichier_etats(nouveau)
    assert lus == etats and provenance["empreinte_code"]["src"] == "b"
    contexte = {"provenance_etats": None, "empreinte_code": {"script": "s", "src": "r"}}
    assert "non enregistrée" in script.phrase_provenance_etats(contexte)
    contexte["provenance_etats"] = provenance
    assert "DIFFÉRENT" in script.phrase_provenance_etats(contexte)


def test_reprise_refuse_des_modeles_qui_ne_correspondent_pas_aux_etats(modeles_temporaires, monkeypatch):
    """Les artefacts du fixture (W = 10, trois familles, petites configurations) concordent avec des etats identiques et sont refuses si W, familles ou reglages different."""
    dossier = modeles_temporaires["dossier"]
    familles = ["moyenne", "ecart_type", "pente"]
    # les artefacts du fixture ont ete entraines avec les petites configurations : ce sont les « reglages du projet » de ce test
    petites = {}
    for cle in so.CONFIGS_SANS_ORIGINE:
        petites[cle] = petite_configuration(so.CONFIGS_SANS_ORIGINE[cle])
    monkeypatch.setattr(so, "CONFIGS_SANS_ORIGINE", petites)
    bons = {"FD001": {"fenetre": 10, "familles": familles, "hyperparametres": {}}}
    assert script.verifier_modeles_contre_etats(bons, ["FD001"], dossier) == []
    mauvaise_fenetre = {"FD001": {"fenetre": 30, "familles": familles, "hyperparametres": {}}}
    assert any("W" in ecart for ecart in script.verifier_modeles_contre_etats(mauvaise_fenetre, ["FD001"], dossier))
    mauvaises_familles = {"FD001": {"fenetre": 10, "familles": ["moyenne"], "hyperparametres": {}}}
    assert any("familles" in ecart for ecart in script.verifier_modeles_contre_etats(mauvaises_familles, ["FD001"], dossier))
    mauvais_reglage = {"FD001": {"fenetre": 10, "familles": familles, "hyperparametres": {"xgboost_sans_origine": {"max_depth": 99}}}}
    assert any("max_depth" in ecart for ecart in script.verifier_modeles_contre_etats(mauvais_reglage, ["FD001"], dossier))


def test_reprise_avec_une_recherche_optuna_non_adoptee_ne_plante_pas(modeles_temporaires, monkeypatch):
    """Recherche lancee mais non adoptee : les etats portent None ; la verification compare aux reglages du projet (aucune TypeError) et signale un ecart."""
    dossier = modeles_temporaires["dossier"]
    familles = ["moyenne", "ecart_type", "pente"]
    originaux = so.CONFIGS_SANS_ORIGINE
    petites = {}
    for cle in originaux:
        petites[cle] = petite_configuration(originaux[cle])
    non_adoptes = {"xgboost_sans_origine": None, "lightgbm_sans_origine": None}
    etats = {"FD001": {"fenetre": 10, "familles": familles, "hyperparametres": non_adoptes}}
    # artefacts entraines avec les reglages du projet (ici les petites configurations) : aucun ecart
    monkeypatch.setattr(so, "CONFIGS_SANS_ORIGINE", petites)
    assert script.verifier_modeles_contre_etats(etats, ["FD001"], dossier) == []
    # reglages du projet differents de ceux des artefacts : l'ecart est signale, et non sauté
    monkeypatch.setattr(so, "CONFIGS_SANS_ORIGINE", originaux)
    ecarts = script.verifier_modeles_contre_etats(etats, ["FD001"], dossier)
    assert len(ecarts) > 0
    assert any("n_estimators" in ecart for ecart in ecarts)


def test_reprise_refuse_un_fichier_d_etats_sans_les_mesures_recentes(monkeypatch, tmp_path, capsys):
    """Un fichier d'etats sans importance, courbes, classifieur ou courbe d'apprentissage LightGBM est refuse (code 2) avec la liste des cles manquantes."""
    etats = {}
    for sous_jeu in ["FD001", "FD002", "FD003", "FD004"]:
        etats[sous_jeu] = {"suivi_court": {"nb_vols_min": so.NB_VOLS_MIN_FIABLE}}
    monkeypatch.setattr(script, "lire_fichier_etats", lambda chemin: (etats, None))
    code = script.main(["--reprendre-etats", "etats_factices.pkl", "--dossier-sortie", str(tmp_path), "--dossier-modeles", str(tmp_path)])
    assert code == 2
    sortie = capsys.readouterr().out
    assert "manquent dans le fichier d'etats" in sortie
    assert "FD001:importance" in sortie and "FD004:courbe_apprentissage_lightgbm" in sortie


def test_la_raison_de_fiabilite_ne_cite_aucun_chemin_du_depot():
    """La raison renvoyee au client (fiable ou non) ne cite pas de dossier du depot."""
    for nb in (3, so.NB_VOLS_MIN_FIABLE, 200):
        raison = so.evaluer_fiabilite(nb)["raison"]
        assert "docs/" not in raison and "/" not in raison



def test_la_constante_est_comparee_a_la_mesure_avant_toute_lecture_du_test(monkeypatch, tmp_path, capsys):
    """Si NB_VOLS_MIN_FIABLE ne redonne pas la mesure de validation croisee, le script s'arrete (code 2) AVANT la verification du choix et le test officiel."""
    etats = {}
    for sous_jeu in ["FD001", "FD002", "FD003", "FD004"]:
        # les quatre mesures exigees en reprise sont presentes (valeurs vides) : le refus ne peut venir que de la constante
        etats[sous_jeu] = {"suivi_court": {"nb_vols_min": so.NB_VOLS_MIN_FIABLE + 10}, "importance": [], "courbes_reglages": [],
                           "classifieur": {}, "courbe_apprentissage_lightgbm": []}
    appels = []

    def interdit(*arguments, **options):
        """Enregistre l'appel : ne doit jamais arriver."""
        appels.append("appele")
        raise AssertionError("etape D ou E lancee malgre la discordance")

    monkeypatch.setattr(script, "lire_fichier_etats", lambda chemin: (etats, None))
    monkeypatch.setattr(script, "verifier_modeles_contre_etats", lambda *arguments: [])
    monkeypatch.setattr(script, "etape_verification_choix", interdit)
    monkeypatch.setattr(script, "etape_test", interdit)
    code = script.main(["--reprendre-etats", "etats_factices.pkl", "--dossier-sortie", str(tmp_path), "--dossier-modeles", str(tmp_path)])
    assert code == 2
    assert appels == []
    # le code 2 vient bien de la comparaison de la constante (et non du controle des mesures manquantes)
    sortie = capsys.readouterr().out
    assert "ne redonne pas la mesure" in sortie
    assert "manquent dans le fichier d'etats" not in sortie


def test_le_nom_dit_si_les_reglages_viennent_d_optuna():
    """Des reglages adoptes changent le nom de la configuration ; sans eux, le nom du projet reste."""
    # sans reglages adoptes : le nom des reglages finaux du projet
    config_projet = so.configuration_sans_origine("xgboost_sans_origine")
    assert "reglages finaux" in config_projet["nom"]
    # avec des reglages adoptes : le nom ne doit plus pretendre que ce sont les reglages finaux
    config_optuna = so.configuration_sans_origine("xgboost_sans_origine", {"max_depth": 3})
    assert "Optuna" in config_optuna["nom"]
    assert "reglages finaux" not in config_optuna["nom"]
    # la configuration d'origine n'est pas modifiee par l'appel precedent
    assert "reglages finaux" in so.configuration_sans_origine("xgboost_sans_origine")["nom"]


# ---------------------------------------------------------------------------------------------------
# Protocole §4 (classifieur dedie), §5 (courbes sur les reglages), §7 (importance), §9 (figures)
# ---------------------------------------------------------------------------------------------------

def donnees_synthetiques(nb_moteurs=30, graine=0):
    """
    Un petit jeu synthetique : la variable "a" suit la RUL, "b" et "c" sont du bruit.

    Parameters
    ----------
    nb_moteurs : int, optionnel
        Nombre de moteurs.
    graine : int, optionnel
        Graine du tirage.

    Returns
    -------
    (pandas.DataFrame, pandas.Series, pandas.Series)
        Les variables a, b, c, la RUL de chaque ligne et le numero de moteur de chaque ligne.
    """
    generateur = np.random.default_rng(graine)
    lignes_a = []
    lignes_b = []
    lignes_c = []
    ruls = []
    moteurs = []
    for moteur in range(nb_moteurs):
        longueur = int(generateur.integers(25, 45))
        for cycle in range(longueur):
            rul = float(longueur - 1 - cycle)
            lignes_a.append(rul + generateur.normal(scale=2.0))
            lignes_b.append(float(generateur.normal()))
            lignes_c.append(float(generateur.normal()))
            ruls.append(rul)
            moteurs.append(moteur)
    X = pd.DataFrame({"a": lignes_a, "b": lignes_b, "c": lignes_c})
    return X, pd.Series(ruls), pd.Series(moteurs)


def test_arbres_tronques_egaux_a_un_entrainement_plus_court():
    """Les n premiers arbres d'un XGBoost de N arbres redonnent un XGBoost entraine a n arbres (base des courbes sur n_estimators)."""
    from xgboost import XGBRegressor
    X, y, _ = donnees_synthetiques()
    reglages = {"max_depth": 3, "learning_rate": 0.1, "subsample": 0.7, "colsample_bytree": 0.7, "random_state": 42, "n_jobs": 1}
    long = XGBRegressor(n_estimators=40, **reglages).fit(X, y)
    court = XGBRegressor(n_estimators=15, **reglages).fit(X, y)
    assert np.allclose(long.predict(X, iteration_range=(0, 15)), court.predict(X), atol=1e-4)


def test_courbes_de_validation_sur_les_reglages(monkeypatch):
    """Une ligne par profondeur et par nombre d'arbres, la valeur adoptee est marquee, les plis sont les memes (5 valeurs par colonne)."""
    monkeypatch.setattr(script, "REGLAGES_COURBES_VALIDATION", {"max_depth": (2, 4), "n_estimators": (10, 20)})
    X, y, groupes = donnees_synthetiques()
    plis = script.calculer_plis(X, y, groupes, n_splits=5, random_state=42)
    lignes = script.etape_courbes_validation_reglages("FD001", X, y, groupes, plis, {"max_depth": 4, "n_estimators": 20, "learning_rate": 0.2})
    assert [(ligne["reglage"], ligne["valeur"]) for ligne in lignes] == [("max_depth", 2), ("max_depth", 4), ("n_estimators", 10), ("n_estimators", 20)]
    assert [ligne["valeur_adoptee"] for ligne in lignes] == [False, True, False, True]
    for ligne in lignes:
        assert np.isfinite(ligne["rmse_entrainement_moyen"]) and np.isfinite(ligne["rmse_validation_moyen"])
        assert ligne["rmse_validation_pli4"] > 0.0 and "rmse_validation_pli5" not in ligne
    # la profondeur 4 et 20 arbres des reglages adoptes se retrouvent a l'identique dans les deux courbes
    assert lignes[1]["rmse_validation_moyen"] == pytest.approx(lignes[3]["rmse_validation_moyen"], abs=1e-4)


def test_seuil_du_classifieur_respecte_le_rappel_minimal_et_les_metriques_sont_coherentes():
    """Le seuil de probabilite donne un rappel >= 0,95 en validation ; les metriques au seuil recoupent la definition, l'AUC est celle de scikit-learn."""
    from sklearn.metrics import roc_auc_score
    generateur = np.random.default_rng(1)
    vrais = np.concatenate([np.arange(0.0, 30.0), 30.0 + 90.0 * generateur.random(300)])
    probabilites = np.clip(0.8 - vrais / 100.0 + 0.2 * generateur.normal(size=len(vrais)), 0.0, 1.0)
    choix = script.choisir_seuil_classifieur(vrais, probabilites, 30)
    assert choix["rappel_validation"] >= script.so.RAPPEL_MIN_PROTOCOLE
    fiche = script.metriques_du_classifieur(vrais, probabilites, 30, choix["seuil_probabilite"])
    etiquettes = (vrais <= 30).astype(int)
    alertes = (probabilites >= choix["seuil_probabilite"]).astype(int)
    assert fiche["vp"] == int(np.sum((etiquettes == 1) & (alertes == 1)))
    assert fiche["fn"] == int(np.sum((etiquettes == 1) & (alertes == 0)))
    assert fiche["vn"] + fiche["fp"] + fiche["fn"] + fiche["vp"] == len(vrais)
    assert fiche["rappel"] == pytest.approx(choix["rappel_validation"], abs=1e-12)
    assert fiche["precision"] == pytest.approx(choix["precision_validation"], abs=1e-12)
    assert fiche["auc_roc"] == pytest.approx(roc_auc_score(etiquettes, probabilites), abs=1e-12)
    assert "seuil_alerte" not in fiche and fiche["proportion_positifs"] == pytest.approx(np.mean(etiquettes))


def test_classifieur_dedie_en_validation_croisee_par_moteur(monkeypatch):
    """Probabilites hors pli complètes entre 0 et 1, un classifieur final par horizon, deux lignes de comparaison par horizon, aucun moteur des deux cotes (assert interne)."""
    monkeypatch.setattr(script, "HORIZONS_CLASSIFICATION", (5, 10))
    reglages = dict(script.REGLAGES_CLASSIFIEUR)
    reglages["n_estimators"] = 20
    monkeypatch.setattr(script, "REGLAGES_CLASSIFIEUR", reglages)
    X, y, groupes = donnees_synthetiques()
    oof = np.clip(np.asarray(y) + np.random.default_rng(2).normal(scale=4.0, size=len(y)), 0.0, None)
    resultat = script.etape_classifieur_sans_origine("FD001", X, y, groupes, oof)
    assert sorted(resultat["probabilites_oof"]) == [5, 10]
    for horizon in (5, 10):
        probabilites = resultat["probabilites_oof"][horizon]
        assert len(probabilites) == len(y) and probabilites.min() >= 0.0 and probabilites.max() <= 1.0
        assert hasattr(resultat["classifieurs"][horizon], "predict_proba")
    assert [ligne["methode"] for ligne in resultat["comparaison"]] == ["regression_seuil_choisi", "classifieur_dedie"] * 2
    # un variable informative bat le hasard
    assert resultat["lignes"][0]["auc_roc"] > 0.9


def test_gain_natif_et_permutation_designent_la_variable_informative():
    """Part du gain somme a 1 ; la variable "a" est en tete par le gain et par la permutation hors pli (XGBoost) ; LightGBM aussi par le gain."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor
    X, y, groupes = donnees_synthetiques()
    plis = script.calculer_plis(X, y, groupes, n_splits=5, random_state=42)
    fabrique = lambda: XGBRegressor(n_estimators=30, max_depth=3, learning_rate=0.2, random_state=42, n_jobs=1)  # noqa: E731
    suivi = script.ajuster_par_pli(fabrique, X, y, groupes, plis, garder_modeles=True)
    permutation = script.importance_par_permutation("FD001", "xgboost_sans_origine", X, y, suivi["modeles"], plis)
    final = fabrique().fit(X, y)
    gain_xgb = script.lignes_gain_natif("FD001", "xgboost_sans_origine", final, list(X.columns))
    gain_lgb = script.lignes_gain_natif("FD001", "lightgbm_sans_origine", LGBMRegressor(n_estimators=30, verbose=-1, n_jobs=1).fit(X, y), list(X.columns))
    for gains in (gain_xgb, gain_lgb):
        assert sum(ligne["part_gain"] for ligne in gains) == pytest.approx(1.0, abs=1e-9)
        assert [ligne["variable"] for ligne in gains if ligne["rang_gain"] == 1] == ["a"]
    assert [ligne["variable"] for ligne in permutation if ligne["rang_permutation"] == 1] == ["a"]
    fusion = script.fusionner_importances(gain_xgb + gain_lgb, permutation)
    assert len(fusion) == 6
    for ligne in fusion:
        if ligne["modele"] == "lightgbm_sans_origine":
            assert np.isnan(ligne["hausse_rmse_permutation"])  # permutation non faite pour LightGBM
        elif ligne["variable"] == "a":
            assert ligne["hausse_rmse_permutation"] > 1.0


def test_variables_du_dernier_cycle_redonnent_la_prediction_du_produit(modeles_temporaires):
    """Les variables du dernier cycle donnees au classifieur sont celles dont se sert `predire_sans_origine` (meme prediction du XGBoost)."""
    modeles = modeles_temporaires["modeles"]
    mesures = modeles_temporaires["mesures"]
    variables = script.variables_du_dernier_cycle([mesures, mesures.iloc[:60]], modeles)
    entree = modeles["modeles"]["xgboost_sans_origine"]
    assert list(variables.columns) == list(entree["feature_cols"]) and len(variables) == 2
    for position, extrait in enumerate([mesures, mesures.iloc[:60]]):
        produit = so.predire_sans_origine(extrait, "FD001", modeles)["predictions"]["xgboost_sans_origine"]
        direct = float(max(entree["objet"].predict(variables.iloc[[position]])[0], 0.0))
        assert produit == pytest.approx(direct, abs=TOLERANCE)


@pytest.fixture(scope="module")
def sortie_synthetique():
    """
    Etats et test synthetiques (deux sous-jeux) construits avec les VRAIES fonctions d'etape, sur de petits reglages, pour les figures et le rapport.

    Returns
    -------
    dict
        "etats", "test", "contexte" (de quoi appeler `ecrire_figures` et les sections du README).
    """
    from sklearn.metrics import roc_auc_score  # noqa: F401 (verifie la presence de scikit-learn pour les courbes)
    anciennes = (script.HORIZONS_CLASSIFICATION, script.REGLAGES_CLASSIFIEUR, script.REGLAGES_COURBES_VALIDATION, script.HORIZON_FIGURES)
    reglages = dict(script.REGLAGES_CLASSIFIEUR)
    reglages["n_estimators"] = 15
    script.HORIZONS_CLASSIFICATION = (5, 10, 20)
    script.REGLAGES_CLASSIFIEUR = reglages
    script.REGLAGES_COURBES_VALIDATION = {"max_depth": (2, 4), "n_estimators": (10, 20)}
    script.HORIZON_FIGURES = 10
    try:
        etats = {}
        test = {"classification": [], "classifieur": [], "comparaison_classification": [], "scores": {}}
        comparaison = []
        petits = {"max_depth": 3, "n_estimators": 20, "learning_rate": 0.2}
        for numero, sous_jeu in enumerate(["FD001", "FD002"]):
            X, y, groupes = donnees_synthetiques(graine=numero)
            plis = script.calculer_plis(X, y, groupes, n_splits=5, random_state=42)
            fabrique = script.construire_fabrique_depuis_config(so.configuration_sans_origine("xgboost_sans_origine", petits))
            suivi = script.ajuster_par_pli(fabrique, X, y, groupes, plis, borner_a_zero=True, garder_modeles=True)
            oof = suivi["predictions_oof"]
            diagnostic = []
            for pli in range(5):
                diagnostic.append({"modele": "xgboost_sans_origine", "rmse_entrainement": suivi["rmse_entrainement"][pli],
                                   "rmse_validation": suivi["rmse_validation"][pli]})
            courbe_validation = []
            for fenetre in (10, 20):
                courbe_validation.append({"fenetre": fenetre, "rmse_entrainement_moyen": 3.0 - fenetre / 20.0, "rmse_validation_moyen": 9.0 - fenetre / 10.0,
                                          "rmse_validation_ecart_type": 0.5, "nb_variables": 3, "rapport_validation_sur_entrainement": 2.0})
            classification = []
            for horizon in (5, 10, 20):
                fiche = script.metriques_classification_alerte(y, oof, horizon=horizon)
                fiche["sous_jeu"] = sous_jeu
                fiche["modele"] = "xgboost_sans_origine"
                classification.append(fiche)
            classifieur = script.etape_classifieur_sans_origine(sous_jeu, X, y, groupes, oof)
            importance = script.fusionner_importances(
                script.lignes_gain_natif(sous_jeu, "xgboost_sans_origine", fabrique().fit(X, y), list(X.columns)),
                script.importance_par_permutation(sous_jeu, "xgboost_sans_origine", X, y, suivi["modeles"], plis))
            courbe_apprentissage = script.etape_courbe_apprentissage_sans_origine(sous_jeu, "xgboost_sans_origine", X, y, groupes, plis, petits)
            etats[sous_jeu] = {
                "y": np.asarray(y, dtype=float), "oof": {"xgboost_sans_origine": oof}, "diagnostic_par_pli": diagnostic,
                "courbe_validation": courbe_validation,
                "courbes_reglages": script.etape_courbes_validation_reglages(sous_jeu, X, y, groupes, plis, petits),
                "courbe_apprentissage": courbe_apprentissage, "courbe_apprentissage_lightgbm": courbe_apprentissage,
                "classification": classification, "classifieur": classifieur, "importance": importance,
                "cv": [{"modele": "xgboost_sans_origine", "mape_cv_moyenne": 12.5}],
            }
            comparaison = comparaison + classifieur["comparaison"]
            # un « test » synthetique : 30 moteurs, une ligne chacun
            generateur = np.random.default_rng(10 + numero)
            vrais_test = generateur.uniform(0.0, 60.0, size=30)
            predits_test = np.clip(vrais_test + generateur.normal(scale=5.0, size=30), 0.0, None)
            variables_test = pd.DataFrame({"a": vrais_test + generateur.normal(scale=2.0, size=30), "b": generateur.normal(size=30), "c": generateur.normal(size=30)})
            mesure = script.evaluer_classifieur_au_test(sous_jeu, classifieur, variables_test, vrais_test, predits_test)
            test["classifieur"] = test["classifieur"] + mesure["lignes"]
            test["comparaison_classification"] = test["comparaison_classification"] + mesure["comparaison"]
            for horizon in (5, 10, 20):
                fiche = script.metriques_classification_alerte(vrais_test, predits_test, horizon=horizon)
                fiche["sous_jeu"] = sous_jeu
                fiche["modele"] = "xgboost_sans_origine"
                test["classification"].append(fiche)
            test["scores"][sous_jeu] = {"vrais": vrais_test, "predits": predits_test, "probabilites": mesure["probabilites"]}
        comparaison = comparaison + test["comparaison_classification"]
        contexte = {"etats": etats, "sous_jeux": ["FD001", "FD002"], "test": test, "comparaison_classification": comparaison}
        yield {"etats": etats, "test": test, "contexte": contexte}
    finally:
        (script.HORIZONS_CLASSIFICATION, script.REGLAGES_CLASSIFIEUR, script.REGLAGES_COURBES_VALIDATION, script.HORIZON_FIGURES) = anciennes


def test_les_sept_figures_sont_ecrites_et_identiques_d_une_execution_a_l_autre(sortie_synthetique, tmp_path):
    """Sept PNG non vides ; une seconde ecriture donne les memes octets (pas de date dans l'image) ; sans test, les panneaux de test sont omis sans erreur."""
    etats, test = sortie_synthetique["etats"], sortie_synthetique["test"]
    premier = str(tmp_path / "un")
    second = str(tmp_path / "deux")
    noms = script.ecrire_figures(etats, test, ["FD001", "FD002"], premier)
    assert sorted(noms) == sorted([nom for nom, _ in script.DESCRIPTION_FIGURES])
    assert script.ecrire_figures(etats, test, ["FD001", "FD002"], second) == noms
    for nom in noms:
        octets = open(os.path.join(premier, nom), "rb").read()
        assert len(octets) > 5000 and octets[:4] == b"\x89PNG"
        assert octets == open(os.path.join(second, nom), "rb").read(), nom
    sans_test = script.ecrire_figures(etats, None, ["FD001"], str(tmp_path / "sans_test"))
    assert len(sans_test) == 7


def test_les_sections_du_rapport_se_construisent_sans_chemin_absolu(sortie_synthetique):
    """Classifieur, courbes sur les reglages, importance, figures, metriques gardees ou ecartees : du texte, des chiffres, aucun chemin absolu."""
    contexte = dict(sortie_synthetique["contexte"])
    contexte["figures"] = [nom for nom, _ in script.DESCRIPTION_FIGURES]
    contexte["figures_dans_le_depot"] = False
    texte = "\n".join(script.lignes_classification_methodes(contexte) + script.lignes_courbes_reglages(contexte) + script.lignes_importance(contexte)
                      + script.lignes_figures(contexte) + script.lignes_metriques_gardees_ou_ecartees(contexte))
    for attendu in ["Méthode 1 contre méthode 2", "Courbes de validation selon la complexité", "Importance des variables", "Figures (protocole §9)",
                    "Métriques gardées ou écartées", "MAPE | **Écartée**", "FD001 12,5", "HORS du dépôt"]:
        assert attendu in texte, attendu
    assert RACINE_DEPOT not in texte and "/private" not in texte and "/tmp" not in texte
    assert "](../../figures/sans_origine/" not in texte  # dossier de travail : aucun lien vers le depot


def test_le_tableau_du_protocole_dit_si_les_figures_sont_faites():
    """Avec des figures le tableau dit « Fait » pour §9 ; sans figures il dit « Non fait dans cette exécution »."""
    sans = "\n".join(script.lignes_tableau_protocole({"test": None, "nb_essais_optuna": 0}))
    avec = "\n".join(script.lignes_tableau_protocole({"test": None, "nb_essais_optuna": 0, "figures": ["a.png"]}))
    assert "§9 Figures (prédite contre vraie, résidus, ROC, matrice de confusion) | **Non fait dans cette exécution**" in sans
    assert "Sept figures" in avec and "Sept figures" not in sans
    # sans test lu, la ligne §9 ne pretend pas que le test est lu a K = 0
    assert "test non lu dans cette exécution" in avec
    assert "le test est lu à K = 0" not in avec
    # avec un test lu, le texte d'origine est conserve
    avec_test = "\n".join(script.lignes_tableau_protocole({"test": {"resume": []}, "nb_essais_optuna": 0, "figures": ["a.png"]}))
    assert "le test est lu à K = 0" in avec_test


def test_les_descriptions_des_figures_sans_test_ne_parlent_pas_du_test():
    """Sans test lu, aucune description de figure ne mentionne le panneau de test."""
    for nom, description in script.DESCRIPTION_FIGURES:
        texte = script.description_figure_sans_test(description)
        assert "test" not in texte, nom
