"""
Tests de la reference de reproduction PAR PLATEFORME de XGBoost final (scripts/generer_predictions_arbres.py).
Lancement, depuis la racine du depot : python -m pytest -p no:cacheprovider -q tests/test_reference_plateforme.py

Decision : docs/decisions/0011-reference-xgboost-par-plateforme.md (statut « Proposee »). Le controle de reproduction
sert a detecter une REGRESSION DU CODE, pas a mesurer la variance du modele d'une machine a l'autre.

Ces tests n'ont besoin d'AUCUN artefact (ni modele, ni predictions, ni sorties) : ils simulent la plateforme et les
metriques, donc ils tournent aussi sur le runner Linux de l'integration continue.

(a) plateforme connue : la reference de cette plateforme est choisie, et le controle est serre ;
(b) plateforme inconnue : ni erreur, ni controle ; un message clair, et une mention ecrite pour le JSON des metadonnees ;
(c) ecart d'arrondi accepte, ecart plus grand refuse (RMSE, score NASA, surestimes) : c'est une regression ;
(d) modele sans reference par plateforme : egalite stricte comme avant, et une ligne suffit pour lui en donner une.
"""

import copy
import json
import os
import sys

import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)
sys.path.insert(0, os.path.join(RACINE_DEPOT, "scripts"))

# src.* importe xgboost AVANT torch (ordre voulu du projet) : le script de generation passe par la meme chaine
import generer_predictions_arbres as gpa  # noqa: E402
from src.contrat_predictions import valider_metadonnees  # noqa: E402

MAC = ("Darwin", "arm64")
LINUX = ("Linux", "x86_64")
WINDOWS = ("Windows", "AMD64")
CLE_XGBOOST = ("xgboost_phase3", gpa.JEU_CANDIDAT)


def metriques_de(reference, ecart_rmse=0.0, ecart_nasa=0.0, ecart_surestimes=0):
    """
    Fabrique des metriques de test a partir d'une reference, decalees d'un ecart choisi.

    Parameters
    ----------
    reference : dict
        Une reference ("rmse", "score_nasa", "nb_surestimes").
    ecart_rmse, ecart_nasa : float, optionnel
        Ecart ajoute au RMSE et au score NASA.
    ecart_surestimes : int, optionnel
        Ecart ajoute au nombre de surestimes.

    Returns
    -------
    dict
        Les trois metriques lues par `controler_reproduction`.
    """
    metriques = {}
    metriques["rmse"] = reference["rmse"] + ecart_rmse
    metriques["score_nasa"] = reference["score_nasa"] + ecart_nasa
    metriques["nb_surestimes"] = reference["nb_surestimes"] + ecart_surestimes
    return metriques


def controler_xgboost(metriques, plateforme):
    """
    Lance le controle de XGBoost final de FD001 avec les vraies references, sur une plateforme simulee.

    Parameters
    ----------
    metriques : dict
        Les metriques de test a controler.
    plateforme : tuple (str, str)
        La plateforme simulee.

    Returns
    -------
    dict
        Le resultat de `controler_reproduction`.
    """
    return gpa.controler_reproduction(
        "xgboost_phase3", gpa.JEU_CANDIDAT, metriques, plateforme=plateforme, attendus=gpa.ATTENDU_FD001_FINAL,
        references_plateforme=gpa.REFERENCES_FD001_FINAL_PAR_PLATEFORME,
    )


def test_plateforme_courante_lit_platform(monkeypatch):
    """La plateforme est le couple (platform.system(), platform.machine()), ici simule."""
    monkeypatch.setattr(gpa.platform, "system", lambda: "Linux")
    monkeypatch.setattr(gpa.platform, "machine", lambda: "x86_64")
    assert gpa.plateforme_courante() == LINUX
    monkeypatch.setattr(gpa.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(gpa.platform, "machine", lambda: "arm64")
    assert gpa.plateforme_courante() == MAC


def test_plateforme_connue_choisit_sa_reference():
    """Sur Darwin/arm64 et Linux/x86_64, la reference choisie est celle de la plateforme (trois valeurs distinctes en tout)."""
    refs = gpa.REFERENCES_FD001_FINAL_PAR_PLATEFORME
    origine = gpa.ATTENDU_FD001_FINAL[CLE_XGBOOST]
    choix_mac = gpa.choisir_reference(*CLE_XGBOOST, plateforme=MAC, attendus=gpa.ATTENDU_FD001_FINAL, references_plateforme=refs)
    choix_linux = gpa.choisir_reference(*CLE_XGBOOST, plateforme=LINUX, attendus=gpa.ATTENDU_FD001_FINAL, references_plateforme=refs)
    assert choix_mac["type"] == "plateforme_referencee"
    assert choix_linux["type"] == "plateforme_referencee"
    assert round(choix_mac["reference"]["rmse"], 2) == 12.78
    assert round(choix_linux["reference"]["rmse"], 2) == 12.44
    assert choix_mac["origine"] == origine and origine["rmse"] == 12.73  # la reference d'origine reste rappelee
    # les trois valeurs du meme code sur trois machines sont bien differentes de plus que l'arrondi
    assert abs(choix_mac["reference"]["rmse"] - choix_linux["reference"]["rmse"]) > 10 * gpa.TOLERANCE_ARRONDI_RMSE
    assert abs(choix_mac["reference"]["rmse"] - origine["rmse"]) > gpa.TOLERANCE_ARRONDI_RMSE


def test_plateforme_connue_controle_serre_a_l_arrondi():
    """Sur une plateforme referencee : un ecart d'arrondi passe, un ecart plus grand (RMSE, score NASA, surestimes) est une regression."""
    for plateforme in [MAC, LINUX]:
        reference = gpa.REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME[plateforme]
        # valeur exacte, puis ecart d'arrondi (la moitie de la tolerance) : le controle est effectue et passe
        for ecart in [0.0, gpa.TOLERANCE_ARRONDI_RMSE / 2, -gpa.TOLERANCE_ARRONDI_RMSE / 2]:
            resultat = controler_xgboost(metriques_de(reference, ecart_rmse=ecart, ecart_nasa=ecart * 10), plateforme)
            assert resultat["type"] == "plateforme_referencee"
            assert resultat["controle_effectue"] is True
        # hors de l'arrondi : regression, dans les trois metriques
        with pytest.raises(AssertionError, match="REGRESSION"):
            controler_xgboost(metriques_de(reference, ecart_rmse=0.01), plateforme)
        with pytest.raises(AssertionError, match="REGRESSION"):
            controler_xgboost(metriques_de(reference, ecart_nasa=0.5), plateforme)
        with pytest.raises(AssertionError, match="REGRESSION"):
            controler_xgboost(metriques_de(reference, ecart_surestimes=1), plateforme)


def test_regression_reelle_est_refusee_sur_chaque_plateforme():
    """Les chiffres de XGBoost a reglages de base (13,10 / 237,0) ne passent sur aucune plateforme referencee : une vraie regression est vue."""
    base = {"rmse": 13.10, "score_nasa": 237.0, "nb_surestimes": 2}
    for plateforme in [MAC, LINUX]:
        with pytest.raises(AssertionError, match="REGRESSION"):
            controler_xgboost(base, plateforme)
    # et un chiffre d'une autre plateforme n'est pas accepte non plus : la reference de Linux est refusee sur le Mac
    reference_linux = gpa.REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME[LINUX]
    with pytest.raises(AssertionError, match="REGRESSION"):
        controler_xgboost(metriques_de(reference_linux), MAC)


def test_plateforme_inconnue_ne_s_arrete_pas_et_explique(capsys):
    """Sur une plateforme non referencee : pas d'erreur, chiffres et ecarts affiches, mode d'emploi, mention ecrite pour le JSON."""
    choix = gpa.choisir_reference(*CLE_XGBOOST, plateforme=WINDOWS, attendus=gpa.ATTENDU_FD001_FINAL,
                                  references_plateforme=gpa.REFERENCES_FD001_FINAL_PAR_PLATEFORME)
    assert choix["type"] == "plateforme_inconnue"
    assert choix["reference"] is None
    assert set(choix["connues"].keys()) == {MAC, LINUX}

    # des chiffres tres differents de toutes les references : cela ne doit PAS arreter le script
    metriques = {"rmse": 14.2, "score_nasa": 300.0, "nb_surestimes": 5}
    resultat = controler_xgboost(metriques, WINDOWS)
    sortie = capsys.readouterr().out
    assert "PLATEFORME NON REFERENCEE" in sortie and "Windows/AMD64" in sortie
    assert "aucun controle de regression" in sortie.lower()
    assert "14.2000" in sortie and "300.00" in sortie  # les chiffres obtenus
    assert "12.73" in sortie and "223.5" in sortie  # l'ecart a la reference d'origine
    assert "Darwin/arm64" in sortie and "Linux/x86_64" in sortie  # et aux plateformes connues
    assert "REFERENCES_FD001_FINAL_PAR_PLATEFORME" in sortie and "0011-reference-xgboost-par-plateforme.md" in sortie

    # la mention pour le fichier de metadonnees : explicite, serialisable, et acceptee par le contrat des predictions
    assert resultat["type"] == "plateforme_inconnue"
    assert resultat["controle_effectue"] is False
    assert resultat["plateforme"] == "Windows/AMD64"
    assert "non referencee" in resultat["message"]
    json.dumps(resultat, allow_nan=False)  # le contrat ecrit le JSON avec allow_nan=False
    metadonnees = {
        "sous_jeu": "FD001", "modele": "xgboost_phase3", "nom_affiche": "XGBoost", "famille": "arbres",
        "metriques_test": {"rmse": 14.2, "rmse_contre_rul_plafonnee": 12.0, "mae": 10.0, "score_nasa": 300.0,
                           "nb_surestimes": 5, "alertes_manquees": 3, "fausses_alertes": 0},
        "metriques_validation": {}, "protocole_validation": "test", "duree_entrainement_s": 1.0,
        "date": "2026-12-08", "source": "tests/test_reference_plateforme.py", "controle_reproduction": resultat,
    }
    valider_metadonnees(metadonnees)  # ne leve rien : la cle supplementaire est autorisee


def test_modele_sans_reference_par_plateforme_garde_l_egalite_stricte():
    """Random Forest (13,14 / 243,3 / 3) reste controle a l'identique, sur toute plateforme, y compris une inconnue."""
    attendu = gpa.ATTENDU_FD001_FINAL[("random_forest", gpa.JEU_CANDIDAT)]
    for plateforme in [MAC, LINUX, WINDOWS]:
        choix = gpa.choisir_reference("random_forest", gpa.JEU_CANDIDAT, plateforme=plateforme,
                                      attendus=gpa.ATTENDU_FD001_FINAL, references_plateforme=gpa.REFERENCES_FD001_FINAL_PAR_PLATEFORME)
        assert choix["type"] == "egalite_stricte"
        resultat = gpa.controler_reproduction(
            "random_forest", gpa.JEU_CANDIDAT, {"rmse": 13.1403, "score_nasa": 243.31, "nb_surestimes": 3}, plateforme=plateforme,
            attendus=gpa.ATTENDU_FD001_FINAL, references_plateforme=gpa.REFERENCES_FD001_FINAL_PAR_PLATEFORME,
        )
        assert resultat["controle_effectue"] is True
        with pytest.raises(AssertionError):  # 13,16 arrondi != 13,14 : pas d'arrondi toleree
            gpa.controler_reproduction(
                "random_forest", gpa.JEU_CANDIDAT, {"rmse": 13.16, "score_nasa": attendu["score_nasa"], "nb_surestimes": 3},
                plateforme=plateforme, attendus=gpa.ATTENDU_FD001_FINAL,
                references_plateforme=gpa.REFERENCES_FD001_FINAL_PAR_PLATEFORME,
            )


def test_donner_une_reference_par_plateforme_a_lightgbm_tient_en_une_ligne():
    """Si LightGBM s'ecarte sur Linux, une entree dans la table suffit : meme code de controle, sans refonte."""
    references = copy.deepcopy(gpa.REFERENCES_FD001_FINAL_PAR_PLATEFORME)
    cle = ("lightgbm", gpa.JEU_CANDIDAT)
    mesure_linux = {"rmse": 12.80, "score_nasa": 240.0, "nb_surestimes": 3, "origine": "essai de ce test"}
    references[cle] = {LINUX: mesure_linux}  # la ligne a ajouter
    # sur Linux : controle serre autour de la nouvelle reference ; la valeur d'origine (12,76) n'est plus acceptee
    resultat = gpa.controler_reproduction("lightgbm", gpa.JEU_CANDIDAT, metriques_de(mesure_linux), plateforme=LINUX,
                                          attendus=gpa.ATTENDU_FD001_FINAL, references_plateforme=references)
    assert resultat["type"] == "plateforme_referencee"
    with pytest.raises(AssertionError, match="REGRESSION"):
        gpa.controler_reproduction("lightgbm", gpa.JEU_CANDIDAT, {"rmse": 12.76, "score_nasa": 234.6, "nb_surestimes": 3},
                                   plateforme=LINUX, attendus=gpa.ATTENDU_FD001_FINAL, references_plateforme=references)
    # sur une autre plateforme : non referencee, donc plus d'erreur
    resultat = gpa.controler_reproduction("lightgbm", gpa.JEU_CANDIDAT, {"rmse": 12.76, "score_nasa": 234.6, "nb_surestimes": 3},
                                          plateforme=MAC, attendus=gpa.ATTENDU_FD001_FINAL, references_plateforme=references)
    assert resultat["type"] == "plateforme_inconnue"
    # et le modele d'origine, sans entree dans la table, est inchange
    assert gpa.choisir_reference(*cle, plateforme=LINUX, attendus=gpa.ATTENDU_FD001_FINAL)["type"] == "egalite_stricte"


def test_hors_fd001_ou_sans_reference_rien_n_est_controle():
    """Un modele sans chiffre de reference n'a rien a controler : le resultat le dit, sans erreur."""
    resultat = gpa.controler_reproduction("reference_naive", gpa.JEU_CANDIDAT, {"rmse": 1.0, "score_nasa": 1.0, "nb_surestimes": 0},
                                          plateforme=MAC, attendus=gpa.ATTENDU_FD001_FINAL)
    assert resultat["type"] == "aucun"
    assert resultat["controle_effectue"] is False
