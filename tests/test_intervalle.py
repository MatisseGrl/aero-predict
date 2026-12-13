"""
Tests de l'intervalle autour de la RUL predite (services IH-06 et CO-28) : src/intervalle.py, scripts/calibrer_intervalles.py,
src/inference.py et la page "Tester un moteur".

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_intervalle.py

Les tests de calcul (a la main, sur de petits tableaux), de coherence des fichiers versionnes de
docs/resultats/intervalles/ et de lecture du code du script ne lisent ni models/ ni sorties/. Les trois tests qui
ont besoin des reseaux ou de la page (repli et intervalle calibre des 5 LSTM, affichage AppTest) se sautent, avec la commande a lancer,
quand ces artefacts manquent (comme tests/test_application.py).
"""

import ast
import json
import os
import sys
import types

import numpy as np
import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import inference as inf  # noqa: E402  (xgboost avant torch, voir src/deep_learning.py)
from src import intervalle  # noqa: E402
from src.contrat_predictions import SOUS_JEUX  # noqa: E402
from src.sous_jeux import charger_sous_jeu  # noqa: E402
from tests.test_application import COMMANDE_PREPARATION, ouvrir_application  # noqa: E402
from tests.test_entrees_invalides import texte_moteur  # noqa: E402  (ecrit un moteur de test en texte C-MAPSS)

CHEMIN_SCRIPT = os.path.join(RACINE_DEPOT, "scripts", "calibrer_intervalles.py")


# ---------------------------------------------------------------------------------------------------
# Calcul, a la main sur de petits tableaux
# ---------------------------------------------------------------------------------------------------

def test_indice_de_tranche_aux_bornes():
    """Une prediction egale a une borne passe dans la tranche du dessus ; 0 est dans la premiere, 130 dans la derniere."""
    bornes = (30.0, 60.0, 100.0)
    assert intervalle.indice_tranche(0.0, bornes) == 0
    assert intervalle.indice_tranche(29.9, bornes) == 0
    assert intervalle.indice_tranche(30.0, bornes) == 1
    assert intervalle.indice_tranche(59.0, bornes) == 1
    assert intervalle.indice_tranche(60.0, bornes) == 2
    assert intervalle.indice_tranche(100.0, bornes) == 3
    assert intervalle.indice_tranche(130.0, bornes) == 3


def test_demi_largeur_calculee_a_la_main():
    """
    Dix erreurs absolues 1, 2, 2, 3, 4, 5, 6, 8, 9, 20 dans une tranche : le quantile a 90 % est la 9e plus petite, 9.

    Les trois autres tranches ont une seule erreur (3, 4, 5) : leur demi-largeur est cette erreur.
    """
    erreurs = [1, 2, 2, 3, 4, 5, 6, 8, 9, 20]
    predictions = []
    vrais = []
    for erreur in erreurs:  # tranche 1 (de 30 a 60) : prediction 45, vraie valeur 45 + erreur
        predictions.append(45.0)
        vrais.append(45.0 + erreur)
    predictions = predictions + [10.0, 80.0, 120.0]  # une prediction dans chacune des trois autres tranches
    vrais = vrais + [13.0, 76.0, 125.0]  # erreurs 3, 4, 5
    demi_largeurs, effectifs = intervalle.demi_largeurs_par_tranche(predictions, vrais, (30.0, 60.0, 100.0), 0.9)
    assert demi_largeurs == [3.0, 9.0, 4.0, 5.0]
    assert effectifs == [1, 10, 1, 1]


def test_tranche_vide_leve_une_erreur():
    """Une tranche sans aucune prediction n'a pas d'erreur a quantiler : erreur claire, jamais une demi-largeur inventee."""
    with pytest.raises(ValueError, match="aucune prediction"):
        intervalle.demi_largeurs_par_tranche([10.0, 20.0], [12.0, 18.0], (30.0, 60.0, 100.0))


def test_intervalle_arbres_et_borne_a_zero():
    """Prediction 45, demi-largeur 9 : [36 ; 54]. Prediction 3, demi-largeur 5 : la borne basse est 0, pas -2."""
    demi_largeurs = [5.0, 9.0, 20.0, 12.0]
    bornes = (30.0, 60.0, 100.0)
    assert intervalle.intervalle_arbres(45.0, demi_largeurs, bornes) == (36.0, 54.0)
    assert intervalle.intervalle_arbres(3.0, demi_largeurs, bornes) == (0.0, 8.0)


def test_enveloppe_contient_la_moyenne():
    """L'enveloppe de 5 predictions est (minimum, maximum) et contient leur moyenne."""
    valeurs = [110.0, 112.0, 114.0, 115.0, 119.0]
    bas, haut = intervalle.enveloppe(valeurs)
    assert (bas, haut) == (110.0, 119.0)
    assert bas <= float(np.mean(valeurs)) <= haut
    assert intervalle.enveloppe([42.0]) == (42.0, 42.0)  # un seul membre : intervalle reduit a un point


def test_couverture_d_un_cas_construit():
    """Vraies valeurs 10, 20, 30 ; intervalles [8;12], [25;35], [28;32] : seul le deuxieme manque, couverture 2/3 ; bornes comprises."""
    assert intervalle.couverture([10, 20, 30], [8, 25, 28], [12, 35, 32]) == pytest.approx(2.0 / 3.0)
    assert intervalle.couverture([10, 20], [10, 20], [10, 20]) == 1.0  # la vraie valeur sur la borne est dedans
    with pytest.raises(ValueError):
        intervalle.couverture([], [], [])


# ---------------------------------------------------------------------------------------------------
# Fichiers versionnes de docs/resultats/intervalles/
# ---------------------------------------------------------------------------------------------------

def lire_fichier_calibration(sous_jeu):
    """Lit docs/resultats/intervalles/intervalles_<SOUS_JEU>.json (versionne dans git : son absence est un echec, pas un saut)."""
    chemin = inf.chemin_calibration_intervalles(sous_jeu)
    assert os.path.exists(chemin), f"{chemin} absent : lancer python scripts/calibrer_intervalles.py"
    with open(chemin, "r", encoding="utf-8") as fichier:
        return json.load(fichier)


def test_fichiers_versionnes_coherents():
    """
    Pour chaque sous-jeu : niveau vise archive = intervalle.NIVEAU_VISE, 4 tranches de demi-largeurs positives qui couvrent TOUTES les lignes du
    train (somme des effectifs = nombre de lignes), couvertures entre 0 et 1, couverture en validation >= niveau vise.
    """
    for sous_jeu in SOUS_JEUX:
        fichier = lire_fichier_calibration(sous_jeu)
        assert fichier["sous_jeu"] == sous_jeu
        # compare au niveau vise du CODE (intervalle.NIVEAU_VISE), pas a 0.9 ecrit en dur : si le niveau change sans
        # recalibrer, les JSON versionnes portent encore l'ancien niveau et la page afficherait un niveau faux
        assert fichier["niveau_vise"] == intervalle.NIVEAU_VISE, (
            f"{sous_jeu} : niveau vise archive {fichier['niveau_vise']} != intervalle.NIVEAU_VISE {intervalle.NIVEAU_VISE} ; "
            f"recalibrer avec : python scripts/calibrer_intervalles.py"
        )
        assert fichier["bornes_tranches"] == [30.0, 60.0, 100.0]
        nb_lignes_train = len(charger_sous_jeu(sous_jeu, "train"))
        # les arbres ET le LSTM sont calibres : une entree par modele, et plus de cle "lstm" a part
        assert sorted(fichier["modeles"].keys()) == sorted(inf.MODELES_INTERVALLE_CALIBRE)
        assert "lstm" not in fichier
        assert fichier["modeles"]["lstm"]["graine_plis"] == 2000
        for modele in fichier["modeles"]:
            fiche = fichier["modeles"][modele]
            assert len(fiche["demi_largeurs"]) == 4
            assert len(fiche["nb_residus"]) == 4
            for valeur in fiche["demi_largeurs"]:
                assert valeur > 0.0
            for effectif in fiche["nb_residus"]:
                assert effectif > 0  # aucune tranche vide
            assert sum(fiche["nb_residus"]) == nb_lignes_train  # chaque prediction tombe dans une tranche
            assert 0.0 <= fiche["couverture_test"] <= 1.0
            assert fiche["couverture_validation"] >= fichier["niveau_vise"]  # quantile "au-dessus" : jamais moins que le niveau
            assert fiche["largeur_moyenne_test"] > 0.0
            assert fiche["nb_moteurs_test"] > 0
        for cle in ["date", "commit", "versions"]:
            assert cle in fichier
        # CSV bruts et couverture stratifiee (archives recentes) : relus et recalcules a la main
        verifier_csv_bruts_et_strates(sous_jeu, fichier)


def verifier_csv_bruts_et_strates(sous_jeu, fichier):
    """
    Pour chaque modele du JSON qui porte « couverture_par_strate », relit intervalles_<SOUS_JEU>__<modele>_brut.csv
    et verifie : moyenne de « dedans » = couverture_test, effectif et couverture de chaque strate (<= 125 et > 125).
    Un JSON sans cette mesure (archive anterieure) n'est pas verifie ici.
    """
    import csv
    dossier = os.path.dirname(inf.chemin_calibration_intervalles(sous_jeu))
    # tous les modeles du JSON : les arbres et le LSTM
    fiches = {}
    for modele in fichier["modeles"]:
        fiches[modele] = fichier["modeles"][modele]
    for modele in fiches:
        fiche = fiches[modele]
        if fiche.get("couverture_par_strate") is None:
            continue
        chemin = os.path.join(dossier, f"intervalles_{sous_jeu}__{modele}_brut.csv")
        assert os.path.exists(chemin), f"{chemin} absent : recalibrer avec : python scripts/calibrer_intervalles.py"
        with open(chemin, "r", encoding="utf-8", newline="") as fichier_csv:
            lignes = list(csv.DictReader(fichier_csv))
        assert len(lignes) == fiche["nb_moteurs_test"], f"{sous_jeu}/{modele}"
        # moyenne de « dedans » = couverture publiee
        somme = 0
        for ligne in lignes:
            somme = somme + int(ligne["dedans"])
        assert somme / len(lignes) == pytest.approx(fiche["couverture_test"], abs=1e-6), f"{sous_jeu}/{modele}"
        # bornes : prediction -/+ demi-largeur de sa tranche (borne basse a 0), pas l'intervalle du disque ni une enveloppe
        for ligne in lignes:
            predite = float(ligne["rul_predite"])
            numero = intervalle.indice_tranche(predite, tuple(fichier["bornes_tranches"]))
            demi = fiche["demi_largeurs"][numero]
            assert float(ligne["borne_basse"]) == pytest.approx(max(0.0, predite - demi)), f"{sous_jeu}/{modele}"
            assert float(ligne["borne_haute"]) == pytest.approx(predite + demi), f"{sous_jeu}/{modele}"
        # strates selon la vraie RUL : le bord 125 est dans la strate basse
        effectifs = {"au_plus_plafond": 0, "au_dessus_plafond": 0}
        dedans = {"au_plus_plafond": 0, "au_dessus_plafond": 0}
        for ligne in lignes:
            strate = "au_plus_plafond"
            if float(ligne["rul_vraie"]) > 125.0:
                strate = "au_dessus_plafond"
            effectifs[strate] = effectifs[strate] + 1
            dedans[strate] = dedans[strate] + int(ligne["dedans"])
        for strate in effectifs:
            publiee = fiche["couverture_par_strate"][strate]
            assert publiee["nb"] == effectifs[strate], f"{sous_jeu}/{modele}/{strate}"
            if effectifs[strate] == 0:
                assert publiee["couverture"] is None
            else:
                assert publiee["couverture"] == pytest.approx(dedans[strate] / effectifs[strate], abs=1e-6), f"{sous_jeu}/{modele}/{strate}"


def test_calibration_ne_recoit_aucune_donnee_de_test():
    """
    Lecture du code (arbre syntaxique) : `calibrer_modele` ne prend que X, y, groups et config du train, `calibrer_lstm`
    que le chemin du fichier hors pli ; ni l'une ni l'autre ne nomme rien qui touche au test, et `calibrer_sous_jeu`
    fige les demi-largeurs de TOUS les modeles (arbres et LSTM) avant le premier appel qui lit le test
    (`mesurer_sur_le_test` ou `mesurer_lstm_sur_le_test`).
    """
    with open(CHEMIN_SCRIPT, "r", encoding="utf-8") as fichier:
        arbre = ast.parse(fichier.read())
    fonctions = {}
    for noeud in ast.walk(arbre):
        if isinstance(noeud, ast.FunctionDef):
            fonctions[noeud.name] = noeud

    calibration = fonctions["calibrer_modele"]
    arguments = []
    for argument in calibration.args.args:
        arguments.append(argument.arg)
    assert arguments == ["X", "y", "groups", "config"]  # aucun parametre qui puisse porter des donnees de test

    calibration_lstm = fonctions["calibrer_lstm"]
    arguments_lstm = []
    for argument in calibration_lstm.args.args:
        arguments_lstm.append(argument.arg)
    assert arguments_lstm == ["chemin"]  # le seul fichier hors pli, rien d'autre

    interdits = ["test", "lire_predictions", "charger_sous_jeu", "mesures_moteur_test", "lister_moteurs"]
    for fonction in [calibration, calibration_lstm]:
        for noeud in ast.walk(fonction):
            nom = None
            if isinstance(noeud, ast.Name):
                nom = noeud.id
            if isinstance(noeud, ast.Attribute):
                nom = noeud.attr
            if nom is None:
                continue
            for mot in interdits:
                assert mot not in nom.lower(), f"{fonction.name} nomme {nom!r}"

    # ordre dans calibrer_sous_jeu : tous les appels a calibrer_modele precedent le premier appel qui lit le test
    ligne_derniere_calibration = 0
    ligne_premiere_mesure = 10 ** 9
    for noeud in ast.walk(fonctions["calibrer_sous_jeu"]):
        if isinstance(noeud, ast.Call) and isinstance(noeud.func, ast.Name):
            if noeud.func.id in ["calibrer_modele", "calibrer_lstm"]:
                ligne_derniere_calibration = max(ligne_derniere_calibration, noeud.lineno)
            if noeud.func.id in ["mesurer_sur_le_test", "mesurer_lstm_sur_le_test"]:
                ligne_premiere_mesure = min(ligne_premiere_mesure, noeud.lineno)
    assert 0 < ligne_derniere_calibration < ligne_premiere_mesure < 10 ** 9

    # ce que l'appelant PASSE : X vient de contexte["train"][...], y de contexte["y"], groups de contexte["groups"]
    attendus = [("train", True), ("y", False), ("groups", False)]
    nb_appels = 0
    for noeud in ast.walk(fonctions["calibrer_sous_jeu"]):
        if not (isinstance(noeud, ast.Call) and isinstance(noeud.func, ast.Name) and noeud.func.id == "calibrer_modele"):
            continue
        nb_appels += 1
        for position in range(3):
            cle_attendue, avec_colonnes = attendus[position]
            argument = noeud.args[position]
            assert isinstance(argument, ast.Subscript)
            if avec_colonnes:  # contexte["train"][colonnes] : on remonte d'un niveau jusqu'a contexte["train"]
                assert isinstance(argument.value, ast.Subscript)
                argument = argument.value
            assert isinstance(argument.value, ast.Name) and argument.value.id == "contexte"
            assert isinstance(argument.slice, ast.Constant) and argument.slice.value == cle_attendue
    assert nb_appels >= 1  # au moins un appel a verifier


# ---------------------------------------------------------------------------------------------------
# Inference : l'intervalle au cycle t
# ---------------------------------------------------------------------------------------------------

@pytest.fixture
def inference_factice(monkeypatch):
    """Un objet d'inference sans modele reel : preparation sans effet, un seul modele a arbres qui predit toujours 42."""
    monkeypatch.setattr(inf, "appliquer_preparation", lambda contexte, recues: recues)
    monkeypatch.setattr(inf, "predire_un_modele", lambda entree, preparees: 42.0)
    return {"sous_jeu": "FD001", "modeles": {"xgboost_phase3": {}}, "contexte": None}


def test_intervalle_au_cycle_t_contient_la_prediction(inference_factice):
    """Au cycle t, l'intervalle d'un modele a arbres est prediction -/+ la demi-largeur de sa tranche et contient la prediction."""
    mesures = inf.lire_fichier_mesures(texte_moteur(nb_cycles=3), "FD001")
    resultat = inf.predire_au_cycle(inference_factice, mesures, 3)
    un_intervalle = resultat["intervalles"]["xgboost_phase3"]
    fichier = lire_fichier_calibration("FD001")
    demi = fichier["modeles"]["xgboost_phase3"]["demi_largeurs"][1]  # 42 cycles : tranche de 30 a 60
    assert un_intervalle["nature"] == "calibre"
    assert un_intervalle["bas"] == pytest.approx(42.0 - demi)
    assert un_intervalle["haut"] == pytest.approx(42.0 + demi)
    assert un_intervalle["bas"] <= resultat["predictions"]["xgboost_phase3"] <= un_intervalle["haut"]
    assert resultat["message_intervalle"] == ""


def test_sans_fichier_de_calibration_pas_d_intervalle_et_un_message(inference_factice, tmp_path, monkeypatch):
    """Fichier absent, puis fichier illisible : aucune erreur, pas d'intervalle, un message qui donne la commande a lancer."""
    mesures = inf.lire_fichier_mesures(texte_moteur(nb_cycles=3), "FD001")
    monkeypatch.setattr(inf, "DOSSIER_INTERVALLES", str(tmp_path))  # dossier vide
    resultat = inf.predire_au_cycle(inference_factice, mesures, 3)
    assert resultat["intervalles"] == {}
    assert resultat["predictions"]["xgboost_phase3"] == 42.0  # la prediction, elle, est inchangee
    assert "python scripts/calibrer_intervalles.py" in resultat["message_intervalle"]

    (tmp_path / "intervalles_FD001.json").write_text("{ ceci n'est pas du JSON", encoding="utf-8")
    resultat = inf.predire_au_cycle(inference_factice, mesures, 3)
    assert resultat["intervalles"] == {}
    assert "illisible" in resultat["message_intervalle"]


def test_fichier_partiellement_corrompu_ne_plante_pas(inference_factice, tmp_path, monkeypatch):
    """Un modele sans "demi_largeurs", ou avec un mauvais nombre de tranches, donne "illisible" et pas d'intervalle : jamais d'erreur."""
    mesures = inf.lire_fichier_mesures(texte_moteur(nb_cycles=3), "FD001")
    monkeypatch.setattr(inf, "DOSSIER_INTERVALLES", str(tmp_path))
    contenus = [
        {"bornes_tranches": [30.0, 60.0, 100.0], "modeles": {"xgboost_phase3": {}}},  # demi_largeurs absent
        {"bornes_tranches": [30.0, 60.0, 100.0], "modeles": {"xgboost_phase3": {"demi_largeurs": [1.0, 2.0]}}},  # 2 au lieu de 4
    ]
    for contenu in contenus:
        (tmp_path / "intervalles_FD001.json").write_text(json.dumps(contenu), encoding="utf-8")
        resultat = inf.predire_au_cycle(inference_factice, mesures, 3)
        assert resultat["intervalles"] == {}
        assert "illisible" in resultat["message_intervalle"]


def test_ligne_de_source_du_lstm_dit_non_calibree_sans_fichier():
    """
    Sans fichier de calibration, la ligne de source d'une enveloppe de reseaux dit quand meme "non calibree"
    (la page ne peut pas importer : on extrait la fonction `texte_source_intervalle` par lecture du code).
    """
    chemin = os.path.join(RACINE_DEPOT, "app", "vues", "prediction_en_direct.py")
    with open(chemin, "r", encoding="utf-8") as fichier:
        code = fichier.read()
    source_fonction = ""
    for noeud in ast.parse(code).body:
        if isinstance(noeud, ast.FunctionDef) and noeud.name == "texte_source_intervalle":
            source_fonction = ast.get_source_segment(code, noeud)
    assert source_fonction != ""
    espace = {"commun": types.SimpleNamespace(fr=lambda valeur, decimales: f"{valeur:.{decimales}f}")}
    exec(source_fonction, espace)
    texte = espace["texte_source_intervalle"]
    assert "non calibrée" in texte(None, "lstm", "dispersion")
    assert texte(None, "xgboost_phase3", "calibre") == ""  # un arbre sans fichier : rien a dire, le message d'absence est ailleurs


def test_enveloppe_des_5_lstm_contient_la_moyenne(tmp_path, monkeypatch):
    """Avec les vrais reseaux et sans fichier de calibration : le LSTM (5 reseaux) se replie sur l'enveloppe de ses reseaux, qui contient leur moyenne."""
    inference = inf.charger_modeles("FD001", modeles=["lstm"], entrainer_si_absent=False, sauvegarder=False)
    if "lstm" not in inference["modeles"]:
        pytest.skip(f"poids du LSTM absents de models/04h/ (lancer {COMMANDE_PREPARATION})")
    monkeypatch.setattr(inf, "DOSSIER_INTERVALLES", str(tmp_path))  # dossier vide : pas de calibration, donc le repli
    donnees = inf.mesures_moteur_test("FD001", 1)
    resultat = inf.predire_au_cycle(inference, donnees["mesures"], 30, ["lstm"])
    un_intervalle = resultat["intervalles"]["lstm"]
    assert un_intervalle["nature"] == "dispersion"
    assert un_intervalle["bas"] <= resultat["predictions"]["lstm"] <= un_intervalle["haut"]
    assert un_intervalle["bas"] < un_intervalle["haut"]  # 5 graines differentes ne donnent jamais exactement la meme valeur


def test_intervalle_des_5_lstm_est_calibre_et_contient_la_prediction():
    """Avec les vrais reseaux : l'intervalle du LSTM (5 reseaux) est calibre (prediction -/+ demi-largeur de sa tranche, borne a 0)."""
    inference = inf.charger_modeles("FD001", modeles=["lstm"], entrainer_si_absent=False, sauvegarder=False)
    if "lstm" not in inference["modeles"]:
        pytest.skip(f"poids du LSTM absents de models/04h/ (lancer {COMMANDE_PREPARATION})")
    donnees = inf.mesures_moteur_test("FD001", 1)
    resultat = inf.predire_au_cycle(inference, donnees["mesures"], 30, ["lstm"])
    un_intervalle = resultat["intervalles"]["lstm"]
    assert un_intervalle["nature"] == "calibre"
    prediction = resultat["predictions"]["lstm"]
    fichier = lire_fichier_calibration("FD001")
    demi = fichier["modeles"]["lstm"]["demi_largeurs"][intervalle.indice_tranche(prediction, tuple(fichier["bornes_tranches"]))]
    assert un_intervalle["bas"] == pytest.approx(max(0.0, prediction - demi))
    assert un_intervalle["haut"] == pytest.approx(prediction + demi)
    assert un_intervalle["bas"] <= prediction <= un_intervalle["haut"]


# ---------------------------------------------------------------------------------------------------
# Page "Tester un moteur"
# ---------------------------------------------------------------------------------------------------

def test_la_page_affiche_l_intervalle_et_sa_couverture():
    """Apres 5 vols recus, les cartes affichent "entre X et Y" et la ligne de source avec la couverture mesuree sur le test."""
    application = ouvrir_application()  # saute le test si les modeles manquent
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    application.selectbox(key="live_numero").select(1).run()
    application.session_state["live_cycle"] = 5
    application.run()
    assert len(application.exception) == 0
    textes = []
    for legende in application.caption:
        textes.append(legende.value)
    entre = False
    nb_calibres = 0
    dispersion = False
    for texte in textes:
        if " cycles, entre " in texte:
            entre = True
        if "calibré en validation" in texte and "couverture mesurée sur le test" in texte:
            nb_calibres = nb_calibres + 1
        if "dispersion des 5 réseaux" in texte:
            dispersion = True
    assert entre, textes
    assert nb_calibres >= 2, textes  # XGBoost et le LSTM (5 reseaux) sont coches par defaut
    assert not dispersion, textes  # plus d'enveloppe non calibree quand la calibration du LSTM existe


# ---------------------------------------------------------------------------------------------------
# Couverture stratifiee selon la vraie RUL et CSV brut par moteur
# ---------------------------------------------------------------------------------------------------

def test_couverture_par_strate_a_la_main():
    """Vraies RUL 50, 100, 125, 130, 140 ; seules 50, 100 et 130 sont dans leur intervalle : <= 125 -> 2 / 3, > 125 -> 1 / 2."""
    vrais = [50.0, 100.0, 125.0, 130.0, 140.0]
    bas = [45.0, 95.0, 130.0, 128.0, 150.0]
    haut = [55.0, 105.0, 135.0, 132.0, 160.0]
    strates = intervalle.couverture_par_strate(vrais, bas, haut, 125.0)
    assert strates["au_plus_plafond"]["nb"] == 3  # 125 compte dans « au plus 125 »
    assert strates["au_plus_plafond"]["couverture"] == pytest.approx(2.0 / 3.0)
    assert strates["au_dessus_plafond"]["nb"] == 2
    assert strates["au_dessus_plafond"]["couverture"] == pytest.approx(0.5)
    # strate vide : couverture inconnue (None), pas 0 %
    vide = intervalle.couverture_par_strate([10.0], [5.0], [15.0], 125.0)
    assert vide["au_dessus_plafond"] == {"nb": 0, "couverture": None}


def test_csv_brut_par_moteur_se_recalcule(tmp_path):
    """Chaque ligne du CSV brut porte « dedans » = vraie RUL entre les bornes (comprises) ; la moyenne de « dedans » est la couverture."""
    import csv
    sys.path.insert(0, os.path.join(RACINE_DEPOT, "scripts"))
    import calibrer_intervalles as ci
    vrais = [10.0, 20.0, 30.0]
    bas = [8.0, 25.0, 30.0]
    haut = [12.0, 35.0, 32.0]
    lignes = ci.fabriquer_lignes_brutes([1, 2, 3], vrais, [10.0, 30.0, 31.0], bas, haut)
    verdicts = []
    for ligne in lignes:
        verdicts.append(ligne["dedans"])
    assert verdicts == [1, 0, 1]  # borne comprise pour le moteur 3
    chemin = str(tmp_path / "brut.csv")
    ci.ecrire_csv_brut(lignes, chemin)
    with open(chemin, "r", encoding="utf-8", newline="") as fichier:
        relues = list(csv.DictReader(fichier))
    assert list(relues[0].keys()) == ci.COLONNES_BRUT
    somme = 0
    for ligne in relues:
        somme = somme + int(ligne["dedans"])
    assert somme / len(relues) == pytest.approx(intervalle.couverture(vrais, bas, haut))
    # texte de la cellule du README : effectif toujours donne
    strates = intervalle.couverture_par_strate(vrais, bas, haut, 125.0)
    assert ci.texte_strate(strates, "au_plus_plafond") == "67 % (n = 3)"
    assert ci.texte_strate(strates, "au_dessus_plafond") == "strate vide (n = 0)"
    assert ci.texte_strate(None, "au_plus_plafond") == "non mesurée"


# ---------------------------------------------------------------------------------------------------
# Calibration du LSTM sur ses predictions hors pli versionnees
# ---------------------------------------------------------------------------------------------------

def importer_script():
    """Importe scripts/calibrer_intervalles.py comme module (le dossier scripts/ n'est pas un paquet)."""
    sys.path.insert(0, os.path.join(RACINE_DEPOT, "scripts"))
    import calibrer_intervalles as ci
    return ci


def test_calibrer_lstm_redonne_les_demi_largeurs_archivees():
    """Reproductibilite : recalibrer sur le vrai fichier hors pli de chaque sous-jeu redonne le JSON versionne (sans modeles)."""
    ci = importer_script()
    for sous_jeu in SOUS_JEUX:
        fiche = ci.calibrer_lstm(ci.chemin_hors_pli_lstm(sous_jeu))
        archive = lire_fichier_calibration(sous_jeu)["modeles"]["lstm"]
        assert fiche["demi_largeurs"] == pytest.approx(archive["demi_largeurs"]), sous_jeu
        assert fiche["nb_residus"] == archive["nb_residus"], sous_jeu
        assert fiche["couverture_validation"] == pytest.approx(archive["couverture_validation"]), sous_jeu
        assert fiche["source_hors_pli"] == archive["source_hors_pli"]
        assert "\\" not in fiche["source_hors_pli"]  # chemin relatif a la racine, avec des "/"


def test_calibrer_lstm_a_la_main_et_colonne_manquante(tmp_path):
    """Une ligne par tranche, erreurs 2 / 5 / 10 / 15 ; une prediction negative est ramenee a 0 avant l'erreur ; colonne absente : ValueError."""
    import pandas as pd
    ci = importer_script()
    tableau = pd.DataFrame({
        "unit_number": [1, 1, 1, 1, 1],
        "time_cycles": [1, 2, 3, 4, 5],
        "rul_vraie": [12.0, 45.0, 70.0, 125.0, 4.0],
        # tranches : < 30, 30 a 60, 60 a 100, >= 100, et une prediction negative (tranche < 30, erreur 4 apres clip)
        ci.COLONNE_ENSEMBLE_LSTM: [10.0, 40.0, 80.0, 110.0, -3.0],
    })
    chemin = tmp_path / "hors_pli.csv.gz"
    tableau.to_csv(chemin, index=False)
    fiche = ci.calibrer_lstm(str(chemin))
    # tranche < 30 : erreurs 2 et 4, quantile a 90 % (inverted_cdf) = la plus grande = 4 ; puis 5, 10, 15
    assert fiche["demi_largeurs"] == pytest.approx([4.0, 5.0, 10.0, 15.0])
    assert fiche["nb_residus"] == [2, 1, 1, 1]
    assert fiche["graine_plis"] == 2000
    assert fiche["colonne"] == "lstm_5_graines"

    chemin_incomplet = tmp_path / "incomplet.csv"
    tableau.drop(columns=[ci.COLONNE_ENSEMBLE_LSTM]).to_csv(chemin_incomplet, index=False)
    with pytest.raises(ValueError):
        ci.calibrer_lstm(str(chemin_incomplet))
    with pytest.raises(FileNotFoundError):
        ci.calibrer_lstm(str(tmp_path / "absent.csv.gz"))


def test_intervalle_modele_calibre_puis_repli_enveloppe():
    """`inf.intervalle_modele` : calibre si la calibration a le modele (meme avec des membres), sinon enveloppe, sinon rien."""
    calibration = {"bornes_tranches": [30.0, 60.0, 100.0],
                   "modeles": {"xgboost_phase3": {"demi_largeurs": [5.0, 9.0, 20.0, 12.0]},
                               "lstm": {"demi_largeurs": [3.0, 6.0, 18.0, 14.0]}}}
    membres = [10.0, 12.0, 14.0, 15.0, 19.0]
    # (a) calibre, meme si des membres sont fournis ; borne a 0 en bas (prediction 2, demi-largeur 3)
    calibre = inf.intervalle_modele(calibration, "lstm", 2.0, membres)
    assert calibre["nature"] == "calibre"
    assert calibre["bas"] == 0.0 and calibre["haut"] == pytest.approx(5.0)
    arbre = inf.intervalle_modele(calibration, "xgboost_phase3", 45.0, None)
    assert arbre["nature"] == "calibre" and arbre["bas"] == pytest.approx(36.0) and arbre["haut"] == pytest.approx(54.0)
    # (b) calibration sans "lstm", ou pas de calibration : enveloppe (minimum, maximum), nature "dispersion"
    sans_lstm = {"bornes_tranches": [30.0, 60.0, 100.0], "modeles": {"xgboost_phase3": {"demi_largeurs": [5.0, 9.0, 20.0, 12.0]}}}
    for contenu in [sans_lstm, None]:
        repli = inf.intervalle_modele(contenu, "lstm", 14.0, membres)
        assert repli["nature"] == "dispersion"
        assert repli["bas"] == 10.0 and repli["haut"] == 19.0
    # (c) un seul reseau, sans membres et sans calibration pour lui : pas d'intervalle
    assert inf.intervalle_modele(calibration, "lstm_1_reseau", 50.0, None) is None
