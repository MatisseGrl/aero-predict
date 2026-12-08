"""
Test systeme de l'application Streamlit, SANS serveur : `streamlit.testing.v1.AppTest` execute app/tableau_de_bord.py.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_application.py

Pages testees : "Tester un moteur" (ouverture, prediction d'un moteur de FD001, fichier importe invalide),
"Comparer les modeles" (affichage, fichier de predictions invalide ou gzip corrompu) et "Explorer les signaux".
Seul le test de la page "Explorer les signaux" tourne sans models/ ni sorties/ (elle ne lit que data/) ; les autres
se sautent, avec la commande `python scripts/preparer_demo.py`, quand ces artefacts manquent (comme
tests/test_anti_triche.py). Rien n'est ecrit sur le disque.
"""

import base64
import json
import math
import os
import sys

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import contrat_predictions as contrat  # noqa: E402
from src import inference as inf  # noqa: E402  (xgboost avant torch, voir src/deep_learning.py)
from tests.test_entrees_invalides import texte_moteur  # noqa: E402  (ecrit un moteur de test en texte C-MAPSS)

CHEMIN_APPLICATION = os.path.join(RACINE_DEPOT, "app", "tableau_de_bord.py")
COMMANDE_PREPARATION = "python scripts/preparer_demo.py"
DELAI_S = 180  # un chargement de modeles prend quelques secondes ; marge pour une machine lente


def sauter_si_artefacts_absents():
    """Saute le test (avec la commande a lancer) si un modele a arbres ou un fichier de predictions manque."""
    chemin = inf.chemin_artefact_arbres("FD001", "xgboost_phase3")
    chemin_predictions = contrat.chemin_predictions("FD001", "xgboost_phase3")  # suit AERO_PREDICT_DOSSIER_PREDICTIONS
    if not os.path.exists(chemin) or not os.path.exists(chemin_predictions):
        pytest.skip(f"modeles ou predictions de FD001 absents (lancer {COMMANDE_PREPARATION})")


def ouvrir_application():
    """
    Lance l'application et renvoie l'objet AppTest apres la premiere execution.

    Returns
    -------
    streamlit.testing.v1.AppTest
        L'application, page "Tester un moteur" (page par defaut) ouverte sur FD001.
    """
    sauter_si_artefacts_absents()
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    return application


def test_page_s_ouvre_sans_exception():
    """La page par defaut s'ouvre : aucune exception, un message d'invite et le bouton de tirage."""
    application = ouvrir_application()
    assert len(application.exception) == 0
    assert len(application.error) == 0
    libelles = []
    for bouton in application.button:
        libelles.append(bouton.label)
    assert "Tirer un moteur au hasard" in libelles


def test_un_moteur_de_fd001_se_predit():
    """Choisir le moteur 1 de FD001 et recevoir 5 cycles : chaque modele coche a 5 predictions finies, positives ou nulles."""
    application = ouvrir_application()
    # sous-jeu FD001 (la valeur par defaut est la premiere de la liste ; on la fixe pour ne pas en dependre)
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    application.selectbox(key="live_numero").select(1).run()
    assert len(application.exception) == 0
    application.session_state["live_cycle"] = 5  # 5 vols recus (le minuteur de lecture n'existe pas sans navigateur)
    application.run()
    assert len(application.exception) == 0
    predictions = application.session_state["live_predictions"]
    assert len(predictions) > 0
    for modele in predictions:
        assert len(predictions[modele]) == 5
        for valeur in predictions[modele]:
            assert math.isfinite(valeur)  # ni NaN ni infinie
            assert valeur >= 0.0  # jamais negative


def test_fichier_invalide_donne_un_message():
    """Un fichier importe invalide (texte quelconque, puis capteur x 1000) affiche un message d'erreur, jamais une exception."""
    application = ouvrir_application()
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    for contenu, attendu in [(b"bonjour", "valeurs au lieu de 26"), (None, "hors de la plage admise")]:
        if contenu is None:
            # un vrai moteur dont sensor_11 est multiplie par 1000 (cas de l'audit)
            contenu = texte_moteur(modifier={"sensor_11": 47000.0}).encode("utf-8")
        application.file_uploader(key="live_fichier").set_value(("mauvais.txt", contenu, "text/plain"))
        application.button(key="live_importer").click().run()
        assert len(application.exception) == 0
        messages = []
        for erreur in application.error:
            messages.append(erreur.value)
        trouve = False
        for message in messages:
            if attendu in message:
                trouve = True
        assert trouve, messages


def test_import_fd002_puis_passage_a_fd001_est_oublie():
    """Un fichier FD002 importe sous FD002 est oublie (avec un message) quand on passe a FD001 : aucune prediction."""
    application = ouvrir_application()
    application.selectbox(key="live_sous_jeu").select("FD002").run()
    contenu = texte_moteur("FD002", 1).encode("utf-8")
    application.file_uploader(key="live_fichier").set_value(("fd002.txt", contenu, "text/plain"))
    application.button(key="live_importer").click().run()
    assert "live_moteur" in application.session_state  # accepte sous FD002 (son vrai sous-jeu)
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    application.session_state["live_cycle"] = 40  # le scenario du relecteur : 40 vols recus sous FD001
    application.run()
    assert len(application.exception) == 0
    assert "live_moteur" not in application.session_state  # le moteur importe a ete oublie
    messages = []
    for erreur in application.error:
        messages.append(erreur.value)
    trouve = False
    for message in messages:
        if "réimporter" in message:
            trouve = True
    assert trouve, messages


def test_prediction_non_finie_donne_un_message(monkeypatch):
    """Si un modele renvoie NaN, la page affiche "Prediction inexploitable" et oublie le moteur, sans exception."""
    application = ouvrir_application()
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    application.selectbox(key="live_numero").select(1).run()
    monkeypatch.setattr(inf, "predire_un_modele", lambda entree, preparees: float("nan"))
    application.session_state["live_cycle"] = 2
    application.run()
    assert len(application.exception) == 0
    messages = []
    for erreur in application.error:
        messages.append(erreur.value)
    trouve = False
    for message in messages:
        if "Prédiction inexploitable" in message:
            trouve = True
    assert trouve, messages


def test_page_comparer_s_affiche():
    """La page "Comparer les modeles" s'affiche : titre, tableau, aucune exception ni erreur."""
    sauter_si_artefacts_absents()
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.switch_page("vues/comparaison.py").run()
    assert len(application.exception) == 0
    assert len(application.error) == 0
    assert application.title[0].value == "Comparer les modèles"
    assert len(application.dataframe) >= 1


def test_page_comparer_fichier_invalide_donne_un_message(tmp_path, monkeypatch):
    """Un fichier de predictions sans la colonne rul_predite affiche un message (colonne, commande), pas une ValueError."""
    sauter_si_artefacts_absents()
    import pandas as pd  # import ici : seul ce test lit un fichier de predictions
    dossier_source = os.path.join(RACINE_DEPOT, "sorties", "predictions")
    # copie d'UN modele dans un dossier temporaire, la colonne rul_predite retiree du CSV (le JSON est copie tel quel)
    tableau = pd.read_csv(os.path.join(dossier_source, "FD001__xgboost_phase3.csv.gz"), compression="gzip")
    tableau = tableau.drop(columns=["rul_predite"])
    tableau.to_csv(tmp_path / "FD001__xgboost_phase3.csv.gz", index=False, compression="gzip")
    with open(os.path.join(dossier_source, "FD001__xgboost_phase3.json"), "rb") as source:
        (tmp_path / "FD001__xgboost_phase3.json").write_bytes(source.read())
    monkeypatch.setenv("AERO_PREDICT_DOSSIER_PREDICTIONS", str(tmp_path))
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.switch_page("vues/comparaison.py").run()
    assert len(application.exception) == 0
    messages = []
    for erreur in application.error:
        messages.append(erreur.value)
    trouve = False
    for message in messages:
        if "rul_predite" in message and COMMANDE_PREPARATION in message:
            trouve = True
    assert trouve, messages


def test_page_comparer_gzip_corrompu_nomme_le_fichier(tmp_path, monkeypatch):
    """Un .csv.gz corrompu affiche un message qui nomme le fichier fautif et donne la commande, sans exception."""
    sauter_si_artefacts_absents()
    dossier_source = os.path.join(RACINE_DEPOT, "sorties", "predictions")
    chemin_csv = tmp_path / "FD001__xgboost_phase3.csv.gz"
    chemin_csv.write_bytes(b"ceci n'est pas un fichier gzip")  # contenu qui n'est pas du gzip
    with open(os.path.join(dossier_source, "FD001__xgboost_phase3.json"), "rb") as source:
        (tmp_path / "FD001__xgboost_phase3.json").write_bytes(source.read())
    monkeypatch.setenv("AERO_PREDICT_DOSSIER_PREDICTIONS", str(tmp_path))
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.switch_page("vues/comparaison.py").run()
    assert len(application.exception) == 0
    messages = []
    for erreur in application.error:
        messages.append(erreur.value)
    trouve = False
    for message in messages:
        if "FD001__xgboost_phase3.csv.gz" in message and COMMANDE_PREPARATION in message:
            trouve = True
    assert trouve, messages


def test_page_explorer_les_signaux_change_de_moteur_et_de_capteur():
    """La page "Explorer les signaux" s'ouvre sans exception (data/ seul, aucun artefact requis) et suit moteur et capteur."""
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.switch_page("vues/exploration.py").run()
    assert len(application.exception) == 0
    assert application.title[0].value == "Explorer les signaux"
    application.selectbox(key="exploration_moteur").select(2).run()  # un autre moteur d'entrainement de FD001
    assert len(application.exception) == 0
    application.selectbox(key="exploration_capteur").select("sensor_7").run()  # un autre capteur
    assert len(application.exception) == 0
    assert application.selectbox(key="exploration_moteur").value == 2
    assert application.selectbox(key="exploration_capteur").value == "sensor_7"
    # les figures suivent le choix : titres et nombre de points du signal brut (cycles du moteur 2 dans le train brut)
    titres = []
    nombre_points = []
    for graphique in application.get("plotly_chart"):
        figure = json.loads(graphique.proto.spec)
        titres.append(figure["layout"]["title"]["text"])
        abscisses = figure["data"][0]["x"]
        if isinstance(abscisses, dict):  # plotly encode les series numeriques en binaire : {"dtype": ..., "bdata": ...}
            abscisses = np.frombuffer(base64.b64decode(abscisses["bdata"]), dtype=np.dtype(abscisses["dtype"]))
        nombre_points.append(len(abscisses))
    assert len(titres) == 3, titres
    assert "sensor_7" in titres[0] and "moteur 2" in titres[0], titres
    assert "sensor_7" in titres[1] and "moteur 2" in titres[1], titres
    assert "moteur 2" in titres[2], titres
    cycles_moteur_2 = 0
    with open(os.path.join(RACINE_DEPOT, "data", "train_FD001.txt")) as fichier:
        for ligne in fichier:
            if ligne.split()[0] == "2":
                cycles_moteur_2 = cycles_moteur_2 + 1
    assert nombre_points[0] == cycles_moteur_2, (nombre_points, cycles_moteur_2)
    legendes = []
    for legende in application.caption:
        legendes.append(legende.value)
    retires = False
    for texte in legendes:
        if "capteurs sur 21 sont retirés" in texte and "sensor_1" in texte:
            retires = True
    assert retires, legendes
    # le sous-jeu aussi est au choix : FD004 (6 regimes de vol) s'ouvre sans exception, toujours sans artefact
    application.selectbox(key="exploration_sous_jeu").select("FD004").run()
    assert len(application.exception) == 0
    assert application.selectbox(key="exploration_sous_jeu").value == "FD004"
