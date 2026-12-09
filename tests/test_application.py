"""
Test systeme de l'application Streamlit, SANS serveur : `streamlit.testing.v1.AppTest` execute app/tableau_de_bord.py.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_application.py

Pages testees : "Tester un moteur" (ouverture, prediction d'un moteur de FD001, fichier importe invalide ou sans RUL,
erreur d'import effacee, avertissement de reentrainement, journal ouvert, courbe IH-04, verite IH-05, badge IH-07),
"Comparer les modeles" (affichage, fichier de predictions invalide ou gzip corrompu, encadre LSTM sous FD003),
"Expliquer une prediction" et "Explorer les signaux" ; chaque page porte sa ligne de statut.
Seul le test de la page "Explorer les signaux" tourne sans models/ ni sorties/ (elle ne lit que data/) ; les autres
se sautent, avec la commande `python scripts/preparer_demo.py`, quand ces artefacts manquent (comme
tests/test_anti_triche.py). Seul ecrit sur le disque : le test de reentrainement ecrit un modele dans un dossier
temporaire (tmp_path), jamais dans models/.
"""

import base64
import json
import math
import os
import shutil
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
from src import donnees_demo as dd  # noqa: E402
from src import sous_jeux as sj  # noqa: E402
from app import commun, figures  # noqa: E402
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


# ---------------------------------------------------------------------------------------------------
# Lot "application : ce que le jury manipule" : outils de lecture de l'ecran, puis un test par exigence
# ---------------------------------------------------------------------------------------------------

def textes(elements):
    """Liste les textes (.value) d'une liste d'elements Streamlit (erreurs, legendes, avertissements...)."""
    resultat = []
    for element in elements:
        resultat.append(element.value)
    return resultat


def contient(liste_de_textes, morceau):
    """Vrai si un des textes contient le morceau demande."""
    for texte in liste_de_textes:
        if morceau in texte:
            return True
    return False


def decoder_axe(valeurs):
    """Decode un axe plotly : liste simple, ou dict binaire {"dtype", "bdata"} (voir le test de la page Explorer)."""
    if isinstance(valeurs, dict):
        return list(np.frombuffer(base64.b64decode(valeurs["bdata"]), dtype=np.dtype(valeurs["dtype"])))
    return list(valeurs)


def figure_en_direct(application):
    """Renvoie la figure "RUL predite en direct" de la page Tester un moteur (dict plotly), ou None si elle est absente."""
    for graphique in application.get("plotly_chart"):
        figure = json.loads(graphique.proto.spec)
        titre = figure["layout"]["title"]["text"]
        if "RUL prédite en direct" in titre:
            return figure
    return None


def ouvrir_un_moteur(numero, modeles=None, cycle=None, sous_jeu="FD001"):
    """Ouvre la page, choisit un moteur test par son numero, coche les modeles, recoit `cycle` vols ; renvoie l'application."""
    application = ouvrir_application()
    application.selectbox(key="live_sous_jeu").select(sous_jeu).run()
    application.selectbox(key="live_numero").select(numero).run()
    if modeles is not None:
        application.multiselect(key="live_modeles").set_value(modeles).run()
    if cycle is not None:
        application.session_state["live_cycle"] = cycle  # le minuteur de lecture n'existe pas sous AppTest
        application.run()
    assert len(application.exception) == 0
    return application


def importer(application, nom, contenu):
    """Depose un fichier dans le champ d'import et clique sur "Tester ce fichier"."""
    application.file_uploader(key="live_fichier").set_value((nom, contenu, "text/plain"))
    application.button(key="live_importer").click().run()
    assert len(application.exception) == 0


def test_la_rul_saisie_a_l_import_ne_passe_pas_au_fichier_suivant():
    """Defaut 1 : deux imports de suite, le second sans RUL : aucune RUL vraie, bouton Reveler inactif, source "saisie"."""
    application = ouvrir_application()
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    # premier fichier, avec une RUL tapee a la main
    application.number_input(key="live_rul_import").set_value(112).run()
    importer(application, "premier.txt", texte_moteur("FD001", 1).encode("utf-8"))
    assert application.session_state["live_moteur"]["rul_finale"] == 112.0
    assert not application.button(key="live_bouton_verite").disabled
    application.session_state["live_cycle"] = 8
    application.run()
    application.button(key="live_bouton_verite").click().run()
    # la valeur est tapee a la main : l'ecran ne la fait pas passer pour celle de RUL_FD001.txt
    assert contient(textes(application.markdown), "saisie à l'import"), textes(application.markdown)
    assert not contient(textes(application.markdown), "RUL_FD001.txt")
    # et la ligne de statut le dit aussi ; les mesures viennent du fichier importe, pas de la NASA
    assert contient(textes(application.caption), "saisie à l'import par la personne qui importe")
    assert contient(textes(application.caption), "fichier importé `premier.txt`")
    assert not contient(textes(application.caption), "NASA C-MAPSS")
    # second fichier, SANS RUL : rien ne doit rester du premier
    importer(application, "second.txt", texte_moteur("FD001", 2).encode("utf-8"))
    assert application.session_state["live_moteur"]["rul_finale"] is None
    assert application.number_input(key="live_rul_import").value is None
    assert application.button(key="live_bouton_verite").disabled
    application.session_state["live_cycle"] = 8
    application.run()
    assert not contient(textes(application.markdown), "RUL vraie au cycle")
    # la ligne de statut n'annonce pas une RUL saisie quand rien n'a ete saisi
    assert not contient(textes(application.caption), "saisie à l'import par")
    assert not contient(textes(application.caption), "vraie RUL : :")  # l'element "vraie RUL" de la ligne de statut
    assert contient(textes(application.caption), "fichier importé `second.txt`")
    # une RUL tapee mais jamais utilisee ne passe pas non plus a un fichier importe apres un moteur test
    application.number_input(key="live_rul_import").set_value(77).run()
    application.selectbox(key="live_numero").select(3).run()
    assert application.number_input(key="live_rul_import").value is None
    importer(application, "troisieme.txt", texte_moteur("FD001", 4).encode("utf-8"))
    assert application.session_state["live_moteur"]["rul_finale"] is None


def test_l_erreur_d_import_disparait_quand_un_moteur_est_installe_autrement():
    """Defaut 2 : apres un import refuse, choisir un numero, tirer au hasard ou changer de sous-jeu efface l'erreur rouge."""
    application = ouvrir_application()
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    # chemin 1 : numero de moteur
    importer(application, "mauvais.txt", b"bonjour")
    assert contient(textes(application.error), "valeurs au lieu de 26"), textes(application.error)
    application.selectbox(key="live_numero").select(34).run()
    assert len(application.error) == 0, textes(application.error)
    # chemin 2 : tirage au hasard
    importer(application, "mauvais.txt", b"bonjour")
    assert len(application.error) == 1
    application.button(key="live_tirer").click().run()
    assert len(application.error) == 0, textes(application.error)
    # chemin 3 : changement de sous-jeu
    importer(application, "mauvais.txt", b"bonjour")
    assert len(application.error) == 1
    application.selectbox(key="live_sous_jeu").select("FD002").run()
    assert len(application.error) == 0, textes(application.error)
    assert len(application.exception) == 0


def test_un_fichier_importe_avec_une_colonne_constante_aberrante_affiche_un_avertissement():
    """
    Prouve qu'un fichier FD001 dont sensor_1 (constant a l'entrainement) vaut 1e9 n'est pas refuse : le moteur
    est installe, un st.warning nomme sensor_1, et l'avertissement disparait des qu'un autre moteur est installe.
    """
    application = ouvrir_application()
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    contenu = texte_moteur("FD001", 1, modifier={"sensor_1": 1e9}).encode("utf-8")
    importer(application, "aberrant.txt", contenu)
    # rien n'est refuse : aucune erreur, moteur installe, avertissement qui nomme la colonne
    assert len(application.error) == 0, textes(application.error)
    assert application.session_state["live_moteur"]["origine"] == "import"
    assert contient(textes(application.warning), "sensor_1"), textes(application.warning)
    # tirer un moteur au hasard : l'avertissement appartenait au fichier, il disparait
    application.button(key="live_tirer").click().run()
    assert not contient(textes(application.warning), "sensor_1"), textes(application.warning)
    # meme chose en reimportant puis en choisissant le moteur 34 par son numero
    importer(application, "aberrant.txt", contenu)
    assert contient(textes(application.warning), "sensor_1"), textes(application.warning)
    application.selectbox(key="live_numero").select(34).run()
    assert not contient(textes(application.warning), "sensor_1"), textes(application.warning)


LIGNES_STATUT_ATTENDUES = {
    "tester": ["prédictions, bornes de l'intervalle, alerte, journal : :green-badge[réel]", "flux de vols : :orange-badge[simulé]",
               "data/test_FD001.txt", "vraie RUL : :blue-badge[préenregistré]", "data/RUL_FD001.txt",
               "GMAO : :orange-badge[simulé]", "alertes_gmao.jsonl", "preuve anti-triche : :green-badge[réel]",
               "demi-largeur et couverture de l'intervalle (arbres et LSTM) : :blue-badge[préenregistré]", "données moteur : :violet-badge[fourni par un tiers]"],
    "comparer": [":blue-badge[préenregistré]", "sorties/predictions/FD001__<modèle>.json", ":violet-badge[fourni par un tiers]"],
    "expliquer": ["contributions des capteurs : :green-badge[réel]", ":violet-badge[fourni par un tiers]"],
    "explorer": ["mesures des capteurs : :violet-badge[fourni par un tiers]", "préparation", ":green-badge[réel]"],
}
PAGES_STATUT = {"comparer": "vues/comparaison.py", "explorer": "vues/exploration.py", "expliquer": "vues/influence.py"}


def test_chaque_page_affiche_sa_ligne_de_statut():
    """Consigne de la finale : sous le titre de chaque page, une ligne dit le statut (reel, simule...) et la source."""
    for nom in ["tester", "comparer", "expliquer", "explorer"]:
        if nom != "explorer":
            sauter_si_artefacts_absents()  # seule la page Explorer ne lit que data/
        application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
        application.run()
        if nom != "tester":
            application.switch_page(PAGES_STATUT[nom]).run()
        assert len(application.exception) == 0, nom
        lignes = []
        for legende in application.caption:
            if legende.value.startswith("Statut des éléments montrés"):
                lignes.append(legende.value)
        assert len(lignes) == 1, (nom, textes(application.caption))
        for morceau in LIGNES_STATUT_ATTENDUES[nom]:
            assert morceau in lignes[0], (nom, morceau, lignes[0])
        # rien n'est "non fonctionnel" a l'ecran : le statut n'est donc pas affiche
        assert "non fonctionnel" not in lignes[0], nom
        print("LIGNE DE STATUT", nom, "::", lignes[0])


def copier_modeles_fd001_sans_xgboost(destination):
    """Copie les modeles de FD001 dans `destination`, SAUF l'artefact XGBoost (qui sera donc reentraine a l'ouverture)."""
    dossier_modeles = inf.dossier_modeles()
    os.makedirs(os.path.join(str(destination), "04h"), exist_ok=True)
    for nom in os.listdir(dossier_modeles):
        if nom.startswith("FD001__") and nom.endswith(".joblib") and "xgboost_phase3" not in nom:
            shutil.copy(os.path.join(dossier_modeles, nom), os.path.join(str(destination), nom))
    for nom in os.listdir(os.path.join(dossier_modeles, "04h")):
        if nom.startswith("FD001__"):
            shutil.copy(os.path.join(dossier_modeles, "04h", nom), os.path.join(str(destination), "04h", nom))


def test_un_modele_reentraine_ici_est_signale_par_un_avertissement(tmp_path, monkeypatch):
    """Defaut 4 : un modele a arbres absent est reentraine ; la page l'annonce en st.warning (pas en legende grise)."""
    sauter_si_artefacts_absents()
    phrase = "modèle réentraîné ici : vérifier avec python scripts/rejouer_pour_le_jury.py"
    # temoin : avec les vrais modeles, aucun avertissement de reentrainement
    temoin = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    temoin.run()
    assert not contient(textes(temoin.warning), "réentraîné")
    # un dossier de modeles sans XGBoost : il est reentraine (et ecrit dans le dossier temporaire, jamais dans models/)
    copier_modeles_fd001_sans_xgboost(tmp_path)
    monkeypatch.setenv("AERO_PREDICT_DOSSIER_MODELES", str(tmp_path))
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    assert len(application.exception) == 0
    avertissements = textes(application.warning)
    assert contient(avertissements, phrase), avertissements
    assert contient(avertissements, "XGBoost"), avertissements
    assert os.path.exists(os.path.join(str(tmp_path), "FD001__xgboost_phase3.joblib"))  # reecrit dans le dossier temporaire
    for legende in textes(application.caption):
        if not legende.startswith("Statut des éléments montrés"):  # la ligne de statut annonce la regle, pas un evenement
            assert "réentraîné" not in legende  # plus de simple legende grise
    # l'avertissement dure : moteur choisi, vols recus, relances suivantes (le modele est alors relu depuis le disque)
    application.selectbox(key="live_numero").select(1).run()
    assert contient(textes(application.warning), phrase), textes(application.warning)
    application.session_state["live_cycle"] = 3
    application.run()
    assert len(application.exception) == 0
    assert contient(textes(application.warning), phrase), textes(application.warning)
    # et la ligne de statut ne pretend plus que les arbres sont ceux qui ont ete evalues
    ligne = ""
    for legende in textes(application.caption):
        if legende.startswith("Statut des éléments montrés"):
            ligne = legende
    assert "modèles à arbres réentraînés ici : :green-badge[réel]" in ligne, ligne
    assert "pas ceux qui ont été évalués" in ligne, ligne


def test_le_journal_en_direct_est_ouvert_par_defaut():
    """Defaut 5 : l'encadre "Journal en direct" est deplie des qu'un moteur est installe."""
    application = ouvrir_un_moteur(1, ["xgboost_phase3"], 3)
    trouve = False
    for encadre in application.expander:
        if encadre.label == "Journal en direct":
            trouve = True
            assert encadre.proto.expanded
    assert trouve


def test_ih04_la_courbe_trace_une_courbe_par_modele_coche_et_la_verite_apres_reveler():
    """IH-04 : une trace par modele coche, abscisses <= cycle recu, trace de verite seulement apres "Reveler"."""
    coches = ["xgboost_phase3", "lstm", "cnn1d"]
    application = ouvrir_un_moteur(1, coches, 5)
    figure = figure_en_direct(application)
    assert figure is not None
    noms_attendus = []
    for modele in coches:
        noms_attendus.append(figures.MODELES_CONNUS[modele])
    # une seule trace "lignes" par modele coche, portant son nom
    for nom in noms_attendus:
        compte = 0
        for trace in figure["data"]:
            if trace.get("name") == nom and trace.get("mode") == "lines":
                compte = compte + 1
                assert len(decoder_axe(trace["y"])) == 5  # une valeur par vol recu
        assert compte == 1, (nom, compte)
    # aucune abscisse au-dela du cycle recu
    for trace in figure["data"]:
        if "x" in trace:
            for cycle in decoder_axe(trace["x"]):
                assert cycle <= 5, (trace.get("name"), cycle)
    # la verite est cachee : ni trace, ni mot dans la figure envoyee au navigateur
    for trace in figure["data"]:
        assert "RUL vraie" not in str(trace.get("name"))
    assert "RUL vraie" not in json.dumps(figure)
    # apres "Reveler" : la trace de verite apparait, limitee elle aussi au cycle recu
    application.button(key="live_bouton_verite").click().run()
    assert len(application.exception) == 0
    figure = figure_en_direct(application)
    trace_verite = None
    for trace in figure["data"]:
        if trace.get("name") == "RUL vraie":
            trace_verite = trace
    assert trace_verite is not None
    assert max(decoder_axe(trace_verite["x"])) <= 5


def test_ih05_la_rul_vraie_revelee_egale_celle_du_fichier_et_l_ecart_s_affiche():
    """IH-05 : apres "Reveler", la RUL vraie affichee = data/RUL_FD001.txt (moteur 1) recalculee, et l'ecart s'affiche."""
    application = ouvrir_un_moteur(1, ["xgboost_phase3", "lstm"], 5)
    application.button(key="live_bouton_verite").click().run()
    assert len(application.exception) == 0
    # jeu de test officiel lu pour CONTROLER l'affichage seulement : rien n'est choisi ni regle d'apres (EX-10)
    # attendu : fonction du depot `inf.verite_moteur`, RUL finale lue directement dans data/RUL_FD001.txt (ligne du moteur 1)
    rul_fichier = float(sj.charger_rul_sous_jeu("FD001")[0])
    mesures = inf.mesures_moteur_test("FD001", 1)["mesures"]
    verite = inf.verite_moteur(mesures, rul_fichier)
    attendue = float(verite[verite["time_cycles"] == 5]["rul_vraie"].iloc[0])
    nb_cycles = len(mesures)
    assert attendue == rul_fichier + nb_cycles - 5  # la formule du contrat : RUL finale + cycles restants
    assert contient(textes(application.markdown),
                    f"RUL vraie au cycle 5 : {commun.fr(attendue, 0)} cycles"), textes(application.markdown)
    assert contient(textes(application.markdown), "RUL_FD001.txt")
    # l'ecart (predite - vraie) s'affiche sous chaque carte de modele, avec son signe
    predictions = application.session_state["live_predictions"]
    ecarts_attendus = []
    for modele in ["xgboost_phase3", "lstm"]:
        ecarts_attendus.append(commun.fr_signe(predictions[modele][4] - attendue) + " vs vraie")
    ecarts_affiches = []
    for metrique in application.metric:
        if metrique.label == "RUL prédite (cycles)":
            ecarts_affiches.append(metrique.delta)
    assert ecarts_affiches == ecarts_attendus, (ecarts_affiches, ecarts_attendus)


def test_ih07_le_badge_d_alerte_suit_le_seuil():
    """IH-07 : seuil au-dessus de la RUL predite = "ALERTE" ; au-dessous = "pas d'alerte" (verite cachee)."""
    # moteur 34 de FD001, vol 190 : une RUL predite entre 5 et 100, les bornes du curseur de seuil
    application = ouvrir_un_moteur(34, ["xgboost_phase3"], 190)
    predite = application.session_state["live_predictions"]["xgboost_phase3"][189]
    assert 10 < predite < 100, predite
    seuil_dessus = 5 * math.ceil(predite / 5)  # multiple de 5 (pas du curseur) >= RUL predite : ALERTE
    seuil_dessous = 5 * math.floor(predite / 5)  # multiple de 5 < RUL predite : pas d'alerte
    assert seuil_dessous < predite <= seuil_dessus
    application.slider(key="seuil_alerte").set_value(seuil_dessus).run()
    assert contient(textes(application.markdown), ":red-badge[ALERTE]"), textes(application.markdown)
    assert not contient(textes(application.markdown), "pas d'alerte")
    application.slider(key="seuil_alerte").set_value(seuil_dessous).run()
    assert contient(textes(application.markdown), ":gray-badge[pas d'alerte]"), textes(application.markdown)
    assert not contient(textes(application.markdown), ":red-badge[ALERTE]")


def test_l_encadre_lstm_dit_le_rang_parmi_les_variantes_lstm_sous_fd003():
    """Point 7 : sous FD003, "2e des 6 variantes LSTM (5 graines et leur moyenne)", verifie contre le fichier du 04h."""
    sauter_si_artefacts_absents()
    chemin = dd.chemin_resultats_test_04h("FD003")
    if not os.path.isfile(chemin):
        pytest.skip("docs/resultats/04h/04h_fd003_test.json absent")
    # rang calcule ici, a la main, depuis le fichier : 1 + nombre de graines strictement meilleures que la moyenne
    with open(chemin, encoding="utf-8") as fichier:
        metriques = json.load(fichier)["metriques_test"]
    rmse_moyenne = metriques["lstm_5_graines"]["rmse"]
    rang = 1
    nb_graines = 0
    for cle in metriques:
        if cle.startswith("lstm_g"):
            nb_graines = nb_graines + 1
            if metriques[cle]["rmse"] < rmse_moyenne:
                rang = rang + 1
    assert (rang, nb_graines) == (2, 5)
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.switch_page("vues/comparaison.py").run()
    application.selectbox(key="comparaison_sous_jeu").select("FD003").run()
    assert len(application.exception) == 0
    attendu = f"{rang}e des {nb_graines + 1} variantes LSTM ({nb_graines} graines et leur moyenne)"
    assert contient(textes(application.caption), attendu), textes(application.caption)
    assert not contient(textes(application.caption), "arrive 2e sur 6")


# ---------------------------------------------------------------------------------------------------
# Presentation : en-tete, pied de page, chiffres cles, 5e page facultative
# ---------------------------------------------------------------------------------------------------

def test_entete_et_pied_de_page_suivent_le_sous_jeu_choisi():
    """L'en-tete commun nomme le produit et le sous-jeu courant (qui suit le selecteur) ; le pied de page cite la version et les documents."""
    sauter_si_artefacts_absents()
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    assert len(application.exception) == 0
    assert contient(textes(application.markdown), "**Aero Predict**"), textes(application.markdown)
    assert contient(textes(application.markdown), "Sous-jeu FD001"), textes(application.markdown)
    pied = ""
    for texte in textes(application.markdown):
        if "version du dépôt" in texte:
            pied = texte
    assert commun.DOCUMENT_README in pied and commun.DOCUMENT_MATRICE in pied, pied
    assert commun.version_depot() in pied, pied
    # le choix d'un autre sous-jeu change le badge de l'en-tete a la relance
    application.selectbox(key="live_sous_jeu").select("FD002").run()
    assert len(application.exception) == 0
    assert contient(textes(application.markdown), "Sous-jeu FD002"), textes(application.markdown)
    assert not contient(textes(application.markdown), "Sous-jeu FD001")
    # le titre de la page reste le premier titre, et la ligne de statut reste unique
    assert application.title[0].value == "Tester un moteur"


def test_page_comparer_montre_les_chiffres_cles_lus_dans_le_tableau():
    """Les cartes de la page Comparer donnent le plus petit RMSE, le plus petit score NASA et le moins d'alertes manquees du tableau."""
    sauter_si_artefacts_absents()
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.switch_page("vues/comparaison.py").run()
    assert len(application.exception) == 0
    tableau = commun.comparaison("FD001")
    cartes = {}
    for metrique in application.metric:
        cartes[metrique.label] = metrique.value
    assert cartes["RMSE test le plus bas (cycles)"] == commun.fr(float(tableau["rmse"].min()), 2), cartes
    assert cartes["Score NASA test le plus bas"] == commun.fr(float(tableau["score_nasa"].min()), 0), cartes
    assert cartes["Moins d'alertes manquées"] == str(int(tableau["alertes_manquees"].min())), cartes
    assert cartes["Modèles comparés"] == str(len(tableau)), cartes


def test_l_application_marche_sans_le_fichier_de_la_cinquieme_page(monkeypatch):
    """La page « Estimer un nouveau moteur » n'est declaree que si app/vues/estimer.py existe : sans lui, l'application s'ouvre sans exception."""
    sauter_si_artefacts_absents()
    existe = os.path.exists

    def existe_sauf_estimer(chemin):
        """os.path.exists, mais qui declare absent le fichier de la cinquieme page."""
        if str(chemin).endswith("estimer.py"):
            return False
        return existe(chemin)

    monkeypatch.setattr(os.path, "exists", existe_sauf_estimer)
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    assert len(application.exception) == 0
    assert application.title[0].value == "Tester un moteur"


def test_le_badge_de_l_en_tete_survit_a_un_aller_retour_entre_pages():
    """Apres un passage par une autre page, l'en-tete montre le sous-jeu du selecteur de la page retrouvee (valeur gardee)."""
    sauter_si_artefacts_absents()
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    # Tester un moteur sur FD002, puis Comparer, puis retour a Tester
    application.selectbox(key="live_sous_jeu").select("FD002").run()
    application.switch_page("vues/comparaison.py").run()
    application.switch_page("vues/prediction_en_direct.py").run()
    assert len(application.exception) == 0
    assert application.selectbox(key="live_sous_jeu").value == "FD002"
    assert contient(textes(application.markdown), "Sous-jeu FD002"), textes(application.markdown)
    assert not contient(textes(application.markdown), "Sous-jeu FD001")
    # Comparer sur FD003, puis Explorer, puis retour a Comparer
    application.switch_page("vues/comparaison.py").run()
    application.selectbox(key="comparaison_sous_jeu").select("FD003").run()
    application.switch_page("vues/exploration.py").run()
    application.switch_page("vues/comparaison.py").run()
    assert len(application.exception) == 0
    assert application.selectbox(key="comparaison_sous_jeu").value == "FD003"
    assert contient(textes(application.markdown), "Sous-jeu FD003"), textes(application.markdown)
    assert not contient(textes(application.markdown), "Sous-jeu FD001")


def lister_feuilles(bloc, feuilles):
    """Ajoute a `feuilles`, dans l'ordre d'affichage, les elements (non conteneurs) d'un bloc de l'arbre AppTest."""
    for enfant in bloc.children.values():
        if hasattr(enfant, "children"):
            lister_feuilles(enfant, feuilles)
        else:
            feuilles.append(enfant)


def test_la_rul_predite_se_lit_avant_les_reglages_de_la_page_tester():
    """Une fois un moteur tire, la premiere carte « RUL predite » precede le premier selecteur dans la page."""
    application = ouvrir_application()
    application.selectbox(key="live_numero").select(1).run()
    assert len(application.exception) == 0
    feuilles = []
    lister_feuilles(application.main, feuilles)  # elements de la page, dans l'ordre d'affichage
    assert len(feuilles) > 0
    position_rul = None
    position_selecteur = None
    for position in range(len(feuilles)):
        element = feuilles[position]
        if element.type == "metric" and element.label == "RUL prédite (cycles)" and position_rul is None:
            position_rul = position
        if element.type == "selectbox" and position_selecteur is None:
            position_selecteur = position
    assert position_rul is not None, "aucune carte « RUL prédite (cycles) »"
    assert position_selecteur is not None
    assert position_rul < position_selecteur, (position_rul, position_selecteur)
