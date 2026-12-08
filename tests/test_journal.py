"""
Tests du journal d'evenements (src/journal.py) et de son branchement (src/inference.py, page "Tester un moteur").

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_journal.py

Les tests du journal lui-meme n'ont besoin d'aucun modele : le journal est redirige vers un dossier temporaire
(variable AERO_PREDICT_DOSSIER_JOURNAL) et les modeles sont remplaces par des fonctions factices. Les deux tests de
la page (AppTest, sans serveur) ont besoin des modeles de models/ : s'ils manquent, ils sont sautes avec la
commande a lancer (comme tests/test_application.py).
"""

import datetime
import hashlib
import os
import sys
import warnings

import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import inference as inf  # noqa: E402  (xgboost avant torch, voir src/deep_learning.py)
from src import alertes  # noqa: E402
from src import journal  # noqa: E402
from tests.test_application import ouvrir_application  # noqa: E402  (saute le test si les modeles manquent)
from tests.test_entrees_invalides import texte_moteur  # noqa: E402  (ecrit un moteur de test en texte C-MAPSS)


@pytest.fixture
def dossier_journal(tmp_path, monkeypatch):
    """Redirige le journal vers un dossier temporaire et renvoie son chemin (rien n'est ecrit dans sorties/)."""
    dossier = str(tmp_path / "journal")
    monkeypatch.setenv(journal.VARIABLE_ENV_DOSSIER, dossier)
    return dossier


@pytest.fixture
def inference_factice(monkeypatch):
    """Un objet d'inference sans modele reel : preparation sans effet, un seul modele qui predit toujours 42."""
    monkeypatch.setattr(inf, "appliquer_preparation", lambda contexte, recues: recues)
    monkeypatch.setattr(inf, "predire_un_modele", lambda entree, preparees: 42.0)
    return {"sous_jeu": "FD001", "modeles": {"xgboost_phase3": {}}, "contexte": None}


def verifier_champs(evenement, type_attendu):
    """Verifie qu'un evenement a un horodatage ISO lisible, le bon type et tous les champs obligatoires de son type."""
    assert evenement["type"] == type_attendu
    datetime.datetime.fromisoformat(evenement["horodatage"])  # leve une erreur si le format n'est pas ISO 8601
    for champ in journal.CHAMPS_OBLIGATOIRES[type_attendu]:
        assert champ in evenement, f"champ {champ!r} absent de l'evenement {type_attendu}"


def test_chaque_type_d_evenement_porte_ses_champs(dossier_journal, inference_factice, monkeypatch):
    """Les quatre types (chargement, prediction, alerte, entree refusee) sont ecrits, avec tous leurs champs obligatoires."""
    # chargement : aucun modele reel (le nom demande est inconnu, donc "indisponible" avec sa raison)
    monkeypatch.setattr(inf, "preparer_contexte", lambda sous_jeu: {})
    monkeypatch.setattr(inf, "contexte_leger", lambda contexte: {})
    inf.charger_modeles("FD001", modeles=["modele_bidon"])
    # prediction : un evenement pour le modele predit
    mesures = inf.lire_fichier_mesures(texte_moteur(nb_cycles=3), "FD001")
    inf.predire_au_cycle(inference_factice, mesures, 3, moteur=7)
    # alerte et entree refusee
    journal.enregistrer_alerte("FD001", 7, 3, "xgboost_phase3", 20.0, 15.0, 30.0)
    journal.enregistrer("entree_refusee", {"message": "Le fichier est vide."})

    evenements = journal.lire_derniers(10)
    assert len(evenements) == 4
    ordre = ["chargement_modeles", "prediction", "alerte", "entree_refusee"]
    for position in range(4):
        verifier_champs(evenements[position], ordre[position])
    assert "modele_bidon" in evenements[0]["modeles_indisponibles"]  # la raison est journalisee avec le modele
    assert evenements[1]["rul_predite"] == 42.0
    assert evenements[1]["moteur"] == 7


def empreinte_attendue(chemin):
    """Les 8 premiers caracteres du SHA-256 d'un fichier, calcules ici d'un seul bloc (independamment du code teste)."""
    with open(chemin, "rb") as fichier:
        octets = fichier.read()
    return hashlib.sha256(octets).hexdigest()[:8]


def test_empreinte_courte_d_un_fichier(tmp_path):
    """L'empreinte est les 8 premiers caracteres du SHA-256 ; un fichier absent donne "illisible" sans exception."""
    chemin = tmp_path / "poids.pt"
    chemin.write_bytes(b"abc")
    assert inf.empreinte_fichier(str(chemin)) == "ba7816bf"  # SHA-256 de "abc" : ba7816bf8f01cfea...
    assert inf.empreinte_fichier(str(tmp_path / "absent.pt")) == "illisible"


def test_lister_artefacts_un_fichier_par_graine(tmp_path):
    """Un modele a arbres donne 1 fichier, un ensemble de reseaux en donne un par graine, chacun avec son empreinte."""
    arbres = tmp_path / "FD001__xgboost_phase3.joblib"
    arbres.write_bytes(b"arbres")
    poids = []
    for graine in [42, 43]:
        chemin = tmp_path / f"FD001__lstm_g{graine}.pt"
        chemin.write_bytes(b"poids " + str(graine).encode())
        poids.append(str(chemin))
    disponibles = {
        "xgboost_phase3": {"chemin": str(arbres)},
        "lstm": {"chemin": poids[0], "chemins": poids},
    }
    artefacts = inf.lister_artefacts_lus(disponibles)
    assert len(artefacts) == 3
    assert artefacts[0]["modele"] == "xgboost_phase3"
    assert artefacts[0]["sha256_8"] == empreinte_attendue(str(arbres))
    assert artefacts[1]["fichier"].endswith("FD001__lstm_g42.pt")
    assert artefacts[2]["fichier"].endswith("FD001__lstm_g43.pt")
    assert artefacts[1]["sha256_8"] != artefacts[2]["sha256_8"]  # deux fichiers differents, deux empreintes


def test_chargement_journalise_les_fichiers_lus_et_leurs_empreintes(dossier_journal):
    """
    Un vrai chargement de FD001 (XGBoost + LSTM) ecrit la liste des fichiers lus avec leur empreinte, recalculee ici.

    Surcout mesure aussi : le calcul des empreintes (quelques centiemes de seconde) reste tres inferieur au
    chargement lui-meme (preparation du contexte, K-Means, lecture des modeles).
    """
    chemin_arbres = inf.chemin_artefact_arbres("FD001", "xgboost_phase3")
    if not os.path.exists(chemin_arbres) or not os.path.exists(inf.chemin_poids_reseau("FD001", "lstm")):
        pytest.skip("modeles de FD001 absents (lancer python scripts/preparer_demo.py)")
    inference = inf.charger_modeles("FD001", modeles=["xgboost_phase3", "lstm"], entrainer_si_absent=False, sauvegarder=False)
    assert list(inference["modeles"]) == ["xgboost_phase3", "lstm"]

    evenement = journal.lire_derniers(1)[0]
    verifier_champs(evenement, "chargement_modeles")
    fichiers = evenement["fichiers_artefacts"]
    assert len(fichiers) == 1 + len(inf.graines_reseau("FD001", "lstm"))  # 1 modele a arbres + 1 fichier par graine
    chemins_attendus = [chemin_arbres] + inf.chemins_poids_reseau("FD001", "lstm")
    for position in range(len(fichiers)):
        assert fichiers[position]["fichier"] == inf.chemin_lisible(chemins_attendus[position])
        assert len(fichiers[position]["sha256_8"]) == 8
        assert fichiers[position]["sha256_8"] == empreinte_attendue(chemins_attendus[position])
    assert inference["duree_empreintes_s"] < inference["duree_chargement_s"]


def test_modele_entraine_en_memoire_n_a_pas_d_empreinte_de_fichier(tmp_path):
    """Un modele marque "en_memoire" (entraine ici, fichier absent ou perime) n'affiche pas l'empreinte d'un fichier non lu."""
    fichier_perime = tmp_path / "FD001__reference_naive.joblib"
    fichier_perime.write_bytes(b"ancien artefact")
    disponibles = {"reference_naive": {"chemin": str(fichier_perime), "en_memoire": True}}
    artefacts = inf.lister_artefacts_lus(disponibles)
    assert len(artefacts) == 1
    assert artefacts[0]["sha256_8"] == "entraîné en mémoire"
    assert artefacts[0]["sha256_8"] != empreinte_attendue(str(fichier_perime))


def test_chargement_reel_en_memoire_est_journalise_comme_tel(dossier_journal, tmp_path, monkeypatch):
    """Dossier de modeles vide, entrainement autorise sans sauvegarde : le journal ne pretend pas qu'un fichier a ete lu."""
    monkeypatch.setenv(inf.VARIABLE_ENV_DOSSIER_MODELES, str(tmp_path))
    inference = inf.charger_modeles("FD001", modeles=["reference_naive"], entrainer_si_absent=True, sauvegarder=False)
    # clone neuf : l'entrainement a besoin du choix des variables (sorties/resultats/, non versionne) : test saute, avec la raison
    if "reference_naive" not in inference["modeles"]:
        pytest.skip(f"FD001/reference_naive : {inference['indisponibles'].get('reference_naive')}")
    assert inference["modeles"]["reference_naive"]["en_memoire"] is True
    evenement = journal.lire_derniers(1)[0]
    assert evenement["fichiers_artefacts"][0]["sha256_8"] == "entraîné en mémoire"
    assert not os.path.exists(inf.chemin_artefact_arbres("FD001", "reference_naive"))  # rien n'a ete ecrit


def test_chargement_sans_modele_a_une_liste_de_fichiers_vide(dossier_journal, monkeypatch):
    """Aucun modele disponible : "fichiers_artefacts" est present et vide (le champ est obligatoire)."""
    monkeypatch.setattr(inf, "preparer_contexte", lambda sous_jeu: {})
    monkeypatch.setattr(inf, "contexte_leger", lambda contexte: {})
    inf.charger_modeles("FD001", modeles=["modele_bidon"])
    evenement = journal.lire_derniers(1)[0]
    assert evenement["fichiers_artefacts"] == []


def test_prediction_sans_moteur_n_ecrit_rien(dossier_journal, inference_factice):
    """Sans nom de moteur (preuve anti-triche, evaluation, tests), predire_au_cycle ne remplit pas le journal."""
    mesures = inf.lire_fichier_mesures(texte_moteur(nb_cycles=3), "FD001")
    inf.predire_au_cycle(inference_factice, mesures, 3)
    assert journal.lire_derniers(10) == []


def test_alerte_declenchee_va_dans_la_boite_gmao_pas_l_autre(dossier_journal):
    """Une RUL predite <= seuil arrive dans la boite GMAO (avec son statut) ; au-dessus du seuil, rien n'y arrive."""
    declenchee = journal.enregistrer_alerte("FD001", 5, 100, "lstm", 25.0, 40.0, 30.0)  # 25 <= 30 : alerte
    non_declenchee = journal.enregistrer_alerte("FD001", 5, 101, "lstm", 31.0, 40.0, 30.0)  # 31 > 30 : rien
    assert declenchee is True
    assert non_declenchee is False
    assert journal.enregistrer_alerte("FD001", 5, 102, "lstm", 30.0, 40.0, 30.0) is True  # cas limite : 30 == seuil, alerte
    boite = journal.lire_derniers(10, journal.chemin_boite_gmao())
    assert len(boite) == 2  # l'alerte a 25 et celle du cas limite a 30, pas celle a 31
    verifier_champs(boite[0], "alerte")
    assert boite[0]["cycle"] == 100
    assert boite[0]["statut"] == "fausse alerte"  # predite 25 <= 30 mais vraie 40 > 30
    # le journal general ne contient que les alertes declenchees, lui aussi
    assert len(journal.lire_derniers(10)) == 2


def test_alerte_sans_vraie_rul_a_un_statut_explicite(dossier_journal):
    """Fichier importe sans RUL vraie : l'alerte est quand meme journalisee, avec le statut "vérité inconnue"."""
    journal.enregistrer_alerte("FD001", "fichier importé", 10, "xgboost_phase3", 12.0, None, 30.0)
    boite = journal.lire_derniers(10, journal.chemin_boite_gmao())
    assert boite[0]["statut"] == journal.STATUT_VERITE_INCONNUE


def test_dossier_non_inscriptible_ne_fait_pas_echouer_la_prediction(tmp_path, monkeypatch, inference_factice):
    """Le dossier du journal ne peut pas etre cree : un avertissement (une fois), et la prediction reussit quand meme."""
    fichier = tmp_path / "un_fichier"
    fichier.write_text("je ne suis pas un dossier")
    monkeypatch.setenv(journal.VARIABLE_ENV_DOSSIER, str(fichier / "journal"))  # un fichier ne peut pas avoir de sous-dossier
    mesures = inf.lire_fichier_mesures(texte_moteur(nb_cycles=3), "FD001")
    with pytest.warns(RuntimeWarning, match="Journal désactivé|Journal desactive"):
        resultat = inf.predire_au_cycle(inference_factice, mesures, 3, moteur=1)
    assert resultat["predictions"]["xgboost_phase3"] == 42.0
    # deuxieme prediction : plus aucun avertissement (une seule fois, grace au cache), toujours aucun echec
    with warnings.catch_warnings(record=True) as recus:
        warnings.simplefilter("always")  # sans ce filtre, Python masquerait deja un avertissement repete
        inf.predire_au_cycle(inference_factice, mesures, 2, moteur=1)
    assert len(recus) == 0
    assert journal.lire_derniers(10) == []


def test_lire_les_n_derniers_evenements_dans_l_ordre(dossier_journal):
    """Apres 5 evenements numerotes, relire les 3 derniers rend les evenements 3, 4, 5, du plus ancien au plus recent."""
    for numero in range(1, 6):
        journal.enregistrer("entree_refusee", {"message": f"essai {numero}"})
    derniers = journal.lire_derniers(3)
    messages = []
    for evenement in derniers:
        messages.append(evenement["message"])
    assert messages == ["essai 3", "essai 4", "essai 5"]
    assert len(journal.lire_derniers(100)) == 5  # n plus grand que le fichier : tout, sans erreur


# ---------------------------------------------------------------------------------------------------
# Page "Tester un moteur" (AppTest, modeles de models/ necessaires)
# ---------------------------------------------------------------------------------------------------

def choisir_moteur_1(application):
    """Selectionne FD001, le seul modele XGBoost et le moteur n° 1, sans alerte possible (seuil 5 cycles)."""
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    application.multiselect(key="live_modeles").set_value(["xgboost_phase3"]).run()
    application.slider(key="seuil_alerte").set_value(5).run()
    application.selectbox(key="live_numero").select(1).run()


def test_encadre_journal_apres_une_prediction_sans_doublon(dossier_journal):
    """Apres 5 cycles recus, l'encadre "Journal en direct" existe et le journal compte 5 predictions ; un rafraichissement n'en ajoute pas."""
    application = ouvrir_application()  # saute le test si les modeles manquent
    choisir_moteur_1(application)
    application.session_state["live_cycle"] = 5  # 5 vols recus (pas de minuteur de lecture sans navigateur)
    application.run()
    assert len(application.exception) == 0
    libelles = []
    for encadre in application.expander:
        libelles.append(encadre.label)
    assert "Journal en direct" in libelles

    def compter_predictions():
        """Nombre d'evenements "prediction" du moteur 1 dans le journal."""
        nombre = 0
        for evenement in journal.lire_derniers(1000):
            if evenement["type"] == "prediction" and evenement["moteur"] == 1:
                nombre = nombre + 1
        return nombre

    assert compter_predictions() == 5  # un par cycle (un seul modele coche)
    application.run()  # simple rafraichissement de l'ecran : meme (moteur, cycle, modele), rien de nouveau
    assert compter_predictions() == 5
    assert journal.lire_derniers(10, journal.chemin_boite_gmao()) == []  # seuil 5 : aucune alerte, boite vide


def test_fichier_refuse_est_journalise(dossier_journal):
    """Un fichier importe invalide affiche son message ET ajoute un evenement "entree_refusee" au journal."""
    application = ouvrir_application()
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    application.file_uploader(key="live_fichier").set_value(("mauvais.txt", b"bonjour", "text/plain"))
    application.button(key="live_importer").click().run()
    assert len(application.exception) == 0
    refus = []
    for evenement in journal.lire_derniers(100):
        if evenement["type"] == "entree_refusee":
            refus.append(evenement)
    assert len(refus) == 1
    verifier_champs(refus[0], "entree_refusee")
    assert "valeurs au lieu de 26" in refus[0]["message"]


def test_alerte_de_la_page_arrive_dans_la_boite_gmao(dossier_journal, monkeypatch):
    """Avec un modele qui predit 40 et un seuil de 100, chaque cycle declenche une alerte : boite GMAO remplie, statut connu."""
    application = ouvrir_application()
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    application.multiselect(key="live_modeles").set_value(["xgboost_phase3"]).run()
    application.slider(key="seuil_alerte").set_value(100).run()
    application.selectbox(key="live_numero").select(1).run()
    monkeypatch.setattr(inf, "predire_un_modele", lambda entree, preparees: 40.0)  # 40 <= 100 : alerte a chaque cycle
    application.session_state["live_cycle"] = 3
    application.run()
    assert len(application.exception) == 0
    boite = journal.lire_derniers(10, journal.chemin_boite_gmao())
    assert len(boite) == 3  # une ligne par cycle, pas une de plus apres calcul
    verifier_champs(boite[0], "alerte")
    assert boite[0]["moteur"] == 1
    assert boite[0]["cycle"] == 1
    statuts_connus = [alertes.STATUT_ALERTE_CORRECTE, alertes.STATUT_FAUSSE_ALERTE]
    assert boite[0]["statut"] in statuts_connus


def test_prediction_non_finie_est_journalisee(dossier_journal, monkeypatch):
    """Un modele qui renvoie NaN : la page oublie le moteur ET ajoute un evenement "entree_refusee" au journal."""
    application = ouvrir_application()
    application.selectbox(key="live_sous_jeu").select("FD001").run()
    application.selectbox(key="live_numero").select(1).run()
    monkeypatch.setattr(inf, "predire_un_modele", lambda entree, preparees: float("nan"))
    application.session_state["live_cycle"] = 2
    application.run()
    assert len(application.exception) == 0
    refus = []
    for evenement in journal.lire_derniers(100):
        if evenement["type"] == "entree_refusee":
            refus.append(evenement)
    assert len(refus) >= 1
    assert "inexploitable" in refus[0]["message"] or "non finie" in refus[0]["message"]
