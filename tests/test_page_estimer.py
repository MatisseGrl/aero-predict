"""
Test de la page "Estimer un nouveau moteur" (app/vues/estimer.py), SANS serveur : `streamlit.testing.v1.AppTest`.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_page_estimer.py

Ce qui est verifie : la page s'ouvre avec sa ligne de statut, un fichier d'un moteur de test donne une RUL, la case
« premier vol connu » decochee utilise le mode sans origine (cochee : origine connue), un fichier invalide donne un
message (jamais une exception), et, avec AERO_PREDICT_API_URL, le calcul passe par l'API (ici l'API en memoire, via
fastapi.testclient). Un test qui depend d'un modele absent se saute avec la commande qui le produit.
"""

import os
import sys

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import inference as inf  # noqa: E402  (xgboost avant torch, voir src/deep_learning.py)
from src import journal  # noqa: E402
from src import sans_origine as so  # noqa: E402
from api import principal  # noqa: E402
from tests.test_api import installer_un_modele_illisible, MODELE_ILLISIBLE  # noqa: E402  (deploiement de test a un modele illisible)
from tests.test_entrees_invalides import texte_moteur  # noqa: E402  (ecrit un moteur de test en texte C-MAPSS)

CHEMIN_APPLICATION = os.path.join(RACINE_DEPOT, "app", "tableau_de_bord.py")
PAGE = "vues/estimer.py"
DELAI_S = 180  # un chargement de modeles prend quelques secondes ; marge pour une machine lente


def sauter_si_modeles_absents(origine_connue):
    """Saute le test (avec la commande a lancer) si les modeles du mode demande manquent pour FD001."""
    if origine_connue:
        disponibles = principal.modeles_disponibles()[principal.MODE_ORIGINE_CONNUE]["FD001"]
        if len(disponibles) < len(inf.MODELES_INFERENCE):
            pytest.skip("modeles origine connue de FD001 incomplets (lancer python scripts/preparer_demo.py)")
    else:
        disponibles = principal.modeles_disponibles()[principal.MODE_SANS_ORIGINE]["FD001"]
        if len(disponibles) < len(so.MODELES_SANS_ORIGINE):
            pytest.skip("modeles sans origine de FD001 absents (lancer python scripts/entrainer_sans_origine.py)")


def ouvrir_page():
    """
    Lance l'application et ouvre la page "Estimer un nouveau moteur".

    Returns
    -------
    streamlit.testing.v1.AppTest
        L'application, sur la page d'estimation.
    """
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.switch_page(PAGE).run()
    return application


def lire_erreurs(application):
    """Les textes des messages d'erreur affiches par la page."""
    messages = []
    for erreur in application.error:
        messages.append(erreur.value)
    return messages


def envoyer_fichier(application, contenu, nom="moteur.txt"):
    """Televerse un fichier et clique sur « Estimer la RUL » ; renvoie l'application apres le calcul."""
    application.file_uploader(key="est_fichier").set_value((nom, contenu.encode("utf-8"), "text/plain"))
    application.run()
    application.button(key="est_estimer").click().run()
    return application


def test_la_page_s_ouvre_avec_sa_ligne_de_statut():
    """La page s'ouvre : titre, ligne de statut, case decochee par defaut, bouton inactif sans fichier, aucune erreur."""
    application = ouvrir_page()
    assert len(application.exception) == 0
    assert len(application.error) == 0
    assert application.title[0].value == "Estimer un nouveau moteur"
    legendes = []
    for legende in application.caption:
        legendes.append(legende.value)
    statut = ""
    for texte in legendes:
        if texte.startswith("Statut des éléments montrés"):
            statut = texte
    assert "fourni par un tiers" in statut and "réel" in statut and "préenregistré" in statut
    assert application.checkbox(key="est_origine").value is False  # fichier inconnu : premier vol non suppose connu
    assert application.button(key="est_estimer").disabled is True
    assert "sans origine" in application.info[0].value


def test_un_fichier_de_moteur_de_test_donne_une_rul():
    """Un moteur de FD001 envoye case decochee : mode sans origine, une carte par modele, RUL finies, rien en erreur."""
    sauter_si_modeles_absents(False)
    application = ouvrir_page()
    application.selectbox(key="est_sous_jeu").select("FD001").run()
    envoyer_fichier(application, texte_moteur("FD001", 3))
    assert len(application.exception) == 0
    assert lire_erreurs(application) == []
    resultat = application.session_state["est_resultat"]["resultat"]
    assert resultat["mode"] == "sans_origine"  # la case est decochee : seul ce mode est utilise
    assert len(resultat["modeles"]) == len(so.MODELES_SANS_ORIGINE)
    assert len(application.metric) == len(so.MODELES_SANS_ORIGINE)
    for cle in resultat["modeles"]:
        assert resultat["modeles"][cle]["rul"] >= 0
    assert application.button(key="est_estimer").disabled is False


def test_la_case_cochee_utilise_les_modeles_de_l_evaluation():
    """Case cochee : mode origine connue, les six modeles de l'evaluation repondent ; decochee : mode sans origine."""
    sauter_si_modeles_absents(True)
    application = ouvrir_page()
    application.selectbox(key="est_sous_jeu").select("FD001").run()
    application.checkbox(key="est_origine").check().run()
    assert "origine connue" in application.info[0].value
    envoyer_fichier(application, texte_moteur("FD001", 1))
    assert len(application.exception) == 0
    assert lire_erreurs(application) == []
    resultat = application.session_state["est_resultat"]["resultat"]
    assert resultat["mode"] == "origine_connue"
    assert len(resultat["modeles"]) == len(inf.MODELES_INFERENCE)


def test_un_fichier_invalide_donne_un_message():
    """Un fichier qui n'est pas un moteur C-MAPSS affiche le message de l'application, sans exception ni resultat."""
    application = ouvrir_page()
    application.selectbox(key="est_sous_jeu").select("FD001").run()
    envoyer_fichier(application, "bonjour", "mauvais.txt")
    assert len(application.exception) == 0
    messages = lire_erreurs(application)
    trouve = False
    for message in messages:
        if "valeurs au lieu de 26" in message:
            trouve = True
    assert trouve, messages
    assert "resultat" not in application.session_state["est_resultat"]


def test_avec_une_api_distante_le_calcul_passe_par_l_api(monkeypatch):
    """AERO_PREDICT_API_URL definie : la page appelle l'API (ici en memoire) et le dit ; un refus de l'API est affiche."""
    sauter_si_modeles_absents(False)
    api_en_memoire = TestClient(principal.app)
    appels = []

    def faux_post(adresse, **options):
        """Remplace httpx.post : renvoie la reponse de l'API en memoire et note l'adresse appelee."""
        appels.append(adresse)
        return api_en_memoire.post(adresse, **options)

    monkeypatch.setattr(httpx, "post", faux_post)
    monkeypatch.setenv("AERO_PREDICT_API_URL", "http://api.test")
    application = ouvrir_page()
    application.selectbox(key="est_sous_jeu").select("FD001").run()
    envoyer_fichier(application, texte_moteur("FD001", 3))
    assert len(application.exception) == 0
    assert lire_erreurs(application) == []
    assert appels == ["http://api.test/predire/fichier"]
    assert application.session_state["est_resultat"]["lieu"] == "API"
    textes = []
    for legende in application.caption:
        textes.append(legende.value)
    assert any_contient(textes, "API distante")
    envoyer_fichier(application, "bonjour", "mauvais.txt")
    assert any_contient(lire_erreurs(application), "valeurs au lieu de 26")


def test_les_intervalles_disent_leur_couverture_mesuree():
    """Chaque intervalle affiche son niveau et sa couverture mesuree sur le test (ou « non mesuree »), jamais un intervalle nu."""
    sauter_si_modeles_absents(True)
    application = ouvrir_page()
    application.selectbox(key="est_sous_jeu").select("FD001").run()
    application.checkbox(key="est_origine").check().run()
    envoyer_fichier(application, texte_moteur("FD001", 1))
    assert lire_erreurs(application) == []
    intervalles = []
    for legende in application.caption:
        if legende.value.startswith("Entre "):
            intervalles.append(legende.value)
    assert len(intervalles) >= 4  # 3 arbres + LSTM (la reference naive et le CNN 1D n'ont pas d'intervalle)
    for texte in intervalles:
        assert "couverture" in texte, texte
    assert not any_contient(intervalles, "non calibrée")  # le LSTM a lui aussi un intervalle calibre
    assert any_contient(intervalles, "calibré en validation croisée ; couverture mesurée sur le test")


def test_une_panne_du_calcul_n_affiche_pas_son_texte(monkeypatch):
    """Une ValueError venue d'une bibliotheque (chemin dans le texte) : message generique a l'ecran, detail au journal."""
    def calcul_en_panne(*arguments, **options):
        """Simule un bug interne dont le message cite un chemin du serveur."""
        raise ValueError("could not read /Users/secret/models/FD001__x.joblib")

    monkeypatch.setattr(principal, "predire_contenu", calcul_en_panne)
    application = ouvrir_page()
    application.selectbox(key="est_sous_jeu").select("FD001").run()
    envoyer_fichier(application, texte_moteur("FD001", 1))
    assert len(application.exception) == 0
    messages = lire_erreurs(application)
    assert any_contient(messages, "Erreur interne")
    assert not any_contient(messages, "secret")
    types = []
    for evenement in journal.lire_derniers(20):
        types.append(evenement["type"])
    assert "erreur_serveur" in types


def test_une_reponse_inattendue_de_l_api_donne_un_message(monkeypatch):
    """AERO_PREDICT_API_URL pointe vers un autre service (200 sans le bon format) : message clair, pas de trace."""
    def faux_post(adresse, **options):
        """Remplace httpx.post : un autre service repond 200 avec un JSON qui n'est pas le notre."""
        return httpx.Response(200, json={"bonjour": "monde"})

    monkeypatch.setattr(httpx, "post", faux_post)
    monkeypatch.setenv("AERO_PREDICT_API_URL", "http://autre.test")
    application = ouvrir_page()
    envoyer_fichier(application, texte_moteur("FD001", 1))
    assert len(application.exception) == 0
    assert any_contient(lire_erreurs(application), "Réponse inattendue")


def textes_des_avertissements(application):
    """Les textes des avertissements (st.warning) affiches par la page."""
    textes = []
    for avertissement in application.warning:
        textes.append(avertissement.value)
    return textes


def test_un_modele_illisible_est_dit_a_l_ecran(tmp_path, monkeypatch):
    """Un modele sans origine illisible : la page affiche un avertissement qui le nomme, sans chemin, et « 1 modele(s) sur 1 »."""
    installer_un_modele_illisible(tmp_path, monkeypatch)
    application = ouvrir_page()
    application.selectbox(key="est_sous_jeu").select("FD001").run()
    envoyer_fichier(application, texte_moteur("FD001", 3))
    assert len(application.exception) == 0
    assert lire_erreurs(application) == []
    avertissements = textes_des_avertissements(application)
    assert any_contient(avertissements, so.LIBELLES[MODELE_ILLISIBLE]), avertissements
    assert not any_contient(avertissements, ".joblib")
    assert len(application.metric) == 1  # le modele valide repond seul, et la page ne le cache plus


def test_un_suivi_court_est_marque_peu_fiable_a_l_ecran():
    """Un moteur de 31 vols (sous NB_VOLS_MIN_FIABLE) : message d'erreur visible « peu fiable : N vols, au moins M », estimation quand meme."""
    sauter_si_modeles_absents(False)
    application = ouvrir_page()
    application.selectbox(key="est_sous_jeu").select("FD001").run()
    envoyer_fichier(application, texte_moteur("FD001", 1))  # le moteur 1 du test FD001 a 31 cycles
    assert len(application.exception) == 0
    messages = lire_erreurs(application)
    assert any_contient(messages, "Estimation peu fiable : 31 vols observés, au moins " + str(so.NB_VOLS_MIN_FIABLE)), messages
    assert len(application.metric) == len(so.MODELES_SANS_ORIGINE)  # l'estimation reste affichee, avec la marque
    envoyer_fichier(application, texte_moteur("FD001", 3))  # 126 vols : plus de marque
    assert not any_contient(lire_erreurs(application), "peu fiable")


def test_changer_un_reglage_efface_le_resultat_affiche():
    """Apres un calcul, changer le seuil, la case du premier vol ou le sous-jeu efface le resultat : aucun chiffre perime a l'ecran."""
    sauter_si_modeles_absents(False)
    application = ouvrir_page()
    application.selectbox(key="est_sous_jeu").select("FD001").run()
    envoyer_fichier(application, texte_moteur("FD001", 3))
    assert len(application.metric) == len(so.MODELES_SANS_ORIGINE)
    application.number_input(key="est_seuil").set_value(2.0).run()  # le seuil change : l'ancien « alerte » ne vaut plus
    assert "est_resultat" not in application.session_state
    assert len(application.metric) == 0
    application.button(key="est_estimer").click().run()  # on recalcule : le resultat revient avec le nouveau seuil
    assert application.session_state["est_resultat"]["resultat"]["seuil_alerte"] == 2.0
    assert len(application.metric) == len(so.MODELES_SANS_ORIGINE)
    application.selectbox(key="est_sous_jeu").select("FD002").run()
    assert len(application.metric) == 0
    application.selectbox(key="est_sous_jeu").select("FD001").run()
    application.button(key="est_estimer").click().run()
    assert len(application.metric) == len(so.MODELES_SANS_ORIGINE)
    application.checkbox(key="est_origine").check().run()
    assert len(application.metric) == 0


def any_contient(textes, morceau):
    """Vrai si un des textes contient le morceau (boucle explicite)."""
    for texte in textes:
        if morceau in texte:
            return True
    return False
