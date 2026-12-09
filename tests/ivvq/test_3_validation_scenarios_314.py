"""
IVVQ, lettre V (deuxieme V) : VALIDATION, complement. Les scenarios de la fiche 314 joues sur l'ecran et l'API.

test_3_validation.py juge les DECISIONS du produit (alerter, classer, fiabiliser) sur la verite du terrain : la vraie RUL
publiee par la NASA dans data/RUL_FD00X.txt. Ce fichier-ci rejoue autrement la meme question « avons-nous construit le
BON produit ? » : il joue, de bout en bout, les scenarios de docs/livrables/314_scenarios_de_demonstration.md sur le vrai
produit, COMME LE JURY LES VERRA. L'application Streamlit est pilotee par `AppTest`, l'API FastAPI est interrogee par
`TestClient`, avec de vraies donnees C-MAPSS (data/). On y verifie le besoin de l'utilisateur (« voir l'alerte au bon
moment », « retrouver les criteres de succes », « etre servi malgre un modele abime »), pas le detail d'une fonction.

Regles : le jeu de test officiel sert seulement a COMPARER (RUL vraies lues dans data/RUL_FD00X.txt) ; ce fichier ne regle
aucun seuil ni aucun modele (les seuils 30, 18,91 et 1082,6 etaient deja ecrits) ; les moteurs sont ceux de la fiche 314
(FD001 moteur 34, FD002 moteur 100, FD003 moteur 50, FD004 moteur 25). Il n'y a pas de « scenario 3 » ici : la fiche 314 en
compte neuf, et ce fichier en rejoue sept (1, 2, 4, 5, 7, 8, 9 ; les scenarios 7 et 8 dans deux tests).

Deux tests sont des CONTROLES NEGATIFS : ils verifient que le produit ne se declenche pas quand il ne faut pas. VAL-A11
suit un moteur loin de la panne (FD001 moteur 1, vraie RUL 112) et verifie qu'aucune alerte n'est levee ; VAL-A16 envoie
le moteur 34 coupe au cycle 100 (vraie RUL 110) a la page « Estimer » et a l'API et verifie qu'aucune alerte n'est levee,
avec une estimation annoncee fiable.

Les JUGEMENTS sont rendus avec du code ecrit dans ce fichier, pas avec celui du produit : le statut d'alerte de chaque carte
(VAL-A10, VAL-A11, VAL-A14 : predite et vraie contre le seuil de 30) et le RMSE et le score NASA de VAL-A13 (boucles
explicites). Les libelles et les couleurs affiches viennent du produit, la DECISION est recalculee ici.

Les identifiants VAL-Annn (A pour automatique) ne se confondent pas avec les fiches humaines VAL-01... de
docs/recette/ivvq/3_validation.md.

Tests de ce fichier :
- VAL-A10 « Le moteur 34 est suivi jusqu'a son dernier vol : l'outil me previent-il a temps ? » (scenario 1)
- VAL-A11 « Mon moteur est loin de la panne : l'outil me laisse-t-il tranquille ? » (scenario 1, controle negatif)
- VAL-A12 « L'explication porte-t-elle sur la RUL que je vois a l'ecran ? » (scenario 2)
- VAL-A13 « Puis-je retrouver par l'API les criteres de succes et les chiffres publies ? » (scenario 4)
- VAL-A14 « Un moteur de chaque sous-jeu est-il suivi aussi bien dans l'application ? » (scenario 5, quatre cas)
- VAL-A15 « Moteur repris en cours de vie : meme reponse sur la page et par l'API ? » (scenarios 7 et 8)
- VAL-A16 « Moteur en cours de vie loin de la panne : pas de fausse alerte ? » (scenarios 7 et 8, controle negatif)
- VAL-A17 « Un modele abime : suis-je quand meme servi, et prevenu ? » (scenario 9)

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/ivvq/test_3_validation_scenarios_314.py

Sans artefacts (copie du depot avec seulement data/, models/04h/*.pt et models/sans_origine/*.joblib) : VAL-A13, VAL-A15,
VAL-A16 et VAL-A17 tournent (reseaux et modeles sans origine versionnes) ; VAL-A10, VAL-A11, VAL-A12 et VAL-A14 se sautent
avec la commande qui produit les arbres (python scripts/preparer_demo.py), car ils ont besoin des modeles de models/ et du
dossier sorties/.
"""

import base64
import datetime
import json
import math
import os
import re
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from tests.ivvq.conftest import (
    COMMANDE_PREPARATION,
    COMMANDE_SANS_ORIGINE,
    DOSSIER_DONNEES,
    MOTEUR_PROCHE_PANNE,
    MOTEUR_SAIN,
    RACINE_DEPOT,
    SEUIL_ALERTE,
)
from src import alertes  # noqa: E402
from src import contrat_predictions as contrat  # noqa: E402
from src import inference as inf  # noqa: E402  (xgboost avant torch, voir src/deep_learning.py)
from src import donnees_demo as dd  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import journal  # noqa: E402
from src import sans_origine as so  # noqa: E402
from api import principal  # noqa: E402
from app import commun  # noqa: E402
from tests.test_api import installer_un_modele_illisible, MODELE_ILLISIBLE  # noqa: E402  (deploiement de test a un modele illisible)

CHEMIN_APPLICATION = os.path.join(RACINE_DEPOT, "app", "tableau_de_bord.py")
DELAI_S = 600  # un moteur de FD004 fait 486 vols : le calcul d'un suivi complet prend quelques dizaines de secondes
MODELES_PAR_DEFAUT = ["xgboost_phase3", "lstm", "cnn1d"]  # les trois modeles coches par defaut de la page "Tester un moteur"
SEUIL_RMSE_SC01 = 18.91  # SC-01 : RMSE de test de FD001 inferieur a 18,91
SEUIL_NASA_SC02 = 1082.6  # SC-02 : score NASA de test de FD001 inferieur a 1082,6
CYCLE_DEBUT_EN_COURS_DE_VIE = 11  # scenarios 7 a 9 : le suivi du moteur 34 commence au cycle 11


@pytest.fixture(autouse=True)
def calcul_local_seulement(monkeypatch):
    """Retire AERO_PREDICT_API_URL (une variable de shell ferait appeler une API distante au lieu du calcul local)."""
    monkeypatch.delenv("AERO_PREDICT_API_URL", raising=False)


# ---------------------------------------------------------------------------------------------------
# Outils : sauts propres, lecture des donnees brutes, pilotage des pages
# ---------------------------------------------------------------------------------------------------

def sauter_si_arbres_absents(sous_jeu):
    """Saute le test (avec la commande a lancer) si le modele a arbres ou le fichier de predictions du sous-jeu manque."""
    chemin = inf.chemin_artefact_arbres(sous_jeu, "xgboost_phase3")
    chemin_predictions = contrat.chemin_predictions(sous_jeu, "xgboost_phase3")  # suit AERO_PREDICT_DOSSIER_PREDICTIONS
    if not os.path.exists(chemin) or not os.path.exists(chemin_predictions):
        pytest.skip(f"modeles ou predictions de {sous_jeu} absents (lancer {COMMANDE_PREPARATION})")


def sauter_si_lstm_absent(sous_jeu="FD001"):
    """Saute le test si le LSTM « origine connue » du sous-jeu manque (les reseaux de models/04h/ sont versionnes)."""
    disponibles = principal.modeles_disponibles()[principal.MODE_ORIGINE_CONNUE][sous_jeu]
    if "lstm" not in disponibles:
        pytest.skip(f"LSTM de {sous_jeu} absent (lancer {COMMANDE_PREPARATION})")


def sauter_si_sans_origine_absente(sous_jeu="FD001"):
    """Saute le test si les modeles sans origine du sous-jeu manquent (avec la commande qui les produit)."""
    disponibles = principal.modeles_disponibles()[principal.MODE_SANS_ORIGINE][sous_jeu]
    if len(disponibles) < len(so.MODELES_SANS_ORIGINE):
        pytest.skip(f"modeles sans origine de {sous_jeu} absents (lancer {COMMANDE_SANS_ORIGINE})")


def lire_rul_fichier(sous_jeu, numero):
    """
    Lit, dans data/RUL_<sous_jeu>.txt, la RUL vraie au dernier cycle observe du moteur de test `numero` (ligne `numero`).

    Lecture directe du fichier brut, sans passer par le code du produit : c'est la verite que l'utilisateur peut verifier.
    """
    chemin = os.path.join(DOSSIER_DONNEES, f"RUL_{sous_jeu}.txt")
    with open(chemin, encoding="utf-8") as fichier:
        valeurs = fichier.read().split()  # un nombre par moteur, dans l'ordre des moteurs
    return float(valeurs[numero - 1])


def texte_moteur_en_cours_de_vie(sous_jeu, numero, cycle_debut, cycle_fin=None):
    """
    Les lignes d'un moteur de data/test_<sous_jeu>.txt du cycle `cycle_debut` au cycle `cycle_fin` (inclus), telles quelles.

    Sans `cycle_fin`, on va jusqu'au dernier cycle. Sans `cycle_fin`, c'est l'equivalent de la commande
    `awk '$1==34 && $2>=11' data/test_FD001.txt` de la fiche 314.
    """
    chemin = os.path.join(DOSSIER_DONNEES, f"test_{sous_jeu}.txt")
    gardees = []
    with open(chemin, encoding="utf-8") as fichier:
        for ligne in fichier:
            champs = ligne.split()
            if len(champs) == 0:
                continue
            if int(champs[0]) != numero:
                continue
            if int(champs[1]) < cycle_debut:
                continue
            if cycle_fin is not None and int(champs[1]) > cycle_fin:
                continue
            gardees.append(ligne.rstrip("\n"))
    assert len(gardees) > 0
    return "\n".join(gardees) + "\n"


def textes(elements):
    """Liste les textes (.value) d'une liste d'elements Streamlit (markdown, erreurs, legendes, avertissements)."""
    resultat = []
    for element in elements:
        resultat.append(element.value)
    return resultat


def compter(liste_de_textes, morceau):
    """Compte combien de textes de la liste contiennent le morceau."""
    nombre = 0
    for texte in liste_de_textes:
        if morceau in texte:
            nombre = nombre + 1
    return nombre


def decoder_axe(valeurs):
    """Decode un axe plotly : liste simple, ou dict binaire {"dtype", "bdata"} (comme dans tests/test_application.py)."""
    if isinstance(valeurs, dict):
        octets = base64.b64decode(valeurs["bdata"])
        type_numpy = np.dtype(valeurs["dtype"])
        return list(np.frombuffer(octets, dtype=type_numpy))
    return list(valeurs)


def ouvrir_un_moteur(sous_jeu, numero, modeles=None, cycle=None):
    """Ouvre la page « Tester un moteur », choisit le moteur de test, coche les modeles, recoit `cycle` vols ; renvoie l'application."""
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.selectbox(key="live_sous_jeu").select(sous_jeu).run()
    application.selectbox(key="live_numero").select(numero).run()
    if modeles is not None:
        application.multiselect(key="live_modeles").set_value(modeles).run()
    if cycle is not None:
        application.session_state["live_cycle"] = cycle  # le minuteur de lecture n'existe pas sous AppTest
        application.run()
    assert len(application.exception) == 0
    return application


def ouvrir_page_estimer():
    """Lance l'application et ouvre la page « Estimer un nouveau moteur », sous-jeu FD001 choisi."""
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.switch_page("vues/estimer.py").run()
    application.selectbox(key="est_sous_jeu").select("FD001").run()
    return application


def envoyer_fichier_et_estimer(application, contenu):
    """Televerse le fichier (texte) dans la page « Estimer » puis clique sur « Estimer la RUL »."""
    application.file_uploader(key="est_fichier").set_value(("moteur.txt", contenu.encode("utf-8"), "text/plain"))
    application.run()
    application.button(key="est_estimer").click().run()
    assert len(application.exception) == 0


def poster_fichier(client, contenu, origine_connue):
    """POST /predire/fichier comme un client HTTP : fichier televerse, sous-jeu FD001, origine connue ou non."""
    texte_origine = "false"
    if origine_connue:
        texte_origine = "true"
    return client.post("/predire/fichier", files={"fichier": ("moteur.txt", contenu.encode("utf-8"), "text/plain")},
                       data={"sous_jeu": "FD001", "origine_connue": texte_origine})


def verifier_seule_erreur_l_alerte(application):
    """Verifie que le seul encadre rouge de la page est l'« Alerte maintenance » (ni refus de fichier, ni « peu fiable »)."""
    messages = textes(application.error)
    assert len(messages) == 1, messages
    assert "Alerte maintenance" in messages[0], messages


def verifier_predictions_finies(predictions, coches, nb_cycles):
    """Verifie que chaque modele coche a `nb_cycles` predictions, TOUTES finies et positives ou nulles (pas seulement la derniere)."""
    for modele in coches:
        assert len(predictions[modele]) == nb_cycles, (modele, len(predictions[modele]))
        for cycle in range(1, nb_cycles + 1):
            valeur = predictions[modele][cycle - 1]
            assert math.isfinite(valeur) and valeur >= 0.0, (modele, cycle, valeur)


def verifier_ecarts_affiches(application, predictions, coches, nb_cycles, rul_vraie):
    """Verifie que, apres « Reveler », chaque carte montre l'ecart (predite - vraie) a cote de la RUL predite (« +x,x vs vraie »)."""
    attendus = []
    for modele in coches:
        attendus.append(commun.fr_signe(predictions[modele][nb_cycles - 1] - rul_vraie) + " vs vraie")
    affiches = []
    for metrique in application.metric:
        if metrique.label == "RUL prédite (cycles)":
            affiches.append(metrique.delta)
    assert sorted(affiches) == sorted(attendus), (affiches, attendus)


def statut_recalcule(rul_predite, rul_vraie, seuil):
    """
    Statut d'alerte d'une carte, recalcule ICI (sans src/alertes) : predite et vraie RUL contre le seuil.

    predite <= seuil et vraie <= seuil : alerte correcte ; predite <= seuil et vraie > seuil : fausse alerte ;
    predite > seuil et vraie <= seuil : alerte manquee ; sinon : rien a signaler.
    """
    alerte = rul_predite <= seuil
    necessaire = rul_vraie <= seuil
    if alerte and necessaire:
        return alertes.STATUT_ALERTE_CORRECTE
    if alerte and not necessaire:
        return alertes.STATUT_FAUSSE_ALERTE
    if necessaire:
        return alertes.STATUT_ALERTE_MANQUEE
    return alertes.STATUT_RIEN_A_SIGNALER


def verifier_badges_statuts(application, predictions, coches, nb_cycles, rul_vraie, seuil):
    """
    Verifie que les badges de statut affiches apres « Reveler » sont ceux que le TEST calcule, libelle par libelle.

    Pour chaque modele coche, le statut vient de `statut_recalcule` (RUL predite au dernier cycle, vraie RUL du fichier,
    seuil). Chaque libelle doit apparaitre exactement autant de fois que le calcul du test le prevoit (les quatre
    libelles sont comptes, donc un badge en trop ou en moins est vu). Renvoie la liste des statuts attendus.
    """
    attendus = []
    nombre_par_statut = {}
    for statut in dd.LIBELLES_STATUTS:
        nombre_par_statut[statut] = 0
    for modele in coches:
        statut = statut_recalcule(predictions[modele][nb_cycles - 1], rul_vraie, seuil)
        attendus.append(statut)
        nombre_par_statut[statut] = nombre_par_statut[statut] + 1
    for statut in dd.LIBELLES_STATUTS:
        badge = f":{commun.COULEURS_BADGES[statut]}-badge[{dd.LIBELLES_STATUTS[statut]}]"
        affiches = compter(textes(application.markdown), badge)
        assert affiches == nombre_par_statut[statut], (statut, affiches, nombre_par_statut, attendus)
    return attendus


def verifier_date_moteur_cycle_modele(evenement):
    """Verifie qu'un evenement du journal porte une date ISO lisible, un moteur, un cycle et un modele."""
    datetime.datetime.fromisoformat(evenement["horodatage"])  # leve une erreur si la date n'est pas ISO 8601
    assert evenement["moteur"] == MOTEUR_PROCHE_PANNE
    assert isinstance(evenement["cycle"], int) and evenement["cycle"] >= 1
    assert evenement["modele"] in MODELES_PAR_DEFAUT


def lire_nb_capteurs_decomposition():
    """Lit, dans app/vues/influence.py, le nombre de capteurs montres avant le regroupement « autres » (NB_CAPTEURS_DECOMPOSITION)."""
    chemin = os.path.join(RACINE_DEPOT, "app", "vues", "influence.py")
    with open(chemin, encoding="utf-8") as fichier:
        correspondance = re.search(r"^NB_CAPTEURS_DECOMPOSITION = (\d+)", fichier.read(), re.MULTILINE)
    assert correspondance is not None
    return int(correspondance.group(1))


def metriques_par_libelle(application):
    """Dictionnaire libelle -> valeur affichee des cartes (st.metric) de la page, ex. {"XGBoost sans origine": "2,9 cycles"}."""
    resultat = {}
    for metrique in application.metric:
        resultat[metrique.label] = metrique.value
    return resultat


# ---------------------------------------------------------------------------------------------------
# VAL-A10 (scenario 1) : suivi nominal jusqu'a l'alerte
# ---------------------------------------------------------------------------------------------------

def test_val_a10_suivi_nominal_jusqu_a_l_alerte():
    """
    VAL-A10 « Le moteur 34 est suivi jusqu'a son dernier vol : l'outil me previent-il a temps, et l'alerte est-elle
    juste ? »

    Scenario 1 de la fiche 314 (nominal). Exigences : IH-01, IH-03, IH-05, IH-07, PA-03, SE-04.
    Besoin : l'exploitant suit le moteur 34 de FD001 jusqu'a son dernier vol observe, voit une RUL pour chaque modele, peut
    reveler la vraie RUL et lit, sur chaque carte, que l'alerte etait JUSTE (la vraie RUL, 7, est sous le seuil de 30) ; la
    maintenance est prevenue : le journal garde les predictions et l'alerte, la boite de la GMAO simulee recoit l'alerte.
    Critere : toutes les RUL finies et >= 0 ; badge « ALERTE » sur chaque carte avant la revelation ; vraie RUL affichee =
    ligne 34 de data/RUL_FD001.txt, avec l'ecart a cote de chaque RUL predite ; badge « Alerte correcte » ; journal =
    exactement {1..203} x modeles coches, alertes du journal = boite GMAO, chacune avec date, moteur, cycle et modele.
    """
    sauter_si_arbres_absents("FD001")
    application = ouvrir_un_moteur("FD001", MOTEUR_PROCHE_PANNE)
    # modeles coches par defaut : ceux de la fiche 314 ; seuil par defaut : 30 cycles
    coches = list(application.multiselect(key="live_modeles").value)
    assert sorted(coches) == sorted(MODELES_PAR_DEFAUT), coches
    assert application.slider(key="seuil_alerte").value == alertes.SEUIL_ALERTE_DEFAUT
    # on amene le moteur a son dernier cycle observe (203 vols, comme la fiche)
    nb_cycles = inf.mesures_moteur_test("FD001", MOTEUR_PROCHE_PANNE)["nb_cycles"]
    assert nb_cycles == 203
    application.session_state["live_cycle"] = nb_cycles
    application.run()
    assert len(application.exception) == 0
    predictions = application.session_state["live_predictions"]
    verifier_predictions_finies(predictions, coches, nb_cycles)
    # sans la verite, chaque carte montre le badge rouge « ALERTE » (7 <= 30 : la RUL predite est sous le seuil)
    assert compter(textes(application.markdown), ":red-badge[ALERTE]") == len(coches), textes(application.markdown)
    assert compter(textes(application.markdown), "pas d'alerte") == 0
    # la verite est cachee tant qu'on ne la demande pas ; apres « Reveler », elle est celle du fichier officiel (7)
    assert compter(textes(application.markdown), "RUL vraie au cycle") == 0
    application.button(key="live_bouton_verite").click().run()
    assert len(application.exception) == 0
    rul_fichier = lire_rul_fichier("FD001", MOTEUR_PROCHE_PANNE)
    assert rul_fichier == 7.0
    phrase = f"RUL vraie au cycle {nb_cycles} : {commun.fr(rul_fichier, 0)} cycles"
    assert compter(textes(application.markdown), phrase) >= 1, textes(application.markdown)
    verifier_ecarts_affiches(application, predictions, coches, nb_cycles, rul_fichier)
    # statuts recalcules par le test (predite et vraie contre 30) : les badges affiches doivent etre ceux-la
    statuts = verifier_badges_statuts(application, predictions, coches, nb_cycles, rul_fichier, SEUIL_ALERTE)
    # 7 <= 30 : l'alerte etait necessaire ; chaque carte doit dire « Alerte correcte » (et aucune « ALERTE MANQUEE »)
    for statut in statuts:
        assert statut == alertes.STATUT_ALERTE_CORRECTE, statuts
    # journal : une prediction par (cycle, modele) pour ce moteur, exactement {1..203} x modeles coches, sans doublon
    couples_predictions = []
    couples_alertes = []
    for evenement in journal.lire_derniers(100000):
        if evenement.get("moteur") != MOTEUR_PROCHE_PANNE or evenement.get("sous_jeu") != "FD001":
            continue
        verifier_date_moteur_cycle_modele(evenement)
        couple = (evenement["cycle"], evenement["modele"])
        if evenement["type"] == "prediction":
            couples_predictions.append(couple)
        if evenement["type"] == "alerte":
            couples_alertes.append(couple)
            assert evenement["seuil"] == alertes.SEUIL_ALERTE_DEFAUT
            assert evenement["statut"] in dd.LIBELLES_STATUTS
    attendus = set()
    for cycle in range(1, nb_cycles + 1):
        for modele in coches:
            attendus.add((cycle, modele))
    assert len(couples_predictions) == len(set(couples_predictions))  # aucun doublon
    assert set(couples_predictions) == attendus
    # la GMAO simulee recoit exactement les memes alertes que le journal, sans doublon, avec les memes champs
    couples_gmao = []
    for message in journal.lire_derniers(100000, journal.chemin_boite_gmao()):
        if message["moteur"] != MOTEUR_PROCHE_PANNE or message["sous_jeu"] != "FD001":
            continue
        assert message["type"] == "alerte"
        verifier_date_moteur_cycle_modele(message)
        couples_gmao.append((message["cycle"], message["modele"]))
    assert len(couples_alertes) == len(set(couples_alertes))
    assert len(couples_gmao) == len(set(couples_gmao))
    assert set(couples_alertes) == set(couples_gmao)
    # l'alerte du dernier cycle existe pour chaque modele coche, et elle est « alerte correcte » (vraie RUL 7 <= 30)
    for modele in coches:
        assert (nb_cycles, modele) in set(couples_gmao), modele
    for message in journal.lire_derniers(100000, journal.chemin_boite_gmao()):
        if message["cycle"] == nb_cycles:
            assert message["statut"] == alertes.STATUT_ALERTE_CORRECTE
            assert message["rul_predite"] == pytest.approx(predictions[message["modele"]][nb_cycles - 1], abs=0.01)


# ---------------------------------------------------------------------------------------------------
# VAL-A11 (scenario 1, controle negatif) : un moteur sain n'est pas envoye en maintenance
# ---------------------------------------------------------------------------------------------------

def test_val_a11_un_moteur_sain_n_est_pas_envoye_en_maintenance():
    """
    VAL-A11 « Mon moteur est loin de la panne : l'outil me laisse-t-il tranquille, sans fausse alerte ? »

    Scenario 1 de la fiche 314, controle negatif. Exigence : IH-07.
    Besoin : l'exploitant suit un moteur loin de la panne (FD001 moteur 1, vraie RUL 112 au dernier cycle, ligne 1 de
    data/RUL_FD001.txt) : le produit ne doit lui montrer aucune alerte, ni a l'ecran, ni dans le journal, ni dans la GMAO.
    Critere : avant la revelation, aucun badge rouge, un badge « pas d'alerte » par carte ; apres la revelation, « Rien a
    signaler » sur chaque carte, statut recalcule par le test (predite et vraie contre 30) ; aucun evenement « alerte » dans
    le journal pour ce moteur, boite de la GMAO simulee vide pour ce moteur (alors que les predictions, elles, sont journalisees).
    """
    sauter_si_arbres_absents("FD001")
    application = ouvrir_un_moteur("FD001", MOTEUR_SAIN)
    coches = list(application.multiselect(key="live_modeles").value)
    assert sorted(coches) == sorted(MODELES_PAR_DEFAUT), coches
    nb_cycles = inf.mesures_moteur_test("FD001", MOTEUR_SAIN)["nb_cycles"]
    application.session_state["live_cycle"] = nb_cycles
    application.run()
    assert len(application.exception) == 0
    predictions = application.session_state["live_predictions"]
    verifier_predictions_finies(predictions, coches, nb_cycles)
    # avant la revelation : aucun badge rouge (« ALERTE »), chaque carte dit « pas d'alerte »
    assert compter(textes(application.markdown), ":red-badge[") == 0, textes(application.markdown)
    assert compter(textes(application.markdown), "pas d'alerte") == len(coches), textes(application.markdown)
    # apres la revelation : la vraie RUL est 112 (ligne 1 du fichier), chaque carte dit « Rien a signaler »
    application.button(key="live_bouton_verite").click().run()
    assert len(application.exception) == 0
    rul_fichier = lire_rul_fichier("FD001", MOTEUR_SAIN)
    assert rul_fichier == 112.0
    phrase = f"RUL vraie au cycle {nb_cycles} : {commun.fr(rul_fichier, 0)} cycles"
    assert compter(textes(application.markdown), phrase) >= 1, textes(application.markdown)
    statuts = verifier_badges_statuts(application, predictions, coches, nb_cycles, rul_fichier, SEUIL_ALERTE)
    for statut in statuts:
        assert statut == alertes.STATUT_RIEN_A_SIGNALER, (statuts, predictions)
    # journal : les predictions sont bien tracees (le controle n'est pas vide), mais aucune alerte, ni dans la GMAO simulee
    couples_predictions = set()
    for evenement in journal.lire_derniers(100000):
        if evenement.get("moteur") != MOTEUR_SAIN or evenement.get("sous_jeu") != "FD001":
            continue
        assert evenement["type"] != "alerte", evenement
        if evenement["type"] == "prediction":
            couples_predictions.add((evenement["cycle"], evenement["modele"]))
    attendus = set()
    for cycle in range(1, nb_cycles + 1):
        for modele in coches:
            attendus.add((cycle, modele))
    assert couples_predictions == attendus
    for message in journal.lire_derniers(100000, journal.chemin_boite_gmao()):
        assert not (message["moteur"] == MOTEUR_SAIN and message["sous_jeu"] == "FD001"), message


# ---------------------------------------------------------------------------------------------------
# VAL-A12 (scenario 2) : l'explication porte sur la prediction affichee
# ---------------------------------------------------------------------------------------------------

def test_val_a12_l_explication_porte_sur_la_prediction_affichee():
    """
    VAL-A12 « L'explication que l'outil me montre porte-t-elle bien sur la RUL que je vois a l'ecran ? »

    Scenario 2 de la fiche 314 (valeur ajoutee, page « Expliquer une prediction »). Exigence : IH-08.
    Besoin : la decomposition montree a l'utilisateur explique BIEN la RUL qu'il voit sur « Tester un moteur » : valeur de
    base + somme des contributions des capteurs = la prediction expliquee, et cette prediction est la RUL XGBoost affichee
    pour le meme moteur (34 de FD001) au meme cycle (le dernier, 203, cycle explique par defaut).
    Critere : additivite a 1e-3 cycle (cascade et ecart annonce par la page) et egalite des deux affichages.
    """
    sauter_si_arbres_absents("FD001")
    nb_cycles = inf.mesures_moteur_test("FD001", MOTEUR_PROCHE_PANNE)["nb_cycles"]
    # la RUL XGBoost affichee sur « Tester un moteur » au dernier cycle (un seul modele coche : une seule carte)
    testeur = ouvrir_un_moteur("FD001", MOTEUR_PROCHE_PANNE, ["xgboost_phase3"], nb_cycles)
    cartes = []
    for metrique in testeur.metric:
        if metrique.label == "RUL prédite (cycles)":
            cartes.append(metrique.value)
    assert len(cartes) == 1, cartes
    rul_affichee = cartes[0]
    # la page d'explication, meme sous-jeu, meme moteur, modele XGBoost (modele par defaut)
    application = AppTest.from_file(CHEMIN_APPLICATION, default_timeout=DELAI_S)
    application.run()
    application.switch_page("vues/influence.py").run()
    application.selectbox(key="influence_sous_jeu").select("FD001").run()
    application.selectbox(key="influence_modele").select("xgboost_phase3").run()
    application.selectbox(key="influence_moteur").select(MOTEUR_PROCHE_PANNE).run()
    assert len(application.exception) == 0
    assert len(application.error) == 0
    # la page explique le dernier cycle observe : c'est le cycle de « Tester un moteur » ci-dessus
    assert application.slider(key=f"influence_cycle_FD001_{MOTEUR_PROCHE_PANNE}").value == nb_cycles
    cartes_page = metriques_par_libelle(application)
    # cascade : [valeur de base, NB_CAPTEURS barres de capteurs, « autres capteurs », total]
    figure = None
    for graphique in application.get("plotly_chart"):
        candidate = json.loads(graphique.proto.spec)
        if candidate["data"][0].get("type") == "waterfall":
            figure = candidate
    assert figure is not None
    etiquettes = list(figure["data"][0]["x"])
    paliers = decoder_axe(figure["data"][0]["y"])
    nb_capteurs = lire_nb_capteurs_decomposition()
    assert len(etiquettes) == nb_capteurs + 3, etiquettes
    assert etiquettes[0] == "valeur de base"
    assert etiquettes[-2] == "autres capteurs"
    barres = paliers[1:-2]  # les barres de capteurs seulement
    assert len(barres) == nb_capteurs
    noms_capteurs = etiquettes[1:-2]
    assert len(set(noms_capteurs)) == nb_capteurs  # capteurs distincts
    for nom in noms_capteurs:
        # de vraies variables du moteur (la page y laisse aussi le numero de cycle, `time_cycles`), pas un libelle vide
        assert nom.startswith("sensor_") or nom.startswith("op_setting_") or nom == "time_cycles", nom
    # tries par valeur absolue decroissante, comme la page le promet
    for position in range(len(barres) - 1):
        assert abs(float(barres[position])) >= abs(float(barres[position + 1])), barres
    # le total de la cascade, en pleine precision, est la prediction XGBoost calculee par « Tester un moteur » au meme cycle
    total = float(paliers[-1])
    rul_testeur = testeur.session_state["live_predictions"]["xgboost_phase3"][nb_cycles - 1]
    assert abs(total - rul_testeur) < 1e-3, (total, rul_testeur)
    # l'ecart d'additivite que la page annonce (legende) est lui aussi sous 1e-3 cycle
    ecarts = []
    for legende in application.caption:
        correspondance = re.search(r"écart de calcul : ([0-9.eE+-]+) cycle", legende.value)
        if correspondance is not None:
            ecarts.append(float(correspondance.group(1)))
    assert len(ecarts) == 1, textes(application.caption)
    assert ecarts[0] < 1e-3
    # la prediction expliquee EST la RUL affichee sur « Tester un moteur » (meme texte, meme arrondi)
    assert cartes_page["Prédiction affichée (cycles)"] == rul_affichee


# ---------------------------------------------------------------------------------------------------
# VAL-A13 (scenario 4) : un client de l'API retrouve les criteres de succes
# ---------------------------------------------------------------------------------------------------

def importer_le_rejeu():
    """Importe scripts/rejouer_pour_le_jury.py (le rejeu public des chiffres) ; son import ne lance rien."""
    dossier_scripts = os.path.join(RACINE_DEPOT, "scripts")
    if dossier_scripts not in sys.path:
        sys.path.insert(0, dossier_scripts)
    import rejouer_pour_le_jury  # noqa: E402
    return rejouer_pour_le_jury


def test_val_a13_un_client_de_l_api_retrouve_les_criteres_de_succes():
    """
    VAL-A13 « Sans acceder au code, puis-je retrouver par l'API les criteres de succes et les chiffres publies ? »

    Scenario 4 de la fiche 314 (mesure en direct), cote client de l'API. Exigences : SC-01, SC-02, CO-31, EX-20.
    Besoin : une personne sans acces au code interroge l'API pour les 100 moteurs de test de FD001 (GET /moteurs-test puis
    POST /predict, origine connue), garde la RUL du modele retenu (l'ensemble de 5 LSTM, cle « lstm »), recalcule RMSE et
    score NASA contre data/RUL_FD001.txt et retrouve les criteres de succes ET les chiffres publies.
    Critere : RMSE < 18,91 (SC-01), score NASA < 1082,6 (SC-02), et chiffres recalcules identiques, a l'arrondi du rapport
    pres, a ceux que scripts/rejouer_pour_le_jury.py considere comme publies pour le LSTM. RMSE et score NASA sont
    recalcules dans le test par des boucles explicites (sans src.evaluation, dont le resultat n'est qu'un recoupement).
    """
    sauter_si_lstm_absent("FD001")
    rejeu = importer_le_rejeu()
    client = TestClient(principal.app)
    vraies = []
    predites = []
    for numero in range(1, 101):  # les 100 moteurs de test de FD001
        reponse = client.get(f"/moteurs-test/FD001/{numero}")
        assert reponse.status_code == 200, reponse.text
        moteur = reponse.json()
        # la RUL vraie de l'API est celle du fichier (pas plafonnee a 125) : on garde pourtant la lecture directe du fichier
        rul_fichier = lire_rul_fichier("FD001", numero)
        assert moteur["rul_vraie_dernier_cycle"] == rul_fichier, (numero, moteur["rul_vraie_dernier_cycle"], rul_fichier)
        demande = {"sous_jeu": "FD001", "origine_connue": True, "mesures": moteur["mesures"]}
        prediction = client.post("/predict", json=demande)  # EX-20 : la route « POST /predict »
        assert prediction.status_code == 200, prediction.text
        corps = prediction.json()
        assert corps["mode"] == "origine_connue"
        assert "lstm" in corps["modeles"], corps["avertissements"]
        if numero == MOTEUR_PROCHE_PANNE:  # l'autre nom de la route rend la meme RUL LSTM
            francais = client.post("/predire", json=demande).json()
            assert francais["modeles"]["lstm"]["rul"] == corps["modeles"]["lstm"]["rul"]
        vraies.append(rul_fichier)
        predites.append(corps["modeles"]["lstm"]["rul"])
    assert len(predites) == 100
    # RMSE et score NASA recalcules ICI, par des boucles explicites (d = predite - vraie), sans src.evaluation
    somme_carres = 0.0
    valeur_nasa = 0.0
    for position in range(len(vraies)):
        ecart = predites[position] - vraies[position]
        somme_carres = somme_carres + ecart * ecart
        if ecart < 0:
            valeur_nasa = valeur_nasa + (math.exp(-ecart / 13.0) - 1.0)
        else:
            valeur_nasa = valeur_nasa + (math.exp(ecart / 10.0) - 1.0)
    valeur_rmse = math.sqrt(somme_carres / len(vraies))
    # les deux implementations (celle du test, celle du produit) donnent le meme chiffre
    assert valeur_rmse == pytest.approx(ev.rmse(vraies, predites), rel=1e-9)
    assert valeur_nasa == pytest.approx(ev.score_nasa(vraies, predites), rel=1e-9)
    # criteres de succes de la soutenance 1, retrouves par le client
    assert valeur_rmse < SEUIL_RMSE_SC01, valeur_rmse
    assert valeur_nasa < SEUIL_NASA_SC02, valeur_nasa
    # memes chiffres que ceux que le rejeu public tient pour publies (LSTM de 5 reseaux, meme fichier de RUL)
    comparaison = rejeu.comparer_au_publie(vraies, predites, rejeu.PUBLIE["FD001"]["lstm"])
    assert comparaison["verdict"] == rejeu.VERDICT_IDENTIQUE, comparaison
    assert round(valeur_rmse, 2) == rejeu.PUBLIE["FD001"]["lstm"]["rmse"]
    assert round(valeur_nasa, 1) == rejeu.PUBLIE["FD001"]["lstm"]["score_nasa"]


# ---------------------------------------------------------------------------------------------------
# VAL-A14 (scenario 5) : un moteur de chaque sous-jeu dans l'application
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sous_jeu, numero", [("FD001", 34), ("FD002", 100), ("FD003", 50), ("FD004", 25)])
def test_val_a14_un_moteur_de_chaque_sous_jeu_dans_l_application(sous_jeu, numero):
    """
    VAL-A14 « Le jury me demande un moteur d'un autre sous-jeu : l'application le suit-elle aussi bien ? »

    Scenario 5 de la fiche 314 (a la demande du jury). Exigences : IH-01, IH-05.
    Besoin : le jury choisit un sous-jeu et un moteur ; l'application suit le moteur jusqu'a son dernier vol, chaque
    modele coche donne une RUL exploitable, et la vraie RUL revelee est celle du fichier officiel du sous-jeu.
    Critere : les trois modeles par defaut sont la, sans avertissement « indisponible » ; toutes leurs RUL sont finies
    et >= 0 ; vraie RUL affichee = ligne du moteur dans data/RUL_<sous-jeu>.txt ; l'ecart a la vraie RUL est affiche ;
    le badge de statut de chaque carte est celui que le test recalcule (predite et vraie contre 30). C'est la JUSTESSE de
    l'affichage qui est verifiee (FD004 moteur 25 a des fausses alertes connues), pas l'absence de fausse alerte.
    """
    sauter_si_arbres_absents(sous_jeu)
    application = ouvrir_un_moteur(sous_jeu, numero)
    coches = list(application.multiselect(key="live_modeles").value)
    assert sorted(coches) == sorted(MODELES_PAR_DEFAUT), coches  # les trois modeles de la fiche, tous disponibles
    nb_cycles = inf.mesures_moteur_test(sous_jeu, numero)["nb_cycles"]
    application.session_state["live_cycle"] = nb_cycles
    application.run()
    assert len(application.exception) == 0
    assert compter(textes(application.warning), "indisponible") == 0, textes(application.warning)  # aucun modele absent ou illisible
    predictions = application.session_state["live_predictions"]
    verifier_predictions_finies(predictions, coches, nb_cycles)
    application.button(key="live_bouton_verite").click().run()
    assert len(application.exception) == 0
    rul_fichier = lire_rul_fichier(sous_jeu, numero)
    phrase = f"RUL vraie au cycle {nb_cycles} : {commun.fr(rul_fichier, 0)} cycles"
    assert compter(textes(application.markdown), phrase) >= 1, (phrase, textes(application.markdown))
    verifier_ecarts_affiches(application, predictions, coches, nb_cycles, rul_fichier)
    # ce que voit l'exploitant : les badges de statut sont ceux que le test recalcule (fausse alerte comprise, si elle existe)
    verifier_badges_statuts(application, predictions, coches, nb_cycles, rul_fichier, SEUIL_ALERTE)


# ---------------------------------------------------------------------------------------------------
# VAL-A15 et VAL-A16 (scenarios 7 et 8) : moteur en cours de vie, meme reponse a l'ecran et par l'API
# ---------------------------------------------------------------------------------------------------

def test_val_a15_moteur_en_cours_de_vie_meme_reponse_a_l_ecran_et_par_l_api():
    """
    VAL-A15 « Je reprends un moteur en cours de vie : ai-je la meme reponse sur la page et par l'API ? »

    Scenarios 7 (page « Estimer ») et 8 (API) de la fiche 314. Exigence : CO-31.
    Besoin : un moteur suivi depuis son cycle 11 (premier vol inconnu) recoit la meme estimation, et la meme decision
    d'alerte, qu'on passe par la page ou par l'API ; si l'on pretend que le premier vol est connu, le fichier est refuse avec
    le meme message des deux cotes.
    Critere : sans origine, memes RUL (exactes et affichees) et memes alertes ; l'alerte est bien levee (vraie RUL 7 <= 30) ;
    case cochee : refus « cycle 11 au lieu de 1 » a l'ecran et HTTP 422 avec le meme texte.
    """
    sauter_si_sans_origine_absente("FD001")
    contenu = texte_moteur_en_cours_de_vie("FD001", MOTEUR_PROCHE_PANNE, CYCLE_DEBUT_EN_COURS_DE_VIE)
    client = TestClient(principal.app)
    # --- a l'ecran : case « premier vol connu » decochee (c'est son etat par defaut)
    application = ouvrir_page_estimer()
    assert application.checkbox(key="est_origine").value is False
    envoyer_fichier_et_estimer(application, contenu)
    verifier_seule_erreur_l_alerte(application)
    ecran = application.session_state["est_resultat"]["resultat"]
    assert ecran["mode"] == principal.MODE_SANS_ORIGINE
    assert len(ecran["modeles"]) == len(so.MODELES_SANS_ORIGINE)
    affichees = metriques_par_libelle(application)
    # --- par l'API : meme fichier, meme sous-jeu, origine inconnue
    reponse = poster_fichier(client, contenu, False)
    assert reponse.status_code == 200, reponse.text
    api = reponse.json()
    assert api["mode"] == principal.MODE_SANS_ORIGINE
    assert sorted(api["modeles"].keys()) == sorted(ecran["modeles"].keys())
    nb_en_alerte = 0
    for cle in api["modeles"]:
        cote_api = api["modeles"][cle]
        cote_ecran = ecran["modeles"][cle]
        assert cote_ecran["rul"] == pytest.approx(cote_api["rul"], abs=1e-6), cle  # meme valeur exacte
        assert affichees[cote_api["nom"]] == f"{commun.fr(cote_api['rul'])} cycles", (cle, affichees)  # meme valeur lue a l'ecran
        assert cote_ecran["alerte"] == cote_api["alerte"], cle  # meme decision d'alerte
        if cote_api["alerte"]:
            nb_en_alerte = nb_en_alerte + 1
    # le besoin : la vraie RUL est 7 (<= 30), donc les deux modeles doivent lever l'alerte, sur la page comme dans l'API
    assert lire_rul_fichier("FD001", MOTEUR_PROCHE_PANNE) <= SEUIL_ALERTE
    assert nb_en_alerte == len(api["modeles"])
    assert api["nb_modeles_en_alerte"] == nb_en_alerte
    assert ecran["nb_modeles_en_alerte"] == nb_en_alerte
    phrase_alerte = f"Alerte maintenance : {nb_en_alerte} modèle(s) sur {len(api['modeles'])}"
    assert compter(textes(application.error), phrase_alerte) == 1, textes(application.error)
    assert api["cycle_final"] == 203
    assert ecran["cycle_final"] == 203
    # --- case cochee : le fichier ne commence pas au cycle 1, refus identique a l'ecran et dans l'API
    application.checkbox(key="est_origine").check().run()
    application.button(key="est_estimer").click().run()
    assert len(application.exception) == 0
    refus_ecran = textes(application.error)
    assert compter(refus_ecran, "cycle 11 au lieu de 1") == 1, refus_ecran
    assert "resultat" not in application.session_state["est_resultat"]
    refus_api = poster_fichier(client, contenu, True)
    assert refus_api.status_code == 422, refus_api.text
    detail = refus_api.json()["detail"]
    assert "cycle 11 au lieu de 1" in detail
    assert refus_ecran[0] == detail  # le meme message mot pour mot


def test_val_a16_un_moteur_en_cours_de_vie_loin_de_la_panne_n_alerte_pas():
    """
    VAL-A16 « Mon moteur repris en cours de vie est encore loin de la panne : l'outil evite-t-il la fausse alerte ? »

    Scenarios 7 (page « Estimer ») et 8 (API) de la fiche 314, controle negatif. Exigence : CO-31.
    Besoin : le moteur 34 de FD001 suivi du cycle 11 au cycle 100 seulement (90 vols, premier vol inconnu) est encore loin de
    la panne : sa vraie RUL au cycle 100 vaut 7 + (203 - 100) = 110 (RUL du fichier + cycles restants du moteur apres le
    cycle 100, calcule ici). Ni la page ni l'API ne doivent lever d'alerte, et l'estimation doit etre annoncee fiable.
    Critere : memes RUL des deux cotes, toutes au-dessus de 30 ; aucune alerte (page : pas d'encadre « Alerte maintenance » ;
    API : aucun modele en alerte ; journal : aucun evenement « alerte ») ; fiabilite : 90 vols pour un minimum de 54 (ecrit en
    dur ici) ; sous-jeu de la reponse FD001.
    """
    sauter_si_sans_origine_absente("FD001")
    cycle_fin = 100
    nb_vols_attendu = cycle_fin - CYCLE_DEBUT_EN_COURS_DE_VIE + 1
    assert nb_vols_attendu == 90
    nb_cycles_moteur = len(texte_moteur_en_cours_de_vie("FD001", MOTEUR_PROCHE_PANNE, 1).splitlines())
    rul_vraie = lire_rul_fichier("FD001", MOTEUR_PROCHE_PANNE) + (nb_cycles_moteur - cycle_fin)
    assert rul_vraie == 110.0, rul_vraie
    contenu = texte_moteur_en_cours_de_vie("FD001", MOTEUR_PROCHE_PANNE, CYCLE_DEBUT_EN_COURS_DE_VIE, cycle_fin)
    assert len(contenu.splitlines()) == nb_vols_attendu
    client = TestClient(principal.app)
    # --- a l'ecran
    application = ouvrir_page_estimer()
    assert application.checkbox(key="est_origine").value is False
    envoyer_fichier_et_estimer(application, contenu)
    assert compter(textes(application.error), "Alerte maintenance") == 0, textes(application.error)
    ecran = application.session_state["est_resultat"]["resultat"]
    assert ecran["mode"] == principal.MODE_SANS_ORIGINE
    assert ecran["cycle_final"] == cycle_fin
    affichees = metriques_par_libelle(application)
    # --- par l'API
    reponse = poster_fichier(client, contenu, False)
    assert reponse.status_code == 200, reponse.text
    api = reponse.json()
    assert api["mode"] == principal.MODE_SANS_ORIGINE
    assert api["sous_jeu"] == "FD001", api["sous_jeu"]
    assert api["cycle_final"] == cycle_fin
    assert sorted(api["modeles"].keys()) == sorted(ecran["modeles"].keys())
    assert len(api["modeles"]) == len(so.MODELES_SANS_ORIGINE)
    for cle in api["modeles"]:
        cote_api = api["modeles"][cle]
        cote_ecran = ecran["modeles"][cle]
        assert cote_ecran["rul"] == pytest.approx(cote_api["rul"], abs=1e-6), cle  # memes RUL des deux cotes
        assert affichees[cote_api["nom"]] == f"{commun.fr(cote_api['rul'])} cycles", (cle, affichees)
        assert cote_api["rul"] > SEUIL_ALERTE, (cle, cote_api["rul"])  # loin de la panne : au-dessus du seuil
        assert cote_api["alerte"] is False, (cle, cote_api)
        assert cote_ecran["alerte"] is False, (cle, cote_ecran)
    assert api["nb_modeles_en_alerte"] == 0
    assert ecran["nb_modeles_en_alerte"] == 0
    # --- fiabilite : 90 vols >= 54 (minimum ecrit en dur, pas relu dans so.NB_VOLS_MIN_FIABLE)
    assert api["fiabilite"]["nb_vols"] == nb_vols_attendu
    assert api["fiabilite"]["nb_vols"] >= 54
    assert api["fiabilite"]["fiable"] is True, api["fiabilite"]
    assert ecran["fiabilite"]["fiable"] is True, ecran["fiabilite"]
    # --- aucune alerte tracee, ni dans le journal ni dans la boite de la GMAO simulee
    for evenement in journal.lire_derniers(100000):
        assert evenement["type"] != "alerte", evenement
    assert journal.lire_derniers(100000, journal.chemin_boite_gmao()) == []


# ---------------------------------------------------------------------------------------------------
# VAL-A17 (scenario 9) : un modele illisible n'empeche ni l'ecran ni l'API
# ---------------------------------------------------------------------------------------------------

def test_val_a17_un_modele_illisible_n_empeche_ni_l_ecran_ni_l_api(tmp_path, monkeypatch):
    """
    VAL-A17 « Un modele du service est abime : suis-je quand meme servi, et prevenu ? »

    Scenario 9 (d) de la fiche 314 : modele abime. Exigence : CO-31.
    Besoin : si le XGBoost sans origine de FD001 est illisible (fichier remplace par du texte), l'utilisateur est quand meme
    servi par l'autre modele, est PREVENU (avertissement qui nomme le modele illisible), et l'etat du service le dit.
    Critere : la page affiche la RUL du LightGBM sans origine (celle d'un deploiement intact) et un avertissement qui nomme
    le modele ; l'API repond 200 avec la meme RUL et le meme avertissement ; GET /sante dit « degrade ».
    """
    sauter_si_sans_origine_absente("FD001")
    contenu = texte_moteur_en_cours_de_vie("FD001", MOTEUR_PROCHE_PANNE, CYCLE_DEBUT_EN_COURS_DE_VIE)
    # reference : la RUL du LightGBM sans origine dans un deploiement INTACT (avant d'abimer quoi que ce soit)
    intact = poster_fichier(TestClient(principal.app), contenu, False)
    assert intact.status_code == 200, intact.text
    rul_reference = intact.json()["modeles"]["lightgbm_sans_origine"]["rul"]
    nom_lightgbm = intact.json()["modeles"]["lightgbm_sans_origine"]["nom"]
    # deploiement de test : XGBoost sans origine de FD001 remplace par du texte, journal dans tmp_path
    installer_un_modele_illisible(tmp_path, monkeypatch)
    # --- a l'ecran
    application = ouvrir_page_estimer()
    envoyer_fichier_et_estimer(application, contenu)
    verifier_seule_erreur_l_alerte(application)
    ecran = application.session_state["est_resultat"]["resultat"]
    assert list(ecran["modeles"].keys()) == ["lightgbm_sans_origine"]
    assert ecran["modeles"]["lightgbm_sans_origine"]["rul"] == pytest.approx(rul_reference, abs=1e-6)
    assert metriques_par_libelle(application)[nom_lightgbm] == f"{commun.fr(rul_reference)} cycles"
    avertissements = textes(application.warning)
    assert compter(avertissements, so.LIBELLES[MODELE_ILLISIBLE]) >= 1, avertissements
    # --- par l'API
    client = TestClient(principal.app)
    reponse = poster_fichier(client, contenu, False)
    assert reponse.status_code == 200, reponse.text
    api = reponse.json()
    assert list(api["modeles"].keys()) == ["lightgbm_sans_origine"]
    assert api["modeles"]["lightgbm_sans_origine"]["rul"] == pytest.approx(rul_reference, abs=1e-6)
    assert compter(api["avertissements"], so.LIBELLES[MODELE_ILLISIBLE]) == 1, api["avertissements"]
    # --- l'etat du service le dit
    sante = client.get("/sante").json()
    assert sante["statut"] == "degrade"
    assert MODELE_ILLISIBLE in sante["illisibles"][principal.MODE_SANS_ORIGINE]["FD001"]
