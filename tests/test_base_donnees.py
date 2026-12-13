"""
Tests de la base de données SQLite (src/base_donnees.py) et de son usage par l'API (champ « suivi », /historique,
/supervision/lectures, bloc « base » de /sante, scripts/reinitialiser_base.py), SANS serveur.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_base_donnees.py

Ce qui est verifie :
- les contraintes de la base : cles etrangeres actives (une ligne orpheline est refusee), UNIQUE (id_moteur, cycle),
  UNIQUE (id_moteur, id_modele, cycle), 0 ou 1 alerte par prediction ;
- pas de doublon quand on rejoue deux fois le meme moteur ;
- un conflit de lecture (meme cycle, valeurs differentes) est refuse (409) et RIEN n'est ecrit ;
- AUCUNE prediction au cycle t n'utilise une lecture posterieure a t : on rejoue un moteur de FD001 par l'API avec
  « suivi », puis on recalcule chaque prediction a partir des SEULES lectures en base de cycle <= t ;
- sans « suivi », rien n'est ecrit et la reponse est celle d'avant ;
- l'honnetete de la reponse : « enregistre » n'est vrai que si tout ce qu'elle annonce est en base (la premiere prediction
  d'un cycle n'est jamais remplacee, et la reponse le dit) ;
- les bornes (base pleine, pagination, identifiants), la panne d'ecriture (200 quand meme), l'empreinte des modeles
  RELUE AU CHARGEMENT ;
- les routes /historique et /supervision/lectures (protections, 404), /sante (lecture seule) et le script de remise a zero.

La base est toujours un fichier de tmp_path (tests/conftest.py fixe AERO_PREDICT_BASE pour chaque test). Un test qui depend
d'un modele absent se saute avec la commande qui le produit.
"""

import os
import shutil
import sqlite3
import sys

import pytest
from fastapi.testclient import TestClient

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)
DOSSIER_SCRIPTS = os.path.join(RACINE_DEPOT, "scripts")
if DOSSIER_SCRIPTS not in sys.path:
    sys.path.insert(0, DOSSIER_SCRIPTS)

from src import base_donnees as bd  # noqa: E402
from src import inference as inf  # noqa: E402  (xgboost avant torch, voir src/deep_learning.py)
from src import journal  # noqa: E402
from src import sans_origine as so  # noqa: E402
from src.preprocessing import COLUMNS  # noqa: E402
from api import principal, securite  # noqa: E402
import reinitialiser_base  # noqa: E402

COMMANDE_PREPARATION = "python scripts/preparer_demo.py"
COMMANDE_SANS_ORIGINE = "python scripts/entrainer_sans_origine.py"
VARIABLES_SECURITE = [securite.VARIABLE_CLE_API, securite.VARIABLE_CLE_SUPERVISION, securite.VARIABLE_ENVIRONNEMENT,
                      securite.VARIABLE_LIMITE]
SUIVI = {"origine": "test_nasa", "reference": "FD001-1"}


@pytest.fixture(autouse=True)
def environnement_propre(monkeypatch):
    """Retire les variables de securite de l'environnement et remet a zero le limiteur, avant chaque test."""
    for nom in VARIABLES_SECURITE:
        monkeypatch.delenv(nom, raising=False)
    securite.LIMITEUR.reinitialiser()
    yield
    securite.LIMITEUR.reinitialiser()


def client():
    """Un client de test de l'API (sans serveur, sans reseau)."""
    return TestClient(principal.app)


def sauter_si_sans_origine_absente():
    """Saute le test si les modeles sans origine de FD001 manquent (avec la commande qui les produit)."""
    disponibles = principal.modeles_disponibles()[principal.MODE_SANS_ORIGINE]["FD001"]
    if len(disponibles) < len(so.MODELES_SANS_ORIGINE):
        pytest.skip(f"modeles sans origine de FD001 absents (lancer {COMMANDE_SANS_ORIGINE})")


def sauter_si_origine_absente():
    """Saute le test si les modeles « origine connue » de FD001 manquent (avec la commande qui les produit)."""
    disponibles = principal.modeles_disponibles()[principal.MODE_ORIGINE_CONNUE]["FD001"]
    if len(disponibles) < len(inf.MODELES_INFERENCE):
        pytest.skip(f"modeles origine connue de FD001 incomplets (lancer {COMMANDE_PREPARATION})")


def mesures_du_moteur(numero=1, cycle_fin=20):
    """Les lignes brutes des cycles 1..cycle_fin d'un moteur de test de FD001, lues par l'API elle-meme."""
    reponse = client().get(f"/moteurs-test/FD001/{numero}", params={"cycle_fin": cycle_fin})
    assert reponse.status_code == 200, reponse.text
    return reponse.json()["mesures"]


def envoyer(mesures, cycle, origine_connue=False, suivi=SUIVI, seuil=None):
    """Envoie a POST /predire les lignes des cycles 1..cycle (jamais le futur) ; sans « suivi » si suivi vaut None."""
    corps = {"sous_jeu": "FD001", "origine_connue": origine_connue, "mesures": mesures[:cycle]}
    if suivi is not None:
        corps["suivi"] = suivi
    if seuil is not None:
        corps["seuil_alerte"] = seuil
    return client().post("/predire", json=corps)


def lignes_factices(nb_cycles, decalage=0.0):
    """Des lectures synthetiques (sans modele) : cycle, 3 reglages et 21 capteurs, des valeurs qui dependent du cycle."""
    lectures = []
    for cycle in range(1, nb_cycles + 1):
        lecture = {"time_cycles": cycle}
        for position in range(len(bd.COLONNES_MESURES)):
            lecture[bd.COLONNES_MESURES[position]] = 100.0 + position + 0.1 * cycle + decalage
        lectures.append(lecture)
    return lectures


def prediction_factice(cle="xgboost_sans_origine", rul=50.0, alerte=False):
    """Une prediction synthetique (champs de `src.base_donnees.enregistrer_predictions`)."""
    if alerte:
        rul = 10.0  # l'alerte suit la RUL gardee en base : pour qu'elle existe, la RUL doit etre sous le seuil (30)
    return {"modele": {"cle": cle, "nom": cle, "mode": "sans_origine", "sous_jeu": "FD001", "empreinte_fichier": "abcd1234",
                       "commit": "test"},
            "rul_predite": rul, "borne_basse": rul - 5.0, "borne_haute": rul + 5.0, "nature_intervalle": "calibre",
            "fiable": True, "temps_ms": 1.5, "alerte": alerte}


def enregistrer_factice(nb_cycles=3, decalage=0.0, predictions=None, reference="FD001-1", origine="flux_simule"):
    """Enregistre un moteur synthetique avec `enregistrer_suivi` et renvoie son bilan."""
    if predictions is None:
        predictions = [prediction_factice()]
    suivi = {"origine": origine, "reference": reference}
    return bd.enregistrer_suivi(suivi, "FD001", False, lignes_factices(nb_cycles, decalage), nb_cycles, predictions, 30.0)


# ---------------------------------------------------------------------------------------------------
# Contraintes de la base
# ---------------------------------------------------------------------------------------------------

def test_la_base_est_dans_tmp_path(tmp_path):
    """conftest redirige la base : aucun test n'ecrit dans sorties/base/."""
    assert bd.chemin_base().startswith(str(tmp_path))


def test_cles_etrangeres_actives_refusent_une_ligne_orpheline():
    """PRAGMA foreign_keys vaut 1 a chaque connexion : une lecture ou une prediction sans moteur est refusee."""
    connexion = bd.connecter()
    try:
        assert connexion.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        colonnes = "id_moteur, cycle, " + ", ".join(bd.COLONNES_MESURES) + ", recue_le"
        marques = ", ".join(["?"] * (len(bd.COLONNES_MESURES) + 3))
        valeurs = [999, 1] + [0.0] * len(bd.COLONNES_MESURES) + ["2026-12-09"]
        with pytest.raises(sqlite3.IntegrityError):
            connexion.execute("INSERT INTO lecture (" + colonnes + ") VALUES (" + marques + ")", valeurs)
        with pytest.raises(sqlite3.IntegrityError):
            connexion.execute("INSERT INTO prediction (id_moteur, id_modele, cycle, rul_predite, calculee_le) "
                              "VALUES (999, 999, 1, 10.0, '2026-12-09')")
    finally:
        connexion.close()


def test_les_trois_unicites_et_zero_ou_une_alerte_par_prediction():
    """UNIQUE (id_moteur, cycle), UNIQUE (id_moteur, id_modele, cycle) et UNIQUE (id_prediction) sont refusees par la base."""
    enregistrer_factice(nb_cycles=2, predictions=[prediction_factice(alerte=True)])
    connexion = bd.connecter()
    try:
        id_moteur = connexion.execute("SELECT id_moteur FROM moteur").fetchone()[0]
        id_modele = connexion.execute("SELECT id_modele FROM modele").fetchone()[0]
        id_prediction = connexion.execute("SELECT id_prediction FROM prediction").fetchone()[0]
        colonnes = "id_moteur, cycle, " + ", ".join(bd.COLONNES_MESURES) + ", recue_le"
        marques = ", ".join(["?"] * (len(bd.COLONNES_MESURES) + 3))
        valeurs = [id_moteur, 1] + [0.0] * len(bd.COLONNES_MESURES) + ["2026-12-09"]
        with pytest.raises(sqlite3.IntegrityError):  # le cycle 1 existe deja pour ce moteur
            connexion.execute("INSERT INTO lecture (" + colonnes + ") VALUES (" + marques + ")", valeurs)
        with pytest.raises(sqlite3.IntegrityError):  # meme moteur, meme modele, meme cycle (2 : le cycle de la prediction)
            connexion.execute("INSERT INTO prediction (id_moteur, id_modele, cycle, premier_cycle_utilise, rul_predite, calculee_le) "
                              "VALUES (?, ?, 2, 1, 10.0, '2026-12-09')", (id_moteur, id_modele))
        with pytest.raises(sqlite3.IntegrityError):  # une prediction n'a qu'une alerte
            connexion.execute("INSERT INTO alerte (id_prediction, seuil, statut_gmao, transmise_le) "
                              "VALUES (?, 30.0, 'x', '2026-12-09')", (id_prediction,))
        with pytest.raises(sqlite3.IntegrityError):  # un moteur (origine, sous-jeu, reference) n'existe qu'une fois
            connexion.execute("INSERT INTO moteur (sous_jeu, origine, reference, premier_vol_connu, cree_le) "
                              "VALUES ('FD001', 'flux_simule', 'FD001-1', 0, '2026-12-09')")
    finally:
        connexion.close()


def test_le_recalcul_n_ajoute_aucune_ligne():
    """Enregistrer deux fois le meme moteur, les memes lectures et les memes predictions : les nombres de lignes ne bougent pas."""
    premier = enregistrer_factice(nb_cycles=3, predictions=[prediction_factice(alerte=True)])
    avant = bd.compter()
    second = enregistrer_factice(nb_cycles=3, predictions=[prediction_factice(alerte=True)])
    assert bd.compter() == avant
    assert avant == {"nb_moteurs": 1, "nb_lectures": 3, "nb_predictions": 1, "nb_alertes": 1}
    assert second["id_moteur"] == premier["id_moteur"]
    assert second["lectures_nouvelles"] == 0 and second["predictions_nouvelles"] == 0 and second["alertes_nouvelles"] == 0
    assert second["predictions_identiques"] == 1 and second["predictions_differentes"] == [] and second["alertes_deja_presentes"] == 1


def test_un_conflit_de_lecture_n_ecrit_rien():
    """Un cycle connu avec d'autres valeurs : ConflitLecture (le message dit le cycle) et ni lecture, ni prediction, ni moteur de plus."""
    enregistrer_factice(nb_cycles=3)
    avant = bd.compter()
    lectures = lignes_factices(5)  # cycles 4 et 5 sont nouveaux : ils ne doivent PAS etre ecrits non plus
    lectures[1]["sensor_11"] = lectures[1]["sensor_11"] + 0.5  # le cycle 2 differe
    suivi = {"origine": "flux_simule", "reference": "FD001-1"}
    with pytest.raises(bd.ConflitLecture) as erreur:
        bd.enregistrer_suivi(suivi, "FD001", False, lectures, 5, [prediction_factice(rul=10.0)], 30.0)
    assert "cycle 2" in str(erreur.value) and "sensor_11" in str(erreur.value)
    assert bd.compter() == avant
    assert avant == {"nb_moteurs": 1, "nb_lectures": 3, "nb_predictions": 1, "nb_alertes": 0}


def test_le_suivi_est_verifie():
    """Origine inconnue, reference vide, trop longue, avec saut de ligne ou de paragraphe, champ inconnu : ValueError ; la reference est nettoyee."""
    assert bd.verifier_suivi({"origine": "fichier", "reference": "  mon-moteur 7 \t"[:-1]}) == {"origine": "fichier", "reference": "mon-moteur 7"}
    mauvais = [
        {"origine": "inconnue", "reference": "x"},
        {"origine": "fichier", "reference": ""},
        {"origine": "fichier", "reference": "   "},
        {"origine": "fichier", "reference": "x" * 81},
        {"origine": "fichier", "reference": "a\nb"},
        {"origine": "fichier", "reference": "a\tb"},
        {"origine": "fichier", "reference": "a\u2028b"},  # separateur de ligne (Zl)
        {"origine": "fichier", "reference": "a\u2029b"},  # separateur de paragraphe (Zp)
        {"origine": "fichier", "reference": "x", "autre": 1},
        {"origine": "fichier"},
        "texte",
    ]
    for suivi in mauvais:
        with pytest.raises(ValueError):
            bd.verifier_suivi(suivi)
    assert len(bd.verifier_suivi({"origine": "fichier", "reference": "x" * 80})["reference"]) == 80
    # une longue valeur n'est jamais recopiee en entier dans le message
    with pytest.raises(ValueError) as erreur:
        bd.verifier_suivi({"origine": "y" * 500, "reference": "x"})
    assert len(str(erreur.value)) < 200


def test_la_base_pleine_refuse_d_ecrire(monkeypatch):
    """Taille maximale atteinte, ou nombre maximal de moteurs atteint : BasePleine, rien n'est ecrit (message en francais)."""
    monkeypatch.setenv(bd.VARIABLE_ENV_MAX_MOTEURS, "1")
    enregistrer_factice(nb_cycles=2, reference="FD001-1")
    avant = bd.compter()
    with pytest.raises(bd.BasePleine) as erreur:
        enregistrer_factice(nb_cycles=2, reference="FD001-2")
    assert "base pleine" in str(erreur.value) and "remise à zéro nécessaire" in str(erreur.value)
    assert bd.compter() == avant
    enregistrer_factice(nb_cycles=3, reference="FD001-1")  # un moteur DEJA connu peut encore recevoir des lectures
    assert bd.compter()["nb_lectures"] == 3
    monkeypatch.delenv(bd.VARIABLE_ENV_MAX_MOTEURS)
    monkeypatch.setenv(bd.VARIABLE_ENV_TAILLE_MAX_MO, "1")
    enregistrer_factice(nb_cycles=6000, reference="FD001-gros")  # plus de 1 Mo de lectures
    assert os.path.getsize(bd.chemin_base()) >= 1024 * 1024
    with pytest.raises(bd.BasePleine):
        enregistrer_factice(nb_cycles=2, reference="FD001-3")


def enregistrer_plusieurs_cycles(nb_cycles, reference="FD001-1"):
    """Enregistre un moteur synthetique appel apres appel (cycles 1..t a chaque fois, une prediction par cycle) ; renvoie l'id_moteur."""
    id_moteur = None
    for t in range(1, nb_cycles + 1):
        suivi = {"origine": "flux_simule", "reference": reference}
        bilan = bd.enregistrer_suivi(suivi, "FD001", False, lignes_factices(t), t, [prediction_factice(rul=100.0 - t, alerte=(t >= 4))], 96.5)
        id_moteur = bilan["id_moteur"]
    return id_moteur


def test_l_historique_est_pagine_par_cycles():
    """limite = nombre de cycles par page ; cycle_suivant mene a la page d'apres ; les totaux disent la taille entiere ; les alertes suivent la page."""
    id_moteur = enregistrer_plusieurs_cycles(5)
    http = client()
    page = http.get(f"/historique/{id_moteur}", params={"limite": 2}).json()
    cycles = []
    for prediction in page["predictions"]:
        cycles.append(prediction["cycle"])
    assert cycles == [1, 2] and page["cycle_suivant"] == 3 and page["limite"] == 2
    assert page["nb_cycles_total"] == 5 and page["nb_predictions_total"] == 5 and page["alertes"] == []
    page = http.get(f"/historique/{id_moteur}", params={"limite": 10, "depuis_cycle": 3}).json()
    cycles = []
    for prediction in page["predictions"]:
        cycles.append(prediction["cycle"])
    assert cycles == [3, 4, 5] and page["cycle_suivant"] is None
    assert len(page["alertes"]) == 2 and page["predictions"][-1]["alerte"] is not None and page["predictions"][-1]["premier_cycle_utilise"] == 1
    for valeur in [0, 501, -3]:
        assert http.get(f"/historique/{id_moteur}", params={"limite": valeur}).status_code == 422
    assert http.get(f"/historique/{id_moteur}", params={"depuis_cycle": 0}).status_code == 422
    assert http.get(f"/historique/{id_moteur}", params={"depuis_cycle": 99}).json()["predictions"] == []


def test_les_lectures_sont_paginees():
    """/supervision/lectures : limite de 1 a NB_MAX_SUPERVISION, depuis_cycle, total et cycle_suivant."""
    id_moteur = enregistrer_factice(nb_cycles=30)["id_moteur"]
    http = client()
    page = http.get(f"/supervision/lectures/{id_moteur}", params={"limite": 10}).json()
    assert page["nb"] == 10 and page["nb_total"] == 30 and page["cycle_suivant"] == 11 and page["lectures"][0]["cycle"] == 1
    page = http.get(f"/supervision/lectures/{id_moteur}", params={"limite": 10, "depuis_cycle": 21}).json()
    assert page["nb"] == 10 and page["cycle_suivant"] is None and page["lectures"][-1]["cycle"] == 30
    assert http.get(f"/supervision/lectures/{id_moteur}").json()["nb"] == 30  # defaut : 200
    assert http.get(f"/supervision/lectures/{id_moteur}", params={"limite": principal.NB_MAX_SUPERVISION + 1}).status_code == 422
    assert http.get(f"/supervision/lectures/{id_moteur}", params={"limite": 0}).status_code == 422


def test_un_identifiant_hors_bornes_repond_422():
    """Identifiant 0, negatif ou plus grand que 2**63 - 1 : 422 (et non 500) ; le plus grand permis est simplement inconnu (404)."""
    http = client()
    for chemin in ["/historique/", "/supervision/lectures/"]:
        for valeur in ["0", "-1", str(2 ** 63), "99999999999999999999999"]:
            assert http.get(chemin + valeur).status_code == 422, chemin + valeur
        assert http.get(chemin + str(2 ** 63 - 1)).status_code == 404


# ---------------------------------------------------------------------------------------------------
# Usage par l'API
# ---------------------------------------------------------------------------------------------------

def test_sans_suivi_rien_n_est_ecrit_et_la_reponse_est_celle_d_avant():
    """Sans « suivi » : enregistre = false, pas d'id_moteur, aucun fichier de base cree ; avec « suivi » : les memes champs plus id_moteur."""
    sauter_si_sans_origine_absente()
    mesures = mesures_du_moteur(cycle_fin=10)
    sans = envoyer(mesures, 10, suivi=None)
    assert sans.status_code == 200, sans.text
    corps = sans.json()
    assert corps["enregistre"] is False and corps["id_moteur"] is None and corps["enregistrement"] is None
    assert not os.path.exists(bd.chemin_base())  # la base n'est meme pas creee
    avec = envoyer(mesures, 10)
    assert avec.status_code == 200, avec.text
    corps_avec = avec.json()
    assert corps_avec["enregistre"] is True and isinstance(corps_avec["id_moteur"], int)
    assert set(corps_avec.keys()) == set(corps.keys())  # les memes champs, avec ou sans « suivi »
    assert corps_avec["enregistrement"]["predictions_nouvelles"] == len(corps["modeles"])
    for cle in corps["modeles"]:
        assert corps_avec["modeles"][cle]["rul"] == corps["modeles"][cle]["rul"]


def test_avec_suivi_le_moteur_ses_lectures_ses_predictions_et_ses_alertes_sont_en_base():
    """Un rejeu avec un seuil enorme : une alerte par prediction ; /historique le dit, avec le modele precis et le statut « reel »."""
    sauter_si_sans_origine_absente()
    mesures = mesures_du_moteur(cycle_fin=6)
    id_moteur = None
    for cycle in range(1, 7):
        reponse = envoyer(mesures, cycle, seuil=1000)
        assert reponse.status_code == 200, reponse.text
        id_moteur = reponse.json()["id_moteur"]
    http = client()
    historique = http.get(f"/historique/{id_moteur}")
    assert historique.status_code == 200
    contenu = historique.json()
    assert contenu["moteur"]["reference"] == "FD001-1" and contenu["moteur"]["origine"] == "test_nasa"
    assert contenu["moteur"]["rul_vraie_finale"] is None  # l'API ne lit pas le fichier RUL du test
    assert contenu["moteur"]["premier_vol_connu"] is False
    assert contenu["nb_lectures"] == 6
    nb_modeles = len(so.MODELES_SANS_ORIGINE)
    assert len(contenu["predictions"]) == 6 * nb_modeles
    assert len(contenu["alertes"]) == 6 * nb_modeles
    for prediction in contenu["predictions"]:
        assert prediction["alerte"] is not None and prediction["alerte"]["seuil"] == 1000.0
        assert prediction["modele"]["mode"] == "sans_origine" and len(prediction["modele"]["empreinte_fichier"]) == 8
        assert prediction["modele"]["commit"] != ""
    statuts = []
    for un in contenu["statuts"]:
        statuts.append(un["statut"])
    assert principal.STATUT_REEL in statuts and principal.STATUT_TIERS in statuts and principal.STATUT_PREENREGISTRE not in statuts
    sources = ""
    for un in contenu["statuts"]:
        sources = sources + un["source"]
    assert "origine déclarée par l'appelant (jeu de test NASA)" in sources
    assert bd.compter()["nb_moteurs"] == 1


def test_rejouer_deux_fois_le_meme_moteur_n_ajoute_aucune_ligne():
    """Le meme rejeu deux fois (meme suivi) donne exactement les memes nombres de lignes."""
    sauter_si_sans_origine_absente()
    mesures = mesures_du_moteur(cycle_fin=5)
    for cycle in range(1, 6):
        assert envoyer(mesures, cycle, seuil=1000).status_code == 200
    apres_un = bd.compter()
    for cycle in range(1, 6):
        assert envoyer(mesures, cycle, seuil=1000).status_code == 200
    assert bd.compter() == apres_un
    assert apres_un["nb_moteurs"] == 1 and apres_un["nb_lectures"] == 5


def test_un_conflit_de_lecture_par_l_api_repond_409_et_n_ecrit_rien():
    """Meme cycle, valeurs differentes : 409 avec le cycle dans le message ; la base garde exactement son etat."""
    sauter_si_sans_origine_absente()
    mesures = mesures_du_moteur(cycle_fin=12)
    assert envoyer(mesures, 8).status_code == 200
    avant = bd.compter()
    modifiees = []
    for ligne in mesures:
        modifiees.append(list(ligne))
    modifiees[4][bd_indice("sensor_11")] = modifiees[4][bd_indice("sensor_11")] + 0.3  # cycle 5 modifie
    reponse = envoyer(modifiees, 12)  # le cycle 5 differe, les cycles 9 a 12 sont nouveaux
    assert reponse.status_code == 409, reponse.text
    assert "cycle 5" in reponse.json()["detail"]
    assert bd.compter() == avant


def bd_indice(colonne):
    """Position d'une colonne dans une ligne de 26 nombres (unit_number, time_cycles, op_setting_1, ...)."""
    return COLUMNS.index(colonne)


def test_un_suivi_invalide_repond_422_et_n_ecrit_rien():
    """Origine inconnue ou reference avec un saut de ligne : 422 avant tout calcul, et la base n'est pas touchee."""
    sauter_si_sans_origine_absente()
    mesures = mesures_du_moteur(cycle_fin=5)
    for suivi in [{"origine": "ailleurs", "reference": "x"}, {"origine": "fichier", "reference": "a\nb"},
                  {"origine": "fichier", "reference": ""}, {"origine": "fichier", "reference": "a\u2028b"},
                  {"origine": "fichier", "reference": "x", "inconnu": 1}]:
        reponse = envoyer(mesures, 5, suivi=suivi)
        assert reponse.status_code == 422, reponse.text
    assert not os.path.exists(bd.chemin_base())


def test_le_fichier_televerse_peut_etre_suivi():
    """POST /predire/fichier avec suivi_origine et suivi_reference enregistre le moteur ; un seul des deux champs : 422."""
    sauter_si_sans_origine_absente()
    mesures = mesures_du_moteur(cycle_fin=6)
    texte = principal.mesures_en_texte(mesures)
    fichiers = {"fichier": ("moteur.txt", texte.encode("utf-8"), "text/plain")}
    http = client()
    reponse = http.post("/predire/fichier", files=fichiers,
                        data={"sous_jeu": "FD001", "suivi_origine": "fichier", "suivi_reference": "essai-fichier"})
    assert reponse.status_code == 200, reponse.text
    assert reponse.json()["enregistre"] is True
    assert bd.lire_historique(reponse.json()["id_moteur"])["moteur"]["origine"] == "fichier"
    seul = http.post("/predire/fichier", files=fichiers, data={"sous_jeu": "FD001", "suivi_origine": "fichier"})
    assert seul.status_code == 422


@pytest.mark.parametrize("origine_connue", [False, True])
def test_aucune_prediction_au_cycle_t_n_utilise_une_lecture_posterieure(origine_connue):
    """
    On rejoue un moteur de FD001 par l'API avec « suivi » (cycles 1..t a chaque appel), puis on recalcule CHAQUE prediction
    enregistree a partir des seules lectures EN BASE de cycle <= t : meme RUL a 1e-6. L'ajout ensuite de lectures futures ne
    change ni ce recalcul ni les predictions deja enregistrées.
    """
    if origine_connue:
        sauter_si_origine_absente()
        cycles_rejoues = [6, 12]
    else:
        sauter_si_sans_origine_absente()
        cycles_rejoues = [1, 2, 3, 5, 8, 12]
    mesures = mesures_du_moteur(cycle_fin=20)
    id_moteur = None
    for cycle in cycles_rejoues:
        reponse = envoyer(mesures, cycle, origine_connue=origine_connue)
        assert reponse.status_code == 200, reponse.text
        id_moteur = reponse.json()["id_moteur"]

    avant = bd.lire_historique(id_moteur)["predictions"]
    assert len(avant) > 0
    for prediction in avant:
        t = prediction["cycle"]
        assert t in cycles_rejoues
        assert prediction["premier_cycle_utilise"] == 1
        recalcul = recalculer_depuis_la_base(id_moteur, t, prediction["premier_cycle_utilise"], origine_connue)
        assert abs(recalcul["modeles"][prediction["modele"]["cle"]]["rul"] - prediction["rul_predite"]) < 1e-6

    # des lectures FUTURES arrivent (cycles 13 a 20) : ni le recalcul au cycle t, ni les predictions enregistrees ne changent
    assert envoyer(mesures, 20, origine_connue=origine_connue).status_code == 200
    apres = bd.lire_historique(id_moteur)["predictions"]
    ceux_d_avant = []
    for prediction in apres:
        if prediction["cycle"] <= cycles_rejoues[-1]:
            ceux_d_avant.append(prediction)
    assert len(ceux_d_avant) == len(avant)
    for prediction in avant:
        for autre in ceux_d_avant:
            if autre["id_prediction"] == prediction["id_prediction"]:
                assert autre["rul_predite"] == prediction["rul_predite"]
    t_test = cycles_rejoues[-1]
    for prediction in avant:
        if prediction["cycle"] == t_test:
            recalcul = recalculer_depuis_la_base(id_moteur, t_test, prediction["premier_cycle_utilise"], origine_connue)
            assert abs(recalcul["modeles"][prediction["modele"]["cle"]]["rul"] - prediction["rul_predite"]) < 1e-6


def recalculer_depuis_la_base(id_moteur, t, premier_cycle, origine_connue):
    """Reconstruit les mesures a partir des SEULES lectures en base de cycle entre `premier_cycle` et t, et recalcule (sans « suivi »)."""
    contenu = bd.lire_lectures(id_moteur)
    lignes = []
    for lecture in contenu["lectures"]:
        if premier_cycle <= lecture["cycle"] <= t:
            ligne = [1.0, float(lecture["cycle"])]
            for colonne in bd.COLONNES_MESURES:
                ligne.append(lecture[colonne])
            lignes.append(ligne)
    texte = principal.mesures_en_texte(lignes)
    return principal.predire_contenu(texte, "FD001", origine_connue, None, source="test")


def test_la_premiere_prediction_d_un_cycle_n_est_jamais_remplacee_et_la_reponse_le_dit():
    """
    Appel A sur les cycles 21..40, puis appel B sur 1..40 (autre fenetre, autre RUL) : la base garde la prediction de A,
    « enregistre » est faux, la reponse donne la valeur gardee et un avertissement ; le recalcul depuis la base avec la
    fenetre de A (premier_cycle_utilise = 21) retrouve exactement la valeur gardee.
    """
    sauter_si_sans_origine_absente()
    mesures = mesures_du_moteur(numero=12, cycle_fin=60)
    suivi = {"origine": "test_nasa", "reference": "FD001-12"}
    a = client().post("/predire", json={"sous_jeu": "FD001", "mesures": mesures[20:40], "suivi": suivi})
    assert a.status_code == 200, a.text
    assert a.json()["enregistre"] is True and a.json()["enregistrement"]["predictions_nouvelles"] == len(so.MODELES_SANS_ORIGINE)
    id_moteur = a.json()["id_moteur"]
    b = client().post("/predire", json={"sous_jeu": "FD001", "mesures": mesures[:40], "suivi": suivi})
    assert b.status_code == 200, b.text
    corps = b.json()
    assert corps["id_moteur"] == id_moteur and corps["enregistre"] is False
    assert corps["enregistrement"]["lectures_nouvelles"] == 20  # les cycles 1..20 sont nouveaux
    differentes = corps["enregistrement"]["predictions_deja_presentes_differentes"]
    assert len(differentes) >= 1
    for ecart in differentes:
        assert ecart["cycle"] == 40 and ecart["rul_gardee"] == a.json()["modeles"][ecart["modele"]]["rul"]
        assert abs(ecart["rul_calculee"] - corps["modeles"][ecart["modele"]]["rul"]) < 1e-9
    assert "n'est jamais remplacée" in " ".join(corps["avertissements"])
    for prediction in bd.lire_historique(id_moteur)["predictions"]:
        assert prediction["premier_cycle_utilise"] == 21
        assert prediction["rul_predite"] == a.json()["modeles"][prediction["modele"]["cle"]]["rul"]
        recalcul = recalculer_depuis_la_base(id_moteur, 40, prediction["premier_cycle_utilise"], False)
        assert abs(recalcul["modeles"][prediction["modele"]["cle"]]["rul"] - prediction["rul_predite"]) < 1e-6


def test_une_alerte_deja_en_base_qui_contredit_la_reponse_est_signalee():
    """Seuil 1000 (alertes ecrites) puis seuil 5 sur les memes mesures : predictions identiques, mais « enregistre » faux et avertissement."""
    sauter_si_sans_origine_absente()
    mesures = mesures_du_moteur(cycle_fin=10)
    premier = envoyer(mesures, 10, seuil=1000).json()
    assert premier["enregistre"] is True and premier["enregistrement"]["alertes_nouvelles"] == len(so.MODELES_SANS_ORIGINE)
    second = envoyer(mesures, 10, seuil=5).json()
    nb = len(so.MODELES_SANS_ORIGINE)
    assert second["enregistre"] is False
    assert second["enregistrement"]["predictions_deja_presentes_identiques"] == nb
    assert second["enregistrement"]["alertes_deja_presentes"] == nb and len(second["enregistrement"]["alertes_contradictoires"]) == nb
    assert "alerte est déjà enregistrée" in " ".join(second["avertissements"])
    troisieme = envoyer(mesures, 10, seuil=1000).json()  # exactement le meme appel que le premier : tout est en base, rien de nouveau
    assert troisieme["enregistre"] is True and troisieme["enregistrement"]["predictions_nouvelles"] == 0
    assert troisieme["enregistrement"]["predictions_deja_presentes_identiques"] == nb


def test_base_pleine_la_prediction_est_quand_meme_renvoyee(monkeypatch):
    """Nombre maximal de moteurs atteint : 200, « enregistre » faux, avertissement « base pleine », evenement au journal, rien d'ecrit."""
    sauter_si_sans_origine_absente()
    monkeypatch.setenv(bd.VARIABLE_ENV_MAX_MOTEURS, "1")
    mesures = mesures_du_moteur(cycle_fin=6)
    assert envoyer(mesures, 6, suivi={"origine": "fichier", "reference": "premier"}).json()["enregistre"] is True
    avant = bd.compter()
    reponse = envoyer(mesures, 6, suivi={"origine": "fichier", "reference": "second"})
    assert reponse.status_code == 200, reponse.text
    corps = reponse.json()
    assert corps["enregistre"] is False and corps["id_moteur"] is None and corps["enregistrement"] is None
    assert len(corps["modeles"]) > 0
    assert "Base pleine : remise à zéro nécessaire" in " ".join(corps["avertissements"])
    assert bd.compter() == avant
    messages = ""
    for evenement in principal.journal.lire_derniers(50):
        messages = messages + str(evenement.get("message", ""))
    assert "base_pleine" in messages


def test_panne_d_ecriture_la_prediction_est_quand_meme_renvoyee(monkeypatch, tmp_path):
    """Base inutilisable (un dossier, puis un fichier corrompu) : 200, « enregistre » faux, avertissement, erreur au journal ; le 409 reste un 409."""
    sauter_si_sans_origine_absente()
    mesures = mesures_du_moteur(cycle_fin=6)
    dossier = tmp_path / "dossier_a_la_place_du_fichier"
    dossier.mkdir()
    corrompu = tmp_path / "corrompu.sqlite3"
    corrompu.write_bytes(b"ceci n'est pas une base SQLite" * 100)
    for chemin in [dossier, corrompu]:
        monkeypatch.setenv(bd.VARIABLE_ENV_BASE, str(chemin))
        reponse = envoyer(mesures, 6)
        assert reponse.status_code == 200, reponse.text
        corps = reponse.json()
        assert corps["enregistre"] is False and corps["id_moteur"] is None and len(corps["modeles"]) > 0
        assert "Enregistrement en base impossible" in " ".join(corps["avertissements"])
        assert str(tmp_path) not in " ".join(corps["avertissements"])  # aucun chemin dans la reponse
    types = []
    for evenement in principal.journal.lire_derniers(50):
        types.append(evenement.get("type"))
    assert "erreur_serveur" in types


def test_l_empreinte_du_modele_est_celle_des_fichiers_charges(monkeypatch, tmp_path):
    """Un fichier de poids modifie sur le disque APRES le chargement ne cree pas de nouvelle ligne « modele » (l'empreinte est celle des fichiers lus)."""
    sauter_si_sans_origine_absente()
    dossier = tmp_path / "modeles"
    (dossier / "sans_origine").mkdir(parents=True)
    for cle in so.MODELES_SANS_ORIGINE:
        shutil.copy(so.chemin_artefact("FD001", cle), dossier / "sans_origine" / f"FD001__{cle}.joblib")
    monkeypatch.setenv("AERO_PREDICT_DOSSIER_MODELES", str(dossier))
    mesures = mesures_du_moteur(cycle_fin=6)
    premier = envoyer(mesures, 4)
    assert premier.status_code == 200 and premier.json()["enregistre"] is True
    empreintes = bd_modeles()
    assert len(empreintes) == len(so.MODELES_SANS_ORIGINE)
    for cle in so.MODELES_SANS_ORIGINE:
        fichier = dossier / "sans_origine" / f"FD001__{cle}.joblib"
        avant = inf.empreinte_fichier(str(fichier))
        with open(fichier, "ab") as ouvert:
            ouvert.write(b"modification apres le chargement")
        assert inf.empreinte_fichier(str(fichier)) != avant  # le fichier du disque a bien change
    second = envoyer(mesures, 5)
    assert second.status_code == 200 and second.json()["enregistre"] is True
    assert bd_modeles() == empreintes  # aucune nouvelle ligne, memes empreintes


def bd_modeles():
    """Les lignes de la table « modele » (cle, empreinte), triees : de quoi voir si une ligne est apparue."""
    connexion = bd.connecter()
    try:
        lignes = []
        for ligne in connexion.execute("SELECT cle, empreinte_fichier FROM modele ORDER BY cle, empreinte_fichier"):
            lignes.append((ligne["cle"], ligne["empreinte_fichier"]))
    finally:
        connexion.close()
    return lignes


def test_la_reference_est_nettoyee_par_l_api():
    """Une reference avec des espaces autour est rangee sans eux : le meme moteur n'existe pas en double."""
    sauter_si_sans_origine_absente()
    mesures = mesures_du_moteur(cycle_fin=4)
    a = envoyer(mesures, 4, suivi={"origine": "fichier", "reference": "  FD001-9  "}).json()
    b = envoyer(mesures, 4, suivi={"origine": "fichier", "reference": "FD001-9"}).json()
    assert a["id_moteur"] == b["id_moteur"] and bd.lire_historique(a["id_moteur"])["moteur"]["reference"] == "FD001-9"
    assert bd.compter()["nb_moteurs"] == 1


# ---------------------------------------------------------------------------------------------------
# Routes de lecture, sante, remise a zero
# ---------------------------------------------------------------------------------------------------

def test_historique_et_lectures_repondent_404_pour_un_moteur_inconnu():
    """Un identifiant sans moteur : 404 en francais sur les deux routes (la supervision est ouverte en local)."""
    http = client()
    assert http.get("/historique/12345").status_code == 404
    reponse = http.get("/supervision/lectures/12345")
    assert reponse.status_code == 404 and "Moteur inconnu" in reponse.json()["detail"]
    assert http.get("/historique/abc").status_code == 422


def test_les_lectures_brutes_sont_reservees_a_la_supervision(monkeypatch):
    """Avec les cles : /historique accepte la cle de consultation, /supervision/lectures seulement celle de supervision."""
    id_moteur = enregistrer_factice(nb_cycles=3)["id_moteur"]
    monkeypatch.setenv(securite.VARIABLE_CLE_API, "cle-lecture-test")
    monkeypatch.setenv(securite.VARIABLE_CLE_SUPERVISION, "cle-supervision-test")
    http = client()
    assert http.get(f"/historique/{id_moteur}").status_code == 401
    assert http.get(f"/historique/{id_moteur}", headers={"X-API-Key": "cle-lecture-test"}).status_code == 200
    assert http.get(f"/supervision/lectures/{id_moteur}").status_code == 401
    assert http.get(f"/supervision/lectures/{id_moteur}", headers={"X-API-Key": "cle-lecture-test"}).status_code == 401
    reponse = http.get(f"/supervision/lectures/{id_moteur}", headers={"X-API-Key": "cle-supervision-test"})
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["nb"] == 3 and corps["lectures"][0]["cycle"] == 1 and "sensor_21" in corps["lectures"][0]
    # l'historique, lui, ne contient jamais le contenu brut
    historique = http.get(f"/historique/{id_moteur}", headers={"X-API-Key": "cle-lecture-test"}).json()
    assert "lectures" not in historique and historique["nb_lectures"] == 3


def test_en_ligne_la_supervision_sans_cle_est_fermee_et_l_historique_reste_ouvert(monkeypatch):
    """Environnement « production » sans cle de supervision : /supervision/lectures repond 503 ; /historique reste lisible."""
    id_moteur = enregistrer_factice(nb_cycles=2)["id_moteur"]
    monkeypatch.setenv(securite.VARIABLE_ENVIRONNEMENT, "production")
    http = client()
    assert http.get(f"/supervision/lectures/{id_moteur}").status_code == 503
    assert http.get(f"/historique/{id_moteur}").status_code == 200


def test_la_liste_des_moteurs_est_vide_sans_base_et_ne_cree_rien():
    """GET /historique sans fichier de base : 200, liste vide, nb_total 0, et le fichier (et son dossier) ne sont toujours pas crees."""
    http = client()
    assert not os.path.exists(bd.chemin_base())
    reponse = http.get("/historique")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["moteurs"] == [] and corps["nb_total"] == 0 and corps["base"]["active"] is True
    assert len(corps["statuts"]) >= 1
    assert not os.path.exists(bd.chemin_base()) and not os.path.exists(os.path.dirname(bd.chemin_base()))


def test_la_liste_des_moteurs_donne_les_compteurs_et_trie_par_activite():
    """Un puis deux moteurs : les compteurs sont les bons et le moteur actif en dernier vient en premier ; limite borne la liste."""
    http = client()
    premier = enregistrer_factice(nb_cycles=3, reference="A-1", predictions=[prediction_factice(alerte=True), prediction_factice(cle="autre", rul=80.0)])["id_moteur"]
    corps = http.get("/historique").json()
    assert corps["nb_total"] == 1 and len(corps["moteurs"]) == 1
    moteur = corps["moteurs"][0]
    assert moteur["id_moteur"] == premier and moteur["reference"] == "A-1" and moteur["sous_jeu"] == "FD001"
    assert moteur["origine"] == "flux_simule" and moteur["premier_vol_connu"] is False and "cree_le" in moteur
    assert moteur["nb_lectures"] == 3 and moteur["nb_predictions"] == 2 and moteur["nb_alertes"] == 1
    assert moteur["dernier_cycle"] == 3 and moteur["derniere_activite"] >= moteur["cree_le"]
    second = enregistrer_factice(nb_cycles=2, decalage=5.0, reference="B-2")["id_moteur"]
    corps = http.get("/historique").json()
    identifiants = []
    for element in corps["moteurs"]:
        identifiants.append(element["id_moteur"])
    assert corps["nb_total"] == 2 and identifiants == [second, premier]  # le plus recent d'abord
    assert corps["base"]["nb_moteurs"] == 2
    corps = http.get("/historique", params={"limite": 1}).json()
    assert len(corps["moteurs"]) == 1 and corps["nb_total"] == 2


def test_la_liste_des_moteurs_borne_limite_et_ne_renvoie_aucune_lecture_brute():
    """limite hors 1..100 : 422 ; la reponse ne contient aucune lecture brute (ni capteur, ni reglage)."""
    enregistrer_factice(nb_cycles=2)
    http = client()
    for valeur in [0, 101, -1]:
        assert http.get("/historique", params={"limite": valeur}).status_code == 422
    assert http.get("/historique", params={"limite": 100}).status_code == 200
    texte = http.get("/historique").text
    assert "sensor_1" not in texte and "op_setting_1" not in texte and "lectures" not in http.get("/historique").json()["moteurs"][0]


def test_la_liste_des_moteurs_est_protegee_par_la_cle_de_consultation(monkeypatch):
    """Avec une cle de consultation : 401 sans cle, 200 avec ; sans cle exigee (local) la route est ouverte."""
    enregistrer_factice(nb_cycles=2)
    http = client()
    assert http.get("/historique").status_code == 200
    monkeypatch.setenv(securite.VARIABLE_CLE_API, "cle-lecture-test")
    assert http.get("/historique").status_code == 401
    assert http.get("/historique", headers={"X-API-Key": "cle-lecture-test"}).status_code == 200


def test_la_liste_des_moteurs_repond_200_vide_si_la_base_est_inaccessible(tmp_path, monkeypatch):
    """Un « fichier de base » qui est un dossier : 200, liste vide, base.active = false, sans chemin dans la reponse."""
    dossier = tmp_path / "pas_un_fichier"
    dossier.mkdir()
    monkeypatch.setenv(bd.VARIABLE_ENV_BASE, str(dossier))
    reponse = client().get("/historique")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["moteurs"] == [] and corps["nb_total"] == 0 and corps["base"]["active"] is False
    assert str(tmp_path) not in reponse.text


def test_la_liste_des_moteurs_se_lit_page_par_page_avec_decalage():
    """decalage saute les moteurs les plus recents : trois moteurs, pages de deux, on les retrouve tous une seule fois."""
    identifiants = []
    for numero in range(3):
        identifiants.append(enregistrer_factice(nb_cycles=2, decalage=float(numero), reference=f"P-{numero}")["id_moteur"])
    http = client()
    premiere = http.get("/historique", params={"limite": 2, "decalage": 0}).json()
    seconde = http.get("/historique", params={"limite": 2, "decalage": 2}).json()
    vus = []
    for element in premiere["moteurs"] + seconde["moteurs"]:
        vus.append(element["id_moteur"])
    assert premiere["nb_total"] == 3 and len(premiere["moteurs"]) == 2 and len(seconde["moteurs"]) == 1
    assert sorted(vus) == sorted(identifiants) and len(set(vus)) == 3
    assert http.get("/historique", params={"decalage": 50}).json()["moteurs"] == []
    assert http.get("/historique", params={"decalage": -1}).status_code == 422


def test_la_liste_des_moteurs_n_ecrit_qu_une_ligne_de_journal_par_etat_d_erreur(tmp_path, monkeypatch):
    """Base inaccessible : dix appels de /historique (et un de /sante) n'ajoutent qu'UN « erreur_serveur » au journal."""
    dossier = tmp_path / "pas_un_fichier"
    dossier.mkdir()
    monkeypatch.setenv(bd.VARIABLE_ENV_BASE, str(dossier))
    monkeypatch.setitem(principal.ETAT_SANTE_BASE, "erreur", None)
    http = client()
    for _ in range(10):
        assert http.get("/historique").status_code == 200
    http.get("/sante")
    erreurs = []
    for evenement in journal.lire_derniers(200):
        if evenement.get("type") == "erreur_serveur":
            erreurs.append(evenement)
    assert len(erreurs) == 1, erreurs


def test_historique_d_un_moteur_sans_base_est_404_et_ne_cree_rien():
    """GET /historique/{id} sans fichier de base : 404 (moteur inconnu), et ni le fichier ni son dossier ne sont crees."""
    assert not os.path.exists(bd.chemin_base())
    assert client().get("/historique/1").status_code == 404
    assert not os.path.exists(bd.chemin_base()) and not os.path.exists(os.path.dirname(bd.chemin_base()))


def test_historique_d_un_moteur_repond_503_sans_chemin_si_la_base_est_inaccessible(tmp_path, monkeypatch):
    """Un « fichier de base » qui est un dossier : 503 (pas une 500 generique), sans chemin dans la reponse."""
    dossier = tmp_path / "pas_un_fichier"
    dossier.mkdir()
    monkeypatch.setenv(bd.VARIABLE_ENV_BASE, str(dossier))
    reponse = client().get("/historique/1")
    assert reponse.status_code == 503
    assert str(tmp_path) not in reponse.text


def test_la_liste_distingue_les_moteurs_de_test_nasa_des_autres_origines():
    """Meme regle que le detail d'un moteur : l'origine est declaree par l'appelant, donc « fourni par un tiers » ; un rejeu simule reste « simulé »."""
    enregistrer_factice(nb_cycles=2, reference="N-1", origine="test_nasa")
    statuts = client().get("/historique").json()["statuts"]
    mesures = []
    for statut in statuts:
        if statut["noms"].startswith("mesures des moteurs"):
            mesures.append(statut)
    assert len(mesures) == 1 and mesures[0]["statut"] == principal.STATUT_TIERS
    enregistrer_factice(nb_cycles=2, decalage=5.0, reference="S-1", origine="flux_simule")
    statuts = client().get("/historique").json()["statuts"]
    etats = []
    for statut in statuts:
        if statut["noms"].startswith("mesures des moteurs"):
            etats.append(statut["statut"])
    assert sorted(etats) == sorted([principal.STATUT_TIERS, principal.STATUT_SIMULE])


def test_sante_dit_l_etat_de_la_base_sans_jamais_la_creer(monkeypatch, tmp_path):
    """/sante : base absente = « pas encore creee », compteurs a 0, AUCUN fichier ni dossier cree ; ensuite les nombres reels, lus en lecture seule."""
    http = client()
    assert not os.path.exists(bd.chemin_base())
    bloc = http.get("/sante").json()["base"]
    assert bloc["active"] is True and bloc["nb_moteurs"] == 0 and bloc["nb_predictions"] == 0 and bloc["nb_alertes"] == 0
    assert "pas encore créée" in bloc["remarque"]
    assert not os.path.exists(bd.chemin_base()) and not os.path.exists(os.path.dirname(bd.chemin_base()))
    enregistrer_factice(nb_cycles=3, predictions=[prediction_factice(alerte=True), prediction_factice(cle="autre", rul=80.0)])
    avant = os.stat(bd.chemin_base()).st_mtime_ns
    bloc = http.get("/sante").json()["base"]
    assert bloc["nb_moteurs"] == 1 and bloc["nb_predictions"] == 2 and bloc["nb_alertes"] == 1 and bloc["remarque"] == ""
    assert os.stat(bd.chemin_base()).st_mtime_ns == avant  # /sante n'a rien ecrit
    monkeypatch.setenv(securite.VARIABLE_ENVIRONNEMENT, "production")
    bloc = http.get("/sante").json()["base"]
    assert "vidée au redémarrage du conteneur" in bloc["remarque"]
    # le dossier de la base ne contient que la base (pas de fichier de journal SQLite laisse par une lecture)
    assert os.listdir(os.path.dirname(bd.chemin_base())) == [os.path.basename(bd.chemin_base())]


def test_sante_ne_plante_pas_si_la_base_est_inaccessible_et_ne_journalise_qu_une_fois(monkeypatch, tmp_path):
    """Un « fichier de base » qui est un dossier, puis un fichier corrompu : /sante repond 200, active = false, sans chemin ; une seule ligne de journal par etat."""
    dossier = tmp_path / "pas_un_fichier"
    dossier.mkdir()
    monkeypatch.setenv(bd.VARIABLE_ENV_BASE, str(dossier))
    http = client()
    principal.ETAT_SANTE_BASE["erreur"] = None
    for _ in range(3):
        reponse = http.get("/sante")
        assert reponse.status_code == 200
        bloc = reponse.json()["base"]
        assert bloc["active"] is False and "inaccessible" in bloc["remarque"] and str(tmp_path) not in bloc["remarque"]
    nb = 0
    for evenement in principal.journal.lire_derniers(50):
        if evenement.get("type") == "erreur_serveur" and "base inaccessible" in str(evenement.get("message")):
            nb = nb + 1
    assert nb == 1
    corrompu = tmp_path / "corrompu.sqlite3"
    corrompu.write_bytes(b"pas du SQLite" * 200)
    monkeypatch.setenv(bd.VARIABLE_ENV_BASE, str(corrompu))
    assert http.get("/sante").json()["base"]["active"] is False
    assert corrompu.read_bytes() == b"pas du SQLite" * 200  # rien n'a ete ecrit dans le fichier


def test_le_script_de_remise_a_zero_vide_la_base_avec_oui(capsys):
    """`--oui` : le fichier est supprime puis recree avec un schema vide ; la sortie dit le chemin et les nombres de lignes d'avant."""
    enregistrer_factice(nb_cycles=4, predictions=[prediction_factice(alerte=True)])
    assert bd.compter()["nb_lectures"] == 4
    code = reinitialiser_base.main(["--oui"])
    sortie = capsys.readouterr().out
    assert code == 0
    assert bd.chemin_base() in sortie and "1 moteur(s), 4 lecture(s), 1 prédiction(s), 1 alerte(s)" in sortie
    assert bd.compter() == {"nb_moteurs": 0, "nb_lectures": 0, "nb_predictions": 0, "nb_alertes": 0}
    assert os.path.exists(bd.chemin_base())
    enregistrer_factice(nb_cycles=1)  # le schema recree est utilisable
    assert bd.compter()["nb_moteurs"] == 1


def test_le_script_de_remise_a_zero_demande_confirmation(monkeypatch, capsys):
    """Sans --oui : une reponse autre que « oui » annule (code 1, rien n'est supprime) ; « oui » confirme."""
    enregistrer_factice(nb_cycles=2)
    monkeypatch.setattr("builtins.input", lambda invite="": "non")
    assert reinitialiser_base.main([]) == 1
    assert "Annulé" in capsys.readouterr().out
    assert bd.compter()["nb_lectures"] == 2
    monkeypatch.setattr("builtins.input", lambda invite="": "oui")
    assert reinitialiser_base.main([]) == 0
    assert bd.compter()["nb_lectures"] == 0


def test_le_script_de_remise_a_zero_sur_une_base_absente(capsys):
    """Base inexistante : le script le dit, ne plante pas et cree une base vide."""
    assert not os.path.exists(bd.chemin_base())
    assert reinitialiser_base.main(["--oui"]) == 0
    assert "n'existe pas encore" in capsys.readouterr().out
    assert bd.compter()["nb_moteurs"] == 0


def test_le_script_n_ouvre_rien_avant_la_confirmation(monkeypatch, capsys):
    """Base absente et reponse « non » : le script ne cree rien (ni fichier ni dossier)."""
    monkeypatch.setattr("builtins.input", lambda invite="": "non")
    assert reinitialiser_base.main([]) == 1
    assert not os.path.exists(bd.chemin_base()) and not os.path.exists(os.path.dirname(bd.chemin_base()))


def test_un_fichier_corrompu_se_supprime_apres_confirmation(capsys):
    """Un fichier qui n'est pas une base SQLite : le script le dit, le supprime avec --oui et recree une base vide."""
    os.makedirs(os.path.dirname(bd.chemin_base()))
    with open(bd.chemin_base(), "wb") as fichier:
        fichier.write(b"corrompu" * 500)
    assert reinitialiser_base.main(["--oui"]) == 0
    sortie = capsys.readouterr().out
    assert "illisible" in sortie and "Taille : 4000 octets" in sortie
    assert bd.compter() == {"nb_moteurs": 0, "nb_lectures": 0, "nb_predictions": 0, "nb_alertes": 0}


def test_une_autre_base_sqlite_n_est_pas_supprimee_sans_forcer(capsys):
    """Une base SQLite valide sans table « moteur » : refus (code 1, fichier intact) ; avec --forcer elle est remplacee."""
    os.makedirs(os.path.dirname(bd.chemin_base()))
    connexion = sqlite3.connect(bd.chemin_base())
    connexion.execute("CREATE TABLE autre (x INTEGER)")
    connexion.execute("INSERT INTO autre VALUES (1)")
    connexion.commit()
    connexion.close()
    assert reinitialiser_base.main(["--oui"]) == 1
    assert "n'est pas la base d'Aero Predict" in capsys.readouterr().out
    connexion = sqlite3.connect(bd.chemin_base())
    assert connexion.execute("SELECT COUNT(*) FROM autre").fetchone()[0] == 1
    connexion.close()
    assert reinitialiser_base.main(["--oui", "--forcer"]) == 0
    assert bd.compter()["nb_moteurs"] == 0
