"""
Tests de l'API FastAPI (api/principal.py) avec `fastapi.testclient`, SANS serveur.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_api.py

Ce qui est verifie : /sante et /modeles, la prediction d'un moteur de test dans les deux modes et en detection
automatique, l'egalite avec la prediction de l'application (`src.inference.predire_au_cycle` et
`src.sans_origine.predire_sans_origine`), un suivi qui commence en cours de vie, le refus d'un fichier invalide avec le
meme message que l'application, le fichier televerse, les erreurs du serveur (aucun chemin, aucune exception brute) et
le journal. Un test qui depend d'un modele absent se saute avec la commande qui le produit.
"""

import math
import os
import shutil
import sys

import pytest
from fastapi.testclient import TestClient

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import inference as inf  # noqa: E402  (xgboost avant torch, voir src/deep_learning.py)
from src import journal  # noqa: E402
from src import sans_origine as so  # noqa: E402
from api import principal  # noqa: E402

COMMANDE_PREPARATION = "python scripts/preparer_demo.py"
COMMANDE_SANS_ORIGINE = "python scripts/entrainer_sans_origine.py"


def client():
    """Un client de test de l'API (sans serveur, sans reseau)."""
    return TestClient(principal.app)


def sauter_si_origine_absente(sous_jeu="FD001"):
    """Saute le test si les modeles « origine connue » du sous-jeu manquent (avec la commande qui les produit)."""
    disponibles = principal.modeles_disponibles()[principal.MODE_ORIGINE_CONNUE][sous_jeu]
    if len(disponibles) < len(inf.MODELES_INFERENCE):
        pytest.skip(f"modeles origine connue de {sous_jeu} incomplets (lancer {COMMANDE_PREPARATION})")


def sauter_si_sans_origine_absente(sous_jeu="FD001"):
    """Saute le test si les modeles sans origine du sous-jeu manquent (avec la commande qui les produit)."""
    disponibles = principal.modeles_disponibles()[principal.MODE_SANS_ORIGINE][sous_jeu]
    if len(disponibles) < len(so.MODELES_SANS_ORIGINE):
        pytest.skip(f"modeles sans origine de {sous_jeu} absents (lancer {COMMANDE_SANS_ORIGINE})")


def mesures_du_moteur(sous_jeu="FD001", numero=1, cycle_debut=1):
    """Les lignes brutes d'un moteur de test, lues par l'API elle-meme (GET /moteurs-test)."""
    reponse = client().get(f"/moteurs-test/{sous_jeu}/{numero}", params={"cycle_debut": cycle_debut})
    assert reponse.status_code == 200, reponse.text
    return reponse.json()["mesures"]


def test_sante_dit_le_commit_et_les_modeles():
    """/sante : statut connu, commit non vide, les quatre sous-jeux dans chacun des deux modes."""
    reponse = client().get("/sante")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["statut"] in ["ok", "degrade"]
    assert isinstance(corps["commit"], str) and corps["commit"] != ""
    for mode in [principal.MODE_ORIGINE_CONNUE, principal.MODE_SANS_ORIGINE]:
        assert sorted(corps["modeles"][mode].keys()) == ["FD001", "FD002", "FD003", "FD004"]


def test_modeles_donne_les_chiffres_de_test():
    """/modeles : le XGBoost de FD001 a son RMSE de test (fichier versionne) ; aucun chemin de fichier n'est renvoye."""
    reponse = client().get("/modeles")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert "sources" in corps
    modeles_fd001 = corps[principal.MODE_ORIGINE_CONNUE]["FD001"]
    if len(modeles_fd001) == 0:
        pytest.skip(f"aucun modele origine connue (lancer {COMMANDE_PREPARATION})")
    par_cle = {}
    for ligne in modeles_fd001:
        par_cle[ligne["cle"]] = ligne
    if "xgboost_phase3" in par_cle:
        assert par_cle["xgboost_phase3"]["rmse_test"] > 0
        assert par_cle["xgboost_phase3"]["score_nasa_test"] > 0
    assert ".joblib" not in reponse.text and RACINE_DEPOT not in reponse.text


def test_moteur_test_est_utilisable_comme_corps():
    """/moteurs-test : 26 colonnes par ligne, cycles croissants, RUL vraie positive ; un moteur inconnu donne 404."""
    reponse = client().get("/moteurs-test/FD001/1")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert len(corps["colonnes"]) == 26
    assert corps["nb_cycles"] == len(corps["mesures"])
    assert len(corps["mesures"][0]) == 26
    assert corps["mesures"][0][1] == 1.0  # premier cycle
    assert corps["rul_vraie_dernier_cycle"] >= 0
    assert client().get("/moteurs-test/FD001/9999").status_code == 404
    assert client().get("/moteurs-test/FD009/1").status_code == 404


def test_prediction_origine_connue_egale_celle_de_l_application():
    """Mode origine connue : chaque RUL et chaque intervalle de l'API est celui de `inf.predire_au_cycle` sur le meme moteur."""
    sauter_si_origine_absente("FD001")
    lignes = mesures_du_moteur("FD001", 1)
    reponse = client().post("/predire", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": lignes})
    assert reponse.status_code == 200, reponse.text
    corps = reponse.json()
    assert corps["mode"] == "origine_connue"
    assert corps["sous_jeu"] == "FD001" and corps["sous_jeu_detecte"] is False

    # la prediction de l'application : memes mesures (lues par la meme fonction), memes modeles, dernier cycle
    mesures = inf.lire_fichier_mesures(principal.mesures_en_texte(lignes), "FD001")
    inference = inf.charger_modeles("FD001", entrainer_si_absent=False, sauvegarder=False)
    attendu = inf.predire_au_cycle(inference, mesures, len(mesures))
    assert sorted(corps["modeles"].keys()) == sorted(attendu["predictions"].keys())
    for cle in attendu["predictions"]:
        assert corps["modeles"][cle]["rul"] == pytest.approx(attendu["predictions"][cle], abs=1e-6)
        if cle in attendu["intervalles"]:
            assert corps["modeles"][cle]["intervalle"]["bas"] == pytest.approx(attendu["intervalles"][cle]["bas"], abs=1e-6)
            assert corps["modeles"][cle]["intervalle"]["haut"] == pytest.approx(attendu["intervalles"][cle]["haut"], abs=1e-6)
        else:
            assert corps["modeles"][cle]["intervalle"] is None
    assert corps["cycle_final"] == len(lignes)


def test_prediction_sans_origine_egale_celle_du_module():
    """Mode sans origine : l'API rend les valeurs de `so.predire_sans_origine`, avec intervalle calibre et alerte."""
    sauter_si_sans_origine_absente("FD001")
    lignes = mesures_du_moteur("FD001", 1)
    reponse = client().post("/predire", json={"sous_jeu": "FD001", "origine_connue": False, "mesures": lignes})
    assert reponse.status_code == 200, reponse.text
    corps = reponse.json()
    assert corps["mode"] == "sans_origine"
    mesures = inf.lire_fichier_mesures(principal.mesures_en_texte(lignes), "FD001")
    attendu = so.predire_sans_origine(mesures, "FD001")
    for cle in attendu["predictions"]:
        assert corps["modeles"][cle]["rul"] == pytest.approx(attendu["predictions"][cle], abs=1e-6)
        assert corps["modeles"][cle]["intervalle"]["nature"] == "calibre"
        assert math.isfinite(corps["modeles"][cle]["rul"]) and corps["modeles"][cle]["rul"] >= 0
    assert len(corps["statuts"]) >= 3  # reel, fourni par un tiers, preenregistre


def test_predict_est_un_alias_de_predire():
    """EX-20 : POST /predict (nom du rapport de prototypage) rend exactement la reponse de POST /predire."""
    sauter_si_sans_origine_absente("FD001")
    lignes = mesures_du_moteur("FD001", 1)
    corps = {"sous_jeu": "FD001", "origine_connue": False, "mesures": lignes}
    par_predire = client().post("/predire", json=corps)
    par_predict = client().post("/predict", json=corps)
    assert par_predict.status_code == 200, par_predict.text
    for cle in par_predire.json()["modeles"]:
        assert par_predict.json()["modeles"][cle]["rul"] == par_predire.json()["modeles"][cle]["rul"]


def test_detection_automatique_dit_pourquoi():
    """sous_jeu « auto » : le sous-jeu detecte est FD003 ou FD004, avec sa raison, et la reponse est complete."""
    sauter_si_sans_origine_absente("FD003")
    sauter_si_sans_origine_absente("FD004")
    lignes = mesures_du_moteur("FD001", 1)
    reponse = client().post("/predire", json={"sous_jeu": "auto", "mesures": lignes})
    assert reponse.status_code == 200, reponse.text
    corps = reponse.json()
    assert corps["sous_jeu_detecte"] is True
    assert corps["sous_jeu"] in ["FD003", "FD004"]
    assert corps["raison_sous_jeu"] != ""
    assert corps["mode"] == "sans_origine"  # defaut : le premier vol n'est pas suppose connu


def test_suivi_en_cours_de_vie_accepte_sans_origine_refuse_avec_origine():
    """Un fichier qui commence au cycle 20 : accepte sans origine (cycle final 20 + n - 1), refuse avec origine connue."""
    sauter_si_sans_origine_absente("FD001")
    lignes = mesures_du_moteur("FD001", 1, cycle_debut=10)
    assert lignes[0][1] == 10.0
    sans = client().post("/predire", json={"sous_jeu": "FD001", "origine_connue": False, "mesures": lignes})
    assert sans.status_code == 200, sans.text
    assert sans.json()["cycle_final"] == 31
    assert sans.json()["nb_cycles_recus"] == len(lignes)
    avec = client().post("/predire", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": lignes})
    assert avec.status_code == 422
    assert "cycle 10 au lieu de 1" in avec.json()["detail"]


def test_fichier_invalide_donne_le_meme_message_que_l_application():
    """Un texte invalide : 422 avec EXACTEMENT le message de `inf.lire_fichier_mesures` (celui qu'affiche l'application)."""
    try:
        inf.lire_fichier_mesures("bonjour", "FD001")
        assert False, "le fichier aurait du etre refuse"
    except inf.ErreurFichierMesures as erreur:
        message_application = str(erreur)
    for corps in [{"sous_jeu": "FD001", "texte": "bonjour"}, {"sous_jeu": "FD001", "origine_connue": True, "texte": "bonjour"}]:
        reponse = client().post("/predire", json=corps)
        assert reponse.status_code == 422
        assert reponse.json()["detail"] == message_application


def test_requetes_mal_formees_donnent_422_en_francais():
    """Ni mesures ni texte, les deux a la fois, sous-jeu inconnu, seuil nul : 422 avec un message lisible."""
    lignes = principal.EXEMPLE_MESURES
    cas = [
        {"sous_jeu": "FD001"},
        {"sous_jeu": "FD001", "texte": "1 1", "mesures": lignes},
        {"sous_jeu": "FD009", "mesures": lignes},
        {"sous_jeu": "FD001", "mesures": lignes, "seuil_alerte": 0},
    ]
    for corps in cas:
        reponse = client().post("/predire", json=corps)
        assert reponse.status_code == 422, corps
        assert isinstance(reponse.json()["detail"], str) and reponse.json()["detail"] != ""


def test_fichier_televerse_donne_la_meme_reponse_que_le_json():
    """POST /predire/fichier avec le meme moteur : memes RUL que POST /predire ; un fichier invalide donne 422."""
    sauter_si_sans_origine_absente("FD001")
    lignes = mesures_du_moteur("FD001", 2)
    texte = principal.mesures_en_texte(lignes)
    voie_json = client().post("/predire", json={"sous_jeu": "FD001", "texte": texte}).json()
    voie_fichier = client().post("/predire/fichier", files={"fichier": ("moteur.txt", texte, "text/plain")},
                                 data={"sous_jeu": "FD001", "origine_connue": "false"})
    assert voie_fichier.status_code == 200, voie_fichier.text
    for cle in voie_json["modeles"]:
        assert voie_fichier.json()["modeles"][cle]["rul"] == pytest.approx(voie_json["modeles"][cle]["rul"], abs=1e-9)
    mauvais = client().post("/predire/fichier", files={"fichier": ("mauvais.txt", "bonjour", "text/plain")},
                            data={"sous_jeu": "FD001"})
    assert mauvais.status_code == 422
    assert "valeurs au lieu de 26" in mauvais.json()["detail"]


def test_seuil_d_alerte_decide_de_l_alerte():
    """Un seuil de 1000 cycles met tous les modeles en alerte, un seuil de 1 aucun (pour un moteur loin de sa panne)."""
    sauter_si_sans_origine_absente("FD001")
    texte = principal.mesures_en_texte(mesures_du_moteur("FD001", 1))
    haut = client().post("/predire", json={"sous_jeu": "FD001", "texte": texte, "seuil_alerte": 1000}).json()
    bas = client().post("/predire", json={"sous_jeu": "FD001", "texte": texte, "seuil_alerte": 1}).json()
    assert haut["nb_modeles_en_alerte"] == len(haut["modeles"])
    assert bas["nb_modeles_en_alerte"] == 0


def test_modeles_absents_donnent_503_sans_chemin(tmp_path, monkeypatch):
    """Sans aucun fichier de modele : 503 avec un message sans chemin ni nom de fichier, pour les deux modes."""
    monkeypatch.setenv(inf.VARIABLE_ENV_DOSSIER_MODELES, str(tmp_path))
    texte = principal.mesures_en_texte(principal.EXEMPLE_MESURES)
    for origine in [False, True]:
        reponse = client().post("/predire", json={"sous_jeu": "FD001", "origine_connue": origine, "texte": texte})
        assert reponse.status_code == 503, reponse.text
        detail = reponse.json()["detail"]
        assert "indisponibles" in detail
        assert str(tmp_path) not in reponse.text and ".joblib" not in reponse.text and RACINE_DEPOT not in reponse.text


def test_erreur_inattendue_ne_fuit_pas(monkeypatch):
    """Une exception imprevue : 500 avec une phrase generique, jamais le texte de l'exception ; le journal la garde."""
    def en_panne(*arguments, **options):
        """Simule un bug interne dont le message cite un chemin du serveur."""
        raise KeyError("/chemin/secret/du/serveur")

    monkeypatch.setattr(principal, "predire_contenu", en_panne)
    reponse = client().post("/predire", json={"sous_jeu": "FD001", "texte": "1 1"})
    assert reponse.status_code == 500
    assert "secret" not in reponse.text
    assert "Erreur interne" in reponse.json()["detail"]
    types = []
    for evenement in journal.lire_derniers(20):
        types.append(evenement["type"])
    assert "erreur_serveur" in types


def test_chaque_appel_est_journalise():
    """Une prediction ecrit une ligne « prediction » par modele (source api), un refus une ligne « entree_refusee »."""
    sauter_si_sans_origine_absente("FD001")
    texte = principal.mesures_en_texte(principal.EXEMPLE_MESURES)
    assert client().post("/predire", json={"sous_jeu": "FD001", "texte": texte}).status_code == 200
    assert client().post("/predire", json={"sous_jeu": "FD001", "texte": "bonjour"}).status_code == 422
    predictions = []
    refus = []
    for evenement in journal.lire_derniers(50):
        if evenement["type"] == "prediction" and evenement.get("source") == "api":
            predictions.append(evenement)
        if evenement["type"] == "entree_refusee" and evenement.get("source") == "api":
            refus.append(evenement)
    assert len(predictions) == len(so.MODELES_SANS_ORIGINE)
    assert predictions[0]["mode"] == "sans_origine"
    assert len(refus) == 1


def test_documentation_openapi_en_francais_avec_exemple():
    """/openapi.json decrit les cinq adresses, et /predire porte un exemple de corps."""
    reponse = client().get("/openapi.json")
    assert reponse.status_code == 200
    schema = reponse.json()
    for chemin in ["/sante", "/modeles", "/predire", "/predire/fichier", "/moteurs-test/{sous_jeu}/{numero}"]:
        assert chemin in schema["paths"]
    exemples = schema["components"]["schemas"]["DemandePrediction"]["examples"]
    assert len(exemples[0]["mesures"]) >= 1
    assert client().get("/docs").status_code == 200


def test_intervalle_origine_connue_dit_son_niveau_et_sa_couverture():
    """Origine connue : niveau vise et couverture de test de chaque intervalle sont ceux du fichier de calibration."""
    sauter_si_origine_absente("FD001")
    calibration, _message = inf.lire_calibration_intervalles("FD001")
    if calibration is None:
        pytest.skip("fichier de calibration des intervalles absent (lancer python scripts/calibrer_intervalles.py)")
    lignes = mesures_du_moteur("FD001", 1)
    corps = client().post("/predire", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": lignes}).json()
    vus = 0
    for cle in corps["modeles"]:
        intervalle = corps["modeles"][cle]["intervalle"]
        if intervalle is None:
            continue
        vus = vus + 1
        assert "niveau_vise" in intervalle and "couverture_test" in intervalle
        if intervalle["nature"] == "calibre":
            assert intervalle["niveau_vise"] == pytest.approx(calibration["niveau_vise"])
            assert intervalle["couverture_test"] == pytest.approx(calibration["modeles"][cle]["couverture_test"])
        else:
            # une enveloppe de reseaux (repli) n'a ni niveau ni couverture dans le fichier
            assert intervalle["niveau_vise"] is None
            assert intervalle["couverture_test"] is None
    if "lstm" in corps["modeles"]:
        assert corps["modeles"]["lstm"]["intervalle"] is not None  # le LSTM a toujours un intervalle
        assert corps["modeles"]["lstm"]["intervalle"]["nature"] == "calibre"  # calibre depuis le fichier hors pli
    assert vus >= 1


def test_intervalle_sans_origine_dit_son_niveau_et_sa_couverture(tmp_path, monkeypatch):
    """Sans origine : le niveau vise vient de l'artefact, la couverture du fichier de test (ici un petit CSV temporaire)."""
    sauter_si_sans_origine_absente("FD001")
    chemin = tmp_path / "test_intervalles.csv"
    chemin.write_text("sous_jeu,k,modele,n,couverture\nFD001,0,xgboost_sans_origine,100,0.83\n"
                      "FD001,100,xgboost_sans_origine,56,0.5\n", encoding="utf-8")
    monkeypatch.setattr(principal, "CHEMIN_INTERVALLES_SANS_ORIGINE", str(chemin))
    corps = client().post("/predire", json={"sous_jeu": "FD001", "mesures": mesures_du_moteur("FD001", 1)}).json()
    xgboost = corps["modeles"]["xgboost_sans_origine"]["intervalle"]
    assert xgboost["couverture_test"] == pytest.approx(0.83)  # la ligne K = 0, pas celle de K = 100
    assert xgboost["niveau_vise"] == pytest.approx(0.9)
    lightgbm = corps["modeles"]["lightgbm_sans_origine"]["intervalle"]
    assert lightgbm["couverture_test"] is None  # absente du fichier : « non mesuree », jamais inventee
    assert lightgbm["niveau_vise"] == pytest.approx(0.9)


def test_chiffres_par_k_donnent_les_memes_moteurs(tmp_path, monkeypatch):
    """rmse_test_par_k renvoie, pour chaque K, le RMSE, le nombre de moteurs et le RMSE a K = 0 sur ces memes moteurs."""
    chemin = tmp_path / "test_resume.csv"
    chemin.write_text("n,rmse,score_nasa,sous_jeu,k,modele,famille,rmse_k0_memes_moteurs\n"
                      "100,13.8,288.2,FD001,0,xgboost_sans_origine,sans_origine,13.8\n"
                      "56,12.0,100.0,FD001,100,xgboost_sans_origine,sans_origine,11.9\n", encoding="utf-8")
    monkeypatch.setattr(principal, "CHEMIN_TEST_SANS_ORIGINE", str(chemin))
    chiffres = principal.chiffres_sans_origine()["FD001"]["xgboost_sans_origine"]
    assert chiffres["rmse"] == pytest.approx(13.8)
    assert chiffres["rmse_par_k"]["100"] == {"rmse": 12.0, "n": 56, "rmse_k0_memes_moteurs": 11.9}


def test_les_statuts_disent_que_la_gmao_est_simulee():
    """La ligne de statut distingue le reel, le tiers, le preenregistre et la GMAO simulee (alertes ecrites dans un fichier)."""
    statuts = {}
    for element in principal.statuts_elements("API"):
        statuts[element["noms"]] = element["statut"]
    assert statuts["transmission des alertes à la GMAO"] == "simulé"
    assert sorted(set(statuts.values())) == sorted(["réel", "fourni par un tiers", "préenregistré", "simulé"])


def mesures_avec_cycles(cycles):
    """Les cinq lignes de l'exemple de la documentation, avec d'autres numeros de cycle."""
    lignes = []
    for position in range(len(cycles)):
        ligne = list(principal.EXEMPLE_MESURES[position])
        ligne[1] = cycles[position]
        lignes.append(ligne)
    return lignes


def test_numeros_de_cycle_absurdes_ou_en_double_sont_refuses():
    """Sans origine, un cycle negatif, nul, trop grand ou en double est refuse en 422 AVANT tout calcul."""
    cas = [
        ([-5, -4, -3, -2, -1], "hors de la plage"),
        ([0, 1, 2, 3, 4], "hors de la plage"),
        ([1e20, 1e20 + 1, 1e20 + 2, 1e20 + 3, 1e20 + 4], "hors de la plage"),
        ([10, 10, 11, 12, 13], "même numéro de cycle"),
    ]
    for cycles, morceau in cas:
        reponse = client().post("/predire", json={"sous_jeu": "FD001", "mesures": mesures_avec_cycles(cycles)})
        assert reponse.status_code == 422, cycles
        assert morceau in reponse.json()["detail"], reponse.json()


def test_corps_trop_gros_est_refuse_avant_lecture():
    """Un corps annonce plus gros que la borne : 413 ; un texte plus long que la borne ou trop de lignes : 422."""
    enorme = client().post("/predire", content=b"x", headers={"content-length": str(principal.TAILLE_CORPS_MAX_OCTETS + 1),
                                                              "content-type": "application/json"})
    assert enorme.status_code == 413
    trop_long = client().post("/predire", json={"sous_jeu": "FD001", "texte": "x" * (inf.TAILLE_MAX_FICHIER_OCTETS + 1)})
    assert trop_long.status_code == 422
    ligne = principal.EXEMPLE_MESURES[0]
    trop_de_lignes = client().post("/predire", json={"sous_jeu": "FD001", "mesures": [ligne] * (inf.NB_MAX_CYCLES_FICHIER + 1)})
    assert trop_de_lignes.status_code == 422
    gros_fichier = client().post("/predire/fichier", files={"fichier": ("gros.txt", b"1" * (inf.TAILLE_MAX_FICHIER_OCTETS + 5))},
                                 data={"sous_jeu": "FD001"})
    assert gros_fichier.status_code == 422
    assert "plus de 1000000 octets" in gros_fichier.json()["detail"]


def en_panne_avec_chemin(erreur):
    """Fabrique une fonction qui leve `erreur` (dont le texte cite un chemin du serveur) a la place du calcul d'un modele."""
    def calcul_en_panne(*arguments, **options):
        """Simule un bug venu d'une bibliotheque (torch, xgboost, pandas)."""
        raise erreur
    return calcul_en_panne


def test_valueerror_et_runtimeerror_de_bibliotheque_ne_fuient_pas(monkeypatch):
    """Une ValueError ou RuntimeError levee DANS le calcul (chemin dans le texte) : 500 generique, en panne serveur, dans les deux modes."""
    faux_modeles = {"modeles": {}, "indisponibles": {}}
    monkeypatch.setattr(principal, "modeles_origine", lambda sous_jeu: faux_modeles)
    monkeypatch.setattr(principal, "modeles_sans_origine", lambda sous_jeu: faux_modeles)
    texte = principal.mesures_en_texte(principal.EXEMPLE_MESURES)
    erreurs = [RuntimeError("size mismatch pour /Users/secret/models/04h/lstm.pt"),
               ValueError("could not read /Users/secret/models/FD001__x.joblib")]
    for erreur in erreurs:
        monkeypatch.setattr(inf, "predire_au_cycle", en_panne_avec_chemin(erreur))
        monkeypatch.setattr(so, "predire_sans_origine", en_panne_avec_chemin(erreur))
        for origine in [True, False]:
            reponse = client().post("/predire", json={"sous_jeu": "FD001", "origine_connue": origine, "texte": texte})
            assert reponse.status_code == 500, (erreur, origine, reponse.text)
            assert "secret" not in reponse.text and ".joblib" not in reponse.text and ".pt" not in reponse.text
            assert "Erreur interne" in reponse.json()["detail"]
    types = []
    messages_panne = ""
    for evenement in journal.lire_derniers(100):
        types.append(evenement["type"])
        if evenement["type"] == "erreur_serveur":
            messages_panne = messages_panne + evenement.get("message", "")
    assert "erreur_serveur" in types
    assert "size mismatch" in messages_panne and "could not read" in messages_panne  # le detail est dans le journal
    assert "entree_refusee" not in types  # une panne du serveur n'est pas une faute du client


def test_chaque_adresse_appelee_est_journalisee():
    """Chaque appel (GET compris, refus et 404 compris) ecrit une ligne « appel_api » avec sa methode, son adresse et son statut."""
    client().get("/sante")
    client().get("/modeles")
    client().get("/moteurs-test/FD001/1")
    client().get("/moteurs-test/FD001/9999")
    client().post("/predire", json={"sous_jeu": "FD001", "texte": "bonjour"})
    appels = []
    for evenement in journal.lire_derniers(100):
        if evenement["type"] == "appel_api":
            appels.append((evenement["methode"], evenement["adresse"], evenement["statut"]))
    attendus = [("GET", "/sante", 200), ("GET", "/modeles", 200), ("GET", "/moteurs-test/FD001/1", 200),
                ("GET", "/moteurs-test/FD001/9999", 404), ("POST", "/predire", 422)]
    for attendu in attendus:
        assert attendu in appels, (attendu, appels)


MODELE_ILLISIBLE = "xgboost_sans_origine"  # le modele sans origine remplace par du texte dans les tests de panne partielle


def installer_un_modele_illisible(tmp_path, monkeypatch):
    """
    Prepare un deploiement de test ou le XGBoost sans origine de FD001 est un fichier texte (les autres modeles sont intacts).

    Les fichiers de models/ sont reliés par des liens (rien n'est copie sauf models/sans_origine, 12 Mo) ; le journal va
    dans tmp_path. Saute le test si les modeles sans origine de FD001 manquent.

    Returns
    -------
    str
        Le chemin du fichier remplace (pour verifier qu'il n'apparait dans aucune reponse).
    """
    sauter_si_sans_origine_absente("FD001")
    source = os.path.join(RACINE_DEPOT, "models")
    for nom in os.listdir(source):
        if nom != "sans_origine":
            os.symlink(os.path.join(source, nom), os.path.join(str(tmp_path), nom))
    shutil.copytree(os.path.join(source, "sans_origine"), os.path.join(str(tmp_path), "sans_origine"))
    chemin = so.chemin_artefact("FD001", MODELE_ILLISIBLE, os.path.join(str(tmp_path), "sans_origine"))
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write("ceci n'est pas un modele")
    monkeypatch.setenv(inf.VARIABLE_ENV_DOSSIER_MODELES, str(tmp_path))
    monkeypatch.setenv(journal.VARIABLE_ENV_DOSSIER, os.path.join(str(tmp_path), "journal"))
    monkeypatch.setattr(principal, "MODELES_SANS_ORIGINE", {})  # chargement a refaire dans ce dossier
    monkeypatch.setattr(principal, "MODELES_ORIGINE", {})
    return chemin


def test_un_modele_sans_origine_illisible_donne_200_avec_avertissement_et_journal(tmp_path, monkeypatch):
    """Un .joblib sans origine remplace par du texte : 200 avec l'autre modele, un avertissement qui nomme le modele, une ligne de journal."""
    chemin = installer_un_modele_illisible(tmp_path, monkeypatch)
    texte = principal.mesures_en_texte(mesures_du_moteur("FD001", 3))
    reponse = client().post("/predire", json={"sous_jeu": "FD001", "texte": texte})
    assert reponse.status_code == 200, reponse.text
    corps = reponse.json()
    assert list(corps["modeles"].keys()) == ["lightgbm_sans_origine"]  # le modele valide repond seul
    nomme = []
    for message in corps["avertissements"]:
        if so.LIBELLES[MODELE_ILLISIBLE] in message:
            nomme.append(message)
    assert len(nomme) == 1, corps["avertissements"]
    assert "illisible" in nomme[0]
    for interdit in ["Error", "Exception", "lancer", "le fichier du le fichier", "git checkout"]:  # jamais le texte d'une exception
        assert interdit not in nomme[0], nomme[0]
    assert nomme[0].count("(") == nomme[0].count(")")  # phrase correctement fermee
    assert str(tmp_path) not in reponse.text and ".joblib" not in reponse.text and RACINE_DEPOT not in reponse.text
    assert os.path.basename(chemin) not in reponse.text
    lignes = []
    for evenement in journal.lire_derniers(50):
        if evenement["type"] == "chargement_modeles":
            lignes.append(evenement)
    assert len(lignes) == 1, lignes
    assert lignes[0]["sous_jeu"] == "FD001"
    assert MODELE_ILLISIBLE in lignes[0]["modeles_indisponibles"]
    assert lignes[0]["modeles_charges"] == ["lightgbm_sans_origine"]


def test_sante_est_degrade_quand_un_modele_present_est_illisible(tmp_path, monkeypatch):
    """/sante : « ok » avec les modeles intacts, « degrade » des qu'un fichier present est illisible, listé sans chemin."""
    chemin = installer_un_modele_illisible(tmp_path, monkeypatch)
    corps = client().get("/sante").json()
    illisibles = corps["illisibles"][principal.MODE_SANS_ORIGINE]
    assert list(illisibles["FD001"].keys()) == [MODELE_ILLISIBLE]
    assert corps["statut"] == "degrade"
    texte = str(corps)
    assert str(tmp_path) not in texte and ".joblib" not in texte and RACINE_DEPOT not in texte
    assert os.path.basename(chemin) not in texte
    # le meme deploiement, fichier remis en etat : plus rien d'illisible (la reponse ne depend pas d'un etat garde)
    original = so.chemin_artefact("FD001", MODELE_ILLISIBLE, os.path.join(RACINE_DEPOT, "models", "sans_origine"))
    shutil.copy(original, chemin)
    monkeypatch.setattr(principal, "MODELES_SANS_ORIGINE", {})
    sain = client().get("/sante").json()
    assert sain["illisibles"][principal.MODE_SANS_ORIGINE] == {}
    assert sain["statut"] == "ok"


def test_sante_puis_predire_journalise_une_seule_fois_le_chargement_sans_origine(tmp_path, monkeypatch):
    """/sante charge en premier (cas du HEALTHCHECK) : la ligne « chargement_modeles » existe quand meme, une seule fois, et nomme le modele."""
    installer_un_modele_illisible(tmp_path, monkeypatch)
    client().get("/sante")
    texte = principal.mesures_en_texte(mesures_du_moteur("FD001", 3))
    assert client().post("/predire", json={"sous_jeu": "FD001", "texte": texte}).status_code == 200
    lignes = []
    for evenement in journal.lire_derniers(100):
        if evenement["type"] == "chargement_modeles" and evenement.get("mode") == principal.MODE_SANS_ORIGINE \
                and evenement["sous_jeu"] == "FD001":
            lignes.append(evenement)
    assert len(lignes) == 1, lignes
    assert MODELE_ILLISIBLE in lignes[0]["modeles_indisponibles"]


def test_sante_est_degrade_quand_un_couple_est_vide(tmp_path, monkeypatch):
    """Les deux modeles sans origine de FD002 retires : /sante « degrade » avec une remarque, et /predire repond 503."""
    installer_un_modele_illisible(tmp_path, monkeypatch)
    copie = os.path.join(str(tmp_path), "sans_origine")
    for modele in so.MODELES_SANS_ORIGINE:
        chemin = so.chemin_artefact("FD002", modele, copie)
        if os.path.exists(chemin):
            os.remove(chemin)
    corps = client().get("/sante").json()
    assert corps["statut"] == "degrade"
    assert any("FD002" in remarque and "aucun modèle" in remarque for remarque in corps["remarques"]), corps["remarques"]


def test_un_fichier_de_10_vols_est_marque_peu_fiable():
    """Sans origine, 10 vols : « fiabilite » dit peu fiable (10 vus, NB_VOLS_MIN_FIABLE demandes) ; un long suivi est fiable."""
    sauter_si_sans_origine_absente("FD001")
    court = principal.mesures_en_texte(mesures_du_moteur("FD001", 3)[:10])
    corps = client().post("/predire", json={"sous_jeu": "FD001", "texte": court}).json()
    assert corps["fiabilite"]["fiable"] is False
    assert corps["fiabilite"]["nb_vols"] == 10
    assert corps["fiabilite"]["nb_vols_min"] == so.NB_VOLS_MIN_FIABLE
    assert "peu fiable" in corps["fiabilite"]["raison"]
    long = principal.mesures_en_texte(mesures_du_moteur("FD001", 3))
    corps_long = client().post("/predire", json={"sous_jeu": "FD001", "texte": long}).json()
    assert corps_long["fiabilite"]["fiable"] is True
    assert corps_long["fiabilite"]["nb_vols"] == 126


# ---------------------------------------------------------------------------------------------------
# Image Docker : XGBoost, LightGBM et la reference naive sont versionnes, seul le Random Forest manque
# ---------------------------------------------------------------------------------------------------

def test_le_choix_des_features_de_secours_est_celui_de_sorties(tmp_path, monkeypatch):
    """Sans sorties/resultats/05_arbres_choix_features.csv, la copie versionnee models/origine_connue/ donne le meme choix (et sorties/ garde la priorite)."""
    script = inf.module_script_arbres()
    attendu = None
    if os.path.exists(script.CHEMIN_CHOIX_05):
        attendu = inf.lire_choix_features(script)  # machine preparee : le fichier de sorties/ est lu en premier
    monkeypatch.setattr(script, "CHEMIN_CHOIX_05", os.path.join(str(tmp_path), "absent.csv"))
    secours = inf.lire_choix_features(script)
    assert sorted(secours.keys()) == sorted(inf.MODELES_ARBRES)
    for cle in secours:
        assert secours[cle] in script.JEUX_FEATURES
    if attendu is not None:
        assert secours == attendu
    # ni sorties/ ni copie de secours : l'erreur du script (quoi lancer) est conservee
    monkeypatch.setattr(inf, "CHEMIN_CHOIX_FEATURES_SECOURS", os.path.join(str(tmp_path), "absent_aussi.csv"))
    with pytest.raises(FileNotFoundError):
        inf.lire_choix_features(script)


def test_sante_ne_dit_pas_utilise_un_modele_a_arbres_illisible(tmp_path, monkeypatch):
    """XGBoost de FD001 remplace par du texte : il est dit illisible, et la remarque « Random Forest absent » ne le cite pas comme utilise."""
    source = os.path.join(RACINE_DEPOT, "models")
    for nom in ["04h", "sans_origine", "origine_connue"]:
        if not os.path.exists(os.path.join(source, nom)):
            pytest.skip(f"dossier models/{nom} absent")
        os.symlink(os.path.join(source, nom), os.path.join(str(tmp_path), nom))
    nb_copies = 0
    for nom in os.listdir(source):
        if nom.endswith(".joblib") and "__random_forest" not in nom:
            if nom == "FD001__xgboost_phase3.joblib":
                with open(os.path.join(str(tmp_path), nom), "w", encoding="utf-8") as fichier:
                    fichier.write("pas un modele")
            else:
                os.symlink(os.path.join(source, nom), os.path.join(str(tmp_path), nom))
            nb_copies = nb_copies + 1
    if nb_copies < 12:
        pytest.skip(f"seulement {nb_copies} modeles a arbres sur 12 (lancer {COMMANDE_PREPARATION})")
    monkeypatch.setenv(inf.VARIABLE_ENV_DOSSIER_MODELES, str(tmp_path))
    monkeypatch.setattr(principal, "MODELES_ORIGINE", {})
    corps = client().get("/sante").json()
    assert "xgboost_phase3" in corps["illisibles"][principal.MODE_ORIGINE_CONNUE]["FD001"]
    remarque_rf = ""
    for remarque in corps["remarques"]:
        if remarque.startswith("FD001 : le Random Forest"):
            remarque_rf = remarque
    assert remarque_rf != "" and "xgboost_phase3" not in remarque_rf and "lightgbm" in remarque_rf


def test_sante_dit_que_seul_le_random_forest_manque_sans_degrader_le_statut(tmp_path, monkeypatch):
    """Dossier de modeles sans Random Forest (comme l'image) : remarque « Random Forest absent », « illisibles » vide, statut inchange (ok si tout le reste est la)."""
    source = os.path.join(RACINE_DEPOT, "models")
    for nom in ["04h", "sans_origine", "origine_connue"]:
        if not os.path.exists(os.path.join(source, nom)):
            pytest.skip(f"dossier models/{nom} absent")
        os.symlink(os.path.join(source, nom), os.path.join(str(tmp_path), nom))
    nb_copies = 0
    for nom in os.listdir(source):
        if nom.endswith(".joblib") and "__random_forest" not in nom:
            os.symlink(os.path.join(source, nom), os.path.join(str(tmp_path), nom))
            nb_copies = nb_copies + 1
    if nb_copies < 12:
        pytest.skip(f"seulement {nb_copies} modeles a arbres sur 12 (lancer {COMMANDE_PREPARATION})")
    monkeypatch.setenv(inf.VARIABLE_ENV_DOSSIER_MODELES, str(tmp_path))
    monkeypatch.setattr(principal, "MODELES_ORIGINE", {})
    corps = client().get("/sante").json()
    for sous_jeu in principal.SOUS_JEUX:
        presents = corps["modeles"][principal.MODE_ORIGINE_CONNUE][sous_jeu]
        assert "random_forest" not in presents and "xgboost_phase3" in presents and "lightgbm" in presents
        assert "reference_naive" in presents
    assert corps["illisibles"][principal.MODE_ORIGINE_CONNUE] == {}
    remarques = []
    for remarque in corps["remarques"]:
        if "Random Forest" in remarque:
            remarques.append(remarque)
    assert len(remarques) == 4 and "241 Mo" in remarques[0] and "modèles à arbres" not in remarques[0]
    assert str(tmp_path) not in str(corps) and ".joblib" not in str(corps)
    attendu_ok = len(principal.modeles_disponibles()[principal.MODE_SANS_ORIGINE]["FD001"]) == len(so.MODELES_SANS_ORIGINE)
    if attendu_ok:
        assert corps["statut"] == "ok", corps["remarques"]
