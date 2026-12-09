"""
Tests des adresses d'explication de l'API (POST /expliquer, GET /explicabilite/importance/{sous_jeu}), SANS serveur.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_api_explication.py

Ce qui est verifie : l'additivite et la completude retrouvees PAR L'API (reference + somme de toutes les contributions
+ « autres » = prediction du modele), la prediction affichee egale a celle de /predire, le message de Random Forest
(jamais une erreur), les refus (fichier invalide, nb_variables hors bornes, modele inconnu) et le classement global archive.
Un test qui depend d'un modele absent se saute avec la commande qui le produit.
"""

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
from src.preprocessing import COLUMNS  # noqa: E402
from src.sous_jeux import charger_sous_jeu  # noqa: E402
from src import sans_origine as so  # noqa: E402
from api import principal  # noqa: E402

COMMANDE_PREPARATION = "python scripts/preparer_demo.py"
COMMANDE_SANS_ORIGINE = "python scripts/entrainer_sans_origine.py"
TOLERANCE_ARBRES = 1e-3  # additivite des arbres : mesuree a 4e-5 cycle au plus
TOLERANCE_RESEAUX = 0.02  # completude du LSTM (64 pas) : seuil des tests de src/explicabilite_reseaux.py


def client():
    """Un client de test de l'API (sans serveur, sans reseau)."""
    return TestClient(principal.app)


def mesures_du_moteur(numero=12, cycle_fin=100):
    """Les lignes brutes des cycles 1..cycle_fin d'un moteur de test de FD001, lues par l'API elle-meme."""
    reponse = client().get(f"/moteurs-test/FD001/{numero}", params={"cycle_fin": cycle_fin})
    assert reponse.status_code == 200, reponse.text
    return reponse.json()["mesures"]


def sauter_si_modeles_absents():
    """Saute le test si les modeles « origine connue » ou « sans origine » de FD001 manquent (avec la commande qui les produit)."""
    disponibles = principal.modeles_disponibles()
    if len(disponibles[principal.MODE_ORIGINE_CONNUE]["FD001"]) < len(inf.MODELES_INFERENCE):
        pytest.skip(f"modeles origine connue de FD001 incomplets (lancer {COMMANDE_PREPARATION})")
    if len(disponibles[principal.MODE_SANS_ORIGINE]["FD001"]) < len(so.MODELES_SANS_ORIGINE):
        pytest.skip(f"modeles sans origine de FD001 absents (lancer {COMMANDE_SANS_ORIGINE})")


def somme_complete(modele):
    """
    Reference + toutes les contributions detaillees + « autres » d'un modele de la reponse.

    Parameters
    ----------
    modele : dict
        Un element de « modeles » de la reponse de POST /expliquer.

    Returns
    -------
    float
        La somme, qui doit egaler « prediction_modele ».
    """
    total = modele["reference"] + modele["autres"]
    for contribution in modele["contributions"]:
        total = total + contribution["contribution"]
    return total


def par_cle(reponse):
    """Les modeles de la reponse, indexes par cle."""
    resultat = {}
    for modele in reponse["modeles"]:
        resultat[modele["cle"]] = modele
    return resultat


def test_additivite_des_arbres_sans_origine_par_l_api():
    """Sans origine : reference + contributions + autres = prediction_modele a 1e-3 pres, pour les deux modeles, et le sens de chaque contribution est dit."""
    sauter_si_modeles_absents()
    reponse = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": False, "mesures": mesures_du_moteur(), "nb_variables": 5})
    assert reponse.status_code == 200, reponse.text
    corps = reponse.json()
    assert corps["mode"] == "sans_origine" and corps["cycle_final"] == 100
    modeles = par_cle(corps)
    assert sorted(modeles.keys()) == sorted(so.MODELES_SANS_ORIGINE)
    for cle in modeles:
        modele = modeles[cle]
        assert modele["disponible"] and modele["methode"] == "valeurs_de_shapley_arbres"
        assert len(modele["contributions"]) == 5
        assert abs(somme_complete(modele) - modele["prediction_modele"]) < TOLERANCE_ARBRES, cle
        assert modele["nom_controle"] == "additivité" and modele["ecart_controle"] < TOLERANCE_ARBRES
        for contribution in modele["contributions"]:
            assert contribution["sens"] in ("allonge", "raccourcit", "neutre")
    assert corps["statuts"][0]["statut"] == principal.STATUT_REEL


def test_additivite_et_completude_en_origine_connue_par_l_api():
    """Origine connue : XGBoost et LightGBM a 1e-3, LSTM (gradients integres) a 0,02 ; le LSTM donne la bande par cycle de fenetre et sa duree ; jamais le mot « SHAP » pour un reseau."""
    sauter_si_modeles_absents()
    reponse = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": mesures_du_moteur()})
    assert reponse.status_code == 200, reponse.text
    modeles = par_cle(reponse.json())
    for cle in ["xgboost_phase3", "lightgbm"]:
        assert abs(somme_complete(modeles[cle]) - modeles[cle]["prediction_modele"]) < TOLERANCE_ARBRES, cle
    lstm = modeles["lstm"]
    assert lstm["methode"] == "gradients_integres" and lstm["nom_controle"] == "complétude"
    assert "SHAP" not in lstm["nom_methode"].upper().replace("SHAPLEY", "")
    assert abs(somme_complete(lstm) - lstm["prediction_modele"]) < TOLERANCE_RESEAUX
    assert len(lstm["par_pas_de_fenetre"]) == len(lstm["cycles_fenetre"]) > 1
    assert lstm["cycles_fenetre"][-1] == 100 and lstm["duree_ms"] > 0
    assert lstm["reference"] > 100  # moteur neuf moyen : sortie voisine de 125 cycles
    assert modeles["xgboost_phase3"].get("par_pas_de_fenetre") is None


def test_la_prediction_affichee_est_celle_de_predire():
    """prediction_affichee de /expliquer egale la RUL de /predire pour les memes mesures, en origine connue (arbres et LSTM) et sans origine."""
    sauter_si_modeles_absents()
    mesures = mesures_du_moteur()
    for origine in [True, False]:
        explication = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": origine, "mesures": mesures}).json()
        prediction = client().post("/predire", json={"sous_jeu": "FD001", "origine_connue": origine, "mesures": mesures}).json()
        for modele in explication["modeles"]:
            if modele["disponible"]:
                attendu = prediction["modeles"][modele["cle"]]["rul"]
                assert abs(modele["prediction_affichee"] - attendu) < 1e-3, (origine, modele["cle"])


def test_random_forest_repond_un_message_pas_une_erreur():
    """Random Forest et la reference naive : 200, disponible faux, un message ; en demandant Random Forest seul, un seul modele est renvoye."""
    sauter_si_modeles_absents()
    reponse = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": mesures_du_moteur(), "modele": "random_forest"})
    assert reponse.status_code == 200, reponse.text
    modeles = reponse.json()["modeles"]
    assert len(modeles) == 1 and modeles[0]["cle"] == "random_forest"
    assert modeles[0]["disponible"] is False and "pas de méthode d'explication" in modeles[0]["message"]
    assert "gradients intégrés" in modeles[0]["message"]
    assert modeles[0]["contributions"] == []


def test_refus_fichier_invalide_modele_inconnu_et_bornes():
    """422 pour un fichier invalide (meme phrase que /predire), un modele inconnu et nb_variables hors de 3..20 ; ni mesures ni texte : 422."""
    clair = client()
    invalide = clair.post("/expliquer", json={"sous_jeu": "FD001", "texte": "bonjour"})
    reference = clair.post("/predire", json={"sous_jeu": "FD001", "texte": "bonjour"})
    assert invalide.status_code == 422 and invalide.json()["detail"] == reference.json()["detail"]
    mesures = mesures_du_moteur(cycle_fin=30)
    assert clair.post("/expliquer", json={"sous_jeu": "FD001", "mesures": mesures, "modele": "inconnu"}).status_code == 422
    for valeur in [2, 21, 0, -1]:
        reponse = clair.post("/expliquer", json={"sous_jeu": "FD001", "mesures": mesures, "nb_variables": valeur})
        assert reponse.status_code == 422, valeur
    assert clair.post("/expliquer", json={"sous_jeu": "FD001"}).status_code == 422


def test_importance_globale_archivee():
    """GET /explicabilite/importance/FD001 : modes et modeles de l'archive, rangs 1..n, source « preenregistre » avec le commit, phrase sur les references ; sous-jeu inconnu : 404."""
    reponse = client().get("/explicabilite/importance/FD001")
    assert reponse.status_code == 200, reponse.text
    corps = reponse.json()
    assert sorted(corps["modes"].keys()) == ["origine_connue", "sans_origine"]
    trouves = []
    for mode in corps["modes"]:
        for modele in corps["modes"][mode]:
            trouves.append(modele["cle"])
            rangs = []
            for ligne in modele["lignes"]:
                rangs.append(ligne["rang"])
                assert ligne["importance"] >= 0 and 0 <= ligne["part_moteurs_positifs"] <= 1
            assert rangs == list(range(1, len(rangs) + 1)), modele["cle"]
            assert modele["nb_moteurs"] == 100 and modele["reference"] > 0
    assert "lstm" in trouves and "xgboost_phase3" in trouves
    assert corps["statuts"][0]["statut"] == principal.STATUT_PREENREGISTRE and "commit" in corps["statuts"][0]["source"]
    assert "ne se comparent pas" in corps["references_non_comparables"]
    assert corps["age_du_moteur"]["nb_moteurs"] == 100  # chiffres de l'age du moteur (conditions.json), repris par l'interface
    assert client().get("/explicabilite/importance/FD009").status_code == 404


def test_importance_globale_sans_archive_repond_503(monkeypatch, tmp_path):
    """Archive absente : 503 avec un message clair et sans chemin de fichier."""
    monkeypatch.setattr(principal, "CHEMIN_IMPORTANCE", os.path.join(str(tmp_path), "absent.csv"))
    reponse = client().get("/explicabilite/importance/FD001")
    assert reponse.status_code == 503
    assert "indisponible" in reponse.json()["detail"] and str(tmp_path) not in reponse.json()["detail"]


# ---------------------------------------------------------------------------------------------------
# Relecture : fins de vie, CNN 1D, « autres », 503, deploiement sans arbres, avertissements, sortie non finie
# ---------------------------------------------------------------------------------------------------

SEUIL_FIN_DE_VIE = 0.2  # completude du LSTM sur des moteurs d'entrainement au cycle de panne : 0,11 cycle au plus (voir src/explicabilite_reseaux.py)
SEUIL_CNN = 0.5  # completude du CNN 1D (256 pas) : limite ecrite d'environ 0,3 cycle (NB_PAS_PAR_TYPE de src/explicabilite_reseaux.py)


def mesures_d_entrainement(numero):
    """Les lignes brutes d'un moteur d'ENTRAINEMENT de FD001, du cycle 1 au cycle de panne (jamais le jeu de test)."""
    train = charger_sous_jeu("FD001", "train")
    un = train[train["unit_number"] == numero].sort_values("time_cycles")
    return un[COLUMNS].to_numpy(dtype=float).tolist()


def test_fin_de_vie_avec_reseaux_negatifs_meme_rul_que_predire():
    """Moteurs d'entrainement au cycle de panne (plusieurs reseaux de l'ensemble negatifs) : prediction_affichee egale la RUL de /predire, sorties_reseaux est renvoye, la completude reste sous 0,2."""
    sauter_si_modeles_absents()
    for numero in [1, 4, 7]:
        mesures = mesures_d_entrainement(numero)
        explication = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": mesures}).json()
        prediction = client().post("/predire", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": mesures}).json()
        modeles = par_cle(explication)
        lstm = modeles["lstm"]
        assert len(lstm["sorties_reseaux"]) == 5 and min(lstm["sorties_reseaux"]) < 0, numero  # au moins un reseau negatif
        assert abs(lstm["prediction_affichee"] - prediction["modeles"]["lstm"]["rul"]) < 1e-3, numero
        assert abs(somme_complete(lstm) - lstm["prediction_modele"]) < SEUIL_FIN_DE_VIE, numero
        # la moyenne des sorties brutes differe de l'affichee des qu'un reseau est negatif : c'est ce que la page doit dire
        assert abs(sum(lstm["sorties_reseaux"]) / 5 - lstm["prediction_modele"]) < 1e-3
        for modele in explication["modeles"]:
            if modele["disponible"]:
                assert abs(modele["prediction_affichee"] - prediction["modeles"][modele["cle"]]["rul"]) < 1e-3, (numero, modele["cle"])


def test_completude_du_cnn_1d_dans_sa_limite_ecrite():
    """CNN 1D (un seul reseau, 256 pas) : la completude reste sous la limite ecrite (0,5 cycle), nb_reseaux vaut 1."""
    sauter_si_modeles_absents()
    reponse = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": mesures_du_moteur(), "modele": "cnn1d"})
    assert reponse.status_code == 200, reponse.text
    cnn = reponse.json()["modeles"][0]
    assert cnn["nb_reseaux"] == 1 and cnn["nb_pas"] == 256 and len(cnn["sorties_reseaux"]) == 1
    assert abs(somme_complete(cnn) - cnn["prediction_modele"]) < SEUIL_CNN
    assert cnn["ecart_controle"] < SEUIL_CNN


def test_autres_est_la_somme_exacte_des_capteurs_non_detailles():
    """nb_variables=3 contre 10 (FD001 n'a que 16 capteurs utiles) : les 3 capteurs detailles sont les 3 plus forts de la liste a 10, rangés par valeur absolue decroissante, et « autres » de la version a 3 = somme des capteurs 4..10 + « autres » de la version a 10."""
    sauter_si_modeles_absents()
    mesures = mesures_du_moteur()
    petit = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": mesures, "modele": "xgboost_phase3", "nb_variables": 3}).json()["modeles"][0]
    grand = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": mesures, "modele": "xgboost_phase3", "nb_variables": 10}).json()["modeles"][0]
    assert len(petit["contributions"]) == 3 and len(grand["contributions"]) == 10
    for i in range(3):
        assert petit["contributions"][i]["capteur"] == grand["contributions"][i]["capteur"]
    tailles = []
    for contribution in grand["contributions"]:
        tailles.append(abs(contribution["contribution"]))
    assert tailles == sorted(tailles, reverse=True)
    reste = grand["autres"]
    for contribution in grand["contributions"][3:]:
        reste = reste + contribution["contribution"]
    assert abs(petit["autres"] - reste) < 1e-9


def test_expliquer_repond_503_quand_les_modeles_manquent(monkeypatch):
    """Aucun modele disponible : 503 avec la phrase de l'API (comme /predire), jamais un 500."""
    def aucun_modele(sous_jeu):
        """Simule l'absence de tout modele « origine connue »."""
        raise principal.ModelesIndisponibles(f"Modèles indisponibles pour {sous_jeu} (mode origine connue).")

    monkeypatch.setattr(principal, "modeles_origine", aucun_modele)
    reponse = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": mesures_du_moteur(cycle_fin=30)})
    assert reponse.status_code == 503 and "indisponibles" in reponse.json()["detail"]


def installer_un_deploiement_sans_arbres(tmp_path, monkeypatch):
    """
    Simule l'image Docker : un dossier de modeles avec seulement 04h (reseaux) et sans_origine, les arbres « origine connue » absents.

    Saute le test si les modeles necessaires manquent. Le journal va dans tmp_path ; les caches de l'API sont vides.
    """
    sauter_si_modeles_absents()
    source = os.path.join(RACINE_DEPOT, "models")
    for nom in ["04h", "sans_origine"]:
        os.symlink(os.path.join(source, nom), os.path.join(str(tmp_path), nom))
    monkeypatch.setenv(inf.VARIABLE_ENV_DOSSIER_MODELES, str(tmp_path))
    monkeypatch.setenv(journal.VARIABLE_ENV_DOSSIER, os.path.join(str(tmp_path), "journal"))
    monkeypatch.setattr(principal, "MODELES_SANS_ORIGINE", {})
    monkeypatch.setattr(principal, "MODELES_ORIGINE", {})


def test_deploiement_sans_arbres_distingue_absent_et_sans_methode(tmp_path, monkeypatch):
    """Sans arbres « origine connue » : XGBoost dit « absent de ce deploiement » (raison sans chemin), Random Forest « pas de methode d'explication », le LSTM est explique, et les avertissements ne contredisent pas « modeles »."""
    installer_un_deploiement_sans_arbres(tmp_path, monkeypatch)
    reponse = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": mesures_du_moteur()})
    assert reponse.status_code == 200, reponse.text
    corps = reponse.json()
    modeles = par_cle(corps)
    assert modeles["lstm"]["disponible"] is True
    assert modeles["xgboost_phase3"]["disponible"] is False
    assert "absent de ce déploiement" in modeles["xgboost_phase3"]["message"]
    assert "non disponible pour ce modèle" not in modeles["xgboost_phase3"]["message"]
    assert str(tmp_path) not in reponse.text and ".joblib" not in reponse.text
    assert "pas de méthode d'explication" in modeles["random_forest"]["message"]
    for message in corps["avertissements"]:
        assert "absent de cette réponse" not in message  # le modele absent est deja dit dans « modeles »


def test_sans_origine_reprend_les_avertissements_et_la_fiabilite_de_predire():
    """21 cycles sans origine : avertissements et fiabilite de /expliquer egaux a ceux de /predire (suivi court, « peu fiable »)."""
    sauter_si_modeles_absents()
    mesures = mesures_du_moteur(numero=3, cycle_fin=21)
    explication = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": False, "mesures": mesures}).json()
    prediction = client().post("/predire", json={"sous_jeu": "FD001", "origine_connue": False, "mesures": mesures}).json()
    assert prediction["fiabilite"]["fiable"] is False
    assert explication["fiabilite"] == prediction["fiabilite"]
    assert explication["avertissements"] == prediction["avertissements"] and len(explication["avertissements"]) > 0


def test_sortie_non_finie_d_un_reseau_donne_le_meme_422_que_predire(monkeypatch):
    """Un reseau qui sort NaN : /expliquer et /predire refusent de la meme facon (422, meme phrase), pas un 500."""
    sauter_si_modeles_absents()
    mesures = mesures_du_moteur(cycle_fin=40)
    monkeypatch.setattr(inf, "predire_un_modele", lambda *arguments, **options: float("nan"))
    explication = client().post("/expliquer", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": mesures})
    prediction = client().post("/predire", json={"sous_jeu": "FD001", "origine_connue": True, "mesures": mesures})
    assert prediction.status_code == 422
    assert explication.status_code == 422 and explication.json()["detail"] == prediction.json()["detail"]


def test_le_corps_de_expliquer_n_a_pas_de_seuil_d_alerte():
    """Le corps de /expliquer ne declare pas seuil_alerte (inutile pour une explication), contrairement a /predire."""
    schemas = client().get("/openapi.json").json()["components"]["schemas"]
    assert "seuil_alerte" not in schemas["DemandeExplication"]["properties"]
    assert "seuil_alerte" in schemas["DemandePrediction"]["properties"]
    assert "nb_variables" in schemas["DemandeExplication"]["properties"]
