"""
Pannes d'un composant : un fichier de modele corrompu ne doit pas faire planter la page "Tester un moteur".

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_pannes.py

Critere de l'exigence « defaillance d'un composant » : quand un fichier de poids (.pt) ou un modele a arbres
(.joblib) est illisible, `charger_modeles` ne leve aucune exception ; le modele vise passe dans "indisponibles"
avec une raison qui nomme le fichier (et, pour un reseau, dit comment le restaurer) ; les autres modeles
continuent de predire.

Les tests travaillent sur une COPIE des fichiers de FD001 dans un dossier temporaire (variable d'environnement
AERO_PREDICT_DOSSIER_MODELES) : models/ n'est jamais modifie. Les tests de poids .pt ne se sautent que si les
.pt manquent ; sans les .joblib (cas de la CI, ou les arbres restent absents), ils tournent sur les seuls reseaux
et seuls les tests de .joblib se sautent.
"""

import glob
import os
import shutil
import sys

import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import inference as inf  # noqa: E402  (xgboost avant torch, voir src/deep_learning.py)
from src import journal  # noqa: E402
from tests.test_entrees_invalides import texte_moteur  # noqa: E402  (ecrit un moteur de test en texte C-MAPSS)

@pytest.fixture
def dossier_copie(tmp_path, monkeypatch):
    """
    Copie les fichiers de modeles de FD001 dans un dossier temporaire et y redirige l'inference.

    Returns
    -------
    str
        Le dossier temporaire des modeles (contient 04h/ pour les poids des reseaux).
    """
    source = os.path.join(RACINE_DEPOT, "models")
    fichiers_arbres = glob.glob(os.path.join(source, "FD001__*.joblib"))
    fichiers_poids = glob.glob(os.path.join(source, "04h", "FD001__*.pt"))
    if len(fichiers_poids) == 0:  # les poids sont versionnes : leur absence est anormale
        pytest.skip("poids des reseaux de FD001 absents (models/04h/)")
    dossier = tmp_path / "modeles"
    os.makedirs(dossier / "04h")
    for fichier in fichiers_arbres:
        shutil.copy(fichier, dossier)
    for fichier in fichiers_poids:
        shutil.copy(fichier, dossier / "04h")
    monkeypatch.setenv(inf.VARIABLE_ENV_DOSSIER_MODELES, str(dossier))
    return str(dossier)


def modeles_voulus():
    """Les modeles testes : XGBoost seulement si son .joblib est present dans la copie (absent sur la CI)."""
    voulus = []
    if os.path.exists(inf.chemin_artefact_arbres("FD001", "xgboost_phase3")):
        voulus.append("xgboost_phase3")
    voulus.append("lstm")
    voulus.append("cnn1d")
    return voulus


def exiger_joblib():
    """Saute le test si le .joblib de XGBoost n'est pas dans la copie (il n'est pas versionne)."""
    if not os.path.exists(inf.chemin_artefact_arbres("FD001", "xgboost_phase3")):
        pytest.skip("models/FD001__xgboost_phase3.joblib absent (lancer python scripts/preparer_demo.py)")


def charger_sans_entrainer():
    """Charge FD001 sans jamais reentrainer ni ecrire un fichier de modele (un modele illisible devient indisponible)."""
    return inf.charger_modeles("FD001", modeles=modeles_voulus(), entrainer_si_absent=False, sauvegarder=False)


def verifier_les_autres_predisent(inference, indisponibles_attendus):
    """Verifie que les modeles NON vises sont charges et predisent un nombre fini sur 5 cycles du moteur 1."""
    mesures = inf.lire_fichier_mesures(texte_moteur(nb_cycles=5), "FD001")
    resultat = inf.predire_au_cycle(inference, mesures, 5)
    voulus = modeles_voulus()
    nb_predits = 0
    for modele in voulus:
        if modele in indisponibles_attendus:
            assert modele not in resultat["predictions"]
        else:
            assert modele in resultat["predictions"], f"{modele} devait continuer a predire"
            assert 0.0 <= resultat["predictions"][modele] <= 400.0
            nb_predits = nb_predits + 1
    assert nb_predits == len(voulus) - len(indisponibles_attendus)


def test_etat_sain_trois_modeles_predisent(dossier_copie):
    """Temoin : sans corruption, les trois modeles se chargent et predisent (la copie est complete)."""
    inference = charger_sans_entrainer()
    assert inference["indisponibles"] == {}
    verifier_les_autres_predisent(inference, [])


def test_poids_remplaces_par_du_texte_ou_tronques(dossier_copie):
    """Un .pt de LSTM remplace par du texte et un .pt de CNN 1D tronque : les deux reseaux sont indisponibles, XGBoost predit."""
    chemin_texte = os.path.join(dossier_copie, "04h", "FD001__lstm_g43.pt")
    chemin_tronque = os.path.join(dossier_copie, "04h", "FD001__cnn1d_g42.pt")
    with open(chemin_texte, "w", encoding="utf-8") as fichier:
        fichier.write("ceci n'est pas un fichier de poids\n")
    with open(chemin_tronque, "rb") as fichier:
        debut = fichier.read(1000)
    with open(chemin_tronque, "wb") as fichier:
        fichier.write(debut)  # fichier coupe : l'archive torch n'a plus de repertoire central

    inference = charger_sans_entrainer()  # ne doit lever aucune exception

    assert sorted(inference["indisponibles"]) == ["cnn1d", "lstm"]
    raison_lstm = inference["indisponibles"]["lstm"]
    raison_cnn = inference["indisponibles"]["cnn1d"]
    assert "FD001__lstm_g43.pt" in raison_lstm  # le message nomme le fichier fautif
    assert "FD001__cnn1d_g42.pt" in raison_cnn
    assert "git checkout -- models/04h/" in raison_lstm  # et dit quoi faire
    assert "git checkout -- models/04h/" in raison_cnn
    for modele in modeles_voulus():
        if modele not in ["lstm", "cnn1d"]:
            assert modele in inference["modeles"]
    verifier_les_autres_predisent(inference, ["lstm", "cnn1d"])


def test_poids_vides_ou_aleatoires(dossier_copie):
    """Un .pt vide (EOFError) et un .pt d'octets quelconques (UnpicklingError) sont eux aussi declares indisponibles."""
    chemin_vide = os.path.join(dossier_copie, "04h", "FD001__lstm_g42.pt")
    chemin_octets = os.path.join(dossier_copie, "04h", "FD001__cnn1d_g42.pt")
    with open(chemin_vide, "wb") as fichier:
        fichier.write(b"")
    with open(chemin_octets, "wb") as fichier:
        fichier.write(bytes(range(200)))

    inference = charger_sans_entrainer()

    assert sorted(inference["indisponibles"]) == ["cnn1d", "lstm"]
    assert "FD001__lstm_g42.pt" in inference["indisponibles"]["lstm"]
    assert "FD001__cnn1d_g42.pt" in inference["indisponibles"]["cnn1d"]
    verifier_les_autres_predisent(inference, ["lstm", "cnn1d"])


def test_poids_tenseur_ou_type_de_modele_inconnu(dossier_copie):
    """
    Un .pt torch VALIDE mais qui n'est pas un fichier de poids de l'application est declare indisponible, lui aussi :
    un simple tenseur (IndexError a la lecture) et un fichier au type de modele inconnu (ValueError de creer_modele,
    qui ne nommait pas le fichier). Les deux messages nomment le fichier.
    """
    import torch  # apres src.inference (xgboost avant torch)

    chemin_tenseur = os.path.join(dossier_copie, "04h", "FD001__lstm_g42.pt")
    chemin_type = os.path.join(dossier_copie, "04h", "FD001__cnn1d_g42.pt")
    torch.save(torch.zeros(3), chemin_tenseur)
    contenu = torch.load(chemin_type, weights_only=True)
    contenu["type_modele"] = "gru"  # un type que creer_modele ne connait pas
    torch.save(contenu, chemin_type)

    inference = charger_sans_entrainer()

    assert sorted(inference["indisponibles"]) == ["cnn1d", "lstm"]
    assert "FD001__lstm_g42.pt" in inference["indisponibles"]["lstm"]
    assert "FD001__cnn1d_g42.pt" in inference["indisponibles"]["cnn1d"]
    assert "git checkout -- models/04h/" in inference["indisponibles"]["cnn1d"]
    verifier_les_autres_predisent(inference, ["lstm", "cnn1d"])


def test_panne_journalisee_avec_sa_raison(dossier_copie):
    """L'evenement chargement_modeles du journal porte le reseau indisponible et sa raison (nom du fichier compris)."""
    chemin = os.path.join(dossier_copie, "04h", "FD001__lstm_g45.pt")
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write("corrompu")
    charger_sans_entrainer()
    evenement = journal.lire_derniers(1)[0]
    assert evenement["type"] == "chargement_modeles"
    assert "FD001__lstm_g45.pt" in evenement["modeles_indisponibles"]["lstm"]
    assert "lstm" not in evenement["modeles_charges"]


@pytest.mark.parametrize("contenu", [b"coucou", b"", b"x" * 500])
def test_joblib_corrompu_est_indisponible_pas_un_plantage(dossier_copie, contenu):
    """
    Un .joblib de XGBoost illisible (texte, vide, octets quelconques) n'est pas une exception : le modele est
    indisponible avec « fichier illisible » et le nom du fichier ; les reseaux continuent. (Avec
    entrainer_si_absent=True, le modele serait reentraine : comportement voulu pour un fichier absent ou perime.)
    """
    exiger_joblib()
    chemin = inf.chemin_artefact_arbres("FD001", "xgboost_phase3")
    with open(chemin, "wb") as fichier:
        fichier.write(contenu)

    inference = charger_sans_entrainer()

    assert list(inference["indisponibles"]) == ["xgboost_phase3"]
    raison = inference["indisponibles"]["xgboost_phase3"]
    assert "fichier illisible" in raison
    assert "FD001__xgboost_phase3.joblib" in raison
    verifier_les_autres_predisent(inference, ["xgboost_phase3"])


def test_joblib_tronque_sans_entrainement_nomme_le_fichier(dossier_copie):
    """Un .joblib coupe en deux (copie interrompue) est indisponible, sans entrainement, avec le nom du fichier."""
    exiger_joblib()
    chemin = inf.chemin_artefact_arbres("FD001", "xgboost_phase3")
    with open(chemin, "rb") as fichier:
        octets = fichier.read()
    with open(chemin, "wb") as fichier:
        fichier.write(octets[: len(octets) // 2])

    inference = charger_sans_entrainer()

    assert "FD001__xgboost_phase3.joblib" in inference["indisponibles"]["xgboost_phase3"]
    assert os.path.getsize(chemin) == len(octets) // 2  # sauvegarder=False : le fichier fautif n'a pas ete reecrit
