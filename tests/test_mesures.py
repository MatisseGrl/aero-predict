"""
Tests des mesures non fonctionnelles : scripts/mesurer_performances.py et scripts/rejouer_pour_le_jury.py.
Lancement, depuis la racine du depot : python -m pytest -p no:cacheprovider -q tests/test_mesures.py

(a) `test_mediane_p95_max_calcules_a_la_main` : l'agregation (mediane, 95e centile, maximum) sur deux petits cas
    calcules a la main ;
(b) `test_agregation_latence_froid_a_part` : une latence = preparation + modele, et l'appel a froid ne compte pas dans
    la mediane ni le p95 ;
(c) `test_archive_json_coherente_avec_le_brut` : chaque mediane et chaque p95 du JSON archive se recalcule a partir du
    fichier brut (une ligne par appel), et le verdict face a l'objectif en decoule ;
(d) `test_verdicts_sur_un_modele_factice` : le rejeu renvoie « identique au rapport », « identique a la reference de cette
    plateforme », « plateforme non referencee » ou « ECART » selon l'ecart a la valeur publiee ou a la reference de la
    plateforme, sur des predictions fabriquees ;
(e) `test_planification_des_appels` et `test_rejeu_reel_xgboost_fd001` : le plan de mesure est sans hasard et le vrai
    modele repond avec ses temps ; ce dernier lit models/ et se saute quand les fichiers manquent.

Les tests (c) et (e) se sautent proprement, avec la commande a lancer, quand l'archive ou les modeles manquent.
"""

import glob
import os
import statistics
import sys

import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)
sys.path.insert(0, os.path.join(RACINE_DEPOT, "scripts"))

# src.inference importe xgboost AVANT torch (ordre voulu, voir src/deep_learning.py) : importe avant les scripts
from src import inference as inf  # noqa: E402
import mesurer_performances as mp  # noqa: E402
import rejouer_pour_le_jury as rj  # noqa: E402

COMMANDE_MESURE = "python scripts/mesurer_performances.py"
COMMANDE_PREPARATION = "python scripts/preparer_demo.py"


def test_mediane_p95_max_calcules_a_la_main():
    """Mediane, 95e centile et maximum de petites series dont on connait la reponse a la main."""
    # 1, 2, 3, 4, 5 : mediane = 3 ; p95 : position 0,95 x 4 = 3,8 -> 4 + 0,8 x (5 - 4) = 4,8 ; maximum = 5
    resume = mp.resumer_valeurs([5, 1, 3, 2, 4])  # ordre melange expres : le resultat ne depend pas de l'ordre
    assert resume["nb"] == 5
    assert resume["mediane"] == pytest.approx(3.0)
    assert resume["p95"] == pytest.approx(4.8)
    assert resume["max"] == pytest.approx(5.0)

    # 10, 20, 30, 40 : mediane = (20 + 30) / 2 = 25 ; p95 : position 0,95 x 3 = 2,85 -> 30 + 0,85 x 10 = 38,5
    resume = mp.resumer_valeurs([10, 20, 30, 40])
    assert resume["mediane"] == pytest.approx(25.0)
    assert resume["p95"] == pytest.approx(38.5)
    assert resume["max"] == pytest.approx(40.0)


def test_agregation_latence_froid_a_part():
    """Latence = preparation + modele ; l'appel a froid est donne a part et ne compte pas dans la mediane ni le p95."""
    lignes = []
    # un appel a froid tres lent (100 + 100 ms), puis trois appels a chaud de 5, 6 et 7 ms au total
    lignes.append({"sous_jeu": "FD001", "modele": "m", "moteur": 1, "cycle": 1, "appel": 0, "a_froid": 1,
                   "temps_preparation_ms": 100.0, "temps_modele_ms": 100.0})
    temps_chauds = [(3.0, 2.0), (3.0, 3.0), (4.0, 3.0)]
    numero = 1
    for temps in temps_chauds:
        lignes.append({"sous_jeu": "FD001", "modele": "m", "moteur": 1, "cycle": numero, "appel": numero, "a_froid": 0,
                       "temps_preparation_ms": temps[0], "temps_modele_ms": temps[1]})
        numero = numero + 1
    agreges = mp.agreger_lignes(lignes, objectif_ms=6.5)
    mesure = agreges["FD001"]["m"]
    assert mesure["nb"] == 3  # le froid n'est pas compte
    assert mesure["a_froid_ms"] == pytest.approx(200.0)
    assert mesure["mediane_ms"] == pytest.approx(6.0)  # latences 5, 6, 7
    assert mesure["p95_ms"] == pytest.approx(6.9)  # position 0,95 x 2 = 1,9 -> 6 + 0,9 x 1
    assert mesure["max_ms"] == pytest.approx(7.0)
    assert mesure["ecart_p95_objectif_ms"] == pytest.approx(0.4)  # 6,9 - 6,5
    assert mesure["objectif_tenu"] is False  # 6,9 > 6,5


def dernier_json_archive():
    """Chemin du JSON de performances le plus recent de docs/resultats/mesures/, ou None s'il n'y en a pas."""
    fichiers = sorted(glob.glob(os.path.join(mp.DOSSIER_MESURES, "performances_*.json")))
    if len(fichiers) == 0:
        return None
    return fichiers[-1]


def test_archive_json_coherente_avec_le_brut():
    """Chaque mediane et chaque p95 publies se recalculent a partir du fichier brut, a l'ecart d'arrondi pres."""
    chemin_json = dernier_json_archive()
    if chemin_json is None:
        pytest.skip(f"aucune mesure archivee dans docs/resultats/mesures/ ; la produire avec : {COMMANDE_MESURE}")
    chemin_brut = chemin_json.replace(".json", "_brut.csv.gz")
    if not os.path.exists(chemin_brut):
        pytest.skip(f"fichier brut absent ({os.path.basename(chemin_brut)}) ; regenerer avec : {COMMANDE_MESURE}")

    import json
    with open(chemin_json, "r", encoding="utf-8") as fichier:
        archive = json.load(fichier)
    lignes = mp.lire_brut(chemin_brut)
    assert len(lignes) > 0

    # recalcul independant de `agreger_lignes` : statistics.median et un 95e centile calcule a la main
    latences = {}
    for ligne in lignes:
        if int(ligne["a_froid"]) == 1:
            continue
        cle = (ligne["sous_jeu"], ligne["modele"])
        if cle not in latences:
            latences[cle] = []
        latences[cle].append(float(ligne["temps_preparation_ms"]) + float(ligne["temps_modele_ms"]))

    nb_verifies = 0
    for sous_jeu in archive["sous_jeux"]:
        for modele in archive["sous_jeux"][sous_jeu]["modeles"]:
            publie = archive["sous_jeux"][sous_jeu]["modeles"][modele]
            valeurs = sorted(latences[(sous_jeu, modele)])
            assert len(valeurs) == publie["nb"] >= 200, f"{sous_jeu}/{modele} : moins de 200 appels a chaud"
            # 95e centile a la main : interpolation lineaire entre les deux valeurs qui encadrent la position 0,95 x (n - 1)
            position = 0.95 * (len(valeurs) - 1)
            bas = int(position)
            part = position - bas
            p95 = valeurs[bas] + part * (valeurs[min(bas + 1, len(valeurs) - 1)] - valeurs[bas])
            assert publie["mediane_ms"] == pytest.approx(statistics.median(valeurs), abs=1e-3), f"{sous_jeu}/{modele}"
            assert publie["p95_ms"] == pytest.approx(p95, abs=1e-3), f"{sous_jeu}/{modele}"
            assert publie["max_ms"] == pytest.approx(valeurs[-1], abs=1e-3), f"{sous_jeu}/{modele}"
            # le verdict decoule de l'objectif ecrit dans le JSON (200 ms au p95, commit 0bf69cd)
            assert publie["objectif_tenu"] == (publie["p95_ms"] <= archive["objectif"]["valeur_ms"])
            nb_verifies = nb_verifies + 1
    assert nb_verifies > 0
    assert archive["objectif"]["commit"].startswith("0bf69cd")  # l'objectif vient de l'historique, pas de cette mesure
    assert archive["objectif"]["trace_main_commit"] == "f2389b8"  # seconde source, atteignable depuis main
    # le premier chargement est publie a part ; la memoire est relevee avec un seul jeu de modeles (pas de pic de rechargement)
    for sous_jeu in archive["sous_jeux"]:
        bloc = archive["sous_jeux"][sous_jeu]
        assert bloc["chargement_s"]["a_froid_s"] > 0
        assert bloc["memoire_mo"]["fin_mo"] >= bloc["memoire_mo"]["apres_premier_chargement_mo"]


def test_latence_archivee_tient_l_objectif():
    """Exigence EX-23 : dans la derniere mesure archivee, le 95e centile de chaque modele tient l'objectif de latence."""
    chemin_json = dernier_json_archive()
    if chemin_json is None:
        pytest.skip(f"aucune mesure archivee dans docs/resultats/mesures/ ; la produire avec : {COMMANDE_MESURE}")
    import json
    with open(chemin_json, "r", encoding="utf-8") as fichier:
        archive = json.load(fichier)
    objectif_ms = archive["objectif"]["valeur_ms"]  # objectif anterieur a la mesure (voir scripts/mesurer_performances.py)
    nb_verifies = 0
    for sous_jeu in archive["sous_jeux"]:
        for modele in archive["sous_jeux"][sous_jeu]["modeles"]:
            p95_ms = archive["sous_jeux"][sous_jeu]["modeles"][modele]["p95_ms"]
            # un depassement fait echouer le test : l'exigence passerait alors « non satisfaite » dans la matrice
            assert p95_ms <= objectif_ms, f"{sous_jeu}/{modele} : p95 {p95_ms:.1f} ms au-dessus de {objectif_ms:.0f} ms"
            nb_verifies = nb_verifies + 1
    assert nb_verifies >= 4  # au moins un modele par sous-jeu a ete mesure


def test_verdicts_sur_un_modele_factice():
    """Le rejeu dit « identique », « identique a la reference de cette plateforme », « non referencee » ou « ECART » (predictions fabriquees)."""
    y_vrai = [10.0, 20.0, 30.0, 40.0]
    y_predit = [12.0, 17.0, 33.0, 38.0]  # un modele factice : erreurs +2, -3, +3, -2

    # 1. valeurs publiees = valeurs recalculees, arrondies comme dans le rapport : identique
    reference = rj.comparer_au_publie(y_vrai, y_predit, {"rmse": 0.0, "score_nasa": 0.0})
    publie = {"rmse": round(reference["rmse"], 2), "score_nasa": round(reference["score_nasa"], 1)}
    assert rj.comparer_au_publie(y_vrai, y_predit, publie)["verdict"] == rj.VERDICT_IDENTIQUE
    # le RMSE de ce cas se calcule a la main : racine((4 + 9 + 9 + 4) / 4) = racine(6,5)
    assert reference["rmse"] == pytest.approx(6.5 ** 0.5)

    # 2. publie un peu different (0,05 de RMSE) : sans reference de plateforme, le plus petit ecart est un ECART (cas du LSTM)
    proche = {"rmse": publie["rmse"] + 0.05, "score_nasa": publie["score_nasa"]}
    assert rj.comparer_au_publie(y_vrai, y_predit, proche)["verdict"] == rj.VERDICT_ECART

    # 3. modele a references par plateforme (cas de XGBoost) : la reference d'origine (publie) n'est plus le critere
    plateforme = ("Darwin", "arm64")
    par_plateforme = {plateforme: {"rmse": reference["rmse"] + 0.001, "score_nasa": reference["score_nasa"] - 0.05}}
    xgboost = {"rmse": publie["rmse"] + 0.30, "score_nasa": publie["score_nasa"] + 20.0, "par_plateforme": par_plateforme}
    #    a) plateforme referencee, chiffres a l'arrondi pres de sa reference : identique a la reference de cette plateforme
    assert rj.comparer_au_publie(y_vrai, y_predit, xgboost, plateforme)["verdict"] == rj.VERDICT_PLATEFORME
    #    b) plateforme referencee, RMSE hors de l'arrondi (0,05 > 0,005) : ECART, donc regression
    loin = {"rmse": par_plateforme[plateforme]["rmse"] - 0.05, "score_nasa": par_plateforme[plateforme]["score_nasa"]}
    regression = {"rmse": publie["rmse"], "score_nasa": publie["score_nasa"], "par_plateforme": {plateforme: loin}}
    assert rj.comparer_au_publie(y_vrai, y_predit, regression, plateforme)["verdict"] == rj.VERDICT_ECART
    #    c) plateforme non referencee : ni verdict d'ecart, ni erreur
    inconnue = rj.comparer_au_publie(y_vrai, y_predit, xgboost, ("Windows", "AMD64"))
    assert inconnue["verdict"] == rj.VERDICT_NON_REFERENCEE
    assert "reference_plateforme" not in inconnue


def test_references_du_rejeu_importees_du_script_de_generation():
    """Le rejeu utilise les references par plateforme du script de generation (importees, pas recopiees) et les chiffres publies de FD001."""
    import generer_predictions_arbres as gpa
    assert rj.PUBLIE["FD001"]["xgboost_phase3"]["par_plateforme"] is gpa.REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME
    assert (rj.PUBLIE["FD001"]["lstm"]["rmse"], rj.PUBLIE["FD001"]["lstm"]["score_nasa"]) == (11.16, 227.2)
    assert "par_plateforme" not in rj.PUBLIE["FD001"]["lstm"]  # le LSTM reste controle a l'identique, sur toute plateforme
    # reference d'origine de XGBoost (machine de Matisse), rappelee dans l'affichage
    assert (rj.PUBLIE["FD001"]["xgboost_phase3"]["rmse"], rj.PUBLIE["FD001"]["xgboost_phase3"]["score_nasa"]) == (12.73, 223.5)


def test_rejeu_reel_xgboost_sur_la_plateforme_courante():
    """Rejeu reel de XGBoost FD001 : « identique a la reference » sur une plateforme referencee ; sans erreur sinon (lit models/ ; saute sans fichier)."""
    inference = inf.charger_modeles("FD001", modeles=["xgboost_phase3"], entrainer_si_absent=False, sauvegarder=False)
    if "xgboost_phase3" not in inference["modeles"]:
        pytest.skip(f"modele xgboost_phase3 de FD001 absent de models/ ; le fabriquer avec : {COMMANDE_PREPARATION}")
    moteurs, vraies, predites = rj.predire_derniers_cycles(inference, "FD001", ["xgboost_phase3"])
    comparaison = rj.comparer_au_publie(vraies, predites["xgboost_phase3"], rj.PUBLIE["FD001"]["xgboost_phase3"])
    if comparaison["verdict"] == rj.VERDICT_NON_REFERENCEE:
        pytest.skip(f"plateforme {comparaison['plateforme']} sans reference XGBoost (scripts/generer_predictions_arbres.py ; ADR-0011)")
    assert comparaison["verdict"] == rj.VERDICT_PLATEFORME, comparaison


def test_planification_des_appels():
    """Le plan de mesure est sans hasard : meme plan a chaque appel, bon nombre d'appels, cycles dans les mesures du moteur."""
    appels, mesures_par_moteur = mp.planifier_appels("FD001", 12, 20)
    autres_appels, _ = mp.planifier_appels("FD001", 12, 20)
    assert appels == autres_appels
    assert len(appels) == 12 * 20
    assert len(mesures_par_moteur) == 12  # 12 moteurs distincts
    for appel in appels:
        moteur = appel[0]
        cycle = appel[1]
        assert 1 <= cycle <= len(mesures_par_moteur[moteur])
    # le premier moteur est observe du cycle 1 au dernier cycle : les cycles couvrent toute la vie du moteur
    premier_moteur = appels[0][0]
    cycles_du_premier = []
    for appel in appels:
        if appel[0] == premier_moteur:
            cycles_du_premier.append(appel[1])
    assert cycles_du_premier[0] == 1
    assert cycles_du_premier[-1] == len(mesures_par_moteur[premier_moteur])


def test_rejeu_reel_xgboost_fd001():
    """Le vrai XGBoost de FD001 repond au cycle t avec ses temps de preparation et de modele (lit models/ ; saute sans fichier)."""
    inference = inf.charger_modeles("FD001", modeles=["xgboost_phase3"], entrainer_si_absent=False, sauvegarder=False)
    if "xgboost_phase3" not in inference["modeles"]:
        pytest.skip(f"modele xgboost_phase3 de FD001 absent de models/ ; le fabriquer avec : {COMMANDE_PREPARATION}")
    moteurs, vraies, predites = rj.predire_derniers_cycles(inference, "FD001", ["xgboost_phase3"])
    assert len(moteurs) == 100
    assert len(predites["xgboost_phase3"]) == 100
    resume = rj.mesurer_latence(inference, "FD001", ["xgboost_phase3"])["xgboost_phase3"]
    assert resume["nb"] == 100  # 10 moteurs x 10 cycles
    assert 0.0 < resume["mediane"] <= resume["p95"] <= resume["max"]
