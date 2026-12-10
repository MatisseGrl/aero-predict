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

(f) `test_series_de_latence_p95_par_serie`, `test_brut_porte_la_colonne_serie`, `test_texte_rapport_archive` : la mesure repetee
    (colonne « serie » du brut, p95 de chaque serie, minimum, maximum, etendue) et le rapport direct / archive du rejeu ;
(f bis) `test_echantillon_de_latence_aligne_sur_l_archive`, `test_plage_de_coherence_*` : le rejeu mesure autant d'appels qu'une
    serie de l'archive, et la plage de coherence direct / archive (facteur declare, plus grand p95 archive) rend « coherent »,
    « hors plage » ou « sans objet » ;
(g) `test_comparaison_au_fichier_de_predictions`, `test_moteur_inexistant_refuse_avant_le_rejeu` : la comparaison de FD002 a
    FD004 aux metriques_test du fichier de predictions (regle de plateforme de XGBoost comprise) et le refus immediat d'un
    numero de moteur inconnu.

(h) option --demonstration (aucun artefact necessaire) : `test_lignes_de_verdict_extraites_de_l_affichage`,
    `test_commande_chronometree_*` (code de sortie, sortie et delai depasse decode), `test_plan_et_mesure_des_rejeux_*`,
    `test_prediction_complete_*` (une cle de dict ne suffit pas), `test_ecriture_de_l_archive_et_section_du_readme`,
    `test_readme_sans_mesure_de_demonstration_inchange` et `test_archive_demonstration_versionnee_coherente`, qui se
    saute tant que l'archive versionnee n'existe pas.

(i) option --api (latence HTTP de l'API) : `test_resume_des_appels_http_calcule_a_la_main`, `test_cas_de_la_mesure_http`,
    `test_moteur_le_plus_long_trouve_par_le_calcul` (le moteur long est cherche en parcourant l'API, pas ecrit en dur),
    `test_section_api_du_readme_remplacee_et_ordonnee`, `test_mesure_http_reelle_de_l_api` (lance vraiment l'API avec peu d'appels
    dans un dossier temporaire, 6 cas dont 2 sur le moteur le plus long ; se saute proprement si uvicorn, httpx ou les modeles
    manquent) et `test_archive_api_versionnee_coherente` (l'archive versionnee, si elle existe : cas, 240 appels, p95 et max
    recalcules depuis le brut ; elle se saute tant qu'aucune archive n'existe).

Les tests (c) et (e) se sautent proprement, avec la commande a lancer, quand l'archive ou les modeles manquent.
"""

import glob
import os
import statistics
import sys
import tempfile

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
    valeurs_par_serie = {}
    for ligne in lignes:
        if int(ligne["a_froid"]) == 1:
            continue
        cle = (ligne["sous_jeu"], ligne["modele"])
        if cle not in latences:
            latences[cle] = []
        latences[cle].append(float(ligne["temps_preparation_ms"]) + float(ligne["temps_modele_ms"]))
        # meme regroupement par serie (une ancienne ligne sans colonne serie compte pour la serie 1)
        numero = ligne.get("serie") or "1"
        if cle not in valeurs_par_serie:
            valeurs_par_serie[cle] = {}
        if numero not in valeurs_par_serie[cle]:
            valeurs_par_serie[cle][numero] = []
        valeurs_par_serie[cle][numero].append(float(ligne["temps_preparation_ms"]) + float(ligne["temps_modele_ms"]))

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
            # bloc "series" (archives recentes) : p95 de chaque serie recalcule a la main depuis le brut, meme interpolation
            if "series" in publie:
                p95_recalcules = []
                for numero_serie in sorted(valeurs_par_serie[(sous_jeu, modele)].keys()):
                    valeurs_serie = sorted(valeurs_par_serie[(sous_jeu, modele)][numero_serie])
                    position_s = 0.95 * (len(valeurs_serie) - 1)
                    bas_s = int(position_s)
                    part_s = position_s - bas_s
                    p95_recalcules.append(valeurs_serie[bas_s] + part_s * (valeurs_serie[min(bas_s + 1, len(valeurs_serie) - 1)] - valeurs_serie[bas_s]))
                assert publie["series"]["nb_series"] == len(p95_recalcules), f"{sous_jeu}/{modele}"
                assert publie["series"]["p95_par_serie_ms"] == pytest.approx(p95_recalcules, abs=1e-3), f"{sous_jeu}/{modele}"
                assert publie["series"]["p95_min_ms"] == pytest.approx(min(p95_recalcules), abs=1e-3)
                assert publie["series"]["p95_max_ms"] == pytest.approx(max(p95_recalcules), abs=1e-3)
                assert publie["series"]["p95_etendue_ms"] == pytest.approx(max(p95_recalcules) - min(p95_recalcules), abs=1e-3)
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
    """Rejeu reel du XGBoost versionne de FD001 : « identique a la reference » de sa plateforme d'entrainement (Mac), sur toute machine (lit models/ ; saute sans fichier)."""
    inference = inf.charger_modeles("FD001", modeles=["xgboost_phase3"], entrainer_si_absent=False, sauvegarder=False)
    if "xgboost_phase3" not in inference["modeles"]:
        pytest.skip(f"modele xgboost_phase3 de FD001 absent de models/ ; le fabriquer avec : {COMMANDE_PREPARATION}")
    moteurs, vraies, predites = rj.predire_derniers_cycles(inference, "FD001", ["xgboost_phase3"])
    # Le XGBoost versionne (models/FD001__xgboost_phase3.joblib) a ete ENTRAINE sur le Mac de l'equipe : on le compare a la
    # reference de cette plateforme d'entrainement, pas de celle ou il tourne. La reference Linux (ADR-0011) decrit un XGBoost
    # REENTRAINE sous Linux (job rejeu-fd001), pas le fichier du Mac relu sous Linux (12,78 / 232,5 : verdict ECART a tort).
    comparaison = rj.comparer_au_publie(vraies, predites["xgboost_phase3"], rj.PUBLIE["FD001"]["xgboost_phase3"],
                                        plateforme=("Darwin", "arm64"))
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
    # meme echantillon qu'une serie de l'archive : 12 moteurs x 20 cycles (constantes de mesurer_performances, non recopiees)
    assert resume["nb"] == mp.NB_MOTEURS_DEFAUT * mp.NB_CYCLES_DEFAUT == 240
    assert 0.0 < resume["mediane"] <= resume["p95"] <= resume["max"]


def test_echantillon_de_latence_aligne_sur_l_archive():
    """Le rejeu reprend les constantes de la mesure archivee (12 x 20 = 240 appels par serie) et non ses propres chiffres."""
    assert rj.NB_MOTEURS_LATENCE == mp.NB_MOTEURS_DEFAUT
    assert rj.NB_CYCLES_LATENCE == mp.NB_CYCLES_DEFAUT
    assert rj.NB_MOTEURS_LATENCE * rj.NB_CYCLES_LATENCE == 240


def archivee_factice_avec_series():
    """Un modele archive dont le plus grand p95 de serie est 20 ms."""
    series = {"nb_series": 3, "p95_par_serie_ms": [18.0, 19.0, 20.0], "p95_min_ms": 18.0, "p95_max_ms": 20.0, "p95_etendue_ms": 2.0}
    return {"mediane_ms": 10.0, "p95_ms": 19.0, "series": series}


def test_plage_de_coherence_dans_la_plage_et_hors_plage():
    """p95 direct <= F x plus grand p95 archive : coherent, bornes comprises ; au-dela : hors plage, avec la limite et le rapport."""
    archivee = archivee_factice_avec_series()
    limite = rj.FACTEUR_COHERENCE_P95 * 20.0
    dedans = rj.verdict_coherence({"p95": limite}, archivee)
    assert dedans["verdict"] == rj.VERDICT_COHERENT
    assert abs(dedans["limite_ms"] - limite) < 1e-9
    dehors = rj.verdict_coherence({"p95": limite + 0.1}, archivee)
    assert dehors["verdict"] == rj.VERDICT_HORS_PLAGE
    assert "machine au calme" in dehors["verdict"]
    assert dehors["rapport_au_max"] > rj.FACTEUR_COHERENCE_P95
    # le facteur est un parametre : avec F = 1, 21 ms (> 20 ms) est hors plage
    assert rj.verdict_coherence({"p95": 21.0}, archivee, facteur=1.0)["verdict"] == rj.VERDICT_HORS_PLAGE


def test_plage_de_coherence_sans_series_archivees():
    """Sans archive ou sans series, aucun verdict de coherence n'est invente."""
    assert rj.verdict_coherence({"p95": 5.0}, None)["verdict"] == rj.VERDICT_COHERENCE_SANS_OBJET
    sans_series = {"mediane_ms": 10.0, "p95_ms": 19.0}
    assert rj.verdict_coherence({"p95": 5.0}, sans_series)["verdict"] == rj.VERDICT_COHERENCE_SANS_OBJET


def test_facteur_de_coherence_declare_au_dessus_de_la_dispersion_archivee():
    """Le facteur F declare couvre la dispersion entre series de l'archive versionnee (max / min de chaque modele)."""
    fichiers = sorted(glob.glob(os.path.join(mp.DOSSIER_MESURES, "performances_*.json")))
    if len(fichiers) == 0:
        pytest.skip(f"aucune archive dans docs/resultats/mesures/ ; la fabriquer avec : {COMMANDE_MESURE}")
    archive = rj.lire_derniere_archive()
    for sous_jeu in archive["sous_jeux"]:
        for modele, ligne in archive["sous_jeux"][sous_jeu]["modeles"].items():
            if ligne.get("series") is None:
                continue
            rapport = ligne["series"]["p95_max_ms"] / ligne["series"]["p95_min_ms"]
            assert rapport < rj.FACTEUR_COHERENCE_P95, f"{sous_jeu} {modele} : dispersion x{rapport:.2f}"


def rejouer_avec_latence_factice(monkeypatch, capsys, p95, archive):
    """Lance le vrai main du rejeu (XGBoost, FD001) avec une latence et une archive factices ; renvoie (code, sortie). Saute sans modele."""
    inference = inf.charger_modeles("FD001", modeles=["xgboost_phase3"], entrainer_si_absent=False, sauvegarder=False)
    if "xgboost_phase3" not in inference["modeles"]:
        pytest.skip(f"modele xgboost_phase3 de FD001 absent de models/ ; le fabriquer avec : {COMMANDE_PREPARATION}")
    mesure = {"nb": 240, "mediane": p95 / 2, "p95": p95, "max": p95}

    def latence_factice(inference_, sous_jeu, modeles):
        """Remplace mesurer_latence : renvoie la mesure factice, sans appeler le modele."""
        return {"xgboost_phase3": mesure}

    def archive_factice_lue():
        """Remplace lire_derniere_archive : renvoie l'archive factice ou None."""
        return archive

    monkeypatch.setattr(rj, "mesurer_latence", latence_factice)
    monkeypatch.setattr(rj, "lire_derniere_archive", archive_factice_lue)
    code = rj.main(["--modeles", "xgboost_phase3"])
    return code, capsys.readouterr().out


def test_affichage_hors_plage_avec_charge_et_code_de_sortie_inchange(monkeypatch, capsys):
    """p95 direct au-dela de F x archive : « hors plage », charge affichee, objectif de 200 ms tenu, donc code de sortie 0."""
    archive = {"date": "2026-12-08", "sous_jeux": {"FD001": {"modeles": {"xgboost_phase3": archivee_factice_avec_series()}}}}
    code, sortie = rejouer_avec_latence_factice(monkeypatch, capsys, 20.0 * rj.FACTEUR_COHERENCE_P95 + 1.0, archive)
    assert "COHÉRENCE DIRECT / ARCHIVE : " + rj.VERDICT_HORS_PLAGE in sortie
    assert "charge de la machine" in sortie
    assert "objectif tenu" in sortie
    # le code de sortie ne depend que des ECART : sans ECART dans l'affichage (chiffres publies ou objectif), il vaut 0 malgre « hors plage »
    if "ECART" not in sortie:
        assert code == 0


def test_affichage_sans_objet_quand_aucune_serie_archivee(monkeypatch, capsys):
    """Sans archive, la ligne de coherence globale est quand meme affichee, « sans objet »."""
    code, sortie = rejouer_avec_latence_factice(monkeypatch, capsys, 10.0, None)
    assert "COHÉRENCE DIRECT / ARCHIVE : " + rj.VERDICT_COHERENCE_SANS_OBJET in sortie
    assert "charge de la machine" in sortie


def lignes_factices_en_series():
    """Deux series d'un modele : latences (chaud) 1, 2, 3, 4, 5 ms puis 11, 12, 13, 14, 15 ms ; un appel a froid de 99 ms."""
    lignes = []
    lignes.append({"sous_jeu": "FD001", "modele": "m", "serie": 1, "moteur": 1, "cycle": 1, "appel": 0, "a_froid": 1,
                   "temps_preparation_ms": 90.0, "temps_modele_ms": 9.0})
    for serie in [1, 2]:
        for numero in range(1, 6):
            latence = numero + 10 * (serie - 1)
            lignes.append({"sous_jeu": "FD001", "modele": "m", "serie": serie, "moteur": 1, "cycle": numero, "appel": numero,
                           "a_froid": 0, "temps_preparation_ms": 0.5, "temps_modele_ms": latence - 0.5})
    return lignes


def test_series_de_latence_p95_par_serie():
    """Le p95 de chaque serie, leur minimum, leur maximum et leur etendue se calculent a la main ; les statistiques globales reunissent les series."""
    mesure = mp.agreger_lignes(lignes_factices_en_series(), objectif_ms=100.0)["FD001"]["m"]
    # serie 1 : latences 1..5, p95 = 4,8 (voir test_mediane_p95_max_calcules_a_la_main) ; serie 2 : 11..15, p95 = 14,8
    assert mesure["series"]["nb_series"] == 2
    assert mesure["series"]["p95_par_serie_ms"] == pytest.approx([4.8, 14.8])
    assert mesure["series"]["p95_min_ms"] == pytest.approx(4.8)
    assert mesure["series"]["p95_max_ms"] == pytest.approx(14.8)
    assert mesure["series"]["p95_etendue_ms"] == pytest.approx(10.0)
    # toutes series reunies : 1..5 et 11..15, dix valeurs ; le froid (99 ms) est mis de cote
    assert mesure["nb"] == 10
    assert mesure["max_ms"] == pytest.approx(15.0)
    assert mesure["a_froid_ms"] == pytest.approx(99.0)
    # une ligne sans colonne « serie » (archive anterieure) compte comme la serie 1 : etendue nulle
    anciennes = []
    for ligne in lignes_factices_en_series():
        if ligne["serie"] == 1:
            ancienne = dict(ligne)
            del ancienne["serie"]
            anciennes.append(ancienne)
    ancienne_mesure = mp.agreger_lignes(anciennes, objectif_ms=100.0)["FD001"]["m"]
    assert ancienne_mesure["series"]["nb_series"] == 1
    assert ancienne_mesure["series"]["p95_etendue_ms"] == pytest.approx(0.0)


def test_brut_porte_la_colonne_serie(tmp_path):
    """Le CSV brut ecrit puis relu garde la colonne « serie » et se reagrege a l'identique."""
    assert "serie" in mp.COLONNES_BRUT
    chemin = str(tmp_path / "brut.csv.gz")
    lignes = lignes_factices_en_series()
    mp.ecrire_brut(lignes, chemin)
    relues = mp.lire_brut(chemin)
    assert len(relues) == len(lignes)
    series_relues = set()
    for ligne in relues:
        series_relues.add(ligne["serie"])
    assert series_relues == {"1", "2"}
    avant = mp.agreger_lignes(lignes, objectif_ms=100.0)
    apres = mp.agreger_lignes(relues, objectif_ms=100.0)
    assert avant["FD001"]["m"]["series"] == apres["FD001"]["m"]["series"]


def test_texte_rapport_archive():
    """Le rapport direct / archive donne les rapports mediane et p95 et, si l'archive en a, la plage entre series ; sinon il le dit."""
    direct = {"mediane": 30.0, "p95": 60.0}
    sans_serie = rj.texte_rapport_archive(direct, {"mediane_ms": 10.0, "p95_ms": 20.0})
    assert "médiane x3.0" in sans_serie and "p95 x3.0" in sans_serie
    assert "sans plage entre séries" in sans_serie
    avec_series = {"mediane_ms": 10.0, "p95_ms": 20.0,
                   "series": {"nb_series": 3, "p95_min_ms": 18.0, "p95_max_ms": 22.0, "p95_etendue_ms": 4.0}}
    texte = rj.texte_rapport_archive(direct, avec_series)
    assert "3 séries" in texte and "18.0 à 22.0 ms" in texte and "étendue 4.0 ms" in texte
    assert "sans objet" in rj.texte_rapport_archive(direct, None)


def test_comparaison_au_fichier_de_predictions():
    """FD002 a FD004 : verdict identique / ECART face aux metriques_test du fichier ; XGBoost sur plateforme inconnue : pas de verdict."""
    y_vrai = [10.0, 20.0, 30.0, 40.0]
    y_predit = [12.0, 17.0, 33.0, 38.0]
    ref = rj.comparer_au_publie(y_vrai, y_predit, {"rmse": 0.0, "score_nasa": 0.0})
    fichier = {"rmse": ref["rmse"] + 0.001, "score_nasa": ref["score_nasa"] - 0.05}  # dans l'arrondi (0,005 et 0,1)
    assert rj.comparer_au_fichier(y_vrai, y_predit, fichier, "lstm")["verdict"] == rj.VERDICT_FICHIER
    loin = {"rmse": ref["rmse"] + 0.05, "score_nasa": ref["score_nasa"]}  # 0,05 > 0,005
    assert rj.comparer_au_fichier(y_vrai, y_predit, loin, "lstm")["verdict"] == rj.VERDICT_ECART
    # XGBoost : plateforme referencee -> verdict ; plateforme absente -> aucun verdict (ni erreur), meme avec un grand ecart
    referencee = ("Darwin", "arm64")
    assert referencee in rj.REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME
    assert rj.comparer_au_fichier(y_vrai, y_predit, fichier, "xgboost_phase3", referencee)["verdict"] == rj.VERDICT_FICHIER
    assert rj.comparer_au_fichier(y_vrai, y_predit, loin, "xgboost_phase3", referencee)["verdict"] == rj.VERDICT_ECART
    inconnue = rj.comparer_au_fichier(y_vrai, y_predit, loin, "xgboost_phase3", ("Windows", "AMD64"))
    assert inconnue["verdict"] == rj.VERDICT_NON_REFERENCEE
    assert rj.comparer_au_fichier(y_vrai, y_predit, loin, "lstm", ("Windows", "AMD64"))["verdict"] == rj.VERDICT_ECART  # la regle ne vise que XGBoost


@pytest.mark.parametrize("moteur", ["0", "101", "-3"])
def test_moteur_inexistant_refuse_avant_le_rejeu(moteur, capsys, monkeypatch):
    """Un numero de moteur hors de la liste est refuse tout de suite : aucun modele n'est charge, aucun moteur n'est rejoue."""
    def interdit(*arguments, **options):
        """Remplace charger_modeles : echoue si le rejeu charge les modeles avant d'avoir valide le numero de moteur."""
        raise AssertionError("charger_modeles ne doit pas etre appele avant la validation du moteur")
    monkeypatch.setattr(rj.inf, "charger_modeles", interdit)
    code = rj.main(["--moteur", moteur])
    sortie = capsys.readouterr().out
    assert code == 1
    assert "REFUS" in sortie and "Rien n'a été rejoué" in sortie


# ---------------------------------------------------------------------------------------------------
# Option --demonstration : durees des rejeux et de l'ouverture de la page (aucun artefact necessaire)
# ---------------------------------------------------------------------------------------------------

def sortie_factice_de_rejeu(duree_s=1.5, code=0):
    """Fabrique le dict que renvoie `lancer_commande_chronometree`, avec un affichage de rejeu plausible."""
    sortie = ("[1/3] Rechargement\n"
              "      XGBoost              12.73   12.73   +0.00       223.5   223.5    +0.0   identique au rapport\n"
              "      un texte sans verdict\n"
              "  Aucun écart. Durée totale (imports compris) : 6.1 s\n")
    return {"duree_s": duree_s, "code_sortie": code, "delai_depasse": False, "sortie": sortie}


def page_factice():
    """Fabrique un resultat de mesure de la page : 1 premiere ouverture et 2 suivantes."""
    ouvertures = []
    for rang, total in [(1, 1.4), (2, 0.4), (3, 0.5)]:
        imports = 0.0
        if rang == 1:
            imports = 2.0
        ouvertures.append({"rang": rang, "imports_s": imports, "ouverture_s": total / 2, "choix_moteur_s": total / 4, "prediction_s": total / 4,
                           "total_s": total, "exceptions": 0, "prediction_affichee": True})
    changements = []
    for vers, total in [("FD002", 3.0), ("FD001", 0.5)]:
        changements.append({"vers": vers, "sous_jeu_s": total / 2, "choix_moteur_s": total / 4, "prediction_s": total / 4,
                            "total_s": total, "exceptions": 0, "prediction_affichee": True})
    return {"ouvertures": ouvertures, "changements": changements, "cycle": 5, "duree_processus_s": 4.0, "code_sortie": 0, "sortie": "ouverture 1 : 1.4 s\n"}


def archive_factice(rejeux, propre=True):
    """Assemble une archive de demonstration a partir de rejeux factices et d'une page factice."""
    conditions = {"commit": "abc123", "arbre_de_travail_propre": propre, "systeme": "SystemeEssai", "processeur": "CPU essai"}
    debut = mp.datetime.datetime(2026, 12, 8, 10, 0, 0)
    fin = mp.datetime.datetime(2026, 12, 8, 10, 1, 0)
    return mp.assembler_archive_demonstration(rejeux, page_factice(), conditions, [1.0, 1.1, 1.2], [1.3, 1.2, 1.2], debut, fin)


def test_lignes_de_verdict_extraites_de_l_affichage():
    """Seules les lignes de verdict et de duree totale sont gardees, sans espaces de bord."""
    lignes = mp.extraire_lignes_verdict(sortie_factice_de_rejeu()["sortie"])
    assert len(lignes) == 2
    assert lignes[0].endswith("identique au rapport")
    assert lignes[1].startswith("Aucun écart")


def test_commande_chronometree_garde_code_et_sortie():
    """Une commande triviale : duree, code de sortie et texte affiche (sortie standard et erreurs) sont gardes."""
    resultat = mp.lancer_commande_chronometree([sys.executable, "-c", "import sys; print('bonjour'); sys.stderr.write('oups'); sys.exit(3)"])
    assert resultat["code_sortie"] == 3
    assert resultat["delai_depasse"] is False
    assert "bonjour" in resultat["sortie"]
    assert "oups" in resultat["sortie"]
    assert resultat["duree_s"] >= 0.0


def test_commande_chronometree_delai_depasse():
    """Un sous-processus trop lent est arrete et signale, sans code de sortie."""
    resultat = mp.lancer_commande_chronometree([sys.executable, "-c", "import time; time.sleep(30)"], delai_s=1)
    assert resultat["delai_depasse"] is True
    assert resultat["code_sortie"] is None
    # ce que le sous-processus avait deja affiche est garde en texte (pas « b'...' »), erreurs comprises
    resultat = mp.lancer_commande_chronometree(
        [sys.executable, "-c", "import sys, time; print('avant', flush=True); sys.stderr.write('erreur'); sys.stderr.flush(); time.sleep(30)"],
        delai_s=3)
    assert resultat["delai_depasse"] is True
    assert "avant" in resultat["sortie"]
    assert "erreur" in resultat["sortie"]
    assert "b'" not in resultat["sortie"]


def test_prediction_complete_exige_toutes_les_valeurs_et_aucune_exception():
    """Une liste vide (cle creee avant le calcul), une liste trop courte ou une exception ne comptent pas comme une prediction."""
    complet = {"live_predictions": {"xgboost": [1.0] * mp.CYCLE_PAGE, "lstm": [2.0] * mp.CYCLE_PAGE}}
    assert mp.prediction_complete(complet, 0) is True
    assert mp.prediction_complete(complet, 1) is False
    assert mp.prediction_complete({}, 0) is False
    assert mp.prediction_complete({"live_predictions": {}}, 0) is False
    assert mp.prediction_complete({"live_predictions": {"xgboost": []}}, 0) is False
    assert mp.prediction_complete({"live_predictions": {"xgboost": [1.0] * mp.CYCLE_PAGE, "lstm": [2.0]}}, 0) is False


def test_plan_et_mesure_des_rejeux_avec_executeur_factice():
    """3 rejeux de FD001, puis FD002, puis FD004 moteur 25 : les commandes passees a l'executeur sont les bonnes."""
    commandes = []

    def executeur(commande):
        """Remplace le sous-processus : memorise la commande et renvoie un affichage factice."""
        commandes.append(commande)
        return sortie_factice_de_rejeu(duree_s=2.0 + len(commandes))

    mesures = mp.mesurer_rejeux(3, executer=executeur)
    assert len(mesures) == 5
    assert len(commandes) == 5
    assert commandes[0][0] == sys.executable
    assert commandes[0][1].endswith("rejouer_pour_le_jury.py")
    assert commandes[3][2:] == ["--sous-jeu", "FD002"]
    assert commandes[4][2:] == ["--sous-jeu", "FD004", "--moteur", "25"]
    assert mesures[0]["nom"].startswith("FD001")
    assert mesures[4]["commande"].endswith("--moteur 25")
    assert mesures[1]["duree_s"] == 4.0
    assert len(mesures[0]["lignes_verdict"]) == 2


def test_ecriture_de_l_archive_et_section_du_readme(tmp_path):
    """JSON et sortie brute ecrits, section ajoutee sans toucher au README de latence, remplacee (pas dupliquee) au rappel."""
    rejeux = []
    for nom, duree in [("FD001 (rejeu 1)", 6.0), ("FD001 (rejeu 2)", 7.0), ("FD001 (rejeu 3)", 5.0), ("FD002", 17.0)]:
        rejeux.append({"nom": nom, "commande": "python scripts/rejouer_pour_le_jury.py", "duree_s": duree, "code_sortie": 0,
                       "delai_depasse": False, "lignes_verdict": ["identique | ok"], "sortie": "texte affiche par " + nom + "\n"})
    archive = archive_factice(rejeux, propre=False)
    # resume sur les seuls rejeux FD001 : minimum 5, mediane 6, maximum 7
    assert archive["resume_rejeux_fd001"]["min_s"] == 5.0
    assert archive["resume_rejeux_fd001"]["mediane_s"] == 6.0
    assert archive["resume_rejeux_fd001"]["max_s"] == 7.0
    assert archive["commit_affiche"] == "abc123 + modifications locales"
    assert archive["premiere_ouverture_total_s"] == 1.4
    assert archive["ouvertures_suivantes_total_s"]["nb"] == 2
    assert archive["premiere_ouverture_imports_s"] == 2.0
    assert len(archive["changements_de_sous_jeu"]) == 2

    dossier = str(tmp_path)
    readme = os.path.join(dossier, "README.md")
    with open(readme, "w", encoding="utf-8") as fichier:
        fichier.write("# Mesures de performance\n\nSection de latence inchangee.\n")
    noms = mp.ecrire_demonstration(archive, rejeux, page_factice(), dossier, "2026-12-08_1001")
    assert noms == ("demonstration_2026-12-08_1001.json", "demonstration_2026-12-08_1001_sortie_brute.txt")
    with open(os.path.join(dossier, noms[1]), "r", encoding="utf-8") as fichier:
        brut = fichier.read()
    assert "texte affiche par FD002" in brut
    assert "ouverture 1 : 1.4 s" in brut
    # une archive existante n'est jamais ecrasee
    assert mp.ecrire_demonstration(archive, rejeux, page_factice(), dossier, "2026-12-08_1001") is None

    assert mp.completer_readme_demonstration(dossier) is True
    assert mp.completer_readme_demonstration(dossier) is True  # rappel : la section est remplacee, pas dupliquee
    with open(readme, "r", encoding="utf-8") as fichier:
        texte = fichier.read()
    assert texte.startswith("# Mesures de performance\n\nSection de latence inchangee.")
    assert texte.count(mp.MARQUEUR_SECTION_DEMONSTRATION) == 1
    assert "## Durées de la démonstration" in texte
    assert "abc123 + modifications locales" in texte
    assert "SANS navigateur" in texte
    assert "Imports (s)" in texte
    assert "| vers FD002 |" in texte  # changement de sous-jeu publie
    assert "(3 passages ne donnent pas" in texte
    assert "identique / ok" in texte  # la barre verticale d'un verdict ne casse pas le tableau


def test_readme_sans_mesure_de_demonstration_inchange(tmp_path):
    """Sans mesure de demonstration dans le dossier, le README n'est pas touche."""
    readme = os.path.join(str(tmp_path), "README.md")
    with open(readme, "w", encoding="utf-8") as fichier:
        fichier.write("# Latence\n")
    assert mp.completer_readme_demonstration(str(tmp_path)) is False
    with open(readme, "r", encoding="utf-8") as fichier:
        assert fichier.read() == "# Latence\n"


def test_archive_demonstration_versionnee_coherente():
    """L'archive de demonstration versionnee (si elle existe) est coherente : codes de sortie, durees, resume, sortie brute."""
    fichiers = sorted(glob.glob(os.path.join(mp.DOSSIER_MESURES, "demonstration_*.json")))
    if len(fichiers) == 0:
        pytest.skip("aucune archive de demonstration (lancer python scripts/mesurer_performances.py --demonstration)")
    import json
    with open(fichiers[-1], "r", encoding="utf-8") as fichier:
        archive = json.load(fichier)
    noms = []
    durees_fd001 = []
    for rejeu in archive["rejeux"]:
        noms.append(rejeu["nom"])
        assert rejeu["duree_s"] > 0
        assert rejeu["code_sortie"] == 0, rejeu["nom"]
        assert len(rejeu["lignes_verdict"]) > 0
        if rejeu["nom"].startswith("FD001"):
            durees_fd001.append(rejeu["duree_s"])
    assert "FD002" in noms
    assert "FD004 moteur 25" in noms
    assert archive["resume_rejeux_fd001"] == mp.resumer_durees(durees_fd001)
    assert len(archive["page_tester_un_moteur"]["ouvertures"]) >= 2
    assert archive["premiere_ouverture_imports_s"] > 0
    assert archive["premiere_ouverture_total_s"] >= archive["premiere_ouverture_imports_s"]
    for changement in archive["page_tester_un_moteur"]["changements"]:
        assert changement["prediction_affichee"] is True
        assert changement["exceptions"] == 0
    for ouverture in archive["page_tester_un_moteur"]["ouvertures"]:
        assert ouverture["prediction_affichee"] is True
        assert ouverture["exceptions"] == 0
    assert len(archive["charge_systeme"]["debut"]) == 3
    assert len(archive["charge_systeme"]["fin"]) == 3
    assert archive["commit_affiche"].startswith(archive["conditions"]["commit"])
    brut = fichiers[-1][:-len(".json")] + "_sortie_brute.txt"
    assert os.path.exists(brut)
    # le README des mesures cite cette archive
    with open(os.path.join(mp.DOSSIER_MESURES, "README.md"), "r", encoding="utf-8") as fichier:
        assert os.path.basename(fichiers[-1]) in fichier.read()


def test_resume_des_appels_http_calcule_a_la_main():
    """Mediane, p95, maximum et moyenne des appels HTTP sur des durees fixes dont on connait la reponse."""
    # 1, 2, 3, 4, 5 : mediane 3, p95 4,8, maximum 5, moyenne 3 (ordre melange expres)
    resume = mp.resumer_appels([4, 1, 5, 3, 2])
    assert resume["nb"] == 5
    assert resume["mediane"] == pytest.approx(3.0)
    assert resume["p95"] == pytest.approx(4.8)
    assert resume["max"] == pytest.approx(5.0)
    assert resume["moyenne"] == pytest.approx(3.0)
    # une valeur extreme : la moyenne la suit, la mediane non
    resume = mp.resumer_appels([10, 10, 10, 10, 60])
    assert resume["mediane"] == pytest.approx(10.0)
    assert resume["moyenne"] == pytest.approx(20.0)


def test_cas_de_la_mesure_http():
    """Les 4 cas demandes existent ; le fichier envoye a /predire/fichier garde une ligne de 26 nombres par cycle."""
    lignes = []
    for cycle in range(3):
        ligne = []
        for colonne in range(26):
            ligne.append(float(colonne + 10 * cycle))
        lignes.append(ligne)
    texte = mp.mesures_en_texte_brut(lignes)
    assert len(texte.split("\n")) == 3
    assert len(texte.split("\n")[0].split(" ")) == 26
    cas = mp.definir_cas_api(lignes)
    assert len(cas) == 4
    assert cas[0]["moteur"] == 1 and cas[0]["nb_cycles"] == 3 and "moteur" not in cas[3]
    # avec un moteur long : deux cas de /predire s'ajoutent, sur les mesures du moteur long
    long_ = lignes + lignes
    cas_long = mp.definir_cas_api(lignes, 1, long_, 49)
    assert len(cas_long) == 6
    assert cas_long[4]["json"]["origine_connue"] is True and len(cas_long[4]["json"]["mesures"]) == 6
    assert cas_long[5]["json"]["origine_connue"] is False and cas_long[5]["json"]["sous_jeu"] == "auto"
    assert cas_long[5]["moteur"] == 49 and cas_long[5]["nb_cycles"] == 6
    assert cas[0]["json"]["origine_connue"] is True and cas[0]["json"]["sous_jeu"] == "FD001"
    assert cas[1]["json"]["origine_connue"] is False and cas[1]["json"]["sous_jeu"] == "auto"
    assert cas[2]["chemin"] == "/predire/fichier" and cas[2]["fichier"] == texte
    assert cas[3]["methode"] == "GET" and cas[3]["chemin"] == "/sante"


class ReponseFactice:
    """Reponse HTTP minimale : un code et un corps JSON."""

    def __init__(self, code, corps=None):
        """Garde le code et le corps."""
        self.status_code = code
        self.corps = corps

    def json(self):
        """Renvoie le corps."""
        return self.corps


class ClientFactice:
    """Faux client : GET /moteurs-test/FD001/<n> renvoie n lignes de mesures pour les cycles donnes, puis 404."""

    def __init__(self, nb_cycles):
        """nb_cycles : liste du nombre de cycles de chaque moteur (moteur 1 d'abord)."""
        self.nb_cycles = nb_cycles
        self.chemins = []

    def get(self, chemin):
        """Repond comme l'API : 200 et les mesures, ou 404 au-dela du dernier moteur."""
        self.chemins.append(chemin)
        numero = int(chemin.split("/")[-1])
        if numero > len(self.nb_cycles):
            return ReponseFactice(404)
        lignes = []
        for _ in range(self.nb_cycles[numero - 1]):
            lignes.append([float(numero)])
        return ReponseFactice(200, {"mesures": lignes})


def test_moteur_le_plus_long_trouve_par_le_calcul():
    """Le moteur long est cherche en parcourant les moteurs de l'API (le premier gagne a egalite), jamais ecrit en dur."""
    client = ClientFactice([2, 3, 3, 1, 1])
    longueurs, court, long_ = mp.longueurs_des_moteurs_test(client)
    assert longueurs == {"nb_moteurs": 5, "cycles_min": 1, "cycles_max": 3, "numero_court": 4, "numero_long": 2}
    assert len(court) == 1 and court[0] == [4.0]
    assert len(long_) == 3 and long_[0] == [2.0]
    assert client.chemins[-1] == "/moteurs-test/FD001/6"  # s'arrete au premier 404
    with pytest.raises(RuntimeError):
        mp.longueurs_des_moteurs_test(ClientFactice([]))


def test_section_api_du_readme_remplacee_et_ordonnee(tmp_path):
    """La section de l'API est ajoutee a la fin, remplacee (pas dupliquee) au rappel, et survit a la section de demonstration."""
    import json
    dossier = str(tmp_path)
    readme = os.path.join(dossier, "README.md")
    with open(readme, "w", encoding="utf-8") as fichier:
        fichier.write("# Latence\n")
    # sans archive de l'API : rien n'est ecrit
    assert mp.completer_readme_api(dossier) is False
    conditions = {"systeme": "s", "processeur": "p", "python": "3", "paquets": {"httpx": "1"}, "commit": "abc",
                  "arbre_de_travail_propre": True}
    resultats = {"GET /sante": {"premier_appel_ms": 5.0, "durees_ms": [10.0, 20.0, 30.0, 40.0, 50.0], "statut": "ok"},
                 "POST /predire, origine connue": {"premier_appel_ms": 9.0, "durees_ms": [10.0, 20.0, 30.0, 40.0, 50.0],
                                                   "sous_jeu_utilise": "FD001", "mode": "origine_connue", "modeles": ["lstm", "xgboost_phase3"],
                                                   "moteur": 1, "nb_cycles": 31},
                 "POST /predire, origine connue, moteur long": {"premier_appel_ms": 9.0, "durees_ms": [10.0, 20.0, 30.0, 40.0, 50.0],
                                                                "sous_jeu_utilise": "FD001", "mode": "origine_connue", "modeles": ["lstm"],
                                                                "moteur": 49, "nb_cycles": 303}}
    longueurs = {"nb_moteurs": 100, "cycles_min": 31, "cycles_max": 303, "numero_court": 1, "numero_long": 49}
    archive = mp.assembler_archive_api(conditions, [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], mp.datetime.datetime(2026, 12, 9, 10, 0),
                                       1.5, 5, 2, 31, resultats, longueurs)
    assert archive["protocole"]["nb_cycles"] == 31
    assert archive["cas"]["GET /sante"]["statut"] == "ok"
    assert archive["cas"]["POST /predire, origine connue"]["modeles"] == ["lstm", "xgboost_phase3"]
    assert archive["cas"]["GET /sante"]["mediane_ms"] == 30.0
    assert archive["cas"]["GET /sante"]["objectif_tenu"] is True
    assert mp.ecrire_archive_api(archive, resultats, dossier, "2026-12-09_1000") == ("api_2026-12-09_1000.json", "api_2026-12-09_1000_brut.csv.gz")
    assert mp.ecrire_archive_api(archive, resultats, dossier, "2026-12-09_1000") is None  # jamais ecrasee
    assert mp.completer_readme_api(dossier) is True
    assert mp.completer_readme_api(dossier) is True
    # une archive de demonstration arrive apres : sa section passe AVANT celle de l'API, qui reste presente une seule fois
    demo = archive_factice([{"nom": "FD001 (rejeu 1)", "commande": "c", "duree_s": 6.0, "code_sortie": 0, "delai_depasse": False,
                             "lignes_verdict": [], "sortie": ""}])
    mp.ecrire_demonstration(demo, [], page_factice(), dossier, "2026-12-09_0900")
    assert mp.completer_readme_demonstration(dossier) is True
    with open(readme, "r", encoding="utf-8") as fichier:
        texte = fichier.read()
    assert texte.startswith("# Latence")
    assert texte.count(mp.MARQUEUR_SECTION_API) == 1
    assert texte.count(mp.MARQUEUR_SECTION_DEMONSTRATION) == 1
    assert texte.index(mp.MARQUEUR_SECTION_DEMONSTRATION) < texte.index(mp.MARQUEUR_SECTION_API)
    assert "| GET /sante | 5 | 5.0 | 30.0 |" in texte
    assert "EX-23" in texte and "pour information" in texte
    assert "31 cycles, le plus court des 100 moteurs de test de FD001" in texte
    assert "le moteur 49 (303 cycles, le plus long)" in texte
    assert "| moteur 49 de FD001, 303 cycles |" in texte
    assert "sans décodage du JSON de la réponse" in texte
    assert "FD001, mode origine_connue, 2 modèles : lstm, xgboost_phase3" in texte
    assert "une connexion réutilisée" in texte


def test_mesure_http_reelle_de_l_api(tmp_path, monkeypatch):
    """Lance vraiment `--api` (peu d'appels, dossier temporaire) : archive coherente avec le brut, API arretee ensuite."""
    import csv
    import gzip
    import importlib.util
    import json
    for module in ["uvicorn", "httpx", "multipart"]:
        if importlib.util.find_spec(module) is None:
            pytest.skip("module " + module + " absent : pip install -r requirements.txt")
    if not os.path.isdir(os.path.join(RACINE_DEPOT, "models", "sans_origine")):
        pytest.skip("models/sans_origine absent ; le fabriquer avec : " + COMMANDE_PREPARATION)
    inference = inf.charger_modeles("FD001", modeles=["xgboost_phase3"], entrainer_si_absent=False, sauvegarder=False)
    if "xgboost_phase3" not in inference["modeles"]:
        pytest.skip("modele xgboost_phase3 de FD001 absent de models/ ; le fabriquer avec : " + COMMANDE_PREPARATION)
    # main pose des variables d'environnement : monkeypatch les remet dans leur etat d'avant a la fin du test
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("UVICORN_ACCESS_LOG", "false")
    journaux_avant = set(glob.glob(os.path.join(tempfile.gettempdir(), "journal_mesures_*")))
    code = mp.main(["--api", "--nb-appels", "5", "--nb-chauffe", "2", "--dossier-sortie", str(tmp_path)])
    assert code == 0
    # le dossier du journal du serveur est supprime a la fin : aucun nouveau dossier journal_mesures_*
    journaux_apres = set(glob.glob(os.path.join(tempfile.gettempdir(), "journal_mesures_*")))
    assert journaux_apres - journaux_avant == set()
    fichiers = sorted(glob.glob(os.path.join(str(tmp_path), "api_*.json")))
    assert len(fichiers) == 1
    with open(fichiers[0], "r", encoding="utf-8") as fichier:
        archive = json.load(fichier)
    assert archive["demarrage_s"] > 0
    assert len(archive["cas"]) == 6
    longs = archive["cas"]["POST /predire, sans origine, sous-jeu auto, moteur long"]
    assert (longs["moteur"], longs["nb_cycles"]) == (49, 303)
    assert archive["cas"]["POST /predire, origine connue"]["nb_cycles"] == 31
    brut = {}
    with gzip.open(fichiers[0][:-len(".json")] + "_brut.csv.gz", "rt", newline="", encoding="utf-8") as fichier:
        for ligne in csv.DictReader(fichier):
            brut.setdefault(ligne["cas"], []).append(float(ligne["duree_ms"]))
    for nom in archive["cas"]:
        assert archive["cas"][nom]["nb"] == 5 == len(brut[nom])
        assert archive["cas"][nom]["p95_ms"] == pytest.approx(mp.resumer_appels(brut[nom])["p95"], abs=1e-3)
        assert archive["cas"][nom]["max_ms"] == max(brut[nom])
    assert archive["protocole"]["nb_cycles"] == 31
    assert "statut" in archive["cas"]["GET /sante"]
    assert len(archive["cas"]["POST /predire, origine connue"]["modeles"]) >= 1


def test_mesure_http_de_l_api_en_echec_arrete_l_api(tmp_path, monkeypatch):
    """Un cas qui echoue : code 1, API arretee, rien d'ecrit, journal du serveur supprime, UVICORN_ACCESS_LOG retrouve son etat."""
    import importlib.util
    import verifier_api as va
    for module in ["uvicorn", "httpx", "multipart"]:
        if importlib.util.find_spec(module) is None:
            pytest.skip("module " + module + " absent : pip install -r requirements.txt")
    if not os.path.isdir(os.path.join(RACINE_DEPOT, "models", "sans_origine")):
        pytest.skip("models/sans_origine absent ; le fabriquer avec : " + COMMANDE_PREPARATION)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    # variable absente avant l'appel : la mesure doit la retirer en sortant (branche pop)
    monkeypatch.delenv("UVICORN_ACCESS_LOG", raising=False)
    processus_lances = []
    lancer_origine = va.lancer_serveur_local

    def lancer_en_gardant_le_processus(port, dossier_journal):
        """Lance le vrai serveur et garde son processus pour verifier plus tard qu'il est arrete."""
        processus = lancer_origine(port, dossier_journal)
        processus_lances.append(processus)
        return processus

    def cas_en_echec(client, cas, nb_chauffe, nb_appels):
        """Fait echouer la mesure du premier cas."""
        raise RuntimeError("echec voulu par le test")

    monkeypatch.setattr(va, "lancer_serveur_local", lancer_en_gardant_le_processus)
    monkeypatch.setattr(mp, "chronometrer_cas", cas_en_echec)
    journaux_avant = set(glob.glob(os.path.join(tempfile.gettempdir(), "journal_mesures_*")))
    code = mp.main(["--api", "--nb-appels", "1", "--nb-chauffe", "1", "--dossier-sortie", str(tmp_path)])
    assert code == 1
    assert len(processus_lances) == 1
    assert processus_lances[0].poll() is not None
    assert glob.glob(os.path.join(str(tmp_path), "api_*")) == []
    assert "UVICORN_ACCESS_LOG" not in os.environ
    journaux_apres = set(glob.glob(os.path.join(tempfile.gettempdir(), "journal_mesures_*")))
    assert journaux_apres - journaux_avant == set()


def test_archive_api_versionnee_coherente():
    """L'archive de l'API versionnee (si elle existe) est coherente : 6 cas, 240 appels, p95 et max recalcules depuis le brut."""
    import csv
    import gzip
    import json
    fichiers = sorted(glob.glob(os.path.join(mp.DOSSIER_MESURES, "api_*.json")))
    if len(fichiers) == 0:
        pytest.skip("aucune archive de l'API (lancer python scripts/mesurer_performances.py --api)")
    with open(fichiers[-1], "r", encoding="utf-8") as fichier:
        archive = json.load(fichier)
    assert len(archive["cas"]) == 6
    assert archive["commit_affiche"].startswith(archive["conditions"]["commit"])
    assert len(archive["charge_systeme"]["debut"]) == 3
    assert len(archive["charge_systeme"]["fin"]) == 3
    brut = {}
    with gzip.open(fichiers[-1][:-len(".json")] + "_brut.csv.gz", "rt", newline="", encoding="utf-8") as fichier:
        for ligne in csv.DictReader(fichier):
            brut.setdefault(ligne["cas"], []).append(float(ligne["duree_ms"]))
    for nom in archive["cas"]:
        assert archive["cas"][nom]["nb"] == 240 == len(brut[nom]), nom
        assert archive["protocole"]["nb_chauffe"] == 10
        resume = mp.resumer_appels(brut[nom])
        assert archive["cas"][nom]["p95_ms"] == pytest.approx(resume["p95"], abs=1e-3), nom
        assert archive["cas"][nom]["max_ms"] == pytest.approx(resume["max"], abs=1e-3), nom
    with open(os.path.join(mp.DOSSIER_MESURES, "README.md"), "r", encoding="utf-8") as fichier:
        readme = fichier.read()
    assert os.path.basename(fichiers[-1]) in readme
