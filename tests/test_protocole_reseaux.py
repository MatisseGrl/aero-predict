"""
Tests de scripts/completer_protocole_reseaux.py (protocole d'evaluation complete pour l'ensemble de 5 LSTM).

Rapides (moins de 60 s en tout) : metriques de classification recoupees a la main sur un petit exemple, seuil
choisi sans regarder le test, tirage des moteurs de la courbe d'apprentissage, estimation de duree, et un
lancement --reduit de bout en bout dans un dossier temporaire. Le module est saute (avec la raison) si torch manque.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_protocole_reseaux.py
"""

import csv
import gzip
import inspect
import json
import os
import re
import sys

import numpy as np
import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)
sys.path.insert(0, os.path.join(RACINE_DEPOT, "scripts"))

pytest.importorskip("torch", reason="torch absent : le script d'evaluation des reseaux ne peut pas s'importer")

# src.* (xgboost, lightgbm) AVANT torch : ordre voulu, voir src/deep_learning.py (le script le respecte lui-meme)
import completer_protocole_reseaux as cp  # noqa: E402
from tests.test_exigences import RACINES_DE_SELECTION, analyser_code, chemin_vers_un_lecteur  # noqa: E402


def petit_exemple():
    """
    Un petit exemple calculable a la main (5 moteurs, N = 15).

    RUL vraies 5, 10, 20, 40, 60 -> positifs (RUL <= 15) : les deux premiers. RUL predites 8, 30, 15, 45, 70.
    Alerte si RUL predite <= 15 : moteurs 1 et 3.

    Returns
    -------
    (numpy.ndarray, numpy.ndarray)
        Les RUL vraies et les RUL predites.
    """
    vrais = np.array([5.0, 10.0, 20.0, 40.0, 60.0])
    predits = np.array([8.0, 30.0, 15.0, 45.0, 70.0])
    return vrais, predits


def test_classification_recoupee_a_la_main_sur_un_petit_exemple():
    """Seuil par defaut (= N) : matrice 2 / 1 / 1 / 1, accuracy 0,6, precision 0,5, rappel 0,5, F1 0,5, AUC 5/6 (5 paires bien classees sur 6)."""
    vrais, predits = petit_exemple()
    seuils = {15: {"seuil_alerte": 20.0}}  # seuil de validation fictif, pour la 2e ligne
    lignes = cp.classifier_ensemble(vrais, predits, (15,), seuils, "hors_pli")
    assert len(lignes) == 2  # une ligne au seuil par defaut, une au seuil de validation
    defaut = cp.ligne_de(lignes, 15, "defaut")
    assert defaut["seuil_alerte"] == 15.0
    assert (defaut["vn"], defaut["fp"], defaut["fn"], defaut["vp"]) == (2, 1, 1, 1)
    assert defaut["nb_positifs"] == 2 and defaut["n"] == 5
    assert defaut["proportion_positifs"] == pytest.approx(0.4)
    assert defaut["accuracy"] == pytest.approx(0.6)
    assert defaut["precision"] == pytest.approx(0.5)
    assert defaut["rappel"] == pytest.approx(0.5)
    assert defaut["f1"] == pytest.approx(0.5)
    assert defaut["auc_roc"] == pytest.approx(5.0 / 6.0)
    # precision moyenne : classement par -RUL predite = moteurs 1 (8), 3 (15), 2 (30), 4 (45), 5 (70) ; positifs aux rangs 1 et 3
    # -> (1/1 + 2/3) / 2
    assert defaut["precision_moyenne"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    # seuil 20 : alerte pour les predictions <= 20 (moteurs 1 et 3) : meme matrice qu'au seuil 15 sur cet exemple
    valide = cp.ligne_de(lignes, 15, "valide")
    assert valide["seuil_alerte"] == 20.0
    assert (valide["vn"], valide["fp"], valide["fn"], valide["vp"]) == (2, 1, 1, 1)


def test_le_seuil_est_choisi_sur_la_validation_selon_la_regle_du_protocole():
    """Rappel >= 0,95 puis precision maximale : sur un jeu de validation connu, le seuil est la plus grande RUL predite d'un vrai positif."""
    vrais_validation = np.array([5.0, 10.0, 20.0, 40.0])
    predits_validation = np.array([6.0, 12.0, 18.0, 50.0])  # positifs (N = 15) : les deux premiers, predits 6 et 12
    seuils = cp.choisir_seuils_validation(vrais_validation, predits_validation, niveaux=(15,), rappel_min=0.95)
    assert seuils[15]["seuil_alerte"] == pytest.approx(12.0)  # seuil 12 : rappel 1, precision 1 (le seuil 18 ferait baisser la precision)
    assert seuils[15]["rappel_validation"] == pytest.approx(1.0)
    assert seuils[15]["precision_validation"] == pytest.approx(1.0)


def test_le_choix_du_seuil_ne_recoit_aucune_donnee_de_test_et_n_atteint_aucun_lecteur_du_test():
    """EX-10 : les fonctions qui choisissent (seuil, courbe, taches) sont des racines de selection, sans parametre de test ni chemin vers un lecteur du test."""
    parametres = list(inspect.signature(cp.choisir_seuils_validation).parameters)
    assert parametres == ["vrais_validation", "predits_validation", "niveaux", "rappel_min"]
    racines = []
    for fichier, nom in RACINES_DE_SELECTION:
        if fichier == "scripts/completer_protocole_reseaux.py":
            racines.append(nom)
    for attendue in ["choisir_seuils_validation", "etape_courbe_apprentissage_reseaux", "executer_tache_protocole", "assembler_hors_pli"]:
        assert attendue in racines, f"{attendue} n'est pas dans RACINES_DE_SELECTION"
    par_fonction, par_nom = analyser_code()
    for nom in racines:
        assert chemin_vers_un_lecteur(nom, par_nom) is None, f"{nom} atteint un lecteur du test"
    # seule l'etape de rapport au test lit la verite du test
    assert chemin_vers_un_lecteur("etape_rapport_au_test", par_nom) is not None


def test_tirage_de_la_courbe_tailles_emboitees_et_moteurs_disjoints_de_la_validation():
    """Courbe d'apprentissage : 80 moteurs -> tailles 10, 20, 40, 60, 80 ; sous-ensembles emboites ; jamais un moteur de validation ; reproductible."""
    moteurs_train = np.arange(1, 81)  # 80 moteurs d'entrainement
    moteurs_validation = np.arange(81, 101)  # 20 moteurs de validation, tenus a part
    precedent = None
    tailles = []
    for fraction in cp.FRACTIONS_COURBE:
        choisis = cp.tirer_moteurs_courbe(moteurs_train, fraction, numero_pli=0, graine=42)
        tailles.append(len(choisis))
        assert len(set(choisis) & set(moteurs_validation)) == 0, "un moteur de validation est dans l'entrainement"
        assert set(choisis) <= set(moteurs_train)
        assert len(set(choisis)) == len(choisis), "moteur tire deux fois"
        if precedent is not None:
            assert set(precedent) <= set(choisis), "les petites tailles doivent etre incluses dans les grandes"
        precedent = choisis
        meme_tirage = cp.tirer_moteurs_courbe(moteurs_train, fraction, numero_pli=0, graine=42)
        assert bool(np.array_equal(choisis, meme_tirage)), "tirage non reproductible"
    assert tailles == [10, 20, 40, 60, 80]
    # un autre pli donne un autre tirage (sinon les 5 plis ne donneraient qu'un seul tirage)
    autre = cp.tirer_moteurs_courbe(moteurs_train, 0.25, numero_pli=1, graine=42)
    premier = cp.tirer_moteurs_courbe(moteurs_train, 0.25, numero_pli=0, graine=42)
    assert not bool(np.array_equal(autre, premier))
    # plancher : jamais moins de MIN_MOTEURS_COURBE moteurs
    petit = cp.tirer_moteurs_courbe(np.arange(1, 17), 0.125, numero_pli=0, graine=42)
    assert len(petit) == cp.MIN_MOTEURS_COURBE


def test_reduire_pli_garde_des_moteurs_entiers_sans_fuite():
    """Essai reduit : peu de moteurs, moteurs entiers, aucun moteur des deux cotes du pli."""
    groupes = np.repeat(np.arange(1, 31), 4)  # 30 moteurs de 4 lignes
    idx_train = np.flatnonzero(groupes <= 24)
    idx_val = np.flatnonzero(groupes > 24)
    garde_train, garde_val = cp.reduire_pli(idx_train, idx_val, groupes, nb_moteurs_train=5, nb_moteurs_val=3)
    assert len(np.unique(groupes[garde_train])) == 5 and len(garde_train) == 20
    assert len(np.unique(groupes[garde_val])) == 3 and len(garde_val) == 12
    assert len(set(groupes[garde_train]) & set(groupes[garde_val])) == 0


def test_estimation_de_duree_recoupee_a_la_main():
    """10 s par entrainement, 5 graines : 25 x 10 s hors pli ; courbe, 1 graine : 5 plis x 2,625 = 13,125 entrainements ; total 381,25 s."""
    estimation = cp.estimer_duree_complete(10.0, 5, 1, nb_processus=5)
    assert estimation["nb_entrainements_hors_pli"] == 25
    assert estimation["duree_hors_pli_s"] == pytest.approx(250.0)
    assert estimation["equivalents_complets_courbe"] == pytest.approx(13.125)
    assert estimation["duree_courbe_s"] == pytest.approx(131.25)
    assert estimation["duree_totale_s"] == pytest.approx(381.25)
    assert estimation["duree_totale_parallele_s"] == pytest.approx(76.25)


def test_lancement_reduit_de_bout_en_bout(tmp_path):
    """--reduit : tout est ecrit dans <sortie>/FD001_plis2000/, sans NaN, le seuil est choisi, le README annonce un essai sans valeur et le decoupage neuf."""
    sortie = tmp_path / "sortie"
    code = cp.main(["--reduit", "--dossier-sortie", str(sortie)])
    assert code == 0
    sous_dossier = sortie / "FD001_plis2000"  # un sous-dossier par sous-jeu ET par graine de decoupage
    for nom in ["README.md", "resume_FD001.json", "predictions_hors_pli_FD001.csv.gz", "classification_FD001.csv",
                "courbe_apprentissage_FD001.csv", "courbe_apprentissage_resume_FD001.csv"]:
        assert (sous_dossier / nom).is_file(), nom
    for nom in ["courbe_apprentissage_FD001.png", "roc_precision_rappel_N30_FD001.png", "confusion_N30_FD001.png"]:
        assert (sortie / "figures" / "FD001_plis2000" / nom).stat().st_size > 5000, nom  # figures sous la sortie temporaire, pas dans docs/

    with open(sous_dossier / "resume_FD001.json", encoding="utf-8") as fichier:
        resume = json.load(fichier)
    assert resume["reduit"] is True and resume["sous_jeu"] == "FD001" and resume["graine_plis"] == 2000
    for cle in ["date", "commit", "etat_arbre", "versions", "plateforme", "duree_totale_s", "estimation_calcul_complet"]:
        assert cle in resume, cle
    for horizon in ["15", "30", "50"]:
        assert resume["seuils"][horizon]["seuil_alerte"] is not None
        assert resume["seuils"][horizon]["rappel_validation"] >= 0.95  # contrainte de securite respectee en validation

    with gzip.open(sous_dossier / "predictions_hors_pli_FD001.csv.gz", "rt", encoding="utf-8", newline="") as fichier:
        lignes = list(csv.DictReader(fichier))
    assert len(lignes) > 100
    for ligne in lignes:
        assert float(ligne["lstm_g42"]) >= 0.0  # une RUL predite n'est jamais negative
        assert float(ligne["lstm_1_graines"]) == pytest.approx(float(ligne["lstm_g42"]))  # une seule graine : l'ensemble est elle-meme

    with open(sous_dossier / "classification_FD001.csv", encoding="utf-8", newline="") as fichier:
        classification = list(csv.DictReader(fichier))
    assert len(classification) == 12  # 3 horizons x 2 seuils x (hors pli, test)
    jeux = set()
    for ligne in classification:
        jeux.add(ligne["jeu"])
    assert jeux == {"hors_pli", "test"}
    for ligne in classification:
        if ligne["jeu"] == "test":
            assert int(ligne["n"]) == 100  # un point par moteur test de FD001

    with open(sous_dossier / "README.md", encoding="utf-8") as fichier:
        readme = fichier.read()
    assert "ESSAI RÉDUIT" in readme and "Ce qui reste non fait" in readme and "CNN 1D" in readme
    # le README ne contient plus d'explication inventee, ecrit l'avertissement de comparabilite et la commande reelle
    assert "nombre de processus" not in readme
    assert "Avertissement" in readme and "n'a servi à aucun choix de configuration" in readme
    assert "graine du découpage en plis : 2000" in readme
    assert "--reduit" in readme and "--dossier-sortie" in readme and "--graine-plis 2000" in readme  # la graine du decoupage est dans la commande
    # chaque lien relatif du README (hors http et ancres) pointe vers un fichier qui existe
    nb_liens = 0
    for cible in re.findall(r"\]\(([^)]+)\)", readme):
        if cible.startswith("http") or cible.startswith("#"):
            continue
        nb_liens = nb_liens + 1
        assert (sous_dossier / cible).resolve().exists(), cible
    assert nb_liens >= 6
    assert resume["test_comparable"] is False and "--graine-plis 2000" in resume["commande"]
    assert resume["comparaison_archive"]["disponible"] is False  # pas de comparaison au chiffre archive hors graine 42

    # l'index liste le calcul present, avec le decoupage
    with open(sortie / "README.md", encoding="utf-8") as fichier:
        index = fichier.read()
    assert "FD001_plis2000/" in index and "essai réduit" in index and "2000" in index


def test_les_graines_de_decoupage_deja_utilisees_sont_celles_du_depot_et_le_defaut_est_neuf():
    """Le decoupage par defaut n'est dans aucune liste de graines qui a servi a choisir ou confirmer (42 et GRAINES_PLIS_NEUFS)."""
    pytest.importorskip("optuna", reason="optuna absent : scripts/optimiser_reseaux.py ne s'importe pas")
    import optimiser_reseaux as optimiser

    attendues = {cp.opt.GRAINE_PLIS}
    for graine in optimiser.GRAINES_PLIS_NEUFS:
        attendues.add(graine)
    assert set(cp.GRAINES_PLIS_DEJA_UTILISEES) == attendues
    assert cp.GRAINE_PLIS_NEUVE_DEFAUT not in cp.GRAINES_PLIS_DEJA_UTILISEES
    assert cp.lire_arguments([]).graine_plis == cp.GRAINE_PLIS_NEUVE_DEFAUT


def test_le_texte_sur_le_biais_depend_du_decoupage():
    """Graine 42 : plis du choix Optuna (optimiste) ; 1000 : a servi a confirmer ; 2000 : n'a servi a rien, avec la reserve sur les moteurs."""
    texte_42 = " ".join(cp.texte_biais_selection("FD001", 42))
    assert "choisi la configuration" in texte_42 and "0,37" in texte_42 and "0,39" in texte_42  # les deux ecarts (candidat, reference 03b)
    assert "ne séparent pas" in texte_42 and "0,4 cycle" not in texte_42  # l'optimisme n'est pas attribue a la seule selection
    texte_fd004 = " ".join(cp.texte_biais_selection("FD004", 42))
    assert "référence du 03b" in texte_fd004 and "0,4 cycle" not in texte_fd004  # FD004 : pas de chiffre d'optimisme invente
    assert "aucun hyperparamètre" in texte_fd004 and "(14," in texte_fd004 and "aucun réglage" not in texte_fd004  # 14 epoques viennent des plis 42
    reserve_fd004 = " ".join(cp.texte_biais_selection("FD004", 2000))
    assert "la configuration a été choisie pour bien prédire" not in reserve_fd004.lower() and "référence du 03b" in reserve_fd004
    assert "La configuration a été choisie pour bien prédire" in " ".join(cp.texte_biais_selection("FD002", 2000))
    texte_1000 = " ".join(cp.texte_biais_selection("FD002", 1000))
    assert "confirmer" in texte_1000 and "n'a servi à aucun choix" not in texte_1000
    texte_2000 = " ".join(cp.texte_biais_selection("FD002", 2000))
    assert "n'a servi à aucun choix de configuration" in texte_2000 and "moteurs" in texte_2000


def test_le_fichier_de_test_est_choisi_selon_le_sous_jeu_et_la_colonne_verifiee():
    """FD001 -> 04h_test_dernier_cycle.csv ; FD002 a FD004 -> 04h_fd00X_... ; la colonne lstm_5_graines est la moyenne des 5 graines retenues."""
    nombres = {"FD001": 100, "FD002": 259, "FD003": 100, "FD004": 248}  # moteurs test des 4 sous-jeux
    for sous_jeu in nombres:
        _, graines = cp.charger_config_retenue(sous_jeu)
        test = cp.lire_predictions_test(sous_jeu, graines)
        assert test["colonne"] == "lstm_5_graines"
        assert len(test["predits"]) == nombres[sous_jeu], sous_jeu
        attendu = "04h_test_dernier_cycle.csv"
        if sous_jeu != "FD001":
            attendu = f"04h_{sous_jeu.lower()}_test_dernier_cycle.csv"
        assert test["chemin"].endswith("docs/resultats/04h/" + attendu)
    # des graines qui ne sont pas celles du fichier : la verification de la moyenne refuse
    with pytest.raises(ValueError):
        cp.lire_predictions_test("FD001", [42, 43, 44, 45, 46, 47])


def test_une_graine_de_decoupage_change_les_plis_et_les_sous_dossiers(tmp_path):
    """Deux graines de decoupage donnent deux decoupages differents des memes moteurs, et deux sous-dossiers qui ne s'ecrasent pas."""
    plis_42 = cp.opt.plis_sous_jeu(42, sous_jeu="FD001")
    plis_2000 = cp.opt.plis_sous_jeu(2000, sous_jeu="FD001")
    assert not bool(np.array_equal(plis_42[0][1], plis_2000[0][1]))
    # l'index ne liste que les sous-dossiers <SOUS_JEU>_plis<graine> qui contiennent leur resume
    (tmp_path / "FD001_plis2000").mkdir()
    (tmp_path / "autre_dossier").mkdir()
    assert cp.lister_calculs_presents(str(tmp_path)) == []
    cp.ecrire_readme_index(str(tmp_path))
    assert "Aucun calcul présent" in (tmp_path / "README.md").read_text(encoding="utf-8")


def test_commande_reelle_ne_garde_que_les_options_non_defaut_et_la_graine_du_decoupage():
    """La commande archivee reprend les options utilisees, plus TOUJOURS la graine du decoupage (elle change les chiffres)."""
    arguments = cp.lire_arguments(["--sous-jeu", "FD002", "--graines", "42", "43", "--processus", "4"])
    commande = cp.commande_reelle(arguments)
    assert commande == "python scripts/completer_protocole_reseaux.py --sous-jeu FD002 --graine-plis 2000 --graines 42 43 --processus 4"
    assert cp.commande_reelle(cp.lire_arguments([])) == "python scripts/completer_protocole_reseaux.py --graine-plis 2000"
    assert cp.commande_reelle(cp.lire_arguments(["--graine-plis", "42"])) == "python scripts/completer_protocole_reseaux.py --graine-plis 42"


def test_ecart_au_chiffre_archive_signale_au_dela_de_la_tolerance(tmp_path):
    """Un ecart inferieur a la tolerance n'est pas signale ; au-dela il l'est (aucune cause n'est avancee)."""
    config = {"a": 1}
    archive = {"candidat": config, "cv_candidat": {"42": {"metriques_oof": {"rmse": 7.0}}}, "reference": {}, "cv_reference": {}}
    with open(tmp_path / "04h_confirmation_lstm.json", "w", encoding="utf-8") as fichier:
        json.dump(archive, fichier)
    petit = cp.comparer_au_chiffre_archive("FD001", config, 7.0 + 0.5 * cp.TOLERANCE_ECART_ARCHIVE, str(tmp_path))
    grand = cp.comparer_au_chiffre_archive("FD001", config, 7.0 + 2 * cp.TOLERANCE_ECART_ARCHIVE, str(tmp_path))
    assert petit["ecart_inexplique"] is False
    assert grand["ecart_inexplique"] is True


def test_le_readme_dit_ce_qui_est_archive_pour_les_graines_de_confirmation(tmp_path):
    """--reduit sur la graine 1000 : le README cite les fichiers archives (confirmation, ensemble) et n'ecrit plus qu'aucun chiffre archive n'existe."""
    assert cp.nom_fichier_04h("FD001", "ensemble") == "04h_ensemble.json"
    assert cp.nom_fichier_04h("FD002", "confirmation_lstm") == "04h_fd002_confirmation_lstm.json"
    assert cp.main(["--reduit", "--graine-plis", "1000", "--dossier-sortie", str(tmp_path)]) == 0
    readme = (tmp_path / "FD001_plis1000" / "README.md").read_text(encoding="utf-8")
    assert "04h_confirmation_lstm.json" in readme and "04h_ensemble.json" in readme
    assert "n'est comparable à aucun chiffre archivé" not in readme
    assert "calculé sur les plis de la graine 42" not in readme


def test_un_essai_reduit_refuse_le_dossier_par_defaut():
    """--reduit sans --dossier-sortie : arret avant tout calcul, rien n'est ecrit dans docs/resultats/protocole_reseaux."""
    with pytest.raises(SystemExit) as erreur:
        cp.main(["--reduit"])
    assert "--dossier-sortie" in str(erreur.value)


def test_csv_compresse_identique_d_une_ecriture_a_l_autre(tmp_path):
    """Un CSV en .gz s'ecrit avec les memes octets a chaque fois (ni date ni nom dans l'en-tete) et se relit a l'identique."""
    lignes = [{"a": 1.5, "b": "x"}, {"a": 2.25, "b": "y"}]
    premier = tmp_path / "un.csv.gz"
    second = tmp_path / "deux.csv.gz"
    cp.ecrire_csv(str(premier), lignes, ["a", "b"])
    cp.ecrire_csv(str(second), lignes, ["a", "b"])
    assert premier.read_bytes() == second.read_bytes()  # deterministe, malgre deux noms de fichiers differents
    with gzip.open(premier, "rt", encoding="utf-8", newline="") as fichier:
        relues = list(csv.DictReader(fichier))
    assert relues[1]["a"] == "2.25" and relues[1]["b"] == "y"


def test_les_sorties_du_script_ne_rendent_pas_l_arbre_non_propre():
    """Les dossiers de sortie du script sont ignores ; tout autre fichier modifie reste signale."""
    lignes = ["?? docs/resultats/protocole_reseaux/", "?? docs/figures/protocole_reseaux/", " M src/deep_learning.py"]
    prefixes = ["docs/resultats/protocole_reseaux/", "docs/figures/protocole_reseaux/"]
    gardees, ignorees = cp.filtrer_sorties_du_script(lignes, prefixes)
    assert gardees == [" M src/deep_learning.py"]  # du code modifie : toujours signale
    assert len(ignorees) == 2
    gardees, ignorees = cp.filtrer_sorties_du_script(['?? "docs/resultats/protocole_reseaux/a b.csv"'], prefixes)
    assert gardees == [] and len(ignorees) == 1  # chemin entre guillemets (espace) : reconnu aussi


@pytest.mark.parametrize("sous_jeu", ["FD001", "FD002", "FD003", "FD004"])
def test_archive_versionnee_courbe_d_apprentissage(sous_jeu):
    """EX-13 : l'archive versionnee a une courbe d'apprentissage du LSTM retenu par sous-jeu (decoupage neuf), avec sa figure."""
    dossier = os.path.join(cp.DOSSIER_SORTIE_DEFAUT, sous_jeu + "_plis2000")
    resume = os.path.join(dossier, "courbe_apprentissage_resume_" + sous_jeu + ".csv")
    if not os.path.exists(resume):
        pytest.skip("archive absente ; la fabriquer avec : python scripts/completer_protocole_reseaux.py --sous-jeu " + sous_jeu)
    with open(resume, encoding="utf-8", newline="") as fichier:
        lignes = list(csv.DictReader(fichier))
    # cinq tailles d'entrainement, de 1/8 a tous les moteurs, chacune mesuree sur les 5 plis
    fractions = []
    for ligne in lignes:
        fractions.append(float(ligne["fraction"]))
        assert int(ligne["nb_mesures"]) == 5
        # erreur d'entrainement ET erreur de validation, toutes deux finies et positives
        assert 0.0 < float(ligne["rmse_train_moyen"]) < 100.0
        assert 0.0 < float(ligne["rmse_validation_moyen"]) < 100.0
    assert fractions == [0.125, 0.25, 0.5, 0.75, 1.0]
    # le nombre de moteurs d'entrainement croit avec la fraction
    moteurs = []
    for ligne in lignes:
        moteurs.append(float(ligne["nb_moteurs_entrainement_moyen"]))
    for indice in range(1, len(moteurs)):
        assert moteurs[indice] > moteurs[indice - 1]
    figure = os.path.join(cp.DOSSIER_FIGURES_DEFAUT, sous_jeu + "_plis2000", "courbe_apprentissage_" + sous_jeu + ".png")
    assert os.path.getsize(figure) > 5000
