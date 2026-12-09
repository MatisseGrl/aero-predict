"""
Calibre l'intervalle autour de la RUL predite (services IH-06 et CO-28) et mesure sa couverture sur le test officiel.

La methode est expliquee, avec un exemple chiffre, dans la docstring de src/intervalle.py. Ici, pour chaque
sous-jeu (FD001 a FD004) :

1. ARBRES (XGBoost, LightGBM, Random Forest, reglages finaux de la demo) : validation croisee par moteur
   (memes plis que le reste du projet : GroupKFold, 5 plis, graine 42, `calculer_plis`), predictions hors pli,
   erreur absolue, quantile a 90 % par tranche de RUL predite (`calibrer_modele`). Cette etape ne recoit que
   le train : aucune donnee de test n'y entre (verifie par tests/test_intervalle.py).
2. APRES avoir fige les demi-largeurs, mesure sur le jeu de TEST officiel (`mesurer_sur_le_test`) : part des moteurs
   dont la vraie RUL, au dernier cycle observe, tombe dans l'intervalle de la prediction du modele final
   (sorties/predictions/<SOUS_JEU>__<modele>.csv.gz). Le test ne sert qu'a cette mesure : aucune demi-largeur n'est reglee dessus,
   et un resultat loin de 90 % est publie tel quel.
   HONNETETE pour le LSTM : l'enveloppe des 5 reseaux a d'abord ete mesuree sur le test (couverture de 48 / 38 / 19 / 45 %
   sur FD001 a FD004) ; c'est APRES avoir vu ce chiffre qu'on a decide de la remplacer par l'intervalle calibre. La
   methode n'est pas nouvelle (celle des arbres, fixee avant) et les demi-largeurs du LSTM ne dependent que de la
   validation, mais le CHOIX de remplacer a suivi une mesure sur le test : c'est un deuxieme regard sur le meme jeu de
   test, donc la couverture publiee du LSTM est un peu moins « neuve » que celle des arbres.
3. ENSEMBLE DE 5 LSTM : meme methode que les arbres, calibree sur les predictions HORS PLI de l'ensemble (colonne
   lstm_5_graines, moyenne des 5 reseaux) versionnees dans docs/resultats/protocole_reseaux/<SOUS_JEU>_plis2000/
   (validation croisee 5 plis par moteur, graine de decoupage 2000, qui n'a servi a aucun choix de configuration du reseau ; `calibrer_lstm`
   ne lit que ce fichier, jamais le test). Puis, demi-largeurs figees, mesure sur le test avec l'inference en direct
   (`mesurer_lstm_sur_le_test`). RESERVE : ces predictions hors pli viennent de reseaux entraines avec arret precoce
   sur 4/5 des moteurs d'entrainement de chaque pli, alors que les modeles finaux de la demo tournent a nombre
   d'epoques fixe sur tous les moteurs ; les deux regimes n'ont peut-etre pas la meme echelle d'erreur, et seule la
   couverture mesuree sur le test le dit, apres coup. Plus d'enveloppe : elle ne sert que de repli dans l'application.

Sorties VERSIONNEES (donnees brutes de la mesure) : docs/resultats/intervalles/intervalles_<SOUS_JEU>.json,
docs/resultats/intervalles/intervalles_<SOUS_JEU>__<modele>_brut.csv (UNE LIGNE PAR MOTEUR DE TEST : vraie RUL, prediction,
borne basse, borne haute, dedans ; on recalcule a la main chaque couverture du JSON) et docs/resultats/intervalles/README.md
(tableau lisible genere). src/inference.py relit les demi-largeurs de ces JSON.

Couverture STRATIFIEE selon la vraie RUL du moteur test (<= 125 et > 125, le plafond de la cible d'entrainement), avec
l'effectif de chaque strate. C'est une MESURE descriptive sur le test, une fois, apres que tout est fige : RIEN n'est regle
d'apres elle (aucune demi-largeur, tranche ou niveau n'est modifie). Hypothese a tester par cette mesure, non etablie : la
sous-couverture vient surtout des moteurs dont la vraie RUL depasse 125, au-dela de ce que des modeles entraines sur une RUL
plafonnee a 125 predisent presque jamais.

Prerequis : models/ et sorties/ (python scripts/preparer_demo.py), car la mesure sur le test relit les predictions
precalculees des arbres et les poids des reseaux.

Exemples, depuis la racine du depot :

    python scripts/calibrer_intervalles.py                        # les quatre sous-jeux
    python scripts/calibrer_intervalles.py --sous-jeux FD001      # un seul sous-jeu
    python scripts/calibrer_intervalles.py --dossier-sortie /tmp/essai   # ecrit ailleurs que dans docs/ (verification)
"""

import argparse
import csv
import datetime
import json
import os
import subprocess
import sys
import time

# on ajoute la racine du depot (dossier parent de scripts/) au chemin d'import, pour "import src..."
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)
sys.path.insert(0, RACINE_DEPOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import inference as inf  # noqa: E402  (xgboost avant torch, voir src/deep_learning.py)
from src import intervalle  # noqa: E402
from src.config_modele import construire_fabrique_depuis_config  # noqa: E402
from src.contrat_predictions import MODELES_CONNUS, SOUS_JEUX, extraire_dernier_cycle, lire_predictions  # noqa: E402
from src.evaluation import calculer_plis, evaluer_en_validation_croisee  # noqa: E402

# modeles a arbres calibres (ceux qui ont un intervalle dans la demo)
MODELES_CALIBRES = inf.MODELES_INTERVALLE_ARBRES

# plis de la validation croisee : les memes que scripts/generer_predictions_arbres.py (N_PLIS, GRAINE_PLIS)
N_PLIS = 5
GRAINE_PLIS = 42

# plafond de la RUL d'entrainement (Phase 2) : sert seulement a COMPTER les moteurs test dont la vraie RUL le depasse
PLAFOND_RUL = 125

DOSSIER_SORTIE = os.path.join(RACINE_DEPOT, "docs", "resultats", "intervalles")

# calibration du LSTM : predictions hors pli de l'ensemble de 5 reseaux, versionnees (decoupage de graine 2000)
GRAINE_PLIS_LSTM = 2000
COLONNE_ENSEMBLE_LSTM = "lstm_5_graines"
DOSSIER_PROTOCOLE_RESEAUX = os.path.join(RACINE_DEPOT, "docs", "resultats", "protocole_reseaux")


def calibrer_modele(X, y, groups, config):
    """
    Calibre un modele a arbres : demi-largeur de l'intervalle dans chaque tranche, a partir du TRAIN seulement.

    Validation croisee par moteur (memes plis que le projet), predictions hors pli ramenees a >= 0 (comme celles
    de la demo), erreurs absolues, quantile a NIVEAU_VISE par tranche (`src.intervalle.demi_largeurs_par_tranche`).
    Cette fonction ne recoit ni ne lit aucune donnee de verification officielle : seulement le train.

    Parameters
    ----------
    X : pandas.DataFrame
        Les features du train (une ligne par cycle), colonnes de la version retenue du modele.
    y : pandas.Series
        La RUL plafonnee du train.
    groups : pandas.Series
        Le numero de moteur de chaque ligne (les plis separent les moteurs).
    config : dict
        La configuration finale du modele (src/config_modele.py).

    Returns
    -------
    dict
        "demi_largeurs" (une par tranche), "nb_residus" (erreurs par tranche), "couverture_validation" (part des
        erreurs hors pli couvertes par l'intervalle : proche de NIVEAU_VISE par construction).
    """
    plis = calculer_plis(X, y, groups, n_splits=N_PLIS, random_state=GRAINE_PLIS)
    resultats_cv = evaluer_en_validation_croisee(construire_fabrique_depuis_config(config), X, y, groups, plis)
    predictions_hors_pli = np.clip(resultats_cv["predictions_oof"], 0.0, None)  # comme la demo : jamais negatif
    vrais = np.asarray(y, dtype=float)
    return calibrer_depuis_hors_pli(predictions_hors_pli, vrais)


def calibrer_depuis_hors_pli(predictions_hors_pli, vrais):
    """
    Demi-largeur de chaque tranche a partir de predictions hors pli (arbres ou ensemble de LSTM) et de leur cible.

    Parameters
    ----------
    predictions_hors_pli : array-like de float
        Les predictions hors pli, deja ramenees a >= 0.
    vrais : array-like de float
        La RUL plafonnee correspondante.

    Returns
    -------
    dict
        "demi_largeurs" (une par tranche), "nb_residus" (erreurs par tranche), "couverture_validation" (part des
        erreurs hors pli couvertes par l'intervalle : proche de NIVEAU_VISE par construction).
    """
    demi_largeurs, effectifs = intervalle.demi_largeurs_par_tranche(predictions_hors_pli, vrais)

    # couverture sur la validation elle-meme : part des moteurs-cycles dont l'erreur tient dans l'intervalle
    bas = []
    haut = []
    for prediction in predictions_hors_pli:
        borne_basse, borne_haute = intervalle.intervalle_arbres(prediction, demi_largeurs)
        bas.append(borne_basse)
        haut.append(borne_haute)

    fiche = {}
    fiche["demi_largeurs"] = demi_largeurs
    fiche["nb_residus"] = effectifs
    fiche["couverture_validation"] = intervalle.couverture(vrais, bas, haut)
    return fiche


def chemin_hors_pli_lstm(sous_jeu):
    """
    Chemin du fichier versionne des predictions hors pli de l'ensemble de 5 LSTM d'un sous-jeu.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    str
        docs/resultats/protocole_reseaux/<SOUS_JEU>_plis2000/predictions_hors_pli_<SOUS_JEU>.csv.gz
    """
    # un sous-dossier par sous-jeu et par graine de decoupage (ici 2000)
    dossier = os.path.join(DOSSIER_PROTOCOLE_RESEAUX, f"{sous_jeu}_plis{GRAINE_PLIS_LSTM}")
    # le fichier des predictions hors pli de l'ensemble, versionne dans git
    return os.path.join(dossier, f"predictions_hors_pli_{sous_jeu}.csv.gz")


def calibrer_lstm(chemin):
    """
    Calibre l'ensemble de 5 LSTM : demi-largeurs par tranche, a partir du seul fichier hors pli donne.

    Lit la colonne de l'ensemble (moyenne des 5 reseaux), la ramene a >= 0 et la compare a la RUL plafonnee.
    Cette fonction ne recoit que ce chemin et ne lit rien d'autre : aucune donnee de test n'y entre.

    Parameters
    ----------
    chemin : str
        Le fichier .csv.gz des predictions hors pli (colonnes "rul_vraie" et COLONNE_ENSEMBLE_LSTM).

    Returns
    -------
    dict
        La fiche de `calibrer_depuis_hors_pli`, plus "source_hors_pli" (chemin relatif au depot), "colonne" et
        "graine_plis".

    Raises
    ------
    FileNotFoundError
        Fichier absent (il est versionne : son absence est une erreur).
    ValueError
        Une colonne attendue manque.
    """
    # le fichier est versionne : son absence est une erreur claire, pas un cas a contourner
    if not os.path.exists(chemin):
        raise FileNotFoundError(f"Predictions hors pli du LSTM absentes : {chemin} (fichier versionne, il doit exister).")
    tableau = pd.read_csv(chemin)
    # les deux colonnes utiles doivent exister, sinon message clair
    for colonne in ["rul_vraie", COLONNE_ENSEMBLE_LSTM]:
        if colonne not in tableau.columns:
            raise ValueError(f"Colonne {colonne!r} absente de {chemin} (colonnes : {list(tableau.columns)}).")
    # predictions de l'ensemble ramenees a >= 0 (comme celles de la demo), contre la RUL plafonnee
    predictions_hors_pli = np.clip(tableau[COLONNE_ENSEMBLE_LSTM].to_numpy(dtype=float), 0.0, None)
    vrais = tableau["rul_vraie"].to_numpy(dtype=float)

    # meme calcul que pour les arbres, puis la provenance de la calibration (tracabilite)
    fiche = calibrer_depuis_hors_pli(predictions_hors_pli, vrais)
    fiche["source_hors_pli"] = os.path.relpath(chemin, RACINE_DEPOT).replace(os.sep, "/")
    fiche["colonne"] = COLONNE_ENSEMBLE_LSTM
    fiche["graine_plis"] = GRAINE_PLIS_LSTM
    return fiche


COLONNES_BRUT = ["moteur", "rul_vraie", "rul_predite", "borne_basse", "borne_haute", "dedans"]


def fabriquer_lignes_brutes(moteurs, vrais, predites, bas, haut):
    """
    Assemble les lignes du CSV brut : une par moteur de test, avec le verdict « dedans » (bornes comprises).

    Parameters
    ----------
    moteurs : array-like de int
        Les numeros de moteurs.
    vrais, predites, bas, haut : array-like de float
        La vraie RUL, la RUL predite, les bornes basse et haute de l'intervalle de chaque moteur.

    Returns
    -------
    list de dict
        Cles de COLONNES_BRUT ; "dedans" vaut 1 si la vraie RUL est entre les bornes (comprises), 0 sinon.
    """
    lignes = []
    for position in range(len(moteurs)):
        ligne = {}
        ligne["moteur"] = int(moteurs[position])
        ligne["rul_vraie"] = float(vrais[position])
        ligne["rul_predite"] = float(predites[position])
        ligne["borne_basse"] = float(bas[position])
        ligne["borne_haute"] = float(haut[position])
        ligne["dedans"] = 0
        if ligne["borne_basse"] <= ligne["rul_vraie"] <= ligne["borne_haute"]:
            ligne["dedans"] = 1
        lignes.append(ligne)
    return lignes


def ecrire_csv_brut(lignes, chemin):
    """
    Ecrit le CSV brut d'un (sous-jeu, modele) : une ligne par moteur de test.

    Parameters
    ----------
    lignes : list de dict
        Les lignes (cles de COLONNES_BRUT).
    chemin : str
        Le fichier .csv a ecrire.
    """
    with open(chemin, "w", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.writer(fichier)
        ecrivain.writerow(COLONNES_BRUT)
        for ligne in lignes:
            valeurs = []
            for colonne in COLONNES_BRUT:
                valeurs.append(ligne[colonne])
            ecrivain.writerow(valeurs)


def mesurer_sur_le_test(sous_jeu, modele, demi_largeurs):
    """
    Mesure, sur le test officiel, la couverture de l'intervalle d'un modele a arbres dont les demi-largeurs sont figees.

    Lit la prediction finale du modele au dernier cycle de chaque moteur test (fichier du contrat de predictions)
    et la vraie RUL de ce cycle (RUL_FD00X.txt, non plafonnee).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    modele : str
        Un modele de MODELES_CALIBRES.
    demi_largeurs : list de float
        Les demi-largeurs deja calculees sur le train (`calibrer_modele`).

    Returns
    -------
    dict
        "couverture_test", "largeur_moyenne_test" (cycles), "nb_moteurs_test", "nb_moteurs_rul_au_dessus_plafond",
        "couverture_par_strate" (selon la vraie RUL : <= 125 et > 125, avec l'effectif de chaque strate) et "lignes_brutes"
        (une ligne par moteur test, pour le CSV brut). Mesure descriptive : rien n'est regle d'apres elle.
    """
    tableau, _ = lire_predictions(sous_jeu, modele)
    derniers = extraire_dernier_cycle(tableau)  # une ligne par moteur test : son dernier cycle observe
    vrais = derniers["rul_vraie"].to_numpy(dtype=float)
    moteurs = derniers["unit_number"].to_numpy(dtype=int)
    predites = derniers["rul_predite"].to_numpy(dtype=float)
    return mesurer_couverture(moteurs, vrais, predites, demi_largeurs)


def mesurer_couverture(moteurs, vrais, predites, demi_largeurs):
    """
    Couverture de test d'un modele : bornes calculees avec les demi-largeurs figees, puis comparees aux vraies RUL.

    Parameters
    ----------
    moteurs : array-like de int
        Les numeros de moteurs de test.
    vrais, predites : array-like de float
        La vraie RUL (non plafonnee) et la RUL predite au dernier cycle de chaque moteur.
    demi_largeurs : list de float
        Les demi-largeurs deja calculees sur le train (une par tranche).

    Returns
    -------
    dict
        "couverture_test", "largeur_moyenne_test" (cycles), "nb_moteurs_test", "nb_moteurs_rul_au_dessus_plafond",
        "couverture_par_strate" et "lignes_brutes" (voir `mesurer_sur_le_test`).
    """
    # bornes de chaque moteur : prediction -/+ demi-largeur de sa tranche, avec les demi-largeurs figees
    bas = []
    haut = []
    for prediction in predites:
        borne_basse, borne_haute = intervalle.intervalle_arbres(prediction, demi_largeurs)
        bas.append(borne_basse)
        haut.append(borne_haute)
    vrais = np.asarray(vrais, dtype=float)

    # mesures descriptives sur le test : rien n'est regle d'apres elles
    mesure = {}
    mesure["couverture_test"] = intervalle.couverture(vrais, bas, haut)
    mesure["largeur_moyenne_test"] = float(np.mean(np.asarray(haut) - np.asarray(bas)))
    mesure["nb_moteurs_test"] = int(len(vrais))
    mesure["nb_moteurs_rul_au_dessus_plafond"] = int(np.sum(vrais > PLAFOND_RUL))
    mesure["couverture_par_strate"] = intervalle.couverture_par_strate(vrais, bas, haut, PLAFOND_RUL)
    mesure["lignes_brutes"] = fabriquer_lignes_brutes(moteurs, vrais, predites, bas, haut)
    return mesure


def mesurer_lstm_sur_le_test(sous_jeu, demi_largeurs):
    """
    Mesure, sur le test officiel, la couverture de l'intervalle calibre de l'ensemble de 5 LSTM.

    Utilise l'inference en direct (celle de la page "Tester un moteur") : la prediction de l'ensemble au dernier
    cycle de chaque moteur test. Les bornes viennent des demi-largeurs PASSEES EN ARGUMENT (figees avant la mesure),
    jamais du JSON deja ecrit sur le disque.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".
    demi_largeurs : list de float
        Les demi-largeurs deja calibrees sur les predictions hors pli (`calibrer_lstm`).

    Returns
    -------
    dict ou None
        "graines" plus les cles de `mesurer_couverture` ; None si les poids des reseaux sont absents (avertissement affiche).
    """
    inference = inf.charger_modeles(sous_jeu, modeles=["lstm"], entrainer_si_absent=False, sauvegarder=False)
    if "lstm" not in inference["modeles"]:
        print(f"  Intervalle LSTM ignore : {inference['indisponibles'].get('lstm')}")
        return None
    moteurs = []
    vrais = []
    predites = []
    for moteur in inf.lister_moteurs_test(sous_jeu):
        donnees = inf.mesures_moteur_test(sous_jeu, moteur)
        dernier_cycle = int(donnees["nb_cycles"])
        resultat = inf.predire_au_cycle(inference, donnees["mesures"], dernier_cycle, ["lstm"])
        vrais.append(donnees["rul_finale"])  # vraie RUL au dernier cycle observe
        moteurs.append(int(moteur))
        predites.append(resultat["predictions"]["lstm"])

    mesure = mesurer_couverture(moteurs, vrais, predites, demi_largeurs)
    mesure["graines"] = inf.graines_reseau(sous_jeu, "lstm")
    return mesure


def lire_commit():
    """
    Commit git courant et indication de modifications non commitees (tracabilite de la mesure).

    Returns
    -------
    (str, bool)
        L'identifiant du commit ("inconnu" si git est indisponible) et vrai si des fichiers suivis sont modifies.
    """
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=RACINE_DEPOT, capture_output=True, text=True,
                                check=True).stdout.strip()
        etat = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=RACINE_DEPOT,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "inconnu", False
    return commit, etat != ""


def calibrer_sous_jeu(sous_jeu):
    """
    Calibre les trois modeles a arbres et l'ensemble de 5 LSTM d'un sous-jeu, puis mesure tout sur le test (dans cet ordre).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    tuple (dict, dict)
        Le contenu du fichier intervalles_<SOUS_JEU>.json, et pour chaque modele (arbres et "lstm") ses lignes brutes
        (une par moteur de test) pour le CSV brut.
    """
    contexte = inf.preparer_contexte(sous_jeu)  # preparation apprise sur le train du sous-jeu

    # etape 1 : calibration sur le TRAIN seulement, avec les reglages finaux de la demo
    modeles = {}
    for modele in MODELES_CALIBRES:
        debut = time.perf_counter()
        config = inf.configuration_arbres(modele)
        colonnes = inf.colonnes_features_arbres(contexte, modele)
        modeles[modele] = calibrer_modele(contexte["train"][colonnes], contexte["y"], contexte["groups"], config)
        print(f"  {sous_jeu} {modele} : demi-largeurs {np.round(modeles[modele]['demi_largeurs'], 1).tolist()} "
              f"({time.perf_counter() - debut:.1f} s)")

    # etape 1 bis : calibration du LSTM sur ses predictions hors pli versionnees (toujours sans le test)
    debut = time.perf_counter()
    fiche_lstm = calibrer_lstm(chemin_hors_pli_lstm(sous_jeu))
    print(f"  {sous_jeu} lstm : demi-largeurs {np.round(fiche_lstm['demi_largeurs'], 1).tolist()} "
          f"({time.perf_counter() - debut:.1f} s)")

    # etape 2 : demi-largeurs figees ; seulement MAINTENANT on regarde le test, pour mesurer
    nb_au_dessus_plafond = 0
    lignes_brutes = {}
    for modele in MODELES_CALIBRES:
        mesure = mesurer_sur_le_test(sous_jeu, modele, modeles[modele]["demi_largeurs"])
        nb_au_dessus_plafond = mesure.pop("nb_moteurs_rul_au_dessus_plafond")
        lignes_brutes[modele] = mesure.pop("lignes_brutes")  # vont dans le CSV brut, pas dans le JSON
        modeles[modele].update(mesure)
        print(f"  {sous_jeu} {modele} : couverture test {100 * mesure['couverture_test']:.1f} %, "
              f"largeur moyenne {mesure['largeur_moyenne_test']:.1f} cycles")

    mesure_lstm = mesurer_lstm_sur_le_test(sous_jeu, fiche_lstm["demi_largeurs"])
    if mesure_lstm is not None:
        mesure_lstm.pop("nb_moteurs_rul_au_dessus_plafond")  # meme valeur que pour les arbres (memes moteurs de test)
        lignes_brutes["lstm"] = mesure_lstm.pop("lignes_brutes")
        fiche_lstm.update(mesure_lstm)
        modeles["lstm"] = fiche_lstm  # sans poids, pas d'entree "lstm" du tout
        print(f"  {sous_jeu} lstm : couverture test {100 * mesure_lstm['couverture_test']:.1f} %, "
              f"largeur moyenne {mesure_lstm['largeur_moyenne_test']:.1f} cycles")

    commit, modifie = lire_commit()
    fichier = {}
    fichier["sous_jeu"] = sous_jeu
    fichier["niveau_vise"] = intervalle.NIVEAU_VISE
    fichier["methode"] = ("arbres : quantile a 90 % de l'erreur absolue hors pli (validation croisee par moteur), "
                          "par tranche de RUL predite ; LSTM : meme methode, sur les predictions hors pli de l'ensemble de 5 reseaux "
                          "(decoupage de graine 2000)")
    fichier["bornes_tranches"] = list(intervalle.BORNES_TRANCHES)
    fichier["nb_plis"] = N_PLIS
    fichier["graine_plis"] = GRAINE_PLIS
    fichier["date"] = datetime.date.today().isoformat()
    fichier["commit"] = commit
    fichier["modifications_non_commitees"] = modifie
    fichier["versions"] = inf.lire_versions()
    fichier["nb_moteurs_test_rul_au_dessus_plafond"] = nb_au_dessus_plafond
    fichier["modeles"] = modeles
    return fichier, lignes_brutes


def pourcentage(valeur):
    """
    Ecrit une part entre 0 et 1 en pourcentage entier (0.874 -> "87 %").

    Parameters
    ----------
    valeur : float
        La part (entre 0 et 1).

    Returns
    -------
    str
        Le pourcentage.
    """
    return f"{100 * valeur:.0f} %"


def virgule(valeur, decimales):
    """
    Ecrit un nombre avec une virgule decimale, comme l'application (12.5 -> "12,5").

    Parameters
    ----------
    valeur : float
        Le nombre.
    decimales : int
        Le nombre de decimales.

    Returns
    -------
    str
        Le nombre ecrit avec une virgule.
    """
    return f"{valeur:.{decimales}f}".replace(".", ",")


def texte_strate(strates, nom):
    """
    Ecrit la couverture d'une strate avec son effectif (« 95 % (n = 87) »), ou « non mesurée » / « strate vide ».

    Parameters
    ----------
    strates : dict ou None
        Le "couverture_par_strate" d'un modele (None : fichier anterieur a cette mesure).
    nom : str
        "au_plus_plafond" ou "au_dessus_plafond".

    Returns
    -------
    str
        Le texte de la cellule.
    """
    if strates is None:
        return "non mesurée"
    fiche = strates[nom]
    if fiche["couverture"] is None:
        return "strate vide (n = 0)"
    return f"{pourcentage(fiche['couverture'])} (n = {fiche['nb']})"


def ecrire_readme(fichiers, duree_s, dossier_sortie=DOSSIER_SORTIE):
    """
    Ecrit docs/resultats/intervalles/README.md : le tableau lisible des mesures de tous les sous-jeux.

    Parameters
    ----------
    fichiers : dict
        sous-jeu -> contenu du fichier JSON (tous ceux du dossier, pas seulement ceux de l'execution courante).
    duree_s : float
        Duree de l'execution courante du script en secondes.
    dossier_sortie : str, optionnel
        Dossier ou ecrire le README (docs/resultats/intervalles/ par defaut).

    Returns
    -------
    str
        Le chemin du README ecrit.
    """
    lignes = []
    lignes.append("# Intervalle autour de la RUL prédite : mesures")
    lignes.append("")
    lignes.append("Fichier GÉNÉRÉ par `python scripts/calibrer_intervalles.py` : ne pas le modifier à la main. "
                  "Agrégats : `intervalles_<SOUS_JEU>.json` ; données brutes (une ligne par moteur de test) : "
                  "`intervalles_<SOUS_JEU>__<modèle>_brut.csv`. Méthode : docstring de "
                  "`src/intervalle.py`.")
    lignes.append("")
    lignes.append("- **Arbres** (Random Forest, XGBoost, LightGBM) : intervalle empirique, à 90 % visé. Demi-largeur = erreur "
                  "absolue que 9 prédictions sur 10 ne dépassent pas sur les moteurs de la validation croisée (chaque "
                  "moteur d'entraînement prédit par un modèle qui ne l'a pas vu ; plis de la graine 42), par tranche de RUL "
                  "prédite. Intervalle = prédiction ± demi-largeur, borné à 0 en bas.")
    lignes.append("- **LSTM (5 réseaux)** : même méthode que les arbres, calibrée sur les prédictions hors pli de l'ensemble "
                  "(découpage de la graine 2000, qui n'a servi à aucun choix de configuration du réseau, voir "
                  "`docs/resultats/protocole_reseaux/README.md`). Réserve : ces prédictions viennent de réseaux entraînés avec "
                  "arrêt précoce sur 4/5 des moteurs d'entraînement de chaque pli, alors que les modèles finaux de la démo "
                  "tournent à nombre d'époques fixe sur tous les moteurs ; les deux régimes n'ont peut-être pas la même "
                  "échelle d'erreur, et seule la couverture sur le test le dit après coup.")
    lignes.append("- **Historique** : avant ce changement (mesure du 2026-12-08, commit ac8a9b2), l'intervalle du LSTM était "
                  "l'enveloppe des 5 réseaux, non calibrée : couverture sur le test de 48 / 38 / 19 / 45 % (FD001 à FD004). "
                  "**Le remplacement de l'enveloppe a été décidé après avoir vu cette couverture sur le test.** La méthode "
                  "n'est pas nouvelle (celle des arbres, fixée avant) et les demi-largeurs du LSTM ne dépendent que de la "
                  "validation, mais le choix de remplacer a suivi une mesure sur le test : c'est un deuxième regard sur le "
                  "même jeu de test, donc la couverture publiée du LSTM est un peu moins « neuve » que celle des arbres.")
    lignes.append("- **Couverture sur le test** : part des moteurs du jeu de test officiel dont la vraie RUL au dernier cycle "
                  "observé (`RUL_FD00X.txt`, non plafonnée) tombe dans l'intervalle. Le test ne sert qu'à cette mesure : "
                  "rien n'est réglé dessus, et le résultat est publié tel quel, même loin de 90 %.")
    lignes.append("- **Pourquoi la couverture sur le test peut s'éloigner de 90 %** : la calibration porte sur tous les cycles "
                  "des moteurs d'entraînement, alors que le test mesure le seul dernier cycle observé de chaque moteur, dont "
                  "la vraie RUL n'est pas plafonnée ; or les modèles sont entraînés sur une RUL plafonnée à 125 et ne "
                  "prédisent presque jamais au-delà. Le nombre de moteurs de test dont la vraie RUL dépasse 125 est donné "
                  "pour chaque sous-jeu. Pour les arbres, la méthode n'a pas été retouchée pour rapprocher la couverture de 90 %. "
                  "Pour le LSTM, les demi-largeurs n'ont pas été retouchées non plus, mais le remplacement de l'enveloppe "
                  "a suivi une mesure sur le test (voir « Historique »).")
    lignes.append("- **Couverture selon la vraie RUL** : la couverture est aussi donnée séparément pour les moteurs dont la vraie RUL "
                  "est ≤ 125 et pour ceux dont elle est > 125 (le plafond de la cible d'entraînement), avec l'effectif de chaque "
                  "strate. C'est une **mesure sur le test, faite une fois quand tout est figé : rien n'est réglé d'après elle**. "
                  "Hypothèse à tester, non établie : la sous-couverture vient surtout des moteurs dont la vraie RUL dépasse 125 ; "
                  "les chiffres ci-dessous disent ce que la mesure montre, pas pourquoi. Avec peu de moteurs dans une strate, sa "
                  "couverture est très incertaine (un moteur de plus ou de moins déplace la valeur de 1 / effectif).")
    lignes.append("- **Données brutes** : `intervalles_<SOUS_JEU>__<modèle>_brut.csv`, une ligne par moteur de test "
                  "(vraie RUL, prédiction, bornes, dedans).")
    lignes.append("- **Lecture des demi-largeurs** : la tranche « ≥ 100 » est plus étroite que celle de 60 à 100, parce que la "
                  "cible de validation y est plafonnée à 125 et que ces prédictions sont surtout des débuts de vie. L'erreur "
                  "citée (« 9 fois sur 10 inférieure à X cycles ») est mesurée contre la RUL plafonnée de la validation, "
                  "pas contre la vraie RUL non plafonnée du test.")
    lignes.append("")
    lignes.append(f"Durée de la dernière exécution du script : {duree_s:.0f} s.")
    for sous_jeu in fichiers:
        fichier = fichiers[sous_jeu]
        bornes = fichier["bornes_tranches"]
        etiquettes = [f"< {bornes[0]:.0f}", f"{bornes[0]:.0f} à {bornes[1]:.0f}", f"{bornes[1]:.0f} à {bornes[2]:.0f}",
                      f"≥ {bornes[2]:.0f}"]
        lignes.append("")
        lignes.append(f"## {sous_jeu}")
        lignes.append("")
        mention_modifs = ""
        if fichier["modifications_non_commitees"]:
            mention_modifs = " (modifications non commitées)"
        lignes.append(f"Mesuré le {fichier['date']} sur le commit `{fichier['commit'][:7]}`{mention_modifs}. "
                      f"Moteurs de test dont la vraie RUL dépasse le plafond de 125 : "
                      f"{fichier['nb_moteurs_test_rul_au_dessus_plafond']}.")
        lignes.append("")
        lignes.append("Demi-largeur (± cycles) par tranche de RUL prédite : " + ", ".join(etiquettes) + ".")
        lignes.append("")
        lignes.append("| Modèle | Demi-largeurs par tranche | Couverture en validation | Couverture sur le test | "
                      "Visé | Largeur moyenne sur le test | Moteurs de test |")
        lignes.append("|---|---|---|---|---|---|---|")
        for modele in fichier["modeles"]:
            fiche = fichier["modeles"][modele]
            demi = []
            for valeur in fiche["demi_largeurs"]:
                demi.append(virgule(valeur, 1))
            lignes.append(f"| {MODELES_CONNUS[modele]} | {' / '.join(demi)} | {pourcentage(fiche['couverture_validation'])} | "
                          f"{pourcentage(fiche['couverture_test'])} | {pourcentage(fichier['niveau_vise'])} | "
                          f"{virgule(fiche['largeur_moyenne_test'], 1)} cycles | {fiche['nb_moteurs_test']} |")
        lignes.append("")
        lignes.append("Couverture sur le test selon la vraie RUL du moteur (effectif de la strate entre parenthèses) :")
        lignes.append("")
        lignes.append("| Modèle | Vraie RUL ≤ 125 | Vraie RUL > 125 |")
        lignes.append("|---|---|---|")
        for modele in fichier["modeles"]:
            lignes.append(f"| {MODELES_CONNUS[modele]} | {texte_strate(fichier['modeles'][modele].get('couverture_par_strate'), 'au_plus_plafond')} | "
                          f"{texte_strate(fichier['modeles'][modele].get('couverture_par_strate'), 'au_dessus_plafond')} |")
    lignes.append("")
    chemin = os.path.join(dossier_sortie, "README.md")
    with open(chemin, "w", encoding="utf-8") as sortie:
        sortie.write("\n".join(lignes))
    return chemin


def main(argv=None):
    """
    Point d'entree : calibre et mesure chaque sous-jeu demande, ecrit les JSON et le README.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Les arguments (None : ceux de la ligne de commande).

    Returns
    -------
    None
    """
    parseur = argparse.ArgumentParser(description="Calibre l'intervalle autour de la RUL predite et mesure sa couverture.")
    parseur.add_argument("--sous-jeux", nargs="+", default=list(SOUS_JEUX), choices=list(SOUS_JEUX),
                         help="sous-jeux a traiter (defaut : les quatre)")
    parseur.add_argument("--dossier-sortie", default=DOSSIER_SORTIE,
                         help="dossier des fichiers ecrits (defaut : docs/resultats/intervalles/) ; pour verifier sans toucher a docs/")
    arguments = parseur.parse_args(argv)
    dossier_sortie = os.path.abspath(arguments.dossier_sortie)

    debut = time.perf_counter()
    os.makedirs(dossier_sortie, exist_ok=True)
    fichiers = {}
    for sous_jeu in arguments.sous_jeux:
        print(f"{sous_jeu} :")
        fichiers[sous_jeu], lignes_brutes = calibrer_sous_jeu(sous_jeu)
        for modele in lignes_brutes:
            ecrire_csv_brut(lignes_brutes[modele], os.path.join(dossier_sortie, f"intervalles_{sous_jeu}__{modele}_brut.csv"))
        chemin = os.path.join(dossier_sortie, f"intervalles_{sous_jeu}.json")
        with open(chemin, "w", encoding="utf-8") as sortie:
            json.dump(fichiers[sous_jeu], sortie, indent=2, ensure_ascii=False)
            sortie.write("\n")
        print(f"  Ecrit : {chemin}")

    duree = time.perf_counter() - debut
    # le README reflete TOUS les JSON du dossier (un lancement partiel ne fait pas disparaitre les autres sous-jeux)
    tous = {}
    for sous_jeu in SOUS_JEUX:
        chemin = os.path.join(dossier_sortie, f"intervalles_{sous_jeu}.json")
        if os.path.exists(chemin):
            with open(chemin, "r", encoding="utf-8") as entree:
                tous[sous_jeu] = json.load(entree)
    chemin_readme = ecrire_readme(tous, duree, dossier_sortie)
    print(f"Ecrit : {chemin_readme}")
    print(f"\nDuree totale : {duree:.1f} s")


if __name__ == "__main__":
    main()
