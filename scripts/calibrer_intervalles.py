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
   (sorties/predictions/<SOUS_JEU>__<modele>.csv.gz). Le test ne sert qu'a cette mesure : rien n'est regle dessus,
   et un resultat loin de 90 % est publie tel quel.
3. ENSEMBLE DE 5 LSTM : enveloppe (minimum et maximum des 5 reseaux) au dernier cycle de chaque moteur test, calculee
   par l'inference en direct (`src.inference.predire_au_cycle`) ; couverture et largeur moyenne sur le test.
   C'est une dispersion non calibree : aucune demi-largeur n'est apprise.

Sorties VERSIONNEES (donnees brutes de la mesure) : docs/resultats/intervalles/intervalles_<SOUS_JEU>.json et
docs/resultats/intervalles/README.md (tableau lisible genere). src/inference.py relit les demi-largeurs de ces JSON.

Prerequis : models/ et sorties/ (python scripts/preparer_demo.py), car la mesure sur le test relit les predictions
precalculees des arbres et les poids des reseaux.

Exemples, depuis la racine du depot :

    python scripts/calibrer_intervalles.py                        # les quatre sous-jeux
    python scripts/calibrer_intervalles.py --sous-jeux FD001      # un seul sous-jeu
"""

import argparse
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
        "couverture_test", "largeur_moyenne_test" (cycles), "nb_moteurs_test", "nb_moteurs_rul_au_dessus_plafond".
    """
    tableau, _ = lire_predictions(sous_jeu, modele)
    derniers = extraire_dernier_cycle(tableau)  # une ligne par moteur test : son dernier cycle observe
    bas = []
    haut = []
    for prediction in derniers["rul_predite"]:
        borne_basse, borne_haute = intervalle.intervalle_arbres(prediction, demi_largeurs)
        bas.append(borne_basse)
        haut.append(borne_haute)
    vrais = derniers["rul_vraie"].to_numpy(dtype=float)

    mesure = {}
    mesure["couverture_test"] = intervalle.couverture(vrais, bas, haut)
    mesure["largeur_moyenne_test"] = float(np.mean(np.asarray(haut) - np.asarray(bas)))
    mesure["nb_moteurs_test"] = int(len(derniers))
    mesure["nb_moteurs_rul_au_dessus_plafond"] = int(np.sum(vrais > PLAFOND_RUL))
    return mesure


def mesurer_enveloppe_lstm(sous_jeu):
    """
    Mesure, sur le test officiel, l'enveloppe des 5 LSTM au dernier cycle de chaque moteur test.

    Utilise l'inference en direct (celle de la page "Tester un moteur") : a chaque moteur, `predire_au_cycle` au
    dernier cycle renvoie l'enveloppe des reseaux. Rien n'est appris ici.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    dict ou None
        "nature", "graines", "couverture_test", "largeur_moyenne_test", "nb_moteurs_test" ; None si les poids
        des reseaux sont absents (avertissement affiche).
    """
    inference = inf.charger_modeles(sous_jeu, modeles=["lstm"], entrainer_si_absent=False, sauvegarder=False)
    if "lstm" not in inference["modeles"]:
        print(f"  Enveloppe LSTM ignoree : {inference['indisponibles'].get('lstm')}")
        return None
    vrais = []
    bas = []
    haut = []
    for moteur in inf.lister_moteurs_test(sous_jeu):
        donnees = inf.mesures_moteur_test(sous_jeu, moteur)
        dernier_cycle = int(donnees["nb_cycles"])
        resultat = inf.predire_au_cycle(inference, donnees["mesures"], dernier_cycle, ["lstm"])
        borne = resultat["intervalles"]["lstm"]
        bas.append(borne["bas"])
        haut.append(borne["haut"])
        vrais.append(donnees["rul_finale"])  # vraie RUL au dernier cycle observe

    mesure = {}
    mesure["nature"] = "dispersion des reseaux de l'ensemble, non calibree"
    mesure["graines"] = inf.graines_reseau(sous_jeu, "lstm")
    mesure["couverture_test"] = intervalle.couverture(vrais, bas, haut)
    mesure["largeur_moyenne_test"] = float(np.mean(np.asarray(haut) - np.asarray(bas)))
    mesure["nb_moteurs_test"] = int(len(vrais))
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
    Calibre les trois modeles a arbres d'un sous-jeu, puis mesure tout sur le test (dans cet ordre).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    dict
        Le contenu du fichier intervalles_<SOUS_JEU>.json.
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

    # etape 2 : demi-largeurs figees ; seulement MAINTENANT on regarde le test, pour mesurer
    nb_au_dessus_plafond = 0
    for modele in MODELES_CALIBRES:
        mesure = mesurer_sur_le_test(sous_jeu, modele, modeles[modele]["demi_largeurs"])
        nb_au_dessus_plafond = mesure.pop("nb_moteurs_rul_au_dessus_plafond")
        modeles[modele].update(mesure)
        print(f"  {sous_jeu} {modele} : couverture test {100 * mesure['couverture_test']:.1f} %, "
              f"largeur moyenne {mesure['largeur_moyenne_test']:.1f} cycles")

    commit, modifie = lire_commit()
    fichier = {}
    fichier["sous_jeu"] = sous_jeu
    fichier["niveau_vise"] = intervalle.NIVEAU_VISE
    fichier["methode"] = ("arbres : quantile a 90 % de l'erreur absolue hors pli (validation croisee par moteur), "
                          "par tranche de RUL predite ; LSTM : enveloppe (min, max) des reseaux de l'ensemble")
    fichier["bornes_tranches"] = list(intervalle.BORNES_TRANCHES)
    fichier["nb_plis"] = N_PLIS
    fichier["graine_plis"] = GRAINE_PLIS
    fichier["date"] = datetime.date.today().isoformat()
    fichier["commit"] = commit
    fichier["modifications_non_commitees"] = modifie
    fichier["versions"] = inf.lire_versions()
    fichier["nb_moteurs_test_rul_au_dessus_plafond"] = nb_au_dessus_plafond
    fichier["modeles"] = modeles
    enveloppe = mesurer_enveloppe_lstm(sous_jeu)
    if enveloppe is not None:
        fichier["lstm"] = enveloppe
        print(f"  {sous_jeu} lstm (enveloppe des reseaux) : couverture test {100 * enveloppe['couverture_test']:.1f} %, "
              f"largeur moyenne {enveloppe['largeur_moyenne_test']:.1f} cycles")
    return fichier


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


def ecrire_readme(fichiers, duree_s):
    """
    Ecrit docs/resultats/intervalles/README.md : le tableau lisible des mesures de tous les sous-jeux.

    Parameters
    ----------
    fichiers : dict
        sous-jeu -> contenu du fichier JSON (tous ceux du dossier, pas seulement ceux de l'execution courante).
    duree_s : float
        Duree de l'execution courante du script en secondes.

    Returns
    -------
    str
        Le chemin du README ecrit.
    """
    lignes = []
    lignes.append("# Intervalle autour de la RUL prédite : mesures")
    lignes.append("")
    lignes.append("Fichier GÉNÉRÉ par `python scripts/calibrer_intervalles.py` : ne pas le modifier à la main. "
                  "Les données brutes sont les `intervalles_<SOUS_JEU>.json` de ce dossier. Méthode : docstring de "
                  "`src/intervalle.py`.")
    lignes.append("")
    lignes.append("- **Arbres** (Random Forest, XGBoost, LightGBM) : intervalle empirique, à 90 % visé. Demi-largeur = erreur "
                  "absolue que 9 prédictions sur 10 ne dépassent pas sur les moteurs de la validation croisée (chaque "
                  "moteur d'entraînement prédit par un modèle qui ne l'a pas vu), par tranche de RUL prédite. "
                  "Intervalle = prédiction ± demi-largeur, borné à 0 en bas.")
    lignes.append("- **LSTM (5 réseaux)** : enveloppe (minimum, maximum) des 5 prédictions. Elle ne mesure que l'effet de la "
                  "graine d'entraînement : ce n'est **pas** un intervalle calibré, aucun niveau de confiance n'y est attaché.")
    lignes.append("- **Couverture sur le test** : part des moteurs du jeu de test officiel dont la vraie RUL au dernier cycle "
                  "observé (`RUL_FD00X.txt`, non plafonnée) tombe dans l'intervalle. Le test ne sert qu'à cette mesure : "
                  "rien n'est réglé dessus, et le résultat est publié tel quel, même loin de 90 %.")
    lignes.append("- **Pourquoi la couverture sur le test peut s'éloigner de 90 %** : la calibration porte sur tous les cycles "
                  "des moteurs d'entraînement, alors que le test mesure le seul dernier cycle observé de chaque moteur, dont "
                  "la vraie RUL n'est pas plafonnée ; or les modèles à arbres sont entraînés sur une RUL plafonnée à 125 et ne "
                  "prédisent presque jamais au-delà. Le nombre de moteurs de test dont la vraie RUL dépasse 125 est donné "
                  "pour chaque sous-jeu. La méthode n'a pas été retouchée pour rapprocher la couverture de 90 %.")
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
        if "lstm" in fichier:
            fiche = fichier["lstm"]
            lignes.append(f"| {MODELES_CONNUS['lstm']}, enveloppe non calibrée | sans objet | sans objet | "
                          f"{pourcentage(fiche['couverture_test'])} | aucun | {virgule(fiche['largeur_moyenne_test'], 1)} cycles | "
                          f"{fiche['nb_moteurs_test']} |")
    lignes.append("")
    chemin = os.path.join(DOSSIER_SORTIE, "README.md")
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
    arguments = parseur.parse_args(argv)

    debut = time.perf_counter()
    os.makedirs(DOSSIER_SORTIE, exist_ok=True)
    fichiers = {}
    for sous_jeu in arguments.sous_jeux:
        print(f"{sous_jeu} :")
        fichiers[sous_jeu] = calibrer_sous_jeu(sous_jeu)
        chemin = os.path.join(DOSSIER_SORTIE, f"intervalles_{sous_jeu}.json")
        with open(chemin, "w", encoding="utf-8") as sortie:
            json.dump(fichiers[sous_jeu], sortie, indent=2, ensure_ascii=False)
            sortie.write("\n")
        print(f"  Ecrit : {chemin}")

    duree = time.perf_counter() - debut
    # le README reflete TOUS les JSON du dossier (un lancement partiel ne fait pas disparaitre les autres sous-jeux)
    tous = {}
    for sous_jeu in SOUS_JEUX:
        chemin = os.path.join(DOSSIER_SORTIE, f"intervalles_{sous_jeu}.json")
        if os.path.exists(chemin):
            with open(chemin, "r", encoding="utf-8") as entree:
                tous[sous_jeu] = json.load(entree)
    chemin_readme = ecrire_readme(tous, duree)
    print(f"Ecrit : {chemin_readme}")
    print(f"\nDuree totale : {duree:.1f} s")


if __name__ == "__main__":
    main()
