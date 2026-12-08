"""
Rejoue EN DIRECT, devant le jury, les chiffres publies : recharge les modeles, repredit, recalcule, compare.

Pourquoi ce script ? Un chiffre publie dans un rapport (« RMSE 11,16 ») ne prouve rien tant que personne ne peut le
retrouver. Ici, en moins de deux minutes et sur un seul ecran, on refait le chemin complet sur le sous-jeu FD001 :

1. on RECHARGE les modeles retenus depuis leurs fichiers (ensemble de 5 LSTM, et XGBoost) ;
2. on REPREDIT les 100 moteurs de test au dernier cycle avec le code de l'inference en direct (src.inference), qui
   ne lit que les mesures des cycles 1..t ;
3. on RECALCULE le RMSE et le score NASA avec les fonctions de src/evaluation.py, et on les compare aux chiffres
   publies (LSTM : 11,16 / 227,2 ; XGBoost : 12,73 / 223,5) ;
4. on MESURE la latence de 100 predictions (meme protocole que scripts/mesurer_performances.py) et on la compare a la
   derniere mesure archivee dans docs/resultats/mesures/ et a l'objectif de 200 ms au 95e centile.

Exemple de verdict (RMSE, ecart a la valeur publiee) :
- « identique au rapport » : la valeur recalculee, arrondie comme dans le rapport (2 decimales pour le RMSE, 1 pour le
  score NASA), est egale a la valeur publiee ;
- « dans la tolerance » : elle differe, mais de moins que la tolerance de l'ADR-0009 (0,10 de RMSE et 12,0 de score NASA,
  definies une seule fois dans scripts/generer_predictions_arbres.py). Cette tolerance existe pour XGBoost : avec
  subsample < 1 il ne construit pas exactement les memes arbres d'une machine a l'autre (12,73 sur la machine de
  Matisse, 12,78 sur un Mac arm64). Le LSTM n'a pas de tolerance : s'il differe, c'est un ECART ;
- « ECART » : au-dela de la tolerance. Le script le dit, sans le maquiller, et se termine avec le code 1.

Le jeu de test sert ici a MESURER, une fois, et a comparer ; rien n'est regle ni appris sur lui.

Utilisation, depuis la racine du depot :

    python scripts/rejouer_pour_le_jury.py                    # FD001, modeles retenus, duree < 2 minutes
    python scripts/rejouer_pour_le_jury.py --moteur 42        # le jury choisit un moteur : prediction par modele
    python scripts/rejouer_pour_le_jury.py --sous-jeu FD002   # autre sous-jeu (pas de chiffre publie code : pas de verdict RMSE)
"""

import argparse
import datetime
import glob
import json
import os
import sys
import tempfile
import time

# heure de depart AVANT les imports de calcul (torch, xgboost : plusieurs secondes), pour que la duree affichee soit la vraie
DEBUT_PROCESSUS = time.perf_counter()

# Lance en ligne de commande (et seulement alors : un test qui importe ce fichier ne change pas son environnement),
# comme l'application (app/tableau_de_bord.py) : un seul fil de calcul OpenMP, regle AVANT les imports de calcul ci-dessous ;
# le journal va dans un dossier temporaire, pour ne pas ajouter d'evenements de rejeu au journal de la demonstration
if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["AERO_PREDICT_DOSSIER_JOURNAL"] = tempfile.mkdtemp(prefix="journal_rejeu_")

# racine du depot = dossier parent de scripts/ ; elle est ajoutee au chemin d'import pour "import src..."
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)
if DOSSIER_SCRIPTS not in sys.path:
    sys.path.insert(0, DOSSIER_SCRIPTS)

# src.inference importe xgboost AVANT torch (ordre voulu du projet) : on l'importe avant les autres modules
from src import inference as inf  # noqa: E402
from src.evaluation import rmse, score_nasa  # noqa: E402

# les deux modules de scripts/ dont on reutilise les definitions (une seule definition de la tolerance et du protocole)
import mesurer_performances as mesures  # noqa: E402
from generer_predictions_arbres import TOLERANCE_NASA_XGBOOST_FINAL, TOLERANCE_RMSE_XGBOOST_FINAL  # noqa: E402

# chiffres PUBLIES du test officiel de FD001 (RUL brute, dernier cycle de chaque moteur) : docs/03_modelisation.md,
# docs/04_evaluation.md, tests/test_evaluation_sous_jeu.py (LSTM) et ADR-0009 (XGBoost : reference de la machine de Matisse)
PUBLIE = {}
PUBLIE["FD001"] = {}
PUBLIE["FD001"]["lstm"] = {"nom": "LSTM (5 réseaux)", "rmse": 11.16, "score_nasa": 227.2, "tolerance_rmse": 0.0, "tolerance_nasa": 0.0}
PUBLIE["FD001"]["xgboost_phase3"] = {"nom": "XGBoost", "rmse": 12.73, "score_nasa": 223.5,
                                      "tolerance_rmse": TOLERANCE_RMSE_XGBOOST_FINAL, "tolerance_nasa": TOLERANCE_NASA_XGBOOST_FINAL}

# modeles rejoues (cles de src.inference) et nombre de predictions de la mesure de latence : 10 moteurs x 10 cycles
MODELES_REJEU = ["lstm", "xgboost_phase3"]
NB_MOTEURS_LATENCE = 10
NB_CYCLES_LATENCE = 10

VERDICT_IDENTIQUE = "identique au rapport"
VERDICT_TOLERANCE = "dans la tolérance"
VERDICT_ECART = "ECART"


def comparer_au_publie(y_vrai, y_predit, publie):
    """
    Recalcule le RMSE et le score NASA et donne le verdict face aux chiffres publies.

    Parameters
    ----------
    y_vrai : array-like
        Les RUL vraies au dernier cycle de chaque moteur.
    y_predit : array-like
        Les RUL predites par le modele.
    publie : dict
        Les chiffres publies : "rmse", "score_nasa", "tolerance_rmse", "tolerance_nasa" (ecarts absolus admis ; 0 si
        aucune tolerance n'est definie).

    Returns
    -------
    dict
        "rmse", "score_nasa" (recalcules), "ecart_rmse", "ecart_nasa" (recalcule - publie) et "verdict" : « identique
        au rapport » (egal a la valeur publiee une fois arrondi comme dans le rapport), « dans la tolérance »
        (ecarts dans la tolerance de l'ADR-0009) ou « ECART ».
    """
    resultat = {}
    resultat["rmse"] = float(rmse(y_vrai, y_predit))
    resultat["score_nasa"] = float(score_nasa(y_vrai, y_predit))
    resultat["ecart_rmse"] = resultat["rmse"] - publie["rmse"]
    resultat["ecart_nasa"] = resultat["score_nasa"] - publie["score_nasa"]

    # arrondis du rapport : 2 decimales pour le RMSE, 1 pour le score NASA
    meme_rmse = bool(round(resultat["rmse"], 2) == publie["rmse"])
    meme_nasa = bool(round(resultat["score_nasa"], 1) == publie["score_nasa"])
    dans_tolerance = bool(abs(resultat["ecart_rmse"]) <= publie["tolerance_rmse"] and abs(resultat["ecart_nasa"]) <= publie["tolerance_nasa"])
    if meme_rmse and meme_nasa:
        resultat["verdict"] = VERDICT_IDENTIQUE
    elif dans_tolerance:
        resultat["verdict"] = VERDICT_TOLERANCE
    else:
        resultat["verdict"] = VERDICT_ECART
    return resultat


def predire_derniers_cycles(inference, sous_jeu, modeles):
    """
    Predit chaque moteur de test au dernier cycle observe, avec le code de l'inference en direct.

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    sous_jeu : str
        "FD001" a "FD004".
    modeles : list de str
        Les modeles a faire predire.

    Returns
    -------
    tuple (list de int, list de float, dict)
        Les numeros de moteurs, leurs RUL vraies au dernier cycle, et pour chaque modele la liste de ses predictions.
    """
    moteurs = inf.lister_moteurs_test(sous_jeu)
    vraies = []
    predites = {}
    for modele in modeles:
        predites[modele] = []
    for moteur in moteurs:
        donnees = inf.mesures_moteur_test(sous_jeu, moteur)
        vraies.append(donnees["rul_finale"])
        prediction = inf.predire_au_cycle(inference, donnees["mesures"], donnees["nb_cycles"], modeles=modeles)
        for modele in modeles:
            predites[modele].append(prediction["predictions"][modele])
    return moteurs, vraies, predites


def mesurer_latence(inference, sous_jeu, modeles):
    """
    Mesure la latence de 100 predictions (meme protocole que scripts/mesurer_performances.py) pour chaque modele.

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    sous_jeu : str
        "FD001" a "FD004".
    modeles : list de str
        Les modeles mesures.

    Returns
    -------
    dict
        modele -> {"nb", "mediane", "p95", "max"} (ms, preparation + modele).
    """
    appels, mesures_par_moteur = mesures.planifier_appels(sous_jeu, NB_MOTEURS_LATENCE, NB_CYCLES_LATENCE)
    latences = {}
    for modele in modeles:
        latences[modele] = []
    for appel in appels:
        prediction = inf.predire_au_cycle(inference, mesures_par_moteur[appel[0]], appel[1], modeles=modeles)
        for modele in modeles:
            latences[modele].append(prediction["temps_preparation_ms"] + prediction["temps_ms"][modele])
    resumes = {}
    for modele in modeles:
        resumes[modele] = mesures.resumer_valeurs(latences[modele])
    return resumes


def lire_derniere_archive():
    """
    Lit la mesure de performance la plus recente archivee dans docs/resultats/mesures/.

    Returns
    -------
    dict ou None
        Le contenu du JSON archive, ou None s'il n'y en a pas.
    """
    fichiers = sorted(glob.glob(os.path.join(mesures.DOSSIER_MESURES, "performances_*.json")))
    if len(fichiers) == 0:
        return None
    with open(fichiers[-1], "r", encoding="utf-8") as fichier:
        return json.load(fichier)


def afficher_ligne(texte=""):
    """
    Affiche une ligne et vide aussitot la sortie (lisible en direct sur un ecran projete).

    Parameters
    ----------
    texte : str, optionnel
        La ligne a afficher.
    """
    print(texte, flush=True)


def main(argv=None):
    """
    Rejoue la verification de FD001 (ou d'un autre sous-jeu) et affiche un verdict par ligne et la duree totale.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Les arguments de la ligne de commande (None : ceux du processus).

    Returns
    -------
    int
        0 si aucune ligne n'est en ECART, 1 sinon (ou si un modele est introuvable).
    """
    analyseur = argparse.ArgumentParser(description="Rejoue les chiffres publies devant le jury.")
    analyseur.add_argument("--sous-jeu", choices=mesures.SOUS_JEUX, default="FD001", help="sous-jeu rejoue (defaut : FD001)")
    analyseur.add_argument("--moteur", type=int, default=None, help="numero d'un moteur de test dont on montre les predictions")
    arguments = analyseur.parse_args(argv)
    sous_jeu = arguments.sous_jeu
    debut_total = DEBUT_PROCESSUS
    nb_ecarts = 0

    afficher_ligne("=" * 78)
    afficher_ligne(f"  REJEU POUR LE JURY - {sous_jeu} - {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    afficher_ligne("=" * 78)

    # 1. rechargement des modeles depuis leurs fichiers (rien n'est entraine : un fichier absent arrete le rejeu)
    afficher_ligne("\n[1/3] Rechargement des modèles depuis models/ ...")
    debut = time.perf_counter()
    inference = inf.charger_modeles(sous_jeu, modeles=MODELES_REJEU, entrainer_si_absent=False, sauvegarder=False)
    afficher_ligne(f"      terminé en {time.perf_counter() - debut:.1f} s")
    for modele in MODELES_REJEU:
        if modele not in inference["modeles"]:
            afficher_ligne(f"      ERREUR : modèle {modele} indisponible : {inference['indisponibles'].get(modele)}")
            afficher_ligne("      Fabriquer les fichiers avec : python scripts/preparer_demo.py")
            return 1

    # 2. prediction des moteurs de test au dernier cycle, puis comparaison aux chiffres publies
    afficher_ligne(f"\n[2/3] Prédiction des moteurs de test de {sous_jeu} au dernier cycle, puis RMSE et score NASA ...")
    debut = time.perf_counter()
    moteurs, vraies, predites = predire_derniers_cycles(inference, sous_jeu, MODELES_REJEU)
    afficher_ligne(f"      {len(moteurs)} moteurs prédits en {time.perf_counter() - debut:.1f} s")
    afficher_ligne("")
    afficher_ligne(f"      {'modèle':<18}{'RMSE':>8}{'publié':>8}{'écart':>8}  {'score NASA':>11}{'publié':>8}{'écart':>8}   verdict")
    for modele in MODELES_REJEU:
        if sous_jeu not in PUBLIE:
            comparaison = {}
            comparaison["rmse"] = float(rmse(vraies, predites[modele]))
            comparaison["score_nasa"] = float(score_nasa(vraies, predites[modele]))
            afficher_ligne(f"      {inf.nom_modele(modele):<18}{comparaison['rmse']:>8.2f}{'-':>8}{'-':>8}  "
                           f"{comparaison['score_nasa']:>11.1f}{'-':>8}{'-':>8}   pas de chiffre publié codé pour {sous_jeu}")
            continue
        publie = PUBLIE[sous_jeu][modele]
        comparaison = comparer_au_publie(vraies, predites[modele], publie)
        if comparaison["verdict"] == VERDICT_ECART:
            nb_ecarts = nb_ecarts + 1
        afficher_ligne(f"      {publie['nom']:<18}{comparaison['rmse']:>8.2f}{publie['rmse']:>8.2f}{comparaison['ecart_rmse']:>+8.2f}  "
                       f"{comparaison['score_nasa']:>11.1f}{publie['score_nasa']:>8.1f}{comparaison['ecart_nasa']:>+8.1f}   {comparaison['verdict']}")
    if sous_jeu in PUBLIE:
        afficher_ligne(f"      (tolérance XGBoost, ADR-0009 : RMSE {TOLERANCE_RMSE_XGBOOST_FINAL}, score NASA {TOLERANCE_NASA_XGBOOST_FINAL} ; LSTM : aucune)")

    # 3. latence de 100 predictions, comparee a l'objectif et a la derniere mesure archivee
    afficher_ligne(f"\n[3/3] Latence de {NB_MOTEURS_LATENCE * NB_CYCLES_LATENCE} prédictions (préparation + modèle) ...")
    latences = mesurer_latence(inference, sous_jeu, MODELES_REJEU)
    archive = lire_derniere_archive()
    objectif = mesures.OBJECTIF["valeur_ms"]
    afficher_ligne("")
    afficher_ligne(f"      {'modèle':<18}{'médiane':>10}{'p95':>9}{'max':>9}   {'archive médiane / p95':<32}verdict (objectif {objectif:.0f} ms au p95)")
    for modele in MODELES_REJEU:
        mesure = latences[modele]
        texte_archive = "aucune mesure archivée"
        if archive is not None and sous_jeu in archive["sous_jeux"]:
            archivee = archive["sous_jeux"][sous_jeu]["modeles"].get(modele)
            if archivee is not None:
                texte_archive = f"{archivee['mediane_ms']:.1f} / {archivee['p95_ms']:.1f} ms ({archive['date']})"
        verdict = "objectif tenu"
        if mesure["p95"] > objectif:
            verdict = VERDICT_ECART
            nb_ecarts = nb_ecarts + 1
        afficher_ligne(f"      {inf.nom_modele(modele):<18}{mesure['mediane']:>7.1f} ms{mesure['p95']:>6.1f} ms{mesure['max']:>6.1f} ms   "
                       f"{texte_archive:<32}{verdict}")

    # option : le jury choisit un moteur ; sa RUL vraie est connue (RUL_FD00X.txt), on la montre a cote des predictions
    if arguments.moteur is not None:
        afficher_ligne(f"\nMoteur {arguments.moteur} du jeu de test de {sous_jeu}")
        try:
            donnees = inf.mesures_moteur_test(sous_jeu, arguments.moteur)
        except ValueError as erreur:
            afficher_ligne(f"      {erreur}")
            return 1
        prediction = inf.predire_au_cycle(inference, donnees["mesures"], donnees["nb_cycles"], modeles=MODELES_REJEU)
        afficher_ligne(f"      dernier cycle observé : {donnees['nb_cycles']} ; RUL vraie : {donnees['rul_finale']:.0f} cycles")
        for modele in MODELES_REJEU:
            ecart = prediction["predictions"][modele] - donnees["rul_finale"]
            afficher_ligne(f"      {inf.nom_modele(modele):<18} prédit {prediction['predictions'][modele]:7.1f} cycles   (écart {ecart:+.1f})")

    afficher_ligne("")
    afficher_ligne("=" * 78)
    if nb_ecarts == 0:
        afficher_ligne(f"  Aucun écart. Durée totale (imports compris) : {time.perf_counter() - debut_total:.1f} s")
    else:
        afficher_ligne(f"  {nb_ecarts} ligne(s) en ECART. Durée totale (imports compris) : {time.perf_counter() - debut_total:.1f} s")
    afficher_ligne("=" * 78)
    if nb_ecarts == 0:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
