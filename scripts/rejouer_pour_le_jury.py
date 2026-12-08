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

Verdicts (RMSE et score NASA, ecart a la valeur publiee) :
- « identique au rapport » : la valeur recalculee, arrondie comme dans le rapport (2 decimales pour le RMSE, 1 pour le
  score NASA), est egale a la valeur publiee (cas du LSTM : 11,16 / 227,2, sur toute plateforme) ;
- « identique à la référence de cette plateforme » (XGBoost) : avec ses reglages finaux (04f), XGBoost ne donne pas les memes
  chiffres d'une plateforme a l'autre (12,73 sur la machine de Matisse, 12,78 sur un Mac arm64, 12,44 sur Linux x86_64 ;
  cause non etablie, hypothese : tirage du sous-echantillonnage dependant de la plateforme, voir
  scripts/generer_predictions_arbres.py). Le rejeu compare donc XGBoost a la reference de la plateforme courante, definie une seule fois dans
  scripts/generer_predictions_arbres.py (REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME ; ADR-0011, « Proposee »), a l'arrondi pres,
  et rappelle la reference d'origine d'une autre machine (12,73 / 223,5). La reference suppose que le modele a ete entraine
  sur la MEME plateforme que le rejeu (chaque machine fabrique ses .joblib) : un .joblib entraine sur le Mac et rejoue sous
  Linux donnerait un faux « ECART ». Le nombre de surestimes n'est pas controle ici (il l'est dans le script de generation) ;
- « plateforme non référencée » (XGBoost) : aucune reference pour cette plateforme. Le script affiche les chiffres sans
  verdict d'ecart et sans code d'erreur : rien ne prouve un bug. Le LSTM reste controle a l'identique ;
- « ECART » : un chiffre controle differe. Le script le dit, sans le maquiller, et se termine avec le code 1.

Autres sous-jeux (--sous-jeu FD002, FD003 ou FD004) : aucun chiffre n'est publie dans le code, donc AUCUN verdict face a un
rapport. Le script recalcule le RMSE et le score NASA et les compare aux « metriques_test » du fichier de predictions du contrat
(sorties/predictions/<SOUS_JEU>__<modele>.json), avec la mention « reference : fichier de predictions genere le <date> » : verdict
« identique au fichier de predictions » (a l'arrondi pres, memes tolerances que ci-dessus) ou « ECART ». Ce fichier n'est pas
une valeur publiee : il vient du meme code, sur la machine qui a prepare la demonstration (il ne note pas sa plateforme). Pour
XGBoost la regle de plateforme s'applique toujours : sur une plateforme absente de REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME, le
script affiche les chiffres sans verdict ni code d'erreur.

Latence : la mesure en direct est comparee a la derniere archive (rapport direct / archive pour la mediane et le p95, et, si
l'archive contient plusieurs series, la plage du p95 entre series). Le verdict reste celui de l'objectif de 200 ms au p95 :
ces rapports sont de l'information, ils ne declenchent jamais un ECART.

Un numero de moteur (--moteur) hors de la liste des moteurs de test du sous-jeu est refuse AVANT le rejeu des 100 moteurs.

Le jeu de test sert ici a MESURER, une fois, et a comparer ; rien n'est regle ni appris sur lui.

Utilisation, depuis la racine du depot :

    python scripts/rejouer_pour_le_jury.py                    # FD001, modeles retenus, duree < 2 minutes
    python scripts/rejouer_pour_le_jury.py --moteur 42        # le jury choisit un moteur : prediction par modele
    python scripts/rejouer_pour_le_jury.py --sous-jeu FD002   # autre sous-jeu : chiffres compares au fichier de predictions
    python scripts/rejouer_pour_le_jury.py --modeles lstm --sans-latence   # le seul modele versionne (poids de models/04h/), sans la latence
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
from src.contrat_predictions import lire_metadonnees  # noqa: E402
from src.evaluation import rmse, score_nasa  # noqa: E402

# les deux modules de scripts/ dont on reutilise les definitions (une seule definition des references et du protocole)
import mesurer_performances as mesures  # noqa: E402
from generer_predictions_arbres import (  # noqa: E402
    ATTENDU_FD001_FINAL, JEU_CANDIDAT, REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME, TOLERANCE_ARRONDI_NASA,
    TOLERANCE_ARRONDI_RMSE, plateforme_courante,
)

# chiffres PUBLIES du test officiel de FD001 (RUL brute, dernier cycle de chaque moteur) : docs/03_modelisation.md,
# docs/04_evaluation.md, tests/test_evaluation_sous_jeu.py (LSTM). XGBoost : "rmse" et "score_nasa" sont la reference D'ORIGINE
# (machine de Matisse, ADR-0009) ; "par_plateforme" porte les references par plateforme, definies une seule fois dans
# scripts/generer_predictions_arbres.py (ADR-0011, « Proposee »). Un modele sans "par_plateforme" est controle a l'identique.
PUBLIE = {}
PUBLIE["FD001"] = {}
PUBLIE["FD001"]["lstm"] = {"nom": "LSTM (5 réseaux)", "rmse": 11.16, "score_nasa": 227.2}
origine_xgboost = ATTENDU_FD001_FINAL[("xgboost_phase3", JEU_CANDIDAT)]
PUBLIE["FD001"]["xgboost_phase3"] = {"nom": "XGBoost", "rmse": origine_xgboost["rmse"], "score_nasa": origine_xgboost["score_nasa"],
                                      "par_plateforme": REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME}

# modeles rejoues (cles de src.inference) et nombre de predictions de la mesure de latence : 10 moteurs x 10 cycles
MODELES_REJEU = ["lstm", "xgboost_phase3"]
NB_MOTEURS_LATENCE = 10
NB_CYCLES_LATENCE = 10

VERDICT_IDENTIQUE = "identique au rapport"
VERDICT_PLATEFORME = "identique à la référence de cette plateforme"
VERDICT_NON_REFERENCEE = "plateforme non référencée (pas de verdict)"
VERDICT_ECART = "ECART"
VERDICT_FICHIER = "identique au fichier de prédictions"

# le modele dont les chiffres changent d'une plateforme a l'autre : sa regle de plateforme s'applique aussi hors FD001
MODELE_A_REFERENCE_PLATEFORME = "xgboost_phase3"


def comparer_au_publie(y_vrai, y_predit, publie, plateforme=None):
    """
    Recalcule le RMSE et le score NASA et donne le verdict face aux chiffres publies.

    Parameters
    ----------
    y_vrai : array-like
        Les RUL vraies au dernier cycle de chaque moteur.
    y_predit : array-like
        Les RUL predites par le modele.
    publie : dict
        Les chiffres publies : "rmse", "score_nasa" ; et pour XGBoost "par_plateforme" (references de chaque plateforme,
        cle (systeme, architecture)), qui remplace l'egalite a l'arrondi du rapport.
    plateforme : tuple (str, str), optionnel
        (systeme, architecture) ; la plateforme courante par defaut.

    Returns
    -------
    dict
        "rmse", "score_nasa" (recalcules), "ecart_rmse", "ecart_nasa" (recalcule - publie) et "verdict" : « identique
        au rapport » (egal a la valeur publiee une fois arrondi comme dans le rapport), « identique à la référence de cette
        plateforme » (a l'arrondi pres, modele a references par plateforme), « plateforme non référencée » (modele a
        references par plateforme, mais pas pour celle-ci : ni verdict ni erreur) ou « ECART ». Avec des references par
        plateforme, "plateforme" (tuple) et, si elle est referencee, "reference_plateforme" (dict) et
        "ecart_plateforme_rmse", "ecart_plateforme_nasa" s'ajoutent.
    """
    if plateforme is None:
        plateforme = plateforme_courante()
    resultat = {}
    resultat["rmse"] = float(rmse(y_vrai, y_predit))
    resultat["score_nasa"] = float(score_nasa(y_vrai, y_predit))
    resultat["ecart_rmse"] = resultat["rmse"] - publie["rmse"]
    resultat["ecart_nasa"] = resultat["score_nasa"] - publie["score_nasa"]

    if "par_plateforme" in publie:
        # XGBoost : la reference est celle de la plateforme courante, pas un chiffre unique
        resultat["plateforme"] = plateforme
        reference = publie["par_plateforme"].get(plateforme)
        if reference is None:
            resultat["verdict"] = VERDICT_NON_REFERENCEE
        else:
            resultat["reference_plateforme"] = reference
            resultat["ecart_plateforme_rmse"] = resultat["rmse"] - reference["rmse"]
            resultat["ecart_plateforme_nasa"] = resultat["score_nasa"] - reference["score_nasa"]
            dans_l_arrondi = bool(abs(resultat["ecart_plateforme_rmse"]) <= TOLERANCE_ARRONDI_RMSE
                                  and abs(resultat["ecart_plateforme_nasa"]) <= TOLERANCE_ARRONDI_NASA)
            if dans_l_arrondi:
                resultat["verdict"] = VERDICT_PLATEFORME
            else:
                resultat["verdict"] = VERDICT_ECART
        return resultat

    # arrondis du rapport : 2 decimales pour le RMSE, 1 pour le score NASA
    meme_rmse = bool(round(resultat["rmse"], 2) == publie["rmse"])
    meme_nasa = bool(round(resultat["score_nasa"], 1) == publie["score_nasa"])
    if meme_rmse and meme_nasa:
        resultat["verdict"] = VERDICT_IDENTIQUE
    else:
        resultat["verdict"] = VERDICT_ECART
    return resultat


def comparer_au_fichier(y_vrai, y_predit, metriques_test, modele, plateforme=None):
    """
    Recalcule le RMSE et le score NASA et les compare aux « metriques_test » d'un fichier de predictions du contrat.

    Utilisee pour FD002 a FD004, ou aucun chiffre n'est publie dans le code : la reference est le fichier genere par
    scripts/generer_predictions_arbres.py ou scripts/generer_predictions_reseaux.py, pas un rapport.

    Parameters
    ----------
    y_vrai : array-like
        Les RUL vraies au dernier cycle de chaque moteur.
    y_predit : array-like
        Les RUL predites par le modele rejoue.
    metriques_test : dict
        Les « metriques_test » du fichier : "rmse" et "score_nasa".
    modele : str
        La cle du modele. Pour XGBoost, la regle de plateforme s'applique : plateforme absente de
        REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME, pas de verdict.
    plateforme : tuple (str, str), optionnel
        (systeme, architecture) ; la plateforme courante par defaut.

    Returns
    -------
    dict
        "rmse", "score_nasa" (recalcules), "ecart_rmse", "ecart_nasa" (recalcule - fichier) et "verdict" :
        « identique au fichier de prédictions » (ecarts dans l'arrondi), « ECART », ou « plateforme non référencée »
        (XGBoost seulement : ni verdict d'ecart ni erreur).
    """
    if plateforme is None:
        plateforme = plateforme_courante()
    resultat = {}
    resultat["rmse"] = float(rmse(y_vrai, y_predit))
    resultat["score_nasa"] = float(score_nasa(y_vrai, y_predit))
    resultat["ecart_rmse"] = resultat["rmse"] - float(metriques_test["rmse"])
    resultat["ecart_nasa"] = resultat["score_nasa"] - float(metriques_test["score_nasa"])
    resultat["plateforme"] = plateforme

    # regle de plateforme de XGBoost : sans reference pour cette plateforme, on ne peut pas dire si un ecart est une regression
    if modele == MODELE_A_REFERENCE_PLATEFORME and plateforme not in REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME:
        resultat["verdict"] = VERDICT_NON_REFERENCEE
        return resultat

    dans_l_arrondi = bool(abs(resultat["ecart_rmse"]) <= TOLERANCE_ARRONDI_RMSE and abs(resultat["ecart_nasa"]) <= TOLERANCE_ARRONDI_NASA)
    if dans_l_arrondi:
        resultat["verdict"] = VERDICT_FICHIER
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


def archivee_du_modele(archive, sous_jeu, modele):
    """
    Extrait d'une archive de performances la ligne d'un (sous-jeu, modele), ou None si elle n'y est pas.

    Parameters
    ----------
    archive : dict ou None
        Le contenu du JSON archive (ou None s'il n'y en a pas).
    sous_jeu : str
        "FD001" a "FD004".
    modele : str
        La cle du modele.

    Returns
    -------
    dict ou None
        Les chiffres archives du modele ("mediane_ms", "p95_ms", et "series" si l'archive en contient), ou None.
    """
    if archive is None:
        return None
    if sous_jeu not in archive["sous_jeux"]:
        return None
    return archive["sous_jeux"][sous_jeu]["modeles"].get(modele)


def texte_rapport_archive(mesure, archivee):
    """
    Phrase qui situe la latence mesuree en direct par rapport a l'archive (information, pas un verdict).

    Donne le rapport direct / archive de la mediane et du p95 ; et, si l'archive contient plusieurs series, la plage du p95
    entre series (minimum a maximum, etendue). Si l'archive n'a qu'une serie ou n'a pas de plage, le dit.

    Parameters
    ----------
    mesure : dict
        La mesure en direct ("mediane", "p95", en ms).
    archivee : dict ou None
        Les chiffres archives du meme modele (cles "mediane_ms", "p95_ms", et "series" si presente), ou None.

    Returns
    -------
    str
        La phrase a afficher.
    """
    if archivee is None:
        return "rapport direct / archive : sans objet (aucune mesure archivée pour ce modèle)"
    texte = "rapport direct / archive"
    if archivee["mediane_ms"] > 0:
        texte = texte + f" : médiane x{mesure['mediane'] / archivee['mediane_ms']:.1f}"
    if archivee["p95_ms"] > 0:
        texte = texte + f", p95 x{mesure['p95'] / archivee['p95_ms']:.1f}"
    series = archivee.get("series")
    if series is None or series["nb_series"] < 2:
        texte = texte + " ; archive sans plage entre séries (une seule série mesurée)"
    else:
        texte = texte + (f" ; plage du p95 archivé entre {series['nb_series']} séries : {series['p95_min_ms']:.1f} à "
                         f"{series['p95_max_ms']:.1f} ms (étendue {series['p95_etendue_ms']:.1f} ms)")
    return texte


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
    analyseur.add_argument("--modeles", nargs="+", choices=MODELES_REJEU, default=MODELES_REJEU,
                           help="modeles rejoues (defaut : tous ; en integration continue, seul le LSTM a ses poids versionnes)")
    analyseur.add_argument("--sans-latence", action="store_true",
                           help="saute la mesure de latence (sa reference est celle du Mac de demonstration, pas d'un autre ordinateur)")
    arguments = analyseur.parse_args(argv)
    sous_jeu = arguments.sous_jeu
    modeles_rejoues = arguments.modeles
    debut_total = DEBUT_PROCESSUS
    nb_ecarts = 0

    # un numero de moteur invalide est refuse TOUT DE SUITE, avant de recharger les modeles et de rejouer les moteurs
    if arguments.moteur is not None:
        moteurs_du_sous_jeu = inf.lister_moteurs_test(sous_jeu)
        if arguments.moteur not in moteurs_du_sous_jeu:
            afficher_ligne(f"REFUS : le moteur {arguments.moteur} n'existe pas dans le jeu de test de {sous_jeu} "
                           f"(moteurs {moteurs_du_sous_jeu[0]} à {moteurs_du_sous_jeu[-1]}). Rien n'a été rejoué.")
            return 1

    afficher_ligne("=" * 78)
    afficher_ligne(f"  REJEU POUR LE JURY - {sous_jeu} - {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    afficher_ligne("=" * 78)

    # 1. rechargement des modeles depuis leurs fichiers (rien n'est entraine : un fichier absent arrete le rejeu)
    afficher_ligne("\n[1/3] Rechargement des modèles depuis models/ ...")
    debut = time.perf_counter()
    inference = inf.charger_modeles(sous_jeu, modeles=modeles_rejoues, entrainer_si_absent=False, sauvegarder=False)
    afficher_ligne(f"      terminé en {time.perf_counter() - debut:.1f} s")
    for modele in modeles_rejoues:
        if modele not in inference["modeles"]:
            afficher_ligne(f"      ERREUR : modèle {modele} indisponible : {inference['indisponibles'].get(modele)}")
            afficher_ligne("      Fabriquer les fichiers avec : python scripts/preparer_demo.py")
            return 1

    # 2. prediction des moteurs de test au dernier cycle, puis comparaison aux chiffres publies
    afficher_ligne(f"\n[2/3] Prédiction des moteurs de test de {sous_jeu} au dernier cycle, puis RMSE et score NASA ...")
    debut = time.perf_counter()
    moteurs, vraies, predites = predire_derniers_cycles(inference, sous_jeu, modeles_rejoues)
    afficher_ligne(f"      {len(moteurs)} moteurs prédits en {time.perf_counter() - debut:.1f} s")
    afficher_ligne("")
    afficher_ligne(f"      {'modèle':<18}{'RMSE':>8}{'publié':>8}{'écart':>8}  {'score NASA':>11}{'publié':>8}{'écart':>8}   verdict")
    comparaisons = {}
    comparaisons_fichier = {}
    nb_sans_verdict = 0  # lignes sans verdict (fichier de predictions illisible, plateforme non referencee) : dites au bilan
    for modele in modeles_rejoues:
        if sous_jeu not in PUBLIE:
            # aucun chiffre publie dans le code pour ce sous-jeu : on compare au fichier de predictions du contrat
            try:
                meta = lire_metadonnees(sous_jeu, modele)
            except (FileNotFoundError, ValueError) as erreur:
                nb_sans_verdict = nb_sans_verdict + 1
                afficher_ligne(f"      {inf.nom_modele(modele):<18}{float(rmse(vraies, predites[modele])):>8.2f}"
                               f"{'-':>8}{'-':>8}  {float(score_nasa(vraies, predites[modele])):>11.1f}{'-':>8}{'-':>8}   "
                               f"aucun fichier de prédictions lisible ({erreur.__class__.__name__}), pas de verdict")
                continue
            metriques_fichier = meta["metriques_test"]
            comparaison = comparer_au_fichier(vraies, predites[modele], metriques_fichier, modele)
            comparaison["date_fichier"] = meta.get("date", "date inconnue")
            comparaisons_fichier[modele] = comparaison
            if comparaison["verdict"] == VERDICT_ECART:
                nb_ecarts = nb_ecarts + 1
            afficher_ligne(f"      {inf.nom_modele(modele):<18}{comparaison['rmse']:>8.2f}{float(metriques_fichier['rmse']):>8.2f}"
                           f"{comparaison['ecart_rmse']:>+8.2f}  {comparaison['score_nasa']:>11.1f}"
                           f"{float(metriques_fichier['score_nasa']):>8.1f}{comparaison['ecart_nasa']:>+8.1f}   {comparaison['verdict']}")
            continue
        publie = PUBLIE[sous_jeu][modele]
        comparaison = comparer_au_publie(vraies, predites[modele], publie)
        comparaisons[modele] = comparaison
        if comparaison["verdict"] == VERDICT_ECART:
            nb_ecarts = nb_ecarts + 1
        afficher_ligne(f"      {publie['nom']:<18}{comparaison['rmse']:>8.2f}{publie['rmse']:>8.2f}{comparaison['ecart_rmse']:>+8.2f}  "
                       f"{comparaison['score_nasa']:>11.1f}{publie['score_nasa']:>8.1f}{comparaison['ecart_nasa']:>+8.1f}   {comparaison['verdict']}")
    if sous_jeu not in PUBLIE:
        # la colonne « publié » ci-dessus porte ici les metriques_test du fichier de predictions : on le dit, avec sa date
        for modele in comparaisons_fichier:
            comparaison = comparaisons_fichier[modele]
            afficher_ligne(f"      {inf.nom_modele(modele)} : référence : fichier de prédictions généré le {comparaison['date_fichier']} "
                           f"(sorties/predictions/{sous_jeu}__{modele}.json, colonne « publié » ci-dessus ; aucun chiffre publié "
                           f"dans le code pour {sous_jeu}).")
            if comparaison["verdict"] == VERDICT_NON_REFERENCEE:
                nb_sans_verdict = nb_sans_verdict + 1
                nom_plateforme = f"{comparaison['plateforme'][0]}/{comparaison['plateforme'][1]}"
                afficher_ligne(f"      {inf.nom_modele(modele)} : plateforme {nom_plateforme} non référencée : chiffres affichés sans "
                               f"verdict ni erreur (règle de plateforme de XGBoost, ADR-0011).")
    if sous_jeu in PUBLIE:
        for modele in modeles_rejoues:
            if "par_plateforme" not in PUBLIE[sous_jeu][modele]:
                continue
            # XGBoost : la reference de cette plateforme, et la reference d'origine d'une autre machine (colonne « publié »)
            nom_plateforme = f"{plateforme_courante()[0]}/{plateforme_courante()[1]}"
            comparaison = comparaisons[modele]
            publie = PUBLIE[sous_jeu][modele]
            if "reference_plateforme" in comparaison:
                reference = comparaison["reference_plateforme"]
                afficher_ligne(f"      {publie['nom']} : référence de cette plateforme ({nom_plateforme}) {reference['rmse']:.2f} / "
                               f"{reference['score_nasa']:.1f}, écart {comparaison['ecart_plateforme_rmse']:+.4f} / {comparaison['ecart_plateforme_nasa']:+.2f} "
                               f"(tolérance d'arrondi {TOLERANCE_ARRONDI_RMSE} / {TOLERANCE_ARRONDI_NASA}).")
            else:
                afficher_ligne(f"      {publie['nom']} : plateforme {nom_plateforme} non référencée, aucun contrôle de régression possible ici "
                               f"(ni erreur, ni verdict d'écart). Pour la référencer : REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME dans "
                               f"scripts/generer_predictions_arbres.py et ADR-0011.")
            afficher_ligne(f"      {publie['nom']} : référence d'origine d'une autre machine (colonne « publié ») {publie['rmse']:.2f} / "
                           f"{publie['score_nasa']:.1f}.")

    # 3. latence de 100 predictions, comparee a l'objectif et a la derniere mesure archivee
    if arguments.sans_latence:
        afficher_ligne("\n[3/3] Latence : non mesurée (option --sans-latence).")
    else:
        afficher_ligne(f"\n[3/3] Latence de {NB_MOTEURS_LATENCE * NB_CYCLES_LATENCE} prédictions (préparation + modèle) ...")
        latences = mesurer_latence(inference, sous_jeu, modeles_rejoues)
        archive = lire_derniere_archive()
        objectif = mesures.OBJECTIF["valeur_ms"]
        afficher_ligne("")
        afficher_ligne(f"      {'modèle':<18}{'médiane':>10}{'p95':>9}{'max':>9}   {'archive médiane / p95':<32}verdict (objectif {objectif:.0f} ms au p95)")
        for modele in modeles_rejoues:
            mesure = latences[modele]
            texte_archive = "aucune mesure archivée"
            archivee = archivee_du_modele(archive, sous_jeu, modele)  # recherche faite une seule fois
            if archivee is not None:
                texte_archive = f"{archivee['mediane_ms']:.1f} / {archivee['p95_ms']:.1f} ms ({archive['date']})"
            verdict = "objectif tenu"
            if mesure["p95"] > objectif:
                verdict = VERDICT_ECART
                nb_ecarts = nb_ecarts + 1
            afficher_ligne(f"      {inf.nom_modele(modele):<18}{mesure['mediane']:>7.1f} ms{mesure['p95']:>6.1f} ms{mesure['max']:>6.1f} ms   "
                           f"{texte_archive:<32}{verdict}")
            # information, jamais un verdict : rapport direct / archive et plage entre series de l'archive
            afficher_ligne(f"      {'':<18}{texte_rapport_archive(mesure, archivee)}")

    # option : le jury choisit un moteur ; sa RUL vraie est connue (RUL_FD00X.txt), on la montre a cote des predictions
    if arguments.moteur is not None:
        afficher_ligne(f"\nMoteur {arguments.moteur} du jeu de test de {sous_jeu}")
        try:
            donnees = inf.mesures_moteur_test(sous_jeu, arguments.moteur)
        except ValueError as erreur:
            afficher_ligne(f"      {erreur}")
            return 1
        prediction = inf.predire_au_cycle(inference, donnees["mesures"], donnees["nb_cycles"], modeles=modeles_rejoues)
        afficher_ligne(f"      dernier cycle observé : {donnees['nb_cycles']} ; RUL vraie : {donnees['rul_finale']:.0f} cycles")
        for modele in modeles_rejoues:
            ecart = prediction["predictions"][modele] - donnees["rul_finale"]
            afficher_ligne(f"      {inf.nom_modele(modele):<18} prédit {prediction['predictions'][modele]:7.1f} cycles   (écart {ecart:+.1f})")

    afficher_ligne("")
    afficher_ligne("=" * 78)
    if nb_ecarts == 0:
        mention_sans_verdict = ""
        if nb_sans_verdict > 0:
            mention_sans_verdict = f" ; {nb_sans_verdict} ligne(s) sans verdict (référence absente ou non lisible)"
        afficher_ligne(f"  Aucun écart{mention_sans_verdict}. Durée totale (imports compris) : {time.perf_counter() - debut_total:.1f} s")
    else:
        afficher_ligne(f"  {nb_ecarts} ligne(s) en ECART. Durée totale (imports compris) : {time.perf_counter() - debut_total:.1f} s")
    afficher_ligne("=" * 78)
    if nb_ecarts == 0:
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
