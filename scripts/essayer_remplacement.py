"""
Essai REEL de remplacement d'un composant : le XGBoost de la demonstration est remplace par LightGBM, sous la meme cle.

Pourquoi ce script ? Le critere C08 de la grille demande que l'equipe ait « demontre l'impact d'un remplacement ». Un
composant ajoute a cote d'un autre ne montre pas ce que coute un remplacement. Ici, on remplace vraiment, puis on mesure.

Ce que fait le script (tout se passe dans une COPIE du depot, jamais dans le depot lui-meme) :

0. copie le depot (fichiers suivis par git, non suivis non ignores, plus les dossiers models/ et sorties/ qui ne sont pas
   versionnes) dans un dossier temporaire ;
1. rejoue la suite de tests sur la copie INTACTE (reference : sans elle, on ne saurait pas quels echecs viennent du
   remplacement) ; option --sans-base pour la sauter ;
2. fait le remplacement le plus court possible : dans scripts/generer_predictions_arbres.py, la cle "xgboost_phase3" pointe
   vers la configuration LightGBM (reglages de base, puis reglages finaux) au lieu de la configuration XGBoost ;
3. rejoue dans la copie : l'entrainement des arbres de FD001 (scripts/generer_predictions_arbres.py --sous-jeux FD001),
   l'inference en direct sur les 100 moteurs de test de FD001 (avec le journal, l'intervalle, l'explication et le contrat
   de predictions), la page « Tester un moteur » sans serveur (AppTest), scripts/rejouer_pour_le_jury.py, puis la suite
   de tests complete ;
4. ecrit un rapport : README.md (genere) et resultats.json (diff, durees, tests echoues avec leur message court, commit
   d'origine, plateforme).

Le script ne conclut pas a la place de l'equipe : il dit ce qui a ete mesure, ce qui casse et ce que cela a coute. Il ne
modifie jamais le depot ; il verifie en fin d'essai que le fichier vise, models/ et sorties/ du depot n'ont pas change.

Les durees sont celles d'UNE execution sur la machine du moment : elles ne sont pas une reference.

Utilisation, depuis la racine du depot :

    python scripts/essayer_remplacement.py                          # rapport dans docs/resultats/remplacement/
    python scripts/essayer_remplacement.py --sortie /tmp/essai      # un autre dossier pour le rapport
    python scripts/essayer_remplacement.py --sans-base              # saute la suite de tests de reference
    python scripts/essayer_remplacement.py --garder-copie           # garde la copie pour l'examiner
"""

import argparse
import datetime
import difflib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ElementTree

# racine du depot = dossier parent de scripts/
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)

# dossier du rapport par defaut (archive versionnee, regeneree apres commit par la session principale)
DOSSIER_RAPPORT_DEFAUT = os.path.join(RACINE_DEPOT, "docs", "resultats", "remplacement")

# dossiers non versionnes que la copie doit contenir pour que l'essai se rejoue comme sur la machine de la demonstration
DOSSIERS_NON_VERSIONNES = ["models", "sorties"]

# le remplacement : (fichier, ligne d'origine, ligne de remplacement). Chaque ligne d'origine doit exister EXACTEMENT une fois.
# Les noms LightGBM sont deja importes par ce fichier (CONFIG_LIGHTGBM_BASE et CONFIG_LIGHTGBM_FINAL).
FICHIER_CIBLE = "scripts/generer_predictions_arbres.py"
REMPLACEMENT = [
    (FICHIER_CIBLE, '    "xgboost_phase3": CONFIG_PHASE3,\n', '    "xgboost_phase3": CONFIG_LIGHTGBM_BASE,\n'),
    (FICHIER_CIBLE, '    "xgboost_phase3": CONFIG_XGBOOST_FINAL,\n', '    "xgboost_phase3": CONFIG_LIGHTGBM_FINAL,\n'),
]

# les deux tests de la page « Tester un moteur » (AppTest, sans serveur)
TESTS_PAGE = [
    "tests/test_application.py::test_page_s_ouvre_sans_exception",
    "tests/test_application.py::test_un_moteur_de_fd001_se_predit",
]

# delai maximal d'une etape, en secondes (la machine peut etre chargee)
DELAI_ETAPE_DEFAUT = 2400

# nombre de lignes de la fin de sortie gardees dans le rapport, et largeur maximale d'une ligne
NB_LIGNES_FIN_SORTIE = 25
LARGEUR_MAX_LIGNE = 300

# Constantes et fichiers FIGES sous la cle xgboost_phase3 (lus dans le code, pas devines) : (fichier, repere cherche dans le
# fichier, ce que c'est). Le script verifie que le repere existe encore dans la copie ; il ne mesure pas le cout d'une mise a jour.
BARRIERES = [
    ("scripts/generer_predictions_arbres.py", "ATTENDU_FD001",
     "chiffres de test publies de XGBoost (jeux « base » 19.70 / 852.9 / 9 et « ecart_initial_20 » 13.10 / 237.0 / 2), controles par "
     "egalite stricte dans controler_reproduction : c'est ce controle qui arrete l'entrainement"),
    ("scripts/generer_predictions_arbres.py", "ATTENDU_FD001_FINAL",
     "chiffres finaux de XGBoost (12.73 / 223.5 / 2), rappeles dans les messages du controle"),
    ("scripts/generer_predictions_arbres.py", "REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME",
     "references par plateforme de XGBoost final (Darwin arm64 et Linux x86_64) : le controle de reproduction et le rejeu du jury les lisent"),
    ("scripts/rejouer_pour_le_jury.py", "PUBLIE",
     "chiffres publies repris par le rejeu pour le jury et par test_mesures"),
    ("src/contrat_predictions.py", "MODELES_CONNUS",
     "nom affiche de la cle xgboost_phase3 (« XGBoost ») : inchange par l'essai, donc affiche pour un modele LightGBM"),
    ("docs/resultats/intervalles/intervalles_FD001.json", "xgboost_phase3",
     "demi-largeurs d'intervalle calibrees sur les residus de l'ancien XGBoost, lues par la cle"),
]

# Ce que chaque test echoue compare, et la cause, lues dans le code du test (tests/) puis croisees avec le fait mesure
# (fichiers precalcules non reecrits, estimateur charge). Liste de (debut de l'identifiant du test, sous-jeu fixe ou None si
# il est dans le nom du test, ce que le test compare, nature de la cause). Un echec absent de cette liste reste « non classe ».
CAUSES_CONNUES = [
    ("tests.test_anti_triche::test_cycles_futurs_sans_effet", "FD001",
     "la prediction en direct du moteur 1 de FD001 au fichier precalcule (tolerance 1e-4), apres avoir verifie que saboter les vols futurs ne change rien",
     "fichier"),
    ("tests.test_anti_triche::test_direct_egal_precalcule", None,
     "la prediction en direct d'un moteur au fichier precalcule du sous-jeu (tolerance 1e-4)",
     "fichier"),
    ("tests.test_evaluation_sous_jeu::test_verifier_moteur_egal_fichiers_demo", None,
     "le recalcul depuis les donnees brutes de trois moteurs aux fichiers de la demonstration du sous-jeu",
     "fichier"),
    ("tests.test_evaluation_sous_jeu::test_modele_sans_reseau_s_execute", "FD003",
     "la prediction recalculee par le notebook de resultats FD003 au fichier de la demonstration (assertion du notebook)",
     "fichier"),
    ("tests.test_mesures::test_rejeu_reel_xgboost_sur_la_plateforme_courante", "FD001",
     "le rejeu reel de XGBoost FD001 a la reference figee de la plateforme (REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME, via PUBLIE)",
     "reference"),
]

# marqueur de la ligne JSON que la sonde d'inference ecrit sur sa sortie
MARQUEUR_SONDE = "SONDE_JSON:"

# Sonde d'inference, executee dans la COPIE (python -c). Elle utilise le code du depot tel quel : charger le modele,
# predire les 100 moteurs de test au dernier cycle (avec journal), lire l'intervalle, decomposer une prediction, relire
# le fichier de predictions du contrat. Chaque partie est protegee : une erreur est notee, la sonde continue.
CODE_SONDE = '''
import datetime
import json
import os
import sys
import time
sys.path.insert(0, os.getcwd())
from src import inference as inf
from src import explicabilite as expl
from src import contrat_predictions as contrat
from src import journal
from src.evaluation import rmse, score_nasa

depuis = float(sys.argv[1])
resultat = {}

def noter_erreur(cle, erreur):
    """Note une erreur dans le resultat de la sonde sans l'arreter."""
    resultat[cle] = {"ok": False, "erreur": type(erreur).__name__ + " : " + str(erreur)[:300]}

# 1. chargement du modele sous la cle xgboost_phase3
inference = None
try:
    debut = time.perf_counter()
    inference = inf.charger_modeles("FD001", ["xgboost_phase3"])
    entree = inference["modeles"].get("xgboost_phase3")
    bloc = {"ok": entree is not None, "duree_s": round(time.perf_counter() - debut, 2)}
    bloc["messages"] = inference["messages"]
    bloc["indisponibles"] = inference["indisponibles"]
    if entree is not None:
        classe = type(entree["objet"])
        bloc["classe_estimateur"] = classe.__module__ + "." + classe.__name__
        bloc["nom_affiche_par_le_projet"] = contrat.MODELES_CONNUS.get("xgboost_phase3")
        bloc["en_memoire"] = bool(entree["en_memoire"])
        bloc["description"] = entree["description"]
        bloc["nb_features"] = len(entree["feature_cols"])
    resultat["chargement"] = bloc
except Exception as erreur:
    noter_erreur("chargement", erreur)

entree = None
if inference is not None:
    entree = inference["modeles"].get("xgboost_phase3")

# 2. prediction en direct des 100 moteurs de test au dernier cycle, journal compris
premier = None
if entree is not None:
    try:
        moteurs = inf.lister_moteurs_test("FD001")
        vraies = []
        predites = []
        nb_non_finies = 0
        nb_intervalles = 0
        natures = {}
        messages_intervalle = {}
        debut = time.perf_counter()
        for moteur in moteurs:
            donnees = inf.mesures_moteur_test("FD001", moteur)
            if premier is None:
                premier = donnees
            prediction = inf.predire_au_cycle(inference, donnees["mesures"], donnees["nb_cycles"],
                                              modeles=["xgboost_phase3"], moteur=moteur)
            valeur = prediction["predictions"]["xgboost_phase3"]
            vraies.append(donnees["rul_finale"])
            predites.append(valeur)
            if valeur != valeur or valeur in (float("inf"), float("-inf")):
                nb_non_finies = nb_non_finies + 1
            if "xgboost_phase3" in prediction["intervalles"]:
                nb_intervalles = nb_intervalles + 1
                nature = prediction["intervalles"]["xgboost_phase3"]["nature"]
                natures[nature] = natures.get(nature, 0) + 1
            if prediction["message_intervalle"] != "":
                messages_intervalle[prediction["message_intervalle"]] = 1
        resultat["direct"] = {
            "ok": True, "nb_moteurs": len(moteurs), "duree_s": round(time.perf_counter() - debut, 2),
            "rmse": round(float(rmse(vraies, predites)), 4), "score_nasa": round(float(score_nasa(vraies, predites)), 2),
            "nb_non_finies": nb_non_finies, "nb_intervalles": nb_intervalles, "natures_intervalle": natures,
            "messages_intervalle": list(messages_intervalle.keys()),
        }
    except Exception as erreur:
        noter_erreur("direct", erreur)
else:
    resultat["direct"] = {"ok": False, "erreur": "modele indisponible, rien n'a ete predit"}

# 2 bis. intervalle : d'ou viennent les demi-largeurs ? Elles sont lues dans le fichier versionne de calibration, par cle de
# modele. L'essai ne relance pas scripts/calibrer_intervalles.py : elles restent celles de l'ancien modele de la cle.
try:
    calibration, message = inf.lire_calibration_intervalles("FD001")
    if calibration is None:
        resultat["intervalle"] = {"ok": False, "etat": "pas de fichier de calibration : " + message}
    else:
        chemin_calibration = inf.chemin_calibration_intervalles("FD001")
        modifie_calibration = os.path.getmtime(chemin_calibration)
        recalcule = bool(modifie_calibration >= depuis)
        bloc = {"ok": recalcule, "fichier_recalcule_par_l_essai": recalcule}
        bloc["date_calibration"] = calibration.get("date")
        bloc["commit_calibration"] = calibration.get("commit")
        bloc["demi_largeurs_de_la_cle"] = calibration["modeles"].get("xgboost_phase3", {}).get("demi_largeurs")
        bloc["demi_largeurs_lightgbm"] = calibration["modeles"].get("lightgbm", {}).get("demi_largeurs")
        if not recalcule:
            bloc["etat"] = ("present, mais demi-largeurs calibrees pour l'ancien modele de la cle (fichier non recalcule : "
                            "scripts/calibrer_intervalles.py n'est pas relance par l'essai)")
        resultat["intervalle"] = bloc
except Exception as erreur:
    noter_erreur("intervalle", erreur)

# 3. journal : nombre d'evenements de prediction ecrits par les appels ci-dessus
try:
    chemin = journal.chemin_evenements()
    nb = 0
    if os.path.exists(chemin):
        with open(chemin, "r", encoding="utf-8") as fichier:
            for ligne in fichier:
                if '"prediction"' in ligne:
                    nb = nb + 1
    resultat["journal"] = {"ok": nb > 0, "nb_evenements_prediction": nb}
except Exception as erreur:
    noter_erreur("journal", erreur)

# 4. explication d'une prediction (contributions des variables)
if entree is not None and premier is not None:
    try:
        decomposition = expl.decomposer_prediction(inference, "xgboost_phase3", premier["mesures"], premier["nb_cycles"])
        bloc = {"ok": bool(decomposition["disponible"])}
        if decomposition["disponible"]:
            bloc["nb_variables"] = len(decomposition["contributions"])
            bloc["ecart_additivite"] = float(decomposition["ecart_additivite"])
        else:
            bloc["message"] = decomposition["message"]
        resultat["explication"] = bloc
    except Exception as erreur:
        noter_erreur("explication", erreur)

# 5. contrat de predictions : le fichier FD001 de ce modele relu et controle
try:
    meta = contrat.lire_metadonnees("FD001", "xgboost_phase3")
    tableau, _ = contrat.lire_predictions("FD001", "xgboost_phase3")
    contrat.verifier_coherence(tableau, meta)
    chemin_csv = contrat.chemin_predictions("FD001", "xgboost_phase3")
    modifie = os.path.getmtime(chemin_csv)
    reecrit = bool(modifie >= depuis)
    resultat["contrat"] = {
        "ok": reecrit, "lecture_et_coherence_sans_erreur": True, "nb_lignes": int(len(tableau)),
        "nom_affiche": meta["nom_affiche"], "source": meta["source"],
        "rmse_test_du_fichier": meta["metriques_test"]["rmse"],
        "fichier_reecrit_par_l_essai": reecrit,
        "date_du_fichier": datetime.datetime.fromtimestamp(modifie).isoformat(timespec="seconds"),
    }
    if not reecrit:
        resultat["contrat"]["etat"] = ("fichier lu sans erreur, mais c'est celui de l'ancien modele (non reecrit par l'essai) : "
                                       "contrat non eprouve sur le remplacant")
except Exception as erreur:
    noter_erreur("contrat", erreur)

print("SONDE_JSON:" + json.dumps(resultat))
'''


# ---------------------------------------------------------------------------------------------------
# Outils generiques
# ---------------------------------------------------------------------------------------------------

def raccourcir(texte, largeur=LARGEUR_MAX_LIGNE):
    """
    Ramene un texte a une seule ligne de largeur limitee (pour un message d'echec de test).

    Parameters
    ----------
    texte : str
        Le texte d'origine (peut contenir des retours a la ligne).
    largeur : int, optionnel
        Nombre maximal de caracteres gardes.

    Returns
    -------
    str
        Le texte sur une ligne, termine par trois points s'il a ete coupe.
    """
    une_ligne = " ".join(str(texte).split())  # espaces et retours a la ligne ramenes a un seul espace
    if len(une_ligne) > largeur:
        return une_ligne[:largeur] + "..."
    return une_ligne


def fin_de_sortie(sortie, nb_lignes=NB_LIGNES_FIN_SORTIE):
    """
    Garde les dernieres lignes d'une sortie de commande, chacune raccourcie.

    Parameters
    ----------
    sortie : str
        La sortie complete (stdout et stderr melanges).
    nb_lignes : int, optionnel
        Nombre de lignes gardees.

    Returns
    -------
    list de str
        Les dernieres lignes non vides.
    """
    lignes = []
    for ligne in sortie.splitlines():
        if ligne.strip() != "":
            lignes.append(raccourcir(ligne))
    return lignes[-nb_lignes:]


def executer(commande, dossier, environnement, delai_s):
    """
    Lance une commande dans un dossier, avec un delai maximal, et releve son code de retour, sa duree et sa sortie.

    Parameters
    ----------
    commande : list de str
        La commande et ses arguments.
    dossier : str
        Dossier de travail (la copie du depot).
    environnement : dict
        Variables d'environnement.
    delai_s : float
        Delai maximal en secondes.

    Returns
    -------
    dict
        "commande" (texte), "code" (int, None si le delai est depasse), "delai_depasse" (bool), "duree_s" (float) et
        "sortie" (texte complet, non ecrit tel quel dans le rapport).
    """
    debut = time.perf_counter()
    delai_depasse = False
    code = None
    sortie = ""
    try:
        fini = subprocess.run(commande, cwd=dossier, env=environnement, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=delai_s)
        code = fini.returncode
        sortie = fini.stdout
    except subprocess.TimeoutExpired as erreur:
        delai_depasse = True
        sortie = erreur.stdout
        if sortie is None:
            sortie = ""
        if isinstance(sortie, bytes):
            sortie = sortie.decode("utf-8", errors="replace")
    resultat = {}
    resultat["commande"] = " ".join(commande)
    resultat["code"] = code
    resultat["delai_depasse"] = delai_depasse
    resultat["duree_s"] = round(time.perf_counter() - debut, 2)
    resultat["sortie"] = sortie
    return resultat


def photographier(dossier):
    """
    Releve la date de modification de chaque fichier d'un dossier (pour savoir ce qu'une etape a reecrit).

    Parameters
    ----------
    dossier : str
        Le dossier a parcourir (models/ ou sorties/predictions de la copie).

    Returns
    -------
    dict
        Chemin relatif -> date de modification (secondes depuis 1970).
    """
    photo = {}
    for racine, _, fichiers in os.walk(dossier):
        for nom in fichiers:
            chemin = os.path.join(racine, nom)
            photo[os.path.relpath(chemin, dossier)] = os.path.getmtime(chemin)
    return photo


def fichiers_reecrits(avant, apres):
    """
    Compare deux photographies : les fichiers nouveaux ou dont la date a change.

    Parameters
    ----------
    avant, apres : dict
        Les resultats de `photographier` avant et apres une etape.

    Returns
    -------
    list de str
        Les chemins relatifs reecrits, tries.
    """
    reecrits = []
    for chemin in apres:
        if chemin not in avant or apres[chemin] != avant[chemin]:
            reecrits.append(chemin)
    return sorted(reecrits)


def statut_git(dossier):
    """
    Releve `git status --porcelain` d'un depot (pour verifier que l'essai n'a rien modifie).

    Parameters
    ----------
    dossier : str
        Racine du depot.

    Returns
    -------
    list de str
        Les lignes du statut, vide si l'arbre est propre.
    """
    fini = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=dossier,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return fini.stdout.splitlines()


def empreinte_zone_surveillee():
    """
    Releve l'etat de ce que l'essai ne doit JAMAIS modifier : les fichiers vises par le remplacement, models/ et sorties/.

    Plus fiable que `git status` seul : une autre personne qui edite d'autres fichiers du depot en meme temps ne
    declenche pas de faux avertissement.

    Returns
    -------
    dict
        "fichiers_vises" (fichier -> contenu), "models" et "sorties" (chemin relatif -> date de modification).
    """
    zone = {}
    contenus = {}
    for fichier, _, _ in REMPLACEMENT:
        with open(os.path.join(RACINE_DEPOT, fichier), "r", encoding="utf-8") as lecture:
            contenus[fichier] = lecture.read()
    zone["fichiers_vises"] = contenus
    zone["models"] = photographier(os.path.join(RACINE_DEPOT, "models"))
    zone["sorties"] = photographier(os.path.join(RACINE_DEPOT, "sorties"))
    return zone


def neutraliser_chemins(texte, copie, dossier_journal=None):
    """
    Remplace dans un texte les chemins absolus de cette machine par des chemins relatifs au depot ou un nom generique.

    Un rapport versionne ne doit contenir ni le dossier personnel de la personne qui l'a genere, ni le dossier temporaire
    de la copie (qui n'existe plus une fois l'essai fini). Les remplacements vont du plus long au plus court, avec le
    chemin tel quel ET sa forme resolue (sous macOS, /var/folders est /private/var/folders).

    Parameters
    ----------
    texte : str
        Le texte a nettoyer (commande, sortie de commande, message de test).
    copie : str
        Le dossier de la copie temporaire du depot.
    dossier_journal : str ou None, optionnel
        Le dossier temporaire du journal de l'essai.

    Returns
    -------
    str
        Le texte sans chemin absolu de cette machine : « <copie temporaire du dépôt> » pour la copie, des chemins relatifs
        a la racine du depot pour le depot, « python » pour l'interpreteur, « <environnement Python> » pour son dossier.
    """
    # (chemin a remplacer, remplacement) ; le separateur final est traite a part pour obtenir des chemins relatifs
    remplacements = []
    remplacements.append((copie, "<copie temporaire du dépôt>"))
    if dossier_journal is not None:
        remplacements.append((dossier_journal, "<dossier temporaire du journal>"))
    remplacements.append((RACINE_DEPOT, "."))
    remplacements.append((sys.executable, "python"))
    remplacements.append((sys.prefix, "<environnement Python>"))
    remplacements.append((sys.base_prefix, "<Python de base>"))
    remplacements.append((tempfile.gettempdir(), "<dossier temporaire>"))
    remplacements.append((os.path.expanduser("~"), "~"))
    # chaque chemin est aussi remplace sous sa forme resolue (liens symboliques) ; un chemin vide ou d'un seul caractere
    # (HOME=/ par exemple) est ecarte : il remplacerait chaque « / » du texte
    avec_formes = []
    for chemin, nom in remplacements:
        if len(chemin) <= 1:
            continue
        avec_formes.append((chemin, nom))
        resolu = os.path.realpath(chemin)
        if resolu != chemin and len(resolu) > 1:
            avec_formes.append((resolu, nom))
    avec_formes.sort(key=lambda couple: len(couple[0]), reverse=True)
    resultat = texte
    for chemin, nom in avec_formes:
        # un chemin n'est remplace que s'il est un chemin entier : pas colle a la fin d'un mot ou d'un autre chemin
        # (« sorties/tmp/x » n'est pas « /tmp/x »), et suivi d'un separateur, d'une marque de ponctuation ou de la fin
        debut_chemin = r"(?<![\w.~-])" + re.escape(chemin)
        fin_chemin = r"(?=[/\s\"'`:),;\]]|$)"
        if nom == ".":
            # le depot : « <racine>/src/x.py » devient « src/x.py », « <racine> » seul devient « . »
            resultat = re.sub(debut_chemin + "/", "", resultat)
        resultat = re.sub(debut_chemin + fin_chemin, lambda _: nom, resultat)
    return resultat


def neutraliser_rapport(valeur, copie, dossier_journal=None):
    """
    Applique `neutraliser_chemins` a toutes les chaines d'un rapport (dict, list, str), sans modifier l'original.

    Parameters
    ----------
    valeur : dict, list, str ou autre
        Le rapport, ou un de ses morceaux.
    copie : str
        Le dossier de la copie temporaire du depot.
    dossier_journal : str ou None, optionnel
        Le dossier temporaire du journal de l'essai.

    Returns
    -------
    dict, list, str ou autre
        Une copie du meme type ; les valeurs qui ne sont pas des chaines sont gardees telles quelles.
    """
    if isinstance(valeur, str):
        return neutraliser_chemins(valeur, copie, dossier_journal)
    if isinstance(valeur, dict):
        copie_dict = {}
        for cle in valeur:
            copie_dict[cle] = neutraliser_rapport(valeur[cle], copie, dossier_journal)
        return copie_dict
    if isinstance(valeur, list):
        copie_liste = []
        for element in valeur:
            copie_liste.append(neutraliser_rapport(element, copie, dossier_journal))
        return copie_liste
    return valeur


def lire_git(dossier, arguments):
    """
    Lance une commande git en lecture et renvoie sa sortie nettoyee ("" si elle echoue).

    Parameters
    ----------
    dossier : str
        Racine du depot.
    arguments : list de str
        Arguments de git.

    Returns
    -------
    str
        La sortie, sans espaces de bord.
    """
    fini = subprocess.run(["git"] + arguments, cwd=dossier, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    return fini.stdout.strip()


# ---------------------------------------------------------------------------------------------------
# Copie, remplacement, tests
# ---------------------------------------------------------------------------------------------------

def copier_depot(destination):
    """
    Copie le depot dans `destination` : fichiers suivis ou non suivis non ignores, puis models/ et sorties/.

    Parameters
    ----------
    destination : str
        Dossier de la copie (cree s'il n'existe pas).

    Returns
    -------
    dict
        "duree_s", "nb_fichiers_copies" (fichiers suivis ou non suivis non ignores) et "dossiers_non_versionnes" (nom -> copie ou absent).
    """
    debut = time.perf_counter()
    os.makedirs(destination, exist_ok=True)
    # liste des fichiers du depot (hors ignores), separes par un octet nul ; le tar de sortie les recree dans la copie
    liste = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=RACINE_DEPOT,
                           stdout=subprocess.PIPE, check=True).stdout
    lecteur = subprocess.Popen(["tar", "--null", "-cf", "-", "-T", "-"], cwd=RACINE_DEPOT, stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE)
    ecrivain = subprocess.Popen(["tar", "-xf", "-"], cwd=destination, stdin=lecteur.stdout)
    lecteur.stdout.close()
    lecteur.communicate(liste)
    ecrivain.wait()
    if lecteur.returncode != 0 or ecrivain.returncode != 0:
        raise RuntimeError("La copie du depot par tar a echoue.")

    # models/ et sorties/ ne sont pas versionnes (sorties peut etre un lien vers sorties.nosync : on copie le contenu)
    copies = {}
    for nom in DOSSIERS_NON_VERSIONNES:
        source = os.path.join(RACINE_DEPOT, nom)
        if os.path.isdir(source):
            shutil.copytree(source, os.path.join(destination, nom), symlinks=False, dirs_exist_ok=True)  # models/ contient deja les poids versionnes
            copies[nom] = "copie"
        else:
            copies[nom] = "absent"
    resultat = {}
    resultat["duree_s"] = round(time.perf_counter() - debut, 2)
    resultat["nb_fichiers_copies"] = liste.count(b"\0")
    resultat["dossiers_non_versionnes"] = copies
    return resultat


def appliquer_remplacement(copie):
    """
    Applique le remplacement dans la copie et releve le diff.

    Parameters
    ----------
    copie : str
        Racine de la copie du depot.

    Returns
    -------
    dict
        "fichiers" (liste des fichiers touches), "lignes_ajoutees", "lignes_supprimees" et "diff" (texte unifie).

    Raises
    ------
    ValueError
        Si une ligne d'origine n'existe pas exactement une fois (le code a change : mettre REMPLACEMENT a jour).
    """
    fichiers = []
    diff_total = []
    ajoutees = 0
    supprimees = 0
    for fichier, ancien, nouveau in REMPLACEMENT:
        chemin = os.path.join(copie, fichier)
        with open(chemin, "r", encoding="utf-8") as lecture:
            avant = lecture.read()
        if avant.count(ancien) != 1:
            raise ValueError(f"{fichier} : la ligne {ancien.strip()!r} apparait {avant.count(ancien)} fois (attendu : 1).")
        apres = avant.replace(ancien, nouveau)
        with open(chemin, "w", encoding="utf-8") as ecriture:
            ecriture.write(apres)
        if fichier not in fichiers:
            fichiers.append(fichier)
        lignes = difflib.unified_diff(avant.splitlines(keepends=True), apres.splitlines(keepends=True),
                                      fromfile="a/" + fichier, tofile="b/" + fichier, n=1)
        for ligne in lignes:
            diff_total.append(ligne.rstrip("\n"))
            if ligne.startswith("+") and not ligne.startswith("+++"):
                ajoutees = ajoutees + 1
            if ligne.startswith("-") and not ligne.startswith("---"):
                supprimees = supprimees + 1
    resultat = {}
    resultat["fichiers"] = fichiers
    resultat["lignes_ajoutees"] = ajoutees
    resultat["lignes_supprimees"] = supprimees
    resultat["diff"] = "\n".join(diff_total)
    return resultat


def lire_junit(chemin):
    """
    Lit un rapport JUnit de pytest : effectifs et tests echoues avec leur message court.

    Parameters
    ----------
    chemin : str
        Le fichier XML ecrit par `pytest --junitxml`.

    Returns
    -------
    dict
        "total", "passes", "echoues", "sautes", "xfail" (effectifs), "echecs" et "sautes_liste" (listes de
        {"test", "message"}). Un test xfail (echec attendu) n'est pas compte comme saute.
        Un fichier absent ou illisible donne des effectifs a None.
    """
    resultat = {"total": None, "passes": None, "echoues": None, "sautes": None, "xfail": None, "echecs": [],
                "sautes_liste": []}
    if not os.path.exists(chemin):
        return resultat
    try:
        racine = ElementTree.parse(chemin).getroot()
    except ElementTree.ParseError:
        return resultat
    total = 0
    xfail = 0
    sautes_liste = []
    echecs = []
    for cas in racine.iter("testcase"):
        total = total + 1
        nom = cas.get("classname", "") + "::" + cas.get("name", "")
        defaut = cas.find("failure")
        if defaut is None:
            defaut = cas.find("error")
        if defaut is not None:
            message = defaut.get("message", "")
            if message == "":
                message = defaut.text or ""
            echecs.append({"test": nom, "message": raccourcir(message)})
        elif cas.find("skipped") is not None:
            saut = cas.find("skipped")
            message = saut.get("message", "")
            # pytest ecrit un xfail comme un « skipped » de type pytest.xfail : on le distingue d'un vrai saut
            if saut.get("type", "") == "pytest.xfail" or message.startswith("xfail"):
                xfail = xfail + 1
            else:
                sautes_liste.append({"test": nom, "message": raccourcir(message)})
    resultat["total"] = total
    resultat["echoues"] = len(echecs)
    resultat["sautes"] = len(sautes_liste)
    resultat["xfail"] = xfail
    resultat["passes"] = total - len(echecs) - len(sautes_liste) - xfail
    resultat["echecs"] = echecs
    resultat["sautes_liste"] = sautes_liste
    return resultat


def lancer_pytest(copie, cibles, nom, environnement, delai_s):
    """
    Lance pytest dans la copie et releve le resultat (JUnit) avec la duree.

    Parameters
    ----------
    copie : str
        Racine de la copie du depot.
    cibles : list de str
        Fichiers ou identifiants de tests.
    nom : str
        Nom court de l'etape (sert au nom du fichier JUnit).
    environnement : dict
        Variables d'environnement.
    delai_s : float
        Delai maximal en secondes.

    Returns
    -------
    dict
        "code", "delai_depasse", "duree_s", "commande", "fin_sortie", et les effectifs et echecs de `lire_junit`.
    """
    chemin_junit = os.path.join(copie, f"junit_{nom}.xml")
    commande = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml", chemin_junit]
    for cible in cibles:
        commande.append(cible)
    execution = executer(commande, copie, environnement, delai_s)
    resultat = lire_junit(chemin_junit)
    resultat["code"] = execution["code"]
    resultat["delai_depasse"] = execution["delai_depasse"]
    resultat["duree_s"] = execution["duree_s"]
    resultat["commande"] = execution["commande"]
    resultat["fin_sortie"] = fin_de_sortie(execution["sortie"], 8)
    return resultat


def lancer_commande(copie, commande, environnement, delai_s, dossiers_suivis):
    """
    Lance une commande dans la copie et releve aussi les fichiers de models/ et de sorties/predictions qu'elle a reecrits.

    Parameters
    ----------
    copie : str
        Racine de la copie du depot.
    commande : list de str
        La commande.
    environnement : dict
        Variables d'environnement.
    delai_s : float
        Delai maximal en secondes.
    dossiers_suivis : list de str
        Dossiers (relatifs a la copie) dont on releve les fichiers reecrits.

    Returns
    -------
    dict
        Le resultat de `executer` sans la sortie complete, plus "fin_sortie" et "fichiers_reecrits".
    """
    avant = {}
    for dossier in dossiers_suivis:
        avant[dossier] = photographier(os.path.join(copie, dossier))
    execution = executer(commande, copie, environnement, delai_s)
    reecrits = []
    for dossier in dossiers_suivis:
        apres = photographier(os.path.join(copie, dossier))
        for chemin in fichiers_reecrits(avant[dossier], apres):
            reecrits.append(dossier + "/" + chemin)
    execution["fin_sortie"] = fin_de_sortie(execution["sortie"])
    execution["fichiers_reecrits"] = reecrits
    execution["sortie_complete_lignes"] = len(execution["sortie"].splitlines())
    execution.pop("sortie")  # la sortie complete n'est pas gardee : seule sa fin va dans le rapport
    return execution


def lancer_sonde(copie, environnement, delai_s, depuis):
    """
    Execute la sonde d'inference dans la copie et en lit le resultat JSON.

    Parameters
    ----------
    copie : str
        Racine de la copie du depot.
    environnement : dict
        Variables d'environnement.
    delai_s : float
        Delai maximal en secondes.
    depuis : float
        Date (secondes depuis 1970) du debut de l'entrainement : sert a dire si le fichier de predictions a ete reecrit.

    Returns
    -------
    dict
        "code", "duree_s", "delai_depasse", "fin_sortie" et "sonde" (le dictionnaire de la sonde, ou None si elle n'a rien rendu).
    """
    execution = executer([sys.executable, "-c", CODE_SONDE, str(depuis)], copie, environnement, delai_s)
    sonde = None
    for ligne in execution["sortie"].splitlines():
        if ligne.startswith(MARQUEUR_SONDE):
            sonde = json.loads(ligne[len(MARQUEUR_SONDE):])
    resultat = {}
    resultat["code"] = execution["code"]
    resultat["duree_s"] = execution["duree_s"]
    resultat["delai_depasse"] = execution["delai_depasse"]
    resultat["fin_sortie"] = fin_de_sortie(execution["sortie"], 12)
    resultat["sonde"] = sonde
    return resultat


# ---------------------------------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------------------------------

def echecs_nouveaux(base, apres):
    """
    Liste les tests qui echouent apres le remplacement sans echouer sur la copie intacte.

    Parameters
    ----------
    base : dict ou None
        Le resultat de la suite de reference (None si elle n'a pas ete lancee).
    apres : dict
        Le resultat de la suite apres remplacement.

    Returns
    -------
    list de dict
        Les echecs de `apres` absents de `base` ; tous les echecs de `apres` si la reference manque.
    """
    connus = {}
    if base is not None:
        for echec in base["echecs"]:
            connus[echec["test"]] = True
    nouveaux = []
    for echec in apres["echecs"]:
        if echec["test"] not in connus:
            nouveaux.append(echec)
    return nouveaux


def sautes_nouveaux(base, apres):
    """
    Liste les tests sautes apres le remplacement sans l'avoir ete sur la copie intacte (couverture perdue).

    Parameters
    ----------
    base : dict ou None
        Le resultat de la suite de reference (None si elle n'a pas ete lancee).
    apres : dict
        Le resultat de la suite apres remplacement.

    Returns
    -------
    list de dict
        Les tests sautes de `apres` absents des tests sautes de `base` ; tous ceux de `apres` si la reference manque.
    """
    connus = {}
    if base is not None:
        for saut in base["sautes_liste"]:
            connus[saut["test"]] = True
    nouveaux = []
    for saut in apres["sautes_liste"]:
        if saut["test"] not in connus:
            nouveaux.append(saut)
    return nouveaux


def photographier_predictions_cle(copie):
    """
    Releve, pour chaque sous-jeu, les fichiers de predictions de la cle remplacee (sorties/predictions/FD00X__xgboost_phase3.*).

    Parameters
    ----------
    copie : str
        Racine de la copie du depot.

    Returns
    -------
    dict
        Sous-jeu -> {nom de fichier -> date de modification}.
    """
    photo = photographier(os.path.join(copie, "sorties", "predictions"))
    resultat = {}
    for sous_jeu in ["FD001", "FD002", "FD003", "FD004"]:
        resultat[sous_jeu] = {}
        for nom in photo:
            if nom.startswith(sous_jeu + "__xgboost_phase3."):
                resultat[sous_jeu][nom] = photo[nom]
    return resultat


def comparer_predictions_cle(avant, apres):
    """
    Dit, par sous-jeu, quels fichiers de predictions de la cle ont ete reecrits et lesquels ne l'ont pas ete.

    Parameters
    ----------
    avant, apres : dict
        Les resultats de `photographier_predictions_cle` avant le remplacement et a la fin de l'essai.

    Returns
    -------
    dict
        Sous-jeu -> {"reecrits": [...], "non_reecrits": [...]}.
    """
    resultat = {}
    for sous_jeu in apres:
        reecrits = fichiers_reecrits(avant.get(sous_jeu, {}), apres[sous_jeu])
        non_reecrits = []
        for nom in sorted(apres[sous_jeu]):
            if nom not in reecrits:
                non_reecrits.append(nom)
        resultat[sous_jeu] = {"reecrits": reecrits, "non_reecrits": non_reecrits}
    return resultat


def lire_arret_entrainement(fin_sortie):
    """
    Cherche, dans la fin de sortie de l'entrainement, l'AssertionError du controle de reproduction.

    Parameters
    ----------
    fin_sortie : list de str
        Les dernieres lignes de la sortie de l'entrainement.

    Returns
    -------
    dict ou None
        "message" (texte de l'assertion), "chiffre_fige" (texte apres « au lieu de », ou None) et "constante" (la constante
        figee qui porte ce chiffre, ou None si le script ne peut pas l'identifier). None si aucune AssertionError.
    """
    message = None
    for ligne in fin_sortie:
        if ligne.startswith("AssertionError"):
            message = ligne
    if message is None:
        return None
    resultat = {"message": message, "chiffre_fige": None, "constante": None}
    if " au lieu de " in message:
        resultat["chiffre_fige"] = message.split(" au lieu de ")[1]
    # le message commence par « FD001/xgboost_phase3/base : » : le troisieme morceau est le jeu de features controle
    debut = message.replace("AssertionError:", "").strip().split(" : ")[0]
    morceaux = debut.split("/")
    if len(morceaux) == 3 and morceaux[1] == "xgboost_phase3" and morceaux[2] == "base":
        resultat["constante"] = 'ATTENDU_FD001[("xgboost_phase3", "base")]'
    return resultat


def verifier_barrieres(copie):
    """
    Verifie que chaque repere de BARRIERES existe encore dans la copie.

    Parameters
    ----------
    copie : str
        Racine de la copie du depot.

    Returns
    -------
    list de dict
        Pour chaque barriere : "fichier", "repere", "role" et "trouve" (bool).
    """
    resultat = []
    for fichier, repere, role in BARRIERES:
        trouve = False
        chemin = os.path.join(copie, fichier)
        if os.path.exists(chemin):
            with open(chemin, "r", encoding="utf-8") as lecture:
                trouve = repere in lecture.read()
        resultat.append({"fichier": fichier, "repere": repere, "role": role, "trouve": trouve})
    return resultat


def classer_echec(echec, fichiers_cle):
    """
    Associe a un test echoue ce qu'il compare et sa cause, d'apres CAUSES_CONNUES et le fait mesure.

    Parameters
    ----------
    echec : dict
        {"test", "message"}.
    fichiers_cle : dict
        Le resultat de `comparer_predictions_cle`.

    Returns
    -------
    dict
        "compare" et "cause" (textes). Un echec inconnu donne « non classé : lire le test ».
    """
    for debut, sous_jeu_fixe, compare, nature in CAUSES_CONNUES:
        if not echec["test"].startswith(debut):
            continue
        sous_jeu = sous_jeu_fixe
        if sous_jeu is None:
            for candidat in ["FD001", "FD002", "FD003", "FD004"]:
                if candidat in echec["test"]:
                    sous_jeu = candidat
        if nature == "reference":
            cause = ("la référence figée est celle de l'ancien XGBoost (REFERENCES_XGBOOST_FINAL_PAR_PLATEFORME) ; "
                     "le modèle chargé est celui du remplaçant")
            return {"compare": compare, "cause": cause}
        cause = "fichier précalculé : état non relevé"
        if sous_jeu in fichiers_cle:
            if len(fichiers_cle[sous_jeu]["non_reecrits"]) > 0:
                cause = (f"les fichiers {sous_jeu}__xgboost_phase3.* n'ont pas été réécrits pendant l'essai (mesuré) : "
                         "ils restent ceux de l'ancien XGBoost, alors que le modèle chargé est le remplaçant")
            else:
                cause = f"fichiers {sous_jeu}__xgboost_phase3.* réécrits pendant l'essai : cause à chercher dans le test"
        return {"compare": compare, "cause": cause}
    return {"compare": "non classé : lire le test", "cause": "non classée : lire le test"}


def texte_duree(secondes):
    """
    Ecrit une duree en secondes, ou « non mesuree ».

    Parameters
    ----------
    secondes : float ou None
        La duree.

    Returns
    -------
    str
        Par exemple « 12.3 s ».
    """
    if secondes is None:
        return "non mesurée"
    return f"{secondes:.1f} s"


def ligne_suite(titre, suite):
    """
    Resume une suite de tests en une phrase.

    Parameters
    ----------
    titre : str
        Le nom de la suite.
    suite : dict ou None
        Le resultat de `lancer_pytest` (None : suite non lancee).

    Returns
    -------
    str
        Une ligne de texte avec effectifs, duree et code de retour.
    """
    if suite is None:
        return f"- {titre} : non lancée."
    if suite["total"] is None:
        return (f"- {titre} : rapport JUnit illisible (code de retour {suite['code']}, "
                f"délai dépassé : {suite['delai_depasse']}), durée {texte_duree(suite['duree_s'])}.")
    return (f"- {titre} : {suite['total']} tests, {suite['passes']} réussis, {suite['echoues']} échoués, "
            f"{suite['sautes']} sautés, {suite['xfail']} échecs attendus (xfail), durée {texte_duree(suite['duree_s'])} (code de retour {suite['code']}).")


def lignes_sonde(rapport):
    """
    Ecrit en lignes de texte ce que la sonde d'inference a observe, partie par partie.

    Parameters
    ----------
    rapport : dict
        Le rapport complet (cle "etapes").

    Returns
    -------
    list de str
        Les lignes Markdown (une par partie observee).
    """
    etape = rapport["etapes"].get("inference_directe")
    if etape is None or etape["sonde"] is None:
        return ["- La sonde d'inférence n'a rien rendu (voir la fin de sortie dans resultats.json)."]
    sonde = etape["sonde"]
    lignes = []
    noms = {"chargement": "Chargement du modèle", "direct": "Prédiction en direct (100 moteurs de test)",
            "intervalle": "Intervalle (demi-largeurs lues par clé de modèle)", "journal": "Journal",
            "explication": "Explication d'une prédiction", "contrat": "Contrat de prédictions (fichier FD001)"}
    for cle in ["chargement", "direct", "intervalle", "journal", "explication", "contrat"]:
        if cle not in sonde:
            lignes.append(f"- {noms[cle]} : non exécuté.")
            continue
        bloc = sonde[cle]
        if "erreur" in bloc:
            lignes.append(f"- {noms[cle]} : ERREUR, {bloc['erreur']}")
            continue
        details = []
        for nom in bloc:
            if nom not in ("ok", "etat"):
                details.append(f"{nom} = {bloc[nom]}")
        etat = "fonctionne"
        if not bloc["ok"]:
            etat = "ne fonctionne pas"
        if "etat" in bloc:
            etat = bloc["etat"]
        lignes.append(f"- {noms[cle]} : {etat}. " + " ; ".join(details))
    return lignes


def lignes_arbre_non_propre(origine):
    """
    Lignes du README qui donnent `git status --porcelain` quand l'arbre n'etait pas propre au depart.

    Parameters
    ----------
    origine : dict
        Le bloc "origine" du rapport ("arbre_propre" et "statut_git").

    Returns
    -------
    list de str
        Aucune ligne si l'arbre etait propre ; sinon une phrase et la liste exacte des lignes du statut.
    """
    lignes = []
    if origine["arbre_propre"]:
        return lignes
    lignes.append("- Arbre de travail NON propre au départ, `git status --porcelain` :")
    lignes.append("")
    lignes.append("```text")
    for ligne_statut in origine["statut_git"]:
        lignes.append(ligne_statut)
    lignes.append("```")
    lignes.append("")
    return lignes


def ecrire_readme(rapport, chemin):
    """
    Ecrit le README.md du rapport a partir du dictionnaire des resultats.

    Parameters
    ----------
    rapport : dict
        Le rapport complet (meme contenu que resultats.json).
    chemin : str
        Fichier a ecrire.

    Returns
    -------
    None
    """
    etapes = rapport["etapes"]
    origine = rapport["origine"]
    modification = rapport["modification"]
    lignes = []
    lignes.append("# Essai de remplacement d'un composant")
    lignes.append("")
    lignes.append("Fichier généré par `scripts/essayer_remplacement.py`. Ne pas modifier à la main : relancer le script.")
    lignes.append("")
    lignes.append("Question posée (critère C08 de la grille) : que coûte réellement le remplacement du modèle XGBoost de la "
                  "démonstration par LightGBM, sous la même clé `xgboost_phase3` ? L'essai est mené dans une copie du dépôt. "
                  "Le dépôt lui-même n'est pas modifié. Ce document donne des mesures, pas une recommandation.")
    lignes.append("")
    lignes.append("## Conditions de l'essai")
    lignes.append("")
    lignes.append(f"- Commit d'origine : `{origine['commit']}`, arbre de travail propre au départ : {origine['arbre_propre']}.")
    lignes.extend(lignes_arbre_non_propre(origine))
    lignes.append(f"- Date : {origine['date']}.")
    lignes.append(f"- Plateforme : {origine['plateforme']}, Python {origine['python']}, {origine['nb_coeurs']} cœurs.")
    lignes.append(f"- Charge de la machine au départ (moyenne sur 1 minute) : {origine['charge_1_min']}. "
                  "Les durées ci-dessous sont celles d'une seule exécution, pas une référence.")
    lignes.append(f"- Fichier visé par le remplacement, `models/` et `sorties/` du dépôt inchangés à la fin de l'essai : "
                  f"{rapport['depot_inchange']}. `git status` identique au départ : {rapport['statut_git_identique']} "
                  "(il peut différer si une autre personne modifie d'autres fichiers du dépôt pendant l'essai).")
    lignes.append("")
    lignes.append("## Modification faite")
    lignes.append("")
    lignes.append("Modification minimale pour changer le modèle chargé sous la clé. Ce n'est pas le coût pour atteindre un état "
                  "cohérent du dépôt : voir « Barrières rencontrées ».")
    lignes.append("")
    lignes.append(f"{len(modification['fichiers'])} fichier modifié, {modification['lignes_ajoutees']} lignes ajoutées et "
                  f"{modification['lignes_supprimees']} supprimées : {', '.join(modification['fichiers'])}.")
    lignes.append("")
    lignes.append("```diff")
    lignes.append(modification["diff"])
    lignes.append("```")
    lignes.append("")
    lignes.append("## Durée de chaque étape")
    lignes.append("")
    lignes.append("| Étape | Durée | Code de retour |")
    lignes.append("|---|---|---|")
    for cle in rapport["ordre_etapes"]:
        etape = etapes[cle]
        code = etape.get("code", "")
        lignes.append(f"| {etape['titre']} | {texte_duree(etape['duree_s'])} | {code} |")
    lignes.append("")
    lignes.append("## Résultat de chaque étape")
    lignes.append("")
    entrainement = etapes.get("entrainement_arbres_fd001")
    if entrainement is not None:
        lignes.append("### Entraînement des arbres de FD001")
        lignes.append("")
        lignes.append(f"Commande : `{entrainement['commande']}`. Code de retour : {entrainement['code']}, "
                      f"délai dépassé : {entrainement['delai_depasse']}.")
        lignes.append("")
        lignes.append("Fin de la sortie :")
        lignes.append("")
        lignes.append("```")
        for ligne in entrainement["fin_sortie"]:
            lignes.append(ligne)
        lignes.append("```")
        lignes.append("")
        lignes.append("Fichiers réécrits par cette étape (models/ et sorties/predictions/) : "
                      + ", ".join(entrainement["fichiers_reecrits"]) + ".")
        lignes.append("")
        arret = rapport.get("arret_entrainement")
        if arret is not None:
            lignes.append(f"Arrêt de l'entraînement : `{arret['message']}`.")
            if arret["chiffre_fige"] is not None:
                porteur = " (constante non identifiée par le script)"
                if arret["constante"] is not None:
                    porteur = f", porté par la constante `{arret['constante']}` de `scripts/generer_predictions_arbres.py`"
                lignes.append(f"Le chiffre figé est « {arret['chiffre_fige']} »{porteur}, "
                              "contrôlé par égalité stricte dans `controler_reproduction`.")
            lignes.append("")
    lignes.append("### Inférence en direct, journal, intervalle, explication, contrat")
    lignes.append("")
    for ligne in lignes_sonde(rapport):
        lignes.append(ligne)
    lignes.append("")
    page = etapes.get("page_tester_un_moteur")
    if page is not None:
        lignes.append("### Page « Tester un moteur » (AppTest, sans serveur)")
        lignes.append("")
        lignes.append(ligne_suite("Deux tests de la page", page))
        for echec in page["echecs"]:
            lignes.append(f"  - `{echec['test']}` : {echec['message']}")
        lignes.append("")
    rejeu = etapes.get("rejeu_jury")
    if rejeu is not None:
        lignes.append("### Rejeu pour le jury (`scripts/rejouer_pour_le_jury.py`)")
        lignes.append("")
        lignes.append(f"Code de retour : {rejeu['code']}, délai dépassé : {rejeu['delai_depasse']}.")
        lignes.append("")
        lignes.append("Fin de la sortie :")
        lignes.append("")
        lignes.append("```")
        for ligne in rejeu["fin_sortie"]:
            lignes.append(ligne)
        lignes.append("```")
        lignes.append("")
    lignes.append("## Suite de tests")
    lignes.append("")
    lignes.append(ligne_suite("Copie intacte (référence)", etapes.get("tests_base")))
    lignes.append(ligne_suite("Après remplacement", etapes.get("tests_apres")))
    lignes.append("")
    apres = etapes.get("tests_apres")
    if apres is not None and apres["total"] is not None:
        nouveaux = rapport["echecs_nouveaux"]
        if etapes.get("tests_base") is None:
            lignes.append(f"Référence non lancée (--sans-base) : tous les échecs sont listés, {len(nouveaux)}.")
        else:
            lignes.append(f"Échecs apparus avec le remplacement (absents de la référence) : {len(nouveaux)}.")
        lignes.append("")
        if len(nouveaux) > 0:
            lignes.append("Cause : d'après le code du test (lu) croisé avec ce que l'essai a mesuré. Un échec absent de la liste "
                          "`CAUSES_CONNUES` du script reste « non classé ».")
            lignes.append("")
            lignes.append("| Test | Ce que le test compare | Cause | Message court |")
            lignes.append("|---|---|---|---|")
            for echec in nouveaux:
                message = echec["message"].replace("|", "/")
                classe = classer_echec(echec, rapport["fichiers_cle"])
                lignes.append(f"| `{echec['test']}` | {classe['compare']} | {classe['cause']} | {message} |")
            lignes.append("")
        base = etapes.get("tests_base")
        if base is not None and len(base["echecs"]) > 0:
            lignes.append(f"Échecs déjà présents sur la copie intacte : {len(base['echecs'])} (ils ne viennent pas du remplacement).")
            lignes.append("")
        sautes = rapport["sautes_nouveaux"]
        if len(sautes) > 0:
            lignes.append(f"Tests sautés apparus avec le remplacement (couverture perdue, absents des sautés de la référence) : {len(sautes)}.")
            lignes.append("")
            lignes.append("| Test | Message |")
            lignes.append("|---|---|")
            for saut in sautes:
                lignes.append(f"| `{saut['test']}` | {saut['message'].replace('|', '/')} |")
            lignes.append("")
            lignes.append("Lecture du code de ces tests : `charger_ou_sauter` charge sans entraîner (`entrainer_si_absent=False`) et saute "
                          "si le modèle est indisponible. Que l'artefact soit refusé parce que sa configuration a changé est une "
                          "hypothèse de lecture, non vérifiée par une exécution dédiée. Pourquoi d'autres sous-jeux ne sont pas "
                          "sautés n'est pas expliqué ici.")
            lignes.append("")
    lignes.append("## Fichiers de prédictions de la clé")
    lignes.append("")
    lignes.append("Fichiers `sorties/predictions/FD00X__xgboost_phase3.*` réécrits ou non pendant tout l'essai "
                  "(entraînement de FD001 seulement, rejeu, suites de tests) :")
    lignes.append("")
    for sous_jeu in rapport["fichiers_cle"]:
        etat = rapport["fichiers_cle"][sous_jeu]
        lignes.append(f"- {sous_jeu} : réécrits {etat['reecrits']}, non réécrits {etat['non_reecrits']}.")
    lignes.append("")
    lignes.append("## Barrières rencontrées")
    lignes.append("")
    lignes.append("Constantes et fichiers figés sous la clé `xgboost_phase3` (relevés par lecture du code ; le script vérifie que "
                  "chaque repère existe encore dans la copie). Leur mise à jour n'a pas été faite ni mesurée.")
    lignes.append("")
    lignes.append("| Fichier | Repère | Rôle | Repère trouvé |")
    lignes.append("|---|---|---|---|")
    for barriere in rapport["barrieres"]:
        lignes.append(f"| `{barriere['fichier']}` | `{barriere['repere']}` | {barriere['role']} | {barriere['trouve']} |")
    lignes.append("")
    lignes.append("Coût pour atteindre un état cohérent (entraînement qui va au bout, fichiers de prédictions des quatre "
                  "sous-jeux réécrits, chiffres figés mis à jour, demi-largeurs d'intervalle recalculées, tests verts) : "
                  "non mesuré. Les 2 lignes ci-dessus changent le modèle chargé ; elles laissent le dépôt dans un état où "
                  "le script d'entraînement refuse d'aller au bout.")
    lignes.append("")
    sonde = None
    if etapes.get("inference_directe") is not None:
        sonde = etapes["inference_directe"]["sonde"]
    if sonde is not None and "chargement" in sonde and "classe_estimateur" in sonde["chargement"]:
        lignes.append(f"Nom affiché inchangé : « {sonde['chargement'].get('nom_affiche_par_le_projet')} » (`MODELES_CONNUS`) "
                      f"alors que l'estimateur chargé est `{sonde['chargement']['classe_estimateur']}`. La page, le rejeu, "
                      "le journal et les messages d'erreur affichent donc « XGBoost » pour un modèle LightGBM.")
        lignes.append("")
    lignes.append("## Ce que ce rapport ne dit pas")
    lignes.append("")
    lignes.append("- Les causes de la table des échecs viennent de la liste `CAUSES_CONNUES` du script (lecture du code des tests) "
                  "croisée avec un fait mesuré. Un échec absent de cette liste est « non classé » : le script ne conclut rien pour lui.")
    lignes.append("- L'intervalle affiché est lu par clé de modèle dans `docs/resultats/intervalles/` : l'essai ne relance pas "
                  "`scripts/calibrer_intervalles.py`, donc ses demi-largeurs restent calibrées pour l'ancien modèle de la clé.")
    lignes.append("- Un seul essai, une seule machine : pas de répétition, donc pas d'écart entre exécutions.")
    lignes.append("- LightGBM est pris avec les réglages déjà présents dans le dépôt (base et finaux 04g), sans nouvelle "
                  "recherche d'hyperparamètres. Ses chiffres ne disent donc rien sur ce qu'un LightGBM réglé pour ce rôle "
                  "donnerait.")
    lignes.append("- Les documents, les figures et les chiffres publiés (rapport, support, matrice de conformité) ne sont pas "
                  "mis à jour par cet essai : leur coût de mise à jour n'est pas mesuré ici.")
    lignes.append("- Le script ne décide pas s'il faut faire le remplacement.")
    lignes.append("")
    with open(chemin, "w", encoding="utf-8") as fichier:
        fichier.write("\n".join(lignes))


# ---------------------------------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------------------------------

def lire_arguments(argv=None):
    """
    Lit les options de la ligne de commande.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Les arguments (None : ceux de la ligne de commande).

    Returns
    -------
    argparse.Namespace
        sortie, copie, garder_copie, sans_base, delai_etape.
    """
    parseur = argparse.ArgumentParser(description="Essai reel : XGBoost remplace par LightGBM dans une copie du depot.")
    parseur.add_argument("--sortie", default=DOSSIER_RAPPORT_DEFAUT, help="dossier du rapport (defaut : docs/resultats/remplacement)")
    parseur.add_argument("--copie", default=None, help="dossier de la copie (defaut : un dossier temporaire, hors du depot)")
    parseur.add_argument("--garder-copie", action="store_true", help="ne pas supprimer la copie a la fin")
    parseur.add_argument("--sans-base", action="store_true", help="sauter la suite de tests de reference sur la copie intacte")
    parseur.add_argument("--delai-etape", type=float, default=DELAI_ETAPE_DEFAUT, help="delai maximal d'une etape, en secondes")
    return parseur.parse_args(argv)


def preparer_environnement(dossier_journal):
    """
    Construit l'environnement des commandes de la copie : journal temporaire, dossiers de modeles et de predictions par defaut.

    Parameters
    ----------
    dossier_journal : str
        Dossier du journal d'evenements (temporaire : le journal de la demonstration n'est pas touche).

    Returns
    -------
    dict
        Les variables d'environnement.
    """
    environnement = dict(os.environ)
    environnement["AERO_PREDICT_DOSSIER_JOURNAL"] = dossier_journal
    # ces deux variables, si elles etaient definies, enverraient la copie lire les fichiers du depot : on les retire
    environnement.pop("AERO_PREDICT_DOSSIER_MODELES", None)
    environnement.pop("AERO_PREDICT_DOSSIER_PREDICTIONS", None)
    return environnement


def rejouer_essai(copie, arguments, rapport, dossier_journal):
    """
    Deroule les etapes de l'essai dans la copie et les range dans `rapport["etapes"]`.

    Parameters
    ----------
    copie : str
        Racine de la copie du depot.
    arguments : argparse.Namespace
        Les options.
    rapport : dict
        Le rapport en cours (complete ici).
    dossier_journal : str
        Dossier temporaire du journal d'evenements (cree et supprime par `main`).

    Returns
    -------
    None
    """
    environnement = preparer_environnement(dossier_journal)
    delai = arguments.delai_etape
    etapes = rapport["etapes"]
    ordre = rapport["ordre_etapes"]

    # 1. reference : la suite de tests sur la copie intacte
    if not arguments.sans_base:
        print("Etape : suite de tests sur la copie intacte (reference)...", flush=True)
        base = lancer_pytest(copie, ["tests"], "base", environnement, delai)
        base["titre"] = "Suite de tests, copie intacte (référence)"
        etapes["tests_base"] = base
        ordre.append("tests_base")

    # 2. le remplacement (les fichiers de predictions de la cle sont photographies juste avant, et a la fin de l'essai)
    photo_cle_avant = photographier_predictions_cle(copie)
    print("Etape : remplacement dans la copie...", flush=True)
    debut = time.perf_counter()
    rapport["modification"] = appliquer_remplacement(copie)
    etapes["remplacement"] = {"titre": "Remplacement dans la copie (modification minimale)", "duree_s": round(time.perf_counter() - debut, 2)}
    ordre.append("remplacement")

    # 3. entrainement des arbres de FD001 (un echec du controle de reproduction est un resultat, pas une erreur du script)
    print("Etape : entrainement des arbres de FD001...", flush=True)
    debut_epoque = time.time()
    entrainement = lancer_commande(copie, [sys.executable, "scripts/generer_predictions_arbres.py", "--sous-jeux", "FD001"],
                                   environnement, delai, ["models", "sorties/predictions"])
    entrainement["titre"] = "Entraînement des arbres de FD001"
    etapes["entrainement_arbres_fd001"] = entrainement
    ordre.append("entrainement_arbres_fd001")
    rapport["arret_entrainement"] = lire_arret_entrainement(entrainement["fin_sortie"])

    # 4. inference en direct, journal, intervalle, explication, contrat
    print("Etape : inference en direct sur les 100 moteurs de test de FD001...", flush=True)
    inference = lancer_sonde(copie, environnement, delai, debut_epoque)
    inference["titre"] = "Inférence en direct (100 moteurs), journal, intervalle, explication, contrat"
    etapes["inference_directe"] = inference
    ordre.append("inference_directe")

    # 5. la page « Tester un moteur » sans serveur
    print("Etape : page Tester un moteur (AppTest)...", flush=True)
    page = lancer_pytest(copie, TESTS_PAGE, "page", environnement, delai)
    page["titre"] = "Page « Tester un moteur » (AppTest)"
    etapes["page_tester_un_moteur"] = page
    ordre.append("page_tester_un_moteur")

    # 6. rejeu pour le jury
    print("Etape : rejeu pour le jury...", flush=True)
    rejeu = lancer_commande(copie, [sys.executable, "scripts/rejouer_pour_le_jury.py"], environnement, delai, [])
    rejeu["titre"] = "Rejeu pour le jury (FD001)"
    etapes["rejeu_jury"] = rejeu
    ordre.append("rejeu_jury")

    # 7. la suite de tests complete apres remplacement
    print("Etape : suite de tests apres remplacement...", flush=True)
    apres = lancer_pytest(copie, ["tests"], "apres", environnement, delai)
    apres["titre"] = "Suite de tests, après remplacement"
    etapes["tests_apres"] = apres
    ordre.append("tests_apres")
    rapport["echecs_nouveaux"] = echecs_nouveaux(etapes.get("tests_base"), apres)
    rapport["sautes_nouveaux"] = sautes_nouveaux(etapes.get("tests_base"), apres)
    rapport["fichiers_cle"] = comparer_predictions_cle(photo_cle_avant, photographier_predictions_cle(copie))
    rapport["barrieres"] = verifier_barrieres(copie)


def main(argv=None):
    """
    Point d'entree : copie le depot, rejoue l'essai dans la copie, ecrit le rapport et verifie que le depot n'a pas bouge.

    Parameters
    ----------
    argv : list de str ou None, optionnel
        Les arguments (None : ceux de la ligne de commande).

    Returns
    -------
    int
        0 si le rapport est ecrit (des tests echoues ne rendent pas le code non nul : ce sont des resultats).
    """
    arguments = lire_arguments(argv)
    debut = time.perf_counter()
    if arguments.copie is None:
        copie = os.path.join(tempfile.mkdtemp(prefix="essai_remplacement_"), "depot")
    else:
        copie = os.path.abspath(arguments.copie)
    # la copie ne doit jamais se trouver dans le depot : un test ou un script de la copie pourrait y ecrire
    if os.path.commonpath([copie, RACINE_DEPOT]) == RACINE_DEPOT:
        print(f"Refus : la copie ({copie}) est dans le depot ({RACINE_DEPOT}).")
        return 2

    statut_avant = statut_git(RACINE_DEPOT)
    zone_avant = empreinte_zone_surveillee()
    rapport = {}
    rapport["origine"] = {
        "commit": lire_git(RACINE_DEPOT, ["rev-parse", "HEAD"]),
        "arbre_propre": len(statut_avant) == 0,
        "statut_git": list(statut_avant),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "plateforme": platform.platform(),
        "python": platform.python_version(),
        "nb_coeurs": os.cpu_count(),
        "charge_1_min": round(os.getloadavg()[0], 2),
    }
    rapport["etapes"] = {}
    rapport["ordre_etapes"] = []
    rapport["echecs_nouveaux"] = []
    rapport["sautes_nouveaux"] = []
    rapport["fichiers_cle"] = {}
    rapport["barrieres"] = []
    rapport["arret_entrainement"] = None
    dossier_journal = tempfile.mkdtemp(prefix="journal_essai_remplacement_")

    print(f"Copie du depot dans {copie}...", flush=True)
    copie_mesure = copier_depot(copie)
    rapport["etapes"]["copie"] = {"titre": "Copie du dépôt", "duree_s": copie_mesure["duree_s"],
                                  "nb_fichiers_copies": copie_mesure["nb_fichiers_copies"],
                                  "dossiers_non_versionnes": copie_mesure["dossiers_non_versionnes"]}
    rapport["ordre_etapes"].append("copie")

    try:
        rejouer_essai(copie, arguments, rapport, dossier_journal)
    finally:
        if not arguments.garder_copie:
            shutil.rmtree(dossier_journal, ignore_errors=True)  # le journal temporaire ne sert qu'a l'essai
            a_supprimer = copie
            if arguments.copie is None:
                a_supprimer = os.path.dirname(copie)  # le dossier temporaire cree plus haut
            shutil.rmtree(a_supprimer, ignore_errors=True)

    # le dossier du rapport, s'il est dans le depot, n'est pas encore ecrit ici
    rapport["depot_inchange"] = bool(zone_avant == empreinte_zone_surveillee())
    rapport["statut_git_identique"] = bool(statut_avant == statut_git(RACINE_DEPOT))
    rapport["duree_totale_s"] = round(time.perf_counter() - debut, 1)

    # le rapport versionne ne contient aucun chemin absolu de cette machine ni dossier temporaire
    rapport = neutraliser_rapport(rapport, copie, dossier_journal)
    os.makedirs(arguments.sortie, exist_ok=True)
    with open(os.path.join(arguments.sortie, "resultats.json"), "w", encoding="utf-8") as fichier:
        json.dump(rapport, fichier, ensure_ascii=False, indent=2)
        fichier.write("\n")
    ecrire_readme(rapport, os.path.join(arguments.sortie, "README.md"))
    print(f"Rapport ecrit dans {arguments.sortie} (duree totale {rapport['duree_totale_s']} s).")
    if not rapport["depot_inchange"]:
        print("ATTENTION : un fichier vise par le remplacement, models/ ou sorties/ du depot a change pendant l'essai.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
