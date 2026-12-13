"""
Q comme QUALIFICATION : le produit fonctionne-t-il sur CETTE machine, dans les conditions reelles d'utilisation ?

Les trois autres lettres de l'IVVQ jugent le produit « sur le papier » : les briques s'assemblent (integration), il
respecte les exigences ecrites (verification), il rend le service attendu par le responsable de maintenance
(validation). La qualification pose une question plus terre a terre : sur l'ordinateur ou on va le faire tourner,
avec les bibliotheques qui y sont installees, au rythme reel des demandes et face aux pannes qui arrivent vraiment,
est-ce qu'il marche encore ?

Deux accidents du cours servent de fil conducteur :

- Ariane 5 (1996) : un logiciel valide sur Ariane 4 a ete reutilise tel quel, sans etre re-teste dans le nouveau
  contexte (une fusee plus rapide). D'ou QUA-A01 a QUA-A03 et QUA-A06 : le code, les modeles sauvegardes,
  l'environnement et le service sont re-testes sur la plateforme de demonstration (ici Windows), pas seulement sur
  le Mac ou ils ont ete produits.
- Boeing 737 MAX / MCAS (2018-2019) : un seul capteur en panne, combine a une situation de vol reelle, n'avait jamais
  ete teste. D'ou QUA-A05 : on fige les capteurs les plus influents d'un moteur proche de la panne et on regarde si
  l'alerte de maintenance tient encore.

Tests de ce fichier (identifiants « QUA-Annn » : A pour automatique, a ne pas confondre avec les fiches humaines
QUA-01... de docs/recette/ivvq/4_qualification.md) :

- QUA-A01 : aucun module propre a Unix n'est importe sans protection dans src/, app/, api/, scripts/ (portabilite),
            plus un test du detecteur lui-meme sur deux extraits fabriques.
- QUA-A02 : chaque modele versionne (models/04h/*.pt, models/sans_origine/*.joblib) se relit sur cette plateforme
            avec la fonction de lecture du produit.
- QUA-A03 : les paquets installes ont exactement les versions de requirements-lock.txt.
- QUA-A04 : temps de reponse sur cette machine (EX-23) : preparation + modele, 95e centile <= 200 ms, un coeur.
- QUA-A05 : test « MCAS » : capteurs les plus influents figes 30 vols avant la fin d'un moteur proche de la panne,
            le modele retenu (ensemble de 5 LSTM) doit rester en alerte ; ecart entre les deux modeles mesure.
- QUA-A06 : le service web (API FastAPI) demarre sur cette plateforme et repond sur /sante et /docs.
"""

import ast
import importlib.metadata
import os
import subprocess
import sys

import numpy as np
import pytest

# le conftest de ce dossier ajoute la racine du depot au chemin d'import et importe src.inference en premier
# (ordre voulu : xgboost avant torch) ; on reprend ses constantes plutot que de les recopier
from tests.ivvq.conftest import (
    COMMANDE_PREPARATION,
    DOSSIER_MODELES,
    MOTEUR_PROCHE_PANNE,
    MOTEUR_SAIN,
    RACINE_DEPOT,
    SEUIL_ALERTE,
    exiger_modeles,
)
from src import inference as inf  # noqa: E402
from src import robustesse  # noqa: E402
from src import sans_origine as so  # noqa: E402
# xgboost est deja charge par src.inference (ordre voulu : avant torch) ; on n'en reprend que la classe d'erreur
from xgboost.core import XGBoostError  # noqa: E402


# ===================================================================================================
# QUA-A01 : portabilite du code (lecon Ariane, anomalie ANO-01)
# ===================================================================================================

# modules de la bibliotheque standard qui n'existent QUE sous Unix (Linux, macOS) : les importer sans
# protection fait planter le script sous Windows des la premiere ligne (c'etait ANO-01, `import resource`
# dans scripts/mesurer_performances.py)
MODULES_UNIX = ["resource", "fcntl", "termios", "pwd", "grp", "posix", "crypt"]

# dossiers de code du produit a analyser (les tests ne sont pas livres au client, ils ne sont pas analyses)
DOSSIERS_CODE = ["src", "app", "api", "scripts"]

# exceptions dont la capture « protege » un import : si le module manque, le programme continue
EXCEPTIONS_PROTECTRICES = ["ImportError", "ModuleNotFoundError", "Exception", "BaseException"]


def capture_une_erreur_d_import(bloc_try):
    """
    Dit si un bloc `try` a au moins un `except` qui attrape l'absence d'un module.

    Un `except:` nu, `except ImportError`, `except ModuleNotFoundError` ou `except Exception` (ou un tuple qui
    contient l'un d'eux) attrape l'erreur levee par `import resource` sous Windows.

    Parameters
    ----------
    bloc_try : ast.Try
        Le noeud `try` de l'arbre syntaxique.

    Returns
    -------
    bool
        Vrai si un des `except` protege un import.
    """
    for gestionnaire in bloc_try.handlers:
        # `except:` sans type : tout est attrape
        if gestionnaire.type is None:
            return True
        # les noms d'exceptions cites par ce `except` (un seul nom, ou un tuple de noms)
        noms_cites = []
        if isinstance(gestionnaire.type, ast.Tuple):
            for element in gestionnaire.type.elts:
                noms_cites.append(element)
        else:
            noms_cites.append(gestionnaire.type)
        for noeud_nom in noms_cites:
            # `ImportError` (un nom) ou `builtins.ImportError` (un attribut) : on garde le dernier morceau
            nom = ""
            if isinstance(noeud_nom, ast.Name):
                nom = noeud_nom.id
            elif isinstance(noeud_nom, ast.Attribute):
                nom = noeud_nom.attr
            if nom in EXCEPTIONS_PROTECTRICES:
                return True
    return False


def est_un_test_de_plateforme(condition):
    """
    Dit si la condition d'un `if` depend de la plateforme (`sys.platform`, `os.name`, `platform.system()`).

    Parameters
    ----------
    condition : ast.expr
        L'expression testee par le `if`.

    Returns
    -------
    bool
        Vrai si un des noeuds de la condition est `sys.platform`, `os.name` ou un appel a `platform.system`.
    """
    for noeud in ast.walk(condition):
        if isinstance(noeud, ast.Attribute) and isinstance(noeud.value, ast.Name):
            # attribut de la forme objet.nom : on regarde le couple (objet, nom)
            couple = (noeud.value.id, noeud.attr)
            if couple == ("sys", "platform"):
                return True
            if couple == ("os", "name"):
                return True
            if couple == ("platform", "system"):
                return True
    return False


def modules_racines_importes(noeud):
    """
    Modules de premier niveau importes par une instruction `import` ou `from ... import`.

    Parameters
    ----------
    noeud : ast.Import ou ast.ImportFrom
        L'instruction d'import.

    Returns
    -------
    list de str
        Le premier morceau de chaque nom de module (`os.path` -> `os`) ; vide pour un import relatif (`from . import x`).
    """
    racines = []
    if isinstance(noeud, ast.Import):
        for alias in noeud.names:
            racines.append(alias.name.split(".")[0])
    elif isinstance(noeud, ast.ImportFrom):
        # un import relatif (level > 0) vise un module du depot, jamais un module systeme
        if noeud.level == 0 and noeud.module is not None:
            racines.append(noeud.module.split(".")[0])
    return racines


def parcourir_imports(noeud, protege, trouves):
    """
    Parcourt l'arbre syntaxique et note chaque import d'un module Unix qui n'est PAS protege.

    « Protege » veut dire : dans le corps d'un `try` dont un `except` attrape l'erreur d'import, ou dans une
    branche d'un `if` qui depend de la plateforme. La protection se transmet aux noeuds enfants.

    Parameters
    ----------
    noeud : ast.AST
        Le noeud courant.
    protege : bool
        Vrai si un noeud parent protege deja ce noeud.
    trouves : list de (int, str)
        Liste completee en place : (numero de ligne, module) de chaque import fautif.
    """
    # cas 1 : une instruction d'import -> on verifie les modules qu'elle importe
    if isinstance(noeud, (ast.Import, ast.ImportFrom)):
        for racine in modules_racines_importes(noeud):
            if racine in MODULES_UNIX and not protege:
                trouves.append((noeud.lineno, racine))
        return
    # cas 2 : un `try` -> son corps est protege si un `except` attrape l'erreur d'import ; le reste (except,
    # else, finally) garde la protection heritee
    if isinstance(noeud, ast.Try):
        corps_protege = protege or capture_une_erreur_d_import(noeud)
        for enfant in noeud.body:
            parcourir_imports(enfant, corps_protege, trouves)
        for enfant in noeud.handlers:
            parcourir_imports(enfant, protege, trouves)
        for enfant in noeud.orelse:
            parcourir_imports(enfant, protege, trouves)
        for enfant in noeud.finalbody:
            parcourir_imports(enfant, protege, trouves)
        return
    # cas 3 : un `if` sur la plateforme -> ses deux branches sont propres a une plateforme, donc protegees
    if isinstance(noeud, ast.If) and est_un_test_de_plateforme(noeud.test):
        for enfant in noeud.body:
            parcourir_imports(enfant, True, trouves)
        for enfant in noeud.orelse:
            parcourir_imports(enfant, True, trouves)
        return
    # cas general : on descend dans les enfants avec la protection heritee
    for enfant in ast.iter_child_nodes(noeud):
        parcourir_imports(enfant, protege, trouves)


def imports_unix_non_proteges(source):
    """
    Detecteur de QUA-A01 : imports de modules propres a Unix sans protection dans un code source Python.

    Parameters
    ----------
    source : str
        Le texte d'un fichier .py.

    Returns
    -------
    list de (int, str)
        (numero de ligne, module) de chaque import fautif ; vide si le code est portable.
    """
    arbre = ast.parse(source)
    trouves = []
    parcourir_imports(arbre, False, trouves)
    return trouves


def fichiers_python_du_produit():
    """
    Tous les fichiers .py de src/, app/, api/ et scripts/ (sous-dossiers compris).

    Returns
    -------
    list de str
        Chemins absolus, tries.
    """
    fichiers = []
    for dossier in DOSSIERS_CODE:
        racine_dossier = os.path.join(RACINE_DEPOT, dossier)
        for chemin_dossier, _sous_dossiers, noms in os.walk(racine_dossier):
            for nom in noms:
                if nom.endswith(".py"):
                    fichiers.append(os.path.join(chemin_dossier, nom))
    fichiers.sort()
    return fichiers


def test_qua_a01_aucun_import_unix_non_protege():
    """
    QUA-A01 - Le code du produit ne depend d'aucun module qui n'existe que sous Unix, sauf derriere une protection.

    Lecon d'Ariane 5 : un code ecrit et teste sur Mac (Unix) doit etre re-teste sur la machine de demonstration
    (Windows). L'anomalie ANO-01 (`import resource` en tete de scripts/mesurer_performances.py) faisait planter le
    script sous Windows ; ce test empeche toute regression de ce type, par lecture du code (analyse statique),
    sans rien executer.

    Exigences : EX-16 (resultats reproductibles, donc rejouables ailleurs), EX-23 (la mesure de latence doit
    pouvoir tourner sur la machine de demonstration).
    Critere : aucun import de resource, fcntl, termios, pwd, grp, posix ou crypt hors d'un try/except ImportError
    ou d'un `if` sur sys.platform / os.name / platform.system(), dans aucun .py de src/, app/, api/, scripts/.
    """
    fichiers = fichiers_python_du_produit()
    # garde-fou : si la recherche ne trouve rien, le test ne prouverait rien
    assert len(fichiers) > 20, f"seulement {len(fichiers)} fichiers .py trouves : chemin du depot faux ?"
    defauts = []
    for chemin in fichiers:
        with open(chemin, encoding="utf-8") as fichier:
            source = fichier.read()
        for ligne, module in imports_unix_non_proteges(source):
            chemin_relatif = os.path.relpath(chemin, RACINE_DEPOT)
            defauts.append(f"{chemin_relatif}:{ligne} importe {module} sans protection")
    assert len(defauts) == 0, (
        "Imports propres a Unix non proteges (le fichier plante sous Windows) :\n" + "\n".join(defauts)
        + "\nCorrection : entourer l'import d'un try/except ImportError, ou d'un if sys.platform != 'win32'."
    )


def test_qua_a01_le_detecteur_voit_le_defaut():
    """
    QUA-A01 (controle du detecteur) - Le detecteur signale un import fautif et laisse passer un import protege.

    Un detecteur qui ne trouve jamais rien ne prouve rien : on le fait tourner sur deux extraits fabriques,
    l'un avec la faute d'ANO-01 (import nu), l'autre avec les deux protections admises.

    Exigences : EX-16, EX-23.
    Critere : l'extrait fautif donne exactement un defaut (ligne 2, module resource) ; l'extrait protege n'en donne aucun.
    """
    # extrait 1 : la faute d'origine d'ANO-01, un import nu en tete de fichier
    extrait_fautif = "import os\nimport resource\n"
    # extrait 2 : les deux protections admises (try/except ImportError et condition de plateforme)
    extrait_protege = (
        "import sys\n"
        "try:\n"
        "    import resource\n"
        "except ImportError:\n"
        "    resource = None\n"
        "if sys.platform != 'win32':\n"
        "    import fcntl\n"
    )
    assert imports_unix_non_proteges(extrait_fautif) == [(2, "resource")]
    assert imports_unix_non_proteges(extrait_protege) == []


# ===================================================================================================
# QUA-A02 : re-tester chaque modele versionne dans le nouveau contexte (lecon Ariane, anomalie ANO-02)
# ===================================================================================================

# raison de l'echec attendu sous Windows (anomalie connue, non corrigee a la date d'ecriture)
RAISON_ANO_02 = ("ANO-02 : sous Windows, les modeles XGBoost « sans origine » ne se relisent pas (XGBoostError "
                 "« input stream corrupted ») alors que le fichier sur le disque est identique a git ; "
                 "produits sur macOS arm64")


def artefacts_versionnes():
    """
    Les fichiers de modeles suivis par git (commande `git ls-files models`), tries.

    Seuls les fichiers versionnes comptent : ce sont eux qu'une personne recupere en clonant le depot. Les
    modeles a arbres « origine connue » (models/FD00X__*.joblib) sont versionnes pour XGBoost, LightGBM et la
    reference naive (12 fichiers, 1,4 Mo) ; le Random Forest (241 Mo) ne l'est pas, scripts/preparer_demo.py le fabrique.

    Returns
    -------
    list de str
        Chemins relatifs a la racine du depot, avec des « / » (vide si git est absent).
    """
    try:
        sortie = subprocess.run(["git", "ls-files", "models"], cwd=RACINE_DEPOT, capture_output=True, text=True,
                                check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    chemins = []
    for ligne in sortie.splitlines():
        ligne = ligne.strip()
        # seuls les poids de reseaux et les artefacts « sans origine » sont des modeles a relire
        if ligne.endswith(".pt") or ligne.endswith(".joblib"):
            chemins.append(ligne)
    chemins.sort()
    return chemins


def parametres_artefacts():
    """
    Un parametre pytest par fichier de modele versionne, avec un identifiant lisible et, sous Windows, la marque
    xfail d'ANO-02 sur les modeles XGBoost « sans origine ».

    Returns
    -------
    list de pytest.param
        Un parametre (chemin relatif) par fichier ; un seul parametre « aucun artefact » si git ne repond pas.
    """
    parametres = []
    for chemin in artefacts_versionnes():
        # identifiant lisible : le nom du fichier sans son extension (ex. FD001__lstm_g42)
        identifiant = os.path.splitext(os.path.basename(chemin))[0]
        marques = []
        if chemin.endswith("__xgboost_sans_origine.joblib"):
            # sous Windows : echec attendu (ANO-02) ; strict=True : si la lecture se met a marcher, le test devient
            # rouge pour qu'on retire la marque. raises=XGBoostError (et non ValueError) : une ValueError, comme
            # « Artefact d'un autre format », serait un autre defaut et doit rester rouge. Ailleurs (macOS, Linux), le test doit passer normalement.
            marques.append(pytest.mark.xfail(sys.platform == "win32", strict=True, raises=XGBoostError, reason=RAISON_ANO_02))
        parametres.append(pytest.param(chemin, id=identifiant, marks=marques))
    if len(parametres) == 0:
        parametres.append(pytest.param(None, id="aucun_artefact"))
    return parametres


@pytest.mark.parametrize("chemin_relatif", parametres_artefacts())
def test_qua_a02_artefact_versionne_se_relit(chemin_relatif):
    """
    QUA-A02 - Chaque modele versionne se relit sur cette plateforme avec la fonction de lecture du produit.

    Lecon d'Ariane 5 : les modeles ont ete entraines et sauvegardes sur Mac ; on ne suppose pas qu'ils se relisent
    ailleurs, on le verifie fichier par fichier, avec exactement le code qu'utilisent l'application et l'API
    (`src.inference.lire_poids_reseau` pour les reseaux, `src.inference.charger_artefact_arbres` pour les arbres et la
    reference naive « origine connue », `src.sans_origine.lire_artefact` pour les modeles « sans origine »).

    Exigences : DO-04 (modeles entraines versionnes), EX-16 (resultats reproductibles), EX-20 (l'API lit ces fichiers).
    Critere : la lecture ne leve aucune erreur et rend un objet capable de predire (reseau torch, ou estimateur
    avec une methode predict).
    """
    if chemin_relatif is None:
        pytest.skip("git ls-files models ne rend aucun fichier (git absent ?) : rien a relire")
    chemin = os.path.join(RACINE_DEPOT, chemin_relatif)
    if not os.path.exists(chemin):
        pytest.skip(f"{chemin_relatif} est versionne mais absent du disque (lancer git checkout -- {chemin_relatif})")
    if chemin.endswith(".pt"):
        # reseau (LSTM ou CNN 1D) : lecture par la fonction du produit, qui traduit toute erreur en ValueError
        reseau, contenu = inf.lire_poids_reseau(chemin)
        assert hasattr(reseau, "forward"), f"{chemin_relatif} : l'objet relu n'est pas un reseau torch"
        assert isinstance(contenu, dict)
    elif "/sans_origine/" not in chemin_relatif.replace(os.sep, "/"):
        # arbres ou reference naive « origine connue » (models/FD00X__*.joblib) : lecture par la fonction du produit
        artefact = inf.charger_artefact_arbres(chemin)
        assert hasattr(artefact["modele"], "predict"), f"{chemin_relatif} : l'estimateur relu ne sait pas predire"
    else:
        # modele « sans origine » (XGBoost ou LightGBM) : lecture par la fonction du produit
        artefact = so.lire_artefact(chemin)
        assert hasattr(artefact["modele"], "predict"), f"{chemin_relatif} : l'estimateur relu ne sait pas predire"


# ===================================================================================================
# QUA-A03 : machine conforme a l'environnement fige (anomalie ANO-06)
# ===================================================================================================

def normaliser_nom_paquet(nom):
    """
    Forme normalisee d'un nom de paquet : minuscules, et « _ » ou « . » remplaces par « - » (regle de PyPI).

    Parameters
    ----------
    nom : str
        Le nom tel qu'il est ecrit (ex. "scikit_learn", "Python-Multipart").

    Returns
    -------
    str
        Le nom normalise (ex. "scikit-learn", "python-multipart").
    """
    resultat = nom.strip().lower()
    resultat = resultat.replace("_", "-")
    resultat = resultat.replace(".", "-")
    return resultat


def lire_versions_figees(chemin):
    """
    Les couples (paquet, version) des lignes `nom==version` d'un fichier de type requirements-lock.txt.

    Parameters
    ----------
    chemin : str
        Le fichier a lire.

    Returns
    -------
    list de (str, str)
        (nom tel qu'ecrit, version attendue), dans l'ordre du fichier ; commentaires et lignes vides ignores.
    """
    couples = []
    with open(chemin, encoding="utf-8") as fichier:
        for ligne in fichier:
            # on retire un commentaire de fin de ligne, puis les espaces
            ligne = ligne.split("#")[0].strip()
            if "==" not in ligne:
                continue
            nom, version = ligne.split("==", 1)
            couples.append((nom.strip(), version.strip()))
    return couples


def version_installee(nom):
    """
    Version installee d'un paquet, en essayant le nom tel qu'ecrit puis ses formes normalisees.

    Parameters
    ----------
    nom : str
        Le nom du paquet tel qu'il est ecrit dans le fichier fige.

    Returns
    -------
    str ou None
        La version installee, ou None si le paquet est absent.
    """
    # trois essais : le nom tel quel, la forme avec « - », la forme avec « _ »
    essais = [nom, normaliser_nom_paquet(nom), normaliser_nom_paquet(nom).replace("-", "_")]
    for essai in essais:
        try:
            return importlib.metadata.version(essai)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def test_qua_a03_versions_installees_egales_aux_versions_figees():
    """
    QUA-A03 - Chaque paquet de requirements-lock.txt est installe sur cette machine, a la version exacte figee.

    Lecon d'Ariane 5 : les chiffres du projet ont ete obtenus avec un environnement precis (ADR-0009). Sur une
    autre machine, une autre version d'une bibliotheque peut changer un resultat ou un affichage sans aucun
    message d'erreur. Ce test compare paquet par paquet ; il est volontairement ROUGE tant que la machine
    de demonstration n'est pas reinstallee (ANO-06 : Streamlit 1.64.0 au lieu de 1.66.1), car c'est un vrai
    defaut de qualification de cette machine, pas une limite du produit.

    Exigences : EX-16 (resultats reproductibles : environnement fige, ADR-0009), PA-02 (bibliotheques ML/DL).
    Critere : pour chaque ligne nom==version, importlib.metadata.version(nom) == version, a l'etiquette locale PEP 440
    pres (« 2.15.0+cpu » est conforme a « ==2.15.0 », comme pour pip : le fichier fige fixe la version, pas la
    variante de construction) ; le message liste TOUS les ecarts.
    """
    chemin = os.path.join(RACINE_DEPOT, "requirements-lock.txt")
    if not os.path.exists(chemin):
        pytest.skip("requirements-lock.txt absent : environnement non fige")
    couples = lire_versions_figees(chemin)
    assert len(couples) > 10, f"seulement {len(couples)} versions lues dans requirements-lock.txt"
    ecarts = []
    for nom, attendue in couples:
        installee = version_installee(nom)
        # PEP 440 : « nom==2.15.0 » accepte une version locale « 2.15.0+cpu » (meme version publiee, roue
        # construite pour le processeur seul, celle que l'integration continue installe) ; pip la juge conforme
        # au fichier fige. On compare donc la version publiee, sans l'etiquette locale, sauf si le fichier en fixe une.
        version_comparee = installee
        if installee is not None and "+" not in attendue:
            version_comparee = installee.split("+")[0]
        if installee is None:
            ecarts.append(f"{nom} : attendu {attendue}, ABSENT")
        elif version_comparee != attendue:
            ecarts.append(f"{nom} : attendu {attendue}, installe {installee}")
    assert len(ecarts) == 0, (
        f"{len(ecarts)} ecart(s) entre cette machine et requirements-lock.txt :\n" + "\n".join(ecarts)
        + "\nCorrection : pip install -r requirements-lock.txt (dans le .venv du projet)."
    )


# ===================================================================================================
# QUA-A04 : temps de reponse sur cette machine (exigence EX-23)
# ===================================================================================================

# objectif d'EX-23 : 200 ms au 95e centile pour preparer un moteur et predire (scripts/mesurer_performances.py)
OBJECTIF_LATENCE_MS = 200.0
# nombre d'appels chronometres (un appel de chauffe s'y ajoute, non compte)
NB_APPELS_LATENCE = 40


def test_qua_a04_latence_au_95e_centile_sous_200_ms(inference_fd001):
    """
    QUA-A04 - Sur cette machine, preparer un moteur et predire prend au plus 200 ms au 95e centile, par modele.

    Protocole repris d'EX-23 (scripts/mesurer_performances.py) : calcul sur un coeur, temps de la preparation
    commune + temps du modele, tels que les rend `predire_au_cycle`. Moteur 1 de FD001, 40 appels a des cycles
    varies (1 a 31, plusieurs passages), plus un premier appel de chauffe exclu (il remplit les caches).
    A lancer sur une machine au repos : un autre calcul lourd en parallele fausse la mesure.

    Exigences : EX-23.
    Critere : pour chaque modele disponible, 95e centile de (temps_preparation_ms + temps_ms[modele]) <= 200 ms.
    """
    # un coeur de calcul, comme pour la mesure d'EX-23
    reglages = inf.configurer_calcul_un_coeur()
    mesures = inf.mesures_moteur_test("FD001", MOTEUR_SAIN)["mesures"]
    modeles = list(inference_fd001["modeles"].keys())
    if len(modeles) == 0:
        pytest.skip(f"aucun modele de FD001 disponible (lancer {COMMANDE_PREPARATION})")
    nb_cycles = len(mesures)

    # appel de chauffe, non compte
    inf.predire_au_cycle(inference_fd001, mesures, nb_cycles, modeles=modeles)

    # 40 appels chronometres, cycles 1, 2, ..., nb_cycles, puis on recommence
    durees = {}
    for modele in modeles:
        durees[modele] = []
    for rang in range(NB_APPELS_LATENCE):
        cycle = (rang % nb_cycles) + 1
        resultat = inf.predire_au_cycle(inference_fd001, mesures, cycle, modeles=modeles)
        for modele in modeles:
            durees[modele].append(resultat["temps_preparation_ms"] + resultat["temps_ms"][modele])

    # 95e centile par modele (interpolation lineaire, comme numpy.percentile dans scripts/mesurer_performances.py)
    lignes = []
    trop_lents = []
    for modele in modeles:
        p95 = float(np.percentile(durees[modele], 95))
        mediane = float(np.median(durees[modele]))
        lignes.append(f"{modele} : mediane {mediane:.1f} ms, p95 {p95:.1f} ms")
        if p95 > OBJECTIF_LATENCE_MS:
            trop_lents.append(modele)
    resume = (f"{NB_APPELS_LATENCE} appels, coeurs torch {reglages['torch_coeurs']}, objectif {OBJECTIF_LATENCE_MS:.0f} ms :\n"
              + "\n".join(lignes))
    print(resume)
    assert len(trop_lents) == 0, f"Modeles au-dessus de l'objectif : {trop_lents}\n{resume}"


# ===================================================================================================
# QUA-A05 : test « MCAS » : une panne de capteur combinee a une situation reelle
# ===================================================================================================

# modele retenu (ensemble de 5 LSTM) et modele a arbres de reference (qui sert aussi a choisir les capteurs)
MODELE_RETENU = "lstm"
MODELE_ARBRES = "xgboost_phase3"
# le capteur se fige 30 vols avant la fin de l'historique
VOLS_FIGES = 30


def capteurs_les_plus_influents(inference, nombre):
    """
    Les `nombre` capteurs les plus influents de XGBoost (importance globale, valeurs de Shapley), numero de cycle exclu.

    Le numero de cycle (`time_cycles`) n'est pas un capteur : il ne peut pas tomber en panne, on l'ecarte.

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    nombre : int
        Combien de capteurs garder.

    Returns
    -------
    list de str
        Noms de colonnes ("sensor_N"), du plus influent au moins influent.
    """
    # import ici : le module de l'explicabilite n'est utile qu'a ce test
    from src import explicabilite

    importance = explicabilite.importance_globale(inference, MODELE_ARBRES)
    if not importance["disponible"]:
        pytest.skip(importance["message"])
    capteurs = []
    for capteur in importance["importance"]["capteur"]:
        if capteur == "time_cycles":
            continue  # le numero de cycle n'est pas un capteur
        capteurs.append(capteur)
        if len(capteurs) == nombre:
            break
    return capteurs


@pytest.mark.parametrize("nb_capteurs", [1, 3], ids=["1_capteur_fige", "3_capteurs_figes"])
def test_qua_a05_alerte_maintenue_capteurs_figes(inference_fd001, nb_capteurs):
    """
    QUA-A05 - Test « MCAS » : un moteur proche de la panne reste en alerte quand ses capteurs les plus influents se figent.

    Lecon du 737 MAX : une panne d'UN capteur, combinee a une situation reelle, n'avait jamais ete testee. Ici, la
    situation reelle est le moteur 34 de FD001 (vraie RUL 7 cycles au dernier vol, 203 vols) ; la panne est un
    capteur qui se bloque sur sa derniere valeur 30 vols avant la fin (le plus influent, puis les 3 plus influents
    selon XGBoost). On predit au dernier vol avec le modele retenu (ensemble de 5 LSTM) et avec XGBoost. Le
    critere a ete ecrit AVANT la mesure. Si les deux modeles ne sont pas d'accord sur l'alerte, c'est un signal
    utile (« redondance et vote ») : le message et la sortie du test donnent l'ecart.

    Exigences : CO-29 et IH-07 (alertes d'intervention au seuil de 30 cycles), CO-26 (capteurs les plus influents).
    Critere : la RUL predite par le modele retenu (lstm) reste <= 30 cycles (alerte maintenue).
    """
    exiger_modeles(inference_fd001, [MODELE_RETENU, MODELE_ARBRES])
    moteur = inf.mesures_moteur_test("FD001", MOTEUR_PROCHE_PANNE)
    mesures = moteur["mesures"]
    dernier_cycle = int(mesures["time_cycles"].iloc[-1])
    capteurs = capteurs_les_plus_influents(inference_fd001, nb_capteurs)

    # prediction sans panne, pour reference
    sain = inf.predire_au_cycle(inference_fd001, mesures, dernier_cycle, modeles=[MODELE_RETENU, MODELE_ARBRES])

    # panne : chaque capteur choisi garde sa valeur du cycle (dernier - 30) jusqu'a la fin
    en_panne = mesures
    for capteur in capteurs:
        en_panne = robustesse.figer_capteur(en_panne, capteur, dernier_cycle - VOLS_FIGES)
    panne = inf.predire_au_cycle(inference_fd001, en_panne, dernier_cycle, modeles=[MODELE_RETENU, MODELE_ARBRES])

    rul_lstm = float(panne["predictions"][MODELE_RETENU])
    rul_xgb = float(panne["predictions"][MODELE_ARBRES])
    # « redondance et vote » : chaque modele declenche-t-il l'alerte ?
    alerte_lstm = rul_lstm <= SEUIL_ALERTE
    alerte_xgb = rul_xgb <= SEUIL_ALERTE
    desaccord = alerte_lstm != alerte_xgb
    resume = (
        f"moteur {MOTEUR_PROCHE_PANNE} (vraie RUL {moteur['rul_finale']:.0f}), capteurs figes {capteurs} "
        f"{VOLS_FIGES} vols avant la fin :\n"
        f"  sans panne : lstm {sain['predictions'][MODELE_RETENU]:.1f}, xgboost {sain['predictions'][MODELE_ARBRES]:.1f}\n"
        f"  en panne   : lstm {rul_lstm:.1f}, xgboost {rul_xgb:.1f} ; ecart lstm-xgboost {abs(rul_lstm - rul_xgb):.1f} cycles\n"
        f"  alerte (<= {SEUIL_ALERTE:.0f}) : lstm {alerte_lstm}, xgboost {alerte_xgb}, desaccord {desaccord}"
    )
    print(resume)
    assert alerte_lstm, f"Alerte perdue par le modele retenu :\n{resume}"


# ===================================================================================================
# QUA-A06 : le service web demarre sur cette plateforme
# ===================================================================================================

def test_qua_a06_le_service_demarre_et_repond(tmp_path):
    """
    QUA-A06 - Le service web (API FastAPI) demarre sur cette plateforme et repond sur /sante et sur /docs.

    Lecon d'Ariane 5 : le service a ete construit et essaye dans une image Docker Linux (job `image` de
    l'integration continue) ; on le redemarre ici, sous la plateforme de demonstration, sans reseau (TestClient
    appelle l'application directement). Sous Windows, le statut attendu est « degrade » et non « ok » : les 4
    modeles XGBoost « sans origine » ne se relisent pas (ANO-02), /sante les declare illisibles au lieu de planter.

    Exigences : EX-20 (plateforme : API), CO-31 (mettre les predictions a disposition).
    Critere : GET /sante -> 200 avec statut « ok » ou « degrade » (sous Windows : « degrade », avec les modeles
    XGBoost sans origine dans « illisibles ») ; GET /docs -> 200.
    """
    # import ici : le chargement de l'API ne concerne que ce test
    from fastapi.testclient import TestClient
    from api import principal

    client = TestClient(principal.app)
    reponse = client.get("/sante")
    assert reponse.status_code == 200, f"/sante repond {reponse.status_code} : {reponse.text[:500]}"
    contenu = reponse.json()
    assert contenu["statut"] in ("ok", "degrade"), f"statut inattendu : {contenu['statut']}"
    print(f"/sante : statut {contenu['statut']}, remarques {contenu['remarques']}")

    if sys.platform == "win32":
        # ANO-02 : sous Windows, /sante doit signaler les XGBoost sans origine comme illisibles, d'ou « degrade »
        illisibles_sans = contenu["illisibles"][principal.MODE_SANS_ORIGINE]
        xgboost_illisibles = []
        for sous_jeu in illisibles_sans:
            if "xgboost_sans_origine" in illisibles_sans[sous_jeu]:
                xgboost_illisibles.append(sous_jeu)
        assert contenu["statut"] == "degrade", "sous Windows, ANO-02 devrait rendre le service « degrade »"
        assert len(xgboost_illisibles) > 0, f"« degrade » sans XGBoost sans origine illisible : {contenu['remarques']}"

    documentation = client.get("/docs")
    assert documentation.status_code == 200, f"/docs repond {documentation.status_code}"
