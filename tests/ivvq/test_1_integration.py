"""
IVVQ, lettre I : INTEGRATION. Les composants assembles fonctionnent-ils ensemble ?

Pour un non-specialiste : chaque brique du produit (lecture d'un fichier de mesures, preparation des donnees,
modeles, journal, boite de la GMAO simulee, fichiers de predictions, API web, image Docker) a ses propres tests
unitaires ailleurs dans tests/. Un test d'integration ne reteste pas une brique seule : il branche la sortie d'une
brique sur l'entree de la suivante, comme dans le produit reel, et verifie que rien ne se perd ni ne se deforme a la
jointure (un nom de colonne, un port, un format, un arrondi). Une erreur d'integration typique : deux briques
justes separement, mais qui ne parlent pas la meme langue (cf. Ariane 5, vol 501 : un composant reutilise tel quel
dans un nouvel assemblage).

Tests de ce fichier (A = automatique, pour ne pas les confondre avec les fiches humaines INT-01, INT-02...
de docs/recette/ivvq/1_integration.md) :

- INT-A01 : chaine complete fichier utilisateur -> lecture -> prediction -> journal -> boite de la GMAO simulee.
- INT-A02 : contrat des fichiers de predictions ecrit puis relu sans perte (l'ecriture n'avait aucun test).
- INT-A03 : trois chemins (fonction de l'application, POST /predire, POST /predire/fichier), une meme RUL.
- INT-A04 : assemblage Docker coherent, controle statique (ports, adresse de l'API, sonde, fichiers embarques).

Pas de INT-A05 : l'autre jointure reperee a la lecture (la page « Estimer un nouveau moteur » qui appelle l'API
distante) est deja testee de bout en bout par tests/test_page_estimer.py::test_avec_une_api_distante_le_calcul_passe_par_l_api.
"""

import datetime
import fnmatch
import os
import re

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from src import alertes
from src import contrat_predictions as cp
from src import inference as inf
from src import journal
from api import principal
from tests.ivvq.conftest import (
    COMMANDE_PREPARATION,
    MOTEUR_PROCHE_PANNE,
    MOTEUR_SAIN,
    RACINE_DEPOT,
    SEUIL_ALERTE,
)
from tests.test_entrees_invalides import texte_moteur  # ecrit un moteur du jeu de test au format C-MAPSS brut


# ---------------------------------------------------------------------------------------------------
# Outils communs
# ---------------------------------------------------------------------------------------------------

def exiger_au_moins_un_modele(inference):
    """
    Saute le test (avec la commande a lancer) si aucun modele « origine connue » de FD001 n'est disponible.

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    """
    if len(inference["modeles"]) == 0:
        pytest.skip(f"aucun modele de FD001 disponible (lancer {COMMANDE_PREPARATION})")


def lire_jsonl(chemin):
    """
    Relit TOUTES les lignes d'un fichier JSON Lines du journal (pas seulement les n dernieres).

    Parameters
    ----------
    chemin : str
        Le fichier (journal d'evenements ou boite de la GMAO).

    Returns
    -------
    list de dict
        Les evenements, dans l'ordre d'ecriture ; liste vide si le fichier n'existe pas.
    """
    # on passe par la fonction du produit, avec un n tres grand : on lit donc tout le fichier
    return journal.lire_derniers(n=1_000_000, chemin=chemin)


# ---------------------------------------------------------------------------------------------------
# INT-A01 : fichier utilisateur -> GMAO
# ---------------------------------------------------------------------------------------------------

def test_int_a01_chaine_fichier_jusqu_a_la_gmao(inference_fd001):
    """
    INT-A01 : le fichier d'un moteur proche de la panne traverse toute la chaine (lecture, prediction, journal) et
    chaque alerte arrive dans la boite de la GMAO simulee avec le bon statut.

    Exigences : IH-07, CO-29, PA-03.
    Critère : moteur 34 de FD001 (vraie RUL 7 au dernier cycle, seuil 30) ; au moins un modele en alerte ; la boite
    de la GMAO contient exactement une ligne par modele dont la RUL predite est <= 30, toutes au statut
    « alerte correcte », et aucune pour les autres modeles ; le journal d'evenements contient une prediction par modele
    au dernier cycle, avec la RUL predite arrondie a 0,01 cycle.
    """
    exiger_au_moins_un_modele(inference_fd001)

    # 1. le fichier tel qu'un utilisateur le deposerait : texte C-MAPSS brut, tous les cycles du moteur 34
    texte = texte_moteur("FD001", MOTEUR_PROCHE_PANNE)

    # 2. lecture et validation par la fonction de l'application (controle de plage du train de FD001)
    mesures = inf.lire_fichier_mesures(texte, "FD001")
    dernier_cycle = int(mesures["time_cycles"].max())
    assert dernier_cycle == 203, "le moteur 34 de FD001 a 203 cycles observes"

    # 3. la vraie RUL a chaque cycle, depuis RUL_FD001.txt (via la fonction de l'application)
    reference = inf.mesures_moteur_test("FD001", MOTEUR_PROCHE_PANNE)
    verite = inf.verite_moteur(reference["mesures"], reference["rul_finale"])
    ligne_finale = verite[verite["time_cycles"] == dernier_cycle]
    rul_vraie = float(ligne_finale["rul_vraie"].iloc[0])
    assert rul_vraie == 7.0, "vraie RUL du moteur 34 au dernier cycle : 7 (RUL_FD001.txt)"

    # 4. prediction au dernier cycle, journalisee (moteur donne, comme la page « Tester un moteur »)
    nom_moteur = f"FD001-{MOTEUR_PROCHE_PANNE}"
    resultat = inf.predire_au_cycle(inference_fd001, mesures, dernier_cycle, moteur=nom_moteur)
    predictions = resultat["predictions"]

    # 5. une decision d'alerte par modele, envoyee a la GMAO simulee (src/journal.py)
    attendus_en_alerte = []
    for modele in predictions:
        declenchee = journal.enregistrer_alerte("FD001", nom_moteur, dernier_cycle, modele,
                                                predictions[modele], rul_vraie, SEUIL_ALERTE)
        # la decision rendue doit etre exactement la regle du seuil
        assert declenchee == (predictions[modele] <= SEUIL_ALERTE), f"decision d'alerte incoherente pour {modele}"
        if declenchee:
            attendus_en_alerte.append(modele)

    # sans aucune alerte, la jointure journal -> GMAO ne serait pas exercee : le scenario serait vide
    assert len(attendus_en_alerte) >= 1, f"aucun modele en alerte a 7 cycles de la panne : {predictions}"

    # 6. la boite de la GMAO : une ligne par modele en alerte, au bon statut, rien pour les autres
    boite = lire_jsonl(journal.chemin_boite_gmao())
    modeles_dans_la_boite = []
    for evenement in boite:
        assert evenement["type"] == "alerte"
        assert evenement["sous_jeu"] == "FD001"
        assert evenement["moteur"] == nom_moteur
        assert evenement["cycle"] == dernier_cycle
        assert evenement["seuil"] == SEUIL_ALERTE
        # vraie RUL 7 <= 30 et RUL predite <= 30 : c'est une alerte justifiee
        assert evenement["statut"] == alertes.STATUT_ALERTE_CORRECTE, evenement
        modeles_dans_la_boite.append(evenement["modele"])
    assert sorted(modeles_dans_la_boite) == sorted(attendus_en_alerte)

    # 7. le journal d'evenements : une prediction par modele (avec sa RUL), puis les alertes
    evenements = lire_jsonl(journal.chemin_evenements())
    rul_journalisees = {}
    nb_alertes_journal = 0
    for evenement in evenements:
        if evenement["type"] == "prediction":
            assert evenement["moteur"] == nom_moteur
            assert evenement["cycle"] == dernier_cycle
            rul_journalisees[evenement["modele"]] = evenement["rul_predite"]
        if evenement["type"] == "alerte":
            nb_alertes_journal = nb_alertes_journal + 1
    assert sorted(rul_journalisees.keys()) == sorted(predictions.keys())
    for modele in predictions:
        # le journal arrondit a 2 decimales : on compare donc a 0,005 pres
        assert rul_journalisees[modele] == pytest.approx(predictions[modele], abs=0.005)
    # chaque alerte de la GMAO est aussi dans le journal d'evenements (meme ligne, deux fichiers)
    assert nb_alertes_journal == len(attendus_en_alerte)


# ---------------------------------------------------------------------------------------------------
# INT-A02 : contrat de predictions, ecriture puis relecture
# ---------------------------------------------------------------------------------------------------

def test_int_a02_contrat_de_predictions_ecrit_puis_relu(inference_fd001, tmp_path):
    """
    INT-A02 : des predictions XGBoost de moteurs de test, ecrites au format du contrat (src/contrat_predictions.py),
    se relisent sans perte et leurs metriques se recalculent a l'identique.

    Exigences : DO-05, CO-31.
    Critère : 3 moteurs de FD001 (1, 2 et 34), les 10 derniers cycles de chacun ; apres ecriture dans un dossier
    temporaire, le tableau relu est egal a l'ecrit (ecart <= 1e-9), il passe `valider_predictions`, les 7 metriques
    de test des metadonnees sont jugees coherentes par `verifier_coherence`, les metadonnees relues contiennent toutes
    les cles obligatoires plus version_contrat, nb_lignes = 30 et nb_moteurs = 3, et `lister_predictions` trouve le fichier.
    """
    exiger_modeles_local = ["xgboost_phase3"]
    for modele in exiger_modeles_local:
        if modele not in inference_fd001["modeles"]:
            pytest.skip(f"modele {modele} de FD001 indisponible (lancer {COMMANDE_PREPARATION})")

    # 1. predictions par la chaine de l'application (predire_trajectoire), quelques cycles par moteur pour rester court
    moteurs = [MOTEUR_SAIN, 2, MOTEUR_PROCHE_PANNE]
    nb_cycles_gardes = 10
    morceaux = []
    rul_finales = {}
    for moteur in moteurs:
        donnees = inf.mesures_moteur_test("FD001", moteur)
        dernier = donnees["nb_cycles"]
        cycles = list(range(dernier - nb_cycles_gardes + 1, dernier + 1))
        trajectoire = inf.predire_trajectoire(inference_fd001, donnees["mesures"], cycles=cycles,
                                              modeles=["xgboost_phase3"])
        morceau = pd.DataFrame()
        morceau["unit_number"] = [moteur] * len(trajectoire)
        morceau["time_cycles"] = trajectoire["time_cycles"].astype(int)
        morceau["rul_predite"] = trajectoire["xgboost_phase3"].astype(float)
        morceaux.append(morceau)
        rul_finales[moteur] = donnees["rul_finale"]
    tableau = pd.concat(morceaux, ignore_index=True)

    # 2. colonnes du contrat : vraie RUL (fonction du contrat) et regime (FD001 n'a qu'un regime : 0)
    tableau = cp.calculer_rul_vraie(tableau, rul_finales)
    tableau["regime"] = 0

    # 3. metadonnees : metriques calculees par la fonction du contrat, autres champs remplis pour ce test
    metadonnees = {}
    metadonnees["sous_jeu"] = "FD001"
    metadonnees["modele"] = "xgboost_phase3"
    metadonnees["nom_affiche"] = cp.MODELES_CONNUS["xgboost_phase3"]
    metadonnees["famille"] = "arbres"
    metadonnees["metriques_test"] = cp.metriques_dernier_cycle(tableau)
    metadonnees["metriques_validation"] = {}
    metadonnees["protocole_validation"] = "test d'integration IVVQ INT-A02 (aucune validation)"
    metadonnees["duree_entrainement_s"] = 0.0
    metadonnees["date"] = datetime.date.today().isoformat()
    metadonnees["source"] = "tests/ivvq/test_1_integration.py"

    # 4. ecriture dans un dossier temporaire (jamais dans sorties/predictions/)
    dossier = str(tmp_path / "predictions")
    chemin_csv, chemin_json = cp.ecrire_predictions(tableau, metadonnees, dossier=dossier)
    assert os.path.exists(chemin_csv)
    assert os.path.exists(chemin_json)

    # 5. relecture par les fonctions du contrat
    relu, meta_relue = cp.lire_predictions("FD001", "xgboost_phase3", dossier=dossier)
    cp.valider_predictions(relu)  # leve une ValueError si le contrat n'est plus respecte

    # 6. egalite de l'ecrit et du relu (meme ordre : l'ecriture trie par moteur puis cycle)
    attendu = tableau.sort_values(["unit_number", "time_cycles"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(relu[cp.COLONNES_OBLIGATOIRES], attendu[cp.COLONNES_OBLIGATOIRES],
                                  check_dtype=False, check_exact=False, atol=1e-9, rtol=0)

    # 7. les metriques des metadonnees se recalculent depuis le fichier relu
    coherence = cp.verifier_coherence(relu, meta_relue)
    for position in range(len(coherence)):
        ligne = coherence.iloc[position]
        assert bool(ligne["coherent"]), f"metrique incoherente apres relecture : {ligne.to_dict()}"

    # 8. metadonnees completes, avec les champs ajoutes a l'ecriture
    for cle in cp.CLES_METADONNEES_OBLIGATOIRES:
        assert cle in meta_relue, f"cle {cle} absente des metadonnees relues"
    assert meta_relue["version_contrat"] == cp.VERSION_CONTRAT
    assert meta_relue["nb_lignes"] == len(moteurs) * nb_cycles_gardes
    assert meta_relue["nb_moteurs"] == len(moteurs)
    assert cp.lire_metadonnees("FD001", "xgboost_phase3", dossier=dossier) == meta_relue

    # 9. le fichier est vu par le lecteur du tableau de bord (liste des predictions disponibles)
    disponibles = cp.lister_predictions(dossier=dossier)  # un DataFrame : une ligne par (sous-jeu, modele) lisible
    assert len(disponibles) == 1, f"lister_predictions devrait trouver exactement 1 fichier : {disponibles}"
    assert disponibles["sous_jeu"].iloc[0] == "FD001"
    assert disponibles["modele"].iloc[0] == "xgboost_phase3"
    assert os.path.samefile(disponibles["chemin_predictions"].iloc[0], chemin_csv)


# ---------------------------------------------------------------------------------------------------
# INT-A03 : trois chemins, une meme reponse
# ---------------------------------------------------------------------------------------------------

def test_int_a03_trois_chemins_une_meme_rul(inference_fd001):
    """
    INT-A03 : pour le meme moteur, l'application, l'API en JSON et l'API par fichier televerse donnent la meme RUL
    pour chaque modele.

    Exigences : EX-20, CO-31.
    Critère : moteur 1 de FD001, mode origine connue, dernier cycle ; les trois chemins renvoient le meme ensemble de
    modeles, et chaque RUL est identique a 1e-6 cycle pres.
    """
    exiger_au_moins_un_modele(inference_fd001)

    # le meme moteur, ecrit une seule fois en texte (format accepte par les trois chemins)
    donnees = inf.mesures_moteur_test("FD001", MOTEUR_SAIN)
    texte = principal.mesures_en_texte(donnees["mesures"])

    # chemin 1 : la fonction de l'application (page « Tester un moteur »)
    mesures = inf.lire_fichier_mesures(texte, "FD001")
    application = inf.predire_au_cycle(inference_fd001, mesures, len(mesures))["predictions"]

    # chemin 2 : POST /predire, corps JSON
    client = TestClient(principal.app)
    reponse_json = client.post("/predire", json={"sous_jeu": "FD001", "origine_connue": True, "texte": texte})
    assert reponse_json.status_code == 200, reponse_json.text
    modeles_json = reponse_json.json()["modeles"]

    # chemin 3 : POST /predire/fichier, fichier televerse (multipart), comme la page « Estimer un nouveau moteur »
    reponse_fichier = client.post("/predire/fichier",
                                  files={"fichier": ("moteur_1.txt", texte, "text/plain")},
                                  data={"sous_jeu": "FD001", "origine_connue": "true"})
    assert reponse_fichier.status_code == 200, reponse_fichier.text
    modeles_fichier = reponse_fichier.json()["modeles"]

    # memes modeles des trois cotes
    assert sorted(modeles_json.keys()) == sorted(application.keys())
    assert sorted(modeles_fichier.keys()) == sorted(application.keys())

    # meme RUL des trois cotes, modele par modele
    for modele in application:
        assert modeles_json[modele]["rul"] == pytest.approx(application[modele], abs=1e-6), modele
        assert modeles_fichier[modele]["rul"] == pytest.approx(application[modele], abs=1e-6), modele


# ---------------------------------------------------------------------------------------------------
# INT-A04 : assemblage Docker (controle statique)
# ---------------------------------------------------------------------------------------------------

def lire_texte(chemin_relatif):
    """
    Lit un fichier texte du depot (saute le test s'il n'existe pas).

    Parameters
    ----------
    chemin_relatif : str
        Chemin depuis la racine du depot.

    Returns
    -------
    str
        Le contenu du fichier.
    """
    chemin = os.path.join(RACINE_DEPOT, chemin_relatif)
    if not os.path.exists(chemin):
        pytest.skip(f"{chemin_relatif} absent du depot")
    with open(chemin, encoding="utf-8") as fichier:
        return fichier.read()


def motifs_dockerignore(texte):
    """
    Extrait les motifs d'un .dockerignore (une ligne par motif, commentaires et lignes vides ignores).

    Parameters
    ----------
    texte : str
        Le contenu du fichier.

    Returns
    -------
    list de str
        Les motifs, dans l'ordre (un motif qui commence par « ! » reintegre ce qu'il designe).
    """
    motifs = []
    for ligne in texte.splitlines():
        propre = ligne.strip()
        if propre == "" or propre.startswith("#"):
            continue
        # Docker accepte les motifs entre guillemets dans certains fichiers (ex. "* 2") : on retire les guillemets
        propre = propre.strip('"')
        motifs.append(propre.strip("/"))
    return motifs


def segments_correspondent(segments_motif, segments_chemin):
    """
    Dit si un motif Docker, decoupe par « / », designe exactement un chemin decoupe par « / ».

    Regles de Docker reproduites : « * » et « ? » ne traversent pas un « / » (comparaison segment par segment) ;
    « ** » remplace zero, un ou plusieurs segments.

    Parameters
    ----------
    segments_motif : list de str
        Le motif, segment par segment.
    segments_chemin : list de str
        Le chemin, segment par segment.

    Returns
    -------
    bool
        Vrai si le motif designe ce chemin.
    """
    if len(segments_motif) == 0:
        return len(segments_chemin) == 0
    premier = segments_motif[0]
    if premier == "**":
        # « ** » avale 0, 1, 2... segments du chemin
        for nombre in range(len(segments_chemin) + 1):
            if segments_correspondent(segments_motif[1:], segments_chemin[nombre:]):
                return True
        return False
    if len(segments_chemin) == 0:
        return False
    if not fnmatch.fnmatchcase(segments_chemin[0], premier):
        return False
    return segments_correspondent(segments_motif[1:], segments_chemin[1:])


def est_exclu_par_docker(chemin_relatif, motifs):
    """
    Dit si un fichier du depot est exclu de l'image par les motifs d'un .dockerignore.

    Un fichier est exclu si un motif designe le fichier lui-meme OU l'un de ses dossiers parents ; le dernier motif
    qui s'applique l'emporte (un motif « !... » reintegre).

    Parameters
    ----------
    chemin_relatif : str
        Chemin du fichier depuis la racine, separe par « / ».
    motifs : list de str
        Les motifs du .dockerignore.

    Returns
    -------
    bool
        Vrai si le fichier n'entre pas dans l'image.
    """
    segments = chemin_relatif.split("/")
    exclu = False
    for motif in motifs:
        reintegre = motif.startswith("!")
        motif_nu = motif.lstrip("!")
        segments_motif = motif_nu.split("/")
        # le motif s'applique-t-il au fichier ou a l'un de ses dossiers parents ?
        s_applique = False
        for longueur in range(1, len(segments) + 1):
            if segments_correspondent(segments_motif, segments[:longueur]):
                s_applique = True
        if s_applique:
            exclu = not reintegre
    return exclu


def fichiers_versionnes_sous(dossier_relatif):
    """
    Liste les fichiers presents sous un dossier du depot (chemins relatifs separes par « / »).

    Parameters
    ----------
    dossier_relatif : str
        Le dossier, depuis la racine du depot.

    Returns
    -------
    list de str
        Les chemins relatifs des fichiers (liste vide si le dossier n'existe pas).
    """
    fichiers = []
    racine = os.path.join(RACINE_DEPOT, dossier_relatif)
    for dossier, sous_dossiers, noms in os.walk(racine):
        # on ne descend pas dans les caches Python (exclus de l'image, sans effet sur le service)
        if "__pycache__" in sous_dossiers:
            sous_dossiers.remove("__pycache__")
        for nom in noms:
            complet = os.path.join(dossier, nom)
            relatif = os.path.relpath(complet, RACINE_DEPOT).replace(os.sep, "/")
            fichiers.append(relatif)
    return fichiers


def morceaux_commande_cmd(dockerfile):
    """
    Decoupe la ligne CMD du Dockerfile en morceaux, qu'elle soit en forme exec ou en forme shell.

    Forme exec : `CMD ["uvicorn", "api.principal:app", "--port", "7860"]` (une liste YAML valide, lue comme telle).
    Forme shell : `CMD exec uvicorn api.principal:app --port ${PORT:-7860}` (decoupee sur les espaces ; le mot « exec »
    du shell reste dans la liste, il est sans effet sur la recherche de `--port`).

    Parameters
    ----------
    dockerfile : str
        Le texte du Dockerfile.

    Returns
    -------
    list of str
        Les morceaux de la commande.
    """
    cmd = re.search(r"^CMD\s+(.+)$", dockerfile, re.MULTILINE)
    assert cmd is not None, "pas de ligne CMD dans le Dockerfile"
    texte = cmd.group(1).strip()
    # forme exec : la liste entre crochets est une liste YAML valide
    if texte.startswith("["):
        return yaml.safe_load(texte)
    # forme shell : on coupe sur les espaces
    return texte.split()


def resoudre_port(valeur, port_env):
    """
    Donne le port reel d'une valeur de `--port` : un nombre, `${PORT:-N}`, `${PORT}` ou `$PORT`.

    Parameters
    ----------
    valeur : str
        Le texte qui suit `--port` dans la commande.
    port_env : str or None
        La valeur de la ligne `ENV PORT=...` du Dockerfile, ou None s'il n'y en a pas.

    Returns
    -------
    tuple
        (port resolu, defaut N de `${PORT:-N}` ou None). Sans `ENV PORT`, `${PORT:-N}` vaut N ; sans `ENV PORT`,
        `${PORT}` ou `$PORT` ne se resolvent pas : le test echoue.
    """
    avec_defaut = re.fullmatch(r"\$\{PORT:-(\d+)\}", valeur)
    if avec_defaut is not None:
        defaut = avec_defaut.group(1)
        if port_env is not None:
            return port_env, defaut
        return defaut, defaut
    sans_defaut = re.fullmatch(r"\$\{PORT\}|\$PORT", valeur)
    if sans_defaut is not None:
        assert port_env is not None, "CMD lit $PORT mais le Dockerfile n'a pas de ligne ENV PORT"
        return port_env, None
    assert re.fullmatch(r"\d+", valeur) is not None, f"valeur de --port illisible : {valeur}"
    return valeur, None


def test_int_a04_assemblage_docker_coherent():
    """
    INT-A04 : les fichiers Docker s'emboitent : meme port partout, l'interface trouve l'API sous le nom que sa page
    lit, les sondes visent des adresses qui existent, et l'image embarque les modeles et le code dont l'API a besoin.

    Exigences : EX-24.
    Critère : controle statique (Docker n'a jamais ete lance sur cette machine) ; le port de EXPOSE = celui de CMD =
    celui de la sonde HEALTHCHECK du Dockerfile = celui publie et sonde par le service « api » de docker-compose.yml ;
    le service « app » a AERO_PREDICT_API_URL = http://api:<ce port>, nom de variable identique a celui de
    app/vues/estimer.py ; l'adresse sondee (/sante) est une route de l'API ; le port de Streamlit (commande du service
    « app ») est celui publie et sonde ; aucun fichier de models/04h/, models/sans_origine/, src/, api/, app/, data/
    ni requirements-lock.txt n'est exclu par .dockerignore (models/origine_connue/ compris).

    Les deux formes de CMD sont lues : la forme exec (`CMD ["uvicorn", ..., "--port", "7860"]`, liste YAML) et la forme
    shell (`CMD exec uvicorn ... --port ${PORT:-7860}`, decoupee sur les espaces), avec `${PORT:-N}`, `${PORT}` et
    `$PORT` resolus par la ligne `ENV PORT` (sans elle, `${PORT:-N}` vaut N). Controle ajoute : si le Dockerfile a une
    ligne `ENV PORT`, sa valeur doit egaler EXPOSE, comme le defaut N de `${PORT:-N}` dans CMD. La sonde HEALTHCHECK
    peut avoir un port ecrit en dur ou lu dans PORT avec un defaut (`(os.environ.get('PORT') or '7860')`) : le port
    resolu, et le defaut quand il y en a un, doivent egaler EXPOSE.
    """
    dockerfile = lire_texte("Dockerfile")
    compose = yaml.safe_load(lire_texte("docker-compose.yml"))

    # 1. Dockerfile : port de EXPOSE, de ENV PORT, de CMD et de la sonde
    expose = re.search(r"^EXPOSE\s+(\d+)", dockerfile, re.MULTILINE)
    assert expose is not None, "pas de ligne EXPOSE dans le Dockerfile"
    port_api = expose.group(1)
    env_port = re.search(r"^ENV\s+PORT[=\s]+(\d+)", dockerfile, re.MULTILINE)
    port_env = None
    if env_port is not None:
        port_env = env_port.group(1)
        assert port_env == port_api, "ENV PORT different de celui de EXPOSE"
    morceaux_cmd = morceaux_commande_cmd(dockerfile)
    assert "api.principal:app" in morceaux_cmd, "CMD ne lance pas l'API api.principal:app"
    position_port = morceaux_cmd.index("--port")
    port_cmd, defaut_cmd = resoudre_port(morceaux_cmd[position_port + 1], port_env)
    assert port_cmd == port_api, "port de CMD different de celui de EXPOSE"
    if defaut_cmd is not None:
        assert defaut_cmd == port_api, "defaut de ${PORT:-N} dans CMD different de celui de EXPOSE"
    # sonde : port ecrit en dur, ou lu dans PORT avec un defaut
    sonde_dure = re.search(r"HEALTHCHECK.*?urlopen\('http://127\.0\.0\.1:(\d+)(/[^']*)'", dockerfile, re.DOTALL)
    sonde_env = re.search(
        r"HEALTHCHECK.*?urlopen\('http://127\.0\.0\.1:' \+ \(os\.environ\.get\('PORT'\) or '(\d+)'\) \+ '(/[^']*)'",
        dockerfile, re.DOTALL)
    assert sonde_dure is not None or sonde_env is not None, "sonde HEALTHCHECK introuvable dans le Dockerfile"
    if sonde_dure is not None:
        sonde_docker = sonde_dure
        port_sonde = sonde_dure.group(1)
    else:
        sonde_docker = sonde_env
        # le defaut de la sonde est egal a EXPOSE, et le port lu dans PORT (ENV PORT, deja egal a EXPOSE) aussi
        assert sonde_env.group(1) == port_api, "defaut de la sonde HEALTHCHECK different de celui de EXPOSE"
        port_sonde = port_api
        if port_env is not None:
            port_sonde = port_env
    assert port_sonde == port_api, "port de la sonde HEALTHCHECK different de celui de EXPOSE"

    # 2. docker-compose.yml, service api : port publie et sonde
    service_api = compose["services"]["api"]
    assert f"{port_api}:{port_api}" in service_api["ports"], "port publie du service api different du Dockerfile"
    sonde_api = " ".join(service_api["healthcheck"]["test"])
    resultat_sonde_api = re.search(r"http://127\.0\.0\.1:(\d+)(/[\w/-]*)", sonde_api)
    assert resultat_sonde_api is not None, "sonde du service api illisible"
    assert resultat_sonde_api.group(1) == port_api, "port sonde du service api different du Dockerfile"

    # 3. les adresses sondees existent dans l'API (routes de principal.app)
    routes = []
    for route in principal.app.routes:
        routes.append(getattr(route, "path", ""))
    assert sonde_docker.group(2) in routes, f"la sonde du Dockerfile vise {sonde_docker.group(2)}, absent des routes"
    assert resultat_sonde_api.group(2) in routes, f"la sonde du service api vise {resultat_sonde_api.group(2)}, absent des routes"

    # 4. service app : il trouve l'API sous le nom de service « api » et le port de l'API
    service_app = compose["services"]["app"]
    texte_estimer = lire_texte(os.path.join("app", "vues", "estimer.py"))
    variable = re.search(r'^VARIABLE_ENV_API\s*=\s*"([A-Z_]+)"', texte_estimer, re.MULTILINE)
    assert variable is not None, "VARIABLE_ENV_API introuvable dans app/vues/estimer.py"
    nom_variable = variable.group(1)
    assert nom_variable in service_app["environment"], f"{nom_variable} absente de l'environnement du service app"
    assert service_app["environment"][nom_variable] == f"http://api:{port_api}"
    assert service_app["depends_on"]["api"]["condition"] == "service_healthy"

    # 5. service app : port de Streamlit = port publie = port sonde
    commande_app = service_app["command"]
    port_app = commande_app[commande_app.index("--server.port") + 1]
    assert f"{port_app}:{port_app}" in service_app["ports"], "port publie du service app different de celui de Streamlit"
    sonde_app = " ".join(service_app["healthcheck"]["test"])
    assert f"127.0.0.1:{port_app}/" in sonde_app, "le service app sonde un autre port que celui de Streamlit"

    # 6. .dockerignore : rien de ce que l'API lit a l'execution n'est exclu de l'image
    motifs = motifs_dockerignore(lire_texte(".dockerignore"))
    necessaires = []
    for dossier in ["models/04h", "models/sans_origine", "models/origine_connue", "src", "api", "app", "data"]:
        trouves = fichiers_versionnes_sous(dossier)
        assert len(trouves) > 0, f"{dossier}/ est vide ou absent : rien a embarquer"
        for chemin in trouves:
            necessaires.append(chemin)
    necessaires.append("requirements-lock.txt")
    exclus = []
    for chemin in necessaires:
        if est_exclu_par_docker(chemin, motifs):
            exclus.append(chemin)
    assert exclus == [], f"fichiers necessaires exclus de l'image par .dockerignore : {exclus[:10]}"

    # 7. controle du controle : le meme calcul exclut bien ce que .dockerignore veut exclure (sinon l'etape 6 ne prouverait rien)
    # seul le Random Forest (241 Mo, non versionne) est hors de l'image ; XGBoost, LightGBM et la reference naive y sont
    assert est_exclu_par_docker("models/FD001__random_forest.joblib", motifs)
    assert not est_exclu_par_docker("models/FD001__xgboost_phase3.joblib", motifs)
    assert not est_exclu_par_docker("models/FD001__lightgbm.joblib", motifs)
    assert not est_exclu_par_docker("models/FD001__reference_naive.joblib", motifs)
    assert est_exclu_par_docker("tests/ivvq/test_1_integration.py", motifs)
    assert not est_exclu_par_docker("models/sans_origine/FD001__lightgbm_sans_origine.joblib", motifs)
