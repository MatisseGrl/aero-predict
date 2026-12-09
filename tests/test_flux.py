"""
Tests du flux simulé (scripts/simuler_flux.py, exigence EX-22).

Un vrai serveur (uvicorn, port libre) est lancé une seule fois pour le module ; les cas qui n'ont pas besoin de ce
serveur utilisent une fonction d'appel simulée qui CAPTURE ce qui est réellement envoyé (corps et en-têtes), ou un petit
serveur HTTP de test qui enregistre ce qui arrive par le réseau. Rien n'est écrit dans sorties/ : chaque test écrit dans
le dossier temporaire tmp_path.
"""

import http.client
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading

import pytest

RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOSSIER_SCRIPTS = os.path.join(RACINE_DEPOT, "scripts")
if DOSSIER_SCRIPTS not in sys.path:
    sys.path.insert(0, DOSSIER_SCRIPTS)

import simuler_flux as sf  # noqa: E402
import verifier_api as va  # noqa: E402


@pytest.fixture(scope="module")
def serveur():
    """Lance l'API une fois pour le module (fonctions de verifier_api, port libre) et renvoie son adresse ; l'arrête (kill en repli) à la fin."""
    port = va.port_libre()
    dossier = tempfile.TemporaryDirectory()
    processus = va.lancer_serveur_local(port, dossier.name, niveau_journal="warning")
    base = "http://127.0.0.1:" + str(port)
    try:
        va.attendre_sante(base, processus)
        yield base
    finally:
        processus.terminate()
        try:
            processus.wait(timeout=15)
        except subprocess.TimeoutExpired:
            processus.kill()  # le serveur ne s'arrête pas sur SIGTERM : on le force, sans laisser de processus orphelin
            processus.wait(timeout=15)
        dossier.cleanup()


@pytest.fixture(autouse=True)
def attentes(monkeypatch):
    """Remplace l'attente après un 429 par une liste : les tests n'attendent jamais vraiment, et peuvent lire les durées demandées."""
    liste = []
    monkeypatch.setattr(sf, "dormir", liste.append)
    return liste


def lire_jsonl(chemin):
    """Lit un fichier JSON Lines et renvoie la liste de ses objets."""
    objets = []
    with open(chemin, encoding="utf-8") as fichier:
        for ligne in fichier:
            objets.append(json.loads(ligne))
    return objets


def rejouer(serveur, tmp_path, options):
    """Lance `main` contre le serveur de test avec les options données ; renvoie (code de sortie, enregistrements)."""
    chemin = str(tmp_path / "flux.jsonl")
    code = sf.main(["--url", serveur, "--intervalle", "0", "--sortie", chemin] + options)
    return code, lire_jsonl(chemin)


# ---------------------------------------------------------------------------------------------------
# Contre le vrai serveur
# ---------------------------------------------------------------------------------------------------

def test_rejeu_sans_origine_sur_cinq_cycles(serveur, tmp_path):
    """Sans origine : 5 lignes, cycles croissants, RUL finies, fiabilité présente, et le serveur confirme cycle_final et nb_cycles_recus."""
    code, lignes = rejouer(serveur, tmp_path, ["--moteurs", "1", "--mode", "sans_origine", "--max-cycles", "5"])
    assert code == 0
    assert len(lignes) == 5
    assert [ligne["cycle"] for ligne in lignes] == [1, 2, 3, 4, 5]
    assert [ligne["nb_lignes"] for ligne in lignes] == [1, 2, 3, 4, 5]
    for ligne in lignes:
        assert ligne["statut_http"] == 200 and ligne["mode"] == "sans_origine" and ligne["temps_reponse_ms"] > 0
        assert ligne["etape"] == sf.ETAPE_PREDICTION
        assert ligne["fiabilite"] is not None
        # preuve côté serveur : ce que l'API dit avoir reçu est ce que le script a envoyé
        assert ligne["cycle_final"] == ligne["cycle"]
        assert ligne["nb_cycles_recus"] == ligne["nb_lignes"]
        for cle in ligne["modeles"]:
            rul = ligne["modeles"][cle]["rul"]
            assert rul >= 0 and rul < 1e6


def test_rejeu_origine_connue_sur_cinq_cycles(serveur, tmp_path):
    """Origine connue : 5 lignes, cycles croissants depuis 1, RUL finies, pas de fiabilité, cycle_final confirmé par le serveur."""
    code, lignes = rejouer(serveur, tmp_path, ["--moteurs", "1", "--mode", "origine_connue", "--max-cycles", "5"])
    assert code == 0
    assert [ligne["cycle"] for ligne in lignes] == [1, 2, 3, 4, 5]
    assert [ligne["nb_lignes"] for ligne in lignes] == [1, 2, 3, 4, 5]
    for ligne in lignes:
        assert ligne["mode"] == "origine_connue" and ligne["fiabilite"] is None
        assert ligne["cycle_final"] == ligne["cycle"] and ligne["nb_cycles_recus"] == ligne["nb_lignes"]
        assert len(ligne["modeles"]) > 0
        for cle in ligne["modeles"]:
            rul = ligne["modeles"][cle]["rul"]
            assert rul >= 0 and rul < 1e6


def test_suivi_sans_origine_qui_commence_au_cycle_20(serveur, tmp_path):
    """Avec --cycle-debut 20 : le premier envoi est le cycle 20, avec une seule ligne ; le serveur annonce le vrai cycle final."""
    code, lignes = rejouer(serveur, tmp_path, ["--moteurs", "1", "--cycle-debut", "20", "--max-cycles", "5"])
    assert code == 0
    assert [ligne["cycle"] for ligne in lignes] == [20, 21, 22, 23, 24]
    assert [ligne["nb_lignes"] for ligne in lignes] == [1, 2, 3, 4, 5]
    assert [ligne["cycle_final"] for ligne in lignes] == [20, 21, 22, 23, 24]


def test_le_pas_saute_des_cycles(serveur, tmp_path):
    """Avec --pas 3 et 7 cycles : 1, 4, 7 (le dernier tombe juste)."""
    code, lignes = rejouer(serveur, tmp_path, ["--moteurs", "1", "--pas", "3", "--max-cycles", "7"])
    assert code == 0
    assert [ligne["nb_lignes"] for ligne in lignes] == [1, 4, 7]


def test_moteur_inexistant_donne_le_code_1(serveur, tmp_path, capsys):
    """Un moteur qui n'existe pas : code 1, message clair (celui de l'API), et la ligne garde le VRAI statut HTTP (404), sans cycle fictif."""
    code, lignes = rejouer(serveur, tmp_path, ["--moteurs", "99999"])
    assert code == 1
    sortie = capsys.readouterr().out
    assert "ÉCHEC" in sortie and "99999" in sortie
    assert len(lignes) == 1 and lignes[0]["erreur"] is not None
    assert lignes[0]["etape"] == sf.ETAPE_LECTURE and lignes[0]["statut_http"] == 404
    assert lignes[0]["cycle"] is None and lignes[0]["nb_lignes"] is None


def test_cycle_de_debut_trop_grand_garde_le_statut_422(serveur, tmp_path):
    """Un suivi qui commence après la fin du moteur : l'API répond 422 à la lecture ; la ligne garde 422, pas un 0."""
    code, lignes = rejouer(serveur, tmp_path, ["--moteurs", "1", "--cycle-debut", "99999"])
    assert code == 1
    assert lignes[0]["etape"] == sf.ETAPE_LECTURE and lignes[0]["statut_http"] == 422


def test_service_injoignable_donne_le_code_1_sans_trace(tmp_path, capsys):
    """Aucun serveur sur le port : message clair, code 1, une seule tentative (le refus de connexion condamne tous les moteurs)."""
    chemin = str(tmp_path / "injoignable.jsonl")
    adresse = "http://127.0.0.1:" + str(va.port_libre())
    code = sf.main(["--url", adresse, "--moteurs", "1", "2", "--intervalle", "0", "--sortie", chemin])
    assert code == 1
    assert "ÉCHEC" in capsys.readouterr().out
    lignes = lire_jsonl(chemin)
    assert len(lignes) == 1 and lignes[0]["statut_http"] == 0 and lignes[0]["etape"] == sf.ETAPE_LECTURE


# ---------------------------------------------------------------------------------------------------
# Avec une API simulée qui capture ce qui est envoyé
# ---------------------------------------------------------------------------------------------------

def simuler_api(requetes, nb_cycles=3, reponse_post=None, reponse_get=None):
    """
    Fabrique une fonction d'appel simulée qui range chaque requête dans `requetes` et répond comme une API minimale.

    Parameters
    ----------
    requetes : list
        Liste à laquelle chaque requête (url, corps, entetes) est ajoutée.
    nb_cycles : int, optional
        Nombre de cycles de mesures renvoyés par GET /moteurs-test/{sous_jeu}/{numero}.
    reponse_post : callable, optional
        Fonction (corps) -> (code, texte) qui remplace la réponse de POST /predire.
    reponse_get : callable, optional
        Fonction (url) -> (code, texte) qui remplace la réponse de GET /moteurs-test/{sous_jeu}/{numero}.

    Returns
    -------
    callable
        Fonction (url, corps=None, entetes=None) -> (code, texte).
    """
    def appel(url, corps=None, entetes=None):
        """Capture la requête et répond : liste des moteurs, mesures (GET) ou prédiction (POST), comme le contrat de l'API."""
        requetes.append((url, corps, entetes))
        if url.endswith("/moteurs-test/FD001"):
            return 200, json.dumps({"sous_jeu": "FD001", "moteurs": [4, 7], "statuts": []})
        if corps is None:
            if reponse_get is not None:
                return reponse_get(url)
            mesures = []
            for cycle in range(1, nb_cycles + 1):
                mesures.append([1.0, float(cycle)] + [0.0] * 24)
            return 200, json.dumps({"mesures": mesures})
        if reponse_post is not None:
            return reponse_post(corps)
        reponse = {"modeles": {"lstm": {"rul": 50.0, "alerte": False, "intervalle": None}}, "fiabilite": None,
                   "cycle_final": int(corps["mesures"][-1][1]), "nb_cycles_recus": len(corps["mesures"])}
        return 200, json.dumps(reponse)
    return appel


def lancer(tmp_path, options, appel, nom="flux.jsonl"):
    """Lance `main` avec une API simulée ; renvoie (code de sortie, chemin du fichier JSON Lines)."""
    chemin = str(tmp_path / nom)
    code = sf.main(["--url", "http://exemple", "--intervalle", "0", "--sortie", chemin] + options, appel=appel)
    return code, chemin


def corps_post(requetes):
    """Renvoie les corps des requêtes POST capturées."""
    corps = []
    for requete in requetes:
        if requete[1] is not None:
            corps.append(requete[1])
    return corps


def test_la_phrase_de_statut_est_la_premiere_ligne_affichee(tmp_path, capsys):
    """« Flux SIMULÉ ... » est la toute première ligne affichée."""
    requetes = []
    lancer(tmp_path, [], simuler_api(requetes))
    premiere = capsys.readouterr().out.splitlines()[0]
    assert premiere == sf.PHRASE_STATUT and premiere.startswith("Flux SIMULÉ")


def test_les_corps_envoyes_sont_les_bons(tmp_path):
    """Chaque POST contient le sous-jeu, le mode, les lignes début..t (jamais le futur) et le seuil quand il est donné."""
    requetes = []
    code, _ = lancer(tmp_path, ["--moteurs", "1", "--seuil", "25", "--mode", "origine_connue"], simuler_api(requetes))
    assert code == 0
    corps = corps_post(requetes)
    assert len(corps) == 3
    for indice in range(3):
        assert corps[indice]["sous_jeu"] == "FD001" and corps[indice]["origine_connue"] is True
        assert corps[indice]["seuil_alerte"] == 25.0
        assert len(corps[indice]["mesures"]) == indice + 1
        assert corps[indice]["mesures"][-1][1] == float(indice + 1)  # la dernière ligne envoyée est le cycle t, rien après

    requetes = []
    lancer(tmp_path, ["--moteurs", "1"], simuler_api(requetes), nom="b.jsonl")
    for corps_un in corps_post(requetes):
        assert corps_un["origine_connue"] is False and "seuil_alerte" not in corps_un


def test_le_dernier_cycle_est_toujours_envoye(tmp_path):
    """49 cycles et --pas 10 : 1, 11, 21, 31, 41 et 49 (le dernier cycle du suivi n'est jamais sauté)."""
    requetes = []
    code, chemin = lancer(tmp_path, ["--moteurs", "1", "--pas", "10"], simuler_api(requetes, nb_cycles=49))
    assert code == 0
    assert [ligne["nb_lignes"] for ligne in lire_jsonl(chemin)] == [1, 11, 21, 31, 41, 49]


def test_cycle_final_et_nb_cycles_recus_viennent_de_l_api(tmp_path):
    """Les champs du serveur sont enregistrés tels quels : même si l'API répondait autre chose, c'est sa réponse qui est notée."""
    def reponse_post(corps):
        """Répond avec des valeurs volontairement différentes de ce qui a été envoyé."""
        return 200, json.dumps({"modeles": {}, "fiabilite": None, "cycle_final": 777, "nb_cycles_recus": 555})

    requetes = []
    code, chemin = lancer(tmp_path, ["--moteurs", "1", "--max-cycles", "1"], simuler_api(requetes, reponse_post=reponse_post))
    ligne = lire_jsonl(chemin)[0]
    assert ligne["cycle_final"] == 777 and ligne["nb_cycles_recus"] == 555 and ligne["cycle"] == 1 and ligne["nb_lignes"] == 1


def test_l_en_tete_de_cle_est_envoye(tmp_path, monkeypatch):
    """Avec --cle, X-API-Key part dans les en-têtes de chaque requête ; sans clé, aucun en-tête ; la variable d'environnement sert de repli."""
    monkeypatch.delenv(sf.VARIABLE_ENV_CLE, raising=False)
    requetes = []
    code, _ = lancer(tmp_path, ["--moteurs", "1", "--cle", "secret"], simuler_api(requetes), nom="a.jsonl")
    assert code == 0 and len(requetes) == 1 + 3  # une lecture des mesures, puis 3 prédictions
    for requete in requetes:
        assert requete[2] == {"X-API-Key": "secret"}

    requetes = []
    lancer(tmp_path, ["--moteurs", "1"], simuler_api(requetes), nom="b.jsonl")
    for requete in requetes:
        assert requete[2] is None

    monkeypatch.setenv(sf.VARIABLE_ENV_CLE, "depuis-env")
    requetes = []
    lancer(tmp_path, ["--moteurs", "1"], simuler_api(requetes), nom="c.jsonl")
    for requete in requetes:
        assert requete[2] == {"X-API-Key": "depuis-env"}


def test_tous_utilise_la_liste_des_moteurs_du_contrat(tmp_path):
    """--tous : la liste vient du champ « moteurs » de GET /moteurs-test/{sous_jeu} (contrat de la vraie route) ; chaque moteur est rejoué."""
    requetes = []
    code, chemin = lancer(tmp_path, ["--tous"], simuler_api(requetes))
    assert code == 0
    moteurs = []
    for ligne in lire_jsonl(chemin):
        if ligne["moteur"] not in moteurs:
            moteurs.append(ligne["moteur"])
    assert moteurs == [4, 7]


def test_tous_sans_la_route_dit_d_utiliser_moteurs(tmp_path, capsys):
    """--tous quand la route de liste répond 404 : arrêt avec un message qui dit d'utiliser --moteurs, code 1."""
    def appel(url, corps=None, entetes=None):
        """Répond 404 à la liste des moteurs, comme un service qui n'a pas cette route."""
        return 404, json.dumps({"detail": "Not Found"})

    code, _ = lancer(tmp_path, ["--tous"], appel)
    assert code == 1
    assert "--moteurs" in capsys.readouterr().out


def test_une_reponse_200_qui_n_est_pas_du_json_ne_plante_pas(tmp_path, capsys):
    """Lecture ou prédiction qui renvoie du HTML avec un 200 : message clair, code 1, aucune trace."""
    code, _ = lancer(tmp_path, ["--moteurs", "1"], simuler_api([], reponse_get=lambda url: (200, "<html>page d'erreur</html>")), nom="a.jsonl")
    assert code == 1
    assert "pas du JSON" in capsys.readouterr().out

    code, chemin = lancer(tmp_path, ["--moteurs", "1", "--max-cycles", "1"],
                          simuler_api([], reponse_post=lambda corps: (200, "pas du json")), nom="b.jsonl")
    assert code == 1
    assert lire_jsonl(chemin)[0]["erreur"] is not None
    assert "pas du JSON" in capsys.readouterr().out


def test_une_reponse_http_mal_formee_ne_plante_pas(tmp_path, capsys):
    """http.client.HTTPException (réponse coupée, ligne d'état illisible) : traitée comme un service qui ne répond pas, code 1, aucune trace."""
    def appel(url, corps=None, entetes=None):
        """Lève une réponse HTTP mal formée à chaque appel."""
        raise http.client.BadStatusLine("réponse illisible")

    code, chemin = lancer(tmp_path, ["--moteurs", "1"], appel)
    assert code == 1
    assert "ÉCHEC" in capsys.readouterr().out
    assert lire_jsonl(chemin)[0]["statut_http"] == 0

    base = simuler_api([])

    def appel_post_coupe(url, corps=None, entetes=None):
        """Répond aux lectures, mais coupe la réponse des prédictions."""
        if corps is None:
            return base(url, corps, entetes)
        raise http.client.IncompleteRead(b"")

    code, chemin = lancer(tmp_path, ["--moteurs", "1"], appel_post_coupe, nom="b.jsonl")
    assert code == 1
    assert lire_jsonl(chemin)[0]["statut_http"] == 0


def test_un_post_en_echec_donne_le_code_1(tmp_path):
    """Un POST qui répond 500 : code 1 (même si les lectures ont réussi), et la ligne garde le statut 500."""
    code, chemin = lancer(tmp_path, ["--moteurs", "1", "--max-cycles", "1"],
                          simuler_api([], reponse_post=lambda corps: (500, json.dumps({"detail": "panne"}))))
    assert code == 1
    ligne = lire_jsonl(chemin)[0]
    assert ligne["statut_http"] == 500 and ligne["erreur"] == "panne"


def test_une_erreur_4xx_repetee_arrete_le_moteur(tmp_path, capsys):
    """Un 422 répété (seuil refusé, par exemple) : le rejeu du moteur s'arrête après 2 essais au lieu d'envoyer les 10 cycles."""
    requetes = []
    code, chemin = lancer(tmp_path, ["--moteurs", "1"],
                          simuler_api(requetes, nb_cycles=10, reponse_post=lambda corps: (422, json.dumps({"detail": "seuil refusé"}))))
    assert code == 1
    assert len(corps_post(requetes)) == sf.NB_ERREURS_DE_SUITE
    assert "ARRÊT du moteur 1" in capsys.readouterr().out
    assert len(lire_jsonl(chemin)) == sf.NB_ERREURS_DE_SUITE


@pytest.mark.parametrize("code_http", [401, 403, 429])
def test_un_refus_d_acces_arrete_tous_les_moteurs(tmp_path, code_http):
    """401, 403 ou 429 répété : on n'essaie même pas le moteur suivant."""
    requetes = []
    code, _ = lancer(tmp_path, ["--moteurs", "1", "2"],
                     simuler_api(requetes, nb_cycles=10, reponse_post=lambda corps: (code_http, json.dumps({"detail": "refus"}))))
    assert code == 1
    attendus = sf.NB_ERREURS_DE_SUITE
    if code_http == 429:
        attendus = sf.NB_ERREURS_DE_SUITE * (1 + sf.ESSAIS_429_MAX)  # chaque appel est retenté avant d'être compté en échec
    assert len(corps_post(requetes)) == attendus  # aucun envoi pour le moteur 2


def test_un_429_attend_le_delai_annonce_puis_reprend(tmp_path, attentes):
    """Deux 429 qui annoncent 2 s, puis un 200 : le script attend 2 s deux fois et le rejeu réussit, sans compter d'erreur."""
    etat = {"n": 0}

    def reponse_post(corps):
        """Répond 429 aux deux premiers appels, puis 200."""
        etat["n"] = etat["n"] + 1
        if etat["n"] <= 2:
            return 429, json.dumps({"detail": "Trop d'appels", "retry_apres_s": 2})
        return 200, json.dumps({"modeles": {}, "fiabilite": None, "cycle_final": 1, "nb_cycles_recus": 1})

    code, chemin = lancer(tmp_path, ["--moteurs", "1", "--max-cycles", "1"], simuler_api([], reponse_post=reponse_post))
    assert code == 0 and attentes == [2.0, 2.0]
    assert len(lire_jsonl(chemin)) == 1


def test_l_attente_du_429_est_bornee(tmp_path, attentes):
    """Un 429 qui annonce 500 s : attente plafonnée à 60 s, au plus 3 attentes, puis l'échec est compté (code 1)."""
    code, _ = lancer(tmp_path, ["--moteurs", "1", "--max-cycles", "1"],
                     simuler_api([], reponse_post=lambda corps: (429, json.dumps({"detail": "x", "retry_apres_s": 500}))))
    assert code == 1
    assert attentes == [60.0, 60.0, 60.0]


def test_une_reponse_200_de_forme_inattendue_ne_plante_pas(tmp_path):
    """Un modèle qui n'est pas un objet (« lstm » : 12.5) ou une liste de modèles : message clair, code 1, aucune trace."""
    code, chemin = lancer(tmp_path, ["--moteurs", "1", "--max-cycles", "1"],
                          simuler_api([], reponse_post=lambda corps: (200, json.dumps({"modeles": {"lstm": 12.5}}))))
    assert code == 1
    assert "forme inattendue" in lire_jsonl(chemin)[0]["erreur"]
    code, _ = lancer(tmp_path, ["--moteurs", "1", "--max-cycles", "1"],
                     simuler_api([], reponse_post=lambda corps: (200, json.dumps({"modeles": [1, 2]}))), nom="b.jsonl")
    assert code == 1


def test_un_cycle_non_numerique_dans_les_mesures_ne_plante_pas(tmp_path, capsys):
    """Une ligne de mesures dont le cycle est un texte : la lecture est refusée proprement (code 1), aucune trace."""
    mauvaises = json.dumps({"mesures": [[1.0, "abc"] + [0.0] * 24]})
    code, chemin = lancer(tmp_path, ["--moteurs", "1"], simuler_api([], reponse_get=lambda url: (200, mauvaises)))
    assert code == 1
    assert lire_jsonl(chemin)[0]["etape"] == sf.ETAPE_LECTURE
    assert "exploitables" in capsys.readouterr().out


def test_une_erreur_isolee_n_arrete_pas_le_rejeu(tmp_path):
    """Un seul 500 au milieu : le rejeu continue (les 3 cycles sont envoyés), le code final est 1."""
    etat = {"n": 0}

    def reponse_post(corps):
        """Échoue au deuxième appel seulement."""
        etat["n"] = etat["n"] + 1
        if etat["n"] == 2:
            return 500, json.dumps({"detail": "panne passagère"})
        return 200, json.dumps({"modeles": {}, "fiabilite": None, "cycle_final": 1, "nb_cycles_recus": 1})

    code, chemin = lancer(tmp_path, ["--moteurs", "1"], simuler_api([], reponse_post=reponse_post))
    assert code == 1 and len(lire_jsonl(chemin)) == 3


def test_un_echec_de_lecture_est_compte_a_part(tmp_path, capsys):
    """Lecture en 404 : une ligne « lecture des mesures » au vrai statut, aucun cycle fictif, et le résumé la compte à part des prédictions."""
    code, chemin = lancer(tmp_path, ["--moteurs", "1"],
                          simuler_api([], reponse_get=lambda url: (404, json.dumps({"detail": "Moteur inconnu"}))))
    assert code == 1
    ligne = lire_jsonl(chemin)[0]
    assert ligne["etape"] == sf.ETAPE_LECTURE and ligne["statut_http"] == 404 and ligne["cycle"] is None
    sortie = capsys.readouterr().out
    assert "0 prédiction(s)" in sortie and "1 lecture(s) de mesures en échec" in sortie


def test_la_fiabilite_est_affichee(tmp_path, capsys):
    """Sans origine : « fiable » ou « peu fiable (N vols sur M) » sur chaque ligne affichée."""
    def reponse_post(corps):
        """Dit « peu fiable » tant que moins de 3 vols sont envoyés, « fiable » ensuite."""
        nb = len(corps["mesures"])
        fiabilite = {"fiable": nb >= 3, "nb_vols": nb, "nb_vols_min": 54, "raison": "essai"}
        return 200, json.dumps({"modeles": {"lstm": {"rul": 40.0, "alerte": False, "intervalle": None}}, "fiabilite": fiabilite,
                                "cycle_final": nb, "nb_cycles_recus": nb})

    code, _ = lancer(tmp_path, ["--moteurs", "1"], simuler_api([], reponse_post=reponse_post))
    assert code == 0
    sortie = capsys.readouterr().out
    assert "peu fiable (1 vols sur 54)" in sortie and "peu fiable (2 vols sur 54)" in sortie
    assert "cycle 3  RUL lstm 40.0  alerte non  fiable" in sortie


def test_la_latence_exclut_le_premier_appel_de_chaque_moteur():
    """Le résumé met à part le premier appel de chaque moteur : ni la médiane ni le 95e centile n'en dépendent."""
    enregistrements = []
    for moteur in [1, 2]:
        for rang in range(4):
            enregistrements.append({"etape": sf.ETAPE_PREDICTION, "erreur": None, "modeles": {},
                                    "temps_reponse_ms": 5000.0 if rang == 0 else 10.0,
                                    "premier_appel_du_moteur": rang == 0})
    resume = sf.resumer(enregistrements)
    assert resume["nb_latences"] == 6 and resume["mediane_ms"] == 10.0 and resume["p95_ms"] == 10.0
    assert resume["nb_premiers_appels"] == 2 and resume["premiers_mediane_ms"] == 5000.0


def test_un_fichier_de_sortie_existant_n_est_pas_ecrase(tmp_path, capsys):
    """--sortie sur un fichier existant : refus clair (code 1), contenu intact ; avec --ajouter, les lignes sont ajoutées à la suite."""
    chemin = tmp_path / "existant.jsonl"
    chemin.write_text('{"ancien": true}\n', encoding="utf-8")
    code = sf.main(["--url", "http://exemple", "--intervalle", "0", "--sortie", str(chemin)], appel=simuler_api([]))
    assert code == 1
    assert "existe déjà" in capsys.readouterr().out
    assert chemin.read_text(encoding="utf-8") == '{"ancien": true}\n'

    code = sf.main(["--url", "http://exemple", "--intervalle", "0", "--sortie", str(chemin), "--ajouter"], appel=simuler_api([]))
    assert code == 0
    lignes = lire_jsonl(str(chemin))
    assert lignes[0] == {"ancien": True} and len(lignes) == 1 + 3


def test_un_dossier_en_sortie_donne_un_message_clair(tmp_path, capsys):
    """--sortie désigne un dossier : message clair, code 1, aucune trace, aucun appel à l'API."""
    requetes = []
    code = sf.main(["--url", "http://exemple", "--intervalle", "0", "--sortie", str(tmp_path)], appel=simuler_api(requetes))
    assert code == 1
    assert "dossier" in capsys.readouterr().out
    assert requetes == []


def test_ctrl_c_pendant_le_rejeu_donne_130_et_un_resume(tmp_path, capsys):
    """Ctrl+C pendant une prédiction : code 130, le résumé est affiché, le fichier garde les appels déjà faits."""
    base = simuler_api([])
    etat = {"n": 0}

    def appel(url, corps=None, entetes=None):
        """Répond normalement, puis simule un Ctrl+C au troisième appel (la lecture compte pour le premier)."""
        etat["n"] = etat["n"] + 1
        if etat["n"] == 3:
            raise KeyboardInterrupt()
        return base(url, corps, entetes)

    code, chemin = lancer(tmp_path, ["--moteurs", "1"], appel)
    assert code == sf.CODE_INTERRUPTION == 130
    sortie = capsys.readouterr().out
    assert "Interrompu" in sortie and "Résumé" in sortie
    assert len(lire_jsonl(chemin)) == 1


def test_ctrl_c_pendant_le_demarrage_du_serveur_local(tmp_path, capsys, monkeypatch):
    """Ctrl+C pendant l'attente du serveur local : code 130, message clair, le serveur lancé est arrêté, aucune trace."""
    class FauxProcessus:
        """Faux processus de serveur : retient si on l'a arrêté."""

        def __init__(self):
            """Prépare un faux processus encore en marche."""
            self.arrete = False

        def terminate(self):
            """Note l'arrêt demandé."""
            self.arrete = True

        def wait(self, timeout=None):
            """Rend la main tout de suite."""
            return 0

        def kill(self):
            """Note l'arrêt forcé."""
            self.arrete = True

    faux = FauxProcessus()

    def attente_interrompue(base, processus=None):
        """Simule un Ctrl+C pendant l'attente de /sante."""
        raise KeyboardInterrupt()

    monkeypatch.setattr(va, "lancer_serveur_local", lambda port, dossier, niveau_journal="info", environnement_supplementaire=None: faux)
    monkeypatch.setattr(va, "attendre_sante", attente_interrompue)
    code = sf.main(["--moteurs", "1", "--sortie", str(tmp_path / "x.jsonl")])
    assert code == 130
    assert faux.arrete is True
    sortie = capsys.readouterr().out
    assert sortie.splitlines()[0] == sf.PHRASE_STATUT and "Interrompu" in sortie


# ---------------------------------------------------------------------------------------------------
# Ce qui part vraiment sur le réseau
# ---------------------------------------------------------------------------------------------------

class ServeurDeTest:
    """Petit serveur HTTP local qui répond comme une API minimale et enregistre les en-têtes et corps REÇUS par le réseau."""

    def __init__(self):
        """Démarre le serveur sur un port libre, dans un fil d'exécution."""
        self.recus = []
        recus = self.recus

        class Gestionnaire(http.server.BaseHTTPRequestHandler):
            """Répond aux GET (mesures) et POST (prédiction) en notant l'en-tête X-API-Key et le corps."""

            def repondre(self, objet):
                """Envoie une réponse JSON 200."""
                donnees = json.dumps(objet).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(donnees)))
                self.end_headers()
                self.wfile.write(donnees)

            def do_GET(self):
                """Répond aux lectures de mesures : 2 cycles."""
                recus.append({"cle": self.headers.get("X-API-Key"), "corps": None})
                mesures = [[1.0, 1.0] + [0.0] * 24, [1.0, 2.0] + [0.0] * 24]
                self.repondre({"mesures": mesures})

            def do_POST(self):
                """Répond aux prédictions en notant le corps reçu."""
                longueur = int(self.headers.get("Content-Length", "0"))
                corps = json.loads(self.rfile.read(longueur).decode("utf-8"))
                recus.append({"cle": self.headers.get("X-API-Key"), "corps": corps})
                self.repondre({"modeles": {}, "fiabilite": None, "cycle_final": int(corps["mesures"][-1][1]),
                               "nb_cycles_recus": len(corps["mesures"])})

            def log_message(self, format, *arguments):
                """Ne rien écrire dans la sortie des tests."""

        self.serveur = http.server.HTTPServer(("127.0.0.1", 0), Gestionnaire)
        self.adresse = "http://127.0.0.1:" + str(self.serveur.server_address[1])
        self.fil = threading.Thread(target=self.serveur.serve_forever, daemon=True)
        self.fil.start()

    def arreter(self):
        """Arrête le serveur et libère le port."""
        self.serveur.shutdown()
        self.serveur.server_close()


def test_la_cle_et_les_corps_arrivent_vraiment_par_le_reseau(tmp_path, monkeypatch):
    """Avec le vrai appel HTTP : l'en-tête X-API-Key arrive sur GET et POST, et le corps reçu est celui qui est annoncé."""
    monkeypatch.delenv(sf.VARIABLE_ENV_CLE, raising=False)
    serveur_test = ServeurDeTest()
    try:
        code = sf.main(["--url", serveur_test.adresse, "--moteurs", "1", "--intervalle", "0", "--cle", "cle-de-test",
                        "--sortie", str(tmp_path / "reseau.jsonl")])
        assert code == 0
        assert len(serveur_test.recus) == 1 + 2  # une lecture, deux prédictions
        for recu in serveur_test.recus:
            assert recu["cle"] == "cle-de-test"
        assert serveur_test.recus[1]["corps"]["mesures"][-1][1] == 1.0 and len(serveur_test.recus[2]["corps"]["mesures"]) == 2
        lignes = lire_jsonl(str(tmp_path / "reseau.jsonl"))
        assert [ligne["cycle_final"] for ligne in lignes] == [1, 2] and [ligne["nb_cycles_recus"] for ligne in lignes] == [1, 2]

        serveur_test.recus.clear()
        code = sf.main(["--url", serveur_test.adresse, "--moteurs", "1", "--intervalle", "0", "--sortie", str(tmp_path / "sans_cle.jsonl")])
        assert code == 0
        for recu in serveur_test.recus:
            assert recu["cle"] is None
    finally:
        serveur_test.arreter()


# ---------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------

def test_arguments_par_defaut():
    """Valeurs par défaut : FD001, moteur 1, intervalle 0,5 s, pas 1, sans origine, cycle de début 1, aucune clé, pas d'ajout."""
    arguments = sf.analyser_arguments([])
    assert arguments.sous_jeu == "FD001" and arguments.moteurs == [1] and arguments.tous is False
    assert arguments.intervalle == 0.5 and arguments.pas == 1
    assert arguments.mode == "sans_origine" and arguments.cycle_debut == 1
    assert arguments.url is None and arguments.cle is None and arguments.sortie is None and arguments.max_cycles is None
    assert arguments.seuil is None and arguments.ajouter is False


def test_moteurs_et_tous_sont_exclusifs():
    """--moteurs et --tous ensemble : erreur d'usage (code 2)."""
    with pytest.raises(SystemExit) as sortie:
        sf.analyser_arguments(["--moteurs", "1", "--tous"])
    assert sortie.value.code == 2


@pytest.mark.parametrize("valeur", ["0", "-5", "1000.5", "nan", "abc"])
def test_un_seuil_impossible_est_refuse_a_la_lecture_des_options(valeur):
    """--seuil 0, négatif, au-delà de 1000, NaN ou non numérique : erreur d'usage (code 2), comme l'API le refuserait (422)."""
    with pytest.raises(SystemExit) as sortie:
        sf.analyser_arguments(["--seuil", valeur])
    assert sortie.value.code == 2


def test_un_seuil_valide_est_accepte():
    """--seuil 30 et --seuil 1000 sont acceptés."""
    assert sf.analyser_arguments(["--seuil", "30"]).seuil == 30.0
    assert sf.analyser_arguments(["--seuil", "1000"]).seuil == 1000.0


def test_chemin_de_sortie_par_defaut_dans_sorties_flux():
    """Le fichier par défaut est dans sorties/flux/ (dossier non versionné), nommé flux_<date>_<heure>.jsonl."""
    chemin = sf.chemin_sortie_par_defaut()
    assert chemin.endswith(".jsonl") and os.path.join("sorties", "flux", "flux_") in chemin
