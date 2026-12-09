"""
Test de SUBSTITUTION derriere l'interface des modeles a arbres (critere C08 : « demontrer l'impact d'un remplacement »).

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_remplacement.py

Idee : le code d'inference ne connait un modele a arbres que par ce que la fabrique renvoie, un objet avec `fit` et
`predict`. On remplace donc, le temps du test (monkeypatch), la fabrique du modele de la cle "xgboost_phase3" par un autre
regresseur, on l'entraine EN MEMOIRE sur le train de FD001 (rien n'est ecrit sur le disque), et on verifie que la chaine
prediction en direct, intervalle et contrat de predictions fonctionne sans autre retouche. L'inverse est verifie aussi : un
modele qui viole l'interface n'est pas accepte en silence.

Ce test complete scripts/essayer_remplacement.py (essai reel, mesure dans une copie du depot) : ici, aucun artefact de
modele n'est lu, seulement les donnees versionnees et le fichier de choix des features de FD001
(sorties/resultats). Si ce fichier manque, les tests se sautent avec la commande a lancer.

Limites connues, verifiees ici plutot que cachees :
- l'INTERVALLE suit la cle, pas le modele : les demi-largeurs sont lues dans docs/resultats/intervalles/ pour la cle
  « xgboost_phase3 » et ont ete calibrees sur les residus de l'ancien XGBoost. Apres un vrai remplacement, il faut relancer
  scripts/calibrer_intervalles.py ; sans cela l'intervalle est present et « calibre » de nom, mais pas pour le nouveau modele
  (le test verifie que les demi-largeurs utilisees sont bien celles du fichier pour la cle) ;
- l'explication d'une prediction n'existe que pour XGBoost et LightGBM (contributions natives) : un autre regresseur donne
  « non disponible », pas une erreur ;
- une prediction de forme (n, 2) ou de mauvaise longueur (3 valeurs pour 1 ligne) est refusee avec un message qui
  donne la forme recue (src/inference.py, predire_un_modele, depuis le 2026-12-09 ; avant, une sortie trop longue
  passait en silence : seule sa premiere valeur etait lue).
"""

import math
import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import contrat_predictions as contrat  # noqa: E402
from src import explicabilite  # noqa: E402
from src import inference as inf  # noqa: E402  (xgboost avant torch, voir src/deep_learning.py)

sys.path.insert(0, os.path.join(RACINE_DEPOT, "scripts"))
import essayer_remplacement as er  # noqa: E402

SOUS_JEU = "FD001"
CLE = "xgboost_phase3"  # la cle dont on remplace le modele
NB_MOTEURS_CONTRAT = 2  # moteurs de test dont on ecrit tous les cycles pour verifier le contrat
COMMANDE_CHOIX = "python scripts/generer_predictions_arbres.py --sous-jeux FD001"


# ---------------------------------------------------------------------------------------------------
# Regresseurs de remplacement (meme interface que les modeles a arbres : fit puis predict)
# ---------------------------------------------------------------------------------------------------

class ModeleNonFini:
    """Viole l'interface : `predict` renvoie NaN."""

    def fit(self, X, y):
        """Ne fait rien et renvoie l'objet (comme un estimateur scikit-learn)."""
        return self

    def predict(self, X):
        """Une valeur NaN par ligne."""
        return np.full(len(X), np.nan)


class ModeleDeuxColonnes:
    """Viole l'interface : `predict` renvoie deux valeurs par ligne (forme (n, 2) au lieu de (n,))."""

    def fit(self, X, y):
        """Ne fait rien et renvoie l'objet."""
        return self

    def predict(self, X):
        """Deux colonnes de zeros."""
        return np.zeros((len(X), 2))


class ModeleTropLong:
    """Viole l'interface : `predict` renvoie 3 valeurs pour 1 ligne (forme (n + 2,))."""

    def fit(self, X, y):
        """Ne fait rien et renvoie l'objet."""
        return self

    def predict(self, X):
        """n + 2 valeurs, toutes egales a 50."""
        return np.full(len(X) + 2, 50.0)


class ModeleNegatif:
    """Respecte l'interface mais predit une RUL negative (sans sens physique)."""

    def fit(self, X, y):
        """Ne fait rien et renvoie l'objet."""
        return self

    def predict(self, X):
        """-5 cycles pour chaque ligne."""
        return np.full(len(X), -5.0)


def arbre_de_remplacement():
    """
    Un regresseur d'une autre famille que XGBoost : un arbre de decision scikit-learn de profondeur 4.

    Returns
    -------
    sklearn.tree.DecisionTreeRegressor
        Un modele neuf, non entraine, avec `fit` et `predict`.
    """
    return DecisionTreeRegressor(max_depth=4, random_state=0)


# ---------------------------------------------------------------------------------------------------
# Aides
# ---------------------------------------------------------------------------------------------------

def sauter_si_choix_absent():
    """Saute le test (avec la commande a lancer) si le choix des features de FD001 n'a pas ete produit."""
    try:
        inf.configuration_arbres(CLE)
    except ValueError as erreur:
        pytest.skip(f"choix des features de FD001 absent ({erreur}) ; lancer {COMMANDE_CHOIX}")


def charger_avec(monkeypatch, tmp_path, fabrique):
    """
    Remplace la fabrique du modele de la cle CLE par `fabrique`, puis charge le modele (entraine en memoire).

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Pour remplacer, le temps du test, `construire_fabrique_depuis_config` de src/inference.py.
    tmp_path : pathlib.Path
        Dossier de modeles vide : aucun artefact n'est lu, et rien n'est sauvegarde (sauvegarder=False).
    fabrique : callable
        Fonction sans argument qui renvoie un modele neuf (classe ou fonction).

    Returns
    -------
    dict
        Le resultat de `inf.charger_modeles` pour la seule cle CLE.
    """
    sauter_si_choix_absent()

    def fausse_construction(config):
        """Ignore la configuration de XGBoost et rend la fabrique de remplacement."""
        return fabrique

    monkeypatch.setattr(inf, "construire_fabrique_depuis_config", fausse_construction)
    inference = inf.charger_modeles(SOUS_JEU, [CLE], dossier=str(tmp_path), entrainer_si_absent=True, sauvegarder=False)
    return inference


def predire_dernier_cycle(inference, moteur):
    """
    Predit un moteur de test de FD001 a son dernier cycle avec le code de l'inference en direct.

    Parameters
    ----------
    inference : dict
        Le resultat de `inf.charger_modeles`.
    moteur : int
        Numero du moteur de test.

    Returns
    -------
    dict
        Le resultat de `inf.predire_au_cycle` (cles "predictions", "intervalles", ...).
    """
    donnees = inf.mesures_moteur_test(SOUS_JEU, moteur)
    return inf.predire_au_cycle(inference, donnees["mesures"], donnees["nb_cycles"], modeles=[CLE])


def tableau_du_contrat(inference, moteurs):
    """
    Construit un tableau au format du contrat de predictions, avec les predictions en direct de tous les cycles des moteurs.

    Parameters
    ----------
    inference : dict
        Le resultat de `inf.charger_modeles`.
    moteurs : list de int
        Numeros de moteurs de test.

    Returns
    -------
    pandas.DataFrame
        Colonnes obligatoires du contrat (unit_number, time_cycles, rul_predite, rul_vraie, rul_vraie_cappee, regime).
    """
    lignes = []
    for moteur in moteurs:
        donnees = inf.mesures_moteur_test(SOUS_JEU, moteur)
        for cycle in range(1, donnees["nb_cycles"] + 1):
            prediction = inf.predire_au_cycle(inference, donnees["mesures"], cycle, modeles=[CLE])
            rul_vraie = float(donnees["rul_finale"]) + float(donnees["nb_cycles"] - cycle)
            ligne = {}
            ligne["unit_number"] = int(moteur)
            ligne["time_cycles"] = int(cycle)
            ligne["rul_predite"] = prediction["predictions"][CLE]
            ligne["rul_vraie"] = rul_vraie
            ligne["rul_vraie_cappee"] = min(rul_vraie, float(contrat.PLAFOND_RUL))
            ligne["regime"] = 0  # FD001 n'a qu'un regime de vol
            lignes.append(ligne)
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------------------------------------------
# Substitution : un autre regresseur, meme interface
# ---------------------------------------------------------------------------------------------------

def test_un_autre_regresseur_sous_la_meme_cle_predit_sans_autre_retouche(monkeypatch, tmp_path):
    """Un arbre de decision a la place de XGBoost : le modele charge est bien le nouveau, il predit, l'intervalle suit."""
    inference = charger_avec(monkeypatch, tmp_path, arbre_de_remplacement)
    assert CLE in inference["modeles"], inference["indisponibles"]
    entree = inference["modeles"][CLE]
    assert isinstance(entree["objet"], DecisionTreeRegressor)  # preuve que le remplacement a eu lieu
    assert entree["en_memoire"] is True  # entraine pour le test, aucun fichier lu ni ecrit

    moteurs = inf.lister_moteurs_test(SOUS_JEU)
    resultat = predire_dernier_cycle(inference, moteurs[0])
    valeur = resultat["predictions"][CLE]
    assert math.isfinite(valeur)
    assert valeur >= 0.0

    # l'intervalle calibre de la cle est lu dans docs/resultats/intervalles (versionne) : il suit la cle, pas le modele.
    # « nature == calibre » ne dit donc PAS que l'arbre de decision a ete calibre (il ne l'a jamais ete) : on verifie que
    # la demi-largeur utilisee est une de celles du fichier pour la cle, c'est-a-dire celles de l'ancien modele.
    assert CLE in resultat["intervalles"], resultat["message_intervalle"]
    intervalle = resultat["intervalles"][CLE]
    assert intervalle["nature"] == "calibre"
    calibration, _ = inf.lire_calibration_intervalles(SOUS_JEU)
    assert calibration is not None
    demi_largeurs_du_fichier = calibration["modeles"][CLE]["demi_largeurs"]
    demi_utilisee = intervalle["haut"] - valeur
    tranche = inf.calcul_intervalle.indice_tranche(valeur, tuple(calibration["bornes_tranches"]))
    assert demi_utilisee == pytest.approx(demi_largeurs_du_fichier[tranche], abs=1e-6)
    assert math.isfinite(intervalle["bas"])
    assert math.isfinite(intervalle["haut"])
    assert intervalle["bas"] <= intervalle["haut"]


def test_le_contrat_de_predictions_accepte_les_sorties_du_remplacant(monkeypatch, tmp_path):
    """Tous les cycles de deux moteurs predits par le remplacant forment un tableau valide au sens du contrat."""
    inference = charger_avec(monkeypatch, tmp_path, arbre_de_remplacement)
    moteurs = inf.lister_moteurs_test(SOUS_JEU)
    tableau = tableau_du_contrat(inference, moteurs[:NB_MOTEURS_CONTRAT])
    contrat.valider_predictions(tableau)  # leve ValueError si une colonne, une valeur ou un doublon est refuse
    metriques = contrat.metriques_dernier_cycle(tableau)
    assert math.isfinite(float(metriques["rmse"]))
    assert math.isfinite(float(metriques["score_nasa"]))


def test_l_explication_n_existe_pas_pour_un_regresseur_sans_contributions_natives(monkeypatch, tmp_path):
    """Limite connue : sans contributions natives (XGBoost, LightGBM), l'explication est « non disponible », sans erreur."""
    inference = charger_avec(monkeypatch, tmp_path, arbre_de_remplacement)
    moteurs = inf.lister_moteurs_test(SOUS_JEU)
    donnees = inf.mesures_moteur_test(SOUS_JEU, moteurs[0])
    decomposition = explicabilite.decomposer_prediction(inference, CLE, donnees["mesures"], donnees["nb_cycles"])
    assert decomposition["disponible"] is False
    assert decomposition["message"] != ""


# ---------------------------------------------------------------------------------------------------
# L'inverse : un modele qui viole l'interface n'est pas accepte en silence
# ---------------------------------------------------------------------------------------------------

def test_un_modele_qui_predit_des_valeurs_non_finies_est_refuse_avec_un_message(monkeypatch, tmp_path):
    """NaN en sortie : la derniere barriere de `predire_au_cycle` leve une erreur qui nomme le modele et la prediction."""
    inference = charger_avec(monkeypatch, tmp_path, ModeleNonFini)
    moteurs = inf.lister_moteurs_test(SOUS_JEU)
    with pytest.raises(inf.ErreurFichierMesures) as erreur:
        predire_dernier_cycle(inference, moteurs[0])
    message = str(erreur.value)
    assert "inexploitable" in message
    assert "nan" in message.lower()


def test_un_modele_qui_predit_deux_colonnes_est_refuse(monkeypatch, tmp_path):
    """Forme (n, 2) : refusee par predire_un_modele, avec un message qui donne la forme recue."""
    inference = charger_avec(monkeypatch, tmp_path, ModeleDeuxColonnes)
    moteurs = inf.lister_moteurs_test(SOUS_JEU)
    with pytest.raises(ValueError) as erreur:
        predire_dernier_cycle(inference, moteurs[0])
    assert "forme" in str(erreur.value)


def test_un_modele_qui_predit_trop_de_valeurs_est_refuse(monkeypatch, tmp_path):
    """Forme (n + 2,) pour 1 ligne : refusee avec un message (acceptee en silence avant le 2026-12-09)."""
    inference = charger_avec(monkeypatch, tmp_path, ModeleTropLong)
    moteurs = inf.lister_moteurs_test(SOUS_JEU)
    with pytest.raises(ValueError) as erreur:
        predire_dernier_cycle(inference, moteurs[0])
    assert "forme" in str(erreur.value)


def test_une_rul_negative_est_ramenee_a_zero_et_non_refusee(monkeypatch, tmp_path):
    """Comportement documente : une prediction negative devient 0 (predire_un_modele), le contrat reste respecte."""
    inference = charger_avec(monkeypatch, tmp_path, ModeleNegatif)
    moteurs = inf.lister_moteurs_test(SOUS_JEU)
    resultat = predire_dernier_cycle(inference, moteurs[0])
    assert resultat["predictions"][CLE] == 0.0


# ---------------------------------------------------------------------------------------------------
# Rapport de scripts/essayer_remplacement.py : aucun chemin absolu, arbre non propre dit (aucun artefact necessaire)
# ---------------------------------------------------------------------------------------------------

def test_le_rapport_ne_contient_aucun_chemin_absolu_ni_dossier_temporaire():
    """Copie temporaire, depot, interpreteur et dossier personnel sont remplaces par des chemins relatifs ou un nom generique."""
    copie = os.path.join(er.tempfile.gettempdir(), "essai_remplacement_abc", "depot")
    journal = os.path.join(er.tempfile.gettempdir(), "journal_essai_remplacement_xyz")
    rapport = {}
    rapport["commande"] = er.sys.executable + " -m pytest --junitxml " + os.path.join(copie, "junit_base.xml") + " tests"
    rapport["sortie"] = ["File \"" + os.path.join(copie, "scripts", "generer_predictions_arbres.py") + "\", line 3",
                         "journal " + os.path.join(journal, "evenements.jsonl"),
                         "depot " + os.path.join(RACINE_DEPOT, "src", "inference.py"),
                         "paquet " + os.path.join(er.sys.prefix, "lib", "site-packages", "httpx", "_client.py")]
    rapport["nombre"] = 3
    propre = er.neutraliser_rapport(rapport, copie, journal)
    assert propre["nombre"] == 3
    assert propre["commande"].startswith("python -m pytest")
    assert "<copie temporaire du dépôt>/junit_base.xml" in propre["commande"]
    assert "<copie temporaire du dépôt>/scripts/generer_predictions_arbres.py" in propre["sortie"][0]
    assert "<dossier temporaire du journal>/evenements.jsonl" in propre["sortie"][1]
    assert propre["sortie"][2] == "depot src/inference.py"
    assert "<environnement Python>/lib/site-packages/httpx/_client.py" in propre["sortie"][3]
    texte = str(propre)
    assert er.tempfile.gettempdir() not in texte
    assert os.path.expanduser("~") not in texte
    assert RACINE_DEPOT not in texte
    # l'original n'est pas modifie
    assert er.sys.executable in rapport["commande"]


MOTIFS_DE_CHEMIN_ABSOLU = ["/Users/", "/private/", "/var/folders/", "/home/", "/tmp/"]


@pytest.mark.xfail(strict=True, reason="docs/resultats/remplacement/ est a regenerer avec la version actuelle de scripts/essayer_remplacement.py "
                                       "(python scripts/essayer_remplacement.py) ; retirer ce marqueur apres la regeneration")
def test_le_rapport_archive_versionne_sans_chemin_absolu():
    """Le rapport versionne (resultats.json ET README.md) ne contient aucun chemin absolu ; seul un fichier absent saute le test."""
    dossier = er.DOSSIER_RAPPORT_DEFAUT
    for nom in ["resultats.json", "README.md"]:
        chemin = os.path.join(dossier, nom)
        if not os.path.exists(chemin):
            pytest.skip("rapport absent ; le fabriquer avec : python scripts/essayer_remplacement.py")
        with open(chemin, "r", encoding="utf-8") as fichier:
            texte = fichier.read()
        motifs = list(MOTIFS_DE_CHEMIN_ABSOLU)
        motifs.append(RACINE_DEPOT)
        motifs.append(os.path.expanduser("~"))
        for motif in motifs:
            assert motif not in texte, f"{nom} contient « {motif} »"


def test_chemins_courts_et_mots_voisins_ne_sont_pas_remplaces(monkeypatch):
    """HOME=/ et TMPDIR=/tmp : ni « / » ni « sorties/tmp/x » ne sont abimes ; le vrai dossier temporaire l'est toujours."""
    monkeypatch.setattr(er.os.path, "expanduser", lambda chemin: "/")
    monkeypatch.setattr(er.tempfile, "gettempdir", lambda: "/tmp")
    copie = "/tmp/essai_abc/depot"
    texte = "python scripts/a.py ; tests/test_api.py::test_x ; sorties/tmp/x ; ecrit dans /tmp/journal/e.jsonl (" + copie + "/b.py)"
    propre = er.neutraliser_chemins(texte, copie, None)
    assert "python scripts/a.py ; tests/test_api.py::test_x ; sorties/tmp/x" in propre
    assert "<dossier temporaire>/journal/e.jsonl" in propre
    assert "<copie temporaire du dépôt>/b.py" in propre


def test_la_bibliotheque_standard_de_l_interpreteur_de_base_est_neutralisee(monkeypatch):
    """sys.base_prefix (bibliotheque standard hors environnement virtuel) est remplace par un nom generique."""
    monkeypatch.setattr(er.sys, "base_prefix", "/opt/pythons/py312")
    propre = er.neutraliser_chemins('File "/opt/pythons/py312/lib/python3.12/json/__init__.py", line 9', "/tmp/zzz/depot", None)
    assert "/opt/pythons" not in propre
    assert "<Python de base>/lib/python3.12/json/__init__.py" in propre


def test_arbre_non_propre_donne_la_liste_de_git_status():
    """Arbre propre : rien a dire. Arbre non propre : la liste exacte de git status --porcelain, une ligne par fichier."""
    assert er.lignes_arbre_non_propre({"arbre_propre": True, "statut_git": []}) == []
    origine = {"arbre_propre": False, "statut_git": [" M scripts/a.py", "?? tests/b.py"]}
    lignes = er.lignes_arbre_non_propre(origine)
    assert lignes[0] == "- Arbre de travail NON propre au départ, `git status --porcelain` :"
    assert "```text" in lignes
    assert " M scripts/a.py" in lignes
    assert "?? tests/b.py" in lignes
