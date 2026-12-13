"""
Tests unitaires de src/contrat_predictions.py : le contrat des fichiers de predictions.

Le contrat est ce qui garantit que l'application affiche des chiffres recalculables : un tableau valide passe,
chaque colonne obligatoire manquante est refusee, et `verifier_coherence` detecte une metrique recopiee
a tort. Les tableaux sont construits a la main (2 moteurs). Aucune lecture de models/ ni de sorties/ : le
dossier de predictions n'est jamais ouvert (aucun fichier n'est ecrit ni lu).

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_contrat_predictions.py
"""

import json
import math
import os
import sys

import pandas as pd
import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src.contrat_predictions import (  # noqa: E402
    CLES_METADONNEES_OBLIGATOIRES,
    COLONNES_OBLIGATOIRES,
    METRIQUES_TEST_OBLIGATOIRES,
    calculer_rul_vraie,
    extraire_dernier_cycle,
    lire_metadonnees,
    lire_predictions,
    metriques_dernier_cycle,
    valider_metadonnees,
    valider_predictions,
    verifier_coherence,
)


def fabriquer_predictions():
    """
    Renvoie un tableau valide de 2 moteurs (3 cycles pour le moteur 1, 2 pour le moteur 2).

    Dernier cycle du moteur 1 : RUL vraie 10, predite 40 (surestime de 30). Dernier cycle du moteur 2 : RUL vraie
    100, predite 100 (parfait). Les autres lignes sont des cycles intermediaires.
    """
    return pd.DataFrame({
        "unit_number": [1, 1, 1, 2, 2],
        "time_cycles": [1, 2, 3, 1, 2],
        "rul_predite": [60.0, 50.0, 40.0, 101.0, 100.0],
        "rul_vraie": [12.0, 11.0, 10.0, 101.0, 100.0],
        "rul_vraie_cappee": [12.0, 11.0, 10.0, 101.0, 100.0],  # tout est sous 125 : cappee = vraie
        "regime": [0, 0, 0, 0, 0],
    })


def fabriquer_metadonnees(metriques_test):
    """Renvoie des metadonnees valides (toutes les cles obligatoires) avec les metriques de test donnees."""
    return {
        "sous_jeu": "FD001",
        "modele": "xgboost_phase3",
        "nom_affiche": "XGBoost",
        "famille": "arbres",
        "metriques_test": metriques_test,
        "metriques_validation": {},
        "protocole_validation": "5 plis par moteur",
        "duree_entrainement_s": 12.5,
        "date": "2026-11-11",
        "source": "test unitaire",
    }


# ---------------------------------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------------------------------

def test_tableau_de_predictions_valide_passe():
    """Prouve qu'un tableau qui respecte le contrat est accepte (aucune exception) : le cas nominal."""
    valider_predictions(fabriquer_predictions())


@pytest.mark.parametrize("colonne", COLONNES_OBLIGATOIRES)
def test_chaque_colonne_obligatoire_manquante_est_refusee(colonne):
    """Prouve que retirer N'IMPORTE LAQUELLE des colonnes obligatoires fait refuser le fichier, en nommant la colonne."""
    df = fabriquer_predictions().drop(columns=[colonne])
    with pytest.raises(ValueError, match=colonne):
        valider_predictions(df)


def test_valeur_manquante_refusee():
    """Prouve qu'un NaN dans une colonne obligatoire est refuse : une prediction absente ne doit pas passer en silence."""
    df = fabriquer_predictions()
    df.loc[0, "rul_predite"] = float("nan")
    with pytest.raises(ValueError, match="manquante"):
        valider_predictions(df)


def test_rul_predite_negative_refusee():
    """Prouve qu'une RUL predite negative est refusee : une duree de vie restante negative n'a pas de sens physique."""
    df = fabriquer_predictions()
    df.loc[0, "rul_predite"] = -1.0
    with pytest.raises(ValueError, match="negatives"):
        valider_predictions(df)


def test_rul_vraie_cappee_incoherente_refusee():
    """Prouve que rul_vraie_cappee doit valoir min(rul_vraie, 125) : ici 200 vrai mais 200 cappe (au lieu de 125)."""
    df = fabriquer_predictions()
    df.loc[3, "rul_vraie"] = 200.0
    df.loc[3, "rul_vraie_cappee"] = 200.0  # devrait etre 125
    with pytest.raises(ValueError, match="rul_vraie_cappee"):
        valider_predictions(df)


def test_doublon_moteur_cycle_refuse():
    """Prouve qu'une seule ligne par (moteur, cycle) est acceptee : deux predictions du meme cycle sont ambigues."""
    df = fabriquer_predictions()
    df.loc[1, "time_cycles"] = 1  # le moteur 1 a maintenant deux fois le cycle 1
    with pytest.raises(ValueError, match="doublon"):
        valider_predictions(df)


def test_tableau_vide_refuse():
    """Prouve qu'un fichier sans aucune ligne est refuse, avec un message clair."""
    with pytest.raises(ValueError, match="vide"):
        valider_predictions(fabriquer_predictions().iloc[0:0])


def test_regime_non_entier_refuse():
    """Prouve que le regime operatoire doit etre un entier (0, 1, ...) : 0.5 n'est pas un numero de regime."""
    df = fabriquer_predictions()
    df["regime"] = df["regime"].astype(float)  # colonne reelle, sinon pandas refuse d'y ecrire 0.5
    df.loc[0, "regime"] = 0.5
    with pytest.raises(ValueError, match="regime"):
        valider_predictions(df)


# ---------------------------------------------------------------------------------------------------
# Metadonnees
# ---------------------------------------------------------------------------------------------------

def test_metadonnees_valides_passent():
    """Prouve que des metadonnees completes sont acceptees (cas nominal)."""
    metriques = {}
    for cle in METRIQUES_TEST_OBLIGATOIRES:
        metriques[cle] = 1.0
    valider_metadonnees(fabriquer_metadonnees(metriques))


@pytest.mark.parametrize("cle", CLES_METADONNEES_OBLIGATOIRES)
def test_chaque_cle_de_metadonnees_manquante_est_refusee(cle):
    """Prouve que retirer N'IMPORTE QUELLE cle obligatoire des metadonnees les fait refuser, en nommant la cle."""
    metriques = {}
    for nom in METRIQUES_TEST_OBLIGATOIRES:
        metriques[nom] = 1.0
    meta = fabriquer_metadonnees(metriques)
    del meta[cle]
    with pytest.raises(ValueError, match=cle):
        valider_metadonnees(meta)


@pytest.mark.parametrize("metrique", METRIQUES_TEST_OBLIGATOIRES)
def test_chaque_metrique_de_test_manquante_est_refusee(metrique):
    """Prouve que retirer N'IMPORTE QUELLE metrique de test obligatoire (rmse, score NASA, ...) fait refuser les metadonnees."""
    metriques = {}
    for nom in METRIQUES_TEST_OBLIGATOIRES:
        metriques[nom] = 1.0
    del metriques[metrique]
    with pytest.raises(ValueError, match=metrique):
        valider_metadonnees(fabriquer_metadonnees(metriques))


def test_date_mal_formee_refusee():
    """Prouve que la date doit etre au format AAAA-MM-JJ : '11/11/2026' est refuse."""
    metriques = {}
    for nom in METRIQUES_TEST_OBLIGATOIRES:
        metriques[nom] = 1.0
    meta = fabriquer_metadonnees(metriques)
    meta["date"] = "11/11/2026"
    with pytest.raises(ValueError, match="AAAA-MM-JJ"):
        valider_metadonnees(meta)


# ---------------------------------------------------------------------------------------------------
# Aides et coherence
# ---------------------------------------------------------------------------------------------------

def test_calculer_rul_vraie_decroit_de_un_par_cycle_et_plafonne_a_125():
    """
    Prouve rul_vraie(t) = RUL_finale + (dernier cycle - t) : moteur de 3 cycles et RUL finale 200 -> 202, 201, 200
    (jamais en dessous de la RUL finale), et la version cappee vaut 125 partout.
    """
    df = pd.DataFrame({"unit_number": [1, 1, 1], "time_cycles": [1, 2, 3]})
    resultat = calculer_rul_vraie(df, [200])
    assert resultat["rul_vraie"].tolist() == [202.0, 201.0, 200.0]
    assert resultat["rul_vraie_cappee"].tolist() == [125.0, 125.0, 125.0]


def test_calculer_rul_vraie_refuse_un_nombre_de_rul_incorrect():
    """Prouve qu'une liste de RUL finales de mauvaise longueur (1 valeur pour 2 moteurs) est refusee."""
    df = pd.DataFrame({"unit_number": [1, 2], "time_cycles": [1, 1]})
    with pytest.raises(ValueError):
        calculer_rul_vraie(df, [10])


def test_extraire_dernier_cycle_garde_une_ligne_par_moteur():
    """Prouve que le dernier cycle est bien extrait pour chaque moteur : cycle 3 pour le moteur 1, cycle 2 pour le moteur 2."""
    derniers = extraire_dernier_cycle(fabriquer_predictions())
    assert derniers["unit_number"].tolist() == [1, 2]
    assert derniers["time_cycles"].tolist() == [3, 2]


def test_metriques_dernier_cycle_calculees_a_la_main():
    """
    Prouve les metriques sur les 2 derniers cycles (vrai 10 / predit 40, vrai 100 / predit 100) :
    RMSE = racine((30^2 + 0) / 2) = racine(450) = 21.213 ; MAE = 15 ; score NASA = exp(30/10) - 1 = 19.086 (le moteur
    parfait coute 0) ; 1 surestimation > 20 ; 1 alerte manquee (vrai 10 <= 30, predit 40 > 30) ; 0 fausse alerte.
    """
    metriques = metriques_dernier_cycle(fabriquer_predictions())
    assert metriques["rmse"] == pytest.approx(math.sqrt(450))
    assert metriques["mae"] == pytest.approx(15.0)
    assert metriques["score_nasa"] == pytest.approx(math.exp(3) - 1)
    assert metriques["nb_surestimes"] == 1
    assert metriques["alertes_manquees"] == 1
    assert metriques["fausses_alertes"] == 0
    assert metriques["nb_moteurs"] == 2


def test_rmse_contre_rul_plafonnee_et_clip_a_zero_calcules_a_la_main():
    """
    Prouve deux regles du recalcul : la RUL vraie est plafonnee a 125 pour "rmse_contre_rul_plafonnee" (vrai 150,
    predit 125 : RMSE brut 25, plafonne 0), et une prediction negative est ramenee a 0 (vrai 4, predit -10 : erreur 4).
    """
    df = pd.DataFrame({
        "unit_number": [1, 2],
        "time_cycles": [1, 1],
        "rul_predite": [125.0, -10.0],
        "rul_vraie": [150.0, 4.0],
        "rul_vraie_cappee": [125.0, 4.0],
        "regime": [0, 0],
    })
    metriques = metriques_dernier_cycle(df)
    # brut : erreurs 125 - 150 = -25 et 0 - 4 = -4 (clip) -> racine((625 + 16) / 2) = racine(320.5)
    assert metriques["rmse"] == pytest.approx(math.sqrt(320.5))
    # plafonne : vrais 125 et 4 -> erreurs 0 et -4 -> racine(16 / 2) = racine(8)
    assert metriques["rmse_contre_rul_plafonnee"] == pytest.approx(math.sqrt(8))


def test_verifier_coherence_accepte_des_metadonnees_exactes():
    """Prouve que des metadonnees recopiees depuis le recalcul sont jugees coherentes pour les 7 metriques obligatoires."""
    df = fabriquer_predictions()
    recalculees = metriques_dernier_cycle(df)
    metriques = {}
    for cle in METRIQUES_TEST_OBLIGATOIRES:
        metriques[cle] = recalculees[cle]
    tableau = verifier_coherence(df, {"metriques_test": metriques})
    assert len(tableau) == len(METRIQUES_TEST_OBLIGATOIRES)
    assert tableau["coherent"].all()


def test_verifier_coherence_detecte_une_metrique_incoherente():
    """
    Prouve que verifier_coherence repere une metrique truquee : on annonce un RMSE de 5 au lieu de 21.2 dans les
    metadonnees, la ligne "rmse" est marquee incoherente et toutes les autres restent coherentes.
    """
    df = fabriquer_predictions()
    recalculees = metriques_dernier_cycle(df)
    metriques = {}
    for cle in METRIQUES_TEST_OBLIGATOIRES:
        metriques[cle] = recalculees[cle]
    metriques["rmse"] = 5.0  # valeur recopiee a tort
    tableau = verifier_coherence(df, {"metriques_test": metriques})
    incoherentes = tableau[~tableau["coherent"]]["metrique"].tolist()
    assert incoherentes == ["rmse"]


# ---------------------------------------------------------------------------------------------------
# Lecture des fichiers : l'erreur nomme le fichier fautif
# ---------------------------------------------------------------------------------------------------

def ecrire_fichiers_valides(dossier):
    """Ecrit dans dossier les deux fichiers valides de ("FD001", "xgboost_phase3") et renvoie les deux chemins."""
    chemin_csv = os.path.join(str(dossier), "FD001__xgboost_phase3.csv.gz")
    chemin_json = os.path.join(str(dossier), "FD001__xgboost_phase3.json")
    fabriquer_predictions().to_csv(chemin_csv, index=False, compression="gzip")
    recalculees = metriques_dernier_cycle(fabriquer_predictions())
    metriques = {}
    for cle in METRIQUES_TEST_OBLIGATOIRES:
        metriques[cle] = recalculees[cle]
    with open(chemin_json, "w", encoding="utf-8") as fichier:
        json.dump(fabriquer_metadonnees(metriques), fichier)
    return chemin_csv, chemin_json


def test_lire_predictions_valides_relit_les_deux_fichiers(tmp_path):
    """Garde-fou : des fichiers valides se relisent sans erreur (les tests d'erreur ci-dessous sont donc significatifs)."""
    ecrire_fichiers_valides(tmp_path)
    df, meta = lire_predictions("FD001", "xgboost_phase3", str(tmp_path))
    assert len(df) == 5
    assert meta["nom_affiche"] == "XGBoost"


def test_lire_predictions_colonne_manquante_nomme_le_fichier(tmp_path):
    """Un CSV sans rul_predite leve une ValueError dont le message contient le chemin du CSV ET le nom de la colonne."""
    chemin_csv, _ = ecrire_fichiers_valides(tmp_path)
    fabriquer_predictions().drop(columns=["rul_predite"]).to_csv(chemin_csv, index=False, compression="gzip")
    with pytest.raises(ValueError) as erreur:
        lire_predictions("FD001", "xgboost_phase3", str(tmp_path))
    assert chemin_csv in str(erreur.value)
    assert "rul_predite" in str(erreur.value)


def test_lire_predictions_gzip_corrompu_nomme_le_fichier(tmp_path):
    """Un fichier qui n'est pas du gzip leve une ValueError lisible qui contient le chemin du fichier."""
    chemin_csv, _ = ecrire_fichiers_valides(tmp_path)
    with open(chemin_csv, "wb") as fichier:
        fichier.write(b"ceci n'est pas un fichier gzip")
    with pytest.raises(ValueError) as erreur:
        lire_predictions("FD001", "xgboost_phase3", str(tmp_path))
    assert chemin_csv in str(erreur.value)


def test_lire_predictions_gzip_tronque_nomme_le_fichier(tmp_path):
    """Un .csv.gz coupe en plein milieu leve une ValueError qui contient le chemin du fichier."""
    chemin_csv, _ = ecrire_fichiers_valides(tmp_path)
    with open(chemin_csv, "rb") as fichier:
        contenu = fichier.read()
    with open(chemin_csv, "wb") as fichier:
        fichier.write(contenu[:len(contenu) // 2])  # la moitie du fichier seulement
    with pytest.raises(ValueError) as erreur:
        lire_predictions("FD001", "xgboost_phase3", str(tmp_path))
    assert chemin_csv in str(erreur.value)


def test_lire_predictions_fichier_absent_reste_file_not_found(tmp_path):
    """Un fichier absent leve toujours FileNotFoundError (le type d'erreur n'a pas change)."""
    with pytest.raises(FileNotFoundError):
        lire_predictions("FD001", "xgboost_phase3", str(tmp_path))


def test_lire_metadonnees_json_mal_forme_nomme_le_fichier(tmp_path):
    """Un JSON de metadonnees tronque leve une ValueError qui contient le chemin du JSON."""
    _, chemin_json = ecrire_fichiers_valides(tmp_path)
    with open(chemin_json, "w", encoding="utf-8") as fichier:
        fichier.write('{"sous_jeu": "FD001", ')
    with pytest.raises(ValueError) as erreur:
        lire_metadonnees("FD001", "xgboost_phase3", str(tmp_path))
    assert chemin_json in str(erreur.value)


def test_lire_metadonnees_cle_manquante_nomme_le_fichier(tmp_path):
    """Des metadonnees sans la cle 'date' levent une ValueError qui contient le chemin du JSON et le nom de la cle."""
    _, chemin_json = ecrire_fichiers_valides(tmp_path)
    with open(chemin_json, "r", encoding="utf-8") as fichier:
        meta = json.load(fichier)
    del meta["date"]
    with open(chemin_json, "w", encoding="utf-8") as fichier:
        json.dump(meta, fichier)
    with pytest.raises(ValueError) as erreur:
        lire_metadonnees("FD001", "xgboost_phase3", str(tmp_path))
    assert chemin_json in str(erreur.value)
    assert "date" in str(erreur.value)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
