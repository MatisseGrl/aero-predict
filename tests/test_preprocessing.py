"""
Tests unitaires de src/preprocessing.py : capteurs constants, normalisation min-max, lissage, RUL et plafond.

Chaque test construit un PETIT tableau a la main (quelques lignes) dont le resultat attendu se calcule de tete,
et l'explique en commentaire. Aucun fichier de data/, models/ ou sorties/ n'est lu : ces tests passent sur un
clone neuf du depot, sauf test_lisser_par_moteur_egal_lisser_capteurs_sur_le_train_de_fd001, qui lit
data/train_FD001.txt (versionne, donc present sur un clone neuf). Ce sont les verifications que l'equipe peut montrer au jury pour les regles anti-fuite
de la Phase 1 (normalisation apprise sur le train seulement, lissage causal et moteur par moteur).

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_preprocessing.py
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

import src.features as features  # noqa: E402
from src.sous_jeux import lisser_par_moteur  # noqa: E402
from src.preprocessing import (  # noqa: E402
    calculer_rul,
    find_constant_sensors,
    get_sensor_columns,
    load_fd001,
    lisser_capteurs,
    normalize_minmax,
    plafonner_rul,
)

# les deux fonctions de lissage doivent satisfaire les memes regles (causalite, moteur par moteur, copie)
FONCTIONS_LISSAGE = [lisser_capteurs, lisser_par_moteur]


def test_get_sensor_columns_garde_seulement_les_capteurs_dans_l_ordre():
    """Prouve que seules les colonnes "sensor_*" sont gardees, dans l'ordre : sinon on normaliserait unit_number."""
    colonnes = ["unit_number", "time_cycles", "op_setting_1", "sensor_2", "sensor_1", "RUL"]
    # seules sensor_2 puis sensor_1 commencent par "sensor_" ; l'ordre d'entree est conserve (2 avant 1)
    assert get_sensor_columns(colonnes) == ["sensor_2", "sensor_1"]


def test_capteurs_constants_detectes():
    """Prouve qu'un capteur qui ne prend qu'une valeur est detecte : il ne peut pas renseigner sur la degradation."""
    df = pd.DataFrame({
        "sensor_1": [5.0, 5.0, 5.0, 5.0],  # toujours 5 -> constant
        "sensor_2": [1.0, 2.0, 3.0, 4.0],  # varie -> a garder
        "sensor_3": [0.5, 0.5, 0.5, 0.5],  # toujours 0.5 -> constant
    })
    constants = find_constant_sensors(df, ["sensor_1", "sensor_2", "sensor_3"])
    assert constants == ["sensor_1", "sensor_3"]  # sensor_2 n'est pas dans la liste


def test_capteur_presque_constant_n_est_pas_retire():
    """Prouve qu'un capteur qui varie meme tres peu (une seule valeur differente) n'est PAS retire a tort."""
    df = pd.DataFrame({"sensor_1": [5.0, 5.0, 5.0, 5.0001]})  # 2 valeurs distinctes -> pas constant
    assert find_constant_sensors(df, ["sensor_1"]) == []


def test_retrait_des_capteurs_constants_garde_les_autres_colonnes():
    """
    Montre le comportement de pandas (drop) sur les colonnes restantes. La preuve que le PROJET retire bien sur le
    test les capteurs trouves sur le train est faite plus bas, par test_preparer_test_applique_scaler_et_capteurs_du_train.
    """
    df = pd.DataFrame({
        "unit_number": [1, 1, 1],
        "time_cycles": [1, 2, 3],
        "sensor_1": [7.0, 7.0, 7.0],
        "sensor_2": [1.0, 2.0, 3.0],
    })
    constants = find_constant_sensors(df, get_sensor_columns(df.columns))
    restant = df.drop(columns=constants)
    assert list(restant.columns) == ["unit_number", "time_cycles", "sensor_2"]


def test_minmax_ramene_le_train_entre_0_et_1():
    """Prouve que sur le train le minimum devient 0 et le maximum 1 : valeurs 0, 5, 10 -> 0, 0.5, 1."""
    train = pd.DataFrame({"sensor_1": [0.0, 5.0, 10.0]})
    train_normalise, scaler = normalize_minmax(train, ["sensor_1"])
    # (x - min) / (max - min) avec min = 0 et max = 10 : 0/10, 5/10, 10/10
    assert train_normalise["sensor_1"].tolist() == [0.0, 0.5, 1.0]
    assert scaler.data_min_[0] == 0.0  # le scaler a retenu le minimum du train
    assert scaler.data_max_[0] == 10.0  # ... et son maximum


def test_minmax_ne_modifie_pas_le_tableau_d_entree():
    """Prouve que normalize_minmax travaille sur une copie : le tableau de l'appelant garde ses valeurs brutes."""
    train = pd.DataFrame({"sensor_1": [0.0, 5.0, 10.0]})
    normalize_minmax(train, ["sensor_1"])
    assert train["sensor_1"].tolist() == [0.0, 5.0, 10.0]


def test_minmax_appris_sur_le_train_seulement_valeur_test_hors_plage():
    """
    Illustre la propriete de sklearn dont le projet depend : un scaler appris sur le train (min 0, max 10), en
    transform seul, donne 2.0 pour 20 et -1.0 pour -10. Ce n'est PAS la preuve d'absence de fuite dans le projet
    (voir test_preparer_test_applique_scaler_et_capteurs_du_train, qui passe par preparer_test).
    """
    train = pd.DataFrame({"sensor_1": [0.0, 5.0, 10.0]})
    _, scaler = normalize_minmax(train, ["sensor_1"])  # min/max appris ICI, sur le train uniquement
    test = pd.DataFrame({"sensor_1": [20.0, -10.0, 5.0]})  # 20 depasse le max du train, -10 est sous son min
    # transform seul, comme src/features.py::preparer_test : (20 - 0) / 10 = 2 ; (-10 - 0) / 10 = -1 ; 5 / 10 = 0.5
    valeurs = scaler.transform(test[["sensor_1"]])[:, 0].tolist()
    assert valeurs == [2.0, -1.0, 0.5]
    # le scaler n'a pas bouge apres avoir vu le test : toujours les bornes du train
    assert scaler.data_min_[0] == 0.0
    assert scaler.data_max_[0] == 10.0


def faire_chargeur_fd001(train, test):
    """
    Renvoie une fonction qui remplace load_fd001 : elle rend le petit train ou le petit test construit dans le test,
    selon l'argument, sans lire data/.
    """
    def faux_load_fd001(split):
        """Rend une copie du train (split "train") ou du test (autre valeur), comme le vrai load_fd001."""
        if split == "train":
            return train.copy()
        return test.copy()

    return faux_load_fd001


def faire_chargeur_rul_test(valeurs):
    """Renvoie une fonction qui remplace charger_rul_test : elle rend le tableau de RUL donne, sans lire data/."""
    def faux_charger_rul_test():
        """Rend les RUL vraies au dernier cycle de chaque moteur test."""
        return np.array(valeurs)

    return faux_charger_rul_test


def test_preparer_test_applique_scaler_et_capteurs_du_train(monkeypatch):
    """
    Prouve, par le vrai chemin du projet (preparer_train puis preparer_test), que le test est normalise avec le scaler
    du TRAIN et perd les capteurs constants du TRAIN : c'est la regle anti-fuite que le jury peut verifier.
    """
    # train : 1 moteur, 3 cycles ; sensor_1 va de 0 a 10 (min 0, max 10) ; sensor_2 est constant (7) donc retire
    train = pd.DataFrame({
        "unit_number": [1, 1, 1],
        "time_cycles": [1, 2, 3],
        "sensor_1": [0.0, 5.0, 10.0],
        "sensor_2": [7.0, 7.0, 7.0],
    })
    # test : 1 moteur, 1 cycle ; sensor_1 = 20 depasse le max du train ; sensor_2 = 3 differe du 7 du train
    test = pd.DataFrame({"unit_number": [1], "time_cycles": [1], "sensor_1": [20.0], "sensor_2": [3.0]})
    # on remplace le chargement des fichiers NASA par nos petits tableaux
    monkeypatch.setattr(features, "load_fd001", faire_chargeur_fd001(train, test))
    monkeypatch.setattr(features, "charger_rul_test", faire_chargeur_rul_test([50]))

    contexte_train = features.preparer_train(fenetre=3)
    # sensor_2 ne prend qu'une valeur sur le train : il est detecte constant
    assert contexte_train["constant_sensors"] == ["sensor_2"]

    contexte_test = features.preparer_test(contexte_train)
    # (20 - 0) / (10 - 0) = 2.0 ; un scaler re-appris sur le test (un seul point) donnerait 0.0
    assert contexte_test["test"]["sensor_1"].tolist() == [2.0]
    # le capteur constant du train est retire du test, meme si sa valeur de test (3) differe
    assert "sensor_2" not in contexte_test["test"].columns


@pytest.mark.parametrize("fonction_lissage", FONCTIONS_LISSAGE)
def test_lissage_moyenne_mobile_valeurs_calculees_a_la_main(fonction_lissage):
    """Prouve la moyenne mobile : fenetre 3 sur [1, 2, 3, 10] donne [1, 1.5, 2, 5] (debut de serie : moyenne partielle)."""
    df = pd.DataFrame({"unit_number": [1, 1, 1, 1], "sensor_1": [1.0, 2.0, 3.0, 10.0]})
    lisse = fonction_lissage(df, ["sensor_1"], fenetre=3)
    # cycle 1 : 1 ; cycle 2 : (1+2)/2 = 1.5 ; cycle 3 : (1+2+3)/3 = 2 ; cycle 4 : (2+3+10)/3 = 5
    assert lisse["sensor_1"].tolist() == [1.0, 1.5, 2.0, 5.0]


@pytest.mark.parametrize("fonction_lissage", FONCTIONS_LISSAGE)
def test_lissage_causal_un_cycle_futur_ne_change_pas_le_passe(fonction_lissage):
    """
    Prouve la causalite : on change la valeur du cycle 4 (de 10 a 1000), les lissages des cycles 1 a 3 restent
    identiques. Si le lissage lisait le futur, le cycle 3 changerait.
    """
    base = pd.DataFrame({"unit_number": [1, 1, 1, 1], "sensor_1": [1.0, 2.0, 3.0, 10.0]})
    modifie = base.copy()
    modifie.loc[3, "sensor_1"] = 1000.0  # on ne touche que le dernier cycle (le "futur" des cycles 1 a 3)
    lisse_base = fonction_lissage(base, ["sensor_1"], fenetre=3)["sensor_1"].tolist()
    lisse_modifie = fonction_lissage(modifie, ["sensor_1"], fenetre=3)["sensor_1"].tolist()
    assert lisse_base[:3] == lisse_modifie[:3]  # le passe est inchange
    assert lisse_base[3] != lisse_modifie[3]  # seul le cycle modifie lui-meme change (preuve que le test est sensible)


@pytest.mark.parametrize("fonction_lissage", FONCTIONS_LISSAGE)
def test_lissage_ne_melange_jamais_deux_moteurs(fonction_lissage):
    """
    Prouve que le lissage se fait moteur par moteur : le 1er cycle du moteur 2 (100) reste 100, il n'est pas
    moyenne avec les derniers cycles du moteur 1 (valeurs 1 et 3).
    """
    df = pd.DataFrame({
        "unit_number": [1, 1, 2, 2],
        "sensor_1": [1.0, 3.0, 100.0, 200.0],
    })
    lisse = fonction_lissage(df, ["sensor_1"], fenetre=3)
    # moteur 1 : [1, (1+3)/2 = 2] ; moteur 2 : [100, (100+200)/2 = 150] (jamais de melange avec le moteur 1)
    assert lisse["sensor_1"].tolist() == [1.0, 2.0, 100.0, 150.0]


@pytest.mark.parametrize("fonction_lissage", FONCTIONS_LISSAGE)
def test_lissage_ne_modifie_pas_le_tableau_d_entree(fonction_lissage):
    """Prouve que la fonction de lissage renvoie une copie : le tableau de l'appelant garde ses valeurs brutes."""
    df = pd.DataFrame({"unit_number": [1, 1, 1], "sensor_1": [1.0, 2.0, 9.0]})
    fonction_lissage(df, ["sensor_1"], fenetre=3)
    assert df["sensor_1"].tolist() == [1.0, 2.0, 9.0]


@pytest.mark.parametrize("fonction_lissage", FONCTIONS_LISSAGE)
def test_lissage_accepte_une_colonne_entiere_brute(fonction_lissage):
    """
    Prouve qu'une colonne capteur ENTIERE (cas de sensor_17 dans FD001 brut) est lissee sans erreur : pandas 3
    refuse d'ecrire des flottants dans une colonne entiere, d'ou la conversion en float dans lisser_capteurs.
    """
    df = pd.DataFrame({"unit_number": [1, 1, 1, 1], "sensor_1": [1, 2, 3, 10]})  # entiers, comme dans le fichier brut
    lisse = fonction_lissage(df, ["sensor_1"], fenetre=3)
    # memes valeurs qu'avec des flottants : [1, 1.5, 2, 5]
    assert lisse["sensor_1"].tolist() == [1.0, 1.5, 2.0, 5.0]
    assert df["sensor_1"].tolist() == [1, 2, 3, 10]  # le tableau d'entree garde ses entiers


def test_lisser_par_moteur_egal_lisser_capteurs_sur_le_train_de_fd001():
    """
    Prouve que lisser_par_moteur (la fonction rapide, utilisee par la demonstration et les sous-jeux) donne
    exactement les memes valeurs que lisser_capteurs (la fonction de reference) sur le train de FD001 brut.
    Lit data/train_FD001.txt (versionne) : aucun jeu de test, rien n'est regle d'apres ce controle.
    """
    train = load_fd001("train")
    capteurs = get_sensor_columns(train.columns)
    reference = lisser_capteurs(train, capteurs, fenetre=5)
    rapide = lisser_par_moteur(train, capteurs, 5)
    # memes colonnes capteurs, a la tolerance des flottants pres (l'ordre des additions peut differer)
    np.testing.assert_allclose(
        rapide[capteurs].to_numpy(dtype=float), reference[capteurs].to_numpy(dtype=float), rtol=0, atol=1e-9
    )
    # les colonnes qui ne sont pas des capteurs (unit_number, time_cycles, op_setting_*) ne sont pas touchees
    autres = []
    for colonne in train.columns:
        if colonne not in capteurs:
            autres.append(colonne)
    pd.testing.assert_frame_equal(rapide[autres], reference[autres])


def test_rul_derniere_ligne_vaut_zero_et_decroit_de_un_par_cycle():
    """Prouve RUL = dernier cycle - cycle courant, moteur par moteur : moteur 1 (4 cycles) -> 3,2,1,0 ; moteur 2 -> 1,0."""
    df = pd.DataFrame({
        "unit_number": [1, 1, 1, 1, 2, 2],
        "time_cycles": [1, 2, 3, 4, 1, 2],
    })
    avec_rul = calculer_rul(df)
    # moteur 1 : dernier cycle 4 -> 4-1, 4-2, 4-3, 4-4 ; moteur 2 : dernier cycle 2 -> 2-1, 2-2
    assert avec_rul["RUL"].tolist() == [3, 2, 1, 0, 1, 0]


def test_plafonnement_remplace_seulement_les_valeurs_au_dessus_du_plafond():
    """Prouve le plafond a 125 : 200 et 126 deviennent 125 ; 125, 124 et 0 restent tels quels (pas de plafonnement a >=)."""
    df = pd.DataFrame({"RUL": [200, 126, 125, 124, 0]})
    cappee = plafonner_rul(df, plafond=125)
    assert cappee["RUL_cappee"].tolist() == [125, 125, 125, 124, 0]
    assert df["RUL"].tolist() == [200, 126, 125, 124, 0]  # la RUL brute n'est pas modifiee


def test_rul_puis_plafond_enchaines_sur_un_moteur():
    """Prouve la chaine calculee puis plafonnee : moteur de 6 cycles, plafond 3 -> RUL 5,4,3,2,1,0 devient 3,3,3,2,1,0."""
    df = pd.DataFrame({"unit_number": [1] * 6, "time_cycles": [1, 2, 3, 4, 5, 6]})
    cappee = plafonner_rul(calculer_rul(df), plafond=3)
    assert cappee["RUL"].tolist() == [5, 4, 3, 2, 1, 0]
    assert cappee["RUL_cappee"].tolist() == [3, 3, 3, 2, 1, 0]


def test_plafond_par_defaut_est_125():
    """Prouve que le plafond par defaut est bien celui du cahier des charges (125) : 300 -> 125, 100 -> 100."""
    df = pd.DataFrame({"RUL": [300, 100]})
    assert plafonner_rul(df)["RUL_cappee"].tolist() == [125, 100]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
