"""
Tests unitaires de src/features.py : variables glissantes et ecart a l'etat initial.

Principe verifie : une variable calculee au cycle t ne lit jamais un cycle > t (pas de fuite du futur) ni un
AUTRE moteur. Chaque valeur attendue est calculee a la main sur un moteur de 6 cycles. Aucun fichier de data/,
models/ ou sorties/ n'est lu.

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_features.py
"""

import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src.features import (  # noqa: E402
    ajouter_ecart_etat_initial,
    ajouter_features_glissantes,
    calculer_ecart_etat_initial,
    construire_features_glissantes,
    construire_liste_features,
    construire_liste_features_ecart_initial,
    lister_colonnes_suffixe,
    remplir_nan_ecarts_types,
)


def fabriquer_moteur_de_6_cycles():
    """Renvoie un moteur de 6 cycles dont le capteur vaut 1, 2, 3, 4, 5, 6 (valeurs simples a moyenner a la main)."""
    return pd.DataFrame({
        "unit_number": [1, 1, 1, 1, 1, 1],
        "time_cycles": [1, 2, 3, 4, 5, 6],
        "sensor_1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })


# ---------------------------------------------------------------------------------------------------
# Moyenne et ecart-type glissants
# ---------------------------------------------------------------------------------------------------

def test_moyenne_glissante_calculee_a_la_main_sur_6_cycles():
    """Prouve la moyenne glissante (fenetre 3) sur 1..6 : [1, 1.5, 2, 3, 4, 5] (moyenne partielle au debut)."""
    resultat = ajouter_features_glissantes(fabriquer_moteur_de_6_cycles(), ["sensor_1"], fenetre=3)
    # cycle 1 : 1 ; cycle 2 : (1+2)/2 ; cycle 3 : (1+2+3)/3 ; cycle 4 : (2+3+4)/3 ; cycle 5 : (3+4+5)/3 ; cycle 6 : (4+5+6)/3
    assert resultat["sensor_1_glissante_moy"].tolist() == [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]


def test_ecart_type_glissant_calcule_a_la_main_sur_6_cycles():
    """
    Prouve l'ecart-type glissant (fenetre 3, ddof = 1) : NaN au cycle 1 (une seule valeur), racine(0.5) au cycle 2
    (valeurs 1 et 2), puis 1 partout (trois valeurs consecutives : ecart-type 1).
    """
    resultat = ajouter_features_glissantes(fabriquer_moteur_de_6_cycles(), ["sensor_1"], fenetre=3)
    ecarts = resultat["sensor_1_glissante_std"].tolist()
    assert math.isnan(ecarts[0])  # une seule valeur : pas d'ecart-type
    assert ecarts[1] == pytest.approx(math.sqrt(0.5))  # valeurs 1, 2 : moyenne 1.5, variance (0.25+0.25)/1 = 0.5
    assert ecarts[2:] == pytest.approx([1.0, 1.0, 1.0, 1.0])  # trois valeurs consecutives : variance 1


def test_features_glissantes_ne_lisent_jamais_le_futur():
    """
    Prouve la causalite : on change la valeur du cycle 6 (6 -> 600), les moyennes et ecarts-types des cycles 1 a 5
    restent identiques. Seul le cycle 6 lui-meme change.
    """
    base = fabriquer_moteur_de_6_cycles()
    modifie = base.copy()
    modifie.loc[5, "sensor_1"] = 600.0  # le "futur" de tous les cycles 1 a 5
    res_base = ajouter_features_glissantes(base, ["sensor_1"], fenetre=3)
    res_modifie = ajouter_features_glissantes(modifie, ["sensor_1"], fenetre=3)
    for colonne in ["sensor_1_glissante_moy", "sensor_1_glissante_std"]:
        passe_base = res_base[colonne].to_numpy()[:5]
        passe_modifie = res_modifie[colonne].to_numpy()[:5]
        np.testing.assert_array_equal(passe_base, passe_modifie)  # NaN du cycle 1 compris (egaux entre eux)
    assert res_base["sensor_1_glissante_moy"].iloc[5] != res_modifie["sensor_1_glissante_moy"].iloc[5]


def test_features_glissantes_ne_melangent_pas_deux_moteurs():
    """
    Prouve qu'un moteur ne voit pas l'autre : le moteur 2 (100, 200, 300) a une moyenne glissante de 100 au 1er cycle
    et 150 au 2e, alors que les cycles precedents du moteur 1 (valeurs 1 a 6) ne comptent pas.
    """
    moteur_1 = fabriquer_moteur_de_6_cycles()
    moteur_2 = pd.DataFrame({
        "unit_number": [2, 2, 2],
        "time_cycles": [1, 2, 3],
        "sensor_1": [100.0, 200.0, 300.0],
    })
    tableau = pd.concat([moteur_1, moteur_2], ignore_index=True)
    resultat = ajouter_features_glissantes(tableau, ["sensor_1"], fenetre=3)
    moyennes_moteur_2 = resultat.loc[resultat["unit_number"] == 2, "sensor_1_glissante_moy"].tolist()
    assert moyennes_moteur_2 == [100.0, 150.0, 200.0]  # (100), (100+200)/2, (100+200+300)/3


def test_features_glissantes_ne_modifient_pas_le_tableau_d_entree():
    """Prouve que ajouter_features_glissantes renvoie une copie : le tableau de l'appelant n'a pas de nouvelle colonne."""
    base = fabriquer_moteur_de_6_cycles()
    ajouter_features_glissantes(base, ["sensor_1"], fenetre=3)
    assert list(base.columns) == ["unit_number", "time_cycles", "sensor_1"]


def test_remplissage_des_nan_du_premier_cycle_par_zero():
    """Prouve que le NaN du 1er cycle (ecart-type d'une seule valeur) devient 0, et que rien d'autre ne change."""
    avec_features = ajouter_features_glissantes(fabriquer_moteur_de_6_cycles(), ["sensor_1"], fenetre=3)
    # 1 moteur x 1 capteur = 1 NaN attendu
    rempli = remplir_nan_ecarts_types(avec_features, ["sensor_1_glissante_std"], nb_nan_attendu=1)
    assert rempli["sensor_1_glissante_std"].iloc[0] == 0.0
    assert rempli["sensor_1_glissante_std"].iloc[1] == pytest.approx(math.sqrt(0.5))  # le 2e cycle est intact


def test_remplissage_refuse_un_nombre_de_nan_inattendu():
    """Prouve le garde-fou : si le nombre de NaN n'est pas 1 par moteur et par capteur, on le signale au lieu de masquer."""
    avec_features = ajouter_features_glissantes(fabriquer_moteur_de_6_cycles(), ["sensor_1"], fenetre=3)
    with pytest.raises(AssertionError):
        remplir_nan_ecarts_types(avec_features, ["sensor_1_glissante_std"], nb_nan_attendu=2)


def test_construire_features_glissantes_enchaine_les_deux_etapes():
    """Prouve que le pipeline complet renvoie les bonnes colonnes, aucun NaN, et 0 au 1er cycle de CHAQUE moteur."""
    moteur_2 = pd.DataFrame({"unit_number": [2, 2, 2], "time_cycles": [1, 2, 3], "sensor_1": [100.0, 200.0, 300.0]})
    tableau = pd.concat([fabriquer_moteur_de_6_cycles(), moteur_2], ignore_index=True)
    resultat, colonnes_moyenne, colonnes_ecart_type = construire_features_glissantes(tableau, ["sensor_1"], 3)
    assert colonnes_moyenne == ["sensor_1_glissante_moy"]
    assert colonnes_ecart_type == ["sensor_1_glissante_std"]
    assert resultat["sensor_1_glissante_std"].isna().sum() == 0  # plus aucun NaN
    premiers_cycles = resultat[resultat["time_cycles"] == 1]  # 1er cycle de chacun des 2 moteurs
    assert premiers_cycles["sensor_1_glissante_std"].tolist() == [0.0, 0.0]


def test_lister_colonnes_suffixe_garde_l_ordre_des_colonnes():
    """Prouve que seules les colonnes qui finissent par le suffixe sont retrouvees, dans l'ordre du tableau."""
    colonnes = ["a_glissante_std", "a_glissante_moy", "b_glissante_std", "time_cycles"]
    assert lister_colonnes_suffixe(colonnes, "_glissante_std") == ["a_glissante_std", "b_glissante_std"]


def test_liste_des_features_ordre_capteurs_moyennes_ecarts_puis_time_cycles():
    """Prouve l'ordre des features attendu par les modeles : capteurs, moyennes, ecarts-types, time_cycles (jamais unit_number)."""
    features = construire_liste_features(["s1", "s2"], ["s1_moy", "s2_moy"], ["s1_std", "s2_std"])
    assert features == ["s1", "s2", "s1_moy", "s2_moy", "s1_std", "s2_std", "time_cycles"]
    assert "unit_number" not in features  # une etiquette de moteur n'est pas une mesure


def test_liste_des_features_ecart_initial_ordre_capteurs_time_cycles_ecarts():
    """Prouve l'ordre du jeu retenu (04e) : capteurs lisses, puis time_cycles, puis les ecarts a l'etat initial."""
    features = construire_liste_features_ecart_initial(["s1", "s2"], ["s1_ecartinit_20", "s2_ecartinit_20"])
    assert features == ["s1", "s2", "time_cycles", "s1_ecartinit_20", "s2_ecartinit_20"]


# ---------------------------------------------------------------------------------------------------
# Ecart a l'etat initial
# ---------------------------------------------------------------------------------------------------

def test_ecart_etat_initial_exemple_de_la_docstring():
    """Prouve l'exemple documente : k = 3 et x = [10, 12, 14, 20] -> references [10, 11, 12, 12], ecarts [0, 1, 2, 8]."""
    ecarts = calculer_ecart_etat_initial([10, 12, 14, 20], k=3)
    assert ecarts.tolist() == [0.0, 1.0, 2.0, 8.0]


def test_ecart_etat_initial_calcule_a_la_main_sur_6_cycles():
    """
    Prouve le calcul sur un moteur de 6 cycles, k = 3, x = [2, 4, 6, 8, 10, 12] :
    references [2, 3, 4, 4, 4, 4] (moyenne des t premiers cycles tant que t < 3, puis moyenne FIGEE des 3 premiers = 4),
    donc ecarts [0, 1, 2, 4, 6, 8].
    """
    ecarts = calculer_ecart_etat_initial([2, 4, 6, 8, 10, 12], k=3)
    assert ecarts.tolist() == [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]


def test_ecart_etat_initial_ne_lit_jamais_le_futur():
    """
    Prouve la causalite : changer le cycle 6, 4 ou 3 (-> 1000) ne change aucun des ecarts des
    cycles precedents. Pour t < k la reference n'utilise que les t cycles deja vus, pas les k premiers.
    """
    base = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    ecarts_base = calculer_ecart_etat_initial(base, k=3)

    futur_6 = list(base)
    futur_6[5] = 1000.0  # on change le dernier cycle
    ecarts_6 = calculer_ecart_etat_initial(futur_6, k=3)
    assert ecarts_6[:5].tolist() == ecarts_base[:5].tolist()

    futur_4 = list(base)
    futur_4[3] = 1000.0  # on change le 4e cycle (apres la reference de k = 3 cycles)
    ecarts_4 = calculer_ecart_etat_initial(futur_4, k=3)
    assert ecarts_4[:3].tolist() == ecarts_base[:3].tolist()  # les 3 premiers cycles ne bougent pas

    futur_3 = list(base)
    futur_3[2] = 1000.0  # on change le 3e cycle (t = k) : les cycles 1 et 2 ne doivent pas le voir
    ecarts_3 = calculer_ecart_etat_initial(futur_3, k=3)
    assert ecarts_3[:2].tolist() == ecarts_base[:2].tolist()  # une reference "moyenne des 3 premiers" les ferait bouger
    assert ecarts_3[2] != ecarts_base[2]  # le cycle modifie change bien : le test est sensible


def test_ecart_etat_initial_premier_cycle_vaut_zero():
    """Prouve qu'au tout premier cycle l'ecart vaut 0 : la reference est la valeur elle-meme."""
    assert calculer_ecart_etat_initial([37.5, 40.0, 41.0], k=2)[0] == 0.0


def test_ecart_etat_initial_moteur_plus_court_que_k():
    """Prouve qu'un moteur de 2 cycles avec k = 3 reste causal : x = [1, 3] -> references [1, 2], ecarts [0, 1]."""
    assert calculer_ecart_etat_initial([1, 3], k=3).tolist() == [0.0, 1.0]


def test_ajouter_ecart_etat_initial_moteur_par_moteur_sans_melange():
    """
    Prouve qu'un moteur ne voit pas l'autre : moteur 1 = [2, 4, 6, 8, 10, 12] (ecarts 0, 1, 2, 4, 6, 8) et moteur 2 =
    [100, 100, 100] (ecarts 0, 0, 0). Si les moteurs etaient melanges, le moteur 2 aurait des ecarts enormes.
    """
    moteur_1 = pd.DataFrame({
        "unit_number": [1] * 6,
        "time_cycles": [1, 2, 3, 4, 5, 6],
        "sensor_1": [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
    })
    moteur_2 = pd.DataFrame({"unit_number": [2] * 3, "time_cycles": [1, 2, 3], "sensor_1": [100.0] * 3})
    tableau = pd.concat([moteur_1, moteur_2], ignore_index=True)

    resultat, colonnes = ajouter_ecart_etat_initial(tableau, ["sensor_1"], k=3)

    assert colonnes == ["sensor_1_ecartinit_3"]  # nom : <capteur>_ecartinit_<k>
    assert resultat["sensor_1_ecartinit_3"].tolist() == [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 0.0, 0.0, 0.0]
    assert "sensor_1_ecartinit_3" not in tableau.columns  # le tableau de l'appelant n'est pas modifie


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
