"""
Tests de src/explicabilite_reseaux.py (gradients integres des reseaux ; ce ne sont PAS des valeurs de Shapley).

Lancement, depuis la racine du depot : python -m pytest -q -p no:cacheprovider tests/test_explicabilite_reseaux.py

Propriete centrale prouvee : la COMPLETUDE. Somme des attributions = sortie du reseau pour le moteur observe -
sortie du reseau pour le moteur neuf moyen, a l'erreur de discretisation du chemin pres. Elle est prouvee sur un
petit modele lineaire (ou la methode a une formule exacte) et sur l'ensemble LSTM reel de models/04h/ (FD001 et
FD004). Les tests qui lisent les poids se sautent, avec la commande a lancer, quand les poids manquent.
"""

import copy
import os
import sys

import numpy as np
import pytest
import torch
from torch import nn

# racine du depot (dossier parent de tests/) importable, pour "import src..." quel que soit le dossier de lancement
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import explicabilite_reseaux as er  # noqa: E402  (importe xgboost et lightgbm avant torch)
from src import inference as inf  # noqa: E402
from src.sous_jeux import charger_sous_jeu  # noqa: E402

COMMANDE_POIDS = "python scripts/sauvegarder_poids_04h.py"
TOLERANCE_LINEAIRE = 1e-6  # modele lineaire : formule exacte, a l'arrondi float32 pres
MOTEURS = [1, 20]  # deux moteurs de test
SOUS_JEUX = ["FD001", "FD004"]
# Seuils de completude, mesures le 2026-12-09 sur les 12 cas de ces tests (2 sous-jeux x 2 moteurs x 3 cycles), 64 pas :
# somme de Riemann aux points milieux : ecart de completude maximal 0,0043 cycle, ecart maximal d'une contribution a un
# calcul a 1024 pas 0,0016 cycle. Somme "a gauche" (alpha = k / n, mutation essayee a la main puis retiree) : 0,154 et 0,589.
# Les seuils (0,02 cycle) laissent une marge de 4 a 5 fois a la bonne methode et font echouer la mauvaise.
TOLERANCE_IMPORTANCE = 1e-4  # importance de la flotte preparee d'un coup vs moteur par moteur (mesure : voir le test)
SEUIL_COMPLETUDE_CYCLES = 0.02
SEUIL_ECART_A_1024_PAS = 0.02
# moteurs d'ENTRAINEMENT en fin de vie (sorties tres basses, pente plus forte) : mesure du 2026-12-09, 0,125 cycle au plus
# sur les 28 moteurs a sortie negative parmi les 30 premiers de FD001 ; le maximum archive sur les 100 moteurs de test de FD001 est 0,044 cycle
SEUIL_COMPLETUDE_FIN_DE_VIE = 0.2


class ModeleLineaire(nn.Module):
    """Petit "reseau" lineaire : sortie = somme de (poids x entree) sur toute la fenetre. Les gradients integres ont une formule exacte."""

    def __init__(self, longueur, nb_entrees):
        """
        Tire des poids au hasard (graine fixee ici pour que le test soit reproductible).

        Parameters
        ----------
        longueur : int
            Nombre de cycles de la fenetre.
        nb_entrees : int
            Nombre de variables par cycle.
        """
        super().__init__()
        generateur = torch.Generator().manual_seed(0)
        self.poids = nn.Parameter(torch.randn(longueur, nb_entrees, generator=generateur))

    def forward(self, x):
        """
        Calcule la sortie de chaque fenetre du lot.

        Parameters
        ----------
        x : torch.Tensor
            Les fenetres, forme (lot, longueur, nb_entrees).

        Returns
        -------
        torch.Tensor
            Forme (lot,) : somme de poids x entree.
        """
        return (x * self.poids).sum(dim=(1, 2))


def charger_reseau_ou_sauter(sous_jeu):
    """
    Charge l'ensemble LSTM d'un sous-jeu sans rien entrainer, ou saute le test si les poids manquent.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    dict
        Le resultat de `src.inference.charger_modeles` (cle "lstm" seulement).
    """
    for chemin in inf.chemins_poids_reseau(sous_jeu, "lstm"):
        if not os.path.exists(chemin):
            pytest.skip(f"poids du LSTM de {sous_jeu} absents (lancer {COMMANDE_POIDS})")
    inference = inf.charger_modeles(sous_jeu, modeles=["lstm"], entrainer_si_absent=False, sauvegarder=False)
    if "lstm" not in inference["modeles"]:
        pytest.skip(f"LSTM de {sous_jeu} indisponible : {inference['indisponibles']}")
    return inference


@pytest.fixture(scope="module")
def reseaux_charges():
    """Les ensembles LSTM de FD001 et FD004, charges une seule fois pour tout le fichier (le chargement prepare le sous-jeu)."""
    charges = {}
    for sous_jeu in SOUS_JEUX:
        charges[sous_jeu] = charger_reseau_ou_sauter(sous_jeu)
    return charges


def cycles_a_verifier(nb_cycles):
    """
    Trois cycles d'un moteur : un debut de vie, le milieu, le dernier cycle observe.

    Parameters
    ----------
    nb_cycles : int
        Nombre de cycles du moteur de test.

    Returns
    -------
    list de int
        Les trois cycles.
    """
    return [min(10, nb_cycles), nb_cycles // 2, nb_cycles]


def test_modele_lineaire_gradients_integres_egaux_a_poids_fois_ecart():
    """Pour f(x) = somme(w x), les gradients integres valent exactement w * (x - x'), et la somme vaut f(x) - f(x')."""
    longueur, nb_entrees = 6, 4
    reseau = ModeleLineaire(longueur, nb_entrees)
    generateur = np.random.RandomState(1)
    fenetre = generateur.uniform(0.0, 1.0, size=(longueur, nb_entrees)).astype(np.float32)
    reference = generateur.uniform(0.0, 1.0, size=(longueur, nb_entrees)).astype(np.float32)

    calcul = er.gradients_integres([reseau], fenetre, reference, nb_pas=8, echelle=1.0)

    poids = reseau.poids.detach().numpy().astype(np.float64)
    attendu = poids * (fenetre.astype(np.float64) - reference.astype(np.float64))
    assert np.max(np.abs(calcul["attributions"] - attendu)) < TOLERANCE_LINEAIRE
    # completude : somme des attributions = f(x) - f(x')
    ecart = calcul["attributions"].sum() - (calcul["valeur_fenetre"] - calcul["valeur_reference"])
    assert abs(ecart) < 1e-4


def test_completude_sur_lensemble_lstm_reel(reseaux_charges):
    """LSTM reel, FD001 et FD004, 2 moteurs x 3 cycles : completude a 0,02 cycle, contributions a 0,02 cycle d'un calcul a 1024 pas, 128 pas <= 16 pas."""
    somme_16 = 0.0
    somme_128 = 0.0
    for sous_jeu in SOUS_JEUX:
        inference = reseaux_charges[sous_jeu]
        for numero in MOTEURS:
            donnees = inf.mesures_moteur_test(sous_jeu, numero)
            for cycle in cycles_a_verifier(donnees["nb_cycles"]):
                a_64 = er.expliquer_reseau(inference, donnees["mesures"], cycle)
                a_16 = er.expliquer_reseau(inference, donnees["mesures"], cycle, nb_pas=16)
                a_128 = er.expliquer_reseau(inference, donnees["mesures"], cycle, nb_pas=128)
                assert a_64["disponible"] is True
                assert a_64["methode"] == "gradients_integres"
                assert "Shapley" in a_64["nom_methode"] and "pas des valeurs" in a_64["nom_methode"]
                assert a_64["nb_pas"] == 64 and a_64["nb_reseaux"] == 5
                assert a_64["ecart_completude"] <= SEUIL_COMPLETUDE_CYCLES, (sous_jeu, numero, cycle, a_64["ecart_completude"])
                # case par case : chaque contribution est proche de celle d'un calcul a 1024 pas (une somme "a gauche" echoue)
                a_1024 = er.expliquer_reseau(inference, donnees["mesures"], cycle, nb_pas=1024)
                for variable in a_64["contributions"]:
                    ecart_variable = abs(a_64["contributions"][variable] - a_1024["contributions"][variable])
                    assert ecart_variable <= SEUIL_ECART_A_1024_PAS, (sous_jeu, numero, cycle, variable, ecart_variable)
                # recalcul independant : somme des contributions par variable, par capteur et par pas de la fenetre
                attendu = a_64["prediction_modele"] - a_64["reference"]
                total = sum(a_64["contributions"].values())
                assert abs(total - attendu) == pytest.approx(a_64["ecart_completude"], abs=1e-6)
                assert sum(a_64["par_capteur"].values()) == pytest.approx(total, abs=1e-6)
                assert sum(a_64["par_pas_de_fenetre"]) == pytest.approx(total, abs=1e-6)
                # plus de pas : l'ecart ne grossit pas (marge de 1e-3 cycle : bruit de calcul en float32)
                assert a_128["ecart_completude"] <= a_16["ecart_completude"] + 1e-3, (sous_jeu, numero, cycle)
                somme_16 = somme_16 + a_16["ecart_completude"]
                somme_128 = somme_128 + a_128["ecart_completude"]
    assert somme_128 < somme_16  # sur l'ensemble des cas, 128 pas sont strictement plus precis que 16


def test_variable_egale_a_la_reference_a_une_attribution_nulle(reseaux_charges):
    """Une variable qui vaut la reference sur toute la fenetre a une attribution exactement nulle ; les autres non."""
    inference = reseaux_charges["FD001"]
    entree = inference["modeles"]["lstm"]
    reference = er.fenetre_reference(inference, "lstm")
    generateur = np.random.RandomState(2)
    fenetre = reference + generateur.normal(0.0, 0.1, size=reference.shape).astype(np.float32)
    colonne_figee = 3
    fenetre[:, colonne_figee] = reference[:, colonne_figee]  # cette variable ne bouge pas par rapport au moteur neuf

    calcul = er.gradients_integres(entree["objets"], fenetre, reference)
    assert np.all(calcul["attributions"][:, colonne_figee] == 0.0)
    assert np.max(np.abs(calcul["attributions"][:, colonne_figee + 1])) > 0.0  # une variable voisine, elle, contribue


def test_cycles_futurs_sans_effet_sur_lexplication(reseaux_charges):
    """Causalite : modifier les mesures des cycles posterieurs a t ne change pas l'explication au cycle t."""
    inference = reseaux_charges["FD001"]
    donnees = inf.mesures_moteur_test("FD001", 20)  # 184 cycles : le cycle 50 a un futur a bouleverser
    mesures = donnees["mesures"]
    cycle = 50
    avant = er.expliquer_reseau(inference, mesures, cycle)

    modifiees = mesures.copy()
    futur = modifiees["time_cycles"] > cycle
    for colonne in inf.COLONNES_PLAGE:
        modifiees.loc[futur, colonne] = modifiees.loc[futur, colonne] * 5.0 + 1.0  # futur bouleverse
    apres = er.expliquer_reseau(inference, modifiees, cycle)

    for variable in avant["contributions"]:
        assert apres["contributions"][variable] == avant["contributions"][variable]
    assert apres["par_pas_de_fenetre"] == avant["par_pas_de_fenetre"]
    assert apres["prediction_modele"] == avant["prediction_modele"]


def test_reinitialisation_des_poids_change_nettement_lexplication(reseaux_charges):
    """Contrôle de coherence (Adebayo et al., 2018) : avec des poids reinitialises (graine fixe), l'explication differe nettement de celle du reseau entraine."""
    inference = reseaux_charges["FD001"]
    entree = inference["modeles"]["lstm"]
    donnees = inf.mesures_moteur_test("FD001", 20)
    cycle = donnees["nb_cycles"]  # fin de vie : explication forte pour le reseau entraine
    entraine = er.expliquer_reseau(inference, donnees["mesures"], cycle)

    # memes architectures, poids retires au hasard avec une graine fixe
    torch.manual_seed(0)
    aleatoires = []
    for reseau in entree["objets"]:
        copie = copy.deepcopy(reseau)  # meme architecture, memes dimensions
        for module in copie.modules():
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()
        aleatoires.append(copie)
    entree_aleatoire = dict(entree)
    entree_aleatoire["objets"] = aleatoires
    inference_aleatoire = dict(inference)
    inference_aleatoire["modeles"] = {"lstm": entree_aleatoire}
    hasard = er.expliquer_reseau(inference_aleatoire, donnees["mesures"], cycle)

    capteurs = sorted(entraine["par_capteur"].keys())
    vecteur_entraine = np.array([entraine["par_capteur"][capteur] for capteur in capteurs])
    vecteur_hasard = np.array([hasard["par_capteur"][capteur] for capteur in capteurs])
    correlation = float(np.corrcoef(vecteur_entraine, vecteur_hasard)[0, 1])
    distance_relative = float(np.abs(vecteur_entraine - vecteur_hasard).sum() / np.abs(vecteur_entraine).sum())
    assert abs(correlation) < 0.8, correlation
    assert distance_relative > 0.5, distance_relative


def test_la_fenetre_expliquee_redonne_la_prediction_de_predire_au_cycle(reseaux_charges):
    """La prediction affichee de l'explication est celle de `predire_au_cycle` (moyenne des sorties ramenees a 0), a 1e-6."""
    for sous_jeu in SOUS_JEUX:
        inference = reseaux_charges[sous_jeu]
        for numero in MOTEURS:
            donnees = inf.mesures_moteur_test(sous_jeu, numero)
            for cycle in cycles_a_verifier(donnees["nb_cycles"]):
                explication = er.expliquer_reseau(inference, donnees["mesures"], cycle)
                prediction = inf.predire_au_cycle(inference, donnees["mesures"], cycle)["predictions"]["lstm"]
                assert abs(explication["prediction_affichee"] - prediction) < 1e-6, (sous_jeu, numero, cycle)
                # brute = affichee seulement si CHACUN des 5 reseaux sort une valeur >= 0 (la moyenne ne suffit pas :
                # un reseau negatif ramene a 0 releve la moyenne des sorties affichees)
                if min(explication["predictions_reseaux"]) >= 0.0:
                    assert abs(explication["prediction_modele"] - explication["prediction_affichee"]) < 1e-6


def test_la_reference_ne_lit_que_le_train(reseaux_charges, monkeypatch):
    """La reference "moteur neuf moyen" n'appelle le lecteur de fichiers qu'avec "train" (EX-10), et elle est gardee en memoire."""
    inference = reseaux_charges["FD001"]
    appels = []
    lecteur = er.charger_sous_jeu

    def lecteur_espion(sous_jeu, partie="train"):
        """Note la partie lue (train ou test) puis appelle le vrai lecteur."""
        appels.append(partie)
        return lecteur(sous_jeu, partie)

    monkeypatch.setattr(er, "charger_sous_jeu", lecteur_espion)
    er._REFERENCES.clear()  # force le calcul
    premiere = er.fenetre_reference(inference, "lstm")
    assert appels == ["train"]
    seconde = er.fenetre_reference(inference, "lstm")  # depuis la memoire : aucune nouvelle lecture
    assert appels == ["train"]
    assert seconde is premiere
    entree = inference["modeles"]["lstm"]
    assert premiere.shape == (entree["longueur_fenetre"], len(entree["colonnes_entree"]))


def test_importance_globale_egale_a_la_moyenne_des_explications(reseaux_charges):
    """L'importance globale (flotte preparee d'un coup) = moyenne de |par_capteur| des explications moteur par moteur au dernier cycle."""
    inference = reseaux_charges["FD001"]
    globale = er.importance_globale_reseau(inference, "lstm", numeros_moteurs=MOTEURS)
    assert globale["disponible"] is True
    assert globale["nb_moteurs"] == 2
    assert "pas des valeurs de Shapley" in globale["nom_methode"]

    valeurs = {}
    for numero in MOTEURS:
        donnees = inf.mesures_moteur_test("FD001", numero)
        explication = er.expliquer_reseau(inference, donnees["mesures"], donnees["nb_cycles"])
        for capteur in explication["par_capteur"]:
            if capteur not in valeurs:
                valeurs[capteur] = []
            valeurs[capteur].append(abs(explication["par_capteur"][capteur]))
    for capteur in valeurs:
        attendu = float(np.mean(valeurs[capteur]))
        trouve = float(globale["importance"][globale["importance"]["capteur"] == capteur]["importance"].iloc[0])
        assert trouve == pytest.approx(attendu, abs=TOLERANCE_IMPORTANCE), capteur
    importances = list(globale["importance"]["importance"])
    assert importances == sorted(importances, reverse=True)


def test_modele_sans_reseau_donne_un_message_et_pas_une_exception(reseaux_charges):
    """Un modele absent de l'objet d'inference (arbres, reference naive) donne le message, jamais une exception."""
    inference = reseaux_charges["FD001"]
    donnees = inf.mesures_moteur_test("FD001", 1)
    for modele in ["random_forest", "xgboost_phase3", "reference_naive", "cnn1d"]:
        explication = er.expliquer_reseau(inference, donnees["mesures"], 10, modele=modele)
        assert explication["disponible"] is False
        assert "non disponible pour ce modèle" in explication["message"]
        importance = er.importance_globale_reseau(inference, modele)
        assert importance["disponible"] is False


def test_reseau_a_sortie_negative_prediction_affichee_differente_de_la_brute(reseaux_charges):
    """Moteurs d'ENTRAINEMENT en fin de vie (un reseau sort une valeur negative) : affichee = predire_au_cycle (1e-6), differente de la brute."""
    inference = reseaux_charges["FD001"]
    train = charger_sous_jeu("FD001", "train")
    trouves = 0
    for numero in range(1, 31):
        mesures = train[train["unit_number"] == numero].sort_values("time_cycles").reset_index(drop=True)
        cycle = int(mesures["time_cycles"].max())
        explication = er.expliquer_reseau(inference, mesures, cycle)
        if min(explication["predictions_reseaux"]) >= 0.0:
            continue  # aucun reseau negatif pour ce moteur
        trouves = trouves + 1
        prediction = inf.predire_au_cycle(inference, mesures, cycle)["predictions"]["lstm"]
        assert abs(explication["prediction_affichee"] - prediction) < 1e-6, numero
        assert abs(explication["prediction_affichee"] - explication["prediction_modele"]) > 1e-3, numero
        # la completude porte sur la sortie BRUTE, y compris quand elle est negative
        assert explication["ecart_completude"] <= SEUIL_COMPLETUDE_FIN_DE_VIE, numero
    assert trouves >= 5, trouves  # le cas est bien exerce (89 moteurs d'entrainement sur 100 au dernier cycle)


def test_cnn1d_completude_selon_le_nombre_de_pas():
    """CNN 1D, moteurs d'ENTRAINEMENT de FD001 : l'ecart diminue avec le nombre de pas et reste sous 0,5 cycle au pas par defaut (256)."""
    chemins = inf.chemins_poids_reseau("FD001", "cnn1d")
    for chemin in chemins:
        if not os.path.exists(chemin):
            pytest.skip(f"poids du CNN 1D de FD001 absents (lancer {COMMANDE_POIDS})")
    inference = inf.charger_modeles("FD001", modeles=["cnn1d"], entrainer_si_absent=False, sauvegarder=False)
    assert er.nb_pas_par_defaut("cnn1d") == 256
    assert er.nb_pas_par_defaut("lstm") == 64
    train = charger_sous_jeu("FD001", "train")
    pire = {64: 0.0, 256: 0.0, 1024: 0.0}
    for numero in [1, 2, 3]:
        mesures = train[train["unit_number"] == numero].sort_values("time_cycles").reset_index(drop=True)
        nb_cycles = int(mesures["time_cycles"].max())
        for cycle in [nb_cycles // 2, nb_cycles]:
            for nb_pas in pire:
                explication = er.expliquer_reseau(inference, mesures, cycle, modele="cnn1d", nb_pas=nb_pas)
                pire[nb_pas] = max(pire[nb_pas], explication["ecart_completude"])
            par_defaut = er.expliquer_reseau(inference, mesures, cycle, modele="cnn1d")
            assert par_defaut["nb_pas"] == 256
    assert pire[1024] < pire[256] < pire[64], pire
    assert pire[256] < 0.5, pire  # mesure : 0,26 cycle au plus (limite ecrite dans NB_PAS_PAR_TYPE)


def test_cle_de_cache_de_la_reference_depend_de_la_definition_de_la_fenetre(reseaux_charges):
    """Un autre objet d'inference (colonnes d'entree ou longueur differentes) ne recoit jamais la reference d'un autre."""
    inference = reseaux_charges["FD001"]
    er._REFERENCES.clear()
    premiere = er.fenetre_reference(inference, "lstm")
    entree = inference["modeles"]["lstm"]
    # meme sous-jeu, meme modele, mais une fenetre plus courte : cle differente, reference recalculee a la bonne forme
    entree_courte = dict(entree)
    entree_courte["longueur_fenetre"] = 10
    inference_courte = dict(inference)
    inference_courte["modeles"] = {"lstm": entree_courte}
    assert er.cle_reference(inference_courte, "lstm") != er.cle_reference(inference, "lstm")
    courte = er.fenetre_reference(inference_courte, "lstm")
    assert courte.shape == (10, premiere.shape[1])
    # et la reference d'origine n'a pas ete ecrasee
    assert er.fenetre_reference(inference, "lstm") is premiere
    # ecart a l'etat initial different : cle differente aussi
    entree_autre = dict(entree)
    entree_autre["ecart_initial"] = 99
    inference_autre = dict(inference)
    inference_autre["modeles"] = {"lstm": entree_autre}
    assert er.cle_reference(inference_autre, "lstm") != er.cle_reference(inference, "lstm")


def test_gradients_integres_sous_torch_no_grad():
    """Un appel sous `torch.no_grad()` (serveur d'inference) donne le meme resultat : le calcul force torch.enable_grad()."""
    reseau = ModeleLineaire(5, 3)
    generateur = np.random.RandomState(3)
    fenetre = generateur.uniform(0.0, 1.0, size=(5, 3)).astype(np.float32)
    reference = generateur.uniform(0.0, 1.0, size=(5, 3)).astype(np.float32)
    normal = er.gradients_integres([reseau], fenetre, reference, nb_pas=4, echelle=1.0)
    with torch.no_grad():
        sans_gradient = er.gradients_integres([reseau], fenetre, reference, nb_pas=4, echelle=1.0)
    assert np.array_equal(normal["attributions"], sans_gradient["attributions"])


def test_moteur_inexistant_donne_un_message_clair(reseaux_charges):
    """`importance_globale_reseau` avec un numero de moteur absent du test : ValueError qui nomme le moteur, pas une erreur numpy."""
    inference = reseaux_charges["FD001"]
    with pytest.raises(ValueError, match="absent"):
        er.importance_globale_reseau(inference, "lstm", numeros_moteurs=[1, 9999])
    with pytest.raises(ValueError, match="9999"):
        er.importance_globale_reseau(inference, "lstm", numeros_moteurs=[9999])
    with pytest.raises(ValueError, match="au moins un moteur"):
        er.importance_globale_reseau(inference, "lstm", numeros_moteurs=[])


def test_importance_signee_et_part_positive_coherentes(reseaux_charges):
    """Le tableau donne la moyenne signee et la part positive ; |moyenne signee| <= importance ; par_moteur redonne les memes chiffres."""
    inference = reseaux_charges["FD001"]
    resultat = er.importance_globale_reseau(inference, "lstm", numeros_moteurs=[1, 2, 3, 4])
    tableau = resultat["importance"]
    par_moteur = resultat["par_moteur"]
    assert list(par_moteur.index) == [1, 2, 3, 4]
    for ligne in range(len(tableau)):
        capteur = tableau["capteur"].iloc[ligne]
        assert abs(tableau["contribution_moyenne"].iloc[ligne]) <= tableau["importance"].iloc[ligne] + 1e-9
        assert 0.0 <= tableau["part_positive"].iloc[ligne] <= 1.0
        assert tableau["contribution_moyenne"].iloc[ligne] == pytest.approx(par_moteur[capteur].mean(), abs=1e-9)
        assert tableau["part_positive"].iloc[ligne] == pytest.approx((par_moteur[capteur] > 0.0).mean(), abs=1e-9)
    assert 100.0 < resultat["reference"] < 130.0  # moteur neuf moyen : RUL proche du plafond de 125
