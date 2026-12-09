"""
IVVQ, lettre V (deuxieme V) : VALIDATION. « Avons-nous construit le BON produit, celui qui repond au besoin reel ? »

La verification (test_2_verification.py) demande si le produit respecte ses exigences ecrites. La validation pose
une autre question : meme si toutes les exigences ecrites sont tenues, l'outil aide-t-il vraiment le responsable de
maintenance a savoir QUAND intervenir sur un moteur, avant la panne ? (cours IVVQ : un produit peut etre conforme a
chaque ligne de son cahier des charges et rater le besoin, comme l'a montre le 737 MAX.)

Chaque test ci-dessous est donc un SCENARIO D'USAGE : sa docstring commence par la question que se pose l'utilisateur,
entre guillemets. Il est juge sur la VERITE DU TERRAIN (la vraie RUL publiee par la NASA dans data/RUL_FD00X.txt),
pas seulement sur la conformite a une exigence. Les criteres ont ete ecrits AVANT les mesures ; un critere qui echoue
n'est pas assoupli : s'il s'agit d'une vraie limite du produit, le test est marque `xfail(strict=True)` avec le
chiffre mesure (il echouera « comme prevu » tant que la limite existe, et signalera si elle disparait).

Les identifiants VAL-Annn (A pour automatique) ne se confondent pas avec les fiches humaines VAL-01... de
docs/recette/fiches_ivvq_2026-12-09.md, qui restent a jouer par une personne.

Tests de ce fichier :
- VAL-A01 « Lequel de ces deux moteurs dois-je envoyer en maintenance ? »
- VAL-A02 « Sur toute ma flotte, l'outil me previent-il de chaque moteur proche de la panne ? » (un test par sous-jeu ;
  FD004 en xfail : rappel 48/53 = 0,906 < 0,95)
- VAL-A03 « Si je decide sur la borne basse de la fourchette, est-ce que je laisse passer un moteur dangereux ? »
- VAL-A04 « Pourquoi le modele pense-t-il que ce moteur s'use ? L'explication est-elle credible ? » (xfail : le 2e
  element le plus influent est le numero de cycle, pas un capteur)
- VAL-A09 complement de VAL-A04, critere ecrit APRES sa mesure : les 3 CAPTEURS les plus influents suivent l'usure
- VAL-A05 « Quel modele dois-je utiliser pour ma flotte ? »
- VAL-A06 « On me confie un moteur deja en service, dont j'ignore les premiers vols : l'outil m'alerte-t-il quand meme ? »
- VAL-A07 « Mon fichier est refuse : puis-je le corriger seul grace au message ? »
- VAL-A08 « Avec seulement 31 vols, l'outil me dit-il qu'il ne faut pas trop lui faire confiance ? »
"""

import os
import re

import pandas as pd
import pytest
from scipy.stats import spearmanr

from tests.ivvq.conftest import (
    COMMANDE_SANS_ORIGINE,
    DOSSIER_DONNEES,
    DOSSIER_MODELES,
    DOSSIER_RESULTATS,
    MOTEUR_PROCHE_PANNE,
    MOTEUR_SAIN,
    SEUIL_ALERTE,
    exiger_modeles,
)
from src import alertes
from src import explicabilite
from src import inference as inf
from src import sans_origine as so
from src.preprocessing import COLUMNS

# les quatre sous-jeux C-MAPSS, dans l'ordre
LISTE_SOUS_JEUX = ["FD001", "FD002", "FD003", "FD004"]

# rappel minimal des alertes, ecrit dans docs/protocole_evaluation.md (section 4) AVANT ces mesures
RAPPEL_MIN = so.RAPPEL_MIN_PROTOCOLE

# modele retenu par l'equipe : l'ensemble de 5 LSTM (colonne des fichiers de resultats 04h)
COLONNE_MODELE_RETENU = "lstm_5_graines"

# modeles dont l'intervalle de prediction est CALIBRE (docs/resultats/intervalles/README.md)
MODELES_INTERVALLE_CALIBRE = ["xgboost_phase3", "lightgbm", "random_forest"]

# critere de VAL-A04, fixe AVANT la mesure : |correlation de Spearman| capteur brut / RUL >= 0,5
CORRELATION_MIN_USURE = 0.5

# nombre de cycles retires au debut du moteur 34 dans VAL-A06 (il en reste 203 - 100 = 103)
CYCLES_RETIRES = 100

# longueur du suivi court de VAL-A08 : le moteur 1 de FD001 a exactement 31 cycles dans le jeu de test
NB_VOLS_COURT = 31


# ---------------------------------------------------------------------------------------------------
# Petites fonctions de lecture, partagees par les scenarios
# ---------------------------------------------------------------------------------------------------

def chemin_dernier_cycle_04h(sous_jeu):
    """
    Chemin du fichier des predictions des reseaux au dernier cycle observe des moteurs de test d'un sous-jeu.

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    str
        Le chemin (FD001 a un nom historique sans numero de sous-jeu).
    """
    # FD001 garde le nom de fichier d'origine, les autres sous-jeux portent leur nom en minuscules
    if sous_jeu == "FD001":
        nom = "04h_test_dernier_cycle.csv"
    else:
        nom = f"04h_{sous_jeu.lower()}_test_dernier_cycle.csv"
    return os.path.join(DOSSIER_RESULTATS, "04h", nom)


def lire_csv_ou_sauter(chemin, commande):
    """
    Lit un CSV de resultats ; saute le test, avec la commande a lancer, s'il est absent.

    Parameters
    ----------
    chemin : str
        Le chemin du fichier.
    commande : str
        La commande qui produit ce fichier (citee dans le message de saut).

    Returns
    -------
    pandas.DataFrame
        Le contenu du fichier.
    """
    # un artefact absent n'est pas un defaut du produit : on saute en disant quoi lancer
    if not os.path.exists(chemin):
        pytest.skip(f"fichier absent : {chemin} (lancer {commande})")
    return pd.read_csv(chemin)


def mesures_en_lignes(mesures):
    """
    Convertit des mesures (DataFrame aux 26 colonnes C-MAPSS) en liste de lignes de nombres, le format JSON de l'API.

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures d'un moteur.

    Returns
    -------
    list de list de float
        Une ligne de 26 nombres par cycle.
    """
    lignes = []
    # une ligne de l'API par cycle, colonnes dans l'ordre C-MAPSS
    for position in range(len(mesures)):
        ligne = []
        for colonne in COLUMNS:
            ligne.append(float(mesures[colonne].iloc[position]))
        lignes.append(ligne)
    return lignes


def ecrire_csv_excel_francais(mesures):
    """
    Ecrit des mesures comme le ferait Excel en francais : separateur « ; » et virgule decimale.

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures d'un moteur (26 colonnes C-MAPSS).

    Returns
    -------
    str
        Le contenu du fichier CSV, avec une ligne d'en-tete.
    """
    # premiere ligne : les noms de colonnes separes par des points-virgules
    lignes = [";".join(COLUMNS)]
    for position in range(len(mesures)):
        cases = []
        for colonne in COLUMNS:
            valeur = mesures[colonne].iloc[position]
            # numero de moteur et de cycle : des entiers, ecrits sans decimale
            if colonne == "unit_number" or colonne == "time_cycles":
                texte = str(int(valeur))
            else:
                # Excel en francais ecrit 0,0023 et non 0.0023
                texte = repr(float(valeur)).replace(".", ",")
            cases.append(texte)
        lignes.append(";".join(cases))
    return "\n".join(lignes)


def ecrire_texte_brut(mesures):
    """
    Ecrit des mesures au format C-MAPSS brut (nombres separes par des espaces, sans en-tete).

    Parameters
    ----------
    mesures : pandas.DataFrame
        Les mesures d'un moteur (26 colonnes C-MAPSS).

    Returns
    -------
    str
        Le contenu du fichier.
    """
    lignes = []
    # une ligne par cycle, les 26 valeurs separees par un espace
    for position in range(len(mesures)):
        cases = []
        for colonne in COLUMNS:
            cases.append(repr(float(mesures[colonne].iloc[position])))
        lignes.append(" ".join(cases))
    return "\n".join(lignes)


# ---------------------------------------------------------------------------------------------------
# VAL-A01 : choisir entre deux moteurs
# ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("modele", ["lstm", "xgboost_phase3"])
def test_val_a01_le_moteur_proche_de_la_panne_est_celui_envoye_en_maintenance(inference_fd001, modele):
    """
    VAL-A01 « Lequel de ces deux moteurs dois-je envoyer en maintenance ? » : au dernier cycle observe, le moteur 34 de
    FD001 (vraie RUL 7 cycles) est en alerte et le moteur 1 (vraie RUL 112) ne l'est pas, et ces deux decisions sont
    celles qu'aurait dictees la verite du terrain. Joue pour le modele retenu (LSTM, ensemble de 5) et pour XGBoost.

    Exigences : IH-05, IH-07, CO-29.
    Critere : classer_alerte(prediction, vraie RUL, 30) vaut « alerte correcte » pour le moteur 34 et « rien a
    signaler » pour le moteur 1.
    """
    # le test saute (avec la commande a lancer) si le modele n'a pas pu etre charge
    exiger_modeles(inference_fd001, [modele])

    # attendu pour chaque moteur, d'apres la verite du terrain
    attendus = {}
    attendus[MOTEUR_PROCHE_PANNE] = alertes.STATUT_ALERTE_CORRECTE
    attendus[MOTEUR_SAIN] = alertes.STATUT_RIEN_A_SIGNALER

    for moteur in [MOTEUR_PROCHE_PANNE, MOTEUR_SAIN]:
        # mesures brutes du moteur de test et sa vraie RUL (data/RUL_FD001.txt)
        donnees = inf.mesures_moteur_test("FD001", moteur)
        # prediction au dernier cycle observe, a partir des seules mesures 1..t (comme dans l'application)
        resultat = inf.predire_au_cycle(inference_fd001, donnees["mesures"], donnees["nb_cycles"], modeles=[modele])
        prediction = resultat["predictions"][modele]
        # decision de l'outil, confrontee a la verite du terrain
        en_alerte, statut = alertes.classer_alerte(prediction, donnees["rul_finale"], SEUIL_ALERTE)
        assert statut == attendus[moteur], (
            f"moteur {moteur} : {modele} predit {prediction:.1f} cycles (vraie RUL {donnees['rul_finale']:g}), "
            f"decision « {statut} » au lieu de « {attendus[moteur]} »"
        )


# ---------------------------------------------------------------------------------------------------
# VAL-A02 : rappel des alertes sur toute la flotte de test
# ---------------------------------------------------------------------------------------------------

# FD004 : limite reelle du produit, mesuree le 2026-12-09 (48 moteurs alertes sur 53 a vraie RUL <= 30)
MARQUE_FD004 = pytest.mark.xfail(
    strict=True,
    reason=("FD004 : rappel du LSTM retenu 48/53 = 0,906 < 0,95 (5 alertes manquees). Le seuil de 0,95 est celui du "
            "protocole (docs/protocole_evaluation.md, section 4), non tranche par l'equipe : voir ADR-0012."),
)

# un cas par sous-jeu ; seul FD004 porte la marque xfail
CAS_FLOTTE = []
for _sous_jeu in LISTE_SOUS_JEUX:
    if _sous_jeu == "FD004":
        CAS_FLOTTE.append(pytest.param(_sous_jeu, marks=MARQUE_FD004))
    else:
        CAS_FLOTTE.append(_sous_jeu)


@pytest.mark.parametrize("sous_jeu", CAS_FLOTTE)
def test_val_a02_toute_la_flotte_proche_de_la_panne_est_alertee(sous_jeu):
    """
    VAL-A02 « Sur toute ma flotte, l'outil me previent-il de chaque moteur proche de la panne ? » : avec le modele
    retenu (ensemble de 5 LSTM), on compte, parmi les moteurs de test dont la VRAIE RUL est d'au plus 30 cycles,
    ceux que l'outil met en alerte (RUL predite, ramenee a 0 si negative, d'au plus 30 cycles).

    Exigences : CO-29, EX-11.
    Critere : rappel = moteurs alertes / moteurs a vraie RUL <= 30, au moins 0,95 (docs/protocole_evaluation.md,
    section 4, ecrit avant la mesure), pour chaque sous-jeu.
    """
    # predictions du modele retenu au dernier cycle observe de chaque moteur de test
    tableau = lire_csv_ou_sauter(chemin_dernier_cycle_04h(sous_jeu), "python scripts/publier_reseaux_04h.py")

    nb_proches = 0  # moteurs a vraie RUL <= 30 : ceux qu'il fallait alerter
    nb_alertes_justes = 0  # parmi eux, ceux que l'outil a alertes
    nb_fausses_alertes = 0  # moteurs alertes alors qu'ils avaient de la marge (cout, pas danger)
    for position in range(len(tableau)):
        vraie = float(tableau["rul_vraie"].iloc[position])
        # une RUL negative n'a pas de sens : ramenee a 0, comme dans l'application
        predite = max(float(tableau[COLONNE_MODELE_RETENU].iloc[position]), 0.0)
        en_alerte, statut = alertes.classer_alerte(predite, vraie, SEUIL_ALERTE)
        if vraie <= SEUIL_ALERTE:
            nb_proches = nb_proches + 1
            if en_alerte:
                nb_alertes_justes = nb_alertes_justes + 1
        elif en_alerte:
            nb_fausses_alertes = nb_fausses_alertes + 1

    # un sous-jeu sans moteur proche de la panne ne permettrait pas de mesurer un rappel
    assert nb_proches > 0, f"{sous_jeu} : aucun moteur de test a vraie RUL <= 30"
    rappel = nb_alertes_justes / nb_proches
    assert rappel >= RAPPEL_MIN, (
        f"{sous_jeu} : rappel {nb_alertes_justes}/{nb_proches} = {rappel:.3f} < {RAPPEL_MIN} "
        f"({nb_proches - nb_alertes_justes} alertes manquees ; {nb_fausses_alertes} fausses alertes sur "
        f"{len(tableau) - nb_proches} moteurs avec de la marge)"
    )


# ---------------------------------------------------------------------------------------------------
# VAL-A03 : decider sur la borne basse de la fourchette
# ---------------------------------------------------------------------------------------------------

def test_val_a03_decider_sur_la_borne_basse_ne_laisse_passer_aucun_moteur_dangereux():
    """
    VAL-A03 « Si je decide sur la borne basse de la fourchette, est-ce que je laisse passer un moteur dangereux ? » :
    pour les trois modeles a intervalle CALIBRE (XGBoost, LightGBM, Random Forest) et les quatre sous-jeux, tout moteur
    de test dont la vraie RUL est d'au plus 30 cycles doit avoir une borne basse d'au plus 30 cycles.

    Le LSTM n'est volontairement PAS juge ici : son enveloppe (min / max des 5 reseaux) n'est pas un intervalle
    calibre, elle ne promet aucune couverture ; on ne peut donc rien lui reprocher ni rien affirmer (pour memoire, sur
    FD003 sa borne basse laisse passer 1 moteur dangereux sur 20).

    Exigences : IH-06, CO-28.
    Critere : 0 moteur a vraie RUL <= 30 avec une borne basse > 30, sur les 12 couples (modele, sous-jeu).
    Cout mesure le 2026-12-09 (fausses alertes de la regle « borne basse <= 30 » sur les moteurs qui avaient de la
    marge) : de 2 a 3 moteurs sur FD001, 17 a 18 sur FD002, 5 a 6 sur FD003, 21 sur FD004, selon le modele.
    """
    dangereux_manques = []  # descriptions des moteurs dangereux laisses passer
    nb_dangereux = 0  # nombre total de (modele, moteur) a vraie RUL <= 30 examines
    couts = []  # fausses alertes de la regle, par couple, pour le message
    for sous_jeu in LISTE_SOUS_JEUX:
        for modele in MODELES_INTERVALLE_CALIBRE:
            chemin = os.path.join(DOSSIER_RESULTATS, "intervalles", f"intervalles_{sous_jeu}__{modele}_brut.csv")
            tableau = lire_csv_ou_sauter(chemin, "python scripts/calibrer_intervalles.py")
            nb_fausses = 0
            for position in range(len(tableau)):
                vraie = float(tableau["rul_vraie"].iloc[position])
                borne_basse = float(tableau["borne_basse"].iloc[position])
                if vraie <= SEUIL_ALERTE:
                    # moteur dangereux : la regle doit le signaler
                    nb_dangereux = nb_dangereux + 1
                    if borne_basse > SEUIL_ALERTE:
                        moteur = int(tableau["moteur"].iloc[position])
                        dangereux_manques.append(f"{sous_jeu} {modele} moteur {moteur} (vraie {vraie:g}, "
                                                 f"borne basse {borne_basse:.1f})")
                elif borne_basse <= SEUIL_ALERTE:
                    # moteur avec de la marge mais signale : c'est le prix de la prudence
                    nb_fausses = nb_fausses + 1
            couts.append(f"{sous_jeu}/{modele} : {nb_fausses}")

    # verification de la couverture du test : sans moteur dangereux, le critere ne prouverait rien
    assert nb_dangereux > 0
    assert len(dangereux_manques) == 0, (
        f"{len(dangereux_manques)} moteurs dangereux sur {nb_dangereux} laisses passer : {dangereux_manques} "
        f"(fausses alertes de la regle : {couts})"
    )


# ---------------------------------------------------------------------------------------------------
# VAL-A04 et VAL-A09 : credibilite de l'explication
# ---------------------------------------------------------------------------------------------------

def correlations_usure_fd001():
    """
    |Correlation de Spearman| entre chaque colonne BRUTE de data/train_FD001.txt et la RUL non plafonnee.

    La RUL d'une ligne d'entrainement est le nombre de cycles restants avant la panne de ce moteur (dernier cycle du
    moteur moins cycle de la ligne). Calcul independant du code du modele : seules les donnees brutes sont lues.

    Returns
    -------
    dict
        nom de colonne -> |rho| (NaN pour une colonne constante).
    """
    chemin = os.path.join(DOSSIER_DONNEES, "train_FD001.txt")
    if not os.path.exists(chemin):
        pytest.skip(f"fichier absent : {chemin} (donnees NASA versionnees dans data/)")
    train = pd.read_csv(chemin, sep=r"\s+", header=None, names=COLUMNS)
    # dernier cycle de chaque moteur, recopie sur chacune de ses lignes
    dernier_cycle = train.groupby("unit_number")["time_cycles"].transform("max")
    rul = dernier_cycle - train["time_cycles"]
    correlations = {}
    for colonne in COLUMNS[1:]:
        # une colonne constante n'a pas de correlation definie : on la note NaN sans appeler scipy
        if train[colonne].nunique() < 2:
            correlations[colonne] = float("nan")
            continue
        rho = spearmanr(train[colonne], rul).correlation
        correlations[colonne] = abs(float(rho))
    return correlations


def importance_xgboost_fd001(inference):
    """
    Tableau d'importance globale de XGBoost sur FD001 (capteurs du plus influent au moins influent).

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles("FD001")`.

    Returns
    -------
    pandas.DataFrame
        Colonnes "capteur" et "importance" (cycles), triees.
    """
    exiger_modeles(inference, ["xgboost_phase3"])
    resultat = explicabilite.importance_globale(inference, "xgboost_phase3")
    # sans contributions natives, il n'y a rien a valider : on saute en le disant
    if not resultat["disponible"]:
        pytest.skip(resultat["message"])
    return resultat["importance"]


@pytest.mark.xfail(
    strict=True,
    reason=("Mesure du 2026-12-09 : les 3 elements les plus influents de XGBoost sur FD001 sont sensor_11 (|rho| 0,718), "
            "time_cycles (le numero de cycle, c'est-a-dire l'age du moteur, pas un capteur) et sensor_4 (|rho| 0,702). "
            "L'explication repose en partie sur l'age du moteur et non sur une usure mesuree."),
)
def test_val_a04_les_trois_elements_les_plus_influents_sont_des_capteurs_d_usure(inference_fd001):
    """
    VAL-A04 « Pourquoi le modele pense-t-il que ce moteur s'use ? L'explication est-elle credible ? » : les 3 elements
    les plus influents de XGBoost sur FD001 (importance globale, moyenne des |valeurs de Shapley| sur les moteurs de
    test) doivent etre des capteurs qui suivent vraiment l'usure dans les donnees brutes de la NASA.

    Exigences : IH-08, CO-25, CO-26.
    Critere (fixe AVANT la mesure) : chacun des 3 est un capteur (« sensor_N ») et |correlation de Spearman| entre sa
    valeur BRUTE et la RUL non plafonnee, sur data/train_FD001.txt, est d'au moins 0,5.
    """
    importance = importance_xgboost_fd001(inference_fd001)
    correlations = correlations_usure_fd001()

    echecs = []  # elements du top 3 qui ne satisfont pas le critere
    for position in range(3):
        groupe = importance["capteur"].iloc[position]
        if not groupe.startswith("sensor_"):
            echecs.append(f"{groupe} (rang {position + 1}) n'est pas un capteur")
            continue
        rho = correlations[groupe]
        if not rho >= CORRELATION_MIN_USURE:
            echecs.append(f"{groupe} (rang {position + 1}) : |rho| = {rho:.3f} < {CORRELATION_MIN_USURE}")
    assert len(echecs) == 0, f"explication peu credible : {echecs}"


def test_val_a09_les_trois_capteurs_les_plus_influents_suivent_l_usure(inference_fd001):
    """
    VAL-A09 (complement de VAL-A04, critere ecrit APRES la mesure de VAL-A04, qui reste en echec attendu) : une fois
    mis de cote les elements qui ne sont pas des capteurs (le numero de cycle), les 3 CAPTEURS les plus influents de
    XGBoost sur FD001 suivent-ils l'usure ? Sert a detecter une regression de l'explication ; ne remplace pas VAL-A04.

    Exigences : IH-08, CO-25, CO-26.
    Critere : |correlation de Spearman| valeur brute / RUL non plafonnee, sur data/train_FD001.txt, d'au moins 0,5
    pour chacun des 3 premiers capteurs (mesure du 2026-12-09 : sensor_11 0,718, sensor_4 0,702, sensor_15 0,666).
    """
    importance = importance_xgboost_fd001(inference_fd001)
    correlations = correlations_usure_fd001()

    # les 3 premiers groupes qui sont des capteurs, dans l'ordre d'influence
    capteurs = []
    for position in range(len(importance)):
        groupe = importance["capteur"].iloc[position]
        if groupe.startswith("sensor_") and len(capteurs) < 3:
            capteurs.append(groupe)
    assert len(capteurs) == 3

    echecs = []
    for capteur in capteurs:
        rho = correlations[capteur]
        if not rho >= CORRELATION_MIN_USURE:
            echecs.append(f"{capteur} : |rho| = {rho:.3f}")
    assert len(echecs) == 0, f"capteurs influents qui ne suivent pas l'usure : {echecs}"


# ---------------------------------------------------------------------------------------------------
# VAL-A05 : le modele conseille sert-il la securite ?
# ---------------------------------------------------------------------------------------------------

def test_val_a05_le_modele_retenu_est_le_plus_precis_et_le_plus_sur():
    """
    VAL-A05 « Quel modele dois-je utiliser pour ma flotte ? » : sur les 100 moteurs de test de FD001, le modele mis
    en avant par l'outil (LSTM, ensemble de 5) a a la fois la plus petite erreur (RMSE) et le moins d'alertes manquees
    parmi les modeles « origine connue » compares. Le choix affiche sert donc la securite, pas seulement la precision.

    Exigences : IH-09, CO-24.
    Critere : dans docs/resultats/sans_origine/test_resume.csv, lignes k == 0, famille == « actuel », sous_jeu ==
    « FD001 » : le RMSE et le nombre d'alertes manquees du lstm sont les plus petits (egalite admise).
    Mesure du 2026-12-09 : lstm 11,16 et 0 ; xgboost_phase3 12,78 et 5 ; lightgbm 12,76 et 4. Le prix : 1 fausse
    alerte pour le LSTM, 0 pour les arbres.
    """
    chemin = os.path.join(DOSSIER_RESULTATS, "sans_origine", "test_resume.csv")
    resume = lire_csv_ou_sauter(chemin, COMMANDE_SANS_ORIGINE)
    # les modeles « origine connue », historique complet (k = 0), sur FD001
    filtre = (resume["k"] == 0) & (resume["famille"] == "actuel") & (resume["sous_jeu"] == "FD001")
    lignes = resume[filtre].reset_index(drop=True)
    modeles = list(lignes["modele"])
    assert "lstm" in modeles, f"le modele retenu manque dans {chemin} : {modeles}"
    assert len(modeles) >= 2, "un seul modele : rien a comparer"

    # valeurs du modele retenu
    retenu = lignes[lignes["modele"] == "lstm"].iloc[0]
    defauts = []
    for position in range(len(lignes)):
        autre = lignes.iloc[position]
        if autre["modele"] == "lstm":
            continue
        if autre["rmse"] < retenu["rmse"]:
            defauts.append(f"{autre['modele']} plus precis (RMSE {autre['rmse']:.2f} < {retenu['rmse']:.2f})")
        if autre["alertes_manquees"] < retenu["alertes_manquees"]:
            defauts.append(f"{autre['modele']} plus sur ({autre['alertes_manquees']:g} alertes manquees < "
                           f"{retenu['alertes_manquees']:g})")
    assert len(defauts) == 0, f"le modele retenu n'est pas le meilleur choix : {defauts}"


# ---------------------------------------------------------------------------------------------------
# VAL-A06 : moteur deja en service, premiers vols inconnus
# ---------------------------------------------------------------------------------------------------

def test_val_a06_un_moteur_repris_en_cours_de_vie_est_quand_meme_alerte():
    """
    VAL-A06 « On me confie un moteur deja en service, dont j'ignore les premiers vols : l'outil m'alerte-t-il quand
    meme ? » : le moteur 34 de FD001 (vraie RUL 7 cycles) est donne SANS ses 100 premiers cycles, renumerotes a
    partir de 1 (103 vols restants). Comme dans l'API (sous-jeu « auto »), le sous-jeu est d'abord detecte, puis les
    modeles « sans origine » de ce sous-jeu predisent.

    Exigences : CO-29, IH-07.
    Critere : la fiabilite annoncee est « fiable » (103 >= 54 vols) et au moins un modele disponible est en alerte.
    Sous Windows, seul LightGBM repond (ANO-02 : les fichiers XGBoost sans origine ne se relisent pas) : le test
    exige au moins un modele, et non les deux.
    """
    dossier = os.path.join(DOSSIER_MODELES, so.SOUS_DOSSIER_MODELES)
    if not os.path.isdir(dossier):
        pytest.skip(f"dossier absent : {dossier} (lancer {COMMANDE_SANS_ORIGINE})")

    donnees = inf.mesures_moteur_test("FD001", MOTEUR_PROCHE_PANNE)
    mesures = donnees["mesures"]
    # on retire les 100 premiers cycles : l'outil ne sait pas quand ce moteur a commence a voler
    coupees = mesures[mesures["time_cycles"] > CYCLES_RETIRES].copy().reset_index(drop=True)
    coupees["time_cycles"] = coupees["time_cycles"] - CYCLES_RETIRES
    assert len(coupees) == donnees["nb_cycles"] - CYCLES_RETIRES

    # chemin du produit : detection du sous-jeu (FD003 attendu pour un moteur a un seul regime), puis prediction
    detection = so.detecter_sous_jeu(coupees)
    charges = so.charger_modeles_sans_origine(detection["sous_jeu"])
    if len(charges["modeles"]) == 0:
        pytest.skip(f"aucun modele sans origine lisible pour {detection['sous_jeu']} (lancer {COMMANDE_SANS_ORIGINE})")
    resultat = so.predire_sans_origine(coupees, detection["sous_jeu"], charges)

    assert resultat["fiabilite"]["fiable"] is True, resultat["fiabilite"]["raison"]
    # au moins un modele disponible doit prevenir l'utilisateur
    modeles_en_alerte = []
    for cle in resultat["alertes"]:
        if resultat["alertes"][cle]:
            modeles_en_alerte.append(cle)
    assert len(modeles_en_alerte) >= 1, (
        f"aucune alerte pour un moteur a 7 cycles de la panne (sous-jeu detecte {detection['sous_jeu']}) : "
        f"predictions {resultat['predictions']}"
    )


# ---------------------------------------------------------------------------------------------------
# VAL-A07 : corriger seul un fichier refuse
# ---------------------------------------------------------------------------------------------------

def test_val_a07_un_fichier_refuse_se_corrige_en_suivant_le_message():
    """
    VAL-A07 « Mon fichier est refuse : puis-je le corriger seul grace au message ? » : (a) un CSV enregistre par un
    Excel en francais (separateur « ; », virgules decimales) est refuse ; on applique LITTERALEMENT la consigne du
    message (remplacer la virgule decimale par un point) et le fichier est accepte. (b) Une valeur de capteur absurde
    est refusee avec la plage admise ; on la remplace par le milieu de la plage LUE DANS LE MESSAGE, et le fichier est
    accepte.

    Exigences : SE-03.
    Critere : chaque message de refus contient la consigne (« utiliser le point » ; « plage admise [a ; b] »), et le
    fichier corrige selon cette seule consigne est lu sans erreur, avec le bon nombre de cycles.
    """
    donnees = inf.mesures_moteur_test("FD001", MOTEUR_SAIN)
    mesures = donnees["mesures"]

    # (a) CSV d'Excel francais : refuse, avec la consigne du point decimal
    contenu_excel = ecrire_csv_excel_francais(mesures)
    with pytest.raises(inf.ErreurFichierMesures) as erreur_a:
        inf.lire_fichier_mesures(contenu_excel, "FD001")
    message_a = str(erreur_a.value)
    assert "utiliser le point" in message_a, message_a
    # application litterale de la consigne : chaque virgule (decimale, le separateur etant « ; ») devient un point
    corrige_a = contenu_excel.replace(",", ".")
    relues_a = inf.lire_fichier_mesures(corrige_a, "FD001")
    assert len(relues_a) == donnees["nb_cycles"]

    # (b) valeur absurde de capteur (sensor_11 a 1000 sur le dernier cycle) : refusee avec la plage admise
    absurdes = mesures.copy()
    derniere = len(absurdes) - 1
    absurdes.loc[derniere, "sensor_11"] = 1000.0
    contenu_absurde = ecrire_texte_brut(absurdes)
    with pytest.raises(inf.ErreurFichierMesures) as erreur_b:
        inf.lire_fichier_mesures(contenu_absurde, "FD001")
    message_b = str(erreur_b.value)
    # la plage admise est ecrite « plage admise [minimum ; maximum] » : c'est elle que l'utilisateur lit
    trouve = re.search(r"plage admise \[([-0-9.e+]+) ; ([-0-9.e+]+)\]", message_b)
    assert trouve is not None, f"le message ne donne pas la plage admise : {message_b}"
    minimum = float(trouve.group(1))
    maximum = float(trouve.group(2))
    assert "sensor_11" in message_b, message_b
    # l'utilisateur remplace la valeur par une valeur de la plage indiquee (ici le milieu)
    corrigees = absurdes.copy()
    corrigees.loc[derniere, "sensor_11"] = (minimum + maximum) / 2.0
    relues_b = inf.lire_fichier_mesures(ecrire_texte_brut(corrigees), "FD001")
    assert len(relues_b) == donnees["nb_cycles"]


# ---------------------------------------------------------------------------------------------------
# VAL-A08 : un suivi court est annonce peu fiable
# ---------------------------------------------------------------------------------------------------

def test_val_a08_un_suivi_de_31_vols_est_annonce_peu_fiable():
    """
    VAL-A08 « Avec seulement 31 vols, l'outil me dit-il qu'il ne faut pas trop lui faire confiance ? » : le moteur 1
    de FD001 (31 vols) est envoye a l'API (POST /predire, mode sans origine, sous-jeu « auto », comme un client qui ne
    sait rien du moteur). La reponse doit dire que l'estimation est peu fiable, et pourquoi, en chiffres.

    tests/test_api.py couvre deja un suivi de 10 vols (drapeau « fiable » faux) ; ce scenario-ci verifie en plus ce
    que lit l'utilisateur : la phrase de raison cite le nombre de vols recus (31) et le minimum demande (54).

    Exigences : IH-07, SE-03.
    Critere : reponse 200, fiabilite.fiable faux, fiabilite.raison contient « 31 » et « 54 ».
    """
    dossier = os.path.join(DOSSIER_MODELES, so.SOUS_DOSSIER_MODELES)
    if not os.path.isdir(dossier):
        pytest.skip(f"dossier absent : {dossier} (lancer {COMMANDE_SANS_ORIGINE})")
    # import ici : l'API charge FastAPI, inutile aux autres scenarios
    from fastapi.testclient import TestClient
    from api import principal

    donnees = inf.mesures_moteur_test("FD001", MOTEUR_SAIN)
    assert donnees["nb_cycles"] == NB_VOLS_COURT

    demande = {}
    demande["sous_jeu"] = "auto"
    demande["origine_connue"] = False
    demande["mesures"] = mesures_en_lignes(donnees["mesures"])
    client = TestClient(principal.app)
    reponse = client.post("/predire", json=demande)
    if reponse.status_code == 503:
        pytest.skip(f"aucun modele sans origine disponible (lancer {COMMANDE_SANS_ORIGINE}) : {reponse.text}")
    assert reponse.status_code == 200, reponse.text

    fiabilite = reponse.json()["fiabilite"]
    assert fiabilite["fiable"] is False, fiabilite
    assert str(NB_VOLS_COURT) in fiabilite["raison"], fiabilite["raison"]
    assert str(so.NB_VOLS_MIN_FIABLE) in fiabilite["raison"], fiabilite["raison"]
