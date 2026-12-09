"""
IVVQ, lettre V (deuxieme V) : VALIDATION. « Avons-nous construit le BON produit, celui qui repond au besoin reel ? »

La verification (test_2_verification.py) demande si le produit respecte ses exigences ecrites. La validation pose
une autre question : meme si toutes les exigences ecrites sont tenues, l'outil aide-t-il vraiment le responsable de
maintenance a savoir QUAND intervenir sur un moteur, avant la panne ? (cours IVVQ : un produit peut etre conforme a
chaque ligne de son cahier des charges et rater le besoin, comme l'a montre le 737 MAX.)

Chaque test ci-dessous est donc un SCENARIO D'USAGE : sa docstring commence par la question que se pose l'utilisateur,
entre guillemets. Il est juge sur la VERITE DU TERRAIN (la vraie RUL publiee par la NASA dans data/RUL_FD00X.txt),
pas seulement sur la conformite a une exigence. Les criteres ont ete ecrits AVANT les mesures ; un critere qui echoue
n'est pas assoupli : s'il s'agit d'une vraie limite du produit, le test est un echec attendu (`pytest.xfail` appele dans le corps, APRES
verification que l'etat mesure est exactement l'etat connu, ecrit en dur) : une aggravation comme une amelioration
rend le test rouge.

Les identifiants VAL-Annn (A pour automatique) ne se confondent pas avec les fiches humaines VAL-01... de
docs/recette/ivvq/3_validation.md, qui restent a jouer par une personne.

Tests de ce fichier :
- VAL-A01 « Lequel de ces deux moteurs dois-je envoyer en maintenance ? »
- VAL-A02 « Sur toute ma flotte, l'outil me previent-il de chaque moteur proche de la panne ? » (un test par sous-jeu,
  predit par le code d'inference du produit ; FD004 en echec attendu : rappel 48/53 = 0,906 < 0,95, moteurs manques
  ecrits en dur)
- VAL-A03 « Si je decide sur la borne basse de la fourchette, est-ce que je laisse passer un moteur dangereux ? »
  (arbres a intervalle calibre ; cas LSTM a part, en xfail sur FD003 et FD004)
- VAL-A04 « Pourquoi le modele pense-t-il que ce moteur s'use ? L'explication est-elle credible ? » (echec attendu a etat ecrit en dur : le 2e
  element le plus influent est le numero de cycle, pas un capteur)
- VAL-A09 complement de VAL-A04, critere ecrit APRES sa mesure : les 3 CAPTEURS les plus influents suivent l'usure
- VAL-A05 « Quel modele dois-je utiliser pour ma flotte ? » (arbitre sur la validation croisee, jamais sur le test ; gain >= 0,3 cycle sur les 3 decoupages)
- VAL-A06 « On me confie un moteur deja en service, dont j'ignore les premiers vols : l'outil m'alerte-t-il quand meme ? »
- VAL-A07 « Mon fichier est refuse : puis-je le corriger seul grace au message ? »
- VAL-A08 « Avec seulement 31 vols, l'outil me dit-il qu'il ne faut pas trop lui faire confiance ? »
"""

import json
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
    RACINE_DEPOT,
    SEUIL_ALERTE,
    exiger_modeles,
)
from src import alertes
from src import explicabilite
from src import inference as inf
from src import sans_origine as so
from src.optimisation_reseaux import ENSEMBLES_RETENUS
from src.preprocessing import COLUMNS

# les quatre sous-jeux C-MAPSS, dans l'ordre
LISTE_SOUS_JEUX = ["FD001", "FD002", "FD003", "FD004"]

# rappel minimal des alertes, ecrit dans docs/protocole_evaluation.md (section 4) AVANT ces mesures
RAPPEL_MIN = so.RAPPEL_MIN_PROTOCOLE

# modele retenu par l'equipe : l'ensemble de 5 LSTM (nom de l'ensemble dans les fichiers 04h_*ensemble.json)
ENSEMBLE_MODELE_RETENU = "lstm_5_graines"

# modeles dont l'intervalle de prediction est CALIBRE (docs/resultats/intervalles/README.md)
MODELES_INTERVALLE_CALIBRE = ["xgboost_phase3", "lightgbm", "random_forest"]

# les trois arbres compares au modele retenu par la validation croisee (VAL-A05)
ARBRES_COMPARES = ["random_forest", "xgboost_phase3", "lightgbm"]

# commande qui produit la validation croisee des arbres sur les decoupages neufs (VAL-A05)
COMMANDE_VALIDATION_ARBRES = ("LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py, PUIS "
                              "LOKY_MAX_CPU_COUNT=4 python scripts/valider_arbres_finaux.py --complements")

# fichier de cette validation croisee (non versionne : dossier sorties/ du depot)
CHEMIN_VALIDATION_ARBRES = os.path.join(RACINE_DEPOT, "sorties", "resultats", "refonte",
                                        "cv_arbres_finaux_decoupages_neufs.csv")

# minimum de vols pour une estimation « sans origine » fiable, ECRIT EN DUR (VAL-A08) : si le produit change ce
# minimum, le test doit le dire ; le relire dans so.NB_VOLS_MIN_FIABLE le ferait toujours passer
NB_VOLS_MIN_ATTENDU = 54

# gain minimal de RMSE de validation (en cycles) qu'une regle ecrite du projet exige pour remplacer un modele par un
# autre (docs/04_evaluation.md, section 3.3 ; src/optimisation_reseaux.py), applique par VAL-A05
GAIN_MIN_CYCLES = 0.3

# critere de VAL-A04, fixe AVANT la mesure : |correlation de Spearman| capteur brut / RUL >= 0,5
CORRELATION_MIN_USURE = 0.5

# nombre de cycles retires au debut du moteur 34 dans VAL-A06 (il en reste 203 - 100 = 103)
CYCLES_RETIRES = 100

# longueur du suivi court de VAL-A08 : le moteur 1 de FD001 a exactement 31 cycles dans le jeu de test
NB_VOLS_COURT = 31


# ---------------------------------------------------------------------------------------------------
# Petites fonctions de lecture, partagees par les scenarios
# ---------------------------------------------------------------------------------------------------

def statut_attendu(alerte_attendue, moteur_proche):
    """
    Statut d'alerte recalcule ICI, sans appeler `src.alertes` : le test ne reutilise pas le code qu'il juge.

    Parameters
    ----------
    alerte_attendue : bool
        Vrai si la RUL predite est d'au plus 30 cycles (l'outil doit alerter).
    moteur_proche : bool
        Vrai si la VRAIE RUL est d'au plus 30 cycles (il fallait alerter).

    Returns
    -------
    str
        L'un des quatre statuts de `src.alertes` (leurs libelles servent de vocabulaire commun).
    """
    if moteur_proche and alerte_attendue:
        return alertes.STATUT_ALERTE_CORRECTE
    if moteur_proche:
        return alertes.STATUT_ALERTE_MANQUEE
    if alerte_attendue:
        return alertes.STATUT_FAUSSE_ALERTE
    return alertes.STATUT_RIEN_A_SIGNALER


# predictions de la flotte, calculees une seule fois par (sous-jeu, modeles) puis partagees entre les tests
PREDICTIONS_FLOTTE = {}


def predire_flotte(inference, sous_jeu, modeles):
    """
    Predit le dernier cycle observe de chaque moteur de test d'un sous-jeu avec le code d'inference du produit.

    Meme chemin que `predire_derniers_cycles` de scripts/rejouer_pour_le_jury.py : `lister_moteurs_test`,
    `mesures_moteur_test`, puis `predire_au_cycle` (qui rend aussi les intervalles). Rien n'est lu dans les CSV
    archives de docs/resultats/. Le resultat est mis en cache : VAL-A02 et VAL-A03 le partagent.

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles(sous_jeu, ...)`.
    sous_jeu : str
        "FD001" a "FD004".
    modeles : list de str
        Les modeles a faire predire.

    Returns
    -------
    dict
        "moteurs" (list de int), "vraies" (list de float, RUL vraie au dernier cycle), "predictions" (modele ->
        list de float) et "bornes_basses" (modele -> list de float, NaN si le modele n'a pas d'intervalle).
    """
    cle = (sous_jeu, tuple(modeles))
    if cle in PREDICTIONS_FLOTTE:
        return PREDICTIONS_FLOTTE[cle]
    flotte = {}
    flotte["moteurs"] = inf.lister_moteurs_test(sous_jeu)
    flotte["vraies"] = []
    flotte["predictions"] = {}
    flotte["bornes_basses"] = {}
    for modele in modeles:
        flotte["predictions"][modele] = []
        flotte["bornes_basses"][modele] = []
    for moteur in flotte["moteurs"]:
        donnees = inf.mesures_moteur_test(sous_jeu, moteur)
        resultat = inf.predire_au_cycle(inference, donnees["mesures"], donnees["nb_cycles"], modeles=modeles)
        flotte["vraies"].append(float(donnees["rul_finale"]))
        for modele in modeles:
            flotte["predictions"][modele].append(float(resultat["predictions"][modele]))
            if modele in resultat["intervalles"]:
                flotte["bornes_basses"][modele].append(float(resultat["intervalles"][modele]["bas"]))
            else:
                flotte["bornes_basses"][modele].append(float("nan"))
    PREDICTIONS_FLOTTE[cle] = flotte
    return flotte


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
    Critere : la decision de l'outil (alerte oui / non) est celle recalculee ici, sans src/alertes (RUL predite
    <= 30), et le statut est celui qu'impose la verite du terrain (vraie RUL <= 30) : « alerte correcte » pour le
    moteur 34 et « rien a signaler » pour le moteur 1.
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
        # decision recalculee ici : alerte si la RUL predite est <= 30 ; il fallait alerter si la vraie RUL est <= 30
        alerte_attendue = float(prediction) <= SEUIL_ALERTE
        moteur_proche = float(donnees["rul_finale"]) <= SEUIL_ALERTE
        assert en_alerte == alerte_attendue, (
            f"moteur {moteur} : {modele} predit {prediction:.1f} cycles, l'outil decide alerte = {en_alerte} "
            f"alors que la prediction impose alerte = {alerte_attendue}"
        )
        assert statut == statut_attendu(alerte_attendue, moteur_proche), (
            f"moteur {moteur} : statut « {statut} » different de celui recalcule "
            f"(prediction {prediction:.1f}, vraie RUL {donnees['rul_finale']:g})"
        )
        assert statut == attendus[moteur], (
            f"moteur {moteur} : {modele} predit {prediction:.1f} cycles (vraie RUL {donnees['rul_finale']:g}), "
            f"decision « {statut} » au lieu de « {attendus[moteur]} »"
        )


# ---------------------------------------------------------------------------------------------------
# VAL-A02 : rappel des alertes sur toute la flotte de test
# ---------------------------------------------------------------------------------------------------

# FD004 : limite reelle du produit, mesuree le 2026-12-09 puis rejouee par le code d'inference du produit.
# L'etat connu est ECRIT EN DUR : 48 moteurs alertes sur 53 a vraie RUL <= 30, les 5 manques ci-dessous. Pas de marque
# xfail en decorateur : elle accepterait n'importe quelle AssertionError et masquerait une aggravation. Le test
# verifie que l'etat mesure est EXACTEMENT celui-ci avant de se declarer en echec attendu.
MOTEURS_MANQUES_FD004 = [15, 42, 73, 77, 123]
NB_PROCHES_FD004 = 53
RAISON_FD004 = ("FD004 : rappel du LSTM retenu 48/53 = 0,906 < 0,95 (5 alertes manquees), mesure par le produit "
                "(predire_au_cycle sur les 248 moteurs de test). Le seuil de 0,95 est celui du protocole "
                "(docs/protocole_evaluation.md, section 4), non tranche par l'equipe : voir ADR-0012.")


@pytest.mark.parametrize("sous_jeu", LISTE_SOUS_JEUX)
def test_val_a02_toute_la_flotte_proche_de_la_panne_est_alertee(inference_sous_jeu, sous_jeu):
    """
    VAL-A02 « Sur toute ma flotte, l'outil me previent-il de chaque moteur proche de la panne ? » : avec le modele
    retenu (ensemble de 5 LSTM), predit PAR LE PRODUIT (code d'inference, dernier cycle observe de chaque moteur de
    test ; aucun CSV archive n'est lu), on compte, parmi les moteurs de test dont la VRAIE RUL est d'au plus 30
    cycles, ceux que l'outil met en alerte (RUL predite, ramenee a 0 si negative, d'au plus 30 cycles).

    Exigences : CO-29, EX-11.
    Critere : (1) pour chaque moteur, la decision de `alertes.classer_alerte` est celle recalculee ici (RUL predite
    <= 30), sans src/alertes ; (2) rappel = moteurs alertes / moteurs a vraie RUL <= 30, au moins 0,95
    (docs/protocole_evaluation.md, section 4, ecrit avant la mesure), pour chaque sous-jeu.
    """
    # modeles du sous-jeu charges une fois ; le test saute (avec la commande) si le LSTM manque
    inference = inference_sous_jeu(sous_jeu)
    exiger_modeles(inference, ["lstm"])
    flotte = predire_flotte(inference, sous_jeu, ["lstm"])

    nb_proches = 0  # moteurs a vraie RUL <= 30 : ceux qu'il fallait alerter
    moteurs_manques = []  # parmi eux, ceux que l'outil n'a pas alertes
    nb_alertes_justes = 0  # parmi eux, ceux que l'outil a alertes (decision recalculee ici)
    nb_fausses_alertes = 0  # moteurs alertes alors qu'ils avaient de la marge (cout, pas danger)
    desaccords = []  # moteurs pour lesquels la decision du produit differe de celle recalculee
    for position in range(len(flotte["moteurs"])):
        vraie = flotte["vraies"][position]
        # une RUL negative n'a pas de sens : ramenee a 0, comme dans l'application
        predite = max(flotte["predictions"]["lstm"][position], 0.0)
        # decision recalculee ici, sans src/alertes
        alerte_attendue = predite <= SEUIL_ALERTE
        moteur_proche = vraie <= SEUIL_ALERTE
        en_alerte, statut = alertes.classer_alerte(predite, vraie, SEUIL_ALERTE)
        if en_alerte != alerte_attendue or statut != statut_attendu(alerte_attendue, moteur_proche):
            desaccords.append(flotte["moteurs"][position])
        if moteur_proche:
            nb_proches = nb_proches + 1
            if alerte_attendue:
                nb_alertes_justes = nb_alertes_justes + 1
            else:
                moteurs_manques.append(int(flotte["moteurs"][position]))
        elif alerte_attendue:
            nb_fausses_alertes = nb_fausses_alertes + 1

    assert len(desaccords) == 0, (
        f"{sous_jeu} : la decision d'alerte du produit differe de la RUL predite <= 30 pour {len(desaccords)} "
        f"moteurs (ex. {desaccords[:5]})"
    )
    # un sous-jeu sans moteur proche de la panne ne permettrait pas de mesurer un rappel
    assert nb_proches > 0, f"{sous_jeu} : aucun moteur de test a vraie RUL <= 30"
    rappel = nb_alertes_justes / nb_proches
    if sous_jeu == "FD004":
        # limite connue : l'etat mesure doit etre exactement l'etat connu ; une aggravation comme une amelioration
        # rend le test rouge, un etat inchange reste un echec attendu
        assert nb_proches == NB_PROCHES_FD004, f"FD004 : {nb_proches} moteurs proches de la panne au lieu de {NB_PROCHES_FD004}"
        assert sorted(moteurs_manques) == MOTEURS_MANQUES_FD004, (
            f"FD004 : alertes manquees {sorted(moteurs_manques)} au lieu de {MOTEURS_MANQUES_FD004} "
            f"(rappel {nb_alertes_justes}/{nb_proches} = {rappel:.3f}) : l'etat connu a change, mettre a jour la limite"
        )
        pytest.xfail(RAISON_FD004)
    assert rappel >= RAPPEL_MIN, (
        f"{sous_jeu} : rappel {nb_alertes_justes}/{nb_proches} = {rappel:.3f} < {RAPPEL_MIN} "
        f"({nb_proches - nb_alertes_justes} alertes manquees ; {nb_fausses_alertes} fausses alertes sur "
        f"{len(flotte['moteurs']) - nb_proches} moteurs avec de la marge)"
    )


# ---------------------------------------------------------------------------------------------------
# VAL-A03 : decider sur la borne basse de la fourchette
# ---------------------------------------------------------------------------------------------------

def test_val_a03_decider_sur_la_borne_basse_ne_laisse_passer_aucun_moteur_dangereux(inference_sous_jeu):
    """
    VAL-A03 « Si je decide sur la borne basse de la fourchette, est-ce que je laisse passer un moteur dangereux ? » :
    pour les trois modeles a intervalle CALIBRE (XGBoost, LightGBM, Random Forest) et les quatre sous-jeux, tout moteur
    de test dont la vraie RUL est d'au plus 30 cycles doit avoir une borne basse d'au plus 30 cycles. Les bornes sont
    celles que RENVOIE LE PRODUIT (`predire_au_cycle`, dernier cycle observe de chaque moteur de test), pas celles
    d'un CSV archive.

    Le LSTM est EXCLU de ce critere principal : son enveloppe (min / max des 5 reseaux) n'est pas un intervalle
    calibre, elle ne promet aucune couverture ; on ne peut donc pas lui imposer la meme garantie qu'aux arbres. Il est
    pourtant juge ci-dessous, a part (test_val_a03_borne_basse_du_lstm_...), avec le meme critere, pour que sa limite
    soit visible plutot que cachee.

    Exigences : IH-06, CO-28.
    Critere : 0 moteur a vraie RUL <= 30 avec une borne basse > 30, sur les 12 couples (modele, sous-jeu).
    Le cout (fausses alertes de la regle « borne basse <= 30 » sur les moteurs qui avaient de la marge) est donne
    dans le message d'echec, couple par couple.
    """
    dangereux_manques = []  # descriptions des moteurs dangereux laisses passer
    nb_dangereux = 0  # nombre total de (modele, moteur) a vraie RUL <= 30 examines
    couts = []  # fausses alertes de la regle, par couple, pour le message
    for sous_jeu in LISTE_SOUS_JEUX:
        inference = inference_sous_jeu(sous_jeu)
        exiger_modeles(inference, MODELES_INTERVALLE_CALIBRE)
        flotte = predire_flotte(inference, sous_jeu, MODELES_INTERVALLE_CALIBRE)
        for modele in MODELES_INTERVALLE_CALIBRE:
            nb_fausses = 0
            for position in range(len(flotte["moteurs"])):
                vraie = flotte["vraies"][position]
                borne_basse = flotte["bornes_basses"][modele][position]
                # un modele sans intervalle ne permettrait pas de decider sur la borne basse
                assert borne_basse == borne_basse, f"{sous_jeu} {modele} : le produit ne rend pas d'intervalle"
                if vraie <= SEUIL_ALERTE:
                    # moteur dangereux : la regle doit le signaler
                    nb_dangereux = nb_dangereux + 1
                    if borne_basse > SEUIL_ALERTE:
                        moteur = flotte["moteurs"][position]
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


# limites reelles du LSTM, mesurees avec le produit (enveloppe min / max des 5 reseaux au dernier cycle) : un moteur a
# vraie RUL <= 30 dont la borne basse depasse 30. L'etat connu est ECRIT EN DUR (sous-jeu -> moteurs laisses passer,
# raison) ; pas de marque xfail en decorateur, qui accepterait n'importe quelle AssertionError.
LIMITES_LSTM_BORNE_BASSE = {
    "FD003": ([3], "FD003 : 1 moteur dangereux sur 20 laisse passer par la borne basse du LSTM (moteur 3 : vraie RUL 27, prediction 32,3, borne basse 30,9)."),
    "FD004": ([77], "FD004 : 1 moteur dangereux sur 53 laisse passer par la borne basse du LSTM (moteur 77 : vraie RUL 25, prediction 38,5, borne basse 33,9)."),
}


@pytest.mark.parametrize("sous_jeu", LISTE_SOUS_JEUX)
def test_val_a03_borne_basse_du_lstm_ne_laisse_passer_aucun_moteur_dangereux(inference_sous_jeu, sous_jeu):
    """
    VAL-A03 (cas « lstm ») « Si je decide sur la borne basse de la fourchette du LSTM, est-ce que je laisse passer un
    moteur dangereux ? » : meme critere que pour les arbres, applique au modele retenu. Son enveloppe (min / max des 5
    reseaux) n'est pas calibree : ce cas n'entre donc pas dans le critere principal de VAL-A03, il mesure ce que vaut
    la fourchette du LSTM si un utilisateur la lit comme celle des arbres.

    Exigences : IH-06, CO-28.
    Critere : 0 moteur a vraie RUL <= 30 avec une borne basse du LSTM > 30, par sous-jeu (bornes rendues par le
    produit, `predire_au_cycle`).
    """
    inference = inference_sous_jeu(sous_jeu)
    exiger_modeles(inference, ["lstm"])
    flotte = predire_flotte(inference, sous_jeu, ["lstm"])

    dangereux_manques = []
    moteurs_manques = []  # numeros des moteurs laisses passer, compares a l'etat connu
    nb_dangereux = 0
    for position in range(len(flotte["moteurs"])):
        vraie = flotte["vraies"][position]
        borne_basse = flotte["bornes_basses"]["lstm"][position]
        assert borne_basse == borne_basse, f"{sous_jeu} lstm : le produit ne rend pas d'intervalle"
        if vraie <= SEUIL_ALERTE:
            nb_dangereux = nb_dangereux + 1
            if borne_basse > SEUIL_ALERTE:
                moteurs_manques.append(int(flotte["moteurs"][position]))
                dangereux_manques.append(f"moteur {flotte['moteurs'][position]} (vraie {vraie:g}, "
                                         f"borne basse {borne_basse:.1f})")
    assert nb_dangereux > 0, f"{sous_jeu} : aucun moteur de test a vraie RUL <= 30"
    if sous_jeu in LIMITES_LSTM_BORNE_BASSE:
        # limite connue : l'etat mesure doit etre exactement l'etat connu (aggravation ou amelioration = rouge)
        attendus, raison = LIMITES_LSTM_BORNE_BASSE[sous_jeu]
        assert sorted(moteurs_manques) == attendus, (
            f"{sous_jeu} : moteurs laisses passer {sorted(moteurs_manques)} au lieu de {attendus} : "
            f"l'etat connu a change ({dangereux_manques}), mettre a jour la limite"
        )
        pytest.xfail(raison)
    assert len(dangereux_manques) == 0, (
        f"{sous_jeu} : {len(dangereux_manques)} moteur dangereux sur {nb_dangereux} laisse passer par le LSTM : "
        f"{dangereux_manques}"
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


# limite connue de l'explication, mesuree le 2026-12-09 ; etat ECRIT EN DUR dans le test (rangs 1 et 2), sans marque
# xfail en decorateur qui accepterait n'importe quelle AssertionError
RAISON_A04 = ("Mesure du 2026-12-09 : les 3 elements les plus influents de XGBoost sur FD001 sont sensor_11 (|rho| 0,718), "
              "time_cycles (le numero de cycle, c'est-a-dire l'age du moteur, pas un capteur) et un capteur d'usure en "
              "3e position (sensor_4 ou sensor_15 selon la plateforme, |rho| de 0,67 a 0,70). "
              "L'explication repose en partie sur l'age du moteur et non sur une usure mesuree.")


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
    # plus aucun echec : la limite connue a disparu, le test doit le dire (rouge) pour qu'on retire l'etat ecrit en dur
    assert len(echecs) > 0, "l'explication est desormais credible : retirer l'etat connu (RAISON_A04) de ce test"
    if len(echecs) > 0:
        # limite connue : 1er = sensor_11, 2e = time_cycles ; la 3e position depend de la plateforme (un capteur)
        classement = list(importance["capteur"].iloc[:3])
        assert classement[0] == "sensor_11" and classement[1] == "time_cycles", (
            f"classement {classement} different de l'etat connu (sensor_11, time_cycles, un capteur) : "
            f"{echecs}, mettre a jour la limite"
        )
        assert classement[2].startswith("sensor_"), f"3e element {classement[2]} : un capteur etait attendu"
        pytest.xfail(RAISON_A04)


def test_val_a09_les_trois_capteurs_les_plus_influents_suivent_l_usure(inference_fd001):
    """
    VAL-A09 (complement de VAL-A04, critere ecrit APRES la mesure de VAL-A04, qui reste en echec attendu) : une fois
    mis de cote les elements qui ne sont pas des capteurs (le numero de cycle), les 3 CAPTEURS les plus influents de
    XGBoost sur FD001 suivent-ils l'usure ? Sert a detecter une regression de l'explication ; ne remplace pas VAL-A04.

    ATTENTION : c'est un GARDE-FOU DE REGRESSION, pas une preuve de credibilite. Le critere a ete ecrit APRES la
    mesure (on a retire ce qui faisait echouer VAL-A04), et le classement d'influence est calcule sur les moteurs de
    test : il decrit ce que le modele utilise, il ne montre pas que cet usage est causalement juste.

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

def nom_fichier_ensemble_04h(sous_jeu):
    """
    Nom du fichier des ensembles de reseaux du notebook 04h pour un sous-jeu (FD001 garde un nom sans numero).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    str
        Le chemin du fichier JSON dans docs/resultats/04h/.
    """
    if sous_jeu == "FD001":
        nom = "04h_ensemble.json"
    else:
        nom = f"04h_{sous_jeu.lower()}_ensemble.json"
    return os.path.join(DOSSIER_RESULTATS, "04h", nom)


def test_val_a05_la_validation_croisee_designe_le_modele_retenu():
    """
    VAL-A05 « Quel modele dois-je utiliser pour ma flotte ? » : le reseau retenu par le produit (ensemble de 5 LSTM,
    `ENSEMBLES_RETENUS` de src/optimisation_reseaux.py, cle « lstm ») bat-il le meilleur arbre en VALIDATION CROISEE ?
    Le jeu de test ne sert jamais a choisir : il est laisse de cote ici (il sert a comparer, dans
    docs/04_evaluation.md).

    Regle appliquee. Le protocole (docs/protocole_evaluation.md, section 8) exige un ecart significatif. Les seules
    regles de choix ecrites du projet (reseaux du 04h, arbres du 04d ; docs/04_evaluation.md, section 3.3) demandent un
    gain moyen de RMSE de validation d'au moins 0,3 cycle, sur 3 decoupages sur 3, avec un test de Wilcoxon p < 0,05.
    Ce test applique la partie applicable : gain du LSTM sur le meilleur arbre d'au moins 0,3 cycle sur CHACUN des 3
    decoupages neufs (graines 1000 a 1002). Le Wilcoxon n'est pas calculable ici : avec 3 valeurs, la plus petite
    p-valeur possible est 0,25 (>= 0,05), donc il ne peut jamais conclure. Il n'est pas applique, et c'est un ECART a
    la regle complete (qui, elle, teste moteur par moteur sur les predictions hors pli, non conservees pour les arbres).

    Ce que le test mesure, et ce qu'il ne fait pas. Pour FD003 et FD004, docs/04_evaluation.md dit « decision de
    l'equipe attendue » : le test mesure ce que la validation croisee designe, il ne prend pas la decision. Le critere
    et la mesure arrivent dans le meme commit : on ne peut pas affirmer que le critere a precede la mesure.

    Exigences : IH-09, CO-24.
    Critere : pour chacun des 4 sous-jeux, (1) le produit retient un ensemble de reseaux « lstm » dont les graines sont
    celles de l'ensemble evalue (docs/resultats/04h/*ensemble.json) ; (2) pour chaque decoupage neuf, RMSE du meilleur
    arbre (celui de plus petite moyenne) moins RMSE de l'ensemble de 5 LSTM >= 0,3 cycle.
    Mesure du 2026-12-09 (moyennes, LSTM contre meilleur arbre) : FD001 7,38 contre 8,95 (LightGBM) ; FD002 9,50 contre
    10,85 (XGBoost) ; FD003 7,59 contre 8,55 (XGBoost) ; FD004 10,74 contre 11,58 (XGBoost).
    """
    arbres = lire_csv_ou_sauter(CHEMIN_VALIDATION_ARBRES, COMMANDE_VALIDATION_ARBRES)

    defauts = []  # sous-jeux pour lesquels le critere n'est pas tenu
    resume = []  # gains par decoupage du LSTM sur le meilleur arbre, pour le message
    for sous_jeu in LISTE_SOUS_JEUX:
        # (1) le reseau retenu par le produit est bien le LSTM, avec les graines de l'ensemble evalue ici
        retenu = ENSEMBLES_RETENUS[sous_jeu]
        assert retenu["reseau"] == "lstm", f"{sous_jeu} : le produit retient {retenu['reseau']}, pas le LSTM"
        assert retenu["reseau"] in inf.MODELES_RESEAUX, f"{sous_jeu} : {retenu['reseau']} n'est pas un reseau du produit"

        chemin = nom_fichier_ensemble_04h(sous_jeu)
        if not os.path.exists(chemin):
            pytest.skip(f"fichier absent : {chemin} (copie versionnee du calcul de nuit 04h)")
        with open(chemin, encoding="utf-8") as fichier:
            contenu = json.load(fichier)
        ensemble = contenu["ensembles"][ENSEMBLE_MODELE_RETENU]
        membres_attendus = []
        for graine in retenu["graines"]:
            membres_attendus.append(f"lstm_g{graine}")
        assert ensemble["membres"] == membres_attendus, (
            f"{sous_jeu} : l'ensemble evalue ({ensemble['membres']}) n'est pas celui que le produit retient "
            f"({membres_attendus})"
        )
        rmse_lstm = ensemble["rmse_cv_par_decoupage"]  # un RMSE par decoupage, dans l'ordre des graines 1000, 1001, ...

        # RMSE de chaque arbre par decoupage, tries par graine pour etre alignes sur ceux du LSTM
        par_arbre = {}
        for arbre in ARBRES_COMPARES:
            lignes = arbres[(arbres["sous_jeu"] == sous_jeu) & (arbres["modele"] == arbre)]
            lignes = lignes.sort_values("graine_plis")
            assert len(lignes) == len(rmse_lstm), f"{sous_jeu} {arbre} : decoupages manquants dans le fichier"
            par_arbre[arbre] = list(lignes["rmse_cv_moyen"])

        # meilleur arbre : plus petite moyenne des decoupages
        meilleur_arbre = None
        meilleure_moyenne = None
        for arbre in ARBRES_COMPARES:
            somme = 0.0
            for valeur in par_arbre[arbre]:
                somme = somme + float(valeur)
            moyenne = somme / len(par_arbre[arbre])
            if meilleure_moyenne is None or moyenne < meilleure_moyenne:
                meilleure_moyenne = moyenne
                meilleur_arbre = arbre

        # gain du LSTM sur le meilleur arbre, decoupage par decoupage
        gains = []
        for position in range(len(rmse_lstm)):
            gain = float(par_arbre[meilleur_arbre][position]) - float(rmse_lstm[position])
            gains.append(gain)
            if gain < GAIN_MIN_CYCLES:
                defauts.append(f"{sous_jeu} decoupage {position + 1} : gain {gain:.2f} < {GAIN_MIN_CYCLES} cycle "
                               f"face a {meilleur_arbre}")
        # gains arrondis a 2 decimales, pour le message en cas d'echec
        gains_arrondis = []
        for gain in gains:
            gains_arrondis.append(round(gain, 2))
        resume.append(f"{sous_jeu} : gains {gains_arrondis} face a {meilleur_arbre}")
    assert len(defauts) == 0, f"la validation croisee ne designe pas le LSTM avec le gain exige : {defauts} ({resume})"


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
    Critere : le sous-jeu detecte est FD001 ou FD003 (un seul regime de vol), la fiabilite annoncee est « fiable »
    (103 >= 54 vols) et au moins un modele disponible est en alerte.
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

    # chemin du produit : detection du sous-jeu (FD001 ou FD003 attendu pour un moteur a un seul regime de vol), puis prediction
    detection = so.detecter_sous_jeu(coupees)
    charges = so.charger_modeles_sans_origine(detection["sous_jeu"])
    if len(charges["modeles"]) == 0:
        pytest.skip(f"aucun modele sans origine lisible pour {detection['sous_jeu']} (lancer {COMMANDE_SANS_ORIGINE})")
    # le moteur 34 n'a qu'un regime de vol : FD001 ou FD003 (un mauvais sous-jeu changerait les modeles utilises)
    assert detection["sous_jeu"] in ["FD001", "FD003"], f"sous-jeu detecte : {detection['sous_jeu']}"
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
    assert str(NB_VOLS_MIN_ATTENDU) in fiabilite["raison"], fiabilite["raison"]
