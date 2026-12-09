"""
Page "Tester un moteur" (page par defaut) : la RUL d'un moteur jamais vu, predite EN DIRECT cycle par cycle.

Deroule : on choisit un sous-jeu et un moteur du jeu de TEST (tire au hasard, choisi par son numero, ou importe
depuis un fichier) ; Lecture fait arriver les cycles un par un ; a chaque nouveau cycle t, chaque modele predit
la RUL a partir des seules mesures 1..t (`src.inference.predire_au_cycle`) : rien n'est lu dans un fichier de
predictions. La RUL vraie reste cachee jusqu'au bouton "Reveler la vraie RUL".

Sous la courbe, la section "Preuve en direct : le modele ne triche pas" : un clic sur "Saboter les vols futurs"
multiplie par 1000 puis efface les mesures des vols > t et refait predire chaque modele coche au vol t
(`src.inference.preuve_anti_triche`, la fonction du test automatique `test_cycles_futurs_sans_effet`) ; graphique
du capteur saccage, tableau des predictions (identiques) et une phrase de conclusion.

Chaque carte de modele affiche aussi la prediction avec son intervalle ("113,7 cycles, entre 98 et 129") et d'ou il
vient, avec la couverture MESUREE sur le test (docs/resultats/intervalles/ ; src/intervalle.py) : un intervalle
calibre en validation croisee pour les arbres, la simple dispersion des 5 reseaux (non calibree) pour le LSTM. Une
bande translucide trace l'intervalle du premier modele coche qui en a un.

La lecture automatique est un "fragment" Streamlit (`st.fragment(run_every=...)`), relance a intervalle regulier
sans relancer toute la page (meme mecanique que l'ancienne page de rejeu).
"""

import time

import pandas as pd
import streamlit as st

from app import commun, figures
from src import donnees_demo as dd
from src import inference as inf
from src import journal
from src.contrat_predictions import PLAFOND_RUL, SOUS_JEUX
from src.alertes import SEUIL_ALERTE_DEFAUT, classer_alerte

# modeles coches par defaut (les autres restent proposes) : trois courbes, pour garder le graphique lisible
MODELES_PAR_DEFAUT = ["xgboost_phase3", "lstm", "cnn1d"]

# rythme de la lecture : une image toutes les 0,5 s, au plus 6 nouveaux cycles calcules par image (12 cycles par seconde)
INTERVALLE_LECTURE_S = 0.5
CYCLES_PAR_IMAGE = commun.CYCLES_PAR_IMAGE  # defini dans app/commun.py (pas_de_lecture, testee sans navigateur)
# budget de calcul par image : on s'arrete des qu'il est depasse (au moins 1 cycle par image), pour laisser le
# temps de dessiner cartes et courbe avant l'image suivante. Sans lui, sur une machine lente (ou avec beaucoup
# de modeles), 6 cycles prennent plus de 0,5 s : Streamlit relance l'image avant la fin et la courbe,
# dessinee en dernier, n'apparait qu'a la fin de la lecture (constate : 6 cycles x 3 arbres ~ 1 s)
BUDGET_CALCUL_S = 0.3

# cles de session (etat de la page)
CLE_MOTEUR = "live_moteur"  # dict du moteur courant (mesures, origine, numero, RUL finale), ou absent
CLE_PREDICTIONS = "live_predictions"  # dict modele -> liste des RUL predites aux cycles 1..t
CLE_TEMPS = "live_temps"  # resultat de predire_au_cycle du dernier pas calcule (temps en ms)
CLE_CYCLE = "live_cycle"  # dernier cycle recu (0 : aucun)
CLE_LECTURE = "live_lecture"  # Vrai pendant la lecture automatique
CLE_REVELE = "live_revele"  # Vrai une fois la verite revelee
CLE_IDENTITE = "live_identite"  # (sous-jeu, jeton du moteur) des predictions en memoire
CLE_JETON = "live_jeton"  # compteur : un nouveau numero a chaque nouveau moteur
CLE_GRAINE = "live_graine_tirage"  # graine du tirage, seulement si un test la fixe (sinon tirage libre)
CLE_NUMERO = "live_numero"  # liste deroulante du numero de moteur
CLE_ERREUR_IMPORT = "live_erreur_import"  # message d'erreur du dernier import
CLE_INTERVALLES = "live_intervalles"  # dict modele -> liste des intervalles ({"bas", "haut", "nature"} ou None) aux cycles 1..t
CLE_PREUVE = "live_preuve"  # derniere preuve anti-triche calculee : {"identite": ..., "preuve": ...}, ou absent


# ---------------------------------------------------------------------------------------------------
# Actions des boutons (fonctions de rappel : executees avant le reaffichage de la page)
# ---------------------------------------------------------------------------------------------------

def remettre_a_zero():
    """
    Oublie les predictions calculees : on repart du cycle 0 (aucun cycle recu), lecture arretee.

    Returns
    -------
    None
    """
    st.session_state[CLE_PREDICTIONS] = {}
    st.session_state[CLE_INTERVALLES] = {}
    st.session_state[CLE_TEMPS] = None
    st.session_state[CLE_CYCLE] = 0
    st.session_state[CLE_LECTURE] = False


def installer_moteur(moteur, origine, nom_fichier=""):
    """
    Installe un nouveau moteur a tester : predictions oubliees, verite cachee, lecture arretee.

    Parameters
    ----------
    moteur : dict
        "sous_jeu", "moteur" (numero ou None), "mesures", "rul_finale" (ou None si inconnue).
    origine : str
        "tirage", "choix" ou "import".
    nom_fichier : str, optionnel
        Le nom du fichier importe.

    Returns
    -------
    None
    """
    installe = {}
    for cle in ["sous_jeu", "moteur", "mesures", "rul_finale"]:
        installe[cle] = moteur[cle]
    installe["origine"] = origine
    installe["nom_fichier"] = nom_fichier
    # avertissements du fichier importe (colonnes constantes tres eloignees) : vides pour un moteur tire ou choisi
    installe["avertissements"] = list(moteur.get("avertissements", []))
    installe["nb_cycles"] = int(len(moteur["mesures"]))
    st.session_state[CLE_JETON] = st.session_state.get(CLE_JETON, 0) + 1
    installe["jeton"] = st.session_state[CLE_JETON]
    st.session_state[CLE_MOTEUR] = installe
    st.session_state[CLE_REVELE] = False
    if origine != "import":
        # un moteur installe par tirage ou par numero : l'erreur rouge d'un import refuse ne le concerne plus
        st.session_state[CLE_ERREUR_IMPORT] = ""
        st.session_state["live_rul_import"] = None  # quitter l'import efface aussi la RUL tapee en attente
    remettre_a_zero()


def effacer_erreur_import():
    """
    Oublie le message d'erreur du dernier import (changement de sous-jeu : il parlait d'un autre sous-jeu).

    Returns
    -------
    None
    """
    st.session_state[CLE_ERREUR_IMPORT] = ""


def tirer_au_hasard(sous_jeu):
    """
    Bouton "Tirer un moteur au hasard" : un moteur du jeu de test, identite masquee ("moteur mystere").

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu choisi.

    Returns
    -------
    None
    """
    moteur = inf.tirer_moteur_test(sous_jeu, graine=st.session_state.get(CLE_GRAINE))
    installer_moteur(moteur, "tirage")
    st.session_state[CLE_NUMERO] = None  # la liste des numeros ne montre pas le moteur tire


def choisir_numero(sous_jeu):
    """
    Liste deroulante du numero : charge le moteur test choisi.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu choisi.

    Returns
    -------
    None
    """
    numero = st.session_state.get(CLE_NUMERO)
    if numero is not None:
        installer_moteur(inf.mesures_moteur_test(sous_jeu, int(numero)), "choix")


def importer_fichier(sous_jeu):
    """
    Bouton "Tester ce fichier" : lit et valide le fichier importe (message clair s'il est invalide).

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu choisi (modeles utilises pour ce fichier).

    Returns
    -------
    None
    """
    st.session_state[CLE_ERREUR_IMPORT] = ""
    fichier = st.session_state.get("live_fichier")
    if fichier is None:
        st.session_state[CLE_ERREUR_IMPORT] = "Choisir d'abord un fichier."
        return
    try:
        mesures = inf.lire_fichier_mesures(fichier.getvalue(), sous_jeu)  # plage du sous-jeu choisi
    except inf.ErreurFichierMesures as erreur:
        st.session_state[CLE_ERREUR_IMPORT] = str(erreur)
        journal.enregistrer("entree_refusee", {"message": str(erreur)})  # trace de l'entree refusee
        return
    # les attrs pandas ne survivent pas a toutes les copies : lire la liste tout de suite
    avertissements = list(mesures.attrs.get("avertissements", []))
    moteur = {}
    moteur["avertissements"] = avertissements
    moteur["sous_jeu"] = sous_jeu
    moteur["moteur"] = int(mesures["unit_number"].iloc[0])
    moteur["mesures"] = mesures
    rul = st.session_state.get("live_rul_import")
    moteur["rul_finale"] = None
    if rul is not None:
        moteur["rul_finale"] = float(rul)
    st.session_state["live_rul_import"] = None  # la valeur tapee ne vaut que pour CE fichier : le suivant repart sans RUL
    installer_moteur(moteur, "import", nom_fichier=fichier.name)
    st.session_state[CLE_NUMERO] = None


def basculer_lecture(nb_cycles):
    """
    Bouton Lecture / Pause (a la fin du moteur, Lecture recommence au debut et recalcule tout).

    Parameters
    ----------
    nb_cycles : int
        Le nombre de cycles du moteur.

    Returns
    -------
    None
    """
    lecture, repartir = commun.etat_apres_bouton_lecture(st.session_state.get(CLE_LECTURE, False),
                                                         st.session_state.get(CLE_CYCLE, 0), nb_cycles)
    if repartir:
        remettre_a_zero()
    st.session_state[CLE_LECTURE] = lecture


def basculer_verite():
    """
    Bouton "Reveler la vraie RUL" / "Masquer la vraie RUL".

    Returns
    -------
    None
    """
    st.session_state[CLE_REVELE] = not st.session_state.get(CLE_REVELE, False)


# ---------------------------------------------------------------------------------------------------
# Calcul et affichage
# ---------------------------------------------------------------------------------------------------

def afficher_journal():
    """
    Encadre "Journal en direct" (ouvert par defaut : les echanges entre composants se voient sans fouiller) : les derniers evenements (le plus recent en haut) et le chemin du fichier.

    Returns
    -------
    None
    """
    evenements = journal.lire_derniers(15)
    lignes = []
    for position in range(len(evenements) - 1, -1, -1):  # du plus recent au plus ancien
        evenement = evenements[position]
        type_evenement = evenement["type"]
        ligne = {"Heure": evenement["horodatage"][11:19], "Type": type_evenement, "Modèle": "", "Cycle": "",
                 "Valeur": "", "Durée (ms)": ""}
        if type_evenement in ("prediction", "alerte"):
            ligne["Modèle"] = dd.nom_modele(evenement["modele"])
            ligne["Cycle"] = str(evenement["cycle"])
            ligne["Valeur"] = commun.fr(evenement["rul_predite"])
        if type_evenement == "prediction":
            ligne["Durée (ms)"] = commun.fr(evenement["temps_modele_ms"])
        if type_evenement == "chargement_modeles":
            ligne["Valeur"] = f"{len(evenement['modeles_charges'])} modèles ({evenement['sous_jeu']})"
            ligne["Durée (ms)"] = commun.fr(evenement["duree_ms"], 0)
        if type_evenement == "entree_refusee":
            ligne["Valeur"] = evenement["message"]
        lignes.append(ligne)
    with st.expander("Journal en direct", expanded=True, icon=":material/receipt_long:"):
        if len(lignes) == 0:
            st.caption("Aucun événement pour l'instant.")
        else:
            st.dataframe(pd.DataFrame(lignes), hide_index=True, width="stretch")
        st.caption(f"Fichier : `{journal.chemin_evenements()}` ; alertes envoyées à la GMAO simulée : "
                   f"`{journal.chemin_boite_gmao()}`.")


def calculer_jusqu_a(inference, mesures, cycle_cible, modeles, budget_s=None):
    """
    Calcule EN DIRECT les predictions manquantes de chaque modele, cycle par cycle, jusqu'a cycle_cible.

    A chaque cycle c, `predire_au_cycle` ne recoit que les mesures 1..c (il tronque lui-meme les mesures).
    Avec un budget, le calcul s'arrete des que le temps ecoule le depasse, apres au moins un cycle calcule.

    Parameters
    ----------
    inference : dict
        Le resultat de `src.inference.charger_modeles`.
    mesures : pandas.DataFrame
        Les mesures brutes du moteur.
    cycle_cible : int
        Le dernier cycle a calculer.
    modeles : list de str
        Les modeles affiches.
    budget_s : float, optionnel
        Temps de calcul maximal en secondes (None : pas de limite, tous les cycles jusqu'a cycle_cible).

    Returns
    -------
    int
        Le dernier cycle dont toutes les predictions sont calculees (cycle_cible si le budget suffit).
    """
    debut = time.perf_counter()
    predictions = st.session_state[CLE_PREDICTIONS]
    intervalles = st.session_state.setdefault(CLE_INTERVALLES, {})  # meme longueur que les predictions, modele par modele
    moteur = st.session_state[CLE_MOTEUR]
    nom_journal = moteur["moteur"]  # nom du moteur dans le journal (src/journal.py)
    if moteur["origine"] == "import":
        nom_journal = "fichier importé"
    for modele in modeles:
        if modele not in predictions:
            predictions[modele] = []
        if modele not in intervalles:
            intervalles[modele] = []
    for cycle in range(1, cycle_cible + 1):
        manquants = []
        for modele in modeles:
            if len(predictions[modele]) < cycle:
                manquants.append(modele)
        if len(manquants) == 0:
            continue
        try:
            resultat = inf.predire_au_cycle(inference, mesures, cycle, manquants, moteur=nom_journal)
        except inf.ErreurFichierMesures as erreur:
            # prediction non finie ou negative : on l'affiche comme une erreur, jamais comme une RUL, et on oublie le moteur
            st.session_state[CLE_ERREUR_IMPORT] = str(erreur)
            journal.enregistrer("entree_refusee", {"message": str(erreur)})  # trace de l'entree refusee
            st.session_state[CLE_LECTURE] = False
            st.session_state.pop(CLE_MOTEUR, None)
            st.rerun(scope="app")
        for modele in manquants:
            predictions[modele].append(resultat["predictions"][modele])
            intervalles[modele].append(resultat["intervalles"].get(modele))  # None : ce modele n'a pas d'intervalle
            # alerte (journal + boite GMAO) : une seule fois par (moteur, cycle, modele), au calcul, pas a l'affichage ;
            # seuil = celui du curseur a cet instant ; vraie RUL = meme formule que verite_moteur (None si inconnue)
            rul_vraie = None
            if moteur["rul_finale"] is not None:
                rul_vraie = float(moteur["rul_finale"]) + moteur["nb_cycles"] - cycle
            journal.enregistrer_alerte(inference["sous_jeu"], nom_journal, cycle, modele,
                                       resultat["predictions"][modele], rul_vraie, st.session_state["seuil_alerte"])
        st.session_state[CLE_TEMPS] = resultat  # temps du dernier pas calcule
        if budget_s is not None and cycle < cycle_cible and time.perf_counter() - debut > budget_s:
            return cycle  # budget depasse : la suite sera calculee a l'image suivante
    return cycle_cible


def nom_du_moteur(moteur, revele):
    """
    Le nom affiche du moteur, et sa provenance : "Moteur mystere" tant qu'un moteur tire au hasard n'est pas revele.

    Parameters
    ----------
    moteur : dict
        Le moteur installe.
    revele : bool
        Vrai si la verite a ete revelee.

    Returns
    -------
    (str, str)
        Le nom court (titre) et la provenance (une ligne).
    """
    source = f"data/test_{moteur['sous_jeu']}.txt"
    if moteur["origine"] == "import":
        return f"Fichier importé : {moteur['nom_fichier']}", f"modèles de {moteur['sous_jeu']}"
    if moteur["origine"] == "tirage" and not revele:
        return "Moteur mystère", f"tiré au hasard dans {source}"
    if moteur["origine"] == "tirage":
        return f"Moteur test n° {moteur['moteur']}", f"tiré au hasard dans {source}"
    return f"Moteur test n° {moteur['moteur']}", f"choisi dans {source}"


def texte_source_intervalle(calibration, modele, nature):
    """
    La ligne qui dit d'ou vient l'intervalle d'un modele et sa couverture MESUREE sur le test (publiee telle quelle).

    Parameters
    ----------
    calibration : dict ou None
        Le contenu de `src.inference.lire_calibration_intervalles` du sous-jeu.
    modele : str
        La cle du modele.
    nature : str
        "calibre" (arbres) ou "dispersion" (enveloppe des reseaux de l'ensemble).

    Returns
    -------
    str
        Par exemple "intervalle à 90 % calibré en validation ; couverture mesurée sur le test : 87 %".
    """
    if nature == "dispersion":
        # l'enveloppe se calcule sans fichier : l'ecran dit toujours qu'elle n'est pas calibree
        if calibration is None or "lstm" not in calibration:
            return "dispersion des 5 réseaux, non calibrée"
        couverture = calibration["lstm"]["couverture_test"]
        return f"dispersion des 5 réseaux, non calibrée ; couverture mesurée : {commun.fr(100 * couverture, 0)} %"
    if calibration is None:
        return ""
    niveau = calibration["niveau_vise"]
    couverture = calibration["modeles"][modele]["couverture_test"]
    return (f"intervalle à {commun.fr(100 * niveau, 0)} % calibré en validation ; "
            f"couverture mesurée sur le test : {commun.fr(100 * couverture, 0)} %")


def afficher_carte(modele, predictions, cycle, verite, seuil_alerte, temps, intervalle=None, calibration=None):
    """
    Carte compacte d'un modele : RUL predite au cycle courant, temps de calcul, alerte (et statut si revele).

    Parameters
    ----------
    modele : str
        La cle du modele.
    predictions : list de float
        Ses predictions aux cycles 1..t.
    cycle : int
        Le cycle courant t.
    verite : pandas.DataFrame ou None
        La verite des cycles 1..t, ou None si elle est cachee.
    seuil_alerte : float
        Le seuil d'alerte.
    temps : dict ou None
        Le resultat de `predire_au_cycle` du dernier pas (temps en ms).
    intervalle : dict ou None, optionnel
        L'intervalle de ce modele au cycle t ("bas", "haut", "nature"), ou None (pas d'intervalle pour ce modele).
    calibration : dict ou None, optionnel
        La calibration du sous-jeu (pour la couverture mesuree, `texte_source_intervalle`).

    Returns
    -------
    None
    """
    couleur = figures.couleur_modele(modele)
    with st.container(border=True):
        st.markdown(f"<span style='color:{couleur};font-weight:700'>■ {dd.nom_modele(modele)}</span>",
                    unsafe_allow_html=True)
        if cycle == 0 or len(predictions) < cycle:
            st.metric("RUL prédite (cycles)", "—")
            return
        rul_predite = float(predictions[cycle - 1])
        delta = None
        if verite is not None:
            rul_vraie = float(verite["rul_vraie"].iloc[cycle - 1])
            delta = f"{commun.fr_signe(rul_predite - rul_vraie)} vs vraie"
        st.metric("RUL prédite (cycles)", commun.fr(rul_predite), delta=delta, delta_color="inverse")
        # l'alerte se lit juste sous la RUL predite, avant les details (intervalle, temps de calcul)
        if verite is not None:
            alerte, statut = classer_alerte(rul_predite, rul_vraie, seuil_alerte)  # regle de src/alertes.py
            commun.badge_statut(statut)
        elif rul_predite <= seuil_alerte:
            st.badge("ALERTE", color="red")
        else:
            st.badge("pas d'alerte", color="gray")
        if intervalle is not None:
            st.caption(f"{commun.fr(rul_predite)} cycles, entre {commun.fr(intervalle['bas'], 0)} et "
                       f"{commun.fr(intervalle['haut'], 0)}")
            st.caption(texte_source_intervalle(calibration, modele, intervalle["nature"]))
        if temps is not None and modele in temps["temps_ms"]:
            st.caption(f"{commun.fr(temps['temps_ms'][modele])} ms (+ {commun.fr(temps['temps_preparation_ms'])} ms de préparation)")


def texte_verdict(identique, ecart):
    """
    Le texte de la colonne "Verdict" du tableau de la preuve, pour un modele.

    Parameters
    ----------
    identique : bool
        Vrai si les deux predictions avec le futur sabote sont exactement egales a la prediction normale.
    ecart : float
        Le plus grand ecart (en cycles) entre une prediction sabotee et la prediction normale.

    Returns
    -------
    str
        "✓ identique", ou "✗ différent" suivi de l'ecart.
    """
    if identique:
        return "✓ identique"
    return f"✗ différent (écart {commun.fr(ecart, 4)})"


def texte_precalcule(egal, valeur):
    """
    Le texte de la colonne "Calculée à l'avance (fichier)" pour un modele.

    Parameters
    ----------
    egal : bool ou None
        Vrai si la prediction en direct = le fichier (a 1e-4 cycle pres) ; None : pas de fichier a comparer.
    valeur : float
        La valeur lue dans le fichier (NaN si absente).

    Returns
    -------
    str
        La valeur et son verdict, ou "—".
    """
    if egal is None:
        return "—"
    if egal:
        return f"{commun.fr(valeur, 2)}  ✓ même valeur"
    return f"{commun.fr(valeur, 2)}  ✗ différente"


def colorer_verdict(texte):
    """
    Style d'une cellule du tableau de la preuve : vert si elle commence par ✓, rouge si elle contient ✗.

    Parameters
    ----------
    texte : str
        Le texte de la cellule.

    Returns
    -------
    str
        Une regle CSS (couleur et graisse du texte), ou une chaine vide.
    """
    if "✗" in str(texte):
        return f"color: {figures.COULEUR_DANGER}; font-weight: 700"
    if "✓" in str(texte):
        return "color: #1B7F3B; font-weight: 600"
    return ""


def tableau_preuve_affiche(preuve):
    """
    Le tableau affiche sous le graphique de la preuve : une ligne par modele coche, en francais simple.

    Parameters
    ----------
    preuve : dict
        Le resultat de `src.inference.preuve_anti_triche`.

    Returns
    -------
    pandas.io.formats.style.Styler
        Le tableau, verdicts colores (vert : identique, rouge : different).
    """
    tableau = preuve["tableau"]
    lignes = []
    for position in range(len(tableau)):
        ligne = tableau.iloc[position]
        # verdict du futur : les DEUX sabotages doivent laisser la prediction exactement inchangee
        identique = bool(ligne["identique_x1000"]) and bool(ligne["identique_efface"])
        ecart = max(float(ligne["ecart_x1000"]), float(ligne["ecart_efface"]))
        affichee = {}
        affichee["Modèle"] = dd.nom_modele(ligne["modele"])
        affichee["Prédiction normale"] = commun.fr(ligne["rul_normale"], 2)
        affichee["Futur × 1 000"] = commun.fr(ligne["rul_futur_x1000"], 2)
        affichee["Futur effacé"] = commun.fr(ligne["rul_futur_efface"], 2)
        affichee["Verdict"] = texte_verdict(identique, ecart)
        affichee["Calculée à l'avance (fichier)"] = texte_precalcule(ligne["egal_precalcule"], ligne["rul_precalculee"])
        lignes.append(affichee)
    tableau_affiche = pd.DataFrame(lignes)
    # couleurs des deux colonnes de verdict (Styler pandas, rendu tel quel par st.dataframe)
    return tableau_affiche.style.map(colorer_verdict, subset=["Verdict", "Calculée à l'avance (fichier)"])


def afficher_preuve_en_direct(inference, moteur, cycle, modeles):
    """
    Section "Preuve en direct : le modèle ne triche pas" : on sabote les vols futurs, les predictions ne bougent pas.

    Deroule a l'oral : (1) le graphique montre un capteur, les vols 1..t recus par le modele et le trait
    "maintenant" ; (2) clic sur "Saboter les vols futurs" : `src.inference.preuve_anti_triche` (la fonction du
    test automatique) multiplie par 1000 puis efface les vols > t et refait predire chaque modele coche au vol t ;
    (3) le graphique montre le futur saccage, le tableau montre les memes predictions, une phrase conclut.

    Pour ne pas ralentir la lecture animee, rien n'est calcule pendant la lecture (message "mettre en pause") :
    le calcul n'a lieu qu'au clic. La preuve affichee est oubliee des que le vol, le moteur ou les modeles changent.

    Parameters
    ----------
    inference : dict
        Le resultat de `charger_modeles`.
    moteur : dict
        Le moteur installe (cles "sous_jeu", "moteur", "mesures", "origine", "jeton", "nb_cycles").
    cycle : int
        Le dernier vol recu t.
    modeles : list de str
        Les modeles coches.

    Returns
    -------
    None
    """
    st.subheader("Preuve en direct : le modèle ne triche pas", anchor=False)
    st.caption("Expérience : on saccage les vols qui n'ont pas encore eu lieu, puis on redemande à chaque modèle "
               "sa prédiction pour le vol actuel. Un modèle qui lirait l'avenir changerait d'avis.")

    # pendant la lecture : aucun calcul (la page n'est pas redessinee a chaque vol, seule la zone de lecture l'est)
    if st.session_state.get(CLE_LECTURE, False):
        st.info("Mettre la lecture en pause pour faire la preuve sur le vol en cours.", icon=":material/pause:")
        return
    nb_vols = int(moteur["nb_cycles"])
    if cycle >= nb_vols:
        # dernier vol : aucun vol futur, donc rien a saboter (et une preuve vide ne prouverait rien)
        st.info(
            f"Vol {cycle} : c'est le dernier vol de ce moteur, il n'y a aucun vol futur à saboter. "
            "Pour faire la preuve : « Début », puis « Lecture », puis « Pause » en cours de route.",
            icon=":material/info:",
        )
        return

    mesures = moteur["mesures"]
    capteur = inf.choisir_capteur_preuve(inference, mesures)
    numero_capteur = capteur.replace("sensor_", "")
    libelle = inf.LIBELLES_CAPTEURS.get(capteur, "mesure du moteur")
    titre = f"Capteur {numero_capteur} : {libelle}"

    # la preuve en memoire n'est valable que pour CE moteur, CE vol et CES modeles
    identite = (moteur["sous_jeu"], moteur["jeton"], int(cycle), tuple(modeles))
    if st.button("Saboter les vols futurs", icon=":material/bolt:", type="primary", key="live_bouton_preuve",
                 help=f"Multiplie par 1 000, puis efface, les mesures des vols {cycle + 1} à {nb_vols}, "
                      f"et refait calculer chaque modèle au vol {cycle}."):
        # un fichier importe n'est pas un moteur du jeu de test : pas de comparaison au fichier precalcule
        numero_test = None
        if moteur["origine"] != "import":
            numero_test = int(moteur["moteur"])
        with st.spinner("Sabotage des vols futurs, puis nouveau calcul de chaque modèle…"):
            preuve = inf.preuve_anti_triche(inference, mesures, cycle, moteur=numero_test, modeles=list(modeles))
        st.session_state[CLE_PREUVE] = {"identite": identite, "preuve": preuve}

    preuve = None
    memoire = st.session_state.get(CLE_PREUVE)
    if memoire is not None and memoire["identite"] == identite:
        preuve = memoire["preuve"]

    # graphique : avant le clic, les vraies mesures seules ; apres, les trois panneaux (vrai, x 1000, efface)
    if preuve is None:
        figure = figures.figure_preuve_sabotage(mesures, capteur, cycle, titre)
        description = f"{titre} : vols 1 à {cycle} reçus par le modèle, vols suivants pas encore transmis."
    else:
        figure = figures.figure_preuve_sabotage(mesures, capteur, cycle, titre, preuve["mesures_x1000"],
                                                preuve["mesures_effacees"])
        description = (f"{titre} : vraies mesures, puis vols {cycle + 1} à {nb_vols} multipliés par 1 000, "
                       f"puis effacés ; les vols 1 à {cycle} ne changent pas.")
    st.plotly_chart(figure, key="live_graphique_preuve", config=figures.CONFIG_PLOTLY, alt=description)
    if moteur["sous_jeu"] in ["FD002", "FD004"]:
        # sous-jeux a 6 regimes : la mesure brute saute d'un regime a l'autre, ce n'est pas un defaut du graphique
        st.caption("Les sauts de la courbe viennent des 6 régimes de vol (altitude, vitesse) de ce sous-jeu, "
                   "pas de l'usure.")
    if preuve is None:
        return  # pas encore de sabotage : ni tableau, ni conclusion

    # tableau : une ligne par modele coche
    st.dataframe(tableau_preuve_affiche(preuve), hide_index=True, key="live_tableau_preuve",
                 alt=f"Prédiction de chaque modèle au vol {cycle}, avec le futur vrai, multiplié par 1 000 et effacé.")

    # conclusion en une phrase, en rouge si une preuve echoue (rien n'est cache)
    nb_modeles = len(preuve["tableau"])
    if preuve["verdict_futur"]:
        if nb_modeles == 1:
            phrase = "Le modèle donne exactement la même prédiction, que le futur soit vrai, multiplié par 1 000 ou effacé : il ne lit pas l'avenir."
        else:
            phrase = (f"Les {nb_modeles} modèles donnent exactement la même prédiction, que le futur soit vrai, "
                      "multiplié par 1 000 ou effacé : ils ne lisent pas l'avenir.")
        st.success(phrase, icon=":material/verified:")
    else:
        fautifs = []
        for position in range(nb_modeles):
            ligne = preuve["tableau"].iloc[position]
            if not (bool(ligne["identique_x1000"]) and bool(ligne["identique_efface"])):
                fautifs.append(dd.nom_modele(ligne["modele"]))
        st.error(f"Preuve échouée : la prédiction de {', '.join(fautifs)} change quand on sabote le futur. "
                 "Ce modèle lit des vols qu'il ne devrait pas connaître.", icon=":material/error:")

    # comparaison au fichier precalcule : un echec est affiche en rouge ; une absence est expliquee
    if preuve["verdict_precalcule"] is False:
        st.error("Le calcul en direct ne retombe pas sur la valeur du fichier calculé à l'avance (écart de plus "
                 f"de {commun.fr(inf.TOLERANCE_PRECALCULE, 4)} vol) : le modèle affiché n'est pas celui qui a été évalué.",
                 icon=":material/error:")
    elif preuve["verdict_precalcule"] is True:
        st.caption("Dernière colonne : le calcul en direct retombe sur la valeur que le script d'évaluation avait "
                   f"calculée à l'avance (`sorties/predictions/`, écart inférieur à {commun.fr(inf.TOLERANCE_PRECALCULE, 4)} vol) : "
                   "la démo montre bien les modèles évalués.")
    elif moteur["origine"] == "import":
        st.caption("Dernière colonne vide : un fichier importé n'a pas de prédiction calculée à l'avance.")
    else:
        st.caption("Dernière colonne vide : fichiers de prédictions calculées à l'avance absents "
                   f"(`{commun.COMMANDE_PREPARATION}`).")
    st.caption(f"Ce calcul est celui du test automatique `{inf.TEST_CYCLES_FUTURS}` (même fonction, "
               "`src.inference.preuve_anti_triche`).")


def afficher_preuves(inference, sous_jeu):
    """
    Encadre ferme "Pourquoi ce n'est pas truque ?" : quatre faits verifiables et les tests qui les prouvent.

    Parameters
    ----------
    inference : dict
        Le resultat de `charger_modeles`.
    sous_jeu : str
        Le sous-jeu.

    Returns
    -------
    None
    """
    contexte = inference["contexte"]
    with st.expander("Pourquoi ce n'est pas truqué ?", expanded=False, icon=":material/verified:"):
        st.markdown(
            f"- Modèles entraînés sur `data/train_{sous_jeu}.txt` seulement ({contexte['nb_moteurs_train']} moteurs) ; "
            f"les moteurs testés viennent de `data/test_{sous_jeu}.txt` (d'autres moteurs, `data/readme.txt`).\n"
            "- Au cycle t, les modèles ne reçoivent que les cycles 1 à t, préparés avec les paramètres appris sur "
            "le train (jamais réajustés).\n"
            "- Chaque prédiction est calculée à l'instant (temps affiché sous chaque modèle) : aucun fichier de "
            "prédictions n'est lu.\n"
            f"- Tests automatiques : `{inf.TEST_EGALITE_PRECALCULE}` (direct = courbes précalculées) et "
            f"`{inf.TEST_CYCLES_FUTURS}` (le futur ne change rien)."
        )


def elements_statut(sous_jeu, moteur):
    """
    Les elements de la page avec leur statut reel et leur source (affiches par `commun.ligne_statut`).

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu choisi.
    moteur : dict ou None
        Le moteur installe (None : aucun) ; un fichier importe change la source du flux et de la vraie RUL.

    Returns
    -------
    list de tuple
        Des tuples (noms, statut, source), voir `commun.texte_statut`.
    """
    importe = moteur is not None and moteur["origine"] == "import"
    reentraines = commun.messages_reentrainement(sous_jeu)
    flux = ("flux de vols", commun.STATUT_SIMULE, f"rejeu cycle par cycle de `data/test_{sous_jeu}.txt`")
    verite = ("vraie RUL", commun.STATUT_PREENREGISTRE, f"`data/RUL_{sous_jeu}.txt`")
    donnees = ("données moteur", commun.STATUT_TIERS, "NASA C-MAPSS")
    if importe:
        flux = ("flux de vols", commun.STATUT_SIMULE, "rejeu cycle par cycle du fichier importé")
        donnees = ("données moteur", commun.STATUT_TIERS, f"fichier importé `{moteur['nom_fichier']}`")
        if moteur["rul_finale"] is None:
            verite = None  # rien n'a ete saisi : il n'y a rien a reveler, donc rien a annoncer
        else:
            verite = ("vraie RUL", commun.STATUT_TIERS, "saisie à l'import par la personne qui importe")
    elements = []
    elements.append(("prédictions, bornes de l'intervalle, alerte, journal", commun.STATUT_REEL,
                     "calculés en direct à chaque cycle"))
    if len(reentraines) > 0:  # un modele montre n'est plus celui qui a ete evalue : le dire
        elements.append(("modèles à arbres réentraînés ici", commun.STATUT_REEL,
                         f"entraînés à l'ouverture sur `data/train_{sous_jeu}.txt`, pas ceux qui ont été évalués"))
        elements.append(("réseaux", commun.STATUT_PREENREGISTRE,
                         f"entraînés sur `data/train_{sous_jeu}.txt`, relus dans `models/04h/`, jamais réentraînés ici"))
    else:
        elements.append(("modèles", commun.STATUT_PREENREGISTRE,
                         f"entraînés sur `data/train_{sous_jeu}.txt`, relus dans `models/` "
                         "(arbres réentraînés ici s'ils manquent : avertissement ; réseaux jamais)"))
    elements.append(("demi-largeur et couverture de l'intervalle (arbres)", commun.STATUT_PREENREGISTRE,
                     "mesurées sur le test, `docs/resultats/intervalles/`"))
    elements.append(flux)
    if verite is not None:
        elements.append(verite)
    elements.append(("GMAO", commun.STATUT_SIMULE, "boîte de réception `alertes_gmao.jsonl`, aucune vraie GMAO"))
    elements.append(("preuve anti-triche", commun.STATUT_REEL,
                     "recalculée au clic ; colonne « Calculée à l'avance » : `sorties/predictions/`, préenregistrée"))
    elements.append(donnees)
    return elements


# ---------------------------------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------------------------------

st.title("Tester un moteur")
st.caption("Les modèles ne voient que les vols reçus jusqu'ici ; la vraie RUL reste cachée jusqu'à ce que vous la révéliez.")

emplacement_statut = st.container()  # la ligne de statut se remplit une fois le sous-jeu choisi (ordre d'affichage conserve)
# le resultat (commandes, RUL predite, alerte, courbe) se lit juste sous la ligne de statut, avant les reglages :
# l'emplacement est reserve ici et rempli plus bas, une fois le moteur choisi
emplacement_resultats = st.container()

# --- selecteurs : sous-jeu, modeles, seuil ---
colonne_sous_jeu, colonne_modeles, colonne_seuil = st.columns([1.7, 2, 1.2])
with colonne_sous_jeu:
    commun.restaurer_choix("live_sous_jeu", list(SOUS_JEUX))
    sous_jeu = st.selectbox("Sous-jeu", list(SOUS_JEUX), key="live_sous_jeu", format_func=dd.description_sous_jeu,
                            on_change=effacer_erreur_import)
    commun.memoriser_choix("live_sous_jeu")

inference = commun.modeles_inference(sous_jeu)  # en cache : preparation apprise sur le train + modeles
with emplacement_statut:  # apres l'inference : la ligne dit si un modele a arbres vient d'etre reentraine
    commun.ligne_statut(elements_statut(sous_jeu, st.session_state.get(CLE_MOTEUR)))
modeles_possibles = []
for modele in inf.MODELES_DEMO:  # ordre d'affichage : arbres, LSTM (5 reseaux), LSTM (1 reseau), CNN 1D
    if modele in inference["modeles"]:
        modeles_possibles.append(modele)

with colonne_modeles:
    commun.restaurer_choix("live_modeles", modeles_possibles)
    if "live_modeles" not in st.session_state:
        coches = []  # par defaut : MODELES_PAR_DEFAUT, s'ils sont disponibles
        for modele in MODELES_PAR_DEFAUT:
            if modele in modeles_possibles:
                coches.append(modele)
        st.session_state["live_modeles"] = coches
    modeles_choisis = st.multiselect("Modèles", modeles_possibles, key="live_modeles", format_func=dd.nom_modele)
    commun.memoriser_choix("live_modeles")
with colonne_seuil:
    commun.restaurer_choix("seuil_alerte", list(range(5, 101, 5)))
    if "seuil_alerte" not in st.session_state:
        st.session_state["seuil_alerte"] = int(SEUIL_ALERTE_DEFAUT)
    seuil_alerte = st.slider("Seuil d'alerte (cycles)", min_value=5, max_value=100, step=5, key="seuil_alerte",
                             help="ALERTE si la RUL prédite est inférieure ou égale au seuil (hypothèse de travail).")
    commun.memoriser_choix("seuil_alerte")

for modele in inference["indisponibles"]:  # modele absent : dit clairement, jamais cache
    st.warning(f"{dd.nom_modele(modele)} indisponible : {inference['indisponibles'][modele]}", icon=":material/warning:")
for message in commun.messages_reentrainement(sous_jeu):  # arbres reentraines ici (memorises : ils survivent aux relances)
    st.warning(f"{message} — modèle réentraîné ici : vérifier avec {commun.COMMANDE_REJEU_JURY}",
               icon=":material/warning:")

# --- source du moteur : tirage, numero, ou fichier importe ---
colonne_tirage, colonne_numero, colonne_vide = st.columns([1.6, 1.2, 2.1], vertical_alignment="bottom")
with colonne_tirage:
    st.button("Tirer un moteur au hasard", icon=":material/casino:", type="primary", key="live_tirer",
              on_click=tirer_au_hasard, args=(sous_jeu,), width="stretch")
with colonne_numero:
    st.selectbox("ou choisir un moteur test", commun.moteurs_test(sous_jeu), index=None, placeholder="numéro",
                 key=CLE_NUMERO, on_change=choisir_numero, args=(sous_jeu,))
with st.expander("Importer un fichier de mesures", expanded=st.session_state.get(CLE_ERREUR_IMPORT, "") != "",
                 icon=":material/upload_file:"):  # ouvert si une erreur est a lire
    st.file_uploader("Mesures d'un moteur (format C-MAPSS ou CSV)", type=["txt", "csv"], key="live_fichier")
    st.number_input("RUL vraie au dernier cycle (facultatif, pour révéler)", min_value=0, value=None, step=1,
                    key="live_rul_import")
    st.button("Tester ce fichier", key="live_importer", on_click=importer_fichier, args=(sous_jeu,))
    if st.session_state.get(CLE_ERREUR_IMPORT, "") != "":
        st.error(st.session_state[CLE_ERREUR_IMPORT], icon=":material/error:")

moteur = st.session_state.get(CLE_MOTEUR)
# un moteur appartient a son sous-jeu : changer de sous-jeu l'oublie (meme un fichier importe, valide
# seulement contre les plages de SON sous-jeu : il serait sinon predit sans controle sur un autre)
if moteur is not None and moteur["sous_jeu"] != sous_jeu:
    if moteur["origine"] == "import":
        st.session_state[CLE_ERREUR_IMPORT] = (f"Fichier importé pour {moteur['sous_jeu']} : le réimporter "
                                               f"pour {sous_jeu}.")
        del st.session_state[CLE_MOTEUR]
        st.rerun()  # relance pour afficher le message dans l'encadre d'import
    del st.session_state[CLE_MOTEUR]
    moteur = None
if moteur is None:
    st.info("Tirer un moteur au hasard ou choisir un numéro.", icon=":material/flight:")
    afficher_preuves(inference, sous_jeu)
    st.stop()
# avertissements du fichier importe (rien n'est refuse) : un st.warning chacun, a chaque affichage
for avertissement in moteur["avertissements"]:
    st.warning(avertissement, icon=":material/warning:")
if len(modeles_choisis) == 0:
    st.info("Choisir au moins un modèle.")
    st.stop()

# predictions en memoire : valables pour ce moteur ET les modeles de ce sous-jeu seulement
if st.session_state.get(CLE_IDENTITE) != (sous_jeu, moteur["jeton"]):
    st.session_state[CLE_IDENTITE] = (sous_jeu, moteur["jeton"])
    remettre_a_zero()

mesures = moteur["mesures"]
nb_cycles = moteur["nb_cycles"]
revele = bool(st.session_state.get(CLE_REVELE, False))
verite_connue = moteur["rul_finale"] is not None

# --- commandes : lecture / pause, debut, verite ---
with emplacement_resultats:
    colonne_nom, colonne_lecture, colonne_debut, colonne_verite = st.columns([2.6, 1, 1, 1.5], vertical_alignment="bottom")
    nom_court, provenance = nom_du_moteur(moteur, revele)
    with colonne_nom:
        st.subheader(nom_court)
        st.caption(provenance)
    with colonne_lecture:
        if st.session_state.get(CLE_LECTURE, False):
            st.button("Pause", icon=":material/pause:", key="live_bouton_lecture", on_click=basculer_lecture,
                      args=(nb_cycles,), width="stretch")
        else:
            st.button("Lecture", icon=":material/play_arrow:", type="primary", key="live_bouton_lecture",
                      on_click=basculer_lecture, args=(nb_cycles,), width="stretch")
    with colonne_debut:
        st.button("Début", icon=":material/skip_previous:", key="live_bouton_debut", on_click=remettre_a_zero,
                  width="stretch")
    with colonne_verite:
        libelle = "Révéler la vraie RUL"
        if revele:
            libelle = "Masquer la vraie RUL"
        aide = None
        if not verite_connue:
            aide = "RUL vraie inconnue pour ce fichier : la saisir dans « Importer un fichier de mesures »."
        st.button(libelle, icon=":material/visibility:", key="live_bouton_verite", on_click=basculer_verite,
                  disabled=not verite_connue, help=aide, width="stretch")

intervalle = None  # pas de relance automatique hors lecture
if st.session_state.get(CLE_LECTURE, False):
    intervalle = INTERVALLE_LECTURE_S


@st.fragment(run_every=intervalle)
def zone_lecture():
    """
    Affiche les cartes des modeles et la courbe, PUIS calcule les nouveaux cycles (pendant la lecture).

    Ordre voulu : Streamlit ne peut interrompre une image (relance suivante du minuteur) qu'au moment ou elle
    dessine un element, jamais pendant un calcul. En dessinant d'abord, cartes et courbe partent toujours vers
    le navigateur, meme si le calcul est plus long que INTERVALLE_LECTURE_S (machine lente, beaucoup de modeles) :
    la lecture ralentit, mais la courbe reste en direct. L'affichage montre les cycles calcules a l'image
    precedente (0,5 s de decalage au plus).

    Pendant la lecture, chaque relance fait arriver au plus CYCLES_PAR_IMAGE nouveaux cycles (dans la limite de
    BUDGET_CALCUL_S) et les fait predire ; une fois le dernier cycle affiche, la lecture s'arrete et la page
    entiere est relancee (pour arreter le minuteur).

    Returns
    -------
    None
    """
    cycle = int(st.session_state[CLE_CYCLE])
    calculer_jusqu_a(inference, mesures, cycle, modeles_choisis)  # modele ajoute en cours de route : rattrapage

    # verite des cycles 1..t, seulement si elle est revelee (sinon rien ne part vers le navigateur)
    verite = None
    if revele and verite_connue:
        verite_complete = inf.verite_moteur(mesures, moteur["rul_finale"])
        verite = verite_complete[verite_complete["time_cycles"] <= cycle]
        rul_vraie = "—"
        if cycle > 0:
            rul_vraie = commun.fr(verite["rul_vraie"].iloc[-1], 0)
        source_rul = f"`RUL_{sous_jeu}.txt`"
        if moteur["origine"] == "import":
            source_rul = "saisie à l'import"  # tapee a la main : ne vient d'aucun fichier RUL_FD00X.txt
        st.markdown(
            f"**RUL vraie au cycle {cycle} : {rul_vraie} cycles** — au dernier cycle ({nb_cycles}) : "
            f"{commun.fr(moteur['rul_finale'], 0)} ({source_rul})."
        )

    # cartes : cycle recu puis une carte par modele
    calibration, _ = inf.lire_calibration_intervalles(sous_jeu)  # couvertures mesurees (None : fichier absent)
    colonnes = st.columns(len(modeles_choisis) + 1)
    with colonnes[0]:
        st.metric("Cycle reçu", f"{cycle} / {nb_cycles}", border=True)
    predictions_affichees = {}
    bande = None  # intervalle du premier modele coche qui en a un : (cle du modele, bornes basses, bornes hautes)
    for position in range(len(modeles_choisis)):
        modele = modeles_choisis[position]
        valeurs = st.session_state[CLE_PREDICTIONS].get(modele, [])
        predictions_affichees[modele] = valeurs[:cycle]
        intervalles_modele = st.session_state.get(CLE_INTERVALLES, {}).get(modele, [])
        intervalle_cycle = None  # l'intervalle au cycle t, seulement s'il est deja calcule
        if cycle >= 1 and len(intervalles_modele) >= cycle:
            intervalle_cycle = intervalles_modele[cycle - 1]
        if bande is None and intervalle_cycle is not None:
            bornes_basses = []
            bornes_hautes = []
            for intervalle_passe in intervalles_modele[:cycle]:
                bornes_basses.append(intervalle_passe["bas"])
                bornes_hautes.append(intervalle_passe["haut"])
            bande = (modele, bornes_basses, bornes_hautes)
        with colonnes[position + 1]:
            afficher_carte(modele, valeurs, cycle, verite, seuil_alerte, st.session_state.get(CLE_TEMPS),
                           intervalle_cycle, calibration)
    dernier_pas = st.session_state.get(CLE_TEMPS)
    if dernier_pas is not None and dernier_pas.get("message_intervalle", "") != "":
        st.caption(dernier_pas["message_intervalle"])  # fichier d'intervalles absent : dit clairement, jamais cache

    # courbe : axe vertical fixe sans indice sur la verite tant qu'elle est cachee
    rul_max = max(float(PLAFOND_RUL), float(seuil_alerte))
    for modele in predictions_affichees:
        for valeur in predictions_affichees[modele]:
            rul_max = max(rul_max, float(valeur))
    if bande is not None:
        for valeur in bande[2]:
            rul_max = max(rul_max, float(valeur))  # la bande haute peut depasser le plafond de 125
    if verite is not None and len(verite) > 0:
        rul_max = max(rul_max, float(verite["rul_vraie"].max()))
    titre = f"{nom_court} — RUL prédite en direct, cycle {cycle} sur {nb_cycles}"
    figure = figures.figure_prediction_en_direct(predictions_affichees, seuil_alerte, titre, nb_cycles, rul_max, verite,
                                                 bande)
    st.plotly_chart(figure, key="live_graphique", config=figures.CONFIG_PLOTLY)
    if cycle == 0:
        st.caption("Appuyer sur Lecture : les cycles arrivent un par un et chaque modèle prédit à chaque cycle.")

    afficher_journal()  # encadre repliable, dessine avant le calcul des cycles suivants (comme cartes et courbe)

    # lecture : calcul des cycles suivants APRES l'affichage (voir la docstring), affiches a l'image suivante
    if st.session_state.get(CLE_LECTURE, False):
        cible, fin = commun.pas_de_lecture(cycle, nb_cycles, CYCLES_PAR_IMAGE)
        if fin:  # dernier cycle affiche : fin du moteur
            st.session_state[CLE_LECTURE] = False
            st.rerun()
        atteint = calculer_jusqu_a(inference, mesures, cible, modeles_choisis, budget_s=BUDGET_CALCUL_S)
        st.session_state[CLE_CYCLE] = atteint  # peut etre avant la cible si le budget est depasse


with emplacement_resultats:  # sous la ligne de statut : la RUL predite et l'alerte se lisent en premier
    zone_lecture()

# preuve en direct (sabotage des vols futurs) : des qu'au moins un vol a ete recu
cycle_recu = int(st.session_state.get(CLE_CYCLE, 0))
if cycle_recu >= 1:
    afficher_preuve_en_direct(inference, moteur, cycle_recu, modeles_choisis)
afficher_preuves(inference, sous_jeu)
