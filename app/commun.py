"""
Outils Streamlit partages par les deux pages de l'application : caches, mise en forme, petits elements.

Les caches (`st.cache_data`, `st.cache_resource`) rendent l'application instantanee apres le premier
affichage. Leur cle contient la "signature" des fichiers lus (date de modification + taille) : si un script
reecrit un fichier de predictions ou de modele pendant que l'application tourne, il est relu automatiquement.
"""

import streamlit as st

from src import donnees_demo as dd
from src.alertes import STATUT_ALERTE_CORRECTE, STATUT_ALERTE_MANQUEE, STATUT_FAUSSE_ALERTE, STATUT_RIEN_A_SIGNALER

# couleur du badge Streamlit de chaque statut (rouge reserve au cas dangereux)
COULEURS_BADGES = {
    STATUT_ALERTE_MANQUEE: "red",
    STATUT_ALERTE_CORRECTE: "green",
    STATUT_FAUSSE_ALERTE: "orange",
    STATUT_RIEN_A_SIGNALER: "gray",
}

# commande a lancer pour produire les fichiers de predictions et les modeles (affichee s'il en manque)
COMMANDE_PREPARATION = "python scripts/preparer_demo.py"

# commande qui rejoue la demo contre les fichiers evalues (affichee quand un modele a ete reentraine a l'ouverture)
COMMANDE_REJEU_JURY = "python scripts/rejouer_pour_le_jury.py"

# les cinq statuts possibles d'un element montre (consigne de la finale : dits a l'oral ET a l'ecran) et la couleur
# du badge de chacun. "non fonctionnel" n'est affiche que s'il y a vraiment quelque chose de non fonctionnel.
STATUT_REEL = "réel"  # calcule en direct par le code du depot
STATUT_SIMULE = "simulé"  # imite un systeme qui n'existe pas dans le projet (flux de vols, GMAO)
STATUT_PREENREGISTRE = "préenregistré"  # lu dans un fichier produit avant la demo
STATUT_TIERS = "fourni par un tiers"  # donnees ou valeur qui ne viennent pas de l'equipe
STATUT_NON_FONCTIONNEL = "non fonctionnel"  # present a l'ecran mais qui ne marche pas
COULEURS_STATUTS = {
    STATUT_REEL: "green",
    STATUT_SIMULE: "orange",
    STATUT_PREENREGISTRE: "blue",
    STATUT_TIERS: "violet",
    STATUT_NON_FONCTIONNEL: "red",
}

# lecture automatique : nombre de nouveaux cycles recus a chaque image (voir pas_de_lecture)
CYCLES_PAR_IMAGE = 6


# ---------------------------------------------------------------------------------------------------
# Mise en forme des nombres (a la francaise)
# ---------------------------------------------------------------------------------------------------

def fr(valeur, decimales=1):
    """
    Ecrit un nombre a la francaise : virgule decimale, espace pour les milliers (1053.9 -> "1 053,9").

    Parameters
    ----------
    valeur : float
        Le nombre.
    decimales : int, optionnel
        Nombre de decimales (1 par defaut).

    Returns
    -------
    str
        Le nombre formate.
    """
    texte_anglais = f"{float(valeur):,.{decimales}f}"  # "1,053.9"
    texte_temporaire = texte_anglais.replace(",", "_")  # "1_053.9"
    texte_virgule = texte_temporaire.replace(".", ",")  # "1_053,9"
    return texte_virgule.replace("_", " ")  # espace fine insecable pour les milliers


def fr_signe(valeur, decimales=1):
    """
    Ecrit un nombre a la francaise avec son signe ("+3,2", "-12,4").

    Parameters
    ----------
    valeur : float
        Le nombre.
    decimales : int, optionnel
        Nombre de decimales (1 par defaut).

    Returns
    -------
    str
        Le nombre signe.
    """
    if float(valeur) >= 0:
        return "+" + fr(valeur, decimales)
    # tiret ASCII : st.metric reconnait un ecart negatif (fleche vers le bas) a ce seul caractere
    return "-" + fr(abs(float(valeur)), decimales)


# ---------------------------------------------------------------------------------------------------
# Caches : fichiers de predictions (page "Comparer les modeles")
# ---------------------------------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def _inventaire_en_cache(dossier, signature):
    """
    Version en cache de `inventaire_predictions` (la signature du dossier fait partie de la cle).

    Parameters
    ----------
    dossier : str
        Le dossier des predictions.
    signature : tuple
        La signature du dossier (`signature_dossier`) : change si un fichier change.

    Returns
    -------
    pandas.DataFrame
        L'inventaire.
    """
    return dd.inventaire_predictions(dossier)


def inventaire():
    """
    Renvoie l'inventaire des fichiers de predictions disponibles (relu si un fichier a change).

    Returns
    -------
    pandas.DataFrame
        Le resultat de `inventaire_predictions` pour le dossier courant.
    """
    dossier = dd.dossier_predictions()
    return _inventaire_en_cache(dossier, dd.signature_dossier(dossier))


@st.cache_data(show_spinner="Lecture des fichiers de prédictions…")
def _comparaison_en_cache(sous_jeu, dossier, signature):
    """
    Version en cache de `tableau_comparaison_sous_jeu`.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    dossier : str
        Le dossier des predictions.
    signature : tuple
        Signature du dossier (cle de cache).

    Returns
    -------
    pandas.DataFrame
        Le tableau de comparaison du sous-jeu.
    """
    liste = dd.inventaire_predictions(dossier)
    return dd.tableau_comparaison_sous_jeu(liste, sous_jeu, dossier)


def comparaison(sous_jeu):
    """
    Tableau de comparaison des modeles affiches d'un sous-jeu, depuis le cache si possible.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.

    Returns
    -------
    pandas.DataFrame
        Le resultat de `tableau_comparaison_sous_jeu`.
    """
    dossier = dd.dossier_predictions()
    return _comparaison_en_cache(sous_jeu, dossier, dd.signature_dossier(dossier))


# ---------------------------------------------------------------------------------------------------
# Caches : inference en direct (page "Tester un moteur")
# ---------------------------------------------------------------------------------------------------

@st.cache_resource(show_spinner="Chargement des modèles entraînés…")
def _modeles_inference_en_cache(sous_jeu, dossier, signatures):
    """
    Charge une seule fois par sous-jeu (et par version des fichiers de modeles) l'objet d'inference.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    dossier : str
        Le dossier des modeles.
    signatures : tuple
        Signatures des fichiers de modeles du sous-jeu (cle de cache : un modele regenere est relu).

    Returns
    -------
    dict
        Le resultat de `src.inference.charger_modeles`.
    """
    from src import inference as inf  # import ici : seule cette page charge PyTorch

    # tous les modeles de la demo : les six evalues et le LSTM seul ("lstm_1_reseau"), pour comparer 1 et 5 LSTM
    return inf.charger_modeles(sous_jeu, modeles=inf.MODELES_DEMO, dossier=dossier)


def modeles_inference(sous_jeu):
    """
    Renvoie l'objet d'inference d'un sous-jeu (preparation apprise sur le train + modeles), en cache.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.

    Returns
    -------
    dict
        Le resultat de `src.inference.charger_modeles`.
    """
    from src import inference as inf

    dossier = inf.dossier_modeles()
    signatures = []
    for modele in inf.MODELES_ARBRES:
        signatures.append(dd.signature_fichier(inf.chemin_artefact_arbres(sous_jeu, modele, dossier)))
    for modele in inf.MODELES_RESEAUX_DEMO:  # les reseaux de la demo, LSTM seul compris
        for chemin in inf.chemins_poids_reseau(sous_jeu, modele, dossier):  # un fichier par graine
            signatures.append(dd.signature_fichier(chemin))
    inference = _modeles_inference_en_cache(sous_jeu, dossier, tuple(signatures))
    memoriser_reentrainements(sous_jeu, dossier, inference["messages"])
    return inference


CLE_REENTRAINES = "modeles_reentraines"  # session : sous-jeu et dossier -> messages de reentrainement deja vus


def memoriser_reentrainements(sous_jeu, dossier, messages):
    """
    Garde dans la session les messages de reentrainement, sans doublon.

    Le modele reentraine est reecrit dans le dossier des modeles : a la relance suivante sa signature change, le
    cache est manque et le modele est relu SANS message. Sans cette memoire l'avertissement disparaitrait avant
    la premiere prediction. Limite : apres un redemarrage du serveur, l'artefact reecrit est relu sans aucun message.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    dossier : str
        Le dossier des modeles.
    messages : list de str
        Les messages de l'inference (vide si aucun modele n'a ete reentraine).

    Returns
    -------
    None
    """
    memoire = st.session_state.get(CLE_REENTRAINES, {})
    cle = (sous_jeu, dossier)
    connus = memoire.get(cle, [])
    for message in messages:
        if message not in connus:
            connus.append(message)
    memoire[cle] = connus
    st.session_state[CLE_REENTRAINES] = memoire


def messages_reentrainement(sous_jeu):
    """
    Les messages de reentrainement (modele a arbres reentraine ici) memorises pour ce sous-jeu dans la session.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.

    Returns
    -------
    list de str
        Vide si tous les modeles a arbres ont ete relus depuis models/.
    """
    from src import inference as inf

    memoire = st.session_state.get(CLE_REENTRAINES, {})
    return list(memoire.get((sous_jeu, inf.dossier_modeles()), []))


@st.cache_data(show_spinner=False)
def moteurs_test(sous_jeu):
    """
    Numeros des moteurs du jeu de test d'un sous-jeu (en cache : le fichier ne change pas).

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.

    Returns
    -------
    list de int
        Les numeros de moteurs.
    """
    from src import inference as inf

    return inf.lister_moteurs_test(sous_jeu)


# ---------------------------------------------------------------------------------------------------
# Elements d'interface reutilises
# ---------------------------------------------------------------------------------------------------

def badge_statut(statut):
    """
    Affiche le statut d'alerte d'un moteur sous forme de badge colore.

    Parameters
    ----------
    statut : str
        Un statut de src/alertes.py.

    Returns
    -------
    None
    """
    st.badge(
        dd.LIBELLES_STATUTS.get(statut, statut), color=COULEURS_BADGES.get(statut, "gray"),
        help=dd.EXPLICATIONS_STATUTS.get(statut),
    )


def restaurer_choix(cle, options):
    """
    Remet dans un widget la valeur choisie lors d'une visite precedente de la page (si elle est encore valide).

    Streamlit oublie la valeur d'un widget quand on change de page ; on la garde donc sous une
    seconde cle ("memo_<cle>"), recopiee par `memoriser_choix` apres chaque affichage.

    Parameters
    ----------
    cle : str
        La cle du widget.
    options : list
        Les options possibles du widget (une valeur memorisee absente des options est ignoree).

    Returns
    -------
    None
    """
    cle_memo = "memo_" + cle
    if cle in st.session_state:
        valeur = st.session_state[cle]
        if isinstance(valeur, list):  # multiselect : on retire les valeurs devenues invalides
            valides = []
            for element in valeur:
                if element in options:
                    valides.append(element)
            st.session_state[cle] = valides
        elif valeur not in options:
            del st.session_state[cle]  # valeur devenue invalide (ex. autre sous-jeu) : on l'oublie
        return
    if cle_memo not in st.session_state:
        return
    valeur = st.session_state[cle_memo]
    if isinstance(valeur, list):
        valides = []
        for element in valeur:
            if element in options:
                valides.append(element)
        st.session_state[cle] = valides
    elif valeur in options:
        st.session_state[cle] = valeur


def memoriser_choix(cle):
    """
    Recopie la valeur actuelle d'un widget sous "memo_<cle>" (voir `restaurer_choix`).

    Parameters
    ----------
    cle : str
        La cle du widget.

    Returns
    -------
    None
    """
    if cle in st.session_state:
        st.session_state["memo_" + cle] = st.session_state[cle]


# ---------------------------------------------------------------------------------------------------
# Ligne de statut : ce qui est reel, simule, preenregistre ou fourni par un tiers (meme rendu sur chaque page)
# ---------------------------------------------------------------------------------------------------

def texte_statut(elements):
    """
    Ecrit la ligne de statut d'une page (markdown) a partir de la liste de ses elements.

    Parameters
    ----------
    elements : list de tuple
        Un tuple (noms, statut, source) par groupe d'elements : "noms" (str) ce qui est montre, "statut" l'un des
        cinq STATUT_*, "source" (str) d'ou ca vient (fichier, calcul).

    Returns
    -------
    str
        Par exemple "Statut des éléments montrés — prédictions : :green-badge[réel] calculées en direct · ...".
    """
    morceaux = []
    for noms, statut, source in elements:
        couleur = COULEURS_STATUTS.get(statut, "gray")
        morceaux.append(f"{noms} : :{couleur}-badge[{statut}] {source}")
    return "Statut des éléments montrés — " + " · ".join(morceaux)


def ligne_statut(elements):
    """
    Affiche, sous le titre d'une page, la ligne de statut compacte de ses elements (`texte_statut`).

    Parameters
    ----------
    elements : list de tuple
        Voir `texte_statut`.

    Returns
    -------
    None
    """
    st.caption(texte_statut(elements))


# ---------------------------------------------------------------------------------------------------
# Lecture automatique : le pas de lecture, en fonctions pures (testables sans navigateur ni minuteur)
# ---------------------------------------------------------------------------------------------------

def pas_de_lecture(cycle, nb_cycles, cycles_par_image=CYCLES_PAR_IMAGE):
    """
    Un pas de la lecture : jusqu'a quel cycle calculer a la prochaine image, et la fin est-elle atteinte ?

    Parameters
    ----------
    cycle : int
        Le dernier cycle recu (0 : aucun).
    nb_cycles : int
        Le dernier cycle observe du moteur (la lecture ne va jamais au-dela).
    cycles_par_image : int, optionnel
        Combien de nouveaux cycles arrivent par image (1 : on passe du cycle t au cycle t + 1).

    Returns
    -------
    (int, bool)
        Le cycle cible (plafonne a nb_cycles) et un booleen : Vrai si le dernier cycle est deja recu, donc
        qu'il faut arreter la lecture au lieu de calculer.
    """
    if cycle >= nb_cycles:
        return nb_cycles, True
    cible = cycle + cycles_par_image
    if cible > nb_cycles:
        cible = nb_cycles
    return cible, False


def etat_apres_bouton_lecture(lecture, cycle, nb_cycles):
    """
    Effet du bouton Lecture / Pause : la lecture est-elle en cours apres le clic, et faut-il repartir du debut ?

    Parameters
    ----------
    lecture : bool
        Vrai si la lecture est en cours avant le clic.
    cycle : int
        Le dernier cycle recu.
    nb_cycles : int
        Le dernier cycle observe du moteur.

    Returns
    -------
    (bool, bool)
        (lecture en cours apres le clic, repartir du cycle 0). Un clic pendant la lecture la met en pause ; un
        clic a la fin du moteur relance la lecture depuis le debut.
    """
    if lecture:
        return False, False
    return True, cycle >= nb_cycles
