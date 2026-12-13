"""
Page "Estimer un nouveau moteur" : la RUL d'un moteur INCONNU, a partir d'un fichier de mesures quelconque.

Dans la vraie vie, on ne sait pas toujours quand le moteur a commence a voler : le fichier peut commencer au cycle
143, pas au cycle 1. La page demande donc un fichier (format C-MAPSS ou CSV), un sous-jeu (ou la detection
automatique) et une seule question : « le premier vol de ce moteur est-il connu ? ».
- Case decochee (par defaut, fichier inconnu) : seuls les modeles « sans origine » repondent ; ils ne lisent que les
  derniers cycles et leur erreur change a peine quand le suivi commence tard (ecart de RMSE d'au plus 1,9 entre un
  suivi depuis le debut et un suivi qui commence jusqu'a 100 cycles plus tard, sur les memes moteurs ; docs/resultats/sans_origine/).
  En contrepartie ils sont un peu moins precis quand le fichier commence au cycle 1.
- Case cochee : le fichier doit commencer au cycle 1 et les six modeles de l'evaluation repondent.

Le calcul est celui de l'API (api/principal.py, fonction `predire_contenu`) : la page l'appelle directement, ou, si la
variable d'environnement AERO_PREDICT_API_URL est definie, appelle l'API distante a la place (c'est dit a l'ecran).
"""

import os

import httpx
import streamlit as st

from api import principal
from app import commun
from src import inference as inf
from src import journal
from src import sous_jeux as sj

VARIABLE_ENV_API = "AERO_PREDICT_API_URL"  # adresse de l'API distante (ex. https://mon-serveur:8000) ; absente : calcul local
DELAI_API_S = 120.0  # delai maximal d'un appel a l'API distante (le premier appel charge les modeles)
CLE_RESULTAT = "est_resultat"  # session : {"resultat": dict, "lieu": str} ou {"erreur": str}
OPTIONS_SOUS_JEU = [principal.SOUS_JEU_AUTO] + list(sj.SOUS_JEUX)

# l'exemple a telecharger : un moteur de test ; le sous-jeu est celui du fichier
EXEMPLE_SOUS_JEU = "FD001"
EXEMPLE_MOTEUR = 3  # 126 cycles : assez long pour une estimation fiable (le moteur 1, 31 cycles, serait « peu fiable »)


class ErreurApiDistante(Exception):
    """L'API distante est injoignable ou a repondu par une erreur du serveur (pas un refus du fichier)."""


def oublier_resultat():
    """
    Efface le resultat affiche : appele quand un reglage change (fichier, sous-jeu, case du premier vol, seuil).

    Le resultat a l'ecran decrit l'ancien reglage ; le garder laisserait un chiffre perime a cote du nouveau reglage.
    Il faut cliquer de nouveau sur « Estimer la RUL ».

    Returns
    -------
    None
    """
    if CLE_RESULTAT in st.session_state:
        del st.session_state[CLE_RESULTAT]


def libelle_sous_jeu(valeur):
    """
    Texte affiche pour une option du selecteur de sous-jeu.

    Parameters
    ----------
    valeur : str
        "auto" ou un sous-jeu.

    Returns
    -------
    str
        Le libelle.
    """
    if valeur == principal.SOUS_JEU_AUTO:
        return "Détection automatique"
    return valeur


def elements_statut(lieu):
    """
    Les elements de la ligne de statut (commun.ligne_statut) : les groupes de `principal.statuts_elements`.

    Parameters
    ----------
    lieu : str
        "local" ou "API" : d'ou vient le calcul, ecrit dans la source.

    Returns
    -------
    list de tuple
        Un tuple (noms, statut, source) par groupe.
    """
    elements = []
    for element in principal.statuts_elements(lieu):
        elements.append((element["noms"], element["statut"], element["source"]))
    return elements


@st.cache_data(show_spinner=False)
def texte_exemple():
    """
    Le fichier d'exemple a telecharger : un moteur du jeu de test, au format C-MAPSS brut (en cache).

    Returns
    -------
    str
        Le contenu du fichier.
    """
    moteur = inf.mesures_moteur_test(EXEMPLE_SOUS_JEU, EXEMPLE_MOTEUR)
    return principal.mesures_en_texte(moteur["mesures"])


def verifier_format_reponse(reponse, url):
    """
    Verifie qu'une reponse 200 de l'API distante a le format de `principal.predire_contenu` et la renvoie decodee.

    Parameters
    ----------
    reponse : httpx.Response
        La reponse de POST /predire/fichier.
    url : str
        L'adresse de base de l'API (pour le message).

    Returns
    -------
    dict
        Le corps JSON.

    Raises
    ------
    ErreurApiDistante
        Si le corps n'est pas du JSON ou si une cle utilisee par la page manque (AERO_PREDICT_API_URL pointe vers un autre service).
    """
    message = f"Réponse inattendue de l'API ({url}) : ce n'est pas le format de l'API Aero Predict. Vérifier {VARIABLE_ENV_API}."
    try:
        corps = reponse.json()
    except ValueError:
        raise ErreurApiDistante(message)
    if not isinstance(corps, dict):
        raise ErreurApiDistante(message)
    for cle in ["modeles", "mode", "sous_jeu", "raison_sous_jeu", "nb_cycles_recus", "cycle_final", "seuil_alerte",
                "nb_modeles_en_alerte", "avertissements", "message_intervalle", "temps_ms", "statuts"]:
        if cle not in corps:
            raise ErreurApiDistante(message)
    if not isinstance(corps["modeles"], dict):
        raise ErreurApiDistante(message)
    return corps


def appeler_api(url, nom, contenu, sous_jeu, origine_connue, seuil):
    """
    Demande l'estimation a l'API distante (POST /predire/fichier) et renvoie sa reponse.

    Parameters
    ----------
    url : str
        L'adresse de base de l'API (AERO_PREDICT_API_URL).
    nom : str
        Nom du fichier envoye.
    contenu : bytes
        Le contenu du fichier.
    sous_jeu : str
        "auto" ou un sous-jeu.
    origine_connue : bool
        Le premier vol est-il connu ?
    seuil : float
        Seuil d'alerte en cycles.

    Returns
    -------
    dict
        La reponse de l'API (meme format que `principal.predire_contenu`).

    Raises
    ------
    src.inference.ErreurFichierMesures
        L'API a refuse le fichier ou la requete (422) : le message est le sien.
    ErreurApiDistante
        L'API est injoignable, en erreur (5xx) ou n'a pas repondu au format attendu (autre service a cette adresse).
    """
    adresse = url.rstrip("/") + "/predire/fichier"
    texte_origine = "false"
    if origine_connue:
        texte_origine = "true"
    donnees = {"sous_jeu": sous_jeu, "origine_connue": texte_origine, "seuil_alerte": str(seuil)}
    try:
        reponse = httpx.post(adresse, files={"fichier": (nom, contenu, "text/plain")}, data=donnees, timeout=DELAI_API_S)
    except httpx.HTTPError as erreur:
        raise ErreurApiDistante(f"API injoignable ({url}) : {type(erreur).__name__}. Vérifier l'adresse et que le serveur tourne.")
    if reponse.status_code == 200:
        return verifier_format_reponse(reponse, url)
    detail = ""
    try:
        detail = str(reponse.json().get("detail", ""))
    except ValueError:
        detail = ""
    if reponse.status_code == 422:
        raise inf.ErreurFichierMesures(detail)  # refus du fichier : meme traitement qu'un refus local
    raise ErreurApiDistante(f"L'API a répondu par une erreur {reponse.status_code} : {detail}")


def calculer(url, fichier, sous_jeu, origine_connue, seuil):
    """
    Lance l'estimation (en local ou par l'API distante) et memorise le resultat ou le message d'erreur dans la session.

    Parameters
    ----------
    url : str
        Adresse de l'API distante, ou "" pour calculer ici.
    fichier : UploadedFile
        Le fichier televerse.
    sous_jeu, origine_connue, seuil :
        Voir `appeler_api`.

    Returns
    -------
    None
    """
    contenu = fichier.getvalue()
    try:
        if url != "":
            resultat = appeler_api(url, fichier.name, contenu, sous_jeu, origine_connue, seuil)
            lieu = "API"
        else:
            resultat = principal.predire_contenu(contenu, sous_jeu, origine_connue, seuil, source="page")
            lieu = "local"
        st.session_state[CLE_RESULTAT] = {"resultat": resultat, "lieu": lieu, "adresse": url, "fichier": fichier.name}
    except (inf.ErreurFichierMesures, principal.RequeteInvalide) as erreur:  # refus : le message dit quoi corriger
        st.session_state[CLE_RESULTAT] = {"erreur": str(erreur)}
    except (principal.ModelesIndisponibles, ErreurApiDistante) as erreur:  # modeles absents ou API en panne (messages a nous)
        st.session_state[CLE_RESULTAT] = {"erreur": str(erreur)}
    except Exception as erreur:  # noqa: BLE001 : panne du serveur ; jamais son texte a l'ecran (il peut citer un chemin)
        journal.enregistrer("erreur_serveur", {"message": f"{type(erreur).__name__} : {erreur}", "source": "page"})
        st.session_state[CLE_RESULTAT] = {"erreur": "Erreur interne : l'estimation a échoué (détail dans le journal)."}


def texte_intervalle(intervalle):
    """
    La phrase qui dit d'ou vient un intervalle et sa couverture MESUREE sur le test (comme la page « Tester un moteur »).

    Parameters
    ----------
    intervalle : dict
        {"bas", "haut", "nature", "niveau_vise", "couverture_test"} (reponse de l'API ; les deux derniers peuvent etre None).

    Returns
    -------
    str
        Par exemple « Entre 102 et 134 cycles (intervalle à 90 % calibré en validation croisée ; couverture mesurée
        sur le test : 81 %). ».
    """
    if intervalle["nature"] == "calibre":
        origine = "intervalle calibré en validation croisée"
        if intervalle.get("niveau_vise") is not None:
            origine = f"intervalle à {commun.fr(100 * intervalle['niveau_vise'], 0)} % calibré en validation croisée"
    else:
        origine = "dispersion des réseaux, non calibrée"
    if intervalle.get("couverture_test") is not None:
        couverture = f"couverture mesurée sur le test : {commun.fr(100 * intervalle['couverture_test'], 0)} %"
    else:
        couverture = "couverture sur le test : non mesurée"
    return (f"Entre {commun.fr(intervalle['bas'], 0)} et {commun.fr(intervalle['haut'], 0)} cycles "
            f"({origine} ; {couverture}).")


def afficher_modele(cle, entree):
    """
    Dessine la carte d'un modele : RUL predite, intervalle et alerte.

    Parameters
    ----------
    cle : str
        La cle du modele.
    entree : dict
        {"nom", "rul", "intervalle", "alerte"} (reponse de l'API).

    Returns
    -------
    None
    """
    with st.container(border=True):
        st.metric(entree["nom"], f"{commun.fr(entree['rul'])} cycles")
        intervalle = entree["intervalle"]
        if intervalle is None:
            st.caption("Pas d'intervalle pour ce modèle.")
        else:
            st.caption(texte_intervalle(intervalle))
        if entree["alerte"]:
            st.badge("Alerte", icon=":material/warning:", color="red")


def afficher_resultat(sauvegarde):
    """
    Affiche le resultat memorise : sous-jeu et mode, une carte par modele, alerte, avertissements, temps.

    Parameters
    ----------
    sauvegarde : dict
        Le contenu de la session : {"resultat", "lieu", "adresse", "fichier"}.

    Returns
    -------
    None
    """
    resultat = sauvegarde["resultat"]
    st.caption(f"Résultat pour le fichier : {sauvegarde['fichier']}")
    sous_jeu_texte = f"Sous-jeu utilisé : **{resultat['sous_jeu']}**. {resultat['raison_sous_jeu']}"
    st.markdown(sous_jeu_texte)
    if resultat["mode"] == principal.MODE_SANS_ORIGINE:
        st.markdown(f":gray[Mode sans origine : {resultat['nb_cycles_recus']} cycles reçus, RUL prédite au cycle "
                    f"{resultat['cycle_final']}, à partir de ses derniers cycles seulement.]")
    else:
        st.markdown(f":gray[Mode origine connue : {resultat['nb_cycles_recus']} cycles reçus depuis le premier vol, "
                    f"RUL prédite au cycle {resultat['cycle_final']}.]")

    cles = list(resultat["modeles"].keys())
    for debut in range(0, len(cles), 3):  # trois cartes par ligne
        colonnes = st.columns(3)
        for position in range(3):
            if debut + position < len(cles):
                with colonnes[position]:
                    afficher_modele(cles[debut + position], resultat["modeles"][cles[debut + position]])

    total = len(cles)
    en_alerte = resultat["nb_modeles_en_alerte"]
    seuil_texte = commun.fr(resultat["seuil_alerte"], 0)
    if en_alerte > 0:
        st.error(f"Alerte maintenance : {en_alerte} modèle(s) sur {total} prédisent une RUL inférieure ou égale à "
                 f"{seuil_texte} cycles.", icon=":material/warning:")
    else:
        st.success(f"Aucune alerte : aucun modèle ne prédit une RUL inférieure ou égale à {seuil_texte} cycles.",
                   icon=":material/check_circle:")
    fiabilite = resultat.get("fiabilite")  # absent d'une API plus ancienne ; None en origine connue
    raison_fiabilite = ""
    if fiabilite is not None and not fiabilite["fiable"]:
        raison_fiabilite = fiabilite["raison"]
        st.error(f"Estimation peu fiable : {fiabilite['nb_vols']} vols observés, au moins {fiabilite['nb_vols_min']} "
                 f"demandés.", icon=":material/report:")
        st.caption(raison_fiabilite)  # la consigne qui suit (ne pas decider sur cette seule estimation)
    for message in resultat["avertissements"]:
        if message != raison_fiabilite:  # la raison de fiabilite est deja affichee ci-dessus
            st.warning(message, icon=":material/info:")
    if resultat["message_intervalle"] != "":
        st.caption(resultat["message_intervalle"])

    if sauvegarde["lieu"] == "API":
        lieu_texte = f"Calculé par l'API distante ({sauvegarde['adresse']}), pas par cette page."
    else:
        lieu_texte = "Calculé ici, dans cette application (aucune API distante configurée)."
    st.caption(f"{lieu_texte} Durée du calcul des modèles : {commun.fr(resultat['temps_ms'])} ms.")


# ---------------------------------------------------------------------------------------------------
# La page
# ---------------------------------------------------------------------------------------------------

url_api = os.environ.get(VARIABLE_ENV_API, "").strip()
lieu_courant = "local"
if url_api != "":
    lieu_courant = "API"

st.title("Estimer un nouveau moteur")
commun.ligne_statut(elements_statut(lieu_courant))
st.write("Envoyez les mesures d'un moteur que le projet n'a jamais vu : la page estime sa durée de vie restante (RUL), "
         "même si vous ne savez pas quand il a commencé à voler.")
if url_api != "":
    st.info(f"Le calcul est fait par l'API distante ({url_api}) : variable d'environnement {VARIABLE_ENV_API}.",
            icon=":material/cloud:")

with st.expander("Format attendu et fichier d'exemple", icon=":material/help:"):
    st.markdown(
        "Un fichier texte avec **les mesures d'un seul moteur**, une ligne par cycle de vol :\n\n"
        "- **format C-MAPSS** : 26 nombres séparés par des espaces, sans en-tête (`unit_number`, `time_cycles`, "
        "`op_setting_1` à `3`, `sensor_1` à `21`), comme les fichiers NASA ;\n"
        "- ou **CSV avec en-tête** : les mêmes 26 noms de colonnes, séparés par des virgules ou des points-virgules ;\n"
        "- au plus 1 000 cycles, uniquement des nombres (point décimal) ; les valeurs doivent rester dans les plages "
        "d'entraînement du sous-jeu.\n\n"
        "Sans origine, les numéros de cycle peuvent commencer à n'importe quel âge (143, par exemple) ; "
        "avec origine connue, ils doivent faire 1, 2, 3, ..."
    )
    try:
        st.download_button("Télécharger un exemple (moteur 1 de FD001, tous ses cycles)", data=texte_exemple(),
                           file_name="exemple_moteur.txt", mime="text/plain", icon=":material/download:",
                           key="est_exemple")
    except (ValueError, OSError):  # data/ absent : l'exemple manque, la page reste utilisable
        st.caption("Exemple indisponible : les fichiers de données du dépôt sont introuvables.")

fichier = st.file_uploader("Mesures du moteur (format C-MAPSS ou CSV)", type=["txt", "csv"], key="est_fichier",
                           on_change=oublier_resultat)

colonnes_choix = st.columns([1, 2, 1])
with colonnes_choix[0]:
    sous_jeu_choisi = st.selectbox("Sous-jeu", OPTIONS_SOUS_JEU, format_func=libelle_sous_jeu, key="est_sous_jeu",
                                   on_change=oublier_resultat,
                                   help="Jeu de données dont les modèles et les plages de contrôle sont utilisés. "
                                        "La détection automatique propose FD003 (un régime de vol) ou FD004 (plusieurs).")
with colonnes_choix[1]:
    origine_connue = st.checkbox("Le premier vol de ce moteur est connu (le fichier commence au cycle 1)", value=False,
                                 key="est_origine", on_change=oublier_resultat)
with colonnes_choix[2]:
    seuil_alerte = st.number_input("Seuil d'alerte (cycles)", min_value=1.0, max_value=1000.0, value=30.0, step=1.0,
                                   key="est_seuil", on_change=oublier_resultat, help="Alerte si la RUL prédite est inférieure ou égale à ce seuil.")

if origine_connue:
    st.info("Mode **origine connue** : les six modèles de l'évaluation répondent (arbres, LSTM, CNN 1D). Ils lisent l'âge "
            "du moteur : le fichier doit donc commencer au cycle 1.", icon=":material/history:")
else:
    st.info("Mode **sans origine** (seul mode utilisé tant que la case est décochée). Pourquoi : un fichier inconnu ne "
            "dit pas quand le moteur a commencé à voler, et les modèles de l'évaluation se trompent quand le suivi "
            "commence tard. Dans nos essais de robustesse (docs/resultats/robustesse/README.md), un suivi qui commence "
            "100 cycles après le début de vie fait passer l'erreur (RMSE) de l'ensemble LSTM de 6,09 à 18,04 sur FD001 "
            "(56 moteurs de test assez longs). Les modèles sans origine ne lisent que les derniers cycles : leur erreur "
            "change peu quand le suivi commence tard (au plus 1,9 de RMSE d'écart sur les mêmes moteurs, docs/resultats/sans_origine/). En "
            "contrepartie, ils sont un peu moins précis quand le fichier commence au cycle 1 (FD001 : RMSE 13,7 "
            "contre 12,8 pour le XGBoost de l'évaluation).", icon=":material/help_clinic:")

if st.button("Estimer la RUL", key="est_estimer", type="primary", disabled=fichier is None, icon=":material/play_arrow:"):
    with st.spinner("Estimation en cours (le premier appel charge les modèles)…"):
        calculer(url_api, fichier, sous_jeu_choisi, origine_connue, seuil_alerte)

sauvegarde = st.session_state.get(CLE_RESULTAT)
if sauvegarde is not None:
    st.divider()
    if "erreur" in sauvegarde:
        st.error(sauvegarde["erreur"], icon=":material/error:")
    else:
        afficher_resultat(sauvegarde)
