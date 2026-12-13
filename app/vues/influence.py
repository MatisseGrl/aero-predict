"""
Page "Expliquer une prediction" : quels capteurs font monter ou descendre la RUL predite par un modele a arbres.

Methode : les valeurs de Shapley des arbres, calculees par XGBoost et LightGBM eux-memes (src/explicabilite.py).
Pour une prediction, chaque capteur recoit une contribution en cycles (positive : il allonge la RUL predite ;
negative : il la raccourcit) et valeur de base + somme des contributions = prediction du modele, exactement.

La page montre (a) le classement global des capteurs d'un sous-jeu, (b) la decomposition de la prediction d'un
moteur de test a un cycle choisi, (c) deux phrases pour la lire et en connaitre les limites. Pour un modele sans
contributions natives (Random Forest, reseaux), elle affiche "non disponible pour ce modele". Elle ne lit que data/
et les modeles a arbres de models/ ; aucune prediction precalculee n'est necessaire.
"""

import plotly.graph_objects as go
import streamlit as st

from app import commun, figures
from src import donnees_demo as dd
from src import explicabilite as ex
from src import inference as inf
from src import sous_jeux as sj

NB_CAPTEURS_DECOMPOSITION = 8  # capteurs montres dans la decomposition d'une prediction, les autres sont regroupes


@st.cache_resource(show_spinner="Chargement des modèles à arbres…")
def modeles_arbres_en_cache(sous_jeu, dossier, signatures):
    """
    Charge une seule fois par sous-jeu les deux modeles a arbres expliques (jamais entraines ici).

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    dossier : str
        Le dossier des modeles.
    signatures : tuple
        Signatures des fichiers de modeles (cle de cache : un modele regenere est relu).

    Returns
    -------
    dict
        Le resultat de `src.inference.charger_modeles` (les modeles absents sont dans "indisponibles").
    """
    return inf.charger_modeles(sous_jeu, modeles=ex.MODELES_EXPLICABLES, dossier=dossier,
                               entrainer_si_absent=False, sauvegarder=False)


def modeles_arbres(sous_jeu):
    """
    Objet d'inference des modeles a arbres d'un sous-jeu, en cache.

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.

    Returns
    -------
    dict
        Le resultat de `src.inference.charger_modeles`.
    """
    dossier = inf.dossier_modeles()
    signatures = []
    for modele in ex.MODELES_EXPLICABLES:
        signatures.append(dd.signature_fichier(inf.chemin_artefact_arbres(sous_jeu, modele, dossier)))
    return modeles_arbres_en_cache(sous_jeu, dossier, tuple(signatures))


@st.cache_data(show_spinner="Calcul de l'importance des capteurs…")
def importance_en_cache(sous_jeu, modele, signature):
    """
    Importance globale des capteurs d'un modele (en cache : le calcul parcourt tous les moteurs de test).

    Parameters
    ----------
    sous_jeu : str
        Le sous-jeu.
    modele : str
        La cle du modele.
    signature : tuple
        Signature du fichier du modele (cle de cache).

    Returns
    -------
    dict
        Le resultat de `src.explicabilite.importance_globale`.
    """
    return ex.importance_globale(modeles_arbres(sous_jeu), modele)


def figure_importance(tableau, modele, nom_modele, sous_jeu, nb_moteurs):
    """
    Barres horizontales : importance de chaque capteur (cycles), le plus influent en haut.

    Parameters
    ----------
    tableau : pandas.DataFrame
        Colonnes "capteur" et "importance", triee de la plus forte a la plus faible.
    modele : str
        La cle du modele (donne la couleur du modele, comme sur les autres pages).
    nom_modele : str
        Nom affiche du modele.
    sous_jeu : str
        Le sous-jeu.
    nb_moteurs : int
        Nombre de moteurs de test utilises pour la moyenne.

    Returns
    -------
    plotly.graph_objects.Figure
        La figure.
    """
    # une liste par information des barres : nom du capteur, valeur, infobulle (grandeur mesuree) et texte affiche
    capteurs = []
    valeurs = []
    infobulles = []
    textes = []
    for ligne in tableau.itertuples():
        capteurs.append(ligne.capteur)
        valeurs.append(ligne.importance)
        infobulles.append(ex.libelle_groupe(ligne.capteur))
        textes.append(commun.fr(ligne.importance, 1))
    # barres horizontales, de la couleur du modele choisi
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=valeurs, y=capteurs, orientation="h", marker={"color": figures.couleur_modele(modele)},
        text=textes, textposition="outside", customdata=infobulles, cliponaxis=False,
        hovertemplate="%{customdata}<br>%{x:.1f} cycles<extra></extra>",
    ))
    titre = f"Capteurs les plus influents, {nom_modele}, {sous_jeu} ({nb_moteurs} moteurs test, dernier cycle)"
    figures.appliquer_style(fig, titre, "Influence moyenne : |contribution| en cycles", "Capteur",
                            hauteur=max(340, 34 * len(capteurs) + 130))
    fig.update_yaxes(autorange="reversed")  # le plus influent en haut
    fig.update_layout(showlegend=False)
    return fig


def figure_decomposition(decomposition, modele, nombre, titre):
    """
    Cascade : valeur de base, puis les contributions les plus fortes, puis "autres", puis la prediction.

    Parameters
    ----------
    decomposition : dict
        Le resultat de `src.explicabilite.decomposer_prediction` (modele disponible).
    modele : str
        La cle du modele (donne la couleur du total).
    nombre : int
        Combien de capteurs montrer avant le regroupement "autres".
    titre : str
        Le titre de la figure.

    Returns
    -------
    plotly.graph_objects.Figure
        La figure.
    """
    # les `nombre` capteurs les plus forts, et la somme de tous les autres
    gardes, autres = ex.plus_fortes_contributions(decomposition["par_capteur"], nombre)
    # premiere barre : la valeur de base, posee a son niveau absolu
    etiquettes = ["valeur de base"]
    mesures = ["absolute"]
    valeurs = [decomposition["base"]]
    textes = [commun.fr(decomposition["base"], 1)]
    # une barre relative par capteur garde : elle monte (contribution positive) ou descend (negative)
    for couple in gardes:
        etiquettes.append(couple[0])
        mesures.append("relative")
        valeurs.append(couple[1])
        textes.append(commun.fr_signe(couple[1], 1))
    # une barre pour tous les capteurs non montres
    etiquettes.append("autres capteurs")
    mesures.append("relative")
    valeurs.append(autres)
    textes.append(commun.fr_signe(autres, 1))
    # dernier palier : le total de la cascade (base + somme des contributions), qui doit retomber sur la prediction
    total = decomposition["base"]
    for couple in gardes:
        total = total + couple[1]
    total = total + autres
    etiquettes.append("prédiction du modèle")
    mesures.append("total")
    valeurs.append(total)
    textes.append(commun.fr(total, 1))

    # cascade Plotly : bleu = allonge la RUL, ambre = la raccourcit, total a droite
    fig = go.Figure()
    fig.add_trace(go.Waterfall(
        x=etiquettes, y=valeurs, measure=mesures, text=textes, textposition="outside",
        increasing={"marker": {"color": figures.COULEUR_MESURES_RECUES}},  # bleu : allonge la RUL predite
        decreasing={"marker": {"color": figures.COULEUR_SABOTAGE}},  # ambre : la raccourcit (le rouge reste au danger)
        totals={"marker": {"color": figures.couleur_modele(modele)}},
        connector={"line": {"color": "#9E9E9E"}}, cliponaxis=False,
        hovertemplate="%{x}<br>%{text} cycles<extra></extra>",
    ))
    figures.appliquer_style(fig, titre, "Capteur", "RUL (cycles)", hauteur=480)
    fig.update_layout(showlegend=False)
    return fig


st.title("Expliquer une prédiction")
st.write("Quels capteurs poussent la durée de vie restante prédite vers le haut ou vers le bas ?")

# choix du sous-jeu et du modele (gardes d'une visite a l'autre)
colonne_sous_jeu, colonne_modele = st.columns(2)
commun.restaurer_choix("influence_sous_jeu", sj.SOUS_JEUX)
sous_jeu = colonne_sous_jeu.selectbox("Sous-jeu", sj.SOUS_JEUX, key="influence_sous_jeu",
                                      format_func=dd.description_sous_jeu)
commun.memoriser_choix("influence_sous_jeu")

# statut de chaque element montre : contributions recalculees a l'ouverture avec des modeles relus dans models/
commun.ligne_statut([
    ("contributions des capteurs", commun.STATUT_REEL,
     "calculées à l'ouverture par le modèle lui-même (valeurs de Shapley des arbres)"),
    ("modèles", commun.STATUT_PREENREGISTRE, f"`models/{sous_jeu}__<modèle>.joblib`, jamais réentraînés ici"),
    ("mesures des moteurs de test", commun.STATUT_TIERS, f"NASA C-MAPSS, `data/test_{sous_jeu}.txt`"),
])
liste_modeles = list(dd.MODELES_AFFICHES)
commun.restaurer_choix("influence_modele", liste_modeles)
modele = colonne_modele.selectbox("Modèle", liste_modeles, key="influence_modele", format_func=dd.nom_modele,
                                  index=liste_modeles.index("xgboost_phase3"))
commun.memoriser_choix("influence_modele")
nom_modele = dd.nom_modele(modele)

# modele sans contributions natives (Random Forest, reseaux) : on le dit, sans rien calculer ni charger
if modele not in ex.MODELES_EXPLICABLES:
    st.info(ex.message_non_disponible(modele), icon=":material/info:")
    st.stop()

# modeles a arbres du sous-jeu : s'ils manquent, on nomme la commande a lancer
inference = modeles_arbres(sous_jeu)
if modele not in inference["modeles"]:
    raison = inference["indisponibles"].get(modele, "modèle absent")
    st.warning(f"Modèle {nom_modele} de {sous_jeu} indisponible ({raison}). Lancer : `{commun.COMMANDE_PREPARATION}`",
               icon=":material/folder_off:")
    st.stop()

# ---------------------------------------------------------------------------------------------------
# (a) Classement global des capteurs du sous-jeu
# ---------------------------------------------------------------------------------------------------
signature_modele = dd.signature_fichier(inf.chemin_artefact_arbres(sous_jeu, modele, inf.dossier_modeles()))
importance = importance_en_cache(sous_jeu, modele, signature_modele)
st.plotly_chart(figure_importance(importance["importance"], modele, nom_modele, sous_jeu, importance["nb_moteurs"]),
                key="influence_importance", config=figures.CONFIG_PLOTLY)
st.caption("Pour chaque capteur, moyenne sur les moteurs test de la valeur absolue de sa contribution à la RUL "
           "prédite, au dernier cycle observé (les variables d'un même capteur sont additionnées ; `time_cycles` est "
           "le numéro de cycle, pas un capteur). Le jeu de test décrit ici le modèle, il ne sert à rien régler. "
           f"Source : `models/{sous_jeu}__{modele}.joblib`, `data/test_{sous_jeu}.txt`.")

# ---------------------------------------------------------------------------------------------------
# (b) Decomposition de la prediction d'un moteur de test a un cycle choisi
# ---------------------------------------------------------------------------------------------------
st.subheader("Décomposer une prédiction")
moteurs = commun.moteurs_test(sous_jeu)
commun.restaurer_choix("influence_moteur", moteurs)
moteur = st.selectbox("Moteur de test", moteurs, key="influence_moteur")
commun.memoriser_choix("influence_moteur")
donnees_moteur = inf.mesures_moteur_test(sous_jeu, int(moteur))
nb_cycles = donnees_moteur["nb_cycles"]
# une cle par moteur : la borne du curseur change avec le moteur, une valeur ancienne ne doit pas y survivre
cycle = st.slider("Cycle observé", 1, nb_cycles, nb_cycles, key=f"influence_cycle_{sous_jeu}_{moteur}")

try:
    decomposition = ex.decomposer_prediction(inference, modele, donnees_moteur["mesures"], cycle)
except ValueError as erreur:  # mesures ou cycle invalides : un message, jamais une exception brute
    st.error(f"Décomposition impossible au cycle {cycle} : {erreur}", icon=":material/error:")
    st.stop()

if not decomposition["disponible"]:
    st.info(decomposition["message"], icon=":material/info:")
    st.stop()

# resultat en grand : la prediction du modele a ce cycle, et d'ou elle part (valeurs lues dans la decomposition)
cartes = st.columns(3)
cartes[0].metric("Valeur de base (cycles)", commun.fr(decomposition["base"], 1), border=True,
                 help="La RUL moyenne apprise à l'entraînement : le point de départ de la décomposition.")
cartes[1].metric("Prédiction du modèle (cycles)", commun.fr(decomposition["prediction_modele"], 1), border=True,
                 help="Valeur de base plus la somme des contributions des capteurs.")
cartes[2].metric("Prédiction affichée (cycles)", commun.fr(decomposition["prediction_affichee"]), border=True,
                 help="La RUL montrée dans « Tester un moteur » (ramenée à 0 si la sortie brute est négative).")

titre = f"Prédiction {nom_modele}, moteur {moteur} de {sous_jeu}, cycle {cycle} sur {nb_cycles}"
st.plotly_chart(figure_decomposition(decomposition, modele, NB_CAPTEURS_DECOMPOSITION, titre),
                key="influence_decomposition", config=figures.CONFIG_PLOTLY)
legende = (f"Valeur de base {commun.fr(decomposition['base'], 1)} cycles + somme des contributions = "
           f"{commun.fr(decomposition['prediction_modele'], 1)} cycles, la sortie du modèle (écart de calcul : "
           f"{decomposition['ecart_additivite']:.1e} cycle). Bleu : le capteur allonge la RUL prédite ; ambre : "
           f"il la raccourcit.")
# sortie brute negative : la page "Tester un moteur" la ramene a 0, on le dit pour que les deux pages concordent
if decomposition["prediction_modele"] < 0:
    legende = (legende + " Sortie brute négative : la prédiction affichée dans « Tester un moteur » est ramenée à "
               f"{commun.fr(decomposition['prediction_affichee'], 0)} cycle.")
st.caption(legende)

# ---------------------------------------------------------------------------------------------------
# (c) Comment lire le graphique, et ses limites
# ---------------------------------------------------------------------------------------------------
with st.expander("Comment lire ce graphique, et ses limites", icon=":material/help:"):
    st.markdown(
        "**Comment lire :** on part de la valeur de base (la RUL moyenne apprise à l'entraînement) ; chaque barre est "
        "l'effet d'un capteur sur la prédiction de ce moteur à ce cycle, et le total à droite est la prédiction du "
        "modèle.\n\n"
        "**Limites :** cela explique le modèle à arbres choisi, pas le réseau LSTM ; et une contribution dit ce que le "
        "modèle a utilisé pour prédire, pas la cause physique de la panne."
    )
