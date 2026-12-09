"""
Page "Comparer les modeles" : pour un sous-jeu, un tableau et un graphique des metriques de test.

Metriques lues dans les metadonnees des fichiers sorties/predictions/<SOUS_JEU>__<modele>.json (calculees au
dernier cycle observe de chaque moteur test, voir src/contrat_predictions.py). Seuls les modeles de
`MODELES_AFFICHES` (src/donnees_demo.py) sont montres.

En bas de page, l'encadre « LSTM : 1 reseau ou 5 ? » montre, pour le meme sous-jeu, chacun des 5 LSTM de
l'ensemble pris seul (une graine) et leur moyenne, avec les resultats de test du notebook 04h
(docs/resultats/04h/04h*_test.json).
"""

import os

import streamlit as st

from app import commun, figures
from src import donnees_demo as dd

st.title("Comparer les modèles")
st.write("Les résultats de chaque modèle sur les moteurs de test : l'erreur (RMSE), la gravité des erreurs et les alertes manquées.")

liste = commun.inventaire()
sous_jeux = dd.sous_jeux_disponibles(liste)
if len(sous_jeux) == 0:
    st.warning(f"Aucun fichier de prédictions. Lancer : `{commun.COMMANDE_PREPARATION}`", icon=":material/folder_off:")
    st.stop()

# choix du sous-jeu (garde d'une visite a l'autre)
commun.restaurer_choix("comparaison_sous_jeu", sous_jeux)
sous_jeu = st.selectbox("Sous-jeu", sous_jeux, key="comparaison_sous_jeu", format_func=dd.description_sous_jeu)
commun.memoriser_choix("comparaison_sous_jeu")

# statut de chaque element montre : aucun chiffre n'est calcule ici, tout est lu dans des fichiers produits avant la demo
commun.ligne_statut([
    ("chiffres du tableau et des graphiques", commun.STATUT_PREENREGISTRE,
     f"`sorties/predictions/{sous_jeu}__<modèle>.json`, produits par les scripts de préparation"),
    ("résultats LSTM graine par graine", commun.STATUT_PREENREGISTRE, "`docs/resultats/04h/`, produits par le notebook 04h"),
    ("données des moteurs", commun.STATUT_TIERS, "NASA C-MAPSS"),
])

# un fichier de predictions invalide ne doit pas afficher une exception brute : on nomme le fichier, la cause et la commande
try:
    tableau = commun.comparaison(sous_jeu)
except (ValueError, OSError, EOFError) as erreur:  # OSError : fichier absent ; ValueError : fichier corrompu ou hors contrat
    st.error(f"Fichier de prédictions illisible. Fichier et cause : `{erreur}`. "
             f"Régénérer les fichiers avec : `{commun.COMMANDE_PREPARATION}`", icon=":material/error:")
    st.stop()
seuils = dd.seuils_metriques()

# titres des colonnes (seuils lus dans le code du contrat, jamais ecrits en dur)
titres = {}
titres["rmse"] = "RMSE test (cycles)"
titres["score_nasa"] = "Score NASA test"
titres["nb_surestimes"] = f"Surestimés de plus de {seuils['seuil_surestimation']:g} cycles"
titres["alertes_manquees"] = f"Alertes manquées (seuil {seuils['seuil_alerte']:g})"

# ---------------------------------------------------------------------------------------------------
# Resultat principal : un chiffre cle par metrique (le meilleur modele), puis le graphique, puis le tableau replie
# ---------------------------------------------------------------------------------------------------

def meilleurs_modeles(tableau, colonne):
    """
    Cherche, pour une metrique ou "plus petit = mieux", la meilleure valeur et le ou les modeles qui l'atteignent.

    Aucun calcul de metrique ici : les valeurs sont lues telles quelles dans le tableau des fichiers de predictions.

    Parameters
    ----------
    tableau : pandas.DataFrame
        Le tableau de comparaison (colonnes nom_affiche et la metrique).
    colonne : str
        La colonne de la metrique.

    Returns
    -------
    tuple
        (meilleure valeur, liste des noms affiches des modeles qui l'atteignent).
    """
    meilleure = float(tableau[colonne].min())
    noms = []
    for position in range(len(tableau)):
        if float(tableau[colonne].iloc[position]) == meilleure:
            noms.append(str(tableau["nom_affiche"].iloc[position]))
    return meilleure, noms


def texte_modeles(noms):
    """
    Resume la liste des modeles qui atteignent une meilleure valeur (une carte est trop etroite pour une longue liste).

    Parameters
    ----------
    noms : list de str
        Les noms affiches des modeles a egalite.

    Returns
    -------
    str
        Le nom si un seul modele, "A ; B" si deux, sinon "N modèles à égalité".
    """
    if len(noms) <= 2:
        return " ; ".join(noms)
    return f"{len(noms)} modèles à égalité"


rmse_min, noms_rmse = meilleurs_modeles(tableau, "rmse")
score_min, noms_score = meilleurs_modeles(tableau, "score_nasa")
manquees_min, noms_manquees = meilleurs_modeles(tableau, "alertes_manquees")
cartes = st.columns(4)
with cartes[0]:
    st.metric("RMSE test le plus bas (cycles)", commun.fr(rmse_min, 2), delta=texte_modeles(noms_rmse), delta_color="off",
              delta_arrow="off", border=True, help="Racine de l'erreur quadratique moyenne (RMSE) de la RUL prédite, en cycles : pénalise les grosses erreurs. Plus petit = mieux.")
with cartes[1]:
    st.metric("Score NASA test le plus bas", commun.fr(score_min, 0), delta=texte_modeles(noms_score), delta_color="off",
              delta_arrow="off", border=True, help="Score asymétrique de la NASA : une RUL surestimée coûte plus cher. Plus petit = mieux.")
with cartes[2]:
    st.metric("Moins d'alertes manquées", f"{int(manquees_min)}", delta=texte_modeles(noms_manquees), delta_color="off",
              delta_arrow="off", border=True, help=f"Moteurs dont la RUL vraie est de {seuils['seuil_alerte']:g} cycles ou moins, mais dont la RUL prédite dépasse ce seuil : le cas dangereux.")
with cartes[3]:
    st.metric("Modèles comparés", f"{len(tableau)}", delta=f"{int(tableau['nb_moteurs'].max())} moteurs test", delta_color="off",
              delta_arrow="off", border=True)

# graphique : une barre par modele, un petit diagramme par metrique
st.plotly_chart(figures.figure_comparaison(tableau, titres), key="comparaison_barres", config=figures.CONFIG_PLOTLY)

# tableau : une ligne par modele (replie : le graphique et les cartes donnent deja le resultat)
affiche = tableau[["nom_affiche", "rmse", "score_nasa", "nb_surestimes", "alertes_manquees"]].copy()
affiche["rmse"] = affiche["rmse"].round(2)
affiche["score_nasa"] = affiche["score_nasa"].round(0).astype(int)
affiche["nb_surestimes"] = affiche["nb_surestimes"].astype(int)
affiche["alertes_manquees"] = affiche["alertes_manquees"].astype(int)
noms_colonnes = {"nom_affiche": "Modèle"}
for colonne in titres:
    noms_colonnes[colonne] = titres[colonne]
format_rmse = {titres["rmse"]: st.column_config.NumberColumn(format="%.2f")}  # deux decimales, comme le graphique
with st.expander("Voir le tableau complet des métriques", icon=":material/table:"):
    st.dataframe(affiche.rename(columns=noms_colonnes), hide_index=True, width="stretch", column_config=format_rmse)

# une ligne de legende : ce que mesurent ces chiffres et d'ou ils viennent
nb_moteurs = int(tableau["nb_moteurs"].max())
st.caption(
    f"Dernier cycle observé des {nb_moteurs} moteurs test de {sous_jeu} ; plus petit = mieux. "
    f"Source : `sorties/predictions/{sous_jeu}__<modèle>.json`."
)

# ---------------------------------------------------------------------------------------------------
# Encadre « LSTM : 1 reseau ou 5 ? » : les 5 graines prises seules et leur moyenne (resultats du notebook 04h)
# ---------------------------------------------------------------------------------------------------

def texte_alertes(nombre):
    """
    Ecrit un nombre d'alertes manquees avec le bon accord ("0 alerte manquée", "1 alerte manquée", "7 alertes manquées").

    Parameters
    ----------
    nombre : int
        Le nombre d'alertes manquees.

    Returns
    -------
    str
        Le texte.
    """
    if int(nombre) <= 1:
        return f"{int(nombre)} alerte manquée"  # en francais, 0 et 1 restent au singulier
    return f"{int(nombre)} alertes manquées"


lstm_graines = dd.tableau_lstm_par_graine(sous_jeu)  # chiffres lus dans docs/resultats/04h/04h*_test.json
with st.container(border=True):
    st.subheader("LSTM : 1 réseau ou 5 ?")
    if len(lstm_graines) == 0 or not lstm_graines["est_moyenne"].any():
        # fichier du 04h absent pour ce sous-jeu : on le dit, sans rien inventer
        st.info(f"Pas de résultats graine par graine pour {sous_jeu} "
                f"(`{dd.chemin_resultats_test_04h(sous_jeu)}` absent).", icon=":material/info:")
    else:
        # titres des petits diagrammes (le seuil d'alerte est lu dans le code du contrat, comme plus haut)
        titres_lstm = {}
        titres_lstm["rmse"] = titres["rmse"]
        titres_lstm["score_nasa"] = titres["score_nasa"]
        titres_lstm["alertes_manquees"] = titres["alertes_manquees"]

        # tableau : une ligne par graine, puis la moyenne
        affiche_lstm = lstm_graines[["libelle", "dans_la_demo", "rmse", "score_nasa", "alertes_manquees"]].copy()
        affiche_lstm["rmse"] = affiche_lstm["rmse"].round(2)
        affiche_lstm["score_nasa"] = affiche_lstm["score_nasa"].round(0).astype(int)
        affiche_lstm["alertes_manquees"] = affiche_lstm["alertes_manquees"].astype(int)
        noms_colonnes_lstm = {"libelle": "LSTM", "dans_la_demo": "Modèle de la démo"}
        for colonne in titres_lstm:
            noms_colonnes_lstm[colonne] = titres_lstm[colonne]
        format_rmse_lstm = {titres_lstm["rmse"]: st.column_config.NumberColumn(format="%.2f")}
        st.dataframe(affiche_lstm.rename(columns=noms_colonnes_lstm), hide_index=True, width="stretch",
                     column_config=format_rmse_lstm)

        # graphique : un point par graine, la moyenne en losange
        st.plotly_chart(figures.figure_lstm_graines(lstm_graines, titres_lstm), key="comparaison_lstm_graines",
                        config=figures.CONFIG_PLOTLY)

        # legende factuelle : chiffres calcules depuis le tableau (src/donnees_demo.py), jamais ecrits en dur
        resume = dd.resume_lstm_par_graine(lstm_graines)
        rang = resume["rang_moyenne"]
        texte_rang = f"{rang}e"
        if rang == 1:
            texte_rang = "1re"
        meilleure = resume["meilleure"]
        pire = resume["pire"]
        phrases = []
        phrases.append(f"Test {sous_jeu}, dernier cycle observé de chaque moteur.")
        # "2e des 6 variantes LSTM" : le rang est PARMI les variantes LSTM (graines + moyenne), pas parmi les modeles du tableau
        phrases.append(f"La moyenne des {resume['nb_graines']} LSTM arrive {texte_rang} des {resume['nb_graines'] + 1} "
                       f"variantes LSTM ({resume['nb_graines']} graines et leur moyenne) "
                       f"en RMSE ({commun.fr(resume['rmse_moyenne'], 2)}, "
                       f"{texte_alertes(resume['alertes_moyenne'])}).")
        if resume["graine_demo"] is not None:
            # le LSTM (1 reseau) de la demo, face a la moyenne : RMSE ET alertes manquees (les deux peuvent diverger)
            demo = resume["graine_demo"]
            phrases.append(f"{dd.nom_modele('lstm_1_reseau')} (graine {demo['graine']}) : "
                           f"{commun.fr(demo['rmse'], 2)}, {texte_alertes(demo['alertes_manquees'])}.")
        phrases.append(f"Meilleure graine seule : {meilleure['graine']} ({commun.fr(meilleure['rmse'], 2)}, "
                       f"{texte_alertes(meilleure['alertes_manquees'])}) ; pire : {pire['graine']} "
                       f"({commun.fr(pire['rmse'], 2)}).")
        phrases.append("La moyenne n'est pas toujours la meilleure au test, mais elle évite de dépendre d'un mauvais "
                       "tirage de graine. Les 5 réseaux ont été retenus sur la validation croisée (notebook 04h), "
                       "avant de lire le test.")
        phrases.append(f"Source : `docs/resultats/04h/{os.path.basename(dd.chemin_resultats_test_04h(sous_jeu))}`.")
        st.caption(" ".join(phrases))
