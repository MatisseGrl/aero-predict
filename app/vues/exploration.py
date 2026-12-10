"""
Page "Explorer les signaux" : les capteurs d'un moteur d'ENTRAINEMENT, avant et apres la preparation du projet.

On choisit un sous-jeu, un moteur et un capteur ; la page montre (a) le signal brut du capteur au fil des cycles,
(b) le meme signal apres la preparation (normalisation par regime puis lissage causal, `src.sous_jeux.preparer_sous_jeu`),
(c) la RUL plafonnee du moteur, et (d) les capteurs retires car constants. Rien n'est reecrit : la page rappelle la
preparation du projet (`src.sous_jeux.preparer_sous_jeu`), qui reapprend sur le train les memes regimes, capteurs
retires et normalisations (deterministe) ; aucun modele n'est charge ni entraine. Cette page ne lit que data/ (versionne) : elle marche sur un clone neuf, sans models/ ni sorties/.
"""

import streamlit as st

from app import commun, figures
from src import donnees_demo as dd
from src import sous_jeux as sj


@st.cache_data(show_spinner="Préparation des données d'entraînement…")
def donnees_exploration(sous_jeu):
    """
    Charge le train brut d'un sous-jeu et le prepare comme pour l'entrainement (en cache : data/ ne change pas).

    Parameters
    ----------
    sous_jeu : str
        "FD001" a "FD004".

    Returns
    -------
    dict
        "brut" (train brut), "prepare" (unit_number, time_cycles, capteurs prepares, RUL_cappee), "capteurs" (gardes),
        "capteurs_retires", "normalisation", "fenetre", "plafond".
    """
    brut = sj.charger_sous_jeu(sous_jeu, "train")
    contexte = sj.preparer_sous_jeu(sous_jeu)  # meme preparation que l'entrainement : rien n'est reecrit (elle reapprend regimes et normalisations, deterministe)
    colonnes = ["unit_number", "time_cycles", "RUL_cappee"]
    for capteur in contexte["capteurs"]:
        colonnes.append(capteur)
    resultat = {}
    resultat["brut"] = brut
    resultat["prepare"] = contexte["train"][colonnes]
    resultat["capteurs"] = contexte["capteurs"]
    resultat["capteurs_retires"] = contexte["capteurs_retires"]
    resultat["normalisation"] = contexte["normalisation"]
    resultat["fenetre"] = contexte["fenetre"]
    resultat["plafond"] = contexte["plafond"]
    return resultat


st.title("Explorer les signaux")
st.write("Les mesures des capteurs d'un moteur d'entraînement, avant et après la préparation des données.")

# choix du sous-jeu (garde d'une visite a l'autre)
commun.restaurer_choix("exploration_sous_jeu", sj.SOUS_JEUX)
sous_jeu = st.selectbox("Sous-jeu", sj.SOUS_JEUX, key="exploration_sous_jeu", format_func=dd.description_sous_jeu)
commun.memoriser_choix("exploration_sous_jeu")

# statut de chaque element montre : les mesures sont celles de la NASA, la preparation est recalculee a l'ouverture
commun.ligne_statut([
    ("mesures des capteurs", commun.STATUT_TIERS, f"NASA C-MAPSS, `data/train_{sous_jeu}.txt`"),
    ("préparation (normalisation, lissage, RUL plafonnée, capteurs retirés)", commun.STATUT_REEL,
     "calculée à l'ouverture par `src.sous_jeux.preparer_sous_jeu`"),
])

donnees = donnees_exploration(sous_jeu)

# choix du moteur d'entrainement et du capteur (les capteurs retires n'existent plus apres la preparation)
moteurs = []
for numero in donnees["prepare"]["unit_number"].unique():
    moteurs.append(int(numero))
capteurs = donnees["capteurs"]
colonne_moteur, colonne_capteur = st.columns(2)
commun.restaurer_choix("exploration_moteur", moteurs)
moteur = colonne_moteur.selectbox("Moteur d'entraînement", moteurs, key="exploration_moteur")
commun.memoriser_choix("exploration_moteur")
commun.restaurer_choix("exploration_capteur", capteurs)
capteur = colonne_capteur.selectbox("Capteur", capteurs, key="exploration_capteur")
commun.memoriser_choix("exploration_capteur")

# les lignes de ce moteur, dans le train brut puis dans le train prepare (meme ordre de cycles)
brut = donnees["brut"]
brut_moteur = brut[brut["unit_number"] == moteur]
prepare = donnees["prepare"]
prepare_moteur = prepare[prepare["unit_number"] == moteur]

# chiffres cles du moteur et de la preparation (lus dans les donnees, rien n'est recalcule ici)
cartes = st.columns(4)
cartes[0].metric("Cycles du moteur", f"{len(brut_moteur)}", border=True, help="Nombre de vols enregistrés pour ce moteur d'entraînement.")
cartes[1].metric("Capteurs gardés", f"{len(capteurs)}", border=True, help="Capteurs encore présents après la préparation.")
cartes[2].metric("Capteurs retirés", f"{len(donnees['capteurs_retires'])}", border=True, help="Capteurs constants, sans information.")
cartes[3].metric("RUL plafonnée à (cycles)", f"{donnees['plafond']}", border=True, help="La RUL d'entraînement ne dépasse jamais cette valeur.")

# (a) signal brut, (b) meme signal apres preparation, (c) RUL plafonnee
st.plotly_chart(
    figures.figure_signal(brut_moteur["time_cycles"], brut_moteur[capteur], "signal brut", figures.COULEUR_FUTUR_VRAI,
                          f"{capteur} : signal brut, moteur {moteur}", "Valeur brute du capteur"),
    key="exploration_brut", config=figures.CONFIG_PLOTLY)
st.plotly_chart(
    figures.figure_signal(prepare_moteur["time_cycles"], prepare_moteur[capteur], "signal préparé",
                          figures.COULEUR_MESURES_RECUES, f"{capteur} : signal préparé, moteur {moteur}",
                          "Valeur normalisée puis lissée"),
    key="exploration_prepare", config=figures.CONFIG_PLOTLY)
st.plotly_chart(
    figures.figure_signal(prepare_moteur["time_cycles"], prepare_moteur["RUL_cappee"], "RUL plafonnée",
                          figures.COULEUR_VERITE, f"RUL plafonnée du moteur {moteur}", "RUL (cycles)",
                          plafond=donnees["plafond"]),
    key="exploration_rul", config=figures.CONFIG_PLOTLY)

# (d) capteurs retires, lus dans les donnees (jamais ecrits en dur)
retires = donnees["capteurs_retires"]
if donnees["normalisation"] == "par_regime":
    precision = "constants à l'intérieur de chaque régime de vol"
    texte_normalisation = "par régime de vol"
else:
    precision = "constants sur tout l'entraînement"
    texte_normalisation = "globale"
if len(retires) == 0:
    phrase_retires = f"Sur {sous_jeu}, aucun capteur n'est retiré."
else:
    phrase_retires = (f"Sur {sous_jeu}, {len(retires)} capteurs sur {len(capteurs) + len(retires)} sont "
                      f"retirés car {precision} : {', '.join(retires)}.")
st.caption(f"{phrase_retires} Préparation : normalisation {texte_normalisation} "
           f"puis moyenne mobile causale sur {donnees['fenetre']} cycles. RUL plafonnée à {donnees['plafond']} cycles. "
           f"Source : `data/train_{sous_jeu}.txt`.")
