"""
Application de demo du prototype Aero Predict (application web locale Streamlit), quatre pages (cinq si app/vues/estimer.py existe).

Lancement, depuis la racine du depot :

    streamlit run app/tableau_de_bord.py

Ce fichier ne fait que cinq choses : regler le calcul parallele sur un seul coeur (voir ci-dessous), rendre
`import src...` et `import app...` possibles, regler la page (titre, largeur), declarer les pages (navigation
multipage `st.navigation`) et dessiner l'en-tete et le pied de page communs (app/commun.py). Les pages :

1. "Tester un moteur" (app/vues/prediction_en_direct.py, page par defaut) : prediction de la RUL en direct ;
2. "Comparer les modeles" (app/vues/comparaison.py) : metriques de test des fichiers sorties/predictions/ ;
3. "Explorer les signaux" (app/vues/exploration.py) : capteurs d'un moteur d'entrainement, avant et apres la preparation ;
4. "Expliquer une prediction" (app/vues/influence.py) : capteurs qui font monter ou descendre la RUL predite (XGBoost, LightGBM) ;
5. "Estimer un nouveau moteur" (app/vues/estimer.py, url /estimer) : ajoutee seulement si le fichier existe.
"""

import os
import sys

# ---------------------------------------------------------------------------------------------------
# Calcul parallele : un seul coeur, AVANT tout import de numpy / xgboost / torch
# ---------------------------------------------------------------------------------------------------
# La page "Tester un moteur" fait calculer XGBoost, LightGBM et PyTorch dans le meme processus. Deux bibliotheques
# OpenMP (calcul parallele) y coexistent alors, et un calcul multi-coeurs de l'une peut attendre indefiniment les fils
# de l'autre (blocage constate le 2026-11-04 dans la suite de tests, voir src/deep_learning.py). OMP_NUM_THREADS=1,
# lu par chaque bibliotheque OpenMP a son demarrage, fixe a 1 le nombre de coeurs par defaut de toutes (PyTorch,
# scikit-learn, XGBoost sans n_jobs explicite). Il doit etre ecrit avant leur premier chargement : d'ou sa place,
# tout en haut du point d'entree. src/inference.py regle en plus PyTorch et les modeles a arbres sur 1 coeur.
# Exception : sous pytest, on ne modifie pas l'environnement de toute la suite de tests ; src/inference.py y suffit.
if "pytest" not in sys.modules:
    os.environ["OMP_NUM_THREADS"] = "1"

# racine du depot = dossier parent de app/ ; on l'ajoute au chemin d'import (pour "import src...")
DOSSIER_APP = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_APP)
if RACINE_DEPOT not in sys.path:  # evite d'ajouter deux fois le meme dossier
    sys.path.insert(0, RACINE_DEPOT)

import streamlit as st  # noqa: E402

from app import commun  # noqa: E402

# reglages de la page : titre de l'onglet, mise en page large (graphiques plus lisibles au projecteur)
st.set_page_config(
    page_title="Aero Predict — durée de vie restante des moteurs",
    page_icon=":material/flight:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# les pages, dans l'ordre de la demo (chemins relatifs a ce fichier) : un titre qui dit ce qu'on fait, une icone
PAGES = [
    st.Page("vues/prediction_en_direct.py", title="Tester un moteur", icon=":material/flight_takeoff:", default=True),
    st.Page("vues/comparaison.py", title="Comparer les modèles", icon=":material/leaderboard:", url_path="comparaison"),
    st.Page("vues/exploration.py", title="Explorer les signaux", icon=":material/monitoring:", url_path="exploration"),
    st.Page("vues/influence.py", title="Expliquer une prédiction", icon=":material/insights:", url_path="influence"),
]

# 5e page, ecrite par un autre lot : declaree seulement si son fichier existe (l'application marche avant et apres)
if os.path.exists(os.path.join(DOSSIER_APP, "vues", "estimer.py")):
    PAGES.append(st.Page("vues/estimer.py", title="Estimer un nouveau moteur", icon=":material/add_circle:",
                         url_path="estimer"))

page = st.navigation(PAGES, position="top")  # menu horizontal en haut, pas de barre laterale
commun.entete_produit(page.url_path)  # nom du produit, sous-titre, sous-jeu courant
commun.pied_de_page()  # version du depot et documents (epingle en bas)
page.run()
