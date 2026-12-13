"""
API Aero Predict : la meme chaine de prediction que l'application Streamlit, derriere des adresses web (FastAPI).

Lancement, depuis la racine du depot :

    uvicorn api.principal:app --port 8000

puis ouvrir http://127.0.0.1:8000/docs (documentation interactive, en francais). Tout le code est dans
api/principal.py ; ce fichier ne fait que regler le calcul parallele AVANT le chargement de numpy / xgboost / torch.
"""

import os
import sys

# Meme precaution que app/tableau_de_bord.py : XGBoost, LightGBM et PyTorch vivent dans le meme processus et leurs
# deux bibliotheques OpenMP peuvent s'attendre indefiniment si elles calculent sur plusieurs coeurs. Comme l'application,
# on IMPOSE un seul coeur (une valeur plus grande reglee par un hebergeur ramenerait le risque de blocage) ; sous pytest,
# on ne modifie pas l'environnement de toute la suite de tests.
if "pytest" not in sys.modules:
    os.environ["OMP_NUM_THREADS"] = "1"
