"""Construit les banques de moteurs « donneurs » à partir des jeux d'entraînement NASA C-MAPSS.

Chaque fichier FD00X_donneurs.npz contient, pour chaque moteur d'entraînement,
la trajectoire complète jusqu'à la panne : 3 réglages puis 21 capteurs, un
relevé par vol (même format que FD00X.npz). Aucune étiquette n'est stockée :
la durée de vie restante se déduit de la longueur de la trajectoire.

Le script écrit aussi rul_test.json : les durées de vie restantes publiées avec
les jeux de test (RUL_FD00X.txt), utilisées pour placer un moteur de démonstration
sur la trajectoire de son donneur. Ce fichier n'est jamais exposé par l'API.

Usage (depuis plateforme/) : python server/apmodel/construire_donneurs.py
"""
import json
from pathlib import Path

import numpy as np

# Les fichiers bruts NASA sont à la racine du dépôt, dans data/.
DATA = Path(__file__).resolve().parents[3] / "data"
SORTIE = Path(__file__).resolve().parent


def construire(ds):
    """Écrit la banque du sous-jeu FD00{ds}, un tableau par numéro de moteur."""
    brut = np.loadtxt(DATA / f"train_FD00{ds}.txt")
    moteurs = brut[:, 0].astype(int)
    banque = {str(u): brut[moteurs == u][:, 2:] for u in np.unique(moteurs)}
    np.savez_compressed(SORTIE / f"FD00{ds}_donneurs.npz", **banque)
    return len(banque)


def construire_rul():
    """Écrit rul_test.json : pour chaque sous-jeu, la RUL de chaque moteur de test."""
    ruls = {
        str(ds): np.loadtxt(DATA / f"RUL_FD00{ds}.txt").astype(int).tolist()
        for ds in range(1, 5)
    }
    (SORTIE / "rul_test.json").write_text(json.dumps(ruls, separators=(",", ":")))


if __name__ == "__main__":
    for jeu in range(1, 5):
        print(f"FD00{jeu} : {construire(jeu)} donneurs")
    construire_rul()
