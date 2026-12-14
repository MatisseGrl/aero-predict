"""Construit les banques de moteurs « donneurs » à partir des jeux d'entraînement NASA C-MAPSS.

Chaque fichier FD00X_donneurs.npz contient, pour chaque moteur d'entraînement,
la trajectoire complète jusqu'à la panne : 3 réglages puis 21 capteurs, un
relevé par vol (même format que FD00X.npz). Aucune étiquette n'est stockée :
la durée de vie restante se déduit de la longueur de la trajectoire.

Usage (depuis plateforme/) : python server/apmodel/construire_donneurs.py
"""
import json
import sys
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


def remontees():
    """Écrit donneurs_remontee.json : remontée de l'estimation de chaque donneur analysé seul.

    `ml.match_donor` et `ml.healthy_donor` écartent les donneurs qui remontent de plus de
    `ml._REMONTEE_MAX` vols, car ils feraient remonter la capacité d'un moteur sans raccord.
    """
    sys.path.insert(0, str(SORTIE.parents[1]))
    from server import ml

    mesures = {}
    for jeu in range(1, 5):
        unites, donnees, _ = ml._bank(jeu)
        mesures[str(jeu)] = {
            str(u): round(ml.rise(ml.analyze(jeu, d.tolist())["pred"]), 1)
            for u, d in zip(unites, donnees)
        }
    (SORTIE / "donneurs_remontee.json").write_text(json.dumps(mesures, indent=0))


if __name__ == "__main__":
    for jeu in range(1, 5):
        print(f"FD00{jeu} : {construire(jeu)} donneurs")
    remontees()
