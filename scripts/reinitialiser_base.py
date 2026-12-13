"""
Remise à zéro de la base SQLite d'Aero Predict (src/base_donnees.py) : à lancer à la main, jamais automatiquement.

Le script affiche le chemin de la base et sa taille, puis le nombre de lignes de chaque table (seulement si la base
s'ouvre EN LECTURE SEULE : rien n'est ouvert en écriture avant la confirmation), demande une confirmation (taper « oui »),
supprime le fichier puis recrée le schéma vide. Une base qui n'existe pas encore est simplement créée vide.

Garde-fous :

- un fichier corrompu (illisible) se supprime quand même après confirmation : c'est le cas où l'on a le plus besoin de
  repartir de zéro ;
- un fichier SQLite VALIDE qui n'a pas la table ``moteur`` n'est pas la base d'Aero Predict (mauvais AERO_PREDICT_BASE ?) :
  il n'est pas supprimé sans l'option --forcer.

Le fichier est celui de la variable AERO_PREDICT_BASE, sinon sorties/base/aero_predict.sqlite3. N'exécutez pas ce script
pendant que l'API écrit : arrêtez le service d'abord (sinon son prochain appel avec « suivi » recréerait des lignes).

Usage :
    python scripts/reinitialiser_base.py                    # demande confirmation
    python scripts/reinitialiser_base.py --oui              # sans confirmation (scripts, essais)
    python scripts/reinitialiser_base.py --oui --forcer     # supprime aussi un fichier SQLite qui n'est pas la base d'Aero Predict
Codes de sortie : 0 si la base a été remise à zéro ; 1 si la confirmation est refusée, si le fichier n'est pas la base
d'Aero Predict (sans --forcer) ou si la suppression échoue (rien n'est supprimé dans les deux premiers cas).
"""

import argparse
import os
import sqlite3
import sys

DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE = os.path.dirname(DOSSIER_SCRIPTS)
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)  # pour "import src...", quel que soit le dossier de lancement

from src import base_donnees as bd  # noqa: E402  (après l'ajout de la racine du dépôt au chemin d'import)


def afficher(texte):
    """Écrit une ligne sur la sortie standard."""
    print(texte)


def decrire_base(diagnostic):
    """
    Affiche le chemin de la base, sa taille et, si elle s'ouvre en lecture seule, le nombre de lignes de chaque table.

    Parameters
    ----------
    diagnostic : str
        Le résultat de `src.base_donnees.diagnostiquer_fichier`.

    Returns
    -------
    None
    """
    chemin = bd.chemin_base()
    afficher("Base : " + chemin)
    if diagnostic == "absent":
        afficher("Le fichier n'existe pas encore : rien à supprimer.")
        return
    if os.path.isfile(chemin):
        afficher("Taille : " + str(os.path.getsize(chemin)) + " octets.")
    if diagnostic == "illisible":
        afficher("Le fichier est illisible (corrompu, ou ce n'est pas une base SQLite) : il sera supprimé après confirmation.")
        return
    if diagnostic == "autre_sqlite":
        afficher("C'est une base SQLite valide mais SANS la table « moteur » : ce n'est pas la base d'Aero Predict.")
        return
    if diagnostic == "base_aero":
        try:
            nombres = bd.compter_lecture_seule()
        except sqlite3.Error:  # tables manquantes ou verrou : on n'affiche pas de nombres, sans pour autant s'arrêter
            afficher("Contenu : illisible en lecture seule.")
            return
        afficher("Contenu : " + str(nombres["nb_moteurs"]) + " moteur(s), " + str(nombres["nb_lectures"]) + " lecture(s), "
                 + str(nombres["nb_predictions"]) + " prédiction(s), " + str(nombres["nb_alertes"]) + " alerte(s).")


def main(argv=None):
    """
    Point d'entrée : affiche la base, demande confirmation (sauf --oui), supprime le fichier et recrée le schéma vide.

    Parameters
    ----------
    argv : list, optional
        Les arguments (None : ceux de la ligne de commande).

    Returns
    -------
    int
        0 si la base a été remise à zéro, 1 sinon (confirmation refusée, fichier qui n'est pas la base, suppression impossible).
    """
    analyseur = argparse.ArgumentParser(description="Remet à zéro la base SQLite d'Aero Predict (supprime tout son contenu).")
    analyseur.add_argument("--oui", action="store_true", help="ne demande pas de confirmation")
    analyseur.add_argument("--forcer", action="store_true",
                           help="supprime aussi un fichier SQLite valide qui n'a pas la table « moteur » (autre base)")
    arguments = analyseur.parse_args(argv)

    diagnostic = bd.diagnostiquer_fichier()
    decrire_base(diagnostic)
    if diagnostic == "autre_sqlite" and not arguments.forcer:
        afficher("Refusé : ce fichier n'est pas la base d'Aero Predict. Vérifiez AERO_PREDICT_BASE, ou ajoutez --forcer pour le supprimer quand même.")
        return 1
    if not arguments.oui:
        try:
            reponse = input("Supprimer tout le contenu de cette base ? Tapez « oui » pour confirmer : ")
        except EOFError:  # entrée fermée (script sans terminal) : pas de confirmation possible, donc pas de suppression
            reponse = ""
        if reponse.strip().lower() != "oui":
            afficher("Annulé : rien n'a été supprimé.")
            return 1
    try:
        chemin = bd.reinitialiser()
    except (OSError, sqlite3.Error) as erreur:  # par exemple un dossier à la place du fichier, ou un disque en lecture seule
        afficher("ÉCHEC La remise à zéro a échoué : " + str(erreur))
        return 1
    afficher("Base remise à zéro (schéma vide recréé) : " + chemin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
