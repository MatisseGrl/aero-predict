"""
Trace la decomposition d'UNE prediction de RUL par les valeurs de Shapley natives des arbres (figure statique).

La figure est une cascade : valeur de base (la RUL moyenne que le modele predit sans rien savoir du moteur), puis la
contribution de chaque capteur (bleu : allonge la RUL predite, ambre : la raccourcit), puis les autres capteurs
regroupes, puis la prediction du modele. Exemple chiffre : base 80,0 + 3,5 - 12,0 + ... = prediction 14,2 cycles.
Les contributions viennent de `src/explicabilite.py` (rien n'est recalcule ici) ; aucun modele n'est entraine : le
script lit `models/<SOUS_JEU>__<modele>.joblib`, ecrit par `python scripts/preparer_demo.py`.

Utilisation, depuis la racine du depot :

    python scripts/generer_figure_decomposition.py
    python scripts/generer_figure_decomposition.py --sous-jeu FD001 --modele lightgbm --moteur 34 --cycle 20
"""

import argparse
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")  # trace dans un fichier, sans fenetre
import matplotlib.pyplot as plt  # noqa: E402

# racine du depot = dossier parent de scripts/ ; ajoutee au chemin d'import pour "import src..."
RACINE_DEPOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src import explicabilite as ex  # noqa: E402  (importe xgboost et lightgbm avant torch)
from src import inference as inf  # noqa: E402
from app.figures import COULEUR_MESURES_RECUES, COULEUR_SABOTAGE, couleur_modele  # noqa: E402  (couleurs de la page)

TOLERANCE_ADDITIVITE = 1e-3  # cycles : meme tolerance que tests/test_explicabilite.py
COULEUR_BASE = "#9E9E9E"  # gris : la valeur de base n'est ni un gain ni une perte
DPI = 200  # meme resolution que scripts/generer_figures_livrables.py


def fr(valeur, signe=False):
    """
    Ecrit un nombre a la francaise, avec une decimale : virgule decimale, signe explicite si demande.

    Parameters
    ----------
    valeur : float
        Le nombre.
    signe : bool, optionnel
        Vrai : ecrit "+" devant un nombre positif.

    Returns
    -------
    str
        Par exemple "-12,4" ou "+3,2".
    """
    if signe:
        texte = f"{valeur:+.1f}"
    else:
        texte = f"{valeur:.1f}"
    return texte.replace(".", ",")


def lire_arguments():
    """
    Lit les arguments de la ligne de commande.

    Returns
    -------
    argparse.Namespace
        sous_jeu, modele, moteur, cycle (None : dernier cycle), nombre, sortie (None : nom par defaut).
    """
    lecteur = argparse.ArgumentParser(description="Figure de la decomposition d'une prediction (valeurs de Shapley).")
    lecteur.add_argument("--sous-jeu", default="FD001", help="FD001 a FD004 (defaut FD001)")
    lecteur.add_argument("--modele", default="xgboost_phase3", choices=ex.MODELES_EXPLICABLES)
    lecteur.add_argument("--moteur", type=int, default=34, help="moteur de test (defaut 34 : RUL finale de 7 cycles)")
    lecteur.add_argument("--cycle", type=int, default=None, help="cycle t (defaut : dernier cycle observe)")
    lecteur.add_argument("--nombre", type=int, default=8, help="capteurs montres avant 'autres' (defaut 8)")
    lecteur.add_argument("--sortie", default=None, help="chemin du PNG (defaut docs/figures/05_decomposition_...)")
    return lecteur.parse_args()


def tracer_cascade(lignes, titre, note, chemin):
    """
    Trace la cascade horizontale (de haut en bas) et l'enregistre en PNG.

    Parameters
    ----------
    lignes : list de tuple
        (libelle, debut, fin, couleur, texte) par barre, dans l'ordre d'affichage.
    titre : str
        Titre de la figure.
    note : str
        Note sous la figure (additivite et sources).
    chemin : str
        Chemin du PNG a ecrire.
    """
    figure, axe = plt.subplots(figsize=(10, 6.2))
    position = 0
    plus_grand = 0.0
    plus_petit = 0.0  # une sortie brute negative est possible : l'axe doit alors descendre sous 0
    for ligne in lignes:
        libelle, debut, fin, couleur, texte = ligne
        gauche = min(debut, fin)
        largeur = abs(fin - debut)
        axe.barh(position, largeur, left=gauche, color=couleur, height=0.6)
        # valeur ecrite juste a droite de la barre
        droite = max(debut, fin)
        axe.text(droite + 0.8, position, texte, va="center", ha="left", fontsize=9)
        if droite > plus_grand:
            plus_grand = droite
        if gauche < plus_petit:
            plus_petit = gauche
        position = position + 1
    axe.set_yticks(range(len(lignes)))
    etiquettes = []
    for ligne in lignes:
        etiquettes.append(ligne[0])
    axe.set_yticklabels(etiquettes, fontsize=8.5)
    axe.invert_yaxis()  # premiere ligne en haut
    axe.set_xlim(plus_petit, plus_grand * 1.18)  # marge a droite pour les valeurs ecrites
    axe.set_xlabel("RUL (cycles)")
    axe.grid(axis="x", alpha=0.3)
    # titre et note coupes en lignes : sinon ils depassent de la figure
    axe.set_title(textwrap.fill(titre, 62), fontsize=10)
    figure.tight_layout(rect=(0, 0.09, 1, 1))  # place libre en bas pour la note
    figure.text(0.01, 0.01, textwrap.fill(note, 175), ha="left", va="bottom", fontsize=7.5, color="#333333")
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    figure.savefig(chemin, dpi=DPI, metadata={"Software": None})
    plt.close(figure)


def main():
    """
    Charge le modele, decompose la prediction, verifie l'additivite, trace et imprime les chiffres.

    Returns
    -------
    int
        Code de sortie : 0 si tout va bien, 1 si le modele n'est pas disponible.
    """
    args = lire_arguments()
    # le modele doit deja exister : on n'entraine rien ici
    artefact = inf.chemin_artefact_arbres(args.sous_jeu, args.modele)
    if not os.path.exists(artefact):
        print(f"Modele absent : {artefact}\nLancer d'abord : python scripts/preparer_demo.py")
        return 1
    inference = inf.charger_modeles(args.sous_jeu, modeles=[args.modele], entrainer_si_absent=False, sauvegarder=False)

    # mesures du moteur et cycle demande (dernier cycle observe par defaut)
    moteur = inf.mesures_moteur_test(args.sous_jeu, args.moteur)
    mesures = moteur["mesures"]
    n = moteur["nb_cycles"]
    cycle = args.cycle
    if cycle is None:
        cycle = n
    decomposition = ex.decomposer_prediction(inference, args.modele, mesures, cycle)
    if not decomposition["disponible"]:
        print(decomposition["message"])  # modele classe indisponible par charger_modeles : pas de trace d'erreur
        return 1
    gardes, autres = ex.plus_fortes_contributions(decomposition["par_capteur"], args.nombre)

    # auto-verification : l'additivite des valeurs de Shapley, et la cascade qui retombe sur la prediction
    base = decomposition["base"]
    cumul = base
    for couple in gardes:
        cumul = cumul + couple[1]
    cumul = cumul + autres
    assert decomposition["ecart_additivite"] < TOLERANCE_ADDITIVITE, decomposition["ecart_additivite"]
    assert abs(cumul - decomposition["prediction_modele"]) < TOLERANCE_ADDITIVITE, cumul

    # barres de la cascade : (libelle, debut, fin, couleur, texte)
    lignes = [("valeur de base", 0.0, base, COULEUR_BASE, fr(base))]
    courant = base
    for couple in gardes:
        suivant = courant + couple[1]
        if couple[1] >= 0:
            couleur = COULEUR_MESURES_RECUES  # bleu : allonge la RUL predite
        else:
            couleur = COULEUR_SABOTAGE  # ambre : la raccourcit
        lignes.append((ex.libelle_groupe(couple[0]), courant, suivant, couleur, fr(couple[1], signe=True)))
        courant = suivant
    nb_autres = len(decomposition["par_capteur"]) - len(gardes)
    if autres >= 0:
        couleur = COULEUR_MESURES_RECUES
    else:
        couleur = COULEUR_SABOTAGE
    lignes.append((f"autres capteurs ({nb_autres})", courant, courant + autres, couleur, fr(autres, signe=True)))
    couleur_total = couleur_modele(args.modele)
    prediction = decomposition["prediction_modele"]
    lignes.append(("prédiction du modèle", 0.0, prediction, couleur_total, fr(prediction)))

    # titre : la vraie RUL au cycle t = RUL officielle de fin de vie + cycles restants jusqu'au dernier observe
    vraie = moteur["rul_finale"] + (n - cycle)
    titre = (f"{inf.nom_modele(args.modele)}, {args.sous_jeu}, moteur {args.moteur}, cycle {cycle} sur {n} : "
             f"RUL prédite {fr(decomposition['prediction_affichee'])} cycles, "
             f"RUL vraie {fr(vraie)} cycles (RUL officielle du jeu de test)")
    ecart = f"{decomposition['ecart_additivite']:.1e}".replace(".", ",")
    note = (f"valeur de base + somme des contributions = prédiction du modèle "
            f"(écart : {ecart} cycle). Sources : "
            f"models/{args.sous_jeu}__{args.modele}.joblib, mesures du moteur de test lues par "
            f"src.inference.mesures_moteur_test, scripts/generer_figure_decomposition.py.")
    chemin = args.sortie
    if chemin is None:
        chemin = os.path.join(RACINE_DEPOT, "docs", "figures", f"05_decomposition_{args.sous_jeu}_moteur{args.moteur}.png")
    tracer_cascade(lignes, titre, note, chemin)

    # chiffres sur la sortie standard
    print(f"valeur de base : {base:.4f}")
    for couple in gardes:
        print(f"  {ex.libelle_groupe(couple[0])} : {couple[1]:+.4f}")
    print(f"autres capteurs ({nb_autres}) : {autres:+.4f}")
    print(f"prediction du modele : {prediction:.4f}")
    print(f"prediction affichee : {decomposition['prediction_affichee']:.4f}")
    print(f"ecart d'additivite : {decomposition['ecart_additivite']:.2e}")
    print(f"figure : {chemin}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
