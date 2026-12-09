"""
Genere les figures du support de soutenance finale (document 315) dans docs/livrables/figures/.

Utilisation, depuis la racine du depot :

    python scripts/generer_figures_livrables.py

Principe : chaque figure est tracee UNIQUEMENT a partir de fichiers versionnes (docs/resultats/...).
Aucun modele n'est charge, aucun artefact non versionne n'est lu. Le script est rejouable et deterministe : deux
executions de suite ecrivent des PNG identiques octet pour octet (graine fixe, police fournie avec matplotlib, aucune
date ni version ecrite dans les fichiers).

Les six figures :
    fig_a_score_nasa_references.png  RMSE et score NASA de FD001 face a deux references (la moyenne, le hasard)
    fig_b_rmse_incertitude.png       RMSE de test par sous-jeu et par modele, intervalle bootstrap a 95 %
    fig_c_robustesse_troncature.png  RMSE selon le nombre de cycles retires en debut d'historique
    fig_d_couverture_intervalle.png  couverture de l'intervalle selon la vraie RUL du moteur
    fig_e_latence_p95.png            latence p95 par modele face a l'objectif de 200 ms
    fig_f_suivi_tardif_sans_origine.png  ecart de RMSE a moteurs constants selon les cycles retires : modele sans origine et modeles actuels

La reference « au hasard » n'est pas inventee ici : elle reprend la baseline « Aleatoire uniforme » de
src/evaluation_sous_jeu.py (fonction entrainer_baselines) : un tirage uniforme entre 0 et PLAFOND_RUL par moteur, graine
GRAINE_BASELINES, predictions negatives ramenees a 0, puis les fonctions de src/evaluation.py.
"""

import csv
import glob
import json
import os
import sys
import textwrap

import matplotlib

matplotlib.use("Agg")  # trace dans un fichier, sans fenetre : indispensable en ligne de commande
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# racine du depot = dossier parent de scripts/ ; ajoutee au chemin d'import pour "import src..."
DOSSIER_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
RACINE_DEPOT = os.path.dirname(DOSSIER_SCRIPTS)
if RACINE_DEPOT not in sys.path:
    sys.path.insert(0, RACINE_DEPOT)

from src.evaluation import rmse, score_nasa  # noqa: E402  (memes fonctions que le reste du depot)
from src.evaluation_sous_jeu import GRAINE_BASELINES, PLAFOND_RUL  # noqa: E402

DOSSIER_RESULTATS = os.path.join(RACINE_DEPOT, "docs", "resultats")
DOSSIER_FIGURES = os.path.join(RACINE_DEPOT, "docs", "livrables", "figures")

SOUS_JEUX = ["FD001", "FD002", "FD003", "FD004"]
DPI = 200

# taille des textes : lisibles une fois la figure projetee sur une diapositive
TAILLE_TEXTE = 11
TAILLE_SOURCE = 7.5

# un style par modele : marqueur et teinte differents, pour rester lisible en noir et blanc
STYLES_MODELES = {
    "random_forest": {"marqueur": "s", "couleur": "#8c8c8c"},
    "xgboost_phase3": {"marqueur": "o", "couleur": "#1b4f8a"},
    "lightgbm": {"marqueur": "^", "couleur": "#4f9a6a"},
    "lstm": {"marqueur": "D", "couleur": "#b3402a"},
    "lstm_1_reseau": {"marqueur": "v", "couleur": "#d98b3a"},
    "cnn1d": {"marqueur": "P", "couleur": "#6b4c9a"},
    "reference_naive": {"marqueur": "x", "couleur": "#555555"},
    "xgboost_sans_origine": {"marqueur": "*", "couleur": "#0f7b6c"},
}


def preparer_style():
    """Regle la police et les traits de matplotlib : peu d'encre, texte assez grand, rendu identique a chaque execution."""
    plt.rcParams["font.family"] = "DejaVu Sans"  # police livree avec matplotlib : meme rendu sur toute machine
    plt.rcParams["font.size"] = TAILLE_TEXTE
    plt.rcParams["axes.spines.top"] = False  # pas de cadre en haut ni a droite : moins d'encre
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.grid"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"


def lire_json(chemin):
    """Lit un fichier JSON et retourne son contenu (dictionnaire)."""
    with open(chemin, encoding="utf-8") as fichier:
        return json.load(fichier)


def lire_csv(chemin):
    """Lit un fichier CSV et retourne la liste de ses lignes, chaque ligne etant un dictionnaire colonne -> texte."""
    lignes = []
    with open(chemin, encoding="utf-8", newline="") as fichier:
        lecteur = csv.DictReader(fichier)
        for ligne in lecteur:
            lignes.append(ligne)
    return lignes


def enregistrer(figure, nom, source, haut=0.93, taille_source=TAILLE_SOURCE):
    """Ecrit la source en petit sous la figure, ajuste les marges, puis enregistre le PNG ; retourne le chemin ecrit.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        La figure a enregistrer.
    nom : str
        Nom du fichier PNG, sans dossier.
    source : str
        Phrase de source (fichiers versionnes et conditions), coupee ici en lignes de la largeur de la figure.
    haut : float, optionnel
        Fraction de la hauteur laissee au contenu : le titre de la figure se place au-dessus.
    taille_source : float, optionnel
        Taille de la police de la source (plus grande pour les figures reduites a demi-page).
    """
    largeur_pouces, hauteur_pouces = figure.get_size_inches()
    # nombre de caracteres par ligne : environ 15 par pouce a la taille de la source
    # nombre de caracteres par ligne et hauteur d'une ligne : proportionnels a la taille de la police
    facteur = taille_source / TAILLE_SOURCE
    lignes_source = textwrap.wrap(source, width=int(largeur_pouces * 15.5 / facteur))
    figure.text(0.01, 0.006, "\n".join(lignes_source), ha="left", va="bottom", fontsize=taille_source, color="#333333")
    # marge basse : hauteur du texte de source (0,135 pouce par ligne a 7,5 pt) plus un petit espace
    bas = (len(lignes_source) * 0.135 * facteur + 0.12) / hauteur_pouces
    figure.tight_layout(rect=(0, bas, 1, haut))
    os.makedirs(DOSSIER_FIGURES, exist_ok=True)
    chemin = os.path.join(DOSSIER_FIGURES, nom)
    # metadata Software=None : sans cela matplotlib ecrit sa version dans le PNG (le fichier changerait avec la version)
    figure.savefig(chemin, dpi=DPI, metadata={"Software": None})
    plt.close(figure)
    return chemin


def reference_hasard(rul_vraie):
    """Retourne (RMSE, score NASA) d'une prediction au hasard, selon la baseline « Aleatoire uniforme » du depot.

    Meme tirage que `entrainer_baselines` (src/evaluation_sous_jeu.py) pour le test : generateur numpy de graine
    GRAINE_BASELINES, un tirage uniforme entre 0 et PLAFOND_RUL par moteur, predictions negatives ramenees a 0.
    """
    nombre = len(rul_vraie)
    generateur = np.random.default_rng(GRAINE_BASELINES)
    tirages = generateur.uniform(0, PLAFOND_RUL, size=nombre)
    predictions = np.clip(tirages, a_min=0, a_max=None)
    return rmse(rul_vraie, predictions), score_nasa(rul_vraie, predictions)


# ---------------------------------------------------------------------------------------------------
# (a) RMSE et score NASA de FD001 face aux deux references
# ---------------------------------------------------------------------------------------------------

def figure_a(incertitude):
    """Trace le RMSE et le score NASA (echelle logarithmique) de FD001 pour les modeles et deux references."""
    resultats = incertitude["resultats"]["FD001"]

    # la vraie RUL du test vient des donnees brutes par moteur (colonne rul_vraie, deja triee par moteur) :
    # le script ne lit aucun fichier du test lui-meme, il reutilise ce que le depot a deja ecrit
    lignes_brutes = lire_csv(os.path.join(DOSSIER_RESULTATS, "incertitude", "incertitude_FD001_brut.csv"))
    vraies_naive = []
    predites_naive = []
    for ligne in lignes_brutes:
        if ligne["modele"] == "reference_naive":
            vraies_naive.append(float(ligne["rul_vraie"]))
            predites_naive.append(float(ligne["rul_predite"]))
    rul_vraie = np.array(vraies_naive)
    # controle : la reference « moyenne » du JSON se retrouve avec les fonctions du depot sur les donnees brutes
    score_recalcule = score_nasa(vraies_naive, predites_naive)
    score_publie = resultats["reference_naive"]["metriques"]["score_nasa"]["valeur"]
    assert abs(score_recalcule - score_publie) < 1e-6 * score_publie, "score de la reference naive different du JSON"

    rmse_hasard, score_hasard = reference_hasard(rul_vraie)

    # lignes du graphique, de bas en haut : le hasard et la constante en tete, puis les modeles
    lignes_graphique = []
    lignes_graphique.append({"nom": "Au hasard (0 à 125)", "rmse": rmse_hasard, "score": score_hasard, "reference": True})
    lignes_graphique.append({
        "nom": "Constante (moyenne)",
        "rmse": resultats["reference_naive"]["metriques"]["rmse"]["valeur"],
        "score": score_publie,
        "reference": True,
    })
    for cle in ["random_forest", "xgboost_phase3", "lightgbm", "lstm_1_reseau", "cnn1d", "lstm"]:
        lignes_graphique.append({
            "nom": resultats[cle]["nom_affiche"],
            "rmse": resultats[cle]["metriques"]["rmse"]["valeur"],
            "score": resultats[cle]["metriques"]["score_nasa"]["valeur"],
            "reference": False,
        })

    figure, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    positions = list(range(len(lignes_graphique)))
    positions.reverse()  # la premiere ligne en haut

    for indice_axe, cle_valeur in enumerate(["rmse", "score"]):
        axe = axes[indice_axe]
        for indice, ligne in enumerate(lignes_graphique):
            if ligne["reference"]:
                couleur = "#cfcfcf"
                hachure = "//"
            else:
                couleur = "#1b4f8a"
                hachure = None
            axe.barh(positions[indice], ligne[cle_valeur], color=couleur, hatch=hachure, edgecolor="#333333", linewidth=0.6)
            valeur = ligne[cle_valeur]
            if cle_valeur == "rmse":
                texte = f"{valeur:.1f}".replace(".", ",")
            else:
                texte = f"{valeur:,.0f}".replace(",", " ")
            # position du texte : a droite de la barre (decalage multiplicatif en echelle log, additif sinon)
            if cle_valeur == "score":
                abscisse_texte = valeur * 1.06
            else:
                abscisse_texte = valeur + 1.0
            axe.text(abscisse_texte, positions[indice], texte, va="center", ha="left", fontsize=10)
        if cle_valeur == "score":
            axe.set_xscale("log")
            axe.set_xlim(50, 1_500_000)
            axe.set_xlabel("Score NASA (échelle log ; plus petit = mieux)")
        else:
            axe.set_xlim(0, 75)
            axe.set_xlabel("RMSE (cycles ; plus petit = mieux)")
    axes[0].set_yticks(positions)
    etiquettes_lignes = []
    for ligne in lignes_graphique:
        etiquettes_lignes.append(ligne["nom"])
    axes[0].set_yticklabels(etiquettes_lignes)
    axes[0].set_title("RMSE", fontsize=TAILLE_TEXTE, loc="left")
    axes[1].set_title("Score NASA", fontsize=TAILLE_TEXTE, loc="left")
    figure.suptitle("FD001, test officiel (100 moteurs) : les modèles face au hasard et à la constante", fontsize=12, x=0.01, ha="left")

    source = ("Source : docs/resultats/incertitude/incertitude.json (modèles et constante, commit " + incertitude["commit"] + ") ; hasard : un tirage uniforme "
              "entre 0 et 125 par moteur, graine 42,\nbaseline « Aléatoire uniforme » de src/evaluation_sous_jeu.py, calculée sur la vraie RUL "
              "(colonne rul_vraie de incertitude_FD001_brut.csv). Le hasard est un seul tirage, sans intervalle. XGBoost : valeur de la machine de mesure (ADR-0011).")
    return enregistrer(figure, "fig_a_score_nasa_references.png", source, haut=0.95)


# ---------------------------------------------------------------------------------------------------
# (b) RMSE de test par sous-jeu et par modele, avec l'intervalle bootstrap a 95 %
# ---------------------------------------------------------------------------------------------------

def figure_b(incertitude):
    """Trace, pour chaque sous-jeu, le RMSE de test de chaque modele avec son intervalle bootstrap a 95 %."""
    modeles = ["random_forest", "xgboost_phase3", "lightgbm", "lstm_1_reseau", "cnn1d", "lstm"]
    figure, axe = plt.subplots(figsize=(10, 4.3))
    nombre = len(modeles)
    pas = 0.12  # ecart horizontal entre deux modeles d'un meme sous-jeu
    for indice_modele, cle in enumerate(modeles):
        style = STYLES_MODELES[cle]
        abscisses = []
        valeurs = []
        erreurs_basses = []
        erreurs_hautes = []
        for indice_sj, sous_jeu in enumerate(SOUS_JEUX):
            metrique = incertitude["resultats"][sous_jeu][cle]["metriques"]["rmse"]
            abscisses.append(indice_sj + (indice_modele - (nombre - 1) / 2) * pas)
            valeurs.append(metrique["valeur"])
            erreurs_basses.append(metrique["valeur"] - metrique["bas"])
            erreurs_hautes.append(metrique["haut"] - metrique["valeur"])
        nom = incertitude["resultats"]["FD001"][cle]["nom_affiche"]
        axe.errorbar(abscisses, valeurs, yerr=[erreurs_basses, erreurs_hautes], fmt=style["marqueur"], color=style["couleur"],
                     markersize=6, capsize=2.5, elinewidth=1.2, label=nom)
    axe.set_xticks(range(len(SOUS_JEUX)))
    axe.set_xticklabels(SOUS_JEUX)
    axe.set_xlim(-0.5, len(SOUS_JEUX) - 0.5)
    axe.set_ylim(0, 40)
    axe.set_xlabel("Sous-jeu du test officiel C-MAPSS")
    axe.set_ylabel("RMSE de test (cycles)")
    axe.legend(ncol=3, fontsize=9.5, frameon=False, loc="upper left")
    # bornes du RMSE de la reference constante (non tracee), lues dans les donnees
    plus_petit = None
    plus_grand = None
    for sous_jeu in SOUS_JEUX:
        valeur_reference = incertitude["resultats"][sous_jeu]["reference_naive"]["metriques"]["rmse"]["valeur"]
        if plus_petit is None or valeur_reference < plus_petit:
            plus_petit = valeur_reference
        if plus_grand is None or valeur_reference > plus_grand:
            plus_grand = valeur_reference
    texte_reference = f"{plus_petit:.1f} à {plus_grand:.1f}".replace(".", ",")
    figure.suptitle("RMSE de test par sous-jeu et par modèle, avec l'intervalle à 95 % (bootstrap sur les moteurs)",
                    fontsize=12, x=0.01, ha="left")
    source = (f"Source : docs/resultats/incertitude/incertitude.json (commit {incertitude['commit']}, {incertitude['nb_tirages']} tirages, graine "
              f"{incertitude['graine']}), jeu de test officiel, mesuré une fois.\nRéférence constante (RMSE de {texte_reference}) non tracée. "
              "Les intervalles se recouvrent ; les écarts appariés (ensemble LSTM contre XGBoost) sont dans docs/resultats/incertitude/README.md.")
    return enregistrer(figure, "fig_b_rmse_incertitude.png", source, haut=0.95)


# ---------------------------------------------------------------------------------------------------
# (c) RMSE selon le nombre de cycles retires en debut d'historique
# ---------------------------------------------------------------------------------------------------

def figure_c(robustesse):
    """Trace le RMSE de l'ensemble LSTM et d'XGBoost selon le nombre K de cycles retires au debut de l'historique."""
    troncatures = robustesse["troncatures"]
    lignes = robustesse["resume"]
    # un panneau par sous-jeu, 2 x 2 : la figure est prevue pour la moitie d'une diapositive
    figure, axes = plt.subplots(2, 2, figsize=(6.4, 5.3), sharey=True, sharex=True)
    for indice_axe, sous_jeu in enumerate(SOUS_JEUX):
        axe = axes[indice_axe // 2][indice_axe % 2]
        effectifs = {}
        for cle in ["lstm", "xgboost_phase3"]:
            style = STYLES_MODELES[cle]
            abscisses = [0]
            mesures = []
            references = []
            # K = 0 : aucun cycle retire, tous les moteurs (scenario « reference »)
            for ligne in lignes:
                if ligne["sous_jeu"] == sous_jeu and ligne["modele"] == cle and ligne["famille"] == "reference":
                    mesures.append(ligne["rmse"])
                    references.append(ligne["rmse_reference_memes_moteurs"])
                    effectifs[0] = ligne["nb_moteurs_mesures"]
            for k in troncatures:
                for ligne in lignes:
                    if ligne["sous_jeu"] == sous_jeu and ligne["modele"] == cle and ligne["scenario"] == "troncature_K" + str(k):
                        abscisses.append(k)
                        mesures.append(ligne["rmse"])
                        references.append(ligne["rmse_reference_memes_moteurs"])
                        effectifs[k] = ligne["nb_moteurs_mesures"]
            axe.plot(abscisses, mesures, marker=style["marqueur"], color=style["couleur"], markersize=5, linewidth=1.6)
            axe.plot(abscisses, references, color=style["couleur"], linewidth=1.0, linestyle=":")
        # titre du panneau : sous-jeu et effectif des moteurs mesures, de K = 0 a K = 100
        axe.set_title(sous_jeu + " (n = " + str(effectifs[0]) + " à " + str(effectifs[max(troncatures)]) + ")", fontsize=11, loc="left")
        axe.set_xticks([0] + list(troncatures))
        axe.set_ylim(0, 36)
        axe.set_xlim(-8, max(troncatures) + 8)
        if indice_axe >= 2:
            axe.set_xlabel("Cycles retirés au début (K)", fontsize=11)
        if indice_axe % 2 == 0:
            axe.set_ylabel("RMSE (cycles)", fontsize=11)
    # legende commune, construite a la main : une ligne par modele, plus le pointille generique
    poignees = []
    poignees.append(plt.Line2D([], [], color=STYLES_MODELES["lstm"]["couleur"], marker=STYLES_MODELES["lstm"]["marqueur"], linewidth=1.6, label="Ensemble LSTM (5 réseaux)"))
    poignees.append(plt.Line2D([], [], color=STYLES_MODELES["xgboost_phase3"]["couleur"], marker=STYLES_MODELES["xgboost_phase3"]["marqueur"], linewidth=1.6, label="XGBoost"))
    poignees.append(plt.Line2D([], [], color="#555555", linestyle=":", linewidth=1.2, label="pointillé : mêmes moteurs, sans retrait"))
    figure.legend(handles=poignees, loc="upper center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.945), columnspacing=1.0, handlelength=1.6)
    figure.suptitle("Suivi commencé en retard : le RMSE monte", fontsize=12.5, x=0.01, ha="left")
    source = (f"Source : docs/resultats/robustesse/robustesse.json (commit {robustesse['commit']}), jeu de test officiel, mesuré une fois, rien choisi d'après. "
              "n = moteurs encore mesurés (au moins 30 cycles restants) : la référence en pointillé bouge avec K parce que les moteurs changent.")
    return enregistrer(figure, "fig_c_robustesse_troncature.png", source, haut=0.89, taille_source=9)


# ---------------------------------------------------------------------------------------------------
# (d) Couverture de l'intervalle selon la vraie RUL du moteur
# ---------------------------------------------------------------------------------------------------

def figure_d():
    """Trace la couverture de l'intervalle sur le test, separee entre vraie RUL <= 125 et vraie RUL > 125."""
    par_sous_jeu = {}
    for sous_jeu in SOUS_JEUX:
        par_sous_jeu[sous_jeu] = lire_json(os.path.join(DOSSIER_RESULTATS, "intervalles", "intervalles_" + sous_jeu + ".json"))
    commit_mesure = par_sous_jeu["FD001"]["commit"][:7]

    modeles = [("random_forest", "Random Forest"), ("xgboost_phase3", "XGBoost"), ("lightgbm", "LightGBM"),
               ("lstm", "Enveloppe des 5 LSTM")]
    strates = [("au_plus_plafond", "Vraie RUL ≤ 125"), ("au_dessus_plafond", "Vraie RUL > 125")]
    # deux panneaux l'un sous l'autre : la figure est prevue pour la moitie d'une diapositive
    figure, axes = plt.subplots(2, 1, figsize=(6.4, 5.3), sharex=True)
    largeur = 0.2
    for indice_axe, (cle_strate, titre_strate) in enumerate(strates):
        axe = axes[indice_axe]
        for indice_modele, (cle_modele, nom_modele) in enumerate(modeles):
            style = STYLES_MODELES[cle_modele]
            positions = []
            hauteurs = []
            for indice_sj, sous_jeu in enumerate(SOUS_JEUX):
                contenu = par_sous_jeu[sous_jeu]
                if cle_modele == "lstm":
                    strate = contenu["lstm"]["couverture_par_strate"][cle_strate]
                else:
                    strate = contenu["modeles"][cle_modele]["couverture_par_strate"][cle_strate]
                positions.append(indice_sj + (indice_modele - 1.5) * largeur)
                hauteurs.append(100.0 * strate["couverture"])
            # l'enveloppe LSTM est hachuree : elle n'a pas le meme sens qu'un intervalle d'arbres
            if cle_modele == "lstm":
                hachure = "//"
                bord = "#222222"
            else:
                hachure = None
                bord = "white"
            axe.bar(positions, hauteurs, width=largeur * 0.92, color=style["couleur"], hatch=hachure,
                    edgecolor=bord, linewidth=0.6, label=nom_modele)
        axe.axhline(90, color="#222222", linestyle="--", linewidth=1.0)
        axe.set_title(titre_strate, fontsize=11, loc="left")
        axe.set_ylim(0, 105)
        axe.set_ylabel("Couverts (%)", fontsize=11)
    # effectif de chaque strate sous les etiquettes de sous-jeu (les deux strates ont des effectifs differents)
    etiquettes = []
    for sous_jeu in SOUS_JEUX:
        effectifs = []
        for cle_strate, _ in strates:
            effectifs.append(str(par_sous_jeu[sous_jeu]["modeles"]["xgboost_phase3"]["couverture_par_strate"][cle_strate]["nb"]))
        etiquettes.append(sous_jeu + "\nn = " + " / ".join(effectifs))
    axes[1].set_xticks(range(len(SOUS_JEUX)))
    axes[1].set_xticklabels(etiquettes, fontsize=10)
    axes[0].text(3.5, 91.5, "90 % visé", ha="right", va="bottom", fontsize=10)
    axes[1].legend(loc="upper right", bbox_to_anchor=(1.0, 0.8), fontsize=9, frameon=False, ncol=2)

    # bornes lues dans les donnees (arbres seulement : le niveau de 90 % ne vaut que pour eux), pour le titre
    couvertures = {"au_plus_plafond": [], "au_dessus_plafond": []}
    for sous_jeu in SOUS_JEUX:
        for cle_modele in ["random_forest", "xgboost_phase3", "lightgbm"]:
            for cle_strate in couvertures:
                couvertures[cle_strate].append(100.0 * par_sous_jeu[sous_jeu]["modeles"][cle_modele]["couverture_par_strate"][cle_strate]["couverture"])
    titre = (f"Arbres : {min(couvertures['au_plus_plafond']):.0f} à {max(couvertures['au_plus_plafond']):.0f} % couverts sous 125, "
             f"{min(couvertures['au_dessus_plafond']):.0f} à {max(couvertures['au_dessus_plafond']):.0f} % au-dessus")
    figure.suptitle(titre, fontsize=12.5, x=0.01, ha="left")
    source = (f"Source : docs/resultats/intervalles/intervalles_FD00X.json (commit {commit_mesure}), jeu de test officiel, mesuré une fois, rien réglé d'après. "
              "n = moteurs de chaque strate (vraie RUL ≤ 125 / > 125). Le niveau de 90 % ne vaut que pour les arbres ; "
              "l'enveloppe des 5 LSTM ne mesure que l'effet de la graine, sans niveau visé.")
    return enregistrer(figure, "fig_d_couverture_intervalle.png", source, haut=0.94, taille_source=9)


# ---------------------------------------------------------------------------------------------------
# (e) Latence p95 par modele face a l'objectif de 200 ms
# ---------------------------------------------------------------------------------------------------

def dernier_fichier_mesures():
    """Retourne le chemin du fichier de mesures de latence le plus recent (nom trie : performances_AAAA-MM-JJ_HHMM.json)."""
    candidats = sorted(glob.glob(os.path.join(DOSSIER_RESULTATS, "mesures", "performances_*[0-9].json")))
    if len(candidats) == 0:
        raise FileNotFoundError("aucun fichier performances_*.json dans docs/resultats/mesures/")
    return candidats[-1]


def figure_e():
    """Trace le p95 de latence de chaque modele (un point par sous-jeu) face a l'objectif de 200 ms."""
    chemin = dernier_fichier_mesures()
    mesures = lire_json(chemin)
    objectif = mesures["objectif"]["valeur_ms"]
    modeles = [("reference_naive", "Référence naïve"), ("random_forest", "Random Forest"), ("xgboost_phase3", "XGBoost"),
               ("lightgbm", "LightGBM"), ("lstm_1_reseau", "LSTM (1 réseau)"), ("lstm", "LSTM (5 réseaux)"), ("cnn1d", "CNN 1D")]
    marqueurs = {"FD001": "o", "FD002": "s", "FD003": "^", "FD004": "D"}
    teintes = {"FD001": "#1b4f8a", "FD002": "#b3402a", "FD003": "#4f9a6a", "FD004": "#6b4c9a"}

    figure, axe = plt.subplots(figsize=(7.4, 3.3))
    pire = {"valeur": -1.0, "modele": "", "sous_jeu": "", "ordonnee": 0}
    for indice_modele, (cle, nom) in enumerate(modeles):
        ordonnee = len(modeles) - 1 - indice_modele
        for sous_jeu in SOUS_JEUX:
            p95 = mesures["sous_jeux"][sous_jeu]["modeles"][cle]["p95_ms"]
            # une seule entree de legende par sous-jeu : on l'attache aux points du premier modele
            etiquette = None
            if indice_modele == 0:
                etiquette = sous_jeu
            axe.plot(p95, ordonnee, marker=marqueurs[sous_jeu], color=teintes[sous_jeu], markersize=6, linestyle="none",
                     label=etiquette)
            if p95 > pire["valeur"]:
                pire = {"valeur": p95, "modele": nom, "sous_jeu": sous_jeu, "ordonnee": ordonnee}
    axe.axvline(objectif, color="#222222", linestyle="--", linewidth=1.2)
    axe.text(objectif - 3, len(modeles) - 0.6, f"objectif : {objectif:.0f} ms".replace(".", ","), ha="right", va="bottom", fontsize=10)
    axe.annotate(f"pire p95 : {pire['valeur']:.1f} ms".replace(".", ",") + f" ({pire['modele']}, {pire['sous_jeu']})",
                 xy=(pire["valeur"], pire["ordonnee"]), xytext=(pire["valeur"] + 25, pire["ordonnee"] + 0.9), fontsize=9.5, va="center",
                 arrowprops={"arrowstyle": "-", "color": "#333333", "linewidth": 0.8})
    axe.set_yticks(range(len(modeles)))
    noms_de_bas_en_haut = []
    for cle, nom in reversed(modeles):
        noms_de_bas_en_haut.append(nom)
    axe.set_yticklabels(noms_de_bas_en_haut, fontsize=10)
    axe.set_xlim(0, 215)
    axe.set_ylim(-0.6, len(modeles) - 0.1)
    axe.set_xlabel("Latence p95 d'une prédiction, préparation incluse (ms, 1 cœur)", fontsize=10)
    # legende en bas a droite, a gauche de la ligne de l'objectif, pour ne pas la recouvrir
    axe.legend(loc="lower right", bbox_to_anchor=(0.9, 0.0), fontsize=9, frameon=False, title="Sous-jeu", title_fontsize=9)
    titre = f"Latence p95 : pire valeur {pire['valeur']:.1f} ms pour un objectif de {objectif:.0f} ms".replace(".", ",")
    figure.suptitle(titre, fontsize=11.5, x=0.01, ha="left")
    nom_fichier = os.path.basename(chemin)
    source = (f"Source : docs/resultats/mesures/{nom_fichier} (commit {mesures['conditions']['commit'][:7]}, "
              f"{mesures['protocole']['nb_repetitions']} séries de {mesures['protocole']['nb_appels_chauds']} appels par modèle et sous-jeu), "
              f"une seule machine ({mesures['conditions']['processeur']}). Objectif de 200 ms : commit 0bf69cd du 2026-11-04, "
              "écrit pour un autre geste, appliqué tel quel (docs/resultats/mesures/README.md).")
    return enregistrer(figure, "fig_e_latence_p95.png", source, haut=0.95)


# ---------------------------------------------------------------------------------------------------
# (f) Suivi tardif, a moteurs constants : modele sans origine contre modeles actuels
# ---------------------------------------------------------------------------------------------------

def figure_f(robustesse):
    """Trace l'ecart de RMSE a moteurs constants selon K (cycles retires) : XGBoost sans origine, XGBoost actuel, ensemble LSTM.

    Ecart = RMSE du modele quand on retire K cycles, moins son propre RMSE a K = 0 sur LES MEMES moteurs (colonne
    rmse_k0_memes_moteurs de test_resume.csv). A moteurs constants, un modele qui ne lit pas le debut de l'historique
    donne un ecart de 0 : c'est ce que la figure verifie. Les valeurs viennent du fichier de resultats, rien n'est recalcule
    sauf cette soustraction ; le nombre de moteurs mesures est controle contre docs/resultats/robustesse/robustesse.json.
    """
    lignes = lire_csv(os.path.join(DOSSIER_RESULTATS, "sans_origine", "test_resume.csv"))
    # commit et etat du code de la mesure, lus dans le fichier d'ensemble des resultats
    mesure = lire_json(os.path.join(DOSSIER_RESULTATS, "sans_origine", "sans_origine.json"))
    precision_commit = mesure["commit"]
    if mesure["modifications_locales"]:
        precision_commit = precision_commit + " et modifications locales non commitées"
    # (modele, famille, nom affiche, cle de style) des trois courbes
    courbes = [
        ("xgboost_sans_origine", "sans_origine", "XGBoost sans origine", "xgboost_sans_origine"),
        ("xgboost_phase3", "actuel", "XGBoost actuel", "xgboost_phase3"),
        ("lstm", "actuel", "Ensemble LSTM actuel", "lstm"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(6.4, 5.3), sharey=True, sharex=True)
    plus_grand = {}  # plus grand ecart absolu par courbe, tous sous-jeux : sert au titre
    for indice_axe, sous_jeu in enumerate(SOUS_JEUX):
        axe = axes[indice_axe // 2][indice_axe % 2]
        effectifs = {}
        for modele, famille, nom, cle_style in courbes:
            style = STYLES_MODELES[cle_style]
            abscisses = []
            ecarts = []
            for ligne in lignes:
                if ligne["sous_jeu"] == sous_jeu and ligne["modele"] == modele and ligne["famille"] == famille:
                    k = int(ligne["k"])
                    ecart = float(ligne["rmse"]) - float(ligne["rmse_k0_memes_moteurs"])
                    abscisses.append(k)
                    ecarts.append(ecart)
                    effectifs[k] = int(ligne["n"])
                    if abs(ecart) > plus_grand.get(nom, 0.0):
                        plus_grand[nom] = abs(ecart)
            # tri par K : le fichier est deja ordonne, mais le trace ne doit pas en dependre
            ordre = np.argsort(abscisses)
            abscisses_triees = []
            ecarts_tries = []
            for position in ordre:
                abscisses_triees.append(abscisses[position])
                ecarts_tries.append(ecarts[position])
            # marqueur plus gros pour le modele sans origine, pour le distinguer des modeles actuels
            taille_marqueur = 5
            if cle_style == "xgboost_sans_origine":
                taille_marqueur = 7
            axe.plot(abscisses_triees, ecarts_tries, marker=style["marqueur"], color=style["couleur"],
                     markersize=taille_marqueur, linewidth=1.6)
        # controle : meme nombre de moteurs que le fichier de robustesse (memes moteurs pour chaque K)
        for ligne in robustesse["resume"]:
            if ligne["sous_jeu"] == sous_jeu and ligne["modele"] == "lstm" and ligne["scenario"].startswith("troncature_K"):
                k_robustesse = int(ligne["scenario"].replace("troncature_K", ""))
                assert effectifs[k_robustesse] == ligne["nb_moteurs_mesures"], "effectif different de robustesse.json"
        axe.axhline(0, color="#222222", linewidth=0.8)
        axe.set_title(sous_jeu + " (n = " + str(effectifs[0]) + " à " + str(effectifs[100]) + ")", fontsize=11, loc="left")
        axe.set_xticks([0, 10, 25, 50, 100])
        axe.set_xlim(-8, 108)
        if indice_axe >= 2:
            axe.set_xlabel("Cycles retirés au début (K)", fontsize=11)
        if indice_axe % 2 == 0:
            axe.set_ylabel("Écart (cycles)", fontsize=11)
    poignees = []
    for modele, famille, nom, cle_style in courbes:
        style = STYLES_MODELES[cle_style]
        poignees.append(plt.Line2D([], [], color=style["couleur"], marker=style["marqueur"], linewidth=1.6, label=nom))
    figure.legend(handles=poignees, loc="upper center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.875),
                  columnspacing=1.0, handlelength=1.6)
    titre = ("Écart de RMSE à moteurs constants quand le suivi commence en retard :\n"
             + "au plus " + f"{plus_grand['XGBoost sans origine']:.2f}".replace(".", ",") + " sans origine, jusqu'à "
             + f"{plus_grand['Ensemble LSTM actuel']:.1f}".replace(".", ",") + " pour l'ensemble LSTM")
    figure.suptitle(titre, fontsize=11.5, x=0.01, ha="left")
    source = ("Source : docs/resultats/sans_origine/test_resume.csv (commit " + precision_commit + "), jeu de test officiel, mesuré une fois, rien choisi d'après. "
              "Écart = RMSE après retrait de K cycles moins le RMSE du même modèle à K = 0 sur les mêmes moteurs ; "
              "n = moteurs encore mesurés (au moins 30 cycles restants).")
    return enregistrer(figure, "fig_f_suivi_tardif_sans_origine.png", source, haut=0.90, taille_source=9)


def principal():
    """Point d'entree : trace les six figures et affiche les fichiers ecrits."""
    preparer_style()
    incertitude = lire_json(os.path.join(DOSSIER_RESULTATS, "incertitude", "incertitude.json"))
    robustesse = lire_json(os.path.join(DOSSIER_RESULTATS, "robustesse", "robustesse.json"))
    chemins = []
    chemins.append(figure_a(incertitude))
    chemins.append(figure_b(incertitude))
    chemins.append(figure_c(robustesse))
    chemins.append(figure_d())
    chemins.append(figure_e())
    chemins.append(figure_f(robustesse))
    for chemin in chemins:
        print("écrit :", os.path.relpath(chemin, RACINE_DEPOT))
    return 0


if __name__ == "__main__":
    sys.exit(principal())
