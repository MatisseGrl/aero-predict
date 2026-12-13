"""
Base de données SQLite d'Aero Predict : garder la trace de ce que l'API reçoit, prédit et alerte.

Modèle entité-relation validé par Benjamin le 2026-12-09 (exigence EX-21 : la base est conçue en entité-relation avant
d'écrire le SQL, règle 7 d'AGENTS.md).

Le modèle entité-relation, pour un débutant
-------------------------------------------
Une base relationnelle range l'information dans des TABLES. Chaque table décrit une ENTITÉ du monde réel (une chose
qu'on veut retrouver), chaque ligne est UNE occurrence de cette chose, et les RELATIONS disent comment les entités se
rattachent entre elles. Une relation se code par une CLÉ ÉTRANGÈRE : une colonne qui contient l'identifiant (la CLÉ
PRIMAIRE) d'une ligne d'une autre table. Le sigle « 0..N » est une CARDINALITÉ : « zéro à plusieurs ».

Cinq entités :

- MOTEUR : un moteur suivi (clé primaire ``id_moteur``). Il vient d'un sous-jeu (FD001 à FD004), d'une ORIGINE
  (``test_nasa`` : un moteur du jeu de test NASA ; ``fichier`` : un fichier envoyé par un utilisateur ; ``flux_simule`` :
  un rejeu simulé) et d'une REFERENCE courte (par exemple ``FD001-49``). Ces trois valeurs ensemble sont UNIQUES : le même
  moteur n'est jamais créé deux fois. ``premier_vol_connu`` dit si l'on connaît son premier vol (cycle 1) ;
  ``rul_vraie_finale`` n'est remplie que pour un moteur de test NASA (cette API ne la remplit jamais : elle ne lit pas
  le fichier de vérité du test).
- LECTURE : une ligne de mesures reçue (les 3 réglages et les 21 capteurs d'UN cycle d'UN moteur). Clé étrangère
  ``id_moteur``. Un cycle n'existe qu'une fois par moteur : ``UNIQUE (id_moteur, cycle)``.
- MODELE : un modèle de prédiction PRÉCIS (clé, mode, sous-jeu, et l'empreinte des fichiers de poids : si le fichier
  change, c'est un autre modèle) avec le commit du dépôt au moment où il a été enregistré.
- PREDICTION : la RUL qu'UN modèle a prédite pour UN moteur à UN cycle, avec son intervalle, sa fiabilité et son temps de
  calcul. Clés étrangères ``id_moteur`` et ``id_modele``. ``UNIQUE (id_moteur, id_modele, cycle)`` : recalculer le même
  cycle n'ajoute pas de ligne.
- ALERTE : l'alerte de maintenance déclenchée par une prédiction dont la RUL est inférieure ou égale au seuil. Clé
  étrangère ``id_prediction``, UNIQUE : une prédiction a 0 ou 1 alerte, jamais deux.

Cardinalités : un moteur a 0..N lectures et 0..N prédictions ; un modèle a 0..N prédictions ; une prédiction a 0..1
alerte. Pas de lecture sans moteur, pas de prédiction sans moteur ni modèle, pas d'alerte sans prédiction : les clés
étrangères sont ACTIVES (``PRAGMA foreign_keys = ON`` à chaque connexion, SQLite les ignore sinon) et la base refuse
une ligne orpheline.

Exemple : le moteur 49 de FD001 (origine ``flux_simule``, référence ``FD001-49``) a 303 lectures. Au cycle 303, le LSTM
prédit 20,5 cycles. Comme 20,5 ≤ 30 (le seuil), une ligne ALERTE est rattachée à cette ligne PREDICTION.

Décisions validées avec ce modèle :

- SQLite (module ``sqlite3`` de la bibliothèque standard, aucune dépendance ajoutée) ;
- on garde les lectures brutes ;
- aucune purge automatique : la remise à zéro est une commande explicite (``scripts/reinitialiser_base.py``) ;
- le contenu brut (lectures) n'est lisible que par le rôle supervision ; les prédictions restent visibles, comme dans les
  réponses de l'API ;
- en ligne sur Azure, la base vit dans le conteneur et est vidée à son redémarrage (``/sante`` le dit).

Emplacement : la variable ``AERO_PREDICT_BASE`` donne le fichier ; par défaut ``sorties/base/aero_predict.sqlite3``
(dossier non versionné, créé au besoin). Le schéma est créé à la première connexion. Une connexion est ouverte par
opération et fermée à la fin ; chaque écriture est une seule transaction explicite (tout ou rien).

Ajout technique au modèle validé : ``prediction.premier_cycle_utilise`` (premier cycle des lectures reçues par l'appel qui
a produit la prédiction). En mode « sans origine », la RUL dépend de la fenêtre reçue : sans ce nombre, on ne pourrait pas
recalculer une prédiction depuis la base avec exactement les mêmes mesures. Règle : la PREMIÈRE prédiction d'un
(moteur, modèle, cycle) n'est jamais remplacée ; si un appel ultérieur calcule autre chose, la réponse de l'API le dit.

Bornes : la base refuse d'écrire au-delà de ``AERO_PREDICT_BASE_TAILLE_MAX_MO`` Mo (200 par défaut) ou de
``AERO_PREDICT_BASE_MAX_MOTEURS`` moteurs (5000 par défaut) ; l'API renvoie alors quand même la prédiction.

Limites à connaître :

- en sous-jeu ``auto``, une même référence peut donner DEUX moteurs si la détection FD003/FD004 change d'un appel à
  l'autre : passer le sous-jeu explicite avec ``suivi`` ;
- les identifiants se suivent (1, 2, 3...) et ``/historique`` est en lecture ouverte : les références et les prédictions
  sont visibles de tous, ce qui est conforme à la décision prise (prédictions visibles ; seules les lectures brutes
  sont réservées à la supervision) ;
- ne mettre aucune donnée personnelle dans ``reference``.
"""

import datetime
import os
import pathlib
import sqlite3
import unicodedata

from src.config_modele import RACINE_DEPOT

# fichier de la base : valeur par défaut (sorties/ n'est pas versionné) et variable d'environnement qui la remplace
CHEMIN_BASE_DEFAUT = os.path.join(RACINE_DEPOT, "sorties", "base", "aero_predict.sqlite3")
VARIABLE_ENV_BASE = "AERO_PREDICT_BASE"

# valeurs permises pour l'origine d'un moteur et bornes de la référence
ORIGINES = ["test_nasa", "fichier", "flux_simule"]
LONGUEUR_REFERENCE_MAX = 80
SOUS_JEUX_CONNUS = ["FD001", "FD002", "FD003", "FD004"]

# colonnes d'une lecture (hors identifiants) : le cycle, les 3 réglages et les 21 capteurs, dans l'ordre des fichiers C-MAPSS
COLONNES_MESURES = ["op_setting_1", "op_setting_2", "op_setting_3"]
for _numero_capteur in range(1, 22):
    COLONNES_MESURES.append(f"sensor_{_numero_capteur}")

TOLERANCE_LECTURE = 1e-9  # deux valeurs qui diffèrent de moins que ça sont la même mesure
STATUT_GMAO = "transmise à la GMAO simulée"  # la GMAO est simulée : le fichier alertes_gmao.jsonl du serveur en tient lieu
DELAI_VERROU_S = 30  # attente maximale d'une autre écriture avant d'abandonner
TOLERANCE_PREDICTION = 1e-6  # deux RUL qui diffèrent de moins que ça (en cycles) sont la même prédiction

# bornes de la base (variables d'environnement lues à chaque écriture ; une valeur absurde revient au défaut)
VARIABLE_ENV_TAILLE_MAX_MO = "AERO_PREDICT_BASE_TAILLE_MAX_MO"
VARIABLE_ENV_MAX_MOTEURS = "AERO_PREDICT_BASE_MAX_MOTEURS"
TAILLE_MAX_MO_DEFAUT = 200
MAX_MOTEURS_DEFAUT = 5000
LIMITE_PAGE_DEFAUT = 200  # nombre de cycles renvoyés par page de /historique et de /supervision/lectures
LIMITE_PAGE_MAX = 500

# schéma SQL : une chaîne par table, assemblées plus bas ; la table des lectures est construite colonne par colonne.
# « INTEGER PRIMARY KEY » seul (sans AUTOINCREMENT) : SQLite donne max + 1, sans trou quand une insertion est ignorée.
SQL_MOTEUR = """
CREATE TABLE IF NOT EXISTS moteur (
    id_moteur INTEGER PRIMARY KEY,
    sous_jeu TEXT NOT NULL CHECK (sous_jeu IN ('FD001', 'FD002', 'FD003', 'FD004')),
    origine TEXT NOT NULL CHECK (origine IN ('test_nasa', 'fichier', 'flux_simule')),
    reference TEXT NOT NULL CHECK (length(reference) BETWEEN 1 AND 80),
    premier_vol_connu INTEGER NOT NULL CHECK (premier_vol_connu IN (0, 1)),
    rul_vraie_finale REAL,
    cree_le TEXT NOT NULL,
    UNIQUE (origine, sous_jeu, reference)
)
"""

SQL_LECTURE = "CREATE TABLE IF NOT EXISTS lecture (\n    id_lecture INTEGER PRIMARY KEY,\n"
SQL_LECTURE = SQL_LECTURE + "    id_moteur INTEGER NOT NULL REFERENCES moteur (id_moteur),\n"
SQL_LECTURE = SQL_LECTURE + "    cycle INTEGER NOT NULL CHECK (cycle >= 1),\n"
for _nom_colonne in COLONNES_MESURES:
    SQL_LECTURE = SQL_LECTURE + "    " + _nom_colonne + " REAL NOT NULL,\n"
SQL_LECTURE = SQL_LECTURE + "    recue_le TEXT NOT NULL,\n    UNIQUE (id_moteur, cycle)\n)"

SQL_MODELE = """
CREATE TABLE IF NOT EXISTS modele (
    id_modele INTEGER PRIMARY KEY,
    cle TEXT NOT NULL,
    nom TEXT NOT NULL,
    mode TEXT NOT NULL,
    sous_jeu TEXT NOT NULL,
    empreinte_fichier TEXT NOT NULL,
    "commit" TEXT NOT NULL,
    UNIQUE (cle, mode, sous_jeu, empreinte_fichier)
)
"""

SQL_PREDICTION = """
CREATE TABLE IF NOT EXISTS prediction (
    id_prediction INTEGER PRIMARY KEY,
    id_moteur INTEGER NOT NULL REFERENCES moteur (id_moteur),
    id_modele INTEGER NOT NULL REFERENCES modele (id_modele),
    cycle INTEGER NOT NULL CHECK (cycle >= 1),
    premier_cycle_utilise INTEGER NOT NULL CHECK (premier_cycle_utilise >= 1),
    rul_predite REAL NOT NULL,
    borne_basse REAL,
    borne_haute REAL,
    nature_intervalle TEXT,
    fiable INTEGER CHECK (fiable IN (0, 1)),
    temps_ms REAL,
    calculee_le TEXT NOT NULL,
    UNIQUE (id_moteur, id_modele, cycle)
)
"""

SQL_ALERTE = """
CREATE TABLE IF NOT EXISTS alerte (
    id_alerte INTEGER PRIMARY KEY,
    id_prediction INTEGER NOT NULL UNIQUE REFERENCES prediction (id_prediction),
    seuil REAL NOT NULL,
    statut_gmao TEXT NOT NULL,
    transmise_le TEXT NOT NULL
)
"""

# index des clés étrangères non couvertes par une contrainte UNIQUE (chercher les prédictions d'un modèle)
SQL_INDEX = "CREATE INDEX IF NOT EXISTS index_prediction_modele ON prediction (id_modele)"

SCHEMA = [SQL_MOTEUR, SQL_LECTURE, SQL_MODELE, SQL_PREDICTION, SQL_ALERTE, SQL_INDEX]




class ConflitLecture(ValueError):
    """Un cycle déjà enregistré pour ce moteur arrive avec d'autres valeurs : refus (409), rien n'est écrit."""


class BasePleine(RuntimeError):
    """La base a atteint sa taille maximale ou son nombre maximal de moteurs : aucune écriture, remise à zéro nécessaire."""


# ---------------------------------------------------------------------------------------------------
# Connexion
# ---------------------------------------------------------------------------------------------------

def chemin_base():
    """
    Donne le fichier de la base : la variable AERO_PREDICT_BASE si elle est définie, sinon le chemin par défaut.

    Returns
    -------
    str
        Le chemin du fichier SQLite (il n'existe pas forcément encore).
    """
    valeur = os.environ.get(VARIABLE_ENV_BASE, "").strip()
    if valeur != "":
        return valeur
    return CHEMIN_BASE_DEFAUT


def creer_schema(connexion):
    """
    Crée les tables et l'index qui n'existent pas encore (sans toucher à ceux qui existent).

    Parameters
    ----------
    connexion : sqlite3.Connection
        Une connexion ouverte par `connecter`.

    Returns
    -------
    None
    """
    for instruction in SCHEMA:
        connexion.execute(instruction)


def connecter():
    """
    Ouvre une connexion à la base : dossier créé au besoin, clés étrangères actives, schéma créé à la première connexion.

    La connexion est en mode « sans transaction implicite » (``isolation_level = None``) : les transactions sont écrites
    à la main (BEGIN, COMMIT, ROLLBACK) là où il y en a besoin. L'appelant ferme la connexion (``connexion.close()``).

    Returns
    -------
    sqlite3.Connection
        La connexion ; les lignes se lisent comme des dictionnaires (``ligne["cycle"]``).
    """
    chemin = chemin_base()
    dossier = os.path.dirname(os.path.abspath(chemin))
    os.makedirs(dossier, exist_ok=True)  # dossier non versionné : créé à la demande
    connexion = sqlite3.connect(chemin, timeout=DELAI_VERROU_S, isolation_level=None)
    connexion.row_factory = sqlite3.Row
    connexion.execute("PRAGMA foreign_keys = ON")  # SQLite ignore les clés étrangères tant qu'on ne l'a pas demandé
    creer_schema(connexion)
    return connexion


def ouvrir_lecture_seule():
    """
    Ouvre la base EN LECTURE SEULE (URI SQLite ``mode=ro``) : ne crée ni fichier, ni dossier, ni table.

    Returns
    -------
    sqlite3.Connection
        La connexion (à fermer par l'appelant).

    Raises
    ------
    sqlite3.Error
        Si le fichier n'existe pas, n'est pas lisible ou n'est pas une base SQLite.
    """
    adresse = pathlib.Path(chemin_base()).resolve().as_uri() + "?mode=ro"
    connexion = sqlite3.connect(adresse, uri=True, timeout=DELAI_VERROU_S)
    connexion.row_factory = sqlite3.Row
    return connexion


def maintenant():
    """
    Donne l'instant présent en texte ISO 8601, en UTC, à la milliseconde (ex. « 2026-12-09T14:03:21.123+00:00 »).

    Returns
    -------
    str
        L'horodatage.
    """
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def lire_entier_positif_env(nom, defaut):
    """
    Lit une variable d'environnement qui doit être un entier strictement positif ; sinon renvoie la valeur par défaut.

    Parameters
    ----------
    nom : str
        Le nom de la variable.
    defaut : int
        La valeur si la variable est absente, vide, non numérique ou négative ou nulle.

    Returns
    -------
    int
        La valeur à utiliser.
    """
    texte = os.environ.get(nom, "").strip()
    if texte.isdigit() and int(texte) > 0:
        return int(texte)
    return defaut


def verifier_taille():
    """
    Refuse l'écriture si le fichier de la base a atteint sa taille maximale (AERO_PREDICT_BASE_TAILLE_MAX_MO).

    Raises
    ------
    BasePleine
        Avec un message en français : « base pleine : remise à zéro nécessaire ».
    """
    maximum_mo = lire_entier_positif_env(VARIABLE_ENV_TAILLE_MAX_MO, TAILLE_MAX_MO_DEFAUT)
    chemin = chemin_base()
    if os.path.isfile(chemin) and os.path.getsize(chemin) >= maximum_mo * 1024 * 1024:
        raise BasePleine(f"base pleine : remise à zéro nécessaire (taille maximale de {maximum_mo} Mo atteinte).")


# ---------------------------------------------------------------------------------------------------
# Validation de l'identification du moteur (le champ « suivi » de l'API)
# ---------------------------------------------------------------------------------------------------

def texte_court(valeur):
    """Écrit une valeur dans un message d'erreur en la tronquant à 40 caractères (jamais une longue valeur recopiée)."""
    texte = repr(valeur)
    if len(texte) > 40:
        texte = texte[:40] + "…"
    return texte


def verifier_suivi(suivi):
    """
    Vérifie et nettoie l'identification d'un moteur.

    Règles : seuls les champs « origine » et « reference » sont permis ; l'origine est l'une de ORIGINES ; la référence
    est débarrassée de ses espaces de début et de fin, fait de 1 à 80 caractères et ne contient aucun caractère de contrôle
    ni séparateur de ligne ou de paragraphe Unicode.

    Parameters
    ----------
    suivi : dict
        {"origine": "test_nasa" | "fichier" | "flux_simule", "reference": texte court}.

    Returns
    -------
    dict
        {"origine", "reference"} avec la référence nettoyée.

    Raises
    ------
    ValueError
        Avec un message en français qui dit quoi corriger (sans recopier une longue valeur).
    """
    if not isinstance(suivi, dict):
        raise ValueError("Le champ « suivi » doit être un objet {origine, reference}.")
    inconnus = []
    for nom in suivi:
        if nom not in ("origine", "reference"):
            inconnus.append(texte_court(nom))
    if len(inconnus) > 0:
        raise ValueError("Suivi : champ inconnu (" + ", ".join(inconnus) + ") ; seuls « origine » et « reference » sont permis.")
    origine = suivi.get("origine")
    reference = suivi.get("reference")
    if origine not in ORIGINES:
        raise ValueError(f"Suivi : origine {texte_court(origine)} inconnue (attendu : {', '.join(ORIGINES)}).")
    if not isinstance(reference, str) or reference.strip() == "":
        raise ValueError("Suivi : la référence doit être un texte non vide.")
    reference = reference.strip()
    if len(reference) > LONGUEUR_REFERENCE_MAX:
        raise ValueError(f"Suivi : la référence est trop longue ({len(reference)} caractères ; {LONGUEUR_REFERENCE_MAX} au plus).")
    for caractere in reference:
        categorie = unicodedata.category(caractere)
        # contrôle (saut de ligne, tabulation...), format, non attribué, séparateur de ligne (Zl) ou de paragraphe (Zp)
        if categorie.startswith("C") or categorie in ("Zl", "Zp"):
            raise ValueError("Suivi : la référence ne doit contenir aucun caractère de contrôle ni saut de ligne ou de paragraphe.")
    return {"origine": origine, "reference": reference}


# ---------------------------------------------------------------------------------------------------
# Écriture : un appel de l'API = une transaction
# ---------------------------------------------------------------------------------------------------

def trouver_ou_creer_moteur(connexion, suivi, sous_jeu, premier_vol_connu):
    """
    Retrouve le moteur (origine, sous-jeu, référence) ou le crée ; renvoie son identifiant.

    Si l'appelant déclare le premier vol connu alors que le moteur a été créé sans (suivi commencé en cours de vie), le
    moteur passe à « connu » : les lectures reçues partent alors bien du cycle 1 (l'API l'exige en origine connue).

    Parameters
    ----------
    connexion : sqlite3.Connection
        Connexion dans une transaction ouverte.
    suivi : dict
        L'origine et la référence (nettoyées).
    sous_jeu : str
        Le sous-jeu des modèles utilisés.
    premier_vol_connu : bool
        Vrai si l'appel est en mode « origine connue ».

    Returns
    -------
    int
        L'identifiant du moteur.

    Raises
    ------
    BasePleine
        Si le moteur est nouveau et que le nombre maximal de moteurs est atteint.
    """
    connu = 0
    if premier_vol_connu:
        connu = 1
    critere = (suivi["origine"], sous_jeu, suivi["reference"])
    ligne = connexion.execute("SELECT id_moteur FROM moteur WHERE origine = ? AND sous_jeu = ? AND reference = ?", critere).fetchone()
    if ligne is None:
        maximum = lire_entier_positif_env(VARIABLE_ENV_MAX_MOTEURS, MAX_MOTEURS_DEFAUT)
        nombre = connexion.execute("SELECT COUNT(*) AS n FROM moteur").fetchone()["n"]
        if nombre >= maximum:
            raise BasePleine(f"base pleine : remise à zéro nécessaire (nombre maximal de {maximum} moteurs atteint).")
        connexion.execute(
            "INSERT INTO moteur (sous_jeu, origine, reference, premier_vol_connu, rul_vraie_finale, cree_le) "
            "VALUES (?, ?, ?, ?, NULL, ?)",
            (sous_jeu, suivi["origine"], suivi["reference"], connu, maintenant()))
        ligne = connexion.execute("SELECT id_moteur FROM moteur WHERE origine = ? AND sous_jeu = ? AND reference = ?", critere).fetchone()
    id_moteur = int(ligne["id_moteur"])
    if connu == 1:
        connexion.execute("UPDATE moteur SET premier_vol_connu = 1 WHERE id_moteur = ?", (id_moteur,))
    return id_moteur


def enregistrer_lectures(connexion, id_moteur, reference, lectures):
    """
    Insère les lectures dont le cycle est nouveau ; refuse (ConflitLecture) un cycle connu aux valeurs différentes.

    Parameters
    ----------
    connexion : sqlite3.Connection
        Connexion dans une transaction ouverte (l'appelant annule tout si une exception remonte).
    id_moteur : int
        Le moteur.
    reference : str
        Sa référence, pour le message d'erreur.
    lectures : list de dict
        Une ligne par cycle : "time_cycles" et les 24 colonnes de COLONNES_MESURES.

    Returns
    -------
    int
        Le nombre de lectures nouvelles insérées.

    Raises
    ------
    ConflitLecture
        Si un cycle existe déjà avec une autre valeur (le message dit quel cycle et quelle colonne).
    """
    # 1. les lectures déjà en base pour ce moteur, rangées par cycle
    existantes = {}
    for ligne in connexion.execute("SELECT * FROM lecture WHERE id_moteur = ?", (id_moteur,)):
        existantes[int(ligne["cycle"])] = ligne
    # 2. chaque ligne reçue : comparée à l'existante (même cycle) ou préparée pour l'insertion
    a_inserer = []
    instant = maintenant()
    for lecture in lectures:
        cycle = int(lecture["time_cycles"])
        if cycle in existantes:
            for colonne in COLONNES_MESURES:
                ecart = abs(float(lecture[colonne]) - float(existantes[cycle][colonne]))
                if ecart > TOLERANCE_LECTURE:
                    raise ConflitLecture(
                        f"Le cycle {cycle} du moteur « {reference} » est déjà enregistré avec d'autres valeurs "
                        f"({colonne} : {existantes[cycle][colonne]!r} en base, {float(lecture[colonne])!r} reçu) ; "
                        f"rien n'a été enregistré.")
            continue
        valeurs = [id_moteur, cycle]
        for colonne in COLONNES_MESURES:
            valeurs.append(float(lecture[colonne]))
        valeurs.append(instant)
        a_inserer.append(valeurs)
    # 3. insertion en bloc des cycles nouveaux
    noms = "id_moteur, cycle, " + ", ".join(COLONNES_MESURES) + ", recue_le"
    marques = ", ".join(["?"] * (len(COLONNES_MESURES) + 3))
    connexion.executemany("INSERT INTO lecture (" + noms + ") VALUES (" + marques + ")", a_inserer)
    return len(a_inserer)


def trouver_ou_creer_modele(connexion, modele):
    """
    Retrouve le modèle (clé, mode, sous-jeu, empreinte des fichiers) ou le crée ; renvoie son identifiant.

    Parameters
    ----------
    connexion : sqlite3.Connection
        Connexion dans une transaction ouverte.
    modele : dict
        "cle", "nom", "mode", "sous_jeu", "empreinte_fichier", "commit".

    Returns
    -------
    int
        L'identifiant du modèle.
    """
    connexion.execute(
        "INSERT INTO modele (cle, nom, mode, sous_jeu, empreinte_fichier, \"commit\") VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (cle, mode, sous_jeu, empreinte_fichier) DO NOTHING",
        (modele["cle"], modele["nom"], modele["mode"], modele["sous_jeu"], modele["empreinte_fichier"], modele["commit"]))
    ligne = connexion.execute(
        "SELECT id_modele FROM modele WHERE cle = ? AND mode = ? AND sous_jeu = ? AND empreinte_fichier = ?",
        (modele["cle"], modele["mode"], modele["sous_jeu"], modele["empreinte_fichier"])).fetchone()
    return int(ligne["id_modele"])


def enregistrer_predictions(connexion, id_moteur, cycle, premier_cycle, predictions, seuil):
    """
    Insère une prédiction par modèle et dit honnêtement ce qui est réellement en base.

    La PREMIÈRE prédiction d'un (moteur, modèle, cycle) n'est jamais remplacée. Si une prédiction existe déjà, on compare :
    même RUL (à TOLERANCE_PREDICTION près) = « déjà présente et identique » ; autre RUL = « déjà présente et différente »,
    avec la valeur gardée. L'alerte est décidée sur la RUL GARDÉE en base ; une alerte déjà en base qui contredit
    ce que l'appel annonce (seuil différent, par exemple) est signalée.

    Parameters
    ----------
    connexion : sqlite3.Connection
        Connexion dans une transaction ouverte.
    id_moteur : int
        Le moteur.
    cycle : int
        Le cycle de la prédiction (le dernier cycle reçu).
    premier_cycle : int
        Le premier cycle des lectures reçues par l'appel (fenêtre exacte de la prédiction).
    predictions : list de dict
        Par modèle : "modele" (voir `trouver_ou_creer_modele`), "rul_predite", "borne_basse", "borne_haute",
        "nature_intervalle" (None sans intervalle), "fiable" (True, False ou None), "temps_ms", "alerte" (bool).
    seuil : float
        Le seuil d'alerte (cycles), écrit dans la ligne d'alerte.

    Returns
    -------
    dict
        "predictions_nouvelles", "predictions_identiques", "predictions_differentes" (liste de {"modele", "cycle",
        "rul_gardee", "rul_calculee"}), "alertes_nouvelles", "alertes_deja_presentes", "alertes_contradictoires" (liste
        de {"modele", "cycle", "annoncee", "en_base"}).
    """
    bilan = {"predictions_nouvelles": 0, "predictions_identiques": 0, "predictions_differentes": [],
             "alertes_nouvelles": 0, "alertes_deja_presentes": 0, "alertes_contradictoires": []}
    for prediction in predictions:
        id_modele = trouver_ou_creer_modele(connexion, prediction["modele"])
        fiable = None
        if prediction["fiable"] is not None:
            fiable = 0
            if prediction["fiable"]:
                fiable = 1
        resultat = connexion.execute(
            "INSERT INTO prediction (id_moteur, id_modele, cycle, premier_cycle_utilise, rul_predite, borne_basse, "
            "borne_haute, nature_intervalle, fiable, temps_ms, calculee_le) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT (id_moteur, id_modele, cycle) DO NOTHING",
            (id_moteur, id_modele, int(cycle), int(premier_cycle), float(prediction["rul_predite"]), prediction["borne_basse"],
             prediction["borne_haute"], prediction["nature_intervalle"], fiable, prediction["temps_ms"], maintenant()))
        ligne = connexion.execute(
            "SELECT id_prediction, rul_predite FROM prediction WHERE id_moteur = ? AND id_modele = ? AND cycle = ?",
            (id_moteur, id_modele, int(cycle))).fetchone()
        rul_gardee = float(ligne["rul_predite"])
        if resultat.rowcount == 1:
            bilan["predictions_nouvelles"] = bilan["predictions_nouvelles"] + 1
        elif abs(rul_gardee - float(prediction["rul_predite"])) <= TOLERANCE_PREDICTION:
            bilan["predictions_identiques"] = bilan["predictions_identiques"] + 1
        else:
            bilan["predictions_differentes"].append({"modele": prediction["modele"]["cle"], "cycle": int(cycle),
                                                     "rul_gardee": rul_gardee, "rul_calculee": float(prediction["rul_predite"])})
        # l'alerte suit la RUL GARDÉE : jamais une alerte rattachée à une valeur qui n'est pas en base
        existante = connexion.execute("SELECT seuil FROM alerte WHERE id_prediction = ?", (int(ligne["id_prediction"]),)).fetchone()
        presente = existante is not None
        if existante is None and rul_gardee <= float(seuil):
            connexion.execute("INSERT INTO alerte (id_prediction, seuil, statut_gmao, transmise_le) VALUES (?, ?, ?, ?)",
                              (int(ligne["id_prediction"]), float(seuil), STATUT_GMAO, maintenant()))
            bilan["alertes_nouvelles"] = bilan["alertes_nouvelles"] + 1
            presente = True
        elif existante is not None:
            bilan["alertes_deja_presentes"] = bilan["alertes_deja_presentes"] + 1
        if presente != bool(prediction["alerte"]):
            bilan["alertes_contradictoires"].append({"modele": prediction["modele"]["cle"], "cycle": int(cycle),
                                                     "annoncee": bool(prediction["alerte"]), "en_base": presente})
    return bilan


def enregistrer_suivi(suivi, sous_jeu, premier_vol_connu, lectures, cycle, predictions, seuil):
    """
    Enregistre en UNE transaction le moteur, ses lectures, les modèles, les prédictions et les alertes d'un appel de l'API.

    Tout ou rien : si une lecture est en conflit (ou si une erreur survient), la transaction est annulée et la base
    reste exactement comme avant l'appel.

    Parameters
    ----------
    suivi : dict
        {"origine", "reference"} (voir `verifier_suivi`).
    sous_jeu : str
        Le sous-jeu des modèles utilisés.
    premier_vol_connu : bool
        Vrai si l'appel est en mode « origine connue ».
    lectures : list de dict
        Toutes les lignes reçues (voir `enregistrer_lectures`) ; le plus petit cycle est le « premier cycle utilisé ».
    cycle : int
        Le dernier cycle reçu : celui des prédictions.
    predictions : list de dict
        Une entrée par modèle (voir `enregistrer_predictions`).
    seuil : float
        Le seuil d'alerte.

    Returns
    -------
    dict
        "id_moteur", "lectures_nouvelles" et les clés de `enregistrer_predictions`.

    Raises
    ------
    BasePleine
        Taille ou nombre de moteurs maximal atteint : rien n'est écrit.
    ConflitLecture
        Un cycle déjà enregistré arrive avec d'autres valeurs.
    sqlite3.Error
        Panne de la base (disque, verrou, fichier corrompu) : la transaction est annulée.
    """
    suivi = verifier_suivi(suivi)
    verifier_taille()
    premier_cycle = int(cycle)
    for lecture in lectures:
        if int(lecture["time_cycles"]) < premier_cycle:
            premier_cycle = int(lecture["time_cycles"])
    connexion = connecter()
    try:
        connexion.execute("BEGIN IMMEDIATE")  # prend le verrou d'écriture tout de suite : deux appels n'écrivent pas en même temps
        try:
            id_moteur = trouver_ou_creer_moteur(connexion, suivi, sous_jeu, premier_vol_connu)
            nb_lectures = enregistrer_lectures(connexion, id_moteur, suivi["reference"], lectures)
            bilan = enregistrer_predictions(connexion, id_moteur, cycle, premier_cycle, predictions, seuil)
            connexion.execute("COMMIT")
        except BaseException:
            if connexion.in_transaction:  # SQLite a pu annuler lui-même la transaction après une panne
                connexion.execute("ROLLBACK")  # rien de ce qui précède ne reste (y compris le moteur créé)
            raise
    finally:
        connexion.close()
    bilan["id_moteur"] = id_moteur
    bilan["lectures_nouvelles"] = nb_lectures
    return bilan


# ---------------------------------------------------------------------------------------------------
# Lecture
# ---------------------------------------------------------------------------------------------------

def lire_moteur(connexion, id_moteur):
    """
    Lit la ligne d'un moteur.

    Parameters
    ----------
    connexion : sqlite3.Connection
        Une connexion ouverte.
    id_moteur : int
        L'identifiant du moteur.

    Returns
    -------
    dict ou None
        Les colonnes du moteur (``premier_vol_connu`` en booléen) ; None si le moteur n'existe pas.
    """
    ligne = connexion.execute("SELECT * FROM moteur WHERE id_moteur = ?", (int(id_moteur),)).fetchone()
    if ligne is None:
        return None
    moteur = dict(ligne)
    moteur["premier_vol_connu"] = bool(moteur["premier_vol_connu"])
    return moteur


def lire_historique(id_moteur, limite=LIMITE_PAGE_DEFAUT, depuis_cycle=1):
    """
    Lit l'historique d'un moteur, par pages de `limite` cycles : le moteur, ses prédictions (avec leur modèle) et ses alertes.

    Les lectures brutes ne sont PAS renvoyées (rôle supervision : `lire_lectures`).

    Parameters
    ----------
    id_moteur : int
        L'identifiant du moteur.
    limite : int, optionnel
        Nombre maximal de CYCLES renvoyés (tous les modèles de ces cycles).
    depuis_cycle : int, optionnel
        Premier cycle renvoyé (inclus).

    Returns
    -------
    dict ou None
        {"moteur", "nb_lectures", "nb_predictions_total", "nb_cycles_total", "limite", "depuis_cycle", "cycle_suivant"
        (None à la dernière page), "predictions" (triées par cycle puis par modèle, chacune avec "modele" et "alerte" ou
        None), "alertes"} ; None si le moteur n'existe pas ou si le fichier de base n'existe pas.

    Raises
    ------
    sqlite3.Error
        Fichier illisible ou corrompu (l'API le traduit en 503). Lecture seule : ne crée jamais le fichier ni son dossier.
    """
    if not os.path.exists(chemin_base()):
        return None
    connexion = ouvrir_lecture_seule()
    try:
        moteur = lire_moteur(connexion, id_moteur)
        if moteur is None:
            return None
        nb_lectures = connexion.execute("SELECT COUNT(*) AS n FROM lecture WHERE id_moteur = ?", (int(id_moteur),)).fetchone()["n"]
        totaux = connexion.execute("SELECT COUNT(*) AS n, COUNT(DISTINCT cycle) AS c FROM prediction WHERE id_moteur = ?",
                                   (int(id_moteur),)).fetchone()
        # 1. les cycles de la page (un de plus que la limite, pour savoir s'il y a une page suivante)
        cycles = []
        for ligne in connexion.execute("SELECT DISTINCT cycle FROM prediction WHERE id_moteur = ? AND cycle >= ? ORDER BY cycle LIMIT ?",
                                       (int(id_moteur), int(depuis_cycle), int(limite) + 1)):
            cycles.append(int(ligne["cycle"]))
        cycle_suivant = None
        if len(cycles) > int(limite):
            cycle_suivant = cycles[int(limite)]
            cycles = cycles[:int(limite)]
        alertes = []
        alerte_par_prediction = {}
        predictions = []
        if len(cycles) > 0:
            bornes = (int(id_moteur), cycles[0], cycles[-1])
            # 2. les alertes de la page, rangées par prédiction, pour les rattacher à leur prédiction
            requete_alertes = (
                "SELECT a.id_alerte, a.id_prediction, a.seuil, a.statut_gmao, a.transmise_le, p.cycle, m.cle AS modele "
                "FROM alerte a JOIN prediction p ON p.id_prediction = a.id_prediction JOIN modele m ON m.id_modele = p.id_modele "
                "WHERE p.id_moteur = ? AND p.cycle BETWEEN ? AND ? ORDER BY p.cycle, m.cle")
            for ligne in connexion.execute(requete_alertes, bornes):
                alerte = dict(ligne)
                alertes.append(alerte)
                alerte_par_prediction[int(alerte["id_prediction"])] = alerte
            # 3. les prédictions de la page, avec leur modèle
            requete_predictions = (
                "SELECT p.id_prediction, p.cycle, p.premier_cycle_utilise, p.rul_predite, p.borne_basse, p.borne_haute, "
                "p.nature_intervalle, p.fiable, p.temps_ms, p.calculee_le, m.id_modele, m.cle, m.nom, m.mode, m.sous_jeu, "
                "m.empreinte_fichier, m.\"commit\" AS commit_depot "
                "FROM prediction p JOIN modele m ON m.id_modele = p.id_modele "
                "WHERE p.id_moteur = ? AND p.cycle BETWEEN ? AND ? ORDER BY p.cycle, m.cle")
            for ligne in connexion.execute(requete_predictions, bornes):
                fiable = None
                if ligne["fiable"] is not None:
                    fiable = bool(ligne["fiable"])
                predictions.append({
                    "id_prediction": int(ligne["id_prediction"]), "cycle": int(ligne["cycle"]),
                    "premier_cycle_utilise": int(ligne["premier_cycle_utilise"]),
                    "rul_predite": float(ligne["rul_predite"]), "borne_basse": ligne["borne_basse"],
                    "borne_haute": ligne["borne_haute"], "nature_intervalle": ligne["nature_intervalle"], "fiable": fiable,
                    "temps_ms": ligne["temps_ms"], "calculee_le": ligne["calculee_le"],
                    "modele": {"id_modele": int(ligne["id_modele"]), "cle": ligne["cle"], "nom": ligne["nom"],
                               "mode": ligne["mode"], "sous_jeu": ligne["sous_jeu"],
                               "empreinte_fichier": ligne["empreinte_fichier"], "commit": ligne["commit_depot"]},
                    "alerte": alerte_par_prediction.get(int(ligne["id_prediction"])),
                })
    finally:
        connexion.close()
    return {"moteur": moteur, "nb_lectures": int(nb_lectures), "nb_predictions_total": int(totaux["n"]),
            "nb_cycles_total": int(totaux["c"]), "limite": int(limite), "depuis_cycle": int(depuis_cycle),
            "cycle_suivant": cycle_suivant, "predictions": predictions, "alertes": alertes}


def lister_moteurs(limite=20, decalage=0):
    """
    Liste les moteurs enregistres, le plus recemment actif d'abord, EN LECTURE SEULE (ne cree jamais le fichier de base).

    Parameters
    ----------
    limite : int, optionnel
        Nombre maximal de moteurs renvoyes.
    decalage : int, optionnel
        Nombre de moteurs sautes (les plus recents d'abord), pour lire les pages suivantes.

    Returns
    -------
    tuple
        (moteurs, nb_total) : « moteurs » est une liste de dictionnaires (les colonnes de la table moteur, avec
        ``premier_vol_connu`` en booleen, plus "nb_lectures", "nb_predictions", "nb_alertes", "dernier_cycle" (None sans
        prediction) et "derniere_activite" : date de la derniere prediction, sinon date de creation) ; « nb_total » est
        le nombre de moteurs de la base. Fichier absent : ([], 0).

    Raises
    ------
    sqlite3.Error
        Fichier illisible, corrompu ou sans les tables attendues (l'API le traduit en « base inaccessible »).
    """
    if not os.path.exists(chemin_base()):
        return [], 0
    connexion = ouvrir_lecture_seule()
    try:
        nb_total = connexion.execute("SELECT COUNT(*) AS n FROM moteur").fetchone()["n"]
        # sous-requetes correlees : un seul passage par moteur, pas de produit de jointures (lectures x predictions)
        requete = (
            "SELECT m.*, "
            "(SELECT COUNT(*) FROM lecture l WHERE l.id_moteur = m.id_moteur) AS nb_lectures, "
            "(SELECT COUNT(*) FROM prediction p WHERE p.id_moteur = m.id_moteur) AS nb_predictions, "
            "(SELECT COUNT(*) FROM alerte a JOIN prediction p ON p.id_prediction = a.id_prediction "
            "WHERE p.id_moteur = m.id_moteur) AS nb_alertes, "
            "(SELECT MAX(p.cycle) FROM prediction p WHERE p.id_moteur = m.id_moteur) AS dernier_cycle, "
            "COALESCE((SELECT MAX(p.calculee_le) FROM prediction p WHERE p.id_moteur = m.id_moteur), m.cree_le) "
            "AS derniere_activite "
            "FROM moteur m ORDER BY derniere_activite DESC, m.id_moteur DESC LIMIT ? OFFSET ?")
        moteurs = []
        for ligne in connexion.execute(requete, (int(limite), int(decalage))):
            moteur = dict(ligne)
            moteur["premier_vol_connu"] = bool(moteur["premier_vol_connu"])
            moteurs.append(moteur)
    finally:
        connexion.close()
    return moteurs, int(nb_total)


def lire_lectures(id_moteur, limite=None, depuis_cycle=1):
    """
    Lit les lectures brutes d'un moteur, par cycle croissant (rôle supervision seulement côté API).

    Parameters
    ----------
    id_moteur : int
        L'identifiant du moteur.
    limite : int ou None, optionnel
        Nombre maximal de lectures renvoyées (None : toutes, pour les tests et les calculs internes).
    depuis_cycle : int, optionnel
        Premier cycle renvoyé (inclus).

    Returns
    -------
    dict ou None
        {"moteur", "nb_total", "depuis_cycle", "cycle_suivant" (None à la dernière page), "lectures" (une ligne par
        cycle : "cycle", les 24 colonnes de mesures, "recue_le")} ; None si le moteur n'existe pas.
    """
    connexion = connecter()
    try:
        moteur = lire_moteur(connexion, id_moteur)
        if moteur is None:
            return None
        nb_total = connexion.execute("SELECT COUNT(*) AS n FROM lecture WHERE id_moteur = ?", (int(id_moteur),)).fetchone()["n"]
        requete = "SELECT * FROM lecture WHERE id_moteur = ? AND cycle >= ? ORDER BY cycle"
        parametres = [int(id_moteur), int(depuis_cycle)]
        if limite is not None:
            requete = requete + " LIMIT ?"
            parametres.append(int(limite) + 1)  # une de plus : sert à savoir s'il y a une page suivante
        lectures = []
        for ligne in connexion.execute(requete, parametres):
            lecture = {"cycle": int(ligne["cycle"])}
            for colonne in COLONNES_MESURES:
                lecture[colonne] = float(ligne[colonne])
            lecture["recue_le"] = ligne["recue_le"]
            lectures.append(lecture)
    finally:
        connexion.close()
    cycle_suivant = None
    if limite is not None and len(lectures) > int(limite):
        cycle_suivant = lectures[int(limite)]["cycle"]
        lectures = lectures[:int(limite)]
    return {"moteur": moteur, "nb_total": int(nb_total), "depuis_cycle": int(depuis_cycle), "cycle_suivant": cycle_suivant,
            "lectures": lectures}


def compter_avec(connexion):
    """
    Compte les lignes des quatre tables sur une connexion ouverte.

    Parameters
    ----------
    connexion : sqlite3.Connection
        Une connexion (en lecture seule ou non).

    Returns
    -------
    dict
        {"nb_moteurs", "nb_lectures", "nb_predictions", "nb_alertes"}.
    """
    nombres = {}
    for nom_sortie, table in [("nb_moteurs", "moteur"), ("nb_lectures", "lecture"),
                              ("nb_predictions", "prediction"), ("nb_alertes", "alerte")]:
        nombres[nom_sortie] = int(connexion.execute("SELECT COUNT(*) AS n FROM " + table).fetchone()["n"])
    return nombres


def compter():
    """
    Compte les lignes de la base : moteurs, lectures, prédictions et alertes (crée la base vide si elle n'existe pas).

    Returns
    -------
    dict
        {"nb_moteurs", "nb_lectures", "nb_predictions", "nb_alertes"}.
    """
    connexion = connecter()
    try:
        return compter_avec(connexion)
    finally:
        connexion.close()


def compter_lecture_seule():
    """
    Compte les lignes de la base en la lisant EN LECTURE SEULE : ne crée jamais ni fichier ni table (pour /sante et le script de remise à zéro).

    Returns
    -------
    dict
        Les mêmes nombres que `compter`.

    Raises
    ------
    sqlite3.Error
        Fichier absent, illisible, corrompu ou sans les tables attendues.
    """
    connexion = ouvrir_lecture_seule()
    try:
        return compter_avec(connexion)
    finally:
        connexion.close()


def diagnostiquer_fichier():
    """
    Dit ce qu'est le fichier de la base, sans rien écrire.

    Returns
    -------
    str
        « absent » ; « vide » (0 octet) ; « base_aero » (une base SQLite qui a la table ``moteur``) ; « autre_sqlite »
        (une base SQLite valide SANS la table ``moteur`` : ce n'est pas notre base) ; « illisible » (corrompu, pas une
        base SQLite, ou un dossier).
    """
    chemin = chemin_base()
    if not os.path.exists(chemin):
        return "absent"
    if not os.path.isfile(chemin):
        return "illisible"
    if os.path.getsize(chemin) == 0:
        return "vide"
    try:
        connexion = ouvrir_lecture_seule()
        try:
            tables = []
            for ligne in connexion.execute("SELECT name FROM sqlite_master WHERE type = 'table'"):
                tables.append(ligne["name"])
        finally:
            connexion.close()
    except sqlite3.Error:
        return "illisible"
    if "moteur" in tables:
        return "base_aero"
    return "autre_sqlite"


def reinitialiser():
    """
    Remise à zéro : supprime le fichier de la base (et ses fichiers annexes) puis recrée le schéma vide.

    Jamais appelée automatiquement : seul `scripts/reinitialiser_base.py` la lance, sur demande explicite.

    Returns
    -------
    str
        Le chemin de la base recréée (vide).
    """
    chemin = chemin_base()
    for suffixe in ["", "-journal", "-wal", "-shm"]:
        if os.path.exists(chemin + suffixe):
            os.remove(chemin + suffixe)
    connexion = connecter()  # recrée le fichier et le schéma
    connexion.close()
    return chemin
