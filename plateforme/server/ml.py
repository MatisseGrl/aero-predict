"""Inférence Aero Predict à origine connue, sans apprentissage au service.

Un moteur est prolongé par un moteur NASA « donneur », choisi et positionné d'après
la seule ressemblance de ses derniers relevés ; aucune étiquette de durée de vie
n'est utilisée ni fournie aux modèles.

Adaptation de src/{inference,sous_jeux,features,deep_learning,explicabilite}.py
aux 4 jeux et aux deux estimateurs retenus. Les tableaux ne contiennent que
les 3 réglages C-MAPSS et les 21 capteurs bruts, dans cet ordre.
"""
import csv
import hashlib
import io
import json
import math
import re
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
# Sur macOS, initialiser OpenMP de XGBoost avant PyTorch comme dans src/inference.
import xgboost as xgb
import torch

torch.set_num_threads(1)
_LOCK = threading.RLock()
_ROOT = Path(__file__).with_name("apmodel")
_MODELS = {"CFM56-5B": 1, "CFM56-7B": 2, "LEAP-1B": 3, "LEAP-1A": 4, "GEnx-1B": 4}
_CONDITIONS = [(35, .84, 100), (0, 0, 100), (10, .25, 100),
               (20, .70, 100), (25, .62, 60), (42, .84, 100)]


def profiles():
    return [
        dict(id=f"{ds}-{alt}", label=f"{alt * 1000:,} ft · Mach {mach:g}".replace(",", " ").replace(".", ","),
             ds=ds, altitude=alt * 1000, mach=mach, power=tra,
             description="Régime unique au niveau de la mer." if ds in (1, 3)
             else f"Régime C-MAPSS observé, manette TRA à {tra}.")
        for ds in range(1, 5) for alt, mach, tra in _CONDITIONS
        if not alt or ds in (2, 4)
    ]


def _number(value, name):
    try:
        n = float(str(value).strip().replace(",", "."))
    except (ValueError, OverflowError):
        n = math.nan
    if not math.isfinite(n):
        raise ValueError(f"{name} doit être un nombre fini.")
    return n


def validate_profile(profile, ds=None):
    if not isinstance(profile, dict):
        raise ValueError("Profil de vol manquant.")
    code = profile.get("id")
    preset = next((p for p in profiles() if p["id"] == code), None)
    if code != "custom" and (not preset or ds is not None and preset["ds"] != ds):
        raise ValueError("Profil incompatible avec le moteur.")
    result = {"id": code}
    for key, name, maximum, minimum in (
        ("altitude", "Altitude (ft)", 42000, 0), ("mach", "Mach", .84, 0),
        ("power", "Manette TRA", 100, 60),
    ):
        val = _number(profile.get(key, (preset or {}).get(key)), name)
        if not minimum <= val <= maximum:
            raise ValueError(f"{name} doit être compris entre {minimum} et {maximum}.")
        result[key] = val
    if (ds or (preset or {}).get("ds")) in (1, 3) and (
            result["altitude"] or result["mach"] or result["power"] != 100):
        raise ValueError("Ce moteur exige le réglage 0 ft, Mach 0 et TRA 100.")
    return result


@lru_cache(maxsize=4)
def _config(ds):
    if ds not in (1, 2, 3, 4):
        raise ValueError("Jeu de mesures inconnu.")
    return json.loads((_ROOT / f"FD00{ds}.json").read_text())


def seed(key):
    if not re.fullmatch(r"[1-4]-[1-9][0-9]{0,2}", key):
        raise ValueError("Référence de démonstration invalide.")
    ds, unit = key.split("-")
    with np.load(_ROOT / f"FD00{ds}.npz", allow_pickle=False) as archive:
        if unit not in archive:
            raise ValueError("Moteur de démonstration inconnu.")
        return archive[unit].tolist()


def _regimes(ds, settings):
    centers = _config(ds)["centres_regimes"]
    if centers is None:
        return np.zeros(len(settings), dtype=int)
    distances = np.sum((settings[:, None, :] - centers) ** 2, axis=2)
    return distances.argmin(axis=1)


def _smoothed(ds, rows):
    """Capteurs retenus, normalisés par régime puis lissés (moyenne mobile causale)."""
    cfg = _config(ds)
    names = cfg["capteurs"]
    selected = rows[:, [int(n.split("_")[1]) + 2 for n in names]]
    regimes = _regimes(ds, rows[:, :3])
    for regime in np.unique(regimes):
        lo = np.array(cfg["minimums"][str(regime)])
        span = np.array(cfg["maximums"][str(regime)]) - lo
        scale = 1 / np.where(span == 0, 1, span)
        mask = regimes == regime
        selected[mask] = selected[mask] * scale - lo * scale
    return pd.DataFrame(selected).rolling(cfg["fenetre"], min_periods=1).mean().to_numpy()


# Fenêtre (en vols) sur laquelle on compare un moteur à un donneur au raccord.
_RACCORD = 30
# Vols restants minimaux qu'un donneur doit offrir après le raccord.
_RESTE_MIN = 5
# Poids du décalage de niveau dans la distance de raccord : 0 = niveau libre (seule la
# forme compte), 1 = niveau comparé tel quel. Un niveau libre ferait confondre une usure
# avancée avec un moteur neuf ; 1 = comparaison à niveau égal : le décalage ne sert alors
# qu'à effacer l'écart d'usure initiale propre à chaque moteur, jamais à choisir.
_POIDS_NIVEAU = 1.


# Remontée maximale (vols) que l'estimation des LSTM peut afficher sur un donneur analysé seul,
# sans raccord : au-delà, le donneur fait remonter la capacité à lui seul (voir `_calm`).
_REMONTEE_MAX = 12.


def rise(pred):
    """Plus grande remontée d'une suite d'estimations au-dessus de son minimum courant."""
    low, worst = math.inf, 0.
    for v in pred:
        low = min(low, v)
        worst = max(worst, v - low)
    return worst


@lru_cache(maxsize=1)
def _rises():
    """Remontée propre de chaque donneur, calculée par `construire_donneurs.py`."""
    path = _ROOT / "donneurs_remontee.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _calm(ds, units, candidates):
    """Écarte les donneurs dont l'estimation remonte d'elle-même, sauf s'il n'en reste aucun."""
    known = _rises().get(str(ds), {})
    steady = [i for i in candidates if known.get(str(units[i]), 0.) <= _REMONTEE_MAX]
    return steady or list(candidates)


@lru_cache(maxsize=4)
def _bank(ds):
    """Moteurs d'entraînement NASA du sous-jeu : trajectoires complètes jusqu'à la panne.

    Retourne trois listes parallèles : numéros de moteur, relevés (3 réglages
    + 21 capteurs par vol) et signatures lissées servant à l'appariement.
    """
    with np.load(_ROOT / f"FD00{ds}_donneurs.npz", allow_pickle=False) as archive:
        units = sorted(archive.files, key=int)
        data = [archive[u] for u in units]
    return [int(u) for u in units], data, [_smoothed(ds, d) for d in data]


def no_offset(ds):
    """Décalage nul : un décalage par capteur retenu, en unités normalisées par régime."""
    return [0.0] * len(_config(ds)["capteurs"])


def _donor(ds, index, pos, offset=None):
    """Descripteur persistable d'un donneur : numéro, longueur, position courante, décalage.

    `off` est le décalage de niveau (par capteur retenu, en unités normalisées par
    régime) ajouté à tous les relevés tirés de ce donneur : il prolonge le moteur
    sans saut de capteurs. Un donneur pris en début de vie n'a aucun décalage.
    """
    units, data, _ = _bank(ds)
    off = no_offset(ds) if offset is None else [float(x) for x in offset]
    return {"unit": units[index], "len": len(data[index]), "pos": int(pos), "off": off}


def _pick(ds, salt, candidates):
    """Choix déterministe et reproductible d'un indice parmi des candidats."""
    digest = hashlib.blake2b(f"{ds}/{salt}".encode(), digest_size=8).digest()
    return candidates[int.from_bytes(digest, "big") % len(candidates)]


def _unused(units, candidates, exclude):
    """Écarte les donneurs déjà pris par d'autres moteurs, sauf s'il n'en reste aucun."""
    free = [i for i in candidates if units[i] not in exclude]
    return free or list(candidates)


def healthy_donor(ds, salt, count=0, exclude=()):
    """Donneur choisi au hasard déterministe, au tout début de sa vie.

    `count` relevés sont déjà consommés (historique d'un moteur créé à la main) :
    seuls les donneurs plus longs que `count` sont éligibles. `exclude` liste les
    donneurs déjà utilisés par le compte (évités tant qu'il en reste d'autres). Les donneurs dont
    l'estimation remonte d'elle-même sont écartés avant, tant qu'il en reste (voir `_calm`).
    """
    units, data, _ = _bank(ds)
    candidates = [i for i, d in enumerate(data) if len(d) > count]
    if candidates:
        candidates = _unused(units, _calm(ds, units, candidates), exclude)
    if not candidates:
        longest = max(len(d) for d in data)
        raise ValueError(f"Historique trop long : ce modèle admet au plus {longest - 1} vols.")
    return _donor(ds, _pick(ds, salt, candidates), count)


def max_flights(ds):
    """Plus grand nombre de vols déjà effectués qu'un moteur créé à la main peut avoir."""
    return max(len(d) for d in _bank(ds)[1]) - 1


def raccord_offset(ds, rows, donor):
    """Décalage de niveau qui raccorde `rows` à `donor` à sa position courante.

    Par capteur retenu : écart moyen, sur la fenêtre de lissage (5 vols), entre le niveau
    lissé et normalisé par régime du moteur et celui du donneur juste avant
    `donor["pos"]`. Une fenêtre courte colle au dernier niveau (sur 30 vols, la pente
    biaiserait le décalage et l'estimation dériverait après le raccord). Calcul
    déterministe, sans état : il se refait à l'identique depuis l'historique d'origine.
    """
    units, _, signatures = _bank(ds)
    sig = signatures[units.index(donor["unit"])]
    mine = _smoothed(ds, np.asarray(rows, dtype=float))
    width = min(_config(ds)["fenetre"], donor["pos"], len(mine))
    if width <= 0:
        return no_offset(ds)
    return (mine[-width:] - sig[donor["pos"] - width:donor["pos"]]).mean(axis=0).tolist()


def match_donor(ds, rows, remaining, exclude=()):
    """Donneur ET position de départ qui prolongent le mieux les relevés du moteur.

    `remaining` est l'estimation de vols restants des modèles en fin d'historique : le
    donneur doit offrir une durée restante voisine (± 25 %, au moins ± 10 vols ; au moins
    `remaining` si l'estimation est plafonnée), faute de quoi l'estimation sauterait au
    raccord. Dans cette plage, pour chaque donneur et chaque position, on compare les
    30 derniers relevés lissés du moteur à la fenêtre qui précède la position. La distance
    est l'écart quadratique résiduel après décalage de niveau, plus `_POIDS_NIVEAU` fois
    le carré du décalage. Le décalage retenu est stocké avec le donneur : les relevés tirés
    ensuite sont décalés d'autant (voir `raccord_offset`), sans saut au raccord. `exclude`
    écarte les donneurs déjà utilisés par d'autres moteurs du compte, tant qu'il en reste ; les donneurs
    dont l'estimation remonte d'elle-même sont écartés d'abord (voir `_calm`). Aucune vraie
    durée de vie n'intervient : seules les estimations et les relevés du moteur servent.
    """
    units, data, signatures = _bank(ds)
    mine = _smoothed(ds, np.asarray(rows, dtype=float))
    width = min(_RACCORD, len(mine))
    target = mine[-width:].T
    capped = remaining >= .95 * _config(ds)["plafond"]
    # Marge de la plage de durées restantes, doublée tant qu'aucun donneur ne convient.
    tol = 0. if capped else max(10., .25 * remaining)
    best = None
    while best is None:
        low = max(_RESTE_MIN, remaining - tol)
        high = math.inf if capped else remaining + tol
        for i in _unused(units, _calm(ds, units, range(len(data))), exclude):
            sig = signatures[i]
            first, last = max(width, 0 if high == math.inf else math.ceil(len(sig) - high)), int(len(sig) - low)
            if first > last:
                continue
            # Fenêtres [pos - width, pos) pour pos de `first` à `last`.
            windows = np.lib.stride_tricks.sliding_window_view(sig, width, axis=0)
            diff = target[None] - windows[first - width:last - width + 1]
            shift = diff.mean(axis=2)
            score = (((diff - shift[..., None]) ** 2).mean(axis=(1, 2))
                     + _POIDS_NIVEAU * (shift ** 2).mean(axis=1))
            j = int(score.argmin())
            if best is None or score[j] < best[0]:
                best = (float(score[j]), i, first + j)
        tol = tol * 2 or 10.
    donor = _donor(ds, best[1], best[2])
    return dict(donor, off=raccord_offset(ds, rows, donor))


def next_rows(ds, donor, count):
    """Prochains relevés du donneur (moins de `count` si sa trajectoire s'achève).

    Le décalage de raccord `off` (unités normalisées) est converti en valeurs brutes
    avec l'étendue du régime de chaque relevé, puis ajouté aux capteurs retenus.
    """
    units, data, _ = _bank(ds)
    rows = data[units.index(donor["unit"])][donor["pos"]:donor["pos"] + count].copy()
    off = np.asarray(donor.get("off") or [], dtype=float)
    if off.any() and len(rows):
        cfg = _config(ds)
        cols = [int(n.split("_")[1]) + 2 for n in cfg["capteurs"]]
        regimes = _regimes(ds, rows[:, :3])
        for regime in np.unique(regimes):
            span = np.array(cfg["maximums"][str(regime)]) - np.array(cfg["minimums"][str(regime)])
            rows[np.ix_(regimes == regime, cols)] += off * np.where(span == 0, 1, span)
    return rows.tolist()


class _LSTM(torch.nn.Module):
    def __init__(self, saved):
        super().__init__()
        hp = saved["hyperparametres"]
        width = hp["taille_cachee"]
        self.lstm = torch.nn.LSTM(saved["n_entrees"], width, hp["nb_couches"], batch_first=True)
        self.sortie = torch.nn.Linear(width, 1)
        self.load_state_dict(saved["etat_poids"])
        self.eval()

    def forward(self, batch):
        return self.sortie(self.lstm(batch)[0][:, -1, :]).squeeze(-1)


@lru_cache(maxsize=4)
def _models(ds):
    booster = xgb.Booster()
    booster.load_model(_ROOT / f"FD00{ds}.ubj")
    booster.set_param({"nthread": 1})
    members = []
    for rnd in range(42, 47):
        saved = torch.load(_ROOT / f"FD00{ds}__lstm_g{rnd}.pt", map_location="cpu", weights_only=True)
        info = saved["informations"]
        if info["sous_jeu"] != f"FD00{ds}" or info["graine"] != rnd:
            raise RuntimeError("Poids LSTM incompatibles.")
        members.append(_LSTM(saved))
    return booster, members, info


def _delta(values, k):
    ref = values.cumsum(axis=0) / np.arange(1, len(values) + 1)[:, None]
    if len(ref) > k:
        ref[k:] = ref[k - 1]
    return values - ref


def _prepare(ds, rows, info):
    cfg = _config(ds)
    names = cfg["capteurs"]
    smooth = _smoothed(ds, rows)
    age = np.arange(1, len(rows) + 1)
    tree = np.column_stack((smooth, age, _delta(smooth, 20)))
    k = info["ecart_initial"]
    delta = _delta(smooth, k)
    for i, name in enumerate(names):
        bounds = info["min_max_ecart_initial"][f"{name}_ecartinit_{k}"]
        delta[:, i] = (delta[:, i] - bounds["min"]) / ((bounds["max"] - bounds["min"]) or 1)
    inputs = np.column_stack((smooth, delta, age / 100)).astype(np.float32)
    offsets = np.arange(info["longueur"]) - info["longueur"] + 1
    positions = np.maximum(0, np.arange(len(rows))[:, None] + offsets)
    return inputs[positions], tree


def _explain(booster, tree, columns):
    matrix = xgb.DMatrix(tree, feature_names=columns, nthread=1)
    contrib = booster.predict(matrix, pred_contribs=True).astype(float)
    raw = booster.predict(matrix)
    if not np.allclose(contrib.sum(axis=1), raw, atol=1e-4):
        raise RuntimeError("Décomposition XGBoost incohérente.")
    series = {}
    for t, vector in enumerate(contrib, 1):
        groups = {}
        for name, value in zip(columns, vector[:-1]):
            group = "0" if name == "time_cycles" else name.split("_")[1]
            groups[group] = groups.get(group, 0.) + float(value)
        series[str(t)] = groups
    return dict(series=series, base=float(contrib[-1, -1]), xgb=float(raw[-1]))


def analyze(ds, rows):
    """Prédit chaque préfixe indépendamment. Aucun score sans première mesure."""
    if len(rows) == 0:
        raise ValueError("Un premier relevé est nécessaire.")
    data = np.asarray(rows, dtype=float)
    if data.shape != (len(rows), 24) or not np.isfinite(data).all():
        raise ValueError("Chaque relevé doit contenir 3 réglages et 21 mesures finies.")
    with _LOCK, torch.inference_mode():
        cfg = _config(ds)
        booster, members, info = _models(ds)
        windows, tree = _prepare(ds, data, info)
        # Même largeur de lot (64) qu'en inférence directe. Aucun état partagé
        # entre exemples. Le dernier lot incomplet est complété par répétition.
        padded = np.pad(windows, ((0, -len(data) % 64), (0, 0), (0, 0)), mode="edge")
        batches = torch.from_numpy(padded).split(64)
        outputs = np.stack([torch.cat([net(batch) for batch in batches]).numpy()[:len(data)]
                            for net in members]).astype(float)
        outputs = np.maximum(0, outputs * 125)
        if not np.isfinite(outputs).all():
            raise ValueError("Mesures incompatibles avec les modèles.")
        return dict(pred=outputs.mean(axis=0).tolist(), members=outputs[:, -1].tolist(),
                    **_explain(booster, tree, cfg["feature_cols"]))


CSV_FIELDS = ["reference", "modele", "numero_serie", "prix_achat_eur", "vol",
              "altitude_ft", "mach", "manette_tra"] + [f"capteur_{i}" for i in range(1, 22)]


def _csv_row(record):
    ref, model, sn, price, flight, *fields = (x.strip() for x in record)
    ref, sn = ref.upper(), sn.upper()
    if not all(re.fullmatch(r"[A-Z0-9][A-Z0-9-]{1,31}", x) for x in (ref, sn)):
        raise ValueError("Référence ou numéro de série invalide (2 à 32 lettres, chiffres et tirets).")
    if model not in _MODELS:
        raise ValueError("Modèle absent du catalogue.")
    ds = _MODELS[model]
    price = _number(price, "Le prix d’achat")
    if not .01 <= price <= 1e9:
        raise ValueError("Le prix d’achat doit être compris entre 0,01 et 1 milliard d’euros.")
    if not re.fullmatch(r"[0-9]{1,4}", flight) or not 1 <= int(flight) <= 1000:
        raise ValueError("Le numéro de vol doit être un entier de 1 à 1 000.")
    values = [_number(v, key) for key, v in zip(CSV_FIELDS[5:], fields)]
    # Le CSV utilise des pieds. C-MAPSS utilise des milliers de pieds.
    values[0] /= 1000
    _check_measures(ds, values, CSV_FIELDS[5:])
    return dict(ref=ref, model=model, sn=sn, price=price, ds=ds), int(flight), values


# Colonnes de la saisie manuelle : 3 conditions de vol puis les 21 capteurs C-MAPSS.
# Chaque entrée : (code, libellé, unité). L'altitude est saisie en pieds comme dans le CSV.
MEASURE_COLUMNS = [
    ("Alt", "altitude", "ft"), ("Mach", "vitesse", "Mach"), ("TRA", "position de la manette", "%"),
    ("T2", "température entrée soufflante", "°R"),
    ("T24", "température sortie compresseur BP", "°R"),
    ("T30", "température sortie compresseur HP", "°R"),
    ("T50", "température sortie turbine BP", "°R"),
    ("P2", "pression entrée soufflante", "psia"),
    ("P15", "pression flux secondaire", "psia"),
    ("P30", "pression sortie compresseur HP", "psia"),
    ("Nf", "vitesse soufflante", "tr/min"),
    ("Nc", "vitesse cœur", "tr/min"),
    ("epr", "rapport de pressions moteur", ""),
    ("Ps30", "pression statique sortie compresseur HP", "psia"),
    ("phi", "débit carburant / pression statique", "pps/psi"),
    ("NRf", "vitesse corrigée soufflante", "tr/min"),
    ("NRc", "vitesse corrigée cœur", "tr/min"),
    ("BPR", "taux de dilution", ""),
    ("farB", "rapport carburant / air", ""),
    ("htBleed", "enthalpie air prélevé", ""),
    ("Nf_dmd", "consigne vitesse soufflante", "tr/min"),
    ("PCNfR_dmd", "consigne vitesse corrigée", "tr/min"),
    ("W31", "débit refroidissement turbine HP", "lbm/s"),
    ("W32", "débit refroidissement turbine BP", "lbm/s"),
]
MAX_MANUAL_FLIGHTS = 200


def _column(i):
    """Libellé lisible d'une colonne de mesure, avec son unité."""
    code, label, unit = MEASURE_COLUMNS[i]
    return f"{code} · {label}" + (f" ({unit})" if unit else "")


def _check_measures(ds, values, names):
    """Bornes d'un vol (altitude déjà en milliers de pieds) ; `names` libelle les colonnes."""
    lo, hi = _config(ds)["bounds"]
    for i, (name, val, low, high) in enumerate(zip(names, values, lo, hi)):
        margin = .5 * (high - low)
        if not low - margin <= val <= high + margin:
            k = 1000 if i == 0 else 1  # l'altitude se saisit en pieds, les bornes sont en milliers de pieds
            raise ValueError(f"{name} hors de la plage de mesures admise pour ce modèle "
                             f"(entre {round((low - margin) * k, 3):g} et {round((high + margin) * k, 3):g}).")
    if ds in (2, 4):
        for name, val, low, high in zip(names, values, (0, 0, 60), (42.01, .843, 100)):
            if not low <= val <= high:
                raise ValueError(f"{name} hors de la plage de vol admise (C-MAPSS).")


def parse_measures(model, rows):
    """Valide les mesures saisies à la main : une liste de vols de 24 valeurs.

    Chaque ligne est (altitude en pieds, Mach, TRA, 21 capteurs). Les cellules
    peuvent être du texte (virgule décimale acceptée). Les messages citent le vol
    et la colonne en cause. Retourne les relevés au format interne (altitude en
    milliers de pieds) avec le jeu de données du modèle.
    """
    if model not in _MODELS:
        raise ValueError("Modèle absent du catalogue.")
    ds = _MODELS[model]
    if not rows:
        raise ValueError("Saisissez au moins un vol.")
    if len(rows) > MAX_MANUAL_FLIGHTS:
        raise ValueError(f"Limite de {MAX_MANUAL_FLIGHTS} vols par saisie. Utilisez un fichier CSV pour plus.")
    out = []
    for n, row in enumerate(rows, 1):
        if len(row) != len(MEASURE_COLUMNS):
            raise ValueError(f"Vol {n} : {len(MEASURE_COLUMNS)} valeurs attendues "
                             f"(3 conditions de vol et 21 capteurs), {len(row)} reçues.")
        values = []
        for i, cell in enumerate(row):
            text = "" if cell is None else str(cell).strip()
            try:
                if not text:
                    raise ValueError
                values.append(_number(text, ""))
            except ValueError:
                raise ValueError(f"Vol {n} · {_column(i)} : saisissez un nombre.") from None
        values[0] /= 1000
        try:
            _check_measures(ds, values, [_column(i) for i in range(len(values))])
        except ValueError as exc:
            raise ValueError(f"Vol {n} · {exc}") from None
        out.append(values)
    return ds, out


def example_rows(model, count=MAX_MANUAL_FLIGHTS):
    """Vols réalistes pour « Remplir avec un exemple » : tranche d'un moteur NASA du modèle.

    Le donneur est tiré de façon déterministe ; la tranche de `count` vols (200 par défaut,
    la limite de la saisie) s'arrête 15 vols avant sa fin de vie et sert de vols 1 à `count`
    du moteur créé : la fiche montre un moteur usé, avec une courbe complète. Altitude en pieds.
    """
    _, data, _ = _bank(_MODELS[model])
    candidates = [i for i, d in enumerate(data) if len(d) >= count + 20]
    d = data[_pick(_MODELS[model], f"exemple/{model}", candidates)]
    # Fin de la tranche 15 vols avant la panne : un moteur proche du seuil d'alerte.
    end = len(d) - 15
    rows = d[end - count:end].tolist()
    for row in rows:
        row[0] *= 1000
    return rows


def parse_csv(data):
    """Import atomique au format français. Aucun enregistrement avant validation."""
    if len(data) > 10_000_000:
        raise ValueError("Le fichier dépasse 10 Mo.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Enregistrez le CSV en UTF-8.") from exc
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=";", strict=True)
    by_ref, serials = {}, set()
    try:
        if [v.strip() for v in next(reader, [])] != CSV_FIELDS:
            raise ValueError("En-tête incorrect. Utilisez le modèle CSV avec séparateur point-virgule.")
        for i, record in enumerate(reader, 1):
            if i > 10000:
                raise ValueError("Limite de 10 000 lignes par import.")
            if not record:
                continue
            if len(record) != len(CSV_FIELDS):
                raise ValueError(f"{len(CSV_FIELDS)} colonnes attendues.")
            metadata, flight, values = _csv_row(record)
            ref, sn = metadata["ref"], metadata["sn"]
            if ref not in by_ref:
                if len(by_ref) >= 50:
                    raise ValueError("Limite de 50 moteurs par import.")
                if sn in serials:
                    raise ValueError("Numéro de série attribué à deux références.")
                serials.add(sn)
                by_ref[ref] = dict(metadata, rows=[], profile=None)
            engine = by_ref[ref]
            if any(engine[k] != v for k, v in metadata.items()):
                raise ValueError(f"Modèle, numéro de série ou prix incohérent pour {ref}.")
            expected = 1 + len(engine["rows"])
            if flight != expected:
                raise ValueError(f"{ref} attend le vol {expected}. Vérifiez les doublons et les vols manquants.")
            engine["rows"].append(values)
    except csv.Error as exc:
        raise ValueError(f"Ligne {reader.line_num} illisible. Vérifiez les guillemets.") from exc
    except ValueError as exc:
        raise ValueError(f"Ligne {reader.line_num} · {exc}") from exc
    if not by_ref:
        raise ValueError("Aucune mesure dans le fichier.")
    return list(by_ref.values())
