"""Inférence Aero Predict à origine connue, sans cible ni apprentissage au service.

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


@lru_cache(maxsize=4)
def _observations(ds):
    """Banque de relevés par régime et âge observé, sans étiquette de panne."""
    with np.load(_ROOT / f"FD00{ds}.npz", allow_pickle=False) as archive:
        engines = [archive[k] for k in archive.files]
    ages = np.concatenate([np.arange(len(a)) for a in engines])
    data = np.vstack(engines)
    regimes = _regimes(ds, data[:, :3])
    groups = {}
    for regime in np.unique(regimes):
        idx = np.flatnonzero(regimes == regime)
        idx = idx[np.argsort(ages[idx], kind="stable")]
        groups[regime] = ages[idx], data[idx, 3:]
    return groups


def generate(ds, count, profile, seed, start=0):
    """Échantillonnage de vecteurs complets au régime le plus proche.

    Seuls les donneurs ayant au plus l'âge demandé sont éligibles. En dehors
    des âges disponibles, on rééchantillonne les dernières observations du
    régime. Cette simulation illustrative n'est pas un modèle physique.
    """
    if not isinstance(start, int) or not isinstance(count, int) or min(start, count) < 0:
        raise ValueError("Nombre de vols invalide.")
    p = validate_profile(profile, ds)
    settings = [p["altitude"] / 1000, p["mach"], p["power"]]
    regime = _regimes(ds, np.array([settings]))[0]
    ages, values = _observations(ds)[regime]
    result = []
    for t in range(start, start + count):
        last = ages.searchsorted(t, side="right")
        first = ages.searchsorted(max(0, ages[last - 1] - 4))
        digest = hashlib.blake2b(f"{ds}/{seed}/{settings}/{t}".encode(), digest_size=8).digest()
        idx = first + int.from_bytes(digest, "big") % int(last - first)
        result.append(settings + values[idx].tolist())
    return result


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
    selected = rows[:, [int(n.split("_")[1]) + 2 for n in names]]
    regimes = _regimes(ds, rows[:, :3])
    for regime in np.unique(regimes):
        lo = np.array(cfg["minimums"][str(regime)])
        span = np.array(cfg["maximums"][str(regime)]) - lo
        scale = 1 / np.where(span == 0, 1, span)
        mask = regimes == regime
        selected[mask] = selected[mask] * scale - lo * scale
    smooth = pd.DataFrame(selected).rolling(cfg["fenetre"], min_periods=1).mean().to_numpy()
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
    lo, hi = _config(ds)["bounds"]
    for name, val, low, high in zip(CSV_FIELDS[5:], values, lo, hi):
        margin = .5 * (high - low)
        if not low - margin <= val <= high + margin:
            raise ValueError(f"{name} hors de la plage de mesures admise pour ce modèle.")
    if ds in (2, 4) and not (0 <= values[0] <= 42.01 and 0 <= values[1] <= .843 and 60 <= values[2] <= 100):
        raise ValueError("Réglages de vol hors des plages C-MAPSS.")
    return dict(ref=ref, model=model, sn=sn, price=price, ds=ds), int(flight), values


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
