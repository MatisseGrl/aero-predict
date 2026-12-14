"""Règles de flotte et d'historique. Une action métier utilise une seule transaction."""

import json
from datetime import date, timedelta
from functools import lru_cache

from fastapi import HTTPException

from . import ml
from .storage import encode

# Valeurs centrales de l'étude R&D de l'équipe (13/12/2026), en euros. Hypothèses :
# LEAP-1B de la même famille que le LEAP-1A ; CFM56-5B (valeur « occasion » faute
# de prix neuf) et CFM56-7B (sans référence dans l'étude) alignés l'un sur l'autre.
PRODUCTS = {
    # Famille, type d'avion du scénario, prix de référence et jeu de mesures.
    "GEnx-1B": ("Boeing 787-9", 35_000_000, 4),
    "LEAP-1A": ("Airbus A320neo", 14_000_000, 4),
    "LEAP-1B": ("Boeing 737 MAX 8", 14_000_000, 3),
    "CFM56-7B": ("Boeing 737-800", 5_000_000, 2),
    "CFM56-5B": ("Airbus A320", 5_000_000, 1),
}
# Jour courant de la flotte à la création d'un compte, et vols par jour et par avion.
CLOCK = "2026-12-13"
PER_DAY = 2
# Plafond de vols ajoutés après l'historique d'origine, pour borner la base.
MAX_FLIGHTS = 730
DEMOS = {
    "skyway": ("SkyWay Airlines", ("4-103", "4-55", "4-2", "4-3", "4-4", "4-10")),
    "aerolease": ("AeroLease", ("1-82", "2-232")),
}


def maker(model):
    """Associe un constructeur à la référence commerciale du scénario."""
    return "GE Aerospace" if model == "GEnx-1B" else "CFM International"


def profile_for(ds, profile=None):
    """Valide les conditions demandées ou retient le premier profil du jeu."""
    if profile is None:
        default = next(p for p in ml.profiles() if p["ds"] == ds)
        profile = {k: default[k] for k in ("id", "altitude", "mach", "power")}
    return ml.validate_profile(profile, ds)


def event(db, owner, text):
    """Journal horodaté par SQLite, attaché au propriétaire de l'action."""
    db.execute("INSERT INTO events(owner,message) VALUES (?,?)", (owner, text))


def fetch_engine(db, owner, key):
    """Refuse de distinguer un moteur inconnu d'un moteur d'une autre organisation."""
    row = db.execute(
        "SELECT * FROM engines WHERE owner=? AND key=?", (owner, key)
    ).fetchone()
    if not row:
        raise HTTPException(404, "Moteur introuvable.")
    return row


def readings(db, owner, key, original_only=False):
    """Retourne les mesures originales en premier et les prolongements à la suite."""
    rows = db.execute(
        """SELECT measures FROM readings WHERE owner=? AND key=?
                         AND (simulated=0 OR ?) ORDER BY cycle""",
        (owner, key, not original_only),
    )
    return [json.loads(row[0]) for row in rows]


def record(db, owner, key, rows, report, start=0, simulated=False):
    """Insère les seules observations nouvelles sans écraser un résultat antérieur."""
    db.executemany(
        "INSERT INTO readings(owner,key,cycle,simulated,measures) VALUES (?,?,?,?,?)",
        (
            (owner, key, i, simulated, encode(row))
            for i, row in enumerate(rows, start + 1)
        ),
    )
    # Le dernier rapport inclut tout l'historique des prévisions. Garder la version
    # de départ pour le retour à l'origine et un seul rapport simulé par moteur.
    if simulated:
        db.execute(
            "DELETE FROM predictions WHERE owner=? AND key=? AND simulated=1",
            (owner, key),
        )
    db.execute(
        "INSERT INTO predictions(owner,key,cycle,simulated,result) VALUES (?,?,?,?,?)",
        (owner, key, start + len(rows), simulated, encode(report)),
    )


def analyze(ds, rows):
    """Filtre explicitement la sortie pour exclure les cibles de référence."""
    result = ml.analyze(ds, rows)
    if len(result["pred"]) != len(rows) or len(result["members"]) != 5:
        raise HTTPException(
            503, "Calcul incomplet. Les mesures n’ont pas été modifiées."
        )
    return {k: result[k] for k in ("pred", "members", "series", "base", "xgb")}


@lru_cache(maxsize=8)
def prepared(key):
    """N'exécute qu'une fois le calcul initial des moteurs fixes de démonstration."""
    ds = int(key[0])
    rows = ml.seed(key)
    return rows, analyze(ds, rows)


def revisions(db, owner, key):
    """Révisions d'un moteur, par numéro de vol croissant."""
    rows = db.execute(
        "SELECT cycle,day FROM revisions WHERE owner=? AND key=? ORDER BY cycle",
        (owner, key),
    )
    return [{"cycle": c, "kind": "revision", "day": d} for c, d in rows]


def analyze_history(ds, rows, cuts, reuse=None):
    """Estimations de tout l'historique, en repartant à zéro après chaque révision.

    `cuts` liste les vols effectués avant chaque révision (croissants). Chaque
    tronçon est analysé seul, comme un moteur neuf, et les résultats sont mis
    bout à bout ; les clés de `series` restent les numéros de vol globaux.
    `reuse` (dernier rapport enregistré) évite de recalculer les tronçons clos.
    """
    bounds = [0] + sorted({c for c in cuts if 0 < c < len(rows)}) + [len(rows)]
    segments = list(zip(bounds, bounds[1:]))
    if len(segments) == 1:
        return analyze(ds, rows)
    pred, series = [], {}
    if reuse and len(reuse["pred"]) >= segments[-1][0]:
        first = segments[-1][0]
        pred = list(reuse["pred"][:first])
        series = {k: v for k, v in reuse["series"].items() if int(k) <= first}
        segments = segments[-1:]
    for start, stop in segments:
        part = analyze(ds, rows[start:stop])
        pred += part["pred"]
        series.update({str(start + int(t)): g for t, g in part["series"].items()})
    return dict(part, pred=pred, series=series)


def latest_report(db, owner, key, original_only=False):
    """Dernier rapport enregistré du moteur (reçu de préférence), ou None.

    `original_only` ne regarde que le rapport de l'historique d'origine.
    """
    row = db.execute(
        """SELECT result FROM predictions WHERE owner=? AND key=?
           AND (simulated=0 OR ?) ORDER BY simulated DESC,cycle DESC LIMIT 1""",
        (owner, key, not original_only),
    ).fetchone()
    return json.loads(row[0]) if row else None


def is_grounded(meta, n, since, pred):
    """Fin de vie sans révision : trajectoire donneuse épuisée ou RUL estimée nulle."""
    donor = meta.get("donor")
    if donor and donor["pos"] >= donor["len"]:
        return True
    return n > since and bool(pred) and pred[-1] <= 0


def used_donors(db, owner, key):
    """Numéros des donneurs déjà attribués aux autres moteurs du compte."""
    units = set()
    for (data,) in db.execute(
        "SELECT metadata FROM engines WHERE owner=? AND key<>?", (owner, key)
    ):
        donor = json.loads(data).get("donor")
        if donor:
            units.add(donor["unit"])
    return units


def begin_donor(ds, key, rows, last, exclude=()):
    """Donneur et position de départ d'un moteur à partir de son historique d'origine.

    Moteur sans relevé : début de vie d'un donneur tiré de la clé. Sinon le donneur
    et la position viennent de la ressemblance des derniers relevés, la vie restante
    étant l'estimation `last` des modèles (jamais une vraie durée de vie).
    """
    if not rows:
        return ml.healthy_donor(ds, key, exclude=exclude)
    return ml.match_donor(ds, rows, last, exclude)


def initial_donor(db, owner, key, meta):
    """Donneur de l'état initial, calculé sur les seuls relevés d'origine."""
    original = readings(db, owner, key, True)
    report = latest_report(db, owner, key, True)
    last = report["pred"][-1] if report and report["pred"] else 0
    donor = begin_donor(meta["ds"], key, original, last, used_donors(db, owner, key))
    return donor, len(original)


def attach_offset(db, owner, key, meta, flown):
    """Décalage de raccord d'un moteur enregistré sans décalage ; True si `meta` change.

    `flown` : vols déjà reçus depuis l'historique d'origine. Sans vol reçu, le décalage
    se calcule depuis l'état d'origine (donneur `donor0` et relevés d'origine), de façon
    déterministe. Avec des vols déjà enregistrés sans décalage, ils restent inchangés :
    décalage nul (marque `sansdecalage`), calculé à la prochaine remise à zéro.
    """
    donor0 = meta["donor0"]
    if "off" in donor0 and (flown or not meta.get("sansdecalage")):
        return False
    if flown:
        donor0["off"] = ml.no_offset(meta["ds"])
        meta["sansdecalage"] = True
        return True
    donor0["off"] = ml.raccord_offset(meta["ds"], readings(db, owner, key, True), donor0)
    # Le décalage ne concerne que le donneur d'origine : après une révision posée à
    # n0 + 1, le donneur courant est celui du tronçon « comme neuf », il reste sans décalage.
    if not any(r["cycle"] > meta["n0"] for r in revisions(db, owner, key)):
        meta["donor"] = dict(meta["donor"], off=donor0["off"])
    meta.pop("sansdecalage", None)
    return True


def ensure_donor(db, owner, key, meta, rows, report):
    """Rattache à un donneur un moteur créé avant l'arrivée des trajectoires cohérentes."""
    changed = False
    if "donor" not in meta:
        donor0, origin = initial_donor(db, owner, key, meta)
        # `donor` est une copie distincte, avancée des vols déjà reçus depuis l'origine.
        meta["donor0"] = donor0
        meta["donor"] = dict(donor0, pos=min(donor0["pos"] + len(rows) - origin, donor0["len"]))
        changed = True
    else:
        changed = attach_offset(db, owner, key, meta, len(rows) - meta["n0"])
    if changed:
        db.execute(
            "UPDATE engines SET metadata=? WHERE owner=? AND key=?",
            (encode(meta), owner, key),
        )


def clock(db, owner):
    """Réglages du compte, avec l'horloge de flotte et le rythme par défaut."""
    account = db.execute("SELECT settings FROM accounts WHERE id=?", (owner,)).fetchone()
    return {"clock": CLOCK, "clockStart": CLOCK, "perDay": PER_DAY, **json.loads(account[0])}


def mark_created(db, owner, name):
    """Date au jour de la flotte une création (moteur, avion, paire, intervention) pour le retour dans le temps."""
    params = clock(db, owner)
    params.setdefault("created", {})[name] = params["clock"]
    db.execute("UPDATE accounts SET settings=? WHERE id=?", (encode(params), owner))


def reset_operations(db, owner):
    """Après un changement des relevés du 4-103, la décision de contrôle est reprise."""
    ops = json.loads(
        db.execute("SELECT operations FROM accounts WHERE id=?", (owner,)).fetchone()[0]
    )
    ops["ops"].update(step=0, inspection="", part="")
    db.execute("UPDATE accounts SET operations=? WHERE id=?", (encode(ops), owner))


# Correspondance fictive V3, sans fichier de référence ni durée de vie cible.
DEMO_METADATA = {
    "4-103": ("GEnx-1B", "744103"),
    "4-55": ("GEnx-1B", "744055"),
    "4-2": ("LEAP-1A", "744002"),
    "4-3": ("LEAP-1A", "744003"),
    "4-4": ("LEAP-1A", "744004"),
    "4-10": ("LEAP-1A", "744010"),
    "1-82": ("CFM56-5B", "741082"),
    # Moteur B de la démo : Dataset 2 (six régimes de vol), moteur de test n° 232.
    "2-232": ("CFM56-5B", "742232"),
}


def settings():
    """Valeurs initiales du compte : budget, horloge de flotte et vols par jour."""
    return {
        "price": 5_000_000,
        "budget": 25_000,
        "perLeg": 1800,
        "compact": False,
        "clock": CLOCK,
        "clockStart": CLOCK,
        "perDay": PER_DAY,
    }


def operations():
    """L'état du scénario d'inspection est indépendant des données de calcul."""
    return {
        "ticket": 0,
        "note": "",
        "review": "",
        "ops": {"step": 0, "inspection": "", "part": "", "log": []},
    }


def user(row):
    """Sélection explicite des seules données d'identité exposées au client."""
    return {
        "id": row["id"],
        "company": row["company"],
        "name": row["name"],
        "email": row["email"],
        "kind": row["demo"] or "private",
    }


def state(db, owner, created=None):
    """Assemble un instantané cohérent dans la transaction de lecture ou d'écriture."""
    account = db.execute("SELECT * FROM accounts WHERE id=?", (owner,)).fetchone()
    # Les comptes antérieurs à l'horloge de flotte reçoivent les valeurs par défaut.
    params = {
        "clock": CLOCK,
        "clockStart": CLOCK,
        "perDay": PER_DAY,
        **json.loads(account["settings"]),
    }
    engines = {}
    engine_query = """SELECT e.*,o.digest,p.result,p.cycle
                      FROM engines e LEFT JOIN originals o USING(owner,key)
                      LEFT JOIN predictions p ON p.rowid=(
                          SELECT rowid FROM predictions
                          WHERE owner=e.owner AND key=e.key ORDER BY simulated DESC,cycle DESC LIMIT 1)
                      WHERE e.owner=? ORDER BY e.rowid"""
    revised = {}
    for row in db.execute(
        "SELECT key,cycle,day FROM revisions WHERE owner=? ORDER BY cycle", (owner,)
    ):
        revised.setdefault(row["key"], []).append(
            {"cycle": row["cycle"], "kind": "revision", "day": row["day"]}
        )
    for row in db.execute(engine_query, (owner,)):
        # Le donneur est un détail interne : il n'est jamais exposé au client.
        data = json.loads(row["metadata"])
        meta = {k: v for k, v in data.items() if k not in ("donor", "donor0", "revdonors", "sansdecalage")}
        reference = PRODUCTS[row["model"]][1]
        # Le prix saisi (achat) reste affiché ; la valeur se calcule toujours sur le
        # prix de référence du modèle, quelle que soit l'origine du moteur.
        price = reference if data["source"] == "seed" and not data.get("customPrice") else row["price"]
        report = (
            json.loads(row["result"])
            if row["result"]
            else {"pred": [], "members": [], "series": {}, "base": None, "xgb": None}
        )
        n = row["cycle"] or 0
        history = revised.get(row["key"], [])
        since = history[-1]["cycle"] - 1 if history else 0
        grounded = is_grounded(data, n, since, report["pred"])
        engines[row["key"]] = dict(
            **meta,
            **report,
            key=row["key"],
            ref=row["ref"],
            sn=row["serial"],
            model=row["model"],
            maker=maker(row["model"]),
            price=price,
            valuationPrice=reference,
            n=n,
            import_id=row["digest"],
            events=history,
            since=since,
            grounded=grounded,
            # Plafond de vols reçus atteint : l'avion cesse d'avancer sans être en fin de vie.
            capped=n - data.get("n0", 0) >= MAX_FLIGHTS,
            # Vols restants pour l'interface : 0 en fin de vie (jamais l'estimation brute).
            remaining=0 if grounded else (report["pred"][-1] if report["pred"] else None),
        )
    aircraft = []
    flights = {}
    for plane in db.execute(
        "SELECT * FROM planes WHERE owner=? ORDER BY rowid", (owner,)
    ):
        aircraft.append(
            {
                "registration": plane["reg"],
                "type": plane["type"],
                "left": plane["lhs"],
                "right": plane["rhs"],
            }
        )
        flights[plane["reg"]] = []
    for row in db.execute(
        "SELECT * FROM flights WHERE owner=? ORDER BY departure", (owner,)
    ):
        flights[row["reg"]].append(json.loads(row["payload"]))
    imports = db.execute(
        """SELECT digest AS id,filename,created_at,count(*) AS count
                            FROM uploads JOIN originals USING(owner,digest) WHERE owner=?
                            GROUP BY digest ORDER BY created_at DESC""",
        (owner,),
    )
    interventions = db.execute(
        "SELECT payload FROM interventions WHERE owner=? ORDER BY rowid DESC", (owner,)
    )
    events = db.execute(
        "SELECT created,message FROM events WHERE owner=? ORDER BY id DESC LIMIT 200",
        (owner,),
    )
    result = {
        "user": user(account),
        "settings": params,
        "clock": params["clock"],
        # Premier jour de la flotte : le retour dans le temps ne va pas plus loin.
        "clockStart": params["clockStart"],
        "perDay": params["perDay"],
        "operations": json.loads(account["operations"]),
        "engines": engines,
        "aircraft": aircraft,
        "flights": flights,
        "imports": [dict(row) for row in imports],
        "interventions": [json.loads(row[0]) for row in interventions],
        "events": [dict(row) for row in events],
    }
    if created:
        result["created"] = created
    return result


def add_engine(
    db, owner, key, source, model, ref, sn, price, ds, profile, rows, report=None,
    donor=None,
):
    """Conserve le point de départ même pour un achat sans mesure ni prédiction.

    Le moteur est rattaché dès la création à un donneur NASA : `donor` s'il est
    fourni (historique tiré de ce donneur), sinon celui qui prolonge au mieux
    l'historique, ou le début de vie d'un donneur pour un moteur sans relevé.
    """
    if model not in PRODUCTS:
        raise HTTPException(422, "Modèle inconnu.")
    if rows and report is None:
        report = analyze(ds, rows)
    if donor is None:
        donor = begin_donor(
            ds, key, rows, report["pred"][-1] if rows else 0,
            used_donors(db, owner, key),
        )
    if db.execute("SELECT count(*) FROM engines WHERE owner=?", (owner,)).fetchone()[0] >= 60:
        raise HTTPException(422, "Limite atteinte : 60 moteurs par compte.")
    metadata = {
        "source": source,
        "n0": len(rows),
        "ds": ds,
        "profile": profile_for(ds, profile),
        # `donor0` est l'état initial restauré par la remise à zéro.
        "donor": donor,
        "donor0": dict(donor),
    }
    db.execute(
        "INSERT INTO engines(owner,key,ref,serial,model,price,metadata) VALUES (?,?,?,?,?,?,?)",
        (owner, key, ref, sn, model, price, encode(metadata)),
    )
    if rows:
        record(db, owner, key, rows, report)
    mark_created(db, owner, f"le moteur {ref}")
    event(db, owner, f"Moteur {ref} ajouté à la flotte.")


def pair(db, owner, registration):
    """Lit une paire complète ou refuse l'opération."""
    plane = db.execute(
        "SELECT * FROM planes WHERE owner=? AND reg=?", (owner, registration)
    ).fetchone()
    if not plane:
        raise HTTPException(404, "Avion introuvable.")
    return plane


def assign(db, owner, registration, kind, left, right, replace=False):
    """L'insertion et le remplacement posent les deux moteurs en une seule écriture."""
    if left == right:
        raise HTTPException(422, "Sélectionnez deux moteurs distincts.")
    first = fetch_engine(db, owner, left)
    second = fetch_engine(db, owner, right)
    model = first["model"]
    if second["model"] != model or PRODUCTS[model][0] != kind:
        raise HTTPException(
            422,
            "Les deux moteurs doivent être du même modèle et compatibles avec l’avion.",
        )
    # Les jeux 1/3 supposent un régime fixe. Les jeux 2/4 autorisent des
    # changements de régime. Un appareil doit pouvoir suivre un même profil.
    if (
        json.loads(first["metadata"])["ds"] % 2
        != json.loads(second["metadata"])["ds"] % 2
    ):
        raise HTTPException(
            422,
            "Associez deux moteurs à régime fixe ou deux moteurs à régime variable.",
        )
    if replace:
        db.execute(
            "UPDATE planes SET lhs=?,rhs=? WHERE owner=? AND reg=?",
            (left, right, owner, registration),
        )
    else:
        db.execute(
            "INSERT INTO planes(owner,reg,type,model,lhs,rhs) VALUES (?,?,?,?,?,?)",
            (owner, registration, kind, model, left, right),
        )
    mark_created(db, owner, f"l’avion {registration}")
    event(db, owner, f"{registration} · gauche {first['ref']}, droit {second['ref']}.")


def fly(db, owner, keys, wanted, strict, when, profile=None, initiator=None):
    """Fait voler ensemble les moteurs `keys` : chacun reçoit les relevés suivants de son donneur.

    Les moteurs d'un même avion avancent du même nombre de vols, borné par la
    trajectoire la plus courte. Un moteur en fin de vie (`grounded`) immobilise
    son avion : refus 409 si `strict`, sinon aucun vol. Retourne le nombre de
    vols effectués. Chaque relevé passe par les cinq LSTM (inférence réelle).
    `when(i)` donne le jour de flotte (AAAA-MM-JJ) du i-ème vol effectué, conservé
    pour pouvoir ramener la flotte à une date antérieure.
    """
    engines = []
    for motor in keys:
        row = fetch_engine(db, owner, motor)
        meta = json.loads(row["metadata"])
        previous = readings(db, owner, motor)
        report = latest_report(db, owner, motor)
        ensure_donor(db, owner, motor, meta, previous, report)
        cuts = [r["cycle"] - 1 for r in revisions(db, owner, motor)]
        since = cuts[-1] if cuts else 0
        pred = report["pred"] if report else []
        if is_grounded(meta, len(previous), since, pred):
            if strict:
                raise HTTPException(
                    409,
                    f"Le moteur {row['ref']} est en fin de vie : envoyez-le en révision "
                    "avant de poursuivre les vols.",
                )
            return 0
        engines.append((motor, row, meta, previous, report, cuts))
    flights = min(
        [wanted] + [meta["donor"]["len"] - meta["donor"]["pos"] for _, _, meta, *_ in engines]
    )
    # Plafond de vols reçus par moteur : refus net pour un vol demandé à la main,
    # simple immobilisation de l'avion (l'horloge continue) pour l'avance du temps.
    for motor, row, meta, previous, report, cuts in engines:
        room = meta["n0"] + MAX_FLIGHTS - len(previous)
        if flights > room:
            if strict:
                raise HTTPException(
                    422,
                    f"Limite de {MAX_FLIGHTS} vols reçus pour {row['ref']}. "
                    "Revenez au point de départ pour rejouer.",
                )
            flights = max(room, 0)
    if not flights:
        return 0
    for motor, row, meta, previous, report, cuts in engines:
        ds = meta["ds"]
        if profile and motor == initiator:
            # Mémorisé comme réglage nominal : les régimes réels viennent du donneur.
            meta["profile"] = profile_for(ds, profile)
        generated = ml.next_rows(ds, meta["donor"], flights)
        if len(generated) != flights:
            raise HTTPException(503, "Relevés incomplets. Aucun vol ajouté.")
        result = analyze_history(ds, previous + generated, cuts, report)
        record(db, owner, motor, generated, result, len(previous), True)
        db.executemany(
            "INSERT INTO flight_days(owner,key,cycle,day) VALUES (?,?,?,?)",
            (
                (owner, motor, len(previous) + i, when(i))
                for i in range(1, flights + 1)
            ),
        )
        meta["donor"]["pos"] += flights
        db.execute(
            "UPDATE engines SET metadata=? WHERE owner=? AND key=?",
            (encode(meta), owner, motor),
        )
    if "4-103" in keys and flights:
        reset_operations(db, owner)
    return flights


def movement(db, owner, key, count, profile=None):
    """Avance ou réinitialise tous les moteurs de l'appareil en une transaction."""
    plane = db.execute(
        "SELECT lhs,rhs FROM planes WHERE owner=? AND ? IN (lhs,rhs)", (owner, key)
    ).fetchone()
    keys = list(plane) if plane else [key]
    fetch_engine(db, owner, key)
    if count:
        today = clock(db, owner)["clock"]
        flights = fly(db, owner, keys, count, True, lambda i: today, profile, key)
        for motor in keys:
            ref = fetch_engine(db, owner, motor)["ref"]
            event(db, owner, f"{ref} · {flights} vol(s) reçu(s).")
        return
    for motor in keys:
        row = fetch_engine(db, owner, motor)
        meta = json.loads(row["metadata"])
        # La suppression en cascade ne concerne que les résultats simulés.
        db.execute(
            "DELETE FROM readings WHERE owner=? AND key=? AND simulated=1",
            (owner, motor),
        )
        db.execute(
            "DELETE FROM flight_days WHERE owner=? AND key=?", (owner, motor)
        )
        meta.pop("revdonors", None)
        # Les révisions postérieures à l'historique d'origine disparaissent aussi.
        db.execute(
            "DELETE FROM revisions WHERE owner=? AND key=? AND cycle>?",
            (owner, motor, meta["n0"]),
        )
        if "donor0" not in meta:
            # Moteur antérieur aux trajectoires : état initial recalculé depuis l'origine.
            meta["donor0"] = initial_donor(db, owner, motor, meta)[0]
        else:
            # Plus aucun vol reçu : un moteur d'avant le raccord continu reçoit son décalage.
            attach_offset(db, owner, motor, meta, 0)
        meta["donor"] = dict(meta["donor0"])
        db.execute(
            "UPDATE engines SET metadata=? WHERE owner=? AND key=?",
            (encode(meta), owner, motor),
        )
        event(db, owner, f"{row['ref']} · retour à l’historique d’origine.")
    if "4-103" in keys:
        reset_operations(db, owner)


def repair(db, owner, key):
    """Révision manuelle : le moteur repart en bonne santé au vol suivant.

    La révision est enregistrée au vol n+1 (jour courant de la flotte) et le
    moteur bascule sur le début de vie d'un autre donneur. Les estimations
    seront recalculées à partir des seuls relevés postérieurs.
    """
    row = fetch_engine(db, owner, key)
    meta = json.loads(row["metadata"])
    flown = len(readings(db, owner, key))
    if not flown:
        raise HTTPException(400, "Ce moteur n’a encore effectué aucun vol : rien à réviser.")
    if db.execute(
        "SELECT 1 FROM revisions WHERE owner=? AND key=? AND cycle=?",
        (owner, key, flown + 1),
    ).fetchone():
        raise HTTPException(409, "Ce moteur vient d’être révisé : aucun vol depuis.")
    today = clock(db, owner)["clock"]
    db.execute(
        "INSERT INTO revisions(owner,key,cycle,day) VALUES (?,?,?,?)",
        (owner, key, flown + 1, today),
    )
    meta["donor"] = ml.healthy_donor(
        meta["ds"], f"{key}/{flown + 1}", exclude=used_donors(db, owner, key)
    )
    # Donneur du tronçon, gardé pour retrouver le même rejeu après un retour dans le temps.
    meta.setdefault("revdonors", {})[str(flown + 1)] = dict(meta["donor"])
    db.execute(
        "UPDATE engines SET metadata=? WHERE owner=? AND key=?",
        (encode(meta), owner, key),
    )
    event(db, owner, f"{row['ref']} · révision effectuée le {today}, moteur remis en état.")
    if key == "4-103":
        reset_operations(db, owner)


def advance(db, owner, days=None, until=None):
    """Fait avancer le temps : chaque avion libre vole `perDay` vols par jour.

    Les deux moteurs d'un avion avancent ensemble ; un avion dont un moteur est
    en fin de vie reste au sol, comme tout moteur non monté. Une seule transaction.
    """
    params = clock(db, owner)
    today = date.fromisoformat(params["clock"])
    if until is not None:
        try:
            days = (date.fromisoformat(until) - today).days
        except ValueError:
            raise HTTPException(422, "Date invalide (AAAA-MM-JJ).") from None
        if not 1 <= days <= 31:
            raise HTTPException(
                422, "La date doit être postérieure au jour courant, à 31 jours au plus."
            )
    per_day = max(params["perDay"], 1)
    wanted = days * params["perDay"]
    planes = db.execute(
        "SELECT reg,lhs,rhs FROM planes WHERE owner=? ORDER BY rowid", (owner,)
    ).fetchall()
    flown, grounded = 0, []
    for plane in planes:
        count = fly(
            db, owner, [plane["lhs"], plane["rhs"]], wanted, False,
            lambda i: (today + timedelta(days=-(-i // per_day))).isoformat(),
        )
        flown += count
        if not count:
            grounded.append(plane["reg"])
    today += timedelta(days=days)
    params["clock"] = today.isoformat()
    db.execute(
        "UPDATE accounts SET settings=? WHERE id=?", (encode(params), owner)
    )
    note = f" Au sol : {', '.join(grounded)}." if grounded else ""
    event(db, owner, f"Flotte au {params['clock']} · {flown} vol(s) effectué(s).{note}")


def rewind(db, owner, until):
    """Ramène la flotte au jour `until` (de clockStart à la veille du jour courant).

    Les vols reçus après cette date sont retirés avec leurs estimations, les
    révisions datées après elle sont annulées, chaque donneur retrouve sa position
    et l'horloge revient à `until` : « Jour suivant » rejoue les mêmes relevés.
    Les vols sans jour enregistré (anciens comptes) datent d'avant l'horloge : ils sont
    conservés. Une seule transaction.
    """
    params = clock(db, owner)
    today = date.fromisoformat(params["clock"])
    first = date.fromisoformat(params["clockStart"])
    try:
        target = date.fromisoformat(until)
    except ValueError:
        raise HTTPException(422, "Date invalide (AAAA-MM-JJ).") from None
    if not first <= target < today:
        raise HTTPException(
            422,
            f"Choisissez une date entre le {first.isoformat()} et la veille du "
            f"jour courant ({today.isoformat()}).",
        )
    later = [n for n, d in params.get("created", {}).items() if d > until]
    if later:
        raise HTTPException(
            422,
            f"Retour impossible au {until} : {', '.join(sorted(later))} "
            "ajouté ou modifié après cette date.",
        )
    per_day = max(params["perDay"], 1)
    changed = []
    for row in db.execute(
        "SELECT * FROM engines WHERE owner=? ORDER BY rowid", (owner,)
    ).fetchall():
        key, meta = row["key"], json.loads(row["metadata"])
        n0 = meta["n0"]
        cycles = [
            r[0]
            for r in db.execute(
                "SELECT cycle FROM readings WHERE owner=? AND key=? AND simulated=1 ORDER BY cycle",
                (owner, key),
            )
        ]
        dated = dict(
            db.execute(
                "SELECT cycle,day FROM flight_days WHERE owner=? AND key=?", (owner, key)
            ).fetchall()
        )
        kept = n0
        for cycle in cycles:
            # Un vol sans jour enregistré date d'avant l'horloge : il reste au premier jour.
            day = dated.get(cycle) or params["clockStart"]
            if day > until:
                break
            kept = cycle
        total = n0 + len(cycles)
        revs = revisions(db, owner, key)
        # Une révision postérieure à la date, ou posée après un vol retiré, est annulée.
        gone = {r["cycle"] for r in revs if r["day"] > until or r["cycle"] > kept + 1}
        if kept == total and not gone:
            continue
        changed.append(key)
        db.execute(
            "DELETE FROM readings WHERE owner=? AND key=? AND simulated=1 AND cycle>?",
            (owner, key, kept),
        )
        db.execute(
            "DELETE FROM flight_days WHERE owner=? AND key=? AND cycle>?", (owner, key, kept)
        )
        for cycle in gone:
            db.execute(
                "DELETE FROM revisions WHERE owner=? AND key=? AND cycle=?",
                (owner, key, cycle),
            )
        left = [r["cycle"] for r in revs if r["cycle"] not in gone]
        saved = meta.get("revdonors", {})
        if "donor0" not in meta:
            meta["donor0"] = initial_donor(db, owner, key, meta)[0]
        if not left:
            donor = dict(meta["donor0"])
            donor["pos"] += kept - n0
        elif not gone:
            donor = dict(meta["donor"])
            donor["pos"] -= total - kept
        else:
            start = left[-1]
            donor = dict(
                saved.get(str(start))
                # shortcut: révision d'avant le suivi des donneurs, donneur refait sans exclusion.
                or ml.healthy_donor(meta["ds"], f"{key}/{start}")
            )
            donor["pos"] += kept - (start - 1)
        donor["pos"] = max(0, min(donor["pos"], donor["len"]))
        meta["donor"] = donor
        meta["revdonors"] = {k: v for k, v in saved.items() if int(k) in left}
        db.execute(
            "UPDATE engines SET metadata=? WHERE owner=? AND key=?",
            (encode(meta), owner, key),
        )
        if kept > n0:
            # Estimation refaite sur les relevés conservés : même résultat qu'au jour visé.
            report = analyze_history(
                meta["ds"], readings(db, owner, key), [c - 1 for c in left]
            )
            record(db, owner, key, [], report, kept, True)
        event(db, owner, f"{row['ref']} · retour au {until}.")
    params["clock"] = until
    db.execute("UPDATE accounts SET settings=? WHERE id=?", (encode(params), owner))
    if "4-103" in changed:
        reset_operations(db, owner)
    event(db, owner, f"Flotte ramenée au {until}.")


def next_identity(db, owner):
    """Référence et numéro de série lisibles, libres dans le compte (AP-001, SN-100001)."""
    taken = {
        v.upper()
        for row in db.execute("SELECT ref,serial FROM engines WHERE owner=?", (owner,))
        for v in row
    }
    n = db.execute("SELECT count(*) FROM engines WHERE owner=?", (owner,)).fetchone()[0]
    while True:
        n += 1
        ref, sn = f"AP-{n:03d}", f"SN-{100_000 + n}"
        if ref not in taken and sn not in taken:
            return ref, sn


def recalculate(db, owner, key):
    """Recalcule sur les seules lignes du compte, au dernier vol disponible."""
    engine = fetch_engine(db, owner, key)
    rows = readings(db, owner, key)
    if not rows:
        raise HTTPException(422, "Ajoutez un premier vol avant de lancer un calcul.")
    meta = json.loads(engine["metadata"])
    cuts = [r["cycle"] - 1 for r in revisions(db, owner, key)]
    report = analyze_history(meta["ds"], rows, cuts)
    db.execute(
        """UPDATE predictions SET result=? WHERE owner=? AND key=? AND simulated=? AND cycle=?""",
        (encode(report), owner, key, len(rows) > meta["n0"], len(rows)),
    )
    event(db, owner, f"{engine['ref']} · estimation recalculée au vol {len(rows)}.")


def add_rotation(db, owner, reg, day, code, num, out, land, back, end):
    """Planifie les deux trajets dans le mois du scénario, en heures de Paris."""
    pair(db, owner, reg)
    if code not in [
        "LYS",
        "BCN",
        "NCE",
        "TLS",
        "MAD",
        "LHR",
        "FCO",
        "MRS",
        "AMS",
        "BER",
        "LIS",
        "VIE",
        "ATH",
        "ARN",
        "DUB",
        "OPO",
        "OSL",
        "BUD",
        "WAW",
        "AGP",
        "HEL",
        "ATL",
    ]:
        raise HTTPException(422, "Destination inconnue.")
    return_day = day + (code == "ATL")
    if return_day > 31 or not (
        out < land and back < end and (day < return_day or land < back)
    ):
        raise HTTPException(
            422, "Vérifiez l’ordre des horaires et les dates de décembre 2026."
        )
    start, finish = f"{day:02d} {out}", f"{return_day:02d} {end}"
    if db.execute(
        "SELECT 1 FROM flights WHERE owner=? AND abs(CAST(number AS INTEGER)-?)<2",
        (owner, num),
    ).fetchone():
        raise HTTPException(409, "Un numéro de vol est déjà utilisé.")
    if db.execute(
        "SELECT 1 FROM flights WHERE owner=? AND reg=? AND departure<? AND arrival>?",
        (owner, reg, finish, start),
    ).fetchone():
        raise HTTPException(
            409, "Un vol est déjà prévu pour cet appareil sur ce créneau."
        )
    entry = {
        "day": day,
        "code": code,
        "num": num,
        "out": out,
        "land": land,
        "back": back,
        "end": end,
    }
    db.execute(
        "INSERT INTO flights(owner,number,reg,departure,arrival,payload) VALUES (?,?,?,?,?,?)",
        (owner, str(num), reg, start, finish, encode(entry)),
    )
    event(
        db, owner, f"{reg} · vols {num} et {num + 1} programmés vers {code} et retour."
    )


def seed_demo(db, owner, kind):
    """Recrée la flotte de présentation avec les heures et numéros de la V3."""
    prefix = "SW" if kind == "skyway" else "AL"
    for key in DEMOS[kind][1]:
        model, sn = DEMO_METADATA[key]
        ref = f"{prefix}-{int(key.split('-')[1]):03d}"
        rows, result = prepared(key)
        add_engine(
            db,
            owner,
            key,
            "seed",
            model,
            ref,
            sn,
            PRODUCTS[model][1],
            int(key[0]),
            None,
            rows,
            result,
        )
    if kind != "skyway":
        return
    assign(db, owner, "F-SKYA", "Boeing 787-9", "4-103", "4-55")
    assign(db, owner, "F-SKYB", "Airbus A320neo", "4-2", "4-3")
    assign(db, owner, "F-SKYC", "Airbus A320neo", "4-4", "4-10")
    for j in range(6):
        add_rotation(
            db,
            owner,
            "F-SKYA",
            14 + 2 * j,
            "ATL",
            401 + 2 * j,
            "10:30",
            "20:00",
            "00:30",
            "09:00",
        )
    for flight in [
        ("F-SKYB", 14, "FCO", 121, "08:30", "10:40", "12:10", "14:20"),
        ("F-SKYB", 16, "MRS", 123, "07:35", "09:05", "10:40", "12:10"),
        ("F-SKYB", 18, "AMS", 125, "09:10", "10:30", "11:50", "13:10"),
        ("F-SKYC", 15, "BER", 151, "07:50", "09:35", "11:20", "13:05"),
        ("F-SKYC", 17, "LIS", 153, "07:00", "09:40", "11:40", "14:20"),
        ("F-SKYC", 19, "VIE", 155, "09:00", "10:55", "12:35", "14:30"),
    ]:
        add_rotation(db, owner, *flight)
    for code, key, title, day, cost in [
        ("INT-082", "4-4", "Inspection visuelle", "2026-12-02", 3500),
        ("INT-088", "4-2", "Contrôle des capteurs", "2026-12-08", 5500),
    ]:
        entry = {
            "id": code,
            "key": key,
            "title": title,
            "date": day,
            "cost": cost,
            "status": "closed",
            "note": "",
        }
        db.execute(
            "INSERT INTO interventions(owner,id,key,payload) VALUES (?,?,?,?)",
            (owner, code, key, encode(entry)),
        )
