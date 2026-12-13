"""Règles de flotte et d'historique. Une action métier utilise une seule transaction."""

import json
from functools import lru_cache

from fastapi import HTTPException

from . import ml
from .storage import encode

PRODUCTS = {
    # Famille, type d'avion du scénario, prix du neuf et jeu de mesures.
    "GEnx-1B": ("Boeing 787-9", 14_000_000, 4),
    "LEAP-1A": ("Airbus A320neo", 9_000_000, 4),
    "LEAP-1B": ("Boeing 737 MAX 8", 9_000_000, 3),
    "CFM56-7B": ("Boeing 737-800", 5_000_000, 2),
    "CFM56-5B": ("Airbus A320", 5_000_000, 1),
}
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
    """Valeurs initiales de la simulation budgétaire."""
    return {"price": 5_000_000, "budget": 25_000, "perLeg": 1800, "compact": False}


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
    params = json.loads(account["settings"])
    engines = {}
    engine_query = """SELECT e.*,o.digest,p.result,p.cycle
                      FROM engines e LEFT JOIN originals o USING(owner,key)
                      LEFT JOIN predictions p ON p.rowid=(
                          SELECT rowid FROM predictions
                          WHERE owner=e.owner AND key=e.key ORDER BY simulated DESC,cycle DESC LIMIT 1)
                      WHERE e.owner=? ORDER BY e.rowid"""
    for row in db.execute(engine_query, (owner,)):
        data = json.loads(row["metadata"])
        price = row["price"]
        use_reference = data["source"] == "seed" and not data.get("customPrice")
        report = (
            json.loads(row["result"])
            if row["result"]
            else {"pred": [], "members": [], "series": {}, "base": None, "xgb": None}
        )
        engines[row["key"]] = dict(
            **data,
            **report,
            key=row["key"],
            ref=row["ref"],
            sn=row["serial"],
            model=row["model"],
            maker=maker(row["model"]),
            price=price,
            valuationPrice=params["price"] if use_reference else price,
            n=row["cycle"] or 0,
            import_id=row["digest"],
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
    db, owner, key, source, model, ref, sn, price, ds, profile, rows, report=None
):
    """Conserve le point de départ même pour un achat sans mesure ni prédiction."""
    if model not in PRODUCTS:
        raise HTTPException(422, "Modèle inconnu.")
    metadata = {
        "source": source,
        "n0": len(rows),
        "ds": ds,
        "profile": profile_for(ds, profile),
    }
    db.execute(
        "INSERT INTO engines(owner,key,ref,serial,model,price,metadata) VALUES (?,?,?,?,?,?,?)",
        (owner, key, ref, sn, model, price, encode(metadata)),
    )
    if rows:
        record(db, owner, key, rows, report or analyze(ds, rows))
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
    event(db, owner, f"{registration} · gauche {first['ref']}, droit {second['ref']}.")


def movement(db, owner, key, count, profile=None):
    """Avance ou réinitialise tous les moteurs de l'appareil en une transaction."""
    plane = db.execute(
        "SELECT lhs,rhs FROM planes WHERE owner=? AND ? IN (lhs,rhs)", (owner, key)
    ).fetchone()
    keys = list(plane) if plane else [key]
    initiator = json.loads(fetch_engine(db, owner, key)["metadata"])
    shared = profile_for(initiator["ds"], profile or initiator["profile"])
    for motor in keys:
        row = fetch_engine(db, owner, motor)
        meta = json.loads(row["metadata"])
        if not count:
            # La suppression en cascade ne concerne que les résultats simulés.
            db.execute(
                "DELETE FROM readings WHERE owner=? AND key=? AND simulated=1",
                (owner, motor),
            )
            event(db, owner, f"{row['ref']} · retour à l’historique d’origine.")
            continue
        previous = readings(db, owner, motor)
        if len(previous) + count > meta["n0"] + 730:
            raise HTTPException(
                422,
                "Limite de 730 vols simulés. Revenez au point de départ pour rejouer.",
            )
        ds = meta["ds"]
        if profile and motor == key:
            meta["profile"] = profile_for(ds, profile)
            db.execute(
                "UPDATE engines SET metadata=? WHERE owner=? AND key=?",
                (encode(meta), owner, motor),
            )
        # Les conditions du vol sont celles du moteur à l'origine de l'action.
        # L'autre moteur conserve son réglage individuel pour un usage ultérieur.
        current = shared if ds == initiator["ds"] else dict(shared, id="custom")
        generated = ml.generate(ds, count, current, motor, start=len(previous))
        if len(generated) != count:
            raise HTTPException(503, "Simulation incomplète. Aucun vol ajouté.")
        report = analyze(ds, previous + generated)
        record(db, owner, motor, generated, report, len(previous), True)
        event(db, owner, f"{row['ref']} · {count} vol(s) simulé(s).")
    # Après un changement des relevés, toute décision de contrôle doit être reprise.
    if "4-103" in keys:
        ops = json.loads(
            db.execute(
                "SELECT operations FROM accounts WHERE id=?", (owner,)
            ).fetchone()[0]
        )
        ops["ops"].update(step=0, inspection="", part="")
        db.execute("UPDATE accounts SET operations=? WHERE id=?", (encode(ops), owner))


def recalculate(db, owner, key):
    """Recalcule sur les seules lignes du compte, au dernier vol disponible."""
    engine = fetch_engine(db, owner, key)
    rows = readings(db, owner, key)
    if not rows:
        raise HTTPException(422, "Ajoutez un premier vol avant de lancer un calcul.")
    meta = json.loads(engine["metadata"])
    report = analyze(meta["ds"], rows)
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
            5_000_000,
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
