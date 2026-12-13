"""API Aero Predict. Depuis la racine, lancer python -m uvicorn server.main:app."""

import csv
import hashlib
import io
import json
import os
import re
import secrets
import sqlite3
import time
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from datetime import date
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import blob, fleet, forms, ml
from .storage import (
    COOKIE,
    ROOT,
    account,
    digest,
    encode,
    initialize,
    issue,
    revoke,
    shutdown,
    transaction,
)


@asynccontextmanager
async def startup(app):
    """Les démonstrations sont initialisées à la première connexion uniquement."""
    app.state.boot_id = secrets.token_hex(16)
    app.state.attempts = deque()
    try:
        try:
            initialize()
        except blob.Unavailable:
            raise RuntimeError("Stockage distant indisponible au démarrage.") from None
        yield
    finally:
        shutdown()


def public_origins():
    return {
        item.strip().rstrip("/")
        for item in os.getenv("AP_PUBLIC_ORIGINS", "").split(",")
        if re.fullmatch(r"https://[a-zA-Z0-9.-]+/?", item.strip())
    }


def trusted_hosts():
    if not blob.cloud():
        return ["127.0.0.1", "localhost", "testserver"]
    name = os.getenv("CONTAINER_APP_NAME")
    suffix = os.getenv("CONTAINER_APP_ENV_DNS_SUFFIX")
    hosts = [origin.removeprefix("https://") for origin in public_origins()]
    if name and suffix:
        hosts.append(f"{name}.{suffix}")
    hosts.append(os.getenv("AP_AZURE_HOST", ""))
    return [host for host in hosts if re.fullmatch(r"[a-zA-Z0-9.-]+", host)]


app = FastAPI(
    title="Aero Predict",
    version="4",
    lifespan=startup,
    telemetry={
        "tracing": False,
        "metrics": False,
        "logs": False,
        "auto_configure": False,
    },
    max_body_size=11 * 1024**2,
    openapi_url=None if blob.cloud() else "/openapi.json",
)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=trusted_hosts(), www_redirect=False
)


def rate_limited(request):
    """Fenêtre glissante par adresse et plafond global pour ce processus."""
    attempts = request.app.state.attempts
    now = time.monotonic()
    while attempts and attempts[0][0] <= now - 60:
        attempts.popleft()
    source = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if not source:
        source = request.client.host if request.client else ""
    identity = hash(source)
    if len(attempts) >= 120 or sum(key == identity for _, key in attempts) >= 30:
        return True
    attempts.append((now, identity))
    return False


async def guarded(request, call_next):
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        cloud = blob.cloud()
        if cloud:
            allowed = (
                origin in public_origins()
                and len(request.headers.getlist("origin")) == 1
            )
        else:
            allowed = (
                not origin
                or origin == f"{request.url.scheme}://{request.headers.get('host')}"
            )
        if not allowed or request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Origine refusée."}, status_code=403)
        path = request.url.path
        size = request.headers.get("content-length", "0")
        if "content-length" not in request.headers and "transfer-encoding" in request.headers:
            size = "x"  # corps « chunked » : taille inconnue, refusé
        limit = 11 * 1024**2 if path == "/api/imports" else 1024**2
        if not size.isdecimal() or len(size) > 10 or int(size) > limit:
            return JSONResponse(
                {"detail": "Fichier ou formulaire trop volumineux."}, status_code=413
            )
        if (
            cloud
            and path.startswith(("/api/auth/", "/api/demo/"))
            and rate_limited(request)
        ):
            return JSONResponse(
                {"detail": "Trop de tentatives. Réessayez dans une minute."},
                status_code=429,
                headers={"Retry-After": "60"},
            )
    return await call_next(request)


@app.middleware("http")
async def protect(request: Request, call_next):
    response = await guarded(request, call_next)
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    return response


@app.exception_handler(blob.Conflict)
async def changed(request, exc):
    return JSONResponse(
        {"detail": "Données modifiées simultanément. Actualisez puis réessayez."},
        status_code=409,
    )


@app.exception_handler(RequestValidationError)
async def bad_form(request, exc):
    """Ne renvoie jamais les secrets saisis dans les erreurs de validation."""
    field = str(exc.errors()[0]["loc"][-1])
    message = {
        "password": "Utilisez un mot de passe de 8 à 128 caractères.",
        "email": "Adresse électronique invalide.",
        "price": "Saisissez un prix positif jusqu’à 1 milliard d’euros.",
        "ref": "La référence doit contenir 2 à 32 lettres, chiffres ou tirets.",
        "sn": "La série doit contenir 2 à 32 lettres, chiffres ou tirets.",
        "count": "Avancez de 1 ou 2 vols.",
        "n": "Indiquez de 1 à 1 000 vols.",
        "days": "Avancez de 1 à 31 jours.",
        "until": "Indiquez une date au format AAAA-MM-JJ.",
    }
    return JSONResponse(
        {"detail": message.get(field, "Champ manquant, invalide ou non autorisé.")},
        status_code=422,
    )


@app.exception_handler(blob.Unavailable)
@app.exception_handler(sqlite3.DatabaseError)
async def unavailable(request, exc):
    """Signale une indisponibilité de la base sans exposer de chemin local."""
    return JSONResponse(
        {"detail": "Base indisponible. Réessayez dans quelques instants."},
        status_code=503,
    )


@app.exception_handler(sqlite3.IntegrityError)
async def duplicate(request, exc):
    """Traduit les contraintes SQL sans exposer de détails sur les autres comptes."""
    for column, reason in (
        ("accounts.email", "Adresse déjà utilisée."),
        ("engines.ref", "Référence déjà utilisée."),
        ("engines.serial", "Numéro de série déjà utilisé."),
        ("planes.reg", "Immatriculation déjà utilisée."),
        ("uploads.digest", "Ce fichier a déjà été importé."),
        ("pair_conflict", "Un moteur est déjà affecté à un appareil."),
    ):
        if column in str(exc):
            return JSONResponse({"detail": reason}, status_code=409)
    return JSONResponse(
        {"detail": "Modification incompatible avec la flotte."}, status_code=409
    )


@contextmanager
def private(request, write=True):
    """Authentifie et agit sur le même instantané de la base."""
    with transaction(write) as db:
        owner = account(db, request)["id"]
        try:
            yield db, owner
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


@app.get("/", include_in_schema=False)
def home():
    if blob.cloud():
        return {"app": "Aero Predict", "version": 4}
    index = ROOT / "web" / "index.html"
    if not index.is_file():
        index = ROOT.parent / "frontend" / "index.html"
    return (
        FileResponse(index)
        if index.is_file()
        else {"app": "Aero Predict", "version": 4}
    )


@app.get("/sante", include_in_schema=False)
@app.get("/api/health")
def health(request: Request):
    with transaction() as db:
        db.execute("SELECT id FROM accounts LIMIT 1")
    return {
        "ok": True,
        "db": "sqlite",
        "app": "Aero Predict",
        "version": 4,
        "storage": "azure-blob" if blob.cloud() else "local",
        "boot_id": request.app.state.boot_id,
    }


@app.get("/api/catalog")
def catalog():
    products = [
        {
            "model": m,
            "maker": fleet.maker(m),
            "aircraft": a,
            "price": p,
            "ds": ds,
            # Vols déjà effectués au plus pour un moteur « déjà en service » de ce modèle.
            "maxFlights": ml.max_flights(ds),
        }
        for m, (a, p, ds) in fleet.PRODUCTS.items()
    ]
    return {
        "products": products,
        "profiles": ml.profiles(),
        # Colonnes de la saisie manuelle (code, libellé, unité).
        "measures": ml.MEASURE_COLUMNS,
        "maxManualFlights": ml.MAX_MANUAL_FLIGHTS,
    }


@app.get("/api/example-measures")
def example_measures(model: str):
    """Quelques vols réalistes du jeu NASA pour préremplir la saisie manuelle."""
    if model not in fleet.PRODUCTS:
        raise HTTPException(422, "Modèle inconnu.")
    return {"rows": ml.example_rows(model)}


@app.get("/api/example.csv")
def example():
    return FileResponse(
        ROOT / "examples" / "Moteurs-Aero-Predict.csv",
        filename="Moteurs-Aero-Predict.csv",
    )


@app.post("/api/demo/{key}/predict")
def public_demo(key: str):
    # 1-100 : moteur de test n° 100 du Dataset 1, démo « Alerte maintenance ».
    if key not in ("4-103", "4-55", "1-82", "2-232", "1-100"):
        raise HTTPException(404, "Exemple inconnu.")
    rows = ml.seed(key)
    report = fleet.analyze(int(key[0]), rows)
    return {
        "prediction": report["pred"][-1],
        "members": report["members"],
        "n": len(rows),
        "length": 30 if key.startswith("4") else 20,
        # Courbe de la démo « Alerte maintenance » : durée de vie restante prédite (moyenne des
        # cinq LSTM) après chaque vol, du premier au dernier relevé.
        "curve": report["pred"],
        # Contributions SHAP de XGBoost au dernier vol, regroupées par capteur
        # (clé "0" : nombre de vols effectués ; autres clés : numéro du capteur).
        "shap": report["series"][str(len(rows))],
        # Ticket SHAP : point de départ du modèle XGBoost (moyenne apprise) et
        # total (point de départ + toutes les contributions = estimation XGBoost).
        "base": report["base"],
        "xgb": report["xgb"],
    }


@app.get("/api/session")
def session(request: Request):
    with transaction() as db:
        try:
            return {"user": fleet.user(account(db, request))}
        except HTTPException as exc:
            if exc.status_code != 401:
                raise
            return {"user": None}


def sign_in(db, request, response, owner):
    issue(db, request, response, owner)
    row = db.execute("SELECT * FROM accounts WHERE id=?", (owner,)).fetchone()
    return {"user": fleet.user(row)}


@app.post("/api/auth/register")
def register(data: forms.Register, request: Request, response: Response):
    if data.email.endswith("@demo.invalid") or not data.password.strip():
        raise HTTPException(422, "Adresse réservée ou mot de passe vide.")
    salt = secrets.token_bytes(16)
    secret = digest(data.password, salt)
    with transaction(True) as db:
        owner = db.execute(
            """INSERT INTO accounts(company,name,email,settings,operations,salt,secret)
                              VALUES (?,?,?,?,?,?,?)""",
            (
                data.company,
                data.name,
                data.email,
                encode(fleet.settings()),
                encode(fleet.operations()),
                salt,
                secret,
            ),
        ).lastrowid
        return sign_in(db, request, response, owner)


@app.post("/api/auth/login")
def login(data: forms.Login, request: Request, response: Response):
    with transaction() as db:
        row = db.execute(
            "SELECT * FROM accounts WHERE email=? AND demo IS NULL", (data.email,)
        ).fetchone()
    candidate = digest(data.password, row["salt"] if row else bytes(16))
    if not row or not secrets.compare_digest(candidate, row["secret"]):
        raise HTTPException(401, "Adresse ou mot de passe incorrect.")
    with transaction(True) as db:
        current = db.execute(
            "SELECT id FROM accounts WHERE id=? AND email=? AND secret=? AND demo IS NULL",
            (row["id"], data.email, row["secret"]),
        ).fetchone()
        if not current:
            raise HTTPException(401, "Adresse ou mot de passe incorrect.")
        return sign_in(db, request, response, current["id"])


@app.post("/api/auth/demo")
def demo(data: forms.Demo, request: Request, response: Response):
    kind = data.account
    with transaction(True) as db:
        row = db.execute("SELECT id FROM accounts WHERE demo=?", (kind,)).fetchone()
        if row:
            owner = row["id"]
        else:
            name = "Léa Martin" if kind == "skyway" else "Camille Leroy"
            owner = db.execute(
                """INSERT INTO accounts(company,name,email,settings,operations,demo)
                                  VALUES (?,?,?,?,?,?)""",
                (
                    fleet.DEMOS[kind][0],
                    name,
                    kind + "@demo.invalid",
                    encode(fleet.settings()),
                    encode(fleet.operations()),
                    kind,
                ),
            ).lastrowid
            fleet.seed_demo(db, owner, kind)
        return sign_in(db, request, response, owner)


@app.post("/api/auth/logout")
def logout(request: Request, response: Response):
    with transaction(True) as db:
        revoke(db, request)
    response.delete_cookie(
        COOKIE,
        httponly=True,
        samesite="strict",
        secure=blob.cloud() or request.url.scheme == "https",
    )
    return {"ok": True}


@app.get("/api/state")
def state(request: Request):
    with private(request, False) as (db, owner):
        return fleet.state(db, owner)


@app.post("/api/engines/purchase")
def purchase(data: forms.Purchase, request: Request):
    with private(request) as (db, owner):
        if data.model not in fleet.PRODUCTS:
            raise HTTPException(422, "Référence absente du catalogue.")
        _, price, ds = fleet.PRODUCTS[data.model]
        key = secrets.token_hex(10)
        ref, sn = fleet.next_identity(db, owner)
        fleet.add_engine(
            db,
            owner,
            key,
            "purchase",
            data.model,
            data.ref or ref,
            data.sn or sn,
            price,
            ds,
            None,
            [],
        )
        return fleet.state(db, owner, [key])


@app.post("/api/engines/measures")
def measures(data: forms.Measures, request: Request):
    """Crée un moteur à partir de mesures saisies à la main, comme un import CSV d'un moteur.

    Référence, série et prix sont attribués automatiquement ; les 5 LSTM analysent
    les vols saisis (le vol n est la n-ième ligne).
    """
    with private(request) as (db, owner):
        if data.model not in fleet.PRODUCTS:
            raise HTTPException(422, "Modèle inconnu.")
        ds, rows = ml.parse_measures(data.model, data.rows)
        _, price, _ = fleet.PRODUCTS[data.model]
        ref, sn = fleet.next_identity(db, owner)
        key = secrets.token_hex(10)
        fleet.add_engine(
            db, owner, key, "saisie", data.model, ref, sn, price, ds, None, rows
        )
        return fleet.state(db, owner, [key])


@app.post("/api/engines/manual")
def manual(data: forms.Manual, request: Request):
    with private(request) as (db, owner):
        if data.model not in fleet.PRODUCTS:
            raise HTTPException(422, "Modèle inconnu.")
        key = secrets.token_hex(10)
        _, catalog_price, model_ds = fleet.PRODUCTS[data.model]
        ds = data.ds or model_ds
        limit = ml.max_flights(ds)
        if data.n > limit:
            raise HTTPException(
                422, f"Ce modèle accepte au plus {limit} vols déjà effectués."
            )
        profile = fleet.profile_for(ds, data.profile.model_dump() if data.profile else None)
        ref, sn = fleet.next_identity(db, owner)
        # Historique tiré du début de vie d'un donneur NASA : le moteur le prolongera.
        donor = ml.healthy_donor(ds, key, data.n)
        rows = ml.next_rows(ds, dict(donor, pos=0), data.n)
        fleet.add_engine(
            db,
            owner,
            key,
            "manual",
            data.model,
            data.ref or ref,
            data.sn or sn,
            data.price or catalog_price,
            ds,
            profile,
            rows,
            donor=donor,
        )
        return fleet.state(db, owner, [key])


@app.patch("/api/engines/{key}")
def edit(key: str, data: forms.Edit, request: Request):
    with private(request) as (db, owner):
        row = fleet.fetch_engine(db, owner, key)
        metadata = json.loads(row["metadata"])
        if data.profile:
            metadata["profile"] = fleet.profile_for(
                metadata["ds"], data.profile.model_dump()
            )
        if data.price is not None and data.price != row["price"]:
            metadata["customPrice"] = True
        db.execute(
            "UPDATE engines SET ref=?,price=?,metadata=? WHERE owner=? AND key=?",
            (
                data.ref or row["ref"],
                data.price or row["price"],
                encode(metadata),
                owner,
                key,
            ),
        )
        fleet.event(db, owner, f"Fiche {data.ref or row['ref']} modifiée.")
        return fleet.state(db, owner)


@app.post("/api/engines/{key}/simulate")
def simulate(key: str, data: forms.Simulation, request: Request):
    with private(request) as (db, owner):
        fleet.movement(
            db,
            owner,
            key,
            data.count,
            data.profile.model_dump() if data.profile else None,
        )
        return fleet.state(db, owner)


@app.post("/api/engines/{key}/reset")
def reset_engine(key: str, request: Request):
    with private(request) as (db, owner):
        fleet.movement(db, owner, key, 0)
        return fleet.state(db, owner)


@app.post("/api/engines/{key}/repair")
def repair_engine(key: str, request: Request):
    """Révision manuelle : le moteur repart en bonne santé, l'événement est enregistré."""
    with private(request) as (db, owner):
        fleet.repair(db, owner, key)
        return fleet.state(db, owner)


@app.post("/api/fleet/advance")
def advance_fleet(data: forms.Advance, request: Request):
    """Fait avancer le temps de la flotte de `days` jours ou jusqu'à la date `until`."""
    with private(request) as (db, owner):
        fleet.advance(db, owner, data.days, data.until)
        return fleet.state(db, owner)


@app.post("/api/fleet/rewind")
def rewind_fleet(data: forms.Rewind, request: Request):
    """Ramène la flotte à la date `until` (de `clockStart` à la veille du jour courant).

    Les vols reçus et les révisions faites après cette date sont retirés. Pour
    prévenir l'utilisateur avant l'appel, les révisions qui seraient annulées sont
    celles de `engines[*].events` dont le `day` est postérieur à `until`.
    """
    with private(request) as (db, owner):
        fleet.rewind(db, owner, data.until)
        return fleet.state(db, owner)


@app.post("/api/engines/{key}/predict")
def predict(key: str, request: Request):
    with private(request) as (db, owner):
        fleet.recalculate(db, owner, key)
        return fleet.state(db, owner)


@app.post("/api/imports")
def upload(file: UploadFile, request: Request):
    with private(request) as (db, owner):
        content = file.file.read(10 * 1024**2 + 1)
        items = ml.parse_csv(content)
        filename = Path((file.filename or "import.csv").replace("\\", "/")).name
        if (
            not filename.lower().endswith(".csv")
            or len(filename) > 200
            or not filename.isprintable()
        ):
            raise HTTPException(422, "Choisissez un fichier au format CSV.")
        identity = hashlib.sha256(content).hexdigest()
        db.execute(
            "INSERT INTO uploads(owner,digest,filename,content) VALUES (?,?,?,?)",
            (owner, identity, filename, content),
        )
        keys = []
        for item in items:
            key = secrets.token_hex(10)
            fleet.add_engine(db, owner, key, "csv", **item)
            db.execute(
                "INSERT INTO originals(owner,key,digest) VALUES (?,?,?)",
                (owner, key, identity),
            )
            keys.append(key)
        return fleet.state(db, owner, keys)


@app.get("/api/imports/{identity}/file")
def original(identity: str, request: Request):
    with private(request, False) as (db, owner):
        row = db.execute(
            "SELECT filename,content FROM uploads WHERE owner=? AND digest=?",
            (owner, identity),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Import introuvable.")
        headers = {
            "Content-Disposition": "attachment; filename*=UTF-8''"
            + quote(row["filename"], safe="")
        }
        return Response(row["content"], media_type="text/csv", headers=headers)


@app.get("/api/engines/{key}/readings.csv")
def export_readings(key: str, request: Request):
    with private(request, False) as (db, owner):
        row = fleet.fetch_engine(db, owner, key)
        data = json.loads(row["metadata"])
        output = io.StringIO()
        writer = csv.writer(output, delimiter=";")
        writer.writerow(
            ["vol", "origine", "reglage_1", "reglage_2", "reglage_3"]
            + [f"capteur_{i}" for i in range(1, 22)]
            + ["estimation_vols"]
        )
        scores = db.execute(
            """SELECT result FROM predictions WHERE owner=? AND key=?
                               ORDER BY simulated DESC,cycle DESC LIMIT 1""",
            (owner, key),
        ).fetchone()
        pred = json.loads(scores[0])["pred"] if scores else []
        for i, measures in enumerate(fleet.readings(db, owner, key), 1):
            writer.writerow(
                [
                    i,
                    data["source"] if i <= data["n0"] else "releve",
                    *measures,
                    pred[i - 1],
                ]
            )
        return Response(
            output.getvalue(),
            media_type="text/csv",
            headers={
                "Content-Disposition": f'attachment; filename="releves-{row["ref"]}.csv"'
            },
        )


@app.post("/api/aircraft")
def create_plane(data: forms.Plane, request: Request):
    with private(request) as (db, owner):
        fleet.assign(db, owner, data.registration, data.type, data.left, data.right)
        return fleet.state(db, owner)


@app.put("/api/aircraft/{registration}")
def replace_plane(registration: str, data: forms.Pair, request: Request):
    with private(request) as (db, owner):
        plane = fleet.pair(db, owner, registration)
        if plane["reg"] == "F-SKYA" and account(db, request)["demo"] == "skyway":
            raise HTTPException(
                409,
                "Cet appareil est réservé au scénario SW 401. Choisissez un autre avion.",
            )
        fleet.assign(
            db, owner, plane["reg"], plane["type"], data.left, data.right, replace=True
        )
        return fleet.state(db, owner)


@app.post("/api/flights")
def flight(data: forms.Rotation, request: Request):
    with private(request) as (db, owner):
        fields = data.model_dump()
        reg = fields.pop("registration")
        fleet.add_rotation(db, owner, reg, **fields)
        return fleet.state(db, owner)


@app.patch("/api/settings")
def update_settings(data: forms.Settings, request: Request):
    with private(request) as (db, owner):
        settings = json.loads(account(db, request)["settings"])
        settings.update(data.model_dump(exclude_unset=True))
        db.execute(
            "UPDATE accounts SET settings=? WHERE id=?", (encode(settings), owner)
        )
        fleet.event(db, owner, "Paramètres mis à jour.")
        return fleet.state(db, owner)


@app.post("/api/preflight")
def check(data: forms.Registration, request: Request):
    with private(request) as (db, owner):
        plane = fleet.pair(db, owner, data.registration)
        for side in ("lhs", "rhs"):
            fleet.recalculate(db, owner, plane[side])
        row = account(db, request)
        if row["demo"] == "skyway" and plane["reg"] == "F-SKYA":
            ops = json.loads(row["operations"])
            ops["ops"]["step"] = 4
            ops["ops"]["log"].append(
                "SW 401 · deux moteurs contrôlés, départ en attente."
            )
            ops["ops"]["log"] = ops["ops"]["log"][-1000:]
            db.execute(
                "UPDATE accounts SET operations=? WHERE id=?", (encode(ops), owner)
            )
        fleet.event(
            db,
            owner,
            f"{plane['reg']} · contrôle des deux moteurs, départ en attente.",
        )
        return fleet.state(db, owner)


@app.put("/api/operations")
def record_operations(data: forms.Operations, request: Request):
    with private(request) as (db, owner):
        row = account(db, request)
        ops = json.loads(row["operations"])
        updates = data.model_dump(exclude_unset=True)
        status = ops["ops"]
        previous_step = status["step"]
        status.update(updates.pop("ops", {}))
        ops.update(updates)
        if status["step"] == 4 and previous_step != 4:
            raise HTTPException(
                409, "Lancez le contrôle avant vol pour enregistrer son résultat."
            )
        if status["inspection"] and status["step"] != 4:
            raise HTTPException(409, "Contrôle avant vol requis.")
        if status["part"] and status["inspection"] != "confirm":
            raise HTTPException(
                409, "Confirmez l’anomalie avant de préparer une demande."
            )
        db.execute("UPDATE accounts SET operations=? WHERE id=?", (encode(ops), owner))
        fleet.event(db, owner, "Suivi d’intervention mis à jour.")
        return fleet.state(db, owner)


@app.post("/api/interventions")
def create_intervention(data: forms.Intervention, request: Request):
    with private(request) as (db, owner):
        engine = fleet.fetch_engine(db, owner, data.key)
        try:
            date.fromisoformat(data.date)
        except ValueError as exc:
            raise HTTPException(422, "Date d’intervention invalide.") from exc
        identity = "INT-" + secrets.token_hex(4).upper()
        payload = dict(**data.model_dump(), id=identity, status="pending")
        db.execute(
            "INSERT INTO interventions(owner,id,key,payload) VALUES (?,?,?,?)",
            (owner, identity, data.key, encode(payload)),
        )
        fleet.mark_created(db, owner, f"l’intervention {identity}")
        fleet.event(db, owner, f"{engine['ref']} · ouverture du dossier {identity}.")
        return fleet.state(db, owner)


@app.patch("/api/interventions/{identity}")
def update_intervention(
    identity: str, data: forms.UpdateIntervention, request: Request
):
    with private(request) as (db, owner):
        row = db.execute(
            "SELECT payload FROM interventions WHERE owner=? AND id=?",
            (owner, identity),
        ).fetchone()
        if not row:
            raise HTTPException(404, "Dossier introuvable.")
        payload = json.loads(row[0])
        payload.update(data.model_dump(exclude_unset=True))
        db.execute(
            "UPDATE interventions SET payload=? WHERE owner=? AND id=?",
            (encode(payload), owner, identity),
        )
        fleet.event(db, owner, f"Dossier {identity} mis à jour.")
        return fleet.state(db, owner)


@app.post("/api/reset")
def reset_demo(request: Request):
    with private(request) as (db, owner):
        kind = account(db, request)["demo"]
        if not kind:
            raise HTTPException(
                403, "La remise à zéro est réservée aux démonstrations."
            )
        # L'ordre respecte les clés étrangères. Relevés et résultats suivent les moteurs.
        for table in ("flights", "planes", "engines", "uploads", "events"):
            db.execute(f"DELETE FROM {table} WHERE owner=?", (owner,))
        db.execute(
            "UPDATE accounts SET settings=?,operations=? WHERE id=?",
            (encode(fleet.settings()), encode(fleet.operations()), owner),
        )
        fleet.seed_demo(db, owner, kind)
        return fleet.state(db, owner)
