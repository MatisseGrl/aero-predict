"""Stockage SQLite local ou sur un blob privé. Chaque relation métier est rattachée au compte authentifié.

Un compte possède ses moteurs, appareils, vols, dossiers et événements. Chaque
moteur possède ses relevés, les prévisions calculées sur ces relevés et, en cas
d'import, son fichier d'origine. Les cycles simulés ont un espace distinct.
Les clés étrangères incluent le compte pour garantir cette séparation en base.
"""

import hashlib
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from fastapi import HTTPException

from . import blob

_remote = None
ROOT = Path(__file__).resolve().parents[1]
COOKIE = "ap_session"
TTL = 7 * 86400


def database():
    """Lit le chemin à chaque ouverture pour isoler aussi les bases de test."""
    return Path(os.getenv("AP_DB", ROOT / "var" / "aero.sqlite3")).expanduser()


def encode(value):
    """Refuse les valeurs non finies avant toute validation d'une transaction."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


@contextmanager
def transaction(write=False):
    """Prend le verrou avant de lire l'état à modifier, y compris pour un binôme."""
    if blob.cloud():
        if _remote is None:
            raise blob.Unavailable()
        with _remote.transaction(write) as db:
            yield db
        return
    path = database()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=0o600, exist_ok=True)
    db = sqlite3.connect(path, timeout=30, isolation_level=None)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        yield db
        db.commit()
    finally:
        # Si le traitement a levé une exception, close annule les écritures.
        db.close()


def initialize():
    """Crée les tables avant d'accepter des requêtes."""
    global _remote
    if blob.cloud():
        _remote = blob.Store()
        _remote.initialize()
        return
    with transaction(True) as db:
        db.executescript(blob.SCHEMA)


def shutdown():
    global _remote
    if _remote:
        _remote.http.close()
        _remote = None


def digest(password, salt):
    """Dérive une empreinte lente avec un sel aléatoire par compte."""
    return hashlib.scrypt(
        password.encode(), salt=salt, n=32768, r=8, p=1, maxmem=67108864
    )


def fingerprint(token):
    """Ne conserve jamais la valeur du cookie en clair en base."""
    return hashlib.sha256((token or "").encode()).digest()


def revoke(db, request):
    """Révoque la session courante et purge celles arrivées à échéance."""
    token = request.cookies.get(COOKIE)
    db.execute(
        "DELETE FROM sessions WHERE token=? OR expires<=?",
        (fingerprint(token), time.time()),
    )


def issue(db, request, response, owner):
    """Change le jeton à chaque connexion, même pour les espaces de démonstration."""
    revoke(db, request)
    token = secrets.token_urlsafe(32)
    db.execute(
        "INSERT INTO sessions(token,owner,expires) VALUES (?,?,?)",
        (fingerprint(token), owner, time.time() + TTL),
    )
    response.set_cookie(
        COOKIE,
        token,
        max_age=TTL,
        httponly=True,
        samesite="strict",
        secure=blob.cloud() or request.url.scheme == "https",
    )


def account(db, request):
    """Détermine le propriétaire uniquement depuis la session."""
    token = request.cookies.get(COOKIE)
    row = db.execute(
        """SELECT accounts.* FROM accounts JOIN sessions ON owner=accounts.id
                        WHERE token=? AND expires>?""",
        (fingerprint(token), time.time()),
    ).fetchone()
    if not row:
        raise HTTPException(401, "Connectez-vous pour accéder à cet espace.")
    return row
