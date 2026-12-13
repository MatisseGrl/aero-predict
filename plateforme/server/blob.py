"""One private block blob, one coherent SQLite snapshot per ETag.

The local copy is a cache only. Every transaction first checks its version
with Azure. No request can use an old copy when that check fails.
"""

import base64
import hashlib
import os
import re
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from email.utils import formatdate
from pathlib import Path

import httpx

SCHEMA = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")


class Unavailable(Exception):
    """No authoritative database version could be confirmed."""


class Conflict(Exception):
    """Another process changed this snapshot before publication."""


def cloud():
    return os.getenv("AP_CLOUD") == "1" or any(
        name in os.environ
        for name in (
            "AP_BLOB_URL",
            "CONTAINER_APP_NAME",
            "CONTAINER_APP_ENV_DNS_SUFFIX",
        )
    )


def _schema(db):
    return [
        tuple(row)
        for row in db.execute(
            "SELECT type, name, sql FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]


def _etag(response):
    value = response.headers.get("etag", "")
    if not re.fullmatch(r'"[^"\s]+"', value):
        raise Unavailable()
    return value


class Store:
    def __init__(self, client=None):
        self.url = os.getenv("AP_BLOB_URL", "")
        if not re.fullmatch(
            r"https://[a-z0-9]{3,24}\.blob\.core\.windows\.net/[a-z0-9-]+/[A-Za-z0-9_./-]+",
            self.url,
        ):
            raise Unavailable()
        self.http = client or httpx.Client(
            timeout=15, trust_env=False, follow_redirects=False
        )
        self.lock = threading.Lock()
        self.expires = 0
        self.snapshot = None
        self.etag = None
        with closing(sqlite3.connect(":memory:")) as db:
            db.executescript(SCHEMA)
            self.expected = _schema(db)

    def _request(self, method, headers, content=None):
        try:
            if time.time() + 120 >= self.expires:
                params = {
                    "resource": "https://storage.azure.com/",
                    "api-version": "2019-08-01",
                }
                if os.getenv("AZURE_CLIENT_ID"):
                    params["client_id"] = os.environ["AZURE_CLIENT_ID"]
                response = self.http.get(
                    os.environ["IDENTITY_ENDPOINT"],
                    params=params,
                    headers={"X-IDENTITY-HEADER": os.environ["IDENTITY_HEADER"]},
                    timeout=5,
                )
                response.raise_for_status()
                credentials = response.json()
                self.token = credentials["access_token"]
                self.expires = int(credentials["expires_on"])
            response = self.http.request(
                method,
                self.url,
                content=content,
                headers={
                    "Authorization": "Bearer " + self.token,
                    "x-ms-version": "2023-11-03",
                    "x-ms-date": formatdate(usegmt=True),
                    **headers,
                },
            )
            if response.status_code == 401:
                self.expires = 0
            return response
        except (
            httpx.HTTPError,
            httpx.InvalidURL,
            ValueError,
            TypeError,
            KeyError,
        ) as exc:
            raise Unavailable() from exc

    def _validate(self, data):
        """Contrôle l'instantané ; renvoie sa version migrée si des objets manquent.

        Migration douce : seuls des objets absents peuvent être créés (le schéma
        est additif). Tout objet présent doit être identique à celui attendu.
        """
        if not data.startswith(b"SQLite format 3\x00"):
            raise Unavailable()
        migrated = None
        try:
            with closing(sqlite3.connect(":memory:")) as db:
                db.deserialize(data)
                db.execute("PRAGMA trusted_schema=OFF")
                present = _schema(db)
                if present != self.expected:
                    # Une base sans table accounts n'est pas à migrer (garde AP_ALLOW_INIT).
                    if any(item not in self.expected for item in present) or not any(
                        item[1] == "accounts" for item in present
                    ):
                        raise Unavailable()
                    db.executescript(SCHEMA)
                    if _schema(db) != self.expected:
                        raise Unavailable()
                    migrated = db.serialize()
                if (
                    db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                    or db.execute("PRAGMA foreign_key_check").fetchone()
                ):
                    raise Unavailable()
        except sqlite3.Error as exc:
            raise Unavailable() from exc
        return migrated

    def _refresh(self, bootstrap=False):
        headers = {"If-None-Match": self.etag} if self.etag else {}
        response = self._request("GET", headers)
        if response.status_code == 304 and self.etag:
            return
        if (
            bootstrap
            and self.etag is None
            and os.getenv("AP_ALLOW_INIT") == "1"
            and response.status_code == 404
            and response.headers.get("x-ms-error-code") == "BlobNotFound"
        ):
            with closing(sqlite3.connect(":memory:")) as db:
                db.executescript(SCHEMA)
                try:
                    self._publish(db.serialize())
                except Conflict:
                    # A different revision initialized the blob first.
                    pass
            self.snapshot = self.etag = None
            return self._refresh()
        if response.status_code != 200:
            raise Unavailable()
        tag = _etag(response)
        migrated = self._validate(response.content)
        self.snapshot, self.etag = response.content, tag
        if migrated:
            # Publie la base migrée (objets additifs) avant toute transaction.
            self._publish(migrated)

    def _publish(self, data):
        condition = {"If-Match": self.etag} if self.etag else {"If-None-Match": "*"}
        checksum = hashlib.md5(data, usedforsecurity=False).digest()
        response = self._request(
            "PUT",
            {
                **condition,
                "x-ms-blob-type": "BlockBlob",
                "Content-Type": "application/octet-stream",
                "Content-MD5": base64.b64encode(checksum).decode("ascii"),
            },
            data,
        )
        if response.status_code in (409, 412):
            self.snapshot = self.etag = None
            raise Conflict()
        if response.status_code != 201:
            raise Unavailable()
        self.snapshot, self.etag = data, _etag(response)

    def initialize(self):
        with self.lock:
            try:
                self._refresh(bootstrap=True)
            except Conflict:
                # Un autre processus a migré le blob entre la lecture et l'écriture.
                self._refresh(bootstrap=True)

    @contextmanager
    def transaction(self, write):
        with (
            self.lock,
            closing(sqlite3.connect(":memory:", isolation_level=None)) as db,
        ):
            self._refresh()
            db.deserialize(self.snapshot)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA foreign_keys=ON")
            if not write:
                db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
            if write and db.total_changes:
                # The connection is disposable. Even on a timeout after a
                # successful PUT the next transaction rechecks the remote ETag.
                self._publish(db.serialize())
