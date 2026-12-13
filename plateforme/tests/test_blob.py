"""Cloud mode exercised against a conditional HTTP block blob, no real credentials."""

import importlib.util
import multiprocessing
import sqlite3
import time
from contextlib import closing

import httpx
import pytest
from fastapi.testclient import TestClient

from server import blob, main

ORIGIN = "https://app.example.org"
HOST = "https://api.azurecontainerapps.io"
USER = {
    "name": "Test",
    "company": "Essai",
    "email": "test@example.org",
    "password": "private-1",
}


class Azure:
    data = None
    version = 0
    failure = None
    puts = 0

    @property
    def tag(self):
        return f'"{self.version}"'

    def __call__(self, request):
        headers = request.headers
        if request.url.host == "identity":
            assert headers["x-identity-header"] == "private"
            assert request.url.params["resource"] == "https://storage.azure.com/"
            return httpx.Response(
                200,
                json={
                    "access_token": "private-token",
                    "expires_on": str(int(time.time()) + 600),
                },
            )
        assert headers["authorization"] == "Bearer private-token"
        assert headers["x-ms-version"] and headers["x-ms-date"]
        if request.method == self.failure:
            raise httpx.ReadTimeout("confidential")
        if request.method == "GET":
            if self.data is None:
                return httpx.Response(404, headers={"x-ms-error-code": "BlobNotFound"})
            if headers.get("if-none-match") == self.tag:
                return httpx.Response(304)
            meta = {} if self.failure == "missing-etag" else {"etag": self.tag}
            return httpx.Response(200, content=self.data, headers=meta)
        assert request.method == "PUT"
        assert headers["x-ms-blob-type"] == "BlockBlob"
        self.puts += 1
        if headers.get("if-none-match") == "*":
            if self.data is not None:
                return httpx.Response(409)
        elif headers["if-match"] != self.tag or self.failure == "conflict":
            return httpx.Response(412)
        self.data = request.content
        self.version += 1
        if self.failure == "after-put":
            raise httpx.ReadTimeout("confidential")
        return httpx.Response(201, headers={"etag": self.tag})


@pytest.fixture
def azure(monkeypatch, tmp_path):
    instance = Azure()
    monkeypatch.setenv(
        "AP_BLOB_URL", "https://storage.blob.core.windows.net/private/accounts.sqlite3"
    )
    monkeypatch.setenv("AP_ALLOW_INIT", "1")
    monkeypatch.setenv("AP_PUBLIC_ORIGINS", ORIGIN)
    monkeypatch.setenv("AP_AZURE_HOST", HOST[8:])
    monkeypatch.setenv("CONTAINER_APP_NAME", "api")
    monkeypatch.setenv("CONTAINER_APP_ENV_DNS_SUFFIX", "zone.azurecontainerapps.io")
    monkeypatch.setenv("IDENTITY_HEADER", "private")
    monkeypatch.setenv("IDENTITY_ENDPOINT", "http://identity/token")
    path = tmp_path / "forbidden.sqlite3"
    monkeypatch.setenv("AP_DB", str(path))
    factory = blob.Store
    monkeypatch.setattr(
        blob,
        "Store",
        lambda: factory(httpx.Client(transport=httpx.MockTransport(instance))),
    )
    yield instance
    assert not path.exists()


@pytest.fixture
def app(azure):
    spec = importlib.util.spec_from_file_location("server.cloud_main", main.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.app


def client(app):
    return TestClient(app, base_url=HOST, headers={"origin": ORIGIN})


def test_reboot_session_isolation_and_headers(app, azure, monkeypatch):
    with client(app) as c:
        health = c.get("/sante").json()
        assert (
            c.get("/api/health").json() == health and health["storage"] == "azure-blob"
        )
        assert (
            c.get("/").status_code == 200 and c.get("/openapi.json").status_code == 404
        )
        assert (
            c.get(
                "/sante", headers={"host": "api.zone.azurecontainerapps.io"}
            ).status_code
            == 200
        )
        assert (
            c.get("/sante", headers={"host": "malicious.example.org"}).status_code
            == 400
        )
        for headers in [
            {"origin": "null"},
            {"origin": "https://evil.example.org"},
            {"sec-fetch-site": "cross-site"},
        ]:
            assert (
                c.post("/api/auth/register", json=USER, headers=headers).status_code
                == 403
            )
        del c.headers["origin"]
        assert c.post("/api/auth/register", json=USER).status_code == 403
        c.headers["origin"] = ORIGIN
        registration = c.post("/api/auth/register", json=USER)
        assert registration.is_success
        assert all(
            value in registration.headers["set-cookie"].lower()
            for value in ("secure", "httponly", "samesite=strict")
        )
        cookie = c.cookies["ap_session"]
        assert (
            cookie.encode() not in azure.data
            and USER["password"].encode() not in azure.data
        )
        engine = c.post("/api/engines/purchase", json={"model": "LEAP-1A"}).json()[
            "created"
        ][0]
    monkeypatch.delenv("AP_ALLOW_INIT")
    with client(app) as c:
        assert c.get("/sante").json()["boot_id"] != health["boot_id"]
        assert c.get("/api/state").status_code == 401
        assert c.post(
            "/api/auth/register", json=dict(USER, email="other@example.org")
        ).is_success
        assert engine not in c.get("/api/state").json()["engines"]
        c.cookies.clear()
        c.cookies.set("ap_session", cookie)
        state = c.get("/api/state")
        assert "no-store" in state.headers["cache-control"]
        assert engine in state.json()["engines"]
        assert "Secure" in c.post("/api/auth/logout").headers["set-cookie"]
        assert (
            c.get("/api/state", headers={"cookie": "ap_session=" + cookie}).status_code
            == 401
        )


def test_storage_outages(app, azure):
    with client(app) as c:
        initial = azure.data
        for failure, status in (("PUT", 503), ("conflict", 409)):
            azure.failure = failure
            result = c.post("/api/auth/register", json=USER)
            assert result.status_code == status and "set-cookie" not in result.headers
            assert "confidential" not in result.text and azure.data == initial
        azure.failure = "after-put"
        assert c.post("/api/auth/register", json=USER).status_code == 503
        azure.failure = None
        assert c.post(
            "/api/auth/login",
            json={"email": USER["email"], "password": USER["password"]},
        ).is_success
        azure.failure = "GET"
        assert c.get("/api/health").status_code == 503
        assert c.get("/api/state").status_code == 503
        azure.failure = None
        azure.data = None
        count = azure.puts
        assert c.get("/api/health").status_code == 503
        assert azure.puts == count


def test_two_writers(azure):
    a, b = blob.Store(), blob.Store()
    a.initialize()
    b.initialize()
    insert = "INSERT INTO accounts(email,company,name,operations,demo,settings) VALUES (?, 'Co', 'x', '{}', 'skyway', '{}')"
    with pytest.raises(blob.Conflict), a.transaction(True) as db:
        db.execute(insert, ("first@example.org",))
        with b.transaction(True) as other:
            other.execute(insert, ("winner@example.org",))
    with a.transaction(False) as db:
        assert (
            db.execute("SELECT email FROM accounts").fetchone()[0]
            == "winner@example.org"
        )


def test_bootstrap_refuses_corruption_and_missing_permissions(azure, monkeypatch):
    monkeypatch.delenv("AP_ALLOW_INIT")
    with pytest.raises(blob.Unavailable):
        blob.Store().initialize()
    monkeypatch.setenv("AP_ALLOW_INIT", "1")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE unrelated(n)")
        for raw in (b"", b"invalid", db.serialize()):
            azure.data = raw
            with pytest.raises(blob.Unavailable):
                blob.Store().initialize()
    assert azure.puts == 0
    azure.data = None
    blob.Store().initialize()
    azure.failure = "missing-etag"
    with pytest.raises(blob.Unavailable):
        blob.Store().initialize()
    monkeypatch.delenv("AP_BLOB_URL")
    assert blob.cloud()
    with pytest.raises(blob.Unavailable):
        blob.Store()


def test_auth_throttling(app):
    with client(app) as c:
        for i in range(30):
            assert c.post("/api/auth/demo", json={}).status_code == 422
        assert c.post("/api/auth/login", json={}).status_code == 429
        assert c.get("/api/health").is_success


def _read_in_new_process(image, cookie, channel):
    backend = Azure()
    backend.data = image
    factory = blob.Store
    blob.Store = lambda: factory(httpx.Client(transport=httpx.MockTransport(backend)))
    with client(main.app) as c:
        c.cookies.set("ap_session", cookie)
        channel.send(
            (
                c.get("/api/health").json()["boot_id"],
                c.get("/api/state").json()["engines"],
            )
        )
    channel.close()


def test_independent_process_resumes_authenticated_fleet(app, azure, monkeypatch):
    with client(app) as c:
        old_boot = c.get("/api/health").json()["boot_id"]
        assert c.post("/api/auth/register", json=USER).is_success
        engine = c.post("/api/engines/purchase", json={"model": "LEAP-1A"}).json()[
            "created"
        ][0]
        cookie = c.cookies["ap_session"]
    monkeypatch.delenv("AP_ALLOW_INIT")
    context = multiprocessing.get_context("spawn")
    reader, writer = context.Pipe(duplex=False)
    process = context.Process(
        target=_read_in_new_process, args=(azure.data, cookie, writer)
    )
    process.start()
    writer.close()
    try:
        assert reader.poll(30)
        boot, engines = reader.recv()
        assert old_boot != boot and engine in engines
    finally:
        reader.close()
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join()
    assert process.exitcode == 0


def test_foreign_key_corruption_is_never_repaired_by_deleting_data(azure):
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(blob.SCHEMA)
        db.execute("PRAGMA foreign_keys=OFF")
        db.execute("INSERT INTO events(owner, message) VALUES (999, 'invalid')")
        db.commit()
        azure.data = db.serialize()
    with pytest.raises(blob.Unavailable):
        blob.Store().initialize()
    assert azure.puts == 0


def test_older_snapshot_is_migrated_additively(azure):
    """Une base publiée avant l'ajout d'une table reçoit celle-ci sans perdre de données."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript(blob.SCHEMA)
        db.execute("DROP TABLE revisions")
        db.execute(
            "INSERT INTO accounts(email,company,name,operations,demo,settings)"
            " VALUES ('a@demo.invalid','A','A','{}','skyway','{}')"
        )
        db.commit()
        azure.data = db.serialize()
    store = blob.Store()
    store.initialize()
    assert azure.puts == 1
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(azure.data)
        assert db.execute("SELECT count(*) FROM revisions").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM accounts").fetchone() == (1,)


def test_empty_sqlite_blob_is_not_initialized(azure):
    """Un blob SQLite sans table n'est pas migré : la garde AP_ALLOW_INIT reste effective."""
    with closing(sqlite3.connect(":memory:")) as db:
        azure.data = db.serialize()
    with pytest.raises(blob.Unavailable):
        blob.Store().initialize()
    assert azure.puts == 0
