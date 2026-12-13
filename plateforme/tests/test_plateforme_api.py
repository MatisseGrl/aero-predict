"""Parcours HTTP complets, chaque test repart d'un fichier SQLite temporaire."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from server import ml
from server.main import app

LOGIN = {"email": "pilote@example.org", "password": "test-1234"}
USER = dict(**LOGIN, name="Alice", company="Essai")
MODEL = "LEAP-1A"
PROFILE = {"id": "4-35", "altitude": 35000, "mach": 0.84, "power": 100}
ROTATION = {
    "registration": "F-TEST",
    "day": 12,
    "code": "ATL",
    "num": 100,
    "out": "10:30",
    "land": "19:30",
    "back": "00:20",
    "end": "08:30",
}


@pytest.fixture
def database(tmp_path, monkeypatch):
    path = tmp_path / "test partagé.sqlite3"
    monkeypatch.setenv("AP_DB", str(path))
    return path


@pytest.fixture
def client(database):
    with TestClient(app) as session:
        yield session


def post(c, path, **payload):
    response = c.post("/api/" + path, json=payload)
    assert response.status_code == 200, response.text[:300]
    return response.json()


def buy(c, model=MODEL):
    data = post(c, "engines/purchase", model=model)
    key = data["created"][0]
    entry = data["engines"][key]
    assert entry["n"] == entry["n0"] == 0
    assert entry["pred"] == entry["members"] == [] and entry["price"] > 0
    return key


def test_private_session_reopen_logout(database):
    with TestClient(app) as c:
        assert c.get("/api/session").json() == {"user": None}
        assert c.get("/api/state").status_code == 401
        assert c.get("/api/health").json()["db"] == "sqlite"
        assert c.get("/openapi.json").status_code == 200
        for path in (
            "/var/aero.sqlite3",
            "/resources/data.json",
            "/server/ml.py",
            "/web/assets.json",
        ):
            assert c.get(path).status_code == 404
        assert (
            c.post(
                "/api/auth/register",
                json=USER,
                headers={"Origin": "http://example.org"},
            ).status_code
            == 403
        )
        registration = c.post("/api/auth/register", json=USER)
        assert "httponly" in registration.headers["set-cookie"].lower()
        assert registration.json()["user"]["kind"] == "private"
        assert c.post("/api/auth/register", json=USER).status_code == 409
        assert c.post("/api/reset", json={}).status_code == 403
        key = buy(c)
        assert c.patch(
            "/api/settings",
            json={"price": 500, "compact": True, "budget": 11000, "perLeg": 0},
        ).is_success
        engine = c.get("/api/state").json()["engines"][key]
        assert engine["price"] == engine["valuationPrice"] == 14_000_000
        assert c.patch(
            "/api/engines/" + key, json={"ref": "new-1", "price": 3}
        ).is_success
        entry = post(
            c, "interventions", key=key, title="Contrôle", date="2026-12-17", cost=50
        )["interventions"][0]
        assert c.patch(
            "/api/interventions/" + entry["id"],
            json={"status": "closed", "note": "Validé"},
        ).is_success
        expected = c.get("/api/state").json()
        cookie = c.cookies.get("ap_session")
    with TestClient(app) as c:
        c.cookies.set("ap_session", cookie, domain="testserver.local", path="/")
        assert c.get("/api/state").json() == expected
        post(c, "auth/logout")
        assert (
            c.get("/api/state", headers={"Cookie": "ap_session=" + cookie}).status_code
            == 401
        )
        assert (
            c.post(
                "/api/auth/login", json=dict(LOGIN, password="wrong-123")
            ).status_code
            == 401
        )
        post(c, "auth/login", **LOGIN)
        assert c.get("/api/state").json() == expected
    with sqlite3.connect(database) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert not db.execute("PRAGMA foreign_key_check").fetchall()
    assert LOGIN["password"].encode() not in database.read_bytes()


def test_pair_atomicity_and_flights(client, monkeypatch, database):
    c = client
    post(c, "auth/register", **USER)
    one, two, other, incompatible = buy(c), buy(c), buy(c), buy(c, "GEnx-1B")
    plane = {
        "registration": "F-TEST",
        "type": "Airbus A320neo",
        "left": one,
        "right": two,
    }
    for payload in (
        dict(plane, right=one),
        dict(plane, right=incompatible),
        dict(plane, type="Airbus A320"),
    ):
        assert c.post("/api/aircraft", json=payload).status_code == 422
    post(c, "aircraft", **plane)
    assert (
        c.post(
            "/api/aircraft",
            json=dict(plane, registration="F-TEST2", left=other, right=one),
        ).status_code
        == 409
    )
    assert (
        c.put(
            "/api/aircraft/F-TEST", json={"left": one, "right": incompatible}
        ).status_code
        == 422
    )
    assert c.get("/api/state").json()["aircraft"] == [plane]
    assert c.post("/api/preflight", json={"registration": "F-TEST"}).status_code == 422
    real = ml.analyze
    counter = 0

    def failure(ds, rows):
        nonlocal counter
        counter += 1
        if counter == 2:
            raise ValueError("Échec du second moteur.")
        return real(ds, rows)

    with monkeypatch.context() as m:
        m.setattr(ml, "analyze", failure)
        assert (
            c.post(f"/api/engines/{two}/simulate", json={"count": 1}).status_code == 422
        )
        assert counter == 2
        assert c.get("/api/state").json()["engines"][one]["n"] == 0
    profile = {"id": "custom", "altitude": 25000, "mach": 0.55, "power": 75}
    c.patch(f"/api/engines/{two}", json={"profile": profile}).raise_for_status()
    for i in [1, 2]:
        data = post(c, f"engines/{two}/simulate", count=i)
        for key in (one, two):
            assert (
                data["engines"][key]["n"]
                == len(data["engines"][key]["pred"])
                == (1 if i == 1 else 3)
            )
    with sqlite3.connect(database) as db:
        assert db.execute("SELECT COUNT(*) FROM predictions").fetchone() == (2,)
    # Le profil personnalisé est mémorisé, mais les relevés gardent les régimes
    # réels du moteur donneur : ils ne sont plus forcés à ce réglage.
    assert data["engines"][two]["profile"] == profile
    for key in (one, two):
        table = c.get(f"/api/engines/{key}/readings.csv").text.splitlines()[1:]
        assert len(table) == 3 and all(len(line.split(";")) == 27 for line in table)
    assert data["engines"][one]["profile"] == PROFILE
    post(c, "preflight", registration="F-TEST")
    reset = post(c, f"engines/{one}/reset")
    assert reset["engines"][two]["n"] == reset["engines"][one]["n"] == 0
    assert c.put("/api/aircraft/F-TEST", json={"left": other, "right": one}).is_success
    assert post(c, f"engines/{two}/simulate", count=2)["engines"][one]["n"] == 0
    post(c, "flights", **ROTATION)
    for fields, code in [
        ({"day": 14, "num": 101}, 409),
        ({"day": 13, "num": 800, "out": "07:00"}, 409),
        ({"day": 31, "num": 800}, 422),
        ({"day": 15, "num": 800, "code": "LYS"}, 422),
    ]:
        assert c.post("/api/flights", json={**ROTATION, **fields}).status_code == code
    assert len(c.get("/api/state").json()["flights"]["F-TEST"]) == 1


def test_import_isolation_and_rollback(client):
    c = client
    post(c, "auth/register", **USER)
    raw = c.get("/api/example.csv").content
    files = {"file": ("Flotte été.csv", raw, "text/csv")}
    post(c, "engines/purchase", model=MODEL, ref="AP-303")
    assert c.post("/api/imports", files=files).status_code == 409
    previous = c.get("/api/state").json()
    assert len(previous["engines"]) == 1 and not previous["imports"]
    post(c, "auth/register", **dict(USER, email="autre@example.org"))
    loaded = c.post("/api/imports", files=files).json()
    key = loaded["created"][0]
    url = f"/api/imports/{loaded['imports'][0]['id']}/file"
    assert c.get(url).content == raw
    readings = f"/api/engines/{key}/readings.csv"
    original = c.get(readings).content
    post(c, f"engines/{key}/simulate", count=2)
    assert c.get(readings).content.count(b";releve;") == 2
    post(c, f"engines/{key}/reset")
    assert c.get(readings).content == original
    post(c, "auth/login", **LOGIN)
    assert c.get("/api/state").json() == previous
    assert c.get(url).status_code == c.get(readings).status_code == 404
    assert c.patch(f"/api/engines/{key}", json={"price": 100}).status_code == 404
    assert c.post(f"/api/engines/{key}/simulate", json={"count": 1}).status_code == 404


def test_catalog_manual_and_validation(client):
    c = client
    post(c, "auth/register", **USER)
    products = c.get("/api/catalog").json()["products"]
    assert len(products) == 5
    for product in products:
        key = buy(c, product["model"])
        result = post(c, f"engines/{key}/simulate", count=1)
        assert len(result["engines"][key]["members"]) == 5
    for extra in ({"price": 0}, {"n": 4}, {"pred": [1]}, {"model": "Inconnu"}):
        assert (
            c.post("/api/engines/purchase", json={"model": MODEL, **extra}).status_code
            == 422
        )
    payload = {
        "model": MODEL,
        "ds": 4,
        "ref": "ME-01",
        "sn": "SN-1",
        "price": 1000,
        "profile": PROFILE,
        "n": 100,
    }
    for extra in (
        {"n": 0},
        {"n": True},
        {"price": -1},
        {"profile": dict(PROFILE, mach=5)},
    ):
        assert (
            c.post("/api/engines/manual", json=dict(payload, **extra)).status_code
            == 422
        )
    result = post(c, "engines/manual", **payload)
    key = result["created"][0]
    engine = result["engines"][key]
    assert engine["n"] == engine["n0"] == len(engine["pred"]) == 100
    assert "truth" not in engine
    assert c.patch("/api/engines/" + key, json={"price": 0}).status_code == 422
    assert (
        c.post("/api/engines/" + key + "/simulate", json={"count": 3}).status_code
        == 422
    )
    assert post(c, f"engines/{key}/predict")["engines"][key]["pred"] == engine["pred"]


def test_demos_and_control(client):
    c = client
    assert c.post("/api/demo/4-2/predict", json={}).status_code == 404
    score = post(c, "demo/4-103/predict")
    assert score["prediction"] == pytest.approx(9.33181, abs=0.001)
    post(c, "auth/demo", account="skyway")
    initial = c.get("/api/state").json()
    assert (
        len(initial["engines"]) == 6
        and sum(map(len, initial["flights"].values())) == 12
    )
    assert (
        c.put(
            "/api/aircraft/F-SKYA", json={"left": "4-55", "right": "4-103"}
        ).status_code
        == 409
    )
    post(c, "preflight", registration="F-SKYA")
    ops = {
        "ticket": 1,
        "note": "Inspection",
        "ops": {"step": 4, "inspection": "confirm", "part": "order", "log": ["S11"]},
    }
    assert c.put("/api/operations", json=ops).is_success
    assert (
        c.put("/api/operations", json={"ops": {"models": {"score": 0}}}).status_code
        == 422
    )
    post(c, "auth/demo", account="aerolease")
    assert len(c.get("/api/state").json()["engines"]) == 2
    assert c.post("/api/engines/4-103/predict").status_code == 404
    post(c, "auth/demo", account="skyway")
    assert c.get("/api/state").json()["operations"]["ops"] == ops["ops"]
    restored = post(c, "reset")
    for field in ("engines", "aircraft", "operations", "flights"):
        assert restored[field] == initial[field]


def test_pair_regimes_and_concurrent_writes(client):
    from concurrent.futures import ThreadPoolExecutor

    c = client
    post(c, "auth/register", **USER)
    one = buy(c)
    payload = {
        "model": MODEL,
        "ds": 1,
        "ref": "ME-01",
        "sn": "SN-1",
        "price": 1000,
        "profile": {"id": "1-0", "altitude": 0, "mach": 0, "power": 100},
        "n": 11,
    }
    fixed = post(c, "engines/manual", **payload)["created"][0]
    plane = {
        "registration": "F-TEST",
        "type": "Airbus A320neo",
        "left": one,
        "right": fixed,
    }
    assert c.post("/api/aircraft", json=plane).status_code == 422
    two = buy(c)
    post(c, "aircraft", **dict(plane, right=two))

    def advance(key):
        return post(c, f"engines/{key}/simulate", count=1)["engines"][one]["n"]

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(advance, [one, two])) == [1, 2]
    engines = c.get("/api/state").json()["engines"]
    assert engines[one]["n"] == engines[two]["n"] == 2


def test_reopen_complete_workspace(database):
    """Les rapports et le CSV persistés ne dépendent pas de l'état mémoire du client."""
    with TestClient(app) as c:
        home = c.get("/")
        assert home.is_success and "Aero Predict" in home.text
        post(c, "auth/register", **USER)
        raw = c.get("/api/example.csv").content
        result = c.post("/api/imports", files={"file": ("Flotte.csv", raw)}).json()
        first, second, _ = result["created"]
        post(
            c,
            "aircraft",
            registration="F-TEST",
            type="Airbus A320neo",
            left=first,
            right=second,
        )
        post(c, "flights", **ROTATION)
        post(c, "engines/" + first + "/simulate", count=2)
        post(c, "preflight", registration="F-TEST")
        previous = c.get("/api/state").json()
        post(c, "auth/logout")
    with TestClient(app) as c:
        post(c, "auth/login", **LOGIN)
        resumed = c.get("/api/state").json()
        assert previous == resumed
        original = resumed["imports"][0]["id"]
        assert c.get(f"/api/imports/{original}/file").content == raw
        initial = post(c, "engines/" + first + "/reset")
        assert initial["engines"] == result["engines"]
