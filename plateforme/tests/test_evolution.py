"""Usure cohérente : trajectoires donneuses, horloge de flotte, révision manuelle."""

import pytest
from fastapi.testclient import TestClient

from server.main import app


@pytest.fixture
def skyway(tmp_path, monkeypatch):
    """Session sur le compte de démonstration SkyWay (6 moteurs, 3 avions)."""
    monkeypatch.setenv("AP_DB", str(tmp_path / "evolution.sqlite3"))
    with TestClient(app) as c:
        c.post("/api/auth/demo", json={"account": "skyway"}).raise_for_status()
        yield c


def post(c, path, **payload):
    response = c.post("/api/" + path, json=payload)
    assert response.status_code == 200, response.text[:300]
    return response.json()


def engines(c):
    return c.get("/api/state").json()["engines"]


def test_wear_never_recovers_without_revision(skyway):
    """(a) Sans révision, l'estimation ne remonte pas ; le moteur finit plus bas qu'au départ."""
    start = engines(skyway)["4-103"]["pred"][-1]
    # 20 jours à 2 vols : 40 vols demandés, mais 4-103 n'en a que 12 devant lui.
    after = post(skyway, "fleet/advance", days=20)["engines"]["4-103"]
    pred = after["pred"]
    low = float("inf")
    for value in pred[145:]:
        low = min(low, value)
        assert value <= low + 5
    assert pred[-1] < start and after["n"] == 145 + 12 and after["grounded"]


def test_forty_flights_on_a_free_plane(skyway):
    """Même règle sur 40 vols réellement volés (avion libre F-SKYC)."""
    start = engines(skyway)["4-4"]["pred"][-1]
    pred = post(skyway, "fleet/advance", days=20)["engines"]["4-4"]["pred"]
    assert len(pred) == 208 + 40
    low = float("inf")
    for value in pred[208:]:
        low = min(low, value)
        assert value <= low + 5
    assert pred[-1] < start


def test_repair_restarts_a_healthy_trajectory(skyway):
    """(b) Après révision, l'estimation repart haute et l'événement est enregistré."""
    post(skyway, "fleet/advance", days=6)
    before = engines(skyway)["4-103"]
    assert before["grounded"] and before["pred"][-1] < 10
    revised = post(skyway, "engines/4-103/repair")["engines"]["4-103"]
    assert revised["events"] == [
        {"cycle": before["n"] + 1, "kind": "revision", "day": "2026-12-19"}
    ]
    assert revised["since"] == before["n"] and not revised["grounded"]
    assert revised["pred"] == before["pred"]  # aucun relevé nouveau : historique inchangé
    after = post(skyway, "fleet/advance", days=3)["engines"]["4-103"]
    assert after["n"] == before["n"] + 6 and after["pred"][-1] > 100
    # L'historique antérieur à la révision n'est pas réécrit.
    assert after["pred"][:before["n"]] == before["pred"]
    assert after["events"] == revised["events"] and after["since"] == before["n"]
    # Réviser deux fois de suite, sans vol entre les deux, est refusé.
    assert skyway.post("/api/engines/4-103/repair").status_code == 200
    assert skyway.post("/api/engines/4-103/repair").status_code == 409


def test_repair_needs_flights(skyway):
    post(skyway, "auth/register", email="a@example.org", password="test-1234",
         name="Alice", company="Essai")
    key = post(skyway, "engines/purchase", model="LEAP-1A")["created"][0]
    answer = skyway.post(f"/api/engines/{key}/repair")
    assert answer.status_code == 400 and "aucun vol" in answer.json()["detail"]


def test_grounded_engine_blocks_its_aircraft(skyway):
    """(c) Un moteur en fin de vie immobilise son avion, jusqu'à la révision."""
    post(skyway, "fleet/advance", days=10)
    state = skyway.get("/api/state").json()["engines"]
    assert state["4-103"]["grounded"]
    frozen = state["4-55"]["n"]
    post(skyway, "fleet/advance", days=3)
    assert engines(skyway)["4-55"]["n"] == frozen
    for key in ("4-103", "4-55"):
        refusal = skyway.post(f"/api/engines/{key}/simulate", json={"count": 1})
        assert refusal.status_code == 409 and "révision" in refusal.json()["detail"]
    grounded_at = state["4-103"]["n"]
    post(skyway, "engines/4-103/repair")
    assert engines(skyway)["4-55"]["n"] == frozen
    flown = post(skyway, "fleet/advance", days=1)["engines"]
    assert flown["4-55"]["n"] == frozen + 2 and flown["4-103"]["n"] == grounded_at + 2


def test_fleet_clock_advances_planes(skyway):
    """(d) L'horloge avance et les avions libres volent perDay vols par jour."""
    state = skyway.get("/api/state").json()
    assert state["clock"] == "2026-12-13" and state["perDay"] == 2
    start = {k: e["n"] for k, e in state["engines"].items()}
    after = post(skyway, "fleet/advance", days=2)
    assert after["clock"] == after["settings"]["clock"] == "2026-12-15"
    assert all(e["n"] == start[k] + 4 for k, e in after["engines"].items())
    later = post(skyway, "fleet/advance", until="2026-12-20")
    assert later["clock"] == "2026-12-20"
    assert later["engines"]["4-4"]["n"] == start["4-4"] + 4 + 10
    for bad in ({"days": 0}, {"days": 32}, {"until": "2026-12-20"},
                {"until": "2028-01-01"}, {"until": "pas-une-date"}, {},
                {"days": 1, "until": "2026-12-25"}):
        assert skyway.post("/api/fleet/advance", json=bad).status_code == 422
    assert skyway.get("/api/state").json()["clock"] == "2026-12-20"


def test_unmounted_engines_do_not_fly(skyway):
    post(skyway, "auth/register", email="b@example.org", password="test-1234",
         name="Bob", company="Essai")
    key = post(skyway, "engines/purchase", model="LEAP-1A")["created"][0]
    state = post(skyway, "fleet/advance", days=3)
    assert state["engines"][key]["n"] == 0 and state["clock"] == "2026-12-16"


def test_reset_removes_later_revisions(skyway):
    """(e) La remise à zéro supprime les révisions et rétablit la trajectoire d'origine."""
    initial = engines(skyway)["4-103"]
    post(skyway, "fleet/advance", days=3)
    post(skyway, "engines/4-103/repair")
    post(skyway, "fleet/advance", days=2)
    assert engines(skyway)["4-103"]["events"]
    reset = post(skyway, "engines/4-103/reset")["engines"]
    assert reset["4-103"]["events"] == [] and reset["4-103"]["since"] == 0
    assert reset["4-103"] == initial and not reset["4-103"]["grounded"]
    # Le flux est reproductible : le même avancement redonne les mêmes estimations.
    first = post(skyway, "fleet/advance", days=2)["engines"]["4-103"]["pred"]
    post(skyway, "engines/4-103/reset")
    assert post(skyway, "fleet/advance", days=2)["engines"]["4-103"]["pred"] == first


def test_catalog_has_study_prices(skyway):
    """(f) Le catalogue reprend les valeurs centrales de l'étude R&D."""
    prices = {p["model"]: p["price"] for p in skyway.get("/api/catalog").json()["products"]}
    assert prices == {
        "GEnx-1B": 35_000_000, "LEAP-1A": 14_000_000, "LEAP-1B": 14_000_000,
        "CFM56-5B": 5_000_000, "CFM56-7B": 5_000_000,
    }
    state = skyway.get("/api/state").json()["engines"]
    assert state["4-103"]["valuationPrice"] == 35_000_000
    assert state["4-2"]["valuationPrice"] == 14_000_000


def test_aerolease_values_at_model_price(tmp_path, monkeypatch):
    monkeypatch.setenv("AP_DB", str(tmp_path / "lease.sqlite3"))
    with TestClient(app) as c:
        post(c, "auth/demo", account="aerolease")
        assert all(e["valuationPrice"] == e["price"] == 5_000_000
                   for e in engines(c).values())


def test_engine_created_before_donors_gets_one_lazily(tmp_path, monkeypatch):
    """Un moteur d'une ancienne base (sans donneur) est rattaché au premier vol."""
    import json
    import sqlite3

    path = tmp_path / "ancien.sqlite3"
    monkeypatch.setenv("AP_DB", str(path))
    with TestClient(app) as c:
        post(c, "auth/demo", account="aerolease")
        with sqlite3.connect(path) as db:
            for key, meta in db.execute("SELECT key,metadata FROM engines").fetchall():
                meta = json.loads(meta)
                meta.pop("donor"), meta.pop("donor0")
                db.execute("UPDATE engines SET metadata=? WHERE key=?",
                           (json.dumps(meta), key))
        before = engines(c)["1-82"]
        assert before["grounded"] is False
        after = post(c, "fleet/advance", days=1)  # AeroLease n'a aucun avion
        assert after["engines"]["1-82"]["n"] == before["n"]
        # Le rattachement paresseux se fait par un vol demandé sur le moteur.
        flown = post(c, "engines/1-82/simulate", count=2)["engines"]["1-82"]
        assert flown["n"] == before["n"] + 2
        assert post(c, "engines/1-82/reset")["engines"]["1-82"] == before


def test_legacy_engine_reset_replays_identically(tmp_path, monkeypatch):
    """Un moteur sans donneur, remis à zéro, rejoue exactement les mêmes relevés."""
    import json
    import sqlite3

    path = tmp_path / "ancien2.sqlite3"
    monkeypatch.setenv("AP_DB", str(path))
    with TestClient(app) as c:
        post(c, "auth/demo", account="aerolease")
        with sqlite3.connect(path) as db:
            for key, meta in db.execute("SELECT key,metadata FROM engines").fetchall():
                meta = json.loads(meta)
                meta.pop("donor"), meta.pop("donor0")
                db.execute("UPDATE engines SET metadata=? WHERE key=?",
                           (json.dumps(meta), key))
        first = post(c, "engines/2-232/simulate", count=2)["engines"]["2-232"]["pred"][-2:]
        post(c, "engines/2-232/reset")
        again = post(c, "engines/2-232/simulate", count=2)["engines"]["2-232"]["pred"][-2:]
        assert first == again


def test_advance_survives_an_engine_at_the_cap(skyway, monkeypatch):
    """Un moteur au plafond de vols immobilise son avion sans bloquer l'horloge."""
    from server import fleet

    before = skyway.get("/api/state").json()["clock"]
    monkeypatch.setattr(fleet, "MAX_FLIGHTS", 2)
    after = post(skyway, "fleet/advance", days=5)
    assert after["clock"] > before
    # Le vol demandé à la main reste refusé avec un message français.
    response = skyway.post("/api/engines/4-55/simulate", json={"count": 2})
    assert response.status_code in (409, 422)


def test_impossible_date_is_refused_in_french(skyway):
    """Une date bien formée mais impossible donne un 422 en français."""
    response = skyway.post("/api/fleet/advance", json={"until": "2026-13-45"})
    assert response.status_code == 422
    assert "Date invalide" in response.text


def test_remaining_is_zero_when_grounded(skyway):
    """Le serveur expose `remaining` : 0 en fin de vie, estimation sinon."""
    post(skyway, "fleet/advance", days=20)
    e = engines(skyway)["4-103"]
    assert e["grounded"] and e["remaining"] == 0


def _strip_offsets(path):
    """Simule une base d'avant le raccord continu : donneurs sans décalage enregistré."""
    import json
    import sqlite3

    with sqlite3.connect(path) as db:
        for key, meta in db.execute("SELECT key,metadata FROM engines").fetchall():
            meta = json.loads(meta)
            for name in ("donor", "donor0"):
                meta[name].pop("off", None)
            meta.pop("sansdecalage", None)
            db.execute("UPDATE engines SET metadata=? WHERE key=?", (json.dumps(meta), key))


def _offsets(path, key):
    import json
    import sqlite3

    with sqlite3.connect(path) as db:
        meta = json.loads(db.execute("SELECT metadata FROM engines WHERE key=?", (key,)).fetchone()[0])
    return meta


def test_flights_carry_a_stored_offset_and_replay_identically(tmp_path, monkeypatch):
    """Le décalage est stocké avec le donneur ; rejeu, retour et remise à zéro le retrouvent."""
    path = tmp_path / "decalage.sqlite3"
    monkeypatch.setenv("AP_DB", str(path))
    with TestClient(app) as c:
        post(c, "auth/demo", account="skyway")
        meta = _offsets(path, "4-2")
        assert any(meta["donor0"]["off"]) and meta["donor"]["off"] == meta["donor0"]["off"]
        first = post(c, "fleet/advance", days=3)["engines"]["4-2"]["pred"]
        post(c, "engines/4-2/reset")
        assert post(c, "fleet/advance", days=3)["engines"]["4-2"]["pred"] == first
        post(c, "fleet/rewind", until="2026-12-17")
        assert post(c, "fleet/advance", days=2)["engines"]["4-2"]["pred"] == first
        # Une révision repart d'un donneur neuf, sans décalage : le moteur est comme neuf.
        post(c, "engines/4-2/repair")
        assert not any(_offsets(path, "4-2")["donor"]["off"])


def test_database_without_offset_gets_it_lazily_without_changing_flown_rows(tmp_path, monkeypatch):
    """Base existante sans décalage : calcul paresseux et déterministe, vols enregistrés intacts."""
    fresh = tmp_path / "neuve.sqlite3"
    old = tmp_path / "ancienne.sqlite3"
    monkeypatch.setenv("AP_DB", str(fresh))
    with TestClient(app) as c:
        post(c, "auth/demo", account="aerolease")
        expected = post(c, "engines/1-82/simulate", count=2)["engines"]["1-82"]["pred"]
        offset = _offsets(fresh, "1-82")["donor0"]["off"]
    monkeypatch.setenv("AP_DB", str(old))
    with TestClient(app) as c:
        post(c, "auth/demo", account="aerolease")
        _strip_offsets(old)
        # Aucun vol reçu : le décalage calculé est celui d'une base neuve, les vols sont identiques.
        assert post(c, "engines/1-82/simulate", count=2)["engines"]["1-82"]["pred"] == expected
        assert _offsets(old, "1-82")["donor0"]["off"] == offset
        # Vols reçus avant le décalage : ils ne bougent pas, et la suite reste sans décalage.
        _strip_offsets(old)
        before = engines(c)["1-82"]["pred"]
        after = post(c, "engines/1-82/simulate", count=2)["engines"]["1-82"]["pred"]
        assert after[:len(before)] == before and not any(_offsets(old, "1-82")["donor"].get("off", []))
        # La remise à zéro rend le décalage au moteur : même rejeu qu'une base neuve.
        post(c, "engines/1-82/reset")
        assert _offsets(old, "1-82")["donor0"]["off"] == offset
        assert post(c, "engines/1-82/simulate", count=2)["engines"]["1-82"]["pred"] == expected


def test_revision_without_flight_keeps_its_fresh_donor_without_offset(tmp_path, monkeypatch):
    """Révision posée sans vol reçu sur une base sans décalage : le tronçon neuf reste sans décalage."""
    path = tmp_path / "revision.sqlite3"
    monkeypatch.setenv("AP_DB", str(path))
    with TestClient(app) as c:
        post(c, "auth/demo", account="skyway")
        _strip_offsets(path)
        post(c, "engines/4-2/repair")
        post(c, "fleet/advance", days=2)
        meta = _offsets(path, "4-2")
        assert any(meta["donor0"]["off"]) and not any(meta["donor"]["off"])
