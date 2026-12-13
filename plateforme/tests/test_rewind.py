"""Retour dans le temps de la flotte et création d'un moteur sans référence ni série."""

import pytest
from fastapi.testclient import TestClient

from server.main import app


@pytest.fixture
def skyway(tmp_path, monkeypatch):
    monkeypatch.setenv("AP_DB", str(tmp_path / "rewind.sqlite3"))
    with TestClient(app) as c:
        c.post("/api/auth/demo", json={"account": "skyway"}).raise_for_status()
        yield c


def post(c, path, **payload):
    response = c.post("/api/" + path, json=payload)
    assert response.status_code == 200, response.text[:300]
    return response.json()


def test_rewind_restores_the_past_and_replays_identically(skyway):
    start = skyway.get("/api/state").json()
    assert start["clockStart"] == "2026-12-13"
    first = post(skyway, "fleet/advance", days=3)
    mid = post(skyway, "fleet/advance", days=2)
    back = post(skyway, "fleet/rewind", until="2026-12-16")
    assert back["clock"] == "2026-12-16" and back["settings"]["clock"] == "2026-12-16"
    assert back["engines"] == first["engines"]
    # « Jour suivant » rejoue exactement les mêmes relevés.
    again = post(skyway, "fleet/advance", days=2)
    assert again["engines"] == mid["engines"]
    # Retour jusqu'au premier jour : l'état initial est retrouvé.
    zero = post(skyway, "fleet/rewind", until="2026-12-13")
    assert zero["engines"] == start["engines"] and zero["clock"] == "2026-12-13"


def test_rewind_cancels_later_revisions_and_replays(skyway):
    post(skyway, "fleet/advance", days=3)
    post(skyway, "engines/4-103/repair")
    after = post(skyway, "fleet/advance", days=2)
    revised = after["engines"]["4-103"]
    assert revised["events"] and revised["events"][0]["day"] == "2026-12-16"
    back = post(skyway, "fleet/rewind", until="2026-12-15")
    engine = back["engines"]["4-103"]
    assert engine["events"] == [] and engine["since"] == 0
    # Sans la révision, la même avance redonne la trajectoire d'origine (sans révision).
    replay = post(skyway, "fleet/advance", days=1)["engines"]["4-103"]
    assert replay["events"] == [] and replay["since"] == 0


def test_rewind_keeps_an_older_revision(skyway):
    post(skyway, "fleet/advance", days=2)
    post(skyway, "engines/4-4/repair")
    post(skyway, "fleet/advance", days=1)
    full = post(skyway, "fleet/advance", days=3)["engines"]["4-4"]
    post(skyway, "fleet/rewind", until="2026-12-16")
    state = post(skyway, "fleet/rewind", until="2026-12-15")["engines"]["4-4"]
    assert [e["day"] for e in state["events"]] == ["2026-12-15"]
    assert post(skyway, "fleet/advance", days=4)["engines"]["4-4"] == full


@pytest.mark.parametrize("until", ["2026-12-12", "2026-12-20", "2026-12-18"])
def test_rewind_refuses_out_of_range_dates(skyway, until):
    post(skyway, "fleet/advance", days=5)
    response = skyway.post("/api/fleet/rewind", json={"until": until})
    assert response.status_code == 422
    assert "Choisissez une date entre le 2026-12-13" in response.text


def test_rewind_refuses_bad_input(skyway):
    for bad in ({"until": "2026-13-45"}, {"until": "demain"}, {}, {"days": 1}):
        assert skyway.post("/api/fleet/rewind", json=bad).status_code == 422
    assert "Date invalide" in skyway.post(
        "/api/fleet/rewind", json={"until": "2026-13-45"}
    ).text


def test_purchase_and_manual_without_ref_or_serial(skyway):
    post(skyway, "auth/register", email="c@example.org", password="test-1234",
         name="Cléo", company="Essai")
    products = {p["model"]: p for p in skyway.get("/api/catalog").json()["products"]}
    assert products["GEnx-1B"]["maker"] == "GE Aerospace"
    assert products["GEnx-1B"]["aircraft"] == "Boeing 787-9"
    assert products["GEnx-1B"]["price"] == 35_000_000
    assert all(p["maxFlights"] >= 300 for p in products.values())
    bought = post(skyway, "engines/purchase", model="LEAP-1A")
    new = bought["engines"][bought["created"][0]]
    assert new["ref"].startswith("AP-") and new["sn"].startswith("SN-")
    manual = post(skyway, "engines/manual", model="CFM56-7B", n=40)
    engine = manual["engines"][manual["created"][0]]
    assert engine["n"] == engine["n0"] == 40 and engine["price"] == 5_000_000
    assert engine["ds"] == 2 and engine["ref"] != new["ref"] and engine["sn"] != new["sn"]
    # Anciens appels : référence, série, prix, jeu et régime fournis restent respectés.
    old = post(skyway, "engines/manual", model="LEAP-1A", ref="me-01", sn="sn-1",
               price=1000, ds=4, n=10,
               profile={"id": "4-35", "altitude": 35000, "mach": 0.84, "power": 100})["engines"]
    assert any(e["ref"] == "ME-01" and e["price"] == 1000 for e in old.values())


def test_manual_flight_limit_is_refused_in_french(skyway):
    post(skyway, "auth/register", email="d@example.org", password="test-1234",
         name="Dan", company="Essai")
    limit = {p["model"]: p["maxFlights"]
             for p in skyway.get("/api/catalog").json()["products"]}["LEAP-1A"]
    response = skyway.post("/api/engines/manual", json={"model": "LEAP-1A", "n": limit + 1})
    assert response.status_code == 422 and "au plus" in response.text
    assert skyway.post("/api/engines/manual", json={"model": "LEAP-1A", "n": limit}).status_code == 200


def test_rewind_between_two_revisions_replays_the_second_donor(skyway):
    post(skyway, "fleet/advance", days=2)
    post(skyway, "engines/4-4/repair")
    post(skyway, "fleet/advance", days=2)
    post(skyway, "engines/4-4/repair")
    full = post(skyway, "fleet/advance", days=2)["engines"]["4-4"]
    assert len(full["events"]) == 2
    kept = post(skyway, "fleet/rewind", until="2026-12-16")["engines"]["4-4"]
    assert [e["day"] for e in kept["events"]] == ["2026-12-15"]
    # Rejouer la même suite (avance, révision, avance) redonne exactement le même état.
    post(skyway, "fleet/advance", days=1)
    post(skyway, "engines/4-4/repair")
    assert post(skyway, "fleet/advance", days=2)["engines"]["4-4"] == full


def test_rewind_refuses_when_an_engine_was_added_later(skyway):
    post(skyway, "fleet/advance", days=5)
    post(skyway, "engines/purchase", model="LEAP-1A")
    response = skyway.post("/api/fleet/rewind", json={"until": "2026-12-15"})
    assert response.status_code == 422 and "ajouté ou modifié après" in response.text
    # Un retour à une date postérieure à la création reste possible.
    post(skyway, "fleet/advance", days=2)
    assert skyway.post("/api/fleet/rewind", json={"until": "2026-12-19"}).status_code == 200


def test_rewind_keeps_flights_without_a_recorded_day(skyway, tmp_path):
    """Les vols d'avant l'horloge (sans ligne flight_days) survivent à un retour au premier jour."""
    import sqlite3

    before = post(skyway, "engines/4-4/simulate", count=2)["engines"]["4-4"]["n"]
    with sqlite3.connect(tmp_path / "rewind.sqlite3") as db:
        db.execute("DELETE FROM flight_days WHERE key='4-4'")
    post(skyway, "fleet/advance", days=3)
    back = post(skyway, "fleet/rewind", until="2026-12-13")
    assert back["engines"]["4-4"]["n"] == before
