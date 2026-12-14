"""Parcours complet de l’exemple livré, dans une base éphémère."""
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from server.main import app


def test_uploaded_example(tmp_path, monkeypatch):
    monkeypatch.setenv("AP_DB", str(tmp_path / "demo.sqlite3"))
    example = Path(__file__).resolve().parents[1] / "examples" / "Moteurs-Aero-Predict.csv"
    with TestClient(app) as client:
        response = client.get("/api/example.csv")
        assert response.content == example.read_bytes()
        client.post("/api/auth/register", json=dict(company="Essai", name="Essai",
                    email="essai@example.com", password="Password1!")).raise_for_status()
        bad = response.content.replace(b"AP-303;", b"AP-301;")
        invalid = client.post("/api/imports", files={"file": (example.name, bad, "text/csv")})
        assert invalid.status_code == 422
        assert not client.get("/api/state").json()["engines"]
        state = client.post("/api/imports", files={"file": (example.name, response.content, "text/csv")})
        state.raise_for_status()
        result = state.json()
        assert len(result["created"]) == 3
        engines = {e["ref"]: e for e in result["engines"].values()}
        for ref, count, value in (("AP-301", 281, 29.54915), ("AP-302", 94, 106.50405),
                                  ("AP-303", 199, 50.74330)):
            e = engines[ref]
            assert e["n"] == e["n0"] == len(e["pred"]) == count
            assert e["pred"][-1] == pytest.approx(value, abs=1e-4)
            assert "truth" not in e
        file_id = result["imports"][0]["id"]
        assert client.get(f"/api/imports/{file_id}/file").content == response.content


def test_manual_measures(tmp_path, monkeypatch):
    """Saisie manuelle : même analyse qu'un import, erreurs citant le vol et la colonne."""
    monkeypatch.setenv("AP_DB", str(tmp_path / "manual.sqlite3"))
    with TestClient(app) as client:
        client.post("/api/auth/register", json=dict(company="Essai", name="Essai",
                    email="saisie@example.com", password="Password1!")).raise_for_status()
        catalog = client.get("/api/catalog").json()
        assert len(catalog["measures"]) == 24
        rows = client.get("/api/example-measures", params={"model": "LEAP-1A"}).json()["rows"]
        assert len(rows) == 200 and all(len(r) == 24 for r in rows)

        def post(rows, model="LEAP-1A"):
            return client.post("/api/engines/measures", json=dict(model=model, rows=rows))

        cases = [
            ([rows[0][:20]], "Vol 1 : 24 valeurs attendues"),
            ([rows[0][:5] + ["abc"] + rows[0][6:]], "Vol 1 · T30"),
            ([rows[0], rows[1][:3] + [""] + rows[1][4:]], "Vol 2 · T2 · température entrée"),
            ([rows[0][:3] + [1e9] + rows[0][4:]], "hors de la plage"),
            ([], "au moins un vol"),
        ]
        for bad, text in cases:
            response = post(bad)
            assert response.status_code == 422 and text in response.json()["detail"], response.text
        assert post(rows, "Inconnu").status_code == 422
        assert not client.get("/api/state").json()["engines"]
        result = post(rows)
        result.raise_for_status()
        state = result.json()
        engine = state["engines"][state["created"][0]]
        assert engine["n"] == engine["n0"] == len(engine["pred"]) == 200
        assert engine["ref"].startswith("AP-") and engine["source"] == "saisie"
