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
