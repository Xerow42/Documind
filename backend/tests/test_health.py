from dataclasses import replace

from fastapi.testclient import TestClient

from app import main
from app.routers import documents


def test_health_check(monkeypatch, tmp_path):
    settings = replace(main.settings, database_path=str(tmp_path / "health.db"))
    monkeypatch.setattr(main, "settings", settings)
    monkeypatch.setattr(documents, "settings", settings)
    with TestClient(main.app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert "model_loaded" in body
