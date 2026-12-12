from fastapi.testclient import TestClient

from src.core.http_api import create_akis_http_app


def test_http_api_health_and_token_protection() -> None:
    async def fake_health() -> dict:
        return {"status": "healthy", "components": {}}

    app = create_akis_http_app(health_eval_fn=fake_health, api_token="secret-123")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    assert client.get("/akis/status").status_code == 401
    r_ok = client.get("/akis/status", headers={"x-akis-token": "secret-123"})
    assert r_ok.status_code == 200
    assert r_ok.json()["version"] == "2.0.0"
    assert r_ok.json()["robotics_enabled"] is False

