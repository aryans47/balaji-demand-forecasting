"""API tests (FR-09). Skipped where FastAPI/httpx are not installed; they run on your Mac and in CI."""

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")


@pytest.fixture
def client(sd, monkeypatch):
    import api.main as main
    from fastapi.testclient import TestClient
    monkeypatch.setattr(main, "_data", sd)
    monkeypatch.setenv("API_KEY", "secret")
    return TestClient(main.app)


def test_api_health_and_forecast(client):
    assert client.get("/v1/health").json()["status"] == "ok"
    r = client.get("/v1/forecast", params={"sku_id": "WAF-MS-045", "territory_id": "GJ-AHM"})
    assert r.status_code == 200 and len(r.json()["forecasts"]) == 4
    assert "X-Request-ID" in r.headers


def test_api_errors(client):
    r = client.get("/v1/forecast", params={"sku_id": "NOPE", "territory_id": "GJ-AHM"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "unknown_sku"
    r = client.get("/v1/forecast", params={"sku_id": "WAF-MS-045"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_parameter"
    r = client.get("/v1/accuracy", params={"group_by": "colour"})
    assert r.status_code == 400


def test_api_simulate_and_admin(client):
    r = client.post("/v1/replenishment/simulate",
                    json={"distributor_id": "D-GJ-AHM-01", "sku_id": "WAF-MS-045", "on_hand": 0})
    assert r.status_code == 200 and r.json()["recommended_order_units"] > 0
    assert client.post("/v1/admin/reload").status_code == 401
    assert client.get("/v1/alerts").json()["total"] == 1
