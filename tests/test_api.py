from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_and_index():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    r = client.get("/")
    assert r.status_code == 200 and "MedQueue AI" in r.text


def test_state_shape_and_alerts():
    r = client.get("/api/state")
    assert r.status_code == 200
    body = r.json()
    assert set(body["queue_by_acuity"]) == {"1", "2", "3", "4", "5"}
    assert body["queue_total"] == sum(body["queue_by_acuity"].values())
    assert body["alerts"]


def test_forecast_and_predict_wait():
    r = client.get("/api/forecast", params={"hours": 6})
    assert r.status_code == 200
    assert len(r.json()["forecast"]) == 6
    r = client.get("/api/predict-wait", params={"acuity": 2})
    # 200 when models are trained (normal), 503 with explanation otherwise.
    assert r.status_code in (200, 503)
    if r.status_code == 200:
        lo, hi = r.json()["interval_10_90_min"]
        assert 0 <= lo <= hi


def test_whatif_endpoint():
    r = client.post("/api/whatif", json={"doctors": 10, "nurses": 7,
                                          "beds": 26, "surge": 1.2})
    assert r.status_code == 200
    result = r.json()["result"]
    assert result["mean_wait_min"] >= 0
    assert 0 <= result["lwbs_rate"] <= 1


def test_whatif_validation():
    r = client.post("/api/whatif", json={"doctors": 1})
    assert r.status_code == 422
