from fastapi.testclient import TestClient
from main import app


def test_health():
    with TestClient(app) as c:
        r = c.get("/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_ok():
    with TestClient(app) as c:
        r = c.post("/predict", json={"age": 40, "sex": "F", "ward": "Maternity", "transport": "Bus",
                                     "distance_km": 8.5, "monthly_income": 200,
                                     "days_waited": 30, "prev_missed": 3,
                                     "has_phone": "Yes", "sms_reminder": "No"})
        assert r.status_code == 200
        assert 0 <= r.json()["probability_missed"] <= 1


def test_missing_values_are_allowed():
    with TestClient(app) as c:
        r = c.post("/predict", json={"days_waited": 5, "prev_missed": 0})
        assert r.status_code == 200


def test_bad_input_rejected():
    with TestClient(app) as c:
        r = c.post("/predict", json={"days_waited": -4, "prev_missed": 0})
        assert r.status_code == 422