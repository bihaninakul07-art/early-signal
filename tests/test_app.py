from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
STUDENT = dict(course=12, age=20, application_order=1, daytime=1, scholarship=0,
               displaced=1, fees_paid=1, debtor=0, enrolled=6, evaluations=8, approved=6, grade=13)


def predict(stage="semester1", **changes):
    return client.post("/api/predict", json={"stage": stage, "student": {**STUDENT, **changes}})


def test_pages_and_health():
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["ok"]


def test_both_stages_predict_with_all_models():
    for stage in ("admission", "semester1"):
        body = predict(stage).json()
        assert 0 <= body["risk"] <= 1 and len(body["models"]) == 6


def test_failing_units_raises_risk():
    assert predict(approved=0, grade=0).json()["risk"] > predict().json()["risk"]


def test_impossible_input_rejected():
    assert predict(approved=8).status_code == 422
    assert predict(age=5).status_code == 422
