import pytest

from app.core.config import settings
from app.schemas.prediction import EXAMPLE, QUICK_EXAMPLE
from tests.dev_model import csv_columns


@pytest.fixture
def saved(client):
    """One prediction from each input method: Malignant, Benign, Malignant."""
    client.post("/api/predict", json=EXAMPLE)
    client.post("/api/predict/quick", json=QUICK_EXAMPLE)
    csv = ",".join(csv_columns()) + "\n" + ",".join(map(str, EXAMPLE.values()))
    client.post("/api/predict/batch", files={"file": ("tumors.csv", csv)})
    return client


def test_newest_first(saved):
    body = saved.get("/api/history").json()

    assert body["total"] == 3
    assert [item["source"] for item in body["items"]] == ["csv", "quick", "advanced"]


def test_filters(saved):
    benign = saved.get("/api/history?prediction=Benign").json()
    both = saved.get("/api/history?prediction=Malignant&source=csv").json()

    assert [item["source"] for item in benign["items"]] == ["quick"]
    assert both["total"] == 1
    assert saved.get("/api/history?source=unknown").status_code == 422


def test_pages(saved):
    body = saved.get("/api/history?limit=1&offset=1").json()

    assert body["total"] == 3
    assert [item["source"] for item in body["items"]] == ["quick"]


def test_stats(saved):
    assert saved.get("/api/history/stats").json() == {
        "total": 3, "benign": 1, "malignant": 2,
    }


def test_detail_matches_the_prediction(client):
    result = client.post("/api/predict/quick", json=QUICK_EXAMPLE).json()
    record = client.get(f"/api/history/{result['id']}").json()

    assert record["features"] == QUICK_EXAMPLE
    assert record["confidence"] == result["confidence"]


def test_delete_one(saved):
    record_id = saved.get("/api/history").json()["items"][0]["id"]

    assert saved.delete(f"/api/history/{record_id}").status_code == 204
    assert saved.get(f"/api/history/{record_id}").status_code == 404
    assert saved.delete(f"/api/history/{record_id}").status_code == 404
    assert saved.get("/api/history").json()["total"] == 2


def test_delete_all(saved):
    assert saved.delete("/api/history").status_code == 204
    assert saved.get("/api/history").json() == {"total": 0, "items": []}


def test_prediction_still_works_if_saving_fails(client, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "database_path", tmp_path / "no-folder" / "x.db")
    response = client.post("/api/predict", json=EXAMPLE)

    assert response.status_code == 200
    assert response.json()["id"] is None
