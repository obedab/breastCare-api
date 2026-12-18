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
    import sqlite3

    from app.db import history

    def broken():
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(history, "_connect", broken)
    response = client.post("/api/predict", json=EXAMPLE)

    assert response.status_code == 200
    assert response.json()["id"] is None


def test_search_by_patient_id(client):
    rows = [",".join(map(str, EXAMPLE.values()))] * 3
    csv = "patient_id," + ",".join(csv_columns()) + "\n"
    csv += "\n".join(f"{pid},{row}" for pid, row in zip(["HB-001", "HB-002", "KG-7"], rows))
    client.post("/api/predict/batch", files={"file": ("tumors.csv", csv)})

    found = client.get("/api/history?patient=hb-").json()

    assert found["total"] == 2
    assert [item["patient_id"] for item in found["items"]] == ["HB-002", "HB-001"]
    assert client.get("/api/history?patient=x" + "1" * 64).status_code == 422


def test_old_database_gets_the_patient_id_column(tmp_path, monkeypatch):
    import sqlite3

    from app.db import history

    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE predictions (id INTEGER PRIMARY KEY, features TEXT)")
    monkeypatch.setattr(settings, "database_path", path)
    history.create_table()

    with sqlite3.connect(path) as db:
        columns = [row[1] for row in db.execute("PRAGMA table_info(predictions)")]
    assert "patient_id" in columns


def test_patient_id_of_one_prediction(client):
    result = client.post("/api/predict", json={**EXAMPLE, "patient_id": " HB-55 "}).json()
    record = client.get(f"/api/history/{result['id']}").json()

    assert result["patient_id"] == record["patient_id"] == "HB-55"
    assert record["features"] == EXAMPLE


def test_patient_id_is_optional_and_limited(client):
    blank = {**QUICK_EXAMPLE, "patient_id": "  "}

    assert client.post("/api/predict/quick", json=blank).json()["patient_id"] is None
    assert client.post("/api/predict/quick", json=QUICK_EXAMPLE).status_code == 200
    too_long = {**QUICK_EXAMPLE, "patient_id": "x" * 65}
    assert client.post("/api/predict/quick", json=too_long).status_code == 422
