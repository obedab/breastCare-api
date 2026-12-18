import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer

from app.services.csv_reader import MAX_BYTES, MAX_ROWS
from tests.dev_model import csv_columns


@pytest.fixture
def table() -> pd.DataFrame:
    """Rows 19 to 22 of the dataset, with the extra columns of the real CSV."""
    rows = load_breast_cancer().data[19:23]
    data = pd.DataFrame(rows, columns=csv_columns()).astype(object)
    data.insert(0, "id", [101, 102, 103, 104])
    data.insert(1, "diagnosis", ["B", "B", "B", "M"])
    data["Unnamed: 32"] = ""
    return data


def upload(client, content: str | bytes, name: str = "tumors.csv"):
    return client.post("/api/predict/batch", files={"file": (name, content)})


def test_valid_file(client, table):
    body = upload(client, table.to_csv(index=False)).json()

    assert (body["total"], body["benign"], body["malignant"]) == (4, 3, 1)
    assert [r["row"] for r in body["results"]] == [1, 2, 3, 4]
    assert body["results"][3]["prediction"] == "Malignant"
    assert body["errors"] == []


def test_batch_and_single_predictions_agree(client, table):
    batch = upload(client, table.to_csv(index=False)).json()["results"][0]
    values = table.iloc[0][csv_columns()].to_dict()
    single = client.post(
        "/api/predict", json={k.replace(" ", "_"): v for k, v in values.items()}
    ).json()

    assert batch["probability_malignant"] == pytest.approx(single["probability_malignant"])


def test_bad_rows_are_reported_and_the_others_predicted(client, table):
    table.loc[0, "radius_mean"] = ""
    table.loc[2, "area_mean"] = -5
    body = upload(client, table.to_csv(index=False)).json()

    assert [r["row"] for r in body["results"]] == [2, 4]
    assert [e["row"] for e in body["errors"]] == [1, 3]
    assert "radius_mean" in body["errors"][0]["problems"][0]


def test_missing_column(client, table):
    response = upload(client, table.drop(columns="radius_mean").to_csv(index=False))

    assert response.status_code == 422
    assert response.json()["detail"] == "Missing columns: radius_mean"


def test_excel_utf8_file(client, table):
    content = table.to_csv(index=False).encode("utf-8-sig")
    assert upload(client, content).status_code == 200


@pytest.mark.parametrize("content", [b"", b"\xff\xfe\x00\x01", b"hello"])
def test_unreadable_file(client, content):
    assert upload(client, content).status_code == 422


def test_header_only(client, table):
    assert upload(client, table.head(0).to_csv(index=False)).status_code == 422


def test_limits(client, table):
    too_many = pd.concat([table] * (MAX_ROWS // 4 + 1)).to_csv(index=False)

    assert upload(client, too_many).status_code == 422
    assert upload(client, b"x" * (MAX_BYTES + 1)).status_code == 413
    assert upload(client, "a", name="photo.png").status_code == 415


def test_patient_ids_come_from_the_id_column(client, table):
    table["id"] = ["007", "P-102", "", "104"]
    table.loc[0, "radius_mean"] = ""
    body = upload(client, table.to_csv(index=False)).json()

    assert [r["patient_id"] for r in body["results"]] == ["P-102", None, "104"]
    assert body["errors"][0]["patient_id"] == "007"


@pytest.mark.parametrize("name", ["Patient ID", "patient-id", "MRN", "Case"])
def test_other_id_column_names(client, table, name):
    body = upload(client, table.rename(columns={"id": name}).to_csv(index=False)).json()

    assert body["results"][0]["patient_id"] == "101"


def test_first_column_is_used_when_it_has_no_known_name(client, table):
    content = table.rename(columns={"id": "Hospital number"}).to_csv(index=False)

    assert upload(client, content).json()["results"][0]["patient_id"] == "101"


def test_file_without_id_column(client, table):
    content = table.drop(columns=["id", "diagnosis"]).to_csv(index=False)

    assert upload(client, content).json()["results"][0]["patient_id"] is None
