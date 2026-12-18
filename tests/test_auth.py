import pytest
from fastapi.testclient import TestClient

from app.core.security import hash_password, verify_password
from app.db import users
from app.main import app
from app.schemas.prediction import QUICK_EXAMPLE
from tests.auth import ACCOUNT


@pytest.fixture
def guest(model_path):
    with TestClient(app) as client:
        yield client


def test_password_hashing():
    stored = hash_password("S3cure-pass")

    assert "S3cure-pass" not in stored
    assert verify_password("S3cure-pass", stored)
    assert not verify_password("wrong-pass", stored)
    assert not verify_password("S3cure-pass", "broken")


def test_signup_then_login(guest):
    created = guest.post("/api/auth/signup", json=ACCOUNT)
    login = guest.post(
        "/api/auth/login", json={"email": " TEST@hospital.rw ", "password": "S3cure-pass"}
    )

    assert created.status_code == 201
    assert login.status_code == 200
    assert login.json()["user"] == {
        "id": 1,
        "full_name": "Dr Test",
        "email": "test@hospital.rw",
        "institution": "Butaro Hospital",
        "role": "Pathologist",
    }


def test_email_can_only_be_used_once(guest):
    guest.post("/api/auth/signup", json=ACCOUNT)
    again = guest.post("/api/auth/signup", json=ACCOUNT | {"email": "Test@Hospital.rw"})

    assert again.status_code == 409


@pytest.mark.parametrize(
    "change",
    [
        {"password": "short"},
        {"email": "not-an-email"},
        {"full_name": " "},
        {"institution": ""},
        {"role": "x"},
    ],
)
def test_signup_rejects_bad_values(guest, change):
    assert guest.post("/api/auth/signup", json=ACCOUNT | change).status_code == 422


def test_wrong_password_and_unknown_email_look_the_same(guest):
    guest.post("/api/auth/signup", json=ACCOUNT)
    wrong = guest.post("/api/auth/login", json={**ACCOUNT, "password": "Wrong-pass"})
    unknown = guest.post("/api/auth/login", json={**ACCOUNT, "email": "who@x.rw"})

    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_protected_routes_need_a_token(guest):
    assert guest.get("/api/health").status_code == 200
    assert guest.post("/api/predict/quick", json=QUICK_EXAMPLE).status_code == 401
    assert guest.get("/api/history").status_code == 401
    assert guest.get("/api/insights").status_code == 401
    assert guest.get("/api/history", headers={"Authorization": "Bearer fake"}).status_code == 401


def test_me_and_logout(client):
    assert client.get("/api/auth/me").json()["email"] == ACCOUNT["email"]
    assert client.post("/api/auth/logout").status_code == 204
    assert client.get("/api/auth/me").status_code == 401


def test_expired_session(client, monkeypatch):
    monkeypatch.setattr(users, "datetime", _Later)
    assert client.get("/api/auth/me").status_code == 401


class _Later:
    """datetime, 13 hours from now."""

    @staticmethod
    def now(tz):
        from datetime import datetime, timedelta

        return datetime.now(tz) + timedelta(hours=13)
