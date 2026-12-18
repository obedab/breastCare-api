from collections.abc import Iterator
from contextlib import contextmanager

from fastapi.testclient import TestClient

from app.main import app

ACCOUNT = {
    "full_name": "Dr Test",
    "email": "test@hospital.rw",
    "institution": "Butaro Hospital",
    "role": "Pathologist",
    "password": "S3cure-pass",
}


def sign_in(client: TestClient) -> None:
    """Create the test account, and send its token with every later request."""
    token = client.post("/api/auth/signup", json=ACCOUNT).json()["token"]
    client.headers["Authorization"] = f"Bearer {token}"


@contextmanager
def signed_in_client() -> Iterator[TestClient]:
    with TestClient(app) as client:
        sign_in(client)
        yield client
