"""User accounts and their sign-in sessions."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

from app.core.config import settings
from app.core.security import new_token, token_digest
from app.schemas.auth import SignupRequest, User


class EmailTakenError(Exception):
    pass


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(settings.database_path)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def create_tables() -> None:
    with _connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                institution TEXT NOT NULL,
                role TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token_digest TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
                expires_at TEXT NOT NULL
            )
        """)


def create_user(details: SignupRequest, password_hash: str) -> User:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    try:
        with _connect() as db:
            cursor = db.execute(
                "INSERT INTO users (full_name, email, institution, role, "
                "password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    details.full_name,
                    details.email,
                    details.institution,
                    details.role,
                    password_hash,
                    now,
                ),
            )
    except sqlite3.IntegrityError as error:
        raise EmailTakenError from error
    return User(id=cursor.lastrowid, **details.model_dump(exclude={"password"}))


def find_by_email(email: str) -> tuple[User, str] | None:
    """The user and their password hash, or None."""
    with _connect() as db:
        row = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if row is None:
        return None
    return _user(row), row["password_hash"]


def start_session(user_id: int) -> tuple[str, datetime]:
    """Return a new token and when it expires. Expired sessions are removed."""
    token = new_token()
    now = datetime.now(UTC)
    expires = now + timedelta(hours=settings.session_hours)
    with _connect() as db:
        db.execute("DELETE FROM sessions WHERE expires_at < ?", (now.isoformat(),))
        db.execute(
            "INSERT INTO sessions VALUES (?, ?, ?)",
            (token_digest(token), user_id, expires.isoformat()),
        )
    return token, expires


def user_for_token(token: str) -> User | None:
    with _connect() as db:
        row = db.execute(
            """
            SELECT users.* FROM sessions
            JOIN users ON users.id = sessions.user_id
            WHERE sessions.token_digest = ? AND sessions.expires_at > ?
            """,
            (token_digest(token), datetime.now(UTC).isoformat()),
        ).fetchone()
    return _user(row) if row else None


def _user(row: sqlite3.Row) -> User:
    return User(**{field: row[field] for field in User.model_fields})


def end_session(token: str) -> None:
    with _connect() as db:
        db.execute(
            "DELETE FROM sessions WHERE token_digest = ?", (token_digest(token),)
        )
