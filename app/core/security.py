"""Password hashing and sign-in tokens."""

import base64
import hashlib
import hmac
import secrets

# scrypt settings: slow and memory-hungry on purpose, so stolen hashes are hard to crack
N, R, P, KEY_LENGTH = 2**14, 8, 1, 32


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    key = _scrypt(password, salt, N, R, P)
    return f"scrypt${N}${R}${P}${_b64(salt)}${_b64(key)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, key = stored.split("$")
        expected = base64.b64decode(key)
        actual = _scrypt(password, base64.b64decode(salt), int(n), int(r), int(p))
    except ValueError:
        return False
    return hmac.compare_digest(actual, expected)  # same time for every wrong guess


def new_token() -> str:
    return secrets.token_urlsafe(32)


def token_digest(token: str) -> str:
    """Only this digest is stored, so a copy of the database cannot sign anyone in."""
    return hashlib.sha256(token.encode()).hexdigest()


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(
        password.encode(), salt=salt, n=n, r=r, p=p, dklen=KEY_LENGTH
    )


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


# Checked when the email is unknown, so both cases take the same time
DUMMY_HASH = hash_password(secrets.token_urlsafe(16))
