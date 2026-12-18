from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.security import DUMMY_HASH, hash_password, verify_password
from app.db import users
from app.schemas.auth import AuthResponse, LoginRequest, SignupRequest, User

router = APIRouter(prefix="/auth", tags=["Account"])
bearer = HTTPBearer(auto_error=False)
Credentials = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]


def current_user(credentials: Credentials) -> User:
    """Stop the request with a 401 unless it carries a valid sign-in token."""
    user = users.user_for_token(credentials.credentials) if credentials else None
    if user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            "Please sign in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


@router.post(
    "/signup", response_model=AuthResponse, status_code=status.HTTP_201_CREATED
)
def signup(body: SignupRequest) -> AuthResponse:
    """Create an account and sign in."""
    try:
        user = users.create_user(body, hash_password(body.password))
    except users.EmailTakenError as error:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "An account with this email already exists."
        ) from error
    return _signed_in(user)


@router.post("/login", response_model=AuthResponse)
def login(body: LoginRequest) -> AuthResponse:
    found = users.find_by_email(body.email)
    user, stored = found if found else (None, DUMMY_HASH)
    # The same message for an unknown email and a wrong password
    if not verify_password(body.password, stored) or user is None:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "The email or password is incorrect."
        )
    return _signed_in(user)


@router.get("/me", response_model=User)
def me(user: Annotated[User, Depends(current_user)]) -> User:
    return user


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(credentials: Credentials) -> None:
    if credentials:
        users.end_session(credentials.credentials)


def _signed_in(user: User) -> AuthResponse:
    token, expires = users.start_session(user.id)
    return AuthResponse(token=token, expires_at=expires, user=user)
