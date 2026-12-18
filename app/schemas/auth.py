from datetime import datetime
from typing import Annotated

from pydantic import AfterValidator, BaseModel, Field, StringConstraints

Email = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        to_lower=True,
        max_length=254,
        pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$",
    ),
]
FullName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=2, max_length=100),
    AfterValidator(lambda name: " ".join(name.split())),
]
ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=120)]


class SignupRequest(BaseModel):
    full_name: FullName
    email: Email
    institution: ShortText
    role: ShortText
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: Email
    password: str = Field(max_length=128)


class User(BaseModel):
    id: int
    full_name: str
    email: str
    institution: str
    role: str


class AuthResponse(BaseModel):
    token: str = Field(description="Send it as: Authorization: Bearer <token>")
    expires_at: datetime
    user: User
