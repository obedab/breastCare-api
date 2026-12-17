from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_name: str
    version: str
    environment: str
    model_status: Literal["ready", "missing", "error"]
    quick_model_status: Literal["ready", "missing", "error"]
