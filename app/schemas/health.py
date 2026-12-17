from typing import Literal

from pydantic import BaseModel

ModelStatus = Literal["ready", "missing", "error"]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    app_name: str
    version: str
    environment: str
    model_status: ModelStatus
    quick_model_status: ModelStatus
