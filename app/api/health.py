from fastapi import APIRouter, Request

from app.core.config import settings
from app.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    """Report that the API is running and whether the model is usable."""
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        model_status=request.app.state.model.status,
        quick_model_status=request.app.state.quick_model.status,
    )
