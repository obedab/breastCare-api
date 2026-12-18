import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import auth, health, history, insights, predict
from app.api.auth import current_user
from app.core.config import settings
from app.db import users
from app.db.history import create_table
from app.ml.loader import (
    FEATURE_NAMES,
    QUICK_FEATURE_NAMES,
    load_metrics,
    load_model,
)

logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Code before `yield` runs once at startup, code after it at shutdown."""
    create_table()
    users.create_tables()
    label = settings.malignant_label
    app.state.model = load_model(settings.model_path, label, FEATURE_NAMES)
    app.state.quick_model = load_model(
        settings.quick_model_path, label, QUICK_FEATURE_NAMES
    )
    app.state.metrics = load_metrics(settings.metrics_path)
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Clinical decision support for breast tumor classification. "
        "Predictions support clinicians and do not replace professional diagnosis."
    ),
    lifespan=lifespan,
)

# Lets the React app (a different origin) call this API from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
def invalid_input(request: Request, error: RequestValidationError) -> JSONResponse:
    """Say what is wrong with each field, without repeating the values sent."""
    detail = [{key: e[key] for key in ("loc", "msg", "type")} for e in error.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


# Open to everyone
app.include_router(health.router, prefix="/api")
app.include_router(auth.router, prefix="/api")

# Only for signed-in users
signed_in = [Depends(current_user)]
app.include_router(predict.router, prefix="/api", dependencies=signed_in)
app.include_router(insights.router, prefix="/api", dependencies=signed_in)
app.include_router(history.router, prefix="/api", dependencies=signed_in)
