from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.ml.loader import LoadedModel
from app.schemas.insights import (
    InsightsResponse,
    ModelComparison,
    ModelInfoResponse,
    ModelSummary,
)

router = APIRouter(tags=["Model"])


def get_metrics(request: Request) -> InsightsResponse:
    """Stop the request with a 503 if the metrics file could not be loaded."""
    metrics: InsightsResponse | None = request.app.state.metrics
    if metrics is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The model evaluation results are not available right now.",
        )
    return metrics


Metrics = Annotated[InsightsResponse, Depends(get_metrics)]


@router.get("/insights", response_model=InsightsResponse)
def insights(metrics: Metrics) -> InsightsResponse:
    """Full evaluation results, for the charts on the Insights page."""
    return metrics


@router.get("/model-info", response_model=ModelInfoResponse)
def model_info(request: Request, metrics: Metrics) -> ModelInfoResponse:
    """Short summary of both models, for the dashboard cards."""
    return ModelInfoResponse(
        trained_at=metrics.trained_at,
        full=_summarize(request.app.state.model, metrics.full),
        quick=_summarize(request.app.state.quick_model, metrics.quick),
    )


def _summarize(model: LoadedModel, comparison: ModelComparison) -> ModelSummary:
    report = comparison.selected()
    return ModelSummary(
        status=model.status,
        name=report.name,
        features=comparison.features,
        test_accuracy=report.test.accuracy,
        test_recall=report.test.recall,
    )
