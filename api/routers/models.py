"""Model lab: train every chosen network with every chosen loss and compare them."""

from __future__ import annotations

from fastapi import APIRouter, status

from api.repositories import experiments as repo
from api.routers.backtests import resolve_request
from api.schemas.models import ExperimentOut, ModelCatalogOut
from api.services import model_lab
from shunya.enums import ExecutionMode
from shunya.errors import ErrorCode, ShunyaError
from shunya.ml.spec import Experiment

router = APIRouter(prefix="/models", tags=["models"])


@router.get("/catalog", response_model=ModelCatalogOut)
def get_catalog() -> ModelCatalogOut:
    """Features, losses, networks and default settings."""
    return model_lab.catalog()


@router.get("/experiments", response_model=list[ExperimentOut])
def list_experiments() -> list[ExperimentOut]:
    """Every experiment with its models, newest first."""
    return model_lab.list_experiments()


@router.post("/experiments", response_model=ExperimentOut, status_code=status.HTTP_201_CREATED)
def create_experiment(body: Experiment) -> ExperimentOut:
    """Queues one training job per network and loss; checks stored bars first (DATA_INCOMPLETE)."""
    request = resolve_request(model_lab.backtest_request(body), ExecutionMode.OPEN)
    return model_lab.get_experiment(repo.create(body, request, body.models()))


@router.get("/experiments/{experiment_id}", response_model=ExperimentOut)
def get_experiment(experiment_id: str) -> ExperimentOut:
    """One experiment; a model's full report is at ``/backtests/{id}/result`` under ``training``."""
    return model_lab.get_experiment(experiment_id)


@router.delete("/experiments/{experiment_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_experiment(experiment_id: str) -> None:
    """Deletes an experiment, its queued models and all results."""
    if not repo.remove(experiment_id):
        raise ShunyaError("Experiment not found.", code=ErrorCode.EXPERIMENT_NOT_FOUND, http_status=404)
