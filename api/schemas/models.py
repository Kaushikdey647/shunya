"""Model lab: the building blocks, experiments and their trained models."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from shunya.enums import JobStatus
from shunya.ml.spec import Experiment, ModelSpec


class FeatureOut(BaseModel):
    """A feature that can be trained on."""
    name: str
    label: str
    group: str


class LossOut(BaseModel):
    """A loss function; ``portfolio`` losses make the network pick the positions itself."""
    name: str
    label: str
    description: str
    portfolio: bool


class NetworkOut(BaseModel):
    """A network type with its default settings."""
    kind: str
    description: str
    defaults: dict[str, Any]


class ModelCatalogOut(BaseModel):
    """Everything a model can be built from."""
    features: list[FeatureOut]
    losses: list[LossOut]
    networks: list[NetworkOut]
    defaults: Experiment
    max_models: int


class TrialOut(BaseModel):
    """One model of an experiment; ``id`` is its backtest job."""
    id: str
    network: str
    loss: str
    model: ModelSpec
    status: JobStatus
    error_message: str | None = None
    summary: dict[str, Any] | None = Field(default=None, description="Headline ML and portfolio numbers.")
    started_at: datetime | None = None
    finished_at: datetime | None = None


class ExperimentOut(BaseModel):
    """An experiment with its models."""
    id: str
    experiment: Experiment
    created_at: datetime
    trials: list[TrialOut]
    chance_t: float = Field(
        description="t the best of this many models must exceed to be unlikely (5%) from luck alone."
    )
