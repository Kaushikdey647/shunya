"""Experiments of the Models page: what can be combined, and how results are read back."""

from __future__ import annotations

from statistics import NormalDist
from typing import Any

from api.backtest_windows import BACKTEST_SIM_START, sim_end_exclusive
from api.repositories import experiments as repo
from api.schemas import BacktestCreate
from api.schemas.models import ExperimentOut, FeatureOut, LossOut, ModelCatalogOut, NetworkOut, TrialOut
from shunya.enums import MarketDataMode
from shunya.errors import ErrorCode, ShunyaError
from shunya.ml.features import FEATURES
from shunya.ml.spec import LOSS_INFO, MAX_MODELS, NETWORKS, Experiment, ModelSpec
from shunya.schemas import FinTsRequest

BENCHMARK = "SPY"
# ``create`` fills in the experiment's own id.
_NO_ID = ""


def catalog() -> ModelCatalogOut:
    """Features, losses and networks with their defaults."""
    return ModelCatalogOut(
        features=[FeatureOut(name=k, label=f.label, group=f.group) for k, f in FEATURES.items()],
        losses=[
            LossOut(name=k, label=x.label, description=x.description, portfolio=x.portfolio)
            for k, x in LOSS_INFO.items()
        ],
        networks=[
            NetworkOut(kind=(d := n().model_dump())["kind"], description=(n.__doc__ or "").strip(), defaults=d)
            for n in NETWORKS
        ],
        defaults=Experiment(name="Untitled"),
        max_models=MAX_MODELS,
    )


def backtest_request(experiment: Experiment) -> BacktestCreate:
    """The backtest every model of the experiment runs in. Results from 2025 on stay hidden."""
    d = experiment.dataset
    return BacktestCreate(
        alpha_id=_NO_ID,
        tier=d.tier,
        index_code=d.index,
        universe_id=d.universe_id,
        fin_ts=FinTsRequest(
            start_date=BACKTEST_SIM_START,
            end_date=sim_end_exclusive(),
            ticker_list=[],
            market_data_provider=MarketDataMode.TIMESCALE,
            attach_fundamentals=d.filings,
        ),
        benchmark_ticker=BENCHMARK,
        report_start=d.first_test,
        omit_index_members_missing_ohlcv=True,
        omit_universe_members_missing_ohlcv=True,
    )


def _trial(row: dict[str, Any]) -> TrialOut:
    model = ModelSpec.model_validate(row["model"])
    return TrialOut(
        id=str(row["id"]),
        network=model.network.label,
        loss=model.loss,
        model=model,
        status=row["status"],
        error_message=row["error_message"],
        summary=row["result_summary"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
    )


def _out(rows: list[dict[str, Any]]) -> list[ExperimentOut]:
    trials: dict[Any, list[TrialOut]] = {r["id"]: [] for r in rows}
    for t in repo.trials(list(trials)) if rows else []:
        trials[t["alpha_id"]].append(_trial(t))
    return [
        ExperimentOut(
            id=str(r["id"]),
            experiment=Experiment.model_validate_json(r["source_code"]),
            created_at=r["created_at"],
            trials=trials[r["id"]],
            chance_t=NormalDist().inv_cdf(1 - 0.05 / (2 * max(1, len(trials[r["id"]])))),
        )
        for r in rows
    ]


def list_experiments() -> list[ExperimentOut]:
    """Every experiment, newest first."""
    return _out(repo.list_all())


def get_experiment(experiment_id: str) -> ExperimentOut:
    """One experiment or EXPERIMENT_NOT_FOUND."""
    row = repo.get(experiment_id)
    if row is None:
        raise ShunyaError("Experiment not found.", code=ErrorCode.EXPERIMENT_NOT_FOUND, http_status=404)
    return _out([row])[0]
