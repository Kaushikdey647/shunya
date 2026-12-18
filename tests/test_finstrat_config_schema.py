"""FinStrat params as HTTP schema: validation, merge, JSON round-trip (no DB)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from api.schemas.models import AlphaCreate, BacktestCreate
from shunya.algorithm.finstrat import FinStratParams
from shunya.enums import Neutralization
from shunya.schemas import finstrat_params, finstrat_params_json


def test_alpha_create_validates_finstrat_params() -> None:
    a = AlphaCreate.model_validate(
        {"name": "x", "source_code": "def alpha(ctx): ...", "finstrat_config": {"neutralization": "group"}}
    )
    assert a.finstrat_config.neutralization is Neutralization.GROUP
    with pytest.raises(ValidationError, match="decay"):
        AlphaCreate.model_validate({"name": "x", "source_code": "s", "finstrat_config": {"decay": 1.5}})


def test_backtest_override_is_partial_and_validated() -> None:
    fts = {"start_date": "2020-01-01", "end_date": "2020-06-01", "ticker_list": ["AAA"]}
    ok = BacktestCreate.model_validate({"alpha_id": "a", "fin_ts": fts, "finstrat_override": {"decay": 0.2}})
    assert ok.finstrat_override == {"decay": 0.2}
    with pytest.raises(ValidationError, match="truncation"):
        BacktestCreate.model_validate({"alpha_id": "a", "fin_ts": fts, "finstrat_override": {"truncation": 0.9}})


def test_finstrat_params_merge_and_json_roundtrip() -> None:
    p = finstrat_params({"neutralization": "sector", "decay": 0.1}, {"decay": 0.2})
    assert p == FinStratParams(neutralization="sector", decay=0.2)
    assert finstrat_params(finstrat_params_json(p)) == p
