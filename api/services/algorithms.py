"""Algorithms are Python files in one folder; this module finds, validates and registers them.

A ``.py`` file directly in the folder is an algorithm when it defines a top-level ``alpha``. Files starting with
``_`` and files without ``alpha`` are ignored. The file name is the algorithm's name. The database only keeps an
id and the last valid copy, so past results stay linked: the file is read again for every run.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from api.alpha_lint import price_level_warnings
from api.repositories import alphas as repo
from api.repositories import universes as universes_repo
from api.schemas import AlgorithmBacktest, AlphaListOut, AlphaOut, BacktestCreate
from api.backtest_windows import BACKTEST_SIM_START, sim_end_exclusive
from api.settings import get_settings
from shunya.enums import MarketDataMode
from shunya.algorithm.inline_alpha import load_algorithm
from shunya.errors import ErrorCode, ShunyaError
from shunya.schemas import FinTsRequest, finstrat_params, finstrat_params_json

_NAME = re.compile(r"[A-Za-z0-9_-]{1,128}")


@dataclass
class AlgorithmFile:
    """One parsed file; ``error`` says why it cannot run."""

    name: str
    file: str
    source: str = ""
    description: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    backtest: AlgorithmBacktest | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


def _defines_alpha(source: str) -> bool:
    """Whether ``source`` has a top-level ``alpha``; a file that does not parse counts, to show its error."""
    try:
        body = ast.parse(source).body
    except (SyntaxError, ValueError):
        return True
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "alpha":
            return True
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "alpha" for t in node.targets):
            return True
    return False


def _reason(where: str, exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join([where, *map(str, e['loc'])])}: {e['msg']}" for e in exc.errors())


def read_file(path: Path) -> AlgorithmFile | None:
    """Parse one file; ``None`` when it is not an algorithm."""
    out = AlgorithmFile(name=path.stem, file=path.name)
    try:
        out.source = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        out.error = f"cannot read the file: {exc}"
        return out
    if not _defines_alpha(out.source):
        return None
    if not _NAME.fullmatch(path.stem):
        out.error = "the file name may only contain letters, digits, _ and -"
        return out
    try:
        module = load_algorithm(out.source)
        out.description = module.doc
    except ValueError as exc:
        out.error = str(exc)
        return out
    try:
        out.config = finstrat_params_json(finstrat_params(module.config))
    except ValidationError as exc:
        out.error = _reason("CONFIG", exc)
        return out
    if module.backtest is not None:
        try:
            out.backtest = AlgorithmBacktest.model_validate(module.backtest)
        except ValidationError as exc:
            out.error = _reason("BACKTEST", exc)
            return out
    out.warnings = price_level_warnings(out.source)
    if "long_only" not in module.config:
        out.warnings.append('CONFIG does not set "long_only", so this algorithm also sells short. True makes it buy only.')
    return out


def scan(folder: Path) -> list[AlgorithmFile]:
    """Algorithms in ``folder`` by name; a missing folder is empty."""
    if not folder.is_dir():
        return []
    paths = sorted(p for p in folder.glob("*.py") if p.is_file() and not p.name.startswith("_"))
    return [a for a in map(read_file, paths) if a is not None]


def _registered() -> tuple[list[AlgorithmFile], dict[str, dict[str, Any]]]:
    """Scan the folder, store changed files, and return the files with the stored rows by name."""
    files = scan(get_settings().algorithms_dir)
    repo.sync(
        [
            {"name": a.name, "description": a.description, "source_code": a.source, "finstrat_config": a.config}
            for a in files
            if a.error is None
        ]
    )
    return files, repo.by_name([a.name for a in files])


def _out(a: AlgorithmFile, row: dict[str, Any] | None) -> AlphaOut:
    return AlphaOut(
        id=str(row["id"]) if row else None,
        name=a.name,
        file=a.file,
        description=a.description,
        source_code=a.source,
        finstrat_config=a.config,
        backtest=a.backtest,
        error=a.error,
        warnings=a.warnings,
        updated_at=row["updated_at"] if row else None,
    )


def list_algorithms() -> AlphaListOut:
    """Everything in the folder, including files that cannot run yet."""
    files, rows = _registered()
    return AlphaListOut(
        folder=str(get_settings().algorithms_dir), algorithms=[_out(a, rows.get(a.name)) for a in files]
    )


def get_algorithm(alpha_id: str) -> AlphaOut:
    """The algorithm with this id as its file is now, or its stored copy when the file is gone."""
    files, rows = _registered()
    for a in files:
        row = rows.get(a.name)
        if row and str(row["id"]) == alpha_id:
            return _out(a, row)
    row = repo.get(alpha_id)
    if row is None:
        raise ShunyaError("Alpha not found.", code=ErrorCode.ALPHA_NOT_FOUND, http_status=404)
    return AlphaOut(
        id=str(row["id"]),
        name=row["name"],
        file=f"{row['name']}.py",
        description=row["description"],
        source_code=row["source_code"],
        finstrat_config=dict(row["finstrat_config"] or {}),
        error=f"{row['name']}.py is no longer in the algorithms folder; this is its last version",
        updated_at=row["updated_at"],
    )


def require_runnable(alpha_id: str) -> AlphaOut:
    """:func:`get_algorithm`, refusing files that are broken or gone."""
    a = get_algorithm(alpha_id)
    if a.error:
        raise ShunyaError(f"{a.file}: {a.error}", code=ErrorCode.ALPHA_SOURCE_INVALID, http_status=422)
    return a


def backtest_request(a: AlphaOut) -> BacktestCreate:
    """The backtest described by the file's ``BACKTEST`` dict."""
    b = a.backtest
    if b is None:
        raise ShunyaError(
            f'{a.file} has no BACKTEST settings. Add for example BACKTEST = {{"index": "SP100"}}.',
            code=ErrorCode.ALPHA_SOURCE_INVALID,
            http_status=422,
        )
    universe_id = universes_repo.id_by_name(b.universe) if b.universe else None
    if b.universe and universe_id is None:
        raise ShunyaError(
            f"{a.file}: there is no saved universe named {b.universe!r}.",
            code=ErrorCode.UNIVERSE_NOT_FOUND,
            http_status=404,
        )
    assert a.id is not None
    return BacktestCreate(
        alpha_id=a.id,
        index_code=b.index,
        universe_id=universe_id,
        tier=b.tier,
        fin_ts=FinTsRequest(
            start_date=BACKTEST_SIM_START,
            end_date=sim_end_exclusive(),
            ticker_list=b.tickers,
            market_data_provider=MarketDataMode.TIMESCALE,
            attach_fundamentals=False,
        ),
        finbt=b.finbt,
        benchmark_ticker=b.benchmark,
        include_test_period_in_results=b.include_test_period,
        omit_index_members_missing_ohlcv=b.skip_missing,
        omit_universe_members_missing_ohlcv=b.skip_missing,
    )
