"""ORM models for every table in the Shunya database (reference data, bars, API, live runner).

``Base.metadata`` is the single source of truth for the schema; Alembic revisions under
``shunya/db/alembic/versions`` are generated from it. Timescale objects that SQLAlchemy cannot
express (extension, hypertable, the ``symbol_reference`` view, the coverage function) live in
the baseline revision.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Computed,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.sql.elements import conv

NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_N_name)s",
    "pk": "pk_%(table_name)s",
}

_NOW = text("now()")
_JOB_STATUS = "status IN ('queued', 'running', 'succeeded', 'failed')"
_DATASET = "dataset IN ('daily', 'preclose')"
_MODE = "mode IN ('open', 'close')"


class Base(DeclarativeBase):
    """Declarative base; ``Base.metadata`` is Alembic's target metadata."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(UUID(as_uuid=True), primary_key=True, server_default=text("gen_random_uuid()"))


def _now_col() -> Mapped[datetime]:
    return mapped_column(DateTime(timezone=True), nullable=False, server_default=_NOW)


def _opt_ts() -> Mapped[datetime | None]:
    return mapped_column(DateTime(timezone=True))


def _jsonb(default: str) -> Mapped[Any]:
    return mapped_column(JSONB, nullable=False, server_default=text(f"'{default}'::jsonb"))


def _fk(target: str, ondelete: str | None = None) -> ForeignKey:
    return ForeignKey(target, ondelete=ondelete)


# --- Reference data ---------------------------------------------------------------------------


class SicCode(Base):
    """SEC SIC code: ``description`` is the industry, ``owner_org`` the sector."""

    __tablename__ = "sic_codes"
    sic: Mapped[str] = mapped_column(Text, primary_key=True)
    description: Mapped[str | None] = mapped_column(Text)
    owner_org: Mapped[str | None] = mapped_column(Text)


class SecCompany(Base):
    """SEC registrant from ``submissions/CIK{10-digit}.json``; ``fetched_at`` is NULL until fetched."""

    __tablename__ = "sec_companies"
    __table_args__ = (Index("idx_sec_companies_sic", "sic"),)
    cik: Mapped[str] = mapped_column(Text, primary_key=True)
    name: Mapped[str | None] = mapped_column(Text)
    entity_type: Mapped[str | None] = mapped_column(Text)
    sic: Mapped[str | None] = mapped_column(Text, _fk("sic_codes.sic"))
    category: Mapped[str | None] = mapped_column(Text)
    fiscal_year_end: Mapped[str | None] = mapped_column(Text)
    state_of_incorporation: Mapped[str | None] = mapped_column(Text)
    ein: Mapped[str | None] = mapped_column(Text)
    exchanges: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    fetched_at: Mapped[datetime | None] = _opt_ts()


class Symbol(Base):
    """Symbol master: SEC tickers plus Alpaca assets (active and inactive)."""

    __tablename__ = "symbols"
    __table_args__ = (
        Index("idx_symbols_alpaca_tradable", "ticker", postgresql_where=text("is_alpaca_tradable")),
        Index("idx_symbols_cik", "cik"),
        Index("idx_symbols_has_alpaca_data", "ticker", postgresql_where=text("has_alpaca_data")),
    )
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ticker: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    mic: Mapped[str | None] = mapped_column(Text)
    name: Mapped[str | None] = mapped_column(Text)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    created_at: Mapped[datetime] = _now_col()
    cik: Mapped[str | None] = mapped_column(Text, _fk("sec_companies.cik"))
    in_sec_tickers: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    is_alpaca_tradable: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))
    alpaca_asset_id: Mapped[str | None] = mapped_column(Text)
    alpaca_checked_at: Mapped[datetime | None] = _opt_ts()
    has_alpaca_data: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("false"))


class SymbolClassification(Base):
    """Name and SIC code of a symbol from ``valid_from`` on; a new row is added when either changes."""

    __tablename__ = "symbol_classifications"
    symbol_id: Mapped[int] = mapped_column(BigInteger, _fk("symbols.id", ondelete="CASCADE"), primary_key=True)
    valid_from: Mapped[date] = mapped_column(Date, primary_key=True)
    name: Mapped[str | None] = mapped_column(Text)
    sic: Mapped[str | None] = mapped_column(Text)


class EquityIndex(Base):
    """Index catalog (codes match ``index_membership_sync``)."""

    __tablename__ = "equity_indexes"
    code: Mapped[str] = mapped_column(Text, primary_key=True)
    display_name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)


class SymbolIndexMembership(Base):
    """Current index membership of a symbol."""

    __tablename__ = "symbol_index_membership"
    __table_args__ = (Index("idx_symbol_index_membership_index", "index_code"),)
    symbol_id: Mapped[int] = mapped_column(BigInteger, _fk("symbols.id", "CASCADE"), primary_key=True)
    index_code: Mapped[str] = mapped_column(Text, _fk("equity_indexes.code", "CASCADE"), primary_key=True)


class SecFact(Base):
    """One XBRL companyfacts value. ``period_start`` is NULL for instant (balance-sheet) facts."""

    __tablename__ = "sec_facts"
    __table_args__ = (
        UniqueConstraint(
            "cik", "taxonomy", "concept", "unit", "period_start_key", "period_end", "accn",
            name=conv("uq_sec_facts_fact"),
        ),
        Index("idx_sec_facts_cik_concept_filed", "cik", "concept", "filed"),
        Index("idx_sec_facts_concept_filed", "concept", "filed"),
    )
    cik: Mapped[str] = mapped_column(Text, _fk("sec_companies.cik"), nullable=False)
    taxonomy: Mapped[str] = mapped_column(Text, nullable=False)
    concept: Mapped[str] = mapped_column(Text, nullable=False)
    unit: Mapped[str] = mapped_column(Text, nullable=False)
    period_start: Mapped[date | None] = mapped_column(Date)
    period_end: Mapped[date] = mapped_column(Date, nullable=False)
    period_start_key: Mapped[date] = mapped_column(
        Date, Computed("COALESCE(period_start, DATE '0001-01-01')", persisted=True), nullable=False
    )
    val: Mapped[float] = mapped_column(Double, nullable=False)
    fy: Mapped[int | None] = mapped_column(Integer)
    fp: Mapped[str | None] = mapped_column(Text)
    form: Mapped[str | None] = mapped_column(Text)
    filed: Mapped[date] = mapped_column(Date, nullable=False)
    accn: Mapped[str] = mapped_column(Text, nullable=False)
    ingested_at: Mapped[datetime] = _now_col()

    # The table has no primary key; the ORM identity is the unique key.
    __mapper_args__ = {"primary_key": [cik, taxonomy, concept, unit, period_start_key, period_end, accn]}


symbol_reference = Table(
    "symbol_reference",
    Base.metadata,
    Column("symbol_id", BigInteger),
    Column("ticker", Text),
    Column("name", Text),
    Column("cik", Text),
    Column("is_alpaca_tradable", Boolean),
    Column("sic", Text),
    Column("sector", Text),
    Column("industry", Text),
    Column("entity_type", Text),
    Column("category", Text),
    Column("exchanges", ARRAY(Text)),
    Column("has_alpaca_data", Boolean),
    info={"is_view": True},
)
"""Read-only view joining ``symbols`` with SEC company and SIC data (defined in the baseline)."""


# --- Bars, corporate actions, calendar --------------------------------------------------------


class AlpacaBarDaily(Base):
    """Raw (unadjusted) Alpaca daily bar; Timescale hypertable on ``session_date``."""

    __tablename__ = "alpaca_bars_daily"
    __table_args__ = (Index("idx_alpaca_bars_daily_feed_date", "feed", text("session_date DESC")),)
    symbol_id: Mapped[int] = mapped_column(BigInteger, _fk("symbols.id", "CASCADE"), primary_key=True)
    session_date: Mapped[date] = mapped_column(Date, primary_key=True)
    feed: Mapped[str] = mapped_column(Text, primary_key=True)
    open: Mapped[float | None] = mapped_column(Double)
    high: Mapped[float | None] = mapped_column(Double)
    low: Mapped[float | None] = mapped_column(Double)
    close: Mapped[float | None] = mapped_column(Double)
    volume: Mapped[float | None] = mapped_column(Double)
    vwap: Mapped[float | None] = mapped_column(Double)
    trade_count: Mapped[int | None] = mapped_column(BigInteger)
    ingested_at: Mapped[datetime] = _now_col()


class AlpacaBarPreclose(Base):
    """Raw daily bar aggregated from 30-minute bars, session open up to the pre-close cutoff (``close`` alphas)."""

    __tablename__ = "alpaca_bars_preclose"
    __table_args__ = (Index("idx_alpaca_bars_preclose_feed_date", "feed", text("session_date DESC")),)
    symbol_id: Mapped[int] = mapped_column(BigInteger, _fk("symbols.id", "CASCADE"), primary_key=True)
    session_date: Mapped[date] = mapped_column(Date, primary_key=True)
    feed: Mapped[str] = mapped_column(Text, primary_key=True)
    open: Mapped[float | None] = mapped_column(Double)
    high: Mapped[float | None] = mapped_column(Double)
    low: Mapped[float | None] = mapped_column(Double)
    close: Mapped[float | None] = mapped_column(Double)
    volume: Mapped[float | None] = mapped_column(Double)
    vwap: Mapped[float | None] = mapped_column(Double)
    trade_count: Mapped[int | None] = mapped_column(BigInteger)
    ingested_at: Mapped[datetime] = _now_col()


class FactorDaily(Base):
    """Daily Fama-French factors as decimal returns (loaded by ``shunya-timescale sync-factors``)."""

    __tablename__ = "ff_factors_daily"
    session_date: Mapped[date] = mapped_column(Date, primary_key=True)
    mkt_rf: Mapped[float] = mapped_column(Double, nullable=False)
    smb: Mapped[float] = mapped_column(Double, nullable=False)
    hml: Mapped[float] = mapped_column(Double, nullable=False)
    rf: Mapped[float] = mapped_column(Double, nullable=False)


class AlpacaCorporateAction(Base):
    """One Alpaca corporate action. ``symbol`` is the affected symbol, ``other_symbol`` the new one."""

    __tablename__ = "alpaca_corporate_actions"
    __table_args__ = (
        Index("idx_alpaca_ca_symbol_ex", "symbol_id", "ex_date"),
        Index("idx_alpaca_ca_symbol_text_ex", "symbol", "ex_date"),
    )
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    action_type: Mapped[str] = mapped_column(Text, nullable=False)
    symbol: Mapped[str] = mapped_column(Text, nullable=False)
    symbol_id: Mapped[int | None] = mapped_column(BigInteger, _fk("symbols.id", "SET NULL"))
    other_symbol: Mapped[str | None] = mapped_column(Text)
    ex_date: Mapped[date] = mapped_column(Date, nullable=False)
    process_date: Mapped[date | None] = mapped_column(Date)
    record_date: Mapped[date | None] = mapped_column(Date)
    payable_date: Mapped[date | None] = mapped_column(Date)
    old_rate: Mapped[float | None] = mapped_column(Double)
    new_rate: Mapped[float | None] = mapped_column(Double)
    rate: Mapped[float | None] = mapped_column(Double)
    special: Mapped[bool | None] = mapped_column(Boolean)
    payload: Mapped[Any] = mapped_column(JSONB, nullable=False)
    ingested_at: Mapped[datetime] = _now_col()
    price_factor: Mapped[float | None] = mapped_column(Double)
    volume_factor: Mapped[float | None] = mapped_column(Double)


class MarketSession(Base):
    """Alpaca ``/v2/calendar`` session."""

    __tablename__ = "market_sessions"
    session_date: Mapped[date] = mapped_column(Date, primary_key=True)
    open_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    close_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class SymbolDataCoverage(Base):
    """Per-symbol, per-feed bar coverage; maintained by ``refresh_symbol_data_coverage``."""

    __tablename__ = "symbol_data_coverage"
    symbol_id: Mapped[int] = mapped_column(BigInteger, _fk("symbols.id", "CASCADE"), primary_key=True)
    feed: Mapped[str] = mapped_column(Text, primary_key=True)
    first_session: Mapped[date] = mapped_column(Date, nullable=False)
    last_session: Mapped[date] = mapped_column(Date, nullable=False)
    n_sessions: Mapped[int] = mapped_column(Integer, nullable=False)
    missing_sessions: Mapped[int] = mapped_column(Integer, nullable=False)
    refreshed_at: Mapped[datetime] = _now_col()


class BarIngestWindow(Base):
    """A (symbol, feed, window) that bar ingest already requested, even if no bars came back."""

    __tablename__ = "bar_ingest_windows"
    __table_args__ = (CheckConstraint(_DATASET, name="dataset"),)
    symbol_id: Mapped[int] = mapped_column(BigInteger, _fk("symbols.id", "CASCADE"), primary_key=True)
    feed: Mapped[str] = mapped_column(Text, primary_key=True)
    start_date: Mapped[date] = mapped_column(Date, primary_key=True)
    end_date: Mapped[date] = mapped_column(Date, primary_key=True)
    dataset: Mapped[str] = mapped_column(Text, primary_key=True, server_default=text("'daily'"))
    ingested_at: Mapped[datetime] = _now_col()


# --- API service -------------------------------------------------------------------------------


class ApiUniverse(Base):
    """Saved ticker universe."""

    __tablename__ = "api_universes"
    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _now_col()
    updated_at: Mapped[datetime] = _now_col()


class ApiUniverseMember(Base):
    """Symbol in a saved universe."""

    __tablename__ = "api_universe_members"
    __table_args__ = (Index("idx_api_universe_members_symbol", "symbol_id"),)
    universe_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), _fk("api_universes.id", "CASCADE"), primary_key=True
    )
    symbol_id: Mapped[int] = mapped_column(BigInteger, _fk("symbols.id", "CASCADE"), primary_key=True)
    added_at: Mapped[datetime] = _now_col()


class ApiAlpha(Base):
    """Id and last valid copy of an algorithm file, keyed by its name."""

    __tablename__ = "api_alphas"
    __table_args__ = (CheckConstraint("btrim(source_code) <> ''", name="source_code"),)
    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    finstrat_config: Mapped[Any] = _jsonb("{}")
    created_at: Mapped[datetime] = _now_col()
    updated_at: Mapped[datetime] = _now_col()
    source_code: Mapped[str] = mapped_column(Text, nullable=False)


class ApiScenarioSuite(Base):
    """One alpha evaluated on the scenario catalog; each feasible scenario is an ``api_backtest_jobs`` row."""

    __tablename__ = "api_scenario_suites"
    __table_args__ = (Index("idx_api_scenario_suites_alpha", "alpha_id", text("created_at DESC")),)
    id: Mapped[uuid.UUID] = _uuid_pk()
    alpha_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), _fk("api_alphas.id", "CASCADE"), nullable=False
    )
    tier: Mapped[str] = mapped_column(Text, nullable=False)
    config: Mapped[Any] = _jsonb("{}")
    feasibility: Mapped[Any] = _jsonb("[]")
    created_at: Mapped[datetime] = _now_col()


class ApiBacktestJob(Base):
    """Async backtest job."""

    __tablename__ = "api_backtest_jobs"
    __table_args__ = (
        CheckConstraint(_JOB_STATUS, name="status"),
        Index("idx_api_backtest_jobs_alpha_created", "alpha_id", text("created_at DESC")),
        Index("idx_api_backtest_jobs_status_created", "status", "created_at"),
        Index("idx_api_backtest_jobs_suite", "suite_id"),
    )
    id: Mapped[uuid.UUID] = _uuid_pk()
    alpha_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), _fk("api_alphas.id", "RESTRICT"), nullable=False
    )
    status: Mapped[str] = mapped_column(Text, nullable=False)
    request_payload: Mapped[Any] = mapped_column(JSONB, nullable=False)
    result_payload: Mapped[Any] = mapped_column(JSONB, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text)
    result_summary: Mapped[Any] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = _now_col()
    started_at: Mapped[datetime | None] = _opt_ts()
    finished_at: Mapped[datetime | None] = _opt_ts()
    execution_log: Mapped[Any] = _jsonb("[]")
    alpha_snapshot: Mapped[Any] = mapped_column(JSONB, nullable=True)
    suite_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), _fk("api_scenario_suites.id", "CASCADE")
    )
    scenario_key: Mapped[str | None] = mapped_column(Text)
    error_code: Mapped[str | None] = mapped_column(Text)


class ApiRuntimeConfig(Base):
    """Singleton (``id = 1``) JSON payload of operator-tunable API settings."""

    __tablename__ = "api_runtime_config"
    __table_args__ = (CheckConstraint("id = 1", name="singleton"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    payload: Mapped[Any] = _jsonb("{}")
    updated_at: Mapped[datetime] = _now_col()


class ApiIngestJob(Base):
    """Bar-ingest job queued from the UI."""

    __tablename__ = "api_ingest_jobs"
    __table_args__ = (
        CheckConstraint(_JOB_STATUS, name="status"),
        CheckConstraint(_DATASET, name="dataset"),
        Index("idx_api_ingest_jobs_status_created", "status", "created_at"),
    )
    id: Mapped[uuid.UUID] = _uuid_pk()
    status: Mapped[str] = mapped_column(Text, nullable=False)
    tickers: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    end_date: Mapped[date] = mapped_column(Date, nullable=False)
    feed: Mapped[str] = mapped_column(Text, nullable=False)
    dataset: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'daily'"))
    phase: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'queued'"))
    total_symbols: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    done_symbols: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    bars_written: Mapped[int] = mapped_column(BigInteger, nullable=False, server_default=text("0"))
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _now_col()
    started_at: Mapped[datetime | None] = _opt_ts()
    finished_at: Mapped[datetime | None] = _opt_ts()


# --- Live runner ------------------------------------------------------------------------------


class LiveControl(Base):
    """Singleton kill-switch state."""

    __tablename__ = "live_control"
    __table_args__ = (
        CheckConstraint("id = 1", name="singleton"),
        CheckConstraint("state IN ('armed', 'halted')", name="state"),
        CheckConstraint("level IN ('halt', 'cancel', 'flatten')", name="level"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    state: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'armed'"))
    level: Mapped[str | None] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(Text)
    actor: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = _now_col()


class LiveAudit(Base):
    """Append-only operator/runner audit log."""

    __tablename__ = "live_audit"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    ts: Mapped[datetime] = _now_col()
    actor: Mapped[str] = mapped_column(Text, nullable=False)
    action: Mapped[str] = mapped_column(Text, nullable=False)
    detail: Mapped[Any] = _jsonb("{}")


class LiveHeartbeat(Base):
    """Singleton last-tick marker."""

    __tablename__ = "live_heartbeat"
    __table_args__ = (CheckConstraint("id = 1", name="singleton"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False)
    last_tick_at: Mapped[datetime | None] = _opt_ts()
    last_result: Mapped[str | None] = mapped_column(Text)
    last_ingested_session: Mapped[date | None] = mapped_column(Date)


class LiveStrategyVersion(Base):
    """Immutable snapshot of a deployed alpha."""

    __tablename__ = "live_strategy_versions"
    __table_args__ = (CheckConstraint("lookback_days > 0", name="lookback_days"),)
    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(Text, nullable=False)
    alpha_source: Mapped[str] = mapped_column(Text, nullable=False)
    finstrat_config: Mapped[Any] = _jsonb("{}")
    constraints: Mapped[Any] = _jsonb("{}")
    tickers: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False)
    lookback_days: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("400"))
    created_at: Mapped[datetime] = _now_col()


class LiveBook(Base):
    """Trading book; at most one is ``active``."""

    __tablename__ = "live_books"
    __table_args__ = (
        CheckConstraint("status IN ('active', 'inactive')", name="status"),
        CheckConstraint("capital_fraction > 0 AND capital_fraction <= 1", name="capital_fraction"),
        Index("idx_live_books_one_active", "status", unique=True, postgresql_where=text("status = 'active'")),
    )
    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'active'"))
    capital_fraction: Mapped[float] = mapped_column(Double, nullable=False, server_default=text("1.0"))
    risk_config: Mapped[Any] = _jsonb("{}")
    hwm_equity: Mapped[float | None] = mapped_column(Double)
    last_equity: Mapped[float | None] = mapped_column(Double)
    created_at: Mapped[datetime] = _now_col()
    updated_at: Mapped[datetime] = _now_col()


class LiveSleeve(Base):
    """A strategy version's weighted slice of a book."""

    __tablename__ = "live_sleeves"
    __table_args__ = (
        CheckConstraint("weight >= 0 AND weight <= 1", name="weight"),
        CheckConstraint("status IN ('active', 'paused', 'draining', 'retired')", name="status"),
        CheckConstraint("ramp_days >= 1", name="ramp_days"),
        Index("idx_live_sleeves_book", "book_id"),
    )
    id: Mapped[uuid.UUID] = _uuid_pk()
    book_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), _fk("live_books.id", "CASCADE"), nullable=False)
    version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), _fk("live_strategy_versions.id"), nullable=False
    )
    weight: Mapped[float] = mapped_column(Double, nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'active'"))
    ramp_days: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("1"))
    runs_completed: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))
    created_at: Mapped[datetime] = _now_col()
    updated_at: Mapped[datetime] = _now_col()


class LiveRun(Base):
    """One order cycle of a book for a session."""

    __tablename__ = "live_runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('running', 'submitted', 'reconciling', 'reconciled', 'failed', 'skipped')",
            name="status",
        ),
        CheckConstraint(_MODE, name="mode"),
        UniqueConstraint("book_id", "session_date", "mode"),
    )
    id: Mapped[uuid.UUID] = _uuid_pk()
    book_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), _fk("live_books.id", "CASCADE"), nullable=False)
    session_date: Mapped[date] = mapped_column(Date, nullable=False)
    signal_date: Mapped[date] = mapped_column(Date, nullable=False)
    mode: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'open'"))
    status: Mapped[str] = mapped_column(Text, nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
    equity: Mapped[float | None] = mapped_column(Double)
    detail: Mapped[Any] = _jsonb("{}")
    created_at: Mapped[datetime] = _now_col()
    updated_at: Mapped[datetime] = _now_col()


class LiveSleeveTarget(Base):
    """Per-run target position of a sleeve."""

    __tablename__ = "live_sleeve_targets"
    run_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), _fk("live_runs.id", "CASCADE"), primary_key=True)
    sleeve_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), _fk("live_sleeves.id", "CASCADE"), primary_key=True
    )
    symbol: Mapped[str] = mapped_column(Text, primary_key=True)
    target_usd: Mapped[float] = mapped_column(Double, nullable=False)
    target_shares: Mapped[float] = mapped_column(Double, nullable=False)
    prev_shares: Mapped[float] = mapped_column(Double, nullable=False)


class LiveOrder(Base):
    """Broker order submitted by a run."""

    __tablename__ = "live_orders"
    __table_args__ = (
        CheckConstraint("side IN ('buy', 'sell')", name="side"),
        CheckConstraint("qty > 0", name="qty"),
        Index("idx_live_orders_run", "run_id"),
    )
    id: Mapped[uuid.UUID] = _uuid_pk()
    run_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), _fk("live_runs.id", "CASCADE"), nullable=False)
    client_order_id: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    symbol: Mapped[str] = mapped_column(Text, nullable=False)
    side: Mapped[str] = mapped_column(Text, nullable=False)
    qty: Mapped[int] = mapped_column(Integer, nullable=False)
    alpaca_id: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, nullable=False)
    filled_qty: Mapped[float] = mapped_column(Double, nullable=False, server_default=text("0"))
    filled_avg_price: Mapped[float | None] = mapped_column(Double)
    signal_price: Mapped[float | None] = mapped_column(Double)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = _now_col()
    updated_at: Mapped[datetime] = _now_col()


class LiveFill(Base):
    """One execution as Alpaca reports it (append-only); orders placed outside Shunya are included."""

    __tablename__ = "live_fills"
    __table_args__ = (Index("idx_live_fills_order", "alpaca_order_id"), Index("idx_live_fills_time", "filled_at"))
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    alpaca_order_id: Mapped[str] = mapped_column(Text, nullable=False)
    symbol: Mapped[str] = mapped_column(Text, nullable=False)
    side: Mapped[str] = mapped_column(Text, nullable=False)
    qty: Mapped[float] = mapped_column(Double, nullable=False)
    price: Mapped[float] = mapped_column(Double, nullable=False)
    filled_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = _now_col()


class LiveSleevePosition(Base):
    """Current virtual holding of a sleeve."""

    __tablename__ = "live_sleeve_positions"
    sleeve_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), _fk("live_sleeves.id", "CASCADE"), primary_key=True
    )
    symbol: Mapped[str] = mapped_column(Text, primary_key=True)
    shares: Mapped[float] = mapped_column(Double, nullable=False)
    updated_at: Mapped[datetime] = _now_col()


class LiveSleeveSnapshot(Base):
    """End-of-session market value of a sleeve."""

    __tablename__ = "live_sleeve_snapshots"
    sleeve_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), _fk("live_sleeves.id", "CASCADE"), primary_key=True
    )
    session_date: Mapped[date] = mapped_column(Date, primary_key=True)
    market_value: Mapped[float] = mapped_column(Double, nullable=False)
