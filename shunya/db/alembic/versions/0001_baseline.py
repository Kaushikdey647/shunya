"""Baseline schema: every table in ``shunya.db.models`` plus the Timescale objects and seed rows.

Revision ID: 0001_baseline
Revises:
Create Date: 2026-12-18
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_baseline"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SYMBOL_REFERENCE_VIEW = """
CREATE VIEW symbol_reference AS
SELECT
    s.id AS symbol_id,
    s.ticker,
    COALESCE(c.name, s.name) AS name,
    s.cik,
    s.is_alpaca_tradable,
    c.sic,
    k.owner_org AS sector,
    k.description AS industry,
    c.entity_type,
    c.category,
    c.exchanges,
    s.has_alpaca_data
FROM symbols s
LEFT JOIN sec_companies c ON c.cik = s.cik
LEFT JOIN sic_codes k ON k.sic = c.sic
"""

# Recompute coverage for one feed (optionally only some symbols) and set symbols.has_alpaca_data.
REFRESH_COVERAGE_FUNCTION = """
CREATE FUNCTION refresh_symbol_data_coverage(p_feed TEXT, p_symbol_ids BIGINT[] DEFAULT NULL)
RETURNS INTEGER
LANGUAGE plpgsql
AS $$
DECLARE
    n INTEGER;
BEGIN
    INSERT INTO symbol_data_coverage (symbol_id, feed, first_session, last_session, n_sessions, missing_sessions, refreshed_at)
    SELECT
        b.symbol_id,
        p_feed,
        min(b.session_date),
        max(b.session_date),
        count(*),
        GREATEST(
            (SELECT count(*) FROM market_sessions m
             WHERE m.session_date BETWEEN min(b.session_date) AND max(b.session_date)) - count(*),
            0
        ),
        now()
    FROM alpaca_bars_daily b
    WHERE b.feed = p_feed
      AND (p_symbol_ids IS NULL OR b.symbol_id = ANY (p_symbol_ids))
    GROUP BY b.symbol_id
    ON CONFLICT (symbol_id, feed) DO UPDATE SET
        first_session = EXCLUDED.first_session,
        last_session = EXCLUDED.last_session,
        n_sessions = EXCLUDED.n_sessions,
        missing_sessions = EXCLUDED.missing_sessions,
        refreshed_at = EXCLUDED.refreshed_at;
    GET DIAGNOSTICS n = ROW_COUNT;

    UPDATE symbols s
    SET has_alpaca_data = EXISTS (SELECT 1 FROM symbol_data_coverage c WHERE c.symbol_id = s.id)
    WHERE p_symbol_ids IS NULL OR s.id = ANY (p_symbol_ids);
    RETURN n;
END;
$$
"""

EQUITY_INDEXES = [
    ("AEX", "AEX"),
    ("BEL20", "BEL 20"),
    ("CAC40", "CAC_40"),
    ("CACMID60", "CAC Mid 60"),
    ("DAX", "DAX"),
    ("DOWJONES", "DOW JONES"),
    ("EUROSTOXX50", "EURO STOXX 50"),
    ("FTSE100", "FTSE 100"),
    ("IBEX35", "IBEX 35"),
    ("MDAX", "MDAX"),
    ("NASDAQ100", "NASDAQ 100"),
    ("NIKKEI225", "NIKKEI 225"),
    ("OMXHEL25", "OMX Helsinki 25"),
    ("OMXSTO30", "OMX Stockholm 30"),
    ("SDAX", "SDAX"),
    ("SP100", "S&P 100"),
    ("SP500", "S&P 500"),
    ("SP600", "S&P 600"),
    ("SWISS20", "Switzerland 20"),
    ("TECDAX", "TecDAX"),
]


def upgrade() -> None:
    """Create extension, tables, hypertable, view, function and seed rows."""
    op.execute("CREATE EXTENSION IF NOT EXISTS timescaledb")
    op.create_table('api_ingest_jobs',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('status', sa.Text(), nullable=False),
    sa.Column('tickers', postgresql.ARRAY(sa.Text()), nullable=False),
    sa.Column('start_date', sa.Date(), nullable=False),
    sa.Column('end_date', sa.Date(), nullable=False),
    sa.Column('feed', sa.Text(), nullable=False),
    sa.Column('phase', sa.Text(), server_default=sa.text("'queued'"), nullable=False),
    sa.Column('total_symbols', sa.Integer(), server_default=sa.text('0'), nullable=False),
    sa.Column('done_symbols', sa.Integer(), server_default=sa.text('0'), nullable=False),
    sa.Column('bars_written', sa.BigInteger(), server_default=sa.text('0'), nullable=False),
    sa.Column('error_message', sa.Text(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    sa.CheckConstraint("status IN ('queued', 'running', 'succeeded', 'failed')", name=op.f('ck_api_ingest_jobs_status')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_api_ingest_jobs'))
    )
    op.create_index('idx_api_ingest_jobs_status_created', 'api_ingest_jobs', ['status', 'created_at'], unique=False)
    op.create_table('api_runtime_config',
    sa.Column('id', sa.Integer(), autoincrement=False, nullable=False),
    sa.Column('payload', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('id = 1', name=op.f('ck_api_runtime_config_singleton')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_api_runtime_config'))
    )
    op.create_table('api_universes',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('name', sa.Text(), nullable=False),
    sa.Column('description', sa.Text(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_api_universes')),
    sa.UniqueConstraint('name', name=op.f('uq_api_universes_name'))
    )
    op.create_table('equity_indexes',
    sa.Column('code', sa.Text(), nullable=False),
    sa.Column('display_name', sa.Text(), nullable=False),
    sa.PrimaryKeyConstraint('code', name=op.f('pk_equity_indexes')),
    sa.UniqueConstraint('display_name', name=op.f('uq_equity_indexes_display_name'))
    )
    op.create_table('live_audit',
    sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
    sa.Column('ts', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('actor', sa.Text(), nullable=False),
    sa.Column('action', sa.Text(), nullable=False),
    sa.Column('detail', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_live_audit'))
    )
    op.create_table('live_books',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('name', sa.Text(), nullable=False),
    sa.Column('status', sa.Text(), server_default=sa.text("'active'"), nullable=False),
    sa.Column('capital_fraction', sa.Double(), server_default=sa.text('1.0'), nullable=False),
    sa.Column('risk_config', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('hwm_equity', sa.Double(), nullable=True),
    sa.Column('last_equity', sa.Double(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("status IN ('active', 'inactive')", name=op.f('ck_live_books_status')),
    sa.CheckConstraint('capital_fraction > 0 AND capital_fraction <= 1', name=op.f('ck_live_books_capital_fraction')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_live_books')),
    sa.UniqueConstraint('name', name=op.f('uq_live_books_name'))
    )
    op.create_index('idx_live_books_one_active', 'live_books', ['status'], unique=True, postgresql_where=sa.text("status = 'active'"))
    op.create_table('live_control',
    sa.Column('id', sa.Integer(), autoincrement=False, nullable=False),
    sa.Column('state', sa.Text(), server_default=sa.text("'armed'"), nullable=False),
    sa.Column('level', sa.Text(), nullable=True),
    sa.Column('reason', sa.Text(), nullable=True),
    sa.Column('actor', sa.Text(), nullable=True),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("level IN ('halt', 'cancel', 'flatten')", name=op.f('ck_live_control_level')),
    sa.CheckConstraint("state IN ('armed', 'halted')", name=op.f('ck_live_control_state')),
    sa.CheckConstraint('id = 1', name=op.f('ck_live_control_singleton')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_live_control'))
    )
    op.create_table('live_heartbeat',
    sa.Column('id', sa.Integer(), autoincrement=False, nullable=False),
    sa.Column('last_tick_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('last_result', sa.Text(), nullable=True),
    sa.CheckConstraint('id = 1', name=op.f('ck_live_heartbeat_singleton')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_live_heartbeat'))
    )
    op.create_table('live_strategy_versions',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('name', sa.Text(), nullable=False),
    sa.Column('alpha_source', sa.Text(), nullable=False),
    sa.Column('finstrat_config', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('tickers', postgresql.ARRAY(sa.Text()), nullable=False),
    sa.Column('lookback_days', sa.Integer(), server_default=sa.text('400'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('lookback_days > 0', name=op.f('ck_live_strategy_versions_lookback_days')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_live_strategy_versions'))
    )
    op.create_table('market_sessions',
    sa.Column('session_date', sa.Date(), nullable=False),
    sa.Column('open_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('close_at', sa.DateTime(timezone=True), nullable=False),
    sa.PrimaryKeyConstraint('session_date', name=op.f('pk_market_sessions'))
    )
    op.create_table('sic_codes',
    sa.Column('sic', sa.Text(), nullable=False),
    sa.Column('description', sa.Text(), nullable=True),
    sa.Column('owner_org', sa.Text(), nullable=True),
    sa.PrimaryKeyConstraint('sic', name=op.f('pk_sic_codes'))
    )
    op.create_table('api_alphas',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('name', sa.Text(), nullable=False),
    sa.Column('description', sa.Text(), nullable=True),
    sa.Column('finstrat_config', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('source_code', sa.Text(), nullable=False),
    sa.Column('default_universe_id', sa.UUID(), nullable=True),
    sa.CheckConstraint("btrim(source_code) <> ''", name=op.f('ck_api_alphas_source_code')),
    sa.ForeignKeyConstraint(['default_universe_id'], ['api_universes.id'], name=op.f('fk_api_alphas_default_universe_id'), ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_api_alphas')),
    sa.UniqueConstraint('name', name=op.f('uq_api_alphas_name'))
    )
    op.create_index('idx_api_alphas_default_universe', 'api_alphas', ['default_universe_id'], unique=False, postgresql_where=sa.text('default_universe_id IS NOT NULL'))
    op.create_table('live_runs',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('book_id', sa.UUID(), nullable=False),
    sa.Column('session_date', sa.Date(), nullable=False),
    sa.Column('signal_date', sa.Date(), nullable=False),
    sa.Column('status', sa.Text(), nullable=False),
    sa.Column('error', sa.Text(), nullable=True),
    sa.Column('equity', sa.Double(), nullable=True),
    sa.Column('detail', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'{}'::jsonb"), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("status IN ('running', 'submitted', 'reconciling', 'reconciled', 'failed', 'skipped')", name=op.f('ck_live_runs_status')),
    sa.ForeignKeyConstraint(['book_id'], ['live_books.id'], name=op.f('fk_live_runs_book_id'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_live_runs')),
    sa.UniqueConstraint('book_id', 'session_date', name=op.f('uq_live_runs_book_id_session_date'))
    )
    op.create_table('live_sleeves',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('book_id', sa.UUID(), nullable=False),
    sa.Column('version_id', sa.UUID(), nullable=False),
    sa.Column('weight', sa.Double(), nullable=False),
    sa.Column('status', sa.Text(), server_default=sa.text("'active'"), nullable=False),
    sa.Column('ramp_days', sa.Integer(), server_default=sa.text('1'), nullable=False),
    sa.Column('runs_completed', sa.Integer(), server_default=sa.text('0'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("status IN ('active', 'paused', 'draining', 'retired')", name=op.f('ck_live_sleeves_status')),
    sa.CheckConstraint('ramp_days >= 1', name=op.f('ck_live_sleeves_ramp_days')),
    sa.CheckConstraint('weight >= 0 AND weight <= 1', name=op.f('ck_live_sleeves_weight')),
    sa.ForeignKeyConstraint(['book_id'], ['live_books.id'], name=op.f('fk_live_sleeves_book_id'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['version_id'], ['live_strategy_versions.id'], name=op.f('fk_live_sleeves_version_id')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_live_sleeves'))
    )
    op.create_index('idx_live_sleeves_book', 'live_sleeves', ['book_id'], unique=False)
    op.create_table('sec_companies',
    sa.Column('cik', sa.Text(), nullable=False),
    sa.Column('name', sa.Text(), nullable=True),
    sa.Column('entity_type', sa.Text(), nullable=True),
    sa.Column('sic', sa.Text(), nullable=True),
    sa.Column('category', sa.Text(), nullable=True),
    sa.Column('fiscal_year_end', sa.Text(), nullable=True),
    sa.Column('state_of_incorporation', sa.Text(), nullable=True),
    sa.Column('ein', sa.Text(), nullable=True),
    sa.Column('exchanges', postgresql.ARRAY(sa.Text()), nullable=True),
    sa.Column('fetched_at', sa.DateTime(timezone=True), nullable=True),
    sa.ForeignKeyConstraint(['sic'], ['sic_codes.sic'], name=op.f('fk_sec_companies_sic')),
    sa.PrimaryKeyConstraint('cik', name=op.f('pk_sec_companies'))
    )
    op.create_index('idx_sec_companies_sic', 'sec_companies', ['sic'], unique=False)
    op.create_table('api_backtest_jobs',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('alpha_id', sa.UUID(), nullable=False),
    sa.Column('status', sa.Text(), nullable=False),
    sa.Column('request_payload', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('result_payload', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('error_message', sa.Text(), nullable=True),
    sa.Column('result_summary', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('finished_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('execution_log', postgresql.JSONB(astext_type=sa.Text()), server_default=sa.text("'[]'::jsonb"), nullable=False),
    sa.Column('error_code', sa.Text(), nullable=True),
    sa.CheckConstraint("status IN ('queued', 'running', 'succeeded', 'failed')", name=op.f('ck_api_backtest_jobs_status')),
    sa.ForeignKeyConstraint(['alpha_id'], ['api_alphas.id'], name=op.f('fk_api_backtest_jobs_alpha_id'), ondelete='RESTRICT'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_api_backtest_jobs'))
    )
    op.create_index('idx_api_backtest_jobs_alpha_created', 'api_backtest_jobs', ['alpha_id', sa.literal_column('created_at DESC')], unique=False)
    op.create_index('idx_api_backtest_jobs_status_created', 'api_backtest_jobs', ['status', 'created_at'], unique=False)
    op.create_table('live_orders',
    sa.Column('id', sa.UUID(), server_default=sa.text('gen_random_uuid()'), nullable=False),
    sa.Column('run_id', sa.UUID(), nullable=False),
    sa.Column('client_order_id', sa.Text(), nullable=False),
    sa.Column('symbol', sa.Text(), nullable=False),
    sa.Column('side', sa.Text(), nullable=False),
    sa.Column('qty', sa.Integer(), nullable=False),
    sa.Column('alpaca_id', sa.Text(), nullable=True),
    sa.Column('status', sa.Text(), nullable=False),
    sa.Column('filled_qty', sa.Double(), server_default=sa.text('0'), nullable=False),
    sa.Column('filled_avg_price', sa.Double(), nullable=True),
    sa.Column('error', sa.Text(), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("side IN ('buy', 'sell')", name=op.f('ck_live_orders_side')),
    sa.CheckConstraint('qty > 0', name=op.f('ck_live_orders_qty')),
    sa.ForeignKeyConstraint(['run_id'], ['live_runs.id'], name=op.f('fk_live_orders_run_id'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_live_orders')),
    sa.UniqueConstraint('client_order_id', name=op.f('uq_live_orders_client_order_id'))
    )
    op.create_index('idx_live_orders_run', 'live_orders', ['run_id'], unique=False)
    op.create_table('live_sleeve_positions',
    sa.Column('sleeve_id', sa.UUID(), nullable=False),
    sa.Column('symbol', sa.Text(), nullable=False),
    sa.Column('shares', sa.Double(), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['sleeve_id'], ['live_sleeves.id'], name=op.f('fk_live_sleeve_positions_sleeve_id'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('sleeve_id', 'symbol', name=op.f('pk_live_sleeve_positions'))
    )
    op.create_table('live_sleeve_snapshots',
    sa.Column('sleeve_id', sa.UUID(), nullable=False),
    sa.Column('session_date', sa.Date(), nullable=False),
    sa.Column('market_value', sa.Double(), nullable=False),
    sa.ForeignKeyConstraint(['sleeve_id'], ['live_sleeves.id'], name=op.f('fk_live_sleeve_snapshots_sleeve_id'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('sleeve_id', 'session_date', name=op.f('pk_live_sleeve_snapshots'))
    )
    op.create_table('live_sleeve_targets',
    sa.Column('run_id', sa.UUID(), nullable=False),
    sa.Column('sleeve_id', sa.UUID(), nullable=False),
    sa.Column('symbol', sa.Text(), nullable=False),
    sa.Column('target_usd', sa.Double(), nullable=False),
    sa.Column('target_shares', sa.Double(), nullable=False),
    sa.Column('prev_shares', sa.Double(), nullable=False),
    sa.ForeignKeyConstraint(['run_id'], ['live_runs.id'], name=op.f('fk_live_sleeve_targets_run_id'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['sleeve_id'], ['live_sleeves.id'], name=op.f('fk_live_sleeve_targets_sleeve_id'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('run_id', 'sleeve_id', 'symbol', name=op.f('pk_live_sleeve_targets'))
    )
    op.create_table('sec_facts',
    sa.Column('cik', sa.Text(), nullable=False),
    sa.Column('taxonomy', sa.Text(), nullable=False),
    sa.Column('concept', sa.Text(), nullable=False),
    sa.Column('unit', sa.Text(), nullable=False),
    sa.Column('period_start', sa.Date(), nullable=True),
    sa.Column('period_end', sa.Date(), nullable=False),
    sa.Column('period_start_key', sa.Date(), sa.Computed("COALESCE(period_start, DATE '0001-01-01')", persisted=True), nullable=False),
    sa.Column('val', sa.Double(), nullable=False),
    sa.Column('fy', sa.Integer(), nullable=True),
    sa.Column('fp', sa.Text(), nullable=True),
    sa.Column('form', sa.Text(), nullable=True),
    sa.Column('filed', sa.Date(), nullable=False),
    sa.Column('accn', sa.Text(), nullable=False),
    sa.Column('ingested_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['cik'], ['sec_companies.cik'], name=op.f('fk_sec_facts_cik')),
    sa.UniqueConstraint('cik', 'taxonomy', 'concept', 'unit', 'period_start_key', 'period_end', 'accn', name=op.f('uq_sec_facts_fact'))
    )
    op.create_index('idx_sec_facts_cik_concept_filed', 'sec_facts', ['cik', 'concept', 'filed'], unique=False)
    op.create_index('idx_sec_facts_concept_filed', 'sec_facts', ['concept', 'filed'], unique=False)
    op.create_table('symbols',
    sa.Column('id', sa.BigInteger(), autoincrement=True, nullable=False),
    sa.Column('ticker', sa.Text(), nullable=False),
    sa.Column('mic', sa.Text(), nullable=True),
    sa.Column('name', sa.Text(), nullable=True),
    sa.Column('active', sa.Boolean(), server_default=sa.text('true'), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('cik', sa.Text(), nullable=True),
    sa.Column('in_sec_tickers', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('is_alpaca_tradable', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.Column('alpaca_asset_id', sa.Text(), nullable=True),
    sa.Column('alpaca_checked_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('has_alpaca_data', sa.Boolean(), server_default=sa.text('false'), nullable=False),
    sa.ForeignKeyConstraint(['cik'], ['sec_companies.cik'], name=op.f('fk_symbols_cik')),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_symbols')),
    sa.UniqueConstraint('ticker', name=op.f('uq_symbols_ticker'))
    )
    op.create_index('idx_symbols_alpaca_tradable', 'symbols', ['ticker'], unique=False, postgresql_where=sa.text('is_alpaca_tradable'))
    op.create_index('idx_symbols_cik', 'symbols', ['cik'], unique=False)
    op.create_index('idx_symbols_has_alpaca_data', 'symbols', ['ticker'], unique=False, postgresql_where=sa.text('has_alpaca_data'))
    op.create_table('alpaca_bars_daily',
    sa.Column('symbol_id', sa.BigInteger(), nullable=False),
    sa.Column('session_date', sa.Date(), nullable=False),
    sa.Column('feed', sa.Text(), nullable=False),
    sa.Column('open', sa.Double(), nullable=True),
    sa.Column('high', sa.Double(), nullable=True),
    sa.Column('low', sa.Double(), nullable=True),
    sa.Column('close', sa.Double(), nullable=True),
    sa.Column('volume', sa.Double(), nullable=True),
    sa.Column('vwap', sa.Double(), nullable=True),
    sa.Column('trade_count', sa.BigInteger(), nullable=True),
    sa.Column('ingested_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['symbol_id'], ['symbols.id'], name=op.f('fk_alpaca_bars_daily_symbol_id'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('symbol_id', 'session_date', 'feed', name=op.f('pk_alpaca_bars_daily'))
    )
    op.create_index('idx_alpaca_bars_daily_feed_date', 'alpaca_bars_daily', ['feed', sa.literal_column('session_date DESC')], unique=False)
    op.create_table('alpaca_corporate_actions',
    sa.Column('id', sa.Text(), nullable=False),
    sa.Column('action_type', sa.Text(), nullable=False),
    sa.Column('symbol', sa.Text(), nullable=False),
    sa.Column('symbol_id', sa.BigInteger(), nullable=True),
    sa.Column('other_symbol', sa.Text(), nullable=True),
    sa.Column('ex_date', sa.Date(), nullable=False),
    sa.Column('process_date', sa.Date(), nullable=True),
    sa.Column('record_date', sa.Date(), nullable=True),
    sa.Column('payable_date', sa.Date(), nullable=True),
    sa.Column('old_rate', sa.Double(), nullable=True),
    sa.Column('new_rate', sa.Double(), nullable=True),
    sa.Column('rate', sa.Double(), nullable=True),
    sa.Column('special', sa.Boolean(), nullable=True),
    sa.Column('payload', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('ingested_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('price_factor', sa.Double(), nullable=True),
    sa.Column('volume_factor', sa.Double(), nullable=True),
    sa.ForeignKeyConstraint(['symbol_id'], ['symbols.id'], name=op.f('fk_alpaca_corporate_actions_symbol_id'), ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id', name=op.f('pk_alpaca_corporate_actions'))
    )
    op.create_index('idx_alpaca_ca_symbol_ex', 'alpaca_corporate_actions', ['symbol_id', 'ex_date'], unique=False)
    op.create_index('idx_alpaca_ca_symbol_text_ex', 'alpaca_corporate_actions', ['symbol', 'ex_date'], unique=False)
    op.create_table('api_universe_members',
    sa.Column('universe_id', sa.UUID(), nullable=False),
    sa.Column('symbol_id', sa.BigInteger(), nullable=False),
    sa.Column('added_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['symbol_id'], ['symbols.id'], name=op.f('fk_api_universe_members_symbol_id'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['universe_id'], ['api_universes.id'], name=op.f('fk_api_universe_members_universe_id'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('universe_id', 'symbol_id', name=op.f('pk_api_universe_members'))
    )
    op.create_index('idx_api_universe_members_symbol', 'api_universe_members', ['symbol_id'], unique=False)
    op.create_table('bar_ingest_windows',
    sa.Column('symbol_id', sa.BigInteger(), nullable=False),
    sa.Column('feed', sa.Text(), nullable=False),
    sa.Column('start_date', sa.Date(), nullable=False),
    sa.Column('end_date', sa.Date(), nullable=False),
    sa.Column('ingested_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['symbol_id'], ['symbols.id'], name=op.f('fk_bar_ingest_windows_symbol_id'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('symbol_id', 'feed', 'start_date', 'end_date', name=op.f('pk_bar_ingest_windows'))
    )
    op.create_table('symbol_data_coverage',
    sa.Column('symbol_id', sa.BigInteger(), nullable=False),
    sa.Column('feed', sa.Text(), nullable=False),
    sa.Column('first_session', sa.Date(), nullable=False),
    sa.Column('last_session', sa.Date(), nullable=False),
    sa.Column('n_sessions', sa.Integer(), nullable=False),
    sa.Column('missing_sessions', sa.Integer(), nullable=False),
    sa.Column('refreshed_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['symbol_id'], ['symbols.id'], name=op.f('fk_symbol_data_coverage_symbol_id'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('symbol_id', 'feed', name=op.f('pk_symbol_data_coverage'))
    )
    op.create_table('symbol_index_membership',
    sa.Column('symbol_id', sa.BigInteger(), nullable=False),
    sa.Column('index_code', sa.Text(), nullable=False),
    sa.ForeignKeyConstraint(['index_code'], ['equity_indexes.code'], name=op.f('fk_symbol_index_membership_index_code'), ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['symbol_id'], ['symbols.id'], name=op.f('fk_symbol_index_membership_symbol_id'), ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('symbol_id', 'index_code', name=op.f('pk_symbol_index_membership'))
    )
    op.create_index('idx_symbol_index_membership_index', 'symbol_index_membership', ['index_code'], unique=False)

    op.execute(
        "SELECT public.create_hypertable('alpaca_bars_daily', 'session_date', "
        "chunk_time_interval => INTERVAL '1 year')"
    )
    op.execute(SYMBOL_REFERENCE_VIEW)
    op.execute(REFRESH_COVERAGE_FUNCTION)

    op.bulk_insert(
        sa.table("equity_indexes", sa.column("code", sa.Text), sa.column("display_name", sa.Text)),
        [{"code": c, "display_name": n} for c, n in EQUITY_INDEXES],
    )
    op.execute("INSERT INTO api_runtime_config (id) VALUES (1)")
    op.execute(
        "INSERT INTO api_universes (name, description) VALUES "
        "('SP100', 'S&P 100; members copied from symbol_index_membership by sync-index-memberships.')"
    )
    op.execute("INSERT INTO live_control (id) VALUES (1)")
    op.execute("INSERT INTO live_heartbeat (id) VALUES (1)")


def downgrade() -> None:
    """Drop everything the baseline created (the timescaledb extension is left installed)."""
    op.execute("DROP FUNCTION IF EXISTS refresh_symbol_data_coverage(TEXT, BIGINT[])")
    op.execute("DROP VIEW IF EXISTS symbol_reference")
    op.drop_table("symbol_index_membership")
    op.drop_table("symbol_data_coverage")
    op.drop_table("bar_ingest_windows")
    op.drop_table("api_universe_members")
    op.drop_table("alpaca_corporate_actions")
    op.drop_table("alpaca_bars_daily")
    op.drop_table("symbols")
    op.drop_table("sec_facts")
    op.drop_table("live_sleeve_targets")
    op.drop_table("live_sleeve_snapshots")
    op.drop_table("live_sleeve_positions")
    op.drop_table("live_orders")
    op.drop_table("api_backtest_jobs")
    op.drop_table("sec_companies")
    op.drop_table("live_sleeves")
    op.drop_table("live_runs")
    op.drop_table("api_alphas")
    op.drop_table("sic_codes")
    op.drop_table("market_sessions")
    op.drop_table("live_strategy_versions")
    op.drop_table("live_heartbeat")
    op.drop_table("live_control")
    op.drop_table("live_books")
    op.drop_table("live_audit")
    op.drop_table("equity_indexes")
    op.drop_table("api_universes")
    op.drop_table("api_runtime_config")
    op.drop_table("api_ingest_jobs")
