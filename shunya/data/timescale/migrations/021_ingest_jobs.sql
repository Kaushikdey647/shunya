-- Download / ingest bookkeeping for the UI: attempted bar windows and the ingest job queue.

-- One row per (symbol, feed, requested window) that ingest_bars fetched. A range is covered when the
-- union of windows contains it, so delisted / late-listed symbols with no bars are not re-requested.
CREATE TABLE IF NOT EXISTS bar_ingest_windows (
    symbol_id BIGINT NOT NULL REFERENCES symbols (id) ON DELETE CASCADE,
    feed TEXT NOT NULL,
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT bar_ingest_windows_pk PRIMARY KEY (symbol_id, feed, start_date, end_date)
);

-- Bars ingested before this table existed count as attempted over their stored span.
INSERT INTO bar_ingest_windows (symbol_id, feed, start_date, end_date)
SELECT symbol_id, feed, first_session, last_session FROM symbol_data_coverage
ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS api_ingest_jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid (),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    tickers TEXT[] NOT NULL,
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    feed TEXT NOT NULL,
    phase TEXT NOT NULL DEFAULT 'queued',  -- queued | calendar | bars | corporate_actions | done
    total_symbols INTEGER NOT NULL DEFAULT 0,
    done_symbols INTEGER NOT NULL DEFAULT 0,
    bars_written BIGINT NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_api_ingest_jobs_status_created ON api_ingest_jobs (status, created_at);
