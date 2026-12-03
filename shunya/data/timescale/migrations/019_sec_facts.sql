-- SEC XBRL companyfacts (point-in-time fun.*). Populate with: shunya-timescale ingest-companyfacts
-- period_start is NULL for instant (balance-sheet) facts. period_start_key coalesces NULL so the
-- unique constraint cannot duplicate instants. fy/fp are filing metadata only — never period labels.

CREATE TABLE IF NOT EXISTS sec_facts (
    cik TEXT NOT NULL REFERENCES sec_companies (cik),
    taxonomy TEXT NOT NULL,
    concept TEXT NOT NULL,
    unit TEXT NOT NULL,
    period_start DATE,
    period_end DATE NOT NULL,
    period_start_key DATE NOT NULL GENERATED ALWAYS AS (COALESCE(period_start, DATE '0001-01-01')) STORED,
    val DOUBLE PRECISION NOT NULL,
    fy INT,
    fp TEXT,
    form TEXT,
    filed DATE NOT NULL,
    accn TEXT NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT sec_facts_uq UNIQUE (cik, taxonomy, concept, unit, period_start_key, period_end, accn)
);

CREATE INDEX IF NOT EXISTS idx_sec_facts_cik_concept_filed
    ON sec_facts (cik, concept, filed);

CREATE INDEX IF NOT EXISTS idx_sec_facts_concept_filed
    ON sec_facts (concept, filed);
