-- #19: retire Yahoo-era and dead tables. Daily bars live in alpaca_bars_daily, fundamentals in sec_facts.
-- Dropped before the ORM baseline so the models only cover the Alpaca-era schema.

DROP TABLE IF EXISTS ohlcv_bars CASCADE;
DROP TABLE IF EXISTS ohlcv_symbol_interval_refresh CASCADE;
DROP TABLE IF EXISTS instrument_yfinance_documents CASCADE;
DROP TABLE IF EXISTS fundamentals_daily CASCADE;
DROP TABLE IF EXISTS fundamentals_quarterly CASCADE;
DROP TABLE IF EXISTS fundamentals_annual CASCADE;
DROP TABLE IF EXISTS fundamentals_field_values CASCADE;
DROP TABLE IF EXISTS symbol_classifications CASCADE;
DROP TABLE IF EXISTS corporate_actions CASCADE;
DROP TABLE IF EXISTS insider_transactions CASCADE;
DROP TABLE IF EXISTS earnings_dates CASCADE;
DROP TABLE IF EXISTS ingestion_runs CASCADE;
