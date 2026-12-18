-- Alphas are inline source only. Fails on rows without source_code: paste their source first.
ALTER TABLE api_alphas DROP CONSTRAINT IF EXISTS api_alphas_ref_or_source_chk;
ALTER TABLE api_alphas DROP COLUMN IF EXISTS import_ref;
ALTER TABLE api_alphas ALTER COLUMN source_code SET NOT NULL;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_catalog.pg_constraint c
        INNER JOIN pg_catalog.pg_class r ON r.oid = c.conrelid
        INNER JOIN pg_catalog.pg_namespace n ON n.oid = r.relnamespace
        WHERE n.nspname = current_schema()
          AND r.relname = 'api_alphas'
          AND c.conname = 'api_alphas_source_chk'
    ) THEN
        ALTER TABLE api_alphas
            ADD CONSTRAINT api_alphas_source_chk CHECK (btrim(source_code) <> '');
    END IF;
END $$;
