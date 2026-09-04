-- 01_load_raw.sql
-- Load raw Criteo Attribution Modeling TSV (or synthetic test TSV) into DuckDB
-- with explicit column types and a deterministic 1-based raw_row_id.
--
-- Expected DuckDB session variables (set by src/sql_pipeline.py):
--   raw_tsv_path (VARCHAR): path to TSV or TSV.GZ input file.

CREATE OR REPLACE TABLE raw_events AS
WITH source_rows AS (
    SELECT
        timestamp,
        uid,
        campaign,
        conversion,
        conversion_timestamp,
        conversion_id,
        attribution,
        click,
        click_pos,
        click_nb,
        cost,
        cpo,
        time_since_last_click,
        cat1,
        cat2,
        cat3,
        cat4,
        cat5,
        cat6,
        cat7,
        cat8,
        cat9
    FROM read_csv(
        getvariable('raw_tsv_path'),
        delim = '\t',
        header = true,
        columns = {
            'timestamp': 'BIGINT',
            'uid': 'BIGINT',
            'campaign': 'BIGINT',
            'conversion': 'INTEGER',
            'conversion_timestamp': 'BIGINT',
            'conversion_id': 'BIGINT',
            'attribution': 'INTEGER',
            'click': 'INTEGER',
            'click_pos': 'INTEGER',
            'click_nb': 'INTEGER',
            'cost': 'DOUBLE',
            'cpo': 'DOUBLE',
            'time_since_last_click': 'BIGINT',
            'cat1': 'BIGINT',
            'cat2': 'BIGINT',
            'cat3': 'BIGINT',
            'cat4': 'BIGINT',
            'cat5': 'BIGINT',
            'cat6': 'BIGINT',
            'cat7': 'BIGINT',
            'cat8': 'BIGINT',
            'cat9': 'BIGINT'
        }
    )
)
SELECT
    -- Assign deterministic row identifier in ingestion order for tie-breaking
    ROW_NUMBER() OVER () AS raw_row_id,
    timestamp,
    uid,
    campaign,
    conversion,
    conversion_timestamp,
    conversion_id,
    attribution,
    click,
    click_pos,
    click_nb,
    cost,
    cpo,
    time_since_last_click,
    cat1,
    cat2,
    cat3,
    cat4,
    cat5,
    cat6,
    cat7,
    cat8,
    cat9
FROM source_rows;
