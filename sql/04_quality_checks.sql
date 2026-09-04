-- 04_quality_checks.sql
-- Materialize automated SQL data-quality assertions against the sessionized
-- DuckDB tables. Every check must return violation_count = 0.

CREATE OR REPLACE TABLE quality_check_results AS
WITH check_exact_dups AS (
    SELECT
        'no_duplicate_exact_rows_in_deduped' AS check_name,
        COUNT(*) - COUNT(DISTINCT (
            timestamp, uid, campaign, conversion, conversion_timestamp,
            conversion_id, attribution, click, click_pos, click_nb,
            cost, cpo, time_since_last_click,
            cat1, cat2, cat3, cat4, cat5, cat6, cat7, cat8, cat9
        )) AS violation_count
    FROM deduped_events
),
check_unique_raw_row_id_in_journeys AS (
    SELECT
        'no_duplicate_raw_row_id_in_journeys' AS check_name,
        COUNT(*) - COUNT(DISTINCT raw_row_id) AS violation_count
    FROM journey_events_all
),
check_monotone_ts AS (
    WITH lagged AS (
        SELECT
            journey_id,
            event_seq,
            timestamp,
            LAG(timestamp) OVER (
                PARTITION BY journey_id
                ORDER BY event_seq ASC
            ) AS prev_ts
        FROM journey_events_all
    )
    SELECT
        'timestamps_monotone_within_journey' AS check_name,
        COUNT(*) AS violation_count
    FROM lagged
    WHERE prev_ts IS NOT NULL AND timestamp < prev_ts
),
check_terminal_state AS (
    WITH per_journey AS (
        SELECT
            journey_id,
            COUNT(DISTINCT terminal_state) AS n_states,
            MIN(terminal_state) AS min_state
        FROM journey_events_all
        GROUP BY journey_id
    )
    SELECT
        'exactly_one_terminal_state_per_journey' AS check_name,
        COUNT(*) AS violation_count
    FROM per_journey
    WHERE n_states != 1
       OR min_state NOT IN ('Conversion', 'Null')
),
check_non_empty AS (
    SELECT
        'no_empty_journeys' AS check_name,
        COUNT(*) AS violation_count
    FROM journeys_all
    WHERE n_events_raw <= 0 OR n_events_collapsed <= 0
),
check_reconcile_events AS (
    SELECT
        'reconciliation_touchpoints_equal_all_journey_events' AS check_name,
        ABS(qualifying_touchpoints - all_journey_events) AS violation_count
    FROM pipeline_reconciliation
),
check_reconcile_censored AS (
    SELECT
        'reconciliation_final_plus_censored_events' AS check_name,
        ABS(all_journey_events - (final_journey_events + censored_journey_events)) AS violation_count
    FROM pipeline_reconciliation
),
check_reconcile_convs AS (
    SELECT
        'reconciliation_conversions_plus_zerotouch' AS check_name,
        ABS(total_distinct_conversions - (final_converting_journeys + censored_converting_journeys + zero_touch_or_out_of_window_conversions)) AS violation_count
    FROM pipeline_reconciliation
),
check_funnel_monotone AS (
    SELECT
        'reconciliation_funnel_monotone' AS check_name,
        COUNT(*) AS violation_count
    FROM cleaning_funnel
    WHERE rows_dropped_at_step < 0
),
check_ttc_bounds AS (
    SELECT
        'time_to_conversion_within_window' AS check_name,
        COUNT(*) AS violation_count
    FROM journeys_all
    WHERE terminal_state = 'Conversion'
      AND (
          time_to_conversion_from_first_sec < 0
          OR time_to_conversion_from_last_sec < 0
          OR time_to_conversion_from_first_sec > CAST(getvariable('conversion_window_sec') AS BIGINT)
          OR time_to_conversion_from_last_sec > CAST(getvariable('conversion_window_sec') AS BIGINT)
      )
),
check_collapsed_no_self_loops AS (
    WITH collapsed_rows AS (
        SELECT
            journey_id,
            collapsed_seq,
            channel_proxy,
            LAG(channel_proxy) OVER (
                PARTITION BY journey_id
                ORDER BY collapsed_seq ASC
            ) AS prev_channel
        FROM journey_events_all
        WHERE is_collapsed_step = 1
    )
    SELECT
        'collapsed_path_no_consecutive_duplicates' AS check_name,
        COUNT(*) AS violation_count
    FROM collapsed_rows
    WHERE prev_channel IS NOT NULL AND channel_proxy = prev_channel
)
SELECT check_name, violation_count FROM check_exact_dups
UNION ALL SELECT check_name, violation_count FROM check_unique_raw_row_id_in_journeys
UNION ALL SELECT check_name, violation_count FROM check_monotone_ts
UNION ALL SELECT check_name, violation_count FROM check_terminal_state
UNION ALL SELECT check_name, violation_count FROM check_non_empty
UNION ALL SELECT check_name, violation_count FROM check_reconcile_events
UNION ALL SELECT check_name, violation_count FROM check_reconcile_censored
UNION ALL SELECT check_name, violation_count FROM check_reconcile_convs
UNION ALL SELECT check_name, violation_count FROM check_funnel_monotone
UNION ALL SELECT check_name, violation_count FROM check_ttc_bounds
UNION ALL SELECT check_name, violation_count FROM check_collapsed_no_self_loops;
