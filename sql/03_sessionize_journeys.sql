-- 03_sessionize_journeys.sql
-- Construct ordered per-user journeys ending in 'Conversion' or 'Null',
-- enforcing non-overlapping conversion lookback windows, consecutive-duplicate
-- collapsing for Markov transitions, and right-censoring handling.
--
-- Expected DuckDB session variables:
--   conversion_window_sec (BIGINT): lookback / inactivity window W in seconds.
--   exclude_censored (BOOLEAN): whether to exclude right-censored Null journeys.

CREATE OR REPLACE TABLE distinct_conversions AS
WITH grouped_convs AS (
    SELECT
        uid,
        conversion_id,
        conversion_timestamp,
        MAX(attribution) AS has_attributed_row,
        COUNT(*) AS raw_tagged_rows
    FROM deduped_events
    WHERE conversion = 1
      AND conversion_id != -1
    GROUP BY uid, conversion_id, conversion_timestamp
)
SELECT
    uid,
    conversion_id,
    conversion_timestamp,
    has_attributed_row,
    raw_tagged_rows,
    -- ROW_NUMBER orders multiple conversions for the same user chronologically
    -- (breaking rare same-timestamp ties deterministically by conversion_id).
    ROW_NUMBER() OVER (
        PARTITION BY uid
        ORDER BY conversion_timestamp ASC, conversion_id ASC
    ) AS conv_seq,
    -- LAG exposes the prior conversion timestamp per user so multi-conversion
    -- overlap can be audited directly.
    LAG(conversion_timestamp) OVER (
        PARTITION BY uid
        ORDER BY conversion_timestamp ASC, conversion_id ASC
    ) AS prev_conversion_timestamp
FROM grouped_convs;


CREATE OR REPLACE TABLE journey_events_all AS
WITH dataset_bounds AS (
    SELECT
        MIN(timestamp) AS dataset_min_ts,
        MAX(timestamp) AS dataset_max_ts
    FROM deduped_events
),
conv_candidates AS (
    SELECT
        t.raw_row_id,
        t.uid,
        t.timestamp,
        t.campaign,
        t.channel_proxy,
        t.click,
        t.attribution,
        t.cost,
        t.cpo,
        t.time_since_last_click,
        t.cat1,
        t.cat2,
        t.cat3,
        t.cat4,
        t.cat5,
        t.cat6,
        t.cat7,
        t.cat8,
        t.cat9,
        c.conversion_id AS assigned_conversion_id,
        c.conversion_timestamp AS assigned_conversion_ts,
        c.conv_seq,
        -- ROW_NUMBER assigns each touchpoint exclusively to the earliest
        -- subsequent conversion within W (preferring its own tagged conversion_id
        -- on same-timestamp ties). This prevents double-counting across conversions.
        ROW_NUMBER() OVER (
            PARTITION BY t.raw_row_id
            ORDER BY
                c.conversion_timestamp ASC,
                CASE WHEN t.conversion_id = c.conversion_id THEN 0 ELSE 1 END ASC,
                c.conversion_id ASC
        ) AS match_rn
    FROM cleaned_touchpoints t
    INNER JOIN distinct_conversions c
        ON t.uid = c.uid
       AND t.timestamp <= c.conversion_timestamp
       AND t.timestamp >= c.conversion_timestamp - CAST(getvariable('conversion_window_sec') AS BIGINT)
),
conv_matched AS (
    SELECT
        'C_' || CAST(uid AS VARCHAR) || '_' || CAST(assigned_conversion_id AS VARCHAR) AS journey_id,
        uid,
        raw_row_id,
        timestamp,
        campaign,
        channel_proxy,
        click,
        attribution,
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
        cat9,
        assigned_conversion_id AS conversion_id,
        assigned_conversion_ts AS conversion_ts,
        'Conversion' AS terminal_state
    FROM conv_candidates
    WHERE match_rn = 1
),
nonconv_touchpoints AS (
    SELECT
        t.raw_row_id,
        t.uid,
        t.timestamp,
        t.campaign,
        t.channel_proxy,
        t.click,
        t.attribution,
        t.cost,
        t.cpo,
        t.time_since_last_click,
        t.cat1,
        t.cat2,
        t.cat3,
        t.cat4,
        t.cat5,
        t.cat6,
        t.cat7,
        t.cat8,
        t.cat9
    FROM cleaned_touchpoints t
    LEFT JOIN conv_matched m
        ON t.raw_row_id = m.raw_row_id
    WHERE m.raw_row_id IS NULL
),
nonconv_with_gaps AS (
    SELECT
        raw_row_id,
        uid,
        timestamp,
        campaign,
        channel_proxy,
        click,
        attribution,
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
        cat9,
        -- LAG inspects the user's previous non-converting touchpoint timestamp
        -- to detect inactivity gaps exceeding the conversion window W.
        LAG(timestamp) OVER (
            PARTITION BY uid
            ORDER BY timestamp ASC, raw_row_id ASC
        ) AS prev_ts
    FROM nonconv_touchpoints
),
nonconv_session_flags AS (
    SELECT
        raw_row_id,
        uid,
        timestamp,
        campaign,
        channel_proxy,
        click,
        attribution,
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
        cat9,
        CASE
            WHEN prev_ts IS NULL THEN 1
            WHEN (timestamp - prev_ts) > CAST(getvariable('conversion_window_sec') AS BIGINT) THEN 1
            ELSE 0
        END AS is_new_session
    FROM nonconv_with_gaps
),
nonconv_assigned AS (
    SELECT
        -- SUM OVER accumulates session boundary flags to produce a sequential
        -- non-converting session index per user.
        'N_' || CAST(uid AS VARCHAR) || '_' || CAST(
            SUM(is_new_session) OVER (
                PARTITION BY uid
                ORDER BY timestamp ASC, raw_row_id ASC
            ) AS VARCHAR
        ) AS journey_id,
        uid,
        raw_row_id,
        timestamp,
        campaign,
        channel_proxy,
        click,
        attribution,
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
        cat9,
        CAST(-1 AS BIGINT) AS conversion_id,
        CAST(NULL AS BIGINT) AS conversion_ts,
        'Null' AS terminal_state
    FROM nonconv_session_flags
),
combined_events AS (
    SELECT
        journey_id, uid, raw_row_id, timestamp, campaign, channel_proxy,
        click, attribution, cost, cpo, time_since_last_click,
        cat1, cat2, cat3, cat4, cat5, cat6, cat7, cat8, cat9,
        conversion_id, conversion_ts, terminal_state
    FROM conv_matched
    UNION ALL
    SELECT
        journey_id, uid, raw_row_id, timestamp, campaign, channel_proxy,
        click, attribution, cost, cpo, time_since_last_click,
        cat1, cat2, cat3, cat4, cat5, cat6, cat7, cat8, cat9,
        conversion_id, conversion_ts, terminal_state
    FROM nonconv_assigned
),
ordered_events AS (
    SELECT
        journey_id,
        uid,
        -- ROW_NUMBER assigns a strict 1-based touchpoint order within each journey.
        ROW_NUMBER() OVER (
            PARTITION BY journey_id
            ORDER BY timestamp ASC, raw_row_id ASC
        ) AS event_seq,
        raw_row_id,
        timestamp,
        campaign,
        channel_proxy,
        click,
        attribution,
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
        cat9,
        conversion_id,
        conversion_ts,
        terminal_state,
        -- LAG and LEAD expose adjacent touchpoint context within each journey
        -- for consecutive-duplicate collapsing and inter-touch latency checks.
        LAG(channel_proxy) OVER (
            PARTITION BY journey_id
            ORDER BY timestamp ASC, raw_row_id ASC
        ) AS prev_channel_proxy,
        LEAD(timestamp) OVER (
            PARTITION BY journey_id
            ORDER BY timestamp ASC, raw_row_id ASC
        ) AS next_event_ts,
        MAX(timestamp) OVER (PARTITION BY journey_id) AS journey_last_ts
    FROM combined_events
),
with_collapsed_seq AS (
    SELECT
        journey_id,
        uid,
        event_seq,
        raw_row_id,
        timestamp,
        campaign,
        channel_proxy,
        click,
        attribution,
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
        cat9,
        conversion_id,
        conversion_ts,
        terminal_state,
        next_event_ts,
        journey_last_ts,
        CASE
            WHEN prev_channel_proxy IS NULL OR channel_proxy != prev_channel_proxy THEN 1
            ELSE 0
        END AS is_collapsed_step,
        -- SUM OVER computes the consecutive-deduplicated position (A -> A -> B => 1, 1, 2)
        -- while keeping every raw touchpoint intact for heuristic models.
        SUM(
            CASE
                WHEN prev_channel_proxy IS NULL OR channel_proxy != prev_channel_proxy THEN 1
                ELSE 0
            END
        ) OVER (
            PARTITION BY journey_id
            ORDER BY event_seq ASC
        ) AS collapsed_seq
    FROM ordered_events
)
SELECT
    e.journey_id,
    e.uid,
    e.event_seq,
    e.collapsed_seq,
    e.is_collapsed_step,
    e.raw_row_id,
    e.timestamp,
    e.next_event_ts,
    e.campaign,
    e.channel_proxy,
    e.click,
    e.attribution,
    e.cost,
    e.cpo,
    e.time_since_last_click,
    e.cat1,
    e.cat2,
    e.cat3,
    e.cat4,
    e.cat5,
    e.cat6,
    e.cat7,
    e.cat8,
    e.cat9,
    e.conversion_id,
    e.conversion_ts,
    e.terminal_state,
    (
        e.journey_last_ts > (b.dataset_max_ts - CAST(getvariable('conversion_window_sec') AS BIGINT))
    ) AS is_right_censored,
    (
        CAST(getvariable('exclude_censored') AS BOOLEAN)
        AND e.journey_last_ts > (b.dataset_max_ts - CAST(getvariable('conversion_window_sec') AS BIGINT))
    ) AS excluded_by_censoring
FROM with_collapsed_seq e
CROSS JOIN dataset_bounds b;


CREATE OR REPLACE TABLE journeys_all AS
WITH journey_agg AS (
    SELECT
        journey_id,
        MIN(uid) AS uid,
        MIN(terminal_state) AS terminal_state,
        MIN(conversion_id) AS conversion_id,
        MAX(conversion_ts) AS conversion_ts,
        BOOL_OR(is_right_censored) AS is_right_censored,
        BOOL_OR(excluded_by_censoring) AS excluded_by_censoring,
        COUNT(*) AS n_events_raw,
        CAST(SUM(is_collapsed_step) AS BIGINT) AS n_events_collapsed,
        MIN(timestamp) AS first_touch_ts,
        MAX(timestamp) AS last_touch_ts,
        MAX(attribution) AS any_attributed,
        SUM(cost) AS total_cost,
        MAX(cpo) AS max_cpo,
        STRING_AGG(channel_proxy, ' > ' ORDER BY event_seq ASC) AS path_raw,
        STRING_AGG(
            CASE WHEN is_collapsed_step = 1 THEN channel_proxy END,
            ' > ' ORDER BY event_seq ASC
        ) AS path_collapsed,
        MIN(CASE WHEN event_seq = 1 THEN channel_proxy END) AS first_touch_channel,
        MAX(CASE WHEN event_seq = n_seq THEN channel_proxy END) AS last_touch_channel,
        MIN(CASE WHEN event_seq = 1 THEN cat1 END) AS first_cat1,
        MIN(CASE WHEN event_seq = 1 THEN cat2 END) AS first_cat2,
        MIN(CASE WHEN event_seq = 1 THEN time_since_last_click END) AS first_time_since_last_click
    FROM (
        SELECT
            journey_id,
            uid,
            event_seq,
            is_collapsed_step,
            timestamp,
            channel_proxy,
            attribution,
            cost,
            cpo,
            time_since_last_click,
            cat1,
            cat2,
            conversion_id,
            conversion_ts,
            terminal_state,
            is_right_censored,
            excluded_by_censoring,
            MAX(event_seq) OVER (PARTITION BY journey_id) AS n_seq
        FROM journey_events_all
    ) sub
    GROUP BY journey_id
)
SELECT
    journey_id,
    uid,
    terminal_state,
    conversion_id,
    conversion_ts,
    is_right_censored,
    excluded_by_censoring,
    n_events_raw,
    n_events_collapsed,
    first_touch_ts,
    last_touch_ts,
    CASE
        WHEN terminal_state = 'Conversion' THEN conversion_ts - first_touch_ts
        ELSE NULL
    END AS time_to_conversion_from_first_sec,
    CASE
        WHEN terminal_state = 'Conversion' THEN conversion_ts - last_touch_ts
        ELSE NULL
    END AS time_to_conversion_from_last_sec,
    any_attributed,
    total_cost,
    max_cpo,
    first_touch_channel,
    last_touch_channel,
    first_cat1,
    first_cat2,
    first_time_since_last_click,
    path_raw,
    path_collapsed
FROM journey_agg;


CREATE OR REPLACE TABLE journeys AS
SELECT
    journey_id,
    uid,
    terminal_state,
    conversion_id,
    conversion_ts,
    is_right_censored,
    n_events_raw,
    n_events_collapsed,
    first_touch_ts,
    last_touch_ts,
    time_to_conversion_from_first_sec,
    time_to_conversion_from_last_sec,
    any_attributed,
    total_cost,
    max_cpo,
    first_touch_channel,
    last_touch_channel,
    first_cat1,
    first_cat2,
    first_time_since_last_click,
    path_raw,
    path_collapsed
FROM journeys_all
WHERE NOT excluded_by_censoring;


CREATE OR REPLACE TABLE journey_events AS
SELECT
    journey_id,
    uid,
    event_seq,
    collapsed_seq,
    is_collapsed_step,
    raw_row_id,
    timestamp,
    next_event_ts,
    campaign,
    channel_proxy,
    click,
    attribution,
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
    cat9,
    conversion_id,
    conversion_ts,
    terminal_state
FROM journey_events_all
WHERE NOT excluded_by_censoring;


CREATE OR REPLACE TABLE zero_touch_conversions AS
WITH matched_conv_ids AS (
    SELECT DISTINCT uid, conversion_id
    FROM journeys_all
    WHERE terminal_state = 'Conversion'
)
SELECT
    d.uid,
    d.conversion_id,
    d.conversion_timestamp,
    d.has_attributed_row,
    d.raw_tagged_rows
FROM distinct_conversions d
LEFT JOIN matched_conv_ids m
    ON d.uid = m.uid
   AND d.conversion_id = m.conversion_id
WHERE m.conversion_id IS NULL;


CREATE OR REPLACE TABLE pipeline_reconciliation AS
WITH raw_stats AS (
    SELECT COUNT(*) AS raw_rows FROM raw_events
),
valid_stats AS (
    SELECT COUNT(*) AS domain_valid_rows FROM domain_valid_events
),
dedup_stats AS (
    SELECT COUNT(*) AS deduped_rows FROM deduped_events
),
touch_stats AS (
    SELECT COUNT(*) AS qualifying_touchpoints FROM cleaned_touchpoints
),
je_all_stats AS (
    SELECT
        COUNT(*) AS all_journey_events,
        SUM(CASE WHEN excluded_by_censoring THEN 1 ELSE 0 END) AS censored_journey_events,
        SUM(CASE WHEN NOT excluded_by_censoring THEN 1 ELSE 0 END) AS final_journey_events
    FROM journey_events_all
),
j_stats AS (
    SELECT
        COUNT(*) AS all_journeys,
        SUM(CASE WHEN excluded_by_censoring THEN 1 ELSE 0 END) AS censored_journeys,
        SUM(CASE WHEN excluded_by_censoring AND terminal_state = 'Conversion' THEN 1 ELSE 0 END) AS censored_converting_journeys,
        SUM(CASE WHEN excluded_by_censoring AND terminal_state = 'Null' THEN 1 ELSE 0 END) AS censored_null_journeys,
        SUM(CASE WHEN NOT excluded_by_censoring THEN 1 ELSE 0 END) AS final_journeys,
        SUM(CASE WHEN NOT excluded_by_censoring AND terminal_state = 'Conversion' THEN 1 ELSE 0 END) AS final_converting_journeys,
        SUM(CASE WHEN NOT excluded_by_censoring AND terminal_state = 'Null' THEN 1 ELSE 0 END) AS final_null_journeys
    FROM journeys_all
),
conv_stats AS (
    SELECT COUNT(*) AS total_distinct_conversions FROM distinct_conversions
),
zt_stats AS (
    SELECT COUNT(*) AS zero_touch_or_out_of_window_conversions FROM zero_touch_conversions
)
SELECT
    r.raw_rows,
    v.domain_valid_rows,
    d.deduped_rows,
    t.qualifying_touchpoints,
    je.all_journey_events,
    je.censored_journey_events,
    je.final_journey_events,
    j.all_journeys,
    j.censored_journeys,
    j.censored_converting_journeys,
    j.censored_null_journeys,
    j.final_journeys,
    j.final_converting_journeys,
    j.final_null_journeys,
    c.total_distinct_conversions,
    zt.zero_touch_or_out_of_window_conversions
FROM raw_stats r
CROSS JOIN valid_stats v
CROSS JOIN dedup_stats d
CROSS JOIN touch_stats t
CROSS JOIN je_all_stats je
CROSS JOIN j_stats j
CROSS JOIN conv_stats c
CROSS JOIN zt_stats zt;
