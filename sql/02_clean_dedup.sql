-- 02_clean_dedup.sql
-- Validate domain invariants, deduplicate exact duplicate rows, build the
-- Top-K campaign channel proxy mapping, filter to qualifying touchpoints,
-- and record a row-drop reconciliation funnel.
--
-- Expected DuckDB session variables:
--   top_k_campaigns (INTEGER): number of top campaigns kept individually.
--   touchpoint_mode (VARCHAR): 'click_only' or 'all_impressions'.

CREATE OR REPLACE TABLE domain_valid_events AS
WITH validated AS (
    SELECT
        raw_row_id,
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
    FROM raw_events
    WHERE uid IS NOT NULL
      AND campaign IS NOT NULL
      AND timestamp >= 0
      AND conversion IN (0, 1)
      AND click IN (0, 1)
      AND attribution IN (0, 1)
      AND (
          (conversion = 0 AND conversion_id = -1 AND conversion_timestamp = -1)
          OR (conversion = 1 AND conversion_id != -1 AND conversion_timestamp >= timestamp)
      )
)
SELECT
    raw_row_id,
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
FROM validated;


CREATE OR REPLACE TABLE deduped_events AS
WITH numbered AS (
    SELECT
        raw_row_id,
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
        cat9,
        -- ROW_NUMBER assigns 1 to the earliest ingestion row within each
        -- identical 22-column payload so duplicate log lines drop deterministically.
        ROW_NUMBER() OVER (
            PARTITION BY
                timestamp, uid, campaign, conversion, conversion_timestamp,
                conversion_id, attribution, click, click_pos, click_nb,
                cost, cpo, time_since_last_click,
                cat1, cat2, cat3, cat4, cat5, cat6, cat7, cat8, cat9
            ORDER BY raw_row_id ASC
        ) AS dup_rn
    FROM domain_valid_events
)
SELECT
    raw_row_id,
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
FROM numbered
WHERE dup_rn = 1;


CREATE OR REPLACE TABLE campaign_channel_map AS
WITH qualifying_for_rank AS (
    SELECT
        campaign,
        click,
        conversion
    FROM deduped_events
    WHERE (getvariable('touchpoint_mode') = 'all_impressions')
       OR (getvariable('touchpoint_mode') = 'click_only' AND click = 1)
),
campaign_totals AS (
    SELECT
        campaign,
        COUNT(*) AS touchpoint_count,
        SUM(click) AS click_count,
        SUM(conversion) AS conv_row_count
    FROM qualifying_for_rank
    GROUP BY campaign
),
ranked AS (
    SELECT
        campaign,
        touchpoint_count,
        click_count,
        conv_row_count,
        -- ROW_NUMBER establishes a deterministic ranking over campaigns by
        -- qualifying touchpoint volume (breaking ties by campaign ID).
        ROW_NUMBER() OVER (
            ORDER BY touchpoint_count DESC, campaign ASC
        ) AS campaign_rank,
        -- SUM OVER computes total touchpoints across all campaigns in one pass
        -- so each campaign's volume share can be reported alongside its rank.
        SUM(touchpoint_count) OVER () AS total_touchpoints
    FROM campaign_totals
)
SELECT
    campaign,
    touchpoint_count,
    click_count,
    conv_row_count,
    campaign_rank,
    CAST(touchpoint_count AS DOUBLE) / NULLIF(total_touchpoints, 0) AS touchpoint_share,
    CASE
        WHEN campaign_rank <= CAST(getvariable('top_k_campaigns') AS INTEGER)
            THEN 'CAMP_' || CAST(campaign AS VARCHAR)
        ELSE 'OTHER_CAMPAIGN'
    END AS channel_proxy,
    (campaign_rank <= CAST(getvariable('top_k_campaigns') AS INTEGER)) AS is_top_k
FROM ranked;


CREATE OR REPLACE TABLE cleaned_touchpoints AS
SELECT
    d.raw_row_id,
    d.timestamp,
    d.uid,
    d.campaign,
    m.channel_proxy,
    d.conversion,
    d.conversion_timestamp,
    d.conversion_id,
    d.attribution,
    d.click,
    d.click_pos,
    d.click_nb,
    d.cost,
    d.cpo,
    d.time_since_last_click,
    d.cat1,
    d.cat2,
    d.cat3,
    d.cat4,
    d.cat5,
    d.cat6,
    d.cat7,
    d.cat8,
    d.cat9
FROM deduped_events d
INNER JOIN campaign_channel_map m
    ON d.campaign = m.campaign
WHERE (getvariable('touchpoint_mode') = 'all_impressions')
   OR (getvariable('touchpoint_mode') = 'click_only' AND d.click = 1);


CREATE OR REPLACE TABLE cleaning_funnel AS
WITH stage_counts AS (
    SELECT 1 AS step_order, '01_raw_events' AS stage_name,
           COUNT(*) AS row_count, COUNT(DISTINCT uid) AS unique_users
    FROM raw_events
    UNION ALL
    SELECT 2 AS step_order, '02_domain_valid_events' AS stage_name,
           COUNT(*) AS row_count, COUNT(DISTINCT uid) AS unique_users
    FROM domain_valid_events
    UNION ALL
    SELECT 3 AS step_order, '03_exact_deduped_events' AS stage_name,
           COUNT(*) AS row_count, COUNT(DISTINCT uid) AS unique_users
    FROM deduped_events
    UNION ALL
    SELECT 4 AS step_order, '04_qualifying_touchpoints' AS stage_name,
           COUNT(*) AS row_count, COUNT(DISTINCT uid) AS unique_users
    FROM cleaned_touchpoints
),
with_lags AS (
    SELECT
        step_order,
        stage_name,
        row_count,
        unique_users,
        -- LAG retrieves the prior stage count so dropped rows reconcile cleanly.
        LAG(row_count) OVER (ORDER BY step_order ASC) AS prev_row_count
    FROM stage_counts
)
SELECT
    step_order,
    stage_name,
    row_count,
    unique_users,
    COALESCE(prev_row_count - row_count, 0) AS rows_dropped_at_step,
    CASE
        WHEN prev_row_count IS NULL OR prev_row_count = 0 THEN 0.0
        ELSE CAST(prev_row_count - row_count AS DOUBLE) / prev_row_count
    END AS drop_rate_from_prev
FROM with_lags
ORDER BY step_order ASC;
