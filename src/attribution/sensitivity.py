"""Window, censoring, and sparsity sensitivity analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import duckdb
import numpy as np
import pandas as pd

from .bootstrap import load_user_sufficient_statistics, point_attribution

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"


def backoff_diagnostics(
    con: duckdb.DuckDBPyConnection,
    min_context_counts: Sequence[int] = (10, 25, 50, 100),
) -> pd.DataFrame:
    """Measure second-order transition, path, and conversion backoff fractions."""
    if not min_context_counts or any(value < 1 for value in min_context_counts):
        raise ValueError("min_context_counts must be positive integers")
    con.register(
        "backoff_threshold_values",
        pd.DataFrame({"min_context_count": list(min_context_counts)}),
    )
    try:
        return con.execute(
            """
            WITH ordered_contexts AS (
                SELECT
                    e.journey_id,
                    j.terminal_state,
                    'X|' || COALESCE(
                        LAG(e.channel_proxy) OVER (
                            PARTITION BY e.journey_id ORDER BY e.collapsed_seq
                        ),
                        '__START__'
                    ) || '|' || e.channel_proxy AS context_state
                FROM journey_events e
                INNER JOIN journeys j USING (journey_id)
                WHERE e.is_collapsed_step = 1
            ),
            context_counts AS (
                SELECT context_state, COUNT(*) AS observations
                FROM ordered_contexts
                GROUP BY context_state
            ),
            transition_fractions AS (
                SELECT
                    t.min_context_count,
                    SUM(CASE WHEN c.observations < t.min_context_count
                             THEN c.observations ELSE 0 END)::DOUBLE
                        / SUM(c.observations) AS backoff_transition_fraction
                FROM backoff_threshold_values t
                CROSS JOIN context_counts c
                GROUP BY t.min_context_count
            ),
            rare_contexts AS (
                SELECT t.min_context_count, c.context_state
                FROM backoff_threshold_values t
                INNER JOIN context_counts c
                    ON c.observations < t.min_context_count
            ),
            affected_paths AS (
                SELECT
                    r.min_context_count,
                    o.journey_id,
                    MAX(CASE WHEN o.terminal_state = 'Conversion' THEN 1 ELSE 0 END)
                        AS is_conversion
                FROM ordered_contexts o
                INNER JOIN rare_contexts r USING (context_state)
                GROUP BY r.min_context_count, o.journey_id
            ),
            path_totals AS (
                SELECT
                    COUNT(*) AS total_paths,
                    COUNT(*) FILTER (WHERE terminal_state = 'Conversion')
                        AS conversion_paths
                FROM journeys
            ),
            path_fractions AS (
                SELECT
                    t.min_context_count,
                    COUNT(a.journey_id)::DOUBLE / p.total_paths
                        AS backoff_path_fraction,
                    SUM(a.is_conversion)::DOUBLE / p.conversion_paths
                        AS backoff_conversion_fraction,
                    COUNT(a.journey_id) AS backoff_path_count,
                    SUM(a.is_conversion) AS backoff_conversion_count
                FROM backoff_threshold_values t
                CROSS JOIN path_totals p
                LEFT JOIN affected_paths a USING (min_context_count)
                GROUP BY t.min_context_count, p.total_paths, p.conversion_paths
            )
            SELECT
                t.min_context_count,
                COALESCE(f.backoff_transition_fraction, 0.0)
                    AS backoff_transition_fraction,
                COALESCE(p.backoff_path_fraction, 0.0) AS backoff_path_fraction,
                COALESCE(p.backoff_conversion_fraction, 0.0)
                    AS backoff_conversion_fraction,
                COALESCE(p.backoff_path_count, 0) AS backoff_path_count,
                COALESCE(p.backoff_conversion_count, 0) AS backoff_conversion_count
            FROM backoff_threshold_values t
            LEFT JOIN transition_fractions f USING (min_context_count)
            LEFT JOIN path_fractions p USING (min_context_count)
            ORDER BY t.min_context_count
            """
        ).fetch_df()
    finally:
        con.unregister("backoff_threshold_values")


def sessionization_sensitivity(
    db_path: Path,
    window_days: Sequence[int] = (7, 30),
    include_censored_14d: bool = True,
    min_context_count: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild alternate windows in memory, reading Phase 2's raw tables read-only."""
    if not window_days or any(value < 1 for value in window_days):
        raise ValueError("window_days must contain positive integers")
    con = duckdb.connect(":memory:")
    try:
        escaped_path = str(db_path.resolve()).replace("'", "''")
        con.execute(f"ATTACH '{escaped_path}' AS phase2 (READ_ONLY)")
        _create_source_views(con)
        sensitivity_configs = [
            (days, days != 30) for days in window_days
        ] + ([(14, False)] if include_censored_14d else [])
        share_tables: list[pd.DataFrame] = []
        metric_rows: list[dict[str, object]] = []

        for days, exclude_censored in sensitivity_configs:
            con.execute(
                "SET VARIABLE conversion_window_sec = ?",
                [days * 86400],
            )
            con.execute(
                "SET VARIABLE exclude_censored = ?",
                [exclude_censored],
            )
            sql = (SQL_DIR / "03_sessionize_journeys.sql").read_text(
                encoding="utf-8"
            )
            con.execute(sql)
            stats = load_user_sufficient_statistics(
                half_life_days=7,
                connection=con,
            )
            config_name = f"{days}d_{'censored_excluded' if exclude_censored else 'censored_included'}"
            shares = point_attribution(stats, min_context_count)
            shares["sensitivity"] = config_name
            share_tables.append(shares)
            counts = con.execute(
                """
                SELECT
                    COUNT(*) AS journeys,
                    COUNT(*) FILTER (WHERE terminal_state = 'Conversion')
                        AS converting_journeys,
                    COUNT(DISTINCT uid) AS users
                FROM journeys
                """
            ).fetch_df().iloc[0].to_dict()
            metric_rows.append(
                {
                    "sensitivity": config_name,
                    "window_days": days,
                    "exclude_censored": exclude_censored,
                    **{key: int(value) for key, value in counts.items()},
                }
            )

        return pd.concat(share_tables, ignore_index=True), pd.DataFrame(metric_rows)
    finally:
        con.close()


def _create_source_views(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE VIEW raw_events AS
        SELECT raw_row_id FROM phase2.raw_events;
        CREATE VIEW domain_valid_events AS
        SELECT raw_row_id FROM phase2.domain_valid_events;
        CREATE VIEW deduped_events AS
        SELECT timestamp, uid, conversion, conversion_id, conversion_timestamp, attribution
        FROM phase2.deduped_events;
        CREATE VIEW cleaned_touchpoints AS
        SELECT
            raw_row_id, timestamp, uid, campaign, channel_proxy, click,
            attribution, cost, cpo, time_since_last_click,
            cat1, cat2, cat3, cat4, cat5, cat6, cat7, cat8, cat9,
            conversion_id
        FROM phase2.cleaned_touchpoints;
        """
    )
