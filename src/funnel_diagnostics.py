"""Criteo click-journey funnel and cohort diagnostics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency


def load_diagnostic_data(
    db_path: Path,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load aggregated funnel counts, one row per user, touch gaps, and conversion times."""
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        counts = con.execute(
            """
            SELECT
                COUNT(*) AS impression_rows,
                SUM(click) AS click_rows,
                COUNT(DISTINCT CASE WHEN click = 1 THEN uid END) AS users_with_click
            FROM deduped_events
            """
        ).fetch_df().iloc[0].to_dict()

        journey_counts = con.execute(
            """
            SELECT
                COUNT(*) AS click_journeys,
                COUNT(*) FILTER (WHERE terminal_state = 'Conversion') AS converting_journeys,
                COUNT(*) FILTER (WHERE n_events_raw >= 2) AS multi_click_journeys
            FROM journeys
            """
        ).fetch_df().iloc[0].to_dict()
        counts.update(journey_counts)
        counts["click_through_rate"] = (
            float(counts["click_rows"]) / float(counts["impression_rows"])
            if counts["impression_rows"]
            else float("nan")
        )
        counts["journey_conversion_rate"] = (
            float(counts["converting_journeys"]) / float(counts["click_journeys"])
            if counts["click_journeys"]
            else float("nan")
        )
        counts["multi_click_rate"] = (
            float(counts["multi_click_journeys"]) / float(counts["click_journeys"])
            if counts["click_journeys"]
            else float("nan")
        )

        users = con.execute(
            """
            WITH user_outcomes AS (
                SELECT
                    uid,
                    MAX(CASE WHEN terminal_state = 'Conversion' THEN 1 ELSE 0 END)
                        AS user_converted,
                    MAX(CASE WHEN n_events_raw >= 2 THEN 1 ELSE 0 END)
                        AS user_multi_click
                FROM journeys
                GROUP BY uid
            ),
            first_journeys AS (
                SELECT
                    uid,
                    first_touch_channel,
                    first_cat1,
                    first_time_since_last_click,
                    ROW_NUMBER() OVER (
                        PARTITION BY uid ORDER BY first_touch_ts, journey_id
                    ) AS journey_rank
                FROM journeys
            )
            SELECT
                f.uid,
                f.first_touch_channel,
                CAST(f.first_cat1 AS VARCHAR) AS first_cat1,
                f.first_time_since_last_click,
                o.user_converted,
                o.user_multi_click
            FROM first_journeys f
            INNER JOIN user_outcomes o USING (uid)
            WHERE f.journey_rank = 1
            """
        ).fetch_df()

        intervals = con.execute(
            """
            WITH ordered_touchpoints AS (
                SELECT
                    journey_id,
                    event_seq,
                    timestamp,
                    LAG(timestamp) OVER (
                        PARTITION BY journey_id ORDER BY event_seq
                    ) AS previous_timestamp
                FROM journey_events
            )
            SELECT
                e.timestamp - e.previous_timestamp AS gap_seconds,
                j.terminal_state
            FROM ordered_touchpoints e
            INNER JOIN journeys j USING (journey_id)
            WHERE e.event_seq > 1
            """
        ).fetch_df()

        conversion_times = con.execute(
            """
            SELECT
                time_to_conversion_from_first_sec AS seconds_to_conversion,
                first_touch_channel,
                CAST(first_cat1 AS VARCHAR) AS first_cat1
            FROM journeys
            WHERE terminal_state = 'Conversion'
            """
        ).fetch_df()
    finally:
        con.close()

    users["first_click_gap_bucket"] = _gap_bucket(users["first_time_since_last_click"])
    return counts, users, intervals, conversion_times


def _gap_bucket(values: pd.Series) -> pd.Series:
    """Bucket Criteo's elapsed time from the previous click; -1 means none recorded."""
    seconds = pd.to_numeric(values, errors="coerce")
    labels = pd.Series("Unknown", index=values.index, dtype="object")
    labels.loc[seconds.eq(-1)] = "No prior click recorded"
    labels.loc[seconds.ge(0) & seconds.le(86_400)] = "0-1 day"
    labels.loc[seconds.gt(86_400) & seconds.le(7 * 86_400)] = "1-7 days"
    labels.loc[seconds.gt(7 * 86_400)] = ">7 days"
    return labels


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total <= 0:
        return float("nan"), float("nan")
    from scipy.stats import norm

    z = float(norm.ppf(1 - (1 - confidence) / 2))
    proportion = successes / total
    denominator = 1 + z**2 / total
    center = (proportion + z**2 / (2 * total)) / denominator
    half_width = (
        z
        * np.sqrt(proportion * (1 - proportion) / total + z**2 / (4 * total**2))
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _rate_effect(
    group_successes: int,
    group_total: int,
    rest_successes: int,
    rest_total: int,
) -> dict[str, float]:
    """Compare two independent user-level rates using Wald effect-size intervals."""
    p_group = group_successes / group_total
    p_rest = rest_successes / rest_total
    difference = p_group - p_rest
    diff_se = np.sqrt(
        p_group * (1 - p_group) / group_total
        + p_rest * (1 - p_rest) / rest_total
    )
    result = {
        "rate_difference": float(difference),
        "rate_difference_ci_low": float(difference - 1.96 * diff_se),
        "rate_difference_ci_high": float(difference + 1.96 * diff_se),
        "rate_ratio": float(p_group / p_rest) if p_rest > 0 else float("nan"),
        "rate_ratio_ci_low": float("nan"),
        "rate_ratio_ci_high": float("nan"),
    }

    if group_successes > 0 and rest_successes > 0:
        log_ratio = np.log(p_group / p_rest)
        log_se = np.sqrt(
            1 / group_successes - 1 / group_total
            + 1 / rest_successes - 1 / rest_total
        )
        result["rate_ratio_ci_low"] = float(np.exp(log_ratio - 1.96 * log_se))
        result["rate_ratio_ci_high"] = float(np.exp(log_ratio + 1.96 * log_se))

    table = [
        [group_successes, group_total - group_successes],
        [rest_successes, rest_total - rest_successes],
    ]
    if group_successes + rest_successes in (0, group_total + rest_total):
        result["chi_square_p_value"] = float("nan")
    else:
        result["chi_square_p_value"] = float(
            chi2_contingency(table, correction=False).pvalue
        )
    return result


def cohort_comparisons(
    users: pd.DataFrame,
    segment: str,
    min_users: int = 100,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Summarize user-level conversion and multi-click rates by cohort.

    Each cohort is compared with all users outside that cohort. Confidence
    intervals are Wald intervals for rate differences/ratios; rate intervals
    shown for individual cohorts use Wilson's method.
    """
    if segment not in users.columns:
        raise ValueError(f"Unknown cohort column: {segment}")
    population = users.loc[users[segment].notna()].copy()
    selected = population
    if top_n is not None:
        keep = population[segment].value_counts().head(top_n).index
        selected = population.loc[population[segment].isin(keep)]

    rows: list[dict[str, Any]] = []
    for label, group in selected.groupby(segment, observed=True):
        n_group = len(group)
        n_rest = len(population) - n_group
        if n_group < min_users or n_rest < min_users:
            continue
        row: dict[str, Any] = {"segment": segment, "cohort": str(label), "users": n_group}

        for outcome, prefix in (
            ("user_converted", "conversion"),
            ("user_multi_click", "multi_click"),
        ):
            successes = int(group[outcome].sum())
            rest_successes = int(population[outcome].sum() - successes)
            rate = successes / n_group
            ci_low, ci_high = wilson_interval(successes, n_group)
            effect = _rate_effect(successes, n_group, rest_successes, n_rest)
            row.update(
                {
                    f"{prefix}_users": successes,
                    f"{prefix}_rate": rate,
                    f"{prefix}_ci_low": ci_low,
                    f"{prefix}_ci_high": ci_high,
                    **{
                        f"{prefix}_{name}": value
                        for name, value in effect.items()
                    },
                }
            )
        rows.append(row)

    return pd.DataFrame(rows).sort_values("users", ascending=False).reset_index(drop=True)


def interval_summary(intervals: pd.DataFrame) -> pd.DataFrame:
    """Return median and p90 of observed adjacent-click gaps by journey outcome."""
    if intervals.empty:
        return pd.DataFrame(
            columns=["terminal_state", "interval_count", "median_gap_hours", "p90_gap_hours"]
        )
    valid = intervals.loc[intervals["gap_seconds"] >= 0].copy()
    valid["gap_hours"] = valid["gap_seconds"] / 3600
    return (
        valid.groupby("terminal_state", observed=True)["gap_hours"]
        .agg(
            interval_count="count",
            median_gap_hours="median",
            p90_gap_hours=lambda values: values.quantile(0.90),
        )
        .reset_index()
    )
