"""Run the versioned DuckDB SQL sessionization pipeline and quality checks."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import duckdb
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = REPO_ROOT / "sql"
DEFAULT_RAW_PATH = REPO_ROOT / "data" / "raw" / "criteo_attribution_dataset.tsv.gz"
DEFAULT_DB_PATH = REPO_ROOT / "data" / "processed" / "attribution.duckdb"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"

SQL_STEPS = (
    "01_load_raw.sql",
    "02_clean_dedup.sql",
    "03_sessionize_journeys.sql",
    "04_quality_checks.sql",
)


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration parameters for the SQL sessionization pipeline."""

    raw_tsv_path: Path = DEFAULT_RAW_PATH
    db_path: Path | None = DEFAULT_DB_PATH
    results_dir: Path = DEFAULT_RESULTS_DIR
    window_days: int = 14
    top_k_campaigns: int = 20
    touchpoint_mode: str = "click_only"
    exclude_censored: bool = True

    @property
    def conversion_window_sec(self) -> int:
        return self.window_days * 86400


def _set_duckdb_variables(con: duckdb.DuckDBPyConnection, cfg: PipelineConfig) -> None:
    """Bind pipeline parameters as DuckDB session variables."""
    if cfg.touchpoint_mode not in ("click_only", "all_impressions"):
        raise ValueError(f"Unsupported touchpoint_mode: {cfg.touchpoint_mode}")
    con.execute("SET VARIABLE raw_tsv_path = ?", [str(cfg.raw_tsv_path)])
    con.execute("SET VARIABLE conversion_window_sec = ?", [cfg.conversion_window_sec])
    con.execute("SET VARIABLE top_k_campaigns = ?", [cfg.top_k_campaigns])
    con.execute("SET VARIABLE touchpoint_mode = ?", [cfg.touchpoint_mode])
    con.execute("SET VARIABLE exclude_censored = ?", [cfg.exclude_censored])


def run_sql_pipeline(
    cfg: PipelineConfig,
    export_results: bool = True,
    skip_load_if_raw_exists: bool = False,
) -> duckdb.DuckDBPyConnection:
    """Execute SQL pipeline scripts in order and assert all quality checks pass."""
    if cfg.db_path is not None:
        cfg.db_path.parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(cfg.db_path))
    else:
        con = duckdb.connect(":memory:")

    _set_duckdb_variables(con, cfg)

    steps_to_run = list(SQL_STEPS)
    if skip_load_if_raw_exists:
        existing = con.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'raw_events'"
        ).fetchone()[0]
        if existing > 0:
            steps_to_run = steps_to_run[1:]

    for filename in steps_to_run:
        sql_text = (SQL_DIR / filename).read_text(encoding="utf-8")
        con.execute(sql_text)

    checks_df = con.execute(
        "SELECT check_name, violation_count FROM quality_check_results ORDER BY check_name"
    ).fetch_df()
    failed = checks_df[checks_df["violation_count"] != 0]
    if not failed.empty:
        raise RuntimeError(
            f"SQL quality checks failed:\n{failed.to_string(index=False)}"
        )

    if export_results:
        export_phase2_artifacts(con, cfg)

    return con


def export_phase2_artifacts(
    con: duckdb.DuckDBPyConnection, cfg: PipelineConfig
) -> None:
    """Export cleaning funnel, reconciliation, distributions, and summary JSON."""
    out = cfg.results_dir
    out.mkdir(parents=True, exist_ok=True)

    con.execute(
        "SELECT step_order, stage_name, row_count, unique_users, rows_dropped_at_step, drop_rate_from_prev "
        "FROM cleaning_funnel ORDER BY step_order"
    ).fetch_df().to_csv(out / "cleaning_funnel.csv", index=False)

    con.execute(
        "SELECT raw_rows, domain_valid_rows, deduped_rows, qualifying_touchpoints, "
        "all_journey_events, censored_journey_events, final_journey_events, "
        "all_journeys, censored_journeys, censored_converting_journeys, censored_null_journeys, "
        "final_journeys, final_converting_journeys, final_null_journeys, "
        "total_distinct_conversions, zero_touch_or_out_of_window_conversions "
        "FROM pipeline_reconciliation"
    ).fetch_df().to_csv(out / "pipeline_reconciliation.csv", index=False)

    con.execute(
        "SELECT check_name, violation_count FROM quality_check_results ORDER BY check_name"
    ).fetch_df().to_csv(out / "quality_checks.csv", index=False)

    con.execute(
        "SELECT campaign, touchpoint_count, click_count, conv_row_count, "
        "campaign_rank, touchpoint_share, channel_proxy, is_top_k "
        "FROM campaign_channel_map ORDER BY campaign_rank"
    ).fetch_df().to_csv(out / "campaign_channel_map.csv", index=False)

    con.execute(
        """
        SELECT
            terminal_state,
            n_events_raw,
            n_events_collapsed,
            COUNT(*) AS journey_count
        FROM journeys
        GROUP BY terminal_state, n_events_raw, n_events_collapsed
        ORDER BY terminal_state, n_events_raw, n_events_collapsed
        """
    ).fetch_df().to_csv(out / "journey_length_dist.csv", index=False)

    summary_row = con.execute(
        """
        WITH j_stats AS (
            SELECT
                COUNT(*) AS total_journeys,
                COUNT(DISTINCT uid) AS total_journey_users,
                SUM(CASE WHEN terminal_state = 'Conversion' THEN 1 ELSE 0 END) AS converting_journeys,
                SUM(CASE WHEN terminal_state = 'Null' THEN 1 ELSE 0 END) AS null_journeys,
                AVG(CASE WHEN terminal_state = 'Conversion' THEN 1.0 ELSE 0.0 END) AS journey_conversion_rate,
                AVG(n_events_raw) AS mean_len_raw,
                QUANTILE_CONT(n_events_raw, 0.5) AS median_len_raw,
                QUANTILE_CONT(n_events_raw, 0.9) AS p90_len_raw,
                AVG(n_events_collapsed) AS mean_len_collapsed,
                QUANTILE_CONT(n_events_collapsed, 0.5) AS median_len_collapsed,
                QUANTILE_CONT(n_events_collapsed, 0.9) AS p90_len_collapsed,
                SUM(CASE WHEN terminal_state = 'Conversion' AND n_events_raw > 1 THEN 1 ELSE 0 END) AS conv_multi_touch_raw,
                SUM(CASE WHEN terminal_state = 'Conversion' AND n_events_collapsed > 1 THEN 1 ELSE 0 END) AS conv_multi_channel_collapsed,
                SUM(CASE WHEN terminal_state = 'Conversion' AND any_attributed = 1 THEN 1 ELSE 0 END) AS conv_any_attributed,
                QUANTILE_CONT(time_to_conversion_from_first_sec, 0.5) FILTER (WHERE terminal_state = 'Conversion') AS ttc_first_median_sec,
                QUANTILE_CONT(time_to_conversion_from_first_sec, 0.9) FILTER (WHERE terminal_state = 'Conversion') AS ttc_first_p90_sec,
                QUANTILE_CONT(time_to_conversion_from_last_sec, 0.5) FILTER (WHERE terminal_state = 'Conversion') AS ttc_last_median_sec,
                QUANTILE_CONT(time_to_conversion_from_last_sec, 0.9) FILTER (WHERE terminal_state = 'Conversion') AS ttc_last_p90_sec
            FROM journeys
        ),
        u_stats AS (
            SELECT
                COUNT(*) AS total_users,
                SUM(user_converted) AS converting_users,
                AVG(user_converted * 1.0) AS user_conversion_rate
            FROM (
                SELECT uid, MAX(CASE WHEN terminal_state = 'Conversion' THEN 1 ELSE 0 END) AS user_converted
                FROM journeys
                GROUP BY uid
            )
        )
        SELECT
            j.total_journeys,
            j.total_journey_users,
            j.converting_journeys,
            j.null_journeys,
            j.journey_conversion_rate,
            j.mean_len_raw,
            j.median_len_raw,
            j.p90_len_raw,
            j.mean_len_collapsed,
            j.median_len_collapsed,
            j.p90_len_collapsed,
            j.conv_multi_touch_raw,
            j.conv_multi_channel_collapsed,
            j.conv_any_attributed,
            j.ttc_first_median_sec,
            j.ttc_first_p90_sec,
            j.ttc_last_median_sec,
            j.ttc_last_p90_sec,
            u.converting_users,
            u.user_conversion_rate
        FROM j_stats j
        CROSS JOIN u_stats u
        """
    ).fetch_df().iloc[0].to_dict()

    reconcile_row = pd.read_csv(out / "pipeline_reconciliation.csv").iloc[0].to_dict()

    payload = {
        "config": {
            "window_days": cfg.window_days,
            "conversion_window_sec": cfg.conversion_window_sec,
            "top_k_campaigns": cfg.top_k_campaigns,
            "touchpoint_mode": cfg.touchpoint_mode,
            "exclude_censored": cfg.exclude_censored,
        },
        "reconciliation": {k: int(v) for k, v in reconcile_row.items()},
        "journey_metrics": {
            k: (int(v) if isinstance(v, (int,)) else float(v))
            for k, v in summary_row.items()
        },
    }
    (out / "phase2_summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DuckDB SQL sessionization pipeline.")
    parser.add_argument("--raw-path", type=Path, default=DEFAULT_RAW_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--window-days", type=int, default=14)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--touchpoint-mode",
        choices=("click_only", "all_impressions"),
        default="click_only",
    )
    parser.add_argument(
        "--include-censored",
        action="store_true",
        help="Retain right-censored Null journeys instead of excluding them.",
    )
    parser.add_argument(
        "--skip-load-if-exists",
        action="store_true",
        help="Reuse existing raw_events table in db_path if present.",
    )
    args = parser.parse_args()

    cfg = PipelineConfig(
        raw_tsv_path=args.raw_path,
        db_path=args.db_path,
        results_dir=args.results_dir,
        window_days=args.window_days,
        top_k_campaigns=args.top_k,
        touchpoint_mode=args.touchpoint_mode,
        exclude_censored=not args.include_censored,
    )
    con = run_sql_pipeline(
        cfg,
        export_results=True,
        skip_load_if_raw_exists=args.skip_load_if_exists,
    )
    con.close()
    print(f"Phase 2 SQL pipeline complete. Results written to {cfg.results_dir}")


if __name__ == "__main__":
    main()
