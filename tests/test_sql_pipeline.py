"""Unit and data-quality tests for the Phase 2 DuckDB SQL sessionization pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.sql_pipeline import PipelineConfig, run_sql_pipeline

HEADER = (
    "timestamp\tuid\tcampaign\tconversion\tconversion_timestamp\tconversion_id\t"
    "attribution\tclick\tclick_pos\tclick_nb\tcost\tcpo\ttime_since_last_click\t"
    "cat1\tcat2\tcat3\tcat4\tcat5\tcat6\tcat7\tcat8\tcat9\n"
)


def _row(
    ts: int,
    uid: int,
    camp: int,
    conv: int = 0,
    conv_ts: int = -1,
    conv_id: int = -1,
    attr: int = 0,
    click: int = 1,
) -> str:
    return (
        f"{ts}\t{uid}\t{camp}\t{conv}\t{conv_ts}\t{conv_id}\t"
        f"{attr}\t{click}\t-1\t-1\t0.001\t0.1\t-1\t1\t2\t3\t4\t5\t6\t7\t8\t9\n"
    )


@pytest.fixture()
def synthetic_tsv(tmp_path: Path) -> Path:
    day = 86400
    rows = [
        # User 101: two conversions inside 14d window -> must NOT double-count t=100
        _row(100, 101, 10, conv=1, conv_ts=500, conv_id=501, attr=1, click=1),
        _row(700, 101, 20, conv=1, conv_ts=1000, conv_id=502, attr=1, click=1),
        # Exact duplicate of the t=700 row -> must be deduplicated
        _row(700, 101, 20, conv=1, conv_ts=1000, conv_id=502, attr=1, click=1),
        # User 102: two conversions sharing exact same conversion_timestamp=500
        _row(100, 102, 10, conv=1, conv_ts=500, conv_id=601, attr=0, click=1),
        _row(200, 102, 20, conv=1, conv_ts=500, conv_id=602, attr=1, click=1),
        # User 103: consecutive self-loop 10 -> 10 -> 20 -> Conversion
        _row(100, 103, 10, conv=0, conv_ts=-1, conv_id=-1, attr=0, click=1),
        _row(200, 103, 10, conv=0, conv_ts=-1, conv_id=-1, attr=0, click=1),
        _row(300, 103, 20, conv=1, conv_ts=600, conv_id=701, attr=1, click=1),
        # User 104: zero-click (unclicked impression) conversion -> tracked in zero_touch_conversions
        _row(300, 104, 30, conv=1, conv_ts=400, conv_id=801, attr=0, click=0),
        # User 105: non-converting user with 15-day (>14d) gap -> 2 Null journeys
        _row(10, 105, 10, click=1),
        _row(10 + 15 * day, 105, 20, click=1),
        # User 106: right-censored non-converting click near T_max = 30 days
        _row(30 * day - 100, 106, 10, click=1),
        # User 108: right-censored converting click near T_max = 30 days (symmetric censoring check)
        _row(30 * day - 50, 108, 20, conv=1, conv_ts=30 * day + 100, conv_id=901, attr=1, click=1),
        # Anchor max timestamp at 30 days via a non-converting impression
        _row(30 * day, 107, 30, click=0),
    ]
    path = tmp_path / "synthetic.tsv"
    path.write_text(HEADER + "".join(rows), encoding="utf-8")
    return path


def test_sql_pipeline_click_only_invariants(synthetic_tsv: Path, tmp_path: Path) -> None:
    cfg = PipelineConfig(
        raw_tsv_path=synthetic_tsv,
        db_path=None,
        results_dir=tmp_path / "results",
        window_days=14,
        top_k_campaigns=2,
        touchpoint_mode="click_only",
        exclude_censored=True,
    )
    con = run_sql_pipeline(cfg, export_results=True)

    # All SQL quality checks must pass with 0 violations
    checks = con.execute("SELECT check_name, violation_count FROM quality_check_results").fetch_df()
    assert (checks["violation_count"] == 0).all(), checks

    # Multi-conversion boundary: C_101_501 has 1 event, C_101_502 has 1 event (dup dropped)
    j101 = con.execute(
        "SELECT journey_id, n_events_raw FROM journeys WHERE uid = 101 ORDER BY journey_id"
    ).fetch_df()
    assert dict(zip(j101["journey_id"], j101["n_events_raw"])) == {
        "C_101_501": 1,
        "C_101_502": 1,
    }

    # Same-timestamp conversion tie: both 601 and 602 survive with 1 event each
    j102 = con.execute(
        "SELECT journey_id, n_events_raw FROM journeys WHERE uid = 102 ORDER BY journey_id"
    ).fetch_df()
    assert dict(zip(j102["journey_id"], j102["n_events_raw"])) == {
        "C_102_601": 1,
        "C_102_602": 1,
    }

    # Consecutive self-loop collapse: raw len 3, collapsed len 2
    j103 = con.execute(
        "SELECT n_events_raw, n_events_collapsed, path_raw, path_collapsed FROM journeys WHERE uid = 103"
    ).fetchone()
    assert j103 == (3, 2, "CAMP_10 > CAMP_10 > CAMP_20", "CAMP_10 > CAMP_20")

    # Zero-click conversion recorded cleanly
    zt = con.execute("SELECT uid, conversion_id FROM zero_touch_conversions").fetchall()
    assert zt == [(104, 801)]

    # User 105: first touch at t=10 is uncensored (<= 16d), second at 15d+10 is uncensored?
    # 15d + 10 = 1,296,010 <= 30d - 14d = 16d (1,382,400), so BOTH Null journeys kept!
    j105 = con.execute(
        "SELECT journey_id, terminal_state FROM journeys WHERE uid = 105 ORDER BY first_touch_ts"
    ).fetchall()
    assert len(j105) == 2
    assert all(state == "Null" for _, state in j105)

    # Users 106 and 108 (last_touch_ts > 16d) are symmetrically right-censored when exclude_censored=True
    assert con.execute("SELECT COUNT(*) FROM journeys WHERE uid IN (106, 108)").fetchone()[0] == 0

    # Cleaning funnel drops: 14 raw -> 14 valid -> 13 deduped -> 11 clicks
    funnel = pd.read_csv(tmp_path / "results" / "cleaning_funnel.csv")
    assert list(funnel["row_count"]) == [14, 14, 13, 11]
    assert list(funnel["rows_dropped_at_step"]) == [0, 0, 1, 2]
    con.close()


def test_sql_pipeline_include_censored_and_all_impressions(
    synthetic_tsv: Path, tmp_path: Path
) -> None:
    cfg = PipelineConfig(
        raw_tsv_path=synthetic_tsv,
        db_path=None,
        results_dir=tmp_path / "results_all",
        window_days=14,
        top_k_campaigns=2,
        touchpoint_mode="all_impressions",
        exclude_censored=False,
    )
    con = run_sql_pipeline(cfg, export_results=False)
    checks = con.execute("SELECT check_name, violation_count FROM quality_check_results").fetch_df()
    assert (checks["violation_count"] == 0).all(), checks

    # Zero-click conversion 801 is now included as a Conversion journey
    assert con.execute("SELECT COUNT(*) FROM zero_touch_conversions").fetchone()[0] == 0
    assert (
        con.execute("SELECT terminal_state FROM journeys WHERE uid = 104").fetchone()[0]
        == "Conversion"
    )
    # Right-censored user 106 is retained when exclude_censored=False
    assert con.execute("SELECT COUNT(*) FROM journeys WHERE uid = 106").fetchone()[0] == 1
    con.close()
