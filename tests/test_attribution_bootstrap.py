from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.attribution.bootstrap import (
    bootstrap_attribution,
    illustrative_budget_scenario,
    load_user_sufficient_statistics,
)
from src.attribution.sensitivity import backoff_diagnostics


def _toy_database(path: Path) -> None:
    raw_paths = [
        (1, ("A",), "Conversion"),
        (2, ("A",), "Conversion"),
        (3, ("B",), "Conversion"),
        (4, ("A", "B"), "Conversion"),
        (5, ("A",), "Null"),
        (6, ("A",), "Conversion"),
        (7, ("A",), "Conversion"),
        (8, ("A",), "Conversion"),
        (9, ("B",), "Conversion"),
        (1, ("B",), "Conversion"),
    ]
    journey_rows = []
    event_rows = []
    for journey_number, (uid, channels, terminal_state) in enumerate(raw_paths, start=1):
        journey_id = f"j{journey_number}"
        timestamps = list(range(len(channels)))
        journey_rows.append(
            {
                "journey_id": journey_id,
                "uid": uid,
                "terminal_state": terminal_state,
                "conversion_ts": len(channels) + 1 if terminal_state == "Conversion" else None,
                "first_touch_channel": channels[0],
                "last_touch_channel": channels[-1],
                "n_events_raw": len(channels),
            }
        )
        event_rows.extend(
            {
                "journey_id": journey_id,
                "uid": uid,
                "timestamp": timestamp,
                "channel_proxy": channel,
                "is_collapsed_step": 1,
                "collapsed_seq": index,
            }
            for index, (channel, timestamp) in enumerate(zip(channels, timestamps), start=1)
        )

    con = duckdb.connect(str(path))
    try:
        con.register("journey_rows", pd.DataFrame(journey_rows))
        con.register("event_rows", pd.DataFrame(event_rows))
        con.execute("CREATE TABLE journeys AS SELECT * FROM journey_rows")
        con.execute("CREATE TABLE journey_events AS SELECT * FROM event_rows")
    finally:
        con.close()


def test_user_level_bootstrap_is_seeded_and_clusters_journeys(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "toy.duckdb"
    _toy_database(db_path)
    stats = load_user_sufficient_statistics(db_path, half_life_days=7)

    assert len(stats.user_ids) == 9
    first_touch_col = stats.heuristic_features.index(("first_touch", "A"))
    assert np.asarray(stats.heuristic_matrix.sum(axis=1)).ravel()[0] == 8
    assert stats.heuristic_matrix[0, first_touch_col] == 1

    first = bootstrap_attribution(stats, n_resamples=500, seed=734)
    second = bootstrap_attribution(stats, n_resamples=500, seed=734)

    assert_frame_equal(first.summary, second.summary)
    assert first.bootstrap_shares["replicate"].nunique() == 500
    share_sums = (
        first.bootstrap_shares.groupby(["replicate", "method"])["credit_share"]
        .sum()
        .to_numpy()
    )
    assert share_sums == pytest.approx(np.ones(500 * 6))


def test_budget_scenario_scales_only_by_assumed_effect_fraction() -> None:
    scenario = illustrative_budget_scenario(
        {"A": 0.8, "B": 0.2},
        {"A": 0.3, "B": 0.7},
        reallocation_fraction=0.1,
    )

    assert scenario["source_channel"].unique().tolist() == ["A"]
    assert scenario["destination_channel"].unique().tolist() == ["B"]
    assert scenario["scenario_credit_index_change"].tolist() == pytest.approx([
        0.04,
        -0.01,
        -0.035,
    ])


def test_backoff_diagnostics_count_paths_and_conversions(tmp_path: Path) -> None:
    db_path = tmp_path / "toy.duckdb"
    _toy_database(db_path)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        diagnostics = backoff_diagnostics(con, min_context_counts=(2, 50))
    finally:
        con.close()

    low, high = diagnostics.set_index("min_context_count").loc[[2, 50]].to_dict("index").values()
    assert low["backoff_path_count"] == 1
    assert high["backoff_path_count"] == 10
    assert high["backoff_conversion_count"] == 9
