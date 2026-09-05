from __future__ import annotations

import pandas as pd
import pytest

from src.funnel_diagnostics import cohort_comparisons, interval_summary, wilson_interval


def test_wilson_interval_is_bounded_and_contains_observed_rate() -> None:
    low, high = wilson_interval(successes=40, total=100)

    assert 0 < low < 0.4 < high < 1


def test_cohort_comparisons_report_effect_sizes_and_supporting_test() -> None:
    users = pd.DataFrame(
        {
            "campaign": ["A"] * 100 + ["B"] * 100,
            "user_converted": [1] * 40 + [0] * 60 + [1] * 20 + [0] * 80,
            "user_multi_click": [1] * 50 + [0] * 50 + [1] * 25 + [0] * 75,
        }
    )

    summary = cohort_comparisons(users, "campaign", min_users=1)
    campaign_a = summary.set_index("cohort").loc["A"]

    assert campaign_a["conversion_rate"] == pytest.approx(0.4)
    assert campaign_a["conversion_rate_difference"] == pytest.approx(0.2)
    assert campaign_a["conversion_rate_ratio"] == pytest.approx(2.0)
    assert campaign_a["conversion_rate_difference_ci_low"] < 0.2
    assert campaign_a["conversion_rate_difference_ci_high"] > 0.2
    assert 0 <= campaign_a["conversion_chi_square_p_value"] <= 1


def test_interval_summary_uses_nonnegative_adjacent_touch_gaps() -> None:
    intervals = pd.DataFrame(
        {
            "gap_seconds": [3600, 7200, -1],
            "terminal_state": ["Conversion", "Conversion", "Null"],
        }
    )

    summary = interval_summary(intervals).set_index("terminal_state")

    assert summary.loc["Conversion", "interval_count"] == 2
    assert summary.loc["Conversion", "median_gap_hours"] == pytest.approx(1.5)
    assert "Null" not in summary.index
