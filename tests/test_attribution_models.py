from __future__ import annotations

import pytest

from src.attribution import Journey, heuristic_credit, markov_attribution


@pytest.fixture()
def toy_journeys() -> list[Journey]:
    return [
        Journey("u1", ("A",), (0,), "Conversion", 1),
        Journey("u2", ("A",), (0,), "Conversion", 1),
        Journey("u3", ("B",), (0,), "Conversion", 1),
        Journey("u4", ("A", "B"), (0, 1), "Conversion", 2),
        Journey("u5", ("A",), (0,), "Null"),
    ]


def test_heuristics_match_hand_computable_credit_shares() -> None:
    journeys = [
        Journey("u1", ("A", "B"), (0, 86_400), "Conversion", 172_800),
        Journey("u2", ("A",), (0,), "Null"),
    ]

    assert heuristic_credit(journeys, "first_touch").to_dict() == {"A": 1.0}
    assert heuristic_credit(journeys, "last_touch").to_dict() == {"B": 1.0}
    assert heuristic_credit(journeys, "linear").to_dict() == {
        "A": 0.5,
        "B": 0.5,
    }

    decayed = heuristic_credit(journeys, "time_decay", half_life_days=1)
    assert decayed["A"] == pytest.approx(1 / 3)
    assert decayed["B"] == pytest.approx(2 / 3)
    assert decayed.sum() == pytest.approx(1.0)


def test_first_order_removal_effect_matches_toy_calculation(
    toy_journeys: list[Journey],
) -> None:
    result = markov_attribution(toy_journeys, order=1)

    # P(Conversion) = 0.8; removing A gives 0.2 and removing B gives 0.4.
    assert result.baseline_conversion_probability == pytest.approx(0.8)
    assert result.removal_effects["A"] == pytest.approx(0.75)
    assert result.removal_effects["B"] == pytest.approx(0.50)
    assert result.credit_shares["A"] == pytest.approx(0.60)
    assert result.credit_shares["B"] == pytest.approx(0.40)
    assert result.credit_shares.sum() == pytest.approx(1.0)


def test_second_order_reports_path_and_conversion_backoff(
    toy_journeys: list[Journey],
) -> None:
    result = markov_attribution(
        toy_journeys,
        order=2,
        min_context_count=2,
    )

    assert result.backoff_path_count == 2
    assert result.backoff_conversion_count == 2
    assert result.backoff_path_fraction == pytest.approx(2 / 5)
    assert result.backoff_conversion_fraction == pytest.approx(2 / 4)
    assert result.credit_shares.sum() == pytest.approx(1.0)


def test_second_order_backoff_maps_channel_transitions_to_context_states() -> None:
    journeys = [
        Journey("u1", ("A", "B", "C"), (0, 1, 2), "Conversion", 3),
        Journey("u2", ("B", "A"), (0, 1), "Null"),
        Journey("u3", ("A", "B"), (0, 1), "Conversion", 2),
    ]

    result = markov_attribution(journeys, order=2, min_context_count=2)

    assert result.baseline_conversion_probability > 0
    assert result.credit_shares.sum() == pytest.approx(1.0)


def test_invalid_time_decay_and_markov_configuration_are_rejected(
    toy_journeys: list[Journey],
) -> None:
    with pytest.raises(ValueError, match="half_life_days"):
        heuristic_credit(toy_journeys, "time_decay", half_life_days=0)
    with pytest.raises(ValueError, match="order must be 1 or 2"):
        markov_attribution(toy_journeys, order=3)  # type: ignore[arg-type]
