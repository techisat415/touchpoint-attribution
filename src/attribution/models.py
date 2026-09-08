"""Attribution credit models for ordered click journeys."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Hashable, Literal, Sequence

import numpy as np
import pandas as pd

TerminalState = Literal["Conversion", "Null"]
HeuristicMethod = Literal["first_touch", "last_touch", "linear", "time_decay"]
State = tuple[Hashable, ...]

_START: State = ("START",)
_CONVERSION: State = ("ABSORBING", "Conversion")
_NULL: State = ("ABSORBING", "Null")
_START_CHANNEL = "__START__"


@dataclass(frozen=True)
class Journey:
    """A non-empty, timestamp-ordered click path with one terminal outcome."""

    user_id: Hashable
    channels: tuple[str, ...]
    timestamps: tuple[float, ...]
    terminal_state: TerminalState
    terminal_timestamp: float | None = None

    def __post_init__(self) -> None:
        if not self.channels:
            raise ValueError("A journey must contain at least one channel touchpoint")
        if len(self.channels) != len(self.timestamps):
            raise ValueError("channels and timestamps must have the same length")
        if self.terminal_state not in ("Conversion", "Null"):
            raise ValueError(f"Unsupported terminal state: {self.terminal_state}")
        if not all(channel for channel in self.channels):
            raise ValueError("Channel names must be non-empty strings")
        if not all(isfinite(float(timestamp)) for timestamp in self.timestamps):
            raise ValueError("Touchpoint timestamps must be finite")
        if any(
            later < earlier
            for earlier, later in zip(self.timestamps, self.timestamps[1:])
        ):
            raise ValueError("Touchpoint timestamps must be monotone")
        if self.terminal_timestamp is not None:
            terminal_ts = float(self.terminal_timestamp)
            if not isfinite(terminal_ts):
                raise ValueError("terminal_timestamp must be finite")
            if terminal_ts < self.timestamps[-1]:
                raise ValueError("terminal_timestamp cannot precede the final touchpoint")

    @property
    def collapsed_channels(self) -> tuple[str, ...]:
        """Return the channel path after consecutive self-loop collapsing."""
        return tuple(
            channel
            for index, channel in enumerate(self.channels)
            if index == 0 or channel != self.channels[index - 1]
        )


@dataclass(frozen=True)
class MarkovResult:
    """Removal-effect attribution and sparsity diagnostics for one Markov order."""

    order: int
    min_context_count: int
    baseline_conversion_probability: float
    removal_effects: pd.Series
    credit_shares: pd.Series
    backoff_transition_fraction: float
    backoff_path_fraction: float
    backoff_conversion_fraction: float
    backoff_path_count: int
    backoff_conversion_count: int
    path_count: int
    conversion_count: int

    def to_frame(self) -> pd.DataFrame:
        """Return channel-level removal effects and normalized credit shares."""
        return pd.DataFrame(
            {
                "channel": self.credit_shares.index,
                "removal_effect": self.removal_effects.reindex(
                    self.credit_shares.index
                ).to_numpy(),
                "credit_share": self.credit_shares.to_numpy(),
            }
        )


def heuristic_credit(
    journeys: Sequence[Journey],
    method: HeuristicMethod,
    half_life_days: float = 7.0,
) -> pd.Series:
    """Compute normalized channel credit shares on converting journeys only."""
    if method not in ("first_touch", "last_touch", "linear", "time_decay"):
        raise ValueError(f"Unsupported heuristic method: {method}")
    if method == "time_decay" and (not isfinite(half_life_days) or half_life_days <= 0):
        raise ValueError("half_life_days must be finite and positive")

    credit: Counter[str] = Counter()
    conversion_count = 0
    half_life_seconds = half_life_days * 86400.0

    for journey in journeys:
        if journey.terminal_state != "Conversion":
            continue
        conversion_count += 1

        if method == "first_touch":
            credit[journey.channels[0]] += 1.0
        elif method == "last_touch":
            credit[journey.channels[-1]] += 1.0
        elif method == "linear":
            per_touch_credit = 1.0 / len(journey.channels)
            for channel in journey.channels:
                credit[channel] += per_touch_credit
        else:
            if journey.terminal_timestamp is None:
                raise ValueError(
                    "time_decay requires terminal_timestamp for every conversion"
                )
            ages = np.asarray(journey.terminal_timestamp) - np.asarray(
                journey.timestamps, dtype=float
            )
            weights = np.power(2.0, -ages / half_life_seconds)
            weights /= weights.sum()
            for channel, weight in zip(journey.channels, weights):
                credit[channel] += float(weight)

    if conversion_count == 0:
        raise ValueError("At least one converting journey is required")
    total_credit = sum(credit.values())
    if not np.isfinite(total_credit) or total_credit <= 0:
        raise RuntimeError("Heuristic attribution produced invalid total credit")

    shares = pd.Series(
        {channel: credit[channel] / total_credit for channel in sorted(credit)},
        dtype="float64",
        name="credit_share",
    )
    if not np.isclose(shares.sum(), 1.0):
        raise RuntimeError("Heuristic credit shares do not sum to one")
    return shares


def markov_attribution(
    journeys: Sequence[Journey],
    order: Literal[1, 2] = 1,
    min_context_count: int = 50,
    collapse_consecutive: bool = True,
) -> MarkovResult:
    """Fit an absorbing Markov chain and normalize channel removal effects.

    For order two, a context's outgoing distribution backs off to the
    first-order distribution of its current channel when that context occurs
    fewer than ``min_context_count`` times.
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    if min_context_count < 1:
        raise ValueError("min_context_count must be at least 1")
    if not journeys:
        raise ValueError("At least one journey is required")

    path_count = len(journeys)
    conversion_count = sum(
        journey.terminal_state == "Conversion" for journey in journeys
    )
    if conversion_count == 0:
        raise ValueError("At least one converting journey is required")

    channels = sorted(
        {
            channel
            for journey in journeys
            for channel in (
                journey.collapsed_channels if collapse_consecutive else journey.channels
            )
        }
    )
    first_order_counts: dict[str, Counter[State]] = defaultdict(Counter)
    context_counts: dict[State, Counter[State]] = defaultdict(Counter)
    start_counts: Counter[State] = Counter()
    path_contexts: list[tuple[State, ...]] = []

    for journey in journeys:
        path = journey.collapsed_channels if collapse_consecutive else journey.channels
        terminal = _CONVERSION if journey.terminal_state == "Conversion" else _NULL

        for index, channel in enumerate(path):
            next_state = (
                _channel_state(path[index + 1])
                if index + 1 < len(path)
                else terminal
            )
            first_order_counts[channel][next_state] += 1

        if order == 1:
            start_counts[_channel_state(path[0])] += 1
            for index, channel in enumerate(path):
                source = _channel_state(channel)
                target = (
                    _channel_state(path[index + 1])
                    if index + 1 < len(path)
                    else terminal
                )
                context_counts[source][target] += 1
            path_contexts.append(())
            continue

        contexts = tuple(
            _context_state(
                _START_CHANNEL if index == 0 else path[index - 1],
                channel,
            )
            for index, channel in enumerate(path)
        )
        start_counts[contexts[0]] += 1
        for index, source in enumerate(contexts):
            target = contexts[index + 1] if index + 1 < len(contexts) else terminal
            context_counts[source][target] += 1
        path_contexts.append(contexts)

    (
        baseline_probability,
        effect_series,
        credit_shares,
        backoff_contexts,
        backoff_transition_fraction,
    ) = _fit_markov_counts(
        channels,
        order,
        start_counts,
        context_counts,
        first_order_counts,
        min_context_count,
    )

    backoff_path_count = 0
    backoff_conversion_count = 0
    if order == 2 and backoff_contexts:
        for journey, contexts in zip(journeys, path_contexts):
            if any(context in backoff_contexts for context in contexts):
                backoff_path_count += 1
                if journey.terminal_state == "Conversion":
                    backoff_conversion_count += 1

    return MarkovResult(
        order=order,
        min_context_count=min_context_count,
        baseline_conversion_probability=float(baseline_probability),
        removal_effects=effect_series,
        credit_shares=credit_shares,
        backoff_transition_fraction=backoff_transition_fraction,
        backoff_path_fraction=backoff_path_count / path_count,
        backoff_conversion_fraction=(
            backoff_conversion_count / conversion_count
        ),
        backoff_path_count=backoff_path_count,
        backoff_conversion_count=backoff_conversion_count,
        path_count=path_count,
        conversion_count=conversion_count,
    )


def _channel_state(channel: str) -> State:
    return ("CHANNEL", channel)


def _context_state(previous: str, current: str) -> State:
    return ("CONTEXT", previous, current)


def _transition_matrix(
    transient_states: list[State],
    transition_counts: dict[State, Counter[State]],
) -> dict[State, dict[State, float]]:
    matrix: dict[State, dict[State, float]] = {}
    for source in transient_states:
        counts = transition_counts[source]
        total = sum(counts.values())
        if total <= 0:
            raise RuntimeError(f"Markov state {source!r} has no outgoing transitions")
        matrix[source] = {
            target: count / total for target, count in counts.items()
        }
    return matrix


def _fit_markov_counts(
    channels: list[str],
    order: int,
    start_counts: Counter[State],
    context_counts: dict[State, Counter[State]],
    first_order_counts: dict[str, Counter[State]],
    min_context_count: int,
) -> tuple[float, pd.Series, pd.Series, set[State], float]:
    context_visits = {
        state: sum(counts.values()) for state, counts in context_counts.items()
    }
    backoff_contexts = {
        state
        for state, count in context_visits.items()
        if order == 2 and count < min_context_count
    }

    transition_counts: dict[State, Counter[State]] = defaultdict(Counter)
    transition_counts[_START] = start_counts.copy()
    for state, counts in context_counts.items():
        if order == 2 and state in backoff_contexts:
            transition_counts[state] = _second_order_backoff(
                str(state[2]), first_order_counts[str(state[2])]
            )
        else:
            transition_counts[state] = counts.copy()

    transient_states = [_START] + sorted(
        transition_counts.keys() - {_START}, key=repr
    )
    transition_matrix = _transition_matrix(transient_states, transition_counts)
    fundamental, conversion_probabilities = _fundamental_matrix(
        transition_matrix
    )
    state_index = {state: index for index, state in enumerate(transient_states)}
    conversion_from_state = fundamental @ conversion_probabilities
    baseline_probability = float(conversion_from_state[state_index[_START]])
    if not 0 < baseline_probability <= 1:
        raise RuntimeError(
            f"Invalid baseline conversion probability: {baseline_probability}"
        )

    effects: dict[str, float] = {}
    for channel in channels:
        channel_states = [
            state
            for state in transient_states
            if (
                state[0] == "CHANNEL" and state[1] == channel
                if order == 1
                else state[0] == "CONTEXT" and state[2] == channel
            )
        ]
        indices = [state_index[state] for state in channel_states]
        submatrix = fundamental[np.ix_(indices, indices)]
        expected_visits_from_start = fundamental[state_index[_START], indices]
        first_entry_probabilities = np.linalg.solve(
            submatrix.T, expected_visits_from_start
        )
        lost_conversion_probability = float(
            first_entry_probabilities @ conversion_from_state[indices]
        )
        effect = lost_conversion_probability / baseline_probability
        if effect < -1e-10:
            raise RuntimeError(
                f"Removing {channel!r} increased conversion probability "
                f"(effect={effect})"
            )
        effects[channel] = float(max(0.0, effect))

    effect_total = sum(effects.values())
    if not np.isfinite(effect_total) or effect_total <= 0:
        raise RuntimeError("Markov removal effects cannot be normalized")
    effect_series = pd.Series(
        {channel: effects[channel] for channel in channels},
        dtype="float64",
        name="removal_effect",
    )
    credit_shares = (effect_series / effect_total).rename("credit_share")
    if not np.isclose(credit_shares.sum(), 1.0):
        raise RuntimeError("Markov credit shares do not sum to one")

    total_visits = sum(context_visits.values())
    backed_off_visits = sum(context_visits[state] for state in backoff_contexts)
    transition_fraction = backed_off_visits / total_visits if total_visits else 0.0
    return (
        baseline_probability,
        effect_series,
        credit_shares,
        backoff_contexts,
        transition_fraction,
    )


def _second_order_backoff(
    current_channel: str,
    first_order_distribution: Counter[State],
) -> Counter[State]:
    backed_off: Counter[State] = Counter()
    for next_state, count in first_order_distribution.items():
        if next_state[0] == "CHANNEL":
            target = _context_state(current_channel, str(next_state[1]))
        else:
            target = next_state
        backed_off[target] += count
    return backed_off


def _fundamental_matrix(
    transition_matrix: dict[State, dict[State, float]],
) -> tuple[np.ndarray, np.ndarray]:
    transient_states = list(transition_matrix)
    state_index = {state: index for index, state in enumerate(transient_states)}
    q = np.zeros((len(transient_states), len(transient_states)), dtype=float)
    conversion_probabilities = np.zeros(len(transient_states), dtype=float)

    for source, outgoing in transition_matrix.items():
        source_index = state_index[source]
        for target, probability in outgoing.items():
            if target == _CONVERSION:
                conversion_probabilities[source_index] += probability
            elif target != _NULL:
                if target not in state_index:
                    raise RuntimeError(f"Transition targets unknown state {target!r}")
                q[source_index, state_index[target]] += probability

    try:
        fundamental = np.linalg.solve(
            np.eye(len(transient_states), dtype=float) - q,
            np.eye(len(transient_states), dtype=float),
        )
    except np.linalg.LinAlgError as error:
        raise RuntimeError("Markov chain does not have a solvable absorbing system") from error
    return fundamental, conversion_probabilities
