"""User-level bootstrap for heuristic and Markov attribution shares."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .models import (
    State,
    _CONVERSION,
    _NULL,
    _START,
    _channel_state,
    _context_state,
    _fit_markov_counts,
)

HEURISTIC_METHODS = ("first_touch", "last_touch", "linear", "time_decay")


@dataclass(frozen=True)
class UserSufficientStatistics:
    """Sparse per-user credits and transitions for repeated user resampling."""

    user_ids: np.ndarray
    channels: tuple[str, ...]
    heuristic_features: tuple[tuple[str, str], ...]
    heuristic_matrix: csr_matrix
    edge_features: tuple[tuple[int, str, str], ...]
    edge_matrix: csr_matrix


@dataclass(frozen=True)
class BootstrapOutput:
    """Point estimates and bootstrap distributions in tidy channel format."""

    point_shares: pd.DataFrame
    bootstrap_shares: pd.DataFrame
    summary: pd.DataFrame
    rank_differences: pd.DataFrame


def load_user_sufficient_statistics(
    db_path: Path | None = None,
    half_life_days: float = 7.0,
    *,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> UserSufficientStatistics:
    """Aggregate each user's heuristic credits and Markov transition counts in DuckDB."""
    if not np.isfinite(half_life_days) or half_life_days <= 0:
        raise ValueError("half_life_days must be finite and positive")
    if connection is None and db_path is None:
        raise ValueError("db_path is required when no DuckDB connection is supplied")

    owns_connection = connection is None
    con = (
        connection
        if connection is not None
        else duckdb.connect(str(db_path), read_only=True)
    )
    try:
        user_ids = con.execute(
            "SELECT DISTINCT uid FROM journeys ORDER BY uid"
        ).fetchnumpy()["uid"].astype(np.int64, copy=False)

        heuristic_rows = con.execute(
            """
            WITH converting_journeys AS (
                SELECT journey_id, uid, conversion_ts, first_touch_channel,
                       last_touch_channel, n_events_raw
                FROM journeys
                WHERE terminal_state = 'Conversion'
            ),
            raw_decay_weights AS (
                SELECT
                    e.journey_id,
                    e.uid,
                    e.channel_proxy,
                    POWER(
                        0.5,
                        CAST(j.conversion_ts - e.timestamp AS DOUBLE) / ?
                    ) AS raw_weight
                FROM journey_events e
                INNER JOIN converting_journeys j USING (journey_id, uid)
            ),
            normalized_decay_credits AS (
                SELECT
                    uid,
                    channel_proxy,
                    raw_weight / SUM(raw_weight) OVER (PARTITION BY journey_id) AS credit
                FROM raw_decay_weights
            ),
            all_credits AS (
                SELECT uid, 'first_touch' AS method, first_touch_channel AS channel,
                       1.0::DOUBLE AS credit
                FROM converting_journeys
                UNION ALL
                SELECT uid, 'last_touch', last_touch_channel, 1.0::DOUBLE
                FROM converting_journeys
                UNION ALL
                SELECT j.uid, 'linear', e.channel_proxy,
                       SUM(1.0 / j.n_events_raw)::DOUBLE
                FROM converting_journeys j
                INNER JOIN journey_events e USING (journey_id, uid)
                GROUP BY j.uid, e.channel_proxy
                UNION ALL
                SELECT uid, 'time_decay', channel_proxy, SUM(credit)::DOUBLE
                FROM normalized_decay_credits
                GROUP BY uid, channel_proxy
            )
            SELECT uid, method, channel, SUM(credit)::DOUBLE AS credit
            FROM all_credits
            GROUP BY uid, method, channel
            """,
            [half_life_days * 86400.0],
        ).fetch_df()

        edge_rows = con.execute(
            """
            WITH collapsed_touches AS (
                SELECT
                    j.uid,
                    j.journey_id,
                    j.terminal_state,
                    e.channel_proxy,
                    e.collapsed_seq,
                    LAG(e.channel_proxy) OVER (
                        PARTITION BY j.journey_id ORDER BY e.collapsed_seq
                    ) AS previous_channel,
                    LEAD(e.channel_proxy) OVER (
                        PARTITION BY j.journey_id ORDER BY e.collapsed_seq
                    ) AS next_channel,
                    ROW_NUMBER() OVER (
                        PARTITION BY j.journey_id ORDER BY e.collapsed_seq
                    ) AS touch_position
                FROM journeys j
                INNER JOIN journey_events e USING (journey_id, uid)
                WHERE e.is_collapsed_step = 1
            ),
            encoded_edges AS (
                SELECT
                    uid,
                    1 AS model_order,
                    'S' AS source_state,
                    'C|' || channel_proxy AS target_state
                FROM collapsed_touches
                WHERE touch_position = 1
                UNION ALL
                SELECT
                    uid,
                    1,
                    'C|' || channel_proxy,
                    CASE
                        WHEN next_channel IS NULL THEN 'T|' || terminal_state
                        ELSE 'C|' || next_channel
                    END
                FROM collapsed_touches
                UNION ALL
                SELECT
                    uid,
                    2,
                    'S',
                    'X|__START__|' || channel_proxy
                FROM collapsed_touches
                WHERE touch_position = 1
                UNION ALL
                SELECT
                    uid,
                    2,
                    'X|' || COALESCE(previous_channel, '__START__') || '|' || channel_proxy,
                    CASE
                        WHEN next_channel IS NULL THEN 'T|' || terminal_state
                        ELSE 'X|' || channel_proxy || '|' || next_channel
                    END
                FROM collapsed_touches
            )
            SELECT
                uid,
                model_order,
                source_state,
                target_state,
                COUNT(*)::DOUBLE AS transition_count
            FROM encoded_edges
            GROUP BY uid, model_order, source_state, target_state
            """
        ).fetch_df()
    finally:
        if owns_connection:
            con.close()

    channels = tuple(
        sorted(
            set(heuristic_rows["channel"].dropna().astype(str))
            | _channels_from_edges(edge_rows)
        )
    )
    heuristic_features = tuple(
        sorted(
            {
                (str(method), str(channel))
                for method, channel in zip(
                    heuristic_rows["method"], heuristic_rows["channel"]
                )
            }
        )
    )
    edge_features = tuple(
        sorted(
            {
                (int(order), str(source), str(target))
                for order, source, target in zip(
                    edge_rows["model_order"],
                    edge_rows["source_state"],
                    edge_rows["target_state"],
                )
            }
        )
    )
    heuristic_matrix = _sparse_matrix(
        user_ids,
        heuristic_rows["uid"].to_numpy(dtype=np.int64),
        [
            (str(method), str(channel))
            for method, channel in zip(
                heuristic_rows["method"], heuristic_rows["channel"]
            )
        ],
        heuristic_rows["credit"].to_numpy(dtype=np.float64),
        heuristic_features,
    )
    edge_matrix = _sparse_matrix(
        user_ids,
        edge_rows["uid"].to_numpy(dtype=np.int64),
        [
            (int(order), str(source), str(target))
            for order, source, target in zip(
                edge_rows["model_order"],
                edge_rows["source_state"],
                edge_rows["target_state"],
            )
        ],
        edge_rows["transition_count"].to_numpy(dtype=np.float64),
        edge_features,
    )
    return UserSufficientStatistics(
        user_ids=user_ids,
        channels=channels,
        heuristic_features=heuristic_features,
        heuristic_matrix=heuristic_matrix,
        edge_features=edge_features,
        edge_matrix=edge_matrix,
    )


def point_attribution(
    statistics: UserSufficientStatistics,
    min_context_count: int = 50,
) -> pd.DataFrame:
    """Compute full-sample shares at a chosen second-order backoff threshold."""
    heuristic_totals = np.asarray(statistics.heuristic_matrix.sum(axis=0)).ravel()
    edge_totals = np.asarray(statistics.edge_matrix.sum(axis=0)).ravel()
    shares = _shares_for_sample(
        heuristic_totals,
        statistics.heuristic_features,
        edge_totals,
        statistics.edge_features,
        statistics.channels,
        min_context_count,
    )
    return pd.DataFrame(
        [
            {"method": method, "channel": channel, "credit_share": value}
            for method, channel_shares in shares.items()
            for channel, value in channel_shares.items()
        ]
    )


def time_decay_sensitivity(
    db_path: Path,
    half_lives_days: Sequence[float] = (1.0, 3.0, 7.0, 14.0),
) -> pd.DataFrame:
    """Compute point credit shares for multiple decay half-lives in one SQL pass."""
    if not half_lives_days or any(
        not np.isfinite(value) or value <= 0 for value in half_lives_days
    ):
        raise ValueError("half_lives_days must contain finite positive values")
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        con.register(
            "half_life_values",
            pd.DataFrame({"half_life_days": list(half_lives_days)}),
        )
        return con.execute(
            """
            WITH raw_weights AS (
                SELECT
                    h.half_life_days,
                    j.journey_id,
                    e.channel_proxy,
                    POWER(
                        0.5,
                        CAST(j.conversion_ts - e.timestamp AS DOUBLE)
                            / (h.half_life_days * 86400.0)
                    ) AS raw_weight
                FROM half_life_values h
                CROSS JOIN journeys j
                INNER JOIN journey_events e USING (journey_id)
                WHERE j.terminal_state = 'Conversion'
            ),
            normalized_weights AS (
                SELECT
                    half_life_days,
                    channel_proxy,
                    raw_weight / SUM(raw_weight) OVER (
                        PARTITION BY half_life_days, journey_id
                    ) AS credit
                FROM raw_weights
            ),
            channel_credits AS (
                SELECT
                    half_life_days,
                    channel_proxy,
                    SUM(credit) AS credit
                FROM normalized_weights
                GROUP BY half_life_days, channel_proxy
            )
            SELECT
                half_life_days,
                channel_proxy AS channel,
                credit / SUM(credit) OVER (PARTITION BY half_life_days) AS credit_share
            FROM channel_credits
            ORDER BY half_life_days, channel_proxy
            """
        ).fetch_df()
    finally:
        con.close()


def bootstrap_attribution(
    statistics: UserSufficientStatistics,
    n_resamples: int,
    seed: int,
    min_context_count: int = 50,
) -> BootstrapOutput:
    """Bootstrap users with replacement and recompute all channel credit shares."""
    if n_resamples < 500:
        raise ValueError("At least 500 user-level bootstrap resamples are required")
    if min_context_count < 1:
        raise ValueError("min_context_count must be at least 1")
    if statistics.user_ids.size == 0:
        raise ValueError("No users are available for bootstrap resampling")

    rng = np.random.default_rng(seed)
    n_users = int(statistics.user_ids.size)
    all_channels = list(statistics.channels)
    heuristic_point = np.asarray(statistics.heuristic_matrix.sum(axis=0)).ravel()
    edge_point = np.asarray(statistics.edge_matrix.sum(axis=0)).ravel()

    point_shares = _shares_for_sample(
        heuristic_point,
        statistics.heuristic_features,
        edge_point,
        statistics.edge_features,
        all_channels,
        min_context_count,
    )
    point_records = [
        {"method": method, "channel": channel, "credit_share": float(share)}
        for method, shares in point_shares.items()
        for channel, share in shares.items()
    ]

    bootstrap_records: list[dict[str, object]] = []
    for replicate in range(n_resamples):
        sampled_users = rng.integers(0, n_users, size=n_users, dtype=np.int64)
        user_weights = np.bincount(sampled_users, minlength=n_users)
        heuristic_totals = np.asarray(
            user_weights @ statistics.heuristic_matrix
        ).ravel()
        edge_totals = np.asarray(user_weights @ statistics.edge_matrix).ravel()
        replicate_shares = _shares_for_sample(
            heuristic_totals,
            statistics.heuristic_features,
            edge_totals,
            statistics.edge_features,
            all_channels,
            min_context_count,
        )
        for method, shares in replicate_shares.items():
            bootstrap_records.extend(
                {
                    "replicate": replicate,
                    "method": method,
                    "channel": channel,
                    "credit_share": float(shares[channel]),
                }
                for channel in all_channels
            )

    point_df = pd.DataFrame(point_records)
    bootstrap_df = pd.DataFrame(bootstrap_records)
    summary_df, rank_df = summarize_bootstrap(point_df, bootstrap_df, all_channels)
    return BootstrapOutput(
        point_shares=point_df,
        bootstrap_shares=bootstrap_df,
        summary=summary_df,
        rank_differences=rank_df,
    )


def summarize_bootstrap(
    point_shares: pd.DataFrame,
    bootstrap_shares: pd.DataFrame,
    channels: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize share CIs and rank-difference CIs for each method and channel."""
    methods = sorted(point_shares["method"].unique())
    share_samples: dict[str, np.ndarray] = {}
    point_vectors: dict[str, np.ndarray] = {}
    for method in methods:
        point_values = (
            point_shares.loc[point_shares["method"] == method]
            .set_index("channel")["credit_share"]
            .reindex(channels, fill_value=0.0)
            .to_numpy(dtype=float)
        )
        sample_table = bootstrap_shares.loc[
            bootstrap_shares["method"] == method
        ].pivot(index="replicate", columns="channel", values="credit_share")
        samples = sample_table.reindex(columns=channels, fill_value=0.0).to_numpy()
        point_vectors[method] = point_values
        share_samples[method] = samples

    ranks_point = {method: _rank_vector(values, channels) for method, values in point_vectors.items()}
    ranks_sample = {
        method: np.vstack(
            [_rank_vector(row, channels) for row in samples]
        )
        for method, samples in share_samples.items()
    }

    last_point = ranks_point["last_touch"]
    last_samples = ranks_sample["last_touch"]
    summary_rows: list[dict[str, object]] = []
    rank_rows: list[dict[str, object]] = []
    for method in methods:
        shares = share_samples[method]
        rank_change_samples = last_samples - ranks_sample[method]
        rank_change_point = last_point - ranks_point[method]
        for index, channel in enumerate(channels):
            low, high = np.quantile(shares[:, index], [0.025, 0.975])
            share_shifts = shares[:, index] - share_samples["last_touch"][:, index]
            shift_low, shift_high = np.quantile(share_shifts, [0.025, 0.975])
            rank_low, rank_high = np.quantile(
                rank_change_samples[:, index], [0.025, 0.975]
            )
            share = point_vectors[method][index]
            last_share = point_vectors["last_touch"][index]
            summary_rows.append(
                {
                    "method": method,
                    "channel": channel,
                    "credit_share": share,
                    "credit_share_ci_low": low,
                    "credit_share_ci_high": high,
                    "share_shift_vs_last_touch": share - last_share,
                    "share_shift_ci_low": shift_low,
                    "share_shift_ci_high": shift_high,
                    "share_ratio_vs_last_touch": (
                        share / last_share if last_share > 0 else float("nan")
                    ),
                    "rank": int(ranks_point[method][index]),
                }
            )
            rank_rows.append(
                {
                    "method": method,
                    "channel": channel,
                    "rank_change_vs_last_touch": int(rank_change_point[index]),
                    "rank_change_ci_low": rank_low,
                    "rank_change_ci_high": rank_high,
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(rank_rows)


def illustrative_budget_scenario(
    last_touch_shares: Mapping[str, float],
    markov_shares: Mapping[str, float],
    reallocation_fraction: float = 0.10,
    assumed_effect_fractions: Sequence[float] = (1.0, 0.5, 0.25),
) -> pd.DataFrame:
    """Compare credit-index changes under explicitly illustrative assumptions."""
    if not 0 < reallocation_fraction <= 1:
        raise ValueError("reallocation_fraction must be in (0, 1]")
    if set(last_touch_shares) != set(markov_shares):
        raise ValueError("Last-touch and Markov shares must cover the same channels")
    if any(not 0 <= fraction <= 1 for fraction in assumed_effect_fractions):
        raise ValueError("Assumed effect fractions must be between 0 and 1")

    channels = sorted(last_touch_shares)
    overcredited = max(
        channels,
        key=lambda channel: last_touch_shares[channel] - markov_shares[channel],
    )
    undercredited = max(
        channels,
        key=lambda channel: markov_shares[channel] - last_touch_shares[channel],
    )
    markov_gap = markov_shares[undercredited] - markov_shares[overcredited]
    last_touch_gap = (
        last_touch_shares[undercredited] - last_touch_shares[overcredited]
    )
    last_touch_index_change = reallocation_fraction * last_touch_gap
    markov_index_change = reallocation_fraction * markov_gap
    markov_implied_correction = markov_index_change - last_touch_index_change
    return pd.DataFrame(
        [
            {
                "source_channel": overcredited,
                "destination_channel": undercredited,
                "reallocated_budget_fraction": reallocation_fraction,
                "assumed_true_effect_fraction": fraction,
                "last_touch_credit_index_change": last_touch_index_change,
                "markov_credit_index_change": markov_index_change,
                "markov_implied_correction": markov_implied_correction,
                "scenario_credit_index_change": (
                    last_touch_index_change + fraction * markov_implied_correction
                ),
                "label": "Illustrative attribution-credit index, not a forecast",
            }
            for fraction in assumed_effect_fractions
        ]
    )


def _shares_for_sample(
    heuristic_totals: np.ndarray,
    heuristic_features: Sequence[tuple[str, str]],
    edge_totals: np.ndarray,
    edge_features: Sequence[tuple[int, str, str]],
    all_channels: Sequence[str],
    min_context_count: int,
) -> dict[str, dict[str, float]]:
    heuristic_credit: dict[str, Counter[str]] = defaultdict(Counter)
    for total, (method, channel) in zip(heuristic_totals, heuristic_features):
        if total > 0:
            heuristic_credit[method][channel] += float(total)

    shares: dict[str, dict[str, float]] = {}
    for method in HEURISTIC_METHODS:
        totals = heuristic_credit[method]
        credit_total = sum(totals.values())
        if credit_total <= 0:
            raise RuntimeError(f"Bootstrap sample has no conversion credit for {method}")
        shares[method] = {
            channel: totals[channel] / credit_total for channel in all_channels
        }

    edge_counts: dict[int, dict[str, Counter[str]]] = {
        1: defaultdict(Counter),
        2: defaultdict(Counter),
    }
    active_channels: set[str] = set()
    for value, (order, source, target) in zip(edge_totals, edge_features):
        if value <= 0:
            continue
        edge_counts[order][source][target] += float(value)
        active_channels.update(_channel_labels(source))
        active_channels.update(_channel_labels(target))

    for order, method in ((1, "markov_1"), (2, "markov_2")):
        start_counts: Counter[State] = Counter()
        context_counts: dict[State, Counter[State]] = defaultdict(Counter)
        for source, targets in edge_counts[order].items():
            source_state = _decode_state(source)
            for target, count in targets.items():
                target_state = _decode_state(target)
                if source_state == _START:
                    start_counts[target_state] += count
                else:
                    context_counts[source_state][target_state] += count

        first_order_counts: dict[str, Counter[State]] = defaultdict(Counter)
        for state, targets in edge_counts[1].items():
            source_state = _decode_state(state)
            if source_state[0] == "CHANNEL":
                first_order_counts[str(source_state[1])] = Counter(
                    {
                        _decode_state(target): float(count)
                        for target, count in targets.items()
                    }
                )

        model_channels = sorted(active_channels)
        _, _, model_shares, _, _ = _fit_markov_counts(
            model_channels,
            order,
            start_counts,
            context_counts,
            first_order_counts,
            min_context_count,
        )
        shares[method] = {
            channel: float(model_shares.get(channel, 0.0)) for channel in all_channels
        }
    return shares


def _decode_state(value: str) -> State:
    if value == "S":
        return _START
    if value == "T|Conversion":
        return _CONVERSION
    if value == "T|Null":
        return _NULL
    if value.startswith("C|"):
        return _channel_state(value[2:])
    if value.startswith("X|"):
        _, previous, current = value.split("|", 2)
        return _context_state(previous, current)
    raise ValueError(f"Invalid encoded Markov state: {value}")


def _channel_labels(state: str) -> set[str]:
    if state.startswith("C|"):
        return {state[2:]}
    if state.startswith("X|"):
        return {state.rsplit("|", 1)[-1]}
    return set()


def _channels_from_edges(edge_rows: pd.DataFrame) -> set[str]:
    channels: set[str] = set()
    for state in edge_rows["source_state"].astype(str):
        channels.update(_channel_labels(state))
    for state in edge_rows["target_state"].astype(str):
        channels.update(_channel_labels(state))
    return channels


def _sparse_matrix(
    user_ids: np.ndarray,
    row_user_ids: np.ndarray,
    row_features: Sequence[tuple[object, ...]],
    values: np.ndarray,
    feature_columns: Sequence[tuple[object, ...]],
) -> csr_matrix:
    if not len(row_user_ids):
        return csr_matrix((len(user_ids), len(feature_columns)), dtype=np.float64)
    row_indices = np.searchsorted(user_ids, row_user_ids)
    if np.any(row_indices >= len(user_ids)) or not np.array_equal(
        user_ids[row_indices], row_user_ids
    ):
        raise RuntimeError("Contribution rows contain users absent from journeys")
    feature_index = {feature: index for index, feature in enumerate(feature_columns)}
    column_indices = np.fromiter(
        (feature_index[feature] for feature in row_features),
        dtype=np.int64,
        count=len(row_features),
    )
    return csr_matrix(
        (values, (row_indices, column_indices)),
        shape=(len(user_ids), len(feature_columns)),
        dtype=np.float64,
    )


def _rank_vector(shares: np.ndarray, channels: Sequence[str]) -> np.ndarray:
    ordered = sorted(
        range(len(channels)),
        key=lambda index: (-float(shares[index]), channels[index]),
    )
    ranks = np.empty(len(channels), dtype=np.int64)
    for rank, index in enumerate(ordered, start=1):
        ranks[index] = rank
    return ranks
