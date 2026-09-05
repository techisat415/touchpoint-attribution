# Attribution Model Validation

## Synthetic Example

The unit tests use five hand-computable journeys:

- Two `A -> Conversion` journeys
- One `B -> Conversion` journey
- One `A -> B -> Conversion` journey
- One `A -> Null` journey

For the first-order chain, `Start` transitions to `A` with probability `4/5` and to `B` with probability `1/5`. From `A`, observed transitions are `Conversion` with probability `2/4`, `B` with probability `1/4`, and `Null` with probability `1/4`. From `B`, every observed transition ends in `Conversion`.

The baseline conversion probability is therefore `0.8`. Rerouting arrivals at `A` to `Null` leaves conversion probability `0.2`, giving an `A` removal effect of `0.75`. Rerouting arrivals at `B` to `Null` leaves conversion probability `0.4`, giving a `B` removal effect of `0.50`. Normalizing those effects yields attribution credit shares of `0.60` for `A` and `0.40` for `B`.

The same tests check first-touch, last-touch, linear, and one-day-half-life time-decay allocations. For a path with `A` at day 0, `B` at day 1, and conversion at day 2, the decay weights are `0.25` and `0.50`, which normalize to credit shares of `1/3` and `2/3`.

## Second-Order Backoff Check

With a minimum context count of 2, the toy example uses first-order backoff on the one-observation contexts `(__START__, B)` and `(A, B)`. Two of five paths use backoff, including two of four conversion paths. The implementation reports these path and conversion fractions as diagnostics alongside the transition fraction.

## Scope

These are synthetic correctness checks, not findings from the Criteo dataset. The model tests verify absorbing-chain conversion probabilities, channel removal, share normalization, heuristic allocations, and sparse-context backoff. Removal effects describe the fitted path structure and are not causal estimates.
