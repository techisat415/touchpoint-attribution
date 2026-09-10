# Multi-Touch Attribution: What Changes When Last-Touch Gets All the Credit?

## Business question and headline findings

Last-touch attribution assigns all observed conversion credit to the final click. How much does that choice change the distribution of credit across campaigns, and are the differences larger than user-level sampling uncertainty?

On the Criteo Attribution Modeling dataset, the largest first-order Markov versus last-touch campaign-share difference is **1.281 percentage points**. The first- and second-order Markov point estimates are much closer: their largest channel-share difference is **0.213 percentage points**. In the paired user-level bootstrap, the pointwise 95% interval for the first-/second-order difference excludes zero for 12 of 21 channel proxies. This is evidence of some order-specific differences, not evidence that the higher-order model is practically or causally better.

The primary analysis contains 1,594,636 eligible click journeys, of which 201,790 end in a conversion (12.65%). Nearly all collapsed paths have one channel: the median collapsed journey length is one. The evidence therefore does **not** support a “Markov beats last-click” story; it shows mostly modest redistribution, with uncertainty and sensitivity that should be read alongside the point estimates.

## Dataset decision

The sole attribution dataset is Criteo's Attribution Modeling for Bidding dataset, published for research and licensed CC-BY-NC-SA-4.0. It records anonymized users, timestamps, campaigns, clicks, conversion identifiers, and contextual fields. `campaign` is used as a campaign proxy, not asserted to be a known marketing channel. The analysis retains the 20 most frequent click campaigns individually and maps the rest to `OTHER_CAMPAIGN`, yielding 21 channel proxies.

The primary touchpoint is a click (`click = 1`), with a 14-day conversion window. Right-censored journeys are excluded symmetrically. Non-converting journeys terminate in `Null`; conversions with no qualifying click are reconciled but are not part of click-only attribution. The optional REES46 e-commerce dataset is not combined with this study.

## Pipeline and methods

The versioned SQL pipeline in [`sql/`](sql/) loads and cleans the raw TSV, deduplicates events, assigns touchpoints to non-overlapping conversion or null journeys, and applies censoring. SQL quality checks and reconciliation outputs are exported to [`results/`](results/).

The comparison includes first-touch, last-touch, linear, seven-day time-decay, and first- and second-order Markov attribution. Markov credit is calculated from channel removal effects in absorbing chains; the second-order model backs off sparse contexts to first-order transitions at a minimum count of 50. User-level bootstrap resampling keeps a user's journeys together and uses 500 replicates. The reported intervals are percentile 95% pointwise intervals, not simultaneous intervals across channels.

## Results and analysis artifacts

- **Attribution shares and uncertainty:** [`attribution_credit_shares.csv`](results/attribution_credit_shares.csv) and [`fig_attribution_credit_share.png`](results/fig_attribution_credit_share.png)
- **Rank changes:** [`attribution_rank_changes.csv`](results/attribution_rank_changes.csv) and [`fig_attribution_rank_change.png`](results/fig_attribution_rank_change.png)
- **Model-order divergence and backoff:** [`markov_order_divergence.csv`](results/markov_order_divergence.csv) and [`markov_backoff_diagnostics.csv`](results/markov_backoff_diagnostics.csv)
- **Sensitivity:** [`attribution_sensitivity_robustness.csv`](results/attribution_sensitivity_robustness.csv) and [`fig_attribution_sensitivity.png`](results/fig_attribution_sensitivity.png)

The first-order Markov versus last-touch maximum share gap is 1.281 percentage points in the primary 14-day setting, 1.349 pp with a seven-day window, 2.234 pp with a 30-day window and censored journeys included, and 1.994 pp with 14-day censored journeys included. No channel's gap changes sign across those window/censoring variants. These are point-estimate sensitivity checks. Changing time-decay half-life to one day flips one channel's relative gap sign; the tested three-, seven-, and fourteen-day half-lives do not. At the default second-order threshold of 50, backoff is used on 0.165% of paths and 0.207% of conversions.

The illustrative fixed-budget scenario is an attribution-credit index exercise, not a forecast of outcomes or return on spend. Its selected reallocation has a negative index change under both last-touch and Markov credit. The scenario and its assumptions are shown in the notebook rather than interpreted as evidence that moving budget would help or hurt.

## How to read these results

**Attribution credit** is a rule- or model-based allocation of observed conversion credit among the campaign proxies in the observed journeys. It describes how a method distributes credit within this dataset.

It does **not** say what would happen if a campaign were removed, what incremental sales a channel caused, or how much budget should be moved. Markov removal effects alter the observed transition graph; they do not supply a randomized counterfactual. The Criteo log also omits organic and competing channels and selects users and exposures through its own ad-serving and tracking process.

## Limitations

This is observational, selected exposure data with anonymized campaign identities. The primary analysis sees clicks rather than all display impressions, excludes right-censored journeys, and uses a 14-day lookback. First- and second-order Markov estimates assume stable transition patterns within the sample; sparse paths require backoff. Bootstrap intervals quantify user-resampling uncertainty, not dataset bias, model misspecification, or all possible sampling uncertainty. Most sensitivity analyses are point estimates. Budget scenarios assume stationarity, no unobserved confounding, and no saturation or diminishing returns; actual incrementality requires a randomized user- or geo-level holdout.

## Reproduce the analysis

Use Python 3.11. Install dependencies once, then run one command from the repository root:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHON=.venv/bin/python bash scripts/reproduce.sh
```

The reproduction script verifies or downloads the official dataset, rebuilds the DuckDB database and Phase 2 exports, executes all three notebooks top-to-bottom, regenerates the figures and analysis tables, and runs the test suite. The download is approximately 623 MiB; the DuckDB database and intermediate data require several gigabytes of free disk space. The attribution notebook uses seed `2026` for the 500 user-level bootstrap replicates.

## Project map

- [`docs/spec.md`](docs/spec.md) — study design, estimand terminology, and limitations
- [`docs/data_notes.md`](docs/data_notes.md) — source verification, schema, and local data accounting
- [`docs/attribution_validation.md`](docs/attribution_validation.md) — hand-computable model validation
- [`notebooks/01_sessionization_eda.ipynb`](notebooks/01_sessionization_eda.ipynb), [`notebooks/funnel.ipynb`](notebooks/funnel.ipynb), and [`notebooks/attribution.ipynb`](notebooks/attribution.ipynb) — executed analyses
- [`docs/blog_summary.md`](docs/blog_summary.md)
