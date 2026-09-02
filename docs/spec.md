# Multi-Touch Attribution Study — Design Specification

## 1. Business Question
Last-click (last-touch) attribution assigns 100% of conversion credit to the final observed touchpoint before conversion. In multi-touch display journeys, this rule systematically favors late-funnel or high-frequency retargeting campaigns over earlier prospecting campaigns—or conversely, if most converting journeys are single-touch, heuristics and probabilistic models may largely agree.

**Core question**: *How much attribution credit does last-click reallocate relative to first-touch, linear, time-decay, and first-/second-order Markov chain models on the Criteo Attribution Modeling dataset, and how uncertain are those differences under user-level resampling and structural sensitivity checks?*

*(Terminology note: throughout this study, model outputs are reported strictly as **attribution credit**, never as causal lift or incremental impact.)*

---

## 2. Journey Definition
- **Unit of Sequence**: Ordered sequence of qualifying touchpoints per user (`uid`), sorted by `timestamp` ascending (with deterministic tie-breaking on event attributes).
- **Touchpoint State**: Primary channel proxy is `campaign` mapped to the top-$K$ campaigns by volume (`[K TBD in Phase 2]`) plus `OTHER_CAMPAIGN`, evaluated primarily on click events (`click = 1`), with an all-impression (`click in {0, 1}`) sensitivity variant.
- **Converting Journeys**: For each distinct `conversion_id != -1`, the journey consists of all qualifying user touchpoints occurring strictly before or at `conversion_timestamp` and within the lookback conversion window $W$:
  $$\text{conversion\_timestamp} - W \le \text{timestamp} \le \text{conversion\_timestamp}$$
  The sequence terminates in the absorbing state **`Conversion`**. Touchpoints occurring after `conversion_timestamp` belong to subsequent journeys if further events occur.
- **Non-Converting Journeys (`Null` State)**: Users (or post-conversion event sequences) with no conversion within window $W$ are segmented into non-converting journeys ending in the absorbing state **`Null`**. Including non-converting paths is required so Markov transition probabilities $P(\text{Conversion} \mid \text{state})$ and $P(\text{Null} \mid \text{state})$ reflect observed conversion rates across paths. (Inactivity gap segmentation for multi-week non-converters will be evaluated in Phase 2 against the 30-day window.)

---

## 3. Conversion Window & Censoring Policy
- **Default Conversion Window ($W = 14$ days / `1,209,600` seconds)**:
  - *Justification*: The Criteo dataset covers a 30-day sample (`T_max` $\approx$ 30 days). A 14-day lookback captures multi-session display consideration cycles without stretching back to stale impressions, while leaving sufficient uncensored follow-up inside a 30-day dataset.
  - *Sensitivity*: All pipeline and attribution outputs will be re-run under **$W \in \{7\text{ days}, 14\text{ days}, 30\text{ days}\}$** to measure which channel shares and rank conclusions are robust vs. window-sensitive.
- **Right-Censoring (End-of-Window Handling)**:
  - Non-converting touchpoints occurring near the end of the dataset (`timestamp > T_max - W`) have an incomplete $W$-day observation horizon—they might have converted after $T_{\max}$. Labeling them `Null` would downward-bias late-window conversion probabilities.
  - *Primary rule*: Exclude right-censored non-converting journeys whose final/index touchpoint falls inside `(T_max - W, T_max]`, ensuring every included journey has a full $W$-day follow-up window (or for $W = 30$ days, document the inherent horizon limit).
  - *Sensitivity*: Compare against retaining censored tail journeys as `Null` in Phase 5.
- **Left-Censoring**: Events prior to `timestamp = 0` are unobserved (confirmed by `time_since_last_click >= 0` on early rows); early journeys may therefore have truncated prefixes.

---

## 4. Models & Comparison Metrics

### Attribution Methods Compared
1. **Heuristics**: Last-Touch, First-Touch, Linear (uniform split across path touchpoints), and Time-Decay (exponential decay with default half-life `7` days; sensitivity across `1, 3, 7, 14` days).
2. **First-Order Markov Chain**: Absorbing states `Conversion` and `Null`; channel credit computed via **removal effect** (reroute all incoming transitions to channel $c$ into `Null`, recompute absorption probability into `Conversion`, and normalize removal effects across channels so shares sum to 1).
3. **Second-Order Markov Chain**: States encode `(prev_channel, curr_channel)` pairs with explicit sparsity backoff—context pairs below a minimum observation threshold $m_{\min}$ back off to first-order transitions (`[m_min default and backoff fraction TBD in Phase 4/5]`).

### Up-Front Comparison Metrics
| Metric | Definition | Uncertainty / Comparison |
| :--- | :--- | :--- |
| **Credit Share ($s_{m,c}$)** | Fraction of total conversion credit assigned to channel $c$ under method $m$ ($\sum_c s_{m,c} = 1$). | 95% CI from **user-level** bootstrap ($B \ge 500$ resamples of `uid`). |
| **Share Shift vs. Last-Touch ($\Delta s_{m,c}$)** | $s_{m,c} - s_{\text{Last-Touch}, c}$ (percentage points) and relative ratio $s_{m,c} / s_{\text{Last-Touch}, c}$. | Bootstrap 95% CI on $\Delta s_{m,c}$. |
| **Rank & Rank Change ($\Delta r_{m,c}$)** | $\text{rank}_{\text{Last-Touch}}(c) - \text{rank}_m(c)$ (positive = higher priority than Last-Touch). | Bootstrap 95% CI on rank difference $\Delta r_{m,c}$. |
| **Order Divergence ($s_{\text{M2},c} - s_{\text{M1},c}$)** | Difference between 2nd-order and 1st-order Markov credit share. | Assessed directly against bootstrap CI width (signal vs. noise). |

---

## 5. Explicit Limitations
1. **Selection Bias & Unobserved Channels**: The dataset contains only impressions/clicks observed through Criteo's RTB bidder (`uid` matched to Criteo cookies). Organic search, direct visits, email, social, and competing ad networks are unobserved—except indirectly when `conversion = 1` and `attribution = 0`.
2. **Non-Causality (Removal Effects $\ne$ Causal Lift)**: Markov removal effects measure **correlational path structure** in observed journeys, not causal incrementality. High-intent users are disproportionately targeted by late-stage retargeting campaigns; removing a retargeting state in a transition matrix does not estimate what would happen in a randomized holdout experiment.
3. **Stationarity & No Saturation**: Markov transition probabilities assume time-stationary user behavior across the 30-day window and constant marginal effectiveness under budget reallocation (ignoring diminishing returns, frequency caps, and auction dynamics).
4. **Anonymization & Transformed Financials**: `campaign` and `cat1`–`cat9` are hashed IDs without channel semantics, and `cost`/`cpo` are scaled/transformed values rather than actual currency.
