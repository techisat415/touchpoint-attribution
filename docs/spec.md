# Multi-Touch Attribution Study — Design Specification

## 1. Business Question
Last-click (last-touch) attribution assigns 100% of conversion credit to the final observed touchpoint before conversion. In multi-touch display journeys, this rule systematically favors late-funnel or high-frequency retargeting campaigns over earlier prospecting campaigns—or conversely, if most converting journeys are single-touch, heuristics and probabilistic models may largely agree.

**Core question**: *How much attribution credit does last-click reallocate relative to first-touch, linear, time-decay, and first-/second-order Markov chain models on the Criteo Attribution Modeling dataset, and how uncertain are those differences under user-level resampling and structural sensitivity checks?*

*(Terminology note: throughout this study, model outputs are reported strictly as **attribution credit**, never as causal lift or incremental impact.)*

---

## 2. Journey Definition
- **Unit of Sequence**: Ordered sequence of qualifying touchpoints per user (`uid`), sorted by `timestamp` ascending (with deterministic tie-breaking).
- **Touchpoint State & Consecutive Deduplication**:
  - Primary channel proxy is `campaign` mapped to the top-$K$ campaigns by volume (`[K TBD in Phase 2]`) plus `OTHER_CAMPAIGN`, evaluated primarily on click events (`click = 1`), with an all-impression (`click in {0, 1}`) sensitivity variant.
  - **Consecutive self-loops**: In the primary Markov pipeline, consecutive identical campaigns are collapsed (`A -> A -> B` becomes `A -> B`) so transition probabilities measure cross-campaign movement rather than repeat-click loops. Full uncollapsed timestamps and counts are preserved for heuristic attribution (Linear and Time-Decay), and uncollapsed Markov sequences are tested as a Phase 5 sensitivity check.
- **Converting Journeys (Non-Overlapping Boundaries)**:
  - A user (`uid`) can have multiple distinct conversions (`conversion_id != -1`) over the 30-day window. To prevent double-counting early touchpoints across overlapping lookback windows, converting journeys are bounded strictly by the preceding conversion:
    $$\max\!\big(t^{(k)} - W,\ t^{(k-1)}\big) < \text{timestamp} \le t^{(k)} \quad (\text{and } \ge t^{(1)} - W \text{ for } k = 1)$$
    where $t^{(k)}$ is the `conversion_timestamp` of conversion $k$ (with deterministic `conversion_id` tie-breaking if two conversions share a timestamp). Each sequence terminates in the absorbing state **`Conversion`**.
- **Zero-Touch & `attribution == 0` Conversions**:
  - Rows with `conversion = 1` and `attribution = 0` that *do* have $\ge 1$ qualifying click inside the window are **retained** so attribution is not pre-filtered by Criteo's legacy last-click flag.
  - Journeys must contain **$\ge 1$ qualifying touchpoint** inside the window to enter attribution modeling. Conversions with zero qualifying clicks in the window (e.g., view-through-only conversions under the click-only spec) are logged explicitly in the Phase 2 SQL reconciliation funnel and excluded from click-only attribution (preventing empty-path `NaN` division in Last-Touch/Linear baselines), while appearing in the all-impression sensitivity run.
- **Non-Converting Journeys (`Null` State)**: Touchpoint sequences with no conversion within window $W$ (including post-conversion events that do not lead to a subsequent conversion) terminate in the absorbing state **`Null`**. Including non-converting paths is required so Markov transition probabilities reflect observed conversion vs. drop-off rates.

---

## 3. Conversion Window & Censoring Policy
- **Default Conversion Window ($W = 14$ days / `1,209,600` seconds)**:
  - *Justification*: The Criteo dataset covers a 30-day sample (`T_max` $\approx$ 30 days). A 14-day lookback captures multi-session display consideration cycles without stretching back to stale impressions, while leaving sufficient uncensored follow-up inside a 30-day dataset.
  - *Sensitivity*: All pipeline and attribution outputs will be re-run under **$W \in \{7\text{ days}, 14\text{ days}, 30\text{ days}\}$** to measure which channel shares and rank conclusions are robust vs. window-sensitive.
- **Right-Censoring (End-of-Window Handling)**:
  - Because Criteo stops logging new impressions/clicks at $T_{\max}$ (~30.9 days) while following conversions up to 30 days post-impression, journeys whose final touchpoint falls in `(T_max - W, T_max]` lack a complete post-touch impression observation window. Crucially, dropping only tail `Null` journeys while retaining tail `Conversion` journeys would asymmetrically inflate conversion rates.
  - *Primary rule*: Apply right-censoring **symmetrically**—exclude both `Conversion` and `Null` journeys whose `last_touch_ts > T_max - W` when `exclude_censored = true` (leaving a clean, uncensored cohort), and test `exclude_censored = false` (using Criteo's full 30-day post-impression conversion follow-up, also required for $W = 30\text{d}$) in Phase 5 sensitivity.
- **Left-Censoring**: Events prior to `timestamp = 0` are unobserved (confirmed by `time_since_last_click >= 0` on early rows); early journeys may therefore have truncated prefixes.

---

## 4. Models & Comparison Metrics

### Attribution Methods Compared
1. **Heuristics**: Last-Touch, First-Touch, Linear (uniform split across path touchpoints), and Time-Decay (exponential decay with default half-life `7` days; sensitivity across `1, 3, 7, 14` days), computed on full uncollapsed touchpoint timestamps/counts.
2. **First-Order Markov Chain (Exact Fundamental Matrix Solver)**:
   - Absorbing states `Conversion` and `Null`, with transient states `Start` and the $K+1$ channel states.
   - Solved analytically via the absorbing Markov fundamental matrix rather than Monte Carlo random walks:
     $$N = (I - Q)^{-1}, \qquad B = N R$$
     where $Q$ is the transient-to-transient transition matrix and $R$ is the transient-to-absorbing matrix (`Conversion`, `Null`), evaluated via exact linear-system solve (`numpy.linalg.solve`).
   - Channel removal effect for channel $c$ zeros column $c$ of $Q$ (rerouting all incoming transition mass into $c$ to `Null`), recomputes baseline conversion probability from `Start` ($B_{-c}[\text{Start}, \text{Conversion}]$), and normalizes $1 - P_{-c}(\text{Conv}) / P_{\text{base}}(\text{Conv})$ across channels.
3. **Second-Order Markov Chain (With Explicit Sparsity Backoff)**:
   - Transient states encode `Start`, initial states `(__START__, c_1)`, and context pairs `(prev_campaign, curr_campaign)`.
   - Context pairs with observation count below threshold $m_{\min}$ back off to the 1st-order transition distribution of `curr_campaign`; the implementation default is `m_min = 50`, and Phase 5 tests threshold sensitivity. The fraction of transitions, paths, and conversions using backoff is reported explicitly.
   - **Campaign removal**: Removing campaign $c$ zeros all columns of $Q$ where `curr_campaign == c` (covering `(__START__, c)` and every `(prev, c)` context), routing all incoming transitions to $c$ into `Null` before solving $(I - Q_{-c})^{-1} R$.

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
