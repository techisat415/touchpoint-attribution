# Data Notes & Dataset Decision Gate

## 1. Candidate Datasets & Verification

### Primary Candidate: Criteo Attribution Modeling for Bidding Dataset
Verified directly against the official Hugging Face repository (`criteo/criteo-attribution-dataset`, published by Criteo Research alongside Diemert et al., AdKDD 2017) and the raw file header of `criteo_attribution_dataset.tsv.gz`:

- **Official Sources & Download Status**:
  - Criteo AI Lab page: `https://ailab.criteo.com/criteo-attribution-modeling-bidding-dataset/` (note: the legacy link `http://go.criteo.net/criteo-research-attribution-dataset.zip` referenced on that page currently returns `HTTP 404 Not Found`).
  - Active official mirror: Hugging Face Datasets (`https://huggingface.co/datasets/criteo/criteo-attribution-dataset`), direct file URL `https://huggingface.co/datasets/criteo/criteo-attribution-dataset/resolve/main/criteo_attribution_dataset.tsv.gz`.
  - Companion files in repo: `README.md`, `Experiments.ipynb`.
- **Size & Scale** (per official `README.md` and Hugging Face file metadata):
  - Compressed archive (`criteo_attribution_dataset.tsv.gz`): `653,015,824` bytes (~623 MiB; SHA-256 `94ac7a465564349bc7ba008602211d5990a3c53cc133abc0aadef61ea2391a98`).
  - Uncompressed size: ~2.4 GB (per official `README.md`).
  - Reported volume in official `README.md`: ~16.5M impressions, ~45K conversions, ~700 campaigns over a 30-day sample of live Criteo display traffic. The local Phase 2 pipeline read 16,468,027 rows, found 5,947,563 clicked impression rows, and retained 1,594,636 eligible journeys after the 14-day click-only and censoring rules. These local analysis counts use the pipeline's journey and reconciliation definitions and are not interchangeable with the official dataset headline counts.
- **License**: `CC-BY-NC-SA-4.0` (Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International).
- **Verified Schema (22 tab-separated columns, verified from file header & official `README.md`)**:

| Column | Verified Example / Domain | Official Meaning (`README.md`) |
| :--- | :--- | :--- |
| `timestamp` | `0`, `2`, `3`, ... | Relative timestamp of the impression in seconds (starting at `0`, sorted chronologically). |
| `uid` | `20073966` | Anonymized unique user identifier. |
| `campaign` | `22589171` | Anonymized unique campaign identifier. |
| `conversion` | `0` or `1` | `1` if a conversion occurred within 30 days after this impression (regardless of whether this impression was last-click), `0` otherwise. |
| `conversion_timestamp` | `-1` or `1449193` | Timestamp of the conversion event, or `-1` if no conversion was observed. |
| `conversion_id` | `-1` or `3063962` | Unique identifier for each conversion event for timeline reconstruction, or `-1` if no conversion. |
| `attribution` | `0` or `1` | `1` if the conversion was attributed to Criteo by advertiser tracking, `0` otherwise. |
| `click` | `0` or `1` | `1` if the impression was clicked, `0` otherwise. |
| `click_pos` | `-1`, `0`, `1`, ... | Position of the click before a conversion (`0` = first click; `-1` when not on a clicked conversion path). |
| `click_nb` | `-1`, `1`, ..., `7` | Total number of clicks before a conversion (`-1` when not applicable). |
| `cost` | `1e-05`, `0.0001827...` | Transformed/scaled price paid by Criteo for the display (not literal currency). |
| `cpo` | `0.39079...` | Transformed/scaled cost-per-order value associated with an attributed conversion (populated on rows as a scaled value; not literal currency). |
| `time_since_last_click` | `-1`, `8879`, `423858` | Seconds elapsed since the user's last click (`-1` if none). |
| `cat1` – `cat9` | Integer IDs (9 columns) | Anonymized contextual categorical features associated with the display. |

*Note on official companion code*: `Experiments.ipynb` uses `['campaign', 'cat1'..'cat8']` as modeling features, whereas the raw TSV file contains `cat1` through `cat9` (`cat[1-9]`, matching the `README.md`).

### Secondary / Optional Candidate: REES46 eCommerce Behavior Dataset
- **Source**: Kaggle / Hugging Face (`mkechinov` / REES46 Marketing Platform).
- **Schema (9 columns)**: `event_time` (UTC), `event_type` (`view`, `cart`, `purchase`), `product_id`, `category_id`, `category_code`, `brand`, `price`, `user_id`, `user_session`.
- **Size**: Monthly CSV files (~2.5–4+ GB uncompressed per month; ~42.4M rows in `2019-Oct.csv`; ~285M events across months).
- **License**: Free for educational, research, and portfolio use with attribution to REES46.

---

## 2. Decision Gate: Primary Dataset & Touchpoint Definition

### Dataset Recommendation
**Select the Criteo Attribution Modeling dataset as the ONE primary dataset** for this project.

**Rationale**:
1. **True multi-touch marketing paths**: Criteo tracks repeated ad exposures (`campaign`, `click`, `timestamp`) per `uid` alongside explicit conversion links (`conversion_id`, `conversion_timestamp`), enabling journey reconstruction for both converters and non-converters.
2. **No marketing touchpoints in REES46**: REES46 captures on-site product funnel events (`view -> cart -> purchase`) without marketing channels, campaigns, or ad exposures, so it cannot answer multi-touch channel attribution questions.
3. **Strict separation**: If on-site `view -> cart -> purchase` funnel diagnostics from REES46 are desired later, they will live in a clearly separate, optional module and will **never** be merged with or presented as the same product/user funnel as Criteo.
4. **Native Criteo funnel option**: Criteo itself supports Phase 3 funnel and cohort diagnostics across `impression -> click -> conversion` (segmented by `campaign`, `cat1..cat9`, and `time_since_last_click` / `timestamp`), keeping the entire study cohesive on one dataset unless an optional REES46 module is explicitly requested.

### Touchpoint & Channel Proxy Decision
In the Criteo schema, `campaign` is the closest structural proxy for marketing channel/tactic, while `click` distinguishes active user engagement (`click = 1`) from passive ad exposure (`click = 0`).

1. **Channel Proxy (`channel_proxy`)**:
   - Raw `campaign` has roughly 700 distinct anonymized IDs according to the official dataset notes. Modeling all campaigns in a second-order Markov chain would create a sparse state space.
   - **Implemented mapping**: Retain the 20 highest-volume click campaigns individually and group the rest into `OTHER_CAMPAIGN`, for 21 channel proxies.
   - Note: `cat1`–`cat9` are undisclosed display/publisher context attributes rather than advertiser-controlled marketing levers, so they are used for cohort/funnel segmentation (Phase 3) rather than as primary attribution channels.
2. **Click vs. Impression Touchpoints**:
   - **Primary specification**: **Click touchpoints (`click = 1`)**. All-impression attribution is not included in this study.
   - **Why clicks as primary**:
     - Directly comparable to last-click (`last_click` in Criteo's `Experiments.ipynb` is defined over clicks via `click_pos == click_nb - 1`).
     - Avoids inflating path lengths and Markov self-loops with high-frequency unclicked retargeting impressions.
   - **Scope limitation**: Display advertising often has view-through paths (`conversion = 1` without clicks), and excluding `click = 0` omits upper-funnel display exposures. This study does not quantify the credit those impressions might receive.
3. **Conversion Definition (`conversion = 1` vs `attribution = 1`)**:
   - In Criteo, `conversion = 1` indicates any observed advertiser conversion within 30 days of the impression, while `attribution = 1` indicates the advertiser attributed that conversion to Criteo (typically via Criteo's own last-click rule).
   - **Proposed target**: Use `conversion = 1` (identified uniquely by `conversion_id != -1`) as the journey outcome so that attribution credit is not pre-filtered by the existing last-click `attribution` flag, and examine `attribution = 1` as a comparison/diagnostic check.

---

## 3. Completed Data Hygiene Checks
- The SQL pipeline read 16,468,027 rows; all passed domain validation and exact-row deduplication (no rows dropped at either step). It identified 5,947,563 qualifying click rows.
- The final primary cohort contains 1,594,636 journeys: 201,790 converting and 1,392,846 ending in `Null`. The journey-level conversion rate is 12.65%.
- The pipeline records 438,730 distinct conversion keys and 60,971 keys with no qualifying in-window touchpoint in its reconciliation output. These are counts under the implemented `(uid, conversion_id, conversion_timestamp)` grouping, not a replacement for the official dataset headline count.
- Journey construction assigns each touchpoint to at most one conversion lookback and checks ordering, terminal-state counts, row reconciliation, and duplicate events. The results and checks are exported in `results/pipeline_reconciliation.csv`, `results/cleaning_funnel.csv`, and `results/quality_checks.csv`.
