# Causal-Stress Benchmark: Design Specification

## 1. Motivation & Problem Framing

Product teams frequently evaluate new features using observational opt-in or soft-launch data before running—or when unable to run—a randomized controlled trial (RCT). Consider a B2B/prosumer SaaS platform rolling out a **Smart Workflow Assistant**:

- **Self-selection (Confounding):** Highly engaged users with longer tenure and paid plans discover and opt into the feature ($W_i = 1$) much more frequently than casual users ($W_i = 0$).
- **Unobserved Drivers:** Latent user traits $U_i$ (e.g., intrinsic motivation or off-platform workflow urgency) drive both feature adoption and baseline outcomes.
- **Positivity Violations (Poor Overlap):** Certain cohorts (e.g., enterprise power users vs. brand-new free-tier mobile users) adopt at rates near $1$ or $0$, leaving sparse counterfactual support.
- **Heterogeneous Effects:** Heavy users experience substantial productivity gains, whereas light or novice users see zero benefit—or negative effects from UI friction.

Rather than showcasing a winning method, this benchmark takes an **adversarial stress-testing** approach: we construct a configurable data-generating process (DGP) with known ground truth and systematically break unconfoundedness, overlap, and functional-form assumptions to document **when, why, and how standard estimators fail**.

---

## 2. Causal Estimands & Target Alignment

For user $i \in \{1, \dots, N\}$, let $X_i \in \mathbb{R}^p$ denote observed pre-treatment covariates, $U_i \in \mathbb{R}$ an unobserved confounder (controllable via an oracle switch), $W_i \in \{0, 1\}$ binary treatment, and $Y_i(w) = \mu_w(X_i, U_i) + \varepsilon_{i,w}$ the potential outcomes. Observed outcomes follow $Y_i = W_i Y_i(1) + (1 - W_i) Y_i(0)$.

The noiseless individual treatment effect is $\tau_i = \mu_1(X_i, U_i) - \mu_0(X_i, U_i)$, and the CATE is $\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$.

Because estimators and weighting schemes target different populations under heterogeneity, we distinguish **three population estimands** in the oracle:

1. **Population & Sample ATE (PATE / SATE):**
   $$\tau_{\text{PATE}} = \mathbb{E}[\mu_1(X, U) - \mu_0(X, U)], \qquad \tau_{\text{SATE}} = \frac{1}{N}\sum_{i=1}^N \tau_i.$$
   *(Estimated using a $1{,}000{,}000$-user Monte Carlo oracle draw per DGP configuration for $\tau_{\text{PATE}}$. Asymptotic CIs target $\tau_{\text{PATE}}$; we check empirical coverage against **both** $\tau_{\text{PATE}}$ and $\tau_{\text{SATE}}$.)*
2. **Average Treatment Effect for the Overlap Population (ATO):**
   $$\tau_{\text{ATO}} = \frac{\mathbb{E}[e(X, U)(1 - e(X, U))\,\tau(X, U)]}{\mathbb{E}[e(X, U)(1 - e(X, U))]},$$
   targeted by **Overlap Weighting**.
3. **Trimmed-Population ATE ($\tau_{\text{trim}}$):**
   $$\tau_{\text{trim}} = \mathbb{E}[\tau(X, U) \mid e(X, U) \in [\delta, 1 - \delta]], \quad \delta = 0.05,$$
   targeted by **Propensity Trimming** (dropping units outside $[\delta, 1-\delta]$). By contrast, **Propensity Clipping** (winsorizing $\hat{e}(X_i)$ to $[\delta, 1-\delta]$ without dropping units) retains $\tau_{\text{ATE}}$ as its target estimand, trading bias in extreme-propensity tails for lower variance.

> **Evaluation Rule:** For Overlap Weighting and Trimmed IPW, we report **both** (a) *estimation bias* against their own target estimands ($\tau_{\text{ATO}}$ and $\tau_{\text{trim}}$) and (b) *estimand divergence* against $\tau_{\text{PATE}}$, and never conflate clipping with trimming in conclusions.

---

## 3. Core Study Questions

1. **Unobserved Confounding Sensitivity:** How rapidly does bias grow across estimators as hidden confounding increases, and does revealing $U$ restore nominal unbiasedness and coverage?
2. **Overlap Collapse & Weighting Trade-offs:** At what propensity severity do Horvitz-Thompson and Hájek IPW experience variance explosion and effective sample size (ESS) collapse? How much variance do clipping, trimming, overlap weighting, and AIPW recover—and how large is the resulting estimand shift vs. bias trade-off?
3. **Compounding Failures (Confounding $\times$ Overlap):** How badly do hidden confounding and severe positivity violations interact when they occur simultaneously?
4. **Heterogeneity Recovery & Policy Value:** Across linear, threshold, and non-linear interaction CATE surfaces, which CATE estimators achieve the lowest PEHE, best calibration, and highest noiseless policy value?
5. **Uncertainty Quantification Validity:** Under which regimes do principled asymptotic CIs (influence-function / forest variance) fail to achieve 95% nominal coverage?

---

## 4. Data-Generating Process (DGP) Knobs

The simulator generates $N$ users (default $N = 100{,}000$) with realistic, correlated covariates (`tenure`, `prior_engagement`, `device`, `region`, `plan_type`) plus latent $U \sim \mathcal{N}(0, 1)$.

| Knob | Parameter | Levels / Range | Purpose |
| :--- | :--- | :--- | :--- |
| **Confounding strength** | $\gamma_U$ | `0.0` (none), `0.25`, `0.5`, `1.0`, `1.5` | Controls $U$'s weight in both propensity logit and outcome baseline $\mu_0$. |
| **Oracle visibility** | `reveal_U` | `False` (default), `True` | Toggles whether $U$ is hidden from or exposed to estimators. |
| **Overlap severity** | `overlap` | `good` ($\approx [0.15, 0.85]$), `moderate` ($\approx [0.03, 0.97]$), `severe` ($\approx [0.001, 0.999]$) | Scales propensity logit slope $\alpha_{\text{overlap}}$ to induce near-positivity violations. |
| **Heterogeneity shape** | `het_shape` | `constant`, `linear`, `threshold`, `interaction` | Distinct CATE functional forms (heterogeneous shapes cross $0$ so targeting is non-trivial). |
| **Noise level** | $\sigma_Y$ | `0.5` (low), `1.0` (medium), `2.5` (high) | Controls outcome noise $\varepsilon \sim \mathcal{N}(0, \sigma_Y^2)$ and signal-to-noise ratio. |
| **Sample size** | $N$ | `2,000`, `10,000`, `100,000` | Finite-sample behavior vs. large-$N$ asymptotics. |

*(Every random draw takes an explicit seed; an oracle table isolates $\tau_i$, $\mu_0$, $\mu_1$, $Y_i(0)$, $Y_i(1)$, true $e(X_i, U_i)$, and $U_i$ from estimators.)*

---

## 5. Estimators, Nuisance Calibration & CI Provenance

All estimators share a common interface (`fit`, `predict_cate`, `estimate_ate`), 5-fold cross-fitting, and an identical LightGBM hyperparameter budget. To avoid conflating **nuisance miscalibration** with **true DGP overlap violations**, propensity models use **cross-fitted Platt/isotonic calibration** inside each fold, and every run logs estimated vs. oracle bound-hit rates ($\hat{e}(X_i) \notin [0.05, 0.95]$ vs. $e_i \notin [0.05, 0.95]$).

| Estimator | Target | CATE Capability | Principled CI Method |
| :--- | :--- | :--- | :--- |
| **Naive Diff-in-Means** | ATE | Constant ($\hat{\tau} \cdot \mathbf{1}$) | Welch two-sample SE |
| **IPW — Horvitz-Thompson** | ATE | Constant ($\hat{\tau} \cdot \mathbf{1}$) | Analytic influence-function SE |
| **IPW — Hájek (primary)** | ATE | Constant ($\hat{\tau} \cdot \mathbf{1}$) | Linearized M-estimation sandwich SE |
| **IPW — Clipped ($[0.05, 0.95]$)** | ATE (approx.) | Constant ($\hat{\tau} \cdot \mathbf{1}$) | Linearized Hájek sandwich SE |
| **IPW — Trimmed ($[0.05, 0.95]$)** | $\tau_{\text{trim}}$ | Constant ($\hat{\tau} \cdot \mathbf{1}$) | Subpopulation Hájek sandwich SE |
| **Overlap Weighting** | $\tau_{\text{ATO}}$ | Constant ($\hat{\tau} \cdot \mathbf{1}$) | Linearized overlap-weight sandwich SE |
| **AIPW (Doubly Robust)** | ATE | Constant ($\hat{\tau} \cdot \mathbf{1}$) | Cross-fitted EIF variance SE |
| **Regression Adjustment** | ATE / CATE | $\hat{\mu}_1(X) - \hat{\mu}_0(X)$ | *None (ML plug-in; excluded from coverage)* |
| **X-Learner (LightGBM)** | ATE / CATE | Cross-fitted X-learner | *None (no valid analytic CI; excluded from coverage)* |
| **Causal Forest (`CausalForestDML`)** | ATE / CATE | Honest GRF CATE | Doubly robust / honest forest SE (`econml`) |

*(ATE-only methods act strictly as "ignore heterogeneity" baselines in PEHE and yield degenerate treat-all/treat-none policies; they are evaluated separately from CATE-capable estimators.)*

---

## 6. Deliberate Experiment Grid & Tiered Seed Budget

Baseline configuration: `reveal_U=False`, $\gamma_U = 0.0$, `overlap="good"`, `het_shape="interaction"`, $\sigma_Y = 1.0$, $N = 10{,}000$.

- **Slice 0 — Sanity Check (1 config):** `het_shape="constant"`, $\gamma_U = 0.0$, `overlap="good"`, $\sigma_Y = 0.5$. *(ATE/coverage check only; $c=0$ policy is trivial here and excluded from policy conclusions.)*
- **Slice 1 — Confounding Sweep (6 configs):** $\gamma_U \in \{0.0, 0.25, 0.5, 1.0, 1.5\}$ (`reveal_U=False`) + 1 oracle check ($\gamma_U = 1.0$, `reveal_U=True`).
- **Slice 2 — Overlap Severity Sweep (3 configs):** `overlap` $\in \{\text{good}, \text{moderate}, \text{severe}\}$ at $\gamma_U = 0.0$.
- **Slice 3 — Confounding $\times$ Overlap Interactions (2 configs):** $\gamma_U = 1.0$ paired with `overlap` $\in \{\text{moderate}, \text{severe}\}$ (`reveal_U=False`).
- **Slice 4 — Shifted DGP / Heterogeneity Shapes (4 configs):** `het_shape` $\in \{\text{linear}, \text{threshold}, \text{interaction}\}$ at `overlap="good"`, plus `het_shape="threshold"` at `overlap="moderate"`.
- **Slice 5 — Noise & Sample Size Scaling (4 configs):** $\sigma_Y \in \{0.5, 2.5\}$ at $N=10{,}000$, and $N \in \{2{,}000, 100{,}000\}$ at baseline.

**Tiered Seed Budget (for reliable CI coverage):**
At $S=50$ seeds, Monte Carlo SE on 95% coverage is $\pm 3.1$ pp (too noisy to distinguish $90\%$ from $95\%$). We therefore use:
- **Tier 1 ($S = 300$ seeds, MC SE $\approx 1.3$ pp):** All fast estimators (Naive, Regression Adjustment, IPW variants, Overlap Weighting, AIPW) across all $N \le 10{,}000$ configurations.
- **Tier 2 ($S = 50$ seeds):** `X-Learner` and `CausalForestDML` on $N \le 10{,}000$ configurations.
- **Tier 3 ($S = 10\text{–}20$ seeds, calibrated after a 1-seed timing benchmark):** The $N = 100{,}000$ scaling cell (explicitly labeled as lower-seed scaling validation).

---

## 7. Evaluation Metrics

1. **ATE Bias & RMSE:** Reported against each estimator's own target estimand ($\tau_{\text{PATE}}$, $\tau_{\text{ATO}}$, or $\tau_{\text{trim}}$) and, separately, as divergence from $\tau_{\text{PATE}}$.
2. **PEHE:** $\sqrt{\frac{1}{N}\sum_{i=1}^N (\hat{\tau}(X_i) - \tau_i)^2}$, comparing CATE estimators against the constant-effect baseline.
3. **95% CI Coverage & Mean Width:** Empirical fraction of seeds where $\tau_{\text{PATE}}$ (and separately $\tau_{\text{SATE}}$) lies inside $[\hat{\text{CI}}_{\text{low}}, \hat{\text{CI}}_{\text{high}}]$, reported **only** for estimators with principled analytical CIs.
4. **Noiseless Policy Value ($c = 0$):** Evaluated on noiseless oracle expected outcomes to avoid irreducible outcome-noise variance:
   $$V(\hat{\pi}) = \frac{1}{N}\sum_{i=1}^N \left[\hat{\pi}(X_i)(\mu_1(X_i, U_i) - c) + (1 - \hat{\pi}(X_i))\mu_0(X_i, U_i)\right], \quad \hat{\pi}(X_i) = \mathbf{1}\{\hat{\tau}(X_i) > c\},$$
   reported as incremental gain $\Delta V(\hat{\pi}) = V(\hat{\pi}) - V(0)$ alongside Treat-All and Oracle Optimal $\pi^*$.
5. **Effective Sample Size (ESS):** Kish's $\text{ESS} = \text{ESS}_1 + \text{ESS}_0$, $\text{ESS}_w = (\sum_{W_i=w} \tilde{w}_i)^2 / \sum_{W_i=w} \tilde{w}_i^2$, plus propensity bound-hit diagnostics.
6. **Dual-View CATE Decile Calibration:** (a) Binned on **predicted** $\hat{\tau}(X_i)$ (operational targeting value, noting regression-to-the-mean effects) and (b) binned on **true** $\tau_i$ (unbiased functional recovery across the true effect spectrum).
