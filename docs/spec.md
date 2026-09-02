# Causal-Stress Benchmark: Design Specification

## 1. Motivation & Problem Framing

Product teams frequently evaluate new features using observational opt-in or soft-launch data before running—or when unable to run—a clean randomized controlled trial (RCT). Consider a B2B/prosumer SaaS platform rolling out a new **Smart Workflow Assistant**:

- **Self-selection (Confounding):** Highly engaged users with longer tenure and paid plans are substantially more likely to discover and opt into the new feature ($W_i = 1$) than casual users ($W_i = 0$).
- **Unobserved Drivers:** Latent user traits $U_i$ (e.g., intrinsic motivation, off-platform workflow complexity, or urgency) drive both feature adoption and downstream productivity outcomes.
- **Positivity Violations (Poor Overlap):** Certain cohorts (e.g., enterprise power users vs. brand-new free-tier mobile users) opt in at rates near $1$ or near $0$, leaving sparse counterfactual support.
- **Heterogeneous Effects:** Heavy users may see large positive productivity gains, whereas light or novice users may experience zero benefit—or even a negative effect due to UI learning friction.

Standard causal inference tutorials often demonstrate estimators on clean synthetic data where assumptions hold. This benchmark takes an **adversarial stress-testing** approach: we construct a configurable data-generating process (DGP) with known ground-truth potential outcomes and systematically break unconfoundedness, overlap, and functional-form assumptions to document **when and how standard estimators fail**.

---

## 2. Causal Estimands

For user $i \in \{1, \dots, N\}$, let $X_i \in \mathbb{R}^p$ denote observed pre-treatment covariates, $U_i \in \mathbb{R}$ an unobserved confounder (controllable via an oracle switch), $W_i \in \{0, 1\}$ binary feature adoption, and $(Y_i(0), Y_i(1))$ the potential outcomes under control and treatment. Observed outcomes follow consistency: $Y_i = W_i Y_i(1) + (1 - W_i) Y_i(0)$, where $Y_i(w) = \mu_w(X_i, U_i) + \varepsilon_{i,w}$.

We define the systematic individual treatment effect (oracle ITE) as:
$$\tau_i = \mu_1(X_i, U_i) - \mu_0(X_i, U_i)$$

1. **Average Treatment Effect (ATE):**
   $$\tau_{\text{ATE}} = \mathbb{E}[Y(1) - Y(0)], \quad \text{evaluated against the sample ground truth } \tau_{\text{SATE}} = \frac{1}{N}\sum_{i=1}^N \tau_i.$$
   *(Note: Estimators such as overlap weighting target the **ATO**—the Average Treatment Effect for the Overlap population—which diverges from $\tau_{\text{ATE}}$ when treatment effects are heterogeneous. Quantifying this estimand-shift trade-off is an explicit goal of the study.)*

2. **Conditional Average Treatment Effect (CATE):**
   $$\tau(x) = \mathbb{E}[Y(1) - Y(0) \mid X = x]$$
   Used for personalized targeting and evaluated against $\tau_i$ across the covariate space.

---

## 3. Core Study Questions

1. **Unobserved Confounding Sensitivity:** How fast does ATE bias grow across unconfoundedness-based estimators as unobserved confounding strength increases, and how closely does revealing $U$ restore unbiasedness?
2. **Overlap Collapse & Weighting Trade-offs:** At what propensity severity does standard IPW suffer variance explosion and effective sample size (ESS) collapse? How much variance do trimming, clipping, overlap weighting, and AIPW recover—and what bias do they introduce under effect heterogeneity?
3. **Heterogeneity Recovery & Policy Value:** Across distinct CATE functional shapes (linear, threshold, non-linear interaction), which estimators best recover $\tau(x)$ (lowest PEHE, calibrated deciles) and yield the highest targeting policy value?
4. **Uncertainty Quantification Failure Modes:** Under which combinations of hidden confounding, poor overlap, and regularization bias do nominal 95% confidence intervals fail to achieve 95% empirical coverage?

---

## 4. Data-Generating Process (DGP) Knobs

The simulator generates $N$ users (default $N = 100{,}000$) with realistic, correlated pre-treatment covariates (`tenure`, `prior_engagement`, `device`, `region`, `plan_type`) plus latent $U \sim \mathcal{N}(0, 1)$.

| Knob | Parameter | Levels / Range | Purpose |
| :--- | :--- | :--- | :--- |
| **Confounding strength** | $\gamma_U$ | `0.0` (none), `0.25`, `0.5`, `1.0`, `1.5` | Controls $U$'s weight in both propensity logit and outcome baseline $\mu_0$. |
| **Oracle visibility** | `reveal_U` | `False` (default), `True` | Toggles whether $U$ is hidden from or included in $X$ for estimators. |
| **Overlap severity** | `overlap` | `good` ($\approx [0.15, 0.85]$), `moderate` ($\approx [0.03, 0.97]$), `severe` ($\approx [0.001, 0.999]$) | Scales propensity logit slope $\alpha_{\text{overlap}}$ to induce near-positivity violations. |
| **Heterogeneity shape** | `het_shape` | `constant`, `linear`, `threshold`, `interaction` | Tests estimator robustness across distinct CATE functional forms (including negative/zero sub-segments). |
| **Noise level** | $\sigma_Y$ | `0.5` (low), `1.0` (medium), `2.5` (high) | Controls idiosyncratic outcome noise $\varepsilon \sim \mathcal{N}(0, \sigma_Y^2)$ and signal-to-noise ratio. |
| **Sample size** | $N$ | `2,000`, `10,000`, `100,000` | Evaluates finite-sample bias/variance vs. large-sample behavior. |

*(Every random draw accepts an explicit integer seed; an oracle table stores $\tau_i$, $Y_i(0)$, $Y_i(1)$, true $e(X_i, U_i)$, and $U_i$ strictly isolated from estimators.)*

---

## 5. Estimators & Shared Fairness Protocol

All estimators implement a common interface (`fit`, `predict_cate`, `estimate_ate`) using identical $K$-fold cross-fitting ($K=5$) and a fixed, equal nuisance hyperparameter budget (LightGBM with standardized settings, no per-method hand-tuning):

1. **Naive Difference in Means** (unadjusted baseline)
2. **Regression Adjustment** (cross-fitted outcome models $\hat{\mu}_0(X), \hat{\mu}_1(X)$)
3. **IPW** (Horvitz-Thompson / Hájek stabilized; variants: **untrimmed**, **trimmed** at $[0.05, 0.95]$, **clipped** at $[0.05, 0.95]$)
4. **Overlap Weighting** (Li et al. propensity weights $w_1 = 1-\hat{e}(X)$, $w_0 = \hat{e}(X)$)
5. **AIPW** (Cross-fitted Doubly Robust estimator)
6. **Meta-Learner** (Cross-fitted X-learner with LightGBM base learners)
7. **Causal Forest** (`econml.dml.CausalForestDML` with cross-fitted nuisance models)

---

## 6. Deliberate Experiment Grid

Rather than a full Cartesian product, we run a **structured baseline + one-factor-at-a-time slices** (16 configurations $\times$ 50 seeds = 800 runs, with a dedicated large-$N$ slice):

- **Baseline Configuration:** `reveal_U=False`, $\gamma_U = 0.0$, `overlap="good"`, `het_shape="interaction"`, $\sigma_Y = 1.0$, $N = 10{,}000$.
- **Slice 0 — Easy Sanity Check (1 config):** `het_shape="constant"`, $\gamma_U = 0.0$, `overlap="good"`, $\sigma_Y = 0.5$, $N = 10{,}000$.
- **Slice 1 — Confounding Sweep (5 configs):** $\gamma_U \in \{0.0, 0.25, 0.5, 1.0, 1.5\}$ with `reveal_U=False`, plus **1 oracle reference** ($\gamma_U = 1.0$, `reveal_U=True`).
- **Slice 2 — Overlap Severity Sweep (3 configs):** `overlap` $\in \{\text{good}, \text{moderate}, \text{severe}\}$ at $\gamma_U = 0.0$, `het_shape="interaction"`.
- **Slice 3 — Shifted DGP / Heterogeneity Shapes (4 configs):** `het_shape` $\in \{\text{linear}, \text{threshold}, \text{interaction}\}$ at `overlap="good"` and `het_shape="threshold"` at `overlap="moderate"`.
- **Slice 4 — Noise & Sample Size Scaling (4 configs):** $\sigma_Y \in \{0.5, 2.5\}$ at $N=10{,}000$, and $N \in \{2{,}000, 100{,}000\}$ at baseline parameters.

*(Duplicate baseline cells across slices are deduplicated during execution; all aggregated metrics report mean and 95% empirical intervals across seeds.)*

---

## 7. Evaluation Metrics

1. **ATE Bias & RMSE:**
   $$\text{Bias} = \frac{1}{S}\sum_{s=1}^S \left(\hat{\tau}_{\text{ATE}}^{(s)} - \tau_{\text{SATE}}^{(s)}\right), \qquad \text{RMSE} = \sqrt{\frac{1}{S}\sum_{s=1}^S \left(\hat{\tau}_{\text{ATE}}^{(s)} - \tau_{\text{SATE}}^{(s)}\right)^2}$$
2. **PEHE (Precision in Estimation of Heterogeneous Effect):**
   $$\text{PEHE} = \sqrt{\frac{1}{N}\sum_{i=1}^N \left(\hat{\tau}(X_i) - \tau_i\right)^2}$$
3. **95% CI Coverage & Mean Width:**
   $$\text{Coverage} = \frac{1}{S}\sum_{s=1}^S \mathbf{1}\!\left\{\tau_{\text{SATE}}^{(s)} \in \left[\hat{\text{CI}}_{\text{low}}^{(s)}, \hat{\text{CI}}_{\text{high}}^{(s)}\right]\right\}$$
4. **Policy Value (with deployment cost $c = 0$ by default):**
   For learned rule $\hat{\pi}(X_i) = \mathbf{1}\{\hat{\tau}(X_i) > c\}$,
   $$V(\hat{\pi}) = \frac{1}{N}\sum_{i=1}^N \left[\hat{\pi}(X_i)\,(Y_i(1) - c) + (1 - \hat{\pi}(X_i))\,Y_i(0)\right],$$
   benchmarked against **Treat-None** ($V(0)$), **Treat-All** ($V(1)$), and **Oracle Optimal** ($V(\pi^*)$) via policy gain $\Delta V(\hat{\pi}) = V(\hat{\pi}) - V(0)$.
5. **Effective Sample Size (ESS, for weighting methods):**
   $$\text{ESS} = \text{ESS}_1 + \text{ESS}_0, \qquad \text{ESS}_w = \frac{\left(\sum_{i: W_i = w} \tilde{w}_i\right)^2}{\sum_{i: W_i = w} \tilde{w}_i^2}, \qquad \text{ESS Ratio} = \frac{\text{ESS}}{N}.$$
6. **CATE Decile Calibration (Diagnostic):** Mean predicted $\hat{\tau}(X_i)$ vs. mean true $\tau_i$ binned across deciles of $\hat{\tau}(X_i)$.
