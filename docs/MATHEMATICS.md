# Mathematical Foundations & Theoretical Attribution — MetaAudit v4.0.0

This document provides the complete mathematical specification of MetaAudit's estimators, confidence intervals, certification tests, missing-data bounds, and efficiency diagnostics, together with strict attribution to established statistical and machine learning literature.

> **Attribution Principle:** MetaAudit is an **empirical evaluation study and reproducible auditing framework**. All core estimators, variance bounds, sequential betting martingales, and sample-size limits belong to published prior work (cited inline below). We explicitly separate published theory, exact algebraic consequences, empirical verification, and project-specific diagnostic findings.
>
> **v4.0.1 Documentation Erratum:** Preserves immutable `v4.0.0` code and empirical tables while correcting the Dorner et al. arXiv identifier to **`arXiv:2410.13341`** (ICLR 2025 Oral), replacing the erroneous nonnegativity claim on the calibration remainder with the exact signed identity $\Delta_{\mathrm{cal}} = \mathbb{E}[R(1-R) - (Y-R)^2] = \mathbb{E}[(R-m(R))(1-2R)] \in [-1, +1/8]$, and resolving the Section 1 vs. Section 6.2 notation collision on $b$.

---

## 1. Problem Formulation: Systematic LLM Judge Bias

Consider a fixed evaluation corpus $`\mathcal{U} = \{1, \dots, N\}`$ of model outputs. Each item $`i \in \mathcal{U}`$ has:

- An unobserved reference binary defect indicator $`Y_i \in \{0, 1\}`$ (e.g., human consensus helpfulness $`\le 1`$, or mathematically/programmatically incorrect solution), defining the **finite-population estimand** (defect rate):

```math
\theta_N = \frac{1}{N}\sum_{i=1}^{N} Y_i.
```

- A cheap, full-population LLM judge proxy score $`f_i \in [0, 1]`$ observed for all $`i \in \mathcal{U}`$, with population mean $`\bar{f}_N = \frac{1}{N}\sum_{i=1}^N f_i`$.

A **judge-only estimator** reports $`\hat{\theta}_{\text{judge}} = \bar{f}_N`$. Its estimation error is $`\bar{f}_N - \theta_N = \text{Bias}(f)`$, so **increasing evaluation sample size $`N`$ alone does not eliminate persistent systematic judge bias**. On HelpSteer2 ($`N = 21{,}362`$), `gpt-4o-mini` yields $`\bar{f}_N = 0.0918`$ against $`\theta_N = 0.1750`$ (`-8.3 pp` systematic bias, `0%` judge-only 90% CI coverage).

---

## 2. Classical Reference-Only vs. Finite-Population PPI++

Let $`S \subset \mathcal{U}`$ be a simple random sample without replacement (SRS-WOR) of size $`n \ll N`$ for which reference labels $`\{Y_i\}_{i \in S}`$ are audited.

### 2.1 Classical Reference-Only Estimator

```math
\hat{\theta}_{\text{classical}} = \bar{y}_S = \frac{1}{n}\sum_{i \in S} Y_i, \qquad \widehat{\mathrm{Var}}_{\text{SRS-WOR}}(\bar{y}_S) = \left(1 - \frac{n}{N}\right)\frac{s^2_{y, S}}{n}.
```

This estimator is exact finite-population design-unbiased for $`\theta_N`$ regardless of judge quality, but ignores all information in $`\{f_i\}_{i=1}^N`$.

### 2.2 Finite-Population PPI++ (Difference / Generalized Regression Estimator)

**Attribution:** Survey difference/GREG estimation (Cochran 1977; Särndal, Swensson, & Wretman 1992); Prediction-Powered Inference and power-tuned PPI++ (Angelopoulos et al., *Science* 2023; *ICML* 2024).

For any tuning weight $`\lambda \in \mathbb{R}`$, define the finite-population PPI++ estimator:

```math
\hat{\theta}_{\lambda} = \bar{y}_S + \lambda\big(\bar{f}_N - \bar{f}_S\big) = \lambda \bar{f}_N + \frac{1}{n}\sum_{i \in S}\big(Y_i - \lambda f_i\big).
```

Because $`\mathbb{E}_S[\bar{f}_S] = \bar{f}_N`$ identically under SRS-WOR, $`\hat{\theta}_{\lambda}`$ is **exact finite-population design-unbiased for any fixed (pre-specified or sample-independent) $`\lambda`$** and any arbitrary (even biased or adversarially corrupted) judge $`f`$.

**Fixed $`\lambda`$ vs. Estimated Weight $`\hat{\lambda}`$ (Important Distinction):**
When $`\hat{\lambda}`$ is estimated from the same audit sample $`S`$ (standard plug-in PPI++), $`\hat{\lambda}`$ is random and correlated with $`\bar{f}_S`$, so $`\hat{\theta}_{\hat{\lambda}}`$ is **not** strictly exact unbiased in finite samples; rather, it carries an $`O(1/n)`$ finite-sample plug-in bias and is **asymptotically unbiased (consistent)** as $`n`$ grows (Cochran 1977; Angelopoulos et al. 2024). Exact finite-sample design-unbiasedness can be preserved when needed via sample splitting or cross-fitting (`xPPI`).

**Variance Decomposition & Optimal Weighting:**

```math
\mathrm{Var}_{\text{SRS-WOR}}(\hat{\theta}_{\lambda}) = \left(1 - \frac{n}{N}\right)\frac{1}{n}\Big(\sigma_Y^2 + \lambda^2 \sigma_f^2 - 2\lambda\,\mathrm{Cov}(Y, f)\Big).
```

Minimizing with respect to $`\lambda`$ yields the oracle weight and minimized variance:

```math
\lambda^* = \frac{\mathrm{Cov}(Y, f)}{\mathrm{Var}(f)}, \qquad \mathrm{Var}(\hat{\theta}_{\lambda^*}) = \left(1 - \frac{n}{N}\right)\frac{\sigma_Y^2 (1 - \rho^2)}{n}, \qquad \rho = \mathrm{Corr}(Y, f).
```

In practice, MetaAudit plugs in the clipped sample estimate $`\hat{\lambda} = \mathrm{clip}(\widehat{\mathrm{Cov}}_S(Y, f)/\widehat{\mathrm{Var}}_S(f),\, 0,\, \lambda_{\max})`$ (falling back to $`\hat{\lambda} = 0`$ if $`\widehat{\mathrm{Var}}_S(f) = 0`$) and computes the SRS-WOR residual variance:

```math
\widehat{\mathrm{Var}}_{\text{SRS-WOR}}(\hat{\theta}_{\hat{\lambda}}) = \left(1 - \frac{n}{N}\right)\frac{s^2_{y - \hat{\lambda} f, S}}{n}.
```

### 2.3 Finite-Population vs. Superpopulation Formulations

- **Finite-population (default in MetaAudit):** Targets $`\theta_N`$ of a fixed evaluation corpus; $`\bar{f}_N`$ is known with zero sampling error, and the sampling variance carries the finite-population correction $`(1 - n/N)`$.
- **Superpopulation (Angelopoulos et al. 2024):** Targets $`\theta = \mathbb{E}[Y]`$ for an infinite data-generating distribution; when $`N`$ is finite, $`\bar{f}_N`$ itself has variance $`\lambda^2 \sigma_f^2 / N`$, giving:

```math
\mathrm{Var}_{\text{superpop}}(\hat{\theta}_{\lambda}) = \frac{\mathrm{Var}(Y - \lambda f)}{n} + \frac{\lambda^2 \mathrm{Var}(f)}{N}.
```

---

## 3. Cluster-Aware Inference & Effective Sample Size (`DEFF`)

Real LLM benchmarks exhibit strong hierarchical clustering:

- **HelpSteer2:** $`21{,}362`$ responses paired across $`10{,}680`$ prompts ($`\mathrm{ICC} \approx 0.14\text{--}0.25`$).
- **MT-Bench:** $`2{,}575`$ matched pairwise comparisons across $`G = 80`$ unique questions.
- **Strategy B:** $`26{,}994`$ judgments across $`4{,}499`$ solutions on $`1{,}500`$ unique problems ($`18`$ generator-by-judge observations per problem).

### 3.1 Cluster-Adjusted Hájek / Horvitz–Thompson PPI++

When $`m`$ primary sampling units (clusters $`c \in \mathcal{C}`$, e.g., prompts of size $`M_c`$) are sampled without replacement from $`C`$ total clusters, let $`D_i = Y_i - \hat{\lambda} f_i`$ and define cluster totals $`T_c = \sum_{i \in c} (D_i - \bar{D}_S)`$. The Taylor-linearized Hájek SRS-WOR variance estimator is:

```math
\widehat{\mathrm{Var}}_{\text{cluster}}(\hat{\theta}_{\hat{\lambda}}) = \left(1 - \frac{m}{C}\right)\frac{1}{m\,\bar{M}^2}\cdot\frac{1}{m - 1}\sum_{c \in S_{\mathcal{C}}} T_c^2.
```

On HelpSteer2 prompt-cluster audits, naive item SE undercovers (`84.9%–88.1%` at 90% nominal), whereas cluster-adjusted Hájek PPI++ restores **`89.6%–91.0%`** coverage.

### 3.2 Design Effect (`DEFF`) & Effective Sample Size

Under equal-size clusters of size $`k`$ with intra-cluster correlation $`\mathrm{ICC}`$, the Kish design effect and effective sample size are:

```math
\mathrm{DEFF} = 1 + (k - 1)\,\mathrm{ICC}, \qquad n_{\text{eff}} = \frac{N_{\text{nominal}}}{\mathrm{DEFF}}.
```

In Strategy B, the $`26{,}994`$ judgments across $`1{,}500`$ problems yield $`\mathrm{DEFF} = 6.77 \implies n_{\text{eff}} = 3{,}989`$ (and $`4{,}499`$ solutions yield $`\mathrm{DEFF} = 2.05 \implies n_{\text{eff}} = 2{,}200`$). Cell-level regressions across shared judges and `(domain × generator)` populations use **Cameron–Gelbach–Miller (2011) two-way cluster-robust covariance**:

```math
\widehat{V}_{\text{2-way}} = \widehat{V}_{\text{judge}} + \widehat{V}_{\text{dom}\times\text{gen}} - \widehat{V}_{\text{HC1}}
```

(with PSD eigenvalue floor where required), widening SEs up to `2.15×` on `dorner_regression`.

---

## 4. Cross-Fitted Multi-Judge Ensembles (`xPPI`)

**Attribution:** Cross-Prediction-Powered Inference (Zrnic & Candès, *ICML* 2024).

Given a feature vector $`X_i \in \mathbb{R}^d`$ combining multiple judge scores, prompt/length covariates, and missingness indicators $`M_i = \mathbb{1}[\text{unparsed}_i]`$, partition the audit sample $`S`$ into $`K`$ cluster-grouped folds $`S_1, \dots, S_K`$. Fit an ensemble predictor $`\hat{g}^{(-k)}`$ on $`S \setminus S_k`$ (e.g., ridge/logistic regression), and compute:

```math
\hat{\theta}_{\text{xPPI}} = \frac{1}{K}\sum_{k=1}^K \left(\frac{1}{N}\sum_{j=1}^N \hat{g}^{(-k)}(X_j)\right) + \frac{1}{n}\sum_{k=1}^K\sum_{i \in S_k}\big(Y_i - \hat{g}^{(-k)}(X_i)\big),
```

with optional power-tuning $`\hat{\lambda}`$ applied to out-of-fold predictions. Cluster-grouped cross-fitting prevents train/test leakage when items share prompts or problems.

---

## 5. One-Sided Lot Certification, Edgeworth Skewness & Anytime-Valid Betting

### 5.1 One-Sided Certification: Exact Randomized Hypergeometric vs. Empirically Size-Matched PPI++

To certify $`H_0: \theta_N \ge \tau`$ vs. $`H_1: \theta_N < \tau`$ at significance level $`\alpha`$, reject $`H_0`$ (approve the dataset) when the upper one-sided confidence bound lies below $`\tau`$:

```math
U_{1-\alpha}(\hat{\theta}_{\hat{\lambda}}) < \tau.
```

Because finite-sample binary residuals $`D_i = Y_i - \hat{\lambda} f_i`$ are positively skewed for rare defects, normal quantiles $`z_{1-\alpha}`$ exhibit Type-I error inflation (`12.04%` on HelpSteer2; up to `17.4%` on Strategy B Math at nominal `10%`). Two distinct standards must not be conflated:

- **Exact finite-sample randomized hypergeometric test:** Provides a mathematical, **exact finite-sample** Type-I error guarantee $`\le \alpha`$ for SRS-WOR binary counts without distributional approximations.
- **Empirically size-matched PPI++ comparison:** To evaluate power on equal footing against the exact hypergeometric benchmark, MetaAudit calibrates PPI++'s critical cutoff empirically across Monte Carlo replications so observed Type-I error matches `5%` or `10%`. This empirical matching isolates genuine variance-reduction power gains (`+40.3 pp` Math, `+3.2 pp` HelpSteer2 at `5%`), but **simulation-based empirical calibration is not a universal exact finite-sample guarantee** for arbitrary unseen populations. For strict finite-sample guarantees without skewness assumptions, use the WoR betting martingale in Section 5.3.

### 5.2 Exact SRS-WOR Edgeworth Skewness Expansion & Breakdown Regime

**Attribution:** Babu & Singh (1985); Hall (1992, *The Bootstrap and Edgeworth Expansion*).

Under SRS-WOR with sampling fraction $`p_f = n/N`$ and sample residual skewness $`\hat{\gamma}_D`$, the 1-term Studentized SRS-WOR Edgeworth upper critical value is:

```math
z_{\text{EC}} = z_{1-\alpha} + \hat{\gamma}_D \cdot \frac{(2 - p_f) z_{1-\alpha}^2 + (1 - 2 p_f)}{6\sqrt{n}\sqrt{1 - p_f}}.
```

- **Moderate-skewness regime (HelpSteer2):** Reduces 5-seed false accepts from `12.04%` to `10.52%` (`95% CI [9.38%, 11.78%]`).
- **Extreme-skewness breakdown (Task 3 finding):** On high-correlation Math, sparse judge–checker disagreements push median residual skewness to $`g = 6.83`$ (upper tail $`> 10`$), violating the 1-term asymptotic expansion and collapsing `ppi_pp_ec` power to `36.5%` at $`\alpha_{\text{cal}} = 0.005`$. Exact/empirical calibration or betting martingales are required in this regime.

### 5.3 Anytime-Valid Sequential Certification via WoR Betting Martingales

**Attribution:** Waudby-Smith & Ramdas (*JRSS-B* 2024).

Sequentially draw items without replacement at steps $`t = 1, 2, \dots, n_{\max}`$. Using only past observations $`\mathcal{F}_{t-1}`$, compute predictable power-tuning $`\lambda_t \in \mathcal{F}_{t-1}`$ and form the remaining-pool-centered variable:

```math
W_t = Y_t - \lambda_t\big(F_t - \bar{F}_{\mathcal{R}_t}\big), \qquad \bar{F}_{\mathcal{R}_t} = \frac{\sum_{j=1}^N F_j - \sum_{s < t} F_s}{N - t + 1}.
```

Under $`H_0: \theta_N = m_0`$, the conditional mean of $`W_t`$ given $`\mathcal{F}_{t-1}`$ is $`\mu_{0,t} = \frac{N m_0 - \sum_{s < t} Y_s}{N - t + 1}`$. Updating a predictable bet $`\eta_t \in \mathcal{F}_{t-1}`$ yields a nonnegative test supermartingale:

```math
M_t(m_0) = \prod_{s=1}^t \Big(1 + \eta_s\big(W_s - \mu_{0,s}\big)\Big), \qquad \mathbb{P}_{H_0}\!\left(\exists\, t \le N : M_t(m_0) \ge \frac{1}{\alpha}\right) \le \alpha.
```

By Ville's inequality, stopping as soon as $`M_t(\tau) \ge 1/\alpha`$ provides a finite-sample, anytime-valid Type-I guarantee (and inverting $`M_t(m_0) < 1/\alpha`$ yields a confidence sequence) without requiring normality or skewness expansions.

---

## 6. Four Multiplier Definitions, Dorner Attribution & Algebraic Inducement

### 6.1 Four Distinct Efficiency Multipliers (Never Interchange)

| Symbol | Formula | Meaning & Divergence |
| :--- | :--- | :--- |
| $`\tau_{\mathrm{th}}`$ | $`1 / (1 - \rho^2(Y, f))`$ | Asymptotic linear oracle variance ratio (infinite-N, exact $`\lambda^*`$) |
| $`\tau_{\mathrm{soft}}`$ | $`1 / (1 - \rho^2(Y, R))`$ | Oracle ratio for calibrated soft probability $`R \in [0, 1]`$ |
| $`\tau_{\mathrm{binary}}`$ | $`1 / (1 - \rho^2(Y, \hat{Y}))`$ | Oracle ratio for discrete binary verdict $`\hat{Y} \in \{0, 1\}`$ |
| $`\tau_{\mathrm{obs}}`$ | $`\mathrm{MSE}(\hat{\theta}_{\text{human}}) / \mathrm{MSE}(\hat{\theta}_{\text{PPI++}})`$ | Realized finite-sample efficiency incl. $`\hat{\lambda}`$ noise & MNAR effects |

### 6.2 Dorner et al. (ICLR 2025) Attribution & Exact Algebraic Inducement Proof

**Attribution:** Dorner, Nastl, & Hardt (*ICLR* 2025 Oral, `arXiv:2410.13341`, Theorems 15–16) prove that for a binary evaluator with base-rate-normalized error $`\varepsilon < 1`$, variance reduction cannot exceed $`\tau \le 2 / \varepsilon`$.

**Task 3 Algebraic Inducement Proof (Not a Novel Law):**
Following `src/metaaudit/analysis/dorner.py`, let $`b := 1 - \theta_N = \mathbb{P}(Y = 0) \in (0, 1)`$ denote generator accuracy (so $`\mathrm{Var}(Y) = b(1-b)`$), and define soft agreement $`\mathrm{SO}(R) := \mathbb{E}[Y R + (1 - Y)(1 - R)]`$ and soft error ratio $`\varepsilon_{\mathrm{soft}} := (1 - \mathrm{SO}(R)) / (1 - b)`$ for any continuous defect score $`R \in [0, 1]`$. Since $`Y \in \{0, 1\} \implies Y^2 \equiv Y`$, expanding $`1 - \mathrm{SO}(R) = \mathbb{E}[Y + R - 2YR]`$ and $`2\,\mathrm{MSE}(Y, R) = 2\,\mathbb{E}[Y - 2YR + R^2]`$ pointwise gives the **exact algebraic identity** (verified to `2.22e-16` across all 54 Strategy B cells):

```math
1 - \mathrm{SO}(R) = 2\,\mathrm{MSE}(Y, R) + \Delta_{\mathrm{cal}}, \qquad 1 - \rho^2(Y, R) = \frac{\varepsilon_{\mathrm{soft}}}{2b} - \frac{\Delta_{\mathrm{cal}} + 2\Delta_{\mathrm{aff}}}{2b(1-b)},
```

where:
- $`\Delta_{\mathrm{cal}} := \mathbb{E}\big[R(1-R) - (Y-R)^2\big] = \mathbb{E}\big[(R - m(R))(1 - 2R)\big]`$ (with $`m(R) := \mathbb{E}[Y \mid R]`$) is a **signed** calibration remainder with sharp deterministic bounds $`\Delta_{\mathrm{cal}} \in [-1, +1/8]`$ over $`(Y, R) \in \{0, 1\} \times [0, 1]`$ (attaining $`-1`$ at $`(1, 0)`$ or $`(0, 1)`$, and $`+1/8`$ at $`(0, 1/4)`$ or $`(1, 3/4)`$ — correcting the erroneous `v4.0.0` nonnegativity claim). It vanishes identically under exact calibration ($`m(R) = R`$), is positive under underconfidence toward $`0.5`$, and is negative under overconfidence toward $`\{0, 1\}`$.
- $`\Delta_{\mathrm{aff}} := \mathrm{MSE}(Y, R) - \min_{\alpha,\beta \in \mathbb{R}}\mathbb{E}[(Y - \alpha - \beta R)^2] = (\mathbb{E}[Y - R])^2 + (1 - \beta^*)^2\mathrm{Var}(R) \ge 0`$ is the nonnegative affine recalibration reduction (with $`\beta^* = \mathrm{Cov}(Y, R)/\mathrm{Var}(R)`$ when $`\mathrm{Var}(R) > 0`$, else $`0`$).

Consequently:
- **Exact population calibration ($`m(R) = R`$ a.s.):** Both $`\Delta_{\mathrm{cal}} = 0`$ and $`\Delta_{\mathrm{aff}} = 0`$ identically, yielding exact algebraic equality (for $`0 < b < 1`$, $`\varepsilon_{\mathrm{soft}} > 0`$):

```math
\tau_{\mathrm{soft}} = \frac{2b}{\varepsilon_{\mathrm{soft}}} < \frac{2}{\varepsilon_{\mathrm{soft}}} \qquad (\text{by algebra alone}).
```

- **Finite-sample cross-fitted isotonic $`R(f)`$:** Approximate calibration yields $`\tau_{\mathrm{soft}} \approx 2b/\varepsilon_{\mathrm{soft}}`$, while mild out-of-fold tail overconfidence makes $`\Delta_{\mathrm{cal}} < 0`$ (`52/54` Strategy B cells directly, median `-0.001212`; $`\Delta_{\mathrm{cal}} + 2\Delta_{\mathrm{aff}} < 0`$ in `47/54` saved Strategy B cells and `51/58` four-domain cells), placing $`\tau_{\mathrm{soft}} < 2b/\varepsilon_{\mathrm{soft}}`$ (median ratio `0.9886` / `0.9900`) — behavior impossible under a nonnegative remainder. Conversely, strongly underconfident uncalibrated scores ($`\Delta_{\mathrm{cal}} > 0`$) can exceed $`2/\varepsilon_{\mathrm{soft}}`$.

- Zero-parameter $`\log(2b/\varepsilon_{\mathrm{soft}})`$ achieves **`R² = 0.99423`** (`54` Strategy B cells) and **`R² = 0.99426`** (`58` four-domain cells).
- **54 synthetic random Gaussian noise cells** reproduce `R² = 0.9630` (`log(1/eps_soft)` alone) / `0.9949` (`+ log b`) with `0 / 51` bound violations.
- Adding $`\log(b)`$ to Strategy B's `dorner_regression` collapses all domain/reasoning slopes to $`\approx 0`$, proving they were omitted-$`\log(b)`$ artifacts.
- **What IS genuinely empirical:** (1) Binary Dorner Theorem 16 (`44/44` valid Strategy B cells, `48/48` four-domain, without calibration), (2) which real judges achieve small $`\varepsilon`$ (`2/54` cells achieve $`\varepsilon_{\mathrm{soft}} < 0.5`$), and (3) realized linear `tau_observed_ppi` vs $`1/\varepsilon_{\mathrm{soft}}`$ (`R² = 0.9003`).

---

## 7. Missingness (MNAR), Ground-Truth Uncertainty & Cost Economics

### 7.1 Design Properties Under Arbitrary MNAR Missingness

Suppose judge outputs fail to parse on subset $`\mathcal{M} \subset \mathcal{U}`$ ($`M_i = 1`$) with conditional defect rate $`p_{\mathcal{M}} = \mathbb{P}(Y=1 \mid M=1) \neq \mathbb{P}(Y=1 \mid M=0)`$ (non-ignorable MNAR).

- **Complete-case reporting bias:** Dropping $`\mathcal{M}`$ biases recall; exact worst/best-case **Manski bounds** replace missing judge predictions with `0` and `1` respectively (`[77.07%, 86.23%]` on `v3` DeepSeek-thinking math).
- **Fixed-$`\lambda`$ exact unbiasedness vs. estimated-$`\hat{\lambda}`$ PPI++:** Mapping every $`i \in \mathcal{M}`$ to any fixed constant $`f_{\mathrm{miss}} \in [0, 1]`$ before drawing $`S`$ yields $`\mathbb{E}_S[\bar{f}_N - \bar{f}_S] = 0`$ identically, preserving exact finite-population unbiasedness for fixed $`\lambda`$ and asymptotic unbiasedness (with small observed empirical bias, $`|\text{bias}| \le 0.0026`$ across our post-hoc exploratory `f_miss` sweep on the `N = 1,350` confirmatory subset) for plug-in $`\hat{\lambda}`$. Choosing $`f_{\mathrm{miss}} \approx p_{\mathcal{M}}`$ (or adding $`M_i`$ inside cross-fitted `xPPI`) reduces variance when $`p_{\mathcal{M}}`$ differs substantially from parsed items.

### 7.2 FPC-Exact Audit Budgets & Breakeven Human-Label Price

To achieve target CI half-width $`h`$ (e.g., `±2 pp`) with asymptotic efficiency $`\tau`$ on population $`N`$:

```math
n_{\infty} = \frac{z_{1-\alpha/2}^2\, \theta_N(1-\theta_N)}{\tau\, h^2}, \qquad n_{\text{FPC}}(\tau) = \frac{n_{\infty}}{1 + (n_{\infty} - 1)/N}.
```

If scoring all $`N`$ items with an LLM judge costs $`C_{\text{judge}}`$, the **breakeven human-label price** is:

```math
c_{\text{human}}^* = \frac{C_{\text{judge}}}{n_{\text{FPC}}(1) - n_{\text{FPC}}(\tau_{\text{obs}})}, \qquad c_{\text{human}}^* = +\infty \text{ whenever } \tau_{\text{obs}} \le 1.
```

In Strategy B, `5 / 54` (`9.3%`) cells have $`c_{\text{human}}^* = +\infty`$ ($`\tau_{\text{obs}} \le 1`$). Among the `49` finite cells, the maximum breakeven is `USD 0.0220 / label` (judge medians `USD 0.0011–0.0054 / label`).

---

## 8. Primary Literature References

1. Angelopoulos, A. N., Bates, S., Fannjiang, C., Jordan, M. I., & Zrnic, T. (2023). Prediction-Powered Inference. *Science*, 382(6671), 669–674.
2. Angelopoulos, A. N., Duchi, J. C., & Zrnic, T. (2024). PPI++: Efficient Prediction-Powered Inference. *ICML 2024*.
3. Babu, G. J., & Singh, K. (1985). Edgeworth Expansions for Sampling Without Replacement from Finite Populations. *Journal of Multivariate Analysis*, 17(3), 261–278.
4. Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust Inference With Multiway Clustering. *Journal of Business & Economic Statistics*, 29(2), 238–249.
5. Cochran, W. G. (1977). *Sampling Techniques* (3rd ed.). Wiley.
6. Dorner, F. E., Nastl, V. Y., & Hardt, M. (2025). Limits to Scalable Evaluation at the Frontier: LLM as Judge Won't Beat Twice the Data. *ICLR 2025* (Oral; `arXiv:2410.13341`).
7. Hall, P. (1992). *The Bootstrap and Edgeworth Expansion*. Springer.
8. Hines, K., Lopez, G., Hall, M., Zarfati, F., Zunger, Y., & Kiciman, E. (2024). Defending Against Indirect Prompt Injection Attacks With Spotlighting. *arXiv:2403.14720*.
9. Särndal, C.-E., Swensson, B., & Wretman, J. (1992). *Model Assisted Survey Sampling*. Springer.
10. Waudby-Smith, I., & Ramdas, A. (2024). Estimating Means of Bounded Random Variables by Betting. *JRSS-B*, 86(1), 1–27.
11. Zrnic, T., & Candès, E. J. (2024). Cross-Prediction-Powered Inference. *ICML 2024*.
