# MetaAudit — Statistically Reliable and Cost-Efficient LLM-as-a-Judge Evaluation

<p align="center">
  <strong>Finite-population prediction-powered inference, cluster-aware uncertainty quantification, empirically size-matched certification, and forensic failure auditing for LLM-as-a-judge evaluation.</strong>
</p>

<p align="center">
  <a href="https://github.com/preetb1199/MetaAudit/actions/workflows/ci.yml"><img src="https://github.com/preetb1199/MetaAudit/actions/workflows/ci.yml/badge.svg" alt="CI Status"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB.svg" alt="Python 3.10 | 3.11 | 3.12"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-167C80.svg" alt="MIT License"></a>
  <a href="https://github.com/preetb1199/MetaAudit/releases/tag/v4.0.0"><img src="https://img.shields.io/badge/release-v4.0.0-1B365D.svg" alt="Release v4.0.0"></a>
  <a href="https://www.preet-baxi.com/MetaAudit/"><img src="https://img.shields.io/badge/project%20webpage-live-3B6EA5.svg" alt="Project Webpage"></a>
</p>

<p align="center">
  <a href="https://www.preet-baxi.com/MetaAudit/">Project Webpage</a> &middot;
  <a href="docs/METAAUDIT_RESEARCH_OVERVIEW.pdf">1-Page Research Overview (PDF)</a> &middot;
  <a href="docs/METAAUDIT_RESEARCH_OVERVIEW.md">Overview (MD)</a> &middot;
  <a href="docs/MATHEMATICS.md">Mathematical Foundations</a> &middot;
  <a href="docs/ARCHITECTURE.md">Architecture</a> &middot;
  <a href="#installation-quick-start--reproduction">Quick Start</a> &middot;
  <a href="#scientific-limitations--audit-disclosures">Limitations</a>
</p>

---

## Abstract

Large Language Models used as automated evaluators (*LLM-as-a-judge*) can score tens of thousands of responses at low API cost, yet **increasing evaluation sample size alone does not eliminate persistent systematic judge bias**. On NVIDIA's HelpSteer2 corpus ($N = 21{,}362$ human-rated responses), `gpt-4o-mini` estimates a `9.2%` defect rate against the `17.5%` human consensus (`-8.3 pp` bias and `0%` judge-only 90% confidence interval coverage).

**MetaAudit** is a reproducible empirical research study and modular Python framework investigating how **finite-population Prediction-Powered Inference (PPI++), cross-fitted multi-judge ensembles (`xPPI`), cluster-aware variance estimation, empirically size-matched lot certification, and anytime-valid sequential testing** turn imperfect LLM judges into statistically defensible, cost-efficient auditing instruments—while exposing key failure regimes including self-auditing parity, generator truncation confounds, missing-not-at-random (MNAR) reasoning-token exhaustion, extreme residual skewness, and automated-checker blind spots.

> **Release Scope & Integrity Notice:** **MetaAudit `v4.0.0`** is an independently audited, frozen open-source research baseline and software release—**not** an accepted ACL, ICML, NeurIPS, or ICLR conference paper. Prior statistical theory (Angelopoulos et al. 2023/2024; Dorner et al. ICLR 2025; Zrnic & Candès 2024; Waudby-Smith & Ramdas 2024; Hall 1992) is strictly credited throughout. Blinded human and checker annotation queues are built and verified, with primary human rating currently **pending collection**.

---

## Key Research & Engineering Contributions

Authored by [Preet Baxi](https://www.preet-baxi.com/), MetaAudit contributes empirical evidence, diagnostic forensics, and hardened evaluation software—while strictly crediting established statistical theory to its original authors:

- **Finite-Population Auditing & Statistical Software:** Designed and implemented a provider-agnostic, SQLite-cached auditing package (`src/metaaudit/`) supporting design-based PPI++, prompt-cluster Hájek/HT SEs, cluster-grouped cross-fitted `xPPI` ensembles, two-way CGM clustered regression SEs, and fixed without-replacement (WoR) sequential betting martingales (`89/89` verified tests).
- **Multi-Family, Four-Domain Empirical Study (`~$53.47` all-in):** Executed and reconciled `273,632` historical `v2/v3` judge evaluations (HelpSteer2, MT-Bench, and `21,288` recovered math solutions) alongside a focused live 4-family Strategy B campaign (`26,994` judgments across Math, Code, and Trivia for `~$6.93`).
- **Diagnostic Failure & Confound Forensics:** Uncovered cross-family MNAR reasoning-token exhaustion (`v3` DeepSeek-thinking and live `gpt-5-nano`), proved that `max_tokens = 1024` generator truncation reverses aggregate Math-vs-Code-vs-Trivia ordering when unanswered items are excluded, identified 1-term Edgeworth breakdown under extreme residual skewness, and surfaced an algebraic inducement boundary in soft-score Dorner regressions.
- **Hardened Verification & Reproducibility Infrastructure:** Built kernel-isolated generated-code execution (macOS Seatbelt and non-root `--network=none` Docker), exact rational `SymPy` equivalence checking, WAL budget safeguards, offline demonstrations (`$0.00`), and deterministic public figure regeneration.

---

## Research at a Glance

Every quantity below is separated by exact measurement unit—never conflating cache entries, API calls, repeated judgments, clustered observations, or unique benchmark items:

| Dimension | Independently Audited Scope |
|---|---|
| **Live Strategy B Benchmark Corpus** | **`1,500`** unique problems (`600` Math, `600` Trivia, `300` Code) $\rightarrow$ **`4,499`** evaluated live generated solutions (`4,500` attempts; `1` empty Gemini code output dropped) |
| **Live Strategy B Judge Matrix** | **`26,994`** live judge evaluations (`3` generator configurations $\times$ `6` judge configurations across **4 model families**: OpenAI, DeepSeek, Google Gemini, Alibaba Qwen3 MoE) |
| **Clustered Effective Sample Size** | Problem-clustered **`n_eff = 3,989`** (`DEFF = 6.77` across `1,500` problems; solutions `n_eff = 2,200`, `DEFF = 2.05`) — **not** `26,994` independent samples |
| **Integrated Historical Corpus (`v2/v3`)** | **`273,632`** historical judge evaluations (`21,362` HelpSteer2 responses, `2,575` matched MT-Bench pairs across $G=80$ questions, **`21,288`** recovered historical GSM8K+MATH solutions; `292,462` recovered historical cache records archived privately) |
| **Campaign & Cumulative API Spend** | **`~$6.93`** (`$6.9278` under `$15.00` cap) for live Strategy B; **`~$53.47`** (`$53.4661`) cumulative all-in MetaAudit spend (`$44.42` v2/v3 + `$6.93` Strategy B + `$2.12` Oct 2026 pilots) |
| **Verification & Public Artifacts** | **`89 / 89`** automated tests passing (`88` portable unit/regression tests on Linux/macOS CI + `1` separately verified live macOS Seatbelt kernel test), **`0`** `ruff` lint errors, **`8`** deterministic figures (`PNG`/`SVG`/`PDF`), **`48`** permitted aggregate result files (`46` CSV tables + `2` JSON summaries) |

---

## Research Motivation

Teams increasingly deploy LLM judges to monitor model regressions, filter synthetic training sets, and certify release gates. Relying on raw judge scores fails in two fundamental ways:
1. **Persistent Systematic Bias:** Scaling a biased judge from $1{,}000$ to $100{,}000$ items narrows its naive standard error toward zero while leaving persistent systematic error intact (`0%` interval coverage on 5 of 6 HelpSteer2 judge configurations).
2. **Unverified Efficiency & Failure Regimes:** Even when paired with a random human audit via PPI++, label savings depend sharply on judge–truth correlation $\rho$, verification–generation asymmetry, reasoning-token truncation, automated-checker noise, and sampling dependence.

MetaAudit provides both **empirical evidence across four domains** and **hardened, offline-reproducible statistical software** to measure when LLM-assisted auditing genuinely saves human effort—and when it fails.

---

## Key Independently Verified Findings

| Research Question | Verified Outcome | Critical Task 3 Audit Boundary / Caveat |
|---|---|---|
| **Judge-only bias & finite-pop PPI++ validity** | On HelpSteer2 (`21,362` items), `gpt-4o-mini` underestimates defects (`9.2%` vs. `17.5%`, `0%` cov.). 5-seed SRS-WOR PPI++ restores **`88.6%–90.2%`** coverage ($n \ge 100$); cluster-adjusted Hájek PPI++ restores **`89.6%–91.0%`** under prompt clustering. | Exact finite-population unbiasedness holds for fixed $\lambda$; plug-in $\hat{\lambda}$ PPI++ is asymptotically unbiased with small finite-sample $O(1/n)$ bias. Repeated audits resample existing HelpSteer2 consensus labels; primary human re-rating (`156` items) is pending. |
| **FPC-exact human audit savings (HelpSteer2)** | Modeled 4-judge power-tuned `xPPI` cuts $\pm 2\text{ pp}$ human audits from **`941.8 → 703.5`** (**`942 → 703`** rounded; **`238.3` fewer audits**, `-25.3%`, `$16.99` full uncached judge API cost). | Difference `238.3` (rounds to `238`) is computed from unrounded FPC values (`941.84 − 703.49 = 238.34`), whereas rounded endpoints differ by `239`. Analytical projection; missed original preregistered audit-size target; active sampling failed (`0.82×`, `1,131` labels). |
| **Reasoning judges vs. verifiable domains & truncation** | Reasoning judges unlock **`2.97×`** on Code (`ds-think`; `8.29×` on HumanEval) and **`5.10×`** (`ds-think`) / **`3.01×`** (`gpt-5-nano`) on **answered-only** `gen-gpt-4o-mini` Math, vs. `1.27× → 1.29×` on subjective HelpSteer2. | **Crucial confound:** `max_tokens = 1024` caused `30.5%–76.9%` of Strategy B math defects via `no_answer` truncation. Excluding `no_answer` **reverses aggregate `H20`** (Math median $\varepsilon_{\mathrm{soft}}$: `1.03 → 1.79`, worse than Code `1.24` & Trivia `1.40`) and collapses DeepSeek/Gemini math to `1.00×–1.20×`. |
| **Cross-family self-auditing (`3 × 3` diagonal)** | **`9 / 9`** non-reasoning self-audit cells stay **`< 1.45×`** ($\varepsilon_{\mathrm{own}} \ge 1.10$). Endogeneity-free FE + 5k Freedman–Lane finds no significant extra self-audit penalty (`H22`: `eps +0.024, p = 0.479`; `log τ −0.039, p = 0.377`). | Preregistered `H22` = **FAIL** / inferential **INCONCLUSIVE** (failure to reject is *not* proof that zero self-preference effect exists). |
| **Empirically size-matched certification & WoR betting** | Compared against an **exact finite-sample randomized hypergeometric test** at `5%` Type-I error, simulation-calibrated **empirically size-matched** `ppi_pp` adds **`+40.3 pp`** power on Math (`89.8%` vs. `49.5%`) and **`+3.2 pp`** on HelpSteer2 (`74.2%` vs. `71.0%`). Fixed WoR betting cuts $p=0.10$ audits **`226.0 → 205.9`** (`-8.9%` WoR; `-14.9%` WR, Type-I $\le 7.2\%$). | Empirical Type-I matching is simulation-based on these populations—not a universal exact finite-sample guarantee (unlike the randomized hypergeometric test or WoR betting martingale). Supersedes earlier unmatched Type-I comparisons (`98.4%` at `11.6%` vs. `59.2%` at `4.8%`). 1-term Edgeworth breaks down on extreme-skew Math (median $g = 6.83$). |
| **Cross-family MNAR reasoning exhaustion** | Unparsed reasoning outputs are `2.5×–5.6×` more likely defective: `v3` DeepSeek-thinking `79.1%` vs. `17.1%` (`453/454` at `1× 4096` + `1` early stop `tout=1142`); Strategy B `gpt-5-nano` `75.5%` / `85.4%` math (`138/139` at `2× 3072` + `1` JSON schema drift). | Not every unparsed item is defective. The **post-hoc exploratory** `f_miss` proxy sweep evaluated on the `N = 1,350` confirmatory subset (not independently preregistered) showed small observed empirical bias (`|bias| ≤ 0.0026`) and lifted Math ESS `1.94× → 3.35×` (`f_miss=0.75`), while hurting low-defect Code (`2.23× → 1.93×`). |
| **MT-Bench matched-denominator ranking & Spotlighting** | On matched non-tie MT-Bench (`n = 2,575`, $G = 80$ clustered), `gpt-4o-mini` (`80.54%`) beats `deepseek-v4-flash` (`76.31%`, $+4.23\text{ pp}$, $p = 5.19\times 10^{-4}$). Spotlighting cut DeepSeek prompt-injection evasion `13.9% → 4.9%`. | Dropping DeepSeek's `9.44%` ties spuriously inflated it to `84.26%`. Spotlighting had no significant benefit on `gpt-4o-mini` (`9.6% → 10.2%`). |
| **Scientifically important negative results** | Active sampling (`0.82×`), `H13` high-$\rho$ pilot sizing (`0/9` Strategy B `ESS ≥ 2×` cells within `≤ 10%` error; realized `14.0%–28.4%`), `5/54` cells with **`breakeven = ∞`**, and HelpSteer2 `H14 = FAIL`. | Documented as first-class negative findings in `published_results/`. |

---

## Architecture & Audited Scientific Figures

Every figure below is deterministically regenerated from `published_results/` via `python scripts/regenerate_public_figures.py` (`$0.00`, zero API calls) and published in **PNG (300 DPI)**, **vector SVG**, and **PDF**.

### End-to-End Auditing Pipeline
![MetaAudit v4.0.0 Architecture and Experimental Pipeline](docs/figures/fig01_architecture_pipeline.png)
*Design-based finite-population auditing pipeline separating full-population LLM proxy scoring from probability-sampled reference audits, with strict prior-art attribution.* ([SVG](docs/figures/svg/fig01_architecture_pipeline.svg) · [PDF](docs/figures/pdf/fig01_architecture_pipeline.pdf))

### Systematic Judge Bias, Cluster-Aware Coverage & FPC-Exact Human Budgets
![HelpSteer2 Bias, Cluster Coverage, and FPC Audit Budgets](docs/figures/fig02_bias_coverage_budget.png)
*HelpSteer2 ($N = 21{,}362$): (A) systematic `-8.3 pp` judge-only bias (`0%` CI coverage); (B) prompt-cluster Hájek PPI++ restoring `89.6–91.0%` coverage across 5 seeds; (C) modeled FPC-exact human audit budgets for a $\pm 2\text{ pp}$ target (`941.8 → 703.5`, or `942 → 703` rounded, saving `238.3` audits with 4-judge `xPPI`; active sampling negative result at `1,131`).* ([SVG](docs/figures/svg/fig02_bias_coverage_budget.svg) · [PDF](docs/figures/pdf/fig02_bias_coverage_budget.pdf))

### Audited Four-Domain Frontier & Dorner Attribution Boundary
![Audited Four-Domain Frontier and Algebraic Inducement Proof](docs/figures/fig03_dorner_frontier_and_inducement.png)
*Explicit separation of empirical verification from algebraic consequence: (A) non-circular realized linear `tau_observed_ppi` vs. $1/\varepsilon_{\mathrm{soft}}$ ($R^2 = 0.900$, cross-run HelpSteer2 + Strategy B); (B) Task 3 proof that calibrated soft $\tau_{\mathrm{soft}}$ follows the zero-parameter algebraic identity $2b/\varepsilon_{\mathrm{soft}}$ ($R^2 = 0.9942$; synthetic Gaussian noise gives $R^2 = 0.963$). Binary Dorner et al. (ICLR 2025) Theorem 16 holds on `48/48` valid cells (`0` violations).* ([SVG](docs/figures/svg/fig03_dorner_frontier_and_inducement.svg) · [PDF](docs/figures/pdf/fig03_dorner_frontier_and_inducement.pdf))

### Generator `max_tokens = 1024` Math Truncation Confound & Benchmark Disaggregation
![Generator Truncation Sensitivity and Benchmark Subgroups](docs/figures/fig04_truncation_sensitivity_and_domain_subgroups.png)
*(A) Excluding `max_tokens = 1024` `no_answer` math truncations collapses DeepSeek and Gemini math cells to `1.00×–1.20×` and reverses aggregate `H20` (`ε: 1.03 → 1.79`), while `gen-gpt-4o-mini` retains genuine `5.10×` / `3.01×` answered-only gains; (B) benchmark-source disaggregation showing HumanEval (`8.29×`) and MATH (`2.82×`) driving domain ceilings.* ([SVG](docs/figures/svg/fig04_truncation_sensitivity_and_domain_subgroups.svg) · [PDF](docs/figures/pdf/fig04_truncation_sensitivity_and_domain_subgroups.pdf))

### Additional Audited Figures (Full Gallery on [Project Webpage](https://www.preet-baxi.com/MetaAudit/))
- **Fig. 5 — Cross-Family Self-Audit Matrix (`3 × 6` realized `tau_obs`):** [PNG](docs/figures/fig05_cross_family_self_audit_matrix.png) · [SVG](docs/figures/svg/fig05_cross_family_self_audit_matrix.svg) · [PDF](docs/figures/pdf/fig05_cross_family_self_audit_matrix.pdf)
- **Fig. 6 — Empirically Size-Matched Certification Power & Anytime-Valid WoR Betting:** [PNG](docs/figures/fig06_size_matched_certification_and_sequential.png) · [SVG](docs/figures/svg/fig06_size_matched_certification_and_sequential.svg) · [PDF](docs/figures/pdf/fig06_size_matched_certification_and_sequential.pdf)
- **Fig. 7 — Cross-Family MNAR Reasoning Exhaustion & Post-Hoc Exploratory `f_miss` Sweep (on Confirmatory Subset):** [PNG](docs/figures/fig07_mnar_reasoning_exhaustion_and_sweep.png) · [SVG](docs/figures/svg/fig07_mnar_reasoning_exhaustion_and_sweep.svg) · [PDF](docs/figures/pdf/fig07_mnar_reasoning_exhaustion_and_sweep.pdf)
- **Fig. 8 — Cost–Efficiency Pareto Frontier & Ground-Truth Checker Sensitivity:** [PNG](docs/figures/fig08_cost_frontier_and_checker_sensitivity.png) · [SVG](docs/figures/svg/fig08_cost_frontier_and_checker_sensitivity.svg) · [PDF](docs/figures/pdf/fig08_cost_frontier_and_checker_sensitivity.pdf)

---

## Experimental Scope & Mathematical Methodology

- **Core Mathematical Reference:** Complete derivations, exact fixed-$\lambda$ vs. estimated-$\hat{\lambda}$ PPI++ properties, cluster-aware Hájek/HT SEs, cross-fitted `xPPI`, exact randomized hypergeometric vs. empirically size-matched certification, SRS-WOR Edgeworth skewness boundaries, predictable WoR betting martingales, the **four distinct efficiency multiplier definitions** ($\tau_{\mathrm{th}}$, $\tau_{\mathrm{soft}}$, $\tau_{\mathrm{binary}}$, $\tau_{\mathrm{obs}}$), and the exact Dorner algebraic inducement proof live in **[docs/MATHEMATICS.md](docs/MATHEMATICS.md)**.
- **System & Sandbox Architecture:** Provider-agnostic judging, SQLite response caching, WAL budget enforcement, `SymPy` exact rational equivalence, and macOS Seatbelt / hardened non-root Docker code isolation are documented in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.
- **Four-Domain Scope Note:** Live Strategy B (`Math`, `Code`, `Trivia`, `54` cells) uses a unified verification prompt across 3 generators and 6 judges (`4` families). Integrated four-domain summaries (`58` cells) combine live Strategy B with Oct 2026 historical `v2/v3` HelpSteer2 (`4` cells, 0–4 rubric) sharing 3 matched anchor judges—this is a **cross-run descriptive comparison**, not a unified randomized factorial experiment.

---

## Repository Organization

```text
MetaAudit/
├── src/metaaudit/                 # Modular Python package (data, judges, analysis, pipeline, store, report)
├── tests/                         # 89 automated unit, regression & sandbox tests
├── scripts/
│   ├── demo_offline_ppi.py        # Instant $0.00 offline PPI++ bias & variance demonstration
│   ├── regenerate_public_figures.py  # Deterministic regeneration of all 8 PNG/SVG/PDF figures
│   ├── run_all.py                 # 6-stage resumable pipeline CLI
│   ├── reproduce_offline.py       # Offline statistical verification utilities
│   └── manual_audit.py / checker_audit.py / analyze_audits.py  # Blinded human annotation tooling
├── configs/                       # Offline smoke.yaml + Strategy B / pilot YAML configs
├── docs/
│   ├── index.html & styles.css    # Responsive academic webpage (GitHub Pages -> preet-baxi.com/MetaAudit/)
│   ├── METAAUDIT_RESEARCH_OVERVIEW.{pdf,md}  # One-page research brief for scientists & reviewers
│   ├── MATHEMATICS.md             # Complete mathematical foundations & prior-art attribution
│   ├── ARCHITECTURE.md            # System architecture, sandboxing & reproducibility boundaries
│   ├── PREREGISTRATION.md & RELATED_WORK.md
│   └── figures/                   # 8 audited figures in PNG (300 DPI), SVG, and PDF
├── published_results/             # 48 legally redistributable aggregate CSV/JSON files (zero raw third-party text)
├── paper/main.tex                 # Working technical report (not a peer-reviewed publication)
├── THIRD_PARTY_NOTICES.md         # Verified dataset licenses & API ToS non-redistribution policy
├── CITATION.cff & LICENSE         # Citation metadata & MIT code license
└── .github/workflows/ci.yml       # Python 3.10–3.12 GitHub Actions CI
```

---

## Installation, Quick Start & Reproduction

### Installation (Python 3.10–3.12; initial install requires PyPI internet access)
```bash
git clone https://github.com/preetb1199/MetaAudit.git
cd MetaAudit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Offline Quick Start (`$0.00`, zero API keys, zero network calls after install)
```bash
# 1. Instant 2-second finite-population PPI++ bias-correction & ESS demonstration
python scripts/demo_offline_ppi.py

# 2. Static lint + automated test suite (88 portable tests on Linux/CI; +1 live macOS Seatbelt test on macOS)
ruff check src tests scripts
pytest -q

# 3. End-to-end offline synthetic pipeline (all 6 stages, zero home-dir side-effects)
METAAUDIT_DISABLE_PORTFOLIO_LEDGER=1 python scripts/run_all.py --config configs/smoke.yaml

# 4. Deterministically regenerate all 8 public PNG/SVG/PDF figures from published_results/
python scripts/regenerate_public_figures.py
```

### Optional Live Paid Experiments (Explicit Opt-In & Budget Safeguards)
Ordinary quick-start commands **never** call paid APIs. To run live experiments against Hugging Face benchmarks and LLM APIs:
1. Copy `.env.example` to `.env` (never commit `.env`) and populate only the provider keys you wish to use.
2. Verify `budget_usd` in your target config (e.g., `configs/pilot_b.yaml`)—`CampaignBudgetLedger` enforces worst-case preflight reservations via WAL SQLite transactions.
3. Ensure macOS Seatbelt or Docker (`--user 65534:65534`, `--network=none`) is available before enabling code verification; untrusted model-generated code fails safely if no sandbox is present.
4. Full historical reconstruction (`v2/v3` `292,462` cache records & `21,288` solutions) requires separately obtained upstream datasets and private API caches not redistributed under dataset/provider terms (`THIRD_PARTY_NOTICES.md`).

---

## Scientific Limitations & Audit Disclosures

1. **Dorner Soft-Extension Algebraic Inducement:** Soft log–log `R² = 0.974` is largely algebraic ($\tau_{\mathrm{soft}} \approx 2b/\varepsilon_{\mathrm{soft}}$ gives `R² = 0.9942`; random noise gives `R² = 0.963`). Only `16/54` Strategy B cells meet Dorner Thm 15's strict $\varepsilon < 1$ scope.
2. **Generator `max_tokens = 1024` Math Truncation:** Truncated `no_answer` responses account for `30.5%–76.9%` of Strategy B math defects and reverse aggregate `H20` when excluded (`ε: 1.03 → 1.79`). Math is **not** universally easier to verify than Code or Trivia.
3. **Hierarchical Clustering:** Strategy B's `26,994` judgments share `1,500` problems (`n_eff = 3,989`, `DEFF = 6.77`). Two-way CGM SEs widen `dorner_regression` SEs up to `2.15×`, eliminating `domain_math` ($p = 0.260$).
4. **Inconclusive Self-Audit Residual (`H22`):** Endogeneity-free FE and Freedman–Lane permutations fail to reject the null (`p = 0.377–0.479`), which is inconclusive rather than proof of zero self-audit effect.
5. **Certification Guarantees, Edgeworth Skewness & High-$\rho$ Pilot Failure:** Empirical Type-I error matching of `ppi_pp` is simulation-calibrated (not a universal exact finite-sample guarantee like exact randomized hypergeometric testing or WoR betting); 1-term Edgeworth collapses on high-$\rho$ Math (median $g = 6.83$); `0/9` Strategy B `ESS ≥ 2×` cells meet `H13`'s `≤ 10%` pilot error target (`14.0–28.4%`).
6. **Ground-Truth & Reference Uncertainty:** Automated checkers exhibit correlated blind spots (`30/73` `v3` LaTeX matrices; `8/9` Strategy B slash-vs-fraction cases); `2%` random noise pushes Trivia below `2×` (`1.96×`). HelpSteer2's `3.59×` ceiling is a heuristic under rounded 3-closest trimmed-mean consensus (`96.8%`) and adaptive $k_i \in \{4,5\}$ (`H14 = FAIL`).
7. **Pending Human Validation & Scope:** Blinded human annotation packages (`156` HelpSteer2 + `150` Strategy B checker + `23` historical math) remain **pending human collection**; `H7` ran on simulated raters only; `H23` was not executed inside Strategy B.
8. **Licensing & Non-Redistribution:** Raw third-party benchmark text (especially `TriviaQA`, whose Hugging Face card lists `unknown` copyright status) and raw API completions are excluded from this repository. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

---

## Citation

If you use MetaAudit's code, diagnostics, or audited tables, please cite this frozen research baseline (see also [CITATION.cff](CITATION.cff)):

```bibtex
@software{baxi2026metaaudit,
  author       = {Baxi, Preet},
  title        = {MetaAudit: Statistically Reliable and Cost-Efficient LLM-as-a-Judge Auditing via Finite-Population Prediction-Powered Inference},
  year         = {2026},
  version      = {4.0.0},
  url          = {https://github.com/preetb1199/MetaAudit},
  note         = {Frozen audited open-source research baseline (not a peer-reviewed conference paper)}
}
```

---

## Author & Links

**Preet Baxi** — [Personal Website](https://www.preet-baxi.com/) · [GitHub](https://github.com/preetb1199) · [Google Scholar](https://scholar.google.com/citations?user=dpuZ0_IAAAAJ) · [Project Webpage](https://www.preet-baxi.com/MetaAudit/)
