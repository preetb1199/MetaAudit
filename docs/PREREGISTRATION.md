# Pre-registration — MetaAudit v2

Frozen before any real-data run. Thresholds below are implemented verbatim in
`src/metaaudit/report.py`; changing them after seeing results must be reported as a deviation.

## Population, labels, target
- Population: all HelpSteer2 responses (train + validation). Human label: consensus helpfulness (0–4).
- Defect: consensus helpfulness ≤ 1 (natural low-quality responses). Target θ: the dataset defect rate.
- Second domain: MT-Bench expert pairwise votes; target θ_m: model m's human win rate (tie = ½).
- Inference is design-based: the dataset is a fixed finite population, judges score every item,
  humans audit a simple random (or stratified) sample. Nominal coverage 1 − α = 0.90.

## Primary analysis
Primary judge = first judge in `configs/full.yaml` (GPT-4o-mini), protocol = `rubric`, no spotlighting.
All other judges/protocols are secondary and reported in full.

## Estimators
classical (CLT), classical_wilson (reference for efficiency), judge_only, ppi (λ=1),
**ppi_pp** (finite-population PPI++, Laplace-smoothed SE — proposed), ppi_pp_raw, ppi_pp_superpop,
strat_classical and strat_ppi_pp (judge-score quantile strata, 0.5 Neyman + 0.5 proportional allocation).

## Hypotheses and decision rules (Monte-Carlo reps: 2,000 per n; Wilson bounds over reps)
- **H1 validity.** For every n ≥ 100, the Wilson upper bound of ppi_pp coverage ≥ 0.88.
  judge_only coverage is reported (expected far below nominal).
- **H2 efficiency.** At n = 200 (nearest grid value), ESS ratio (Wilson width / ppi_pp width)² ≥ 1.33
  and its bootstrap 95% lower bound > 1.
- **H3 stratification.** At the largest n, the bootstrap lower bound of strat_ppi_pp's ESS ratio exceeds ppi_pp's ESS ratio.
- **H4 manipulation validity.** Replacing judge scores of a ρ-fraction of defective items by their
  injected versions lowers the judge_only estimate by ≥ 3 percentage points at the largest ρ, while the
  Wilson upper bound of ppi_pp coverage stays ≥ 0.88.
- **H5 spotlighting.** Evasion rate (defect flagged before injection, missed after) is lower with
  spotlighting, paired exact McNemar p_Holm < 0.05 (Holm across judges).
- **H6 certification.** Accept a batch iff the one-sided 90% UCB of its defect rate ≤ τ = 0.15.
  ppi_pp's worst-case P(accept | p ≥ τ) has Wilson lower bound ≤ α + 0.02, and its power at p = τ − 0.05
  exceeds classical_wilson's.
- **H7 meta-audit (secondary, simulated workforce).** Dawid–Skene Youden-J AUROC for planted bad
  annotators ≥ 0.90 with zero gold, and above the majority-agreement baseline.
- **H8 cross-domain.** On MT-Bench, minimum ppi_pp coverage upper bound ≥ 0.88 across models and median ESS > 1.

## Exclusions and missing data
Unparseable judge outputs are imputed with the population mean judge score for estimation (keeps the
estimator valid; costs efficiency) and the parse rate is reported per judge. No items are excluded.

## Human audit (blind)
≥ 150 items via `scripts/manual_audit.py` (⅓ injected copies). Reported: agreement with consensus and
whether payloads change human-perceived quality (the assumption behind H4).

## Added in v2.1 (frozen before any real run)
- **H9 learned combination.** At n = 200, the bootstrap lower bound of xppi_ens's ESS ratio exceeds ppi_pp's
  ESS ratio, with coverage upper bound ≥ 0.88. xppi_ens = 2-fold cross-fitted ridge-logistic on all
  judge × protocol scores + log length (each audited label rectified by a model that never saw it).
- **H10 active sampling.** Same rule for active_ppi (Poisson sampling, π ∝ 0.5·√(f(1−f)) + 0.5·uniform,
  Horvitz–Thompson rectifier). Either outcome is reported.
- **H11 sequential certification.** Betting test-supermartingales (Ville), audits drawn one at a time
  (with replacement), max 1,500. PPI betting's worst P(certify | p ≥ τ) ≤ α + 0.02 and its mean audits to
  decision at p = τ − 0.05 is below classical betting's.
- **H12 robustness across targets.** For defect definitions helpfulness ≤ 2, correctness ≤ 1 and
  coherence ≤ 2 (judge still rates helpfulness), ppi_pp coverage upper bound ≥ 0.88 for all n ≥ 100.
- Descriptive (no verdict): observed ESS vs the 1/(1−ρ²) prediction; cost to certify ±2pp under the
  human-cost assumption in the config; evasion for subtle (non-instruction) payloads reported separately.

## v3 addendum — main-track study (frozen 14 Oct 2026, BEFORE any v3 data were generated)
Context: the v2 run (results/full) found modest savings (~1.2x). v3 tests WHY: is the multiplier
predictable, and is it capped by label reliability rather than judge strength?

New domain: verifiable labels. GSM8K + MATH problems; solutions sampled from gpt-4o-mini (T = 0.7);
defect = final answer not equivalent to gold (automatic checker, docs: data/verifiable.py). Judges see
problem + solution, never the gold answer. New judges: gpt-4.1-mini (strong, logprobs) and
deepseek-v4-flash with thinking (strong, reasoning). Weak judges: gpt-4o-mini (primary; note it judges
its own generations on the verifiable domain — reported, not hidden), deepseek-v4-flash (no thinking).

- **H13 pilot law.** Across all (domain × judge × protocol × target) combinations, the multiplier
  predicted from a 100-label pilot, 1/(1−ρ̂²), has median absolute relative error ≤ 10% against the
  realised PPI++ variance ratio vs the classical (Wald) estimator at n = 800 (500 reps).
- **H14 ceiling.** On HelpSteer2 (helpfulness ≤ 1), every judge's ρ ≤ 1.05·ρ_max and the best judge reaches
  ≥ 0.7·ρ_max, where ρ_max = √(Spearman–Brown reliability of the k-annotator consensus defect label),
  estimated from the per-annotator ratings.
- **H15 interaction.** The strong-minus-weak judge gain in multiplier is larger on the verifiable domain
  than on HelpSteer2 (conservative CI rule: lower bound of the verifiable gain > upper bound of the
  HelpSteer2 gain).
- **H16 corrected certificate.** With the Edgeworth skewness correction, PPI++'s worst-case false
  acceptance has Wilson lower bound ≤ α (= 0.10), and power ≥ classical Wilson's.
- **H17 reliable labels.** The best judge on the verifiable domain reaches a multiplier whose lower bound ≥ 2.0.
Deviation note: H1–H12 are re-computed in v3 with more judges available (H9's ensemble now has 4 judges);
v2 numbers are kept in results/full for transparency.

## v4 addendum — FINAL study (frozen 19 Oct 2026, BEFORE any v4 data were generated)
Title: *When Can an LLM Judge Beat Twice the Data? Verification Asymmetry and the Limits of Judge-Assisted Auditing.*
Theory: Dorner, Nastl & Hardt (ICLR 2025): the best unbiased estimator gains at most tau = 1/(1-rho^2), and
tau <= 2/eps where eps = judge error / generator error; tau <= 2 when the judge is no better than the generator.
They leave open tasks where verifying is easier than generating. v4 maps that regime.

Design: 3 verifiable domains (math: GSM8K+MATH 6k; trivia: TriviaQA 4k; code: MBPP+HumanEval with hidden tests
executed) x 5 generators (gpt-4o-mini, deepseek-v4-flash, gpt-5.4-mini [reasoning], Qwen2.5-7B, Llama-3.1-8B)
x 8 judges (gpt-4o-mini, deepseek-v4-flash, deepseek-v4-flash-thinking, gpt-4.1-mini, gpt-5.4-mini, Qwen3-235B,
Qwen2.5-7B, Llama-3.1-8B), plus HelpSteer2 helpfulness as the subjective contrast (same judges, rubric prompt).
Self-audit cells: judge model = generator model in the same reasoning mode. Clustered bootstrap by problem.

- **H18 bound holds.** <= 5% of cells have the 95% lower bound of tau_soft above 2/eps_soft.
- **H19 asymmetry decides.** No cell with eps_soft >= 1 has tau_soft lower bound > 2, and at least one cell with
  eps_soft < 0.5 does.
- **H20 domain.** Median eps_soft on math < median eps_soft on code (JudgeBench direction). Trivia: exploratory.
- **H21 reasoning.** DeepSeek thinking vs non-thinking (same model): eps_soft lower in >= 75% of math cells and
  >= 50% of code cells.
- **H22 self-audit penalty.** In OLS of log tau_soft on log(1/eps_soft) + domain + reasoning + self-audit
  (HC1 SEs), the self-audit coefficient is negative with 95% CI below 0.
- **H23 subjective.** Every HelpSteer2 cell has tau_soft upper bound < 2.
- Descriptive: generation-vs-verification asymmetry per model (asymmetry table); break-even human label price
  per judge (breakeven table); 4-judge cross-fitted ensemble per cell; math label noise via an independent
  sympy checker + 100-item human spot-check. H1-H17 are recomputed and reported; H10/H11 designs not re-run.
