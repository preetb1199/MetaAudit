# Changelog

## 4.0.0 (2026-12-06 — Frozen Audited Public Research Baseline)

### Experimental Validation & Independent Audit
- **Live Strategy B Validation:** Completed 4-family (`OpenAI`, `DeepSeek`, `Google Gemini`, `Alibaba Qwen3 MoE`), 3-generator $\times$ 6-judge evaluation across `1,500` unique problems (`600` Math, `600` Trivia, `300` Code), `4,499` evaluated solutions, and `26,994` live judge evaluations (`n_eff = 3,989`, `DEFF = 6.77`, `~$6.93` API spend).
- **Historical Integration & Forensics:** Integrated `273,632` historical `v2/v3` judge evaluations (`21,362` HelpSteer2 responses, `2,575` matched MT-Bench pairs across $G=80$ questions, `21,288` recovered GSM8K+MATH solutions), cross-family MNAR reasoning-exhaustion forensics (`v3` DeepSeek-thinking & live `gpt-5-nano`), and `max_tokens = 1024` generator truncation sensitivity analysis.
- **Formal Independent Audit & Attribution:** Formally documented Dorner soft-extension algebraic inducement ($R^2 = 0.9942$ from $2b/\varepsilon_{\mathrm{soft}}$), exact size-matched certification power (`+40.3 pp` Math / `+3.2 pp` HelpSteer2 at `5%` Type-I), 1-term Edgeworth extreme-skew breakdown ($g = 6.83$), endogeneity-free `H22` permutation tests (`p = 0.377–0.479`), and `5/54` infinite-breakeven cells.

### Mathematical, Statistical & Engineering Hardening
- **Finite-Population Estimators:** Design-based PPI++, superpopulation Formulation A, cluster-adjusted Hájek/HT PPI++, cluster-grouped power-tuned `xPPI`, exact Hall (1992) / Babu–Singh (1985) SRS-WOR Edgeworth bounds, fixed WoR sequential betting martingales (`H16`), and two-way CGM clustered SEs (`dorner.regression`) + Student-$t_{n-k}$ inference.
- **Security & Correctness:** Exact rational equivalence guard in `sympy_equiv`; macOS Seatbelt + hardened non-root Docker (`--user 65534:65534`, `--network=none`, deterministic container cleanup, child rlimits); MLX-only `runner.py` fix; fresh-machine `PortfolioBudgetLedger` isolation (`METAAUDIT_DISABLE_PORTFOLIO_LEDGER=1`); `store.py` stale-table cleanup; `89 / 89` automated tests passing (`88` CI-portable + `1` separately verified live macOS Seatbelt test), `0` `ruff` lint errors.
- **Public Research Artifacts:** Published 8 deterministically regenerated scientific figures (`PNG`/`SVG`/`PDF`), 48 permitted aggregate CSV/JSON result files, mathematical & architectural documentation, 1-page research overview PDF, responsive GitHub Pages site (`https://www.preet-baxi.com/MetaAudit/`), `CITATION.cff`, and `THIRD_PARTY_NOTICES.md`.
