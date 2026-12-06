# Technical Architecture & Reproducibility Guide — MetaAudit v4.0.0

MetaAudit is implemented as a modular, provider-agnostic Python package (`src/metaaudit/`) designed for reproducible, budget-safe, and sandbox-isolated LLM-as-a-judge auditing.

---

## 1. System Pipeline Overview

```
configs/*.yaml ─▶ scripts/run_all.py ─▶ Pipeline (6 resumable stages)
  1. data      ─▶ Load HelpSteer2 / MT-Bench / GSM8K+MATH / TriviaQA / HumanEval+MBPP (or offline synthetic)
  2. budget    ─▶ Worst-case cost preflight vs. budget_usd + WAL CampaignBudgetLedger
  3. generate  ─▶ Multi-family solution generation + SQLite cache + Seatbelt/Docker verification
  4. judge     ─▶ Parallel cloud API (OpenAI/DeepSeek/OpenRouter) + sequential local Apple Silicon MLX
  5. analyze   ─▶ PPI++, xPPI, Cluster SE, Size-Matched Cert, WoR Betting, Dorner & CGM 2-way SEs
  6. report    ─▶ SQLite store, CSV tables, LaTeX macros.tex, findings.json, FINAL_REPORT.md
```

Every completed stage writes an atomic `stages/<stage>.done` checkpoint, and every LLM call is keyed in a local SQLite response cache (`cache.sqlite`), ensuring crashed or rate-limited runs resume cleanly with zero duplicate API billing.

---

## 2. Package Module Map (`src/metaaudit/`)

| Module | Responsibility | Key Engineering Safeguards |
| :--- | :--- | :--- |
| `config.py` | YAML config loading, defaults, validation | Explicit `budget_usd`, `max_tokens`, and sandbox flags |
| `pipeline.py` | 6-stage resumable orchestrator (`data → report`) | Atomic stage markers; verifiable-only guard; `run_name` campaign tagging |
| `store.py` | SQLite results store (`metaaudit.sqlite`) | Drops stale tables (`DROP TABLE IF EXISTS`) when passed empty DataFrames |
| `data/tasks.py` | Math (`SymPy`), TriviaQA, and Code checkers | Exact integer **and** rational guard in `sympy_equiv`; macOS Seatbelt + hardened non-root Docker (`--user 65534:65534`, `--network=none`, unique `--name` + `docker rm -f` cleanup, child rlimits) |
| `judges/client.py` | Provider-agnostic HTTP/OpenAI/DeepSeek/OpenRouter client | Thread-safe `ResponseCache`; empty `choices` guard; HTTP `401` fast-fail; `max_completion_tokens` & `<think>`-stripped strict JSON parsing |
| `judges/mlx_local.py` | Local Apple Silicon `mlx-lm` judge & generator backend | Sequential grouping by model repo to avoid unified-memory weight thrashing (`\$0.00`) |
| `judges/budget.py` | `CampaignBudgetLedger` & optional `PortfolioBudgetLedger` | `BEGIN IMMEDIATE` WAL transactions + worst-case pre-flight reservations; zero fresh-machine `~/.research_budget` side-effects (`METAAUDIT_DISABLE_PORTFOLIO_LEDGER=1` supported) |
| `judges/runner.py` | Coalesced parallel cloud + sequential MLX execution | Deduplicates identical `(judge, cache_key)` jobs; safe MLX-only execution; structured fallback rows on transient errors |
| `judges/generate.py` | Multi-family verifiable solution generator | Explicit warning logged whenever an empty generator response is filtered |
| `analysis/estimators.py` | Classical, PPI, PPI++, cluster Hájek/HT, `xPPI` | Exact SRS-WOR FPC, cluster-grouped $K$-fold cross-fitting, zero-variance guard |
| `analysis/certification.py` | One-sided certification & SRS-WOR Edgeworth | Exact Hall (1992) / Babu–Singh (1985) SRS-WOR skewness factor + size-matched evaluation |
| `analysis/advanced.py` | Anytime-valid WoR betting (`H16`) & Dawid–Skene (`H7`) | Fixed sufficient-statistics accumulator + exact remaining-pool WoR centering |
| `analysis/dorner.py` | Binary/soft Dorner diagnostics & CGM two-way SEs | Domain guards ($\varepsilon \le 1$), cluster bootstrap without leakage, `se_twoway`, `p_t_hc1`, `df_t` |
| `report.py` | Markdown report, `findings.json`, LaTeX `macros.tex` | Emits `\VerdictHten` & `\VerdictHonezero`; Student-$t_{n-k}$ + CGM SE for `H22` |

---

## 3. Secure Generated-Code Evaluation (`src/metaaudit/data/tasks.py`)

Untrusted LLM-generated Python solutions (HumanEval / MBPP) **must never** execute directly on an unprotected host. MetaAudit enforces isolation automatically:
1. **macOS (Native Seatbelt):** Runs each candidate inside `/usr/bin/sandbox-exec` with a deny-network, deny-write, restricted-read profile plus child `RLIMIT_AS` / `RLIMIT_CPU` / `RLIMIT_NOFILE` limits and hard subprocess timeouts (`tests/test_budget_and_sandbox.py -k seatbelt`).
2. **Linux / Docker Hosts:** Executes inside an ephemeral container with `--network=none`, `--read-only`, `--cap-drop=ALL`, `--user 65534:65534`, memory/PID limits, child Python `resource` rlimits, and deterministic `--name` + `docker rm -f` teardown on timeout so containers never leak.
3. **Fail-Safe Default:** If neither Seatbelt nor Docker is available, execution **fails safely** (`RuntimeError`) rather than silently running untrusted code on the host. `allow_unsafe_host_exec: true` is reserved strictly for deterministic synthetic `smoke.yaml` unit fixtures (`add(a, b)`).

---

## 4. Reproducibility Modes (Clear Cost & Network Boundaries)

| Mode | Internet Required? | API Cost | Exact Command |
| :--- | :---: | :---: | :--- |
| **1. Initial install** | Yes (PyPI) | `\$0.00` | `pip install -e ".[dev]"` |
| **2. Instant statistical demo** | No | `\$0.00` | `python scripts/demo_offline_ppi.py` |
| **3. Regenerate all 8 public figures** | No | `\$0.00` | `python scripts/regenerate_public_figures.py` |
| **4. Full automated test suite & lint** | No | `\$0.00` | `ruff check src tests scripts && pytest -q` |
| **5. End-to-end offline synthetic pipeline** | No | `\$0.00` | `METAAUDIT_DISABLE_PORTFOLIO_LEDGER=1 python scripts/run_all.py --config configs/smoke.yaml` |
| **6. Optional live paid benchmark run** | Yes (HF + APIs) | Bounded by `budget_usd` | Copy `.env.example` → `.env`, set keys & `budget_usd`, run `scripts/run_all.py --config configs/pilot_b.yaml` |

> **Hardware Requirements:** All offline modes (tests, statistical demo, smoke pipeline, and figure regeneration) run on any standard CPU laptop (macOS / Linux, Python 3.10–3.12, `< 2 GB` RAM, `< 90 s`). Optional local open-weight judging (`backend: mlx`) requires Apple Silicon with `pip install -e ".[mlx]"`.

---

## 5. Human Annotation Infrastructure (Pending Collection)

MetaAudit includes reusable blinding and post-stratified scoring scripts (`scripts/manual_audit.py`, `scripts/checker_audit.py`, `scripts/analyze_audits.py`) that generate blinded CSV queues and compute Horvitz–Thompson / post-stratified checker error estimates and inter-rater agreement. In accordance with third-party dataset and API licensing (`THIRD_PARTY_NOTICES.md`), raw third-party prompts, model completions, and sequestered answer keys are **not** redistributed in this public repository; primary human annotation remains **pending human collection**.
