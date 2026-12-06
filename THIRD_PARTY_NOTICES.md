# Third-Party Notices, Benchmark Licenses & Data Redistribution Policy

MetaAudit source code is licensed under the **MIT License** (`LICENSE`).
MetaAudit **does not redistribute** raw third-party benchmark texts or raw third-party LLM API completions inside this repository. Users reproduce experiments by fetching upstream datasets directly from their authoritative sources under each dataset's respective license and by supplying their own API credentials or local open-weight models.

## 1. Upstream Evaluation Benchmarks (Fetched Dynamically via HuggingFace `datasets`)

| Dataset | Upstream Identifier | Verified License (HF Card) | Redistribution Policy in MetaAudit |
|---|---|---|---|
| **HelpSteer2** | `nvidia/HelpSteer2` | **CC-BY-4.0** | Not bundled; fetched directly from HuggingFace. Attribution to NVIDIA HelpSteer2 authors required if derived prompt/response text is shared. |
| **MT-Bench Human Judgments** | `lmsys/mt_bench_human_judgments` | **CC-BY-4.0** | Not bundled; fetched directly from HuggingFace. Attribution to LMSYS Org required if raw pairwise text is shared. |
| **GSM8K** | `openai/gsm8k` | **MIT** | Not bundled; fetched directly from HuggingFace. |
| **MATH (Hendrycks)** | `EleutherAI/hendrycks_math` | **MIT** | Not bundled; fetched directly from HuggingFace. |
| **TriviaQA** | `mandarjoshi/trivia_qa` | **`unknown`** *(UW notes it does not own copyright of underlying questions/documents)* | **Strictly NOT redistributed** (raw questions and passages are never included in this repository or public release bundles). |
| **MBPP** | `google-research-datasets/mbpp` | **CC-BY-4.0** | Not bundled; fetched directly from HuggingFace. |
| **HumanEval** | `openai/openai_humaneval` | **MIT** | Not bundled; fetched directly from HuggingFace. |

## 2. Third-Party Model & API Provider Outputs

Live experiments invoked commercial and open-weight models via OpenAI, DeepSeek, and OpenRouter (`gpt-4o-mini`, `gpt-4.1-mini`, `gpt-5-nano`, `deepseek-v4-flash`, `google/gemini-2.5-flash-lite`, `qwen/qwen3-30b-a3b`). Raw API completions (`cache.sqlite`, `vitems.pkl`) are **excluded** from public release to respect provider Terms of Service and benchmark copyright restrictions. Only aggregate numerical statistics, evaluation tables, figures, and MIT-licensed code are published.

## 3. Core Scientific & Theoretical Attribution

MetaAudit builds upon and empirically evaluates established statistical and evaluation methodology:
- **Design-based finite-population difference & ratio estimation:** Särndal, Swensson & Wretman (1992).
- **Prediction-Powered Inference (PPI / PPI++ / Cross-Prediction / Active Inference):** Angelopoulos et al. (2023a, 2023b); Zrnić & Candès (2024a, 2024b).
- **Anytime-valid betting confidence sequences:** Waudby-Smith & Ramdas (2024, JRSS-B).
- **Finite-population Studentized Edgeworth expansions:** Babu & Singh (1985); Hall (1992); Bloznelis & Götze (2001).
- **Verification–generation asymmetry bounds ($\tau \le (1-\rho^2)^{-1}$, $\tau \le 2/\varepsilon$):** Dorner, Nastl & Hardt (ICLR 2025 Oral, `arXiv:2410.13341`).
- **Worst-case missingness bounds:** Manski (1990).
- **Annotator reliability latent-class EM:** Dawid & Skene (1979).
