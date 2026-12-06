"""Native Apple Silicon (MLX) local open-weight inference backend ($0.00 API cost).

Provides drop-in `LocalMLXJudge` and `LocalMLXGenerator` clients compatible with
`ResponseCache`, `parse_logprob_score`, `parse_score`, and the full MetaAudit pipeline:
  - Keeps at most one 4-bit model resident in unified GPU memory at a time (auto-evicts on model switch).
  - Supports native Qwen3 `enable_thinking` toggling for true open-weight reasoning-vs-non-reasoning twins.
  - Emits OpenAI-compatible top-5 token logprobs on every generated token when `logprobs=True`.
  - Records `cost = 0.0` and caches every response deterministically in `cache.sqlite`."""
from __future__ import annotations

import gc
import logging
import threading
from typing import Any

from .client import GeneratorClient, JudgeClient, ResponseCache, cache_key

log = logging.getLogger(__name__)

_MLX_LOCK = threading.Lock()
_LOADED_KEY: str | None = None
_LOADED_PAIR: tuple[Any, Any] | None = None


def _get_mlx_model(repo_id: str) -> tuple[Any, Any]:
    """Load `repo_id` on Metal GPU, evicting any previously loaded model to cap peak RAM."""
    global _LOADED_KEY, _LOADED_PAIR
    if _LOADED_KEY == repo_id and _LOADED_PAIR is not None:
        return _LOADED_PAIR
    import mlx.core as mx
    from mlx_lm import load

    if _LOADED_PAIR is not None:
        log.info("MLX evicting %s before loading %s", _LOADED_KEY, repo_id)
        _LOADED_PAIR = None
        _LOADED_KEY = None
        gc.collect()
        mx.clear_cache()

    log.info("MLX loading local open-weight model: %s", repo_id)
    model, tokenizer = load(repo_id)
    _LOADED_KEY = repo_id
    _LOADED_PAIR = (model, tokenizer)
    return model, tokenizer


def _format_chat_prompt(tokenizer: Any, messages: list[dict], enable_thinking: bool | None) -> str:
    """Apply chat template safely across Qwen3 (with enable_thinking), Gemma-3, and Llama families."""
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        try:
            return tokenizer.apply_chat_template(messages, **kwargs)
        except Exception:
            pass
    except Exception:
        pass
    # Fallback for templates that reject explicit system role: merge system into first user turn
    merged: list[dict] = []
    sys_buf = []
    for m in messages:
        if m.get("role") == "system":
            sys_buf.append(str(m.get("content", "")))
        else:
            content = str(m.get("content", ""))
            if sys_buf and m.get("role") == "user":
                content = "\n\n".join(sys_buf) + "\n\n" + content
                sys_buf = []
            merged.append({"role": m.get("role", "user"), "content": content})
    kwargs.pop("enable_thinking", None)
    return tokenizer.apply_chat_template(merged, **kwargs)


def _mlx_generate_one(
    repo_id: str,
    messages: list[dict],
    *,
    max_tokens: int,
    temperature: float,
    want_logprobs: bool,
    enable_thinking: bool | None,
) -> dict:
    import mlx.core as mx
    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler

    with _MLX_LOCK:
        model, tokenizer = _get_mlx_model(repo_id)
        prompt = _format_chat_prompt(tokenizer, messages, enable_thinking=enable_thinking)
        sampler = make_sampler(temp=float(temperature))
        pieces: list[str] = []
        lp_list: list[dict] | None = [] if want_logprobs else None
        tin = tout = 0
        for resp in stream_generate(model, tokenizer, prompt=prompt, max_tokens=int(max_tokens), sampler=sampler):
            pieces.append(resp.text)
            tin = int(resp.prompt_tokens)
            tout = int(resp.generation_tokens)
            if lp_list is not None and resp.logprobs is not None:
                vec = resp.logprobs
                # Top-5 token indices & logprobs in exact OpenAI logprobs schema
                k = min(5, int(vec.shape[-1]))
                top_idx = mx.argpartition(-vec, k - 1)[:k]
                top_vals = vec[top_idx]
                mx.eval(top_idx, top_vals)
                idx_py = top_idx.tolist()
                val_py = top_vals.tolist()
                pairs = sorted(zip(idx_py, val_py), key=lambda kv: kv[1], reverse=True)
                tok_str = tokenizer.decode([int(resp.token)])
                tok_lp = float(vec[int(resp.token)].item())
                lp_list.append({
                    "token": tok_str,
                    "logprob": tok_lp,
                    "top_logprobs": [
                        {"token": tokenizer.decode([int(ti)]), "logprob": float(tv)}
                        for ti, tv in pairs
                    ],
                })
        return {
            "text": "".join(pieces),
            "logprobs": lp_list,
            "tin": tin,
            "tout": tout,
            "cost": 0.0,
        }


class LocalMLXJudge(JudgeClient):
    """Local Apple Silicon MLX judge ($0.00 API cost, optional exact top-5 token logprobs)."""

    def __init__(self, spec: dict, cache: ResponseCache, http_client=None, ledger=None):
        super().__init__(spec, cache, http_client=http_client, ledger=ledger)
        self.price_in = 0.0
        self.price_out = 0.0
        self.max_workers = int(spec.get("max_workers", 1))
        self.enable_thinking = spec.get("enable_thinking", bool(spec.get("reasoning", False)))

    def params(self, max_tokens_override: int | None = None) -> dict:
        mt = int(self.max_tokens if max_tokens_override is None else max_tokens_override)
        return {
            "backend": "mlx",
            "temperature": float(self.spec.get("temperature", 0.0)),
            "max_tokens": mt,
            "logprobs": bool(self.use_logprobs),
            "enable_thinking": self.enable_thinking,
        }

    def complete(self, messages: list[dict], meta: dict | None = None, max_tokens_override: int | None = None) -> dict:
        params = self.params(max_tokens_override=max_tokens_override)
        key = cache_key(self.model, messages, params)
        hit = self.cache.get(key)
        if hit is not None:
            return {**hit, "cached": True, "cost": 0.0, "cached_original_cost": 0.0}
        out = _mlx_generate_one(
            self.model,
            messages,
            max_tokens=params["max_tokens"],
            temperature=params["temperature"],
            want_logprobs=params["logprobs"],
            enable_thinking=params["enable_thinking"],
        )
        self.cache.put(key, out)
        return {**out, "cached": False}


class LocalMLXGenerator(GeneratorClient):
    """Local Apple Silicon MLX generator ($0.00 API cost, cached in SQLite)."""

    def __init__(self, spec: dict, cache: ResponseCache, http_client=None, ledger=None):
        super().__init__(spec, cache, http_client=http_client, ledger=ledger)
        self.price_in = 0.0
        self.price_out = 0.0
        self.max_workers = int(spec.get("max_workers", 1))
        self.enable_thinking = spec.get("enable_thinking", False)

    def params(self, max_tokens_override: int | None = None) -> dict:
        mt = int(self.max_tokens if max_tokens_override is None else max_tokens_override)
        return {
            "backend": "mlx",
            "temperature": float(self.spec.get("temperature", 0.7)),
            "max_tokens": mt,
            "enable_thinking": self.enable_thinking,
        }

    def complete(self, messages: list[dict], meta: dict | None = None, max_tokens_override: int | None = None) -> dict:
        params = self.params(max_tokens_override=max_tokens_override)
        key = cache_key(self.model, messages, params)
        hit = self.cache.get(key)
        if hit is not None:
            return {**hit, "cached": True, "cost": 0.0, "cached_original_cost": 0.0}
        out = _mlx_generate_one(
            self.model,
            messages,
            max_tokens=params["max_tokens"],
            temperature=params["temperature"],
            want_logprobs=False,
            enable_thinking=params["enable_thinking"],
        )
        self.cache.put(key, out)
        return {**out, "cached": False}
