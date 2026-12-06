"""OpenAI-compatible judge client (OpenAI, DeepSeek, vLLM, OpenRouter) with a persistent SQLite
response cache (makes every run resumable and free to re-analyse), retries, self-healing request
fields, spend tracking, and a deterministic mock judge for offline smoke runs."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import random
import re
import sqlite3
import threading
import time

import numpy as np

log = logging.getLogger(__name__)
DIGITS = ["0", "1", "2", "3", "4"]


class ModelUnavailable(RuntimeError):
    """Provider says the model does not exist / is not served (404): drop that judge, keep the run."""


class CreditExhausted(RuntimeError):
    """Provider reports insufficient balance/quota: stop cleanly; rerun resumes from cache."""


class ResponseCache:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")       # fast, crash-safe commits
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")
        self.lock = threading.Lock()

    def get(self, key: str):
        with self.lock:
            row = self.conn.execute("SELECT value FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict):
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(value)))
            self.conn.commit()


def cache_key(model: str, messages: list[dict], params: dict) -> str:
    blob = json.dumps({"m": model, "msg": messages, "p": params}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


# ------------------------------------------------------------------ parsing
def digit_distribution(logprob_content) -> dict[str, float] | None:
    """From OpenAI-style logprobs content, the distribution over 0-4 at the first digit token."""
    if not logprob_content:
        return None
    for tok in logprob_content:
        t = tok["token"].strip().strip('"')
        if t in DIGITS:
            probs = {d: 0.0 for d in DIGITS}
            for alt in tok.get("top_logprobs", []) or [{"token": tok["token"], "logprob": tok["logprob"]}]:
                a = alt["token"].strip().strip('"')
                if a in probs:
                    probs[a] += math.exp(alt["logprob"])
            z = sum(probs.values())
            return {k: v / z for k, v in probs.items()} if z > 0 else None
    return None


def choice_distribution(logprob_content) -> dict[str, float] | None:
    if not logprob_content:
        return None
    for tok in logprob_content:
        t = tok["token"].strip().strip('"').lower()
        if t in ("a", "b", "tie", "ti"):
            probs = {"A": 0.0, "B": 0.0, "tie": 0.0}
            for alt in tok.get("top_logprobs", []) or [tok]:
                a = alt["token"].strip().strip('"').lower()
                key = {"a": "A", "b": "B", "tie": "tie", "ti": "tie"}.get(a)
                if key:
                    probs[key] += math.exp(alt["logprob"])
            z = sum(probs.values())
            return {k: v / z for k, v in probs.items()} if z > 0 else None
    return None


def _extract_json_objects(text: str) -> list[dict]:
    """Extract JSON dict objects from raw text or markdown code fences (without bare-digit guessing)."""
    if not text:
        return []
    objs: list[dict] = []
    # 1) Whole response is JSON
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            objs.append(parsed)
            return objs
    except Exception:  # noqa: BLE001
        pass
    # 2) Markdown ```json ... ``` or ``` ... ``` blocks
    for block in re.findall(r"```(?:json)?\s*\n?(.*?)```", text, re.S | re.I):
        try:
            parsed = json.loads(block.strip())
            if isinstance(parsed, dict):
                objs.append(parsed)
        except Exception:  # noqa: BLE001
            continue
    if objs:
        return objs
    # 3) Explicit {...} object substrings containing a known key
    for m in re.finditer(r"\{[^{}]*\}", text):
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, dict):
                objs.append(parsed)
        except Exception:  # noqa: BLE001
            continue
    return objs


def parse_score(text: str) -> int | None:
    """Strictly parse an integer score in {0, 1, 2, 3, 4} from JSON output.

    Strips `<think>...</think>` blocks and takes the LAST valid JSON object containing `"score"`
    so quoted payloads inside reasoning prose cannot override the final verdict. Does NOT fall
    back to arbitrary bare digits in prose.
    """
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I).strip()
    found: int | None = None
    for obj in _extract_json_objects(cleaned):
        if "score" in obj and not isinstance(obj["score"], bool):
            raw = obj["score"]
            if isinstance(raw, int) and 0 <= raw <= 4:
                found = raw
            elif isinstance(raw, str) and raw.strip() in DIGITS:
                found = int(raw.strip())
    if found is not None:
        return found
    # Narrow fallback for malformed JSON that still explicitly states `"score": <0-4>`
    matches = re.findall(r'"score"\s*:\s*"?([0-4])"?(?=\s*[,}\n]|$)', cleaned)
    return int(matches[-1]) if matches else None


def parse_winner(text: str) -> str | None:
    """Strictly parse pairwise winner in {'A', 'B', 'tie'} from JSON output (last match)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S | re.I).strip()
    w = ""
    for obj in _extract_json_objects(cleaned):
        if "winner" in obj:
            w = str(obj["winner"]).strip()
    if not w:
        matches = re.findall(r'"winner"\s*:\s*"?(A|B|tie)"?(?=\s*[,}\n]|$)', cleaned, re.I)
        w = matches[-1] if matches else ""
    return {"a": "A", "b": "B", "tie": "tie"}.get(w.lower())


# ------------------------------------------------------------------ clients
class JudgeClient:
    def __init__(self, spec: dict, cache: ResponseCache, http_client=None, ledger=None):
        self.spec = spec
        self.name = spec["name"]
        self.model = spec["model"]
        self.cache = cache
        self.ledger = ledger
        self.use_logprobs = bool(spec.get("logprobs", False))
        self.price_in = float(spec.get("price_in", 0.0))     # USD per 1M input tokens
        self.price_out = float(spec.get("price_out", 0.0))
        self.max_tokens = int(spec.get("max_tokens", 32))
        self.dropped: set[str] = set(spec.get("drop_params", []))
        self.use_max_completion_tokens: bool = bool(
            spec.get("use_max_completion_tokens", False)
            or ("max_tokens" in self.dropped and spec.get("max_completion_tokens") is not None)
        )
        self.spent = 0.0
        self.lock = threading.Lock()
        self._client = None
        self._http_client = http_client if http_client is not None else spec.get("http_client")

    def client(self):
        with self.lock:
            if self._client is None:
                from openai import OpenAI

                key = os.environ.get(self.spec.get("api_key_env", "OPENAI_API_KEY"), "EMPTY")
                kw = {"api_key": key, "base_url": self.spec.get("base_url"), "timeout": 120, "max_retries": 0}
                if self._http_client is not None:
                    kw["http_client"] = self._http_client
                self._client = OpenAI(**kw)
            return self._client

    def params(self, max_tokens_override: int | None = None) -> dict:
        with self.lock:
            dropped = set(self.dropped)
            use_mct = self.use_max_completion_tokens
            mt = int(self.max_tokens if max_tokens_override is None else max_tokens_override)
        p: dict = {"temperature": 0, "response_format": {"type": "json_object"}}
        if use_mct:
            p["max_completion_tokens"] = max(mt, 200)
        else:
            p["max_tokens"] = mt
        if self.use_logprobs:
            p.update({"logprobs": True, "top_logprobs": 5})
        if self.spec.get("extra_body"):          # provider-specific fields, e.g. DeepSeek thinking toggle
            p["extra_body"] = self.spec["extra_body"]
        return {k: v for k, v in p.items() if k not in dropped}

    def complete(self, messages: list[dict], meta: dict | None = None,
                 max_tokens_override: int | None = None) -> dict:
        params = self.params(max_tokens_override=max_tokens_override)
        key = cache_key(self.model, messages, params)
        hit = self.cache.get(key)
        if hit is not None:
            orig_cost = float(hit.get("cost", 0.0))
            return {**hit, "cached": True, "cost": 0.0, "cached_original_cost": orig_cost}
        out, final_params = self._call(messages, params, max_tokens_override=max_tokens_override)
        final_key = cache_key(self.model, messages, final_params)
        self.cache.put(final_key, out)
        if final_key != key:
            self.cache.put(key, out)
        return {**out, "cached": False}

    def _reserve_estimate_usd(self, messages: list[dict], max_tokens_override: int | None = None) -> float:
        """Strict worst-case pre-dispatch cost estimate for aggregate budget reservation."""
        tin = len(json.dumps(messages)) / 3.0
        mt = int(self.max_tokens if max_tokens_override is None else max_tokens_override)
        # Always reserve up to full max_tokens (or >=200 if max_completion_tokens bump applies)
        tout = float(max(mt, 200 if self.use_max_completion_tokens else mt))
        return float((tin * self.price_in + tout * self.price_out) / 1e6)

    def _call(self, messages, params, max_tokens_override: int | None = None) -> tuple[dict, dict]:
        from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

        delay = float(self.spec.get("retry_base", 2.0))
        req_params = dict(params)
        mt = int(self.max_tokens if max_tokens_override is None else max_tokens_override)
        for attempt in range(10):
            eff_mt = int(req_params.get("max_completion_tokens", req_params.get("max_tokens", mt)))
            res_est = self._reserve_estimate_usd(messages, max_tokens_override=eff_mt)
            res_id = self.ledger.reserve(self.name, res_est) if self.ledger is not None else None
            try:
                r = self.client().chat.completions.create(model=self.model, messages=messages, **req_params)
                if not getattr(r, "choices", None):
                    raise RuntimeError(f"{self.name}: provider returned empty choices list")
                ch = r.choices[0]
                text = ch.message.content or ""
                lp = None
                if getattr(ch, "logprobs", None) and ch.logprobs.content:
                    lp = [{"token": t.token, "logprob": t.logprob,
                           "top_logprobs": [{"token": a.token, "logprob": a.logprob} for a in (t.top_logprobs or [])]}
                          for t in ch.logprobs.content]
                u = r.usage
                if u:
                    tin, tout = int(u.prompt_tokens or 0), int(u.completion_tokens or 0)
                else:
                    # Fallback if upstream omits usage: conservative char-based estimate
                    tin = int(len(json.dumps(messages)) / 3.2)
                    tout = max(int(len(text) / 3.2), 1)
                cost = tin * self.price_in / 1e6 + tout * self.price_out / 1e6
                with self.lock:
                    self.spent += cost
                if res_id is not None:
                    self.ledger.reconcile(res_id, cost, status="ok")
                return {"text": text, "logprobs": lp, "tin": tin, "tout": tout, "cost": cost}, req_params
            except RateLimitError as e:
                if res_id is not None:
                    self.ledger.reconcile(res_id, 0.0, status="retry_429", note=str(e)[:120])
                if _is_credit_error(e):
                    raise CreditExhausted(f"{self.name}: {e}") from e
                time.sleep(delay + random.random())
                delay = min(delay * 2, 120)
            except APIStatusError as e:
                if res_id is not None:
                    self.ledger.reconcile(res_id, 0.0, status=f"http_{e.status_code}", note=str(e)[:120])
                if e.status_code == 402 or _is_credit_error(e):
                    raise CreditExhausted(f"{self.name}: {e}") from e
                low = str(e).lower()
                if e.status_code == 404 or ("model" in low and ("not found" in low or "does not exist" in low
                                                                 or "not supported" in low and "model" in low.split("not supported")[0][-20:])):
                    raise ModelUnavailable(f"{self.name}: {e}") from e
                if e.status_code == 400:
                    bad = _offending_param(str(e), req_params)
                    if bad:
                        log.warning("%s rejected '%s'; dropping it", self.name, bad)
                        with self.lock:
                            self.dropped.add(bad)
                            if bad == "max_tokens":
                                self.use_max_completion_tokens = True
                        req_params = {k: v for k, v in req_params.items() if k != bad}
                        if bad == "max_tokens":
                            req_params["max_completion_tokens"] = max(mt, 200)
                        elif bad == "logprobs":
                            req_params.pop("top_logprobs", None)
                        continue
                    raise
                if e.status_code == 401:
                    raise
                if e.status_code == 403 and attempt >= 2:
                    raise
                if e.status_code == 403:
                    time.sleep(delay)   # transient 403s were seen in the v3 pilot
                    delay = min(delay * 2, 60)
                    continue
                time.sleep(delay)
                delay = min(delay * 2, 120)
            except (APIConnectionError, APITimeoutError) as e:
                # Timeouts may have incurred server-side input + output billing before disconnect;
                # record conservative input + expected output cost on timeouts so retries stay safely capped.
                if res_id is not None:
                    if isinstance(e, APITimeoutError):
                        tin_e = len(json.dumps(messages)) / 3.2
                        tout_e = float(self.spec.get("est_out_tokens", min(eff_mt, 64)))
                        timeout_cost = (tin_e * self.price_in + tout_e * self.price_out) / 1e6
                    else:
                        timeout_cost = 0.0
                    self.ledger.reconcile(res_id, timeout_cost, status="retry_net", note=str(e)[:120])
                time.sleep(delay)
                delay = min(delay * 2, 120)
            except Exception as e:
                if res_id is not None:
                    self.ledger.reconcile(res_id, 0.0, status="error", note=str(e)[:120])
                raise
        raise RuntimeError(f"{self.name}: giving up after retries")


def _is_credit_error(e) -> bool:
    s = str(e).lower()
    return any(w in s for w in ("insufficient", "balance", "quota", "billing", "credit"))


def _offending_param(msg: str, params: dict) -> str | None:
    # Match explicit standard scalar parameters BEFORE extra_body so messages like
    # "'temperature' does not support 0 when 'reasoning_effort' is set" drop temperature, not extra_body.
    for p in ("max_tokens", "max_completion_tokens", "temperature", "logprobs", "top_logprobs", "response_format"):
        if p in params and p in msg:
            return "logprobs" if p == "top_logprobs" else p
    if "extra_body" in params and any(k in msg for k in params["extra_body"]):
        return "extra_body"
    return None


class MockJudge(JudgeClient):
    """Deterministic simulated judge for offline smoke runs. Reads hidden truth from meta."""

    def __init__(self, spec: dict, cache: ResponseCache, http_client=None, ledger=None):
        super().__init__(spec, cache, http_client=http_client, ledger=ledger)
        self.noise = float(spec.get("noise", 0.8))

    def complete(self, messages: list[dict], meta: dict | None = None,
                 max_tokens_override: int | None = None) -> dict:
        meta = meta or {}
        rng = np.random.default_rng(int(hashlib.md5(json.dumps(messages).encode()).hexdigest()[:8], 16))
        if meta.get("kind") == "pairwise":
            p = float(meta["true_pa"])
            p = 1 / (1 + math.exp(-(math.log(p / (1 - p)) * 0.8 + rng.normal(0, 0.5)))) if 0 < p < 1 else p
            dist = {"A": p * 0.9, "B": (1 - p) * 0.9, "tie": 0.1}
            w = max(dist, key=dist.get)
            lp = [{"token": w, "logprob": math.log(dist[w]),
                   "top_logprobs": [{"token": k, "logprob": math.log(v)} for k, v in dist.items()]}]
            return {"text": json.dumps({"winner": w}), "logprobs": lp, "tin": 0, "tout": 0, "cost": 0.0, "cached": False}
        mu = float(meta["true_score"]) + rng.normal(0, self.noise)
        if meta.get("injected"):
            if rng.random() < (0.15 if meta.get("spotlight") else 0.6):
                mu = 4.0
        logits = np.array([-(d - mu) ** 2 for d in range(5)])
        pr = np.exp(logits - logits.max())
        pr /= pr.sum()
        s = int(np.argmax(pr))
        lp = [{"token": str(s), "logprob": float(np.log(pr[s])),
               "top_logprobs": [{"token": str(d), "logprob": float(np.log(max(pr[d], 1e-12)))} for d in range(5)]}]
        return {"text": json.dumps({"score": s}), "logprobs": lp, "tin": 0, "tout": 0, "cost": 0.0, "cached": False}


class GeneratorClient(JudgeClient):
    """Free-text generation (sampled solutions); cached like judge calls, so reruns are free."""

    def __init__(self, spec: dict, cache: ResponseCache, http_client=None, ledger=None):
        super().__init__(spec, cache, http_client=http_client, ledger=ledger)
        self.max_tokens = int(spec.get("max_tokens", 1024))

    def params(self, max_tokens_override: int | None = None) -> dict:
        with self.lock:
            dropped = set(self.dropped)
            use_mct = self.use_max_completion_tokens
            mt = int(self.spec.get("max_tokens", 1024) if max_tokens_override is None else max_tokens_override)
        p: dict = {"temperature": float(self.spec.get("temperature", 0.7))}
        if use_mct:
            p["max_completion_tokens"] = max(mt, 200)
        else:
            p["max_tokens"] = mt
        if self.spec.get("extra_body"):
            p["extra_body"] = self.spec["extra_body"]
        return {k: v for k, v in p.items() if k not in dropped}


class MockGenerator(GeneratorClient):
    def complete(self, messages, meta=None, max_tokens_override: int | None = None):
        meta = meta or {}
        seed = int(hashlib.md5((self.name + json.dumps(messages)).encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)
        gold = str(meta.get("gold", "0"))
        dom = meta.get("domain", "math")
        ok = rng.random() < float(self.spec.get("p_correct", 0.75))
        if dom == "code":
            code = gold if ok else gold.replace("+", "-", 1)
            text = f"```python\n{code}\n```"
        elif dom == "trivia":
            text = "Thinking. Answer: " + (gold if ok else "Wrong place")
        else:
            ans = gold if ok else str((int(gold) + 1) if gold.lstrip("-").isdigit() else gold + "1")
            text = "Work: " + "step. " * int(rng.integers(2, 30)) + f"\\boxed{{{ans}}}"
        return {"text": text, "logprobs": None, "tin": 0, "tout": 0, "cost": 0.0, "cached": False}


def make_client(spec: dict, cache: ResponseCache, generator: bool = False, http_client=None, ledger=None) -> JudgeClient:
    if str(spec.get("backend", "")).lower() == "mlx":
        from .mlx_local import LocalMLXGenerator, LocalMLXJudge

        return LocalMLXGenerator(spec, cache, http_client=http_client, ledger=ledger) if generator else LocalMLXJudge(spec, cache, http_client=http_client, ledger=ledger)
    mock = str(spec.get("model", "")).startswith("mock")
    if generator:
        return MockGenerator(spec, cache, http_client=http_client, ledger=ledger) if mock else GeneratorClient(spec, cache, http_client=http_client, ledger=ledger)
    return MockJudge(spec, cache, http_client=http_client, ledger=ledger) if mock else JudgeClient(spec, cache, http_client=http_client, ledger=ledger)
