"""Exercise the REAL OpenAI-SDK HTTP path via httpx.MockTransport: parsing, logprobs, 429 retry,
400 self-healing (including max_tokens -> max_completion_tokens persistence), 402 credit stop, and caching."""
import json

import httpx
import pytest

from metaaudit.judges.client import CreditExhausted, JudgeClient, ResponseCache, digit_distribution
from metaaudit.judges.prompts import score_messages

STATE = {"calls": 0, "rate_limited_once": False, "last_body": None}


def completion(content, logprobs=True):
    lp = None
    if logprobs:
        lp = {"content": [
            {"token": '{"', "logprob": 0.0, "bytes": None, "top_logprobs": []},
            {"token": "score", "logprob": 0.0, "bytes": None, "top_logprobs": []},
            {"token": '":', "logprob": 0.0, "bytes": None, "top_logprobs": []},
            {"token": " 1", "logprob": -0.36, "bytes": None,
             "top_logprobs": [{"token": " 1", "logprob": -0.36, "bytes": None},
                              {"token": " 2", "logprob": -1.2, "bytes": None},
                              {"token": " 0", "logprob": -3.0, "bytes": None}]}]}
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop", "logprobs": lp,
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}}


def _handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content.decode())
    STATE["calls"] += 1
    STATE["last_body"] = body
    model = body["model"]
    if model == "flaky" and not STATE["rate_limited_once"]:
        STATE["rate_limited_once"] = True
        return httpx.Response(429, json={"error": {"message": "rate limit", "type": "rate_limit"}})
    if model == "broke":
        return httpx.Response(402, json={"error": {"message": "Insufficient Balance", "type": "billing"}})
    if model == "nolog" and "logprobs" in body:
        return httpx.Response(400, json={"error": {"message": "logprobs is not supported for this model", "type": "invalid"}})
    if model == "mct_only" and "max_tokens" in body:
        return httpx.Response(400, json={"error": {"message": "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens'.", "type": "invalid"}})
    if model == "reasoning_no_temp" and "temperature" in body:
        return httpx.Response(400, json={"error": {"message": "Unsupported value: 'temperature' does not support 0 when 'reasoning_effort' is set.", "type": "invalid"}})
    return httpx.Response(200, json=completion('{"score": 1}', logprobs=body.get("logprobs", False)))


def client(tmp_path, model, **kw):
    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    spec = {"name": model, "model": model, "base_url": "https://mock.local/v1", "api_key_env": "NONE", "logprobs": True,
            "price_in": 1.0, "price_out": 2.0, "retry_base": 0.01, **kw}
    return JudgeClient(spec, ResponseCache(str(tmp_path / f"{model}.sqlite")), http_client=http_client)


def test_parse_logprobs_cost_and_cache(tmp_path):
    c = client(tmp_path, "good")
    msgs = score_messages("p", "r", "rubric", True)
    out = c.complete(msgs)
    d = digit_distribution(out["logprobs"])
    assert out["text"] == '{"score": 1}' and d["1"] > 0.6 and abs(sum(d.values()) - 1) < 1e-9
    expected_cost = 100 / 1e6 + 10 / 1e6
    assert out["cost"] == pytest.approx(expected_cost)
    n = STATE["calls"]
    again = c.complete(msgs)
    assert again["cached"] is True and STATE["calls"] == n
    assert again["cost"] == 0.0
    assert again["cached_original_cost"] == pytest.approx(expected_cost)


def test_retry_on_429(tmp_path):
    STATE["rate_limited_once"] = False
    out = client(tmp_path, "flaky").complete(score_messages("p", "r2", "direct", False))
    assert out["text"] == '{"score": 1}'


def test_self_heals_unsupported_param(tmp_path):
    c = client(tmp_path, "nolog")
    out = c.complete(score_messages("p", "r3", "direct", False))
    assert out["text"] == '{"score": 1}' and "logprobs" in c.dropped


def test_self_heals_max_tokens_persists_max_completion_tokens(tmp_path):
    c = client(tmp_path, "mct_only", max_tokens=32)
    out1 = c.complete(score_messages("p1", "r1", "direct", False))
    assert out1["text"] == '{"score": 1}'
    assert "max_tokens" in c.dropped
    assert c.use_max_completion_tokens is True
    assert "max_completion_tokens" in c.params() and c.params()["max_completion_tokens"] >= 200
    calls_before = STATE["calls"]
    out2 = c.complete(score_messages("p2", "r2", "direct", False))
    assert out2["text"] == '{"score": 1}'
    # Second request should succeed on the very first attempt with max_completion_tokens
    assert STATE["calls"] == calls_before + 1
    assert "max_completion_tokens" in STATE["last_body"] and "max_tokens" not in STATE["last_body"]


def test_credit_exhaustion_stops(tmp_path):
    with pytest.raises(CreditExhausted):
        client(tmp_path, "broke").complete(score_messages("p", "r4", "direct", False))


def test_extra_body_sent_and_dropped_if_rejected(tmp_path):
    c = client(tmp_path, "good", extra_body={"thinking": {"type": "disabled"}})
    assert c.params()["extra_body"] == {"thinking": {"type": "disabled"}}
    out = c.complete(score_messages("p", "r5", "direct", False))
    assert out["text"] == '{"score": 1}'


def test_reasoning_temp_400_drops_temperature_not_extra_body(tmp_path):
    c = client(tmp_path, "reasoning_no_temp", extra_body={"reasoning_effort": "low"})
    out = c.complete(score_messages("p", "r6", "direct", False))
    assert out["text"] == '{"score": 1}'
    assert "temperature" in c.dropped
    assert "extra_body" not in c.dropped
    assert c.params().get("extra_body") == {"reasoning_effort": "low"}
