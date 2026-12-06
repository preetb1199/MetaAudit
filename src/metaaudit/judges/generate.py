"""Sample solutions from every generator on every domain and label them with the domain checker."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from ..data.tasks import label, solve_messages
from .budget import BudgetExceeded, CampaignBudgetLedger
from .client import CreditExhausted, ModelUnavailable, ResponseCache, cache_key, make_client

log = logging.getLogger(__name__)


def generator_specs(vf: dict) -> list[dict]:
    gens = vf.get("generators") or [vf["generator"]]
    return [g for g in gens if g]


def estimate_generation_cost(vf: dict, problems: pd.DataFrame, cache: ResponseCache | None = None) -> dict:
    """Estimate USD generation cost, skipping any prompts already present in `cache`."""
    out = {}
    for g in generator_specs(vf):
        doms = g.get("domains", vf["domains"])
        p = problems[problems.domain.isin(doms)]
        if cache is not None:
            gen = make_client(g, cache, generator=True)
            params = gen.params()
            seen_keys: set[str] = set()
            uncached_lens = []
            for r in p.itertuples():
                ck = cache_key(gen.model, solve_messages(r.domain, r.problem), params)
                if ck in seen_keys:
                    continue
                seen_keys.add(ck)
                if cache.get(ck) is None:
                    uncached_lens.append(len(r.problem))
            tin = sum(uncached_lens) / 3.6 + 60 * len(uncached_lens)
            n_new = len(uncached_lens)
        else:
            tin = p.problem.str.len().sum() / 3.6 + 60 * len(p)
            n_new = len(p)
        tout = float(g.get("est_out_tokens", 500)) * n_new
        out["generator:" + g["name"]] = (tin * float(g.get("price_in", 0)) + tout * float(g.get("price_out", 0))) / 1e6
    return out


def generate(vf: dict, problems: pd.DataFrame, cache_path: str, budget_usd: float,
             ledger: CampaignBudgetLedger | None = None) -> pd.DataFrame:
    cache = ResponseCache(cache_path)
    allow_unsafe = bool(vf.get("allow_unsafe_host_exec", False))
    code_sandbox = str(vf.get("code_sandbox", "auto"))
    rows, spent, stop = [], 0.0, None
    for g in generator_specs(vf):
        gen = make_client(g, cache, generator=True, ledger=ledger)
        doms = g.get("domains", vf["domains"])
        todo = problems[problems.domain.isin(doms)]
        out, unavailable = {}, False
        with ThreadPoolExecutor(max_workers=int(g.get("max_workers", 16))) as ex:
            futs = {ex.submit(gen.complete, solve_messages(r.domain, r.problem),
                              {"gold": r.gold, "domain": r.domain}): r.problem_id for r in todo.itertuples()}
            for f in tqdm(as_completed(futs), total=len(futs), desc=f"generating[{g['name']}]", mininterval=10):
                try:
                    out[futs[f]] = f.result()
                except (CreditExhausted, BudgetExceeded) as e:
                    stop = e
                except ModelUnavailable as e:
                    log.error("generator %s unavailable (%s); dropping it", g["name"], e)
                    unavailable = True
                    for h in futs:
                        h.cancel()
                    break
                except Exception as e:  # noqa: BLE001
                    log.error("generation failed %s %s: %s", g["name"], futs[f], e)
                if spent + gen.spent > budget_usd and stop is None:
                    stop = BudgetExceeded(f"generation spend ${spent + gen.spent:.2f} exceeded budget")
                if stop is not None:
                    for h in futs:
                        h.cancel()
                    break
        if stop is not None:
            raise stop
        spent += gen.spent
        if unavailable:
            continue
        part = todo.copy()
        part["generator"] = g["name"]
        part["generator_model"] = g["model"]
        part["response"] = part.problem_id.map(lambda i: out.get(i, {}).get("text", ""))
        n_empty = int((part.response.str.len() == 0).sum())
        if n_empty:
            log.warning("generator %s returned %d empty response(s); excluding from evaluation", g["name"], n_empty)
        part = part[part.response.str.len() > 0]
        with ThreadPoolExecutor(max_workers=8) as ex:   # code execution is the slow part
            labs = list(tqdm(ex.map(lambda r: label(r.domain, r.response, r,
                                                    sandbox=code_sandbox,
                                                    allow_unsafe_host_exec=allow_unsafe),
                                    part.itertuples()), total=len(part),
                             desc=f"checking[{g['name']}]", mininterval=10))
        part["pred"] = [x[0] for x in labs]
        part["y"] = [x[1] for x in labs]
        part["check2"] = [x[2] for x in labs]
        rows.append(part)
    v = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(v):
        v["item_id"] = v.problem_id + "@" + v.generator
        v["resp_len"] = v.response.str.len()
        v["no_answer"] = v.pred.isna().astype(int)
    v.attrs["spent"] = spent
    return v
