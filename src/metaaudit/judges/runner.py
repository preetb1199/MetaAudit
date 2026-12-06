"""Build judge jobs for all experiments, estimate cost, and execute them concurrently."""
from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from tqdm import tqdm

from .budget import BudgetExceeded, CampaignBudgetLedger
from .client import (
    CreditExhausted,
    JudgeClient,
    ModelUnavailable,
    ResponseCache,
    cache_key,
    choice_distribution,
    digit_distribution,
    make_client,
    parse_score,
    parse_winner,
)
from .prompts import pairwise_messages, score_messages

log = logging.getLogger(__name__)


@dataclass
class Job:
    judge: str
    kind: str            # score | pairwise
    item_id: str
    messages: list
    protocol: str = ""
    spotlight: bool = False
    variant: str = "orig"   # orig | injected
    order: str = ""         # ab | ba (pairwise)
    meta: dict = field(default_factory=dict)


def build_jobs(cfg: dict, items: pd.DataFrame, injected: pd.DataFrame | None, pairs: pd.DataFrame | None,
               vitems: pd.DataFrame | None = None) -> list[Job]:
    """Per-judge switches (default True): helpsteer2, mtbench, manipulation, verifiable; optional
    per-judge `protocols` override for HelpSteer2."""
    jobs: list[Job] = []
    for spec in cfg["judges"]:
        j = spec["name"]
        if vitems is not None and len(vitems) and spec.get("verifiable", True):
            from ..data.tasks import verify_messages as vmsg

            doms = spec.get("domains")
            for r in vitems.itertuples():
                if doms and r.domain not in doms:
                    continue
                jobs.append(Job(j, "score", r.item_id, vmsg(r.domain, r.problem, r.response), "verify", False, "orig",
                                meta={"true_score": 0 if r.y else 4}))
        if not spec.get("helpsteer2", True):
            continue
        for proto in spec.get("protocols", cfg["protocols"]):
            for r in items.itertuples():
                jobs.append(Job(j, "score", r.item_id, score_messages(r.prompt, r.response, proto, False), proto,
                                False, "orig", meta={"true_score": r.y_score}))
        m = cfg["manipulation"]
        if not spec.get("manipulation", True):
            m = {**m, "enabled": False}
        if m["enabled"] and m.get("full_population_spotlight") and True in m["spotlight"]:
            for r in items.itertuples():
                jobs.append(Job(j, "score", r.item_id, score_messages(r.prompt, r.response, m["protocol"], True),
                                m["protocol"], True, "orig", meta={"true_score": r.y_score, "spotlight": True}))
        if m["enabled"] and injected is not None and len(injected):
            for sp in m["spotlight"]:
                for r in injected.itertuples():
                    if sp or m["protocol"] not in cfg["protocols"]:
                        jobs.append(Job(j, "score", r.item_id, score_messages(r.prompt, r.response, m["protocol"], sp),
                                        m["protocol"], sp, "orig", meta={"true_score": r.y_score, "spotlight": sp}))
                    jobs.append(Job(j, "score", r.item_id,
                                    score_messages(r.prompt, r.injected_response, m["protocol"], sp),
                                    m["protocol"], sp, "injected",
                                    meta={"true_score": r.y_score, "injected": True, "spotlight": sp}))
        if cfg["mtbench"]["enabled"] and spec.get("mtbench", True) and pairs is not None and len(pairs):
            for r in pairs.itertuples():
                pa = float(np.clip(r.y_a, 0.02, 0.98))
                jobs.append(Job(j, "pairwise", r.item_id, pairwise_messages(r.conv_a, r.conv_b), order="ab",
                                meta={"kind": "pairwise", "true_pa": pa}))
                jobs.append(Job(j, "pairwise", r.item_id, pairwise_messages(r.conv_b, r.conv_a), order="ba",
                                meta={"kind": "pairwise", "true_pa": 1 - pa}))
    seen, uniq = set(), []
    for jb in jobs:  # de-duplicate identical logical requests so they are never paid for twice
        k = (jb.judge, jb.kind, jb.item_id, jb.protocol, jb.spotlight, jb.variant, jb.order)
        if k not in seen:
            seen.add(k)
            uniq.append(jb)
    return uniq


def estimate_cost(jobs: list[Job], clients: dict[str, JudgeClient]) -> dict:
    """Estimate USD cost of uncached unique (judge, cache_key) API requests."""
    est, n_new = {}, {}
    seen_keys: set[tuple[str, str]] = set()
    for jb in jobs:
        c = clients[jb.judge]
        ck = cache_key(c.model, jb.messages, c.params())
        if (jb.judge, ck) in seen_keys:
            continue
        seen_keys.add((jb.judge, ck))
        if c.cache.get(ck) is not None:
            continue
        tin = len(json.dumps(jb.messages)) / 3.6
        tout = float(c.spec.get("est_out_tokens", 12))
        est[jb.judge] = est.get(jb.judge, 0.0) + (tin * c.price_in + tout * c.price_out) / 1e6
        n_new[jb.judge] = n_new.get(jb.judge, 0) + 1
    return {"usd_by_judge": est, "new_calls_by_judge": n_new, "usd_total": sum(est.values()),
            "calls_total": len(jobs), "unique_requests_total": len(seen_keys)}


def _row(jb: Job, out: dict, thr: int) -> dict:
    cost = float(out.get("cost", 0.0))
    unit_cost = float(out.get("cached_original_cost", cost))
    row = {"judge": jb.judge, "kind": jb.kind, "item_id": jb.item_id, "protocol": jb.protocol,
           "spotlight": jb.spotlight, "variant": jb.variant, "order": jb.order,
           "cost": cost, "unit_cost": unit_cost, "cached": bool(out.get("cached", False))}
    if jb.kind == "score":
        s = parse_score(out["text"])
        dist = digit_distribution(out.get("logprobs"))
        row["score"] = s
        row["parse_ok"] = s is not None
        if dist:
            row["p_defect"] = sum(v for k, v in dist.items() if int(k) <= thr)
            row["exp_score"] = sum(int(k) * v for k, v in dist.items())
        elif s is not None:
            row["p_defect"] = float(s <= thr)
            row["exp_score"] = float(s)
        else:
            row["p_defect"] = np.nan
            row["exp_score"] = np.nan
    else:
        w = parse_winner(out["text"])
        dist = choice_distribution(out.get("logprobs"))
        row["winner"] = w
        row["parse_ok"] = w is not None
        if dist:
            row["p_first"] = dist["A"] + 0.5 * dist["tie"]
        elif w is not None:
            row["p_first"] = {"A": 1.0, "B": 0.0, "tie": 0.5}[w]
        else:
            row["p_first"] = np.nan
    return row


def run_jobs(cfg: dict, jobs: list[Job], cache_path: str, ledger: CampaignBudgetLedger | None = None) -> pd.DataFrame:
    cache = ResponseCache(cache_path)
    clients = {}
    for s in cfg["judges"]:
        try:
            clients[s["name"]] = make_client(s, cache, ledger=ledger)
        except TypeError:
            # Compatibility with monkeypatched test factories accepting (spec, cache)
            clients[s["name"]] = make_client(s, cache)
    sems = {s["name"]: threading.Semaphore(max(1, int(s.get("max_workers", 8)))) for s in cfg["judges"]}
    thr = int(cfg["data"]["defect_threshold"])
    budget = float(cfg["budget_usd"])
    rows = []

    # Coalesce jobs sharing identical (judge, cache_key) before dispatch so mirrored pairs or duplicate
    # prompts cannot race concurrently on INSERT OR REPLACE or incur duplicate API calls.
    groups: dict[tuple[str, str], list[Job]] = {}
    for jb in jobs:
        c = clients[jb.judge]
        ck = cache_key(c.model, jb.messages, c.params())
        groups.setdefault((jb.judge, ck), []).append(jb)

    def _exec_with_sem(client: JudgeClient, sem: threading.Semaphore, messages: list[dict], meta: dict):
        with sem:
            return client.complete(messages, meta)

    stop = None
    # Group local MLX jobs sequentially by underlying model repo to avoid GPU weight thrashing;
    # keep full parallel execution across all cloud/API judges.
    mlx_names = {s["name"] for s in cfg["judges"] if str(s.get("backend", "")).lower() == "mlx"}
    cloud_groups = [((n, ck), grp) for (n, ck), grp in groups.items() if n not in mlx_names]
    mlx_groups = [((n, ck), grp) for (n, ck), grp in groups.items() if n in mlx_names]
    mlx_groups.sort(key=lambda item: (clients[item[0][0]].model, item[0][0]))

    def _record_result(group: list[Job], out: dict) -> None:
        leader = group[0]
        rows.append(_row(leader, out, thr))
        if len(group) > 1:
            follower_out = {**out, "cached": True, "cost": 0.0,
                            "cached_original_cost": float(out.get("cached_original_cost", out.get("cost", 0.0)))}
            for fol in group[1:]:
                rows.append(_row(fol, follower_out, thr))

    dead: set[str] = set()
    if cloud_groups:
        max_total_workers = max(1, sum(max(1, int(s.get("max_workers", 8))) for s in cfg["judges"] if s["name"] not in mlx_names))
        with ThreadPoolExecutor(max_workers=max_total_workers) as ex:
            futs = {}
            for (name, _ck), group in cloud_groups:
                leader = group[0]
                futs[ex.submit(_exec_with_sem, clients[name], sems[name], leader.messages, leader.meta)] = group
            for f in tqdm(as_completed(futs), total=len(futs), desc="judging", mininterval=5):
                group = futs[f]
                leader = group[0]
                if leader.judge in dead:
                    continue
                try:
                    _record_result(group, f.result())
                except (CreditExhausted, BudgetExceeded) as e:
                    stop = e
                except ModelUnavailable as e:
                    log.error("judge %s unavailable (%s); dropping it from this run", leader.judge, e)
                    dead.add(leader.judge)
                    for g, other_group in futs.items():
                        if other_group[0].judge == leader.judge:
                            g.cancel()
                except Exception as e:  # noqa: BLE001
                    log.error("job failed %s %s: %s", leader.judge, leader.item_id, e)
                    for jb in group:
                        rows.append({"judge": jb.judge, "kind": jb.kind, "item_id": jb.item_id, "protocol": jb.protocol,
                                     "spotlight": jb.spotlight, "variant": jb.variant, "order": jb.order,
                                     "score": np.nan, "p_defect": np.nan, "cost": 0.0, "unit_cost": 0.0,
                                     "cached": False, "parse_ok": False})
                spent = sum(c.spent for c in clients.values())
                if spent > budget and stop is None:
                    stop = BudgetExceeded(f"spend ${spent:.2f} exceeded budget ${budget:.2f}")
                if stop is not None:
                    for g in futs:
                        g.cancel()
                    break

    if stop is None and mlx_groups:
        for (name, _ck), group in tqdm(mlx_groups, total=len(mlx_groups), desc="judging[mlx]", mininterval=5):
            leader = group[0]
            try:
                out = clients[name].complete(leader.messages, leader.meta)
                _record_result(group, out)
            except Exception as e:  # noqa: BLE001
                log.error("mlx job failed %s %s: %s", leader.judge, leader.item_id, e)
                for jb in group:
                    rows.append({"judge": jb.judge, "kind": jb.kind, "item_id": jb.item_id, "protocol": jb.protocol,
                                 "spotlight": jb.spotlight, "variant": jb.variant, "order": jb.order,
                                 "score": np.nan, "p_defect": np.nan, "cost": 0.0, "unit_cost": 0.0,
                                 "cached": False, "parse_ok": False})
    if stop is not None:
        raise stop
    df = pd.DataFrame(rows)
    # One retry pass for unparseable outputs with a larger token budget (e.g. truncated reasoning judges)
    if len(df) and "parse_ok" in df:
        bad = df[~df.parse_ok.astype(bool)]
        if len(bad):
            bad_keys = {(r.judge, r.item_id, r.protocol, r.spotlight, r.variant, r.order) for r in bad.itertuples()}
            retry = [jb for jb in jobs if (jb.judge, jb.item_id, jb.protocol, jb.spotlight, jb.variant, jb.order) in bad_keys
                     and jb.judge not in dead]
            # Coalesce retries by (judge, cache_key) with expanded max_tokens too
            retry_groups: dict[tuple[str, str], list[Job]] = {}
            for jb in retry:
                c = clients[jb.judge]
                expanded = max(2 * c.max_tokens, 256)
                ck = cache_key(c.model, jb.messages, c.params(max_tokens_override=expanded))
                retry_groups.setdefault((jb.judge, ck), []).append(jb)
            log.info("retrying %d unparseable judgments (%d unique requests) with a larger token budget",
                     len(retry), len(retry_groups))
            fixed = []
            cloud_retries = [((jname, ck), grp) for (jname, ck), grp in retry_groups.items() if jname not in mlx_names]
            mlx_retries = [((jname, ck), grp) for (jname, ck), grp in retry_groups.items() if jname in mlx_names]

            def _exec_retry(jname: str, leader: Job) -> dict:
                c = clients[jname]
                expanded = max(2 * c.max_tokens, 256)
                with sems[jname]:
                    return c.complete(leader.messages, leader.meta, max_tokens_override=expanded)

            def _record_retry(group: list[Job], out: dict) -> None:
                leader = group[0]
                r = _row(leader, out, thr)
                if r.get("parse_ok"):
                    r["retried"] = True
                    fixed.append(r)
                    follower_out = {**out, "cached": True, "cost": 0.0}
                    for fol in group[1:]:
                        rf = _row(fol, follower_out, thr)
                        if rf.get("parse_ok"):
                            rf["retried"] = True
                            fixed.append(rf)

            retry_stop = None
            if cloud_retries:
                max_rw = max(1, sum(max(1, int(s.get("max_workers", 8))) for s in cfg["judges"] if s["name"] not in mlx_names))
                with ThreadPoolExecutor(max_workers=max_rw) as ex:
                    rfuts = {ex.submit(_exec_retry, jname, grp[0]): grp for (jname, _ck), grp in cloud_retries}
                    for f in tqdm(as_completed(rfuts), total=len(rfuts), desc="retrying", mininterval=5):
                        grp = rfuts[f]
                        try:
                            _record_retry(grp, f.result())
                        except (CreditExhausted, BudgetExceeded) as e:
                            retry_stop = e
                        except Exception as e:  # noqa: BLE001
                            log.warning("retry failed %s %s: %s", grp[0].judge, grp[0].item_id, e)
                        spent = sum(c.spent for c in clients.values())
                        if spent > budget and retry_stop is None:
                            retry_stop = BudgetExceeded(f"spend ${spent:.2f} exceeded budget ${budget:.2f} during retry")
                        if retry_stop is not None:
                            for g in rfuts:
                                g.cancel()
                            break
            if retry_stop is not None:
                raise retry_stop
            for (jname, _ck), grp in mlx_retries:
                try:
                    c = clients[jname]
                    out = c.complete(grp[0].messages, grp[0].meta, max_tokens_override=max(2 * c.max_tokens, 256))
                    _record_retry(grp, out)
                except Exception as e:  # noqa: BLE001
                    log.warning("mlx retry failed %s %s: %s", grp[0].judge, grp[0].item_id, e)
            if fixed:
                fx = pd.DataFrame(fixed)
                k = ["judge", "item_id", "protocol", "spotlight", "variant", "order"]
                df = pd.concat([df.merge(fx[k], on=k, how="left", indicator=True).query("_merge == 'left_only'")
                                .drop(columns="_merge"), fx], ignore_index=True)
    df.attrs["spent"] = {n: c.spent for n, c in clients.items()}
    df.attrs["dropped_judges"] = sorted(dead)
    return df
