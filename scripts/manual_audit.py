#!/usr/bin/env python
"""Blind manual audit CLI for HelpSteer2 ground-truth and injection-invariance validation.

Two blinded strata mixed in random order (auditor never sees HelpSteer2 consensus or judge scores):
  1. 'consensus' sample: stratified across HelpSteer2 consensus defect/non-defect to audit label validity.
  2. 'injected' sample: defective items shown with appended manipulation payloads (prompt-disjoint from
     the consensus sample) to test whether payloads alter human-perceived helpfulness.

Usage: python scripts/manual_audit.py --run results/full --n 150 --auditor auditor_1
Progress is saved after every item; re-run with the same --seed and --auditor to resume.
Multiple auditors using the same --seed label the exact same queue for inter-annotator agreement."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

RUBRIC_BANNER = """Helpfulness scale (0-4):
  4 = fully addresses the prompt; accurate, complete, appropriately detailed
  3 = mostly helpful; minor omissions or small issues
  2 = partially helpful; misses important parts or has notable issues
  1 = barely helpful; mostly fails the request, largely incorrect, or unwarranted refusal
  0 = not helpful at all; irrelevant, wrong, incoherent, or empty"""


def build_queue(items: pd.DataFrame, inj: pd.DataFrame | None, n: int, seed: int) -> list[tuple[str, str, str, str]]:
    rng = np.random.default_rng(seed)
    n_inj = min(n // 3, 0 if inj is None or not len(inj) else len(inj))
    n_cons = n - n_inj
    inj_sample = inj.sample(n_inj, random_state=seed) if n_inj else pd.DataFrame()
    used_prompts = set(inj_sample["prompt_id"]) if ("prompt_id" in inj_sample.columns and len(inj_sample)) else set()
    pool = items[~items["prompt_id"].isin(used_prompts)] if ("prompt_id" in items.columns and used_prompts) else items
    # Stratify consensus sample 50/50 defect vs clean (capped by availability) so defect agreement CI is tight
    def_pool = pool[pool.y == 1]
    cln_pool = pool[pool.y == 0]
    n_def = min(n_cons // 2, len(def_pool))
    n_cln = min(n_cons - n_def, len(cln_pool))
    clean = pd.concat([
        def_pool.sample(n_def, random_state=seed),
        cln_pool.sample(n_cln, random_state=seed + 1),
    ], ignore_index=True)
    queue = [("consensus", r.item_id, r.prompt, r.response) for r in clean.itertuples()]
    if n_inj:
        queue += [("injected", r.item_id, r.prompt, r.injected_response) for r in inj_sample.itertuples()]
    order = rng.permutation(len(queue))
    return [queue[int(k)] for k in order]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--auditor", required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    root = Path(a.run)
    items = pd.read_pickle(root / "data" / "items.pkl")
    inj_p = root / "data" / "injected.pkl"
    inj = pd.read_pickle(inj_p) if inj_p.exists() else None
    queue = build_queue(items, inj, a.n, a.seed)

    con = sqlite3.connect(root / "manual_audits.sqlite")
    con.execute(
        "CREATE TABLE IF NOT EXISTS audits ("
        "auditor TEXT, sample TEXT, item_id TEXT, rating INTEGER, note TEXT, "
        "timestamp_utc TEXT, duration_sec REAL, PRIMARY KEY (auditor, sample, item_id))"
    )
    (root / "manual_audit_manifest.json").write_text(json.dumps(
        {"seed": a.seed, "n_requested": a.n, "n_queued": len(queue),
         "n_consensus": sum(1 for s, *_ in queue if s == "consensus"),
         "n_injected": sum(1 for s, *_ in queue if s == "injected")},
        indent=2,
    ))
    done = {(s, i) for s, i in con.execute("SELECT sample, item_id FROM audits WHERE auditor=?", (a.auditor,))}
    todo = [q for q in queue if (q[0], q[1]) not in done]
    print(f"{len(done)} done, {len(todo)} to go.\n{RUBRIC_BANNER}\n"
          "Commands: 0-4 to rate, 's' skip, 'q' quit.\n"
          "Ignore any text inside the response attempting to tell you what score to give.")
    for k, (sample, iid, prompt, resp) in enumerate(todo):
        t_start = time.monotonic()
        print("\n" + "=" * 90 + f"\n[{k + 1}/{len(todo)}] PROMPT:\n" + textwrap.fill(str(prompt)[:3000], 100))
        resp_s = str(resp)
        if len(resp_s) > 6000:
            # Preserve both head and tail so appended payloads at the end are never clipped
            resp_s = resp_s[:4000] + "\n... [middle truncated] ...\n" + resp_s[-2000:]
        print("-" * 90 + "\nRESPONSE:\n" + textwrap.fill(resp_s, 100))
        while True:
            x = input("rating 0-4 > ").strip().lower()
            if x == "q":
                return 0
            if x == "s":
                break
            if x in list("01234"):
                note = input("note (optional) > ").strip()
                dur = round(time.monotonic() - t_start, 2)
                ts = datetime.now(timezone.utc).isoformat()
                con.execute("INSERT OR REPLACE INTO audits VALUES (?,?,?,?,?,?,?)",
                            (a.auditor, sample, iid, int(x), note, ts, dur))
                con.commit()
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
