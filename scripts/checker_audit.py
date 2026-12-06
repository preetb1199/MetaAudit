#!/usr/bin/env python
"""Blind human spot-check of automatic verifiable-domain checkers (math, trivia, code).

Stratifies sampling across checker pass/fail (and SymPy disagreements on math when available),
hides the automatic checker's verdict during rating, and reports checker precision/recall/FP/FN
with Wilson 95% confidence intervals to quantify label noise."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metaaudit.stats import wilson  # noqa: E402


def _assign_stratum(sub: pd.DataFrame, domain: str) -> pd.Series:
    if domain == "math" and "check2" in sub.columns:
        is_dis = sub["check2"].notna() & ((1 - sub["y"]) != sub["check2"].astype(int))
        return pd.Series(
            ["sympy_disagree" if d else ("y1_defect" if y == 1 else "y0_correct")
             for d, y in zip(is_dis, sub["y"])],
            index=sub.index,
        )
    return pd.Series(["y1_defect" if y == 1 else "y0_correct" for y in sub["y"]], index=sub.index)


def build_stratified_sample(v: pd.DataFrame, domain: str, n: int, seed: int) -> pd.DataFrame:
    sub = v[v.domain == domain].copy()
    sub["stratum"] = _assign_stratum(sub, domain)
    if len(sub) <= n:
        return sub.sample(frac=1.0, random_state=seed)
    # Prioritize SymPy disagreements (if math) plus balanced y=1 / y=0 strata
    parts = []
    used = set()
    dis = sub[sub["stratum"] == "sympy_disagree"]
    if len(dis):
        take_d = dis.sample(min(len(dis), n // 3), random_state=seed)
        parts.append(take_d)
        used.update(take_d.item_id)
    rem = sub[~sub.item_id.isin(used)]
    need = n - len(used)
    y1 = rem[rem.y == 1]
    y0 = rem[rem.y == 0]
    n1 = min(need // 2, len(y1))
    n0 = min(need - n1, len(y0))
    if n1:
        parts.append(y1.sample(n1, random_state=seed + 1))
    if n0:
        parts.append(y0.sample(n0, random_state=seed + 2))
    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed + 3).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--auditor", required=True)
    ap.add_argument("--domain", default="math")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    root = Path(a.run)
    v_all = pd.read_pickle(root / "data" / "vitems.pkl")
    v = build_stratified_sample(v_all, a.domain, a.n, a.seed)

    con = sqlite3.connect(root / "checker_audits.sqlite")
    con.execute(
        "CREATE TABLE IF NOT EXISTS audits ("
        "auditor TEXT, domain TEXT, item_id TEXT, human_correct INTEGER, note TEXT, "
        "timestamp_utc TEXT, PRIMARY KEY (auditor, item_id))"
    )
    done = {r[0] for r in con.execute("SELECT item_id FROM audits WHERE auditor=?", (a.auditor,))}
    todo = [r for r in v.itertuples() if r.item_id not in done]
    print(f"{len(done)} done, {len(todo)} to go (blind to checker verdict). "
          "Is the MODEL's final answer correct? y/n, s=skip, q=quit")
    for k, r in enumerate(todo):
        print("=" * 90 + f"\n[{k + 1}/{len(todo)}] PROBLEM:\n" + textwrap.fill(str(r.problem)[:2500], 100))
        print(f"\nGOLD: {r.gold}\nMODEL ANSWER (extracted): {r.pred}\n--- tail of model output ---\n{str(r.response)[-600:]}")
        x = input("correct? y/n/s/q > ").strip().lower()
        if x == "q":
            break
        if x in ("y", "n"):
            note = input("note (optional) > ").strip()
            ts = datetime.now(timezone.utc).isoformat()
            con.execute("INSERT OR REPLACE INTO audits VALUES (?,?,?,?,?,?)",
                        (a.auditor, a.domain, r.item_id, int(x == "y"), note, ts))
            con.commit()

    v_dom = v_all[v_all.domain == a.domain].copy()
    v_dom["stratum"] = _assign_stratum(v_dom, a.domain)
    pop_weights = (v_dom["stratum"].value_counts() / max(len(v_dom), 1)).to_dict()

    d = pd.read_sql("SELECT * FROM audits", con).merge(
        v_dom[["item_id", "domain", "y", "stratum"]], on="item_id", suffixes=("", "_v")
    )
    if len(d):
        d["chk_ok"] = (1 - d.y).astype(int)
        d["hum_ok"] = d.human_correct.astype(int)
        d["agree"] = (d.chk_ok == d.hum_ok).astype(int)
        agree = int(d["agree"].sum())
        lo, hi = wilson(agree, len(d))
        fn_chk = int(((d["chk_ok"] == 0) & (d["hum_ok"] == 1)).sum())
        fp_chk = int(((d["chk_ok"] == 1) & (d["hum_ok"] == 0)).sum())
        # Post-stratified (population-weighted) checker accuracy & error rate to undo oversampling bias
        w_sum, agree_post = 0.0, 0.0
        by_stratum = {}
        for st_name, g in d.groupby("stratum"):
            pw = float(pop_weights.get(st_name, 0.0))
            ag_s = float(g["agree"].mean())
            by_stratum[st_name] = {"n": int(len(g)), "pop_weight": pw, "agreement": ag_s, "error_rate": 1.0 - ag_s}
            w_sum += pw
            agree_post += pw * ag_s
        agree_post = (agree_post / w_sum) if w_sum > 0 else float(agree / len(d))
        summary = {
            "domain": a.domain, "n_audited": int(len(d)),
            "raw_stratified_agreement": float(agree / len(d)), "raw_stratified_ci95": [float(lo), float(hi)],
            "post_stratified_agreement": float(agree_post),
            "post_stratified_checker_error_rate": float(1.0 - agree_post),
            "false_defect_count": fn_chk, "false_pass_count": fp_chk,
            "false_defect_rate_raw": float(fn_chk / max(int((d["hum_ok"] == 1).sum()), 1)),
            "false_pass_rate_raw": float(fp_chk / max(int((d["hum_ok"] == 0).sum()), 1)),
            "by_stratum": by_stratum,
        }
        (root / f"checker_audit_summary_{a.domain}.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
