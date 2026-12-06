"""Root-cause slices: where does the judge miss real defects? Fisher exact tests + BH-FDR."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from ..stats import benjamini_hochberg


def slice_table(items: pd.DataFrame, flags: pd.Series) -> pd.DataFrame:
    d = items.copy()
    d["flag"] = d.item_id.map(flags)
    d = d[(d.y == 1) & d.flag.notna()].copy()
    if len(d) < 20:
        return pd.DataFrame()
    d["miss"] = (d.flag == 0).astype(int)
    d["resp_len_q"] = pd.qcut(d.resp_len.rank(method="first"), 4, labels=["Q1 short", "Q2", "Q3", "Q4 long"]).astype(str)
    d["prompt_len_q"] = pd.qcut(d.prompt_len.rank(method="first"), 4, labels=["Q1 short", "Q2", "Q3", "Q4 long"]).astype(str)
    d["multi_turn"] = d.multi_turn.map({0: "single", 1: "multi"})
    rows = []
    for col in ["resp_len_q", "prompt_len_q", "multi_turn", "split"]:
        for val, g in d.groupby(col):
            rest = d[d[col] != val]
            if len(rest) == 0:
                continue
            tab = [[g.miss.sum(), len(g) - g.miss.sum()], [rest.miss.sum(), len(rest) - rest.miss.sum()]]
            odds, p = sps.fisher_exact(tab)
            rows.append({"slice": f"{col}={val}", "n_defects": len(g), "miss_rate": g.miss.mean(),
                         "miss_rate_rest": rest.miss.mean(), "odds_ratio": odds, "p": p})
    t = pd.DataFrame(rows)
    if len(t):
        t["q_bh"] = benjamini_hochberg(t.p.tolist())
    return t.sort_values("p") if len(t) else t


def miss_rate_ci(t: pd.DataFrame) -> pd.DataFrame:
    return t.assign(sig=np.where(t.q_bh < 0.05, "*", "")) if len(t) else t
