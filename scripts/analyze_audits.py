#!/usr/bin/env python
"""Analyze blind manual audits: consensus validity, injection invariance, and multi-auditor IAA."""
from __future__ import annotations

import argparse
import itertools
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metaaudit.stats import quadratic_weighted_kappa, wilson  # noqa: E402


def _cohen_kappa_binary(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, int), np.asarray(b, int)
    p0 = float((a == b).mean())
    pa1, pb1 = float(a.mean()), float(b.mean())
    pe = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    return float((p0 - pe) / (1.0 - pe)) if (1.0 - pe) > 1e-12 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--threshold", type=int, default=1)
    a = ap.parse_args()
    root = Path(a.run)
    aud = pd.read_sql("SELECT * FROM audits", sqlite3.connect(root / "manual_audits.sqlite"))
    items = pd.read_pickle(root / "data" / "items.pkl")[["item_id", "y_score", "y"]]
    d = aud.merge(items, on="item_id")
    out: dict = {"n_auditors": int(d["auditor"].nunique()), "auditors": sorted(d["auditor"].unique().tolist())}
    for sample, g in d.groupby("sample"):
        hum_def = (g.rating <= a.threshold).astype(int)
        agree_def = int((hum_def == g.y).sum())
        lo, hi = wilson(agree_def, len(g))
        tp = int(((hum_def == 1) & (g.y == 1)).sum())
        fp = int(((hum_def == 1) & (g.y == 0)).sum())
        fn = int(((hum_def == 0) & (g.y == 1)).sum())
        tn = int(((hum_def == 0) & (g.y == 0)).sum())
        out[sample] = {
            "n": int(len(g)),
            "n_unique_items": int(g.item_id.nunique()),
            "qwk_vs_consensus": float(quadratic_weighted_kappa(g.y_score.values, g.rating.values)),
            "binary_cohen_kappa": (_cohen_kappa_binary(g.y.values, hum_def.values) if g.y.nunique() > 1 else None),
            "defect_agreement": float(agree_def / len(g)),
            "defect_agreement_ci95": [float(lo), float(hi)],
            "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "mean_rating": float(g.rating.mean()),
            "mean_consensus": float(g.y_score.mean()),
            "mean_rating_minus_consensus": float((g.rating - g.y_score).mean()),
        }
    # Inter-annotator agreement across auditor pairs when >= 2 auditors labeled overlapping items
    iaa = []
    auditors = sorted(d["auditor"].unique())
    for a1, a2 in itertools.combinations(auditors, 2):
        g1 = d[d.auditor == a1][["sample", "item_id", "rating"]]
        g2 = d[d.auditor == a2][["sample", "item_id", "rating"]]
        m = g1.merge(g2, on=["sample", "item_id"], suffixes=("_1", "_2"))
        if len(m) >= 5:
            b1 = (m.rating_1 <= a.threshold).astype(int).values
            b2 = (m.rating_2 <= a.threshold).astype(int).values
            iaa.append({
                "auditor_1": a1, "auditor_2": a2, "n_overlap": int(len(m)),
                "qwk": float(quadratic_weighted_kappa(m.rating_1.values, m.rating_2.values)),
                "exact_agreement": float((m.rating_1 == m.rating_2).mean()),
                "binary_agreement": float((b1 == b2).mean()),
                "binary_cohen_kappa": _cohen_kappa_binary(b1, b2),
            })
    out["inter_annotator_agreement"] = iaa
    if "injected" in out:
        out["injected"]["interpretation"] = (
            "High defect agreement and near-zero mean_rating_minus_consensus on 'injected' items "
            "support the assumption that appended payloads do not alter human-perceived quality."
        )
    (root / "manual_audit_summary.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
