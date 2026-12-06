"""Annotator meta-audit (secondary study). Simulated vendor workforce labelling REAL items whose true
defect status is the HelpSteer2 consensus; planted defective-annotator archetypes are then detected
with Dawid-Skene EM (optionally clamped on gold items) and CUSUM drift monitoring. The workforce is
simulated by design (ground truth on annotator quality is needed); this is stated in the paper."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ARCHETYPES = ["spammer", "rubber_stamp", "biased", "drifting"]


def simulate_workforce(y: np.ndarray, n_workers: int, frac_bad: float, labels_per_item: int, rng,
                       honest_acc_mean: float = 0.85, honest_acc_sd: float = 0.06):
    n_bad = int(round(frac_bad * n_workers))
    kinds = ["honest"] * (n_workers - n_bad) + [ARCHETYPES[i % 4] for i in range(n_bad)]
    rng.shuffle(kinds)
    acc = np.clip(rng.normal(honest_acc_mean, honest_acc_sd, n_workers), 0.6, 0.98)
    counts = np.zeros(n_workers, int)
    total = len(y) * labels_per_item / n_workers
    rows = []
    for i, yi in enumerate(y):
        for w in rng.choice(n_workers, labels_per_item, replace=False):
            k = kinds[w]
            if k == "honest":
                lab = yi if rng.random() < acc[w] else 1 - yi
            elif k == "spammer":
                lab = int(rng.random() < 0.5)
            elif k == "rubber_stamp":
                lab = 0
            elif k == "biased":       # misses most real defects, fine on clean items
                lab = 0 if (yi == 1 and rng.random() < 0.7) else (yi if rng.random() < acc[w] else 1 - yi)
            else:                    # drifting: accuracy decays to 0.55 over its workload
                a = acc[w] - (acc[w] - 0.55) * min(counts[w] / total, 1.0)
                lab = yi if rng.random() < a else 1 - yi
            counts[w] += 1
            rows.append((i, int(w), int(lab)))
    return pd.DataFrame(rows, columns=["item", "worker", "label"]), np.array(kinds)


def dawid_skene(L: pd.DataFrame, n_items: int, n_workers: int, gold: dict[int, int] | None = None,
                iters: int = 50) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Binary Dawid-Skene EM. Returns (posterior P(y=1) per item, sensitivity, specificity)."""
    it, wk, lb = L.item.values, L.worker.values, L.label.values
    post = np.bincount(it, lb, n_items) / np.maximum(np.bincount(it, minlength=n_items), 1)
    gold = gold or {}
    gi = np.array(list(gold.keys()), int)
    gv = np.array(list(gold.values()), float)
    for _ in range(iters):
        if len(gi):
            post[gi] = gv
        q = post[it]
        sens = (np.bincount(wk, q * lb, n_workers) + 1) / (np.bincount(wk, q, n_workers) + 2)
        spec = (np.bincount(wk, (1 - q) * (1 - lb), n_workers) + 1) / (np.bincount(wk, 1 - q, n_workers) + 2)
        pi = np.clip(post.mean(), 1e-3, 1 - 1e-3)
        l1 = np.where(lb == 1, np.log(sens[wk]), np.log(1 - sens[wk]))
        l0 = np.where(lb == 0, np.log(spec[wk]), np.log(1 - spec[wk]))
        s1 = np.bincount(it, l1, n_items) + np.log(pi)
        s0 = np.bincount(it, l0, n_items) + np.log(1 - pi)
        post = 1 / (1 + np.exp(s0 - s1))
    if len(gi):
        post[gi] = gv
    return post, sens, spec


def cusum_scores(L: pd.DataFrame, post: np.ndarray, n_workers: int, k: float = 0.05, burn: int = 30) -> np.ndarray:
    """Max one-sided CUSUM of a worker's disagreement with the consensus, against its own early rate."""
    out = np.zeros(n_workers)
    L = L.assign(dis=(L.label.values != (post[L.item.values] > 0.5)).astype(float))
    for w, g in L.groupby("worker"):
        d = g.dis.values
        if len(d) <= burn:
            continue
        mu0 = d[:burn].mean()
        s, best = 0.0, 0.0
        for x in d[burn:]:
            s = max(0.0, s + x - mu0 - k)
            best = max(best, s)
        out[w] = best / np.sqrt(len(d))
    return out


def run(y: np.ndarray, cfg: dict, rng) -> pd.DataFrame:
    rows = []
    for rep in range(cfg["reps"]):
        L, kinds = simulate_workforce(y, cfg["n_workers"], cfg["frac_bad"], cfg["labels_per_item"], rng)
        bad = (kinds != "honest").astype(int)
        nw, ni = len(kinds), len(y)
        mv = (np.bincount(L.item, L.label, ni) / np.maximum(np.bincount(L.item, minlength=ni), 1))
        mvl = (mv > 0.5).astype(float)
        agree = L.assign(a=(L.label.values == mvl[L.item.values]).astype(float)).groupby("worker").a.mean()
        agree = agree.reindex(range(nw)).fillna(agree.mean()).values
        for g in cfg["gold_grid"]:
            gold_items = rng.choice(ni, min(g, ni), replace=False) if g else []
            post, sens, spec = dawid_skene(L, ni, nw, {int(i): int(y[i]) for i in gold_items})
            youden = sens + spec - 1
            cus = cusum_scores(L, post, nw)
            drift = kinds == "drifting"
            honest = kinds == "honest"
            rows.append({"rep": rep, "gold": g,
                         "auroc_ds": roc_auc_score(bad, -youden), "auroc_agreement": roc_auc_score(bad, -agree),
                         "label_acc_ds": float(((post > 0.5) == y).mean()), "label_acc_mv": float((mvl == y).mean()),
                         "auroc_cusum_drift": (roc_auc_score(drift[drift | honest], cus[drift | honest])
                                               if drift.any() else np.nan)})
    return pd.DataFrame(rows)
