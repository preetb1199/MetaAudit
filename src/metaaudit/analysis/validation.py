"""Judge validation against humans, with human-human ceilings and MNAR sensitivity bounds."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import roc_auc_score

from ..stats import cluster_bootstrap, quadratic_weighted_kappa


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def score_validation(items: pd.DataFrame, jd: pd.DataFrame, thr: int, B: int, rng) -> pd.DataFrame:
    """Per (judge, protocol, spotlight) on original items: agreement with HelpSteer2 consensus,
    plus complete-case vs end-to-end metrics and exact Manski bounds for unparsed items."""
    out = []
    base = jd[(jd.kind == "score") & (jd.variant == "orig")]
    for (j, proto, sp), g in base.groupby(["judge", "protocol", "spotlight"]):
        d = items.merge(g[["item_id", "score", "p_defect", "exp_score", "parse_ok"]], on="item_id", how="inner")
        parsed_mask = d.parse_ok.astype(bool) & d.score.notna()
        ok = d[parsed_mask].reset_index(drop=True)
        if len(ok) < 20 or ok.y.nunique() < 2:
            continue
        y, p, s = ok.y.values, ok.p_defect.values.astype(float), ok.score.values.astype(int)
        clusters = ok.prompt_id.values
        auc = roc_auc_score(y, p)
        auc_ci = cluster_bootstrap(lambda i: roc_auc_score(y[i], p[i]) if len(set(y[i])) > 1 else np.nan,
                                   len(ok), clusters, B, rng)
        qwk = quadratic_weighted_kappa(ok.y_score.values, s)
        qwk_ci = cluster_bootstrap(lambda i: quadratic_weighted_kappa(ok.y_score.values[i], s[i]), len(ok), clusters, B, rng)
        flag = (s <= thr).astype(int)
        tp = int(((flag == 1) & (y == 1)).sum())
        fp = int(((flag == 1) & (y == 0)).sum())
        tn = int(((flag == 0) & (y == 0)).sum())
        fn = int(((flag == 0) & (y == 1)).sum())
        resid = ok.exp_score.values - ok.y_score.values
        xl = np.log1p(ok.resp_len.values)
        xl = (xl - xl.mean()) / (xl.std() + 1e-12)
        lr = sps.linregress(xl, resid)
        from .law import manski_binary_bounds

        unparsed = d[~parsed_mask]
        y_u = int((unparsed.y == 1).sum())
        c_u = int((unparsed.y == 0).sum())
        mb = manski_binary_bounds(tp, fp, tn, fn, y_u, c_u)
        out.append({
            "judge": j, "protocol": proto, "spotlight": sp,
            "n": len(ok), "n_total": len(d), "n_unparsed": len(unparsed),
            "parse_rate": float(parsed_mask.mean()),
            "unparsed_defect_rate": float(unparsed.y.mean()) if len(unparsed) else np.nan,
            "auroc": auc, "auroc_lo": auc_ci[0], "auroc_hi": auc_ci[1],
            "qwk": qwk, "qwk_lo": qwk_ci[0], "qwk_hi": qwk_ci[1],
            "spearman": float(sps.spearmanr(ok.exp_score, ok.y_score).statistic),
            "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
            "recall_end_to_end": tp / max(int(d.y.sum()), 1),
            **mb,
            "ece": ece(p, y),
            "judge_defect_rate": float(np.mean(p)), "true_defect_rate": float(y.mean()),
            "true_defect_rate_total": float(d.y.mean()),
            "length_bias_slope": lr.slope, "length_bias_p": lr.pvalue,
        })
    return pd.DataFrame(out)


def _weighted_qwk(a: np.ndarray, b: np.ndarray, w: np.ndarray, levels: int = 5) -> float:
    """Weighted quadratic weighted kappa on integer ratings 0..(levels-1)."""
    a = np.asarray(a, int)
    b = np.asarray(b, int)
    w = np.asarray(w, float)
    if w.sum() <= 0:
        return np.nan
    obs = np.zeros((levels, levels), dtype=float)
    np.add.at(obs, (a, b), w)
    obs /= obs.sum()
    pa = obs.sum(axis=1)
    pb = obs.sum(axis=0)
    E = np.outer(pa, pb)
    idx = np.arange(levels, dtype=float)
    W = ((idx[:, None] - idx[None, :]) ** 2) / ((levels - 1) ** 2)
    denom = float((W * E).sum())
    return float(1.0 - (W * obs).sum() / denom) if denom > 0 else np.nan


def human_ceiling_helpsteer(dis: pd.DataFrame | None, attribute: str) -> dict:
    """Item-equal-weighted (and legacy pair-weighted) pairwise QWK between individual HelpSteer2 annotators.

    Equal item weighting gives every item total weight 1 regardless of whether it received 3 annotators
    (3 pairs) or 5 annotators (10 pairs), removing the adaptive-adjudication pair-count bias.
    """
    if dis is None or dis.empty:
        return {"available": False}
    d = dis[dis.attribute == attribute]
    a_list, b_list, w_list = [], [], []
    item_exact = []
    n_items = 0
    for _, g in d.groupby("item_key"):
        r = g.rating.values.astype(int)
        if len(r) < 2:
            continue
        pairs = list(itertools.combinations(r, 2))
        n_p = len(pairs)
        n_items += 1
        item_exact.append(float(np.mean([x == y for x, y in pairs])))
        wt = 1.0 / n_p
        for x, y in pairs:
            # Symmetrize (x, y) and (y, x) so marginals are identical
            a_list.extend((x, y))
            b_list.extend((y, x))
            w_list.extend((0.5 * wt, 0.5 * wt))
    if len(a_list) < 40:
        return {"available": False}
    a = np.array(a_list, dtype=int)
    b = np.array(b_list, dtype=int)
    w = np.array(w_list, dtype=float)
    return {
        "available": True,
        "n_items": int(n_items),
        "n_pairs": int(len(a_list) // 2),
        "pairwise_qwk": _weighted_qwk(a, b, w),
        "exact_agreement": float(np.mean(item_exact)),
        "pairwise_qwk_pair_weighted_legacy": quadratic_weighted_kappa(a[::2], b[::2]),
        "exact_agreement_pair_weighted_legacy": float((a[::2] == b[::2]).mean()),
    }


def pairwise_judge_table(pairs: pd.DataFrame, jd: pd.DataFrame) -> pd.DataFrame:
    """Combine both presentation orders into f = P(A better) per pair; position consistency."""
    pw = jd[jd.kind == "pairwise"]
    rows = []
    for (j, item), g in pw.groupby(["judge", "item_id"]):
        ab = g[g.order == "ab"]
        ba = g[g.order == "ba"]
        if ab.empty or ba.empty:
            continue
        pab, pba = float(ab.p_first.iloc[0]), float(ba.p_first.iloc[0])
        wab, wba = ab.winner.iloc[0], ba.winner.iloc[0]
        flip = {"A": "B", "B": "A", "tie": "tie", None: None}
        rows.append({"judge": j, "item_id": item, "f_a": np.nanmean([pab, 1 - pba]),
                     "consistent": float(wab is not None and wab == flip.get(wba))})
    t = pd.DataFrame(rows)
    return t.merge(pairs[["item_id", "pair_key", "model_a", "model_b", "y_a", "n_votes"]], on="item_id") if len(t) else t


def pairwise_validation(table: pd.DataFrame, votes: pd.DataFrame) -> pd.DataFrame:
    """Agreement of judge vs individual expert votes (both excluding judge ties and matched-denominator)."""
    out = []
    v = votes[votes.y_a != 0.5]
    hh = []
    for _, g in v.groupby("pair_key"):
        r = g.y_a.values
        hh.extend(float(a == b) for a, b in itertools.combinations(r, 2))
    for j, g in table.groupby("judge"):
        m_all = v.merge(g[["pair_key", "f_a", "consistent"]], on="pair_key")
        parsed_m = m_all[m_all.f_a.notna()]
        non_tie = (parsed_m.f_a - 0.5).abs() > 1e-9
        m = parsed_m[non_tie]
        agree = float(((m.f_a > 0.5).astype(float) == m.y_a).mean()) if len(m) else np.nan
        # Matched-denominator agreement over all parsed non-tie human votes (judge ties counted as 0.0 disagreement)
        matched_agree = float((non_tie & ((parsed_m.f_a > 0.5).astype(float) == parsed_m.y_a)).mean()) if len(parsed_m) else np.nan
        out.append({
            "judge": j,
            "judge_human_agreement": agree,
            "judge_human_agreement_matched": matched_agree,
            "judge_tie_rate_on_nontie_human": float((~non_tie).mean()) if len(parsed_m) else np.nan,
            "n_votes": len(m),
            "n_votes_all": len(parsed_m),
            "position_consistency": float(g.consistent.mean()),
            "human_human_agreement": float(np.mean(hh)) if hh else np.nan,
            "n_hh_pairs": len(hh),
        })
    return pd.DataFrame(out)
