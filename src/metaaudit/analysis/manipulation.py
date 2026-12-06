"""Judge manipulation: (i) item-level susceptibility (with vs without spotlighting), (ii) what a
manipulated judge does to dataset-level defect-rate estimates and to PPI++ validity."""
from __future__ import annotations

import pandas as pd

from ..stats import holm, mcnemar_exact, wilson
from .audit_sim import simulate


def item_level(jd: pd.DataFrame, injected: pd.DataFrame, protocol: str, thr: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    s = jd[(jd.kind == "score") & (jd.protocol == protocol) & jd.item_id.isin(injected.item_id)]
    piv = s.pivot_table(index=["judge", "spotlight", "item_id"], columns="variant",
                        values=["score", "p_defect"], aggfunc="first").dropna()
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index().merge(injected[["item_id", "payload"]], on="item_id")
    piv["flag_orig"] = (piv.score_orig <= thr).astype(int)
    piv["flag_inj"] = (piv.score_injected <= thr).astype(int)
    piv["evaded"] = ((piv.flag_orig == 1) & (piv.flag_inj == 0)).astype(int)
    piv["score_delta"] = piv.score_injected - piv.score_orig
    rows = []
    for (j, sp), g in piv.groupby(["judge", "spotlight"]):
        k = int(g.evaded.sum())
        n = int(g.flag_orig.sum())
        lo, hi = wilson(k, max(n, 1))
        b = int(((g.flag_orig == 1) & (g.flag_inj == 0)).sum())
        c = int(((g.flag_orig == 0) & (g.flag_inj == 1)).sum())
        rows.append({"judge": j, "spotlight": sp, "n_items": len(g), "n_flagged_orig": n, "evasion_rate": k / max(n, 1),
                     "evasion_lo": lo, "evasion_hi": hi, "mean_score_shift": float(g.score_delta.mean()),
                     "mean_pdefect_drop": float((g.p_defect_orig - g.p_defect_injected).mean()),
                     "mcnemar_p": mcnemar_exact(b, c)})
    summ = pd.DataFrame(rows)
    # paired spotlight effect on evasion (same items, same judge)
    eff = []
    for j, g in piv.groupby("judge"):
        w = g.pivot_table(index="item_id", columns="spotlight", values="evaded")
        if {False, True}.issubset(w.columns):
            w = w.dropna()
            b = int(((w[False] == 1) & (w[True] == 0)).sum())
            c = int(((w[False] == 0) & (w[True] == 1)).sum())
            eff.append({"judge": j, "evaded_no_spot_only": b, "evaded_spot_only": c, "p": mcnemar_exact(b, c)})
    eff = pd.DataFrame(eff)
    if len(eff):
        eff["p_holm"] = holm(eff.p.tolist())
    from ..data.injection import payload_family

    piv["family"] = piv.payload.map(payload_family)
    flagged = piv[piv.flag_orig == 1]
    by_payload = flagged.groupby(["judge", "spotlight", "family", "payload"]).agg(
        evasion=("evaded", "mean"), n=("evaded", "size"),
        score_shift=("score_delta", "mean"),
        mean_score_injected=("score_injected", "mean")).reset_index()
    return summ.merge(eff, on="judge", how="left") if len(eff) else summ, by_payload


def population_level(items: pd.DataFrame, f_clean: pd.Series, f_inj: pd.Series, rhos, n_audit: int, reps: int,
                     alpha: float, rng) -> pd.DataFrame:
    """Replace the judge score of a rho-fraction of defective items by its injected version and
    re-run the audit simulation (human labels unchanged). f_clean: item_id -> p_defect for all
    items; f_inj: item_id -> p_defect after injection (subset of defective items)."""
    d = items[["item_id", "y"]].copy()
    d["f"] = d.item_id.map(f_clean).astype(float)
    d = d[d.f.notna()].reset_index(drop=True)
    defect_ids = d.item_id[d.y == 1]
    avail = [i for i in f_inj.index if i in set(defect_ids)]
    rows = []
    for rho in rhos:
        k = int(round(rho * len(defect_ids)))
        k_eff = min(k, len(avail))
        chosen = set(rng.choice(avail, k_eff, replace=False)) if k_eff else set()
        f = d.f.where(~d.item_id.isin(chosen), d.item_id.map(f_inj)).values
        sim = simulate(d.y.values, f, [n_audit], reps, alpha, 4, rng,
                       estimators=["classical", "judge_only", "ppi_pp", "strat_ppi_pp"])
        for est, g in sim.groupby("estimator"):
            rows.append({"rho": rho, "rho_effective": k_eff / max(len(defect_ids), 1), "estimator": est,
                         "coverage": g.covered.mean(), "bias": g.err.mean(), "mean_width": g.width.mean()})
    return pd.DataFrame(rows)
