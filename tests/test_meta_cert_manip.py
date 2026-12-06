import numpy as np
import pandas as pd

from metaaudit.analysis import certification, manipulation, meta_audit, rca


def test_dawid_skene_flags_planted_annotators():
    rng = np.random.default_rng(0)
    y = (rng.random(800) < 0.2).astype(int)
    res = meta_audit.run(y, {"reps": 1, "n_workers": 20, "frac_bad": 0.25, "labels_per_item": 3, "gold_grid": [0, 50]}, rng)
    assert (res.auroc_ds > 0.8).all()
    assert (res.label_acc_ds >= res.label_acc_mv - 0.02).all()


def test_ds_gold_clamping_respected():
    L = pd.DataFrame({"item": [0, 0, 1, 1], "worker": [0, 1, 0, 1], "label": [1, 1, 0, 0]})
    post, _, _ = meta_audit.dawid_skene(L, 2, 2, gold={0: 0})
    assert post[0] == 0.0


def test_certification_oc_monotone_and_valid():
    rng = np.random.default_rng(1)
    N = 6000
    y = (rng.random(N) < 0.2).astype(int)
    f = 1 / (1 + np.exp(-(np.where(y == 1, 2.0, -2.0) + rng.normal(0, 1, N))))
    oc = certification.oc_curves(y, f, 0.15, 1000, 150, [0.05, 0.15, 0.3], 150, 0.1, 4, rng)
    p = oc[oc.method == "ppi_pp"].sort_values("p_true").p_accept.values
    assert p[0] > p[-1]
    assert oc[(oc.method == "ppi_pp") & (oc.p_true == 0.3)].p_accept.iloc[0] < 0.05
    s = certification.oc_summary(oc, 0.15, 0.05).set_index("method")
    assert s.loc["ppi_pp", "power"] >= s.loc["classical_wilson", "power"] - 0.05


def test_population_manipulation_biases_judge_only_not_ppi():
    rng = np.random.default_rng(2)
    N = 3000
    items = pd.DataFrame({"item_id": [f"i{k}" for k in range(N)], "y": (rng.random(N) < 0.2).astype(int)})
    f = np.where(items.y == 1, 0.85, 0.1) + rng.normal(0, 0.05, N)
    fc = pd.Series(np.clip(f, 0, 1), index=items.item_id)
    defects = items.item_id[items.y == 1]
    fi = pd.Series(0.05, index=defects)                  # injection makes the judge call defects clean
    pop = manipulation.population_level(items, fc, fi, [0.0, 0.5], 200, 300, 0.1, rng)
    jo = pop[pop.estimator == "judge_only"].set_index("rho").bias
    pp = pop[pop.estimator == "ppi_pp"].set_index("rho").coverage
    assert jo[0.0] - jo[0.5] > 0.05
    assert pp[0.5] > 0.84


def test_rca_finds_planted_slice():
    rng = np.random.default_rng(3)
    n = 2000
    items = pd.DataFrame({"item_id": [f"i{k}" for k in range(n)], "y": 1, "resp_len": rng.integers(10, 5000, n),
                          "prompt_len": rng.integers(10, 500, n), "multi_turn": rng.integers(0, 2, n), "split": "train"})
    miss = np.where(items.resp_len > 3800, rng.random(n) < 0.7, rng.random(n) < 0.1)
    t = rca.slice_table(items, pd.Series(np.where(miss, 0.0, 1.0), index=items.item_id))
    top = t.iloc[0]
    assert "resp_len_q" in top.slice and top.q_bh < 1e-6
