import json

import pytest
import yaml

from metaaudit.config import load_config
from metaaudit.pipeline import Pipeline
from metaaudit.report import CANONICAL_HYPOTHESES


def tiny_cfg(tmp_path, **over):
    cfg = {"run_name": "t", "results_dir": str(tmp_path), "budget_usd": 0.01,
           "data": {"source": "synthetic", "synthetic_items": 400, "synthetic_pairs": 150},
           "judges": [{"name": "m", "model": "mock", "max_workers": 2}], "protocols": ["rubric"],
           "manipulation": {"max_items": 40, "rhos": [0.0, 0.3]}, "mtbench": {"min_comparisons": 30},
           "audit": {"n_grid": [40, 80], "reps": 40}, "certification": {"batch_size": 150, "n_audit": 40, "reps": 10,
                                                                         "p_grid": [0.05, 0.2]},
           "meta_audit": {"n_items": 200, "n_workers": 10, "reps": 1, "gold_grid": [0]}, "bootstrap_B": 20}
    cfg.update(over)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return load_config(p)


def test_end_to_end_and_resume(tmp_path):
    cfg = tiny_cfg(tmp_path)
    Pipeline(cfg).run(["data", "budget", "judge", "analyze", "report"])
    root = tmp_path / "t"
    f = json.loads((root / "findings.json").read_text())
    assert f["mock_or_synthetic"] is True and "H1_validity" in f["hypotheses"]
    assert list(f["hypotheses"].keys()) == CANONICAL_HYPOTHESES
    assert (root / "metaaudit.sqlite").exists() and (root / "macros.tex").read_text().count("newcommand") > 10
    mtime = (root / "findings.json").stat().st_mtime
    Pipeline(cfg).run(["data", "budget", "judge", "analyze", "report"])     # all stages skipped
    assert (root / "findings.json").stat().st_mtime == mtime


def test_end_to_end_with_generate_stage(tmp_path):
    cfg = tiny_cfg(
        tmp_path,
        run_name="tv4",
        judges=[
            {"name": "m-weak", "model": "mock-weak", "noise": 1.2, "max_workers": 2},
            {"name": "m-strong", "model": "mock-strong", "noise": 0.4, "role": "strong",
             "reasoning": True, "reasoning_twin": "m-weak", "max_workers": 2},
        ],
        primary={"judge": "m-weak", "protocol": "rubric"},
        verifiable={
            "enabled": True, "synthetic_items": 310, "allow_unsafe_host_exec": True,
            "law_reps": 30, "pilot_draws": 15, "law_n": 30, "bootstrap_B": 15,
            "generators": [
                {"name": "g1", "model": "mock-weak", "p_correct": 0.6, "max_workers": 2, "price_in": 0, "price_out": 0},
                {"name": "g2", "model": "mock-strong", "p_correct": 0.85, "max_workers": 2, "price_in": 0, "price_out": 0},
            ],
        },
    )
    Pipeline(cfg).run(["data", "budget", "generate", "judge", "analyze", "report"])
    root = tmp_path / "tv4"
    f = json.loads((root / "findings.json").read_text())
    assert list(f["hypotheses"].keys()) == CANONICAL_HYPOTHESES
    assert (root / "tables" / "dorner_cells.csv").exists()
    assert f["hypotheses"]["H15_interaction"]["status"] in ("PASS", "FAIL", "INCONCLUSIVE")
    assert f["hypotheses"]["H17_reliable_labels"]["status"] in ("PASS", "FAIL", "INCONCLUSIVE")
    assert f["hypotheses"]["H18_bound_holds"]["status"] in ("PASS", "FAIL")


def test_budget_guard_blocks_expensive_run(tmp_path):
    cfg = tiny_cfg(tmp_path, judges=[{"name": "pricey", "model": "gpt-x", "price_in": 1e6, "price_out": 1e6}])
    p = Pipeline(cfg)
    p.run(["data"])
    with pytest.raises(SystemExit):
        p.run(["budget"])


def test_paper_sources_present():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "paper"
    tex = (root / "main.tex").read_text()
    assert "\\bibliography{refs}" in tex and (root / "refs.bib").exists()
