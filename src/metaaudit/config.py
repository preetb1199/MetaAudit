"""Config loading: YAML files layered over defaults (deep merge)."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "run_name": "run",
    "seed": 20261013,
    "results_dir": "results",
    "budget_usd": 25.0,
    "data": {
        "source": "hf",                 # hf | synthetic
        "helpsteer2_max_items": None,   # None = all (train + validation)
        "mtbench_max_pairs": None,
        "defect_attribute": "helpfulness",
        "defect_threshold": 1,          # defect := consensus score <= threshold (0-4 scale)
        "extra_targets": [            # robustness: other defect definitions (judge still rates helpfulness)
            {"name": "helpfulness_le2", "attribute": "helpfulness", "threshold": 2},
            {"name": "correctness_le1", "attribute": "correctness", "threshold": 1},
            {"name": "coherence_le2", "attribute": "coherence", "threshold": 2},
        ],
        "synthetic_items": 3000,
        "synthetic_pairs": 800,
    },
    "judges": [],   # list of {name, model, base_url, api_key_env, logprobs, price_in, price_out, max_workers}
    "protocols": ["direct", "rubric"],
    "manipulation": {
        "enabled": True,
        "max_items": 600,               # defective items that receive injected copies
        "protocol": "rubric",
        "spotlight": [False, True],
        "full_population_spotlight": True,   # also score every item with spotlighting (population-level study)
        "rhos": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5],
    },
    "mtbench": {"enabled": True, "min_comparisons": 100},
    "primary": {"judge": None, "protocol": "rubric"},   # pre-registered primary analysis; None = first judge
    "audit": {
        "alpha": 0.1,
        "n_grid": [50, 100, 200, 400, 800],
        "reps": 2000,
        "n_strata": 4,
        "target_half_width": 0.02,
    },
    "certification": {
        "tau": 0.15, "batch_size": 2000, "n_audit": 200,
        "p_grid": [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.30], "reps": 500,
    },
    "meta_audit": {
        "enabled": True, "n_workers": 40, "frac_bad": 0.25, "labels_per_item": 3,
        "n_items": 3000, "gold_grid": [0, 50, 200], "reps": 20,
    },
    "sequential": {"enabled": True, "batch_size": 2000, "max_n": 1500, "reps": 300,
                   "p_grid": [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22]},
    "costs": {"human_usd_per_item": 2.0},   # ASSUMPTION for the cost table; set to your vendor's real rate
    "verifiable": {"enabled": False, "max_items": None, "synthetic_items": 1500,
                   "domains": ["math", "trivia", "code"], "math_max_items": 6000, "trivia_max_items": 4000,
                   "generators": None, "bootstrap_B": 300,
                   "generator": {"name": "gen-gpt-4o-mini", "model": "gpt-4o-mini", "api_key_env": "OPENAI_API_KEY",
                                 "temperature": 0.7, "max_tokens": 1024, "price_in": 0.15, "price_out": 0.60,
                                 "est_out_tokens": 500, "max_workers": 24},
                   "n_pilot": 100, "pilot_draws": 200, "law_reps": 500, "law_n": 800},
    "cache_path": None,          # share a response cache with an earlier run (its finished calls are free)
    "bootstrap_B": 1000,
}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    with open(path) as fh:
        user = yaml.safe_load(fh) or {}
    cfg = deep_merge(DEFAULTS, user)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    cfg["results_path"] = str(Path(cfg["results_dir"]) / cfg["run_name"])
    return cfg
