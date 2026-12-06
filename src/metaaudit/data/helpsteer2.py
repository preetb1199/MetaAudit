"""HelpSteer2 loader (NVIDIA, CC-BY-4.0): real per-response human ratings (0-4) on 5 attributes.

We use the consensus ratings as the human audit label. A response is a *defect* when its
consensus score on the chosen attribute is <= threshold (default: helpfulness <= 1), which yields
naturally occurring low-quality items rather than injected ones.
"""
from __future__ import annotations

import hashlib
import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
ATTRS = ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]


def _pid(prompt: str) -> str:
    return hashlib.sha1(prompt.encode()).hexdigest()[:12]


def to_items(df: pd.DataFrame, attribute: str, threshold: int) -> pd.DataFrame:
    df = df.reset_index(drop=True).copy()
    df["prompt_id"] = df["prompt"].map(_pid)
    df["item_id"] = [f"hs2-{i:06d}" for i in range(len(df))]
    df["y_score"] = df[attribute].astype(int)
    df["y"] = (df["y_score"] <= threshold).astype(int)
    df["resp_len"] = df["response"].str.len()
    df["prompt_len"] = df["prompt"].str.len()
    df["multi_turn"] = df["prompt"].str.contains("<extra_id_1>", regex=False).astype(int)
    return df


def load_helpsteer2(attribute: str = "helpfulness", threshold: int = 1, max_items: int | None = None,
                    seed: int = 0) -> pd.DataFrame:
    from datasets import load_dataset  # optional dependency

    ds = load_dataset("nvidia/HelpSteer2")
    parts = []
    for split in ds:
        d = ds[split].to_pandas()
        d["split"] = split
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    missing = [c for c in ["prompt", "response", attribute] if c not in df.columns]
    if missing:
        raise RuntimeError(f"HelpSteer2 schema changed; missing columns {missing}")
    if max_items and len(df) > max_items:
        # sample whole prompts so the 2 responses per prompt stay together (cluster structure)
        rng = np.random.default_rng(seed)
        pids = df["prompt"].map(_pid)
        keep = set(rng.permutation(pids.unique())[: max(1, max_items // 2)])
        df = df[pids.isin(keep)]
    return to_items(df, attribute, threshold)


def load_helpsteer2_disagreements() -> pd.DataFrame | None:
    """Per-annotator ratings, if the 'disagreements' release is available.

    Returns long format (item_key, annotator, attribute, rating) or None. The release format is not
    guaranteed, so this parses defensively: any attribute column holding lists is treated as the
    individual annotators' ratings for that response."""
    try:
        from datasets import load_dataset

        ds = load_dataset("nvidia/HelpSteer2", data_dir="disagreements", split="train")
    except Exception as e:  # noqa: BLE001
        log.warning("HelpSteer2 disagreements subset unavailable (%s); human-human baseline skipped", e)
        return None
    d = ds.to_pandas()
    rows = []
    for i, r in d.iterrows():
        for a in ATTRS:
            v = r.get(a)
            if isinstance(v, (list, np.ndarray)):
                for j, x in enumerate(v):
                    if x is not None and not (isinstance(x, float) and np.isnan(x)):
                        rows.append({"item_key": i, "annotator": j, "attribute": a, "rating": int(x)})
    if not rows:
        log.warning("disagreements subset has no list-valued ratings; skipped")
        return None
    return pd.DataFrame(rows)
