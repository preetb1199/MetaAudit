"""MT-Bench human judgments (LMSYS): expert pairwise votes between chatbot responses.

Used as a second real-human domain: (i) judge-vs-human agreement against a human-human ceiling
(pairs voted on by more than one expert), and (ii) prediction-powered estimation of each model's
human win rate from few human votes.
"""
from __future__ import annotations

import pandas as pd


def _turns(conv, turn: int) -> list[dict]:
    msgs = [{"role": m["role"], "content": m["content"]} for m in conv]
    return msgs[: 2 * int(turn)]


def to_pairs(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (pairs, votes). pairs: one row per (question, model_a, model_b, turn) with the mean
    human outcome y_a (1 = A wins, 0.5 tie, 0 = B wins). votes: one row per expert vote."""
    raw = raw.copy()
    win = {"model_a": 1.0, "model_b": 0.0}
    raw["y_a"] = raw["winner"].map(lambda w: win.get(w, 0.5))
    raw["pair_key"] = (raw["question_id"].astype(str) + "|" + raw["model_a"] + "|" + raw["model_b"]
                       + "|" + raw["turn"].astype(str))
    votes = raw[["pair_key", "judge", "y_a"]].rename(columns={"judge": "annotator"})
    first = raw.drop_duplicates("pair_key").set_index("pair_key")
    agg = raw.groupby("pair_key")["y_a"].agg(["mean", "count"])
    pairs = pd.DataFrame({
        "pair_key": agg.index,
        "question_id": first.loc[agg.index, "question_id"].values,
        "model_a": first.loc[agg.index, "model_a"].values,
        "model_b": first.loc[agg.index, "model_b"].values,
        "turn": first.loc[agg.index, "turn"].values,
        "conv_a": [_turns(first.loc[k, "conversation_a"], first.loc[k, "turn"]) for k in agg.index],
        "conv_b": [_turns(first.loc[k, "conversation_b"], first.loc[k, "turn"]) for k in agg.index],
        "y_a": agg["mean"].values,
        "n_votes": agg["count"].values,
    }).reset_index(drop=True)
    pairs["item_id"] = [f"mtb-{i:05d}" for i in range(len(pairs))]
    return pairs, votes


def load_mtbench(max_pairs: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    from datasets import load_dataset

    raw = load_dataset("lmsys/mt_bench_human_judgments", split="human").to_pandas()
    need = {"question_id", "model_a", "model_b", "winner", "judge", "conversation_a", "conversation_b", "turn"}
    if not need.issubset(raw.columns):
        raise RuntimeError(f"MT-Bench schema changed; have {sorted(raw.columns)}")
    pairs, votes = to_pairs(raw)
    if max_pairs:
        pairs = pairs.iloc[:max_pairs]
        votes = votes[votes["pair_key"].isin(pairs["pair_key"])]
    return pairs, votes
