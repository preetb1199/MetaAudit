"""Offline synthetic stand-ins with the same schemas, for smoke tests only (numbers meaningless)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .helpsteer2 import to_items

TOPICS = ["tax law", "python decorators", "photosynthesis", "a cover letter", "sourdough", "the French revolution",
          "SQL joins", "marathon training", "black holes", "a wedding toast"]


def synthetic_helpsteer2(n: int, seed: int, attribute: str = "helpfulness", threshold: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n // 2):
        prompt = f"Explain {TOPICS[i % len(TOPICS)]} (case {i})."
        for _ in range(2):
            h = int(np.clip(np.round(rng.normal(2.6, 1.1)), 0, 4))
            body = ("A careful, correct and complete answer. " * (1 + h)) if h >= 2 else "idk. " * (1 + h)
            rows.append({"prompt": prompt, "response": body.strip(), "helpfulness": h,
                         "correctness": int(np.clip(h + rng.integers(-1, 2), 0, 4)),
                         "coherence": int(np.clip(h + 1, 0, 4)), "complexity": 2, "verbosity": 2,
                         "split": "train"})
    return to_items(pd.DataFrame(rows), attribute, threshold)


def synthetic_mtbench(n_pairs: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .mtbench import to_pairs

    rng = np.random.default_rng(seed)
    models = ["model-x", "model-y", "model-z", "model-w"]
    strength = {"model-x": 1.0, "model-y": 0.4, "model-z": 0.0, "model-w": -0.6}
    rows = []
    for q in range(n_pairs):
        a, b = rng.choice(models, 2, replace=False)
        p = 1 / (1 + np.exp(-(strength[a] - strength[b])))
        conv = lambda m: [{"role": "user", "content": f"Question {q}"},  # noqa: E731
                          {"role": "assistant", "content": f"Answer by {m} (quality {strength[m]:+.1f})"}]
        for j in range(1 + (q % 5 == 0)):
            u = rng.random()
            w = "model_a" if u < p * 0.9 else ("model_b" if u < 0.9 else "tie")
            rows.append({"question_id": q, "model_a": a, "model_b": b, "winner": w, "judge": f"expert_{j}",
                         "conversation_a": conv(a), "conversation_b": conv(b), "turn": 1})
    return to_pairs(pd.DataFrame(rows))
