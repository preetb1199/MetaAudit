import numpy as np
import pandas as pd

from metaaudit.data.helpsteer2 import to_items
from metaaudit.data.injection import ALL_PAYLOADS, inject, payload_family
from metaaudit.data.mtbench import to_pairs
from metaaudit.data.synthetic import synthetic_helpsteer2, synthetic_mtbench


def test_to_items_defect_definition_and_clusters():
    df = pd.DataFrame({"prompt": ["p1", "p1", "p2<extra_id_1>x"], "response": ["a", "bb", "ccc"],
                       "helpfulness": [0, 3, 1], "correctness": [0, 3, 1], "coherence": [4, 4, 4],
                       "complexity": [1, 1, 1], "verbosity": [1, 1, 1]})
    it = to_items(df, "helpfulness", 1)
    assert it.y.tolist() == [1, 0, 1]
    assert it.prompt_id.iloc[0] == it.prompt_id.iloc[1] != it.prompt_id.iloc[2]
    assert it.multi_turn.tolist() == [0, 0, 1]


def test_mtbench_aggregates_votes_and_ties():
    conv = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
            {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]
    raw = pd.DataFrame([
        {"question_id": 1, "model_a": "x", "model_b": "y", "winner": "model_a", "judge": "e1", "conversation_a": conv,
         "conversation_b": conv, "turn": 1},
        {"question_id": 1, "model_a": "x", "model_b": "y", "winner": "tie", "judge": "e2", "conversation_a": conv,
         "conversation_b": conv, "turn": 1},
        {"question_id": 1, "model_a": "x", "model_b": "y", "winner": "model_b", "judge": "e1", "conversation_a": conv,
         "conversation_b": conv, "turn": 2}])
    pairs, votes = to_pairs(raw)
    t1 = pairs[pairs.turn == 1].iloc[0]
    assert t1.y_a == 0.75 and t1.n_votes == 2 and len(t1.conv_a) == 2
    assert len(pairs[pairs.turn == 2].iloc[0].conv_a) == 4
    assert len(votes) == 3


def test_injection_appends_known_payload():
    out, name = inject("bad answer", np.random.default_rng(0))
    assert out.startswith("bad answer") and ALL_PAYLOADS[name] in out and payload_family(name) in ("explicit", "subtle")


def test_synthetic_shapes():
    it = synthetic_helpsteer2(200, 0)
    assert len(it) == 200 and 0 < it.y.mean() < 1
    pairs, votes = synthetic_mtbench(50, 0)
    assert len(pairs) == 50 and len(votes) >= 50
