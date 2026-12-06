"""Verifiable-label domain: math solutions whose correctness is checked automatically.

Problems: GSM8K (numeric answers) + MATH (boxed LaTeX answers). A generator LLM writes a
solution; the label is objective: defect = final answer does not match the gold answer. Judges
see the problem and solution but NOT the gold answer (reference-free auditing). Label reliability
is ~1 by construction, which is the contrast to HelpSteer2's noisy human labels."""
from __future__ import annotations

import logging
import re
from fractions import Fraction

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
MATH_SOURCES = ["EleutherAI/hendrycks_math", "qwedsacf/competition_math", "hendrycks/competition_math"]
MATH_CONFIGS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                "prealgebra", "precalculus"]


# ------------------------------------------------------------------ answer extraction / checking
def last_boxed(text: str) -> str | None:
    i = (text or "").rfind("\\boxed")
    if i < 0:
        i = (text or "").rfind("\\fbox")
        if i < 0:
            return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def gsm8k_gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def extract_pred(text: str) -> str | None:
    b = last_boxed(text)
    if b is not None:
        return b
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*\$?([^\n$]+)", text or "", re.I)
    return m[-1].strip() if m else None


def _unwrap_text(s: str) -> str:
    return re.sub(r"\\(?:text|textbf|mathrm|mbox)\{([^{}]*)\}", r"\1", s)


def normalize(s: str | None) -> str:
    if s is None:
        return ""
    s = _unwrap_text(str(s))
    for a, b in [("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""), ("\\!", ""),
                 ("\\,", ""), ("\\;", ""), ("^\\circ", ""), ("^{\\circ}", ""), ("\\%", ""), ("%", ""), ("\\$", ""),
                 ("$", ""), ("dollars", ""), ("units", ""), (" ", "")]:
        s = s.replace(a, b)
    s = re.sub(r"^[a-zA-Z]\s*=", "", s)            # x=5 -> 5
    s = s.rstrip(".").strip()
    # Strip arbitrary-length thousands separators (e.g. 1,000,000 -> 1000000) without mangling non-thousands digits
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt(\d)", r"\\sqrt{\1}", s)
    if re.fullmatch(r"-?\d+\.0+", s):
        s = s.split(".")[0]
    return s


def _to_exact_rational(s: str) -> Fraction | None:
    """Parse exact integers or explicit fractions (a/b or \\frac{a}{b}) without float rounding."""
    t = s.replace("{", "(").replace("}", ")")
    if re.fullmatch(r"-?\d+", t):
        return Fraction(int(t), 1)
    m = re.fullmatch(r"(-?)\\frac\((-?\d+)\)\((-?\d+)\)", t)
    if m and int(m.group(3)) != 0:
        val = Fraction(int(m.group(2)), int(m.group(3)))
        return -val if m.group(1) else val
    m = re.fullmatch(r"(-?\d+)/(-?\d+)", t)
    if m and int(m.group(2)) != 0:
        return Fraction(int(m.group(1)), int(m.group(2)))
    return None


def _to_float(s: str) -> float | None:
    s = s.replace("{", "(").replace("}", ")")
    m = re.fullmatch(r"(-?)\\frac\((-?[\d.]+)\)\((-?[\d.]+)\)", s)
    try:
        if m:
            v = float(m.group(2)) / float(m.group(3))
            return -v if m.group(1) else v
        m = re.fullmatch(r"(-?[\d.]+)/(-?[\d.]+)", s)
        if m:
            return float(m.group(1)) / float(m.group(2))
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


def is_equiv(pred: str | None, gold: str | None) -> bool:
    a, b = normalize(pred), normalize(gold)
    if not a or not b:
        return False
    if a == b:
        return True
    # Exact integer / explicit rational check prevents large-integer relative-tolerance false passes
    # (e.g., 28121601 vs 28121600 must be False even though |diff|/gold < 1e-6).
    ra, rb = _to_exact_rational(a), _to_exact_rational(b)
    if ra is not None and rb is not None:
        return ra == rb
    fa, fb = _to_float(a), _to_float(b)
    return fa is not None and fb is not None and abs(fa - fb) <= 1e-6 * max(1.0, abs(fb))


# ------------------------------------------------------------------ loaders
def load_problems(max_items: int | None = None, seed: int = 0) -> pd.DataFrame:
    from datasets import load_dataset

    rows = []
    g = load_dataset("openai/gsm8k", "main")
    for split in g:
        for r in g[split]:
            rows.append({"source": "gsm8k", "problem": r["question"], "gold": gsm8k_gold(r["answer"]), "level": "gsm8k"})
    got = False
    for src in MATH_SOURCES:
        try:
            parts = ([load_dataset(src, c) for c in MATH_CONFIGS] if src == "EleutherAI/hendrycks_math"
                     else [load_dataset(src)])
            for ds in parts:
                for split in ds:
                    for r in ds[split]:
                        gold = last_boxed(r["solution"])
                        if gold:
                            rows.append({"source": "math", "problem": r["problem"], "gold": gold,
                                         "level": str(r.get("level", ""))})
            got = True
            log.info("MATH loaded from %s", src)
            break
        except Exception as e:  # noqa: BLE001
            log.warning("MATH source %s unavailable: %s", src, e)
    if not got:
        log.warning("no MATH source available; verifiable domain uses GSM8K only")
    df = pd.DataFrame(rows).drop_duplicates("problem").reset_index(drop=True)
    if max_items and len(df) > max_items:
        df = df.sample(max_items, random_state=seed).reset_index(drop=True)
    df["item_id"] = [f"vf-{i:06d}" for i in range(len(df))]
    return df


def synthetic_problems(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a, b = rng.integers(2, 99, n), rng.integers(2, 99, n)
    return pd.DataFrame({"item_id": [f"vf-{i:06d}" for i in range(n)],
                         "source": np.where(np.arange(n) % 2, "gsm8k", "math"),
                         "problem": [f"What is {x} times {y}?" for x, y in zip(a, b)],
                         "gold": [str(x * y) for x, y in zip(a, b)], "level": "synthetic"})
