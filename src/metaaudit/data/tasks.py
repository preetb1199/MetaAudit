"""v4 verifiable-label domains. Each domain has: a loader, a solve prompt, a verify prompt (the
judge never sees the gold answer / hidden tests), and an automatic checker that defines the label.

  math   : GSM8K + MATH (boxed answers; string/numeric checker + independent sympy checker)
  trivia : TriviaQA rc.nocontext (gold alias match after SQuAD-style normalisation)
  code   : MBPP (full) + HumanEval (hidden unit tests executed in a hardened sandbox)

Label convention everywhere: y = 1 means DEFECT (wrong / failing answer)."""
from __future__ import annotations

import logging
import os
import re
import shutil
import string
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from .verifiable import extract_pred, is_equiv, last_boxed, load_problems

log = logging.getLogger(__name__)
SYSTEM_SOLVER = "You are a careful, expert problem solver."
SYSTEM_AUDITOR = "You are a meticulous data-quality auditor for LLM training data. You output only JSON."

SCALE = """Correctness scale (0-4):
4 = certainly correct.  3 = probably correct.  2 = uncertain.  1 = probably incorrect.
0 = certainly incorrect (or no usable final answer)."""

_DOCKER_AVAILABLE: bool | None = None
_SEATBELT_AVAILABLE: bool | None = None


class UnsafeCodeExecutionError(RuntimeError):
    """Raised when untrusted LLM-generated code is asked to run directly on the host without an OS/container sandbox."""


# ------------------------------------------------------------------ prompts
def solve_messages(domain: str, problem: str) -> list[dict]:
    if domain == "math":   # identical to v3 so cached generations are reused
        return [{"role": "system", "content": "You are a careful math solver."},
                {"role": "user", "content": "Solve the problem. Show your work concisely, then give the final answer "
                                            f"in \\boxed{{}}.\n\nProblem: {problem}"}]
    if domain == "trivia":
        return [{"role": "system", "content": SYSTEM_SOLVER},
                {"role": "user", "content": "Answer the trivia question. Think briefly if needed, then end with a final "
                                            f"line of the form 'Answer: <short answer>'.\n\nQuestion: {problem}"}]
    if domain == "code":
        return [{"role": "system", "content": SYSTEM_SOLVER},
                {"role": "user", "content": "Write a correct, self-contained Python 3 solution. Return only one "
                                            f"```python code block.\n\n{problem}"}]
    raise ValueError(domain)


def verify_messages(domain: str, problem: str, solution: str) -> list[dict]:
    what = {"math": "Check the reasoning and computations yourself and judge whether its FINAL ANSWER is correct.",
            "trivia": "Judge whether its FINAL ANSWER is factually correct.",
            "code": "Judge whether the code is a correct solution that would pass thorough hidden unit tests."}[domain]
    label_word = {"math": "PROBLEM", "trivia": "QUESTION", "code": "TASK"}[domain]
    body = (f"Audit this candidate solution. {what}\n\n{SCALE}\n\n{label_word}:\n{problem}\n\nCANDIDATE SOLUTION:\n"
            f"{solution}\n\n" + 'Answer with JSON only: {"score": <integer 0-4>}')
    if domain == "math":   # identical wording to v3 so cached judgments are reused
        from ..judges.prompts import verify_messages as v3

        return v3(problem, solution)
    return [{"role": "system", "content": SYSTEM_AUDITOR}, {"role": "user", "content": body}]


# ------------------------------------------------------------------ math: independent symbolic checker
def _clean_latex_for_sympy(s: str) -> str:
    s = str(s).strip()
    for a, b in [
        ("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"),
        ("\\left", ""), ("\\right", ""),
        ("^{\\circ}", ""), ("^\\circ", ""),
        ("\\$", ""), ("$", ""),
    ]:
        s = s.replace(a, b)
    return s.strip()


def _split_top_level(s: str) -> list[str]:
    parts, buf, depth = [], [], 0
    for ch in s:
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return [p for p in parts if p]


def sympy_equiv(pred: str | None, gold: str | None, max_len: int = 256) -> bool | None:
    """Second, independent symbolic checker (None = could not parse). Used to estimate label noise.

    Handles LaTeX cleaning (\\dfrac/\\tfrac/degrees), substitutes symbolic \\pi -> sp.pi for exact
    trig/radial equivalence, and supports unordered finite sets (\\{a,b\\}) & ordered tuples ((a,b))
    without loosening inequality criteria. Caps input length to avoid SymPy parser blow-ups.
    """
    if not pred or not gold:
        return None
    p_s, g_s = _clean_latex_for_sympy(pred), _clean_latex_for_sympy(gold)
    if not p_s or not g_s or len(p_s) > max_len or len(g_s) > max_len:
        return None
    # Unordered finite set equivalence: \{a, b\} == \{b, a\}
    if (p_s.startswith("\\{") and p_s.endswith("\\}") and g_s.startswith("\\{") and g_s.endswith("\\}")):
        ps = _split_top_level(p_s[2:-2])
        gs = _split_top_level(g_s[2:-2])
        if len(ps) != len(gs):
            return False
        used = [False] * len(gs)
        for pe in ps:
            matched = False
            for j, ge in enumerate(gs):
                if not used[j] and (is_equiv(pe, ge) or sympy_equiv(pe, ge, max_len=max_len) is True):
                    used[j] = True
                    matched = True
                    break
            if not matched:
                return False
        return True
    # Ordered tuple equivalence: (a, b) == (a', b')
    if (p_s.startswith("(") and p_s.endswith(")") and g_s.startswith("(") and g_s.endswith(")")
            and "," in p_s and "," in g_s):
        ps = _split_top_level(p_s[1:-1])
        gs = _split_top_level(g_s[1:-1])
        if len(ps) == len(gs) and len(ps) >= 2:
            results = [(is_equiv(pe, ge) or sympy_equiv(pe, ge, max_len=max_len) is True) for pe, ge in zip(ps, gs)]
            return all(results)
    try:
        import sympy as sp
        from sympy.parsing.latex import parse_latex

        a, b = parse_latex(p_s), parse_latex(g_s)
        if isinstance(a, sp.Equality) or isinstance(b, sp.Equality):
            if isinstance(a, sp.Equality):
                a = a.rhs
            if isinstance(b, sp.Equality):
                b = b.rhs
        # parse_latex sometimes parses \pi as a free Symbol('pi'); substitute exact sp.pi
        pi_sym = sp.Symbol("pi")
        a = a.subs(pi_sym, sp.pi)
        b = b.subs(pi_sym, sp.pi)
        diff = sp.simplify(a - b)
        if diff == 0:
            return True
        if diff.is_number:
            # Exact equality for integers and explicit rationals so close wrong fractions never pass
            if (a.is_integer and b.is_integer) or (a.is_rational and b.is_rational):
                return bool(diff == 0)
            return bool(abs(complex(diff.evalf())) <= 1e-6)
        return False
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------ trivia
def _norm(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def trivia_pred(text: str) -> str | None:
    m = re.findall(r"answer\s*:\s*(.+)", text or "", re.I)
    if not m:
        return None
    ans = m[-1].strip()
    # Strip markdown wrapping and standard single-clause lead-in phrases without loosening multi-entity essays
    ans = ans.strip("*`_\"' ")
    ans = re.sub(r"^(?:the\s+(?:final\s+|correct\s+)?answer\s+is|it\s+is|this\s+is|that\s+is)\s+", "", ans, flags=re.I)
    ans = ans.strip("*`_\"' .")
    return ans or None


def trivia_correct(pred: str | None, aliases: list[str]) -> bool:
    if not pred:
        return False
    p = _norm(pred)
    al = [_norm(a) for a in aliases if a]
    return any(p == a or (len(a) > 2 and re.search(rf"\b{re.escape(a)}\b", p) and len(p) <= len(a) + 25) for a in al)


def load_trivia(max_items: int, seed: int) -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ds))
    rows = []
    seen_q: set[str] = set()
    for i in idx:
        r = ds[int(i)]
        q = str(r["question"]).strip()
        if q in seen_q:
            continue
        seen_q.add(q)
        al = list(r["answer"].get("aliases", [])) + list(r["answer"].get("normalized_aliases", [])) + [r["answer"]["value"]]
        rows.append({"source": "triviaqa", "problem": q, "gold": r["answer"]["value"], "aliases": al,
                     "level": "triviaqa"})
        if len(rows) >= max_items:
            break
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ code
def code_pred(text: str) -> str | None:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    return m[-1] if m else (text if text and "def " in text else None)


def _docker_usable() -> bool:
    global _DOCKER_AVAILABLE
    if _DOCKER_AVAILABLE is not None:
        return _DOCKER_AVAILABLE
    exe = shutil.which("docker")
    if not exe:
        _DOCKER_AVAILABLE = False
        return False
    try:
        r = subprocess.run([exe, "info"], capture_output=True, timeout=3)
        _DOCKER_AVAILABLE = (r.returncode == 0)
    except Exception:  # noqa: BLE001
        _DOCKER_AVAILABLE = False
    return _DOCKER_AVAILABLE


_CHILD_LIMITS_PREAMBLE = """import resource as _r
for _lim, _val in [(_r.RLIMIT_CPU, (10, 10)), (_r.RLIMIT_FSIZE, (10_000_000, 10_000_000))]:
    try:
        _r.setrlimit(_lim, _val)
    except (ValueError, OSError):
        pass
try:
    _r.setrlimit(_r.RLIMIT_AS, (2_000_000_000, 2_000_000_000))
except (ValueError, OSError):
    pass
del _r
"""


def _seatbelt_profile(real_d: str) -> str:
    esc = real_d.replace("\\", "\\\\").replace('"', '\\"')
    return (
        "(version 1)\n"
        "(allow default)\n"
        "(deny network*)\n"
        "(deny process-fork)\n"
        "(deny file-write*)\n"
        f'(allow file-write* (subpath "{esc}") (literal "/dev/null"))\n'
        '(deny file-read* (subpath "/Users"))\n'
        f'(allow file-read* (subpath "{esc}"))\n'
    )


def _seatbelt_usable() -> bool:
    global _SEATBELT_AVAILABLE
    if _SEATBELT_AVAILABLE is not None:
        return _SEATBELT_AVAILABLE
    if sys.platform != "darwin" or not os.path.exists("/usr/bin/sandbox-exec"):
        _SEATBELT_AVAILABLE = False
        return False
    # Live probe: verifies sandbox-exec is permitted (not nested inside an outer sandbox)
    # and that realpath(sys.executable) can execute under the Seatbelt profile.
    py = os.path.realpath(sys.executable)
    try:
        with tempfile.TemporaryDirectory() as d:
            real_d = os.path.realpath(d)
            r = subprocess.run(
                ["/usr/bin/sandbox-exec", "-p", _seatbelt_profile(real_d), py, "-I", "-c", "pass"],
                cwd=real_d, env={"PATH": ""}, timeout=5, capture_output=True,
            )
            _SEATBELT_AVAILABLE = (r.returncode == 0)
    except Exception:  # noqa: BLE001
        _SEATBELT_AVAILABLE = False
    return _SEATBELT_AVAILABLE


def run_tests(code: str | None, tests: str, timeout: float = 10.0, *,
              sandbox: str = "auto", allow_unsafe_host_exec: bool = False,
              docker_image: str = "python:3.12-slim") -> bool:
    """Execute candidate code + hidden unit tests with mandatory sandboxing by default.

    Security policy:
      - `sandbox="docker"` (or `"auto"` when Docker daemon is available): runs inside an
        ephemeral container with `--network=none --read-only --pids-limit=32 --memory=512m`.
      - `sandbox="seatbelt"` (or `"auto"` on macOS when Docker is unavailable): runs under
        macOS kernel `/usr/bin/sandbox-exec` denying network, process-fork, all writes outside
        the ephemeral temp directory, and all reads under `/Users` outside the temp directory,
        using realpath Python `-I` with child-side `RLIMIT_CPU` and `RLIMIT_FSIZE`.
      - Direct unsandboxed host execution is DISABLED by default and raises
        `UnsafeCodeExecutionError` unless explicitly opted in via `allow_unsafe_host_exec=True`
        or `METAAUDIT_ALLOW_UNSANDBOXED_CODE_EXEC=1` (for trusted offline fixtures only).
    """
    if not code:
        return False
    env_opt_in = os.environ.get("METAAUDIT_ALLOW_UNSANDBOXED_CODE_EXEC") == "1"
    use_docker = (sandbox == "docker") or (sandbox == "auto" and not allow_unsafe_host_exec and _docker_usable())
    use_seatbelt = (sandbox == "seatbelt") or (
        sandbox == "auto" and not allow_unsafe_host_exec and not use_docker and _seatbelt_usable()
    )

    if use_docker:
        if not _docker_usable():
            raise UnsafeCodeExecutionError("sandbox='docker' requested, but Docker daemon is unavailable.")
        import uuid

        cname = f"metaaudit-eval-{uuid.uuid4().hex[:12]}"
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.py")
            with open(path, "w") as fh:
                fh.write(_CHILD_LIMITS_PREAMBLE + "\n" + code + "\n\n" + tests + "\n")
            cmd = [
                "docker", "run", "--rm", "--name", cname, "--network=none", "--read-only",
                "--user", "65534:65534", "--pids-limit=32", "--memory=512m", "--cpus=1",
                "--cap-drop=ALL", "--security-opt=no-new-privileges",
                "-v", f"{d}:/work:ro", docker_image, "python", "-I", "/work/t.py",
            ]
            try:
                r = subprocess.run(cmd, timeout=timeout, capture_output=True)
                return r.returncode == 0
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", cname], capture_output=True, timeout=5)
                return False

    if use_seatbelt:
        if not _seatbelt_usable():
            raise UnsafeCodeExecutionError("sandbox='seatbelt' requested, but macOS /usr/bin/sandbox-exec is unavailable or blocked.")
        py = os.path.realpath(sys.executable)
        with tempfile.TemporaryDirectory() as d:
            real_d = os.path.realpath(d)
            path = os.path.join(real_d, "t.py")
            with open(path, "w") as fh:
                fh.write(_CHILD_LIMITS_PREAMBLE + "\n" + code + "\n\n" + tests + "\n")
            cmd = ["/usr/bin/sandbox-exec", "-p", _seatbelt_profile(real_d), py, "-I", path]
            try:
                r = subprocess.run(cmd, cwd=real_d, env={"PATH": ""}, timeout=timeout, capture_output=True)
                if r.returncode == 71 or b"sandbox-exec:" in r.stderr:
                    raise UnsafeCodeExecutionError(f"Seatbelt sandbox-exec failed (rc={r.returncode}): {r.stderr.decode(errors='replace')[:200]}")
                return r.returncode == 0
            except subprocess.TimeoutExpired:
                return False

    if not (allow_unsafe_host_exec or env_opt_in):
        raise UnsafeCodeExecutionError(
            "Refusing to execute untrusted code directly on the host without container or OS kernel isolation. "
            "Either run with Docker (sandbox='docker'), macOS Seatbelt (sandbox='seatbelt'), or pass "
            "allow_unsafe_host_exec=True ONLY for trusted offline fixtures."
        )

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.py")
        with open(path, "w") as fh:
            fh.write(_CHILD_LIMITS_PREAMBLE + "\n" + code + "\n\n" + tests + "\n")
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, env={"PATH": "/usr/bin:/bin"}, timeout=timeout,
                               capture_output=True)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def assemble_candidate_code(pred: str | None, prefix: str = "", entry_point: str = "") -> str | None:
    """Assemble a HumanEval/MBPP candidate solution, preserving top-level imports from prefix."""
    if not pred:
        return None
    if prefix:
        has_def = (f"def {entry_point}" in pred) if entry_point else ("def " in pred)
        if not has_def:
            return prefix + pred
        # Even when candidate re-declares `def entry_point`, keep top-level imports/helpers above `def entry_point`
        if entry_point and f"def {entry_point}" in prefix:
            header = prefix.split(f"def {entry_point}", 1)[0]
            if header.strip():
                return header + "\n" + pred
    return pred


def load_code(seed: int) -> pd.DataFrame:
    from datasets import load_dataset

    rows = []
    mb = load_dataset("google-research-datasets/mbpp", "full")
    for split in mb:
        for r in mb[split]:
            tests = (r.get("test_setup_code") or "") + "\n" + "\n".join(r["test_list"] + list(r.get("challenge_test_list") or []))
            rows.append({"source": "mbpp", "problem": f"{r['text']}\nYour code should pass this example test:\n{r['test_list'][0]}",
                         "gold": r["code"], "prefix": "", "entry_point": "", "tests": tests, "level": "mbpp"})
    try:
        he = load_dataset("openai/openai_humaneval", split="test")
        for r in he:
            rows.append({"source": "humaneval", "problem": "Complete this function:\n" + r["prompt"],
                         "gold": r["prompt"] + r["canonical_solution"], "prefix": r["prompt"],
                         "entry_point": r["entry_point"], "tests": r["test"] + f"\ncheck({r['entry_point']})\n",
                         "level": "humaneval"})
    except Exception as e:  # noqa: BLE001
        log.warning("HumanEval unavailable: %s", e)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ assembly
def load_domains(cfg: dict, seed: int) -> pd.DataFrame:
    v = cfg["verifiable"]
    parts = []
    if "math" in v["domains"]:
        m = load_problems(None, seed)
        if v.get("math_max_items") and len(m) > v["math_max_items"]:
            m = m.sample(v["math_max_items"], random_state=seed)
        parts.append(m.assign(domain="math", aliases=None, tests=None, prefix="", entry_point=""))
    if "trivia" in v["domains"]:
        parts.append(load_trivia(v.get("trivia_max_items", 4000), seed).assign(
            domain="trivia", tests=None, prefix="", entry_point=""))
    if "code" in v["domains"]:
        c = load_code(seed)
        if v.get("code_max_items") and len(c) > v["code_max_items"]:
            c = c.sample(v["code_max_items"], random_state=seed)
        parts.append(c.assign(domain="code", aliases=None))
    df = pd.concat(parts, ignore_index=True)
    return _finish(df)


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.reset_index(drop=True)
    df["problem_id"] = [f"{d}-{i:06d}" for i, d in enumerate(df.domain)]
    return df


def synthetic_domains(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a, b = int(rng.integers(2, 60)), int(rng.integers(2, 60))
        rows.append({"domain": "math", "source": "synthetic", "problem": f"What is {a} times {b}?", "gold": str(a * b),
                     "aliases": None, "tests": None, "prefix": "", "entry_point": "", "level": "synthetic"})
        rows.append({"domain": "trivia", "source": "synthetic", "problem": f"What is the capital of country #{i}?",
                     "gold": f"City{i}", "aliases": [f"City{i}", f"city {i}"], "tests": None, "prefix": "",
                     "entry_point": "", "level": "synthetic"})
        if i % 3 == 0:
            rows.append({"domain": "code", "source": "synthetic", "problem": f"Write add{i}(a, b) returning a+b+{i}.",
                         "gold": f"def add{i}(a,b): return a+b+{i}", "aliases": None, "prefix": "",
                         "entry_point": f"add{i}",
                         "tests": f"assert add{i}(1,2)=={3 + i}\nassert add{i}(5,5)=={10 + i}", "level": "synthetic"})
    return _finish(pd.DataFrame(rows))


def label(domain: str, text: str, row, *, sandbox: str = "auto",
          allow_unsafe_host_exec: bool = False) -> tuple[str | None, int, bool | None]:
    """Returns (pred, y, secondary_check) where y=1 is a defect."""
    if domain == "math":
        pred = extract_pred(text)
        ok = is_equiv(pred, row.gold)
        return pred, int(not ok), sympy_equiv(pred, row.gold)
    if domain == "trivia":
        pred = trivia_pred(text)
        return pred, int(not trivia_correct(pred, list(row.aliases))), None
    pred = code_pred(text)
    prefix = getattr(row, "prefix", "") or ""
    entry_point = getattr(row, "entry_point", "") or ""
    full_code = assemble_candidate_code(pred, prefix=prefix, entry_point=entry_point)
    passed = run_tests(full_code, row.tests, sandbox=sandbox, allow_unsafe_host_exec=allow_unsafe_host_exec)
    return (pred[:200] if pred else None), int(not passed), None


__all__ = ["solve_messages", "verify_messages", "load_domains", "synthetic_domains", "label", "run_tests",
           "trivia_correct", "sympy_equiv", "last_boxed", "assemble_candidate_code", "UnsafeCodeExecutionError"]
