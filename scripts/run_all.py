#!/usr/bin/env python
"""One command, resumable: python scripts/run_all.py --config configs/full.yaml

Stages: data -> budget -> judge -> analyze -> report -> paper. Completed stages are skipped on
re-run; every API response is cached in results/<run>/cache.sqlite, so an interrupted run (crash,
sleep, rate limit, exhausted credit) resumes without paying twice."""
import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from metaaudit.config import load_config  # noqa: E402
from metaaudit.judges.budget import BudgetExceeded  # noqa: E402
from metaaudit.judges.client import CreditExhausted  # noqa: E402
from metaaudit.pipeline import STAGES, Pipeline  # noqa: E402


def _load_dotenv_quiet() -> None:
    """Silently load centralized (~/.research_secrets/.env) and local .env KEY=VALUE pairs without ever logging values."""
    repo_root = Path(__file__).resolve().parents[1]
    central_env = Path.home() / ".research_secrets" / ".env"
    for env_path in (central_env, Path.cwd() / ".env", repo_root / ".env"):
        if not env_path.is_file():
            continue
        for raw in env_path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v:
                os.environ.setdefault(k, v)


def main() -> int:
    _load_dotenv_quiet()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", nargs="*", default=None, help=f"subset of {STAGES}")
    ap.add_argument("--force-budget", action="store_true")
    ap.add_argument("--redo", nargs="*", default=[], help="stages to recompute (removes their done-marker)")
    ap.add_argument("--fresh", action="store_true", help="delete this run's results dir (keeps nothing)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(cfg["results_path"])
    if args.fresh and root.exists():
        # Preserve persistent campaign_budget.sqlite (and WAL sidecars) across --fresh runs
        # so aggregate spend tracking can never be accidentally wiped mid-campaign.
        for child in root.iterdir():
            if child.name.startswith("campaign_budget.sqlite"):
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(root / "run.log")])
    for st in args.redo:
        (root / "stages" / f"{st}.done").unlink(missing_ok=True)
    try:
        Pipeline(cfg).run(args.stages, force_budget=args.force_budget)
    except CreditExhausted as e:
        logging.error("API credit exhausted: %s\nTop up the balance and re-run the same command; "
                      "finished calls are cached.", e)
        return 3
    except BudgetExceeded as e:
        logging.error("%s. Raise budget_usd and re-run the same command.", e)
        return 4
    logging.info("done -> %s/FINAL_REPORT.md", root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
