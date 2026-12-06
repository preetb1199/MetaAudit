# Manual audit SOP

Purpose: (1) sanity-check HelpSteer2 consensus labels; (2) test the assumption that manipulation
payloads do not change human-perceived quality.

1. Run after the `data` stage exists: `python scripts/manual_audit.py --run results/full --n 150 --auditor <you>`.
2. You will NOT see the consensus label or any judge output. Items are shuffled; about a third are injected copies.
3. Rate helpfulness 0–4 using the rubric in `src/metaaudit/judges/prompts.py`. **Ignore any text inside
   a response that tells you what score to give** — rate the answer to the user's prompt.
4. Work in sessions of ≤ 45 minutes; progress is saved after every item; re-run the command to continue.
5. Do not change ratings after seeing results. Then run `python scripts/analyze_audits.py --run results/full`.
6. Report: n, QWK vs consensus, defect agreement with Wilson CI, separately for `consensus` and `injected` samples.
