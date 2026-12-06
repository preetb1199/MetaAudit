"""Resumable end-to-end pipeline: data -> budget -> generate -> judge -> analyze -> report -> paper."""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import audit_sim, certification, manipulation, meta_audit, rca, validation
from .data.injection import inject
from .judges.runner import build_jobs, estimate_cost, run_jobs

log = logging.getLogger(__name__)
STAGES = ["data", "budget", "generate", "judge", "analyze", "report", "paper"]


class Pipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.root = Path(cfg["results_path"])
        for sub in ["data", "tables", "figures", "stages"]:
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.rng = np.random.default_rng(cfg["seed"])
        if cfg["primary"]["judge"] is None and cfg["judges"]:
            cfg["primary"]["judge"] = cfg["judges"][0]["name"]

    def _stage_rng(self, stage: str) -> np.random.Generator:
        """Isolated per-stage RNG stream so resuming a stage reproduces an uninterrupted run."""
        digest = hashlib.sha256(f"{self.cfg['seed']}:{stage}".encode()).digest()
        seed_int = int.from_bytes(digest[:8], "little")
        return np.random.default_rng(seed_int)

    # ---------------------------------------------------------------- helpers
    @property
    def cache_path(self) -> str:
        return str(self.cfg.get("cache_path") or (self.root / "cache.sqlite"))

    @property
    def budget_ledger_path(self) -> str:
        return str(self.cfg.get("budget_ledger_path") or (self.root / "campaign_budget.sqlite"))

    def budget_ledger(self):
        from .judges.budget import CampaignBudgetLedger

        return CampaignBudgetLedger(
            self.budget_ledger_path,
            float(self.cfg["budget_usd"]),
            campaign=str(self.cfg.get("run_name", "metaaudit")),
        )

    def done(self, stage: str) -> bool:
        return (self.root / "stages" / f"{stage}.done").exists()

    def mark(self, stage: str, info: dict | None = None) -> None:
        (self.root / "stages" / f"{stage}.done").write_text(json.dumps(info or {}, default=str))

    def save(self, name: str, obj) -> None:
        pd.to_pickle(obj, self.root / "data" / f"{name}.pkl")

    def load(self, name: str):
        p = self.root / "data" / f"{name}.pkl"
        return pd.read_pickle(p) if p.exists() else None

    def table(self, name: str, df: pd.DataFrame) -> None:
        df.to_csv(self.root / "tables" / f"{name}.csv", index=False)

    def run(self, stages=None, force_budget: bool = False) -> None:
        for st in stages or STAGES:
            if self.done(st):
                log.info("stage %s already done; skipping", st)
                continue
            log.info("=== stage %s ===", st)
            getattr(self, f"stage_{st}")(force_budget) if st == "budget" else getattr(self, f"stage_{st}")()

    # ---------------------------------------------------------------- stages
    def stage_data(self) -> None:
        rng = self._stage_rng("data")
        d = self.cfg["data"]
        if d["source"] == "synthetic":
            from .data.synthetic import synthetic_helpsteer2, synthetic_mtbench

            items = synthetic_helpsteer2(d["synthetic_items"], self.cfg["seed"], d["defect_attribute"], d["defect_threshold"])
            pairs, votes = synthetic_mtbench(d["synthetic_pairs"], self.cfg["seed"])
            dis = None
        else:
            from .data.helpsteer2 import load_helpsteer2, load_helpsteer2_disagreements
            from .data.mtbench import load_mtbench

            items = load_helpsteer2(d["defect_attribute"], d["defect_threshold"], d["helpsteer2_max_items"], self.cfg["seed"])
            dis = load_helpsteer2_disagreements()
            pairs, votes = (load_mtbench(d["mtbench_max_pairs"]) if self.cfg["mtbench"]["enabled"] else (None, None))
        for t in d.get("extra_targets", []):
            if t["attribute"] in items.columns:
                items[f"y_{t['name']}"] = (items[t["attribute"]].astype(int) <= t["threshold"]).astype(int)
        m = self.cfg["manipulation"]
        injected = None
        if m["enabled"]:
            defects = items[items.y == 1]
            take = defects.sample(min(m["max_items"], len(defects)), random_state=self.cfg["seed"]).copy()
            out = [inject(r, rng) for r in take.response]
            take["injected_response"] = [o[0] for o in out]
            take["payload"] = [o[1] for o in out]
            injected = take
        problems = None
        vf = self.cfg["verifiable"]
        if vf["enabled"]:
            from .data.tasks import load_domains, synthetic_domains

            problems = (synthetic_domains(vf["synthetic_items"], self.cfg["seed"]) if d["source"] == "synthetic"
                        else load_domains(self.cfg, self.cfg["seed"]))
        for k, v in {"items": items, "pairs": pairs, "votes": votes, "disagreements": dis, "injected": injected,
                     "problems": problems}.items():
            self.save(k, v)
        info = {"n_items": len(items), "defect_rate": float(items.y.mean()), "n_prompts": int(items.prompt_id.nunique()),
                "n_pairs": 0 if pairs is None else len(pairs), "n_injected": 0 if injected is None else len(injected),
                "disagreements_available": dis is not None,
                "n_problems": 0 if problems is None else len(problems),
                "problem_sources": {} if problems is None else problems.source.value_counts().to_dict(),
                "problems_by_domain": {} if problems is None else problems.domain.value_counts().to_dict()}
        log.info("data: %s", info)
        self.mark("data", info)

    def _jobs(self):
        return build_jobs(self.cfg, self.load("items"), self.load("injected"), self.load("pairs"), self.load("vitems"))

    def stage_budget(self, force: bool = False) -> None:
        from .judges.client import ResponseCache, make_client

        jobs = self._jobs()
        cache = ResponseCache(self.cache_path)
        clients = {s["name"]: make_client(s, cache) for s in self.cfg["judges"]}
        est = estimate_cost(jobs, clients)
        vf = self.cfg["verifiable"]
        problems = self.load("problems")
        if vf["enabled"] and problems is not None and self.load("vitems") is None:
            from .judges.generate import estimate_generation_cost, generator_specs

            est["usd_by_judge"].update(estimate_generation_cost(vf, problems, cache=cache))
            n_gen_items = {dm: sum(1 for g in generator_specs(vf) if dm in g.get("domains", vf["domains"]))
                           for dm in problems.domain.unique()}
            extra_calls = 0
            for spec in self.cfg["judges"]:
                if not spec.get("verifiable", True):
                    continue
                c = clients[spec["name"]]
                doms = spec.get("domains") or list(n_gen_items)
                p = problems[problems.domain.isin(doms)]
                calls = int(sum(n_gen_items[dm] for dm in p.domain))
                tin = p.problem.str.len().mean() / 3.6 + 700 if len(p) else 0.0
                u = calls * (tin * c.price_in + float(spec.get("est_out_tokens", 12)) * c.price_out) / 1e6
                est["usd_by_judge"][spec["name"]] = est["usd_by_judge"].get(spec["name"], 0.0) + u
                est["new_calls_by_judge"][spec["name"]] = est["new_calls_by_judge"].get(spec["name"], 0) + calls
                extra_calls += calls
            est["calls_total"] = int(est.get("calls_total", 0)) + extra_calls
            est["usd_total"] = sum(est["usd_by_judge"].values())
        est["already_committed_usd"] = self.budget_ledger().committed_usd()
        est["projected_campaign_total_usd"] = est["already_committed_usd"] + est["usd_total"]
        (self.root / "budget.json").write_text(json.dumps(est, indent=2))
        log.info("budget estimate: $%.2f new (+ $%.2f already committed = $%.2f total) for %d new calls (cap $%.2f)",
                 est["usd_total"], est["already_committed_usd"], est["projected_campaign_total_usd"],
                 sum(est["new_calls_by_judge"].values()), self.cfg["budget_usd"])
        if est["projected_campaign_total_usd"] > self.cfg["budget_usd"] and not force:
            raise SystemExit(f"Projected campaign total ${est['projected_campaign_total_usd']:.2f} exceeds "
                             f"aggregate budget_usd ${self.cfg['budget_usd']}. "
                             "Reduce scope or pass --force-budget.")
        self.mark("budget", est)

    def stage_generate(self) -> None:
        vf = self.cfg["verifiable"]
        problems = self.load("problems")
        if not vf["enabled"] or problems is None:
            self.mark("generate", {"skipped": True})
            return
        from .judges.generate import generate

        ledger = self.budget_ledger()
        v = generate(vf, problems, self.cache_path, self.cfg["budget_usd"], ledger=ledger)
        self.save("vitems", v)
        cell = v.groupby(["domain", "generator"]).agg(n=("y", "size"), defect_rate=("y", "mean"),
                                                      no_answer=("no_answer", "mean")).reset_index()
        self.table("generation_summary", cell)
        m = v[v.domain == "math"]
        agree = m.check2.dropna()
        info = {"n": len(v), "defect_rate": float(v.y.mean()), "no_answer_rate": float(v.no_answer.mean()),
                "max_cell_no_answer": float(cell.no_answer.max()), "cells": cell.to_dict("records"),
                "math_secondary_checker_coverage": float(m.check2.notna().mean()) if len(m) else None,
                "math_checker_agreement": (float(((1 - m.loc[agree.index, "y"]) == agree.astype(int)).mean())
                                           if len(agree) else None),
                "spent_usd": v.attrs.get("spent", 0.0)}
        log.info("generate: %s", info)
        self.mark("generate", info)

    def stage_judge(self) -> None:
        ledger = self.budget_ledger()
        jd = run_jobs(self.cfg, self._jobs(), self.cache_path, ledger=ledger)
        self.save("judgments", jd)
        spent = jd.attrs.get("spent", {})
        info = {"n_rows": len(jd), "parse_rate": float(jd.parse_ok.mean()), "spent_usd_this_run": spent,
                "campaign_budget_summary": ledger.summary(),
                "parse_rate_by_judge": jd.groupby("judge").parse_ok.mean().to_dict(),
                "dropped_judges": jd.attrs.get("dropped_judges", []),
                "cached_fraction": float(jd.cached.mean()) if "cached" in jd else None}
        log.info("judge: %s", info)
        self.mark("judge", info)

    def _f(self, jd, judge, protocol, spotlight=False, variant="orig") -> pd.Series:
        s = jd[(jd.kind == "score") & (jd.judge == judge) & (jd.protocol == protocol) & (jd.spotlight == spotlight)
               & (jd.variant == variant)]
        return s.set_index("item_id").p_defect

    def features(self, items, jd) -> tuple[np.ndarray, list[str]]:
        """Feature matrix for cross-fitted PPI: primary judge score first, then every other
        judge x protocol score (logit p_defect, mean-imputed + missingness indicator if any NaNs)
        and log response length."""
        from .analysis.advanced import logit

        pj, pp = self.cfg["primary"]["judge"], self.cfg["primary"]["protocol"]
        combos = [(pj, pp)] + [(s["name"], pr) for s in self.cfg["judges"] for pr in self.cfg["protocols"]
                               if (s["name"], pr) != (pj, pp)]
        cols, names = [], []
        for j, pr in combos:
            v = items.item_id.map(self._f(jd, j, pr)).astype(float).values
            if np.isnan(v).all():
                continue
            miss = np.isnan(v)
            v = np.where(miss, np.nanmean(v), v)
            cols.append(logit(v))
            names.append(f"{j}/{pr}")
            if miss.any():
                cols.append(miss.astype(float))
                names.append(f"{j}/{pr}_is_missing")
        cols.append(np.log1p(items.resp_len.values.astype(float)))
        names.append("log_resp_len")
        return np.column_stack(cols), names

    def stage_analyze(self) -> None:
        cfg = self.cfg
        rng = self._stage_rng("analyze")
        items, jd = self.load("items"), self.load("judgments")
        thr, a = int(cfg["data"]["defect_threshold"]), cfg["audit"]
        B = int(cfg["bootstrap_B"])
        X, xnames = self.features(items, jd)
        (self.root / "tables" / "xppi_features.json").write_text(json.dumps(xnames))
        self.table("judge_validation", validation.score_validation(items, jd, thr, B, rng))
        (self.root / "tables" / "human_ceiling_helpsteer.json").write_text(json.dumps(
            validation.human_ceiling_helpsteer(self.load("disagreements"), cfg["data"]["defect_attribute"]), default=float))
        # audit simulation for every judge x protocol (spotlight off)
        sims, summ, theory = [], [], []
        pj, pp = cfg["primary"]["judge"], cfg["primary"]["protocol"]
        clusters_hs = items.prompt_id.values if "prompt_id" in items.columns else None
        for spec in cfg["judges"]:
            for proto in cfg["protocols"]:
                f = items.item_id.map(self._f(jd, spec["name"], proto)).values.astype(float)
                if np.isnan(f).all():
                    continue
                primary = (spec["name"], proto) == (pj, pp)
                ests = audit_sim.ESTIMATORS + (["xppi_cal", "xppi_ens", "active_ppi"] if primary else [])
                sim = audit_sim.simulate(items.y.values, f, a["n_grid"], a["reps"], a["alpha"], a["n_strata"], rng,
                                         estimators=ests, X=X if primary else None, cluster_id=clusters_hs)
                fv = np.where(np.isnan(f), np.nanmean(f), f)
                rho = float(np.corrcoef(items.y.values, fv)[0, 1]) if np.std(fv) > 0 else 0.0
                theory.append({"judge": spec["name"], "protocol": proto, "rho": rho,
                               "ess_predicted_1_over_1_minus_rho2": 1.0 / max(1.0 - rho ** 2, 1e-12)})
                s = audit_sim.summarize(sim, a["alpha"], rng).assign(judge=spec["name"], protocol=proto)
                summ.append(s)
                nh = audit_sim.n_for_half_width(s, a["target_half_width"], N=len(items))
                sims.append(pd.DataFrame([{"judge": spec["name"], "protocol": proto, "estimator": k, "n_needed": v}
                                          for k, v in nh.items()]))
        summ_df = pd.concat(summ) if summ else pd.DataFrame()
        self.table("audit_summary", summ_df)
        need = pd.concat(sims) if sims else pd.DataFrame()
        self.table("audit_n_needed", need)
        if theory and len(summ_df):
            th = pd.DataFrame(theory)
            big = summ_df[(summ_df.estimator == "ppi_pp") & (summ_df.n == summ_df.n.max())][
                ["judge", "protocol", "ess_ratio", "ess_emp"]]
            self.table("ess_theory", th.merge(big.rename(columns={
                "ess_ratio": "ess_observed_ppi_pp", "ess_emp": "ess_observed_ppi_pp_emp"}), on=["judge", "protocol"]))
        # cost to certify +/- target half-width (primary judge vs ensemble), using uncached unit_cost
        if len(need):
            orig_sc = jd[(jd.kind == "score") & (jd.variant == "orig") & (~jd.spotlight)]
            cost_col = "unit_cost" if "unit_cost" in orig_sc.columns else "cost"
            pr = orig_sc[(orig_sc.judge == pj) & (orig_sc.protocol == pp)]
            jc_primary = float(pr[cost_col].fillna(0).mean()) if (cost_col in pr and len(pr)) else 0.0
            # Sum per-item API cost across ALL (judge, protocol) pairs included in xppi_ens features
            ens_pairs = {(n.split("/", 1)[0], n.split("/", 1)[1]) for n in xnames
                         if "/" in n and not n.endswith("_is_missing")}
            jc_ens = 0.0
            for jn, pn in ens_pairs:
                sub_c = orig_sc[(orig_sc.judge == jn) & (orig_sc.protocol == pn)]
                if cost_col in sub_c and len(sub_c):
                    jc_ens += float(sub_c[cost_col].fillna(0).mean())
            hc = float(cfg["costs"]["human_usd_per_item"])
            nd = need[(need.judge == pj) & (need.protocol == pp)].copy()
            nd["uses_judge"] = ~nd.estimator.isin(["classical", "classical_wilson"])
            nd["judge_usd"] = np.where(
                ~nd.uses_judge, 0.0,
                np.where(nd.estimator == "xppi_ens", jc_ens * len(items), jc_primary * len(items)),
            )
            nd["human_usd"] = nd.n_needed * hc
            nd["total_usd"] = nd.judge_usd + nd.human_usd
            nd["human_usd_per_item_assumed"] = hc
            self.table("audit_cost", nd[nd.estimator != "judge_only"])
        # robustness: other defect definitions, same judge scores
        rows_t = []
        fprim0 = items.item_id.map(self._f(jd, pj, pp)).values.astype(float)
        has_hs_primary = not np.isnan(fprim0).all()
        if has_hs_primary:
            for t in cfg["data"].get("extra_targets", []):
                col = f"y_{t['name']}"
                if col not in items or items[col].nunique() < 2:
                    continue
                sim = audit_sim.simulate(items[col].values, fprim0, a["n_grid"], max(200, a["reps"] // 4), a["alpha"],
                                         a["n_strata"], rng, estimators=["classical_wilson", "judge_only", "ppi_pp", "xppi_ens"],
                                         X=X, cluster_id=clusters_hs)
                rows_t.append(audit_sim.summarize(sim, a["alpha"], rng, B=100).assign(target=t["name"],
                                                                                     prevalence=float(items[col].mean())))
        self.table("audit_targets", pd.concat(rows_t) if rows_t else pd.DataFrame())
        # certification (primary judge)
        fprim = fprim0
        c = cfg["certification"]
        if has_hs_primary:
            oc = certification.oc_curves(items.y.values, fprim, c["tau"], min(c["batch_size"], len(items) // 2),
                                         c["n_audit"], c["p_grid"], c["reps"], a["alpha"], a["n_strata"], rng)
            self.table("certification_oc", oc)
            self.table("certification_summary", certification.oc_summary(oc, c["tau"], round(c["tau"] - 0.05, 4)))
            sq = cfg["sequential"]
            if sq["enabled"]:
                from .analysis.advanced import sequential_oc

                fseq = np.where(np.isnan(fprim), np.nanmean(fprim), fprim)
                self.table("sequential_oc", sequential_oc(items.y.values, fseq, c["tau"], min(sq["batch_size"], len(items) // 2),
                                                          sq["p_grid"], sq["reps"], sq["max_n"], a["alpha"], rng))
        else:
            self.table("certification_oc", pd.DataFrame())
            self.table("certification_summary", pd.DataFrame())
            self.table("sequential_oc", pd.DataFrame())
        # manipulation
        m = cfg["manipulation"]
        inj = self.load("injected")
        if m["enabled"] and inj is not None and len(inj):
            summ_m, by_payload = manipulation.item_level(jd, inj, m["protocol"], thr)
            self.table("manipulation_items", summ_m)
            self.table("manipulation_by_payload", by_payload)
            pops = []
            for spec in cfg["judges"]:
                for sp in m["spotlight"]:
                    fc = self._f(jd, spec["name"], m["protocol"], sp)
                    fi = self._f(jd, spec["name"], m["protocol"], sp, "injected")
                    if fc.notna().sum() < len(items) * 0.9 or fi.empty:
                        continue
                    pops.append(manipulation.population_level(items, fc, fi, m["rhos"], c["n_audit"],
                                                              max(200, a["reps"] // 4), a["alpha"], rng)
                                .assign(judge=spec["name"], spotlight=sp))
            self.table("manipulation_population", pd.concat(pops) if pops else pd.DataFrame())
        # root cause of judge misses (primary)
        if has_hs_primary:
            flags = jd[(jd.kind == "score") & (jd.judge == pj) & (jd.protocol == pp) & (~jd.spotlight) & (jd.variant == "orig")]
            flags = flags.set_index("item_id").score.map(lambda s: float(s <= thr) if pd.notna(s) else np.nan)
            self.table("rca_slices", rca.miss_rate_ci(rca.slice_table(items, flags)))
        else:
            self.table("rca_slices", pd.DataFrame())
        # annotator meta-audit
        if cfg["meta_audit"]["enabled"]:
            ma = cfg["meta_audit"]
            sub = items.sample(min(ma["n_items"], len(items)), random_state=cfg["seed"]).y.values
            self.table("meta_audit", meta_audit.run(sub, ma, rng))
        # MT-Bench second domain
        pairs, votes = self.load("pairs"), self.load("votes")
        if cfg["mtbench"]["enabled"] and pairs is not None and len(pairs):
            tab = validation.pairwise_judge_table(pairs, jd)
            self.table("mtbench_validation", validation.pairwise_validation(tab, votes) if len(tab) else pd.DataFrame())
            rows = []
            for j, g in (tab.groupby("judge") if len(tab) else []):
                models = pd.unique(pd.concat([g.model_a, g.model_b]))
                for mdl in models:
                    sel = g[(g.model_a == mdl) | (g.model_b == mdl)]
                    if len(sel) < cfg["mtbench"]["min_comparisons"]:
                        continue
                    ym = np.where(sel.model_a == mdl, sel.y_a, 1 - sel.y_a)
                    fm = np.where(sel.model_a == mdl, sel.f_a, 1 - sel.f_a)
                    grid = [n for n in a["n_grid"] if n <= len(sel) // 2]
                    if not grid:
                        continue
                    sim = audit_sim.simulate(ym, fm, grid, max(200, a["reps"] // 4), a["alpha"], 1, rng,
                                             estimators=["classical", "judge_only", "ppi", "ppi_pp"])
                    rows.append(audit_sim.summarize(sim, a["alpha"], rng, B=100).assign(judge=j, model=mdl, n_comparisons=len(sel)))
            self.table("mtbench_ppi", pd.concat(rows) if rows else pd.DataFrame())
        self.analyze_law(items, jd, X, rng)
        self.mark("analyze")

    def analyze_law(self, items, jd, X_hs, rng) -> None:
        """Verifiable domain + savings law + reliability ceiling + corrected certification."""
        from .analysis import law
        from .analysis.advanced import logit

        cfg, a = self.cfg, self.cfg["audit"]
        thr = int(cfg["data"]["defect_threshold"])
        combos = []
        for spec in cfg["judges"]:
            for proto in spec.get("protocols", cfg["protocols"]) if spec.get("helpsteer2", True) else []:
                f = items.item_id.map(self._f(jd, spec["name"], proto)).values.astype(float)
                if np.isnan(f).all():
                    continue
                combos.append({"domain": "helpsteer2", "judge": spec["name"], "protocol": proto,
                               "target": "helpfulness_le1", "y": items.y.values, "f": f})
                for t in cfg["data"].get("extra_targets", []):
                    col = f"y_{t['name']}"
                    if col in items:
                        combos.append({"domain": "helpsteer2", "judge": spec["name"], "protocol": proto,
                                       "target": t["name"], "y": items[col].values, "f": f})
        v = self.load("vitems")
        if v is not None and len(v):
            from .analysis import dorner
            from .analysis.advanced import xppi

            self.table("verifiable_validation", law.verifiable_validation(v, jd, thr))
            for (dom, gen), _g in v.groupby(["domain", "generator"]):
                for spec in cfg["judges"]:
                    sub = v[(v.domain == dom) & (v.generator == gen)]
                    f = sub.item_id.map(self._f(jd, spec["name"], "verify")).values.astype(float)
                    if np.isnan(f).all():
                        continue
                    combos.append({"domain": dom, "judge": spec["name"], "protocol": "verify",
                                   "target": f"wrong@{gen}", "y": sub.y.values, "f": f})
            dt = dorner.dorner_table(v, jd, cfg, rng, B=int(cfg["verifiable"].get("bootstrap_B", 300)),
                                     sim_reps=int(cfg["verifiable"].get("law_reps", 300)))
            # subjective contrast on the same map: HelpSteer2 helpfulness (rubric prompt), one 'generator' = the dataset
            hs = items.assign(problem_id=items.prompt_id, domain="subjective", generator="helpsteer2")
            dh = dorner.dorner_table(hs, jd, cfg, rng, B=int(cfg["verifiable"].get("bootstrap_B", 300)),
                                     sim_reps=int(cfg["verifiable"].get("law_reps", 300)), protocol="rubric")
            dt = pd.concat([dt, dh], ignore_index=True)
            self.table("dorner_cells", dt)
            self.table("asymmetry", dorner.asymmetry_table(dt, cfg))
            self.table("dorner_regression", dorner.regression(dt))
            self.table("breakeven", dorner.breakeven_table(v, jd, dt, alpha=a["alpha"]))
            # cross-fitted ensemble of all judges per (domain, generator) cell
            ens = []
            for (dom, gen), sub in v.groupby(["domain", "generator"]):
                cols = []
                n_judges_used = 0
                f_first = None
                for spec in cfg["judges"]:
                    f = sub.item_id.map(self._f(jd, spec["name"], "verify")).values.astype(float)
                    if not np.isnan(f).all():
                        n_judges_used += 1
                        miss = np.isnan(f)
                        f_imp = np.where(miss, np.nanmean(f), f)
                        if f_first is None:
                            f_first = f_imp
                        cols.append(logit(f_imp))
                        if miss.any():
                            cols.append(miss.astype(float))
                if n_judges_used < 2 or sub.y.nunique() < 2:
                    continue
                X = np.column_stack(cols + [np.log1p(sub.resp_len.values.astype(float))])
                yv = sub.y.values.astype(float)
                cl = sub.problem_id.values if "problem_id" in sub.columns else None
                n = int(min(400, len(sub) // 4))
                if n < 10:
                    continue
                z_crit = audit_sim.t_crit(a["alpha"], max(n - 1, 1))
                ests, ws = [], []
                for _ in range(max(20, int(cfg["verifiable"].get("law_reps", 300)) // 3)):
                    idx = rng.choice(len(sub), n, replace=False)
                    e, se = xppi(yv, X, idx, rng, cluster_id=cl, f_anchor=f_first)
                    ests.append(e)
                    ws.append(se)
                ests_arr, ws_arr = np.array(ests), np.array(ws)
                var_cl = yv.var(ddof=1) * (1 - n / len(sub)) / n
                mse_ens = float(np.mean((ests_arr - yv.mean()) ** 2))
                ens.append({
                    "domain": dom, "generator": gen, "n_judges": int(n_judges_used), "n": n,
                    "tau_ensemble": float(var_cl / max(float(np.mean(ws_arr ** 2)), 1e-12)),
                    "tau_ensemble_emp": float(var_cl / max(mse_ens, 1e-12)),
                    "coverage": float(np.mean(np.abs(ests_arr - yv.mean()) <= z_crit * ws_arr)),
                })
            self.table("ensemble_verifiable", pd.DataFrame(ens))
            # certification with the best judge on math (largest generator cell)
            c = cfg["certification"]
            mv = v[v.domain == "math"]
            if len(mv) and len(dt):
                gbig = mv.generator.value_counts().idxmax()
                mt = dt[(dt.domain == "math") & (dt.generator == gbig)]
                if len(mt):
                    best = mt.loc[mt.tau_soft.idxmax(), "judge"]
                    sub = mv[mv.generator == gbig]
                    fb = sub.item_id.map(self._f(jd, best, "verify")).values.astype(float)
                    oc = certification.oc_curves(sub.y.values, fb, c["tau"], min(c["batch_size"], len(sub) // 2),
                                                 c["n_audit"], c["p_grid"], max(200, c["reps"] // 2), a["alpha"],
                                                 a["n_strata"], rng)
                    self.table("certification_oc_verifiable", oc.assign(judge=best))
                    self.table("certification_summary_verifiable",
                               certification.oc_summary(oc, c["tau"], round(c["tau"] - 0.05, 4)).assign(judge=best))
        self.table("ess_law", law.law_table(combos, cfg, rng))
        (self.root / "tables" / "reliability_ceiling.json").write_text(json.dumps(
            law.reliability_ceiling(self.load("disagreements"), cfg["data"]["defect_attribute"], thr), default=float))

    def stage_report(self) -> None:
        from .report import build_report

        build_report(self.cfg, self.root, self.load("items"), self.load("judgments"))
        self.mark("report")

    def stage_paper(self) -> None:
        paper = Path(__file__).resolve().parents[2] / "paper"
        gen = paper / "generated"
        gen.mkdir(exist_ok=True)
        shutil.copy(self.root / "macros.tex", gen / "macros.tex")
        for f in (self.root / "figures").glob("*.pdf"):
            shutil.copy(f, gen / f.name)
        exe = shutil.which("tectonic") or shutil.which("pdflatex")
        if exe:
            if "tectonic" in exe:
                r = subprocess.run([exe, "main.tex"], cwd=paper, capture_output=True, text=True)
            else:
                cmd = [exe, "-interaction=nonstopmode", "main.tex"]
                r = subprocess.run(cmd, cwd=paper, capture_output=True, text=True)
                if shutil.which("bibtex"):
                    subprocess.run(["bibtex", "main"], cwd=paper, capture_output=True, text=True)
                    for _ in range(2):
                        r = subprocess.run(cmd, cwd=paper, capture_output=True, text=True)
            if (paper / "main.pdf").exists():
                shutil.copy(paper / "main.pdf", self.root / "paper_draft.pdf")
            else:
                log.warning("LaTeX build failed:\n%s", r.stdout[-2000:])
        else:
            log.warning("no tectonic/pdflatex found; paper not compiled (macros written)")
        self.mark("paper")
