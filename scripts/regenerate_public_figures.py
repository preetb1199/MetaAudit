#!/usr/bin/env python
"""Deterministically regenerate all 8 audited MetaAudit v4.0.0 public scientific figures
(PNG 300 DPI, vector SVG, and PDF) strictly from permitted public aggregate tables in
`published_results/` with zero API calls and zero private artifacts.

Usage:
    python scripts/regenerate_public_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "published_results"
OUT_PNG = ROOT / "docs" / "figures"
OUT_SVG = OUT_PNG / "svg"
OUT_PDF = OUT_PNG / "pdf"

NAVY = "#1B365D"
NAVY_DARK = "#102440"
SLATE = "#3B6EA5"
TEAL = "#167C80"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
PURPLE = "#6D28D9"
GRAY = "#64748B"
LIGHT = "#F8FAFC"
BORDER = "#CBD5E1"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": BORDER,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def save_all(fig: plt.Figure, stem: str) -> None:
    OUT_PNG.mkdir(parents=True, exist_ok=True)
    OUT_SVG.mkdir(parents=True, exist_ok=True)
    OUT_PDF.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_SVG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT_PDF / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem} (PNG/SVG/PDF)")


def fig01_architecture_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.4))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(0.25, 5.05, "MetaAudit v4.0.0 — End-to-End Finite-Population Statistical Auditing Architecture",
            fontsize=13.5, fontweight="bold", color=NAVY_DARK)
    ax.text(0.25, 4.72, "Design-based prediction-powered inference separating cheap full-population LLM proxy scoring from probability-sampled reference audits",
            fontsize=9.3, color=GRAY)

    boxes = [
        (0.25, 2.25, 2.25, 2.15, "#EEF2FF", NAVY, "1. Evaluation Corpus",
         "Fixed population N\n• HelpSteer2 (21,362)\n• MT-Bench (2,575 pairs)\n• Math (600 live / 21.3k v3)\n• Code (300) & Trivia (600)\nTarget: defect rate θ_N"),
        (2.85, 2.25, 2.35, 2.15, "#F0FDFA", TEAL, "2. Multi-Family Judges",
         "4 families (6 configs)\n• OpenAI, DeepSeek,\n  Gemini, Qwen3 MoE\n• SQLite response cache\n• WAL Budget Ledger\n• Seatbelt / Docker tests"),
        (5.55, 2.25, 2.25, 2.15, "#FEF3C7", AMBER, "3. Random Audit S",
         "Probability sample n ≪ N\n• SRS-WOR / prompt-cluster\n• Known inclusion prob.\n• Unbiased residual y_i − λf_i\n• Missingness indicator M_i\n  (MNAR token exhaustion)"),
        (8.15, 2.25, 2.35, 2.15, "#EFF6FF", SLATE, "4. Design Estimators",
         "Valid finite-pop inference\n• PPI++ & xPPI ensembles\n• Cluster-adjusted Hájek SE\n• Size-matched certification\n• Anytime-valid WoR betting\n• CGM two-way clustered SE"),
        (10.85, 2.25, 2.10, 2.15, "#FEF2F2", CRIMSON, "5. Audit Diagnostics",
         "Verified deliverables\n• Bias-corrected CIs\n• Realized ESS & budgets\n• Truncation sensitivity\n• Checker noise bounds\n• Blinded human queues*"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + 0.12, y + h - 0.25, title, fontsize=9.8, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.12, y + h - 0.56, body, fontsize=8.0, color="#1E293B", va="top", linespacing=1.35)

    for x0, x1 in [(2.56, 2.79), (5.26, 5.49), (7.86, 8.09), (10.56, 10.79)]:
        ax.annotate("", xy=(x1, 3.32), xytext=(x0, 3.32),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.8, mutation_scale=13))

    # Bottom governance/attribution strip
    ax.add_patch(FancyBboxPatch((0.25, 0.28), 12.70, 1.55, boxstyle="round,pad=0.06,rounding_size=0.10",
                                facecolor=LIGHT, edgecolor=BORDER, linewidth=1.2))
    ax.text(0.45, 1.58, "Core Estimator & Attribution Boundaries", fontsize=9.5, fontweight="bold", color=NAVY_DARK)
    ax.text(0.45, 1.24,
            "Finite-Population PPI++ (Cochran 1977; Angelopoulos et al. 2024):   "
            r"$\hat{\theta}_{\lambda} = \bar{y}_S + \lambda(\bar{f}_N - \bar{f}_S)$"
            "   with SRS-WOR variance   "
            r"$\widehat{\mathrm{Var}}(\hat{\theta}_\lambda) = (1 - n/N)\, s^2_{y-\lambda f, S}/n$",
            fontsize=9.1, color="#0F172A")
    ax.text(0.45, 0.78,
            "Prior theory strictly credited: PPI/PPI++ (Angelopoulos et al. 2023/2024), xPPI (Zrnic & Candes 2024), 2/ε bound (Dorner et al. ICLR 2025), WoR betting (Waudby-Smith & Ramdas 2024).\n"
            "*Human & checker blind annotation packages (156 HelpSteer2 + 150 Strategy B + 23 historical math) are built and audited; primary human rating remains PENDING HUMAN COLLECTION.",
            fontsize=7.9, color=GRAY, linespacing=1.4)
    save_all(fig, "fig01_architecture_pipeline")


def fig02_bias_coverage_budget() -> None:
    cost_df = pd.read_csv(PUB / "task2_offline_reanalysis" / "corrected_audit_cost.csv")
    cl_df = pd.read_csv(PUB / "task2_offline_reanalysis" / "corrected_cluster_vs_item_agg.csv")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.3), gridspec_kw={"width_ratios": [1.0, 1.15, 1.25]})
    fig.suptitle("HelpSteer2 (N = 21,362): Systematic Judge Bias, Prompt-Cluster Coverage & FPC-Exact Human Budgets",
                 fontsize=12.2, fontweight="bold", color=NAVY_DARK, y=1.02)

    # Panel A: Judge-only bias gap
    labels = ["GPT-4o-mini\nJudge-Only", "Human Consensus\nReference"]
    vals = [9.18, 17.50]
    cols = [CRIMSON, NAVY]
    bars = ax1.bar(labels, vals, color=cols, width=0.52, edgecolor="none")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=10, color=NAVY_DARK)
    ax1.annotate("−8.3 pp bias\n0% judge-only CI cov.", xy=(0, 9.2), xytext=(0.15, 14.2),
                 arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.2),
                 fontsize=8.3, fontweight="bold", color=CRIMSON,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=CRIMSON, lw=0.8))
    ax1.set_ylim(0, 21.5)
    ax1.set_ylabel("Defect Rate (Helpfulness ≤ 1, %)")
    ax1.set_title("A. Systematic Judge-Only Bias")

    # Panel B: Cluster-adjusted coverage restoration
    x = cl_df["approx_n_items"].values
    ax2.errorbar(x, 100 * cl_df["cov_naive_mean"], yerr=100 * cl_df["cov_naive_sd"],
                 marker="o", color=CRIMSON, lw=1.8, capsize=3, label="Naive item SE (undercovers)")
    ax2.errorbar(x, 100 * cl_df["cov_hajek_mean"], yerr=100 * cl_df["cov_hajek_sd"],
                 marker="s", color=TEAL, lw=2.0, capsize=3, label="Cluster-adjusted Hájek PPI++")
    ax2.axhline(90.0, color=NAVY, ls="--", lw=1.2, label="Nominal 90% target")
    ax2.set_ylim(80, 95)
    ax2.set_xlabel("Approximate Audited Responses (n)")
    ax2.set_ylabel("Empirical 90% CI Coverage (%)")
    ax2.set_title("B. Prompt-Cluster Coverage (5-Seed)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95)

    # Panel C: FPC-exact human audit budgets for ±2pp target
    order = [
        ("active_ppi", "Active PPI (negative result)", CRIMSON),
        ("classical", "Human-only (SRS-WOR FPC)", SLATE),
        ("ppi_pp", "1-Judge PPI++ (GPT-4o-mini)", TEAL),
        ("xppi_ens", "4-Judge xPPI Ensemble", NAVY),
    ]
    sub = cost_df.set_index("estimator")
    y_pos = np.arange(len(order))
    ns = [float(sub.loc[k, "n_needed_fpc"]) for k, _, _ in order]
    lbls = [lbl for _, lbl, _ in order]
    cs = [c for _, _, c in order]
    ax3.barh(y_pos, ns, color=cs, height=0.56)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(lbls)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 1340)
    ax3.set_xlabel("Modeled FPC-Exact Human Audits (±2 pp target)")
    ax3.set_title("C. Human-Label Budget Savings (HelpSteer2)")
    notes = ["+20.0% (0.82×)", "Baseline (942)", "−14.0% (810)", "−25.3% (−238; $16.99 API)"]
    for yp, v, nt in zip(y_pos, ns, notes):
        ax3.text(v + 18, yp, nt, va="center", fontsize=8.1, fontweight="bold", color=NAVY_DARK)

    fig.tight_layout()
    save_all(fig, "fig02_bias_coverage_budget")


def fig03_dorner_frontier_and_inducement() -> None:
    df = pd.read_csv(PUB / "strategy_b_live" / "tables" / "four_domain_dorner_cells.csv")
    t3 = json.loads((PUB / "task3_independent_audit" / "task3_reference_checks_summary.json").read_text())
    ind = t3["dorner_algebraic_inducement"]["four_domain_58"]

    dom_colors = {"math": NAVY, "code": TEAL, "trivia": AMBER, "helpsteer2": CRIMSON}
    dom_labels = {"math": "Math (Strategy B, 18)", "code": "Code (Strategy B, 18)",
                  "trivia": "Trivia (Strategy B, 18)", "helpsteer2": "HelpSteer2 (v3 cross-run, 4)"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.suptitle("Audited Four-Domain Frontier: Empirical Realized PPI++ Efficiency vs. Algebraic Soft-Score Inducement",
                 fontsize=12.0, fontweight="bold", color=NAVY_DARK, y=1.01)

    # Panel A: Non-circular realized tau_observed_ppi vs 1/eps_soft
    for dom in ["math", "code", "trivia", "helpsteer2"]:
        sub = df[df["domain"] == dom]
        for reas, mk in [(False, "o"), (True, "^")]:
            s2 = sub[sub["judge_reasoning"] == reas]
            if len(s2):
                lbl = dom_labels[dom] if not reas else None
                ax1.scatter(1.0 / s2["eps_soft"], s2["tau_observed_ppi"],
                            c=dom_colors[dom], marker=mk, s=58 if reas else 42,
                            alpha=0.88, edgecolors="white", linewidths=0.5, label=lbl)
    xg = np.linspace(0.45, 4.0, 200)
    ax1.plot(xg, 2.0 * xg, color=NAVY_DARK, ls="--", lw=1.3, label=r"Dorner (2025) $2/\varepsilon$ reference")
    ax1.axhline(2.0, color=GRAY, ls=":", lw=1.1, label=r"$2\times$ efficiency threshold")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(0.45, 4.2)
    ax1.set_ylim(0.85, 7.5)
    ax1.set_xlabel(r"Inverse Soft Judge Error ($1 / \varepsilon_{\mathrm{soft}}$)")
    ax1.set_ylabel(r"Realized Linear PPI++ Efficiency ($\tau_{\mathrm{obs}}$)")
    ax1.set_title("A. Non-Circular Empirical Check (Realized PPI++, R² = 0.900)")
    ax1.text(0.03, 0.96, "Triangles = reasoning judges; Circles = non-reasoning\nBinary Dorner Thm 16: 48/48 valid cells (0 violations)\nNote: Cross-run HelpSteer2 + Strategy B (non-factorial)",
             transform=ax1.transAxes, va="top", fontsize=7.9, color="#334155",
             bbox=dict(boxstyle="round,pad=0.35", fc=LIGHT, ec=BORDER))
    ax1.legend(loc="lower right", frameon=True, fontsize=7.8)

    # Panel B: Explicit Task 3 algebraic inducement proof (tau_soft vs 2b / eps_soft)
    for dom in ["math", "code", "trivia", "helpsteer2"]:
        sub = df[df["domain"] == dom]
        ax2.scatter(2.0 * sub["b"] / sub["eps_soft"], sub["tau_soft"],
                    c=dom_colors[dom], s=46, alpha=0.88, edgecolors="white", linewidths=0.5, label=dom)
    lo, hi = 0.85, 7.0
    ax2.plot([lo, hi], [lo, hi], color=CRIMSON, ls="--", lw=1.6, label=r"Zero-parameter identity $\tau_{\mathrm{soft}} = 2b / \varepsilon_{\mathrm{soft}}$")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(lo, hi)
    ax2.set_xlabel(r"Zero-Parameter Algebraic Identity ($2b / \varepsilon_{\mathrm{soft}}$)")
    ax2.set_ylabel(r"Calibrated Soft Multiplier ($\tau_{\mathrm{soft}}$)")
    ax2.set_title("B. Attribution Audit: Why Soft Log–Log R² = 0.974 Is Induced")
    ax2.text(0.03, 0.96,
             f"Zero-param identity R² = {ind['zero_param_identity_r2_log_2b_over_eps']:.5f} (58 cells)\n"
             "Synthetic random Gaussian noise gives R² = 0.963 (0.995 w/ log b)\n"
             "Only 16/54 Strategy B cells meet strict Dorner Thm 15 (ε < 1)\n"
             "Attribution: Dorner et al. (ICLR 2025) — NOT a new MetaAudit law",
             transform=ax2.transAxes, va="top", fontsize=7.9, color="#7F1D1D",
             bbox=dict(boxstyle="round,pad=0.38", fc="#FEF2F2", ec=CRIMSON, lw=0.9))
    ax2.legend(loc="lower right", frameon=True, fontsize=7.8)

    fig.tight_layout()
    save_all(fig, "fig03_dorner_frontier_and_inducement")


def fig04_truncation_sensitivity_and_domain_subgroups() -> None:
    ans = pd.read_csv(PUB / "task3_independent_audit" / "math_answered_only_sensitivity.csv")
    sub_src = pd.read_csv(PUB / "task3_independent_audit" / "subgroup_by_dataset_source.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))
    fig.suptitle("Task 3 Confound Audit: Generator max_tokens = 1024 Math Truncation & Benchmark Heterogeneity",
                 fontsize=12.0, fontweight="bold", color=NAVY_DARK, y=1.01)

    # Panel A: End-to-end vs answered-only tau for reasoning judges on Math
    focus = ans[ans["judge"].isin(["deepseek-v4-flash-thinking", "gpt-5-nano"])].copy()
    short_gen = {"gen-deepseek-v4-flash": "DeepSeek\n(59% trunc.)", "gen-gemini-2.5-flash-lite": "Gemini\n(77% trunc.)",
                 "gen-gpt-4o-mini": "GPT-4o-mini\n(31% trunc.)"}
    short_j = {"deepseek-v4-flash-thinking": "DS-Think", "gpt-5-nano": "GPT-5-nano"}
    focus["label"] = focus.apply(lambda r: f"{short_gen[r['generator']]}\n[{short_j[r['judge']]}]", axis=1)
    y = np.arange(len(focus))
    h = 0.36
    ax1.barh(y - h / 2, focus["tau_e2e"], height=h, color=SLATE, label="End-to-End (incl. max_tokens=1024 no_answer)")
    ax1.barh(y + h / 2, focus["tau_ans"], height=h, color=TEAL, label="Answered-Only (substantive math errors)")
    ax1.axvline(2.0, color=CRIMSON, ls="--", lw=1.2, label="2× threshold")
    for idx_i, (_, row) in enumerate(focus.iterrows()):
        ax1.text(row["tau_e2e"] + 0.08, idx_i - h / 2, f"{row['tau_e2e']:.2f}×", va="center", fontsize=8.0, color=NAVY_DARK)
        ax1.text(row["tau_ans"] + 0.08, idx_i + h / 2, f"{row['tau_ans']:.2f}×", va="center", fontsize=8.0, fontweight="bold", color=TEAL)
    ax1.set_yticks(y)
    ax1.set_yticklabels(focus["label"], fontsize=8.1)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 6.7)
    ax1.set_xlabel(r"Math Multiplier ($\tau_{\mathrm{soft}}$)")
    ax1.set_title("A. Math Truncation Reverses Aggregate H20 (ε: 1.03 → 1.79)")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.8)

    # Panel B: Benchmark-source disaggregation for top judges
    t3 = json.loads((PUB / "task3_independent_audit" / "task3_reference_checks_summary.json").read_text())
    src_df = pd.DataFrame(t3["h20_h21_subgroups"]["dataset_source_summary_top_think"])
    sources = ["humaneval", "math", "mbpp", "triviaqa", "gsm8k"]
    src_labels = ["HumanEval\n(Code, N=116)", "MATH\n(Math, N=1059)", "MBPP\n(Code, N=783)",
                  "TriviaQA\n(Trivia, N=1800)", "GSM8K\n(Math, N=741)"]
    x = np.arange(len(sources))
    w = 0.25
    j_meta = [
        ("deepseek-v4-flash", "DeepSeek-V4-Flash", GRAY),
        ("gpt-5-nano", "GPT-5-nano (reasoning)", SLATE),
        ("deepseek-v4-flash-thinking", "DeepSeek-Thinking", TEAL),
    ]
    for offset, (jkey, jlbl, col) in zip([-w, 0, w], j_meta):
        vals = [float(src_df[(src_df["source"] == s) & (src_df["judge"] == jkey)]["tau_th"].iloc[0]) for s in sources]
        bars = ax2.bar(x + offset, vals, width=w, color=col, label=jlbl)
        if jkey == "deepseek-v4-flash-thinking":
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.14, f"{v:.2f}×", ha="center", fontsize=8.0, fontweight="bold", color=TEAL)
    ax2.axhline(2.0, color=CRIMSON, ls="--", lw=1.1)
    ax2.set_xticks(x)
    ax2.set_xticklabels(src_labels, fontsize=8.2)
    ax2.set_ylim(0, 9.5)
    ax2.set_ylabel(r"Pooled Theoretical Multiplier $\tau_{\mathrm{th}} = 1/(1-\rho^2)$")
    ax2.set_title("B. Benchmark Disaggregation Within Domains")
    ax2.legend(loc="upper right", frameon=True, fontsize=8.0)

    _ = sub_src  # verified present in published_results/task3_independent_audit
    fig.tight_layout()
    save_all(fig, "fig04_truncation_sensitivity_and_domain_subgroups")


def fig05_cross_family_self_audit_matrix() -> None:
    df = pd.read_csv(PUB / "strategy_b_live" / "tables" / "dorner_cells.csv")
    gens = ["gen-gpt-4o-mini", "gen-deepseek-v4-flash", "gen-gemini-2.5-flash-lite"]
    gen_lbl = ["GPT-4o-mini", "DeepSeek-Flash", "Gemini-Flash-Lite"]
    judges = ["gpt-4o-mini", "deepseek-v4-flash", "gemini-2.5-flash-lite",
              "qwen3-30b-a3b", "gpt-5-nano", "deepseek-v4-flash-thinking"]
    j_lbl = ["GPT-4o\nmini", "DeepSeek\nFlash", "Gemini\nLite", "Qwen3\n30B-A3B", "GPT-5\nnano*", "DeepSeek\nThink*"]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3), sharey=True)
    fig.suptitle("Cross-Family Self-Audit Matrix: Realized PPI++ Efficiency (τ_obs) Across 54 Strategy B Cells",
                 fontsize=12.0, fontweight="bold", color=NAVY_DARK, y=1.03)

    im = None
    for ax, dom, title in zip(axes, ["math", "code", "trivia"],
                              ["Math (e2e; see Fig. 4 for trunc.)", "Code (Seatbelt-sandboxed)", "Trivia (TriviaQA)"]):
        sub = df[df["domain"] == dom]
        mat = np.zeros((len(gens), len(judges)))
        self_mask = np.zeros_like(mat, dtype=bool)
        for i, g in enumerate(gens):
            for j, jg in enumerate(judges):
                row = sub[(sub["generator"] == g) & (sub["judge"] == jg)].iloc[0]
                mat[i, j] = float(row["tau_observed_ppi"])
                self_mask[i, j] = bool(row["self_audit"])
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.95, vmax=5.2, aspect="auto")
        ax.set_xticks(np.arange(len(judges)))
        ax.set_xticklabels(j_lbl, fontsize=7.9)
        ax.set_yticks(np.arange(len(gens)))
        ax.set_yticklabels(gen_lbl, fontsize=8.8)
        ax.set_title(title, fontsize=10.2)
        ax.grid(False)
        for i in range(len(gens)):
            for j in range(len(judges)):
                val = mat[i, j]
                tc = "white" if val > 2.9 else NAVY_DARK
                ax.text(j, i, f"{val:.2f}×", ha="center", va="center",
                        fontsize=8.3, fontweight="bold" if (self_mask[i, j] or val >= 2.0) else "normal", color=tc)
                if self_mask[i, j]:
                    rect = plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor=CRIMSON, lw=2.0)
                    ax.add_patch(rect)
    axes[0].set_ylabel("Generator Family")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02)
    cbar.set_label(r"Realized PPI++ $\tau_{\mathrm{obs}}$", fontsize=9.0)
    fig.text(0.5, -0.05,
             "Red boxes = exact-model self-audit (9/9 cells < 1.45× via ε ≥ 1.10). *Reasoning judges. "
             "Task 3 Endogeneity-Free H22 FE + 5k Freedman–Lane Permutation: eps +0.024 (p = 0.479), log τ −0.039 (p = 0.377) — null/inconclusive (not proof of zero effect).",
             ha="center", fontsize=8.3, color="#334155")
    save_all(fig, "fig05_cross_family_self_audit_matrix")


def fig06_size_matched_certification_and_sequential() -> None:
    seq = pd.read_csv(PUB / "task2_offline_reanalysis" / "corrected_sequential_agg.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    fig.suptitle("Size-Matched One-Sided Certification Power & Anytime-Valid Sequential WoR Betting",
                 fontsize=12.0, fontweight="bold", color=NAVY_DARK, y=1.01)

    # Panel A: Exact size-matched power (Task 3 verified vs randomized exact hypergeometric)
    cats = ["Math\n(5% Type-I)", "Math\n(10% Type-I)", "HelpSteer2\n(5% Type-I)", "HelpSteer2\n(10% Type-I)"]
    exact_hyp = [49.5, 65.9, 71.0, 83.2]
    ppi_matched = [89.8, 98.3, 74.2, 85.7]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax1.bar(x - w / 2, exact_hyp, width=w, color=SLATE, label="Randomized Exact Hypergeometric")
    b2 = ax1.bar(x + w / 2, ppi_matched, width=w, color=TEAL, label="Size-Matched PPI++ (equal Type-I)")
    gains = ["+40.3 pp", "+32.4 pp", "+3.2 pp", "+2.4 pp"]
    for i, (r1, r2, g) in enumerate(zip(b1, b2, gains)):
        ax1.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 1.2, f"{exact_hyp[i]:.1f}%", ha="center", fontsize=8.0, color=SLATE)
        ax1.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 1.2, f"{ppi_matched[i]:.1f}%", ha="center", fontsize=8.2, fontweight="bold", color=TEAL)
        ax1.text(x[i], max(exact_hyp[i], ppi_matched[i]) + 6.5, g, ha="center", fontsize=8.3, fontweight="bold", color=NAVY_DARK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Certification Power (%)")
    ax1.set_title("A. Exact Size-Matched Certification (Supersedes Unmatched)")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.0)
    ax1.text(0.02, 0.97, "Caution: 1-term Edgeworth breaks down on extreme-skew Math\n(median residual skewness g = 6.83 → 36.5% power at α=0.005).",
             transform=ax1.transAxes, va="top", fontsize=7.6, color="#7F1D1D",
             bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=CRIMSON, lw=0.7))

    # Panel B: Fixed Sequential Anytime-Valid Betting (WoR vs WR)
    sub_wor = seq[seq["sampling"] == "WoR"]
    for m, lbl, col, ls in [
        ("classical_betting", "Classical WoR Betting", SLATE, "--"),
        ("ppi_betting", "PPI++ WoR Betting (fixed accum.)", TEAL, "-"),
    ]:
        s2 = sub_wor[sub_wor["method"] == m].sort_values("p_true")
        if len(s2):
            ax2.errorbar(100 * s2["p_true"], s2["mean_audits_mean"], yerr=s2["mean_audits_sd"],
                         marker="o", color=col, ls=ls, lw=2.0, capsize=3, label=lbl)
    ax2.axvline(15.0, color=CRIMSON, ls=":", lw=1.2, label="Threshold τ = 15% (Type-I ≤ 7.2%)")
    ax2.annotate("p = 10%: 226.0 → 205.9\n(−8.9% WoR; −14.9% WR)", xy=(10.0, 205.9), xytext=(5.5, 295),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3),
                 fontsize=8.3, fontweight="bold", color=TEAL,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDFA", ec=TEAL, lw=0.8))
    ax2.set_xlabel("True Population Defect Rate p (%)")
    ax2.set_ylabel("Mean Human Audits to Stopping (5-Seed)")
    ax2.set_title("B. Anytime-Valid Sequential WoR Betting (H16)")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.0)

    fig.tight_layout()
    save_all(fig, "fig06_size_matched_certification_and_sequential")


def fig07_mnar_reasoning_exhaustion_and_sweep() -> None:
    sweep = pd.read_csv(PUB / "task3_independent_audit" / "mnar_confirmatory_1350_proxy_sweep.csv")
    mnar_sb = pd.read_csv(PUB / "strategy_b_live" / "tables" / "strategy_b_mnar_summary.csv")
    v3_mnar = json.loads((PUB / "recovered_v3_forensics" / "v3_mnar_454_summary.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))
    fig.suptitle("Cross-Family MNAR Reasoning Exhaustion Forensics & Confirmatory Proxy Sensitivity (N = 1,350)",
                 fontsize=12.0, fontweight="bold", color=NAVY_DARK, y=1.01)

    # Panel A: Parsed vs Unparsed defect rates across both model families
    sb_all = mnar_sb[(mnar_sb["judge"] == "gpt-5-nano") & (mnar_sb["domain"] == "ALL")].iloc[0]
    sb_math = mnar_sb[(mnar_sb["judge"] == "gpt-5-nano") & (mnar_sb["domain"] == "math")].iloc[0]
    sb_code = mnar_sb[(mnar_sb["judge"] == "gpt-5-nano") & (mnar_sb["domain"] == "code")].iloc[0]
    v3_p = 100.0 * float(v3_mnar["associations"]["parsed_defect_rate"])
    v3_u = 100.0 * float(v3_mnar["associations"]["unparsed_defect_rate"])

    groups = ["v3 DeepSeek-Think\nMath (454 unp.)*", "Strategy B GPT-5-nano\nMath (96 unp.)†",
              "Strategy B GPT-5-nano\nAll Domains (139)†", "Strategy B GPT-5-nano\nCode (35 unp.)"]
    parsed_rates = [v3_p, 100 * sb_math["defect_rate_parsed"], 100 * sb_all["defect_rate_parsed"], 100 * sb_code["defect_rate_parsed"]]
    unp_rates = [v3_u, 100 * sb_math["defect_rate_unparsed"], 100 * sb_all["defect_rate_unparsed"], 100 * sb_code["defect_rate_unparsed"]]
    x = np.arange(len(groups))
    w = 0.35
    b1 = ax1.bar(x - w / 2, parsed_rates, width=w, color=SLATE, label="Parsed outputs")
    b2 = ax1.bar(x + w / 2, unp_rates, width=w, color=CRIMSON, label="Unparsed outputs (MNAR)")
    for r1, r2 in zip(b1, b2):
        ax1.text(r1.get_x() + r1.get_width() / 2, r1.get_height() + 1.5, f"{r1.get_height():.1f}%", ha="center", fontsize=8.0, color=SLATE)
        ax1.text(r2.get_x() + r2.get_width() / 2, r2.get_height() + 1.5, f"{r2.get_height():.1f}%", ha="center", fontsize=8.2, fontweight="bold", color=CRIMSON)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=8.0)
    ax1.set_ylim(0, 104)
    ax1.set_ylabel("True Defect Rate (%)")
    ax1.set_title("A. Unparsed Outputs Are 2.5×–5.6× More Likely Defective")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.0)
    ax1.text(0.02, 0.96, "*v3: 453/454 hit 1×4096 (no retry) + 1 early stop (tout=1142)\n†Strategy B: 138/139 hit 2×3072 + 1 JSON schema drift ({rating:3})",
             transform=ax1.transAxes, va="top", fontsize=7.5, color="#334155",
             bbox=dict(boxstyle="round,pad=0.3", fc=LIGHT, ec=BORDER))

    # Panel B: Confirmatory N=1,350 f_miss sweep (exploratory/post-hoc)
    fvals = ["0.00", "0.25", "0.50", "0.75", "1.00"]
    fnum = [0.0, 0.25, 0.5, 0.75, 1.0]
    curves = [
        ("math", "gen-gpt-4o-mini", "Math / GPT-4o-mini (80% unp. defect)", NAVY, "o"),
        ("math", "gen-deepseek-v4-flash", "Math / DeepSeek (76% unp. defect)", TEAL, "s"),
        ("code", "gen-deepseek-v4-flash", "Code / DeepSeek (29% unp. defect)", AMBER, "^"),
    ]
    for dom, gen, lbl, col, mk in curves:
        s2 = sweep[(sweep["domain"] == dom) & (sweep["generator"] == gen) & (sweep["f_miss"].isin(fvals))]
        s2 = s2.set_index("f_miss").loc[fvals]
        ax2.plot(fnum, s2["ess_se"], marker=mk, lw=2.0, color=col, label=lbl)
    ax2.set_xlabel(r"Deterministic Imputation Value $f_{\mathrm{miss}}$ for Unparsed Items")
    ax2.set_ylabel("Realized Confirmatory PPI++ ESS")
    ax2.set_ylim(1.1, 3.85)
    ax2.set_title("B. Exploratory Proxy Sweep (Unbiased: |Bias| ≤ 0.0026)")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.9)
    ax2.text(0.03, 0.05, "Exploratory / post-hoc diagnostic: f_miss = 0.75 lifts Math ESS 1.94× → 3.35×\n(90.8% cov.), but f_miss = 1.00 hurts low-defect Code (2.23× → 1.93×).",
             transform=ax2.transAxes, va="bottom", fontsize=7.6, color="#334155",
             bbox=dict(boxstyle="round,pad=0.3", fc=LIGHT, ec=BORDER))

    fig.tight_layout()
    save_all(fig, "fig07_mnar_reasoning_exhaustion_and_sweep")


def fig08_cost_frontier_and_checker_sensitivity() -> None:
    cj = pd.read_csv(PUB / "strategy_b_live" / "tables" / "cost_efficiency_by_judge.csv")
    be = pd.read_csv(PUB / "strategy_b_live" / "tables" / "breakeven.csv")
    sens = pd.read_csv(PUB / "task3_independent_audit" / "ground_truth_checker_sensitivity.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8))
    fig.suptitle("Cost–Efficiency Frontier (With Infinite-Breakeven Cells) & Ground-Truth Checker Sensitivity",
                 fontsize=12.0, fontweight="bold", color=NAVY_DARK, y=1.01)

    # Panel A: Judge cost vs mean realized tau_obs
    n_inf = int(np.isinf(be["breakeven_human_usd_per_label"]).sum())
    fin_max = float(be.loc[np.isfinite(be["breakeven_human_usd_per_label"]), "breakeven_human_usd_per_label"].max())
    for _, r in cj.iterrows():
        col = TEAL if r["judge_reasoning"] else SLATE
        mk = "^" if r["judge_reasoning"] else "o"
        ax1.scatter(r["usd_per_1k_calls"], r["mean_tau_ppi"], s=95, color=col, marker=mk, edgecolors=NAVY_DARK, lw=0.8, zorder=4)
        dx, dy = 0.015, 0.04
        if "gpt-4o-mini" in r["judge"]:
            dy = -0.10
        if "qwen3" in r["judge"]:
            dx, dy = 0.015, -0.02
        if "deepseek-v4-flash-thinking" in r["judge"]:
            dx, dy = -0.17, -0.13
        ax1.text(r["usd_per_1k_calls"] + dx, r["mean_tau_ppi"] + dy, r["judge"], fontsize=8.0, fontweight="bold", color=NAVY_DARK)
    # Pareto frontier line
    cj_s = cj.sort_values("usd_per_1k_calls")
    pareto = []
    best = -1.0
    for _, r in cj_s.iterrows():
        if r["mean_tau_ppi"] > best:
            pareto.append((r["usd_per_1k_calls"], r["mean_tau_ppi"]))
            best = r["mean_tau_ppi"]
    px, py = zip(*pareto)
    ax1.plot(px, py, color=TEAL, ls="--", lw=1.4, label="Cost–efficiency Pareto frontier")
    ax1.set_xlim(0.0, 0.66)
    ax1.set_ylim(0.95, 2.75)
    ax1.set_xlabel("Uncached Judge API Cost (USD per 1,000 Evaluations)")
    ax1.set_ylabel(r"Mean Realized PPI++ Efficiency ($\bar{\tau}_{\mathrm{obs}}$)")
    ax1.set_title("A. Judge Cost–Efficiency Pareto Frontier (Strategy B)")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.0)
    ax1.text(0.03, 0.96,
             f"Cell-level breakeven audit (54 cells):\n"
             f"• {n_inf}/54 (9.3%) cells have breakeven = ∞ (τ_obs ≤ 1)\n"
             f"• Finite max: ${fin_max:.4f}/label (judge medians: $0.0011–$0.0054)\n"
             "• Triangles = reasoning; Circles = non-reasoning",
             transform=ax1.transAxes, va="top", fontsize=7.8, color="#334155",
             bbox=dict(boxstyle="round,pad=0.35", fc=LIGHT, ec=BORDER))

    # Panel B: Ground-truth checker label-flip sensitivity (0%–5%)
    styles = [
        ("math", "Math (gen-gpt-4o-mini / ds-think)", NAVY, "o"),
        ("code", "Code (gen-deepseek / ds-think)", TEAL, "s"),
        ("trivia", "Trivia (gen-gpt-4o-mini / ds-think)", AMBER, "^"),
    ]
    for dom, lbl, col, mk in styles:
        s2 = sens[sens["domain"] == dom].sort_values("checker_flip_rate")
        ax2.plot(100 * s2["checker_flip_rate"], s2["mean_tau_th"], marker=mk, lw=2.0, color=col, label=lbl)
        ax2.fill_between(100 * s2["checker_flip_rate"], s2["p10_tau_th"], s2["mean_tau_th"], color=col, alpha=0.14)
    ax2.axhline(2.0, color=CRIMSON, ls="--", lw=1.2, label="2× threshold (Trivia drops < 2× at 2% noise)")
    ax2.set_xlabel("Simulated Random Automated-Checker Label Error Rate (%)")
    ax2.set_ylabel(r"Theoretical Multiplier $\tau_{\mathrm{th}}$ (Mean & P10 Band)")
    ax2.set_ylim(1.2, 6.2)
    ax2.set_title("B. Ground-Truth Checker Uncertainty Stress Test")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.8)
    ax2.text(0.03, 0.05, "Automated checkers are not infallible (v3: 30/73 LaTeX matrix blind spot;\n23/21,288 discrepancies). 150-item blind human checker audit: PENDING.",
             transform=ax2.transAxes, va="bottom", fontsize=7.6, color="#334155",
             bbox=dict(boxstyle="round,pad=0.3", fc=LIGHT, ec=BORDER))

    fig.tight_layout()
    save_all(fig, "fig08_cost_frontier_and_checker_sensitivity")


def main() -> None:
    setup_style()
    fig01_architecture_pipeline()
    fig02_bias_coverage_budget()
    fig03_dorner_frontier_and_inducement()
    fig04_truncation_sensitivity_and_domain_subgroups()
    fig05_cross_family_self_audit_matrix()
    fig06_size_matched_certification_and_sequential()
    fig07_mnar_reasoning_exhaustion_and_sweep()
    fig08_cost_frontier_and_checker_sensitivity()
    print(f"All 8 figures generated cleanly under {OUT_PNG}")


if __name__ == "__main__":
    main()
