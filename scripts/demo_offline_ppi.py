#!/usr/bin/env python
"""Instant $0.00 offline demonstration of MetaAudit's finite-population PPI++
bias correction and variance reduction on a synthetic biased LLM judge.

Usage:
    python scripts/demo_offline_ppi.py
"""
from __future__ import annotations

import numpy as np


def main() -> None:
    rng = np.random.default_rng(42)
    n_pop, n_audit, reps = 2000, 150, 500

    # Ground-truth binary defects (~17.5% rate) and a systematically biased LLM judge (~9.2% mean)
    latent = rng.normal(size=n_pop)
    y = (latent > 0.935).astype(float)
    true_rate = float(y.mean())

    # Correlated but systematically downward-biased judge score
    score_logit = 1.6 * latent - 2.3 + rng.normal(scale=0.65, size=n_pop)
    f = 1.0 / (1.0 + np.exp(-score_logit))
    f_pop_mean = float(f.mean())
    rho = float(np.corrcoef(y, f)[0, 1])

    z90 = 1.6448536269514722
    fpc = 1.0 - n_audit / n_pop

    cov_judge = cov_class = cov_ppi = 0
    w_class, w_ppi, est_class, est_ppi = [], [], [], []
    for _ in range(reps):
        idx = rng.choice(n_pop, size=n_audit, replace=False)
        ys, fs = y[idx], f[idx]

        # Judge-only (naive full-population mean + naive SE)
        se_j = np.sqrt(np.var(f, ddof=1) / n_pop)
        cov_judge += int(abs(f_pop_mean - true_rate) <= z90 * se_j)

        # Classical SRS-WOR human-only
        c_hat = float(ys.mean())
        c_se = np.sqrt(fpc * np.var(ys, ddof=1) / n_audit)
        cov_class += int(abs(c_hat - true_rate) <= z90 * c_se)
        w_class.append(2 * z90 * c_se)
        est_class.append(c_hat)

        # Finite-population power-tuned PPI++
        vf = float(np.var(fs, ddof=1))
        lam = float(np.clip(np.cov(ys, fs, ddof=1)[0, 1] / vf, 0.0, 2.0)) if vf > 0 else 0.0
        p_hat = float(ys.mean() + lam * (f_pop_mean - fs.mean()))
        p_se = np.sqrt(fpc * np.var(ys - lam * fs, ddof=1) / n_audit)
        cov_ppi += int(abs(p_hat - true_rate) <= z90 * p_se)
        w_ppi.append(2 * z90 * p_se)
        est_ppi.append(p_hat)

    mse_class = float(np.mean((np.array(est_class) - true_rate) ** 2))
    mse_ppi = float(np.mean((np.array(est_ppi) - true_rate) ** 2))
    print("MetaAudit Offline Finite-Population PPI++ Demo ($0.00, 0 API calls)")
    print(f"  Population N = {n_pop}, Audit n = {n_audit}, Replications = {reps}")
    print(f"  True defect rate     = {100 * true_rate:5.2f}%   |  Judge-only mean = {100 * f_pop_mean:5.2f}%  (rho = {rho:.3f})")
    print(f"  Judge-only 90% cov   = {100 * cov_judge / reps:5.1f}%   (systematic bias never vanishes with N)")
    print(f"  Classical 90% cov    = {100 * cov_class / reps:5.1f}%   |  Mean 90% CI width = {100 * np.mean(w_class):.2f} pp")
    print(f"  PPI++ 90% cov        = {100 * cov_ppi / reps:5.1f}%   |  Mean 90% CI width = {100 * np.mean(w_ppi):.2f} pp")
    print(f"  Realized ESS gain    = {mse_class / mse_ppi:5.2f}x   (oracle 1/(1-rho^2) = {1.0 / (1.0 - rho**2):.2f}x)")


if __name__ == "__main__":
    main()
