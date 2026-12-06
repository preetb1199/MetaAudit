"""Advanced estimators and designs.

1. Cross-fitted power-tuned PPI ("xppi"): learn g(features) -> P(defect) on the audited sample with
   K-fold (cluster-grouped) cross-fitting so each audited label is rectified by a model that never
   saw it (cf. Zrnic & Candes 2024, cross-prediction-powered inference), combined with exact
   finite-population out-of-training centering and OOF power-tuning so efficiency never degrades
   below classical SRS at small n.
2. Active PPI: Poisson sampling with inclusion probabilities that over-sample items whose judge
   score is uncertain (pi ~ sqrt(f(1-f)), mixed with uniform), with a Horvitz-Thompson rectifier
   (cf. Zrnic & Candes 2024, active statistical inference).
3. Anytime-valid sequential certification: audit one item at a time and stop as soon as a
   test-supermartingale (betting) crosses 1/alpha, either certifying p < tau or rejecting it
   (Ville's inequality; Waudby-Smith & Ramdas 2024). Implements exact finite-population
   without-replacement (WoR, default) remaining-pool-centered PPI supermartingales as well as
   sufficient-statistics-corrected with-replacement (WR) betting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

from ..estimators import ppi_pp_cluster


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


# ------------------------------------------------------------------ 1. cross-fitted PPI
def _fit_logistic(X, y, l2=1.0, iters=25):
    """Small ridge-logistic regression by Newton's method (intercept unpenalised, overflow-safe)."""
    Xb = np.c_[np.ones(len(X)), X]
    w = np.zeros(Xb.shape[1])
    pen = np.r_[0.0, np.full(X.shape[1], l2)]
    for _ in range(iters):
        p = expit(np.clip(Xb @ w, -30.0, 30.0))
        g = Xb.T @ (p - y) + pen * w
        H = (Xb * (p * (1.0 - p))[:, None]).T @ Xb + np.diag(pen + 1e-6)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def _solve_2comp_nonneg(yc: np.ndarray, fc: np.ndarray, gc: np.ndarray, cap: float = 1.25) -> tuple[float, float]:
    """Non-negative 2-component OOF power-tuning weights (a1, a2) over {0, f_anchor, g_oof, OLS+}."""
    vf = float(np.dot(fc, fc))
    vg = float(np.dot(gc, gc))
    lf = float(np.clip(np.dot(yc, fc) / vf, 0.0, 1.0)) if vf > 1e-12 else 0.0
    lg = float(np.clip(np.dot(yc, gc) / vg, 0.0, 1.0)) if vg > 1e-12 else 0.0
    cands = [(0.0, 0.0), (lf, 0.0), (0.0, lg)]
    if vf > 1e-12 and vg > 1e-12:
        cfg = float(np.dot(fc, gc))
        det = vf * vg - cfg * cfg
        if det > 1e-12:
            a1 = (vg * float(np.dot(yc, fc)) - cfg * float(np.dot(yc, gc))) / det
            a2 = (vf * float(np.dot(yc, gc)) - cfg * float(np.dot(yc, fc))) / det
            if a1 >= 0.0 and a2 >= 0.0:
                s = a1 + a2
                if s > cap:
                    a1, a2 = a1 * cap / s, a2 * cap / s
                cands.append((float(a1), float(a2)))
    best_a, best_loss = (0.0, 0.0), float(np.dot(yc, yc))
    for a1, a2 in cands:
        res = yc - a1 * fc - a2 * gc
        loss = float(np.dot(res, res))
        if loss < best_loss:
            best_loss, best_a = loss, (a1, a2)
    return best_a


def xppi(y, X, idx, rng, K=5, binary=True, cluster_id=None, f_anchor=None, cluster_sampled=False):
    """Exact finite-population cross-fitted power-tuned PPI. Returns (est, se).

    Uses cluster-grouped folds when `cluster_id` is supplied, exact out-of-training population
    centering (zero finite-population bias for fixed weights), and pooled within-fold-centered OOF
    power-tuning (with optional 2-component anchoring on `f_anchor` so small-n variance never
    degrades below single-judge PPI++ or classical SRS).
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    idx = np.asarray(idx, int)
    N, n = len(X), len(idx)
    if n < 2:
        return np.nan, np.inf

    if cluster_id is not None:
        c_full = np.asarray(cluster_id)
        c_s = c_full[idx]
        uniq_c = rng.permutation(np.unique(c_s))
        K_eff = min(int(K), len(uniq_c))
        if K_eff < 2:
            if cluster_sampled:
                C = int(len(np.unique(c_full)))
                rc = ppi_pp_cluster(y[idx], np.zeros(n), c_s, 0.0, N, C, lam=0.0, binary=binary)
                return rc["est"], rc["se"]
            se_cl = float(np.sqrt(max(1.0 - n / N, 0.0) * np.var(y[idx], ddof=1) / n))
            return float(y[idx].mean()), se_cl
        c_folds = np.array_split(uniq_c, K_eff)
        folds = [np.flatnonzero(np.isin(c_s, cf)) for cf in c_folds]
    else:
        K_eff = min(int(K), n)
        if K_eff < 2:
            se_cl = float(np.sqrt(max(1.0 - n / N, 0.0) * np.var(y[idx], ddof=1) / n))
            return float(y[idx].mean()), se_cl
        folds = [f for f in np.array_split(rng.permutation(n), K_eff) if len(f) > 0]
        K_eff = len(folds)

    Xs = (X - X.mean(0)) / (X.std(0) + 1e-9)
    fa = np.asarray(f_anchor, float) if f_anchor is not None else None
    fa_sum_all = float(fa.sum()) if fa is not None else 0.0

    fold_data = []
    yc_parts, gc_parts, fc_parts = [], [], []
    oof_pos, oof_g = [], []

    for k in range(K_eff):
        pos_te = folds[k]
        mask_tr = np.ones(n, dtype=bool)
        mask_tr[pos_te] = False
        test = idx[pos_te]
        train = idx[mask_tr]
        yt = y[train]
        if len(train) == 0 or yt.min() == yt.max():
            g_all = np.full(N, (float(yt.sum()) + 0.5) / (len(yt) + 1.0))
        else:
            w = _fit_logistic(Xs[train], yt)
            g_all = expit(np.clip(w[0] + Xs @ w[1:], -30.0, 30.0))

        n_te, n_tr = len(test), len(train)
        g_te = g_all[test]
        g_out_mean = float((g_all.sum() - g_all[train].sum()) / max(N - n_tr, 1))
        f_out_mean = float((fa_sum_all - fa[train].sum()) / max(N - n_tr, 1)) if fa is not None else 0.0
        f_te = fa[test] if fa is not None else None

        fold_data.append((pos_te, test, train, n_te, n_tr, float(yt.mean()), g_out_mean, g_te, f_out_mean, f_te))
        yc_parts.append(y[test] - y[test].mean())
        gc_parts.append(g_te - g_te.mean())
        if fa is not None:
            fc_parts.append(f_te - f_te.mean())
        oof_pos.append(pos_te)
        oof_g.append(g_te)

    yc_all = np.concatenate(yc_parts)
    gc_all = np.concatenate(gc_parts)

    if fa is not None:
        fc_all = np.concatenate(fc_parts)
        a1, a2 = _solve_2comp_nonneg(yc_all, fc_all, gc_all)
    else:
        den = float(np.dot(gc_all, gc_all))
        a1 = 0.0
        a2 = 0.0 if den <= 1e-12 else float(np.clip(np.dot(yc_all, gc_all) / den, 0.0, 1.0))

    # Exact finite-population size-weighted cross-fit point estimate
    est = 0.0
    g_comb_oof = np.empty(n, float)
    for pos_te, test, _train, n_te, n_tr, y_tr_mean, g_out_mean, g_te, f_out_mean, f_te in fold_data:
        comb_te = a2 * g_te + (a1 * f_te if f_te is not None else 0.0)
        comb_out_mean = a2 * g_out_mean + a1 * f_out_mean
        r_te = y[test] - comb_te
        theta_k = (n_tr / N) * y_tr_mean + ((N - n_tr) / N) * (comb_out_mean + float(r_te.mean()))
        est += (n_te / n) * theta_k
        g_comb_oof[pos_te] = comb_te

    r_all = y[idx] - g_comb_oof
    if cluster_sampled and cluster_id is not None:
        c_full = np.asarray(cluster_id)
        C = int(len(np.unique(c_full)))
        rc = ppi_pp_cluster(y[idx], g_comb_oof, c_full[idx], float(g_comb_oof.mean()), N, C, lam=1.0, binary=binary)
        return float(est), float(rc["se"])

    var_r = float(np.var(r_all, ddof=1))
    var_srs = max(1.0 - n / N, 0.0) * var_r / n
    if binary:
        gbar = float(g_comb_oof.mean())
        r_lap = np.r_[r_all, 1.0 - gbar, 0.0 - gbar]
        var_lap = max(1.0 - (n + 2) / (N + 2), 0.0) * float(np.var(r_lap, ddof=1)) / (n + 2)
        var_srs = max(var_srs, var_lap)
    return float(est), float(np.sqrt(max(var_srs, 0.0)))


# ------------------------------------------------------------------ 2. active PPI
def inclusion_probs(f, n, mix=0.5):
    u = np.sqrt(np.clip(f * (1 - f), 1e-4, None))
    w = mix * u / u.sum() + (1 - mix) / len(f)
    pi = np.minimum(1.0, n * w)
    for _ in range(20):          # redistribute mass lost to the cap at 1
        short = n - pi.sum()
        free = pi < 1
        if short < 1e-6 or not free.any():
            break
        pi[free] = np.minimum(1.0, pi[free] + short * w[free] / w[free].sum())
    return pi


def active_ppi(y, f, pi, rng, binary=True):
    """Poisson sampling + Horvitz-Thompson difference estimator. Returns (est, se, n_realised)."""
    N = len(f)
    take = rng.random(N) < pi
    r = y[take] - f[take]
    p = pi[take]
    est = f.mean() + (r / p).sum() / N
    var = ((1 - p) * r ** 2 / p ** 2).sum() / N ** 2
    if binary:   # Laplace smoothing: add two pseudo-residuals at the average inclusion probability
        pb = p.mean() if len(p) else 1.0
        var += (1 - pb) * ((1 - f.mean()) ** 2 + f.mean() ** 2) / pb ** 2 / N ** 2
    return float(est), float(np.sqrt(var)), int(take.sum())


# ------------------------------------------------------------------ 3. sequential certification
def sequential_oc(y, f, tau, batch_size, p_grid, reps, max_n, alpha, rng, burn=10,
                  sampling: str = "wor") -> pd.DataFrame:
    """Anytime-valid sequential lot certification via betting supermartingales (WSR 2024).

    sampling="wor" (default): Exact finite-population without-replacement supermartingale using
      remaining-pool centering W_t(lam_t) = Y_t - lam_t * (F_t - Fbar_{R_t}), guaranteeing
      E[W_t | F_t] = mu_t(theta_B) identically and Ville's inequality P(certify | theta_B >= tau) <= alpha.
    sampling="wr": With-replacement i.i.d. betting supermartingale using raw sufficient statistics
      (s_y, s_f, s_yy, s_yf, s_ff) evaluated cleanly at current predictable lam_t.
    """
    if sampling not in ("wor", "wr"):
        raise ValueError(f"Unknown sampling mode: {sampling!r}")
    y = np.asarray(y, int)
    f = np.asarray(f, float)
    f = np.where(np.isfinite(f), f, np.nanmean(f))
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    thr = 1.0 / alpha
    n_steps = min(int(max_n), int(batch_size)) if sampling == "wor" else int(max_n)
    rows = []

    for p in p_grid:
        k = int(round(p * batch_size))
        if k > len(pos) or batch_size - k > len(neg):
            continue
        B = np.stack([np.concatenate([rng.choice(pos, k, replace=False), rng.choice(neg, batch_size - k, replace=False)])
                      for _ in range(reps)])
        f_batch = f[B]
        fbar = f_batch.mean(1)
        fmin_b = f_batch.min(1)
        fmax_b = f_batch.max(1)
        if sampling == "wor":
            perm = np.stack([rng.permutation(batch_size)[:n_steps] for _ in range(reps)])
            draws = B[np.arange(reps)[:, None], perm]
        else:
            draws = B[np.arange(reps)[:, None], rng.integers(0, batch_size, (reps, n_steps))]
        Y, F = y[draws].astype(float), f[draws]

        for method in ["classical_betting", "ppi_betting"]:
            K_acc = np.ones(reps)
            K_rej = np.ones(reps)
            s_y = np.zeros(reps)
            s_f = np.zeros(reps)
            s_yy = np.zeros(reps)
            s_yf = np.zeros(reps)
            s_ff = np.zeros(reps)
            decided = np.zeros(reps, int)       # +1 certified, -1 rejected
            n_used = np.full(reps, n_steps)

            for t in range(n_steps):
                active = decided == 0
                if not active.any():
                    break
                yt, ft = Y[:, t], F[:, t]

                if method == "ppi_betting" and t >= max(burn, 1):
                    vy = np.maximum(s_yy / t - (s_y / t) ** 2, 0.0)
                    vf = np.maximum(s_ff / t - (s_f / t) ** 2, 0.0)
                    cov = s_yf / t - (s_y / t) * (s_f / t)
                    lam = np.clip(np.where(vf > 1e-9, cov / np.maximum(vf, 1e-9), 0.0), 0.0, 1.0)
                else:
                    vy = np.maximum(s_yy / max(t, 1) - (s_y / max(t, 1)) ** 2, 0.0) if t > 0 else np.full(reps, 0.25)
                    vf = np.maximum(s_ff / max(t, 1) - (s_f / max(t, 1)) ** 2, 0.0) if t > 0 else np.zeros(reps)
                    cov = (s_yf / max(t, 1) - (s_y / max(t, 1)) * (s_f / max(t, 1))) if t > 0 else np.zeros(reps)
                    lam = np.zeros(reps)

                if sampling == "wor":
                    n_rem = float(batch_size - t)
                    mu_t = (batch_size * tau - s_y) / n_rem
                    det_acc = active & (mu_t > 1.0 + 1e-12)
                    det_rej = active & ~det_acc & (mu_t < -1e-12)
                    if det_acc.any():
                        decided[det_acc] = 1
                        n_used[det_acc] = t
                    if det_rej.any():
                        decided[det_rej] = -1
                        n_used[det_rej] = t
                    active = decided == 0
                    if not active.any():
                        break

                    fbar_rem = (batch_size * fbar - s_f) / n_rem
                    W_t = yt - lam * (ft - fbar_rem)
                    L_t = -lam * np.maximum(fmax_b - fbar_rem, 0.0)
                    U_t = 1.0 + lam * np.maximum(fbar_rem - fmin_b, 0.0)
                    if t > 0:
                        theta_hat = (s_y / t) + lam * (fbar - s_f / t)
                        delta_hat = (batch_size / n_rem) * (tau - theta_hat)
                        sigma2_hat = np.maximum(vy - 2.0 * lam * cov + (lam ** 2) * vf, 0.0) + 1e-3
                    else:
                        delta_hat = np.zeros(reps)
                        sigma2_hat = np.full(reps, 0.25)

                    cap_acc = 0.5 / np.maximum(U_t - mu_t, 1e-6)
                    cap_rej = 0.5 / np.maximum(mu_t - L_t, 1e-6)
                    b_acc = np.where(mu_t > L_t, np.clip(delta_hat / (sigma2_hat + delta_hat ** 2), 0.0, cap_acc), 0.0)
                    b_rej = np.where(mu_t < U_t, np.clip(-delta_hat / (sigma2_hat + delta_hat ** 2), 0.0, cap_rej), 0.0)
                    K_acc = np.where(active, K_acc * (1.0 + b_acc * (mu_t - W_t)), K_acc)
                    K_rej = np.where(active, K_rej * (1.0 + b_rej * (W_t - mu_t)), K_rej)
                else:
                    # With-replacement i.i.d. betting using sufficient stats at current lam_t
                    Z_t = lam * fbar + yt - lam * ft
                    L_t = lam * (fbar - fmax_b)
                    U_t = 1.0 + lam * (fbar - fmin_b)
                    if t > 0:
                        theta_hat = (s_y / t) + lam * (fbar - s_f / t)
                        delta_hat = tau - theta_hat
                        sigma2_hat = np.maximum(vy - 2.0 * lam * cov + (lam ** 2) * vf, 0.0) + 1e-3
                    else:
                        delta_hat = np.zeros(reps)
                        sigma2_hat = np.full(reps, 0.25)
                    cap_acc = 0.5 / np.maximum(U_t - tau, 1e-6)
                    cap_rej = 0.5 / np.maximum(tau - L_t, 1e-6)
                    b_acc = np.clip(delta_hat / (sigma2_hat + delta_hat ** 2), 0.0, cap_acc)
                    b_rej = np.clip(-delta_hat / (sigma2_hat + delta_hat ** 2), 0.0, cap_rej)
                    K_acc = np.where(active, K_acc * (1.0 + b_acc * (tau - Z_t)), K_acc)
                    K_rej = np.where(active, K_rej * (1.0 + b_rej * (Z_t - tau)), K_rej)

                newly_acc = active & (K_acc >= thr)
                newly_rej = active & ~newly_acc & (K_rej >= thr)
                decided[newly_acc] = 1
                decided[newly_rej] = -1
                n_used[newly_acc | newly_rej] = t + 1

                s_y += yt
                s_f += ft
                s_yy += yt * yt
                s_yf += yt * ft
                s_ff += ft * ft

            # Exact deterministic decision at finite-population exhaustion (WoR only)
            if sampling == "wor" and n_steps == batch_size:
                rem = decided == 0
                if rem.any():
                    ex_acc = rem & (s_y < batch_size * tau - 1e-12)
                    ex_rej = rem & (s_y > batch_size * tau + 1e-12)
                    decided[ex_acc] = 1
                    decided[ex_rej] = -1
                    n_used[ex_acc | ex_rej] = batch_size

            rows.append({"p_true": k / batch_size, "method": method, "sampling": sampling,
                         "p_certify": float((decided == 1).mean()),
                         "p_reject": float((decided == -1).mean()), "p_undecided": float((decided == 0).mean()),
                         "mean_audits": float(n_used.mean()), "reps": reps})
    return pd.DataFrame(rows)
