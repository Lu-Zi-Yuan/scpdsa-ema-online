"""Strictly causal trial-by-trial streaming alignment operators for real-time zero-calibration BCI.

Every operator at trial t in {1, ..., T} uses ONLY:
  - Source-population priors (computed strictly from the N-1 source subjects; zero target data)
  - Past-and-current unlabelled target trials {1, ..., t} (ZERO future trials, ZERO target labels!)

Implements:
  1. Static (no target adaptation; source-prior scaling only)
  2. Naive Online-EA (O-EA: causal sample covariance R_t^{-1/2}, classic He & Wu online baseline)
  3. Naive Online-ZScore (O-Z: causal per-channel z-score from t=1)
  4. Causal Online-CP-DSA without prior (shrunk R_{t,alpha} without Bayesian prior anchor)
  5. PROPOSED: Bayesian Prior-Anchored Streaming Dual-Space Alignment (B-SDSA):
       - Input:  R_t^{bayes} = (n0 * R_src + t_eff * R_t) / (n0 + t_eff)
                 alpha(t)    = alpha_max * t / (t + gamma * C)
                 R_{t,a}     = (1 - alpha(t)) * diag(R_t^{bayes}) + alpha(t) * R_t^{bayes}
                 x_tilde_t   = sigma_m * R_{t,a}^{-1/2} * x_t
       - Latent: mu_t^{bayes} = (m0 * mu_src + t_eff * mu_t) / (m0 + t_eff)
                 var_t^{bayes}= (m0 * var_src + t_eff * var_t) / (m0 + t_eff)
                 z_tilde_t    = (z_t - mu_t^{bayes}) / (sqrt(var_t^{bayes}) + 1e-6)
       - Optional EMA tracking (eta_min > 0) for multi-day non-stationary session drifts!
"""

from __future__ import annotations

import numpy as np


def _inv_sqrt_spd(mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mat = 0.5 * (mat + mat.T)
    w, v = np.linalg.eigh(mat)
    w = np.maximum(w, eps)
    return (v * (1.0 / np.sqrt(w))) @ v.T


def trial_covs(X: np.ndarray) -> np.ndarray:
    """Per-trial spatial covariances (N, C, C) from DC-removed trials X (N, C, T)."""
    X64 = X.astype(np.float64)
    X64 = X64 - X64.mean(axis=-1, keepdims=True)
    return np.einsum("nct,ndt->ncd", X64, X64) / X64.shape[-1]


def source_prior_cov(X_list: list[np.ndarray]) -> np.ndarray:
    """Source-population average spatial covariance (C, C), normalized per subject before averaging
    or raw arithmetic mean across source subjects."""
    sub_covs = []
    for Xs in X_list:
        cs = trial_covs(Xs).mean(axis=0)
        sub_covs.append(cs)
    R_src = np.mean(sub_covs, axis=0)
    tr = np.trace(R_src) / R_src.shape[0]
    return 0.5 * (R_src + R_src.T) + max(1e-6 * tr, 1e-10) * np.eye(R_src.shape[0])


def causal_input_stream(
    X_tgt: np.ndarray,
    R_src: np.ndarray,
    mode: str = "bsdsa",
    sigma_m: float = 1.0,
    n0: float = 5.0,
    alpha_max: float = 0.8,
    gamma: float = 1.0,
    eta_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal trial-by-trial input alignment on target stream X_tgt (T_trials, C, T_samples).

    Returns
    -------
    X_aligned : (T_trials, C, T_samples) float32
    kappas    : (T_trials,) float64 condition number of aligned covariance matrix at each step t
    """
    N, C, T = X_tgt.shape
    X64 = X_tgt.astype(np.float64)
    X64 = X64 - X64.mean(axis=-1, keepdims=True)
    covs = np.einsum("nct,ndt->ncd", X64, X64) / T

    out = np.empty((N, C, T), dtype=np.float32)
    kappas = np.empty(N, dtype=np.float64)

    if mode == "native":
        # Static raw uV/100 scaling (no adaptation at all)
        out[:] = (X64 / 100.0).astype(np.float32)
        kappas[:] = 1.0
        return out, kappas

    if mode == "static_src":
        # Static source-prior alignment only (zero target adaptation)
        R_a = (1.0 - alpha_max) * np.diag(np.diag(R_src)) + alpha_max * R_src
        W = _inv_sqrt_spd(R_a, eps=1e-6)
        out[:] = (sigma_m * np.einsum("cd,ndt->nct", W, X64)).astype(np.float32)
        w = np.linalg.eigvalsh(0.5 * (R_a + R_a.T))
        kappas[:] = float(w.max() / max(w.min(), 1e-10))
        return out, kappas

    # Causal streaming state
    R_hat = np.zeros((C, C), dtype=np.float64)
    tr_src = max(np.trace(R_src) / C, 1e-10)

    for idx in range(N):
        t = idx + 1
        Ct = covs[idx]
        if eta_min > 0.0:
            eta = max(1.0 / t, eta_min)
            t_eff = min(float(t), 1.0 / eta_min)
        else:
            eta = 1.0 / t
            t_eff = float(t)

        R_hat = Ct if t == 1 else ((1.0 - eta) * R_hat + eta * Ct)
        tr_t = max(np.trace(R_hat) / C, 1e-10)

        if mode == "online_ea":
            # Classic Online EA: R_t^{-1/2} (with tiny numerical ridge 1e-6*tr for invertibility when t < C)
            R_use = 0.5 * (R_hat + R_hat.T) + 1e-6 * tr_t * np.eye(C)
            W = _inv_sqrt_spd(R_use, eps=1e-8)
            out[idx] = (1.0 * (W @ X64[idx])).astype(np.float32)
            w = np.linalg.eigvalsh(R_use)
            kappas[idx] = float(w.max() / max(w.min(), 1e-10))

        elif mode == "online_ea_scaled":
            # Scale-matched Online EA (fixes amplitude contract, still suffers rank deficiency & mixing)
            R_use = 0.5 * (R_hat + R_hat.T) + 1e-6 * tr_t * np.eye(C)
            W = _inv_sqrt_spd(R_use, eps=1e-8)
            out[idx] = (sigma_m * (W @ X64[idx])).astype(np.float32)
            w = np.linalg.eigvalsh(R_use)
            kappas[idx] = float(w.max() / max(w.min(), 1e-10))

        elif mode == "online_zscore":
            # Causal per-channel variance scaling (no source prior, alpha=0)
            D_t = np.diag(np.maximum(np.diag(R_hat), 1e-8))
            W = np.diag(1.0 / np.sqrt(np.diag(D_t)))
            out[idx] = (sigma_m * (W @ X64[idx])).astype(np.float32)
            dvals = np.diag(D_t)
            kappas[idx] = float(dvals.max() / max(dvals.min(), 1e-10))

        elif mode == "online_shrunk_noprior":
            # Causal diagonal shrinkage without Bayesian source prior
            alpha_t = alpha_max * (t / (t + gamma * C))
            D_t = np.diag(np.maximum(np.diag(R_hat), 1e-8))
            R_use = (1.0 - alpha_t) * D_t + alpha_t * R_hat + 1e-6 * tr_t * np.eye(C)
            W = _inv_sqrt_spd(R_use, eps=1e-8)
            out[idx] = (sigma_m * (W @ X64[idx])).astype(np.float32)
            w = np.linalg.eigvalsh(0.5 * (R_use + R_use.T))
            kappas[idx] = float(w.max() / max(w.min(), 1e-10))

        elif mode == "online_shrunk_fixed":
            # PROPOSED Stage 1 (S-CPDSA): Self-regularized causal covariance with fixed alpha_max
            # from Trial t=1 (since each 4s trial has T=800 samples >> C, C_1 is already full-rank
            # once diagonally shrunk; eliminates source-target alpha mismatch AND multi-head prior bias!)
            D_t = np.diag(np.maximum(np.diag(R_hat), 1e-8))
            R_use = (1.0 - alpha_max) * D_t + alpha_max * R_hat + 1e-6 * tr_t * np.eye(C)
            W = _inv_sqrt_spd(R_use, eps=1e-8)
            out[idx] = (sigma_m * (W @ X64[idx])).astype(np.float32)
            w = np.linalg.eigvalsh(0.5 * (R_use + R_use.T))
            kappas[idx] = float(w.max() / max(w.min(), 1e-10))

        elif mode == "bsdsa":
            # PROPOSED: Gain-Invariant Bayesian Prior-Anchored Streaming Dual-Space Alignment (Stage 1)
            # Match source prior's overall trace to target's causal trace so arbitrary headset
            # impedance/gain differences are eliminated immediately from Trial t=1!
            R_src_matched = R_src * (tr_t / tr_src)
            R_bayes = (n0 * R_src_matched + t_eff * R_hat) / (n0 + t_eff)
            alpha_t = alpha_max * (t_eff / (t_eff + gamma * C))
            D_b = np.diag(np.maximum(np.diag(R_bayes), 1e-8))
            R_use = (1.0 - alpha_t) * D_b + alpha_t * R_bayes + 1e-6 * tr_t * np.eye(C)
            W = _inv_sqrt_spd(R_use, eps=1e-8)
            out[idx] = (sigma_m * (W @ X64[idx])).astype(np.float32)
            w = np.linalg.eigvalsh(0.5 * (R_use + R_use.T))
            kappas[idx] = float(w.max() / max(w.min(), 1e-10))

        else:
            raise ValueError(f"Unknown causal input mode: {mode}")

    return out, kappas


def causal_latent_stream(
    Z_tgt: np.ndarray,
    mu_src: np.ndarray,
    var_src: np.ndarray,
    mode: str = "bsdsa",
    m0: float = 10.0,
    eta_min: float = 0.0,
) -> np.ndarray:
    """Strictly causal trial-by-trial latent-space standardization on Z_tgt (T_trials, D).

    Parameters
    ----------
    Z_tgt   : (N, D) float32 embeddings of target trials in arrival order.
    mu_src  : (D,) source-population average subject mean (or pooled source mean).
    var_src : (D,) source-population average within-subject feature variance.
    mode    :
      - 'none'       : no latent alignment
      - 'naive_lss'  : causal sample z-score starting at t=1 (with fallback std=1 at t=1; unstable early!)
      - 'bsdsa'      : Bayesian prior-anchored streaming LSS (smooth from t=1, EMA option via eta_min)
    """
    if mode == "none":
        return Z_tgt.astype(np.float32, copy=False)

    N, D = Z_tgt.shape
    Z64 = Z_tgt.astype(np.float64)
    mu0 = mu_src.astype(np.float64)
    v0 = np.maximum(var_src.astype(np.float64), 1e-6)
    out = np.empty((N, D), dtype=np.float32)

    if mode == "naive_lss":
        running_mean = np.zeros(D, dtype=np.float64)
        running_m2 = np.zeros(D, dtype=np.float64)
        for idx in range(N):
            t = idx + 1
            z = Z64[idx]
            delta = z - running_mean
            running_mean = running_mean + delta / t
            delta2 = z - running_mean
            running_m2 = running_m2 + delta * delta2
            if t < 2:
                out[idx] = (z - running_mean).astype(np.float32)
            else:
                sd = np.sqrt(running_m2 / (t - 1)) + 1e-6
                out[idx] = ((z - running_mean) / sd).astype(np.float32)
        return out

    if mode == "bsdsa":
        # Maintain causal running mean and second moment (supports exact cumulative or EMA)
        run_mu = np.zeros(D, dtype=np.float64)
        run_sq = np.zeros(D, dtype=np.float64)
        for idx in range(N):
            t = idx + 1
            z = Z64[idx]
            if eta_min > 0.0:
                eta = max(1.0 / t, eta_min)
                t_eff = min(float(t), 1.0 / eta_min)
            else:
                eta = 1.0 / t
                t_eff = float(t)

            if t == 1:
                run_mu = z.copy()
                run_sq = z * z
            else:
                run_mu = (1.0 - eta) * run_mu + eta * z
                run_sq = (1.0 - eta) * run_sq + eta * (z * z)

            # Target within-stream variance estimate (non-negative)
            run_var = np.maximum(run_sq - run_mu * run_mu, 0.0)
            # Bayesian posterior mean & variance anchored by m0 source pseudo-trials
            w_tot = m0 + t_eff
            mu_b = (m0 * mu0 + t_eff * run_mu) / w_tot
            # Include between-mean shift term for exact pooled variance
            var_b = (
                m0 * (v0 + (mu0 - mu_b) ** 2)
                + t_eff * (run_var + (run_mu - mu_b) ** 2)
            ) / w_tot
            sd_b = np.sqrt(np.maximum(var_b, 1e-6)) + 1e-6
            out[idx] = ((z - mu_b) / sd_b).astype(np.float32)
        return out

    raise ValueError(f"Unknown causal latent mode: {mode}")
