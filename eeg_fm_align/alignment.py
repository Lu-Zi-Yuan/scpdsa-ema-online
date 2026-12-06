"""Input-space and latent-space unsupervised geometric alignment operators.

Every operator is strictly label-free and fitted ONLY on the allowed reference trials
(all trials for source subjects; unlabelled calibration pool ONLY for the held-out
target subject). No target labels and no test-session/test-split statistics ever leak.
"""

from __future__ import annotations

import numpy as np


def _inv_sqrt_spd(mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Symmetric matrix inverse square root via eigendecomposition."""
    mat = 0.5 * (mat + mat.T)
    w, v = np.linalg.eigh(mat)
    w = np.maximum(w, eps)
    return (v * (1.0 / np.sqrt(w))) @ v.T


def compute_mean_cov(X: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    """Arithmetic mean spatial covariance (C, C) over trials X of shape (N, C, T)."""
    X64 = X.astype(np.float64)
    # Remove per-trial channel DC offset before covariance
    X64 = X64 - X64.mean(axis=-1, keepdims=True)
    cov = np.einsum("nct,ndt->cd", X64, X64) / (X64.shape[0] * X64.shape[2])
    tr = np.trace(cov) / cov.shape[0]
    cov = 0.5 * (cov + cov.T) + max(reg * tr, 1e-10) * np.eye(cov.shape[0])
    return cov


def apply_input_alignment(
    X: np.ndarray,
    ref_mask: np.ndarray,
    mode: str = "zscore",
    alpha: float = 1.0,
    uv_scale: float = 100.0,
) -> np.ndarray:
    """Apply label-free input-space normalization/alignment to a single subject's trials.

    Parameters
    ----------
    X : (N, C, T) array for ONE subject.
    ref_mask : (N,) bool mask of trials allowed to estimate alignment statistics
               (all True for source subjects; pool_mask only for held-out target subject).
    mode : str
        - 'raw_uv'    : divide by uv_scale (e.g. 100 uV, native CBraMod/LaBraM scaling)
        - 'trial_z'   : per-trial, per-channel z-score (independent of ref_mask)
        - 'zscore'    : subject-level per-channel z-score (diagonal whitening, alpha=0)
        - 'ea'        : full Euclidean Alignment R^{-1/2} X (alpha=1)
        - 'shrunk_ea' : Partial / Interpolated EA: ((1-alpha)*diag(R) + alpha*R)^{-1/2} X
                        smoothly interpolates between channel z-score (alpha=0) and full EA (alpha=1)
        - 'ea_iso'    : Isotropic shrinkage EA: ((1-alpha)*tr(R)/C*I + alpha*R)^{-1/2} X
        - 'ra'        : Riemannian Alignment M_R^{-1/2} X (pyriemann log-Euclidean / affine-invariant mean)
    alpha : float in [0, 1]
        Off-diagonal spatial whitening strength for 'shrunk_ea' / 'ea_iso'.
    """
    X64 = X.astype(np.float64)
    X_ref = X64[ref_mask]

    if mode == "raw_uv":
        # Center per-trial DC and scale to ~[-1, 1] via uv_scale (uniform uV / 100 baseline)
        Xc = X64 - X64.mean(axis=-1, keepdims=True)
        return (Xc / uv_scale).astype(np.float32)

    if mode == "eegpt_official":
        # EEGPT published preprocessing: common average reference (CAR) + millivolt scaling (uV / 1000)
        Xc = X64 - X64.mean(axis=-1, keepdims=True)
        if Xc.shape[1] > 1:
            Xc = Xc - Xc.mean(axis=1, keepdims=True)
        return (Xc / 1000.0).astype(np.float32)

    if mode == "reve_official":
        # REVE published preprocessing: per-recording (subject-pool) z-score normalization + clip [-15, 15]
        mu = X_ref.mean(axis=(0, 2), keepdims=True)
        sd = X_ref.std(axis=(0, 2), keepdims=True) + 1e-6
        Xz = (X64 - mu) / sd
        return np.clip(Xz, -15.0, 15.0).astype(np.float32)

    if mode == "reve_official_global":
        # REVE variant: global per-recording z-score across all channels+time + clip [-15, 15]
        mu = X_ref.mean()
        sd = X_ref.std() + 1e-6
        Xz = (X64 - mu) / sd
        return np.clip(Xz, -15.0, 15.0).astype(np.float32)

    if mode == "trial_z":
        mu = X64.mean(axis=-1, keepdims=True)
        sd = X64.std(axis=-1, keepdims=True) + 1e-6
        return ((X64 - mu) / sd).astype(np.float32)

    if mode == "zscore":
        mu = X_ref.mean(axis=(0, 2), keepdims=True)
        sd = X_ref.std(axis=(0, 2), keepdims=True) + 1e-6
        return ((X64 - mu) / sd).astype(np.float32)

    if mode == "ea":
        Xc = X64 - X64.mean(axis=-1, keepdims=True)
        cov = compute_mean_cov(X_ref)
        W = _inv_sqrt_spd(cov)
        return np.einsum("cd,ndt->nct", W, Xc).astype(np.float32)

    if mode == "shrunk_ea":
        Xc = X64 - X64.mean(axis=-1, keepdims=True)
        cov = compute_mean_cov(X_ref)
        diag_cov = np.diag(np.diag(cov))
        cov_shrunk = (1.0 - alpha) * diag_cov + alpha * cov
        W = _inv_sqrt_spd(cov_shrunk)
        return np.einsum("cd,ndt->nct", W, Xc).astype(np.float32)

    if mode == "ea_iso":
        Xc = X64 - X64.mean(axis=-1, keepdims=True)
        cov = compute_mean_cov(X_ref)
        iso = (np.trace(cov) / cov.shape[0]) * np.eye(cov.shape[0])
        cov_shrunk = (1.0 - alpha) * iso + alpha * cov
        W = _inv_sqrt_spd(cov_shrunk)
        return np.einsum("cd,ndt->nct", W, Xc).astype(np.float32)

    if mode == "ra":
        from pyriemann.utils.mean import mean_riemann
        Xc = X64 - X64.mean(axis=-1, keepdims=True)
        Xr = X_ref - X_ref.mean(axis=-1, keepdims=True)
        # Per-trial shrunk spatial covariances
        T = Xr.shape[-1]
        C = Xr.shape[1]
        covs = np.einsum("nct,ndt->ncd", Xr, Xr) / T
        for i in range(len(covs)):
            tr = np.trace(covs[i]) / C
            covs[i] = 0.95 * covs[i] + 0.05 * max(tr, 1e-8) * np.eye(C)
        M_r = mean_riemann(covs)
        W = _inv_sqrt_spd(M_r)
        return np.einsum("cd,ndt->nct", W, Xc).astype(np.float32)

    raise ValueError(f"Unknown input alignment mode: {mode}")


def apply_latent_alignment(
    Z: np.ndarray,
    ref_mask: np.ndarray,
    mode: str = "none",
    lam: float = 0.1,
    ref_cov_sqrt: np.ndarray | None = None,
) -> np.ndarray:
    """Apply label-free latent-space alignment to a single subject's FM embeddings Z (N, D).

    Parameters
    ----------
    Z : (N, D) float32 embeddings for ONE subject.
    ref_mask : (N,) bool mask of reference trials (all True for source; pool_mask for target).
    mode : str
        - 'none'       : identity
        - 'l2'         : per-trial L2 normalization
        - 'center'     : subject-level mean centering (z - mu_s)
        - 'zscore'     : subject-level per-feature z-score ((z - mu_s) / sd_s)
        - 'whiten'     : subject-level shrinkage covariance whitening in embedding space:
                         ((1-lam)*Sigma_s + lam*diag(Sigma_s))^{-1/2} (z - mu_s)
        - 'whiten_iso' : isotropic shrinkage whitening:
                         ((1-lam)*Sigma_s + lam*tr(Sigma_s)/D*I)^{-1/2} (z - mu_s)
        - 'coral'      : whiten subject embeddings then re-color with source mean covariance sqrt
    lam : float
        Shrinkage parameter for covariance inversion in high-dimensional embedding space.
    """
    Z64 = Z.astype(np.float64)
    Zr = Z64[ref_mask]

    if mode == "none":
        return Z.astype(np.float32, copy=False)

    if mode == "l2":
        norm = np.linalg.norm(Z64, axis=-1, keepdims=True) + 1e-8
        return (Z64 / norm).astype(np.float32)

    if mode == "center":
        mu = Zr.mean(axis=0, keepdims=True)
        return (Z64 - mu).astype(np.float32)

    if mode == "zscore":
        mu = Zr.mean(axis=0, keepdims=True)
        sd = Zr.std(axis=0, keepdims=True) + 1e-6
        return ((Z64 - mu) / sd).astype(np.float32)

    if mode in ("whiten", "whiten_iso", "coral"):
        mu = Zr.mean(axis=0, keepdims=True)
        Zc = Z64 - mu
        Zrc = Zr - mu
        n_ref, D = Zrc.shape
        cov = (Zrc.T @ Zrc) / max(n_ref - 1, 1)
        if mode == "whiten":
            target = np.diag(np.maximum(np.diag(cov), 1e-6))
        else:
            tr = max(np.trace(cov) / D, 1e-6)
            target = tr * np.eye(D)
        cov_s = (1.0 - lam) * cov + lam * target
        W = _inv_sqrt_spd(cov_s, eps=1e-6)
        Zw = Zc @ W
        if mode == "coral" and ref_cov_sqrt is not None:
            Zw = Zw @ ref_cov_sqrt
        return Zw.astype(np.float32)

    raise ValueError(f"Unknown latent alignment mode: {mode}")
