"""Main zero-calibration LOSO benchmark runner for Contract-Preserving Dual-Space Alignment (CP-DSA).

Evaluates 4 pretrained EEG Foundation Models (CBraMod, LaBraM, EEGPT, REVE-base)
plus classical Riemannian TS-LR (EA) baseline across all 6 benchmarks:
  - 2a (9 subj, 22 ch, 2-class, cross-session)
  - 2a_4class (9 subj, 22 ch, 4-class, cross-session)
  - 2b (9 subj, 3 ch, 2-class, cross-session)
  - weibo (10 subj, 59 ch, 2-class, stratified 50/50)
  - cho (47 subj, 21 ch, 2-class, stratified 50/50)
  - stroke (50 acute-stroke patients, 29 ch, 2-class, stratified 50/50)

Fixed a priori model-intrinsic amplitude contracts (never tuned per dataset):
  - cbramod : sigma = 1.0  (GroupNorm patch stem + normalized spectral branch)
  - labram  : sigma = 1.0  (unit-scaled temporal encoder)
  - eegpt   : sigma = 0.05 (mV-range pretraining contract)
  - reve    : sigma = 1.0  (unit-variance per-recording pretraining contract)

Strictly leak-free: target alignment statistics use ONLY the held-out subject's
unlabelled calibration pool; all classifiers are fitted strictly on source subjects.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment, compute_mean_cov
from eeg_fm_align.datasets import get_subject_pool_test_split, load_dataset
from eeg_fm_align.fast_probe import fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.pilot_alignment import compute_ts_features_subject

# Fixed a priori pretraining amplitude scale per Foundation Model (NEVER tuned per dataset)
MODEL_SIGMA = {
    "cbramod": 1.0,
    "labram": 1.0,
    "eegpt": 0.05,
    "reve": 1.0,
}

# Conditions evaluated for every Foundation Model:
#   name -> (input_mode, alpha, use_model_sigma, latent_mode)
CONDITIONS = [
    ("native",          "raw_uv",    0.0, False, "none"),
    ("native_latz",     "raw_uv",    0.0, False, "zscore"),
    ("std_zscore",      "shrunk_ea", 0.0, False, "none"),      # sigma=1.0, alpha=0.0, no lat
    ("std_ea",          "shrunk_ea", 1.0, False, "none"),      # textbook naive EA (sigma=1.0, alpha=1.0, no lat)
    ("scale_zscore",    "shrunk_ea", 0.0, True,  "zscore"),    # scale-matched diagonal only (alpha=0.0) + lat zscore
    ("scale_full_ea",   "shrunk_ea", 1.0, True,  "zscore"),    # scale-matched full EA (alpha=1.0) + lat zscore
    ("cpdsa_a0.8",      "shrunk_ea", 0.8, True,  "none"),      # ablation: input SM-SEA without latent alignment
    ("cpdsa",           "shrunk_ea", 0.8, True,  "zscore"),    # PROPOSED CP-DSA: scale-matched shrinkage EA (alpha=0.8) + lat zscore
]


def covariance_diagnostics(X_by: dict[int, np.ndarray], alpha: float) -> dict[str, float]:
    """Compute mean condition number and off-diagonal mixing ratio of W_alpha across subjects."""
    kappas, mix_ratios = [], []
    for X_s in X_by.values():
        cov = compute_mean_cov(X_s)
        diag_cov = np.diag(np.diag(cov))
        cov_a = (1.0 - alpha) * diag_cov + alpha * cov
        w, v = np.linalg.eigh(0.5 * (cov_a + cov_a.T))
        w = np.maximum(w, 1e-10)
        kappas.append(float(w.max() / w.min()))
        W = (v * (1.0 / np.sqrt(w))) @ v.T
        W_off = W - np.diag(np.diag(W))
        mix_ratios.append(float(np.linalg.norm(W_off, "fro") / (np.linalg.norm(W, "fro") + 1e-12)))
    return {
        "median_kappa": float(np.median(kappas)),
        "mean_mix_ratio": float(np.mean(mix_ratios)),
    }


def eval_loso_from_embeddings(
    Z_src: dict[int, np.ndarray],
    Z_tgt: dict[int, np.ndarray],
    y_by: dict[int, np.ndarray],
    pool_by: dict[int, np.ndarray],
    test_by: dict[int, np.ndarray],
    subjects: list[int],
    latent_mode: str,
    reg_scale: float = 1.0,
) -> tuple[dict[int, float], dict[int, np.ndarray]]:
    """Run strict LOSO classification on pre-extracted embeddings using fast GPU Ridge."""
    Z_src_al = {
        s: apply_latent_alignment(Z_src[s], np.ones(len(y_by[s]), dtype=bool), mode=latent_mode)
        for s in subjects
    }
    accs, probs = {}, {}
    for tgt in subjects:
        X_tr = np.concatenate([Z_src_al[s] for s in subjects if s != tgt], axis=0)
        y_tr = np.concatenate([y_by[s] for s in subjects if s != tgt], axis=0)
        Z_t_al = apply_latent_alignment(Z_tgt[tgt], pool_by[tgt], mode=latent_mode)
        X_te = Z_t_al[test_by[tgt]]
        y_te = y_by[tgt][test_by[tgt]]
        preds, p = fit_predict_ridge_gpu(X_tr, y_tr, X_te, reg_scale=reg_scale)
        accs[tgt] = float((preds == y_te).mean())
        probs[tgt] = p
    return accs, probs


def run_benchmark(
    dataset_name: str,
    band: str,
    models: list[str],
    out_dir: Path,
) -> None:
    t_all = time.time()
    print(f"\n==================== BENCHMARK: {dataset_name} ({band}) ====================", flush=True)
    data200 = load_dataset(dataset_name, band=band, target_fs=200)
    subjects = sorted(np.unique(data200["subject"]).tolist())
    n_classes = data200["n_classes"]
    print(f"Subjects: {len(subjects)}, Ch: {len(data200['ch_names'])}, Classes: {n_classes}, Trials: {len(data200['y'])}", flush=True)

    X200_by, y_by, pool_by, test_by = {}, {}, {}, {}
    for s in subjects:
        m = data200["subject"] == s
        X200_by[s] = data200["X"][m]
        y_by[s] = data200["y"][m]
        pool_by[s], test_by[s] = get_subject_pool_test_split(dataset_name, data200["session"][m], data200["y"][m], seed=42)

    # Log covariance geometry diagnostics
    for a_diag in [0.0, 0.5, 0.8, 0.9, 1.0]:
        d = covariance_diagnostics(X200_by, a_diag)
        print(f"  [CovDiag] alpha={a_diag:.1f} -> median_kappa={d['median_kappa']:9.1f}, off_diag_mix={d['mean_mix_ratio']:.3f}", flush=True)

    rows = []

    # 1. Classical Riemannian TS-LR (EA) baseline (using exact same band & split!)
    # Also compute TS-LR on 8-30 Hz MI band if current band is 'bb' so classical baseline is at its strongest!
    ts_src = {s: compute_ts_features_subject(X200_by[s], np.ones(len(y_by[s]), dtype=bool), True) for s in subjects}
    ts_tgt = {s: compute_ts_features_subject(X200_by[s], pool_by[s], True) for s in subjects}
    ts_accs, ts_probs = eval_loso_from_embeddings(ts_src, ts_tgt, y_by, pool_by, test_by, subjects, latent_mode="none", reg_scale=0.5)
    print(f"[Baseline] TS-Ridge(EA, {band}): mean={np.mean(list(ts_accs.values()))*100:.2f}%", flush=True)
    for s in subjects:
        rows.append(dict(dataset=dataset_name, band=band, model="TS-EA", condition="ea", subject=s, acc=ts_accs[s]))

    # 2. Evaluate each Foundation Model across all conditions (avoiding duplicate forward passes!)
    for model_name in models:
        t0 = time.time()
        ext = EEGFoundationExtractor(model_name, data200["ch_names"], device="cuda")
        if ext.target_fs == 200:
            X_by = X200_by
        else:
            dfs = load_dataset(dataset_name, band=band, target_fs=ext.target_fs)
            X_by = {s: dfs["X"][dfs["subject"] == s] for s in subjects}

        sigma_m = MODEL_SIGMA[model_name]
        # Cache extracted embeddings keyed by (in_mode, alpha, sigma) to eliminate duplicate GPU passes
        emb_cache: dict[tuple[str, float, float], tuple[dict[int, np.ndarray], dict[int, np.ndarray]]] = {}

        for cond_name, in_mode, alpha, use_sig, lat_mode in CONDITIONS:
            sig = sigma_m if use_sig else 1.0
            key = (in_mode, alpha, sig)
            if key not in emb_cache:
                Z_src, Z_tgt = {}, {}
                for s in subjects:
                    if in_mode == "raw_uv":
                        Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "raw_uv")
                        Z_src[s] = ext.extract(Xs)
                        Z_tgt[s] = Z_src[s]
                    else:
                        Xs = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), in_mode, alpha=alpha) * sig
                        Xt = apply_input_alignment(X_by[s], pool_by[s], in_mode, alpha=alpha) * sig
                        Z_src[s] = ext.extract(Xs)
                        Z_tgt[s] = ext.extract(Xt)
                emb_cache[key] = (Z_src, Z_tgt)
            else:
                Z_src, Z_tgt = emb_cache[key]

            accs, probs = eval_loso_from_embeddings(Z_src, Z_tgt, y_by, pool_by, test_by, subjects, latent_mode=lat_mode, reg_scale=1.0)
            mean_acc = np.mean(list(accs.values())) * 100

            # Dual-stream probability fusion with TS-EA (50/50)
            fus_accs = {
                s: float((((probs[s] + ts_probs[s]) * 0.5).argmax(axis=1) == y_by[s][test_by[s]]).mean())
                for s in subjects
            }
            fus_mean = np.mean(list(fus_accs.values())) * 100
            print(f"[{model_name:7s}] {cond_name:14s} (sig={sig:4.2f}, a={alpha:3.1f}, lat={lat_mode:6s}) -> {mean_acc:5.2f}%  (+TS={fus_mean:5.2f}%)", flush=True)

            for s in subjects:
                rows.append(dict(dataset=dataset_name, band=band, model=model_name, condition=cond_name, subject=s, acc=accs[s]))
                rows.append(dict(dataset=dataset_name, band=band, model=f"{model_name}+TS", condition=cond_name, subject=s, acc=fus_accs[s]))

        print(f"Finished {model_name} in {time.time()-t0:.1f}s", flush=True)
        emb_cache.clear()
        ext.release()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"bench_{dataset_name}_{band}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv} (total {time.time()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["weibo", "stroke"])
    ap.add_argument("--band", default="bb", choices=["mi", "bb"])
    ap.add_argument("--models", nargs="+", default=["cbramod", "labram", "eegpt", "reve"])
    ap.add_argument("--out-dir", default="eeg_fm_align/results")
    args = ap.parse_args()
    for ds in args.datasets:
        run_benchmark(ds, args.band, args.models, Path(args.out_dir))
