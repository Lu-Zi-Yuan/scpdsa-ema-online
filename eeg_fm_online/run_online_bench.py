"""Strictly causal real-time online streaming benchmark across 6 datasets (N=125) and 3 EEG FMs.

Simulates trial-by-trial online BCI deployment starting from Trial t=1 with ZERO offline
calibration pool and ZERO target labels. Records per-trial correctness (0/1) and condition
number kappa(t) for every subject and trial t=1..T, enabling exact evaluation of:
  - Cold-start accuracy: Trials 1..10, Trials 1..20, Trials 1..C
  - Full-stream cumulative online accuracy: Trials 1..T
  - Session-boundary recovery on multi-day datasets (2a Day 2; 2b Sessions 2-5)
  - Asymptotic convergence gap vs. non-causal Offline Oracle (CP-DSA-Auto)

Crucial efficiency property:
  Because pretrained Transformer encoders (REVE, EEGPT, LaBraM) use LayerNorm/RMSNorm
  independently per trial (no cross-trial BatchNorm), batching the causally aligned stream
  [x_tilde_1, ..., x_tilde_T] through the frozen encoder on GPU is mathematically bit-exact
  with single-trial streaming inference while running ~30x faster!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment
from eeg_fm_align.datasets import load_dataset
from eeg_fm_align.fast_probe import fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.run_benchmark import MODEL_SIGMA
from eeg_fm_online.streaming_align import (
    causal_input_stream,
    causal_latent_stream,
    source_prior_cov,
)


def prepare_chronological_stream(
    dataset_name: str,
    X_s: np.ndarray,
    y_s: np.ndarray,
    sess_s: np.ndarray,
    subject_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return trials in realistic online arrival order:
      - Multi-session (2a, 2a_4class, 2b): preserve exact chronological session order
        (sessions sorted naturally: 0train -> 1test, or 0train -> 1train -> ... -> 4test).
      - Single-session (weibo, cho, stroke): deterministic per-subject permutation so
        classes arrive randomly rather than in class-sorted blocks (critical for Cho2017!).
    """
    sess_str = np.asarray(sess_s, dtype=str)
    uniq_sess = sorted(np.unique(sess_str).tolist())
    if dataset_name in ("2a", "2a_4class", "2b") and len(uniq_sess) > 1:
        order = []
        sess_idx = []
        for si, sname in enumerate(uniq_sess):
            idx = np.where(sess_str == sname)[0]
            order.append(idx)
            sess_idx.append(np.full(len(idx), si, dtype=np.int64))
        order = np.concatenate(order)
        return X_s[order], y_s[order], np.concatenate(sess_idx)

    rng = np.random.default_rng(1000 + int(subject_id))
    perm = rng.permutation(len(y_s))
    return X_s[perm], y_s[perm], np.zeros(len(y_s), dtype=np.int64)


def causal_ts_stream_features(
    X_tgt: np.ndarray,
    R_src: np.ndarray,
    mode: str = "bsdsa",
    n0: float = 5.0,
    alpha_max: float = 0.8,
    eta_min: float = 0.0,
) -> np.ndarray:
    """Strictly causal tangent-space covariance features for classical Online-TS-EA baseline."""
    X_al, _ = causal_input_stream(
        X_tgt, R_src, mode=mode, sigma_m=1.0, n0=n0, alpha_max=alpha_max, gamma=1.0, eta_min=eta_min
    )
    X64 = X_al.astype(np.float64)
    N, C, T = X64.shape
    covs = np.einsum("nct,ndt->ncd", X64, X64) / T
    iu = np.triu_indices(C)
    scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
    feats = np.empty((N, len(iu[0])), dtype=np.float32)
    for i in range(N):
        tr = max(np.trace(covs[i]) / C, 1e-10)
        ci = 0.95 * covs[i] + 0.05 * tr * np.eye(C)
        w, v = np.linalg.eigh(0.5 * (ci + ci.T))
        logc = (v * np.log(np.maximum(w, 1e-10))) @ v.T
        feats[i] = (logc[iu] * scale).astype(np.float32)
    return feats


# Streaming methods compared for every foundation model:
#   method_name -> (in_mode, lat_mode, src_alpha, src_lat_mode, eta_min)
STREAM_METHODS = [
    ("native",        "native",                "none",      -1.0, "none",   0.0),
    ("static_src",    "static_src",            "none",       0.8, "zscore", 0.0),
    ("online_ea",     "online_ea",             "none",       1.0, "none",   0.0),
    ("online_zscore", "online_zscore",         "none",       0.0, "none",   0.0),
    ("online_ea_lss", "online_ea_scaled",      "naive_lss",  1.0, "zscore", 0.0),
    ("noprior_lss",   "online_shrunk_noprior", "naive_lss",  0.8, "zscore", 0.0),
    ("bsdsa_cum",     "bsdsa",                 "bsdsa",      0.8, "zscore", 0.0),
    ("bsdsa_ema",     "bsdsa",                 "bsdsa",      0.8, "zscore", 0.02),
    ("offline_oracle","offline",               "offline",    0.8, "zscore", 0.0),
]


def run_online_benchmark(
    dataset_name: str,
    models: list[str],
    out_dir: Path,
    n0: float = 5.0,
    m0: float = 10.0,
) -> None:
    t_all = time.time()
    print(f"\n================ ONLINE STREAMING BENCHMARK: {dataset_name} ================", flush=True)
    data200 = load_dataset(dataset_name, band="bb", target_fs=200)
    subjects = sorted(np.unique(data200["subject"]).tolist())
    C = len(data200["ch_names"])
    print(f"Subjects: {len(subjects)}, Ch: {C}, Classes: {data200['n_classes']}, Trials: {len(data200['y'])}", flush=True)

    X200_by, y_by, sess_by = {}, {}, {}
    for s in subjects:
        m = data200["subject"] == s
        xs, ys, ss = prepare_chronological_stream(dataset_name, data200["X"][m], data200["y"][m], data200["session"][m], s)
        X200_by[s], y_by[s], sess_by[s] = xs, ys, ss

    summary_rows = []
    trial_rows = []  # store per-trial correctness for exact learning curves A(t)!

    # 1. Classical Causal Online TS-EA baseline (on 8-30 Hz MI band if available, else bb)
    try:
        data_mi = load_dataset(dataset_name, band="mi", target_fs=200)
        Xmi_by = {}
        for s in subjects:
            m = data_mi["subject"] == s
            xs, _, _ = prepare_chronological_stream(dataset_name, data_mi["X"][m], data_mi["y"][m], data_mi["session"][m], s)
            Xmi_by[s] = xs
        ts_band = "mi"
    except FileNotFoundError:
        Xmi_by = X200_by
        ts_band = "bb"

    # Precompute source offline TS features once
    ts_src_feats = {}
    for s in subjects:
        Xs_ea = apply_input_alignment(Xmi_by[s], np.ones(len(y_by[s]), dtype=bool), "ea")
        X64 = Xs_ea.astype(np.float64)
        N_s, C_s, T_s = X64.shape
        covs = np.einsum("nct,ndt->ncd", X64, X64) / T_s
        iu = np.triu_indices(C_s)
        scale = np.where(iu[0] == iu[1], 1.0, np.sqrt(2.0))
        f = np.empty((N_s, len(iu[0])), dtype=np.float32)
        for i in range(N_s):
            tr = max(np.trace(covs[i]) / C_s, 1e-10)
            ci = 0.95 * covs[i] + 0.05 * tr * np.eye(C_s)
            w, v = np.linalg.eigh(0.5 * (ci + ci.T))
            logc = (v * np.log(np.maximum(w, 1e-10))) @ v.T
            f[i] = (logc[iu] * scale).astype(np.float32)
        ts_src_feats[s] = f

    for ts_mode, ts_lbl, ts_eta in [("online_ea", "Online-TS-EA", 0.0), ("bsdsa", "Online-TS-Bayes", 0.02)]:
        c10, c20, call = [], [], []
        for tgt in subjects:
            src_list = [s for s in subjects if s != tgt]
            R_src = source_prior_cov([Xmi_by[s] for s in src_list])
            X_tr = np.concatenate([ts_src_feats[s] for s in src_list], axis=0)
            y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
            X_te = causal_ts_stream_features(Xmi_by[tgt], R_src, mode=ts_mode, n0=n0, alpha_max=0.8, eta_min=ts_eta)
            preds, _ = fit_predict_ridge_gpu(X_tr, y_tr, X_te, reg_scale=0.5)
            corr = (preds == y_by[tgt]).astype(np.float32)
            c10.append(corr[:10].mean())
            c20.append(corr[:20].mean())
            call.append(corr.mean())
            summary_rows.append(dict(
                dataset=dataset_name, model=ts_lbl, method=ts_mode, subject=tgt,
                acc_1_10=float(corr[:10].mean()), acc_1_20=float(corr[:20].mean()),
                acc_1_40=float(corr[:40].mean()), acc_all=float(corr.mean()),
                acc_sess2=float(corr[sess_by[tgt] >= 1].mean()) if (sess_by[tgt] >= 1).any() else np.nan,
                kappa_1_10=np.nan, kappa_all=np.nan,
            ))
            for ti, cv in enumerate(corr):
                trial_rows.append(dict(dataset=dataset_name, model=ts_lbl, method=ts_mode, subject=tgt, trial=ti + 1, sess=int(sess_by[tgt][ti]), correct=int(cv)))
        print(f"[{ts_lbl:15s} ({ts_band})] t=1..10: {np.mean(c10)*100:5.2f}% | t=1..20: {np.mean(c20)*100:5.2f}% | All: {np.mean(call)*100:5.2f}%", flush=True)

    # 2. Evaluate each Pretrained EEG Foundation Model
    for model_name in models:
        t0 = time.time()
        ext = EEGFoundationExtractor(model_name, data200["ch_names"], device="cuda")
        sigma_m = MODEL_SIGMA[model_name]
        if ext.target_fs == 200:
            X_by = X200_by
        else:
            dfs = load_dataset(dataset_name, band="bb", target_fs=ext.target_fs)
            X_by = {}
            for s in subjects:
                m = dfs["subject"] == s
                xs, _, _ = prepare_chronological_stream(dataset_name, dfs["X"][m], dfs["y"][m], dfs["session"][m], s)
                X_by[s] = xs

        # Pre-extract source embeddings for the 4 source alignment regimes (-1=raw_uv, 0.0, 0.8, 1.0)
        Z_src_bank: dict[float, dict[int, np.ndarray]] = {}
        for sa in [-1.0, 0.0, 0.8, 1.0]:
            Z_src_bank[sa] = {}
            for s in subjects:
                if sa < 0:
                    Xs_al = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "raw_uv")
                else:
                    Xs_al = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "shrunk_ea", alpha=sa) * sigma_m
                Z_src_bank[sa][s] = ext.extract(Xs_al, pool="chan_mean")

        for mname, in_mode, lat_mode, src_alpha, src_lat_mode, eta_min in STREAM_METHODS:
            # Source embeddings aligned with src_lat_mode
            Z_src_raw = Z_src_bank[src_alpha]
            Z_src_al = {
                s: apply_latent_alignment(Z_src_raw[s], np.ones(len(y_by[s]), dtype=bool), mode=src_lat_mode)
                for s in subjects
            }

            c10, c20, c40, call, cs2, k10s = [], [], [], [], [], []
            for tgt in subjects:
                src_list = [s for s in subjects if s != tgt]
                R_src = source_prior_cov([X_by[s] for s in src_list])

                # Compute source-population latent prior (mean of source subject means & within-subject vars)
                # strictly from source subjects!
                mu_src = np.mean([Z_src_raw[s].mean(axis=0) for s in src_list], axis=0)
                var_src = np.mean([Z_src_raw[s].var(axis=0) for s in src_list], axis=0)

                if in_mode == "offline":
                    # Non-causal offline upper bound (uses all trials of target subject)
                    alpha_off = 0.0 if len(y_by[tgt]) <= C else 0.8
                    Xt_al = apply_input_alignment(X_by[tgt], np.ones(len(y_by[tgt]), dtype=bool), "shrunk_ea", alpha=alpha_off) * sigma_m
                    kappas = np.full(len(y_by[tgt]), np.nan)
                    Zt_raw = ext.extract(Xt_al, pool="chan_mean")
                    Zt_al = apply_latent_alignment(Zt_raw, np.ones(len(y_by[tgt]), dtype=bool), mode="zscore")
                else:
                    Xt_al, kappas = causal_input_stream(
                        X_by[tgt], R_src, mode=in_mode, sigma_m=sigma_m,
                        n0=n0, alpha_max=0.8, gamma=1.0, eta_min=eta_min,
                    )
                    Zt_raw = ext.extract(Xt_al, pool="chan_mean")
                    Zt_al = causal_latent_stream(Zt_raw, mu_src, var_src, mode=lat_mode, m0=m0, eta_min=eta_min)

                X_tr = np.concatenate([Z_src_al[s] for s in src_list], axis=0)
                y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
                preds, _ = fit_predict_ridge_gpu(X_tr, y_tr, Zt_al, reg_scale=1.0)
                corr = (preds == y_by[tgt]).astype(np.float32)

                c10.append(corr[:10].mean())
                c20.append(corr[:20].mean())
                c40.append(corr[:40].mean())
                call.append(corr.mean())
                k10s.append(float(np.nanmedian(kappas[:10])) if not np.all(np.isnan(kappas)) else np.nan)
                has_s2 = (sess_by[tgt] >= 1).any()
                s2_acc = float(corr[sess_by[tgt] >= 1].mean()) if has_s2 else np.nan
                if has_s2:
                    cs2.append(s2_acc)

                summary_rows.append(dict(
                    dataset=dataset_name, model=model_name, method=mname, subject=tgt,
                    acc_1_10=float(corr[:10].mean()), acc_1_20=float(corr[:20].mean()),
                    acc_1_40=float(corr[:40].mean()), acc_all=float(corr.mean()),
                    acc_sess2=s2_acc,
                    kappa_1_10=float(np.nanmedian(kappas[:10])) if not np.all(np.isnan(kappas)) else np.nan,
                    kappa_all=float(np.nanmedian(kappas)) if not np.all(np.isnan(kappas)) else np.nan,
                ))
                for ti, cv in enumerate(corr):
                    trial_rows.append(dict(
                        dataset=dataset_name, model=model_name, method=mname,
                        subject=tgt, trial=ti + 1, sess=int(sess_by[tgt][ti]), correct=int(cv),
                    ))

            s2_str = f" | Sess2+: {np.mean(cs2)*100:5.2f}%" if cs2 else ""
            k_str = f" | k10={np.nanmedian(k10s):7.1f}" if not np.all(np.isnan(k10s)) else ""
            print(
                f"[{model_name:7s}|{mname:14s}] t=1..10: {np.mean(c10)*100:5.2f}% | t=1..20: {np.mean(c20)*100:5.2f}% | "
                f"All: {np.mean(call)*100:5.2f}%{s2_str}{k_str}",
                flush=True,
            )

        print(f"Finished {model_name} in {time.time()-t0:.1f}s", flush=True)
        Z_src_bank.clear()
        ext.release()

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(out_dir / f"online_summary_{dataset_name}.csv", index=False)
    # Save compact trial-level curves (compressed parquet/npz or csv.gz)
    pd.DataFrame(trial_rows).to_csv(out_dir / f"online_trials_{dataset_name}.csv.gz", index=False, compression="gzip")
    print(f"Saved online results for {dataset_name} (total {time.time()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["2a", "2a_4class", "weibo", "2b", "stroke", "cho"])
    ap.add_argument("--models", nargs="+", default=["labram", "eegpt", "reve"])
    ap.add_argument("--out-dir", default="eeg_fm_online/results")
    args = ap.parse_args()
    for ds in args.datasets:
        run_online_benchmark(ds, args.models, Path(args.out_dir))
