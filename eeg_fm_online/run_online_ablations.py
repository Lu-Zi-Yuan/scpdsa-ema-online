"""Real-time single-trial latency benchmark & hyperparameter sensitivity ablations for B-SDSA.

1. Measures exact single-trial (batch_size=1) streaming inference latency (ms/trial) and peak VRAM
   on RTX 4060 across channel densities C in {3, 22, 29, 60} for LaBraM, EEGPT, and REVE-base:
     - Stage 1 B-SDSA causal covariance update + W_t x_t
     - Pretrained FM single-trial forward pass (BF16)
     - Stage 2 B-SDSA causal latent update + Ridge dot-product readout
2. Sweeps Bayesian prior pseudo-counts (n0, m0) and EMA forgetting rate (eta_min) on
   2a (2 sessions), 2b (5 sessions), and weibo (60ch cold-start) to confirm robustness.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment
from eeg_fm_align.datasets import CH_NAMES, load_dataset
from eeg_fm_align.fast_probe import fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.run_benchmark import MODEL_SIGMA
from eeg_fm_online.run_online_bench import prepare_chronological_stream
from eeg_fm_online.streaming_align import causal_input_stream, causal_latent_stream, source_prior_cov


def benchmark_single_trial_latency(out_csv: Path, n_trials: int = 80) -> None:
    print("\n=== REAL-TIME SINGLE-TRIAL STREAMING LATENCY BENCHMARK (batch_size=1) ===", flush=True)
    ch_sets = {
        "2b (3ch)": CH_NAMES["2b"],
        "2a (22ch)": CH_NAMES["2a"],
        "Stroke (29ch)": CH_NAMES["stroke"],
    }
    # Load Weibo 60ch names from cache
    w_data = load_dataset("weibo", band="bb", target_fs=200)
    ch_sets["Weibo (60ch)"] = w_data["ch_names"]

    rows = []
    rng = np.random.default_rng(42)

    for ds_lbl, chs in ch_sets.items():
        C = len(chs)
        for model_name in ["labram", "eegpt", "reve"]:
            ext = EEGFoundationExtractor(model_name, chs, device="cuda")
            T = ext.target_fs * 4
            X_sim = rng.standard_normal((n_trials, C, T)).astype(np.float32) * 10.0
            R_src = np.eye(C, dtype=np.float64) * 100.0
            sig = MODEL_SIGMA[model_name]

            # Warmup GPU
            _ = ext.extract(X_sim[:2], batch_size=1)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            # 1. Stage 1 S-CPDSA input alignment latency (CPU)
            t0 = time.perf_counter()
            X_al, _ = causal_input_stream(X_sim, R_src, mode="online_shrunk_fixed", sigma_m=sig, alpha_max=0.8, eta_min=0.02)
            ms_stage1 = (time.perf_counter() - t0) * 1000.0 / n_trials

            # 2. Single-trial FM forward pass latency (GPU, batch_size=1)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            Z = ext.extract(X_al, batch_size=1)
            torch.cuda.synchronize()
            ms_fm = (time.perf_counter() - t0) * 1000.0 / n_trials
            vram_mb = torch.cuda.max_memory_allocated() / 1e6

            # 3. Stage 2 B-SDSA latent standardization + dot-product linear readout (CPU)
            D = Z.shape[1]
            mu_src = np.zeros(D, dtype=np.float32)
            var_src = np.ones(D, dtype=np.float32)
            w_clf = rng.standard_normal(D).astype(np.float32)
            t0 = time.perf_counter()
            Z_al = causal_latent_stream(Z, mu_src, var_src, mode="bsdsa", m0=10.0, eta_min=0.02)
            _ = Z_al @ w_clf
            ms_stage2 = (time.perf_counter() - t0) * 1000.0 / n_trials

            total_ms = ms_stage1 + ms_fm + ms_stage2
            print(
                f"[{ds_lbl:13s}|{model_name:6s}] Stage1={ms_stage1:5.2f}ms | FM={ms_fm:6.2f}ms | "
                f"Stage2={ms_stage2:5.2f}ms | Total={total_ms:6.2f}ms/trial | VRAM={vram_mb:5.0f}MB",
                flush=True,
            )
            rows.append(dict(
                montage=ds_lbl, n_chans=C, model=model_name,
                ms_stage1=ms_stage1, ms_fm=ms_fm, ms_stage2=ms_stage2,
                ms_total=total_ms, vram_mb=vram_mb,
            ))
            ext.release()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)


def run_hyperparam_sensitivity(out_csv: Path) -> None:
    """Sensitivity of REVE-base S-CPDSA to (m0, eta_min) on 2a, 2b (5-session), and weibo (60ch)."""
    print("\n=== S-CPDSA HYPERPARAMETER SENSITIVITY (REVE-base on 2a, 2b, weibo) ===", flush=True)
    rows = []
    configs = [
        ("m0_sweep",  0.0,  0.02),
        ("m0_sweep",  2.0,  0.02),
        ("m0_sweep",  5.0,  0.02),
        ("m0_sweep", 10.0,  0.02),
        ("m0_sweep", 25.0,  0.02),
        ("m0_sweep", 50.0,  0.02),
        ("eta_sweep", 10.0, 0.00),
        ("eta_sweep", 10.0, 0.01),
        ("eta_sweep", 10.0, 0.02),
        ("eta_sweep", 10.0, 0.05),
        ("eta_sweep", 10.0, 0.10),
    ]

    for ds in ["2a", "2b", "weibo"]:
        data = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data["subject"]).tolist())
        X_by, y_by, sess_by = {}, {}, {}
        for s in subjects:
            m = data["subject"] == s
            xs, ys, ss = prepare_chronological_stream(ds, data["X"][m], data["y"][m], data["session"][m], s)
            X_by[s], y_by[s], sess_by[s] = xs, ys, ss

        ext = EEGFoundationExtractor("reve", data["ch_names"], device="cuda")
        Z_src_raw = {
            s: ext.extract(apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "shrunk_ea", alpha=0.8))
            for s in subjects
        }
        Z_src_al = {
            s: apply_latent_alignment(Z_src_raw[s], np.ones(len(y_by[s]), dtype=bool), mode="zscore")
            for s in subjects
        }

        zt_cache: dict[float, dict[int, np.ndarray]] = {}

        for sweep, m0, eta in configs:
            if eta not in zt_cache:
                zt_cache[eta] = {}
                for tgt in subjects:
                    R_dummy = np.eye(X_by[tgt].shape[1])
                    Xt_al, _ = causal_input_stream(X_by[tgt], R_dummy, mode="online_shrunk_fixed", sigma_m=1.0, alpha_max=0.8, eta_min=eta)
                    zt_cache[eta][tgt] = ext.extract(Xt_al)

            c10, c20, call, cs2 = [], [], [], []
            for tgt in subjects:
                src_list = [s for s in subjects if s != tgt]
                mu_src = np.mean([Z_src_raw[s].mean(axis=0) for s in src_list], axis=0)
                var_src = np.mean([Z_src_raw[s].var(axis=0) for s in src_list], axis=0)
                Zt_al = causal_latent_stream(zt_cache[eta][tgt], mu_src, var_src, mode="bsdsa", m0=m0, eta_min=eta)
                X_tr = np.concatenate([Z_src_al[s] for s in src_list], axis=0)
                y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
                preds, _ = fit_predict_ridge_gpu(X_tr, y_tr, Zt_al, reg_scale=1.0)
                corr = (preds == y_by[tgt]).astype(np.float32)
                c10.append(corr[:10].mean())
                c20.append(corr[:20].mean())
                call.append(corr.mean())
                s2 = float(corr[sess_by[tgt] >= 1].mean()) if (sess_by[tgt] >= 1).any() else np.nan
                if not np.isnan(s2):
                    cs2.append(s2)
                rows.append(dict(dataset=ds, sweep=sweep, m0=m0, eta_min=eta, subject=tgt, acc_1_10=float(corr[:10].mean()), acc_1_20=float(corr[:20].mean()), acc_all=float(corr.mean()), acc_sess2=s2))

            s2s = f" | Sess2+: {np.mean(cs2)*100:5.2f}%" if cs2 else ""
            print(f"[{ds:5s}|{sweep:9s}] m0={m0:4.1f} eta={eta:4.2f} -> t=1..10: {np.mean(c10)*100:5.2f}% | t=1..20: {np.mean(c20)*100:5.2f}% | All: {np.mean(call)*100:5.2f}%{s2s}", flush=True)

        zt_cache.clear()
        ext.release()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}", flush=True)


if __name__ == "__main__":
    benchmark_single_trial_latency(Path("eeg_fm_online/results/latency_bench.csv"))
    run_hyperparam_sensitivity(Path("eeg_fm_online/results/hyperparam_sensitivity.csv"))
