"""Round-2 Revision Experiments for Paper #2 (Online S-CPDSA-EMA).

Runs all four missing/repaired controls cleanly:
  1. Matched-scale Online-EA controls for EEGPT across ALL 6 benchmarks:
       - online_ea_unit   : src scale=1.0, tgt scale=1.0 (both unit scale)
       - online_ea_scaled : src scale=0.05, tgt scale=0.05 (both model scale)
     (Original src=0.05 / tgt=1.0 is preserved separately as online_ea_mismatch.)
     -> results/online_eegpt_matched_controls.csv
  2. True 8-30 Hz Online-TS-EA & Online-TS-Bayes on 2a_4class (using newly built
     data/cache/2a_4class.npz) -> results/online_tsea_2a_4class_mi.csv
  3. Decoupled 2x2 Input-Prior vs alpha(t)-Ramp ablation on 2a, 2b, weibo, stroke
     across all 3 FMs -> results/online_input_prior_decoupled.csv
  4. Realistic end-to-end single-trial streaming latency benchmark (real EEG trials,
     real trained Ridge weights, 20 warmup trials + 80 timed single-trial iterations,
     median & p95 end-to-end + per-stage) AND BF16 batch_size=1 vs batched numerical
     agreement audit -> results/latency_e2e_real.csv, results/bf16_batch_agreement.csv.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment
from eeg_fm_align.datasets import load_dataset
from eeg_fm_align.fast_probe import fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.run_benchmark import MODEL_SIGMA
from eeg_fm_online.run_online_bench import (
    causal_ts_stream_features,
    prepare_chronological_stream,
)
from eeg_fm_online.streaming_align import (
    _inv_sqrt_spd,
    causal_input_stream,
    causal_latent_stream,
    source_prior_cov,
)

OUT_DIR = REPO_ROOT / "eeg_fm_online" / "results"


def step1_eegpt_matched_controls() -> None:
    print("\n=== [1/4] EEGPT Matched-Scale Online-EA Controls Across All 6 Benchmarks ===", flush=True)
    datasets = ["2a", "2a_4class", "2b", "weibo", "cho", "stroke"]
    rows = []
    trial_rows = []
    out_csv = OUT_DIR / "online_eegpt_matched_controls.csv"

    for ds in datasets:
        t0 = time.time()
        data = load_dataset(ds, band="bb", target_fs=256)
        subjects = sorted(np.unique(data["subject"]).tolist())
        X_by, y_by, sess_by = {}, {}, {}
        for s in subjects:
            m = data["subject"] == s
            xs, ys, ss = prepare_chronological_stream(ds, data["X"][m], data["y"][m], data["session"][m], s)
            X_by[s], y_by[s], sess_by[s] = xs, ys, ss

        ext = EEGFoundationExtractor("eegpt", data["ch_names"], device="cuda")

        # Two matched scale settings:
        #   - online_ea_unit   : src=1.0, tgt=1.0
        #   - online_ea_scaled : src=0.05, tgt=0.05
        # Plus online_ea_mismatch (src=0.05, tgt=1.0) verified identically
        for mname, src_sig, tgt_mode, tgt_sig in [
            ("online_ea_unit",   1.0,  "online_ea",        1.0),
            ("online_ea_scaled", 0.05, "online_ea_scaled", 0.05),
        ]:
            Z_src = {}
            for s in subjects:
                Xs_al = apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "shrunk_ea", alpha=1.0) * src_sig
                Z_src[s] = ext.extract(Xs_al, pool="chan_mean")

            c10, c20, call, cs2 = [], [], [], []
            for tgt in subjects:
                src_list = [s for s in subjects if s != tgt]
                R_dummy = np.eye(X_by[tgt].shape[1], dtype=np.float64)
                Xt_al, kappas = causal_input_stream(
                    X_by[tgt], R_dummy, mode=tgt_mode, sigma_m=tgt_sig, eta_min=0.0
                )
                Zt = ext.extract(Xt_al, pool="chan_mean")
                X_tr = np.concatenate([Z_src[s] for s in src_list], axis=0)
                y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
                preds, _ = fit_predict_ridge_gpu(X_tr, y_tr, Zt, reg_scale=1.0)
                corr = (preds == y_by[tgt]).astype(np.float32)

                c10.append(corr[:10].mean())
                c20.append(corr[:20].mean())
                call.append(corr.mean())
                has_s2 = (sess_by[tgt] >= 1).any()
                s2_acc = float(corr[sess_by[tgt] >= 1].mean()) if has_s2 else np.nan
                if has_s2:
                    cs2.append(s2_acc)

                rows.append(
                    dict(
                        dataset=ds,
                        model="eegpt",
                        method=mname,
                        subject=tgt,
                        acc_1_10=float(corr[:10].mean()),
                        acc_1_20=float(corr[:20].mean()),
                        acc_1_40=float(corr[:40].mean()),
                        acc_all=float(corr.mean()),
                        acc_sess2=s2_acc,
                        kappa_1_10=float(np.nanmedian(kappas[:10])),
                        kappa_all=float(np.nanmedian(kappas)),
                    )
                )
                for ti, cv in enumerate(corr):
                    trial_rows.append(
                        dict(
                            dataset=ds,
                            model="eegpt",
                            method=mname,
                            subject=tgt,
                            trial=ti + 1,
                            sess=int(sess_by[tgt][ti]),
                            correct=int(cv),
                        )
                    )

            print(
                f"  [{ds:9s}|eegpt|{mname:16s}] t=1..10: {np.mean(c10)*100:5.2f}% | "
                f"All: {np.mean(call)*100:5.2f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )

        ext.release()
        pd.DataFrame(rows).to_csv(out_csv, index=False)

    pd.DataFrame(trial_rows).to_csv(OUT_DIR / "online_eegpt_matched_trials.csv.gz", index=False, compression="gzip")
    print(f"Saved {out_csv}", flush=True)


def step2_online_tsea_2a_4class_mi() -> None:
    print("\n=== [2/4] True 8-30 Hz Online-TS-EA & Online-TS-Bayes on 2a_4class ===", flush=True)
    data_mi = load_dataset("2a_4class", band="mi", target_fs=200)
    subjects = sorted(np.unique(data_mi["subject"]).tolist())
    Xmi_by, y_by, sess_by = {}, {}, {}
    for s in subjects:
        m = data_mi["subject"] == s
        xs, ys, ss = prepare_chronological_stream("2a_4class", data_mi["X"][m], data_mi["y"][m], data_mi["session"][m], s)
        Xmi_by[s], y_by[s], sess_by[s] = xs, ys, ss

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

    rows = []
    for ts_mode, ts_lbl, ts_eta in [("online_ea", "Online-TS-EA", 0.0), ("bsdsa", "Online-TS-Bayes", 0.02)]:
        c10, c20, call = [], [], []
        for tgt in subjects:
            src_list = [s for s in subjects if s != tgt]
            R_src = source_prior_cov([Xmi_by[s] for s in src_list])
            X_tr = np.concatenate([ts_src_feats[s] for s in src_list], axis=0)
            y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
            X_te = causal_ts_stream_features(Xmi_by[tgt], R_src, mode=ts_mode, n0=5.0, alpha_max=0.8, eta_min=ts_eta)
            preds, _ = fit_predict_ridge_gpu(X_tr, y_tr, X_te, reg_scale=0.5)
            corr = (preds == y_by[tgt]).astype(np.float32)
            c10.append(corr[:10].mean())
            c20.append(corr[:20].mean())
            call.append(corr.mean())
            rows.append(
                dict(
                    dataset="2a_4class",
                    model=ts_lbl,
                    method=ts_mode,
                    subject=tgt,
                    acc_1_10=float(corr[:10].mean()),
                    acc_1_20=float(corr[:20].mean()),
                    acc_1_40=float(corr[:40].mean()),
                    acc_all=float(corr.mean()),
                    acc_sess2=float(corr[sess_by[tgt] >= 1].mean()),
                    kappa_1_10=np.nan,
                    kappa_all=np.nan,
                )
            )
        print(
            f"  [2a_4class|{ts_lbl:15s} (8-30Hz)] t=1..10: {np.mean(c10)*100:5.2f}% | "
            f"All: {np.mean(call)*100:5.2f}%",
            flush=True,
        )

    df_new = pd.DataFrame(rows)
    df_new.to_csv(OUT_DIR / "online_tsea_2a_4class_mi.csv", index=False)
    print("Saved online_tsea_2a_4class_mi.csv", flush=True)


def _causal_input_custom(
    X_tgt: np.ndarray,
    R_src: np.ndarray,
    use_prior: bool,
    use_ramp: bool,
    sigma_m: float,
    n0: float = 5.0,
    alpha_max: float = 0.8,
    gamma: float = 1.0,
    eta_min: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    N, C, T = X_tgt.shape
    X64 = X_tgt.astype(np.float64)
    X64 = X64 - X64.mean(axis=-1, keepdims=True)
    covs = np.einsum("nct,ndt->ncd", X64, X64) / T
    out = np.empty((N, C, T), dtype=np.float32)
    kappas = np.empty(N, dtype=np.float64)
    R_hat = np.zeros((C, C), dtype=np.float64)
    tr_src = max(np.trace(R_src) / C, 1e-10)
    for idx in range(N):
        t = idx + 1
        Ct = covs[idx]
        eta = max(1.0 / t, eta_min) if eta_min > 0 else (1.0 / t)
        t_eff = min(float(t), 1.0 / eta_min) if eta_min > 0 else float(t)
        R_hat = Ct if t == 1 else ((1.0 - eta) * R_hat + eta * Ct)
        tr_t = max(np.trace(R_hat) / C, 1e-10)
        if use_prior:
            R_src_m = R_src * (tr_t / tr_src)
            R_base = (n0 * R_src_m + t_eff * R_hat) / (n0 + t_eff)
        else:
            R_base = R_hat
        alpha_t = (alpha_max * (t_eff / (t_eff + gamma * C))) if use_ramp else alpha_max
        D_b = np.diag(np.maximum(np.diag(R_base), 1e-8))
        R_use = (1.0 - alpha_t) * D_b + alpha_t * R_base + 1e-6 * tr_t * np.eye(C)
        W = _inv_sqrt_spd(R_use, eps=1e-8)
        out[idx] = (sigma_m * (W @ X64[idx])).astype(np.float32)
        w = np.linalg.eigvalsh(0.5 * (R_use + R_use.T))
        kappas[idx] = float(w.max() / max(w.min(), 1e-10))
    return out, kappas


def step3_decoupled_input_prior_ablation() -> None:
    print("\n=== [3/4] Decoupled 2x2 Input-Prior vs alpha(t)-Ramp Ablation ===", flush=True)
    # Run across 2a, 2b, weibo, stroke for all 3 FMs
    variants = [
        ("fixed_noprior", False, False),  # Proposed S-CPDSA-EMA
        ("ramp_noprior",  False, True),   # Only alpha(t) ramp
        ("fixed_inprior", True,  False),  # Only n0=5 input prior
        ("ramp_inprior",  True,  True),   # Both (= old bsdsa_ema)
    ]
    rows = []
    for ds in ["2a", "2b", "weibo", "stroke"]:
        data200 = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data200["subject"]).tolist())
        X200_by, y_by, sess_by = {}, {}, {}
        for s in subjects:
            m = data200["subject"] == s
            xs, ys, ss = prepare_chronological_stream(ds, data200["X"][m], data200["y"][m], data200["session"][m], s)
            X200_by[s], y_by[s], sess_by[s] = xs, ys, ss

        for mname in ["labram", "eegpt", "reve"]:
            ext = EEGFoundationExtractor(mname, data200["ch_names"], device="cuda")
            sig = MODEL_SIGMA[mname]
            if ext.target_fs == 200:
                X_by = X200_by
            else:
                dfs = load_dataset(ds, band="bb", target_fs=ext.target_fs)
                X_by = {}
                for s in subjects:
                    m = dfs["subject"] == s
                    xs, _, _ = prepare_chronological_stream(ds, dfs["X"][m], dfs["y"][m], dfs["session"][m], s)
                    X_by[s] = xs

            Z_src_raw = {
                s: ext.extract(apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "shrunk_ea", alpha=0.8) * sig, pool="chan_mean")
                for s in subjects
            }
            Z_src_al = {
                s: apply_latent_alignment(Z_src_raw[s], np.ones(len(y_by[s]), dtype=bool), mode="zscore")
                for s in subjects
            }

            for vname, use_p, use_r in variants:
                c10, call = [], []
                for tgt in subjects:
                    src_list = [s for s in subjects if s != tgt]
                    R_src = source_prior_cov([X_by[s] for s in src_list])
                    mu_src = np.mean([Z_src_raw[s].mean(axis=0) for s in src_list], axis=0)
                    var_src = np.mean([Z_src_raw[s].var(axis=0) for s in src_list], axis=0)
                    Xt_al, kappas = _causal_input_custom(X_by[tgt], R_src, use_prior=use_p, use_ramp=use_r, sigma_m=sig)
                    Zt_raw = ext.extract(Xt_al, pool="chan_mean")
                    Zt_al = causal_latent_stream(Zt_raw, mu_src, var_src, mode="bsdsa", m0=10.0, eta_min=0.02)
                    X_tr = np.concatenate([Z_src_al[s] for s in src_list], axis=0)
                    y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
                    preds, _ = fit_predict_ridge_gpu(X_tr, y_tr, Zt_al, reg_scale=1.0)
                    corr = (preds == y_by[tgt]).astype(np.float32)
                    c10.append(corr[:10].mean())
                    call.append(corr.mean())
                    rows.append(
                        dict(
                            dataset=ds,
                            model=mname,
                            variant=vname,
                            use_inprior=int(use_p),
                            use_ramp=int(use_r),
                            subject=tgt,
                            acc_1_10=float(corr[:10].mean()),
                            acc_1_20=float(corr[:20].mean()),
                            acc_all=float(corr.mean()),
                            kappa_1_10=float(np.nanmedian(kappas[:10])),
                        )
                    )
                print(
                    f"  [2x2|{ds:6s}|{mname:6s}|{vname:13s}] t=1..10={np.mean(c10)*100:5.2f}% | All={np.mean(call)*100:5.2f}%",
                    flush=True,
                )
            ext.release()

    pd.DataFrame(rows).to_csv(OUT_DIR / "online_input_prior_decoupled.csv", index=False)
    print("Saved online_input_prior_decoupled.csv", flush=True)


def _fit_ridge_weights_cpu(X_tr: np.ndarray, y_tr: np.ndarray, reg_scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact closed-form Ridge weights W (D, K) and bias b (K,) matching fit_predict_ridge_gpu."""
    X = torch.from_numpy(X_tr.astype(np.float32)).cuda()
    n, d = X.shape
    classes = np.unique(y_tr)
    K = len(classes)
    Y = torch.zeros((n, K), dtype=torch.float32, device="cuda")
    for ci, c in enumerate(classes):
        Y[torch.from_numpy((y_tr == c)).cuda(), ci] = 1.0
    mu = X.mean(dim=0, keepdim=True)
    Xc = X - mu
    lam = float(reg_scale) * float(d)
    if n <= d:
        G = Xc @ Xc.T + lam * torch.eye(n, device="cuda")
        A = torch.linalg.solve(G, Y)
        W = Xc.T @ A
    else:
        H = Xc.T @ Xc + lam * torch.eye(d, device="cuda")
        W = torch.linalg.solve(H, Xc.T @ Y)
    b = Y.mean(dim=0) - (mu @ W).squeeze(0)
    return W.cpu().numpy().astype(np.float32), b.cpu().numpy().astype(np.float32)


def step4_real_e2e_latency_and_bf16_audit() -> None:
    print("\n=== [4/4] Real End-to-End Single-Trial Latency (20 Warmup + 80 Timed) & BF16 Batch Audit ===", flush=True)
    montages = [
        ("2b (3ch)", "2b"),
        ("2a (22ch)", "2a"),
        ("Stroke (29ch)", "stroke"),
        ("Weibo (60ch)", "weibo"),
    ]
    lat_rows = []
    bf16_rows = []

    for lbl, ds in montages:
        data200 = load_dataset(ds, band="bb", target_fs=200)
        subjects = sorted(np.unique(data200["subject"]).tolist())
        C = len(data200["ch_names"])

        for mname in ["labram", "eegpt", "reve"]:
            ext = EEGFoundationExtractor(mname, data200["ch_names"], device="cuda")
            sig = MODEL_SIGMA[mname]
            d_use = data200 if ext.target_fs == 200 else load_dataset(ds, band="bb", target_fs=ext.target_fs)

            # Use real subject 0 stream (repeated if < 100 trials, e.g. stroke has 40 trials)
            s_tgt = subjects[0]
            m0 = d_use["subject"] == s_tgt
            X_real = d_use["X"][m0]
            if len(X_real) < 100:
                reps = int(np.ceil(100 / len(X_real)))
                X_real = np.tile(X_real, (reps, 1, 1))[:100]
            else:
                X_real = X_real[:100]

            # Fit REAL Ridge weights & source latent prior from 2 source subjects (fast & exact D)
            src_subs = subjects[1: min(len(subjects), 4)]
            Z_src_raw_list, Z_src_al_list, y_src_list = [], [], []
            for s in src_subs:
                ms = d_use["subject"] == s
                Xs_al = apply_input_alignment(d_use["X"][ms], np.ones(ms.sum(), dtype=bool), "shrunk_ea", alpha=0.8) * sig
                Zs = ext.extract(Xs_al, pool="chan_mean")
                Z_src_raw_list.append(Zs)
                Z_src_al_list.append(apply_latent_alignment(Zs, np.ones(len(Zs), dtype=bool), "zscore"))
                y_src_list.append(d_use["y"][ms])
            mu_src = np.mean([z.mean(axis=0) for z in Z_src_raw_list], axis=0).astype(np.float64)
            var_src = np.maximum(np.mean([z.var(axis=0) for z in Z_src_raw_list], axis=0).astype(np.float64), 1e-6)
            W_clf, b_clf = _fit_ridge_weights_cpu(
                np.concatenate(Z_src_al_list, axis=0),
                np.concatenate(y_src_list, axis=0),
                reg_scale=1.0,
            )

            # Real stateful single-trial loop: 20 warmup trials + 80 timed trials
            n_warm, n_timed = 20, 80
            eta_min, alpha_max, m0_val = 0.02, 0.8, 10.0
            R_hat = np.zeros((C, C), dtype=np.float64)
            D = len(mu_src)
            run_mu = np.zeros(D, dtype=np.float64)
            run_sq = np.zeros(D, dtype=np.float64)

            t_s1, t_fm, t_s2, t_e2e = [], [], [], []
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            for idx in range(n_warm + n_timed):
                t = idx + 1
                x_raw = X_real[idx]  # (C, L) real EEG trial

                if idx == n_warm:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()

                t_start = time.perf_counter()

                # Stage 1: single-trial causal covariance + shrunk whitening
                x64 = x_raw.astype(np.float64)
                x64 = x64 - x64.mean(axis=-1, keepdims=True)
                Ct = (x64 @ x64.T) / x64.shape[-1]
                eta = max(1.0 / t, eta_min)
                t_eff = min(float(t), 1.0 / eta_min)
                R_hat = Ct if t == 1 else ((1.0 - eta) * R_hat + eta * Ct)
                tr_t = max(np.trace(R_hat) / C, 1e-10)
                D_t = np.diag(np.maximum(np.diag(R_hat), 1e-8))
                R_use = (1.0 - alpha_max) * D_t + alpha_max * R_hat + 1e-6 * tr_t * np.eye(C)
                W_inv = _inv_sqrt_spd(R_use, eps=1e-8)
                x_al = (sig * (W_inv @ x64)).astype(np.float32)[None, :, :]
                t_after_s1 = time.perf_counter()

                # FM single-trial forward pass (batch_size=1)
                torch.cuda.synchronize()
                t_fm0 = time.perf_counter()
                z_t = ext.extract(x_al, batch_size=1, pool="chan_mean")[0].astype(np.float64)
                torch.cuda.synchronize()
                t_after_fm = time.perf_counter()

                # Stage 2: causal B-LSS + real Ridge linear readout
                if t == 1:
                    run_mu = z_t.copy()
                    run_sq = z_t * z_t
                else:
                    run_mu = (1.0 - eta) * run_mu + eta * z_t
                    run_sq = (1.0 - eta) * run_sq + eta * (z_t * z_t)
                run_var = np.maximum(run_sq - run_mu * run_mu, 0.0)
                w_tot = m0_val + t_eff
                mu_b = (m0_val * mu_src + t_eff * run_mu) / w_tot
                var_b = (
                    m0_val * (var_src + (mu_src - mu_b) ** 2)
                    + t_eff * (run_var + (run_mu - mu_b) ** 2)
                ) / w_tot
                sd_b = np.sqrt(np.maximum(var_b, 1e-6)) + 1e-6
                z_al = ((z_t - mu_b) / sd_b).astype(np.float32)
                logits = z_al @ W_clf + b_clf
                _ = int(np.argmax(logits))
                t_end = time.perf_counter()

                if idx >= n_warm:
                    t_s1.append((t_after_s1 - t_start) * 1000.0)
                    t_fm.append((t_after_fm - t_fm0) * 1000.0)
                    t_s2.append((t_end - t_after_fm) * 1000.0)
                    t_e2e.append((t_end - t_start) * 1000.0)

            vram_mb = torch.cuda.max_memory_allocated() / 1e6
            lat_rows.append(
                dict(
                    montage=lbl,
                    n_chans=C,
                    model=mname,
                    s1_med_ms=float(np.median(t_s1)),
                    s1_p95_ms=float(np.percentile(t_s1, 95)),
                    fm_med_ms=float(np.median(t_fm)),
                    fm_p95_ms=float(np.percentile(t_fm, 95)),
                    s2_med_ms=float(np.median(t_s2)),
                    s2_p95_ms=float(np.percentile(t_s2, 95)),
                    e2e_mean_ms=float(np.mean(t_e2e)),
                    e2e_med_ms=float(np.median(t_e2e)),
                    e2e_p95_ms=float(np.percentile(t_e2e, 95)),
                    vram_mb=vram_mb,
                )
            )
            print(
                f"  [E2E|{lbl:13s}|{mname:6s}] S1={np.median(t_s1):4.2f}ms | FM={np.median(t_fm):5.2f}ms | "
                f"S2={np.median(t_s2):4.2f}ms | E2E med={np.median(t_e2e):5.2f}ms (p95={np.percentile(t_e2e, 95):5.2f}ms) | VRAM={vram_mb:5.0f}MB",
                flush=True,
            )

            # BF16 batch_size=1 vs batched numerical agreement check on 2a (first 144 trials of subject 1)
            if ds == "2a":
                X_chk = d_use["X"][m0][:144]
                X_chk_al, _ = causal_input_stream(X_chk, np.eye(C), mode="online_shrunk_fixed", sigma_m=sig, alpha_max=0.8, eta_min=0.02)
                Z_b1 = ext.extract(X_chk_al, batch_size=1, pool="chan_mean")
                Z_b32 = ext.extract(X_chk_al, batch_size=32, pool="chan_mean")
                diff = np.abs(Z_b1 - Z_b32)
                Z_b1_lss = causal_latent_stream(Z_b1, mu_src, var_src, mode="bsdsa", m0=10.0, eta_min=0.02)
                Z_b32_lss = causal_latent_stream(Z_b32, mu_src, var_src, mode="bsdsa", m0=10.0, eta_min=0.02)
                p1 = np.argmax(Z_b1_lss @ W_clf + b_clf, axis=-1)
                p32 = np.argmax(Z_b32_lss @ W_clf + b_clf, axis=-1)
                agree = float((p1 == p32).mean()) * 100.0
                bf16_rows.append(
                    dict(
                        dataset="2a",
                        model=mname,
                        n_trials=len(X_chk),
                        max_abs_diff=float(diff.max()),
                        mean_abs_diff=float(diff.mean()),
                        pred_agree_pct=agree,
                    )
                )
                print(
                    f"  [BF16-Audit|2a|{mname:6s}] max|dz|={diff.max():.2e}, mean|dz|={diff.mean():.2e}, pred_agree={agree:.2f}%",
                    flush=True,
                )

            ext.release()

    pd.DataFrame(lat_rows).to_csv(OUT_DIR / "latency_e2e_real.csv", index=False)
    pd.DataFrame(bf16_rows).to_csv(OUT_DIR / "bf16_batch_agreement.csv", index=False)
    print("Saved latency_e2e_real.csv & bf16_batch_agreement.csv", flush=True)


if __name__ == "__main__":
    step2_online_tsea_2a_4class_mi()
    step4_real_e2e_latency_and_bf16_audit()
    step1_eegpt_matched_controls()
    step3_decoupled_input_prior_ablation()
    print("\nALL PAPER 2 REVISION-2 EXPERIMENTS COMPLETE!", flush=True)
