"""Run refined S-CPDSA (Trial-1 Self-Shrunk Input Alignment + Bayesian EMA Latent Standardization)
across all 5 already-benchmarked cohorts (appending cleanly to existing CSVs), plus FULL online
streaming benchmark on 47-subject Cho2017, plus single-trial latency & sensitivity benchmarks.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_fm_align.alignment import apply_input_alignment, apply_latent_alignment
from eeg_fm_align.datasets import load_dataset
from eeg_fm_align.fast_probe import fit_predict_ridge_gpu
from eeg_fm_align.fm_wrappers import EEGFoundationExtractor
from eeg_fm_align.run_benchmark import MODEL_SIGMA
from eeg_fm_online.run_online_bench import (
    STREAM_METHODS,
    prepare_chronological_stream,
    run_online_benchmark,
)
from eeg_fm_online.streaming_align import (
    causal_input_stream,
    causal_latent_stream,
    source_prior_cov,
)

NEW_METHODS = [
    # (method_name, in_mode, lat_mode, src_alpha, src_lat_mode, eta_min)
    ("scpdsa_cum", "online_shrunk_fixed", "bsdsa", 0.8, "zscore", 0.0),
    ("scpdsa_ema", "online_shrunk_fixed", "bsdsa", 0.8, "zscore", 0.02),
    ("scpdsa_nolat", "online_shrunk_fixed", "none", 0.8, "none", 0.02),
]


def append_scpdsa(dataset_name: str, models: list[str], out_dir: Path, m0: float = 10.0) -> None:
    print(f"\n=== APPEND S-CPDSA: {dataset_name} ===", flush=True)
    data200 = load_dataset(dataset_name, band="bb", target_fs=200)
    subjects = sorted(np.unique(data200["subject"]).tolist())
    X200_by, y_by, sess_by = {}, {}, {}
    for s in subjects:
        m = data200["subject"] == s
        xs, ys, ss = prepare_chronological_stream(dataset_name, data200["X"][m], data200["y"][m], data200["session"][m], s)
        X200_by[s], y_by[s], sess_by[s] = xs, ys, ss

    sum_path = out_dir / f"online_summary_{dataset_name}.csv"
    tri_path = out_dir / f"online_trials_{dataset_name}.csv.gz"
    df_sum_old = pd.read_csv(sum_path) if sum_path.exists() else pd.DataFrame()
    df_tri_old = pd.read_csv(tri_path) if tri_path.exists() else pd.DataFrame()

    # Drop any old rows of NEW_METHODS if re-running
    new_names = {x[0] for x in NEW_METHODS}
    if len(df_sum_old):
        df_sum_old = df_sum_old[~df_sum_old["method"].isin(new_names)]
    if len(df_tri_old):
        df_tri_old = df_tri_old[~df_tri_old["method"].isin(new_names)]

    sum_rows, tri_rows = [], []

    for model_name in models:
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

        # Source embeddings at alpha=0.8 (or 0.0 for stroke where total trials = 40 -> test both 0.8 and 0.0? Keep unified fixed alpha=0.8 for healthy and 0.0 for stroke OR test unified alpha=0.8!)
        # Note: in streaming, the user doesn't know total session length T in advance -> use unified fixed alpha=0.8 everywhere for pure zero-knowledge streaming!
        Z_src_raw = {
            s: ext.extract(apply_input_alignment(X_by[s], np.ones(len(y_by[s]), dtype=bool), "shrunk_ea", alpha=0.8) * sigma_m)
            for s in subjects
        }

        # Cache target embeddings keyed by eta_min so scpdsa_ema and scpdsa_nolat share GPU forward pass
        zt_cache = {}
        k_cache = {}

        for mname, in_mode, lat_mode, src_alpha, src_lat_mode, eta_min in NEW_METHODS:
            Z_src_al = {
                s: apply_latent_alignment(Z_src_raw[s], np.ones(len(y_by[s]), dtype=bool), mode=src_lat_mode)
                for s in subjects
            }
            if eta_min not in zt_cache:
                zt_cache[eta_min] = {}
                k_cache[eta_min] = {}
                for tgt in subjects:
                    R_dummy = np.eye(X_by[tgt].shape[1])
                    Xt_al, kappas = causal_input_stream(
                        X_by[tgt], R_dummy, mode=in_mode, sigma_m=sigma_m,
                        alpha_max=0.8, eta_min=eta_min,
                    )
                    zt_cache[eta_min][tgt] = ext.extract(Xt_al)
                    k_cache[eta_min][tgt] = kappas

            c10, c20, call, cs2, k10s = [], [], [], [], []
            for tgt in subjects:
                src_list = [s for s in subjects if s != tgt]
                mu_src = np.mean([Z_src_raw[s].mean(axis=0) for s in src_list], axis=0)
                var_src = np.mean([Z_src_raw[s].var(axis=0) for s in src_list], axis=0)
                Zt_al = causal_latent_stream(zt_cache[eta_min][tgt], mu_src, var_src, mode=lat_mode, m0=m0, eta_min=eta_min)
                X_tr = np.concatenate([Z_src_al[s] for s in src_list], axis=0)
                y_tr = np.concatenate([y_by[s] for s in src_list], axis=0)
                preds, _ = fit_predict_ridge_gpu(X_tr, y_tr, Zt_al, reg_scale=1.0)
                corr = (preds == y_by[tgt]).astype(np.float32)
                kappas = k_cache[eta_min][tgt]

                c10.append(corr[:10].mean())
                c20.append(corr[:20].mean())
                call.append(corr.mean())
                k10s.append(float(np.nanmedian(kappas[:10])))
                has_s2 = (sess_by[tgt] >= 1).any()
                s2_acc = float(corr[sess_by[tgt] >= 1].mean()) if has_s2 else np.nan
                if has_s2:
                    cs2.append(s2_acc)

                sum_rows.append(dict(
                    dataset=dataset_name, model=model_name, method=mname, subject=tgt,
                    acc_1_10=float(corr[:10].mean()), acc_1_20=float(corr[:20].mean()),
                    acc_1_40=float(corr[:40].mean()), acc_all=float(corr.mean()),
                    acc_sess2=s2_acc,
                    kappa_1_10=float(np.nanmedian(kappas[:10])),
                    kappa_all=float(np.nanmedian(kappas)),
                ))
                for ti, cv in enumerate(corr):
                    tri_rows.append(dict(
                        dataset=dataset_name, model=model_name, method=mname,
                        subject=tgt, trial=ti + 1, sess=int(sess_by[tgt][ti]), correct=int(cv),
                    ))

            s2_str = f" | Sess2+: {np.mean(cs2)*100:5.2f}%" if cs2 else ""
            print(f"[{model_name:7s}|{mname:12s}] t=1..10: {np.mean(c10)*100:5.2f}% | t=1..20: {np.mean(c20)*100:5.2f}% | All: {np.mean(call)*100:5.2f}%{s2_str} | k10={np.nanmedian(k10s):6.1f}", flush=True)

        ext.release()

    pd.concat([df_sum_old, pd.DataFrame(sum_rows)], ignore_index=True).to_csv(sum_path, index=False)
    pd.concat([df_tri_old, pd.DataFrame(tri_rows)], ignore_index=True).to_csv(tri_path, index=False, compression="gzip")
    print(f"Updated {sum_path}", flush=True)


if __name__ == "__main__":
    out_dir = Path("eeg_fm_online/results")
    models = ["labram", "eegpt", "reve"]
    # 1. Append S-CPDSA to the 5 already-completed datasets
    for ds in ["2a", "2a_4class", "weibo", "2b", "stroke"]:
        append_scpdsa(ds, models, out_dir)
    # 2. Run FULL online benchmark on 47-subject Cho2017 (all baseline methods + S-CPDSA)
    run_online_benchmark("cho", models, out_dir)
    append_scpdsa("cho", models, out_dir)
