"""Generate all 5 publication-quality vector PDF figures & complete N=122 statistical report
for Paper #2 (Round-2 Revision): Optimization-Free Trial-Level Causal Dual-Space Alignment (S-CPDSA-EMA).

Key Round-2 scientific repairs:
  1. Matched-scale EEGPT Online-EA controls across all 6 benchmarks:
       - online_ea_unit   : src=1.0, tgt=1.0 (both unit scale)
       - online_ea_scaled : src=sigma_m, tgt=sigma_m (both model scale)
       - online_ea_mismatch (original src=0.05, tgt=1.0) separated explicitly as a mismatch stress test.
  2. True 8-30 Hz Online-TS-EA on 2a_4class (eliminating broadband fallback).
  3. Subject-level aggregated tests (true N=9 on 2b; true N=122 pooled across 3-FM subject means)
     eliminating subject x model pseudo-replication.
  4. Real end-to-end single-trial latency (real EEG, real Ridge weights, 20 warmup + 80 timed, median & p95)
     and BF16 batch_size=1 vs batched agreement audit.
  5. Decoupled 2x2 Input-Prior vs alpha(t)-Ramp ablation summary.
  6. Consistent percentage-point (pp) difference units and "Offline Full-Pool Ref." terminology.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

RES_DIR = Path("eeg_fm_online/results")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 220,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

MODEL_LABELS = {
    "labram": "LaBraM (5.8M)",
    "eegpt": "EEGPT (25.3M)",
    "reve": "REVE-base (69.4M)",
}


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    rm = 0.0
    for r, i in enumerate(order):
        rm = max(rm, min(1.0, pvals[i] * (m - r)))
        adj[i] = rm
    return adj.tolist()


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 5000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    m = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(lo), float(hi)


def fmt_p_tex(p: float) -> str:
    if p < 1e-3:
        s = f"{p:.2e}"
        mant, exp = s.split("e")
        return f"${mant}\\times 10^{{{int(exp)}}}$"
    return f"${p:.3f}$"


def load_all_summary() -> pd.DataFrame:
    dfs = []
    for ds in ["2a", "2a_4class", "2b", "weibo", "cho", "stroke"]:
        p = RES_DIR / f"online_summary_{ds}.csv"
        if p.exists():
            dfs.append(pd.read_csv(p))
    df = pd.concat(dfs, ignore_index=True)

    # 1. Replace 2a_4class broadband-fallback Online-TS-EA / Online-TS-Bayes with true 8-30 Hz MI-band
    p_ts4 = RES_DIR / "online_tsea_2a_4class_mi.csv"
    if p_ts4.exists():
        ts4 = pd.read_csv(p_ts4)
        mask_old = (df.dataset == "2a_4class") & (df.model.isin(["Online-TS-EA", "Online-TS-Bayes"]))
        df = pd.concat([df[~mask_old], ts4], ignore_index=True)

    # 2. Relabel original eegpt online_ea (src=0.05, tgt=1.0) explicitly as online_ea_mismatch
    #    and construct matched online_ea_unit (1.0/1.0) and online_ea_scaled (sigma_m/sigma_m) for all 3 FMs
    mask_eegpt_old = (df.model == "eegpt") & (df.method == "online_ea")
    df.loc[mask_eegpt_old, "method"] = "online_ea_mismatch"

    # For labram & reve (sigma_m = 1.0), online_ea_unit == online_ea_scaled == online_ea
    extra_rows = []
    for m in ["labram", "reve"]:
        base_ea = df[(df.model == m) & (df.method == "online_ea")].copy()
        for new_m in ["online_ea_unit", "online_ea_scaled"]:
            c = base_ea.copy()
            c["method"] = new_m
            extra_rows.append(c)

    p_em = RES_DIR / "online_eegpt_matched_controls.csv"
    if p_em.exists():
        extra_rows.append(pd.read_csv(p_em))

    if extra_rows:
        df = pd.concat([df] + extra_rows, ignore_index=True)

    return df


def plot_fig1_cold_start_curves(df: pd.DataFrame) -> None:
    """Fig 1: Trial-by-trial cumulative online accuracy curves A(t) from t=1..T."""
    n_cho = int(df[df.dataset == "cho"]["subject"].nunique())
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    specs = [
        ("2a_4class", "reve", "(a) BCI IV 2a 4-Class (REVE-base)\n2 Days / 576 Chronological Trials", 576, [288]),
        ("cho",       "reve", f"(b) Cho2017 (REVE-base, N={n_cho})\n200 Interleaved Replay Trials / Subj", 200, []),
        ("2b",        "reve", "(c) BCI IV 2b (REVE-base, 5 Days)\nMulti-Session Chronological Stream", 680, [120, 240, 400, 560]),
    ]
    methods = [
        ("native",         r"Uniform $\mu$V/100 (static)", "#888888", ":"),
        ("online_ea",      "Online-EA (unit, 1.0/1.0)",    "#d55e00", "-."),
        ("scpdsa_nolat",   "S-CPDSA (no PA-LSS)",          "#56b4e9", "--"),
        ("scpdsa_ema",     "S-CPDSA-EMA (ours)",           "#0072b2", "-"),
        ("offline_oracle", "Offline Full-Pool Ref.",       "#009e73", "--"),
    ]
    for ax, (ds, model, title, max_t, vlines) in zip(axes, specs):
        df_t = pd.read_csv(RES_DIR / f"online_trials_{ds}.csv.gz")
        sub = df_t[(df_t.model == model) & (df_t.trial <= max_t)]
        for mkey, lbl, col, sty in methods:
            sm = sub[sub.method == mkey]
            piv = sm.pivot_table(index="subject", columns="trial", values="correct")
            cum = piv.cumsum(axis=1).div(np.arange(1, piv.shape[1] + 1), axis=1) * 100.0
            mean_curve = cum.mean(axis=0)
            lw = 2.2 if mkey == "scpdsa_ema" else 1.5
            ax.plot(mean_curve.index, mean_curve.values, sty, color=col, linewidth=lw, label=lbl)
        for vl in vlines:
            ax.axvline(vl, color="#444444", linestyle=":", linewidth=0.9, alpha=0.55)
        ax.set_title(title)
        ax.set_xlabel("Trial Index $t$ (Trial-Level Causal Replay)")
        ax.set_xlim(1, max_t)
    axes[0].set_ylabel("Cumulative Online Accuracy $A(t)$ (%)")
    axes[0].set_ylim(42, 70)
    axes[1].set_ylim(60, 73)
    axes[2].set_ylim(54, 77)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=5, frameon=False)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_cold_start_curves.{ext}")
    plt.close(fig)


def plot_fig2_online_benchmark(df: pd.DataFrame) -> None:
    """Fig 2: Full 6-benchmark online streaming accuracy comparison with matched-scale Online-EA controls."""
    n_cho = int(df[df.dataset == "cho"]["subject"].nunique())
    benchmarks = [
        ("2a",        "BCI IV 2a\n(2-cl, 22ch, n=9)"),
        ("2a_4class", "BCI IV 2a\n(4-cl, 22ch, n=9)"),
        ("2b",        "BCI IV 2b\n(5-day, 3ch, n=9)"),
        ("weibo",     "Weibo2014\n(60ch, n=10)"),
        ("cho",       f"Cho2017\n(21ch, n={n_cho})"),
        ("stroke",    "Acute Stroke\n(29ch, n=47)"),
    ]
    models = ["labram", "eegpt", "reve"]
    mlbls = ["LaBraM", "EEGPT", "REVE-base"]
    fig, axes = plt.subplots(2, 3, figsize=(13.4, 6.5))
    axes = axes.flatten()
    x = np.arange(len(models))
    w = 0.16

    for idx, (ds, title) in enumerate(benchmarks):
        ax = axes[idx]
        sub = df[df.dataset == ds]
        v_nat, v_unit, v_scal, v_our, v_off = [], [], [], [], []
        for m in models:
            sm = sub[sub.model == m]
            v_nat.append(sm[sm.method == "native"]["acc_all"].mean() * 100)
            v_unit.append(sm[sm.method == "online_ea_unit"]["acc_all"].mean() * 100)
            v_scal.append(sm[sm.method == "online_ea_scaled"]["acc_all"].mean() * 100)
            v_our.append(sm[sm.method == "scpdsa_ema"]["acc_all"].mean() * 100)
            v_off.append(sm[sm.method == "offline_oracle"]["acc_all"].mean() * 100)

        ax.bar(x - 2 * w, v_nat,  width=w, color="#888888", label=r"Uniform $\mu$V/100 (static)")
        ax.bar(x - 1 * w, v_unit, width=w, color="#d55e00", label="Online-EA (unit 1.0/1.0)")
        ax.bar(x + 0 * w, v_scal, width=w, color="#e69f00", label=r"Online-EA (matched $\sigma_m/\sigma_m$)")
        ax.bar(x + 1 * w, v_our,  width=w, color="#0072b2", label="S-CPDSA-EMA (ours, causal)")
        ax.bar(x + 2 * w, v_off,  width=w, color="#009e73", alpha=0.75, label="Offline Full-Pool Ref.")

        ts_val = sub[sub.model == "Online-TS-EA"]["acc_all"].mean() * 100
        ax.axhline(ts_val, color="#333333", linestyle="--", linewidth=1.3, label="Online-TS-EA (8–30 Hz)")

        for i, val in enumerate(v_our):
            ax.text(x[i] + 1 * w, val + 0.6, f"{val:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#004c7a")

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(mlbls)
        if idx % 3 == 0:
            ax.set_ylabel("Full-Stream Online Accuracy (%)")
        if ds == "2a_4class":
            ax.set_ylim(22, 64)
        elif ds == "stroke":
            ax.set_ylim(47, 60)
        else:
            ax.set_ylim(47, 82)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, frameon=False)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_online_benchmark.{ext}")
    plt.close(fig)


def plot_fig3_online_forest(df: pd.DataFrame) -> None:
    """Fig 3: Pooled subject-level paired gains across N=122 subjects against matched controls & Offline Ref."""
    binary_ds = ["2a", "2b", "weibo", "cho", "stroke"]
    models = ["reve", "eegpt", "labram"]
    contrasts = [
        ("native",           r"vs. Uniform $\mu$V/100 (static)",       "#0072b2", "o"),
        ("online_ea_unit",   "vs. Online-EA (unit 1.0/1.0)",          "#d55e00", "s"),
        ("online_ea_scaled", r"vs. Online-EA (matched $\sigma_m$)",   "#e69f00", "^"),
        ("offline_oracle",   "vs. Offline Full-Pool Ref.",            "#009e73", "D"),
    ]

    fig, ax = plt.subplots(figsize=(9.4, 4.5))
    y_pos = np.arange(len(models))[::-1]
    offsets = [0.27, 0.09, -0.09, -0.27]

    for c_idx, (base_m, lbl, col, mk) in enumerate(contrasts):
        pvals, stats = [], []
        for m in models:
            diffs = []
            for ds in binary_ds:
                sub = df[(df.dataset == ds) & (df.model == m)]
                a = sub[sub.method == "scpdsa_ema"].set_index("subject")["acc_all"]
                b = sub[sub.method == base_m].set_index("subject")["acc_all"]
                idx = a.index.intersection(b.index)
                diffs.append((a.loc[idx] - b.loc[idx]).values * 100)
            d = np.concatenate(diffs)
            _, p = wilcoxon(d)
            lo, hi = bootstrap_ci(d)
            pvals.append(float(p))
            stats.append((float(d.mean()), lo, hi))
        padj = holm_adjust(pvals)
        for m_idx, ((md, lo, hi), pa) in enumerate(zip(stats, padj)):
            yp = y_pos[m_idx] + offsets[c_idx]
            ax.errorbar(
                md, yp, xerr=[[md - lo], [hi - md]],
                fmt=mk, color=col, capsize=3.5, markersize=5.6, linewidth=1.6,
                label=lbl if m_idx == 0 else None,
            )
            star = "***" if pa < 0.001 else ("**" if pa < 0.01 else ("*" if pa < 0.05 else "n.s."))
            tx = hi + 0.30 if md >= 0 else lo - 0.30
            ha = "left" if md >= 0 else "right"
            ax.text(tx, yp, f"{md:+.2f} pp ({star})", va="center", ha=ha, fontsize=7.6, color=col)

    n_tot = sum(int(df[df.dataset == ds]["subject"].nunique()) for ds in binary_ds)
    ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([MODEL_LABELS[m] for m in models], fontweight="bold")
    ax.set_xlabel(f"Paired Full-Stream Accuracy Difference across N = {n_tot} Unique Subjects (pp, 95% CI)")
    ax.set_title(f"Pooled Subject-Level Online Streaming Gains vs. Matched Controls & Offline Ref. (N = {n_tot})")
    ax.set_xlim(-4.8, 17.0)
    ax.legend(loc="lower right", frameon=True, framealpha=0.93)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_online_forest_stats.{ext}")
    plt.close(fig)


def plot_fig4_kappa_and_multiday(df: pd.DataFrame) -> None:
    """Fig 4: (a) Cold-start condition number kappa(1..10); (b) Multi-session 2b session-by-session tracking."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 3.85))

    ds_list = ["2b", "2a", "cho", "stroke", "weibo"]
    ds_lbls = ["2b\n(3ch)", "2a\n(22ch)", "Cho\n(21ch)", "Stroke\n(29ch)", "Weibo\n(60ch)"]
    k_oea, k_our = [], []
    for ds in ds_list:
        sub = df[(df.dataset == ds) & (df.model == "reve")]
        k_oea.append(sub[sub.method == "online_ea_unit"]["kappa_1_10"].median())
        k_our.append(sub[sub.method == "scpdsa_ema"]["kappa_1_10"].median())
    x = np.arange(len(ds_list))
    w = 0.35
    ax1.bar(x - w / 2, k_oea, width=w, color="#d55e00", label="Online-EA (unregularized)")
    ax1.bar(x + w / 2, k_our, width=w, color="#0072b2", label="S-CPDSA-EMA (ours)")
    ax1.set_yscale("log")
    for i in range(len(ds_list)):
        ax1.text(x[i] - w / 2, k_oea[i] * 1.15, f"{k_oea[i]:.0f}" if k_oea[i] < 1e4 else f"{k_oea[i]/1e6:.2f}M", ha="center", va="bottom", fontsize=7.5, color="#a84300")
        ax1.text(x[i] + w / 2, k_our[i] * 1.15, f"{k_our[i]:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#004c7a")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_lbls)
    ax1.set_ylim(1, 1e7)
    ax1.set_ylabel(r"Cold-Start Median Condition Number $\kappa_{1..10}$ (log)")
    ax1.set_title("(a) Cold-Start Covariance Conditioning (Trials 1–10)")
    ax1.legend(loc="upper left")

    # Panel B: Session-by-session accuracy on 5-day BCI IV 2b (3-FM mean; using matched online_ea_scaled for EEGPT!)
    df_2b = pd.read_csv(RES_DIR / "online_trials_2b.csv.gz")
    p_em_tr = RES_DIR / "online_eegpt_matched_trials.csv.gz"
    sub_fm = df_2b[df_2b.model.isin(["labram", "eegpt", "reve"])].copy()
    if p_em_tr.exists():
        em_tr = pd.read_csv(p_em_tr)
        em_2b = em_tr[(em_tr.dataset == "2b") & (em_tr.method == "online_ea_scaled")].copy()
        em_2b["method"] = "online_ea_matched"
        lr_2b = sub_fm[(sub_fm.model.isin(["labram", "reve"])) & (sub_fm.method == "online_ea")].copy()
        lr_2b["method"] = "online_ea_matched"
        sub_fm = pd.concat([sub_fm, em_2b[["dataset", "model", "method", "subject", "trial", "sess", "correct"]], lr_2b], ignore_index=True)

    for mkey, lbl, col, sty in [
        ("native",            r"Uniform $\mu$V/100 (static)",         "#888888", ":"),
        ("online_ea_matched", r"Online-EA (matched $\sigma_m$)",     "#d55e00", "-."),
        ("scpdsa_cum",        r"S-CPDSA-Cum ($\eta_{\min}=0$)",      "#56b4e9", "s--"),
        ("scpdsa_ema",        r"S-CPDSA-EMA ($\eta_{\min}=0.02$)",   "#0072b2", "o-"),
        ("offline_oracle",    "Offline Full-Pool Ref.",              "#009e73", "^--"),
    ]:
        sm = sub_fm[sub_fm.method == mkey]
        if len(sm) == 0:
            continue
        s_acc = sm.groupby(["subject", "sess"])["correct"].mean().groupby("sess").mean() * 100.0
        ax2.plot(s_acc.index + 1, s_acc.values, sty, color=col, linewidth=1.9, markersize=5.5, label=lbl)
    ax2.set_xticks([1, 2, 3, 4, 5])
    ax2.set_xticklabels(["Sess 1\n(No FB)", "Sess 2\n(No FB)", "Sess 3\n(FB)", "Sess 4\n(Eval 1, FB)", "Sess 5\n(Eval 2, FB)"], fontsize=7.8)
    ax2.set_ylabel("Mean Accuracy Across 9 Subjects (3-FM Avg, %)")
    ax2.set_title("(b) Multi-Session Tracking on 5-Day BCI IV 2b (N = 9)")
    ax2.set_ylim(58, 82)
    ax2.legend(loc="lower right", fontsize=7.4)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_kappa_and_multiday.{ext}")
    plt.close(fig)


def plot_fig5_latency_and_sensitivity() -> None:
    """Fig 5: (a) Real end-to-end single-trial latency (median + p95); (b-c) m0 and eta_min sensitivity."""
    lat_df = pd.read_csv(RES_DIR / "latency_e2e_real.csv")
    sen_df = pd.read_csv(RES_DIR / "hyperparam_sensitivity.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.8))

    # Panel A: Real end-to-end single-trial latency on 22ch and 60ch (median + p95 cap)
    ax = axes[0]
    sub_lat = lat_df[lat_df.n_chans.isin([22, 60])].copy()
    name_map = {"labram": "LaBraM", "eegpt": "EEGPT", "reve": "REVE"}
    labels_x = [f"{name_map.get(r['model'], r['model'])}\n({r['n_chans']}ch)" for _, r in sub_lat.iterrows()]
    xpos = np.arange(len(sub_lat))
    s1 = sub_lat["s1_med_ms"].values
    fm = sub_lat["fm_med_ms"].values
    s2 = sub_lat["s2_med_ms"].values
    med_tot = sub_lat["e2e_med_ms"].values
    p95_tot = sub_lat["e2e_p95_ms"].values
    ax.bar(xpos, s1, color="#56b4e9", label="Stage 1: Input S-CPDSA")
    ax.bar(xpos, fm, bottom=s1, color="#0072b2", label="Frozen FM Forward (BF16)")
    ax.bar(xpos, s2, bottom=s1 + fm, color="#e69f00", label="Stage 2: PA-LSS + Ridge")
    # Plot p95 marker above each bar
    ax.plot(xpos, p95_tot, "v", color="#222222", markersize=4.5, label="End-to-end P95 latency")
    for i in range(len(sub_lat)):
        ax.text(xpos[i], p95_tot[i] + 1.5, f"{med_tot[i]:.1f}\n({p95_tot[i]:.1f})", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.axhline(100.0, color="#d55e00", linestyle="--", linewidth=1.2, label="100 ms Post-Epoch Reference")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels_x, fontsize=7.6)
    ax.set_ylabel("Post-Epoch Single-Trial Latency (ms)")
    ax.set_ylim(0, max(112, float(p95_tot.max()) * 1.25))
    ax.set_title("(a) End-to-End Trial Latency (Med / P95)\n(Real EEG, batch_size=1, 20 Warmup)")
    ax.legend(loc="upper left", fontsize=6.6, framealpha=0.92)

    # Panel B: m0 sensitivity
    ax = axes[1]
    sm0 = sen_df[sen_df.sweep == "m0_sweep"]
    for ds, lbl, col, mk in [("2a", "BCI IV 2a (22ch)", "#0072b2", "o-"), ("2b", "BCI IV 2b (5-day)", "#009e73", "s-"), ("weibo", "Weibo (60ch)", "#d55e00", "^-")]:
        s = sm0[sm0.dataset == ds].groupby("m0")["acc_all"].mean() * 100
        ax.plot(s.index, s.values, mk, color=col, linewidth=1.8, markersize=5, label=lbl)
    ax.axvline(10.0, color="#333333", linestyle=":", linewidth=1.1, label=r"Default ($m_0=10$)")
    ax.set_title(r"(b) Sensitivity to Latent Prior $m_0$" + "\n(REVE-base Full-Stream Accuracy)")
    ax.set_xlabel(r"Bayesian prior pseudo-count $m_0$")
    ax.set_ylabel("Full-Stream Accuracy (%)")
    ax.set_ylim(69.3, 76.6)
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.44), fontsize=7.4, framealpha=0.92)

    # Panel C: eta_min sensitivity
    ax = axes[2]
    seta = sen_df[sen_df.sweep == "eta_sweep"]
    for ds, lbl, col, mk in [("2a", "BCI IV 2a (2-day)", "#0072b2", "o-"), ("2b", "BCI IV 2b (5-day)", "#009e73", "s-"), ("weibo", "Weibo (1-sess)", "#d55e00", "^-")]:
        s = seta[seta.dataset == ds].groupby("eta_min")["acc_all"].mean() * 100
        ax.plot(s.index, s.values, mk, color=col, linewidth=1.8, markersize=5, label=lbl)
    ax.axvline(0.02, color="#333333", linestyle=":", linewidth=1.1, label=r"Default ($\eta_{\min}=0.02$)")
    ax.set_title(r"(c) Sensitivity to EMA Rate $\eta_{\min}$" + "\n(Multi-Session Drift vs. Stability)")
    ax.set_xlabel(r"EMA floor forgetting rate $\eta_{\min}$")
    ax.set_ylabel("Full-Stream Accuracy (%)")
    ax.set_ylim(69.3, 76.6)
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.44), fontsize=7.4, framealpha=0.92)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_latency_and_sensitivity.{ext}")
    plt.close(fig)


def write_online_stats_report(df: pd.DataFrame) -> None:
    lines = ["# Complete Online Streaming Statistical Report (Paper #2, Round-2 Revision, N=122)\n"]
    tex = ["% AUTO-GENERATED LATEX TABLES FOR PAPER #2 (ROUND-2, N=122)\n"]

    lines.append("## 1. Per-Dataset Means +/- SD (Matched Controls + True 8-30Hz 2a_4class TS-EA)\n")
    ds_meta = [
        ("2a",        r"\shortstack[l]{BCI IV 2a\\(2-cl, 2d, $n=9$)}"),
        ("2a_4class", r"\shortstack[l]{BCI IV 2a\\(4-cl, 2d, $n=9$)}"),
        ("2b",        r"\shortstack[l]{BCI IV 2b\\(5-day, 3ch, $n=9$)}"),
        ("weibo",     r"\shortstack[l]{Weibo2014\\(60ch, $n=10$)}"),
        ("cho",       r"\shortstack[l]{Cho2017\\(21ch, $n=47$)}"),
        ("stroke",    r"\shortstack[l]{Acute Stroke\\(29ch, $n=47$)}"),
    ]
    m_disp = {"labram": "LaBraM", "eegpt": "EEGPT", "reve": "REVE-base"}
    tex.append("% === TABLE MAIN ONLINE RESULTS (WITH MATCHED CONTROLS) ===")
    tex.append(r"\begin{tabular}{@{}llccccccc|c@{}}")
    tex.append(r"\toprule")
    tex.append(r"\textbf{Dataset} & \textbf{Model} & \textbf{Unif.\ $\mu$V/100} & \textbf{O-EA (1.0/1.0)} & \textbf{O-EA ($\sigma_m/\sigma_m$)} & \textbf{Online-Z} & \textbf{S-CPDSA-Cum} & \textbf{S-CPDSA-EMA} & \textbf{Online-TS-EA} & \textbf{Offline Ref.} \\")

    for ds, dlbl in ds_meta:
        sub = df[df.dataset == ds]
        lines.append(f"### {ds} (n={sub.subject.nunique()})")
        tex.append(r"\midrule")
        ts_g = sub[sub.model == "Online-TS-EA"]["acc_all"].values * 100
        ts_str = f"${ts_g.mean():.2f}\\pm {ts_g.std(ddof=1):.1f}$"
        tex.append(f"\\multirow{{3}}{{*}}{{{dlbl}}}")
        for m in ["Online-TS-EA", "labram", "eegpt", "reve"]:
            sm = sub[sub.model == m]
            for meth in ["online_ea", "online_ea_mismatch", "online_ea_unit", "online_ea_scaled", "native", "static_src", "online_zscore", "online_ea_lss", "noprior_lss", "bsdsa_ema", "scpdsa_nolat", "scpdsa_cum", "scpdsa_ema", "offline_oracle"]:
                g = sm[sm.method == meth]
                if len(g) == 0:
                    continue
                s2 = f" | Sess2+={g['acc_sess2'].mean()*100:5.2f}%" if g["acc_sess2"].notna().any() else ""
                k10 = f" | k10={g['kappa_1_10'].median():8.1f}" if g["kappa_1_10"].notna().any() else ""
                lines.append(
                    f"- {m:12s} | {meth:18s}: t1-10={g['acc_1_10'].mean()*100:5.2f}% | t1-20={g['acc_1_20'].mean()*100:5.2f}% | "
                    f"All={g['acc_all'].mean()*100:5.2f}+/-{g['acc_all'].std(ddof=1)*100:4.1f}%{s2}{k10}"
                )
        for mi_i, m in enumerate(["labram", "eegpt", "reve"]):
            sm = sub[sub.model == m]
            causal_meths = ["native", "online_ea_unit", "online_ea_scaled", "online_zscore", "scpdsa_cum", "scpdsa_ema"]
            vals = {}
            for meth in causal_meths + ["offline_oracle"]:
                g = sm[sm.method == meth]["acc_all"].values * 100
                vals[meth] = (float(g.mean()), float(g.std(ddof=1)))
            best_c = max(vals[meth][0] for meth in causal_meths)
            cells = []
            for meth in causal_meths:
                mu, sd = vals[meth]
                s = f"{mu:.2f}\\pm {sd:.1f}"
                if meth == "online_ea_scaled" and m != "eegpt":
                    s = r"\text{---}"  # identical to unit (1.0/1.0) since sigma_m=1.0
                elif abs(mu - best_c) < 1e-6:
                    s = f"\\mathbf{{{s}}}"
                cells.append(f"${s}$")
            off_s = f"${vals['offline_oracle'][0]:.2f}\\pm {vals['offline_oracle'][1]:.1f}$"
            ts_cell = f"\\multirow{{3}}{{*}}{{{ts_str}}}" if mi_i == 0 else ""
            tex.append(f" & {m_disp[m]} & " + " & ".join(cells) + f" & {ts_cell} & {off_s} \\\\")
        lines.append("")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append("")

    # 2. Pooled Subject-Level Paired Wilcoxon Tests (Holm-Corrected across 3 FMs)
    lines.append("## 2. Pooled Subject-Level Paired Wilcoxon Tests (Holm-Corrected, N=122 & N=75)\n")
    for tag, dlist in [
        ("All 5 Binary Cohorts (N=122)", ["2a", "2b", "weibo", "cho", "stroke"]),
        ("Healthy 4 Binary Cohorts (N=75)", ["2a", "2b", "weibo", "cho"]),
        ("Acute Stroke Cold-Start (N=47)", ["stroke"]),
    ]:
        lines.append(f"### {tag}")
        for base_m in ["native", "online_ea_unit", "online_ea_scaled", "online_ea_lss", "scpdsa_nolat", "bsdsa_ema", "offline_oracle"]:
            pvals, recs = [], []
            for m in ["labram", "eegpt", "reve"]:
                diffs, va, vb = [], [], []
                for ds in dlist:
                    sub = df[(df.dataset == ds) & (df.model == m)]
                    a = sub[sub.method == "scpdsa_ema"].set_index("subject")["acc_all"]
                    b = sub[sub.method == base_m].set_index("subject")["acc_all"]
                    idx = a.index.intersection(b.index)
                    diffs.append((a.loc[idx] - b.loc[idx]).values * 100)
                    va.append(a.loc[idx].values * 100)
                    vb.append(b.loc[idx].values * 100)
                d = np.concatenate(diffs)
                _, p = wilcoxon(d) if not np.allclose(d, 0) else (0, 1.0)
                lo, hi = bootstrap_ci(d)
                pvals.append(float(p))
                recs.append((m, float(np.concatenate(va).mean()), float(np.concatenate(vb).mean()),
                             float(d.mean()), lo, hi, int((d > 0).sum()), int((d < 0).sum()), len(d)))
            padj = holm_adjust(pvals)
            for (m, ma, mb, md, lo, hi, w, l, n), p, pa in zip(recs, pvals, padj):
                lines.append(f"- {m:6s} vs {base_m:16s}: {ma:5.2f}% vs {mb:5.2f}% | d={md:+5.2f} pp [{lo:+5.2f},{hi:+5.2f}] | W/L={w}/{l} | p={p:.2e} | p_h={pa:.2e}")

        # EEGPT mismatch stress test separately
        diffs, va, vb = [], [], []
        for ds in dlist:
            sub = df[(df.dataset == ds) & (df.model == "eegpt")]
            a = sub[sub.method == "scpdsa_ema"].set_index("subject")["acc_all"]
            b = sub[sub.method == "online_ea_mismatch"].set_index("subject")["acc_all"]
            idx = a.index.intersection(b.index)
            diffs.append((a.loc[idx] - b.loc[idx]).values * 100)
            va.append(a.loc[idx].values * 100); vb.append(b.loc[idx].values * 100)
        dd = np.concatenate(diffs)
        _, pm = wilcoxon(dd)
        lo, hi = bootstrap_ci(dd)
        lines.append(f"- [STRESS] eegpt vs mismatch(0.05/1.0): {np.concatenate(va).mean():5.2f}% vs {np.concatenate(vb).mean():5.2f}% | d={dd.mean():+5.2f} pp [{lo:+5.2f},{hi:+5.2f}] | W/L={(dd>0).sum()}/{(dd<0).sum()} | p={pm:.2e}")

        # REVE vs Online-TS-EA (8-30Hz)
        diffs, va, vb = [], [], []
        for ds in dlist:
            a = df[(df.dataset == ds) & (df.model == "reve") & (df.method == "scpdsa_ema")].set_index("subject")["acc_all"]
            b = df[(df.dataset == ds) & (df.model == "Online-TS-EA")].set_index("subject")["acc_all"]
            idx = a.index.intersection(b.index)
            diffs.append((a.loc[idx] - b.loc[idx]).values * 100)
            va.append(a.loc[idx].values * 100); vb.append(b.loc[idx].values * 100)
        d = np.concatenate(diffs)
        _, p = wilcoxon(d)
        lo, hi = bootstrap_ci(d)
        lines.append(f"- reve   vs Online-TS-EA    : {np.concatenate(va).mean():5.2f}% vs {np.concatenate(vb).mean():5.2f}% | d={d.mean():+5.2f} pp [{lo:+5.2f},{hi:+5.2f}] | W/L={(d>0).sum()}/{(d<0).sum()} | p={p:.2e}")

        # Subject-level aggregated (3-FM mean per subject) — ZERO pseudo-replication!
        sub_fm = df[df.dataset.isin(dlist) & df.model.isin(["labram", "eegpt", "reve"])]
        for base_m in ["bsdsa_ema", "offline_oracle", "scpdsa_nolat"]:
            a_s = sub_fm[sub_fm.method == "scpdsa_ema"].groupby(["dataset", "subject"])["acc_all"].mean()
            b_s = sub_fm[sub_fm.method == base_m].groupby(["dataset", "subject"])["acc_all"].mean()
            idx = a_s.index.intersection(b_s.index)
            dd = (a_s.loc[idx] - b_s.loc[idx]).values * 100
            _, ps = wilcoxon(dd)
            lo, hi = bootstrap_ci(dd)
            lines.append(f"- [SUBJ-AGG n={len(dd)}] 3-FM mean vs {base_m:14s}: {a_s.loc[idx].mean()*100:5.2f}% vs {b_s.loc[idx].mean()*100:5.2f}% | d={dd.mean():+5.2f} pp [{lo:+5.2f},{hi:+5.2f}] | W/L={(dd>0).sum()}/{(dd<0).sum()} | p={ps:.2e}")
        lines.append("")

    # 3. 5-Day BCI IV 2b Subject-Level Aggregated Statistics (True N=9!)
    lines.append("## 3. BCI IV 2b Multi-Session Subject-Level Aggregated Tests (True N=9, 3-FM Mean per Subject)\n")
    s2b = df[(df.dataset == "2b") & (df.model.isin(["labram", "eegpt", "reve"]))]
    for metric, mlbl in [("acc_all", "All 5 Sessions"), ("acc_sess2", "Sessions 2-5")]:
        for base_m in ["offline_oracle", "scpdsa_cum"]:
            a_s = s2b[s2b.method == "scpdsa_ema"].groupby("subject")[metric].mean() * 100
            b_s = s2b[s2b.method == base_m].groupby("subject")[metric].mean() * 100
            dd = (a_s - b_s).values
            w_cnt = int((dd > 1e-9).sum())
            l_cnt = int((dd < -1e-9).sum())
            t_cnt = int(len(dd) - w_cnt - l_cnt)
            _, pw_ex = wilcoxon(dd, method="exact")
            _, pw_ap = wilcoxon(dd, method="approx")
            p_sign = binomtest(w_cnt, w_cnt + l_cnt, 0.5).pvalue if (w_cnt + l_cnt) > 0 else 1.0
            lo, hi = bootstrap_ci(dd)
            lines.append(f"- [{mlbl:14s}] vs {base_m:14s} (N=9 subj): {a_s.mean():.2f}% vs {b_s.mean():.2f}% | d={dd.mean():+.3f} pp [{lo:+.2f},{hi:+.2f}] | W/T/L={w_cnt}/{t_cnt}/{l_cnt} | sign p={p_sign:.4f} | wilcoxon_exact p={pw_ex:.4f} | wilcoxon_approx p={pw_ap:.4f}")
    lines.append("")

    # 3b. Multi-seed 5-permutation stability summary on single-session cohorts (Weibo, Cho, Stroke)
    ms_parts = []
    for fn in ["online_multiseed_noncho.csv", "online_multiseed_cho.csv"]:
        fp = RES_DIR / fn
        if fp.exists():
            ms_parts.append(pd.read_csv(fp))
    if ms_parts:
        ms_df = pd.concat(ms_parts, ignore_index=True)
        lines.append("## 3b. Multi-Seed (5 Random Arrival Permutations) Stability on Single-Session Cohorts\n")
        for ds in ["weibo", "cho", "stroke"]:
            sub_m = ms_df[ms_df.dataset == ds]
            if len(sub_m) == 0:
                continue
            for m in ["labram", "eegpt", "reve"]:
                sm = sub_m[sub_m.model == m]
                g_our = sm[sm.method == "scpdsa_ema"].groupby("seed_base")["acc_all"].mean() * 100
                g_ea = sm[sm.method == "online_ea_scaled"].groupby("seed_base")["acc_all"].mean() * 100
                g_diff = g_our - g_ea
                lines.append(f"- [{ds:6s}|{m:6s}] S-CPDSA-EMA={g_our.mean():.2f}+/-{g_our.std(ddof=1):.2f}% | O-EA(matched)={g_ea.mean():.2f}+/-{g_ea.std(ddof=1):.2f}% | diff={g_diff.mean():+.2f}+/-{g_diff.std(ddof=1):.2f} pp (5 seeds)")
        lines.append("")

    # 4. Decoupled 2x2 Input-Prior vs alpha(t)-Ramp Ablation
    p_2x2 = RES_DIR / "online_input_prior_decoupled.csv"
    if p_2x2.exists():
        lines.append("## 4. Decoupled 2x2 Input-Prior vs alpha(t)-Ramp Ablation (3-FM Mean per Dataset)\n")
        d2 = pd.read_csv(p_2x2)
        for metric, mlbl in [("acc_1_10", "Cold-Start t=1..10"), ("acc_all", "Full Stream")]:
            piv = d2.groupby(["variant", "dataset"])[metric].mean().unstack() * 100
            piv["Mean"] = piv.mean(axis=1)
            lines.append(f"### {mlbl}")
            lines.append(piv.round(2).to_string())
            lines.append("")
        # Subject-level paired tests across the 4 datasets (n=75 subjects: 9+9+10+47)
        agg = d2.groupby(["variant", "dataset", "subject"])[["acc_1_10", "acc_all"]].mean()
        for base_v in ["fixed_inprior", "ramp_noprior", "ramp_inprior"]:
            for metric in ["acc_1_10", "acc_all"]:
                a = agg.loc["fixed_noprior", metric]
                b = agg.loc[base_v, metric]
                dd = (a - b).values * 100
                _, p = wilcoxon(dd)
                lines.append(f"- [2x2 Subj-Agg n={len(dd)} | {metric:8s}] fixed_noprior vs {base_v:13s}: d={dd.mean():+.2f} pp | W/L={(dd>0).sum()}/{(dd<0).sum()} | p={p:.2e}")
        lines.append("")

    # 5. Real End-to-End Single-Trial Latency & BF16 Audit
    p_lat = RES_DIR / "latency_e2e_real.csv"
    if p_lat.exists():
        lines.append("## 5. Real End-to-End Single-Trial Latency (Real EEG, Real Ridge, 20 Warmup + 80 Timed)\n")
        lines.append(pd.read_csv(p_lat).round(2).to_string(index=False))
        lines.append("")
    p_bf = RES_DIR / "bf16_batch_agreement.csv"
    if p_bf.exists():
        lines.append("## 6. BF16 batch_size=1 vs batch_size=32 Numerical & Prediction Agreement (BCI IV 2a)\n")
        lines.append(pd.read_csv(p_bf).to_string(index=False))
        lines.append("")

    out_md = RES_DIR / "online_full_stats_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    (RES_DIR / "online_auto_tables.tex").write_text("\n".join(tex), encoding="utf-8")
    print(f"Wrote {out_md} and online_auto_tables.tex")


def main() -> None:
    df = load_all_summary()
    plot_fig1_cold_start_curves(df)
    plot_fig2_online_benchmark(df)
    plot_fig3_online_forest(df)
    plot_fig4_kappa_and_multiday(df)
    plot_fig5_latency_and_sensitivity()
    write_online_stats_report(df)
    print("Generated ALL Round-2 Paper #2 figures, tables, and stats report.")


if __name__ == "__main__":
    main()
