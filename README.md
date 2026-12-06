# S-CPDSA-EMA: Optimization-Free Trial-Level Causal Dual-Space Alignment for Cold-Start EEG Foundation Models

Official code and per-subject / per-trial streaming logs for:

> **Optimization-Free Trial-Level Causal Dual-Space Alignment for Cold-Start EEG Foundation-Model Decoding**  
> Fang Ren*, Ruihong Liu, Shengcong Huang (*Lanzhou University, Lanzhou, China*)  
> *Submitted to Biomedical Signal Processing and Control (Elsevier), 2026.*

---

## Overview

**S-CPDSA-EMA** enables cold-start, trial-by-trial causal decoding from Trial 1 with frozen EEG foundation models (**LaBraM**, **EEGPT**, **REVE-base**) using zero future trials, zero target labels, and zero backpropagation:

- **Stage 1 (Trial-Level Causal Input Alignment):** Adaptive EMA spatial covariance ($\eta_t = \max(1/t, \eta_{\min})$, $\eta_{\min}=0.02$) with immediate Trial-1 diagonal shrinkage ($\alpha=0.8$) and model-intrinsic amplitude scaling ($\sigma_m$), cutting 60-channel cold-start condition numbers $3{,}760\times$ ($1.70\times 10^6 \to 451.7$).
- **Stage 2 (Prior-Anchored Causal Latent Shift–Scale, PA-LSS):** Anchors causal latent moments with source-population statistics ($m_0=10$) to prevent early-trial variance degeneracy.
- **Verified Across $N=127$ Unique Subjects (25,684 Unique Trials):** Outperforms static $\mu$V/100 ($+2.64$ to $+9.92$ pp), matched unit-scale Online-EA ($+1.89$ to $+10.55$ pp), matched model-scale Online-EA ($+1.89$ to $+2.45$ pp, all $p_{\mathrm{Holm}} \le 3.77\times 10^{-4}$), and 8–30 Hz Online-TS-EA ($+3.73$ pp with REVE-base); exceeds the fixed Offline Full-Pool Reference on chronological 5-day BCI IV 2b (8 wins / 1 tie / 0 losses across $N=9$ subjects, exact sign test $p=0.0078$); runs in **15.27–54.83 ms** median post-epoch latency on an RTX 4060 Laptop GPU.

---

## Repository Structure

```text
scpdsa-ema-online/
├── eeg_fm_online/
│   ├── streaming_align.py          # Core S-CPDSA-EMA & PA-LSS causal streaming operators
│   ├── run_online_bench.py         # Main 6-benchmark trial-level causal streaming replay
│   ├── run_online_ablations.py     # Sensitivity sweeps & ablations
│   ├── run_scpdsa_and_cho.py       # Complete Cho2017 & S-CPDSA-EMA streaming runs
│   ├── run_revision2_paper2.py     # Matched-scale EEGPT controls, 2x2 ablation, real E2E latency & BF16 audit
│   ├── generate_online_figures.py  # Reproduces all 5 figures, tables & stats directly from CSVs
│   └── results/                    # Verified per-subject CSVs, trial .csv.gz logs, 5-seed & latency logs
├── eeg_fm_align/                   # Self-contained dataset, alignment, probe, and FM wrapper utilities
├── figures/                        # Generated PDF/PNG publication figures
├── requirements.txt
└── LICENSE
```

---

## Quick Start: Reproduce All Figures, Tables, and Statistics (CPU, < 10 s)

All per-subject summaries, compressed trial trajectories (`.csv.gz`), 5-seed arrival-order permutations, $2\times 2$ decoupled ablations, and real single-trial latency measurements for all $N=127$ unique subjects are included in `eeg_fm_online/results/`:

```bash
pip install numpy scipy pandas matplotlib
python -m eeg_fm_online.generate_online_figures
```

Outputs are written to `figures/` and `eeg_fm_online/results/online_full_stats_report.md`.

---

## Full End-to-End GPU Reproduction

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run trial-level causal streaming & matched-scale controls:**
   ```bash
   python -m eeg_fm_online.run_online_bench
   python -m eeg_fm_online.run_revision2_paper2
   ```
   Public datasets (`BNCI2014_001`, `BNCI2014_004`, `Weibo2014`, `Cho2017`, `Liu2024` with `{5,15,49}` deduplicated) are downloaded automatically via MOABB 1.5.0; frozen checkpoints are fetched from Hugging Face Hub.

---

## Companion Work (Offline Target-Pool Contract Audit & LoRA)

For our companion offline target-pool audit (wrapper readout audit, amplitude/shrinkage/spectral contract isolation, MI-band vs. broadband CNN comparison, and Top-6 LoRA adaptation, submitted concurrently to *IEEE Transactions on Neural Systems and Rehabilitation Engineering*), please see our companion repository: [https://github.com/Lu-Zi-Yuan/cpdsa-eeg-fm](https://github.com/Lu-Zi-Yuan/cpdsa-eeg-fm).

## Citation

```bibtex
@article{ren2026scpdsa,
  title={Optimization-Free Trial-Level Causal Dual-Space Alignment for Cold-Start {EEG} Foundation-Model Decoding},
  author={Ren, Fang and Liu, Ruihong and Huang, Shengcong},
  journal={Submitted to Biomedical Signal Processing and Control},
  year={2026}
}
```
