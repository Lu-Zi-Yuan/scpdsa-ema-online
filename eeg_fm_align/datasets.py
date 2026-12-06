"""Unified multi-dataset loader and broadband cache builder for EEG Foundation Model experiments.

Supports five motor-imagery datasets (122 unique subjects total after removing MOABB-documented
duplicate recordings in Liu2024):
  - 2a (BCI IV 2a, 9 healthy subjects, 22 ch, 2-class L/R and 4-class)
  - 2b (BCI IV 2b, 9 healthy subjects, 3 ch, 2-class L/R)
  - weibo (Weibo2014, 10 healthy subjects, 60 standard 10-10 ch, 2-class L/R)
  - cho (Cho2017, 47 healthy subjects, 21 sensorimotor ch, 2-class L/R)
  - stroke (Liu2024 acute stroke patients, 47 unique patients after excluding duplicate IDs
    5, 15, 49 matching 4, 11, 47 per MOABB Liu2024 documentation, 29 ch, 2-class L/R)

All splits are strictly leak-free:
  - For multi-session datasets (2a, 2b), earlier sessions form the unlabelled target
    alignment/calibration pool and later sessions form the held-out evaluation set.
  - For single-session datasets (weibo, cho, stroke), a deterministic stratified 50/50
    split divides each subject's trials into a class-balanced unlabelled pool and test set.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedShuffleSplit

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_MI_DIR = REPO_ROOT / "data" / "cache"
CACHE_BB_DIR = REPO_ROOT / "eeg_fm_align" / "cache_bb"

CH_NAMES = {
    "2a": [
        "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP3", "CP1", "CPz", "CP2", "CP4",
        "P1", "Pz", "P2", "POz",
    ],
    "2a_4class": [
        "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP3", "CP1", "CPz", "CP2", "CP4",
        "P1", "Pz", "P2", "POz",
    ],
    "2b": ["C3", "Cz", "C4"],
    "stroke": [
        "FP1", "FP2", "Fz", "F3", "F4", "F7", "F8",
        "FCz", "FC3", "FC4", "FT7", "FT8",
        "Cz", "C3", "C4", "T3", "T4",
        "CP3", "CP4", "TP7", "TP8",
        "Pz", "P3", "P4", "T5", "T6", "Oz", "O1", "O2",
    ],
    "cho": [
        "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6",
    ],
}

# Standard 10-20 legacy alias mapping for EEGPT (which uses T7/T8/P7/P8)
LEGACY_1020_ALIAS = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}

# MOABB Liu2024 documented duplicate subject recordings: (4, 5), (11, 15), (47, 49).
# Excluding {5, 15, 49} matches MOABB's default Liu2024 subject list (47 unique patients)
# and prevents cross-fold data leakage in LOSO evaluation.
STROKE_DUPLICATE_SUBJECTS = (5, 15, 49)


def resample_trials(X: np.ndarray, src_fs: int, dst_fs: int, target_len: int) -> np.ndarray:
    """Resample (N, C, T) float32 EEG trials cleanly to dst_fs and exact target_len."""
    if src_fs == dst_fs and X.shape[-1] == target_len:
        return X.astype(np.float32, copy=False)
    # Trim to exact 4s at src_fs before rational resampling
    src_len = src_fs * 4
    if X.shape[-1] >= src_len:
        X_trim = X[:, :, :src_len]
    else:
        pad = src_len - X.shape[-1]
        X_trim = np.pad(X, ((0, 0), (0, 0), (0, pad)), mode="edge")
    if src_fs != dst_fs:
        g = np.gcd(src_fs, dst_fs)
        up, down = dst_fs // g, src_fs // g
        Y = resample_poly(X_trim, up, down, axis=-1).astype(np.float32)
    else:
        Y = X_trim.astype(np.float32, copy=False)
    if Y.shape[-1] > target_len:
        Y = Y[:, :, :target_len]
    elif Y.shape[-1] < target_len:
        Y = np.pad(Y, ((0, 0), (0, 0), (0, target_len - Y.shape[-1])), mode="edge")
    return Y


def load_dataset(
    name: str,
    band: Literal["mi", "bb"] = "mi",
    target_fs: int = 200,
) -> dict:
    """Load dataset trials, labels, subjects, sessions, and verified standard channel names.

    Parameters
    ----------
    name : {'2a', '2a_4class', '2b', 'weibo', 'cho', 'stroke'}
    band : {'mi', 'bb'}
        'mi' = 8-30 Hz motor-imagery band (cached in data/cache/)
        'bb' = 0.5-45 Hz broadband (cached in eeg_fm_align/cache_bb/)
    target_fs : int
        Output sampling frequency (200 for CBraMod/LaBraM/REVE, 256 for EEGPT).
    """
    if band == "mi":
        path = CACHE_MI_DIR / f"{name}.npz"
        src_fs = 250
    elif band == "bb":
        path = CACHE_BB_DIR / f"{name}_bb.npz"
        src_fs = 200
    else:
        raise ValueError(f"Unknown band: {band}")

    if not path.exists():
        raise FileNotFoundError(f"Dataset cache not found: {path}")

    d = np.load(path, allow_pickle=True)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    subject = d["subject"].astype(np.int64)
    session = d["session"].astype(str)

    # Enforce MOABB Liu2024 deduplication (exclude duplicate recordings 5, 15, 49 -> 47 unique patients)
    if name == "stroke":
        keep_s = ~np.isin(subject, STROKE_DUPLICATE_SUBJECTS)
        X = X[keep_s]
        y = y[keep_s]
        subject = subject[keep_s]
        session = session[keep_s]

    if "ch" in d.files:
        ch_names = [str(c) for c in d["ch"].tolist()]
    else:
        ch_names = list(CH_NAMES[name])

    # Drop non-standard cerebellar channel CB1 in Weibo2014 if present
    if "CB1" in ch_names:
        keep = [i for i, c in enumerate(ch_names) if c != "CB1"]
        X = X[:, keep, :]
        ch_names = [ch_names[i] for i in keep]

    target_len = target_fs * 4
    X = resample_trials(X, src_fs=src_fs, dst_fs=target_fs, target_len=target_len)

    return {
        "name": name,
        "band": band,
        "X": X,
        "y": y,
        "subject": subject,
        "session": session,
        "ch_names": ch_names,
        "sfreq": target_fs,
        "n_classes": int(len(np.unique(y))),
    }


def get_subject_pool_test_split(
    dataset_name: str,
    sessions_s: np.ndarray,
    y_s: np.ndarray,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (pool_mask, test_mask) for a single target subject.

    - 2a / 2a_4class / 2b: cross-session split ('train' sessions -> pool, 'test' sessions -> test).
    - weibo / cho / stroke: deterministic stratified 50/50 random split (prevents class-order leakage).
    """
    n = len(y_s)
    sess_str = np.asarray(sessions_s, dtype=str)
    has_train = np.array(["train" in s for s in sess_str], dtype=bool)
    has_test = np.array(["test" in s for s in sess_str], dtype=bool)

    if dataset_name in ("2a", "2a_4class", "2b") and has_train.any() and has_test.any():
        return has_train, has_test

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=seed)
    pool_idx, test_idx = next(sss.split(np.zeros(n), y_s))
    pool_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    pool_mask[pool_idx] = True
    test_mask[test_idx] = True
    return pool_mask, test_mask


def build_broadband_caches(datasets: list[str] | None = None) -> None:
    """Build 0.5-45 Hz @ 200 Hz broadband caches from already-downloaded local MNE/MOABB data."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from common import setup_paths, get_dataset
    from moabb.datasets import Weibo2014, Cho2017
    from moabb.paradigms import MotorImagery, LeftRightImagery

    setup_paths()
    CACHE_BB_DIR.mkdir(parents=True, exist_ok=True)
    if datasets is None:
        datasets = ["2a", "2a_4class", "2b", "stroke", "weibo"]

    for name in datasets:
        out_path = CACHE_BB_DIR / f"{name}_bb.npz"
        if out_path.exists():
            print(f"[skip] {out_path} already exists", flush=True)
            continue
        print(f"[build] broadband 0.5-45 Hz @ 200 Hz for {name}...", flush=True)
        if name == "2a":
            ds, *_ = get_dataset("2a")
            par = MotorImagery(events=["left_hand", "right_hand"], n_classes=2,
                               fmin=0.5, fmax=45.0, tmin=0.0, tmax=4.0, resample=200.0)
            X, labels, meta = par.get_data(ds)
            y = (np.asarray(labels) == "right_hand").astype(np.int64)
            ch = np.array(CH_NAMES["2a"])
        elif name == "2a_4class":
            ds, *_ = get_dataset("2a")
            par = MotorImagery(n_classes=4, fmin=0.5, fmax=45.0, tmin=0.0, tmax=4.0, resample=200.0)
            X, labels, meta = par.get_data(ds)
            _, y = np.unique(np.asarray(labels), return_inverse=True)
            y = y.astype(np.int64)
            ch = np.array(CH_NAMES["2a_4class"])
        elif name == "2b":
            ds, *_ = get_dataset("2b")
            par = MotorImagery(events=["left_hand", "right_hand"], n_classes=2,
                               fmin=0.5, fmax=45.0, tmin=0.0, tmax=4.0, resample=200.0)
            X, labels, meta = par.get_data(ds)
            y = (np.asarray(labels) == "right_hand").astype(np.int64)
            ch = np.array(CH_NAMES["2b"])
        elif name == "stroke":
            ds, *_ = get_dataset("stroke")
            par = MotorImagery(events=["left_hand", "right_hand"], n_classes=2,
                               fmin=0.5, fmax=45.0, tmin=0.0, tmax=4.0, resample=200.0)
            X, labels, meta = par.get_data(ds)
            y = (np.asarray(labels) == "right_hand").astype(np.int64)
            ch = np.array(CH_NAMES["stroke"])
        elif name == "weibo":
            ds = Weibo2014()
            par = LeftRightImagery(fmin=0.5, fmax=45.0, tmin=0.0, tmax=4.0, resample=200.0)
            X, labels, meta = par.get_data(ds, subjects=ds.subject_list)
            raw = list(list(ds.get_data([1])[1].values())[0].values())[0]
            ch_raw = [c for c, t in zip(raw.ch_names, raw.get_channel_types()) if t == "eeg"][:X.shape[1]]
            keep = [i for i, c in enumerate(ch_raw) if c != "CB1"]
            X = X[:, keep, :]
            ch = np.array([ch_raw[i] for i in keep])
            y = (np.asarray(labels) == "right_hand").astype(np.int64)
        elif name == "cho":
            ds = Cho2017()
            par = LeftRightImagery(fmin=0.5, fmax=45.0, tmin=0.0, tmax=4.0, resample=200.0)
            sites = CH_NAMES["cho"]
            # Use the exact 47 subjects present in data/cache/cho.npz
            cho_mi = np.load(CACHE_MI_DIR / "cho.npz", allow_pickle=True)
            subj_list = [int(s) for s in np.unique(cho_mi["subject"])]
            Xs, ys, ss = [], [], []
            for s in subj_list:
                X_s, y_s, _ = par.get_data(ds, subjects=[s])
                raw = list(list(ds.get_data([s])[s].values())[0].values())[0]
                nm = [c.strip(".") for c in raw.ch_names]
                idx = [nm.index(c) for c in sites]
                Xs.append(X_s[:, idx, :800].astype(np.float32))
                ys.append((np.asarray(y_s) == "right_hand").astype(np.int64))
                ss.append(np.full(len(y_s), s, dtype=np.int64))
            X = np.concatenate(Xs, axis=0)
            y = np.concatenate(ys, axis=0)
            subj = np.concatenate(ss, axis=0)
            sess = np.array(["0"] * len(y))
            np.savez_compressed(out_path, X=X, y=y, subject=subj, session=sess, ch=np.array(sites))
            print(f"[saved] {out_path} X={X.shape}", flush=True)
            continue
        else:
            raise ValueError(f"Unsupported dataset: {name}")

        X = X[:, :, :800].astype(np.float32)
        np.savez_compressed(
            out_path,
            X=X,
            y=y,
            subject=meta["subject"].to_numpy().astype(np.int64),
            session=meta["session"].astype(str).to_numpy(),
            ch=ch,
        )
        print(f"[saved] {out_path} X={X.shape} classes={np.bincount(y)}", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["2a", "2a_4class", "2b", "stroke", "weibo"])
    args = ap.parse_args()
    build_broadband_caches(args.datasets)
