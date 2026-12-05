"""CAE novelty scoring for the blind shaker test.

Same preprocessing as the UCSD hammer-test CAE:
  fs=1000, WINDOW_SAMPLES=512, NPERSEG=256, NOVERLAP=192 -> (5, 128, 8) dB spectrograms (Nyquist bin dropped),
  per-channel standardisation fitted on training data only.

Protocol (leave-one-file-out):
  for each held-out file:
    train the CAE on BASELINE-variant trials from the other 3 files (all M levels)
    score every trial in the held-out file by mean window reconstruction MSE
  -> does MSE separate baseline from the other variants?

Usage::

    from blind_cae import build_windows, run_lofo, summarise
    from my_cae_module import build_cae            # your existing builder

    W, meta = build_windows("Blind Test (Shaker)")
    scores = run_lofo(W, meta, build_model=lambda shp: build_cae(shp), baseline="R5a")
    summarise(scores, baseline="R5a")
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.metrics import roc_auc_score

from blind_shaker import ACCEL, load_blind, load_results

FS = 1000
WINDOW_SAMPLES = 512
HOP = 256                 # 50% overlap between windows
NPERSEG = 256
NOVERLAP = 192
EPS = 1e-20
N_FREQ = NPERSEG // 2   # 128: Nyquist bin dropped

assert NOVERLAP < NPERSEG <= WINDOW_SAMPLES

# ---------------------------------------------------------------------------
# Windows -> dB spectrograms
# ---------------------------------------------------------------------------


def _spec_db(window: np.ndarray) -> np.ndarray:
    """window (WINDOW_SAMPLES, n_ch) -> (time_frames, freq_bins, n_ch) in dB."""
    _, _, S = signal.spectrogram(window, fs=FS, nperseg=NPERSEG, noverlap=NOVERLAP, axis=0)
    # Drop the Nyquist bin (500 Hz, above the anti-alias roll-off): 129 -> 128 bins.
    # 128 divides cleanly through stride-2 down/upsampling, so the CAE output matches the input.
    S = S[:N_FREQ]
    # S: (freq, n_ch, time) -> (time, freq, n_ch)
    return 10 * np.log10(np.transpose(S, (2, 0, 1)) + EPS)


def build_windows(directory: str | Path, channels: list[str] = ACCEL) -> tuple[np.ndarray, pd.DataFrame]:
    """All trials -> W (n_windows, 5, 128, n_ch), meta (file, trial, variant, m, win)."""
    specs, rows = [], []
    for fp in sorted(Path(directory).glob("R5_blind?.mat")):
        trials = load_blind(fp)
        res = load_results(fp.with_name(fp.stem + "_results.mat"))
        for i, name in enumerate(sorted(trials, key=lambda k: int(k[1:]))):
            t = trials[name]
            if t["fs"] != FS:
                raise ValueError(f"{fp.name}/{name}: fs={t['fs']}, expected {FS}")
            names = t["channels"]["Name"].tolist()
            x = t["data"][:, [names.index(c) for c in channels]]
            for w, s in enumerate(range(0, len(x) - WINDOW_SAMPLES + 1, HOP)):
                specs.append(_spec_db(x[s:s + WINDOW_SAMPLES]))
                rows.append({"file": fp.stem, "trial": name, "variant": res.loc[i, "variant"],
                             "m": res.loc[i, "m"], "win": w})
    return np.stack(specs).astype("float32"), pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Scaling (fit on train only)
# ---------------------------------------------------------------------------


class ChannelScaler:
    """Per-channel z-score over (windows, time, freq)."""

    def fit(self, W: np.ndarray) -> "ChannelScaler":
        self.mu = W.mean(axis=(0, 1, 2), keepdims=True)
        self.sd = W.std(axis=(0, 1, 2), keepdims=True) + 1e-8
        return self

    def transform(self, W: np.ndarray) -> np.ndarray:
        return (W - self.mu) / self.sd


# ---------------------------------------------------------------------------
# Leave-one-file-out
# ---------------------------------------------------------------------------


def run_lofo(
    W: np.ndarray,
    meta: pd.DataFrame,
    build_model: Callable[[tuple], object],
    baseline: str = "R5a",
    epochs: int = 300,
    batch_size: int = 32,
    patience: int = 30,
    verbose: int = 0,
) -> pd.DataFrame:
    """Returns one row per (held-out file, trial) with mean window MSE.

    Validation set = baseline trials of one training file (trial-level split,
    no window leakage), used for early stopping.
    """
    import tensorflow as tf

    out = []
    files = sorted(meta["file"].unique())
    for held in files:
        train_files = [f for f in files if f != held]
        val_file = train_files[-1]
        is_base = (meta["variant"] == baseline).to_numpy()
        tr = is_base & meta["file"].isin(train_files[:-1]).to_numpy()
        va = is_base & (meta["file"] == val_file).to_numpy()
        te = (meta["file"] == held).to_numpy()

        scaler = ChannelScaler().fit(W[tr])
        Xtr, Xva, Xte = (scaler.transform(W[m]) for m in (tr, va, te))

        tf.keras.backend.clear_session()
        model = build_model(Xtr.shape[1:])
        if not getattr(model, "optimizer", None):
            model.compile(optimizer=tf.keras.optimizers.AdamW(1e-3), loss="mse")
        model.fit(
            Xtr, Xtr, validation_data=(Xva, Xva), epochs=epochs, batch_size=batch_size,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True)],
            verbose=verbose,
        )

        def mse(X):
            return ((model.predict(X, verbose=0) - X) ** 2).mean(axis=(1, 2, 3))

        thr = np.percentile(mse(Xtr), 95)
        m = meta.loc[te].assign(mse=mse(Xte))
        trial = (m.groupby(["file", "trial", "variant", "m"], as_index=False)["mse"].mean()
                 .assign(threshold_95=thr, val_mse=float(mse(Xva).mean())))
        out.append(trial)
        print(f"{held}: train={tr.sum()} val={va.sum()} test={te.sum()} windows | "
              f"thr95={thr:.3f} val_mse={trial.val_mse.iloc[0]:.3f}")
    return pd.concat(out, ignore_index=True)


def summarise(scores: pd.DataFrame, baseline: str = "R5a") -> dict:
    """AUROC baseline vs non-baseline (overall + per file), mean MSE by label."""
    y = (scores["variant"] != baseline).astype(int)
    per_file = scores.groupby("file").apply(
        lambda g: roc_auc_score((g.variant != baseline).astype(int), g.mse), include_groups=False)
    return {
        "auroc_overall": roc_auc_score(y, scores["mse"]),
        "auroc_per_file": per_file,
        "mean_mse": scores.pivot_table(index="variant", columns="m", values="mse", aggfunc="mean"),
        "flag_rate": scores.assign(flag=scores.mse > scores.threshold_95)
                           .groupby("variant")["flag"].mean(),
    }
