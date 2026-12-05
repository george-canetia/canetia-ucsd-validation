"""Model 4: CAE novelty detection on UCSD hammer-test data.

Trains only on R3a (baseline). Uses leave-one-hammer-location-out folds:
each fold trains on 5 tap locations, then scores every record (all phases)
from the held-out location. Every record is therefore scored by a model
that never saw its tap location.

Phases:
    R3a  baseline                         -> negatives
    R3b  bolt removed at node 13           -> positives (detection)
    R4a  added weight only                 -> should NOT alarm (false-alarm test)
    R4b  bolt removed + weight             -> reported, not used for threshold

Usage (in your notebook):
    from model4_cae import Config, run_model4
    scores, summary = run_model4(Xtr, Htr, meta_tr)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import stft
from sklearn.metrics import confusion_matrix, roc_auc_score


@dataclass(frozen=True)
class Config:
    fs: int = 1000
    analysis_samples: int = 2048  # first ~2 s after impact, where the response lives
    window: int = 512             # matches the project's (5, 129, 8) spectrogram setup
    hop: int = 256                # 50% overlap -> 7 windows per record
    nperseg: int = 256
    noverlap: int = 192
    n_freq: int = 128             # drop the Nyquist bin so pooling halves cleanly
    epochs: int = 300
    patience: int = 20
    batch_size: int = 16
    lr: float = 1e-3
    threshold_pct: float = 95.0   # percentile of held-out baseline scores
    train_phase: str = "R3a"
    seed: int = 0


# ---------------------------------------------------------------- features
def normalize_by_hammer(X: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Divide each record by its peak hammer force so tap strength doesn't look like damage."""
    peak = np.abs(H).max(axis=1)
    if np.any(peak == 0):
        raise ValueError("Record with zero hammer force found.")
    return X / peak[:, None, None]


def spectrogram_windows(X: np.ndarray, cfg: Config) -> np.ndarray:
    """(n, time, ch) -> (n, n_windows, frames, n_freq, ch) log-magnitude STFT."""
    starts = range(0, cfg.analysis_samples - cfg.window + 1, cfg.hop)
    Xc = np.moveaxis(X, -1, 1)  # (n, ch, time)
    out = []
    for s in starts:
        _, _, Z = stft(Xc[..., s:s + cfg.window], fs=cfg.fs, nperseg=cfg.nperseg,
                       noverlap=cfg.noverlap, boundary=None, padded=False, axis=-1)
        mag = np.log10(np.abs(Z[:, :, :cfg.n_freq, :]) + 1e-10)  # (n, ch, freq, frames)
        out.append(np.transpose(mag, (0, 3, 2, 1)))              # (n, frames, freq, ch)
    return np.stack(out, axis=1)


class ChannelScaler:
    """Per-channel standardization, fit on training features only."""

    def fit(self, F: np.ndarray) -> "ChannelScaler":
        axes = tuple(range(F.ndim - 1))
        self.mu = F.mean(axis=axes)
        self.sd = F.std(axis=axes) + 1e-8
        return self

    def transform(self, F: np.ndarray) -> np.ndarray:
        return (F - self.mu) / self.sd


# ---------------------------------------------------------------- model
def build_cae(input_shape: tuple, lr: float):
    from tensorflow.keras import Model, layers, optimizers

    inp = layers.Input(shape=input_shape)  # (frames, freq, ch)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inp)
    x = layers.MaxPool2D((1, 2))(x)
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(x)
    x = layers.MaxPool2D((1, 2))(x)
    x = layers.Conv2D(8, 3, padding="same", activation="relu")(x)  # bottleneck
    x = layers.UpSampling2D((1, 2))(x)
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(x)
    x = layers.UpSampling2D((1, 2))(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    out = layers.Conv2D(input_shape[-1], 3, padding="same")(x)
    model = Model(inp, out)
    model.compile(optimizer=optimizers.Adam(lr), loss="mse")
    return model


def record_scores(model, F: np.ndarray) -> np.ndarray:
    """Mean reconstruction MSE per record, averaged over its windows."""
    n, w = F.shape[:2]
    flat = F.reshape(n * w, *F.shape[2:])
    recon = model.predict(flat, verbose=0)
    mse = ((flat - recon) ** 2).mean(axis=(1, 2, 3))
    return mse.reshape(n, w).mean(axis=1)


# ---------------------------------------------------------------- folds
def run_fold(F: np.ndarray, meta: pd.DataFrame, held_loc: str, cfg: Config) -> np.ndarray:
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(cfg.seed)

    train = (meta["R"] == cfg.train_phase) & (meta["M"] != held_loc)
    # validation = last record at each training location (needed for EarlyStopping)
    last_t = meta.loc[train].groupby("M")["T"].transform("max")
    val = pd.Series(False, index=meta.index)
    val.loc[last_t.index] = meta.loc[last_t.index, "T"] == last_t
    fit = train & ~val

    scaler = ChannelScaler().fit(F[fit.to_numpy()])
    Fs = scaler.transform(F)

    def flat(mask):
        sub = Fs[mask.to_numpy()]
        return sub.reshape(-1, *sub.shape[2:])

    x_fit, x_val = flat(fit), flat(val)
    model = build_cae(x_fit.shape[1:], cfg.lr)
    model.fit(
        x_fit, x_fit, validation_data=(x_val, x_val),
        epochs=cfg.epochs, batch_size=cfg.batch_size, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg.patience, restore_best_weights=True)],
    )
    held = (meta["M"] == held_loc).to_numpy()
    return held, record_scores(model, Fs[held])


# ---------------------------------------------------------------- evaluation
def summarize(scores: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    base = scores.loc[scores["R"] == cfg.train_phase, "score"]
    thr = np.percentile(base, cfg.threshold_pct)
    rows = []
    for phase in sorted(scores["R"].unique()):
        if phase == cfg.train_phase:
            continue
        s = scores.loc[scores["R"] == phase, "score"]
        y = np.r_[np.zeros(len(base)), np.ones(len(s))]
        pred = np.r_[base, s] > thr
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append({
            "phase": phase,
            "flagged": f"{tp}/{len(s)}",
            "baseline_false_alarms": f"{fp}/{len(base)}",
            "auc_vs_baseline": round(roc_auc_score(y, np.r_[base, s]), 3),
            "median_score_ratio": round(s.median() / base.median(), 2),
            "tn_fp_fn_tp": (tn, fp, fn, tp),
        })
    out = pd.DataFrame(rows)
    out.attrs["threshold"] = thr
    return out


def run_model4(X: np.ndarray, H: np.ndarray, meta: pd.DataFrame,
               cfg: Config = Config()) -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = meta.reset_index(drop=True)
    if len(meta) != len(X) or len(X) != len(H):
        raise ValueError("X, H, and meta must have the same number of records.")

    F = spectrogram_windows(normalize_by_hammer(X, H), cfg)
    score = np.full(len(meta), np.nan)
    locations = sorted(meta.loc[meta["R"] == cfg.train_phase, "M"].unique())
    for i, loc in enumerate(locations, 1):
        held, s = run_fold(F, meta, loc, cfg)
        score[held] = s
        print(f"fold {i}/{len(locations)} done (held out {loc})")

    scores = meta[["R", "M", "T"]].assign(score=score)
    summary = summarize(scores, cfg)
    print(f"\nthreshold ({cfg.threshold_pct:.0f}th pct of held-out {cfg.train_phase}): "
          f"{summary.attrs['threshold']:.4f}")
    print(summary.drop(columns="tn_fp_fn_tp").to_string(index=False))
    return scores, summary
