"""Blind shaker test: FRF features + leave-one-file-out classification.

Each R5_blindN.mat holds 9 trials (B1..B9), 10 s @ 1 kHz, 10 channels
(shaker drive, load cell, 8 accelerometers). R5_blindN_results.mat maps
trial i -> (variant in {R5a,R5b,R5c}, m in {M4,M5,M6}); every combination
appears exactly once per file.

Usage (notebook)::

    from blind_shaker import build_frf_table, feature_matrix, evaluate
    frf = build_frf_table("Blind Test (Shaker)")
    X, meta, freqs = feature_matrix(frf)
    report = evaluate(X, meta)
    report["summary"]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import signal
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ACCEL = ["A", "B", "C", "D", "E", "G", "H", "R"]
FORCE = "load cell"

# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_blind(path: str | Path) -> dict:
    """{trial_name: {"fs", "data" (n_samples, n_ch), "channels" DataFrame, "clipped"}}"""
    d = sio.loadmat(str(path), squeeze_me=True, struct_as_record=False)
    out = {}
    for k, v in d.items():
        if k.startswith("__"):
            continue
        ch = pd.DataFrame(list(v.channels), columns=list(v.channelsColumns))
        out[k] = {"fs": int(v.Fs), "data": np.asarray(v.data), "channels": ch,
                  "clipped": int(v.clipped)}
    return out


def load_results(path: str | Path) -> pd.DataFrame:
    r = sio.loadmat(str(path), squeeze_me=True)["results"]
    return pd.DataFrame(r.tolist(), columns=["variant", "m"])


def frf_h1(x: np.ndarray, y: np.ndarray, fs: int, nperseg: int = 1024):
    """H1 estimator: Gxy / Gxx, plus coherence."""
    f, Gxx = signal.welch(x, fs=fs, nperseg=nperseg)
    _, Gxy = signal.csd(x, y, fs=fs, nperseg=nperseg)
    _, Cxy = signal.coherence(x, y, fs=fs, nperseg=nperseg)
    return f, Gxy / Gxx, Cxy


def build_frf_table(directory: str | Path, nperseg: int = 1024) -> pd.DataFrame:
    """One row per (file, trial, accelerometer channel)."""
    rows = []
    for fp in sorted(Path(directory).glob("R5_blind?.mat")):
        trials = load_blind(fp)
        res = load_results(fp.with_name(fp.stem + "_results.mat"))
        for i, name in enumerate(sorted(trials, key=lambda k: int(k[1:]))):  # B1..B9
            t = trials[name]
            names = t["channels"]["Name"].tolist()
            force = t["data"][:, names.index(FORCE)]
            for ch in ACCEL:
                f, H, coh = frf_h1(force, t["data"][:, names.index(ch)], t["fs"], nperseg)
                rows.append({"file": fp.stem, "trial": name, "channel": ch,
                             "variant": res.loc[i, "variant"], "m": res.loc[i, "m"],
                             "freq": f, "H": H, "coh": coh})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def feature_matrix(
    frf: pd.DataFrame,
    fmin: float = 5.0,
    fmax: float = 400.0,
    bin_width_hz: float = 4.0,
    channels: list[str] | None = None,
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """log10|H| averaged into fixed-width bands, concatenated across channels.

    Returns X (n_trials, n_features), meta (file, trial, variant, m), band centres.
    fmax defaults to 400 Hz to stay below the anti-alias roll-off at fs=1 kHz.
    """
    channels = channels or ACCEL
    f = frf["freq"].iloc[0]
    edges = np.arange(fmin, fmax + bin_width_hz, bin_width_hz)
    idx = np.digitize(f, edges) - 1
    valid = (idx >= 0) & (idx < len(edges) - 1)
    centres = (edges[:-1] + edges[1:]) / 2

    def bands(H: np.ndarray) -> np.ndarray:
        mag = np.log10(np.abs(H[valid]) + 1e-12)
        return np.bincount(idx[valid], weights=mag, minlength=len(centres)) / \
            np.maximum(np.bincount(idx[valid], minlength=len(centres)), 1)

    keys = ["file", "trial"]
    sub = frf[frf["channel"].isin(channels)]
    X, meta = [], []
    for (file, trial), g in sub.groupby(keys, sort=True):
        g = g.set_index("channel").loc[channels]
        X.append(np.concatenate([bands(h) for h in g["H"]]))
        meta.append({"file": file, "trial": trial,
                     "variant": g["variant"].iloc[0], "m": g["m"].iloc[0]})
    return np.vstack(X), pd.DataFrame(meta), centres


# ---------------------------------------------------------------------------
# Evaluation: leave-one-file-out variant classification
# ---------------------------------------------------------------------------


def _model(n_components: int) -> object:
    return make_pipeline(
        StandardScaler(),
        PCA(n_components=n_components),
        LogisticRegression(C=1.0, max_iter=5000),
    )


def evaluate(X: np.ndarray, meta: pd.DataFrame, n_components: int = 10) -> dict:
    """Leave-one-file-out variant classification (argmax)."""
    preds = []
    for held in sorted(meta["file"].unique()):
        tr = (meta["file"] != held).to_numpy()
        te = ~tr
        n_comp = min(n_components, tr.sum() - 1)
        clf = _model(n_comp).fit(X[tr], meta.loc[tr, "variant"])
        pred = clf.predict(X[te])
        te_meta = meta.loc[te].reset_index(drop=True)
        for i, r in te_meta.iterrows():
            preds.append({**r.to_dict(), "pred_variant": pred[i]})

    p = pd.DataFrame(preds)
    accuracy = float((p["variant"] == p["pred_variant"]).mean())
    per_file = p.groupby("file").apply(
        lambda g: float((g.variant == g.pred_variant).mean()), include_groups=False)
    return {"accuracy": accuracy, "per_file": per_file, "predictions": p}


def channel_ranking(frf: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """Variant accuracy using one accelerometer at a time."""
    out = []
    for ch in ACCEL:
        X, meta, _ = feature_matrix(frf, channels=[ch], **kwargs)
        r = evaluate(X, meta, n_components=5)
        out.append({"channel": ch, "accuracy": r["accuracy"]})
    return pd.DataFrame(out).sort_values("accuracy", ascending=False).reset_index(drop=True)
