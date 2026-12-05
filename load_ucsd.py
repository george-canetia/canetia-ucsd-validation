"""Load UCSD hammer-test .mat files into a labeled dataset.

Layout expected:
    root/R3a/M1.mat ... root/R4b/M6.mat
    each file holds structs T1..T6, one strike each:
        data (samples, 9): hammer + 8 accelerometers, column order given by `channels`

Returns
    X       (n_records, n_samples, 8)  accelerometers, columns in SENSORS order
    hammer  (n_records, n_samples)     hammer force channel
    meta    DataFrame: R, M, T, Fs, clipped  (one row per record, aligned with X)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

SENSORS = ["A", "B", "C", "D", "E", "G", "H", "R"]  # fixed order; files store them shuffled


def _record(rec: dict) -> tuple[np.ndarray, np.ndarray]:
    names = [row[-1] for row in rec["channels"]]  # last column = 'Name'
    idx = {name: i for i, name in enumerate(names)}
    data = np.asarray(rec["data"], dtype=np.float32)
    return data[:, [idx[s] for s in SENSORS]], data[:, idx["hammer"]]


def _struct_keys(mat: dict, prefix: str) -> list[str]:
    """Keys like T1..T6 or B1..B24, sorted numerically (B2 before B10)."""
    keys = [k for k in mat if k.startswith(prefix) and k[len(prefix):].isdigit()]
    return sorted(keys, key=lambda k: int(k[len(prefix):]))


def load_file(path: str | Path, prefix: str = "T") -> tuple[list[np.ndarray], list[np.ndarray], list[dict]]:
    """Load one .mat file: one entry per recording struct (T1..T6 by default)."""
    path = Path(path)
    mat = loadmat(path, simplify_cells=True)
    X, H, rows = [], [], []
    for key in _struct_keys(mat, prefix):
        rec = mat[key]
        accel, hammer = _record(rec)
        X.append(accel)
        H.append(hammer)
        rows.append({"file": path.name, "R": path.parent.name, "M": path.stem.split("_")[-1], "T": key,
                     "Fs": rec["Fs"], "clipped": bool(rec["clipped"])})
    return X, H, rows


def load_blind(path: str | Path, key_path: str | Path | None = None) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Load a blind-test file (B1..B24). If key_path (results.mat) is given,
    row i of the key is attached as the true R and M of recording B{i+1}."""
    X, H, rows = load_file(path, prefix="B")
    meta = pd.DataFrame(rows).drop(columns=["R", "M"]).rename(columns={"T": "B"})
    if key_path is not None:
        key = pd.DataFrame(loadmat(key_path, squeeze_me=True)["results"], columns=["R_true", "M_true"])
        if len(key) != len(meta):
            raise ValueError(f"key has {len(key)} rows, blind file has {len(meta)} recordings")
        meta = pd.concat([meta, key], axis=1)
    return np.stack(X), np.stack(H), meta


def load_ucsd(root: str | Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    X, H, rows = [], [], []
    for path in sorted(Path(root).glob("R*/*M[0-9]*.mat")):
        x, h, r = load_file(path)
        X.extend(x)
        H.extend(h)
        rows.extend(r)
    return np.stack(X), np.stack(H), pd.DataFrame(rows)


if __name__ == "__main__":
    import sys

    X, hammer, meta = load_ucsd(sys.argv[1] if len(sys.argv) > 1 else ".")
    print("X", X.shape, "| hammer", hammer.shape)
    print(pd.crosstab(meta["R"], meta["M"]))
    print("clipped records:", int(meta["clipped"].sum()))
