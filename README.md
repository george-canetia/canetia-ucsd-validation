# UCSD Bridge Validation — Blind Shaker Tests

Novelty detection and classification on blind shaker-test data from a UCSD lab-scale truss bridge. Four blind files (`R5_blind1`–`R5_blind4`), each with 9 trials covering 3 structural variants (`R5a`, `R5b`, `R5c`) and 3 excitation points (`M4`, `M5`, `M6`).

## Notebooks

| Notebook | Approach | Summary |
|---|---|---|
| `BlindShakerLogReg.ipynb` | FRF + logistic regression | Supervised variant classifier using H1 frequency response features. Leave-one-file-out CV, 100% accuracy. |
| `BlindShakerCAE.ipynb` | Spectrogram + convolutional autoencoder | Unsupervised novelty detection. Trained on R5a baseline, scores trials by reconstruction error. AUROC 1.0, recall 1.0. |

Both notebooks select R5a training trials using the answer key (`_results.mat`) — oracle-assisted, not truly blind.

## Modules

- **`blind_shaker.py`** — Load blind `.mat` files, compute H1 FRFs, build feature matrices, leave-one-file-out evaluation.
- **`blind_cae.py`** — Spectrogram windowing, per-channel scaling, leave-one-file-out CAE training loop.
- **`model4_cae.py`** — Convolutional autoencoder architecture and spectrogram pipeline from the R3/R4 hammer-test work.
- **`load_ucsd.py`** — Loader for the labeled R3/R4 phase data.

## Setup

Runs on a SageMaker notebook instance with Python 3, TensorFlow 2.x, and a GPU.

```
pip install scipy scikit-learn pandas pyarrow
```

## Data

Not included in the repo. Place blind test files under `Blind Test (Shaker)/` and labeled phase data under `data/`.
