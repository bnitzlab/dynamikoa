"""Fit three logistic regressions per model from saved training scores."""

import hashlib
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

WEIGHTS = Path("results/weights")


def train(folder, digest):
    features, labels = [], []
    for start in range(0, 6000, 100):
        with np.load(folder / "train" / f"{start:04}.npz") as f:
            assert f["input_sha256"] == digest and f["split"] == "train" and f["start"] == start
            columns = np.column_stack((f["layer"], f["head"]))
            if start == 0:
                heads = columns
            assert np.array_equal(heads, columns)
            features.append(np.column_stack((f["top5"], f["coverage"])))
            y = np.zeros(len(features[-1]), dtype=np.int8)
            y[f["offsets"][:-1] + f["target"]] = 1
            labels.append(y)

    x, y = np.vstack(features), np.concatenate(labels)
    del features
    assert y.sum() == 6000
    scaler = StandardScaler(copy=False).fit(x)
    x = scaler.transform(x)
    weights = dict(heads=heads, mean=scaler.mean_, scale=scaler.scale_)
    top5, coverage = np.hsplit(x, 2)
    for name, data in [("top5", top5), ("coverage", coverage), ("mixed", x)]:
        fit = LogisticRegression(C=0.01, tol=1e-7, max_iter=1500).fit(data, y)
        weights[name] = fit.coef_[0]
        weights[name + "_intercept"] = fit.intercept_[0]
        print(folder.name, name, fit.n_iter_[0], "iterations", flush=True)
    np.savez(WEIGHTS / f"{folder.name}.npz", **weights)


if __name__ == "__main__":
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    with open("data/train.jsonl", "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    for folder in map(Path, sys.argv[1:]):
        train(folder, digest)
