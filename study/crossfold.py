"""Independent single-target adaptation of Fisch et al., Appendix D, Algorithms 1-3."""
import csv
import os
import subprocess
from io import StringIO
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

RUNS = Path("runs")


def load(path):
    with path.open() as f:
        reader = csv.reader(f)
        names = next(reader)[1:]
        rows = sorted(reader)
    return names, np.array([r[1:] for r in rows], dtype=float).T


def estimate(anchors, y, idx):
    # Each of ten masks has the same observed anchors and a distinct target row.
    n, size = len(idx), len(y)
    folds = np.arange(n) % 10
    train = np.zeros((10, size), dtype=bool)
    train[:, idx] = folds != np.arange(10)[:, None]
    completed = np.where(train, y, (train @ y / train.sum(axis=1))[:, None])
    m = len(anchors)
    gram = np.empty((10, m + 1, m + 1))
    gram[:, :-1, :-1] = anchors @ anchors.T
    for rank in (1, 2, 4, 8, 16, 16, 16, 16):
        if rank >= m + 1:
            break  # Full-rank projection is the identity.
        gram[:, -1, :-1] = gram[:, :-1, -1] = completed @ anchors.T
        gram[:, -1, -1] = (completed**2).sum(axis=1)
        u = np.linalg.eigh(gram)[1][:, :, -rank:]
        # Only the target row of U_r U_r^T S needs to be updated.
        projection = (u[:, -1:, :] * u).sum(axis=2)
        fitted = projection[:, :-1] @ anchors + projection[:, -1:] * completed
        completed = np.where(train, y, fitted)
    pred = completed.mean(axis=0)
    pred[idx] = completed[folds, idx]
    cov = (y[idx] - y[idx].mean()) @ pred[idx] / (n - 1)
    variance = pred.var(ddof=1)
    scale = cov / variance if variance > 1e-14 else 0
    return y[idx].mean() - scale * (pred[idx].mean() - pred.mean())


def paired(part, out):
    _, history = load(RUNS / f"{part}-history.csv")
    names, test = load(RUNS / f"{part}-test.csv")
    size = test.shape[1]
    # Same groups as Rust, ties broken by ID. Only t is taken from the CLI.
    raw = subprocess.check_output(["target/release/verdict-cap", "guard",
                                   RUNS / f"{part}-history.csv", "31", "800"],
                                  text=True)
    plan = list(csv.DictReader(StringIO(raw)))
    if len(plan) != 32:
        raise ValueError("this study assumes 32 tasks")
    t = float(plan[0]["t"])
    groups = history.sum(axis=0).argsort(kind="stable").argsort() // (size // 4)
    rng = np.random.default_rng(6793)
    indices = [rng.choice(size, 32, replace=False) for _ in range(256)]
    for name, y in zip(names, test):
        errors = []
        for idx in indices:
            k = np.bincount(groups[idx], minlength=4)
            weights = 1 / (1 + t * (k[groups[idx]] - 1))
            # Only sampled target values enter the cross-fold estimator.
            masked = np.zeros_like(y)
            masked[idx] = y[idx]
            est = estimate(history, masked, idx)
            errors.append(np.array([est, np.average(y[idx], weights=weights),
                                    y[idx].mean()]) - y.mean())
        for method, e in zip(("crossfold", "guard", "plain"), np.array(errors).T):
            out.writerow([part, name, method, len(e), np.sqrt(np.mean(e**2)), e.mean(),
                          np.mean(np.abs(e))])
    print(part, "paired cross-fold replay complete", flush=True)


if __name__ == "__main__":
    with (RUNS / "crossfold.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "agent", "method", "draws", "rmse", "bias", "mae"])
        for split in ("lite", "verified", "multilingual"):
            paired(split, writer)
