"""Score predictions the way the brief asks: per class, with uncertainty and calibration."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_fscore_support,
    roc_auc_score,
)

from .config import CLASSES

LABELS = np.arange(len(CLASSES))


def finite(value):
    """JSON has no NaN: write null instead."""
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return None if isinstance(value, float) and not np.isfinite(value) else value


def calibration_bins(y, probs, n=10):
    """Expected calibration error, and the points of the reliability diagram."""
    confidence, right = probs.max(1), probs.argmax(1) == y
    index = np.minimum((confidence * n).astype(int), n - 1)
    bins = [{"confidence": float(confidence[index == b].mean()),
             "accuracy": float(right[index == b].mean()), "count": int((index == b).sum())}
            for b in range(n) if (index == b).any()]
    return sum(b["count"] * abs(b["confidence"] - b["accuracy"]) for b in bins) / len(y), bins


def bootstrap(y, probs, tics, metric, n=500, seed=0):
    """95% interval from resampling STARS, since signals of one star are not independent."""
    rng = np.random.default_rng(seed)
    stars, inverse = np.unique(tics, return_inverse=True)
    rows_of = [np.flatnonzero(inverse == i) for i in range(len(stars))]
    scores = []
    for _ in range(n):
        rows = np.concatenate([rows_of[i] for i in rng.integers(0, len(stars), len(stars))])
        scores.append(metric(y[rows], probs[rows]))
    return [float(v) for v in np.nanpercentile(scores, [2.5, 97.5])]


def wilson(hits) -> dict:
    """Share, count and 95% Wilson interval."""
    n, z = len(hits), 1.96
    if not n:
        return {"share": None, "count": 0, "low": None, "high": None}
    p = float(np.mean(hits))
    middle, half = p + z * z / 2 / n, z * np.sqrt(p * (1 - p) / n + z * z / 4 / n**2)
    return {"share": round(p, 4), "count": n, "low": round((middle - half) / (1 + z * z / n), 4),
            "high": round((middle + half) / (1 + z * z / n), 4)}


def bootstrap_table(table, metric, n=1000, seed=0):
    """95% interval of metric(table) from resampling stars (column `tic`)."""
    rng = np.random.default_rng(seed)
    rows_of = [np.flatnonzero(table["tic"].to_numpy() == t) for t in table["tic"].unique()]
    got = [metric(table.iloc[np.concatenate([rows_of[i] for i in rng.integers(0, len(rows_of), len(rows_of))])])
           for _ in range(n)]
    return [round(float(v), 4) for v in np.percentile(got, [2.5, 97.5])]


def compare(y, probs, reference, tics, n=2000, seed=0) -> dict:
    """Macro-F1 of one model minus another on the SAME stars, with a 95% interval.

    Resampling the stars once for both models removes the luck of the draw they share, so
    this is a sharper test than checking whether two separate intervals overlap.
    """
    both = np.stack([probs, reference], axis=1)

    def difference(y, both):
        return macro_f1(y, both[:, 0]) - macro_f1(y, both[:, 1])

    return {"macro_f1_gain": float(difference(y, both)),
            "gain_95": bootstrap(y, both, tics, difference, n, seed)}


def macro_f1(y, probs):
    present = np.unique(y)
    return f1_score(y, probs.argmax(1), labels=present, average="macro", zero_division=0)


def planet_auc(y, probs):
    return roc_auc_score(y == 0, probs[:, 0]) if 0 < (y == 0).sum() < len(y) else np.nan


def score(y, probs, tics) -> dict:
    p, r, f, n = precision_recall_fscore_support(y, probs.argmax(1), labels=LABELS, zero_division=0)
    per_class = {}
    for k, name in enumerate(CLASSES):
        ap = average_precision_score(y == k, probs[:, k]) if n[k] else None
        per_class[name] = {"precision": float(p[k]), "recall": float(r[k]), "f1": float(f[k]),
                           "pr_auc": None if ap is None else float(ap), "count": int(n[k])}
    ece, bins = calibration_bins(y, probs)
    auc = planet_auc(y, probs)
    return {
        "n": len(y), "macro_f1": float(macro_f1(y, probs)),
        "macro_f1_95": bootstrap(y, probs, tics, macro_f1),
        "planet_roc_auc": None if np.isnan(auc) else float(auc),
        "planet_roc_auc_95": None if np.isnan(auc) else bootstrap(y, probs, tics, planet_auc),
        "per_class": per_class, "ece": float(ece), "reliability": bins,
        "confusion": confusion_matrix(y, probs.argmax(1), labels=LABELS).tolist(),
    }


def detection_summary(table) -> dict:
    """How often our own search found the catalogued signal, per class."""
    known = table[table["source"] != "quiet_star"]
    out = {}
    for label, g in known.groupby("label"):
        found = g["found"].fillna("")
        out[label] = {"signals": len(g), "right_period": float((found == "P").mean()),
                      "half_or_double": float(found.isin(["P/2", "2P"]).mean()),
                      "missed": float((found == "").mean())}
    hit = known[known["found"] == "P"]
    if len(hit):
        error = np.abs(hit["used_period_d"] / hit["period_d"] - 1)
        out["median_period_error_pct"] = float(100 * error.median())
    return out


def plot_confusion(matrix, path, title=""):
    m = np.array(matrix)
    fig, ax = plt.subplots(figsize=(4.6, 4.2), layout="constrained")
    ax.imshow(m / np.maximum(m.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(m):
        dark = v / max(m[i].sum(), 1) > 0.5
        ax.text(j, i, v, ha="center", va="center", color="white" if dark else "black")
    ax.set(xticks=LABELS, yticks=LABELS, xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted", ylabel="True", title=title)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_reliability(before, after, path):
    fig, ax = plt.subplots(figsize=(4.6, 4.2), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Perfect")
    for bins, name in ((before, "Before calibration"), (after, "After calibration")):
        ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-", label=name)
    ax.set(xlabel="Confidence", ylabel="Share correct", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.savefig(path, dpi=160)
    plt.close(fig)
