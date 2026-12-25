"""When may Skia name a class, and when should it say "not sure"?

One number decides: the confidence (highest class probability) an answer needs. It is the
lowest at which the answers given to VALIDATION stars are right at least 95% of the time.
Test stars and unseen sectors then show what that rule is worth. They never set it.
"""

import hashlib
import json

import numpy as np

from .config import CLASSES, MODEL_DIR

FILE = "confidence.json"
TARGET = 0.95
FEWEST = 50  # answers needed before a share of right ones means anything
EDGES = (0, 0.6, 0.8, 0.9, 0.95, 1)  # uneven, because most answers are above 0.9


def model_id(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:10]


def choose_threshold(right, confidence, target=TARGET) -> float | None:
    """The lowest confidence where the answers given meet the target, or None if none does."""
    for t in np.arange(25, 100) / 100:
        given = confidence >= t
        if given.sum() < FEWEST:
            return None
        if right[given].mean() >= target:
            return float(t)
    return None


def _share_right(right, _probs):
    return right.mean() if len(right) else np.nan


def assess(y, probs, tics, threshold: float) -> dict:
    """How often answers are right: all of them, those given, and those held back."""
    from .evaluate import bootstrap  # here, because the app only loads the saved report

    confidence, right = probs.max(1), probs.argmax(1) == y
    given = confidence >= threshold

    def part(rows):
        if not rows.any():
            return {"count": 0, "right": None, "right_95": None}
        return {"count": int(rows.sum()), "right": float(right[rows].mean()),
                "right_95": bootstrap(right[rows], probs[rows], tics[rows], _share_right)}

    bins = []
    for low, high in zip(EDGES, EDGES[1:]):
        rows = (confidence >= low) & ((confidence < high) | (high == 1))
        if rows.any():
            bins.append({"from": low, "to": high, "said": float(confidence[rows].mean()), **part(rows)})
    return {
        "all": part(np.ones(len(y), bool)), "given": part(given), "held_back": part(~given),
        "share_given": float(given.mean()), "bins": bins,
        "share_given_by_class": {c: float(given[y == k].mean()) for k, c in enumerate(CLASSES) if (y == k).any()},
    }


def report(predictions, model: str) -> dict:
    """Everything from a predictions.csv: the threshold and how it does on stars never used."""
    from .evaluate import finite

    probs = predictions[[f"p_{c}" for c in CLASSES]].to_numpy()
    label, split = predictions["label"].to_numpy(), predictions["split"].to_numpy()
    y = np.array([CLASSES.index(v) if v in CLASSES else -1 for v in label])
    tics = predictions["tic"].to_numpy()
    val = (split == "val") & (y >= 0)
    threshold = choose_threshold(probs[val].argmax(1) == y[val], probs[val].max(1))
    out = {"model": model, "target": TARGET, "threshold": threshold, "chosen_on": int(val.sum())}
    if threshold is None:
        return out
    for part in ("val", "test", "holdout"):
        rows = (split == part) & (y >= 0)
        if rows.any():
            out[part] = assess(y[rows], probs[rows], tics[rows], threshold)
    unexplained = label == "fp_unspecified"
    if unexplained.any():
        transit = unexplained & (probs.argmax(1) == 0)
        out["unexplained_false_positives"] = {
            "count": int(unexplained.sum()), "called_transit": int(transit.sum()),
            "called_transit_and_sure": int((transit & (probs.max(1) >= threshold)).sum())}
    return finite(out)


def save(predictions, model_path) -> dict:
    """Write confidence.json next to the model it belongs to."""
    out = report(predictions, model_id(model_path))
    (model_path.parent / FILE).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    return out


def load(model_path=None) -> dict | None:
    """The saved report, or None when it is missing or belongs to another model."""
    model_path = model_path or MODEL_DIR / "skia.pt"
    path = model_path.parent / FILE
    if not path.exists() or not model_path.exists():
        return None
    out = json.loads(path.read_text())
    return out if out["model"] == model_id(model_path) else None
