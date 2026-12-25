"""Train every model on the same frozen splits, then publish the best network.

    python scripts/train_models.py             everything (Kaggle GPU)
    python scripts/train_models.py --quick     one network each, few epochs, as a trial

Models are compared on VALIDATION. The test set and the held-out sectors are scored once,
at the end, for every row of the table, and never used to choose.
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd

from skia import confidence
from skia.baseline import importance, train_trees, tree_probs
from skia.config import CLASSES, MODEL_DIR
from skia.dataset import load_examples, split_mask
from skia.evaluate import compare, finite, planet_auc, plot_confusion, plot_reliability, score
from skia.explain import save_background
from skia.extra import add_extra, masks_without_extra
from skia.pipeline import MODEL_FILE
from skia.train import KEPLER_FILE, macro_pr_auc, pretrain, train_ensemble
from skia.vetting import rule_based_class
from skia.views import SCALARS


def main(args):
    views, scalars, table, splits = load_examples()
    first = len(table)   # rows after these are extra training data
    views, scalars, table, real, injected = add_extra(views, scalars, table, splits)
    y = table["label"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).to_numpy("int64")
    masks = masks_without_extra(table, splits, real | injected)
    # What each model may learn from. Validation, test and held-out stars never change.
    train_on = {"": masks["train"]}
    if real.any():
        train_on |= {"_more": masks["train"] | real, "_more_injected": masks["train"] | real | injected}
    for name, m in masks.items():
        print(f"{name:8s}", dict(zip(CLASSES, np.bincount(y[m], minlength=4).tolist())))
    for name, m in train_on.items():
        print(f"train{name:15s}", dict(zip(CLASSES, np.bincount(y[m], minlength=4).tolist())))
    seeds, epochs = (1, 8) if args.quick else (args.seeds, 100)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    probs = {}   # model name -> probabilities for every row

    rules = [rule_based_class(dict(zip(SCALARS, map(float, row)))) for row in scalars]
    probs["rules"] = np.eye(4)[[CLASSES.index(c) for c in rules]]

    for data, rows in train_on.items():
        fitted = train_trees(scalars, y, rows)
        probs[f"trees{data}"] = tree_probs(fitted, scalars)
        if not data:
            trees = fitted
    joblib.dump(trees, MODEL_DIR / "trees.joblib")

    pretrained = {}
    if not args.no_pretrain:
        for arch in ("cnn", "transformer"):
            print(f"\nPretraining the {arch} on Kepler")
            pretrained[arch] = pretrain(arch, args.kepler, epochs=min(epochs, 60))

    start = pretrained.get("cnn")
    best_cnn = "cnn_pretrained" if start else "cnn"
    plans = {"cnn": dict(arch="cnn")}
    plans |= {best_cnn + data: dict(arch="cnn", pretrained=start, data=data) for data in train_on}
    plans |= {"transformer" + data: dict(arch="transformer", pretrained=pretrained.get("transformer"),
                                         data=data) for data in train_on}

    ensembles = {}

    def run(name, data="", **plan):
        print(f"\n{name}")
        ensembles[name] = train_ensemble(views, scalars, y, train_on[data], masks["val"],
                                         seeds=seeds, epochs=epochs, **plan)
        probs[name] = ensembles[name].predict(views, scalars)[0]

    def on_validation(name):
        return macro_pr_auc(y[masks["val"]], probs[name][masks["val"]])

    for name, plan in plans.items():
        run(name, **plan)
    best = max(ensembles, key=on_validation)
    # Ablations explain the CNN. They are not candidates for the app.
    data = plans[max((n for n in plans if n.startswith("cnn")), key=on_validation)].get("data", "")
    for view in ("centroid", "secondary"):
        run(f"cnn_no_{view}", data, arch="cnn", pretrained=start, hidden=(view,))
    val = {n: on_validation(n) for n in probs}

    tics = table["tic"].to_numpy()
    results = {}
    for name, p in probs.items():
        results[name] = {"val_macro_pr_auc": val[name]}
        for part in ("test", "holdout"):
            m = masks[part]
            if m.any():
                results[name][part] = score(y[m], p[m], tics[m])

    # False positives nobody has explained: a hard, fair test that no label rule shaped.
    unexplained = (table["label"] == "fp_unspecified").to_numpy()
    planets = masks["test"] | masks["holdout"]
    planets &= y == 0
    hard = None
    if unexplained.any() and planets.any():
        rows = np.flatnonzero(unexplained | planets)
        truth = np.where(planets[rows], 0, 1)
        hard = {"planets": int(planets.sum()), "false_positives": int(unexplained.sum()),
                "planet_roc_auc": {n: float(planet_auc(truth, p[rows])) for n, p in probs.items()},
                "called_transit": {n: float((p[unexplained].argmax(1) == 0).mean()) for n, p in probs.items()}}

    # The gain from the extra data, each model against its twin trained on the first dataset.
    gains = {}
    for name in probs:
        twin = name.removesuffix("_injected").removesuffix("_more")
        if twin != name:
            parts = {"test": masks["test"], "holdout": masks["holdout"],
                     "both": masks["test"] | masks["holdout"]}
            gains[name] = {part: compare(y[m], probs[name][m], probs[twin][m], tics[m])
                           for part, m in parts.items() if m.any()}

    chosen, test = ensembles[best], masks["test"]
    chosen.info |= {"name": best, "holdout_sectors": splits["holdout_sectors"]}
    chosen.save(MODEL_DIR / MODEL_FILE)
    save_background(views, scalars, y, masks["train"])  # what the app's explanations compare with
    raw = chosen.predict({k: v[test] for k, v in views.items()}, scalars[test], calibrated=False)[0]
    before = score(y[test], raw, tics[test])
    after = results[best]["test"]
    plot_confusion(after["confusion"], MODEL_DIR / "confusion_test.png", "Test stars")
    plot_reliability(before["reliability"], after["reliability"], MODEL_DIR / "reliability.png")

    summary = {
        "published": best, "quick_trial": args.quick, "holdout_sectors": splits["holdout_sectors"],
        "counts": {n: dict(zip(CLASSES, np.bincount(y[m], minlength=4).tolist())) for n, m in masks.items()},
        "train_counts": {f"train{n}": dict(zip(CLASSES, np.bincount(y[m], minlength=4).tolist()))
                         for n, m in train_on.items()},
        "gain_from_extra_data": gains,
        "temperature": chosen.temperature, "ece_before_calibration": before["ece"],
        "models": results, "unexplained_false_positives": hard,
        "tree_importance": importance(trees, scalars[masks["val"]], y[masks["val"]]),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(finite(summary), indent=1, allow_nan=False) + "\n")
    out = table[["tic", "signal", "sector", "label", "source"]].copy()
    out[[f"p_{c}" for c in CLASSES]] = probs[best].round(4)
    out["split"] = np.select([split_mask(table, splits, n, labelled=False) for n in masks], list(masks), "")
    out = out[:first]
    out.to_csv(MODEL_DIR / "predictions.csv", index=False)
    sure = confidence.save(out, MODEL_DIR / MODEL_FILE)  # when the app may say "not sure"

    rows = []
    for name, r in results.items():
        t, h = r.get("test", {}), r.get("holdout", {})
        rows.append({"model": name, "val PR-AUC": r["val_macro_pr_auc"], "test macro-F1": t.get("macro_f1"),
                     "blend recall": t["per_class"]["blend"]["recall"] if t else None,
                     "planet AUC": t.get("planet_roc_auc"), "ECE": t.get("ece"),
                     "held-out sectors macro-F1": h.get("macro_f1")})
    print("\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    for name, parts in gains.items():
        for part, g in parts.items():
            low, high = g["gain_95"]
            print(f"{name:28s} {part:8s} macro-F1 {g['macro_f1_gain']:+.3f} ({low:+.3f} to {high:+.3f})")
    print(f"\nPublished to the app: {best}. It names a class from confidence {sure['threshold']}.")
    if max(v for n, v in val.items() if n.startswith("trees")) > val[best]:
        print("Note: the trees scored higher on validation than every network. Say so in the report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--no-pretrain", action="store_true")
    parser.add_argument("--kepler", default=KEPLER_FILE, help="path or hf:// address of the Kepler set")
    main(parser.parse_args())
