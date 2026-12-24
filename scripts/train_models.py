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

from skia.baseline import importance, train_trees, tree_probs
from skia.config import CLASSES, MODEL_DIR
from skia.dataset import load_examples, split_mask
from skia.evaluate import finite, planet_auc, plot_confusion, plot_reliability, score
from skia.explain import save_background
from skia.pipeline import MODEL_FILE
from skia.train import KEPLER_FILE, macro_pr_auc, pretrain, train_ensemble
from skia.vetting import rule_based_class
from skia.views import SCALARS


def main(args):
    views, scalars, table, splits = load_examples()
    y = table["label"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).to_numpy("int64")
    masks = {n: split_mask(table, splits, n) for n in ("train", "val", "test", "holdout")}
    for name, m in masks.items():
        print(f"{name:8s}", dict(zip(CLASSES, np.bincount(y[m], minlength=4).tolist())))
    seeds, epochs = (1, 8) if args.quick else (args.seeds, 100)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    probs = {}   # model name -> probabilities for every row

    rules = [rule_based_class(dict(zip(SCALARS, map(float, row)))) for row in scalars]
    probs["rules"] = np.eye(4)[[CLASSES.index(c) for c in rules]]

    trees = train_trees(scalars, y, masks["train"])
    joblib.dump(trees, MODEL_DIR / "trees.joblib")
    probs["trees"] = tree_probs(trees, scalars)

    pretrained = {}
    if not args.no_pretrain:
        for arch in ("cnn", "transformer"):
            print(f"\nPretraining the {arch} on Kepler")
            pretrained[arch] = pretrain(arch, args.kepler, epochs=min(epochs, 60))

    plans = {"cnn": dict(arch="cnn")}
    if pretrained:
        plans["cnn_pretrained"] = dict(arch="cnn", pretrained=pretrained["cnn"])
    start = pretrained.get("cnn")
    plans["cnn_no_centroid"] = dict(arch="cnn", pretrained=start, hidden=("centroid",))
    plans["cnn_no_secondary"] = dict(arch="cnn", pretrained=start, hidden=("secondary",))
    plans["transformer"] = dict(arch="transformer", pretrained=pretrained.get("transformer"))

    ensembles = {}
    for name, plan in plans.items():
        print(f"\n{name}")
        ensembles[name] = train_ensemble(views, scalars, y, masks["train"], masks["val"],
                                         seeds=seeds, epochs=epochs, **plan)
        probs[name] = ensembles[name].predict(views, scalars)[0]

    val = {n: macro_pr_auc(y[masks["val"]], p[masks["val"]]) for n, p in probs.items()}
    # Ablations explain the model. They are not candidates for the app.
    best = max((n for n in ensembles if "_no_" not in n), key=val.get)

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
        "temperature": chosen.temperature, "ece_before_calibration": before["ece"],
        "models": results, "unexplained_false_positives": hard,
        "tree_importance": importance(trees, scalars[masks["val"]], y[masks["val"]]),
    }
    (MODEL_DIR / "metrics.json").write_text(json.dumps(finite(summary), indent=1, allow_nan=False) + "\n")
    out = table[["tic", "signal", "sector", "label", "source"]].copy()
    out[[f"p_{c}" for c in CLASSES]] = probs[best].round(4)
    out["split"] = np.select([split_mask(table, splits, n, labelled=False) for n in masks], list(masks), "")
    out.to_csv(MODEL_DIR / "predictions.csv", index=False)

    rows = []
    for name, r in results.items():
        t, h = r.get("test", {}), r.get("holdout", {})
        rows.append({"model": name, "val PR-AUC": r["val_macro_pr_auc"], "test macro-F1": t.get("macro_f1"),
                     "blend recall": t["per_class"]["blend"]["recall"] if t else None,
                     "planet AUC": t.get("planet_roc_auc"), "ECE": t.get("ece"),
                     "held-out sectors macro-F1": h.get("macro_f1")})
    print("\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"\nPublished to the app: {best}")
    if val["trees"] > val[best]:
        print("Note: the trees scored higher on validation than every network. Say so in the report.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--no-pretrain", action="store_true")
    parser.add_argument("--kepler", default=KEPLER_FILE, help="path or hf:// address of the Kepler set")
    main(parser.parse_args())
