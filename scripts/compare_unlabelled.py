"""Does pretraining on unlabelled light curves help? Every network on the same frozen stars.

    python scripts/compare_unlabelled.py             everything
    python scripts/compare_unlabelled.py --quick     one network each, few epochs, as a trial
    python scripts/compare_unlabelled.py --pretrain-only     stop before the labelled data is needed

Finished networks are reused, so delete models/unlabelled/*.pt to start afresh. On a CPU, run
--train-only once per architecture side by side (--archs cnn, and so on), then the script itself.

Needs the labelled dataset (examples.npz) and the signals from build_unlabelled.py. Writes to
models/unlabelled/ and NEVER replaces the app's model.

The rule for replacing it was fixed before any score was seen. On the test and unseen-sector
stars together, the network with the best VALIDATION score must beat the app's model by more than
chance (the whole 95% range of the gain above zero), and it must not call more than 2 points more
of the unexplained false positives transits.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

from skia.config import CLASSES, MODEL_DIR
from skia.dataset import load_examples, split_mask
from skia.evaluate import compare, finite, planet_auc, score
from skia.masked import pretrain_unlabelled
from skia.train import KEPLER_FILE, Ensemble, Scaler, load_kepler, macro_pr_auc, pretrain, train_ensemble
from skia.unlabelled import FROZEN_SPLITS, FROZEN_TABLE, load_unlabelled
from skia.views import SCALARS

OUT = MODEL_DIR / "unlabelled"
LIVE = "live"
SHALLOW = 0.005
MOST_EXTRA_FALSE_PLANETS = 0.02


def read_kepler(path):
    """The Kepler set, or a compact copy of it saved as an .npz file."""
    if not str(path).endswith(".npz"):
        return load_kepler(path)
    with np.load(path, allow_pickle=False) as f:
        return {k[5:]: f[k] for k in f.files if k.startswith("view_")}, f["y"], f["stars"].astype(str)


def frozen_labels(table: pd.DataFrame) -> pd.DataFrame:
    """The labels and splits of the published model, whatever the label rules say today."""
    frozen = pd.read_csv(FROZEN_TABLE)
    merged = table.drop(columns=["label", "source"]).merge(
        frozen[["tic", "signal", "sector", "label", "source"]], how="left",
        on=["tic", "signal", "sector"], validate="one_to_one")
    if len(merged) != len(table) or merged["label"].isna().any():
        raise SystemExit("examples.csv does not hold the same signals as models/predictions.csv")
    return merged


def learn_without_labels(archs, epochs) -> dict:
    """Pretrain each architecture, or read back a finished one."""
    signals, learned = None, {}
    for arch in archs:
        path = OUT / f"unlabelled_{arch}.pt"
        notes = path.with_suffix(".json")
        if notes.exists():
            with np.load(path.with_suffix(".scaler.npz")) as f:
                scaler = Scaler(f["mean"], f["std"])
            learned[arch] = json.loads(notes.read_text()) | {"path": path, "scaler": scaler}
            continue
        signals = signals or load_unlabelled()
        print(f"\nPretraining the {arch} on {len(signals[2])} unlabelled TESS signals", flush=True)
        start = time.time()
        r = pretrain_unlabelled(arch, *signals, path, epochs=epochs,
                                lr=5e-4 if arch == "transformer_large" else 1e-3)
        numbers = {k: v for k, v in r.items() if k not in ("path", "scaler")}
        notes.write_text(json.dumps(numbers | {"seconds": round(time.time() - start)}) + "\n")
        learned[arch] = r
    return learned


def main(args):
    global OUT
    if args.quick:   # a trial must not leave networks that the full run would reuse
        OUT = OUT / "quick"
    archs = args.archs.split(",")
    OUT.mkdir(parents=True, exist_ok=True)
    learned = learn_without_labels(archs, 6 if args.quick else args.pretrain_epochs)
    if args.pretrain_only:
        return
    views, scalars, table, _ = load_examples()
    table, splits = frozen_labels(table), json.loads(FROZEN_SPLITS.read_text())
    y = table["label"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).to_numpy("int64")
    masks = {n: split_mask(table, splits, n) for n in ("train", "val", "test", "holdout")}
    tics = table["tic"].to_numpy()
    seeds, epochs = (1, 6) if args.quick else (args.seeds, 100)
    kepler = read_kepler(args.kepler)

    plans = {}
    for arch in archs:
        free, own = learned[arch]["path"], dict(unlabelled=True, scaler=learned[arch]["scaler"])
        print(f"\nPretraining the {arch} on Kepler, from nothing and from the unlabelled network")
        known, both = OUT / f"kepler_{arch}.pt", OUT / f"both_{arch}.pt"
        for path, start in ((known, None), (both, free)):
            if not path.exists():
                pretrain(arch, out=path, epochs=min(epochs, 60), kepler=kepler, start=start)
        plans |= {
            arch: dict(arch=arch, pretrained=known),      # today's recipe, the twin of the rest
            f"{arch}_unlabelled": dict(arch=arch, pretrained=free, lr_pretrained=2.5e-4, **own),
            f"{arch}_unlabelled_kepler": dict(arch=arch, pretrained=both, **own)}

    live = Ensemble.load(MODEL_DIR / "skia.pt")
    probs, ensembles = {LIVE: live.predict(views, scalars)[0]}, {}
    for name, plan in plans.items():
        if args.recipe not in (None, name):
            continue
        print(f"\n{name}")
        path = OUT / f"ensemble_{name}.pt"
        if not path.exists():
            train_ensemble(views, scalars, y, masks["train"], masks["val"], seeds=seeds, epochs=epochs,
                           **plan).save(path)
        ensembles[name] = Ensemble.load(path)
        probs[name] = ensembles[name].predict(views, scalars)[0]
    if args.train_only:
        return
    val = {n: macro_pr_auc(y[masks["val"]], p[masks["val"]]) for n, p in probs.items()}
    candidates = [n for n in plans if "_unlabelled" in n]
    best = max(candidates, key=val.get)

    parts = {"test": masks["test"], "holdout": masks["holdout"], "both": masks["test"] | masks["holdout"]}
    unexplained = (table["label"] == "fp_unspecified").to_numpy()
    planets = parts["both"] & (y == 0)
    hard = np.flatnonzero(unexplained | planets)
    truth = np.where(planets[hard], 0, 1)
    shallow = masks["holdout"] & (y == 0) & (10 ** scalars[:, SCALARS.index("log_depth")] / 1e6 < SHALLOW)

    results = {}
    for name, p in probs.items():
        r = {"val_macro_pr_auc": val[name]}
        r |= {part: score(y[m], p[m], tics[m]) for part, m in parts.items() if part != "both"}
        r["unexplained_called_transit"] = float((p[unexplained].argmax(1) == 0).mean())
        r["unexplained_planet_roc_auc"] = float(planet_auc(truth, p[hard]))
        r["shallow_transits_found_in_unseen_sectors"] = [int((p[shallow].argmax(1) == 0).sum()), int(shallow.sum())]
        if name != LIVE:
            r["gain_on_live"] = {k: compare(y[m], p[m], probs[LIVE][m], tics[m]) for k, m in parts.items()}
        twin = name.split("_unlabelled")[0]
        if name in candidates:
            r["gain_on_twin"] = {k: compare(y[m], p[m], probs[twin][m], tics[m]) for k, m in parts.items()}
        results[name] = r

    gain = results[best]["gain_on_live"]["both"]
    extra = results[best]["unexplained_called_transit"] - results[LIVE]["unexplained_called_transit"]
    better = gain["gain_95"][0] > 0 and extra <= MOST_EXTRA_FALSE_PLANETS
    ensembles[best].info |= {"name": best, "holdout_sectors": splits["holdout_sectors"]}
    ensembles[best].save(OUT / "skia.pt")

    summary = {"quick_trial": args.quick, "best_on_validation": best, "replace_live_model": bool(better),
               "unlabelled": {a: {k: v for k, v in d.items() if k not in ("path", "scaler")} for a, d in learned.items()},
               "models": results}
    (OUT / "metrics.json").write_text(json.dumps(finite(summary), indent=1, allow_nan=False) + "\n")
    out = table[["tic", "signal", "sector", "label"]].copy()
    out[[f"p_{c}" for c in CLASSES]] = probs[best].round(4)
    out.to_csv(OUT / "predictions.csv", index=False)

    rows = [{"model": n, "val PR-AUC": r["val_macro_pr_auc"], "test F1": r["test"]["macro_f1"],
             "unseen F1": r["holdout"]["macro_f1"], "unexplained called transit": r["unexplained_called_transit"],
             "shallow found": "{} of {}".format(*r["shallow_transits_found_in_unseen_sectors"]),
             "gain on live": r.get("gain_on_live", {}).get("both", {}).get("macro_f1_gain"),
             "95% range": "{:+.3f} to {:+.3f}".format(*r["gain_on_live"]["both"]["gain_95"]) if n != LIVE else ""}
            for n, r in results.items()]
    print("\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"\nBest on validation: {best}. Replace the app's model? {'YES' if better else 'NO'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--pretrain-only", action="store_true")
    parser.add_argument("--train-only", action="store_true", help="save the networks but score nothing")
    parser.add_argument("--recipe", help="with --train-only: just this one")
    parser.add_argument("--pretrain-epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--archs", default="cnn,transformer,transformer_large")
    parser.add_argument("--kepler", default=KEPLER_FILE, help="the Kepler set: a path, hf:// address or .npz copy")
    args = parser.parse_args()
    if args.recipe and not args.train_only:
        parser.error("--recipe needs --train-only")
    main(args)
