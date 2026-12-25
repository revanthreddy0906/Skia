"""Train on combined sectors, and compare with the single-sector model on unseen stars.

    python scripts/train_sectors.py            everything (CPU is enough)
    python scripts/train_sectors.py --quick    one network each, few epochs, as a trial

Needs examples.npz (build_dataset.py) and sectors.npz (build_sector_dataset.py). Writes to
models/sectors/, and to models/skia_sectors.pt if the rule below is met. Never touches models/skia.pt.

What is compared: signals the combined search would SHOW (believable, power 7.5 or more) in test
and held-out stars. The opponent is the app as it is: the single-sector model asked about each
clear sector and averaged, or about the joined data when fewer than two sectors are clear.
A signal is "faint" when fewer than two sectors are clear.

The rule, fixed before any score was seen. The candidate is the plan with the best validation
macro PR-AUC.
    Faint signals: use it if its log loss is lower by more than chance (whole 95% range of the
    gain above zero, stars resampled) AND it calls at most 2 points more of the false signals
    transits. False signals are quiet stars' own dips and false positives nobody has explained.
    Clear signals: use it instead of the averaging only if its macro F1 on the REAL ones is
    higher by more than chance. Otherwise the averaging stays.
"""

import argparse
import json

import numpy as np
import pandas as pd

from skia import confidence
from skia.config import CLASSES, EXAMPLE_DIR, MODEL_DIR
from skia.dataset import EXAMPLES, TABLE, load_arrays
from skia.evaluate import bootstrap, compare, finite, score
from skia.extra import load_frozen
from skia.multisector import MIN_POWER
from skia.pipeline import SECTOR_MODEL_FILE
from skia.train import KEPLER_FILE, macro_pr_auc, pretrain, train_ensemble

OUT = MODEL_DIR / "sectors"
MOST_EXTRA_FALSE_PLANETS = 0.02


def number(labels):
    return labels.map({c: i for i, c in enumerate(CLASSES)}).fillna(-1).to_numpy("int64")


def row_loss(y, probs):
    return -np.log(np.clip(probs[np.arange(len(y)), y], 1e-4, 1))


def loss_gain(y, new, old, tics) -> dict:
    """How much lower the log loss of `new` is, with a 95% range from resampling stars."""
    both = np.stack([row_loss(y, new), row_loss(y, old)], axis=1)

    def gain(_, b):
        return float((b[:, 1] - b[:, 0]).mean())

    return {"new": float(both[:, 0].mean()), "old": float(both[:, 1].mean()),
            "gain": gain(y, both), "gain_95": bootstrap(y, both, tics, gain, 2000)}


def load_all():
    """Single-sector rows first, then combined ones: (views, scalars, table)."""
    views, scalars = load_arrays(EXAMPLES)
    table = pd.read_csv(EXAMPLE_DIR / TABLE)
    _, frozen = load_frozen()
    keys = ["tic", "signal", "sector"]
    table = table.drop(columns=["label", "source"]).merge(
        frozen[[*keys, "label", "source", "split"]], how="left", on=keys, validate="one_to_one")
    if table["label"].isna().any():
        raise SystemExit("examples.csv does not hold the same signals as models/predictions.csv")
    more_views, more_scalars = load_arrays("sectors.npz")
    more = pd.read_csv(EXAMPLE_DIR / "sectors.csv")
    table = pd.concat([table.assign(kind="single"), more], ignore_index=True)
    return ({k: np.concatenate([v, more_views[k]]) for k, v in views.items()},
            np.concatenate([scalars, more_scalars]), table)


def main(args):
    views, scalars, table = load_all()
    y, tics = number(table["label"]), table["tic"].to_numpy()
    split, kind = table["split"].to_numpy(), table["kind"].to_numpy()
    joined = kind != "single"
    shown = joined & (table["power"] >= MIN_POWER).to_numpy() & (table["believable"] == True).to_numpy()  # noqa: E712
    unseen = np.isin(split, ["test", "holdout"])
    known = y >= 0
    val = (split == "val") & shown & known
    learn = (split == "train") & known
    if set(tics[learn]) & set(tics[(unseen | val)]):
        raise SystemExit("A star is on both sides of the split")
    clear = (table["clear_sectors"] >= 2).to_numpy()

    seeds, epochs = (1, 6) if args.quick else (args.seeds, 100)
    OUT.mkdir(parents=True, exist_ok=True)
    start = pretrain("cnn", args.kepler, out=OUT / "kepler_cnn.pt", epochs=min(epochs, 60))
    plans = {"combined_only": learn & joined, "single_and_combined": learn,
             "without_made_up": learn & np.isin(kind, ["single", "real"])}
    ensembles, probs = {}, {}
    for name in ("app", "joined"):   # the single-sector model, as saved by build_sector_dataset.py
        probs[name] = table[[f"{name}_{c}" for c in CLASSES]].to_numpy(float)
    for name, rows in plans.items():
        print(f"\n{name}: {dict(zip(CLASSES, np.bincount(y[rows], minlength=4).tolist()))}", flush=True)
        ensembles[name] = train_ensemble(views, scalars, y, rows, val, arch="cnn", pretrained=start,
                                         seeds=seeds, epochs=epochs)
        probs[name] = ensembles[name].predict(views, scalars)[0]
    on_val = {n: macro_pr_auc(y[val], p[val]) for n, p in probs.items()}
    best = max(plans, key=on_val.get)

    real, look = kind == "real", unseen & shown
    parts = {"faint": look & known & ~clear, "faint_real": look & known & ~clear & real,
             "faint_without_copies": look & known & ~clear & (kind != "faded"),
             "clear_real": look & known & clear & real, "all": look & known}
    false = {"quiet stars' own dips": look & (kind == "nothing"),
             "unexplained false positives": look & (table["label"] == "fp_unspecified").to_numpy()}
    false["both"] = false["quiet stars' own dips"] | false["unexplained false positives"]
    hidden = look & (kind == "planet")
    results = {}
    for name, p in probs.items():
        r = {"val_macro_pr_auc": on_val[name]}
        for part, m in parts.items():
            r[part] = score(y[m], p[m], tics[m]) | {"log_loss": float(row_loss(y[m], p[m]).mean())}
            if name != "app":
                r[part] |= {"loss_gain_on_app": loss_gain(y[m], p[m], probs["app"][m], tics[m]),
                            "f1_gain_on_app": compare(y[m], p[m], probs["app"][m], tics[m])}
        r["false_called_transit"] = {k: [int((p[m].argmax(1) == 0).sum()), int(m.sum())] for k, m in false.items()}
        r["hidden_planets_called_transit"] = {
            size: [int((p[m].argmax(1) == 0).sum()), int(m.sum())]
            for size, low, high in (("1-1.5", 1, 1.5), ("1.5-2", 1.5, 2), ("2-3", 2, 3), ("3-4", 3, 4.01))
            if (m := hidden & table["radius_earth"].between(low, high, inclusive="left").to_numpy()).any()}
        results[name] = r

    def share(name):
        n, total = results[name]["false_called_transit"]["both"]
        return n / max(total, 1)

    extra = share(best) - share("app")
    for_faint = results[best]["faint"]["loss_gain_on_app"]["gain_95"][0] > 0 and extra <= MOST_EXTRA_FALSE_PLANETS
    for_clear = results[best]["clear_real"]["f1_gain_on_app"]["gain_95"][0] > 0
    ensembles[best].info |= {"name": best, "learned_from": "combined sectors"}
    ensembles[best].save(OUT / "skia_sectors.pt")
    if for_faint and not args.quick:
        ensembles[best].save(MODEL_DIR / SECTOR_MODEL_FILE)   # what the app uses for faint dips
    faint_val = val & ~clear
    p = probs[best][faint_val]
    sure = confidence.choose_threshold(p.argmax(1) == y[faint_val], p.max(1))
    summary = {"quick_trial": args.quick, "best_on_validation": best, "temperature": ensembles[best].temperature,
               "extra_false_planets": extra, "use_for_faint": bool(for_faint), "use_for_clear": bool(for_clear),
               "faint_validation_signals": int(faint_val.sum()), "sure_from_for_faint": sure,
               "training": {n: dict(zip(CLASSES, np.bincount(y[m], minlength=4).tolist())) for n, m in plans.items()},
               "models": results}
    (OUT / "metrics.json").write_text(json.dumps(finite(summary), indent=1, allow_nan=False) + "\n")
    keep = table[joined][["tic", "signal", "kind", "label", "split", "variant", "n_sectors", "power", "believable",
                          "clear_sectors", "best_single_snr", "radius_earth", "depth"]].copy()
    for name in ("app", best):
        keep[[f"{'new' if name == best else name}_{c}" for c in CLASSES]] = probs[name][joined].round(4)
    keep[unseen[joined] & shown[joined]].round(6).to_csv(OUT / "predictions.csv", index=False)

    for part in parts:
        rows = [{"model": n, "n": r[part]["n"], "macro F1": r[part]["macro_f1"], "log loss": r[part]["log_loss"],
                 "calibration error": r[part]["ece"],
                 "loss gain 95%": "{:+.3f} to {:+.3f}".format(*r[part]["loss_gain_on_app"]["gain_95"]) if n != "app" else "",
                 "F1 gain 95%": "{:+.3f} to {:+.3f}".format(*r[part]["f1_gain_on_app"]["gain_95"]) if n != "app" else ""}
                for n, r in results.items()]
        print(f"\n{part}\n" + pd.DataFrame(rows).round(3).to_string(index=False))
    for n, r in results.items():
        print(n, r["val_macro_pr_auc"], r["false_called_transit"], r["hidden_planets_called_transit"])
    print(f"\nBest on validation: {best}. Use for faint signals: {for_faint}. For clear ones: {for_clear}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--kepler", default=KEPLER_FILE, help="path or hf:// address of the Kepler set")
    main(parser.parse_args())
