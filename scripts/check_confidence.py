"""Is Skia right as often as it says, and when should it say "not sure"?

    python scripts/check_confidence.py              the model in models/
    python scripts/check_confidence.py --dir PATH   another skia.pt with its predictions.csv
    python scripts/check_confidence.py --dry-run    print only

Reads predictions.csv, which training writes, so it takes seconds and needs no dataset.
Training runs the same check. Run this one after swapping a model in by hand.
"""

import argparse
from pathlib import Path

import pandas as pd

from skia import confidence
from skia.config import MODEL_DIR

NAMES = {"val": "Validation (sets the rule)", "test": "Test stars", "holdout": "Unseen sectors"}


def show(r: dict) -> None:
    if r["threshold"] is None:
        print(f"No confidence level reaches {r['target']:.0%} right on validation. The app will not say \"not sure\".")
        return
    print(f"Name a class at {r['threshold']:.0%} confidence or more, otherwise \"not sure\".\n")

    def share(p):
        return "-" if p["right"] is None else "{:.0%} ({:.0%} to {:.0%})".format(p["right"], *p["right_95"])

    rows, bins = [], []
    for part, name in NAMES.items():
        if part in r:
            g = r[part]
            rows.append({"": name, "signals": g["all"]["count"], "not sure": f"{1 - g['share_given']:.0%}",
                         "right, all": share(g["all"]), "right when sure": share(g["given"]),
                         "right when not sure": share(g["held_back"])})
            bins += [{"": name, "confidence": f"{b['from']:.0%} to {b['to']:.0%}", "signals": b["count"],
                      "said": f"{b['said']:.0%}", "right": share(b)} for b in g["bins"]]
    print(pd.DataFrame(rows).to_string(index=False), "\n")
    print(pd.DataFrame(bins).to_string(index=False))
    if u := r.get("unexplained_false_positives"):
        print(f"\n{u['count']} unexplained false positives: {u['called_transit']} called transit, "
              f"{u['called_transit_and_sure']} of them with enough confidence to say so.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    table, model = pd.read_csv(args.dir / "predictions.csv"), args.dir / "skia.pt"
    show(confidence.report(table, "") if args.dry_run else confidence.save(table, model))
