"""Build the training set, on Kaggle (CPU is enough). Run the steps in order.

    python scripts/build_dataset.py labels       label table from the public catalogues
    python scripts/build_dataset.py examples     download, search and fold every star
    python scripts/build_dataset.py measure      injection-recovery and parameter accuracy
    python scripts/build_dataset.py extra        more training examples (test stars untouched)
    python scripts/build_dataset.py relabel      apply changed label rules without a new download

`examples --limit 40` does a quick trial on 40 stars first.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from skia import catalogs, dataset, extra
from skia.config import DATA_DIR, EXAMPLE_DIR, OUTPUT_DIR
from skia.download import all_sectors, extract_path, load_extract
from skia.views import SCALARS

LABELS = DATA_DIR / "labels.csv"
# The eclipsing binary catalogue stops at sector 26. Quiet stars come from the same
# sectors, otherwise an uncatalogued binary could be labelled "other".
CATALOGUED = range(1, 27)


def run_labels(args):
    print("Listing every 2-minute light curve on MAST...")
    index = dataset.index_sectors(all_sectors())
    early = [t for t, s in index.items() if any(k in CATALOGUED for k in s)]
    labels = catalogs.build_labels(catalogs.load_toi(), catalogs.load_ebs(),
                                   catalogs.load_comments(), early, args.max_per_class)
    quiet = labels["source"] == "quiet_star"
    early_only = {t: {k: v for k, v in s.items() if k in CATALOGUED} for t, s in index.items()}
    labels = pd.concat([
        dataset.assign_sectors(labels[~quiet], index),
        dataset.assign_sectors(labels[quiet], early_only),
    ], ignore_index=True)
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(LABELS, index=False)
    print(labels.groupby(["label", "source"]).size().to_string())
    n_blend = int((labels["label"] == "blend").sum())
    if n_blend < 30:
        raise SystemExit(f"Only {n_blend} blends. Read the comments in exofop_toi.csv and "
                         "check that read_comment() still understands them.")
    print("\nTen random comments per label from follow-up, for you to check by eye:")
    text = catalogs.load_comments()
    text["signal"] = "TOI-" + text["toi"].astype(str)
    seen = labels[labels["source"] == "toi_fp_comment"].merge(text, on="signal")
    for label, g in seen.groupby("label"):
        for _, r in g.sample(min(10, len(g)), random_state=0).iterrows():
            print(f"  {label:8s} {r['signal']:12s} {r['comment'][:110]}")


def run_examples(args):
    labels = pd.read_csv(LABELS)
    if args.limit:
        stars = labels["tic"].drop_duplicates().sample(min(args.limit, labels["tic"].nunique()), random_state=1)
        labels = labels[labels["tic"].isin(stars)]
    table, failed = dataset.build(labels, workers=args.workers, allow_local=args.allow_local)
    report_splits(table)
    if len(failed):
        print("\nLeft out:\n" + failed.groupby(["label", "error"]).size().to_string())


def run_extra(args):
    splits, frozen = extra.load_frozen()
    print("Listing every 2-minute light curve on MAST...")
    index = dataset.index_sectors(all_sectors())
    labels = extra.build_extra_labels(
        index, catalogs.load_toi(), catalogs.load_ebs(),
        extra.load_vsx(), extra.load_positions(), frozen, splits,
        catalogs._cached_csv(extra.TOI_POSITIONS_URL, "toi_positions.csv"))
    print(labels.groupby(["label", "source"]).size().to_string())
    if args.limit:
        labels = labels.groupby("source").sample(frac=1, random_state=1).groupby("source").head(args.limit)
    table, failed = dataset.build(labels, args.workers, args.allow_local, process=extra.process_extra,
                                  names=(extra.EXTRA_EXAMPLES, extra.EXTRA_TABLE, "extra_failed.csv"))
    extra.check_separate(table, splits)
    print("\nExamples kept:\n" + table.groupby(["label", "source"]).size().to_string())
    if len(failed):
        print("\nLeft out:\n" + failed.groupby(["source", "error"]).size().to_string())


def run_relabel(args):
    """Labels and splits only: the views and measurements of each star do not depend on them."""
    path = EXAMPLE_DIR / dataset.TABLE
    before = pd.read_csv(path)
    table = catalogs.relabel(before, catalogs.load_ebs(), catalogs.load_comments())
    changed = before["label"] != table["label"]
    print(f"{changed.sum()} labels changed (row: before, column: after)")
    if changed.any():
        print(pd.crosstab(before["label"][changed], table["label"][changed]).to_string())
    table.to_csv(path, index=False)
    report_splits(table)
    measured = OUTPUT_DIR / "measurements.json"
    if measured.exists():
        from skia.evaluate import detection_summary, finite

        result = json.loads(measured.read_text()) | {"detection": detection_summary(table)}
        measured.write_text(json.dumps(finite(result), indent=1) + "\n")


def report_splits(table):
    dataset.save_splits(dataset.make_splits(table))
    splits = json.loads((EXAMPLE_DIR / dataset.SPLITS).read_text())
    where = {t: n for n in ("train", "val", "test", "holdout") for t in splits[n]}
    print(f"\nHeld-out sectors: {splits['holdout_sectors']}")
    print(pd.crosstab(table["label"], table["tic"].map(where)).to_string())
    # The binary catalogue is not free of blends. Report it, but do not drop these stars:
    # cleaning labels with an input of the model would make its scores look better than real.
    _, scalars, _, _ = dataset.load_examples()
    offset, sigma = (scalars[:, SCALARS.index(n)] for n in ("centroid_offset_px", "centroid_sigma"))
    moved = (offset > 1) & (sigma > 5)
    print("\nShare of each label whose dip sits over 1 px from the target:")
    print(pd.Series(moved).groupby(table["label"].to_numpy()).mean().round(3).to_string())


def _fit_one(row):
    from skia.transit_fit import fit_transit
    from skia.views import make_example

    lc = load_extract(extract_path(row["tic"], row["sector"]))
    out = {"signal": row["signal"]}
    try:
        ex = make_example(lc, row["used_period_d"], row["used_t0_btjd"], row["used_dur_d"])
        got = fit_transit(ex["time"], ex["flat"], row["used_period_d"], row["used_t0_btjd"],
                          row["used_dur_d"])
    except ValueError as err:
        return {**out, "error": str(err)}
    truth = {"period_d": row["period_d"], "duration_h": row["dur_d"] * 24, "depth_ppm": row["depth_ppm"]}
    for name, true in truth.items():
        g = got[name]
        out |= {f"{name}_true": true, f"{name}": g["value"], f"{name}_low": g["low"],
                f"{name}_high": g["high"]}
    return out | {"converged": got["converged"], "error": ""}


def _inject_one(job):
    from skia.inject import false_alarm, inject, recovered

    tic, sector, radii, periods, seed = job
    lc = load_extract(extract_path(tic, sector))
    rng = np.random.default_rng([seed, tic])
    out = []
    try:
        alarm = false_alarm(lc)
        for r in radii:
            p = float(np.exp(rng.uniform(*np.log(periods))))
            planet = inject(lc, r, p, rng)
            if planet:
                out.append({"tic": tic, "tmag": lc["tmag"], "radius_earth": r, "period_d": p,
                            **recovered(planet, p)})
    except ValueError:
        return tic, None, out
    return tic, alarm, out


def run_measure(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from skia.evaluate import detection_summary, finite

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(EXAMPLE_DIR / dataset.TABLE)
    result = {"detection": detection_summary(table)}

    # Parameters: planets whose period we found ourselves, so this is the full pipeline.
    planets = table[(table["label"] == "transit") & (table["found"] == "P")]
    planets = planets.sample(min(args.fits, len(planets)), random_state=0).to_dict("records")
    quiet = table[table["source"] == "quiet_star"].sort_values("tic")
    # A star whose strongest peak passes the gate may hold a real, uncatalogued signal.
    quiet = quiet[quiet["sde"] < 7]
    quiet = quiet.sample(min(args.inject_stars, len(quiet)), random_state=0)
    jobs = [(int(r.tic), int(r.sector), [1, 2, 3, 4, 6, 8, 11], (0.6, 10.0), 0)
            for r in quiet.itertuples()]
    with ProcessPoolExecutor(args.workers) as pool:
        fits = pd.DataFrame(pool.map(_fit_one, planets))
        injected = list(pool.map(_inject_one, jobs))

    if len(fits):
        fits.to_csv(OUTPUT_DIR / "parameter_fits.csv", index=False)
        ok = fits[(fits["error"] == "")]
        result["parameters"] = {"fitted": len(ok), "failed": int((fits["error"] != "").sum()),
                                "converged": int(ok["converged"].sum()) if len(ok) else 0}
        for name in ("period_d", "duration_h", "depth_ppm"):
            if not len(ok):
                break
            true = ok[f"{name}_true"]
            known = np.isfinite(true) & (true > 0)
            inside = (true >= ok[f"{name}_low"]) & (true <= ok[f"{name}_high"])
            result["parameters"][name] = {
                "median_error_pct": float(100 * (ok[name] / true - 1).abs()[known].median()),
                "inside_68_interval": float(inside[known].mean())}

    trials = pd.DataFrame([row for _, _, rows in injected for row in rows])
    alarms = [a for _, a, _ in injected if a is not None]
    if len(trials):
        trials.to_csv(OUTPUT_DIR / "injections.csv", index=False)
        by_size = trials.groupby("radius_earth")["recovered"].agg(["mean", "count"])
        result["injection"] = {"stars": len(alarms), "false_alarm_rate_inverted": float(np.mean(alarms)),
                               "by_radius": {str(k): {"recovered": float(v["mean"]), "count": int(v["count"])}
                                             for k, v in by_size.iterrows()}}
        fig, ax = plt.subplots(figsize=(5.5, 3.8), layout="constrained")
        ax.plot(by_size.index, 100 * by_size["mean"], "o-")
        ax.set(xlabel="Injected planet radius (Earth radii)", ylabel="Recovered (%)", ylim=(0, 102),
               title="Injected planets found in one sector")
        fig.savefig(OUTPUT_DIR / "injection_recovery.png", dpi=160)
    result = finite(result)
    (OUTPUT_DIR / "measurements.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    steps = parser.add_subparsers(dest="step", required=True)
    s = steps.add_parser("labels")
    s.add_argument("--max-per-class", type=int, default=800)
    s = steps.add_parser("examples")
    s.add_argument("--limit", type=int, default=0, help="only this many stars, as a trial")
    s.add_argument("--allow-local", action="store_true", help="download even when not on Kaggle")
    s = steps.add_parser("extra")
    s.add_argument("--limit", type=int, default=0, help="only this many signals per source, as a trial")
    s.add_argument("--allow-local", action="store_true", help="download even when not on Kaggle")
    steps.add_parser("relabel")
    s = steps.add_parser("measure")
    s.add_argument("--fits", type=int, default=150)
    s.add_argument("--inject-stars", type=int, default=150)
    args = parser.parse_args()
    {"labels": run_labels, "examples": run_examples, "extra": run_extra, "measure": run_measure,
     "relabel": run_relabel}[args.step](args)
