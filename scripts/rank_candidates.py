"""Rank unconfirmed TESS candidates, after checking the ranking on settled stars.

    python scripts/rank_candidates.py settled      score stars already settled, none of them trained on
    python scripts/rank_candidates.py candidates   score the unconfirmed candidates (hours)
    python scripts/rank_candidates.py faint        score only the faint signals again, after a new model for them
    python scripts/rank_candidates.py rank         check, rank, and write models/candidates.*

The first two can be stopped and started again: finished stars are kept in outputs/.
"""

import argparse
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # one process per core already

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from skia import catalogs, multisector  # noqa: E402
from skia.candidates import SCORES, attach, measure_star, rescore_faint  # noqa: E402
from skia.config import MODEL_DIR, OUTPUT_DIR  # noqa: E402
from skia.evaluate import wilson  # noqa: E402
from skia.search import match_period  # noqa: E402

TOP = 0.9  # what counts as the top of the list, fixed before looking at any result
BANDS = ((0.9, 1.01), (0.7, 0.9), (0.4, 0.7), (0.1, 0.4), (0.0, 0.1))


def sector_index() -> dict:
    """{tic: {sector: key}}, listed once (about two minutes) and then kept."""
    from skia.dataset import index_sectors
    from skia.download import all_sectors

    path = OUTPUT_DIR / "sector_index.pkl"
    if not path.exists():
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(index_sectors(all_sectors())))
    return pickle.loads(path.read_bytes())


def score_stars(tics, path, workers: int, limit: int = 0, catalogued=None) -> None:
    """Search and score every star not already in the file, one JSON line per star."""
    index = sector_index()
    done = {json.loads(line)["tic"] for line in path.open()} if path.exists() else set()
    todo = [int(t) for t in dict.fromkeys(tics) if t not in done and t in index]
    todo = todo[:limit or None]
    print(f"{len(done)} stars done, {len(todo)} to go", flush=True)
    with ProcessPoolExecutor(workers) as pool, path.open("a") as out:
        jobs = [pool.submit(measure_star, t, {s: index[t][s] for s in multisector.choose_sectors(index[t])},
                            (catalogued or {}).get(t, ()))
                for t in todo]
        for i, job in enumerate(as_completed(jobs), 1):
            out.write(json.dumps(job.result()) + "\n")
            out.flush()
            if i % 25 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} stars", flush=True)


def settled_signals() -> pd.DataFrame:
    """TOIs with a verdict that the model never trained on. Unexplained false positives were
    left out of training altogether, so those count whichever split their star is in."""
    table = pd.read_csv(MODEL_DIR / "predictions.csv")
    table = table[table["signal"].str.startswith("TOI-")]
    table = table[(table["split"] != "train") | (table["label"] == "fp_unspecified")]
    toi = catalogs._usable(catalogs._tidy_toi(catalogs.load_toi()))
    return table.merge(toi.drop(columns="tic"), on="signal")


def run_settled(args):
    table = settled_signals()
    order = table["split"].map({"val": 0, "holdout": 1, "test": 2, "train": 3})
    score_stars(table.assign(order=order).sort_values(["order", "tic"])["tic"],
                OUTPUT_DIR / "settled.jsonl", args.workers, args.limit, ephemerides(table))


def undecided() -> pd.DataFrame:
    """Every TOI still called a candidate (PC, APC) whose period this search can reach."""
    toi = catalogs._usable(catalogs._tidy_toi(catalogs.load_toi()))
    return toi[toi["disp"].isin(["PC", "APC"])].merge(
        catalogs.load_comments().drop_duplicates("toi"), on="toi", how="left")


def ephemerides(table) -> dict:
    return {int(t): list(g[["period_d", "t0_btjd", "dur_d"]].itertuples(index=False, name=None))
            for t, g in table.groupby("tic")}


def run_candidates(args):
    table = undecided()
    # A fixed shuffle, so that a run stopped early still covers a fair sample.
    score_stars(table["tic"].sample(frac=1, random_state=0), OUTPUT_DIR / "candidates.jsonl",
                args.workers, args.limit, ephemerides(table))


def run_faint(args):
    index = sector_index()
    for name in ("settled.jsonl", "candidates.jsonl"):
        path = OUTPUT_DIR / name
        stars = [json.loads(line) for line in path.open()]
        with ProcessPoolExecutor(args.workers) as pool:
            again = list(pool.map(rescore_faint, stars, [{s: index[r["tic"]][s] for s in r["sectors"]} for r in stars],
                                  chunksize=8))
        fresh = path.with_suffix(".new")
        fresh.write_text("".join(json.dumps(r) + "\n" for r in again))
        fresh.replace(path)
        print(f"{name}: {len(again)} stars, {sum(a != b for a, b in zip(again, stars))} changed", flush=True)


def read_stars(name) -> dict[int, dict]:
    path = OUTPUT_DIR / name
    return {r["tic"]: r for r in map(json.loads, path.open())} if path.exists() else {}


def check_ranking(table: pd.DataFrame) -> dict:
    """Choose the score on validation stars, then judge it on test stars and unseen sectors."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    from skia.evaluate import bootstrap_table

    table = table.assign(planet=table["disp"].isin(["CP", "KP"]))
    # Faint dips go to a second model, whose scores are less certain. They are few here, so
    # they are listed apart and do not count in the scores below.
    val = table[table["split"] == "val"]
    test = table[table["split"].isin(["test", "holdout"])]
    faint, test = test[test["faint"]], test[~test["faint"]]
    on_val = {k: round(float(average_precision_score(val["planet"], val[k])), 4) for k in SCORES}
    best = max(SCORES, key=on_val.get)

    def auc(t):
        return roc_auc_score(t["planet"], t[best])

    def ap(t):
        return average_precision_score(t["planet"], t[best])

    bands = {}
    for low, high in BANDS:
        g = test[(test[best] >= low) & (test[best] < high)]
        bands[f"{low:g} to {min(high, 1):g}"] = wilson(g["planet"])
    unexplained = table[(table["split"] == "train") & (table["label"] == "fp_unspecified")]
    top = test[test[best] >= TOP]
    return {
        "score": best, "average_precision_on_validation": on_val,
        "signals": len(test), "planets": int(test["planet"].sum()),
        "roc_auc": [round(auc(test), 4), *bootstrap_table(test, auc)],
        "average_precision": [round(ap(test), 4), *bootstrap_table(test, ap)],
        "planet_share_by_score": bands,
        "top": {"at_least": TOP, "planet_share": wilson(top["planet"]),
                "planets_kept": wilson(test.loc[test["planet"], best] >= TOP)},
        "faint": {"signals": len(faint), "planets": int(faint["planet"].sum()),
                  "in_top": wilson(faint.loc[faint[best] >= TOP, "planet"])},
        "extra_false_positives_in_top": wilson((unexplained[best] >= TOP) & ~unexplained["faint"]),
        "planets_found_by_search": wilson(test.loc[test["planet"], "found"] != ""),
    }


def add_published(table: pd.DataFrame) -> pd.DataFrame:
    """Name of the published planet at the same star and period, if there is one by now."""
    planets = catalogs.load_planets().groupby("tic")

    def name(r):
        if r.tic not in planets.groups:
            return ""
        same = [p.name_ for p in planets.get_group(r.tic).rename(columns={"name": "name_"}).itertuples()
                if match_period(r.period_d, p.period_d)]
        return same[0] if same else ""

    return table.assign(published=[name(r) for r in table.itertuples()])


def run_rank(args):
    settled, stars = settled_signals(), read_stars("settled.jsonl")
    settled = attach(settled[settled["tic"].isin(stars)], stars)
    check = check_ranking(settled)
    best = check["score"]

    listed, stars = add_published(undecided()), read_stars("candidates.jsonl")
    table = attach(listed[listed["tic"].isin(stars)], stars)
    table["score"] = table[best]
    table["note"] = table["comment"].fillna("").map(catalogs.read_comment).fillna("")
    trained = set(json.loads((MODEL_DIR / "splits.json").read_text())["train"])
    table["star_in_training"] = table["tic"].isin(trained)

    table["in_top"] = (table["score"] >= TOP) & ~table["faint"]

    # Two groups the ranking never used. They show whether it holds up on candidates.
    published = table[(table["published"] != "") & ~table["star_in_training"]]
    noted = table[(table["note"] != "") & (table["published"] == "")]
    rest = table[(table["published"] == "") & (table["note"] == "")]
    check["candidates"] = {
        "undecided": len(listed), "with_2_minute_data": len(table),
        "already_published": int((table["published"] != "").sum()),
        "published_in_top": wilson(published["in_top"]),
        "noted_as_binary_or_neighbour": len(noted), "noted_in_top": wilson(noted["in_top"]),
        "rest": len(rest), "rest_in_top": wilson(rest["in_top"]),
    }

    # The list itself: still open, dip found by us, nobody has noted a binary or a neighbour.
    ranked = rest[(rest["found"] != "") & ~rest["star_in_training"]].sort_values(
        ["faint", "score", "snr"], ascending=[True, False, False]).reset_index(drop=True)
    ranked["rank"] = ranked.groupby("faint").cumcount() + 1  # each list has its own places
    check["candidates"] |= {"ranked": int((~ranked["faint"]).sum()), "ranked_top": int(ranked["in_top"].sum()),
                            "faint": int(ranked["faint"].sum())}
    columns = ["rank", "faint", "tic", "signal", "score", "class", "spread", "found", "our_period_d", "our_t0_btjd",
               "our_dur_d", "our_depth", "radius_earth", "snr", "n_dips", "n_sectors", "sectors",
               "sectors_clear",
               "failed_checks", "tmag", "star_radius", "comment"]
    ranked = ranked[columns].rename(columns=lambda c: c.removeprefix("our_"))
    for name, digits in {"period_d": 6, "t0_btjd": 5, "dur_d": 4, "depth": 6, "radius_earth": 2, "snr": 1,
                         "tmag": 2, "star_radius": 3}.items():
        ranked[name] = ranked[name].round(digits)
    ranked.to_csv(MODEL_DIR / "candidates.csv", index=False)
    (MODEL_DIR / "candidates.json").write_text(json.dumps(check, indent=1) + "\n")
    settled.to_csv(OUTPUT_DIR / "settled.csv", index=False)
    table.to_csv(OUTPUT_DIR / "candidates_all.csv", index=False)
    print(json.dumps(check, indent=1))
    print(ranked.head(20).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    steps = parser.add_subparsers(dest="step", required=True)
    s = steps.add_parser("settled")
    s.add_argument("--limit", type=int, default=0, help="only this many stars, as a trial")
    s = steps.add_parser("candidates")
    s.add_argument("--limit", type=int, default=0, help="only this many stars, as a trial")
    steps.add_parser("faint")
    steps.add_parser("rank")
    args = parser.parse_args()
    {"settled": run_settled, "candidates": run_candidates, "faint": run_faint, "rank": run_rank}[args.step](args)
