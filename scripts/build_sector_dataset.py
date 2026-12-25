"""Build the combined-sector examples. CPU only.

    python scripts/build_sector_dataset.py plan       choose stars and sectors
    python scripts/build_sector_dataset.py run        search and fold (resumes where it stopped)
    python scripts/build_sector_dataset.py collect    one file for training: sectors.npz and .csv

Not on Kaggle, add --allow-local: light curves are read from MAST and kept (0.4 MB each).
`run --part 0/40` does every 40th star, as a trial.
"""

import argparse
import json
import multiprocessing
import os
import pickle
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache

import numpy as np
import pandas as pd

from skia import catalogs, multisector
from skia.config import CLASSES, DATA_DIR, EXAMPLE_DIR
from skia.dataset import TABLE, index_sectors
from skia.download import all_sectors
from skia.extra import load_frozen
from skia.sector_examples import allowed_sectors, load_sectors, made_up_examples, real_examples, template_of
from skia.views import SCALARS, VIEWS

WORK = DATA_DIR / "sector_examples"
PLAN = WORK / "plan.pkl"
CATALOGUED = range(1, 27)        # sectors the eclipsing binary catalogue covers
NEW_QUIET = {"train": 450, "val": 80, "test": 160}
FADED = {"blend": 2, "eclipse": 1}   # attempts per quiet star
CLEAR = 20.0                     # SNR a real signal needs before it is worth copying


def plan(args):
    splits, frozen = load_frozen()
    held = set(splits["holdout_sectors"])
    table = pd.read_csv(EXAMPLE_DIR / TABLE).drop(columns=["label", "source"])
    table = table.merge(frozen[["tic", "signal", "sector", "label", "source", "split"]],
                        on=["tic", "signal", "sector"], validate="one_to_one")
    WORK.mkdir(parents=True, exist_ok=True)
    listing = WORK / "listing.pkl"   # about a minute to fetch, and the same for every plan
    if not listing.exists():
        listing.write_bytes(pickle.dumps(index_sectors(all_sectors())))
    index = pickle.loads(listing.read_bytes())
    jobs = []

    def add(kind, tic, split, keys, include=None, **more):
        keys = allowed_sectors(keys, split, held)
        if len(keys) >= 2:
            chosen = multisector.choose_sectors(keys, include=include if include in keys else None)
            jobs.append({"kind": kind, "tic": int(tic), "split": split,
                         "keys": {s: keys[s] for s in chosen}, **more})

    columns = ["tic", "signal", "period_d", "t0_btjd", "dur_d", "label", "source", "split"]
    for tic, g in table[table["source"] != "quiet_star"].groupby("tic"):
        rows, split, sector = g[columns].to_dict("records"), g["split"].iloc[0], g["sector"].iloc[0]
        add("real", tic, split, index.get(tic, {}), sector, rows=rows, variant="all")
        if split == "train" and jobs and jobs[-1]["tic"] == tic and len(jobs[-1]["keys"]) > 3:
            # The same star seen with less data: the app often has only two or three sectors.
            rng = np.random.default_rng([1, tic])
            few = rng.choice(sorted(jobs[-1]["keys"]), rng.integers(2, 4), replace=False)
            jobs.append({**jobs[-1], "variant": "few", "keys": {int(s): jobs[-1]["keys"][s] for s in few}})
    for r in table[table["source"] == "quiet_star"].itertuples():
        add("quiet", r.tic, r.split, index.get(r.tic, {}), r.sector, variant="frozen")

    # More quiet stars, in neither catalogue, from sectors the binary catalogue covers.
    known = set(frozen["tic"]) | set(catalogs.load_toi()["tid"])
    known |= set() if args.no_new_stars else set(catalogs.load_ebs()["tess_id"])
    pool = [] if args.no_new_stars else sorted(t for t, s in index.items() if t not in known and len(set(s) - held) >= 2
                  and any(k in CATALOGUED for k in s))
    pool = np.random.default_rng(catalogs.SEED).permutation(pool)
    start = 0
    for split, n in NEW_QUIET.items():
        for tic in pool[start:start + n]:
            add("quiet", tic, split, index[tic], variant="new")
        start += n

    # Clear eclipses and blends that may be copied into quiet stars of the same split.
    clear = table[(table["snr"] >= CLEAR) & table["label"].isin(list(FADED)) & (table["found"] != "")]
    copies = {}
    for (split, label), g in clear.groupby(["split", "label"]):
        copies[split, label] = [
            {"tic": int(r.tic), "signal": r.signal, "sector": int(r.sector), "key": index[r.tic][r.sector],
             "ephemeris": (r.used_period_d, r.used_t0_btjd, r.used_dur_d)} for r in g.itertuples()]
    PLAN.write_bytes(pickle.dumps({"jobs": jobs, "copies": copies}))
    print(pd.DataFrame(jobs).groupby(["kind", "variant", "split"]).size().to_string())
    print({k: len(v) for k, v in copies.items()})


@lru_cache(maxsize=1)
def _live():
    from skia.config import MODEL_DIR
    from skia.train import Ensemble

    return Ensemble.load(MODEL_DIR / "skia.pt")


def _live_answers(joined, clear) -> dict:
    """What the single-sector model says: about the joined data, and as the app uses it."""
    def ask(examples):
        views = {k: np.stack([e["views"][k] for e in examples]) for k in VIEWS}
        return _live().predict(views, np.stack([e["scalars"] for e in examples]))[0]

    whole = ask([joined])[0]
    app = ask(clear).mean(0) if len(clear) >= 2 else whole
    return {f"{n}_{c}": float(v) for n, p in (("joined", whole), ("app", app)) for c, v in zip(CLASSES, p)}


def _template(copy, allow_local):
    lcs = load_sectors(copy["tic"], {copy["sector"]: copy["key"]}, allow_local)
    return template_of(lcs[0], *copy["ephemeris"]) if lcs else None


def process(job, copies, allow_local):
    import warnings

    import torch

    warnings.simplefilter("ignore")
    torch.set_num_threads(1)
    path = WORK / f"{job['kind']}_{job['tic']}_{job['variant']}.pkl"
    if path.exists():
        return
    rows, lcs = [], load_sectors(job["tic"], job["keys"], allow_local)
    if len(lcs) >= 2:
        try:
            if job["kind"] == "real":
                rows = real_examples(job["rows"], lcs, _live_answers)
            else:
                rng = np.random.default_rng([2, job["tic"]])
                sources = []
                for label, n in FADED.items():
                    pool = copies.get((job["split"], label), [])
                    for i in rng.choice(len(pool), min(n, len(pool)), replace=False):
                        try:
                            template = _template(pool[i], allow_local)
                        except ValueError:
                            continue
                        if template:
                            sources.append((label, pool[i]["signal"], template))
                rows = made_up_examples(job["tic"], lcs, sources, classify=_live_answers)
        except ValueError as err:
            rows = [{"tic": job["tic"], "signal": "", "label": "", "kind": job["kind"], "error": str(err)}]
    rows = [{**r, "split": job["split"], "variant": job["variant"]} for r in rows]
    part = path.with_suffix(".part")
    part.write_bytes(pickle.dumps(rows))
    part.replace(path)


def run(args):
    todo = pickle.loads(PLAN.read_bytes())
    k, n = map(int, args.part.split("/"))
    # Evaluation stars first, repeats of training stars last, shuffled within each: if time runs
    # out, the training stars done so far are a fair sample and the evaluation is complete.
    jobs = sorted(todo["jobs"], key=lambda j: ((j["split"] == "train") + (j["variant"] == "few"),
                                               zlib.crc32(f"{j['tic']}{j['variant']}".encode())))[k::n]
    # Compile the search once here: many processes writing numba's cache at once can break it.
    process(jobs[0], todo["copies"], args.allow_local)
    # Spawned, not forked: PyTorch's threads do not survive a fork.
    with ProcessPoolExecutor(args.workers, multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(process, j, todo["copies"], args.allow_local): j for j in jobs[1:]}
        for i, future in enumerate(as_completed(futures), 1):
            if future.exception():
                print(f"TIC {futures[future]['tic']} failed: {future.exception()!r}", flush=True)
            if i % 25 == 0 or i == len(futures):
                print(f"{i}/{len(futures)}", flush=True)


def collect(args):
    done = [r for p in sorted(WORK.glob("*_*_*.pkl")) for r in pickle.loads(p.read_bytes())]
    good, bad = [r for r in done if not r["error"]], [r for r in done if r["error"]]
    arrays = {f"view_{v}": np.stack([r["views"][v] for r in good]) for v in VIEWS}
    np.savez_compressed(EXAMPLE_DIR / "sectors.npz", scalar_names=np.array(SCALARS),
                        scalars=np.stack([r["scalars"] for r in good]), **arrays)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("views", "scalars")} for r in good]).to_csv(
        EXAMPLE_DIR / "sectors.csv", index=False)
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("views", "scalars")} for r in bad]).to_csv(
        EXAMPLE_DIR / "sectors_failed.csv", index=False)
    table = pd.read_csv(EXAMPLE_DIR / "sectors.csv")
    print(table.groupby(["split", "kind", "label"]).size().unstack(0).to_string())
    if bad:
        print(json.dumps(pd.DataFrame(bad).groupby(["kind", "error"]).size().reset_index().values.tolist(), indent=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    s = steps.add_parser("plan")
    s.add_argument("--no-new-stars", action="store_true", help="only stars of the first dataset")
    s = steps.add_parser("run")
    s.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    s.add_argument("--part", default="0/1")
    s.add_argument("--allow-local", action="store_true")
    steps.add_parser("collect")
    args = parser.parse_args()
    {"plan": plan, "run": run, "collect": collect}[args.step](args)
