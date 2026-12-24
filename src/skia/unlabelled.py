"""Signals from ordinary TESS stars, with NO labels, for self-supervised pretraining.

Every star here is a 2-minute target that nobody has to have looked at. Our own search runs on
one random sector of it, exactly as in the app, and whatever it finds is turned into the usual
views and numbers. What the signal really is stays unknown, and is never guessed.

Nothing may leak from the evaluation: stars in the validation, test and held-out groups are left
out, and so are the unexplained false positives, the held-out sectors, and every star within
3 arcmin of one of those stars, because one binary can put the same dips into both.
"""

import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

from .config import EXAMPLE_DIR, MIN_SDE, REPO_ROOT
from .download import BUCKET, _get, read_fits
from .preprocess import clean, detrend
from .search import search, search_once
from .views import SCALARS, VIEWS, make_example

UNLABELLED_DIR = EXAMPLE_DIR / "unlabelled"
FROZEN_SPLITS = REPO_ROOT / "models" / "splits.json"
FROZEN_TABLE = REPO_ROOT / "models" / "predictions.csv"
CLEAR_OF_EVAL_ARCSEC = 180.0
SHARD = 500


def load_frozen():
    """The splits and signals of the published model."""
    return json.loads(FROZEN_SPLITS.read_text()), pd.read_csv(FROZEN_TABLE)


def evaluation_stars(splits: dict, table: pd.DataFrame) -> set[int]:
    """Every star any score is computed on."""
    held = {int(t) for name in ("val", "test", "holdout") for t in splits[name]}
    return held | set(table.loc[table["label"] == "fp_unspecified", "tic"].astype(int))


def pick_stars(index: dict, n: int, splits: dict, table: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """n random stars with one random sector each. `index` is {tic: {sector: key}} from MAST."""
    banned, held = evaluation_stars(splits, table), set(splits["holdout_sectors"])
    usable = {t: sorted(s for s in sectors if s not in held)
              for t, sectors in index.items() if t not in banned}
    tics = np.array(sorted(t for t, s in usable.items() if s), dtype="int64")
    rng = np.random.default_rng(seed)
    rows = []
    for tic in rng.permutation(tics)[:n]:
        sector = int(rng.choice(usable[tic]))
        rows.append({"tic": int(tic), "sector": sector, "key": index[tic][sector]})
    return pd.DataFrame(rows)


def star_position(key: str) -> tuple[float, float]:
    """(ra, dec) from the first few kB of a light-curve file."""
    from astropy.io import fits

    head = fits.Header.fromstring(_get(BUCKET + key, first_bytes=11520), sep="")
    return float(head["RA_OBJ"]), float(head["DEC_OBJ"])


def evaluation_positions(index: dict, splits: dict, table: pd.DataFrame) -> np.ndarray:
    """Unit vectors towards every evaluation star. Fails if even one is missing."""
    stars = sorted(evaluation_stars(splits, table))
    missing = [t for t in stars if t not in index]
    if missing:
        raise ValueError(f"No light curve listed for evaluation stars {missing[:5]}")
    with ThreadPoolExecutor(32) as pool:
        radec = np.array(list(pool.map(lambda t: star_position(next(iter(index[t].values()))), stars)))
    return unit_vectors(radec[:, 0], radec[:, 1])


def unit_vectors(ra, dec) -> np.ndarray:
    ra, dec = np.radians(np.atleast_1d(ra)), np.radians(np.atleast_1d(dec))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=1)


def too_close(ra: float, dec: float, places: np.ndarray) -> bool:
    if not np.isfinite(ra + dec):
        return True  # cannot be shown to be clear, so leave it out
    gap = np.linalg.norm(places - unit_vectors(ra, dec), axis=1).min()
    return bool(gap < np.radians(CLEAR_OF_EVAL_ARCSEC / 3600))


def signals_of(time, flat) -> list:
    """What the app would show for this star or, if that is nothing, the strongest peak."""
    strongest, _ = search_once(time, flat)
    if strongest is None or strongest.sde < MIN_SDE:   # most stars, so do not search them twice
        return [strongest] if strongest else []
    return search(time, flat)[0] or [strongest]


def process_star(row: dict, places: np.ndarray) -> list[dict]:
    """Every signal of one star. The light curve is read in memory and not kept."""
    base = {"tic": row["tic"], "sector": row["sector"], "error": ""}
    try:
        lc = read_fits(_get(BUCKET + row["key"]))
        if too_close(lc["ra"], lc["dec"], places):
            return [{**base, "error": "too close to an evaluation star"}]
        time, flux = clean(lc["time"], lc["pdcsap_flux"])
        found = signals_of(time, detrend(time, flux, 0.25))
    except (OSError, ValueError) as err:
        return [{**base, "error": str(err)}]
    out = []
    for s in found:
        try:
            e = make_example(lc, s.period_d, s.t0_btjd, s.dur_d)
        except ValueError as err:
            out.append({**base, "error": str(err)})
            continue
        out.append({**base, "period_d": s.period_d, "dur_d": s.dur_d, "sde": s.sde,
                    "snr": s.snr, "views": e["views"], "scalars": e["scalars"]})
    return out or [{**base, "error": "no peak"}]


def build(stars: pd.DataFrame, places: np.ndarray, workers: int = 4, progress=print) -> None:
    """Process the stars in shards of 500. A run that stops can be started again."""
    UNLABELLED_DIR.mkdir(parents=True, exist_ok=True)
    rows = stars.to_dict("records")
    todo = [i for i in range(0, len(rows), SHARD) if not _shard(i).exists()]
    if not todo:
        return
    # Fresh processes, not forks: the search uses OpenMP, which does not survive a fork.
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        # One star first, so that one process compiles the search. Several writing numba's
        # cache at once can break it.
        pool.submit(process_star, rows[0], places).result()
        for i in todo:
            block = rows[i:i + SHARD]
            done = [r for out in pool.map(process_star, block, [places] * len(block), chunksize=4)
                    for r in out]
            good = [r for r in done if not r["error"]]
            table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("views", "scalars")}
                                  for r in done])
            table.to_csv(_shard(i).with_suffix(".csv"), index=False)
            part = _shard(i).with_suffix(".part.npz")
            np.savez_compressed(part, scalar_names=np.array(SCALARS),
                                scalars=np.stack([r["scalars"] for r in good]),
                                **{f"view_{v}": np.stack([r["views"][v] for r in good]) for v in VIEWS})
            part.replace(_shard(i))  # last, so an interrupted shard is never counted as done
            progress(f"{i + len(block)}/{len(rows)} stars, {len(good)} signals in this block")


def _shard(i: int):
    return UNLABELLED_DIR / f"signals_{i:06d}.npz"


def load_unlabelled(directory=None):
    """(views, scalars, table) of every finished shard. Checked against the frozen evaluation."""
    paths = sorted((directory or UNLABELLED_DIR).glob("signals_*.npz"))
    paths = [p for p in paths if ".part" not in p.name]
    if not paths:
        raise FileNotFoundError("No unlabelled signals yet. Run build_unlabelled.py first.")
    views, scalars, tables = {v: [] for v in VIEWS}, [], []
    for path in paths:
        with np.load(path) as f:
            if tuple(f["scalar_names"]) != SCALARS:
                raise ValueError(f"{path.name} was built with different scalars. Build it again.")
            for v in VIEWS:
                views[v].append(f[f"view_{v}"])
            scalars.append(f["scalars"])
        table = pd.read_csv(path.with_suffix(".csv"))
        tables.append(table[table["error"].isna()])
    table = pd.concat(tables, ignore_index=True)
    check_separate(table, *load_frozen())
    return {v: np.concatenate(x) for v, x in views.items()}, np.concatenate(scalars), table


def check_separate(table: pd.DataFrame, splits: dict, frozen: pd.DataFrame) -> None:
    if set(table["tic"]) & evaluation_stars(splits, frozen):
        raise ValueError("Unlabelled data contains evaluation stars")
    if set(table["sector"]) & set(splits["holdout_sectors"]):
        raise ValueError("Unlabelled data contains held-out sectors")
