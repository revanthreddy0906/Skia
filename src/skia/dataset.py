"""Build the training set: label table -> light curves -> searched signals -> views.

Each star contributes one sector. Our own search runs on every star first, and when it
finds the catalogued signal we keep OUR period and time, not the catalogue's. The model is
then trained on the same kind of ephemeris it will be given in the app, errors included.
"""

import json
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .config import CLASSES, EXAMPLE_DIR
from .download import fetch_key, list_sector, nearest_sector
from .preprocess import clean, detrend, fold
from .search import match_period, search, search_once
from .views import SCALARS, VIEWS, make_example

EXAMPLES, TABLE, SPLITS = "examples.npz", "examples.csv", "splits.json"


def index_sectors(sectors) -> dict[int, dict[int, str]]:
    """{tic: {sector: key}} for every 2-minute light curve in these sectors."""
    index: dict[int, dict[int, str]] = {}
    with ThreadPoolExecutor(16) as pool:
        for sector, stars in zip(sectors, pool.map(list_sector, sectors)):
            for tic, key in stars.items():
                index.setdefault(tic, {})[sector] = key
    return index


def assign_sectors(labels: pd.DataFrame, index: dict) -> pd.DataFrame:
    """One sector per star: nearest the epoch, because catalogue periods drift.

    Every signal of a star uses the same sector, so a star is downloaded once.
    """
    rows = []
    for tic, group in labels.groupby("tic"):
        if tic not in index:
            continue
        epoch = group["t0_btjd"].min()
        if np.isfinite(epoch):
            sector = nearest_sector(index[tic], epoch)
        else:  # quiet stars: a fixed but arbitrary choice (hash() would change every run)
            sector = sorted(index[tic])[zlib.crc32(str(tic).encode()) % len(index[tic])]
        rows.append(group.assign(sector=sector, key=index[tic][sector]))
    if not rows:
        raise ValueError("None of the labelled stars has 2-minute data in these sectors")
    return pd.concat(rows, ignore_index=True)


def _same_dip(signal, row) -> str | None:
    """Is a searched signal the catalogued one? Period within 1% and dips lined up.

    Some catalogues give no time of eclipse. Then the period has to agree within 0.5%.
    """
    if not np.isfinite(row["t0_btjd"]):
        return match_period(signal.period_d, row["period_d"], 0.005)
    alias = match_period(signal.period_d, row["period_d"])
    if alias is None:
        return None
    # Compare times using the shorter period, so that P/2 and 2P matches are not rejected.
    offset = abs(fold(np.array([signal.t0_btjd]), min(signal.period_d, row["period_d"]),
                      row["t0_btjd"])[0])
    # Catalogue timing errors grow with each orbit since the epoch: allow 0.02% of the gap.
    drift = 2e-4 * abs(signal.t0_btjd - row["t0_btjd"])
    return alias if offset < max(row["dur_d"], 0.1) + drift else None


def fetch_rows(rows: list[dict], allow_local: bool = False):
    """(light curve, None), or (None, the rows with the reason it could not be read)."""
    first = rows[0]
    try:
        return fetch_key(first["tic"], first["sector"], first["key"], allow_local), None
    except (OSError, ValueError) as err:
        return None, [{**r, "error": str(err)} for r in rows]


def process_star(rows: list[dict], allow_local: bool = False, max_signals: int = 3) -> list[dict]:
    """Every labelled signal of one star. Failures come back as rows with a reason."""
    lc, failed = fetch_rows(rows, allow_local)
    return failed or examples_of(lc, rows, max_signals)


def examples_of(lc: dict, rows: list[dict], max_signals: int = 3) -> list[dict]:
    """Search one light curve and turn each labelled signal into an example."""
    try:
        time, flux = clean(lc["time"], lc["pdcsap_flux"])
        flat = detrend(time, flux, 0.25)  # wide window: the duration is not known yet
        if rows[0]["source"] == "quiet_star":
            # Take the strongest peak whatever its SDE: the model must learn what noise is.
            signal, _ = search_once(time, flat)
            signals = [signal] if signal else []
        else:
            signals, _ = search(time, flat, max_signals=max_signals)
    except ValueError as err:
        return [{**r, "error": str(err)} for r in rows]

    out = []
    for row in rows:
        row = dict(row, error="", found="", sde=np.nan, tmag=lc["tmag"])
        if row["source"] == "quiet_star":
            match = signals[0] if signals else None
            found = "quiet"
        else:
            hits = [(s, _same_dip(s, row)) for s in signals]
            match, found = next(((s, a) for s, a in hits if a), (None, ""))
        if match:
            row.update(found=found, sde=match.sde, used_period_d=match.period_d,
                       used_t0_btjd=match.t0_btjd, used_dur_d=match.dur_d)
        elif row["source"] == "quiet_star":
            out.append({**row, "error": "no peak"})
            continue
        elif row.get("must_find"):
            out.append({**row, "error": "our search did not find it"})
            continue
        else:
            row.update(used_period_d=row["period_d"], used_t0_btjd=row["t0_btjd"],
                       used_dur_d=row["dur_d"])
        try:
            example = make_example(lc, row["used_period_d"], row["used_t0_btjd"], row["used_dur_d"])
            row.update(snr=10 ** example["named"]["log_snr"], depth=10 ** example["named"]["log_depth"] / 1e6,
                       views=example["views"], scalars=example["scalars"])
        except ValueError as err:
            row["error"] = str(err)
        out.append(row)
    return out


def build(labels: pd.DataFrame, workers: int = 4, allow_local: bool = False, progress=print,
          process=process_star, names=(EXAMPLES, TABLE, "failed.csv")):
    """Process every star in parallel and save the arrays and the table."""
    stars = [g.to_dict("records") for _, g in labels.groupby(["tic", "sector"])]
    done = []
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(process, s, allow_local) for s in stars]
        for i, job in enumerate(as_completed(jobs), 1):
            done += job.result()
            if i % 50 == 0 or i == len(jobs):
                progress(f"{i}/{len(jobs)} stars, {sum(not r['error'] for r in done)} examples")
    done.sort(key=lambda r: (r["tic"], r["signal"]))  # finish order must not matter
    good = [r for r in done if not r["error"]]
    if not good:
        raise RuntimeError(f"Every star failed. First reason: {done[0]['error'] if done else 'no stars'}")
    arrays = {f"view_{v}": np.stack([r["views"][v] for r in good]) for v in VIEWS}
    arrays["scalars"] = np.stack([r["scalars"] for r in good])
    EXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EXAMPLE_DIR / names[0], scalar_names=np.array(SCALARS), **arrays)
    drop = ("views", "scalars", "key")
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in drop} for r in good])
    table.to_csv(EXAMPLE_DIR / names[1], index=False)
    failed = pd.DataFrame([{k: v for k, v in r.items() if k not in drop} for r in done if r["error"]])
    failed.to_csv(EXAMPLE_DIR / names[2], index=False)
    return table, failed


def choose_holdout_sectors(table: pd.DataFrame, want: int = 30, most: float = 0.15) -> list[int]:
    """Whole sectors to keep unseen, until every class has `want` stars among them.

    One sector is not enough: each has only a few follow-up blends. Never holds out more
    than `most` of the stars, so a class can end up short when it is rare.
    """
    known = table[table["label"].isin(CLASSES)]
    counts = known.groupby(["sector", "label"])["tic"].nunique().unstack(fill_value=0)
    counts = counts.reindex(columns=list(CLASSES), fill_value=0)
    limit = max(most * counts.to_numpy().sum(), 1)
    chosen, total = [], np.zeros(len(CLASSES))
    while (total < want).any():
        room = counts[(total.sum() + counts.sum(axis=1) <= limit) & ~counts.index.isin(chosen)]
        # Stars that help, per class still short. Ties go to the sector that costs fewest stars.
        gain = np.minimum(room, np.maximum(want - total, 0)).sum(axis=1)
        gain = gain[gain > 0]
        if gain.empty:
            break
        best = min(gain.index, key=lambda s: (-gain[s], room.loc[s].sum(), s))
        chosen.append(int(best))
        total += counts.loc[best].to_numpy()
    # A tiny table: hold out the smallest sector that still leaves something to train on.
    return sorted(chosen) or [int(counts.sum(axis=1).idxmin())]


def make_splits(table: pd.DataFrame, holdout_sectors: list[int] | None = None, seed: int = 7) -> dict:
    """Split by STAR, evenly per class: 70% train, 15% val, 15% test, plus whole unseen sectors."""
    if holdout_sectors is None:
        holdout_sectors = choose_holdout_sectors(table)
    rng = np.random.default_rng(seed)
    splits = {"seed": seed, "holdout_sectors": [int(s) for s in holdout_sectors],
              "train": [], "val": [], "test": [], "holdout": []}
    # A star with several signals is filed under its rarest label.
    order = table["label"].value_counts()
    star_label = table.assign(n=table["label"].map(order)).sort_values(["n", "tic"]).drop_duplicates("tic")
    for _, group in star_label.groupby("label"):
        held = group["sector"].isin(holdout_sectors)
        splits["holdout"] += group.loc[held, "tic"].astype(int).tolist()
        tics = rng.permutation(np.sort(group.loc[~held, "tic"].to_numpy()))
        n_eval = int(round(0.15 * len(tics)))
        splits["val"] += tics[:n_eval].astype(int).tolist()
        splits["test"] += tics[n_eval:2 * n_eval].astype(int).tolist()
        splits["train"] += tics[2 * n_eval:].astype(int).tolist()
    for name in ("train", "val", "test", "holdout"):
        splits[name].sort()
    return splits


def save_splits(splits: dict) -> None:
    (EXAMPLE_DIR / SPLITS).write_text(json.dumps(splits, indent=1) + "\n")


def load_arrays(name: str):
    with np.load(EXAMPLE_DIR / name) as f:
        if tuple(f["scalar_names"]) != SCALARS:
            raise ValueError(f"{name} was built with different scalars. Build it again.")
        return {v: f[f"view_{v}"] for v in VIEWS}, f["scalars"]


def load_examples():
    """(views, scalars, table, splits). Row i is the same signal in all of them."""
    views, scalars = load_arrays(EXAMPLES)
    table = pd.read_csv(EXAMPLE_DIR / TABLE)
    return views, scalars, table, json.loads((EXAMPLE_DIR / SPLITS).read_text())


def split_mask(table: pd.DataFrame, splits: dict, name: str, labelled: bool = True) -> np.ndarray:
    mask = table["tic"].isin(splits[name])
    if labelled:
        mask &= table["label"].isin(CLASSES)
    return mask.to_numpy()
