"""More TRAINING examples, from catalogues and sectors the first dataset did not use.

    planets     confirmed planets left out by the first dataset's cap, and further sectors of
                training planets
    blends      2-minute targets with a known eclipsing binary NEXT to them (6 to 63 arcsec)
                whose period our own search finds in the target's light curve
    eclipses    targets that are themselves a known eclipsing binary
    injected    made-up small planets hidden in real quiet stars, and the same stars untouched

A blend here is decided by a catalogue position and a matching period. The TESS centroid is
never looked at, because it is an input of the model.

Nothing here may touch the evaluation. Stars in the validation, test and held-out groups are
left out, and so are the held-out sectors, and any star within 3 arcmin of an evaluation star:
one binary can put the same dips into both.
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .catalogs import SEED, _tidy_ebs, _tidy_toi, _usable
from .config import CATALOG_DIR, CLASSES, MAX_PERIOD_D, MIN_PERIOD_D, REPO_ROOT
from .download import nearest_sector

EXTRA_EXAMPLES, EXTRA_TABLE = "extra.npz", "extra.csv"
FROZEN_SPLITS = REPO_ROOT / "models" / "splits.json"
FROZEN_TABLE = REPO_ROOT / "models" / "predictions.csv"

TOI_POSITIONS_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query=select+tid,ra,dec+from+toi"
)
TARGETS_URL = "https://tess.mit.edu/wp-content/uploads/all_targets_S{:03d}_v1.csv"
# The public target lists stop here. They are only needed for positions.
LISTED_SECTORS = range(1, 57)
# AAVSO's index of variable stars. It includes the 2.2 million eclipsing binaries of Gaia DR3.
VSX_FILE = "hf://datasets/juliensimon/aavso-vsx-variable-stars/data/aavso_vsx_variable_stars.parquet"
VSX_COLUMNS = ["name", "ra_deg", "dec_deg", "variable_type", "mag_max", "mag_min",
               "min_is_amplitude", "period_days", "period_uncertainty_flag"]
# Eclipsing types only: not ELL (no eclipses) or EP (planets), and nothing marked unsure.
ECLIPSING = r"(?:E|EA|EB|EW|EC|ED|ESD)(?:[/+][A-Z/+]*)?"
# Surveys sharp enough to say which of two close stars is the binary.
SHARP = r"(?:Gaia|ZTF|OGLE)"

ARCSEC = 206264.806
ON_TARGET_ARCSEC = 2.0
NEARBY_ARCSEC = (6.0, 63.0)    # up to three TESS pixels
CLEAR_OF_EVAL_ARCSEC = 180.0
MIN_EXPECTED_DIP = 3e-4
INJECTED_SNR = (4.5, 30.0)
INJECTED_RADII = (1.2, 6.0)    # Earth radii


# ---------------------------------------------------------------- catalogues

def load_vsx(path: str = VSX_FILE) -> pd.DataFrame:
    """Eclipsing binaries with a firm period in our search range."""
    cached = CATALOG_DIR / "vsx_eclipsing.csv.gz"
    if not cached.exists():
        df = pd.read_parquet(path, columns=VSX_COLUMNS, filters=[
            ("period_days", ">=", MIN_PERIOD_D), ("period_days", "<=", MAX_PERIOD_D),
            ("mag_max", "<", 17.0)])
        df = df[df["variable_type"].fillna("").str.fullmatch(ECLIPSING)
                & df["period_uncertainty_flag"].isna()]
        cached.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cached, index=False)
    return pd.read_csv(cached)


def load_positions(get=pd.read_csv) -> pd.DataFrame:
    """tic, tmag, ra and dec of every 2-minute target in the public lists."""
    cached = CATALOG_DIR / "targets.csv.gz"
    if not cached.exists():
        def one(sector):
            for _ in range(4):
                try:
                    return get(TARGETS_URL.format(sector), comment="#",
                               storage_options={"User-Agent": "Mozilla/5.0"})
                except OSError as err:
                    failure = err
            print(f"No target list for sector {sector}: {failure}")

        with ThreadPoolExecutor(6) as pool:
            lists = [t for t in pool.map(one, LISTED_SECTORS) if t is not None]
        df = pd.concat(lists).drop_duplicates("TICID")
        df = df.rename(columns={"TICID": "tic", "Tmag": "tmag", "RA": "ra", "Dec": "dec"})
        cached.parent.mkdir(parents=True, exist_ok=True)
        df[["tic", "tmag", "ra", "dec"]].to_csv(cached, index=False)
    return pd.read_csv(cached)


# ---------------------------------------------------------------- positions

def _unit(ra, dec):
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.c_[np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]


def pairs_within(a: pd.DataFrame, b: pd.DataFrame, arcsec: float):
    """Row numbers (i, j) of every pair closer than `arcsec`, and their separations."""
    from scipy.spatial import cKDTree

    u, v = _unit(a["ra"], a["dec"]), _unit(b["ra"], b["dec"])
    near = cKDTree(v).query_ball_point(u, arcsec / ARCSEC)
    i = np.repeat(np.arange(len(a)), [len(n) for n in near])
    j = np.array([k for n in near for k in n], dtype=int)
    return i, j, np.linalg.norm(u[i] - v[j], axis=1) * ARCSEC


def match_binaries(targets: pd.DataFrame, vsx: pd.DataFrame):
    """(blends, eclipses): targets next to a known binary, and targets that are one.

    Blends keep the neighbour expected to make the deepest dip in the target's light. The
    guess (its eclipse depth, diluted, and falling off with distance) only throws out pairs
    that could not show anything. The label itself waits until our search finds the period.
    """
    b = vsx.rename(columns={"ra_deg": "ra", "dec_deg": "dec"})
    i, j, sep = pairs_within(targets, b, NEARBY_ARCSEC[1])
    p = targets.iloc[i][["tic", "tmag"]].reset_index(drop=True)
    p = p.join(b.iloc[j][["name", "mag_max", "mag_min", "min_is_amplitude", "period_days"]]
               .reset_index(drop=True))
    p["sep_arcsec"] = sep
    amplitude = np.where(p["min_is_amplitude"].notna(), p["mag_min"], p["mag_min"] - p["mag_max"])
    eclipse = 1 - 10 ** (-0.4 * np.clip(np.nan_to_num(amplitude), 0, 5))
    p["expected"] = (eclipse * 10 ** (-0.4 * (p["mag_max"] - p["tmag"]))
                     * np.exp(-0.5 * (p["sep_arcsec"] / 20) ** 2))
    p["period_d"] = p["period_days"]

    # Any binary within 6 arcsec makes the pair ambiguous, so it cannot be a blend.
    close = set(p.loc[p["sep_arcsec"] < NEARBY_ARCSEC[0], "tic"])
    blends = p[~p["tic"].isin(close) & p["name"].str.match(SHARP)
               & (p["expected"] > MIN_EXPECTED_DIP)]
    blends = blends.sort_values(["expected", "name"]).drop_duplicates("tic", keep="last")
    alone = p.groupby("tic")["name"].transform("size") == 1
    eclipses = p[alone & (p["sep_arcsec"] < ON_TARGET_ARCSEC)]
    return blends, eclipses


# ---------------------------------------------------------------- the label table

def load_frozen():
    """The splits and signals of the published models. Extra data must never change them."""
    return json.loads(FROZEN_SPLITS.read_text()), pd.read_csv(FROZEN_TABLE)


def _in_sectors(rows: pd.DataFrame, index: dict, per_star: int, used=(), first_must_be_found=True):
    """One row per signal and sector, nearest to the catalogue epoch first.

    After the first sector our search has to find the signal again (`must_find`), so that a
    catalogue period that has drifted is never folded blindly.
    """
    out = []
    for r in rows.to_dict("records"):
        have = {s: k for s, k in index.get(r["tic"], {}).items() if (r["tic"], s) not in used}
        for n in range(min(per_star, len(have))):
            epoch = r.get("t0_btjd", np.nan)
            if np.isfinite(epoch):
                sector = nearest_sector(have, epoch)
            else:
                sector = sorted(have)[r["tic"] % len(have)]
            out.append({**r, "sector": sector, "key": have.pop(sector),
                        "must_find": bool(n > 0 or first_must_be_found)})
    return out


def build_extra_labels(index, toi, ebs, vsx, positions, frozen, splits, toi_positions,
                       n_eclipse=1000, n_quiet=900, sectors_per_star=3) -> pd.DataFrame:
    """Every extra signal to process. `index` is {tic: {sector: key}} from MAST."""
    held = set(splits["holdout_sectors"])
    index = {t: {s: k for s, k in sectors.items() if s not in held} for t, sectors in index.items()}
    evaluated = {t for name in ("val", "test", "holdout") for t in splits[name]}

    toi_all, eb_all = _tidy_toi(toi), _tidy_ebs(ebs)
    eb_places = pd.DataFrame({"tic": ebs["tess_id"].astype("int64"), "ra": ebs["ra"], "dec": ebs["dec"]})
    places = pd.concat([positions, toi_positions.rename(columns={"tid": "tic"}), eb_places])
    places = places.dropna(subset=["ra", "dec"]).drop_duplicates("tic").reset_index(drop=True)
    eval_places = places[places["tic"].isin(evaluated)]
    if len(eval_places) < 0.99 * len(evaluated):
        raise ValueError(f"Positions for only {len(eval_places)} of {len(evaluated)} evaluation stars")
    near, _, _ = pairs_within(places, eval_places, CLEAR_OF_EVAL_ARCSEC)
    banned = evaluated | set(places["tic"].iloc[near])
    index = {t: s for t, s in index.items() if t not in banned and s}

    known_signals, seen = set(frozen["signal"]), set(frozen["tic"])
    used = set(zip(frozen["tic"], frozen["sector"]))
    catalogued = set(toi_all["tic"]) | set(eb_all["tic"])
    rows = []

    # Planets the first dataset's cap left out, in up to three sectors each.
    planets = _usable(toi_all[toi_all["disp"].isin(["CP", "KP"])])
    new = planets[~planets["signal"].isin(known_signals)]
    rows += _in_sectors(new.assign(label="transit", source="more_toi_planet"), index,
                        sectors_per_star, used, first_must_be_found=False)

    # Further sectors of signals we already train on. Labels come from the frozen table.
    old = frozen[(frozen["split"] == "train") & frozen["label"].isin(["transit", "blend"])]
    old = toi_all.merge(old[["signal", "label"]], on="signal")
    rows += _in_sectors(old.assign(source="more_sectors"), index, sectors_per_star, used)

    targets = positions[positions["tic"].isin(index) & ~positions["tic"].isin(catalogued | seen)]
    blends, eclipses = match_binaries(targets, vsx)
    blends = blends.assign(signal="next-to-" + blends["name"].str.replace(" ", "_"),
                           label="blend", source="vsx_neighbour")
    rows += _in_sectors(blends, index, sectors_per_star)
    eclipses = eclipses.assign(signal="VSX-" + eclipses["name"].str.replace(" ", "_"),
                               label="eclipse", source="vsx_on_target")
    spare = _usable(eb_all[~eb_all["tic"].isin(set(toi_all["tic"]) | seen)])
    spare = spare.assign(label="eclipse", source="more_eb_catalogue")
    for pool in (eclipses, spare):
        pool = pool.sort_values("signal")
        rows += _in_sectors(pool.sample(min(len(pool), n_eclipse // 2), random_state=SEED), index, 1)

    # Quiet stars from the sectors the binary catalogue covers, and in no variable-star list.
    near_binary, _, _ = pairs_within(targets, vsx.rename(columns={"ra_deg": "ra", "dec_deg": "dec"}),
                                     NEARBY_ARCSEC[1])
    noisy = set(targets["tic"].iloc[near_binary])
    early = {t: {s: k for s, k in index[t].items() if s <= 26} for t in targets["tic"] if t not in noisy}
    quiet = pd.Series(sorted(t for t, s in early.items() if s), dtype="int64")
    quiet = quiet.sample(min(n_quiet, len(quiet)), random_state=SEED)
    rows += _in_sectors(pd.DataFrame({"tic": quiet, "signal": "quiet-" + quiet.astype(str),
                                      "label": "other", "source": "quiet_star"}), early, 1)

    table = pd.DataFrame(rows)
    table["signal"] = table["signal"] + "@s" + table["sector"].astype(str)
    columns = ["tic", "signal", "period_d", "t0_btjd", "dur_d", "depth_ppm", "label", "source",
               "sector", "key", "must_find", "sep_arcsec"]
    table = table.reindex(columns=columns).drop_duplicates("signal").reset_index(drop=True)
    check_separate(table, splits)
    return table


def check_separate(table: pd.DataFrame, splits: dict) -> None:
    """Refuse extra data that shares a star or a held-out sector with the evaluation."""
    evaluated = {t for name in ("val", "test", "holdout") for t in splits[name]}
    if set(table["tic"]) & evaluated:
        raise ValueError("Extra data contains evaluation stars")
    if set(table["sector"]) & set(splits["holdout_sectors"]):
        raise ValueError("Extra data contains held-out sectors")
    if not set(table["label"]) <= set(CLASSES):
        raise ValueError("Extra data contains an unknown label")


# ---------------------------------------------------------------- processing

def hide_planet(lc: dict, seed: int = SEED):
    """(light curve with one small planet in it, its ephemeris), or None if nothing suitable.

    Radii and periods are drawn at random until the dip is faint but not hopeless. Every
    choice uses the star's own number as the seed, so a rerun gives the same planets.
    """
    from .inject import inject
    from .preprocess import clean, detrend
    from .search import snr_of

    rng = np.random.default_rng([seed, int(lc["tic"])])
    for _ in range(12):
        radius = float(np.exp(rng.uniform(*np.log(INJECTED_RADII))))
        period = float(np.exp(rng.uniform(np.log(0.6), np.log(12.0))))
        star = inject(lc, radius, period, rng, details=True)
        if star is None:  # size unknown, or the planet would orbit inside the star
            continue
        hidden, t0, dur = star
        time, flux = clean(hidden["time"], hidden["pdcsap_flux"])
        depth, snr, n = snr_of(time, detrend(time, flux, dur, period, t0), period, t0, dur)
        if n >= 2 and depth > 0 and INJECTED_SNR[0] <= snr <= INJECTED_SNR[1]:
            return hidden, {"period_d": period, "t0_btjd": t0, "dur_d": dur,
                            "depth_ppm": depth * 1e6}
    return None


def process_extra(rows: list[dict], allow_local: bool = False) -> list[dict]:
    """Like dataset.process_star. A quiet star is used twice: as it is, and with a planet."""
    from .dataset import examples_of, fetch_rows

    lc, failed = fetch_rows(rows, allow_local)
    if failed:
        return failed
    out = examples_of(lc, rows)
    if rows[0]["source"] == "quiet_star":
        try:
            planet = hide_planet(lc)
        except ValueError:
            planet = None
        if planet:
            hidden, ephemeris = planet
            row = {**rows[0], **ephemeris, "label": "transit", "source": "injected_planet",
                   "signal": rows[0]["signal"].replace("quiet-", "injected-"), "must_find": False}
            out += examples_of(hidden, [row], max_signals=1)
    return out


def add_extra(views, scalars, table, splits):
    """The first dataset with the extra rows after it, or unchanged if there are none.

    Returns (views, scalars, table, real, injected). The last two mark the extra rows, which
    belong to no split: only the training code may use them, and only to train.
    """
    from .config import EXAMPLE_DIR
    from .dataset import load_arrays

    none = np.zeros(len(table), bool)
    if not (EXAMPLE_DIR / EXTRA_EXAMPLES).exists():
        return views, scalars, table, none, none
    if FROZEN_SPLITS.exists() and splits != load_frozen()[0]:
        raise ValueError("The splits differ from models/splits.json, which the extra data was built for")
    more_views, more_scalars = load_arrays(EXTRA_EXAMPLES)
    more = pd.read_csv(EXAMPLE_DIR / EXTRA_TABLE)
    check_separate(more, splits)
    injected = np.r_[none, more["source"] == "injected_planet"]
    real = np.r_[none, more["source"] != "injected_planet"]
    views = {k: np.concatenate([v, more_views[k]]) for k, v in views.items()}
    table = pd.concat([table, more.reindex(columns=table.columns)], ignore_index=True)
    return views, np.concatenate([scalars, more_scalars]), table, real, injected


def masks_without_extra(table, splits, extra) -> dict:
    """Rows of each split, first dataset only.

    Further sectors of a training star carry its number, so they look like training rows. They
    must not count as such: the model trained on the first dataset alone would learn from them.
    """
    from .dataset import split_mask

    masks = {n: split_mask(table, splits, n) for n in ("train", "val", "test", "holdout")}
    if any((masks[n] & extra).any() for n in ("val", "test", "holdout")):
        raise ValueError("Extra rows ended up in the evaluation")
    return {n: m & ~extra for n, m in masks.items()}
