"""Training examples made from several sectors of a star, for signals too faint for one.

Two kinds, both searched and measured exactly as the app does it (multisector.py):

    real       the labelled signals of the first dataset, seen in all their sectors at once
    made up    quiet stars with something faint hidden in every sector:
                 planets    drawn with a transit model
                 faded      a real eclipsing binary or a real blend, scaled down until it is
                            faint. The dip AND the shift of the centre of light are scaled the
                            way a fainter culprit at the same place would scale them.
                 nothing    the strongest dip of the star itself, and of the star upside down

Only signals that the combined search finds become examples. Stars keep the split of
models/splits.json. A made-up signal belongs to the split of its quiet star, and a faded one
is always a copy of a signal from that same split. Outside the held-out stars, the held-out
sectors are never opened.
"""

import numpy as np

from . import multisector
from .config import MIN_SNR
from .dataset import _same_dip
from .download import fetch_key
from .inject import add_planet, draw_planet, upside_down
from .preprocess import clean, detrend, fold
from .search import Signal, snr_of
from .transit_fit import duration
from .views import make_example

RADII = (1.0, 4.0)           # Earth radii
PERIODS_D = (0.5, 12.0)
FADED_SNR = (3.5, 12.0)      # strength of a faded signal in one sector
PLANETS_PER_STAR = 4
MIN_TRAIN_POWER = 6.0        # a little below the app's 7.5, to learn what near misses look like


def allowed_sectors(have: dict, split: str, holdout_sectors) -> dict:
    """{sector: key} that this split may use."""
    return dict(have) if split == "holdout" else {s: k for s, k in have.items() if s not in holdout_sectors}


# ---------------------------------------------------------------- fading a real signal

def template_of(lc: dict, period_d: float, t0: float, dur_d: float) -> dict:
    """The average shape of a clear signal over two orbits, and where its light comes from."""
    ex = make_example(lc, period_d, t0, dur_d)
    phase = (ex["time"] - t0 + period_d / 2) % (2 * period_d)   # dips at P/2 (even) and 3P/2 (odd)
    n = int(np.clip(2 * period_d / (dur_d / 10), 100, 1500))
    index = np.minimum((phase / (2 * period_d) * n).astype(int), n - 1)
    count = np.bincount(index, minlength=n)
    seen = count > 0
    lost = np.bincount(index, 1 - ex["flat"], n)[seen] / count[seen]
    offset = [float(ex["centroid"].get(f"offset_{a}", np.nan)) for a in ("col", "row")]
    if not np.isfinite(offset).all():
        raise ValueError("No centroid for this signal")
    return {"period_d": period_d, "dur_d": dur_d, "depth": 10 ** ex["named"]["log_depth"] / 1e6,
            "at": (np.flatnonzero(seen) + 0.5) / n * 2 * period_d, "lost": lost, "offset": offset}


def add_faded(lc: dict, template: dict, t0: float, depth: float) -> dict:
    """Put a scaled-down copy of a real signal into one light curve, centroids included."""
    period = template["period_d"]
    phase = (lc["time"] - t0 + period / 2) % (2 * period)
    lost = np.interp(phase, template["at"], template["lost"], period=2 * period)
    lost = np.clip(lost * depth / template["depth"], -0.5, 0.9)
    crowd = lc["crowdsap"] if np.isfinite(lc["crowdsap"]) and lc["crowdsap"] > 0 else 1.0
    # centroid.py reads an offset x from a shift s as x = -s (1 - d) / d. This is its inverse.
    pull = -(lost * crowd) / (1 - lost * crowd)
    col, row = template["offset"]
    return {**lc, "pdcsap_flux": lc["pdcsap_flux"] * (1 - lost),
            "centroid_col": lc["centroid_col"] + col * pull, "centroid_row": lc["centroid_row"] + row * pull}


def depth_for(lc: dict, period_d: float, dur_d: float, snr: float) -> float:
    """The depth that gives this SNR in this one sector, from the star's own noise."""
    time, flux = clean(lc["time"], lc["pdcsap_flux"])
    depth, got, _ = snr_of(time, detrend(time, flux, dur_d), period_d, time[0], dur_d)
    if not (np.isfinite(got) and got != 0):
        raise ValueError("Noise cannot be measured")
    return snr * abs(depth / got)


# ---------------------------------------------------------------- one signal -> one example

def example_of(lcs: list[dict], signal: Signal, believable: bool, classify=None) -> dict:
    """Arrays and notes for one signal of the combined search. Raises ValueError if unusable."""
    ex = multisector.make_example(lcs, signal.period_d, signal.t0_btjd, signal.dur_d)
    singles = []
    for lc in lcs:
        try:
            singles.append(make_example(lc, signal.period_d, signal.t0_btjd, signal.dur_d))
        except ValueError:
            continue
    snrs = [10 ** e["named"]["log_snr"] for e in singles]
    out = {
        "views": ex["views"], "scalars": ex["scalars"],
        "sectors": " ".join(str(lc["sector"]) for lc in lcs), "n_sectors": len(lcs),
        "tmag": lcs[0]["tmag"], "power": signal.sde, "believable": believable,
        "used_period_d": signal.period_d, "used_t0_btjd": signal.t0_btjd, "used_dur_d": signal.dur_d,
        "snr": 10 ** ex["named"]["log_snr"], "depth": 10 ** ex["named"]["log_depth"] / 1e6,
        "best_single_snr": max(snrs, default=0.0), "clear_sectors": int(sum(s >= MIN_SNR for s in snrs)),
    }
    if classify:
        out |= classify(ex, [e for e, s in zip(singles, snrs) if s >= MIN_SNR])
    return out


def _search(lcs):
    """[(signal, believable)] in the order the app would consider them."""
    found, _ = multisector.find_candidates(multisector.prepare(lcs))
    return sorted(((c.signal, bool(c.believable)) for c in found), key=lambda x: not x[1])


def real_examples(rows: list[dict], lcs: list[dict], classify=None) -> list[dict]:
    """Every labelled signal of one star that the combined search finds."""
    signals, _ = multisector.search(multisector.prepare(lcs), min_power=MIN_TRAIN_POWER)
    out = []
    for row in rows:
        match, how = next(((s, a) for s in signals if (a := _same_dip(s, row))), (None, ""))
        note = {**row, "kind": "real", "found": how, "error": ""}
        if match is None:
            out.append({**note, "error": "combined search did not find it"})
            continue
        try:
            out.append({**note, **example_of(lcs, match, True, classify)})
        except ValueError as err:
            out.append({**note, "error": str(err)})
    return out


def made_up_examples(tic: int, lcs: list[dict], sources: list[tuple], seed=0, classify=None) -> list[dict]:
    """What the combined search says about one quiet star, as it is and with faint things hidden.

    `sources` holds (label, name, template) of the real signals to fade, one attempt each.
    """
    rng = np.random.default_rng([seed, tic])
    first = max(lcs, key=lambda lc: len(lc["time"]))
    out = []

    def attempt(kind, label, name, hidden, truth=None, **notes):
        note = {"tic": tic, "signal": name, "kind": kind, "label": label, "error": "", **notes}
        if truth:
            note |= dict(zip(("period_d", "t0_btjd", "dur_d"), truth))
        try:
            found = _search(hidden)
            if truth:  # like the app: the first believable dip, which must be the hidden one
                found = [(s, b) for s, b in found[:1] if _same_dip(s, note)]
            signal, believable = found[0] if found else (None, False)
            if signal is None or not signal.depth > 0 or (truth and signal.sde < MIN_TRAIN_POWER):
                out.append({**note, "error": "combined search did not find it"})
                return
            out.append({**note, **example_of(hidden, signal, believable, classify)})
        except ValueError as err:
            out.append({**note, "error": str(err)})

    attempt("nothing", "other", f"nothing-{tic}", lcs)
    attempt("nothing", "other", f"inverted-{tic}", [upside_down(lc) for lc in lcs])
    for i in range(PLANETS_PER_STAR):
        radius, period = (float(np.exp(rng.uniform(*np.log(r)))) for r in (RADII, PERIODS_D))
        planet = draw_planet(first, radius, period, rng)
        if planet:
            attempt("planet", "transit", f"planet-{tic}-{i}", [add_planet(lc, planet) for lc in lcs],
                    (period, planet[0], duration(planet)), radius_earth=radius)
    for label, name, template in sources:
        snr = float(np.exp(rng.uniform(*np.log(FADED_SNR))))
        period, dur = template["period_d"], template["dur_d"]
        t0 = float(first["time"][0] + rng.uniform(0, period))
        try:
            depth = min(depth_for(first, period, dur, snr), 0.5 * template["depth"])
        except ValueError:
            continue
        attempt("faded", label, f"faded-{name}-in-{tic}",
                [add_faded(lc, template, t0, depth) for lc in lcs], (period, t0, dur), copy_of=name)
    return out


def load_sectors(tic: int, keys: dict, allow_local=False) -> list[dict]:
    """The light curves of these sectors, leaving out any that cannot be read."""
    out = []
    for sector, key in sorted(keys.items()):
        try:
            lc = fetch_key(tic, sector, key, allow_local)
            clean(lc["time"], lc["pdcsap_flux"])
            out.append(lc)
        except (OSError, ValueError):
            continue
    return out
