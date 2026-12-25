"""Score unconfirmed TESS candidates, and check the scoring on stars already settled.

Each star is searched afresh, in up to eight sectors together, without telling the search
where the catalogue says the dips are. A candidate then has to pass two separate tests:

    found       our own search reports the catalogued period (or its half or double)
    transit     the classifier says the dips look like a transit

Every signal is scored three ways: on the sectors joined together, on each sector alone and
averaged, and as the app does it (alone where single sectors show the dip clearly, joined
where they do not). Settled stars decide which score the ranking uses. The first model does
all of it, except that a dip too faint for single sectors goes to the model trained on
joined ones, as in the app.

A high rank means "worth a closer look". It is not a discovery and not a confirmation.
"""

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
import pandas as pd

from . import multisector, vetting
from .config import CLASSES, MIN_SNR
from .download import _get, BUCKET, read_fits
from .pipeline import load_model, load_model_for
from .preprocess import clean, detrend, fold
from .search import match_period, search
from .views import make_example

KEEP = ("log_snr", "log_depth", "log_radius", "odd_even_sigma", "secondary_ratio", "secondary_sigma",
        "centroid_offset_px", "centroid_sigma", "crowdsap", "flatness")


def fetch(keys: dict[int, str]) -> list[dict]:
    """The chosen sectors of one star, kept in memory only. A few that fail are skipped."""
    def one(key):
        try:
            return read_fits(_get(BUCKET + key))
        except (OSError, ValueError, KeyError):
            return None

    with ThreadPoolExecutor(4) as pool:
        lcs = [lc for lc in pool.map(one, keys.values()) if lc is not None]
    if not lcs:
        raise ValueError("None of the light curves could be read")
    return lcs


def _predict(examples: list[dict], model) -> tuple[np.ndarray, np.ndarray]:
    views = {k: np.stack([e["views"][k] for e in examples]) for k in examples[0]["views"]}
    return model.predict(views, np.stack([e["scalars"] for e in examples]))


def _rounded(probs) -> dict:
    return {c: round(float(p), 4) for c, p in zip(CLASSES, probs)}


def is_faint(n_sectors: int, n_clear: int) -> bool:
    """Too faint for single sectors, so judged on joined ones. The app is never sure of these."""
    return n_sectors > 1 and n_clear < 2


def score_signal(lcs: list[dict], period_d: float, t0: float, dur_d: float) -> dict:
    """Class probabilities for one signal: joined sectors, and each sector on its own."""
    joined = (multisector.make_example(lcs, period_d, t0, dur_d) if len(lcs) > 1
              else make_example(lcs[0], period_d, t0, dur_d))
    alone = []
    for lc in lcs:
        try:
            alone.append(make_example(lc, period_d, t0, dur_d))
        except ValueError:
            continue  # too few dips in that sector
    probs, spread = _predict([joined, *alone], load_model())
    named = joined["named"]
    clear = [1 + i for i, e in enumerate(alone) if 10 ** e["named"]["log_snr"] >= MIN_SNR]
    if is_faint(len(lcs), len(clear)):
        probs[0], spread[0] = (x[0] for x in _predict([joined], load_model_for(True)))
    return {
        "joined": _rounded(probs[0]), "spread": round(float(spread[0, 0]), 4),
        "alone": _rounded(probs[1:].mean(0)) if alone else None,
        "app": _rounded(probs[clear if len(clear) > 1 else [0]].mean(0)),
        "sectors_scored": len(alone), "sectors_clear": len(clear), "rules": vetting.rule_based_class(named),
        "failed_checks": [c["name"] for c in vetting.checks(named) if c["passed"] is False],
        **{k: round(float(named[k]), 4) if np.isfinite(named[k]) else None for k in KEEP},
    }


def _search(lcs, max_signals):
    if len(lcs) > 1:
        return multisector.search(multisector.prepare(lcs), max_signals=max_signals)[0]
    time, flux = clean(lcs[0]["time"], lcs[0]["pdcsap_flux"])
    found, _ = search(time, detrend(time, flux, 0.25), max_signals=max_signals)
    return [s for s in found if s.snr >= MIN_SNR]


def measure_star(tic: int, keys: dict[int, str], catalogued=(), max_signals: int = 3) -> dict:
    """Search one star and score what turns up. Failures come back with a reason.

    `catalogued` holds (period, time, duration) of the signals of interest. The search never
    uses them. They only save time: once the strongest dip turns out to be the only one that
    is wanted, there is no need to look for weaker ones.
    """
    out = {"tic": int(tic), "sectors": sorted(keys), "signals": [], "error": ""}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lcs = fetch(keys)
            out |= {k: lcs[0][k] if np.isfinite(lcs[0][k]) else None for k in ("tmag", "teff", "radius")}
            found = _search(lcs, 1)
            first = [asdict(s) for s in found]
            if first and not (len(catalogued) == 1 and match(first, *catalogued[0])[0]):
                found = _search(lcs, max_signals)
            for s in found:
                entry = {"period_d": s.period_d, "t0_btjd": s.t0_btjd, "dur_d": s.dur_d,
                         "depth": s.depth, "strength": s.sde, "n_transits": s.n_transits}
                entry = {k: float(v) for k, v in entry.items()}
                try:
                    entry |= score_signal(lcs, s.period_d, s.t0_btjd, s.dur_d)
                except ValueError as err:
                    entry["error"] = str(err)
                out["signals"].append(entry)
    except ValueError as err:
        out["error"] = str(err)
    return out


def rescore_faint(star: dict, keys: dict[int, str]) -> dict:
    """The same star with its faint signals scored again, for when only the model for them changed."""
    faint = [s for s in star["signals"] if "app" in s and is_faint(len(star["sectors"]), s["sectors_clear"])]
    if faint:
        lcs = fetch(keys)
        for s in faint:
            s |= score_signal(lcs, s["period_d"], s["t0_btjd"], s["dur_d"])
    return star


def match(signals: list[dict], period_d: float, t0: float, dur_d: float) -> tuple[dict | None, str]:
    """The found signal that is the catalogued one, and how the periods relate."""
    for s in signals:
        alias = match_period(s["period_d"], period_d)
        if alias is None:
            continue
        # As in dataset.py: the catalogue's timing error grows with every orbit since its epoch.
        off = abs(fold(np.array([s["t0_btjd"]]), min(s["period_d"], period_d), t0)[0])
        if off < max(dur_d, 0.1) + 2e-4 * abs(s["t0_btjd"] - t0):
            return s, alias
    return None, ""


SCORES = ("app", "alone", "joined")


def attach(table: pd.DataFrame, stars: dict[int, dict]) -> pd.DataFrame:
    """One row per catalogued signal with what our search and model made of it.

    `stars` is {tic: measure_star() result}. A signal the search did not find scores 0: no
    dip was confirmed, so there is nothing to rank.
    """
    rows = []
    for r in table.to_dict("records"):
        star = stars[r["tic"]]
        s, alias = match(star["signals"], r["period_d"], r["t0_btjd"], r["dur_d"])
        s = s if s and "app" in s else None
        r |= {"found": alias if s else "", "n_sectors": len(star["sectors"]),
              "sectors": " ".join(map(str, star["sectors"])), "star_error": star["error"], "tmag": star.get("tmag"), "star_radius": star.get("radius")}
        for k in SCORES:
            r[k] = s[k]["transit"] if s and s[k] else 0.0
        r["faint"] = bool(s and is_faint(len(star["sectors"]), s["sectors_clear"]))
        if s:
            r |= {"our_period_d": s["period_d"], "our_t0_btjd": s["t0_btjd"], "our_dur_d": s["dur_d"],
                  "our_depth": s["depth"], "n_dips": int(s["n_transits"]), "snr": 10 ** s["log_snr"],
                  "radius_earth": 10 ** s["log_radius"] if s["log_radius"] is not None else np.nan,
                  "class": max(CLASSES, key=s["app"].get), "spread": s["spread"],
                  "sectors_clear": s["sectors_clear"], "failed_checks": "; ".join(s["failed_checks"])}
        rows.append(r)
    return pd.DataFrame(rows)
