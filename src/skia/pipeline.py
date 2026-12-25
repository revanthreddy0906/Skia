"""The whole pipeline for one star: light curve in, classified signals out.

Everything returned is plain JSON, so the app can store it and send it as is.
"""

import csv
import io
from functools import lru_cache

import numpy as np

from . import confidence, explain, multisector, vetting
from .centroid import difference_image
from .config import CLASSES, MIN_SDE, MIN_SNR, MODEL_DIR
from .preprocess import bin_time, clean, detrend, fold
from .search import match_period, search
from .views import N_GLOBAL, N_LOCAL, bin_median, make_example

MODEL_FILE = "skia.pt"
SECTOR_MODEL_FILE = "skia_sectors.pt"   # for dips too faint for single sectors


def _load(name):
    path = MODEL_DIR / name
    if not path.exists():
        return None
    from .train import Ensemble

    return Ensemble.load(path)


@lru_cache(maxsize=1)
def load_model():
    """The trained ensemble, or None when no checkpoint has been published yet."""
    return _load(MODEL_FILE)


@lru_cache(maxsize=1)
def load_sector_model():
    """The ensemble that learned from joined sectors too, or None."""
    return _load(SECTOR_MODEL_FILE)


def load_model_for(joined: bool):
    """The model for one sector or for joined ones, or None when nothing was published."""
    model = load_model()
    return (load_sector_model() or model) if joined and model else model


def _numbers(x, digits=6):
    """Round for a smaller response, and turn NaN into null, which JSON needs."""
    return [None if not np.isfinite(v) else round(float(v), digits) for v in np.asarray(x)]


def _number(v, digits=6):
    return round(float(v), digits) if v is not None and np.isfinite(v) else None


def classify(example: dict, joined: bool = False) -> dict:
    """Class probabilities from the model, or the rules alone when there is no model.

    `joined` says that the example comes from several sectors, which has its own model.
    """
    rules = {"class": vetting.rule_based_class(example["named"]),
             "checks": vetting.checks(example["named"])}
    model = load_model_for(joined)
    if model is None:
        return {"method": "rules", "class": rules["class"], "probabilities": None,
                "spread": None, "rules": rules}
    views = {k: v[None] for k, v in example["views"].items()}
    probs, spread = model.predict(views, example["scalars"][None])
    return {
        "method": "model", "class": CLASSES[int(probs[0].argmax())],
        "probabilities": dict(zip(CLASSES, _numbers(probs[0], 4))),
        "spread": dict(zip(CLASSES, _numbers(spread[0], 4))), "rules": rules,
    }


def classify_sectors(sectors: list[dict], example: dict, signal) -> tuple[dict, dict]:
    """Classify a signal found in several sectors together: (answer, example to explain).

    When single sectors show the dip clearly, the single-sector model judges each of them and
    the answers are averaged. Only a dip too faint for that is judged from all sectors joined,
    by the model that learned from joined sectors: scripts/train_sectors.py compares the two.
    An average has no single input to explain, so that is the sector most sure of the answer.
    """
    joined = {**classify(example, joined=True), "joined": True}
    if joined["probabilities"] is None:
        return joined, example
    answers = []
    for lc in sectors:
        try:
            one = make_example(lc, signal.period_d, signal.t0_btjd, signal.dur_d)
        except ValueError:
            continue
        if 10 ** one["named"]["log_snr"] >= MIN_SNR:
            answers.append((classify(one), one, lc["sector"]))
    if len(answers) < 2:
        return joined, example
    for key in ("probabilities", "spread"):
        joined[key] = {c: round(float(np.mean([a[key][c] for a, _, _ in answers])), 4) for c in CLASSES}
    name = max(CLASSES, key=joined["probabilities"].get)
    _, surest, sector = max(answers, key=lambda a: a[0]["probabilities"][name])
    return {**joined, "joined": False, "class": name, "sectors_judged": len(answers), "explained_sector": sector}, surest


@lru_cache(maxsize=1)
def sure_from() -> float | None:
    """The confidence an answer needs, or None when it was never measured for this model."""
    measured = confidence.load(MODEL_DIR / MODEL_FILE)
    return measured and measured["threshold"]


def is_sure(classification: dict) -> bool | None:
    """Whether the model may name a class. None: no probabilities, or no threshold to use.

    The threshold was measured on single sectors. For the model that judges joined sectors, no
    probability made faint answers right 95% of the time on validation stars, so none is enough.
    """
    if not classification["probabilities"] or sure_from() is None:
        return None
    return not classification.get("joined") and max(classification["probabilities"].values()) >= sure_from()


def why(example: dict, signal, joined: bool = False) -> dict | None:
    """What drove the model's answer: see explain.py. None when there is no model."""
    model = load_model_for(joined)
    if model is None:
        return None
    import torch

    # The search library leaves the thread count at "all cores". Two analyses at once then
    # fight over them, and thousands of small network calls take minutes instead of a second.
    torch.set_num_threads(1)
    # Thousands of small questions: not worth a turn on a shared GPU.
    model = getattr(model, "on_cpu", model)
    views, scalars = example["views"], example["scalars"]
    h = explain.highlights(model, views, scalars, signal.period_d, signal.dur_d)
    half = len(h["value"]) // 2
    parts = {
        kind: [{"hours": _number(c * 24, 4), "length": _number(w * 24, 4), "push": _number(v, 3),
                "key": bool(k)}
               for c, w, v, k in zip(*(h[name][part] for name in ("centre_d", "length_d", "value", "key")))]
        for kind, part in (("brightness", slice(half)), ("position", slice(half, None)))}
    background, kinds = explain.load_background(), None
    if background:
        kinds = explain.evidence(model, views, scalars, background, CLASSES.index(h["class"]))["kinds"]
    return {
        "class": h["class"], "stretches": parts,
        "evidence": kinds and {name: _number(v, 3) for name, v in kinds.items()},
        **{name: _number(h[name], 4) for name in ("probability", "without_key", "only_key", "all_flat")},
    }


def analyze(lc: dict | list[dict], *, max_signals=3, fit=True, fetch_pixels=None,
            progress=lambda _: None) -> dict:
    """Search one light curve, then classify and measure every signal.

    Given a list, the sectors of one star, they are searched together. `fetch_pixels` is a
    function returning the target pixel file's bytes. When given, the difference-image test
    runs on the strongest signal.
    """
    progress("Cleaning and detrending")
    sectors = lc if isinstance(lc, list) else None
    if sectors:
        lc = multisector.join(sectors)
    time, flux = clean(lc["time"], lc["pdcsap_flux"])
    flat, trend = detrend(time, flux, 0.25, return_trend=True)
    if sectors:
        progress(f"Searching {len(sectors)} sectors together")
        signals, spectrum = multisector.search(multisector.prepare(sectors), max_signals=max_signals)
    else:
        progress("Searching for periodic dips")
        signals, spectrum = search(time, flat, max_signals=max_signals)

    results = []
    for i, signal in enumerate(signals, 1):
        progress(f"Classifying signal {i} of {len(signals)}")
        try:
            example = (multisector.make_example if sectors else make_example)(
                sectors or lc, signal.period_d, signal.t0_btjd, signal.dur_d)
        except ValueError as err:
            results.append({"ephemeris": _ephemeris(signal), "error": str(err)})
            continue
        answer, explained = (classify_sectors(sectors, example, signal) if sectors
                             else (classify(example), example))
        entry = {
            "ephemeris": _ephemeris(signal), "significant": bool(sectors or signal.snr >= MIN_SNR),
            "classification": answer,
            "centroid": {k: _number(example["centroid"].get(k), 4)
                         for k in ("offset_px", "offset_sigma", "error_px")},
            "planet_radius_earth": _number(10 ** example["named"]["log_radius"], 3),
            "folded": _folded(example, signal), "why": why(explained, signal, bool(answer.get("joined"))), "fit": None, "fit_error": None, "pixels": None,
        }
        # Last, so that it judges the probabilities the page shows.
        entry["classification"]["sure"] = is_sure(entry["classification"])
        if fit and entry["classification"]["class"] == "transit":
            progress(f"Fitting a transit model to signal {i}")
            try:
                from .transit_fit import fit_transit

                entry["fit"] = fit_transit(example["time"], example["flat"], signal.period_d,
                                           signal.t0_btjd, signal.dur_d)
            except ValueError as err:
                entry["fit_error"] = str(err)
        if fetch_pixels and i == 1:
            progress("Checking the pixels")
            try:
                entry["pixels"] = _clean_json(difference_image(
                    fetch_pixels(), signal.period_d, signal.t0_btjd, signal.dur_d))
            except (OSError, ValueError) as err:
                entry["pixels"] = {"error": str(err)}
        results.append(entry)

    model = load_model()
    width = (30 if sectors else 10) / 1440  # what the page plots, not what is searched
    t10, f10, _ = bin_time(time, flux, width)
    _, flat10, _ = bin_time(time, flat, width)
    _, trend10, _ = bin_time(time, trend, width)
    return {
        "star": {k: _number(lc.get(k), 4) for k in ("tmag", "teff", "logg", "radius", "ra", "dec")}
        | {"tic": lc.get("tic"), "sector": lc.get("sector"), "sectors": lc.get("sectors")},
        "signals": results, "min_sde": multisector.MIN_POWER if sectors else MIN_SDE, "min_snr": MIN_SNR,
        "model": None if model is None else {"arch": model.arch, "networks": len(model.models), "sure_from": sure_from()},
        "light_curve": {
            "time": _numbers(t10, 4), "flux": _numbers(f10), "trend": _numbers(trend10),
            "flat": _numbers(flat10), "momentum_dumps": _numbers(np.unique(np.round(lc["momentum_dumps"], 2)), 2),
        },
        "periodogram": _thin(spectrum),
    }


def _ephemeris(s) -> dict:
    return {k: _number(v, 6) if k != "n_transits" else int(v) for k, v in s.as_dict().items()}


def _clean_json(d):
    if isinstance(d, dict):
        return {k: _clean_json(v) for k, v in d.items()}
    if isinstance(d, list):
        return [_clean_json(v) for v in d]
    return _number(d, 4) if isinstance(d, float) else d


def _folded(example, signal) -> dict:
    """Folded points near the dip, plus the binned views the page plots."""
    phase, flat = example["phase"], example["flat"]
    wide = min(4 * signal.dur_d, signal.period_d / 2)
    near = np.flatnonzero(np.abs(phase) < wide)
    near = near[:: max(len(near) // 1500, 1)]
    depth = signal.depth if signal.depth > 0 else 1e-6

    def unscale(view):  # back from "dip = -1" to relative flux
        size = 1 - example["local_min"]
        return _numbers(1 + view[0] * size)

    hours = np.linspace(-wide, wide, N_LOCAL + 1) * 24
    # Second fold centred half a period away, on its own so a shallow eclipse is visible.
    return {
        "hours": _numbers(phase[near] * 24, 4), "flux": _numbers(flat[near]),
        "bin_hours": _numbers((hours[:-1] + hours[1:]) / 2, 4),
        **{name: unscale(example["views"][name]) for name in ("local", "secondary", "odd", "even")},
        # The network's centroid input, turned back into pixels.
        "centroid_px": [_numbers(3 * np.arctanh(np.clip(v, -0.99, 0.99)), 3)
                        for v in example["views"]["centroid"]],
        "orbit_hours": _numbers(((np.arange(N_GLOBAL) + 0.5) / N_GLOBAL - 0.5) * signal.period_d * 24, 4),
        "orbit": _numbers(bin_median(phase, flat, N_GLOBAL, signal.period_d / 2)),
        "depth": _number(depth),
    }


def _thin(spectrum, n=1500):
    """Keep the highest point in each of n slices, so no peak disappears."""
    if spectrum is None:
        return None
    order = np.argsort(spectrum["period"])
    period, power = spectrum["period"][order], spectrum["power"][order]
    keep = [chunk[np.argmax(power[chunk])]
            for chunk in np.array_split(np.arange(len(period)), min(n, len(period)))]
    return {"period": _numbers(period[keep], 5), "power": _numbers(power[keep], 3)}


def read_csv(raw: bytes) -> dict:
    """An uploaded light curve: a header with `time` and `flux` columns, time in days."""
    try:
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    except (UnicodeDecodeError, csv.Error) as err:
        raise ValueError("That file is not a readable CSV") from err
    names = {k.strip().lower(): k for k in (rows[0] if rows else {}) if k}
    if "time" not in names or "flux" not in names:
        raise ValueError("The CSV needs a header row with 'time' and 'flux' columns")

    def number(text):
        try:
            return float(text)
        except (TypeError, ValueError):
            return np.nan

    time = np.array([number(r[names["time"]]) for r in rows])
    flux = np.array([number(r[names["flux"]]) for r in rows])
    ok = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[ok], flux[ok]
    if len(time) < 500:
        raise ValueError("Too few points: at least 500 rows are needed")
    if not 5 <= np.ptp(time) <= 60:
        raise ValueError("The light curve must cover 5 to 60 days, with time in days")
    order = np.argsort(time)
    blank = np.full(len(time), np.nan)
    return {
        "tic": None, "sector": None, "time": time[order], "pdcsap_flux": flux[order],
        "centroid_col": blank, "centroid_row": blank, "pos_corr_col": blank,
        "pos_corr_row": blank, "momentum_dumps": np.array([]), "crowdsap": 1.0,
        **{k: np.nan for k in ("tmag", "teff", "logg", "radius", "ra", "dec")},
    }
