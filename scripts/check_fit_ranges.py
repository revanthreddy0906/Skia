"""Do the fit's 68% ranges hold the truth 68% of the time?

    python scripts/check_fit_ranges.py --stars 100 --allow-local

Hides one planet in each of many quiet stars, runs the app's own search and fit on it, and
counts. A hidden planet's length and depth are known exactly. A catalogue's are not: its values
have errors of their own, and they often come from other sectors or another pipeline.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from skia.config import MODEL_DIR, OUTPUT_DIR
from skia.download import fetch_star
from skia.preprocess import clean, detrend
from skia.search import match_period, search
from skia.transit_fit import duration, fit_transit, transit_model
from skia.views import make_example

NAMES = ("period_d", "duration_h", "depth_ppm")


def hide_planet(lc, rng):
    """A planet whose dips stand 12 to 150 times above the noise. Returns light curve and truth."""
    star = lc["radius"] if np.isfinite(lc["radius"]) else 1.0
    time, flux = np.asarray(lc["time"], "float64"), lc["pdcsap_flux"]
    noise = np.nanstd(np.diff(flux)) / np.sqrt(2) / np.nanmedian(flux)
    period = float(np.exp(rng.uniform(np.log(0.8), np.log(10))))
    a = 4.2 * period ** (2 / 3) * star ** (-2 / 3)  # as in skia.inject
    if a < 1.8:
        raise ValueError("Orbit too close to the star")
    points = 27 / a / np.pi * 720  # 2-minute points inside the dips of one sector
    snr = np.exp(rng.uniform(np.log(12), np.log(150)))
    rp = float(np.clip(np.sqrt(snr * noise / np.sqrt(points)), 0.005, 0.18))
    t0 = np.nanmin(time) + rng.uniform(0, period)
    theta = (t0, period, rp, a, rng.uniform(0, 0.85), rng.uniform(0.1, 0.5), rng.uniform(0.2, 0.5))
    truth = {"period_d": period, "duration_h": duration(theta) * 24,
             "depth_ppm": 1e6 * (1 - transit_model(theta, np.array([t0]))[0])}
    return {**lc, "pdcsap_flux": flux * transit_model(theta, time, 2 / 1440)}, truth


def check_one(job):
    tic, sector, allow_local = job
    out = {"tic": tic, "sector": sector}
    try:
        lc = fetch_star(tic, sector, allow_local=allow_local)
        if lc is None:
            raise ValueError("No light curve")
        lc, truth = hide_planet(lc, np.random.default_rng([1, tic]))
        time, flux = clean(lc["time"], lc["pdcsap_flux"])
        found, _ = search(time, detrend(time, flux, 0.25), max_signals=1)
        if not found or match_period(found[0].period_d, truth["period_d"]) != "P":
            raise ValueError("The search missed it")
        where = (found[0].period_d, found[0].t0_btjd, found[0].dur_d)
        example = make_example(lc, *where)
        fit = fit_transit(example["time"], example["flat"], *where)
    except (ValueError, OSError) as err:
        return {**out, "error": str(err)}
    for name in NAMES:
        out |= {f"{name}_true": truth[name], name: fit[name]["value"],
                f"{name}_low": fit[name]["low"], f"{name}_high": fit[name]["high"]}
    return {**out, "converged": fit["converged"], "error": ""}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--stars", type=int, default=100)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    parser.add_argument("--allow-local", action="store_true", help="download even when not on Kaggle")
    args = parser.parse_args()

    # Training stars only, so the test and held-out stars stay unseen.
    table = pd.read_csv(MODEL_DIR / "predictions.csv")
    quiet = table[(table["source"] == "quiet_star") & (table["split"] == "train")
                  & (table["p_other"] > 0.8)].sort_values("tic")
    quiet = quiet.sample(min(args.stars, len(quiet)), random_state=0)
    jobs = [(int(r.tic), int(r.sector), args.allow_local) for r in quiet.itertuples()]
    with ProcessPoolExecutor(args.workers) as pool:
        fits = pd.DataFrame(pool.map(check_one, jobs))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fits.to_csv(OUTPUT_DIR / "fit_ranges.csv", index=False)

    ok = fits[fits["error"] == ""]
    print(fits.loc[fits["error"] != "", "error"].value_counts().to_string())
    result = {"fitted": len(ok), "converged": int(ok["converged"].sum())}
    for name in NAMES:
        true = ok[f"{name}_true"]
        inside = float(((true >= ok[f"{name}_low"]) & (true <= ok[f"{name}_high"])).mean())
        result[name] = {"median_error_pct": float(100 * (ok[name] / true - 1).abs().median()),
                        "inside_68_interval": inside,
                        "chance_error": float(np.sqrt(inside * (1 - inside) / max(len(ok), 1)))}
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
