"""Does combining sectors find smaller planets? Measured with hidden planets.

    python scripts/measure_sectors.py run --part tune       used to choose MIN_POWER
    python scripts/measure_sectors.py tune                  compares thresholds on those stars
    python scripts/measure_sectors.py run --part measure    the stars behind the reported numbers
    python scripts/measure_sectors.py report                writes models/sector_measurements.json and a figure

Every made-up planet is hidden in all sectors of a quiet star, then searched for in three ways:

    one    the usual search on one sector, exactly as scripts/build_dataset.py measures it
    each   the usual search on every sector separately, counting a hit in any of them
    all    the combined search

Quiet stars come from the training split only, and never from the held-out sectors. Not on
Kaggle, add --allow-local: about 1,000 light curves are downloaded, 0.4 MB each once saved.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from skia import multisector
from skia.config import MIN_SDE, MIN_SNR, MODEL_DIR, OUTPUT_DIR
from skia.dataset import index_sectors
from skia.download import all_sectors, fetch_key
from skia.inject import add_planet, draw_planet, upside_down
from skia.preprocess import clean, detrend
from skia.search import match_period, search_once

RADII = [1, 2, 3, 4, 6, 8, 11, 1.5, 2.5]  # the first seven as in build_dataset.py, same planets
PERIODS_D = (0.6, 10.0)
FEWEST_SECTORS = 3
N_TUNE = 60


def pick_stars() -> pd.DataFrame:
    """Quiet training stars with enough sectors, in a fixed random order."""
    table = pd.read_csv(MODEL_DIR / "predictions.csv")
    held_out = set(json.loads((MODEL_DIR / "splits.json").read_text())["holdout_sectors"])
    quiet = table[(table["source"] == "quiet_star") & (table["split"] == "train")]
    index = index_sectors([s for s in all_sectors() if s not in held_out])
    rows = []
    for r in quiet.sort_values("tic").itertuples():
        keys = index.get(r.tic, {})
        if len(keys) >= FEWEST_SECTORS and r.sector in keys:
            chosen = multisector.choose_sectors(keys, include=r.sector)
            rows.append({"tic": int(r.tic), "sector": int(r.sector),
                         "keys": {s: keys[s] for s in chosen}})
    stars = pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True)
    stars["part"] = np.where(stars.index < N_TUNE, "tune", "measure")
    return stars


def _usual(lc) -> dict:
    time, flux = clean(lc["time"], lc["pdcsap_flux"])
    s, _ = search_once(time, detrend(time, flux, 0.25))
    return {"period": s.period_d, "sde": s.sde, "snr": s.snr} if s else {"period": np.nan, "sde": 0, "snr": 0}


def _all_ways(lcs: dict, sector: int) -> dict:
    single = {s: _usual(lc) for s, lc in lcs.items()}
    found, _ = multisector.find_candidates(multisector.prepare(list(lcs.values())))
    out = {f"one_{k}": v for k, v in single[sector].items()}
    out["each"] = json.dumps([[v["period"], v["sde"], v["snr"]] for v in single.values()])
    # Every candidate is kept, so that thresholds can be compared without searching again.
    out["all"] = json.dumps([{"period": round(c.signal.period_d, 6), "power": round(c.signal.sde, 3),
                              "rise": round(c.rise, 3), "steady": round(c.steady, 3),
                              "dips": c.signal.n_transits,
                              "duration": round(c.signal.dur_d, 4)} for c in found])
    return out


def measure_star(star: dict, radii, allow_local: bool) -> list[dict]:
    """The star as it is, upside down, and with each planet hidden in it."""
    import warnings

    warnings.simplefilter("ignore")
    try:
        lcs = {s: fetch_key(star["tic"], s, k, allow_local) for s, k in star["keys"].items()}
        first = lcs[star["sector"]]
        same = {"tic": star["tic"], "part": star["part"], "sectors": len(lcs), "tmag": first["tmag"],
                "star_radius": first["radius"],
                "span_d": max(lc["time"][-1] for lc in lcs.values()) - min(lc["time"][0] for lc in lcs.values())}
        out = [{**same, "trial": "as is", **_all_ways(lcs, star["sector"])},
               {**same, "trial": "upside down",
                **_all_ways({s: upside_down(lc) for s, lc in lcs.items()}, star["sector"])}]
        rng = np.random.default_rng([0, star["tic"]])
        for radius in RADII:
            period = float(np.exp(rng.uniform(*np.log(PERIODS_D))))
            planet = draw_planet(first, radius, period, rng)
            if planet and radius in radii:
                hidden = {s: add_planet(lc, planet) for s, lc in lcs.items()}
                out.append({**same, "trial": "planet", "radius_earth": radius, "period_d": period,
                            "depth_ppm": 1e6 * planet[2] ** 2, **_all_ways(hidden, star["sector"])})
    except (OSError, ValueError) as err:
        print(f"TIC {star['tic']} left out: {err}")
        return []
    return out


def run(args):
    stars = pick_stars()
    stars = stars[stars["part"] == args.part].head(args.stars or None)
    print(f"{len(stars)} stars, {sum(map(len, stars['keys']))} light curves", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(measure_star, s, args.radii, args.allow_local) for s in stars.to_dict("records")]
        for i, job in enumerate(as_completed(jobs), 1):
            rows += job.result()
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} stars", flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table["order"] = table["trial"].map({"as is": 0, "upside down": 1, "planet": 2})
    table = table.sort_values(["tic", "order", "radius_earth"]).drop(columns="order")
    table.to_csv(OUTPUT_DIR / f"sectors_{args.part}.csv", index=False)


def judge(table: pd.DataFrame, min_power: float, max_rise: float) -> pd.DataFrame:
    """Did each way of searching report anything, and was it the hidden planet?"""
    def usual(period, sde, snr, true):
        passed = sde >= MIN_SDE and snr >= MIN_SNR
        return passed, bool(passed and np.isfinite(true) and match_period(period, true))

    rows = []
    for r in table.itertuples():
        one = usual(r.one_period, r.one_sde, r.one_snr, r.period_d)
        each = [usual(*found, r.period_d) for found in json.loads(r.each)]
        best = next((c for c in json.loads(r.all)
                     if c["rise"] < max_rise and c["steady"] > multisector.MIN_STEADY), None)
        passed = bool(best and best["power"] >= min_power)
        rows.append({"one_any": one[0], "one_hit": one[1],
                     "each_any": any(a for a, _ in each), "each_hit": any(h for _, h in each),
                     "all_any": passed,
                     "all_hit": bool(passed and r.trial == "planet" and match_period(best["period"], r.period_d))})
    return pd.concat([table.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def quiet_only(table: pd.DataFrame) -> pd.DataFrame:
    """As in build_dataset.py: a star that passes the one-sector gate may hold a real signal."""
    alone = table[table["trial"] == "as is"].set_index("tic")["one_sde"]
    return table[table["tic"].map(alone) < MIN_SDE]


def _share(hits) -> dict:
    """Share, count and 95% Wilson interval."""
    n, p, z = len(hits), float(np.mean(hits)), 1.96
    middle, half = (p + z * z / 2 / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n**2)
    return {"share": round(p, 4), "count": n,
            "low": round((middle - half) / (1 + z * z / n), 4), "high": round((middle + half) / (1 + z * z / n), 4)}


def summarise(table: pd.DataFrame, min_power: float, max_rise: float) -> dict:
    table = judge(quiet_only(table), min_power, max_rise)
    planets, inverted = table[table["trial"] == "planet"], table[table["trial"] == "upside down"]
    ways = ("one", "each", "all")
    return {
        "min_power": min_power, "max_rise": max_rise, "stars": int(table["tic"].nunique()),
        "median_sectors": float(inverted["sectors"].median()),
        "false_alarms_inverted": {w: _share(inverted[f"{w}_any"]) for w in ways},
        "by_radius": {f"{r:g}": {w: _share(g[f"{w}_hit"]) for w in ways}
                      for r, g in planets.groupby("radius_earth")},
        "from_1.5_to_2.5_by_sectors": {
            name: {w: _share(g[f"{w}_hit"]) for w in ways}
            for name, g in planets[planets["radius_earth"].between(1.5, 2.5)].groupby(
                pd.cut(planets["sectors"], [2, 4, 7, 8], labels=["3-4", "5-7", "8"]), observed=True)},
    }


def tune(args):
    """What each threshold would give on the tuning stars."""
    table = pd.read_csv(OUTPUT_DIR / "sectors_tune.csv")
    for rise in (0.4, 0.5, 0.6, 0.7):
        for power in (6, 6.5, 7, 7.5, 8, 9):
            got = summarise(table, power, rise)
            alarm = got["false_alarms_inverted"]
            found = "  ".join(f"{r}: {v['one']['share']:.2f} {v['each']['share']:.2f} {v['all']['share']:.2f}"
                              for r, v in got["by_radius"].items())
            print(f"rise {rise} power {power}  false {alarm['one']['share']:.3f} {alarm['each']['share']:.3f} "
                  f"{alarm['all']['share']:.3f}  found {found}")


def report(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    got = summarise(pd.read_csv(OUTPUT_DIR / "sectors_measure.csv"), multisector.MIN_POWER, multisector.MAX_RISE)
    (MODEL_DIR / "sector_measurements.json").write_text(json.dumps(got, indent=1) + "\n")
    print(json.dumps(got, indent=1))
    sizes = sorted(got["by_radius"], key=float)
    fig, ax = plt.subplots(figsize=(5.5, 3.8), layout="constrained")
    for way, name, colour in (("one", "One sector", "#8a8fa8"), ("each", "Each sector on its own", "#e8833a"),
                              ("all", "Sectors combined", "#43359b")):
        v = [got["by_radius"][s][way] for s in sizes]
        share = np.array([x["share"] for x in v])
        error = [share - [x["low"] for x in v], [x["high"] for x in v] - share]
        ax.errorbar([float(s) for s in sizes], 100 * share, 100 * np.array(error), fmt="o-", capsize=2,
                    lw=1.5, ms=4, color=colour, label=name)
    ax.set(xlabel="Hidden planet radius (Earth radii)", ylabel="Found (%)", ylim=(0, 102),
           title="Hidden planets found in the same stars")
    ax.legend(loc="lower right")
    fig.savefig(MODEL_DIR / "sector_recovery.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    steps = parser.add_subparsers(dest="step", required=True)
    s = steps.add_parser("run")
    s.add_argument("--part", choices=("tune", "measure"), required=True)
    s.add_argument("--stars", type=int, default=0, help="only this many stars, as a trial")
    s.add_argument("--radii", type=float, nargs="+", default=RADII)
    s.add_argument("--allow-local", action="store_true")
    steps.add_parser("tune")
    steps.add_parser("report")
    args = parser.parse_args()
    {"run": run, "tune": tune, "report": report}[args.step](args)
