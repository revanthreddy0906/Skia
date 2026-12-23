"""Week 1, in three steps. Run them in order, on Kaggle.

    python scripts/week1.py catalogs     fetch the two label tables (small)
    python scripts/week1.py download     fetch the 100 stars, keeping a small extract of each
    python scripts/week1.py plot TIC     three-panel figure for one star
"""

import argparse

import pandas as pd

from skia import catalogs
from skia.config import DATA_DIR

TARGETS = DATA_DIR / "week1_targets.csv"


def run_catalogs():
    toi, ebs = catalogs.load_toi(), catalogs.load_ebs()
    print(f"TOI signals: {len(toi)}")
    print(toi["tfopwg_disp"].value_counts(dropna=False).to_string())
    print(f"\nEclipsing binary signals: {len(ebs)}")
    print(ebs[["tess_id", "signal_id", "bjd0", "period", "prim_width_pf"]].head().to_string())


def run_download(allow_local: bool):
    from skia.download import fetch_star

    targets = catalogs.select_targets(catalogs.load_toi(), catalogs.load_ebs())
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    sectors, missing, failed = [], [], []
    for i, star in enumerate(targets.itertuples(), 1):
        try:
            lc = fetch_star(star.tic, near_btjd=star.t0_btjd, allow_local=allow_local)
        except (OSError, ValueError) as err:  # one bad star should not stop the run
            failed.append(star.tic)
            print(f"[{i}/{len(targets)}] TIC {star.tic}: failed, {err}")
            sectors.append(None)
            continue
        sectors.append(lc["sector"] if lc else None)
        if lc is None:
            missing.append(star.tic)
        print(f"[{i}/{len(targets)}] TIC {star.tic}: {'sector ' + str(lc['sector']) if lc else 'no 2-minute data'}")
    targets.assign(sector=pd.array(sectors, dtype="Int64")).to_csv(TARGETS, index=False)
    print(f"\nNo 2-minute data: {missing}\nFailed, run again to retry: {failed}")


def run_plot(tic: int):
    from skia.plots import plot_star

    targets = pd.read_csv(TARGETS).set_index("tic")
    star = targets.loc[tic]
    print(plot_star(tic, int(star.sector), star.period_d, star.t0_btjd, star.dur_d, f"TIC {tic} ({star.group})"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("catalogs")
    dl = steps.add_parser("download")
    dl.add_argument("--allow-local", action="store_true", help="download even when not on Kaggle")
    steps.add_parser("plot").add_argument("tic", type=int)
    args = parser.parse_args()
    if args.step == "catalogs":
        run_catalogs()
    elif args.step == "download":
        run_download(args.allow_local)
    else:
        run_plot(args.tic)
