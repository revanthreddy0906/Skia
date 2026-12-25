"""Collect signals from ordinary TESS stars, without labels, for pretraining.

    python scripts/build_unlabelled.py --stars 20000

About 20,000 stars take 1.5 to 3 hours on 4 CPU cores and 100 MB of disk: light curves are read
in memory and only the network inputs are kept. Start it again to carry on after a stop.
"""

import argparse
import os

import numpy as np
import pandas as pd

from skia import unlabelled
from skia.config import DATA_DIR, ON_KAGGLE
from skia.dataset import index_sectors
from skia.download import all_sectors

STARS, PLACES = DATA_DIR / "unlabelled_stars.csv", DATA_DIR / "evaluation_places.npy"


def main(args):
    if not (ON_KAGGLE or args.allow_local):
        raise SystemExit("Bulk downloads do not belong on the laptop. --allow-local overrides this.")
    if not (STARS.exists() and PLACES.exists()):
        splits, frozen = unlabelled.load_frozen()
        print("Listing every 2-minute light curve on MAST...")
        index = index_sectors(all_sectors())
        places = unlabelled.evaluation_positions(index, splits, frozen)
        STARS.parent.mkdir(parents=True, exist_ok=True)
        np.save(PLACES, places)
        unlabelled.pick_stars(index, args.stars, splits, frozen).to_csv(STARS, index=False)
        print(f"{len(index)} stars listed, {len(places)} evaluation stars to stay clear of")
    unlabelled.build(pd.read_csv(STARS).head(args.stars), np.load(PLACES), workers=args.workers)
    _, _, table = unlabelled.load_unlabelled()
    print(f"{len(table)} signals of {table['tic'].nunique()} stars, "
          f"{(table['sde'] >= 7).mean():.0%} above the detection gate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--stars", type=int, default=20000)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--allow-local", action="store_true")
    main(parser.parse_args())
