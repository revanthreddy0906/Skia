"""Fetch the two label catalogues and pick the week 1 stars."""

import pandas as pd

from .config import CATALOG_DIR

TOI_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?format=csv&query="
    "select+tid,toi,tfopwg_disp,pl_orbper,pl_tranmid,pl_trandurh,pl_trandep,st_tmag+from+toi"
)
EB_URL = (
    "https://archive.stsci.edu/hlsps/tess-ebs/"
    "hlsp_tess-ebs_tess_lcf-ffi_s0001-s0026_tess_v1.0_cat.csv"
)


def _cached_csv(url: str, name: str) -> pd.DataFrame:
    path = CATALOG_DIR / name
    if not path.exists():
        df = pd.read_csv(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
    return pd.read_csv(path)


def load_toi() -> pd.DataFrame:
    """TOI table, one row per SIGNAL (a star can have several).

    Units: pl_orbper days, pl_tranmid full BJD, pl_trandurh HOURS, pl_trandep ppm.
    tfopwg_disp: CP/KP planet, FP/FA not a planet, PC/APC undecided.
    """
    return _cached_csv(TOI_URL, "toi.csv")


def load_ebs() -> pd.DataFrame:
    """TESS eclipsing binary catalogue (Prsa et al. 2022), sectors 1-26 only.

    Useful columns: tess_id, signal_id, bjd0, period, morph_coeff, prim_width_pf, sectors.
    Widths are in PHASE units: multiply by the period to get days.
    The readme calls bjd0 "BJD", but the catalogue's live site shows values like 1602.8,
    which is already BTJD. Check the CSV before converting.
    """
    return _cached_csv(EB_URL, "tess_ebs.csv")


def select_targets(toi: pd.DataFrame, ebs: pd.DataFrame, n_each: int = 50) -> pd.DataFrame:
    """Pick the week 1 stars: n_each TOIs and n_each eclipsing binaries.

    Return columns: tic, period_d, t0_btjd, dur_d, group ("toi_planet", "toi_fp" or "eb").

    TODO (you):
      1. TOIs: keep CP/KP as toi_planet and FP/FA as toi_fp. Drop PC/APC. Take some of each.
      2. Drop rows with a missing or zero period, epoch or duration.
      3. Keep periods below about 13 days, so one sector shows at least two dips.
      4. Keep one signal per star, and make sure no star is in both groups.
         What should happen to a TOI false positive that is also in the EB catalogue?
      5. Convert units: hours to days, and epochs to BTJD (config.BTJD_OFFSET).
         TOI epochs are full BJD. Look at ebs["bjd0"] before you subtract anything.
      6. Sample with a fixed random_state, so everyone gets the same stars.
    """
    raise NotImplementedError("Fill in select_targets() in src/skia/catalogs.py")
