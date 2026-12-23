"""Download light curves one star at a time, keep a small extract, delete the raw files."""

import tempfile
from pathlib import Path

import numpy as np

from .config import LIGHTCURVE_DIR, ON_KAGGLE, SCRATCH_DIR

COLUMNS = (
    "sap_flux", "pdcsap_flux", "pdcsap_flux_err",
    "centroid_col", "centroid_row", "quality",
)


def extract_path(tic: int) -> Path:
    return LIGHTCURVE_DIR / f"tic{tic}.npz"


def fetch_star(tic: int, allow_local: bool = False) -> Path | None:
    """Save the first available sector of SPOC 2-minute data for one star.

    Raw FITS files go in a temporary folder that is removed before this returns.
    Gives back the extract's path, or None if the star has no 2-minute data.
    """
    out = extract_path(tic)
    if out.exists():
        return out
    if not (ON_KAGGLE or allow_local):
        raise RuntimeError("Downloads run on Kaggle. Pass allow_local=True to override.")

    import lightkurve as lk  # heavy, and only installed with the "data" extra

    found = lk.search_lightcurve(f"TIC {tic}", mission="TESS", author="SPOC", exptime=120)
    if len(found) == 0:
        return None

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="skia-", dir=SCRATCH_DIR) as raw:
        # TODO (you, later): choose the sector on purpose. EB epochs come from sectors
        # 1-26, and a small period error grows over the years to a later sector.
        lc = found[0].download(download_dir=raw, quality_bitmask="default")
        save_extract(out, lc, tic)
    return out


def save_extract(out: Path, lc, tic: int) -> None:
    """Write the columns we need as one compressed file. Time is in BTJD days."""
    data = {"time": np.asarray(lc.time.value, dtype="float64")}
    for name in COLUMNS:
        values = lc[name]
        if name == "quality":
            data[name] = np.asarray(values, dtype="int32")
        else:
            if hasattr(values, "filled"):  # masked columns: turn gaps into NaN
                values = values.filled(np.nan)
            data[name] = np.asarray(getattr(values, "value", values), dtype="float32")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, tic=tic, sector=lc.meta["SECTOR"], **data)


def load_extract(tic: int) -> dict:
    with np.load(extract_path(tic)) as f:
        return {k: f[k] for k in f.files}
