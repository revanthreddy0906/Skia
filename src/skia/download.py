"""Fetch SPOC 2-minute light curves from MAST's public S3 bucket.

Files are read in memory and only a small extract is saved, so raw FITS files never
touch the disk. The bucket needs no account. Its layout is

    tess/public/tid/s{sector}/{TIC as 16 digits, split in fours}/..._s_lc.fits
"""

import http.client
import io
import time as _time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import LIGHTCURVE_DIR, ON_KAGGLE

BUCKET = "https://stpubdata.s3.amazonaws.com/"
_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"

# Same bits as lightkurve's default TESS mask: attitude tweaks, safe mode, coarse point,
# Earth point, zero crossing, momentum dumps, manual excludes, impulsive outliers and
# insufficient targets.
QUALITY_BITMASK = 17087
MOMENTUM_DUMP_BIT = 32

# FITS column -> name in our extract
FLOAT_COLUMNS = {
    "SAP_FLUX": "sap_flux",
    "PDCSAP_FLUX": "pdcsap_flux",
    "PDCSAP_FLUX_ERR": "pdcsap_flux_err",
    "MOM_CENTR1": "centroid_col",
    "MOM_CENTR2": "centroid_row",
    "POS_CORR1": "pos_corr_col",
    "POS_CORR2": "pos_corr_row",
}
STAR_KEYS = {
    "tmag": "TESSMAG", "teff": "TEFF", "logg": "LOGG", "radius": "RADIUS",
    "ra": "RA_OBJ", "dec": "DEC_OBJ",
}


def _get(url: str, tries: int = 4, first_bytes: int | None = None) -> bytes:
    headers = {"Range": f"bytes=0-{first_bytes - 1}"} if first_bytes else {}
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as err:
            if err.code < 500 or attempt == tries - 1:
                raise
        except (OSError, http.client.HTTPException) as err:  # the second: cut off half way
            if attempt == tries - 1:
                raise err if isinstance(err, OSError) else OSError(f"Download was cut off: {err}") from err
        _time.sleep(2**attempt)


def _list(prefix: str, delimiter: str = "") -> list[str]:
    """Every key (or sub-folder, when a delimiter is given) under a prefix."""
    found, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if delimiter:
            query["delimiter"] = delimiter
        if token:
            query["continuation-token"] = token
        root = ET.fromstring(_get(BUCKET + "?" + urllib.parse.urlencode(query)))
        tag = f"{_NS}CommonPrefixes/{_NS}Prefix" if delimiter else f"{_NS}Contents/{_NS}Key"
        found += [e.text for e in root.findall(tag)]
        token = root.findtext(f"{_NS}NextContinuationToken")
        if not token:
            return found


def all_sectors() -> list[int]:
    names = [int(p.rstrip("/").split("/")[-1][1:]) for p in _list("tess/public/tid/", "/")]
    return sorted(n for n in names if n < 1000)  # the bucket also has an odd test folder, s1751


def _folder(tic: int, sector: int) -> str:
    d = f"{tic:016d}"
    return f"tess/public/tid/s{sector:04d}/{d[:4]}/{d[4:8]}/{d[8:12]}/{d[12:]}/"


def find_sectors(tic: int, sectors: list[int] | None = None) -> dict[int, str]:
    """Which sectors have 2-minute data for one star: {sector: key}. About a second."""
    sectors = sectors or all_sectors()

    def look(sector):
        keys = [k for k in _list(_folder(tic, sector)) if k.endswith("s_lc.fits")]
        return sector, keys[0] if keys else None

    with ThreadPoolExecutor(32) as pool:
        return {s: k for s, k in pool.map(look, sectors) if k}


def list_sector(sector: int) -> dict[int, str]:
    """Every star with 2-minute data in one sector: {tic: key}."""
    keys = _list(f"tess/public/tid/s{sector:04d}/")
    return {int(k.rsplit("/", 1)[1].split("-")[2]): k for k in keys if k.endswith("s_lc.fits")}


def read_fits(raw: bytes) -> dict:
    """Turn one light-curve FITS file into a plain dictionary of arrays and numbers."""
    from astropy.io import fits

    with fits.open(io.BytesIO(raw), memmap=False) as hdus:
        head, table = hdus[0].header, hdus[1].data
        time, quality = table["TIME"], table["QUALITY"].astype("int32")
        good = ((quality & QUALITY_BITMASK) == 0) & np.isfinite(time)
        dumps = time[((quality & MOMENTUM_DUMP_BIT) > 0) & np.isfinite(time)]
        lc = {
            "tic": int(head["TICID"]),
            "sector": int(head["SECTOR"]),
            "camera": int(head["CAMERA"]),
            "crowdsap": _number(hdus[1].header.get("CROWDSAP")),
            "time": time[good].astype("float64"),
            "momentum_dumps": dumps.astype("float64"),
        }
        for column, name in FLOAT_COLUMNS.items():
            lc[name] = table[column][good].astype("float32")
        for name, key in STAR_KEYS.items():
            lc[name] = _number(head.get(key))
    return lc


def _number(value) -> float:
    return float(value) if isinstance(value, (int, float)) else float("nan")


def extract_path(tic: int, sector: int) -> Path:
    return LIGHTCURVE_DIR / f"tic{tic}_s{sector:04d}.npz"


def fetch_key(tic: int, sector: int, key: str, allow_local: bool = False) -> dict:
    """Load a star's extract, downloading it first if needed (about 2 MB, kept as 0.4 MB)."""
    out = extract_path(tic, sector)
    if out.exists():
        return load_extract(out)
    if not (ON_KAGGLE or allow_local):
        raise RuntimeError("Bulk downloads run on Kaggle. Pass allow_local=True to override.")
    lc = read_fits(_get(BUCKET + key))
    save_extract(out, lc)
    return lc


def fetch_star(tic: int, sector: int | None = None, near_btjd: float | None = None,
               allow_local: bool = False) -> dict | None:
    """One star, one sector. None if it has no 2-minute data.

    With no sector given, take the one closest to `near_btjd`. A catalogue period is never
    exact, and the error grows with every orbit between the epoch and the data.
    """
    found = find_sectors(tic, [sector] if sector else None)
    if not found:
        return None
    if sector is None:
        sector = nearest_sector(found, near_btjd)
    return fetch_key(tic, sector, found[sector], allow_local)


def nearest_sector(sectors, near_btjd: float | None) -> int:
    if near_btjd is None:
        return min(sectors)
    # Sector 1 started at BTJD 1325 and each lasts about 27.4 days. Later sectors drift
    # from this by up to a few weeks, which does not matter for choosing the nearest one.
    return min(sectors, key=lambda s: abs(1325 + 27.4 * (s - 0.5) - near_btjd))


def save_extract(out: Path, lc: dict) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez_compressed(tmp, **lc)
    tmp.replace(out)  # so an interrupted run never leaves half a file


def load_extract(path: Path) -> dict:
    with np.load(path) as f:
        return {k: f[k] if f[k].ndim else f[k].item() for k in f.files}


def fetch_pixels(tic: int, sector: int) -> bytes:
    """The target pixel file: about 50 MB, held in memory only."""
    keys = [k for k in _list(_folder(tic, sector)) if k.endswith("s_tp.fits")]
    if not keys:
        raise FileNotFoundError(f"No 2-minute pixel file for TIC {tic} in sector {sector}")
    return _get(BUCKET + keys[0])
