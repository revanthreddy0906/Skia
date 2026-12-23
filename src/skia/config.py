"""Paths and constants. The same code runs on the Mac and on Kaggle.

Override either location with an environment variable:
    SKIA_DATA_DIR     small files worth keeping (catalogues, processed light curves)
    SKIA_SCRATCH_DIR  raw FITS files, deleted as soon as each star is processed
"""

import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ

_default_data = Path("/kaggle/working/skia-data") if ON_KAGGLE else REPO_ROOT / "data"

DATA_DIR = Path(os.environ.get("SKIA_DATA_DIR", _default_data))
SCRATCH_DIR = Path(os.environ.get("SKIA_SCRATCH_DIR", tempfile.gettempdir()))

CATALOG_DIR = DATA_DIR / "catalogs"
LIGHTCURVE_DIR = DATA_DIR / "lightcurves"
OUTPUT_DIR = DATA_DIR / "outputs" if ON_KAGGLE else REPO_ROOT / "outputs"

# TESS light curves store time as BTJD = BJD - 2457000.
BTJD_OFFSET = 2457000.0
