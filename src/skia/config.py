"""Paths and constants. The same code runs on the Mac, on Kaggle and in the app.

Override any location with an environment variable:
    SKIA_DATA_DIR     small files worth keeping (catalogues, processed light curves)
    SKIA_MODEL_DIR    trained checkpoints and metrics
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ

_default_data = Path("/kaggle/working/skia-data") if ON_KAGGLE else REPO_ROOT / "data"
_default_models = Path("/kaggle/working/models") if ON_KAGGLE else REPO_ROOT / "models"

DATA_DIR = Path(os.environ.get("SKIA_DATA_DIR", _default_data))
MODEL_DIR = Path(os.environ.get("SKIA_MODEL_DIR", _default_models))

CATALOG_DIR = DATA_DIR / "catalogs"
LIGHTCURVE_DIR = DATA_DIR / "lightcurves"
EXAMPLE_DIR = DATA_DIR / "views"
OUTPUT_DIR = DATA_DIR / "outputs" if ON_KAGGLE else REPO_ROOT / "outputs"

# TESS light curves store time as BTJD = BJD - 2457000.
BTJD_OFFSET = 2457000.0

# Order matters: it is the order of the model's outputs.
CLASSES = ("transit", "eclipse", "blend", "other")

# The search needs two dips inside one 27-day sector.
MIN_PERIOD_D = 0.4
MAX_PERIOD_D = 13.0

# Detection gate, from the TLS documentation: SDE 7 is about a 1% false-alarm rate
# in white noise. Real light curves have red noise, so treat it as optimistic.
MIN_SDE = 7.0
MIN_SNR = 7.0
