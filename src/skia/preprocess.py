"""Clean, detrend and fold a light curve. This is the science part, and it is yours."""

import numpy as np


def clean(time: np.ndarray, flux: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return time and flux without gaps or upward spikes, with flux divided by its median.

    TODO (you):
      1. Drop NaNs from both arrays together.
      2. Divide by the median, so a normal star sits at 1.0.
      3. Remove points far ABOVE the median (about 3 sigma).
         Never clip low points: those are the transits.
    """
    raise NotImplementedError("Fill in clean() in src/skia/preprocess.py")


def detrend(time: np.ndarray, flux: np.ndarray, dur_d: float) -> np.ndarray:
    """Remove slow stellar and instrument trends, keeping the dips.

    TODO (you): call wotan.flatten(time, flux, method="biweight", window_length=...).
      - The window is in DAYS. Start at 3 * dur_d.
      - Too short a window eats the transit. Try 1x, 3x and 10x and compare the depths.
      - Deep eclipses are easily distorted. For EBs, compare SAP and PDCSAP flux, and
        look at wotan's transit_mask to protect the eclipses.
    """
    raise NotImplementedError("Fill in detrend() in src/skia/preprocess.py")


def fold(time: np.ndarray, period_d: float, t0_btjd: float) -> np.ndarray:
    """Return each point's time from the nearest dip, in days, from -P/2 to +P/2.

    TODO (you): phase = ((t - t0 + P/2) mod P) - P/2
      - time and t0 must both be BTJD. Mixing BJD and BTJD gives a plausible plot
        with the dip in the wrong place. tests/test_preprocess.py checks this.
    """
    raise NotImplementedError("Fill in fold() in src/skia/preprocess.py")
