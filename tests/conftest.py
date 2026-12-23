import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))


def fake_star(depth=0.01, period=3.0, t0=1401.0, dur=0.12, second=0.0, odd=None, v_shape=False,
              shift_px=0.0, noise=5e-4, seed=0, spots=0.0, tic=1, sector=5):
    """A made-up 27-day star. `shift_px` puts the dip on a neighbour that far to the right."""
    rng = np.random.default_rng(seed)
    time = np.arange(1400, 1427, 2 / 1440)
    time = time[(time < 1413) | (time > 1414)]  # the gap between the two orbits

    def dip(centre, size):
        x = np.abs((time - centre + period / 2) % period - period / 2) / (dur / 2)
        shape = np.clip(1 - x, 0, 1) if v_shape else np.clip((1 - x) / 0.2, 0, 1)
        return np.asarray(size) * shape

    number = np.round((time - t0) / period).astype(int)
    main = np.where(number % 2 == 1, depth if odd is None else odd, depth)
    lost = dip(t0, main) + dip(t0 + period / 2, second)
    flux = 1 - lost + spots * np.sin(2 * np.pi * time / 5) + rng.normal(0, noise, len(time))
    n = len(time)
    # Centre of light moves away from a source that dims: -x d / (1 - d).
    moved = -shift_px * lost / (1 - lost)
    return {
        "tic": tic, "sector": sector, "camera": 1, "crowdsap": 1.0, "time": time,
        "momentum_dumps": np.array([1405.0]), "sap_flux": (flux * 1000).astype("float32"),
        "pdcsap_flux": (flux * 1000).astype("float32"),
        "pdcsap_flux_err": np.full(n, noise * 1000, "float32"),
        "centroid_col": (100 + moved + rng.normal(0, 2e-4, n)).astype("float64"),
        "centroid_row": (200 + rng.normal(0, 2e-4, n)).astype("float64"),
        "pos_corr_col": np.zeros(n, "float32"), "pos_corr_row": np.zeros(n, "float32"),
        "tmag": 10.0, "teff": 5700.0, "logg": 4.4, "radius": 1.0, "ra": 10.0, "dec": -5.0,
    }


@pytest.fixture
def star():
    return fake_star
