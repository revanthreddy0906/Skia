"""These are expected failures until you fill in src/skia/preprocess.py.

When you finish a function, its test shows as XPASS. Then delete its xfail line.
"""

import numpy as np
import pytest

from skia.preprocess import clean, fold

todo = pytest.mark.xfail(raises=NotImplementedError, reason="TODO: week 1")


@todo
def test_fold_puts_the_dip_at_zero():
    period, t0 = 3.0, 1401.0
    phase = fold(np.array([t0, t0 + period, t0 + 5 * period, t0 + 0.5]), period, t0)
    np.testing.assert_allclose(phase, [0, 0, 0, 0.5], atol=1e-9)


@todo
def test_clean_keeps_dips_and_removes_spikes():
    rng = np.random.default_rng(0)
    time = np.arange(1000) * 0.01
    flux = 500 * (1 + rng.normal(0, 1e-3, 1000))
    flux[100] = 600       # spike: must go
    flux[200:210] = 450   # dip: must stay
    flux[300] = np.nan
    t, f = clean(time, flux)
    assert np.isfinite(f).all() and len(t) == len(f)
    assert f.max() < 1.05
    assert (f < 0.95).sum() == 10
