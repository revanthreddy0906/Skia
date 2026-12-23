import numpy as np

from skia.preprocess import clean, detrend, fold


def test_fold_puts_the_dip_at_zero():
    period, t0 = 3.0, 1401.0
    phase = fold(np.array([t0, t0 + period, t0 + 5 * period, t0 + 0.5]), period, t0)
    np.testing.assert_allclose(phase, [0, 0, 0, 0.5], atol=1e-9)


def test_clean_keeps_dips_and_removes_spikes():
    rng = np.random.default_rng(0)
    time = np.arange(1000) * 0.01
    flux = 500 * (1 + rng.normal(0, 1e-3, 1000))
    flux[100] = 600       # spike: must go
    flux[200:210] = 450   # dip: must stay
    flux[300] = np.nan
    t, f, extra = clean(time, flux, np.arange(1000))
    assert np.isfinite(f).all() and len(t) == len(f) == len(extra)
    assert f.max() < 1.05
    assert (f < 0.95).sum() == 10
    np.testing.assert_allclose(extra * 0.01, t)


def test_detrend_removes_the_trend_and_keeps_the_depth():
    rng = np.random.default_rng(1)
    time = np.arange(0, 27, 2 / 1440)
    period, t0, dur, depth = 4.0, 1.5, 0.15, 0.01
    flux = 1 + 0.02 * np.sin(2 * np.pi * time / 6) + rng.normal(0, 1e-3, len(time))
    inside = np.abs(fold(time, period, t0)) < dur / 2
    flux[inside] -= depth
    flat = detrend(time, flux, dur, period, t0)
    assert np.std(flat[~inside]) < 1.3e-3
    assert abs((1 - np.median(flat[inside])) / depth - 1) < 0.05
