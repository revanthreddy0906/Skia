import numpy as np
import pytest

from skia.transit_fit import duration, fit_transit, red_noise_factor, transit_model

TRUTH = (1401.0, 3.0, 0.1, 9.0, 0.3, 0.3, 0.3)


def test_fit_recovers_the_truth_within_its_errors():
    rng = np.random.default_rng(3)
    time = np.arange(1400, 1427, 2 / 1440)
    flux = transit_model(TRUTH, time) + rng.normal(0, 1.5e-3, len(time))
    true_dur = duration(TRUTH)
    got = fit_transit(time, flux, 3.0008, 1400.99, true_dur * 0.9, steps=900, burn=400)
    true_depth = 1e6 * (1 - transit_model(TRUTH, np.array([1401.0]))[0])
    for name, truth in [("period_d", 3.0), ("t0_btjd", 1401.0),
                        ("duration_h", true_dur * 24), ("depth_ppm", true_depth)]:
        g = got[name]
        sigma = (g["high"] - g["low"]) / 2
        assert abs(g["value"] - truth) < 3.5 * sigma, name
    assert got["period_d"]["high"] - got["period_d"]["low"] < 0.001
    assert got["depth_ppm"]["value"] == pytest.approx(true_depth, rel=0.03)


def test_red_noise_widens_the_errors_and_white_noise_does_not():
    rng = np.random.default_rng(0)
    time = np.concatenate([p * 3.0 + np.arange(-0.2, 0.2, 5 / 1440) for p in range(8)])
    phase = (time + 1.5) % 3.0 - 1.5
    white = rng.normal(size=len(time))
    slow = np.repeat(rng.normal(size=len(time) // 12 + 1), 12)[:len(time)]
    in_time = phase + np.round(time / 3.0) * 100
    assert red_noise_factor(white, phase, 0.13, in_time) < 1.3
    assert red_noise_factor(white + slow, phase, 0.13, in_time) > 1.8
