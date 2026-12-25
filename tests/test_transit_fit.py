import numpy as np
import pytest

from skia.preprocess import bin_time
from skia.transit_fit import duration, fit_transit, level_each_dip, red_noise_factor, transit_model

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


def test_blur_is_the_average_over_the_exposure():
    exposure = 10 / 1440
    fine = np.arange(1400.8, 1401.2, exposure / 100)
    time, flux, _ = bin_time(fine, transit_model(TRUTH, fine), exposure, fine[0] - exposure / 200)
    error = transit_model(TRUTH, time, exposure) - flux
    assert np.abs(error).max() < 1e-4  # of a dip 0.0115 deep


def test_length_is_not_biased_when_the_noise_is_tiny():
    truth = (1401.0, 1.55, 0.07, 6.2, 0.78, 0.34, 0.38)  # a short dip with long, slanted edges
    time = np.arange(1400, 1427, 2 / 1440)
    flux = transit_model(truth, time, 2 / 1440) + np.random.default_rng(0).normal(0, 5e-5, len(time))
    got = fit_transit(time, flux, 1.55, 1401.0, duration(truth), steps=900, burn=400)
    assert got["duration_h"]["value"] == pytest.approx(duration(truth) * 24, rel=0.01)


def test_each_dip_keeps_its_own_level():
    rng = np.random.default_rng(0)
    dip = np.repeat([0, 1, 2], 20)
    sigma = rng.uniform(1, 2, 60)
    residual = rng.normal(size=60)
    shifted = residual + np.array([5.0, -3.0, 1.0])[dip] / sigma
    np.testing.assert_allclose(level_each_dip(shifted, sigma, dip), level_each_dip(residual, sigma, dip))


def test_chains_move_when_the_best_orbit_touches_the_star():
    rng = np.random.default_rng(1)
    time = np.arange(1400, 1427, 2 / 1440)
    # A dip a third of the orbit long: least squares ends inside the star.
    flux = 1 - 0.002 * (np.abs((time - 1401 + 2) % 4 - 2) < 0.65) + rng.normal(0, 1e-3, len(time))
    got = fit_transit(time, flux, 4.0, 1401.0, 1.3, steps=300, burn=100)
    assert got["duration_h"]["high"] - got["duration_h"]["low"] > 0.01


def test_chains_have_the_right_width():
    """The moves must reproduce a known spread. emcee's snooker move fails this."""
    import emcee

    from skia.transit_fit import moves

    rng = np.random.default_rng(0)
    sampler = emcee.EnsembleSampler(28, 7, lambda x: -0.5 * np.sum(x**2, axis=1), moves=moves(),
                                    vectorize=True)
    sampler.random_state = np.random.RandomState(0).get_state()
    sampler.run_mcmc(rng.normal(size=(28, 7)), 8000)
    assert sampler.get_chain(discard=1000, flat=True).std() == pytest.approx(1, abs=0.02)


def test_many_dips_are_fitted_quickly_and_correctly():
    truth = (1401.0, 0.5, 0.07, 3.0, 0.4, 0.3, 0.3)
    time = np.concatenate([np.arange(a, a + 27, 2 / 1440) for a in (1400, 2100)])  # 108 dips
    flux = transit_model(truth, time, 2 / 1440) + np.random.default_rng(0).normal(0, 1e-3, len(time))
    got = fit_transit(time, flux, 0.5, 1401.0, duration(truth), steps=900, burn=400)
    depth = 1e6 * (1 - transit_model(truth, np.array([1401.0]))[0])
    for name, true in (("duration_h", duration(truth) * 24), ("depth_ppm", depth), ("period_d", 0.5)):
        g = got[name]
        assert abs(g["value"] - true) < 3 * (g["high"] - g["low"]) / 2, name
