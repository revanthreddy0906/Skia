"""Search, centroid, views and rules on made-up stars where the truth is known."""

import numpy as np
import pytest

from skia.preprocess import clean, detrend
from skia.search import match_period, search
from skia.vetting import rule_based_class
from skia.views import SCALARS, VIEWS, make_example


def run_search(lc, **kwargs):
    time, flux = clean(lc["time"], lc["pdcsap_flux"])
    return search(time, detrend(time, flux, 0.25), **kwargs)[0]


@pytest.mark.parametrize("method", ["tls", "bls"])
def test_search_finds_a_planet(star, method):
    signals = run_search(star(spots=0.005), max_signals=1, method=method)
    assert match_period(signals[0].period_d, 3.0) == "P"
    assert signals[0].depth == pytest.approx(0.01, rel=0.1)
    assert signals[0].snr > 20


def test_search_is_quiet_on_noise(star):
    assert run_search(star(depth=0.0), max_signals=1) == []


def test_equal_dips_at_half_phase_mean_half_the_period(star):
    signals = run_search(star(period=6.0, second=0.01), max_signals=1)
    assert match_period(signals[0].period_d, 3.0) == "P"


def test_a_secondary_eclipse_is_not_a_second_signal(star):
    signals = run_search(star(depth=0.05, second=0.02), max_signals=3)
    assert len(signals) == 1 and match_period(signals[0].period_d, 3.0) == "P"


def test_example_shapes(star):
    ex = make_example(star(), 3.0, 1401.0, 0.12)
    assert {k: v.shape for k, v in ex["views"].items()} == VIEWS
    assert ex["scalars"].shape == (len(SCALARS),)
    assert np.isfinite(ex["scalars"]).all()
    assert ex["views"]["local"].min() == pytest.approx(-1)
    assert abs(ex["views"]["secondary"]).max() < 0.4


@pytest.mark.parametrize("shift", [0.0, 2.5])
def test_centroid_recovers_where_the_dip_came_from(star, shift):
    got = make_example(star(shift_px=shift), 3.0, 1401.0, 0.12)["centroid"]
    assert got["offset_px"] == pytest.approx(shift, abs=0.15)


@pytest.mark.parametrize("kind, kwargs", [
    ("transit", {}),
    ("eclipse", {"depth": 0.2, "second": 0.08, "v_shape": True}),
    ("eclipse", {"odd": 0.016}),
    ("blend", {"shift_px": 2.5}),
    ("other", {"depth": 1e-4}),
])
def test_rules(star, kind, kwargs):
    ex = make_example(star(**kwargs), 3.0, 1401.0, 0.12)
    assert rule_based_class(ex["named"]) == kind


def test_a_signal_the_sector_does_not_show_is_refused(star):
    with pytest.raises(ValueError):
        make_example(star(), 30.0, 1401.0, 0.12)
