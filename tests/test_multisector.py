"""Combined search on made-up stars: small planets, glitches, gaps and turned cameras."""

import json

import numpy as np
import pytest

from skia import multisector, pipeline
from skia.search import match_period, search_once


def sectors_of(star, n=4, gap_d=100.0, **kwargs):
    """The same star seen n times, gap_d days apart, with a dip that keeps its rhythm."""
    period, out = kwargs.pop("period", 3.0), []
    for i in range(n):
        # Moving the clock by i * gap_d moves the first dip by the same amount the other way.
        t0 = 1401.0 + (-i * gap_d) % period
        lc = star(period=period, t0=t0, seed=i, sector=5 + i, **kwargs)
        out.append({**lc, "time": lc["time"] + i * gap_d, "momentum_dumps": lc["momentum_dumps"] + i * gap_d})
    return out


def test_finds_a_planet_one_sector_misses(star):
    lcs = sectors_of(star, n=6, depth=1.6e-4, noise=1e-3)
    found, spectrum = multisector.search(multisector.prepare(lcs), max_signals=1)
    assert match_period(found[0].period_d, 3.0, 1e-3) == "P"
    assert found[0].depth == pytest.approx(1.6e-4, rel=0.35)
    assert len(spectrum["period"]) == len(spectrum["power"])
    alone, _ = search_once(*multisector.prepare(lcs[:1])[0])
    assert alone.sde < 7


def test_quiet_on_noise(star):
    assert multisector.search(multisector.prepare(sectors_of(star, depth=0.0)))[0] == []


def test_one_deep_glitch_is_not_a_planet(star):
    lcs = sectors_of(star, depth=0.0)
    hit = np.abs(lcs[1]["time"] - 1506.0) < 0.06
    lcs[1]["pdcsap_flux"][hit] *= 0.98
    assert multisector.search(multisector.prepare(lcs))[0] == []


def test_a_smoothly_pulsing_star_is_not_a_planet(star):
    lcs = sectors_of(star, depth=0.0)
    for lc in lcs:
        lc["pdcsap_flux"] = lc["pdcsap_flux"] * (1 + 3e-4 * np.sin(2 * np.pi * lc["time"] / 0.52))
    assert multisector.search(multisector.prepare(lcs), max_signals=1)[0] == []


def test_waves_go_but_dips_stay(star):
    lc = star(depth=0.004, period=1.1, noise=3e-4)
    time, flat = lc["time"], lc["pdcsap_flux"] / 1000.0
    assert multisector.remove_waves(time, flat) is flat
    wave = 0.003 * np.sin(2 * np.pi * time / 0.31)
    cleaned = multisector.remove_waves(time, flat + wave)
    assert np.std(cleaned - flat) < 0.15 * np.std(wave)


def test_a_noisy_sector_does_not_drown_the_others(star):
    lcs = sectors_of(star, n=4, depth=4e-4)
    noise = np.random.default_rng(9).normal(0, 20, len(lcs[0]["time"]))
    lcs[0]["pdcsap_flux"] = lcs[0]["pdcsap_flux"] + noise
    found, _ = multisector.search(multisector.prepare(lcs), max_signals=1)
    assert match_period(found[0].period_d, 3.0, 1e-3) == "P"


def test_two_planets(star):
    lcs = sectors_of(star, n=3, depth=2e-3)
    for lc in lcs:
        inside = np.abs((lc["time"] - 1402.3 + 2.55) % 5.1 - 2.55) < 0.07
        lc["pdcsap_flux"][inside] *= 0.9985
    found, _ = multisector.search(multisector.prepare(lcs), max_signals=2)
    assert {round(s.period_d, 1) for s in found} == {3.0, 5.1}


def test_choose_sectors_prefers_a_short_span():
    assert multisector.choose_sectors([1, 2, 27, 28, 29, 90], 3) == [27, 28, 29]
    assert multisector.choose_sectors([1, 2, 27, 28, 29, 90], 3, include=2) == [1, 2, 27]
    assert multisector.choose_sectors([4], 3) == [4]


def test_a_neighbour_is_seen_even_when_the_camera_turns_round(star):
    lcs = sectors_of(star, n=2, shift_px=2.5)
    lcs[1]["centroid_col"] = 200 - lcs[1]["centroid_col"]  # half a turn
    got = multisector.make_example(lcs, 3.0, 1401.0, 0.12)["centroid"]
    assert got["offset_px"] == pytest.approx(2.5, abs=0.2)
    on_target = multisector.make_example(sectors_of(star, n=2), 3.0, 1401.0, 0.12)
    assert on_target["centroid"]["offset_px"] < 0.2


def test_combined_analysis_is_plain_json(star, monkeypatch):
    monkeypatch.setattr(pipeline, "load_model", lambda: None)
    got = pipeline.analyze(sectors_of(star, n=3), fit=False)
    json.dumps(got, allow_nan=False)
    assert got["star"]["sectors"] == [5, 6, 7]
    assert got["signals"][0]["classification"]["class"] == "transit"


@pytest.mark.parametrize("depth, judged", [(0.01, 3), (1.6e-4, None)])
def test_clear_dips_are_judged_sector_by_sector(star, monkeypatch, depth, judged):
    """Clear dips go to the single-sector model, faint ones to the one that knows joined sectors."""
    class Model:
        arch, models = "fake", [None]

        def predict(self, views, scalars):
            return np.array([[0.7, 0.1, 0.1, 0.1]]), np.zeros((1, 4))

    class Joined(Model):
        def predict(self, views, scalars):
            return np.tile([0.6, 0.2, 0.1, 0.1], (len(scalars), 1)), np.zeros((len(scalars), 4))

    monkeypatch.setattr(pipeline, "load_model", lambda: Model())
    monkeypatch.setattr(pipeline, "load_sector_model", lambda: Joined())
    monkeypatch.setattr(pipeline, "sure_from", lambda: 0.5)
    monkeypatch.setattr(pipeline, "why", lambda example, signal, joined: None)  # has its own tests
    noise = 5e-4 if judged else 1e-3
    got = pipeline.analyze(sectors_of(star, n=3 if judged else 6, depth=depth, noise=noise), fit=False, max_signals=1)
    answer = got["signals"][0]["classification"]
    assert answer["class"] == "transit" and answer.get("sectors_judged") == judged
    assert answer.get("explained_sector") == (5 if judged else None)
    # No confidence was enough for faint dips on validation stars, so no cause is named for them.
    assert answer["sure"] is bool(judged)
    assert answer["probabilities"]["transit"] == (0.7 if judged else 0.6)
