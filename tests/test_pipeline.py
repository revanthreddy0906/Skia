import json

import numpy as np
import pytest

from skia import pipeline
from skia.inject import inject, recovered


@pytest.fixture(autouse=True)
def no_model(monkeypatch):
    monkeypatch.setattr(pipeline, "load_model", lambda: None)


def test_planet_end_to_end_is_plain_json(star):
    steps = []
    got = pipeline.analyze(star(), fit=False, progress=steps.append)
    json.dumps(got, allow_nan=False)
    s = got["signals"][0]
    assert s["ephemeris"]["period_d"] == pytest.approx(3.0, rel=1e-3)
    assert s["classification"]["class"] == "transit"
    assert s["classification"]["probabilities"] is None  # never invent a probability
    assert steps


def test_quiet_star_has_no_signals(star):
    got = pipeline.analyze(star(depth=0.0), fit=False)
    assert got["signals"] == [] and got["periodogram"]["power"]


def test_csv_without_centroids(star):
    lc = star()
    text = "Time,Flux\n" + "\n".join(f"{t},{f}" for t, f in zip(lc["time"], lc["pdcsap_flux"]))
    got = pipeline.analyze(pipeline.read_csv(text.encode()), fit=False)
    json.dumps(got, allow_nan=False)
    s = got["signals"][0]
    assert s["centroid"]["offset_px"] is None
    on_target = s["classification"]["rules"]["checks"][-1]
    assert on_target["passed"] is None  # unknown, not passed


@pytest.mark.parametrize("raw", [b"\xff\xfe\x00", b"a,b\n1,2\n", b"time,flux\n1,2\n", b""])
def test_bad_csv_gives_a_clear_error(raw):
    with pytest.raises(ValueError):
        pipeline.read_csv(raw)


def test_injected_planets(star):
    rng = np.random.default_rng(0)
    quiet = star(depth=0.0)
    assert recovered(inject(quiet, 11.0, 3.0, rng), 3.0)["recovered"]
    assert not recovered(inject(quiet, 0.5, 3.0, rng), 3.0)["recovered"]
