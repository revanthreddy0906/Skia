"""The explanations must name the true cause when the true cause is known."""

import json

import numpy as np
import pytest

from skia import explain, pipeline
from skia.config import CLASSES
from skia.views import SCALARS, VIEWS, make_example


class Toy:
    """A stand-in for the ensemble whose reasons we chose: `score` is class 1's log-odds."""

    arch, models = "toy", [None]

    def __init__(self, score):
        self.score = score

    def predict(self, views, scalars):
        p = 1 / (1 + np.exp(-self.score(views, scalars)))
        rest = (1 - p) / 3
        return np.stack([rest, p, rest, rest], 1), np.zeros((len(p), 4))


@pytest.fixture
def example(star):
    lc = star(second=0.004, shift_px=2.0)
    return make_example(lc, 3.0, 1401.0, 0.12)


def background(n=8, seed=0):
    rng = np.random.default_rng(seed)
    return ({v: rng.normal(0, 0.1, (n, *shape)).astype("float32") for v, shape in VIEWS.items()},
            rng.normal(0, 1, (n, len(SCALARS))).astype("float32"))


def test_every_input_belongs_to_exactly_one_kind_of_evidence():
    views = [v for pictures, _ in explain.EVIDENCE.values() for v in pictures]
    numbers = [s for _, scalars in explain.EVIDENCE.values() for s in scalars]
    assert sorted(views) == sorted(VIEWS) and sorted(numbers) == sorted(SCALARS)


@pytest.mark.parametrize("period, dur", [(3.0, 0.12), (0.45, 0.1), (12.9, 0.05), (1.0, 0.25)])
def test_stretches_cover_the_orbit_once(period, dur):
    centre, length, owner = explain.stretches(period, dur)
    half = len(centre) // 2
    assert length[:half].sum() == pytest.approx(period, abs=dur)
    # The middle of the dip, and the point half an orbit later, belong to their own stretches.
    assert centre[owner["local"][40]] == pytest.approx(0)
    assert centre[owner["global"][100]] == pytest.approx(0)
    assert centre[owner["secondary"][40]] == pytest.approx(period / 2)
    assert (owner["centroid"] >= half).all() and all((owner[v] < half).all() for v in VIEWS if v != "centroid")


@pytest.mark.parametrize("view, where, part", [
    ("local", 0.0, 0), ("secondary", 1.5, 0), ("centroid", 0.0, 1)])
def test_highlights_find_the_stretch_that_was_used(example, view, where, part):
    model = Toy(lambda v, s: 0.5 * np.abs(v[view][:, 0, 36:45]).sum(1) - 1)
    h = explain.highlights(model, example["views"], example["scalars"], 3.0, 0.12)
    assert h["class"] == CLASSES[1]
    best, half = int(h["value"].argmax()), len(h["value"]) // 2
    assert h["centre_d"][best] == pytest.approx(where, abs=0.05) and best // half == part
    # Values share out exactly the change from flattening everything.
    everything = np.log(h["probability"] / (1 - h["probability"])) - np.log(h["all_flat"] / (1 - h["all_flat"]))
    assert h["value"].sum() == pytest.approx(everything, abs=1e-4)
    assert h["without_key"] < h["only_key"] <= h["probability"] + 1e-6


def test_evidence_is_exact_for_a_sum_and_shares_a_joint_effect(example):
    back = background()
    second, radius = SCALARS.index("secondary_ratio"), SCALARS.index("log_radius")
    example["scalars"][[second, radius]] = 2.0, 1.0
    model = Toy(lambda v, s: 0.7 * s[:, second] - 0.4 * s[:, radius])
    got = explain.evidence(model, example["views"], example["scalars"], back, 1)
    kinds = got["kinds"]
    assert kinds["secondary"] == pytest.approx(0.7 * (2 - back[1][:, second].mean()), abs=1e-4)
    assert kinds["size"] == pytest.approx(-0.4 * (1 - back[1][:, radius].mean()), abs=1e-4)
    assert all(abs(kinds[k]) < 1e-6 for k in kinds if k not in ("secondary", "size"))
    assert sum(kinds.values()) == pytest.approx(got["total"] - got["start"], abs=1e-6)
    back[1][:] = 0
    both = Toy(lambda v, s: s[:, second] * s[:, radius])
    kinds = explain.evidence(both, example["views"], example["scalars"], back, 1)["kinds"]
    assert kinds["secondary"] == pytest.approx(1.0, abs=1e-4) == kinds["size"]


def test_repeated_pictures_are_read_once_with_the_same_answer():
    import torch

    from skia.model import ExoNet

    net, one = ExoNet().eval(), background(1)
    many = {v: torch.as_tensor(np.repeat(x, 100, 0)) for v, x in one[0].items()}
    with torch.no_grad():
        got = net(many, torch.as_tensor(np.repeat(one[1], 100, 0)))
        want = net({v: x[:1] for v, x in many.items()}, torch.as_tensor(one[1]))
    torch.testing.assert_close(got, want.expand(100, -1), atol=1e-5, rtol=1e-5)


def test_pipeline_reports_why(star, monkeypatch):
    monkeypatch.setattr(pipeline, "load_model", lambda: Toy(lambda v, s: 2 - v["local"][:, 0, 40]))
    monkeypatch.setattr(explain, "load_background", background)
    got = pipeline.analyze(star(), fit=False)["signals"][0]
    json.dumps(got, allow_nan=False)
    assert set(got["why"]["evidence"]) == set(explain.EVIDENCE)
    assert got["why"]["class"] == got["classification"]["class"] == "eclipse"
    top = max(got["why"]["stretches"]["brightness"], key=lambda s: s["push"])
    assert top["hours"] == pytest.approx(0) and top["key"]
    monkeypatch.setattr(explain, "load_background", lambda: None)
    assert pipeline.analyze(star(), fit=False)["signals"][0]["why"]["evidence"] is None
