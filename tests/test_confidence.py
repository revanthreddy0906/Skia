import numpy as np
import pandas as pd
import pytest

from skia import confidence, pipeline
from skia.config import CLASSES, MODEL_DIR


def predictions(split, n, seed):
    """Scores that are honest: a class given probability p is the right one p of the time."""
    rng = np.random.default_rng(seed)
    p = rng.dirichlet([0.35] * 4, n)
    label = [CLASSES[rng.choice(4, p=row)] for row in p]
    return pd.DataFrame({"tic": np.arange(n) + seed * 10**6, "label": label, "split": split,
                         **{f"p_{c}": p[:, k] for k, c in enumerate(CLASSES)}})


def test_threshold_is_the_lowest_that_meets_the_target():
    conf = np.repeat([0.5, 0.7, 0.9], 100)
    right = np.concatenate([np.arange(100) < k for k in (40, 90, 100)])
    assert confidence.choose_threshold(right, conf, target=0.95) == pytest.approx(0.51)
    assert confidence.choose_threshold(right, conf, target=0.99) == pytest.approx(0.71)


def test_no_threshold_when_the_target_is_out_of_reach():
    conf = np.linspace(0.3, 1, 400)
    assert confidence.choose_threshold(np.arange(400) % 2 == 0, conf) is None
    # A few lucky answers at the top are not evidence.
    assert confidence.choose_threshold(conf > 0.95, conf) is None


def test_test_stars_never_move_the_threshold():
    val, test = predictions("val", 800, 1), predictions("test", 800, 2)
    first = confidence.report(pd.concat([val, test]), "m")
    test["label"] = "blend"
    assert confidence.report(pd.concat([val, test]), "m")["threshold"] == first["threshold"]
    assert first["test"]["given"]["right"] > 0.9 > first["test"]["held_back"]["right"]
    counts = first["test"]
    assert counts["given"]["count"] + counts["held_back"]["count"] == 800 == sum(b["count"] for b in counts["bins"])


def test_a_report_for_another_model_is_ignored(tmp_path):
    model = tmp_path / "skia.pt"
    model.write_bytes(b"one")
    confidence.save(predictions("val", 800, 1), model)
    assert confidence.load(model)["threshold"]
    model.write_bytes(b"two")
    assert confidence.load(model) is None


def test_published_report_matches_the_published_model():
    """Fails after a model swap that forgot scripts/check_confidence.py."""
    if not (MODEL_DIR / "skia.pt").exists():
        pytest.skip("no published model")
    saved = confidence.load()
    assert saved, "Run scripts/check_confidence.py"
    fresh = confidence.report(pd.read_csv(MODEL_DIR / "predictions.csv"), saved["model"])
    assert fresh["threshold"] == saved["threshold"]
    for part in ("val", "test", "holdout"):
        assert fresh[part]["given"]["count"] == saved[part]["given"]["count"]


def test_the_app_says_when_it_is_not_sure(monkeypatch):
    def says(top, threshold=0.8):
        monkeypatch.setattr(pipeline, "sure_from", lambda: threshold)
        return pipeline.is_sure({"probabilities": {"transit": top, "eclipse": 1 - top}})

    assert says(0.8) is True and says(0.79) is False
    assert says(0.9, threshold=None) is None
    assert pipeline.is_sure({"probabilities": None}) is None
