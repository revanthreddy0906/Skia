"""Small, fast checks that the training code learns, saves and never leaves a part out."""

import numpy as np
import pytest
import torch

from skia import train
from skia.baseline import train_trees, tree_probs
from skia.evaluate import calibration_bins, score
from skia.model import ARCHITECTURES
from skia.views import SCALARS, VIEWS


def toy(n=160, seed=0):
    """Each class has a bump in a different view."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 4
    views = {k: rng.normal(0, 0.1, (n, *s)).astype("float32") for k, s in VIEWS.items()}
    for k, name in enumerate(["local", "secondary", "centroid", "global"]):
        views[name][y == k, :, 35:45] -= 1
    scalars = rng.normal(0, 1, (n, len(SCALARS))).astype("float32")
    scalars[::7, 3] = np.nan
    return views, scalars, y.astype("int64")


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_every_parameter_gets_a_gradient(arch):
    views, scalars, y = toy(16)
    model = ARCHITECTURES[arch]()
    v, s = train.to_tensors(views, np.nan_to_num(scalars), "cpu")
    torch.nn.functional.cross_entropy(model(v, s), torch.as_tensor(y)).backward()
    assert not [n for n, p in model.named_parameters() if p.grad is None]


def test_ensemble_learns_saves_and_loads(tmp_path):
    views, scalars, y = toy()
    fold = np.arange(len(y)) // 4 % 4
    e = train.train_ensemble(views, scalars, y, fold > 1, fold == 1, seeds=2, epochs=12,
                             log=lambda *_: None)
    test = fold == 0
    sub = {k: v[test] for k, v in views.items()}
    probs, spread = e.predict(sub, scalars[test])
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-5)
    assert (probs.argmax(1) == y[test]).mean() > 0.8
    e.save(tmp_path / "m.pt")
    again, _ = train.Ensemble.load(tmp_path / "m.pt").predict(sub, scalars[test])
    np.testing.assert_allclose(again, probs, atol=1e-5)


def test_pretrained_encoders_are_copied_and_the_head_is_not(tmp_path):
    for arch, build in ARCHITECTURES.items():
        torch.manual_seed(0)
        old = build()
        torch.save(old.state_dict(), tmp_path / f"{arch}.pt")
        torch.manual_seed(1)
        new = train.load_pretrained(build(), tmp_path / f"{arch}.pt")
        for a, b in zip(old.pretrained_parts(), new.pretrained_parts()):
            for x, z in zip(a.parameters(), b.parameters()):
                assert torch.equal(x, z)
        assert not torch.equal(old.head[-1].weight, new.head[-1].weight)


def test_kepler_loader_uses_only_kepler_rows(tmp_path):
    import pandas as pd

    x = np.random.default_rng(0).normal(1, 0.01, 201).astype("float32")
    row = {"star_id": "KIC_1", "mission": "kepler", "disposition": "PLANET",
           "has_transit_params": True, "flux_global": x.tobytes(), "flux_local": x[:81].tobytes(),
           "fp_flag_not_transit": 0.0, "fp_flag_stellar": 0.0, "fp_flag_centroid": 0.0,
           "fp_flag_ephemeris": 0.0}
    fp = row | {"disposition": "FALSE_POSITIVE"}
    pd.DataFrame([
        row, fp | {"star_id": "KIC_2", "fp_flag_stellar": 1.0, "fp_flag_centroid": 1.0},
        fp | {"star_id": "KIC_3", "fp_flag_stellar": 1.0},
        fp | {"star_id": "KIC_4", "fp_flag_not_transit": 1.0},
        fp | {"star_id": "KIC_5"}, row | {"star_id": "TIC_6", "mission": "tess"},
    ]).to_parquet(tmp_path / "k.parquet")
    views, y, stars = train.load_kepler(str(tmp_path / "k.parquet"))
    assert dict(zip(stars, y)) == {"KIC_1": 0, "KIC_2": 2, "KIC_3": 1, "KIC_4": 3}
    assert {k: v.shape[1:] for k, v in views.items()} == VIEWS


def test_trees_and_scores():
    _, scalars, y = toy()
    scalars[:, 0] = y
    model = train_trees(scalars, y, np.arange(len(y)) < 120)
    probs = tree_probs(model, scalars[120:])
    s = score(y[120:], probs, np.arange(40))
    assert s["macro_f1"] > 0.95 and s["macro_f1_95"][0] <= s["macro_f1"]
    assert sum(map(sum, s["confusion"])) == 40


def test_calibration_error():
    y = np.array([0, 0, 0, 1])
    probs = np.tile([0.75, 0.25], (4, 1))
    assert calibration_bins(y, probs)[0] == pytest.approx(0.0)


def test_temperature_softens_overconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    logits = np.eye(4)[np.where(rng.random(400) < 0.6, y, rng.integers(0, 4, 400))] * 10
    assert train.fit_temperature(torch.as_tensor(logits), y) > 2
