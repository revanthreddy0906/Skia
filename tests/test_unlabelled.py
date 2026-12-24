"""Pretraining without labels: nothing leaks from the evaluation, and the network learns."""

import numpy as np
import pandas as pd
import pytest
import torch
from test_train import toy

from skia import masked, train, unlabelled
from skia.model import ARCHITECTURES
from skia.views import SCALARS, VIEWS

SPLITS = {"holdout_sectors": [14], "train": [1, 5], "val": [2], "test": [3], "holdout": [4]}
FROZEN = pd.DataFrame({"tic": [1, 2, 3, 4, 5],
                       "label": ["transit", "blend", "other", "eclipse", "fp_unspecified"]})


def test_evaluation_stars_and_sectors_are_never_picked():
    index = {t: {13: f"{t}a", 14: f"{t}b", 15: f"{t}c"} for t in range(1, 60)} | {99: {14: "only"}}
    stars = unlabelled.pick_stars(index, 1000, SPLITS, FROZEN)
    assert not set(stars["tic"]) & {2, 3, 4, 5, 99}   # 5 is an unexplained false positive
    assert 1 in set(stars["tic"]) and set(stars["sector"]) == {13, 15}
    assert stars.equals(unlabelled.pick_stars(index, 1000, SPLITS, FROZEN))
    unlabelled.check_separate(stars, SPLITS, FROZEN)
    with pytest.raises(ValueError, match="evaluation stars"):
        unlabelled.check_separate(pd.DataFrame({"tic": [5], "sector": [1]}), SPLITS, FROZEN)
    with pytest.raises(ValueError, match="held-out"):
        unlabelled.check_separate(pd.DataFrame({"tic": [9], "sector": [14]}), SPLITS, FROZEN)


def test_neighbours_of_evaluation_stars_are_dropped():
    places = unlabelled.unit_vectors([10.0, 200.0], [-5.0, 80.0])
    assert unlabelled.too_close(10.0, -5.0 + 170 / 3600, places)
    assert not unlabelled.too_close(10.0, -5.0 + 190 / 3600, places)
    # Near the pole, two minutes of arc is a large step in right ascension.
    assert unlabelled.too_close(200.0 + 120 / 3600 / np.cos(np.radians(80)), 80.0, places)
    assert unlabelled.too_close(np.nan, 0.0, places)


def test_a_star_becomes_signals_without_a_label(star, monkeypatch):
    monkeypatch.setattr(unlabelled, "_get", lambda url: b"")
    monkeypatch.setattr(unlabelled, "read_fits", lambda raw: star(depth=0.01, period=3.0))
    far, near = unlabelled.unit_vectors(100.0, 50.0), unlabelled.unit_vectors(10.0, -5.0)
    row = {"tic": 1, "sector": 5, "key": "x"}
    found = unlabelled.process_star(row, far)
    assert not found[0]["error"] and "label" not in found[0]
    assert abs(found[0]["period_d"] - 3) < 0.01 and found[0]["sde"] > 7
    assert {k: v.shape for k, v in found[0]["views"].items()} == VIEWS
    assert "too close" in unlabelled.process_star(row, near)[0]["error"]


def test_hidden_values_are_hidden_and_the_rest_is_untouched():
    views, scalars, _ = toy(64)
    v, s = train.to_tensors(views, np.nan_to_num(scalars), "cpu")
    seen, some, masks, gone = masked.hide(v, s, torch.Generator().manual_seed(0))
    for k in VIEWS:
        assert (seen[k][masks[k]] == 0).all()
        assert torch.equal(seen[k][~masks[k]], v[k][~masks[k]])
        assert 0.3 < masks[k].float().mean() < 0.7
    assert (some[gone] == 0).all() and torch.equal(some[~gone], s[~gone])


def linked(n, seed=0):
    """Dips whose place and depth are the same in every view, so hidden parts can be worked out."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 4
    views = {}
    for k, (c, length) in VIEWS.items():
        x = np.linspace(-1, 1, length)[None] - (y[:, None] - 1.5) / 3
        views[k] = np.repeat((-3 * np.exp(-(x / 0.2) ** 2))[:, None], c, 1).astype("float32")
        views[k] += rng.normal(0, 0.05, views[k].shape).astype("float32")
    scalars = rng.normal(0, 0.1, (n, len(SCALARS))).astype("float32") + y[:, None].astype("float32")
    return views, scalars, y.astype("int64")


@pytest.mark.parametrize("arch", ["cnn", "transformer"])
def test_pretraining_learns_and_every_part_but_the_head_is_reused(arch, tmp_path):
    views, scalars, y = linked(600)
    table = pd.DataFrame({"tic": np.arange(600), "sde": np.where(np.arange(600) % 3, 9.0, 5.0)})
    r = masked.pretrain_unlabelled(arch, views, scalars, table, tmp_path / "u.pt", epochs=8,
                                   batch=32, lr=2e-3, log=lambda *_: None)
    assert r["error"] < 0.7 * r["error_of_average_signal"]
    torch.manual_seed(1)
    model = ARCHITECTURES[arch]()
    train.load_pretrained(model, r["path"], model.all_encoders())
    state, mine = torch.load(r["path"], weights_only=True), model.state_dict()
    copied = {k for k in mine if torch.equal(mine[k], state[k])}
    assert {k for k in mine if k not in copied} <= {k for k in mine if k.startswith("head")}
    # The fine-tuning code accepts it, and Kepler training leaves alone what Kepler cannot teach.
    empty = {k: np.zeros_like(x) if k not in ("global", "local") else x for k, x in views.items()}
    both = train.pretrain(arch, out=tmp_path / "b.pt", epochs=1, start=r["path"], log=lambda *_: None,
                          kepler=(empty, y, np.arange(600)))
    after = torch.load(both, weights_only=True)
    blind = "centroid.conv.0.weight" if arch == "cnn" else "embed.centroid.weight"
    taught = "dip.conv.0.weight" if arch == "cnn" else "embed.dip.weight"
    assert torch.equal(after[blind], state[blind]) and not torch.equal(after[taught], state[taught])
    fold = np.arange(600) % 4
    e = train.train_ensemble(views, scalars, y, fold > 1, fold == 1, arch=arch, pretrained=both,
                             unlabelled=True, scaler=r["scaler"], seeds=1, epochs=2, log=lambda *_: None)
    assert e.predict(views, scalars)[0].shape == (600, 4) and len(SCALARS) == scalars.shape[1]


def test_shards_resume_and_load(tmp_path, monkeypatch):
    monkeypatch.setattr(unlabelled, "UNLABELLED_DIR", tmp_path)
    monkeypatch.setattr(unlabelled, "load_frozen", lambda: (SPLITS, FROZEN))
    views, scalars, _ = toy(4)
    for i in (0, 500):
        np.savez_compressed(unlabelled._shard(i), scalar_names=np.array(SCALARS), scalars=scalars,
                            **{f"view_{k}": x for k, x in views.items()})
        pd.DataFrame({"tic": [10, 10, 11, 12, 13], "sector": 5, "sde": 8.0,
                      "error": ["", "", "no peak", "", ""]}).to_csv(unlabelled._shard(i).with_suffix(".csv"))
    # Every shard is there, so nothing is downloaded.
    unlabelled.build(pd.DataFrame({"tic": range(700), "sector": 5, "key": "x"}), None)
    v, s, table = unlabelled.load_unlabelled()
    assert len(s) == len(table) == len(v["local"]) == 8 and set(table["tic"]) == {10, 12, 13}
