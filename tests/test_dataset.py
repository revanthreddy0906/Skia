import numpy as np
import pandas as pd

from skia import dataset
from skia.config import CLASSES


def table(n=400):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "tic": np.repeat(np.arange(n // 2), 2), "signal": np.arange(n).astype(str),
        "sector": np.repeat(rng.integers(1, 15, n // 2), 2),
        "label": rng.choice([*CLASSES, "fp_unspecified"], n),
    })


def test_no_star_is_in_two_splits_and_the_sector_is_held_out():
    t = table()
    s = dataset.make_splits(t)
    names = ("train", "val", "test", "holdout")
    everyone = [tic for n in names for tic in s[n]]
    assert len(everyone) == len(set(everyone)) == t["tic"].nunique()
    held = t["sector"] == s["holdout_sector"]
    assert set(t.loc[held, "tic"]) == set(s["holdout"])
    assert s == dataset.make_splits(t)


def test_process_star_uses_our_ephemeris_and_keeps_the_label(star, monkeypatch):
    monkeypatch.setattr(dataset, "fetch_key", lambda *a: star())
    row = {"tic": 1, "signal": "TOI-1", "period_d": 3.0005, "t0_btjd": 1401.0 - 300 * 3.0005,
           "dur_d": 0.12, "label": "transit", "source": "toi_cp", "sector": 5, "key": "k"}
    wrong = dict(row, signal="TOI-2", period_d=7.1, t0_btjd=1402.4)
    good, other = dataset.process_star([row, wrong])
    assert good["found"] == "P" and good["label"] == "transit" and not good["error"]
    assert abs(good["used_period_d"] - 3.0) < 0.003
    assert other["found"] == ""


def test_quiet_star_gives_an_example(star, monkeypatch):
    monkeypatch.setattr(dataset, "fetch_key", lambda *a: star(depth=0.0, spots=0.01))
    row = {"tic": 1, "signal": "quiet-1", "period_d": np.nan, "t0_btjd": np.nan, "dur_d": np.nan,
           "label": "other", "source": "quiet_star", "sector": 5, "key": "k"}
    got = dataset.process_star([row])[0]
    assert got["found"] == "quiet" or got["error"]
