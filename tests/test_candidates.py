"""Scoring candidates: what counts as found, and what the ranking is allowed to see."""

import pandas as pd
import pytest

from skia import candidates

FOUND = {"period_d": 3.0, "t0_btjd": 1401.0, "dur_d": 0.12}


def test_match_needs_the_same_period_and_time():
    assert candidates.match([FOUND], 3.0, 1401.0 + 30 * 3.0, 0.12)[1] == "P"
    assert candidates.match([FOUND], 6.0, 1401.0, 0.12)[1] == "P/2"
    assert candidates.match([FOUND], 3.4, 1401.0, 0.12) == (None, "")
    assert candidates.match([FOUND], 3.0, 1402.4, 0.12) == (None, "")


def test_measures_a_star_without_being_told_the_answer(star, monkeypatch):
    lcs = [star(sector=5), star(seed=1, sector=6)]
    lcs[1]["time"] = lcs[1]["time"] + 27
    monkeypatch.setattr(candidates, "fetch", lambda keys: lcs)
    right = candidates.measure_star(1, {5: "a", 6: "b"}, [(3.0, 1401.0, 0.12)])
    wrong = candidates.measure_star(1, {5: "a", 6: "b"}, [(7.7, 1403.0, 0.12)])
    assert right["error"] == "" and right["signals"][0]["period_d"] == pytest.approx(3.0, rel=1e-3)
    assert right["signals"][0] == wrong["signals"][0]
    for name in candidates.SCORES:
        assert sum(right["signals"][0][name].values()) == pytest.approx(1, abs=1e-3)


def test_a_signal_we_did_not_find_scores_zero():
    table = pd.DataFrame([{"tic": 1, "signal": "TOI-1.01", "period_d": 5.0, "t0_btjd": 1400.0, "dur_d": 0.1}])
    star = {"tic": 1, "sectors": [5], "signals": [], "error": ""}
    row = candidates.attach(table, {1: star}).iloc[0]
    assert row["found"] == "" and all(row[k] == 0 for k in candidates.SCORES)


def test_unreadable_stars_come_back_with_a_reason(monkeypatch):
    def fail(keys):
        raise ValueError("None of the light curves could be read")
    monkeypatch.setattr(candidates, "fetch", fail)
    assert "could be read" in candidates.measure_star(1, {5: "a"})["error"]
