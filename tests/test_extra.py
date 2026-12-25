"""Extra training data: right labels, and never a star that is used for evaluation."""

import numpy as np
import pandas as pd
import pytest

from skia import dataset, extra
from skia.evaluate import compare
from skia.views import SCALARS, VIEWS

ARCSEC = 1 / 3600


def binary(name, ra, dec, mag=12.0, **more):
    return {"name": name, "ra_deg": ra, "dec_deg": dec, "mag_max": mag, "mag_min": mag + 0.5,
            "min_is_amplitude": None, "period_days": 2.0, **more}


def star(tic, ra, dec, tmag=11.0):
    return {"tic": tic, "ra": ra, "dec": dec, "tmag": tmag}


def test_binaries_are_matched_by_position():
    targets = pd.DataFrame([star(n, 10.0 * n, 0.0) for n in range(1, 8)])
    vsx = pd.DataFrame([
        binary("Gaia DR3 1", 10.0, 20 * ARCSEC),        # next door: blend
        binary("Gaia DR3 2", 20.0, 0.5 * ARCSEC),       # the target itself
        binary("Gaia DR3 3", 30.0, 90 * ARCSEC),        # too far
        binary("Gaia DR3 4", 40.0, 20 * ARCSEC, 19.0),  # too faint to matter
        binary("ASASSN-V 5", 50.0, 20 * ARCSEC),        # that survey cannot tell which star
        binary("Gaia DR3 6", 60.0, 4 * ARCSEC),         # cannot tell either
        binary("Gaia DR3 7a", 70.0, 1 * ARCSEC), binary("Gaia DR3 7b", 70.0, 20 * ARCSEC),
    ])
    blends, eclipses = extra.match_binaries(targets, vsx)
    assert blends["tic"].tolist() == [1] and blends["sep_arcsec"].iloc[0] == pytest.approx(20, abs=0.1)
    assert eclipses["tic"].tolist() == [2]


def test_variable_star_types():
    types = pd.Series(["EA", "E", "EA/SD", "EB+DSCT", "EP", "ELL", "EA|EB", "E:", "ROT"])
    assert types.str.fullmatch(extra.ECLIPSING).tolist() == [True] * 4 + [False] * 5


@pytest.fixture
def catalogues():
    """Stars 1-3 evaluate, 4 trains. 10 is new, 11 sits beside star 1, 12 is next to a binary,
    13 is quiet."""
    splits = {"holdout_sectors": [14], "train": [4], "val": [1], "test": [2], "holdout": [3]}
    tics = [1, 2, 3, 4, 10, 11]
    toi = pd.DataFrame({"tid": tics, "toi": [t + 0.01 for t in tics], "tfopwg_disp": "CP",
                        "pl_orbper": 3.0, "pl_tranmid": 2458400.0, "pl_trandurh": 2.0,
                        "pl_trandep": 1000.0, "st_tmag": 10.0})
    places = pd.DataFrame([star(t, 10.0 * t, 0.0) for t in (1, 2, 3, 4, 10, 12, 13)]
                          + [star(11, 10.0, 100 * ARCSEC)])
    frozen = pd.DataFrame({"tic": tics[:4], "signal": [f"TOI-{t}.01" for t in tics[:4]], "sector": 5,
                           "label": "transit", "split": ["val", "test", "holdout", "train"]})
    ebs = pd.DataFrame({"tess_id": [99], "signal_id": [1], "period": [2.0], "bjd0": [1400.0],
                        "prim_width_pf": [0.1], "ra": [200.0], "dec": [50.0]})
    index = {t: {s: f"k{t}-{s}" for s in (4, 5, 14, 30)} for t in [*tics, 12, 13, 99]}
    vsx = pd.DataFrame([binary("Gaia DR3 9", 120.0, 20 * ARCSEC)])
    return dict(index=index, toi=toi, ebs=ebs, vsx=vsx, positions=places, frozen=frozen,
                splits=splits, toi_positions=places.rename(columns={"tic": "tid"})[["tid", "ra", "dec"]])


def test_extra_labels_stay_away_from_the_evaluation(catalogues):
    t = extra.build_extra_labels(**catalogues)
    assert not set(t["tic"]) & {1, 2, 3, 11}     # 11 is within 3 arcmin of star 1
    assert 14 not in set(t["sector"])
    # Star 4 already trains on sector 5, so only its other sectors are new.
    assert set(t.loc[t["tic"] == 4, "sector"]) == {4, 30}
    assert t.loc[t["tic"] == 12, "label"].unique().tolist() == ["blend"]
    assert t.loc[t["tic"] == 99, "source"].tolist() == ["more_eb_catalogue"]
    assert set(t.loc[t["source"] == "quiet_star", "tic"]) == {13}
    assert t["signal"].is_unique
    new = t[t["tic"] == 10].sort_values("must_find")
    assert new["must_find"].tolist() == [False, True, True]


def test_unknown_evaluation_positions_are_an_error(catalogues):
    p = catalogues["positions"]
    catalogues["positions"] = p[p["tic"] != 1]
    q = catalogues["toi_positions"]
    catalogues["toi_positions"] = q[q["tid"] != 1]
    with pytest.raises(ValueError, match="Positions"):
        extra.build_extra_labels(**catalogues)


def test_check_separate_refuses_leaks():
    splits = {"holdout_sectors": [14], "train": [4], "val": [1], "test": [2], "holdout": [3]}
    ok = pd.DataFrame({"tic": [4], "sector": [6], "label": ["blend"]})
    extra.check_separate(ok, splits)
    for change in ({"tic": [2]}, {"sector": [14]}, {"label": ["fp_unspecified"]}):
        with pytest.raises(ValueError):
            extra.check_separate(ok.assign(**change), splits)


def row(**more):
    return {"tic": 1, "signal": "x", "period_d": 3.0, "t0_btjd": np.nan, "dur_d": np.nan,
            "label": "blend", "source": "vsx_neighbour", "sector": 5, "key": "k",
            "must_find": True, **more}


def test_a_neighbour_counts_only_if_its_period_is_found(star, monkeypatch):
    monkeypatch.setattr(dataset, "fetch_key", lambda *a: star(depth=0.005, shift_px=1.0))
    good, wrong = extra.process_extra([row(), row(signal="y", period_d=4.4)])
    assert good["found"] == "P" and not good["error"]
    assert "did not find" in wrong["error"]


def test_a_quiet_star_is_used_with_and_without_a_planet(star, monkeypatch):
    monkeypatch.setattr(dataset, "fetch_key", lambda *a: star(depth=0.0))
    quiet = row(signal="quiet-1@s5", period_d=np.nan, label="other", source="quiet_star")
    got = extra.process_extra([quiet])
    planet = got[-1]
    assert planet["label"] == "transit" and planet["signal"] == "injected-1@s5"
    assert extra.INJECTED_SNR[0] <= planet["snr"] <= 1.5 * extra.INJECTED_SNR[1]
    assert extra.process_extra([quiet])[-1]["period_d"] == planet["period_d"]


def test_add_extra_puts_new_rows_last_and_out_of_the_splits(tmp_path, monkeypatch):
    monkeypatch.setattr("skia.config.EXAMPLE_DIR", tmp_path)
    monkeypatch.setattr(dataset, "EXAMPLE_DIR", tmp_path)
    monkeypatch.setattr(extra, "FROZEN_SPLITS", tmp_path / "none.json")
    splits = {"holdout_sectors": [14], "train": [4], "val": [1], "test": [2], "holdout": [3]}
    table = pd.DataFrame({"tic": [4, 1], "sector": [5, 5], "label": "transit", "source": "toi_cp"})
    views = {k: np.zeros((2, *s), "float32") for k, s in VIEWS.items()}
    scalars = np.zeros((2, len(SCALARS)), "float32")
    assert not extra.add_extra(views, scalars, table, splits)[3].any()

    np.savez(tmp_path / extra.EXTRA_EXAMPLES, scalar_names=np.array(SCALARS), scalars=scalars + 1,
             **{f"view_{k}": v + 1 for k, v in views.items()})
    more = pd.DataFrame({"tic": [4, 9], "sector": [6, 7], "label": "transit",
                         "source": ["more_sectors", "injected_planet"]})
    more.to_csv(tmp_path / extra.EXTRA_TABLE, index=False)
    v, s, t, real, injected = extra.add_extra(views, scalars, table, splits)
    assert len(t) == len(s) == len(v["local"]) == 4 and s[2, 0] == 1
    assert real.tolist() == [False, False, True, False]
    assert injected.tolist() == [False, False, False, True]
    # Row 2 is another sector of training star 4. It is extra data, not part of the split.
    masks = extra.masks_without_extra(t, splits, real | injected)
    assert masks["train"].tolist() == [True, False, False, False]
    assert masks["val"].tolist() == [False, True, False, False]
    with pytest.raises(ValueError, match="evaluation"):
        extra.masks_without_extra(t.assign(tic=[4, 1, 2, 9]), splits, real | injected)


def test_compare_is_paired():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 300)
    good = np.eye(4)[y]
    bad = np.eye(4)[np.where(rng.random(300) < 0.7, y, (y + 1) % 4)]
    same = compare(y, good, good, np.arange(300), n=50)
    better = compare(y, good, bad, np.arange(300), n=50)
    assert same["gain_95"] == [0, 0] and better["gain_95"][0] > 0.1
