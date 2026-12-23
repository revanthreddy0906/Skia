import numpy as np
import pandas as pd
import pytest

from skia.catalogs import build_labels, read_comment, relabel, select_targets


def toi_table(n=200):
    disp = np.resize(["CP", "KP", "FP", "FA", "PC", "APC"], n)
    return pd.DataFrame({
        "tid": np.arange(n) + 1000, "toi": np.arange(n) + 100.01, "tfopwg_disp": disp,
        "pl_orbper": np.linspace(0.5, 20, n), "pl_tranmid": 2458400.0,
        "pl_trandurh": 2.4, "pl_trandep": 1000.0, "st_tmag": 10.0,
    })


def eb_table(n=200, first=5000):
    return pd.DataFrame({
        "tess_id": np.arange(n) + first, "signal_id": 1, "bjd0": 1400.0,
        "period": np.linspace(0.5, 20, n), "prim_width_pf": 0.05,
    })


def test_week1_targets_have_the_right_units_and_no_repeats():
    got = select_targets(toi_table(), eb_table(), n_each=20)
    assert got["group"].value_counts().to_dict() == {"eb": 20, "toi_planet": 10, "toi_fp": 10}
    assert got["tic"].is_unique
    assert got["period_d"].max() <= 13
    tois = got[got["group"] != "eb"]
    np.testing.assert_allclose(tois["t0_btjd"], 1400)   # converted from BJD
    np.testing.assert_allclose(tois["dur_d"], 0.1)      # converted from hours
    np.testing.assert_allclose(got.loc[got["group"] == "eb", "t0_btjd"], 1400)  # left alone
    pd.testing.assert_frame_equal(got, select_targets(toi_table(), eb_table(), n_each=20))


def test_stars_in_both_catalogues_are_left_out_of_week1():
    got = select_targets(toi_table(), eb_table(first=1100), n_each=20)
    assert not set(got["tic"]) & set(range(1100, 1200))


@pytest.mark.parametrize("comment, expected", [
    ("NEB on TIC 123 confirmed by LCO; retired", "blend"),
    ("BEB found in high-res imaging", "blend"),
    ("nearby eclipsing binary 20 arcsec E", "blend"),
    ("SB1 from TRES", "eclipse"),
    ("EB at twice the period", "eclipse"),
    ("no NEBs found; SB2", "eclipse"),
    ("possible centroid offset", None),   # same pixels the model sees
    ("HEB", None),
    ("NEB or SB1", None),                 # ambiguous
    ("V-shaped", None),
    ("", None),
    # Real ExoFOP comments. The follow-up verdict beats guesses made before it.
    ("Likely EB; a/Rs close to 1; TFOP FP/NEB", "blend"),
    ("eccentric EB; retired as TFOP FP/NEB", "blend"),
    ("retired as TFOP FP/SEB1", "eclipse"),
    ("TFOP FP; retired as SEB2", "eclipse"),
    ("SG1 check if it is on target. Retired as NEB.", "blend"),
    ("NEB on 279740439 (SG1)", "blend"),
    ("SG1 determined correct source as TIC 431899136", "blend"),
    ("TFOP FP; retired as NEB/SB2", None),
    ("TFOP FP/EB/BEB; 8+ sigma odd-even from SPOC s1-s65", None),
    # Guesses, and judgements from the same TESS pixels, are not labels.
    ("Possibly nearby EB; need SG1 to check", None),
    ("BEB or diluted planet; almost exactly same aperture for 125894951; TFOP FP", None),
    ("V-shaped; off target in spoc-s14-s55-b0A-PC on TIC 461538932", None),
    ("centroid offset centered on NEB 40", None),
    ("blended with something faint; and the matches 284288094 or 284288093 is an EB but with the period 7.3 days", None),
])
def test_comments(comment, expected):
    assert read_comment(comment) == expected


def test_labels():
    toi = toi_table(60).assign(pl_orbper=3.0)
    fps = toi.loc[toi["tfopwg_disp"] == "FP", "toi"].to_list()
    comments = pd.DataFrame({"toi": fps[:4], "comment": ["NEB", "SB1", "", "SB2"]})
    ebs = eb_table(50)
    ebs.loc[0, ["tess_id", "period"]] = [toi.loc[toi["toi"] == fps[2], "tid"].iloc[0], 6.0]
    got = build_labels(toi, ebs, comments, quiet_tics=[1, 2, 5001], max_per_class=15)
    by = got.set_index("signal")
    assert by.loc[f"TOI-{fps[0]}", "label"] == "blend"
    assert by.loc[f"TOI-{fps[4]}", "label"] == "fp_unspecified"
    assert got.groupby("label").size().max() <= 15
    assert not got["signal"].str.startswith("quiet-5001").any()  # it is in the EB catalogue
    assert set(got["label"]) == {"transit", "eclipse", "blend", "other", "fp_unspecified"}
    planets = got[got["label"] == "transit"]
    assert set(planets["source"]) == {"toi_cp", "toi_kp"}


def test_relabel_changes_only_false_positives():
    table = pd.DataFrame({
        "tic": [1, 2, 3, 4], "signal": ["TOI-1.01", "TOI-2.01", "TOI-3.01", "quiet-4"],
        "period_d": [3.0, 3.0, 3.0, 5.0], "label": ["transit", "blend", "fp_unspecified", "other"],
        "source": ["toi_cp", "toi_fp_comment", "toi_fp", "quiet_star"]})
    comments = pd.DataFrame({"toi": [1.01, 2.01, 3.01], "comment": ["NEB", "possible NEB", "SEB1"]})
    got = relabel(table, eb_table(5), comments)
    assert got["label"].tolist() == ["transit", "fp_unspecified", "eclipse", "other"]
    assert got["source"].tolist() == ["toi_cp", "toi_fp", "toi_fp_comment", "quiet_star"]
