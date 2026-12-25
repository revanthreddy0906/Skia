import numpy as np
import pytest

from skia import sector_examples as se
from skia.preprocess import fold
from test_multisector import sectors_of


def test_held_out_sectors_stay_closed_except_for_held_out_stars():
    have = {1: "a", 14: "b", 55: "c"}
    assert set(se.allowed_sectors(have, "train", [14, 34, 55])) == {1}
    assert set(se.allowed_sectors(have, "holdout", [14, 34, 55])) == {1, 14, 55}


def test_a_faded_blend_keeps_its_place(star):
    """Ten times shallower, the dips still point at the neighbour 2.5 pixels away."""
    source = sectors_of(star, n=1, shift_px=2.5, depth=0.02)[0]
    template = se.template_of(source, 3.0, 1401.0, 0.12)
    assert template["depth"] == pytest.approx(0.02, rel=0.1)
    assert np.hypot(*template["offset"]) == pytest.approx(2.5, abs=0.2)
    host = sectors_of(star, n=1, depth=0.0, noise=1e-4)[0]
    faded = se.add_faded(host, template, 1402.3, 0.002)
    got = se.make_example(faded, 3.0, 1402.3, 0.12)
    assert 10 ** got["named"]["log_depth"] == pytest.approx(2000, rel=0.1)
    assert got["centroid"]["offset_px"] == pytest.approx(2.5, abs=0.4)
    away = np.abs(fold(host["time"], 3.0, 1402.3)) > 0.3
    assert np.allclose(faded["pdcsap_flux"][away] / host["pdcsap_flux"][away], 1, atol=2e-3)


def test_quiet_star_gives_noise_and_hidden_signals(star):
    lcs = sectors_of(star, n=3, depth=0.0, noise=3e-4)
    lcs = [{**lc, "radius": 1.0} for lc in lcs]
    rows = se.made_up_examples(7, lcs, [])
    kinds = [r["kind"] for r in rows]
    assert kinds.count("nothing") == 2 and kinds.count("planet") == se.PLANETS_PER_STAR
    assert all(r["error"] or r["views"]["local"].shape == (1, 81) for r in rows)
    again = se.made_up_examples(7, lcs, [])
    assert [r.get("used_period_d") for r in rows] == [r.get("used_period_d") for r in again]
