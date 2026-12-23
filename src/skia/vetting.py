"""Rule-based vetter: the checks a human would make, with fixed thresholds.

It is the floor the trained models must beat, and it supplies the app's pass/fail chips.
Thresholds are conventional starting points. They have not been tuned on our test data.
"""

import numpy as np

from .config import MIN_SNR

EARTH_RADIUS_LIMIT = 25  # about 2.2 Jupiter radii: bigger than any known transiting planet


def checks(s: dict) -> list[dict]:
    """Each check as {name, passed (True, False or None if unknown), detail}."""
    def test(name, value, passed, detail):
        known = value is not None and np.isfinite(value)
        return {"name": name, "passed": bool(passed(value)) if known else None,
                "detail": detail.format(value) if known else "not measurable here"}

    radius = 10 ** s["log_radius"] if np.isfinite(s["log_radius"]) else np.nan
    offset_real = s["centroid_offset_px"] if s["centroid_sigma"] > 5 else 0.0
    if not np.isfinite(s["centroid_offset_px"]):
        offset_real = np.nan
    second = s["secondary_ratio"] if s["secondary_sigma"] > 5 else 0.0
    return [
        test("Signal is strong enough", 10 ** s["log_snr"], lambda v: v >= MIN_SNR, "SNR {:.1f}"),
        test("Odd and even dips match", s["odd_even_sigma"], lambda v: v < 5,
             "differ by {:.1f} sigma"),
        # Hot Jupiters do show small secondary eclipses, so only a large one counts.
        test("No deep second eclipse", second, lambda v: v < 0.1, "{:.0%} of the main dip"),
        test("Dip is planet-sized", radius, lambda v: v < EARTH_RADIUS_LIMIT,
             "{:.1f} Earth radii if it orbits the target"),
        test("Dip is on the target star", offset_real, lambda v: v < 1.0,
             "significant offset {:.2f} px"),
    ]


def rule_based_class(s: dict) -> str:
    """Most specific failure first, so that a blend is not reported as a plain eclipse."""
    strong, same_depth, no_second, small, on_target = (c["passed"] for c in checks(s))
    if strong is False:
        return "other"
    if on_target is False:
        return "blend"
    if False in (same_depth, no_second, small):
        return "eclipse"
    return "transit"
