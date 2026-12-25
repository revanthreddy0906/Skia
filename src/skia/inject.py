"""Injection and recovery: hide made-up planets in real quiet stars and count how many we find.

This measures completeness, which no catalogue can: a catalogue only lists what was found.
"""

import numpy as np

from .config import MIN_SDE, MIN_SNR
from .preprocess import clean, detrend
from .search import match_period, search
from .transit_fit import transit_model
from .views import EARTH_RADII_PER_SUN


def draw_planet(lc: dict, radius_earth: float, period_d: float, rng) -> tuple | None:
    """A made-up planet for this star. None if the star's radius is unknown."""
    star = lc.get("radius", np.nan)
    if not np.isfinite(star) or star <= 0:
        return None
    # Kepler's third law, taking the star's mass in Suns as about its radius in Suns
    # (reasonable on the main sequence, and it only sets the transit's length).
    a = 4.2 * period_d ** (2 / 3) * star ** (-2 / 3)
    if a < 1.5:
        return None
    rp = radius_earth / (star * EARTH_RADII_PER_SUN)
    t0 = lc["time"][0] + rng.uniform(0, period_d)
    return t0, period_d, rp, a, rng.uniform(0, 0.7), 0.3, 0.3


def add_planet(lc: dict, planet: tuple) -> dict:
    """Dim one light curve with a planet. Call it on every sector for the same planet in all."""
    dimming = transit_model(planet, np.asarray(lc["time"], "float64"), 2 / 1440)
    return {**lc, "pdcsap_flux": lc["pdcsap_flux"] * dimming}


def inject(lc: dict, radius_earth: float, period_d: float, rng, details: bool = False):
    """Put one planet into a light curve. None if the star's radius is unknown.

    With `details`, returns (light curve, mid-transit time, duration in days).
    """
    planet = draw_planet(lc, radius_earth, period_d, rng)
    if planet is None:
        return None
    dimmed = add_planet(lc, planet)
    if not details:
        return dimmed
    t0, _, rp, a, impact, *_ = planet
    crossing = np.sqrt((1 + rp) ** 2 - impact**2) / a
    return dimmed, float(t0), float(period_d / np.pi * np.arcsin(min(crossing, 1.0)))


def upside_down(lc: dict) -> dict:
    """The star turned over. It has no real dips that way, so any detection is false."""
    level = np.nanmedian(lc["pdcsap_flux"])
    return {**lc, "pdcsap_flux": 2 * level - lc["pdcsap_flux"]}


def recovered(lc: dict, period_d: float) -> dict:
    time, flux = clean(lc["time"], lc["pdcsap_flux"])
    signals, _ = search(time, detrend(time, flux, 0.25), max_signals=1)
    s = signals[0] if signals else None
    hit = bool(s and s.sde >= MIN_SDE and s.snr >= MIN_SNR and match_period(s.period_d, period_d))
    return {"recovered": hit, "sde": s.sde if s else 0.0, "snr": s.snr if s else 0.0}


def false_alarm(lc: dict) -> bool:
    """Does the search find anything in the star turned upside down?"""
    lc = upside_down(lc)
    time, flux = clean(lc["time"], lc["pdcsap_flux"])
    signals, _ = search(time, detrend(time, flux, 0.25), max_signals=1)
    return bool(signals and signals[0].snr >= MIN_SNR)
