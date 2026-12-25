"""Turn one signal into the fixed-size arrays and numbers the classifiers read.

Training and the app both go through make_example(), so they cannot drift apart.
"""

import numpy as np

from .centroid import centroid_shift
from .preprocess import clean, detrend, fold, robust_std
from .search import snr_of

N_GLOBAL, N_LOCAL = 201, 81  # same sizes as the public Kepler set used for pretraining
VIEWS = {  # name -> (channels, length)
    "global": (1, N_GLOBAL),
    "local": (1, N_LOCAL),
    "secondary": (1, N_LOCAL),
    "odd": (1, N_LOCAL),
    "even": (1, N_LOCAL),
    "centroid": (2, N_LOCAL),
}
SCALARS = (
    "log_period", "log_duration", "log_depth", "log_snr", "n_transits", "duration_ratio",
    "odd_even_sigma", "secondary_ratio", "secondary_sigma", "flatness", "variability",
    "log_radius", "tmag", "teff", "logg", "star_radius", "crowdsap",
    "centroid_offset_px", "centroid_sigma",
)
EARTH_RADII_PER_SUN = 109.08


def bin_median(phase, value, n, half_width):
    """Median in n equal bins from -half_width to +half_width. Empty bins are interpolated."""
    index = np.floor((phase + half_width) / (2 * half_width) * n).astype(int)
    ok = (index >= 0) & (index < n) & np.isfinite(value)
    index, value = index[ok], value[ok]
    order = np.argsort(index, kind="stable")
    index, value = index[order], value[order]
    out = np.full(n, np.nan)
    present, start = np.unique(index, return_index=True)
    for i, chunk in zip(present, np.split(value, start[1:])):
        out[i] = np.median(chunk)
    known = np.isfinite(out)
    if known.sum() < 0.25 * n:
        return None
    return np.interp(np.arange(n), np.flatnonzero(known), out[known])


def scale_view(view, level=None, depth=None):
    """Baseline to 0 and dip bottom to -1, so the network sees shape and not depth."""
    level = np.median(view) if level is None else level
    depth = level - view.min() if depth is None else depth
    return np.clip((view - level) / max(depth, 1e-9), -3, 3)


def make_example(lc: dict, period_d: float, t0: float, dur_d: float, shift_of=None) -> dict:
    """Views, scalars and the cleaned light curve for one signal in one sector.

    Raises ValueError when the sector does not show the signal well enough to judge.
    `shift_of(time, depth)` replaces the centroid measurement: joined sectors need their own.
    """
    time, flux, col, row, pc, pr = clean(
        lc["time"], lc["pdcsap_flux"], lc["centroid_col"], lc["centroid_row"],
        lc["pos_corr_col"], lc["pos_corr_row"])
    flat = detrend(time, flux, dur_d, period_d, t0)
    phase = fold(time, period_d, t0)
    depth, snr, n_transits = snr_of(time, flat, period_d, t0, dur_d)
    if n_transits < 2:
        raise ValueError("Fewer than two dips in this sector")
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError("No dip at this period and time")

    wide = min(4 * dur_d, period_d / 2)
    local = bin_median(phase, flat, N_LOCAL, wide)
    whole = bin_median(phase, flat, N_GLOBAL, period_d / 2)
    if local is None or whole is None:
        raise ValueError("Too few points to fold")
    level = 1.0
    size = max(level - local.min(), 1e-9)

    # Same scale for these as for the main dip, so relative depths survive.
    second = bin_median(fold(time, period_d, t0 + period_d / 2), flat, N_LOCAL, wide)
    is_odd = np.round((time - t0) / period_d).astype(int) % 2 == 1
    odd = bin_median(phase[is_odd], flat[is_odd], N_LOCAL, wide)
    even = bin_median(phase[~is_odd], flat[~is_odd], N_LOCAL, wide)

    if shift_of:
        shift = shift_of(time, depth)
    else:
        shift = centroid_shift(time, col, row, pc, pr, period_d, t0, dur_d, depth,
                               lc.get("crowdsap", 1.0))
    centroid = [bin_median(phase, shift[a], N_LOCAL, wide) for a in ("col", "row")]
    centroid = [np.zeros(N_LOCAL) if c is None else np.tanh(c / 3) for c in centroid]

    def relative(v):
        return np.zeros(N_LOCAL) if v is None else scale_view(v, level, size)

    views = {
        "global": scale_view(whole)[None], "local": scale_view(local)[None],
        "secondary": relative(second)[None],
        "odd": relative(odd)[None], "even": relative(even)[None],
        "centroid": np.stack(centroid),
    }
    scalars = _scalars(lc, time, flux, flat, phase, period_d, t0, dur_d, depth, snr,
                       n_transits, local, shift)
    return {
        "views": {k: v.astype("float32") for k, v in views.items()},
        "scalars": np.array([scalars[k] for k in SCALARS], dtype="float32"),
        "named": scalars, "time": time, "flux": flux, "flat": flat, "phase": phase,
        "local_min": float(local.min()),
        "centroid": {k: v for k, v in shift.items() if np.isscalar(v)},
    }


def _scalars(lc, time, flux, flat, phase, period_d, t0, dur_d, depth, snr, n, local, shift):
    error = depth / snr if snr and snr > 0 else np.nan
    # Odd against even dips: fold at twice the period, once from each kind.
    d_even, s_even, _ = snr_of(time, flat, 2 * period_d, t0, dur_d)
    d_odd, s_odd, _ = snr_of(time, flat, 2 * period_d, t0 + period_d, dur_d)
    if s_even and s_odd and np.isfinite(s_even * s_odd):
        odd_even = abs(d_even - d_odd) / np.hypot(d_even / s_even, d_odd / s_odd)
    else:
        odd_even = np.nan
    d_second, _, _ = snr_of(time, flat, period_d, t0 + period_d / 2, dur_d)
    # A planet's dip has a flat floor (near 1); a grazing binary is a V (near 0.5).
    edge = np.median(flat[(np.abs(phase) > 0.2 * dur_d) & (np.abs(phase) < 0.35 * dur_d)])
    centre = np.median(flat[np.abs(phase) < 0.12 * dur_d])
    flatness = (1 - edge) / (1 - centre) if centre < 1 else np.nan
    away = np.abs(phase) > dur_d
    star_radius = lc.get("radius", np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "log_period": np.log10(period_d), "log_duration": np.log10(dur_d * 24),
            "log_depth": np.log10(depth * 1e6), "log_snr": np.log10(max(snr, 0.1)),
            "n_transits": n, "duration_ratio": dur_d / period_d,
            "odd_even_sigma": np.clip(odd_even, 0, 50),
            "secondary_ratio": np.clip(d_second / depth, -2, 2),
            "secondary_sigma": np.clip(d_second / error, -10, 50) if error else np.nan,
            "flatness": np.clip(flatness, -1, 3),
            "variability": np.log10(max(robust_std(flux[away]) / max(robust_std(flat[away]), 1e-9), 1)),
            "log_radius": np.log10(np.sqrt(depth) * star_radius * EARTH_RADII_PER_SUN),
            "tmag": lc.get("tmag", np.nan), "teff": lc.get("teff", np.nan),
            "logg": lc.get("logg", np.nan), "star_radius": star_radius,
            "crowdsap": lc.get("crowdsap", np.nan),
            "centroid_offset_px": np.clip(shift["offset_px"], 0, 20),
            "centroid_sigma": np.clip(shift["offset_sigma"], 0, 50),
        }
