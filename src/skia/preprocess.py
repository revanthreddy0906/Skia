"""Clean, detrend and fold a light curve."""

import numpy as np
import pandas as pd


def clean(time: np.ndarray, flux: np.ndarray, *extra: np.ndarray, sigma: float = 4.0):
    """Drop gaps and upward spikes, and divide by the median.

    Any `extra` arrays (centroids, for example) are cut the same way and returned too.
    Only points ABOVE the local level are removed. Low points are never clipped, because
    those are the transits. Spikes are measured from a running median, not the overall
    one, so the bright half of a variable star survives.
    """
    ok = np.isfinite(time) & np.isfinite(flux)
    order = np.argsort(time[ok], kind="stable")
    time, flux = time[ok][order], flux[ok][order].astype("float64")
    extra = [e[ok][order] for e in extra]
    if len(time) < 100:
        raise ValueError("Fewer than 100 usable points")
    level = np.median(flux)
    if level <= 0:
        raise ValueError("Median flux is not positive")
    flux = flux / level
    local = pd.Series(flux).rolling(31, center=True, min_periods=5).median().to_numpy()
    keep = flux - local < sigma * robust_std(flux - local)
    return (time[keep], flux[keep], *[e[keep] for e in extra])


def robust_std(x: np.ndarray) -> float:
    """Standard deviation from the median absolute deviation, so dips barely affect it."""
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def detrend(time, flux, dur_d: float, period_d: float | None = None, t0: float | None = None,
            return_trend: bool = False):
    """Divide out slow trends with wotan's biweight filter, keeping the dips.

    The window is three times the dip duration, never under half a day. When the
    ephemeris is known, in-dip points are hidden from the filter so that it cannot
    flatten them; the trend is interpolated across each dip.
    """
    from wotan import flatten

    window = max(0.5, 3 * dur_d)
    masked = np.array(flux, dtype="float64")
    if period_d:
        masked[np.abs(fold(time, period_d, t0)) < 0.75 * dur_d] = np.nan
        if np.isfinite(masked).mean() < 0.4:  # contact binaries: nothing left to anchor to
            masked = np.array(flux, dtype="float64")
    _, trend = flatten(time, masked, method="biweight", window_length=window,
                       break_tolerance=0.5, return_trend=True)
    known = np.isfinite(trend)
    if known.sum() < 100:
        raise ValueError("Detrending failed: too few points")
    trend = np.interp(time, time[known], trend[known])
    flat = flux / trend
    return (flat, trend) if return_trend else flat


def fold(time: np.ndarray, period_d: float, t0_btjd: float) -> np.ndarray:
    """Time from the nearest dip, in days, from -P/2 to +P/2. Both times must be BTJD."""
    return (time - t0_btjd + period_d / 2) % period_d - period_d / 2


def bin_time(time, flux, width_d: float, start: float | None = None):
    """Average in fixed time bins, skipping empty ones. Returns time, flux, count.

    The first bin begins at `start`, or at the first point when that is not given.
    """
    index = np.floor((time - (time[0] if start is None else start)) / width_d).astype(int)
    count = np.bincount(index)
    full = count > 0
    return (np.bincount(index, time)[full] / count[full],
            np.bincount(index, flux)[full] / count[full], count[full])
