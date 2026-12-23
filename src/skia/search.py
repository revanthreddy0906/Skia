"""Find periodic dips and say how significant they are."""

import warnings
from dataclasses import asdict, dataclass, replace

import numpy as np

from .config import MAX_PERIOD_D, MIN_PERIOD_D, MIN_SDE
from .preprocess import bin_time, fold, robust_std

SEARCH_BIN_D = 10 / 1440  # ten minutes: short next to a transit, five times faster


@dataclass
class Signal:
    period_d: float
    t0_btjd: float
    dur_d: float
    depth: float          # fraction of the star's light
    sde: float            # signal detection efficiency
    fap: float            # false-alarm probability, white noise assumed
    snr: float
    n_transits: int

    def as_dict(self):
        return asdict(self)


def snr_of(time, flat, period_d, t0, dur_d) -> tuple[float, float, int]:
    """Depth, SNR and number of dips seen, measured on the light curve itself.

    The noise is the scatter of averages over one dip duration, away from the dips. That
    includes slow (red) noise, which dividing by sqrt(points) would miss.
    """
    phase = np.abs(fold(time, period_d, t0))
    inside, outside = phase < 0.4 * dur_d, phase > 0.75 * dur_d
    if inside.sum() < 3 or outside.sum() < 50:
        return np.nan, np.nan, 0
    depth = float(np.median(flat[outside]) - np.median(flat[inside]))
    _, means, count = bin_time(time[outside], flat[outside], dur_d)
    means = means[count > 0.5 * np.median(count)]
    epochs = np.unique(np.round((time[inside] - t0) / period_d))
    noise = robust_std(means)
    return depth, float(depth / noise * np.sqrt(len(epochs))) if noise > 0 else np.nan, len(epochs)


def search_once(time, flat, method="tls", threads=1, keep_spectrum=False):
    """The strongest periodic dip. Returns (Signal or None, spectrum or None)."""
    t, f, _ = bin_time(time, flat, SEARCH_BIN_D)
    span = t[-1] - t[0]
    longest = min(MAX_PERIOD_D, span / 2)
    if longest <= MIN_PERIOD_D * 1.5:
        raise ValueError("Light curve is too short to search")
    run = {"tls": _run_tls, "bls": _run_bls}[method]
    found = run(t, f, longest, threads)
    if found is None:
        return None, None
    period, t0, dur, sde, fap, periods, power = found
    depth, snr, n = snr_of(time, flat, period, t0, dur)
    signal = Signal(period, t0, dur, depth, sde, fap, snr, n)
    return signal, ({"period": periods, "power": power} if keep_spectrum else None)


def _run_tls(t, f, longest, threads):
    from transitleastsquares import transitleastsquares

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = transitleastsquares(t, f, verbose=False).power(
            period_min=MIN_PERIOD_D, period_max=longest, use_threads=threads,
            show_progress_bar=False, oversampling_factor=3, duration_grid_step=1.1,
        )
    if not np.isfinite(r.period) or not np.isfinite(r.T0):
        return None
    # TLS gives FAP as NaN once SDE is outside its table, at both ends.
    fap = float(r.FAP) if np.isfinite(r.FAP) else (1.0 if r.SDE < 7 else 1e-4)
    dur = float(np.clip(r.duration, 0.02, 0.25 * r.period))
    return (float(r.period), float(r.T0), dur, float(r.SDE), fap,
            np.asarray(r.periods), np.asarray(r.power))


def _run_bls(t, f, longest, _threads):
    """Box Least Squares: the fast fallback, and the ablation against TLS."""
    from astropy.timeseries import BoxLeastSquares

    durations = np.array([0.05, 0.08, 0.12, 0.2, 0.3])
    model = BoxLeastSquares(t, f)
    grid = 1 / np.linspace(1 / longest, 1 / MIN_PERIOD_D, 20000)
    r = model.power(grid, durations)
    i = int(np.argmax(r.power))
    sde = float((r.power[i] - np.mean(r.power)) / np.std(r.power))
    return (float(r.period[i]), float(r.transit_time[i]), float(r.duration[i]), sde,
            float("nan"), np.asarray(r.period), np.asarray(r.power))


def refine(time, flat, signal: Signal) -> Signal:
    """Sharpen the period and time by a small grid on the full-cadence data.

    The search grid leaves period errors around 0.1%, which over 27 days smears the fold
    of a short dip. Each trial is scored by how deep the average dip gets.
    """
    span = time[-1] - time[0]
    n_orbits = max(span / signal.period_d, 1)
    steps_p = np.linspace(-1, 1, 21) * signal.dur_d / n_orbits
    steps_t = np.linspace(-0.5, 0.5, 15) * signal.dur_d
    # Time from the middle of the data, so changing the period does not move the dips there.
    middle = signal.t0_btjd + round(n_orbits / 2) * signal.period_d
    best, best_score = (signal.period_d, middle), -np.inf
    for dp in steps_p:
        phase = fold(time, signal.period_d + dp, middle)
        for dt in steps_t:
            inside = np.abs(phase - dt) < signal.dur_d / 2
            if inside.sum() > 3:
                score = -flat[inside].mean() * np.sqrt(inside.sum())
                score += np.sqrt(inside.sum())  # depth below 1, weighted by points used
                if score > best_score:
                    best, best_score = (signal.period_d + dp, middle + dt), score
    period, middle = best
    t0 = middle - np.floor((middle - time[0]) / period) * period
    depth, snr, n = snr_of(time, flat, period, t0, signal.dur_d)
    if not np.isfinite(snr):
        return signal
    return replace(signal, period_d=float(period), t0_btjd=float(t0), depth=depth, snr=snr,
                   n_transits=n)


def halve_if_alias(time, flat, signal: Signal) -> Signal:
    """If there is an equal dip halfway between the dips, the real period is half.

    "Equal" means within 3 sigma or 20%. Clearly unequal dips are left alone: those are an
    eclipsing binary's two eclipses. Any difference left shows up in the odd-even check.
    """
    half = signal.period_d / 2
    if half < MIN_PERIOD_D or not signal.snr > 0:
        return signal
    depth2, snr2, _ = snr_of(time, flat, signal.period_d, signal.t0_btjd + half, signal.dur_d)
    if not (snr2 > 5):
        return signal
    error = np.hypot(signal.depth / signal.snr, depth2 / snr2)
    if abs(signal.depth - depth2) > max(3 * error, 0.2 * signal.depth):
        return signal
    depth, snr, n = snr_of(time, flat, half, signal.t0_btjd, signal.dur_d)
    return replace(signal, period_d=half, depth=depth, snr=snr, n_transits=n)


def search(time, flat, max_signals=3, min_sde=MIN_SDE, **kwargs):
    """Repeat the search, hiding each signal once found, until nothing significant is left.

    A leftover at the same period as an earlier signal (its secondary eclipse, usually) is
    hidden but not reported again: the views and checks of the first signal cover it.
    Returns (signals, spectrum of the first search).
    """
    signals, first = [], None
    keep = np.ones(len(time), bool)
    for i in range(max_signals + 2):
        if keep.mean() < 0.5 or len(signals) == max_signals:
            break
        signal, spectrum = search_once(time[keep], flat[keep], keep_spectrum=i == 0, **kwargs)
        first = spectrum if i == 0 else first
        if signal is None or signal.sde < min_sde or not signal.depth > 0:
            break
        signal = refine(time[keep], flat[keep], signal)
        signal = halve_if_alias(time[keep], flat[keep], signal)
        if not any(match_period(signal.period_d, s.period_d) for s in signals):
            signals.append(signal)
        keep &= np.abs(fold(time, signal.period_d, signal.t0_btjd)) > signal.dur_d
    return signals, first


ALIASES = {"P": 1.0, "P/2": 0.5, "2P": 2.0}


def match_period(found_d: float, true_d: float, tolerance: float = 0.01) -> str | None:
    """Is a found period the catalogue's, or its half or double? Within 1% by default."""
    for name, ratio in ALIASES.items():
        if abs(found_d / (true_d * ratio) - 1) < tolerance:
            return name
    return None
