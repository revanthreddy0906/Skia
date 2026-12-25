"""Search several sectors of one star at once, so that small planets stand out.

One sector shows a planet a handful of times. Several sectors show it more often, and the
noise averages down as the square root of the number of dips. The steps are:

1. Clean and detrend each sector on its own, since each has its own noise and gaps, and
   take out the waves of pulsating or fast-rotating stars.
2. For every moment, estimate how deep a dip starting there would be, and how noisy that
   estimate is in that sector. Quiet sectors then count for more than noisy ones.
3. Fold those estimates at every trial period and add them up. The strongest single dip is
   left out of the sum, so one glitch cannot pass for a planet: a real one repeats.
4. Re-measure the best few periods on a finer grid. Keep the strongest one that behaves
   like a dip: it takes light without giving any back, and most of its dips are there.

For one star: search(prepare([light curve of each sector])).
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

from . import views
from .centroid import centroid_shift
from .config import MAX_PERIOD_D, MIN_PERIOD_D
from .preprocess import bin_time, clean, detrend, fold, robust_std
from .search import SEARCH_BIN_D, Signal, match_period

DURATIONS_D = np.array([0.05, 0.075, 0.11, 0.16, 0.24])
STRIDE = 4           # dip estimates per dip duration
MIN_DIPS = 4
MAX_SECTORS = 8      # beyond this the gain is small and the time is not
# Chosen on stars kept apart from the ones used to measure recovery. See
# scripts/measure_sectors.py.
MIN_POWER = 7.5
MAX_RISE = 0.5       # these two are explained under Candidate
MIN_STEADY = 0.5


def choose_sectors(sectors, most: int = MAX_SECTORS, include: int | None = None) -> list[int]:
    """The `most` sectors closest together in time: a shorter span needs fewer trial periods."""
    sectors = sorted(sectors)
    windows = [sectors[i:i + most] for i in range(max(len(sectors) - most, 0) + 1)]
    if include is not None:
        windows = [w for w in windows if include in w] or windows
    return min(windows, key=lambda w: w[-1] - w[0])


def remove_waves(time, flat, most: int = 10) -> np.ndarray:
    """Subtract smooth, sine-like variations that detrending is too slow to follow.

    Pulsating and fast-rotating stars repeat every few hours to a day, which drowns small
    dips and can pass for them. A wave is taken out only if it explains over 5% of the
    variance and is close to a pure sine: at half and twice its period there must be little.
    Repeated narrow dips fail that test, because their power is spread over many harmonics.
    """
    from astropy.timeseries import LombScargle

    t, f, _ = bin_time(time, flat, 30 / 1440)
    f = f - np.median(f)
    f = np.clip(f, *(np.array([-5, 5]) * robust_std(f)))
    step = 1 / (5 * (t[-1] - t[0]))
    frequency = np.arange(0.35, 12, step)
    found: list[float] = []

    def waves(x):
        angle = 2 * np.pi * np.outer(x - t[0], found)
        return np.hstack([np.ones((len(x), 1)), np.sin(angle), np.cos(angle)])

    left, fit = f, None
    while len(found) < most:
        power = LombScargle(t, left).power(frequency, assume_regular_frequency=True)
        top = int(np.argmax(power))
        near = [power[max(i - 3, 0):i + 4].max(initial=0) if i < len(power) else 0
                for i in (np.searchsorted(frequency, frequency[top] * k) for k in (0.5, 2))]
        if power[top] < 0.05 or max(near) > 0.3 * power[top]:
            break
        found.append(frequency[top])
        fit = np.linalg.lstsq(waves(t), f, rcond=None)[0]
        left = f - waves(t) @ fit
    return flat if fit is None else flat - (waves(time) @ fit - fit[0])


def prepare(lcs: list[dict]) -> list[tuple[np.ndarray, np.ndarray]]:
    """(time, flat) of each sector, in time order. Sectors with too little data are dropped."""
    out = []
    for lc in sorted(lcs, key=lambda x: np.nanmin(x["time"])):
        try:
            time, flux = clean(lc["time"], lc["pdcsap_flux"])
            out.append((time, remove_waves(time, detrend(time, flux, 0.25))))
        except ValueError:
            continue
    if not out:
        raise ValueError("None of these sectors has enough data to search")
    return out


@dataclass
class _Dips:
    """One sector's dip estimates for one trial duration, `STRIDE` of them per duration."""
    time: np.ndarray     # middle of the would-be dip, days
    depth_w: np.ndarray  # depth divided by its variance
    weight: np.ndarray   # one over the variance


@dataclass
class Candidate:
    signal: Signal
    rise: float      # strongest repeating rise at the same period, as a share of the dip
    steady: float    # the middle dip's depth over the average depth, near 1 for a planet

    @property
    def believable(self) -> bool:
        return self.rise < MAX_RISE and self.steady > MIN_STEADY


def _estimate_dips(sectors, dur_d: float, step_d: float) -> list[_Dips]:
    out = []
    width = max(int(round(dur_d / SEARCH_BIN_D)), 1)
    for time, flat in sectors:
        # Sums over whole bins on a regular grid, so that a gap is simply an empty stretch.
        index = np.floor((time - time[0]) / SEARCH_BIN_D).astype(int)
        n = np.concatenate([[0], np.cumsum(np.bincount(index))])
        total = np.concatenate([[0], np.cumsum(np.bincount(index, 1 - flat))])
        if len(n) <= width:
            continue
        count, lost = n[width:] - n[:-width], total[width:] - total[:-width]
        middle = time[0] + (np.arange(len(count)) + width / 2) * SEARCH_BIN_D
        full = count > 0.6 * dur_d * np.median(np.bincount(index)) / SEARCH_BIN_D
        if full.sum() < 50:
            continue
        depth = np.where(full, lost / np.maximum(count, 1), 0)
        noise = robust_std(depth[full])  # scatter of whole-dip averages: includes slow noise
        if not noise > 0:
            continue
        depth = depth - np.median(depth[full])
        take = np.unique(np.arange(0, len(count) * SEARCH_BIN_D, step_d) // SEARCH_BIN_D).astype(int)
        take = take[(take < len(full)) & full[np.minimum(take, len(full) - 1)]]
        out.append(_Dips(middle[take], depth[take] / noise**2, np.full(len(take), noise**-2)))
    return out


@njit(cache=True, nogil=True, fastmath=True)
def _add(total, part, a, b, length):
    """total[b:b+length] += part[a:a+length], keeping the stronger of the two strongest dips.

    Written without branches so that the compiler can do several phases at a time.
    """
    s, w, top, top_w, n = total[0], total[1], total[2], total[3], total[4]
    s2, w2, top2, top_w2, n2 = part[0], part[1], part[2], part[3], part[4]
    for j in range(length):
        s[b + j] += s2[a + j]
        w[b + j] += w2[a + j]
        n[b + j] += n2[a + j]
    for j in range(length):
        new = top2[a + j] > top[b + j]
        top_w[b + j] = top_w2[a + j] if new else top_w[b + j]
        top[b + j] = top2[a + j] if new else top[b + j]


@njit(cache=True, nogil=True, fastmath=True)
def _best_power(total, bins, min_dips):
    s, w, top, top_w, n = total[0], total[1], total[2], total[3], total[4]
    best = np.float32(0.0)
    for j in range(bins):
        left = s[j] - top[j]
        power = left / np.sqrt(max(w[j] - top_w[j], np.float32(1e-20)))
        power = power if n[j] >= min_dips else np.float32(0.0)
        best = max(best, power)
    return best


@njit(cache=True, nogil=True)
def _fold_all(time, depth_w, weight, first, middles, coarse, start, fine, step, min_dips):
    """For each fine period, the best power over all phases, leaving out the strongest dip.

    Folding every point at every fine period would take minutes. One sector on its own is
    too short to tell neighbouring fine periods apart, so each sector is folded once per
    coarse period, and the fine periods only change how far the sectors' folds are shifted
    against each other before they are added.

    `first[k]:first[k+1]` are sector k's points, timed from its own middle, `middles[k]`.
    `start[c]:start[c+1]` are the fine periods that belong to coarse period c.
    """
    n_sectors = len(middles)
    best = np.zeros(len(fine))
    longest = int(np.ceil(coarse.max() / step)) + 1
    # Kept per sector and phase: sum, weight, strongest dip, its weight, number of dips.
    f = np.empty((n_sectors, 5, longest), np.float32)
    g = np.empty((5, longest), np.float32)
    for c in range(len(coarse)):
        if start[c] == start[c + 1]:
            continue
        bins = int(np.ceil(coarse[c] / step))
        scale = 1.0 / coarse[c]
        f[:, :, :bins] = 0.0
        f[:, 2, :bins] = -1e30
        for k in range(n_sectors):
            for i in range(first[k], first[k + 1]):
                x = time[i] * scale
                j = min(int((x - np.floor(x)) * bins), bins - 1)
                f[k, 0, j] += depth_w[i]
                f[k, 1, j] += weight[i]
                f[k, 4, j] += 1.0
                if depth_w[i] > f[k, 2, j]:
                    f[k, 2, j] = depth_w[i]
                    f[k, 3, j] = weight[i]
        for p in range(start[c], start[c + 1]):
            g[:, :bins] = 0.0
            g[2, :bins] = -1e30
            for k in range(n_sectors):
                x = middles[k] / fine[p]
                shift = int(np.round((x - np.floor(x)) * bins)) % bins
                _add(g, f[k], 0, shift, bins - shift)
                _add(g, f[k], bins - shift, 0, shift)
            best[p] = _best_power(g, bins, min_dips)
    return best


def _power_at(dips, dur_d: float, fine: np.ndarray, middle: float) -> np.ndarray:
    """Lay out the arrays for _fold_all()."""
    coarse = np.exp(np.arange(np.log(fine[0]), np.log(fine[-1]) + 0.5 * dur_d / 27, 0.5 * dur_d / 27))
    owner = np.clip(np.round(np.log(fine / fine[0]) / (0.5 * dur_d / 27)).astype(int), 0, len(coarse) - 1)
    start = np.searchsorted(owner, np.arange(len(coarse) + 1))
    middles = np.array([(d.time[0] + d.time[-1]) / 2 for d in dips])
    unit = max(d.weight[0] for d in dips)  # keeps the sums near 1, for single precision
    return _fold_all(
        np.concatenate([d.time - m for d, m in zip(dips, middles)]),
        np.concatenate([d.depth_w for d in dips]) / unit**0.5,
        np.concatenate([d.weight for d in dips]) / unit,
        np.concatenate([[0], np.cumsum([len(d.time) for d in dips])]), middles - middle,
        coarse, start, fine, dur_d / STRIDE, MIN_DIPS)


def _trial_periods(span: float, dur_d: float, shortest: float, longest: float) -> np.ndarray:
    """Evenly spaced in log period, so that dips stay within half a duration over the span."""
    # Skip periods where this duration makes no sense: a Sun-like star crossed through the
    # middle gives 0.076 P^(1/3) days, and small or large stars stay within these factors.
    low = max(shortest, (dur_d / 0.076 / 2.2) ** 3)
    high = min(longest, (dur_d / 0.076 / 0.25) ** 3)
    if low >= high:
        return np.zeros(0)
    return np.exp(np.arange(np.log(low), np.log(high), 0.5 * dur_d / max(span, 20)))


def _dip_depths(sectors, period, t0, dur_d):
    """Depth of every single dip seen, and its weight (one over the variance).

    Like search.snr_of(), but each sector is weighted by its own noise.
    """
    depths, weights = [], []
    for time, flat in sectors:
        phase = fold(time, period, t0)
        inside, outside = np.abs(phase) < 0.4 * dur_d, np.abs(phase) > 0.75 * dur_d
        if inside.sum() < 3 or outside.sum() < 50:
            continue
        _, means, count = bin_time(time[outside], flat[outside], dur_d)
        noise = robust_std(means[count > 0.5 * np.median(count)])
        if not noise > 0:
            continue
        epoch = np.round((time[inside] - t0) / period).astype(int)
        epoch -= epoch.min()
        n = np.bincount(epoch)
        seen = n > 0.5 * np.median(n[n > 0])
        depths.append(np.median(flat[outside]) - np.bincount(epoch, flat[inside])[seen] / n[seen])
        weights.append(np.full(seen.sum(), noise**-2))
    if not depths:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(depths), np.concatenate(weights)


def _measure(sectors, period, t0, dur_d):
    """Combined depth, power without the strongest dip, plain SNR, and number of dips."""
    d, w = _dip_depths(sectors, period, t0, dur_d)
    if len(d) < MIN_DIPS:
        return np.nan, 0.0, 0.0, len(d)
    rest = np.arange(len(d)) != np.argmax(d * w)
    return (float((d * w).sum() / w.sum()), float((d * w)[rest].sum() / np.sqrt(w[rest].sum())),
            float((d * w).sum() / np.sqrt(w.sum())), len(d))


def _steadiness(sectors, signal: Signal) -> float:
    """The middle dip's depth over the average depth: near 1 for a planet.

    Flares and glitches that happen to line up give a few deep dips and many missing ones.
    """
    d, w = _dip_depths(sectors, signal.period_d, signal.t0_btjd, signal.dur_d)
    order = np.argsort(d)
    middle = np.searchsorted(np.cumsum(w[order]), w.sum() / 2)
    return float(d[order][middle] / signal.depth)


@njit(cache=True, nogil=True)
def _polish(time, flux_lost, weight, periods, starts, middle, dur):
    """Best (period, time, score) on a small grid. Each point is weighted by its sector."""
    best, at = -1e30, (0, 0)
    for p in range(len(periods)):
        for k in range(len(starts)):
            s = w = 0.0
            for i in range(len(time)):
                x = (time[i] - middle - starts[k]) / periods[p]
                if abs(x - np.round(x)) * periods[p] < dur / 2:
                    s += flux_lost[i] * weight[i]
                    w += weight[i]
            if w > 0 and s / np.sqrt(w) > best:
                best, at = s / np.sqrt(w), (p, k)
    return at[0], at[1], best


def _locate(dips: list[_Dips], period: float, step: float, middle: float) -> float:
    """Time of the strongest dip at this period, near the middle of the data."""
    bins = int(np.ceil(period / step))
    time, depth_w, weight = (np.concatenate([getattr(d, k) for d in dips])
                             for k in ("time", "depth_w", "weight"))
    j = np.minimum((((time - middle) / period) % 1 * bins).astype(int), bins - 1)
    s, w = np.bincount(j, depth_w, bins), np.bincount(j, weight, bins)
    n = np.bincount(j, minlength=bins)
    power = np.where(n >= MIN_DIPS, s / np.sqrt(np.maximum(w, 1e-30)), -np.inf)
    return middle + (np.argmax(power) + 0.5) / bins * period


def _rise(sectors, signal: Signal) -> float:
    """The strongest repeating RISE at this period, as a share of the dip.

    A star that varies smoothly brightens as much as it fades. A planet only takes light.
    """
    dips = _estimate_dips(sectors, signal.dur_d, signal.dur_d / STRIDE)
    if not dips:
        return 1.0
    time, depth_w, weight = (np.concatenate([getattr(d, k) for d in dips])
                             for k in ("time", "depth_w", "weight"))
    phase = fold(time, signal.period_d, signal.t0_btjd)
    j = np.round(phase / signal.dur_d * STRIDE).astype(int)
    lowest = j.min()
    s, w, n = np.bincount(j - lowest, depth_w), np.bincount(j - lowest, weight), np.bincount(j - lowest)
    power = np.where(n >= MIN_DIPS, s / np.sqrt(np.maximum(w, 1e-30)), 0)
    away = np.abs(np.arange(len(power)) + lowest) > STRIDE
    dip = power[~away].max(initial=0)
    return float((-power[away]).max(initial=0) / dip) if dip > 0 else 1.0


def find_candidates(sectors, min_period=MIN_PERIOD_D, max_period=MAX_PERIOD_D, candidates=12):
    """The best few repeating dips, strongest first: ([Candidate], spectrum).

    Neighbouring entries can be the same dip at slightly different periods.
    """
    start, end = sectors[0][0][0], sectors[-1][0][-1]
    span, middle = end - start, (start + end) / 2
    found, spectra = [], []
    for dur_d in DURATIONS_D:
        step = dur_d / STRIDE
        dips = _estimate_dips(sectors, dur_d, step)
        periods = _trial_periods(span, dur_d, min_period, max_period)
        if not dips or not len(periods):
            continue
        power = _power_at(dips, dur_d, periods, middle)
        spectra.append((periods, power))
        left = power.copy()
        for _ in range(candidates):
            i = int(np.argmax(left))
            if left[i] <= 0:
                break
            found.append((left[i], periods[i], dur_d, _locate(dips, periods[i], step, middle)))
            left[np.abs(periods / periods[i] - 1) < 3 * dur_d / max(span, 20)] = 0
    if not found:
        return [], None
    spectrum = _join(spectra)

    # Finer grid on ten-minute averages, for the best few only.
    binned = [bin_time(t, f, SEARCH_BIN_D)[:2] for t, f in sectors]
    time = np.concatenate([t for t, _ in binned])
    lost = np.concatenate([np.median(f) - f for _, f in binned])
    weight = np.concatenate([np.full(len(f), robust_std(f) ** -2) for _, f in binned])
    out = []
    for _, period, dur_d, t0 in sorted(found, reverse=True)[:candidates]:
        # Points that any trial on the fine grid could count as inside a dip.
        near = np.abs(fold(time, period, t0)) < 2.2 * dur_d
        periods = period * (1 + np.linspace(-1, 1, 13) * 0.75 * dur_d / max(span, 20))
        shifts = np.linspace(-0.6, 0.6, 13) * dur_d
        p, k, _ = _polish(time[near], lost[near], weight[near], periods, shifts, t0, dur_d)
        signal = _best_shape(sectors, periods[p], t0 + shifts[k], dur_d, min_period, max_period)
        if signal:
            out.append(Candidate(signal, _rise(sectors, signal), _steadiness(sectors, signal)))
    return sorted(out, key=lambda c: -c.signal.sde), spectrum


def _best_shape(sectors, period, t0, dur_d, min_period, max_period) -> Signal | None:
    """Try dips a little shorter and longer, then half and double the period."""
    def attempt(period, t0, dur_d):
        depth, power, snr, n = _measure(sectors, period, t0, dur_d)
        return (power if np.isfinite(depth) else -np.inf), period, t0, dur_d, depth, snr, n

    best = max((attempt(period, t0, wide * dur_d) for wide in (0.8, 1.0, 1.25)), key=lambda x: x[0])
    for ratio, late in ((2, 0), (2, 1), (0.5, 0)):
        _, period, t0, dur_d, *_ = best
        if min_period <= period * ratio <= max_period:
            best = max(best, attempt(period * ratio, t0 + late * period, dur_d), key=lambda x: x[0])
    power, period, t0, dur_d, depth, snr, n = best
    if not np.isfinite(power):
        return None
    start = sectors[0][0][0]
    t0 -= np.floor((t0 - start) / period) * period
    # `sde` holds the combined power here. It is not TLS's SDE, and has its own threshold.
    return Signal(float(period), float(t0), float(dur_d), depth, power, float("nan"), snr, n)


def search_once(sectors, **kwargs):
    """The strongest repeating dip that behaves like one: (Signal or None, spectrum)."""
    found, spectrum = find_candidates(sectors, **kwargs)
    return next((c.signal for c in found if c.believable), None), spectrum


def _join(spectra, n=20000):
    """One spectrum: the highest power at each period over all durations."""
    period = np.concatenate([p for p, _ in spectra])
    power = np.concatenate([v for _, v in spectra])
    edges = np.geomspace(period.min(), period.max() * 1.000001, n + 1)
    index = np.digitize(period, edges) - 1
    top = np.zeros(n)
    np.maximum.at(top, index, power)
    seen = np.bincount(index, minlength=n) > 0
    return {"period": np.sqrt(edges[1:] * edges[:-1])[seen], "power": top[seen]}


def search(sectors, max_signals=3, min_power=MIN_POWER, **kwargs):
    """Repeat the search, hiding each signal once found. Takes prepare()'s output.

    Returns (signals, spectrum of the first search), like search.search().
    """
    signals, first = [], None
    span = sectors[-1][0][-1] - sectors[0][0][0]
    for i in range(max_signals + 2):
        signal, spectrum = search_once(sectors, **kwargs)
        first = spectrum if i == 0 else first
        if signal is None or signal.sde < min_power or not signal.depth > 0:
            break
        # Periods are known far better than in one sector, so neighbouring planets whose
        # periods are almost in a 2:1 ratio (TOI-270 c and d) need not be taken for one.
        same = float(np.clip(2 * signal.dur_d / span, 1e-4, 0.01))
        if not any(match_period(signal.period_d, s.period_d, same) for s in signals):
            signals.append(signal)
        if len(signals) == max_signals:
            break
        left = []
        for time, flat in sectors:
            keep = np.abs(fold(time, signal.period_d, signal.t0_btjd)) > signal.dur_d
            if keep.sum() >= 500:
                left.append((time[keep], flat[keep]))
        if not left:
            break
        sectors = left
    return signals, first


def join(lcs: list[dict]) -> dict:
    """One light curve from several, each divided by its own median.

    Centroids are left out: the camera turns between sectors, so columns and rows do not
    mean the same direction. make_example() below combines them properly.
    """
    lcs = sorted((lc for lc in lcs if np.nanmedian(lc["pdcsap_flux"]) > 0),
                 key=lambda x: np.nanmin(x["time"]))
    if not lcs:
        raise ValueError("None of these sectors has usable brightness data")
    n = sum(len(lc["time"]) for lc in lcs)
    crowd = [lc["crowdsap"] for lc in lcs if np.isfinite(lc["crowdsap"])]
    return {
        **lcs[0], "sector": None, "sectors": [lc["sector"] for lc in lcs],
        "time": np.concatenate([lc["time"] for lc in lcs]),
        "pdcsap_flux": np.concatenate([lc["pdcsap_flux"] / np.nanmedian(lc["pdcsap_flux"]) for lc in lcs]),
        "momentum_dumps": np.concatenate([lc["momentum_dumps"] for lc in lcs]),
        "crowdsap": float(np.mean(crowd)) if crowd else np.nan,
        **{k: np.full(n, np.nan) for k in ("centroid_col", "centroid_row", "pos_corr_col", "pos_corr_row")},
    }


def make_example(lcs: list[dict], period_d: float, t0: float, dur_d: float) -> dict:
    """views.make_example() for several sectors at once."""
    return views.make_example(join(lcs), period_d, t0, dur_d,
                              shift_of=lambda time, depth: _combined_shift(lcs, time, period_d, t0, dur_d, depth))


def _combined_shift(lcs, time, period_d, t0, dur_d, depth) -> dict:
    """How far from the target the dips come from, over all sectors.

    The direction changes as the camera turns, so averaging the offsets themselves would
    cancel a real one. Their squared lengths are averaged instead, less what noise adds.
    The picture for the network comes from the sector that measures the offset best.
    """
    square = total = 0.0
    best = None
    for lc in lcs:
        try:
            t, _, col, row, pc, pr = clean(
                lc["time"], lc["pdcsap_flux"], lc["centroid_col"], lc["centroid_row"],
                lc["pos_corr_col"], lc["pos_corr_row"])
            got = centroid_shift(t, col, row, pc, pr, period_d, t0, dur_d, depth, lc["crowdsap"])
        except ValueError:
            continue
        error = got.get("error_px", np.nan)
        if not np.isfinite(error) or error <= 0:
            continue
        weight = error**-2
        square += weight * (got["offset_px"] ** 2 - 2 * error**2)  # two axes, one error each
        total += weight
        if best is None or error < best[0]:
            best = error, t, got
    blank = {"col": np.full(len(time), np.nan), "row": np.full(len(time), np.nan)}
    if best is None:
        return {"offset_px": np.nan, "offset_sigma": np.nan, **blank}
    _, t, got = best
    for axis in blank:
        at = np.searchsorted(t, time).clip(0, len(t) - 1)
        blank[axis] = np.where(t[at] == time, got[axis][at], np.nan)
    offset, error = float(np.sqrt(max(square / total, 0))), float(total**-0.5)
    return {"offset_px": offset, "offset_sigma": offset / error, "error_px": error, **blank}
