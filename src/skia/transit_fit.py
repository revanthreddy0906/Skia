"""Fit a physical transit model and report period, depth and duration with uncertainties."""

import warnings

import numpy as np
from scipy.optimize import least_squares

from .preprocess import bin_time, fold, robust_std

NAMES = ("t0", "period", "rp", "a", "b", "q1", "q2")


def transit_model(theta, time, cadence_d=0.0):
    """batman light curve for (t0, period, rp/r*, a/r*, impact parameter, q1, q2).

    q1 and q2 are Kipping's limb-darkening parameters: any pair in 0..1 is physical.
    """
    import batman

    t0, period, rp, a, b, q1, q2 = theta
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.ecc, p.w = t0, period, rp, a, 0.0, 90.0
    p.inc = np.degrees(np.arccos(np.clip(b / a, 0, 1)))
    p.limb_dark = "quadratic"
    p.u = [2 * np.sqrt(q1) * q2, np.sqrt(q1) * (1 - 2 * q2)]
    blur = {"supersample_factor": 3, "exp_time": cadence_d} if cadence_d else {}
    return batman.TransitModel(p, time, max_err=5.0, **blur).light_curve(p)


def duration(theta) -> float:
    """First to last contact, in days, for a circular orbit."""
    _, period, rp, a, b, *_ = theta
    inside = ((1 + rp) ** 2 - b**2) / (a**2 - b**2)
    return float(period / np.pi * np.arcsin(np.sqrt(np.clip(inside, 0, 1))))


def _axis_from_duration(period, rp, dur, b):
    """a/r* of the circular orbit whose first-to-last-contact duration is dur (days)."""
    chord = max((1 + rp) ** 2 - b**2, 1e-6)
    return float(np.sqrt(b**2 + chord / np.sin(np.pi * dur / period) ** 2))


def red_noise_factor(residual, phase_d, dur_d, in_time) -> float:
    """How much slower than 1/sqrt(n) the residuals average down over a third of a dip.

    1 for pure white noise. Star spots and pointing jitter make neighbouring points agree
    with each other, and error bars that ignore this are too small.
    """
    order = np.argsort(in_time, kind="stable")
    events = max(len(np.unique(np.round((in_time - phase_d) / dur_d))), 1)
    size = max(int(round(np.sum(np.abs(phase_d) < 0.5 * dur_d) / events / 3)), 2)
    n = len(residual) // size
    if n < 5:
        return 1.0
    blocks = residual[order][:n * size].reshape(n, size).mean(axis=1)
    return float(max(1.0, np.std(blocks) * np.sqrt(size) / np.std(residual)))


def fit_transit(time, flat, period_d, t0, dur_d, *, walkers=28, steps=2200, burn=1000, seed=0):
    """Least squares for a starting point, then MCMC with emcee.

    Returns medians and 16th/84th percentiles, the folded model, and `converged`, which is
    False when the chains are short for their autocorrelation time.
    """
    import emcee

    near = np.abs(fold(time, period_d, t0)) < 1.5 * dur_d
    if near.sum() < 50:
        raise ValueError("Too few points near the dips to fit")
    # Bin to at least ten points per dip. Fewer points make each model call faster.
    cadence = float(np.clip(dur_d / 12, 2 / 1440, 10 / 1440))
    t, f, count = bin_time(time[near], flat[near], cadence)
    out = np.abs(fold(t, period_d, t0)) > 0.75 * dur_d
    f = f / np.median(f[out])
    sigma = robust_std(f[out]) * np.sqrt(np.median(count[out]) / count)

    # Work with one dip in the middle of the data: period and epoch are then uncorrelated.
    middle = t0 + np.round((t.mean() - t0) / period_d) * period_d
    depth = max(1 - np.median(f[np.abs(fold(t, period_d, t0)) < 0.3 * dur_d]), 1e-5)
    span = t[-1] - t[0]
    # Fit the duration (days) instead of a/r*: it is far less tangled with b. The search
    # already measured it roughly, so a one-point spike or a slow drift is not a solution.
    low = np.array([middle - dur_d, period_d - dur_d * period_d / span, 1e-3, 0.4 * dur_d, 0.0, 0.0, 0.0])
    high = np.array([middle + dur_d, period_d + dur_d * period_d / span, 0.6,
                     min(2.5 * dur_d, 0.45 * period_d), 1.4, 1.0, 1.0])

    def physical(walker):
        t0_, period, rp, dur, b, q1, q2 = walker
        return np.array([t0_, period, rp, _axis_from_duration(period, rp, dur, b), b, q1, q2])

    def residual(walker):
        return (f - transit_model(physical(walker), t, cadence)) / sigma

    best = None
    for b in (0.2, 0.7):
        start = np.array([middle, period_d, min(np.sqrt(depth), 0.55), min(dur_d, 0.44 * period_d),
                          b, 0.3, 0.3])
        r = least_squares(residual, start, bounds=(low, high), x_scale=[
            dur_d / 10, dur_d * period_d / span / 10, 0.01, dur_d / 10, 0.1, 0.1, 0.1])
        if best is None or r.cost < best.cost:
            best = r
    # Real scatter in the dips can exceed the scatter beside them. Never claim less.
    sigma = sigma * max(1.0, np.sqrt(2 * best.cost / max(len(t) - len(NAMES), 1)))

    event = np.round((t - best.x[0]) / best.x[1])
    phase = t - best.x[0] - event * best.x[1]
    # Within each dip, points are in time order, so blocks catch noise that is correlated in time.
    in_time = phase + event * 1e3 * dur_d
    sigma = sigma * red_noise_factor(residual(best.x), phase, dur_d, in_time)

    def log_prob(walker):
        if np.any(walker < low) or np.any(walker > high) or walker[4] >= 1 + walker[2]:
            return -np.inf
        if physical(walker)[3] < 1.2:   # the orbit would be inside the star
            return -np.inf
        # Uniform in log duration, impact parameter and the rest.
        return -0.5 * np.sum(residual(walker) ** 2) - np.log(walker[3])

    rng = np.random.default_rng(seed)
    centre = best.x.copy()
    centre[4] = min(centre[4], 0.98 * (1 + centre[2]))
    spread = np.array([dur_d / 200, dur_d * period_d / span / 200, 0.01 * centre[2] + 1e-5,
                       0.01 * centre[3], 0.05, 0.1, 0.1])
    start = np.empty((walkers, len(NAMES)))
    for i in range(walkers):
        for shrink in 0.5 ** np.arange(30):
            start[i] = centre + shrink * spread * rng.normal(size=len(NAMES))
            start[i, 4:] = np.clip(np.abs(start[i, 4:]), 1e-4, [1.39, 1 - 1e-4, 1 - 1e-4])
            if np.isfinite(log_prob(start[i])):
                break
    # Differential evolution moves mix far better than the default on this banana-shaped fit.
    moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    sampler = emcee.EnsembleSampler(walkers, len(NAMES), log_prob, moves=moves)
    sampler.random_state = np.random.RandomState(seed).get_state()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sampler.run_mcmc(start, steps, skip_initial_state_check=True)
        tau = sampler.get_autocorr_time(discard=burn, tol=0)
    walked = sampler.get_chain(discard=burn, flat=True)
    # A few thousand samples are plenty for percentiles, and each one costs a conversion.
    chain = np.array([physical(w) for w in walked[:: max(len(walked) // 4000, 1)]])
    # Report only what the data pin down. Limb darkening and b are nuisance parameters.
    tau_max = float(np.nanmax(tau[:4])) if np.isfinite(tau[:4]).any() else np.inf

    thin = chain[:: max(len(chain) // 2000, 1)]
    durations = np.array([duration(c) for c in thin]) * 24
    # Depth at mid-transit, as seen: this is what catalogues list.
    depths = np.array([1 - transit_model(c, np.array([c[0]]))[0] for c in thin]) * 1e6

    def summary(x):
        lo, mid, hi = np.percentile(x, [16, 50, 84])
        return {"value": float(mid), "low": float(lo), "high": float(hi)}

    median = np.median(chain, axis=0)
    phase = np.linspace(-1.5 * dur_d, 1.5 * dur_d, 241)
    curve = transit_model(physical(best.x), best.x[0] + phase, cadence)
    n_shift = np.round((median[0] - t0) / median[1])
    return {
        "period_d": summary(chain[:, 1]),
        "t0_btjd": summary(chain[:, 0] - n_shift * chain[:, 1]),
        "duration_h": summary(durations), "depth_ppm": summary(depths),
        "rp_over_rs": summary(chain[:, 2]), "a_over_rs": summary(chain[:, 3]),
        "impact": summary(chain[:, 4]),
        "chi2_per_dof": float(2 * best.cost / max(len(t) - len(NAMES), 1)),
        "acceptance": float(np.mean(sampler.acceptance_fraction)),
        "converged": bool((steps - burn) > 20 * tau_max),
        "model": {"hours": (phase * 24).tolist(), "flux": curve.tolist()},
    }
