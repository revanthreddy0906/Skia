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
    low = np.array([middle - dur_d, period_d - dur_d * period_d / span, 1e-3, 1.2, 0.0, 0.0, 0.0])
    high = np.array([middle + dur_d, period_d + dur_d * period_d / span, 0.6, 300.0, 1.4, 1.0, 1.0])

    def residual(theta):
        return (f - transit_model(theta, t, cadence)) / sigma

    best = None
    for b in (0.2, 0.7):
        a = np.clip(period_d / np.pi / dur_d * np.sqrt((1 + np.sqrt(depth)) ** 2 - b**2), 1.5, 290)
        start = np.array([middle, period_d, min(np.sqrt(depth), 0.55), a, b, 0.3, 0.3])
        r = least_squares(residual, start, bounds=(low, high), x_scale=[
            dur_d / 10, dur_d * period_d / span / 10, 0.01, 1, 0.1, 0.1, 0.1])
        if best is None or r.cost < best.cost:
            best = r
    # Real scatter in the dips can exceed the scatter beside them. Never claim less.
    sigma = sigma * max(1.0, np.sqrt(2 * best.cost / max(len(t) - len(NAMES), 1)))

    def log_prob(theta):
        t0_, _, rp, a, b, *_ = theta
        if np.any(theta < low) or np.any(theta > high) or b >= min(1 + rp, a):
            return -np.inf
        # Uniform in log a, so close-in and wide orbits are treated evenly.
        return -0.5 * np.sum(((f - transit_model(theta, t, cadence)) / sigma) ** 2) - np.log(a)

    rng = np.random.default_rng(seed)
    spread = np.array([dur_d / 200, dur_d * period_d / span / 200, 2e-3 * best.x[2] + 1e-5,
                       0.01 * best.x[3], 0.02, 0.02, 0.02])
    start = np.clip(best.x + spread * rng.normal(size=(walkers, len(NAMES))),
                    low + 1e-9, high - 1e-9)
    start[:, 4] = np.minimum(start[:, 4], 0.99 * (1 + start[:, 2]))
    # Differential evolution moves mix far better than the default on this banana-shaped fit.
    moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    sampler = emcee.EnsembleSampler(walkers, len(NAMES), log_prob, moves=moves)
    sampler.random_state = np.random.RandomState(seed).get_state()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sampler.run_mcmc(start, steps, skip_initial_state_check=True)
        tau = sampler.get_autocorr_time(discard=burn, tol=0)
    chain = sampler.get_chain(discard=burn, flat=True)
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
    curve = transit_model(best.x, best.x[0] + phase, cadence)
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
