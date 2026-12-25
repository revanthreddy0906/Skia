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
    # batman averages points from the first to the last instant of exp_time, both included. The
    # middles of 4 equal parts of the exposure span 3/4 of it. Giving batman the whole exposure
    # would smear the edges of the dip too much and bias its duration.
    blur = {"supersample_factor": 4, "exp_time": 0.75 * cadence_d} if cadence_d else {}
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
    """How much slower than 1/sqrt(n) the residuals average down, over a third of a dip up to
    a whole one. The worst of the three lengths counts.

    1 for pure white noise. Star spots and pointing jitter make neighbouring points agree
    with each other, and error bars that ignore this are too small.
    """
    order = np.argsort(in_time, kind="stable")
    events = max(len(np.unique(np.round((in_time - phase_d) / dur_d))), 1)
    per_dip = np.sum(np.abs(phase_d) < 0.5 * dur_d) / events
    factor = 1.0
    for share in (1 / 3, 2 / 3, 1):
        size = max(int(round(per_dip * share)), 2)
        n = len(residual) // size
        if n < 5:
            break
        blocks = residual[order][:n * size].reshape(n, size).mean(axis=1)
        factor = max(factor, np.std(blocks) * np.sqrt(size) / np.std(residual))
    return float(factor)


def level_each_dip(residual, sigma, event):
    """Take each dip's own brightness level out of the residuals, `(data - model) / sigma`.

    The level beside a dip is only measured from a few hours of data, and it wanders from dip
    to dip. Treating it as exactly 1 makes the depth and duration look more certain than they
    are. An unknown offset per dip can be solved exactly, so it adds no parameters to the
    chains: this gives the same answer as sampling every offset with a flat prior.
    `event` numbers the dips from 0 without gaps.
    """
    weight = 1 / sigma
    offset = np.bincount(event, weight * residual) / np.bincount(event, weight**2)
    return residual - weight * offset[event]


def moves():
    """How the chains step. Differential evolution mixes far better than emcee's default here.

    A few full-length jumps carry chains between central and grazing orbits. Do not add emcee's
    DESnookerMove: in 3.1.6 it gives ranges that are too narrow, even for a plain Gaussian.
    """
    import emcee

    return [(emcee.moves.DEMove(), 0.8), (emcee.moves.DEMove(gamma0=1.0), 0.2)]


def _spread_start(log_prob, best, centre, low, high, walkers, rng, draws=6000):
    """Starting points for the chains, spread over every kind of orbit that fits.

    A small planet across the middle of the star and a bigger one near its edge can give almost
    the same dip. Chains started around the single best fit rarely cross from one to the other,
    and their ranges are then too narrow. So draw many orbits, weigh each by how well it fits,
    and pick the starting points by weight.
    """
    # Time and period: from the curvature at the best fit. They do not depend on the orbit's shape.
    cov = np.linalg.pinv(best.jac.T @ best.jac)
    when = rng.multivariate_normal(centre[:2], 1.5 * cov[:2, :2], draws)
    wide = np.clip(5 * np.sqrt(cov[3, 3]) / centre[3], 0.03, 0.4)
    trial = np.column_stack([
        when,
        np.exp(rng.uniform(np.log(max(0.6 * centre[2], low[2])), np.log(high[2]), draws)),
        centre[3] * np.exp(rng.uniform(-wide, wide, draws)),
        rng.uniform(low[4], high[4], draws), rng.uniform(0, 1, draws), rng.uniform(0, 1, draws)])
    # Half of the draws keep the best radius for their distance from the centre of the star.
    trial[::2, 2] = np.clip(centre[2] * np.exp(rng.normal(0, 0.1, len(trial[::2]))), low[2], high[2])
    trial[0] = centre
    fit = np.array([log_prob(w) for w in trial])
    fit -= fit.max()
    # Flatten the weights until enough different points share them. The burn-in undoes this.
    power = 1.0
    while True:
        weight = np.exp(power * fit)
        weight /= weight.sum()
        if 1 / np.sum(weight**2) >= 2 * walkers or power < 1e-6:
            break
        power *= 0.8
    return trial[rng.choice(draws, walkers, replace=False, p=weight)]


def fit_transit(time, flat, period_d, t0, dur_d, *, walkers=28, steps=4000, burn=1000, seed=0):
    """Least squares for a starting point, then MCMC with emcee.

    Returns medians and 16th/84th percentiles, the folded model, and `converged`, which is
    False when the chains are short for their autocorrelation time.
    """
    import emcee

    near = np.abs(fold(time, period_d, t0)) < 1.5 * dur_d
    if near.sum() < 50:
        raise ValueError("Too few points near the dips to fit")
    # Bin to about twelve points per dip, or more. Fewer points make each model call faster.
    # Whole exposures per bin, so that the model's blur is the real one.
    exposure = float(np.median(np.diff(time)))
    cadence = exposure * max(int(min(dur_d / 12, 10 / 1440) / exposure + 1e-3), 1)
    t, f, count = bin_time(time[near], flat[near], cadence, time[near][0] - exposure / 2)
    out = np.abs(fold(t, period_d, t0)) > 0.75 * dur_d
    f = f / np.median(f[out])
    sigma = robust_std(f[out]) * np.sqrt(np.median(count[out]) / count)

    # Work with one dip in the middle of the data: period and epoch are then uncorrelated.
    middle = t0 + np.round((t.mean() - t0) / period_d) * period_d
    depth = max(1 - np.median(f[np.abs(fold(t, period_d, t0)) < 0.3 * dur_d]), 1e-5)
    span = t[-1] - t[0]
    _, dip = np.unique(np.round((t - middle) / period_d), return_inverse=True)
    dof = max(len(t) - len(NAMES) - dip.max() - 1, 1)
    # Fit the duration (days) instead of a/r*: it is far less tangled with b. The search
    # already measured it roughly, so a one-point spike or a slow drift is not a solution.
    low = np.array([middle - dur_d, period_d - dur_d * period_d / span, 1e-3, 0.4 * dur_d, 0.0, 0.0, 0.0])
    high = np.array([middle + dur_d, period_d + dur_d * period_d / span, 0.6,
                     min(2.5 * dur_d, 0.45 * period_d), 1.4, 1.0, 1.0])

    def physical(walker):
        t0_, period, rp, dur, b, q1, q2 = walker
        return np.array([t0_, period, rp, _axis_from_duration(period, rp, dur, b), b, q1, q2])

    # Sectors searched together can hold hundreds of dips. They all have one shape, the same on
    # both sides, so work it out on a fine grid and read every point off that. It is within
    # 0.1% of the depth, and the time taken no longer grows with the number of dips.
    grid = np.linspace(0, 1.6 * dur_d, 400) if len(t) > 800 else None

    def model(theta):
        if grid is None:
            return transit_model(theta, t, cadence)
        shape = transit_model((0.0, *theta[1:]), grid, cadence)
        return np.interp(np.abs(fold(t, theta[1], theta[0])), grid, shape)

    def residual(walker):
        return level_each_dip((f - model(physical(walker))) / sigma, sigma, dip)

    best = None
    for b in (0.2, 0.7):
        start = np.array([middle, period_d, min(np.sqrt(depth), 0.55), min(dur_d, 0.44 * period_d),
                          b, 0.3, 0.3])
        r = least_squares(residual, start, bounds=(low, high), x_scale=[
            dur_d / 10, dur_d * period_d / span / 10, 0.01, dur_d / 10, 0.1, 0.1, 0.1])
        if best is None or r.cost < best.cost:
            best = r
    # Real scatter in the dips can exceed the scatter beside them. Never claim less.
    sigma = sigma * max(1.0, np.sqrt(2 * best.cost / dof))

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
        # Uniform in log duration, log radius, impact parameter and the rest. A prior uniform in
        # radius itself would favour big planets that only graze the star over small ones.
        return -0.5 * np.sum(residual(walker) ** 2) - np.log(walker[3]) - np.log(walker[2])

    rng = np.random.default_rng(seed)
    centre = best.x.copy()
    centre[4] = min(centre[4], 0.98 * (1 + centre[2]))
    # Least squares may stop where the orbit is not allowed. A shorter dip means a wider orbit.
    while not np.isfinite(log_prob(centre)):
        centre[3] *= 0.98
        if centre[3] < low[3]:
            raise ValueError("No orbit outside the star fits these dips")
    start = _spread_start(log_prob, best, centre, low, high, walkers, rng)
    sampler = emcee.EnsembleSampler(walkers, len(NAMES), log_prob, moves=moves())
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
        "chi2_per_dof": float(2 * best.cost / dof),
        "acceptance": float(np.mean(sampler.acceptance_fraction)),
        "converged": bool((steps - burn) > 20 * tau_max),
        "model": {"hours": (phase * 24).tolist(), "flux": curve.tolist()},
    }
