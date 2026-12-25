"""Why the model chose its class, measured by changing its inputs and asking it again.

Two questions, both answered with Shapley values from the ensemble that made the decision:

highlights()  Which stretch of the curve mattered? Stretches are flattened, as if the star
              had shone steadily there, in many orders, and the change in the answer is
              shared out between them.
evidence()    Which kind of evidence mattered? Each kind is swapped for that of other real
              signals, in every combination.

Neither looks inside the network, so both describe what it does, not what it should do.
They explain the model. They do not say whether the model is right.
"""

from functools import lru_cache
from math import factorial

import numpy as np

from .config import CLASSES, MODEL_DIR
from .views import N_GLOBAL, N_LOCAL, SCALARS, VIEWS

BACKGROUND_FILE = "explain_background.npz"
ORDERS = 16  # random orders for the highlights; each is also used backwards

# Each kind of evidence: the pictures and the numbers that carry it. Together they are every
# input, each exactly once, so no part of the decision can go unreported.
EVIDENCE = {
    "dip": (("local",), ("flatness",)),
    "size": ((), ("log_period", "log_duration", "log_depth", "log_snr", "n_transits",
                  "duration_ratio", "log_radius")),
    "orbit": (("global",), ("variability",)),
    "secondary": (("secondary",), ("secondary_ratio", "secondary_sigma")),
    "odd_even": (("odd", "even"), ("odd_even_sigma",)),
    "position": (("centroid",), ("centroid_offset_px", "centroid_sigma")),
    "star": ((), ("tmag", "teff", "logg", "star_radius", "crowdsap")),
}


def log_odds(probs, k):
    """How strongly the model leans to class k. Unlike a probability, it does not level off
    near 100%, so a change in a confident answer still shows."""
    probs = np.asarray(probs, "float64")
    rest = np.delete(probs, k, axis=1).sum(1)
    return np.log(np.maximum(probs[:, k], 1e-9)) - np.log(np.maximum(rest, 1e-9))


# ---------------------------------------------------------------- where on the curve

def bin_phases(period_d, dur_d) -> dict:
    """Days from the middle of the main dip, for every bin of every view."""
    def centres(n, half):
        return (np.arange(n) + 0.5) / n * 2 * half - half

    near = centres(N_LOCAL, min(4 * dur_d, period_d / 2))
    return {"global": centres(N_GLOBAL, period_d / 2), "local": near, "odd": near, "even": near,
            "centroid": near, "secondary": near + period_d / 2}


def stretches(period_d, dur_d):
    """Cut one orbit into stretches, and say which stretch every bin belongs to.

    A third of a dip long near the dip and half an orbit later, so that the way in, the floor
    and the way out are separate. Up to eight longer ones cover the rest. One moment shows up
    in several views, and a stretch owns it in all of them. The centroid is a position, not a
    brightness, so it gets a second copy of every stretch.

    Returns (centre in days, length in days, stretch of each bin for every view). The first
    half of the stretches are brightness and the second half position, in the same order.
    """
    step = dur_d / 3
    reach = int(min(4 * dur_d, period_d / 4) / step)
    near = np.arange(-reach, reach + 1) * step
    centre, length = [near, near + period_d / 2], [np.full(2 * len(near), step)]
    gap = period_d / 2 - 2 * (reach + 0.5) * step
    if gap > step:
        rest = (reach + 0.5) * step + (np.arange(4) + 0.5) * gap / 4
        centre += [rest, -rest]
        length += [np.full(8, gap / 4)]
    centre, length = np.concatenate(centre), np.concatenate(length)
    owner = {}
    for name, phase in bin_phases(period_d, dur_d).items():
        # Distance to the edge, which is negative inside a stretch.
        far = np.abs((phase[:, None] - centre + period_d / 2) % period_d - period_d / 2) - length / 2
        owner[name] = far.argmin(1)
    owner["centroid"] = owner["centroid"] + len(centre)
    return np.tile(centre, 2), np.tile(length, 2), owner


def flatten(views, owner, off) -> dict:
    """The views once per row of `off`, with that row's stretches set to the steady level, 0."""
    return {v: np.where(off[:, owner[v]][:, None], 0, views[v][None]).astype("float32")
            for v in VIEWS}


def highlights(model, views, scalars, period_d, dur_d, orders=ORDERS, seed=0) -> dict:
    """How much each stretch of the folded curve pushes towards (+) or away from (-) the class.

    The numbers the model also reads stay as they are. Values are in log-odds and add up to
    the change from flattening everything. Also returns a direct check in probabilities: the
    answer without the key stretches, and with nothing but them.
    """
    centre, length, owner = stretches(period_d, dur_d)
    n = len(centre)
    used = np.unique(np.concatenate(list(owner.values())))   # some own no bin at all

    def ask(off):
        return model.predict(flatten(views, owner, off), np.repeat(scalars[None], len(off), 0))[0]

    rng = np.random.default_rng(seed)
    half = [rng.permutation(used) for _ in range(orders)]
    sequence = np.array(half + [o[::-1] for o in half])
    off = np.zeros((len(sequence), len(used) + 1, n), bool)
    for i, order in enumerate(sequence):
        for j, s in enumerate(order):
            off[i, j + 1:, s] = True
    probs = ask(off.reshape(-1, n))
    k = int(probs[0].argmax())
    odds = log_odds(probs, k).reshape(len(sequence), -1)
    value = np.zeros(n)
    np.add.at(value, sequence, (odds[:, :-1] - odds[:, 1:]) / len(sequence))

    # Key stretches: the strongest ones that together hold half of all the support.
    order = np.argsort(-value)
    support = np.cumsum(np.maximum(value[order], 0))
    key = np.zeros(n, bool)
    if support[-1] > 0:
        key[order[:np.searchsorted(support, support[-1] / 2) + 1]] = True
    without, only = ask(np.array([key, ~key]))[:, k]
    return {"class": CLASSES[k], "probability": float(probs[0, k]), "value": value, "key": key,
            "centre_d": centre, "length_d": length, "owner": owner, "without_key": float(without), "only_key": float(only),
            "all_flat": float(probs[len(used), k])}


# ---------------------------------------------------------------- which kind of evidence

@lru_cache(maxsize=1)
def load_background():
    """Real training signals, the same number of each class, or None if not published."""
    path = MODEL_DIR / BACKGROUND_FILE
    if not path.exists():
        return None
    with np.load(path) as f:
        return {v: f[v].astype("float32") for v in VIEWS}, f["scalars"].astype("float32")


def save_background(views, scalars, y, train_mask, per_class=10, seed=0) -> None:
    """Pick the comparison signals. Training rows only, so test stars stay unused."""
    rng = np.random.default_rng(seed)
    rows = np.concatenate([
        rng.permutation(np.flatnonzero(train_mask & (y == k)))[:per_class] for k in range(len(CLASSES))])
    np.savez_compressed(MODEL_DIR / BACKGROUND_FILE, scalars=scalars[rows],
                        **{v: views[v][rows].astype("float16") for v in VIEWS})


def evidence(model, views, scalars, background, k) -> dict:
    """How much each kind of evidence pushes towards (+) or away from (-) class k.

    A kind is taken away by using another real signal's values for it, averaged over the
    background set. That is what lets a MISSING second eclipse count in favour of a planet.
    Values are in log-odds and add up exactly to `total` - `start`: this signal's log-odds
    minus the average when every kind is swapped.
    """
    names = list(EVIDENCE)
    n, m = len(names), len(background[1])
    member = (np.arange(2**n)[:, None] >> np.arange(n)) & 1 == 1   # combination, kind
    mixed, numbers = {}, np.empty((2**n * m, len(SCALARS)), "float32")
    for i, name in enumerate(names):
        keep = np.repeat(member[:, i], m)
        for v in EVIDENCE[name][0]:
            mixed[v] = np.where(keep[:, None, None], views[v][None],
                                np.tile(background[0][v], (2**n, 1, 1))).astype("float32")
        for s in EVIDENCE[name][1]:
            j = SCALARS.index(s)
            numbers[:, j] = np.where(keep, scalars[j], np.tile(background[1][:, j], 2**n))
    mixed = {v: mixed[v] for v in VIEWS}
    value = log_odds(model.predict(mixed, numbers)[0], k).reshape(2**n, m).mean(1)

    size, kinds = member.sum(1), {}
    for i, name in enumerate(names):
        without = np.flatnonzero(~member[:, i])
        weight = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in size[without]])
        kinds[name] = float(np.sum(weight * (value[without | (1 << i)] - value[without])))
    return {"kinds": kinds, "start": float(value[0]), "total": float(value[-1])}
