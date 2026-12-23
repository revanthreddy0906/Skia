"""Three-panel figure for one star: raw, detrended and folded."""

import matplotlib.pyplot as plt
import numpy as np

from .config import OUTPUT_DIR
from .download import extract_path, load_extract
from .preprocess import clean, detrend, fold
from .views import N_LOCAL, bin_median


def plot_star(tic: int, sector: int, period_d: float, t0_btjd: float, dur_d: float, title: str = ""):
    """Save the figure and return its path."""
    lc = load_extract(extract_path(tic, sector))
    time, flux = clean(lc["time"], lc["pdcsap_flux"])
    flat = detrend(time, flux, dur_d, period_d, t0_btjd)
    phase = fold(time, period_d, t0_btjd)
    wide = min(4 * dur_d, period_d / 2)
    near = np.abs(phase) < wide

    fig, (ax_raw, ax_flat, ax_fold) = plt.subplots(3, 1, figsize=(10, 9), layout="constrained")
    ax_raw.plot(lc["time"], lc["pdcsap_flux"], ".", ms=1)
    ax_raw.set(xlabel="Time (BTJD days)", ylabel="Flux (e-/s)", title="Raw PDCSAP")
    ax_flat.plot(time, flat, ".", ms=1)
    first = np.ceil((time[0] - t0_btjd) / period_d)
    for t in np.arange(t0_btjd + first * period_d, time[-1], period_d):
        ax_flat.axvline(t, ymax=0.04, color="tab:red", lw=1)
    ax_flat.set(xlabel="Time (BTJD days)", ylabel="Relative flux",
                title="Detrended (red ticks: expected dips)")
    ax_fold.plot(phase[near] * 24, flat[near], ".", ms=1, alpha=0.4)
    binned = bin_median(phase, flat, N_LOCAL, wide)
    if binned is not None:
        edges = np.linspace(-wide, wide, N_LOCAL + 1) * 24
        ax_fold.plot((edges[:-1] + edges[1:]) / 2, binned, color="tab:red")
    ax_fold.set(xlabel="Hours from mid-dip", ylabel="Relative flux", title="Folded")
    fig.suptitle(title or f"TIC {tic}, sector {sector}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"tic{tic}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
