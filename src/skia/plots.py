"""Week 1 figure: raw, detrended and folded light curve for one star."""

import matplotlib.pyplot as plt

from .config import OUTPUT_DIR
from .download import load_extract
from .preprocess import clean, detrend, fold


def plot_star(tic: int, period_d: float, t0_btjd: float, dur_d: float, title: str = ""):
    """Save the three-panel figure and return its path."""
    lc = load_extract(tic)
    raw_time, raw_flux = lc["time"], lc["pdcsap_flux"]
    time, flux = clean(raw_time, raw_flux)
    flat = detrend(time, flux, dur_d)
    phase = fold(time, period_d, t0_btjd)

    fig, (ax_raw, ax_flat, ax_fold) = plt.subplots(3, 1, figsize=(10, 9), layout="constrained")
    ax_raw.plot(raw_time, raw_flux, ".", ms=1)
    ax_raw.set(xlabel="Time (BTJD days)", ylabel="Flux (e-/s)", title="Raw PDCSAP")
    ax_flat.plot(time, flat, ".", ms=1)
    ax_flat.set(xlabel="Time (BTJD days)", ylabel="Relative flux", title="Detrended")
    ax_fold.plot(phase * 24, flat, ".", ms=1)
    ax_fold.set(xlabel="Hours from mid-dip", ylabel="Relative flux", title="Folded")
    # TODO (you): zoom the folded panel to about 4 durations each side, add a binned
    # median line, and mark the expected dip times on the detrended panel.
    fig.suptitle(title or f"TIC {tic}, sector {int(lc['sector'])}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"tic{tic}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
