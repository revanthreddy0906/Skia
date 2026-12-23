"""Did the dip happen on the target star, or on a neighbour in the same aperture?

When a neighbour dims, the centre of light in the aperture moves AWAY from it. If a
fraction d of the aperture's light vanishes at distance x from the centre of light, the
centre moves by -x * d / (1 - d). Turning that round gives where the dip came from:

    x = -shift * (1 - d) / d        in pixels, one TESS pixel being 21 arcsec
"""

import io

import numpy as np

from .preprocess import detrend, fold

PIXEL_ARCSEC = 21.0


def centroid_shift(time, col, row, pos_col, pos_row, period_d, t0, dur_d, depth, crowdsap=1.0):
    """Offsets implied by the light-curve file's own centroids. Cheap: no pixel download.

    `depth` is the PDCSAP depth, which has neighbours' light already taken out, so it is
    multiplied by CROWDSAP to get the dimming the aperture really saw.
    Returns a dict with offset_px, offset_sigma and the per-point implied offsets.
    """
    phase = np.abs(fold(time, period_d, t0))
    inside, outside = phase < 0.4 * dur_d, phase > 0.75 * dur_d
    crowd = crowdsap if np.isfinite(crowdsap) and crowdsap > 0 else 1.0
    d = float(np.clip(depth * crowd, 1e-6, 0.95))
    gain = -(1 - d) / d
    axes, offsets, errors = [], [], []
    for centre, pointing in ((col, pos_col), (row, pos_row)):
        # Remove the spacecraft's own pointing drift, then any slow trend.
        x = np.asarray(centre, "float64") - np.nan_to_num(np.asarray(pointing, "float64"))
        ok = np.isfinite(x)
        if (ok & inside).sum() < 3 or (ok & outside).sum() < 200:
            return {"offset_px": np.nan, "offset_sigma": np.nan,
                    "col": np.zeros(len(time)), "row": np.zeros(len(time))}
        level = np.median(x[ok])
        x = np.interp(time, time[ok], x[ok])
        # detrend() divides, so lift the series far from zero and it acts like a subtraction.
        flat, trend = detrend(time, x - level + 1000.0, dur_d, period_d, t0, return_trend=True)
        x = (flat - 1) * trend
        shift = np.median(x[inside]) - np.median(x[outside])
        # Scatter of whole-dip averages, so slow jitter counts as noise.
        block = np.floor(time[outside] / dur_d).astype(int)
        _, inverse = np.unique(block, return_inverse=True)
        means = np.bincount(inverse, x[outside]) / np.bincount(inverse)
        n_dips = max(len(np.unique(np.round((time[inside] - t0) / period_d))), 1)
        axes.append(x * gain)
        offsets.append(shift * gain)
        errors.append(np.std(means) / np.sqrt(n_dips) * abs(gain))
    offset = float(np.hypot(*offsets))
    error = float(np.hypot(*(np.array(offsets) * errors)) / offset) if offset > 0 else np.nan
    return {"offset_px": offset, "offset_sigma": offset / error if error else np.nan,
            "offset_col": offsets[0], "offset_row": offsets[1], "error_px": error,
            "col": axes[0], "row": axes[1]}


def _position_now(head, time):
    """Sky position when the pixels were taken. Headers give it for the year 2000, and a
    fast star such as CM Draconis has moved more than a pixel since."""
    years = (np.median(time) + 2457000 - 2451545) / 365.25
    ra, dec = head["RA_OBJ"], head["DEC_OBJ"]
    moved = [head.get(k) if isinstance(head.get(k), (int, float)) else 0.0 for k in ("PMRA", "PMDEC")]
    return (ra + moved[0] * years / 3.6e6 / np.cos(np.radians(dec)), dec + moved[1] * years / 3.6e6)


def difference_image(raw_tpf: bytes, period_d, t0, dur_d):
    """Average image out of the dips minus the average in them: only what dimmed is left.

    This is the stronger test, from the pixels themselves. It needs the 50 MB pixel file,
    so it is run for single candidates, not for the whole training set.
    """
    import warnings

    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(io.BytesIO(raw_tpf), memmap=False) as hdus:
        head, table, aperture = hdus[0].header, hdus[1].data, hdus[2]
        ok = (table["QUALITY"] == 0) & np.isfinite(table["TIME"])
        time, cube = table["TIME"][ok], table["FLUX"][ok]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # FITS headers count pixels from 1, so ask for 0-based positions explicitly.
            target = WCS(aperture.header).all_world2pix(*_position_now(head, time), 0)
        in_aperture = (aperture.data & 2) > 0
    phase = np.abs(fold(time, period_d, t0))
    # Compare each dip with the light just either side of it, so slow trends cancel.
    inside, beside = phase < 0.35 * dur_d, (phase > 0.75 * dur_d) & (phase < 1.75 * dur_d)
    if inside.sum() < 3 or beside.sum() < 3:
        raise ValueError("No dips in this pixel file")
    outside_image = np.nanmean(cube[beside], axis=0)
    diff = outside_image - np.nanmean(cube[inside], axis=0)
    noise = np.sqrt(np.nanvar(cube[beside], axis=0) * (1 / inside.sum() + 1 / beside.sum()))

    # Centre of light of the 5x5 pixels round the brightest significant pixel.
    score = np.where(np.isfinite(diff) & (noise > 0), diff / np.where(noise > 0, noise, 1), 0)
    r0, c0 = np.unravel_index(np.argmax(score), score.shape)
    rows, cols = np.mgrid[: diff.shape[0], : diff.shape[1]]
    near = (np.abs(rows - r0) <= 2) & (np.abs(cols - c0) <= 2)
    weight = np.where(near & (score > 3), diff, 0)
    peak = float(score.max())
    if peak < 5 or weight.sum() <= 0:
        col = row = offset = np.nan
    else:
        col, row = (cols * weight).sum() / weight.sum(), (rows * weight).sum() / weight.sum()
        offset = float(np.hypot(col - target[0], row - target[1]))
    return {
        "difference": np.nan_to_num(diff).tolist(), "image": np.nan_to_num(outside_image).tolist(),
        "aperture": in_aperture.astype(int).tolist(),
        "target_col": float(target[0]), "target_row": float(target[1]),
        "source_col": float(col), "source_row": float(row),
        "offset_px": offset, "offset_arcsec": offset * PIXEL_ARCSEC, "peak_snr": peak,
    }
