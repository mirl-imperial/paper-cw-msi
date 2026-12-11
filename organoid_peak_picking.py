"""Peak picking and ion images for a sparse sample (organoid sections), from raw spectra.

HDImaging picks the most intense peaks of the whole image. When the sample
covers few pixels its peaks do not rank among them, so peaks are picked from
the mean spectrum of the sample pixels instead:

1. Sample (organoid) pixels: Otsu threshold of the summed, smoothed seed-ion
   images (FA 18:1 and adenine), each scaled to its 99th percentile; one
   opening; regions under 20 pixels dropped. Background pixels are those more
   than `guard` pixels (6 x 10 um = 60 um) from any organoid.
2. Mean spectra of organoid and background pixels on a fixed m/z grid
   (0.001 Da below m/z 500, 0.005 Da above), smoothed with a Gaussian.
3. Peaks of the organoid mean spectrum are kept if at least 1.5 times as
   intense as the background mean spectrum at the same m/z.
4. Ion images: intensity summed within +-0.75 FWHM of each peak
   (FWHM = m/z / resolving power, 22,000); overlapping windows are split at the
   midpoint. The m/z of each peak is the intensity-weighted centroid over the
   organoid pixels.

Input is the raw data as three flat arrays: m/z, intensity and the pixel index
of every data point (see `waters_raw_reader.py` for reading Waters .raw files).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks
from skimage.filters import threshold_otsu

RESOLVING_POWER = 22000
WINDOW_FWHM = 0.75
ON_OFF_MIN = 1.5


def _norm99(image):
    v = np.asarray(image, float)
    return np.clip(v / np.percentile(v[v > 0], 99), 0, 1)


def organoid_mask(seed_images, sigma=1.5, min_size=20, guard=6):
    """Organoid and background masks from seed-ion images (each rows x cols).

    Returns (organoid, background), boolean arrays.
    """
    seed = ndi.gaussian_filter(sum(_norm99(im) for im in seed_images), sigma)
    mask = ndi.binary_opening(seed > threshold_otsu(seed, nbins=256), iterations=1)
    lab, n = ndi.label(mask)
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    mask = np.isin(lab, 1 + np.flatnonzero(sizes >= min_size))
    background = ~ndi.binary_dilation(mask, iterations=guard)
    return mask, background


def mean_spectra(mz, intensity, pixel, organoid, background, mz_lo, mz_hi, bin_da):
    """Mean organoid and background spectra on a grid from mz_lo - 1 to mz_hi.

    Returns (axis, organoid_mean, background_mean).
    """
    on, off = np.asarray(organoid).ravel(), np.asarray(background).ravel()
    base = mz_lo - 1.0
    nb = int((mz_hi - base) / bin_da) + 1
    sel = (mz >= base) & (mz < mz_hi)
    b = np.clip(((mz[sel] - base) / bin_da).astype(np.int64), 0, nb - 1)
    y, p = intensity[sel].astype(float), pixel[sel]
    axis = base + (np.arange(nb) + 0.5) * bin_da
    s_on = np.bincount(b[on[p]], y[on[p]], nb) / on.sum()
    s_off = np.bincount(b[off[p]], y[off[p]], nb) / off.sum()
    return axis, s_on, s_off


def pick_peaks(axis, organoid_mean, background_mean, mz_lo, smooth_bins, on_off_min=ON_OFF_MIN):
    """m/z of the organoid peaks at least on_off_min times the background."""
    sm = ndi.gaussian_filter1d(organoid_mean, smooth_bins)
    sm_off = ndi.gaussian_filter1d(background_mean, smooth_bins)
    pk, _ = find_peaks(sm, prominence=max(sm.max() * 2e-4, 0.02), distance=4)
    pk = pk[(axis[pk] >= mz_lo) & (sm[pk] > on_off_min * sm_off[pk])]
    return axis[pk]


def ion_images(mz, intensity, pixel, peaks, n_pixels, organoid,
               resolving_power=RESOLVING_POWER, window_fwhm=WINDOW_FWHM):
    """Ion images in +-window_fwhm FWHM around each peak, and centroid m/z.

    Returns (images (n_peaks, n_pixels), centroid_mz (n_peaks,)).
    """
    cen = np.asarray(peaks, float)
    half = window_fwhm * cen / resolving_power
    lo, hi = cen - half, cen + half
    for i in range(1, len(cen)):                 # split overlapping windows at the midpoint
        if lo[i] < hi[i - 1]:
            lo[i] = hi[i - 1] = (cen[i] + cen[i - 1]) / 2
    edges = np.empty(2 * len(cen)); edges[0::2] = lo; edges[1::2] = hi
    k = np.searchsorted(edges, mz, side="right")
    inside = k % 2 == 1
    pid, px, y, m = k[inside] // 2, pixel[inside], intensity[inside].astype(float), mz[inside]
    imgs = np.bincount(pid * n_pixels + px, y, len(cen) * n_pixels).reshape(len(cen), n_pixels)
    on = np.asarray(organoid).ravel()[px]
    centroid = (np.bincount(pid[on], (y * m)[on], len(cen))
                / np.maximum(np.bincount(pid[on], y[on], len(cen)), 1e-9))
    return imgs, centroid
