"""Comparison of two ion images of adjacent sections (continuous-wave vs ns-pulsed, Fig. 6).

1. Tissue mask: the ion images of a set of shared peaks are each scaled to the
   99th percentile of their non-zero pixels, clipped at 1 and summed; the sum is
   smoothed (Gaussian, sigma 3 pixels) and thresholded at 0.6 x its Otsu
   threshold; holes are filled, the largest connected region is kept and
   eroded by one pixel. Off tissue is every pixel outside the mask.
2. Tissue-associated peaks: mean on-tissue intensity at least four times the
   mean off-tissue intensity.
3. Peaks of the two acquisitions are matched within 10 ppm (nearest peak,
   each peak used once).
4. Signal per unit area ablated: mean on-tissue intensity divided by the area
   ablated per pixel.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

ON_OFF_MIN = 4.0
MATCH_PPM = 10.0


def _scaled(image):
    nz = image[image > 0]
    return image / (np.percentile(nz, 99) if nz.size else 1.0)


def tissue_mask(images, sigma=3.0, otsu_fraction=0.6, erode=1):
    """Boolean tissue mask from a stack of ion images (n_ions, rows, cols)."""
    total = sum(np.clip(_scaled(np.asarray(im, float)), 0, 1) for im in images)
    smooth = ndimage.gaussian_filter(total, sigma)
    mask = ndimage.binary_fill_holes(smooth > otsu_fraction * threshold_otsu(smooth))
    lab, n = ndimage.label(mask)
    if n > 1:
        mask = lab == 1 + int(np.argmax(ndimage.sum(mask, lab, range(1, n + 1))))
    return ndimage.binary_erosion(mask, iterations=erode)


def on_off_means(intensities, mask):
    """Mean on- and off-tissue intensity of each peak.

    intensities : (n_pixels, n_peaks) array, pixels in the same order as mask.ravel()
    mask : boolean tissue mask
    Returns (on, off), each of shape (n_peaks,).
    """
    x = np.asarray(intensities, float)
    m = np.asarray(mask, bool).ravel()
    return x[m].mean(0), x[~m].mean(0)


def tissue_associated(on, off, ratio_min=ON_OFF_MIN):
    """Boolean array: on/off-tissue intensity ratio >= ratio_min."""
    return np.asarray(on, float) / np.maximum(np.asarray(off, float), 1e-9) >= ratio_min


def match_peaks(mz_a, mz_b, ppm=MATCH_PPM):
    """Match two peak lists within `ppm`.

    For each peak of `mz_a` in turn, the nearest peak of `mz_b` is taken if it
    lies within `ppm` of the `mz_a` value and has not already been used.
    Returns a list of (index_a, index_b) pairs.
    """
    mz_a, mz_b = np.asarray(mz_a, float), np.asarray(mz_b, float)
    pairs, used = [], set()
    for i, m in enumerate(mz_a):
        d = np.abs(mz_b - m) / m * 1e6
        j = int(np.argmin(d))
        if d[j] <= ppm and j not in used:
            used.add(j)
            pairs.append((i, j))
    return pairs


def signal_per_area(on_tissue_mean, area_um2):
    """Mean on-tissue intensity per pixel divided by the area ablated per pixel (um^2)."""
    return np.asarray(on_tissue_mean, float) / float(area_um2)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", help="npz for acquisition A: 'mz' (n,), 'cube' (n, rows, cols)")
    ap.add_argument("b", help="npz for acquisition B, same layout")
    ap.add_argument("--area-a", type=float, default=36.0, help="area ablated per pixel, um^2")
    ap.add_argument("--area-b", type=float, default=159.0, help="area ablated per pixel, um^2")
    args = ap.parse_args()
    res = {}
    for key, path in (("a", args.a), ("b", args.b)):
        d = np.load(path)
        cube = d["cube"].astype(float)
        mask = tissue_mask(cube)
        on, off = on_off_means(cube.reshape(len(cube), -1).T, mask)
        res[key] = (d["mz"], on, tissue_associated(on, off))
        print(f"{key}: {int(mask.sum())} tissue pixels; "
              f"{int(res[key][2].sum())}/{len(on)} peaks tissue-associated")
    pairs = [(i, j) for i, j in match_peaks(res["a"][0], res["b"][0])
             if res["a"][2][i] and res["b"][2][j]]
    ratio = [signal_per_area(res["a"][1][i], args.area_a) / signal_per_area(res["b"][1][j], args.area_b)
             for i, j in pairs]
    print(f"{len(pairs)} tissue-associated peaks matched within {MATCH_PPM:g} ppm")
    if ratio:
        print(f"signal per um^2 ablated, A/B: median {np.median(ratio):.1f}")
