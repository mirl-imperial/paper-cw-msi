"""Spatial resolution from the 20-80% widths of step edges in an ion image.

Used for the photoresist line target: each line edge is measured on every
raster line separately, without averaging, smoothing or model fitting.

For one edge on one raster line, intensities are normalised between the mean
of the background 25-40 um outside the edge (0) and the mean of the line
25-45 um inside it (1), at 5 um pixels. The 20-80% width is the distance
between the 20% and 80% crossings either side of the first 50% crossing,
found by linear interpolation between pixels.
"""
from __future__ import annotations

import numpy as np

# Pixel offsets from the edge pixel sampled for one edge (outside < 0 < inside).
OFFSETS = np.arange(-8, 10)
BACKGROUND_MAX_OFFSET = -5   # offsets -8..-5: background
PLATEAU_MIN_OFFSET = 5       # offsets 5..9: line plateau


def normalised_edge(image, row, col, direction):
    """Edge profile on one raster line, normalised from background (0) to line (1).

    Parameters
    ----------
    image : 2-D array
        Ion image (raster lines x pixels).
    row : int
        Raster line.
    col : int
        First pixel on the line side of the edge.
    direction : +1 or -1
        +1 if the line lies at higher column index than the background
        (a rising edge), -1 for a falling edge.
    """
    y = np.asarray(image, float)[row, col + direction * OFFSETS]
    bg = y[OFFSETS <= BACKGROUND_MAX_OFFSET].mean()
    top = y[OFFSETS >= PLATEAU_MIN_OFFSET].mean()
    return (y - bg) / (top - bg)


def width_20_80(profile, pixel_um, low=0.2, high=0.8):
    """20-80% width of a normalised edge profile, in micrometres.

    Returns (width, position of the 50% crossing relative to the edge pixel),
    or (nan, nan) if the profile does not cross 20%, 50% and 80% in order.
    """
    q = np.asarray(profile, float)
    h = next((i for i in range(4, len(q)) if q[i - 1] < 0.5 <= q[i]), None)
    if h is None:
        return np.nan, np.nan
    i = j = h
    while i > 0 and q[i - 1] >= low:
        i -= 1
    while j < len(q) and q[j] < high:
        j += 1
    if i == 0 or j == len(q):
        return np.nan, np.nan

    def at(k, level):
        return (OFFSETS[k - 1] + (level - q[k - 1]) / (q[k] - q[k - 1])) * pixel_um

    return at(j, high) - at(i, low), at(h, 0.5)


def find_line_edges(image, rows, threshold, n_lines):
    """Columns of the rising and falling edges of the first n_lines lines.

    The mean profile over `rows` is thresholded; returns (rising, falling),
    each the first pixel on the line side of the edge.
    """
    mean_profile = np.asarray(image, float)[rows].mean(0)
    step = np.diff((mean_profile > threshold).astype(int))
    rising = np.flatnonzero(step == 1)[:n_lines]
    falling = np.flatnonzero(step == -1)[:n_lines] + 1
    return rising, falling


def target_edge_widths(image, rows, threshold, n_lines, pixel_um):
    """20-80% widths of every edge of every line on every raster line.

    Returns an array of shape (n_lines, 2, len(rows)) in micrometres:
    axis 1 is (rising edge, falling edge). Unmeasurable edges are nan.
    """
    rising, falling = find_line_edges(image, rows, threshold, n_lines)
    widths = np.full((n_lines, 2, len(rows)), np.nan)
    for k in range(n_lines):
        for e, (col, direction) in enumerate(((rising[k], 1), (falling[k], -1))):
            for n, r in enumerate(rows):
                widths[k, e, n], _ = width_20_80(
                    normalised_edge(image, r, col, direction), pixel_um)
    return widths


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("npz", help="npz with 'mz' (n,) and 'cube' (n, rows, cols)")
    ap.add_argument("--mz", type=float, default=195.0114)
    ap.add_argument("--pixel-um", type=float, default=5.0)
    ap.add_argument("--first-row", type=int, default=10)
    ap.add_argument("--last-row", type=int, default=100)
    ap.add_argument("--threshold", type=float, default=5000)
    ap.add_argument("--n-lines", type=int, default=4)
    a = ap.parse_args()
    d = np.load(a.npz)
    img = d["cube"][int(np.argmin(np.abs(d["mz"] - a.mz)))]
    w = target_edge_widths(img, np.arange(a.first_row, a.last_row),
                           a.threshold, a.n_lines, a.pixel_um)
    v = w[np.isfinite(w)]
    print(f"20-80% edge width: {v.mean():.1f} +- {v.std(ddof=1):.1f} um (n = {v.size})")
