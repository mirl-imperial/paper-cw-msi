# Code for: Continuous-wave laser ablation enables high-resolution ambient mass spectrometry imaging

William J. C. Francis, Milena Micic, Lucy Noyes, David Blair, Anna Chauvet,
Lauren Ford, Stefania Maneta-Stavrakaki, Dániel Simon, Ioannis Bitharas, Zoltan Takáts,
Robert T. Murray

This repository contains the custom code behind specific numbers and image panels in the
manuscript. The data are in Zenodo at
https://doi.org/10.5281/zenodo.23011504.

**Scope.** The repository holds only the calculations whose results cannot be read directly
from the deposited data: the Fig. 4 image processing, the beam-diameter and
line-spread-function fits, the thermal simulations, and the conversion that produced the deposited imzML files. It is
not a one-command figure-reproduction pipeline. Figure assembly, layout, labelling and
styling code is not included. Two kinds of file are provided:

- **Calculation functions** (`he_panel_contrast.py`, `he_overlay_coregistration.py`,
  `he_overlay_render.py`, `knife_edge_beam_diameter.py`, `line_spread_resolution.py`,
  `edge_width_resolution.py`, `thermal_model.py`). NumPy
  arrays in, NumPy arrays or values out, with no file I/O or plotting inside the functions
  (the HDImaging reader in `he_overlay_render.py` and the landmark reader in
  `he_overlay_coregistration.py` excepted). A demo at the bottom of each file, under
  `if __name__ == "__main__":`, runs it on the deposited data.
- **Data-conversion utility** (`hdi_txt_to_imzml.py`). A command-line tool whose job is file
  I/O, reading one format and writing another.

Figure numbers below refer to the revised manuscript.

## Getting the data

Download the Zenodo record (https://doi.org/10.5281/zenodo.23011504) and unzip each section into one folder, e.g.
`cw_msi_data/`, giving `cw_msi_data/01_MSI_HDI_processed_data/`,
`cw_msi_data/05_beam_profile_knife_edge/`, `cw_msi_data/06_line_spread_function/`,
`cw_msi_data/09_Fig4_HE_exports_and_landmarks/`, and so on. The paths below refer to that layout.

## Installation

```
pip install -r requirements.txt
```

Tested with Python 3.12.1, NumPy 2.4.6, SciPy 1.16.3, Matplotlib 3.11.1, Pillow 10.2.0 and
pyimzML 1.5.5 (Windows 10).

## Files

### `he_overlay_coregistration.py` (Fig. 4a,b,d–f)
```
load_bigwarp_landmarks(path) -> (moving_points, target_points)
fit_coregistration(moving_points, target_points) -> {"tps_x", "tps_y"}
calibrate_pixel_pitch(moving_points, target_points, moving_pitch_um) -> (pitch_um, mad_um)
```
Fits the thin-plate-spline transform, from BigWarp landmark pairs, that maps H&E (target)
pixel coordinates to ion-image (moving) pixel coordinates. `calibrate_pixel_pitch` gives the
H&E pixel pitch as the median over landmark pairs of the ion-image distance times the 3 µm
raster step, divided by the H&E distance. For `landmarksZoom.csv` this is the 0.668 µm pitch
reported in the Methods.
```
python he_overlay_coregistration.py cw_msi_data/09_Fig4_HE_exports_and_landmarks/bigwarp_landmarks/landmarksZoom.csv
```

### `he_overlay_render.py` (Fig. 4a,b,d–f)
```
read_hdi_ion_images(path, target_mz, mz_tol=0.002) -> {mz: raster}
ion_image_rgba(raster, saturation_pct=99.5, rot90_k=1) -> rgba_uint8
warp_ion_channel(ion_image, tps_transform, output_origin_xy, output_shape,
                 intensity_pct_clip=99, intensity_transform="sqrt") -> normalised
render_ion_overlay(ion_image, tps_transform, output_origin_xy, output_shape,
                   intensity_pct_clip=99, signal_floor=0.12, alpha_max=0.85,
                   colormap="viridis", intensity_transform="sqrt") -> rgba
he_greyscale_backdrop(image_rgb, lighten=0.45) -> grey_uint8
composite_over_backdrop(grey_backdrop, overlay) -> rgb
tissue_bbox(he_rgb, threshold=215, margin_frac=0.04) -> (x0, y0, height, width)
render_rgb_composite(red, green, blue) -> rgb
region_outline(region_shape, region_transform, whole_inverse_transform, crop_origin_xy) -> corners
```
The Fig. 4 ion images are 8-bit greyscale renders of the 3 µm olfactory-bulb export
(`01_MSI_HDI_processed_data/3um_olfactory_bulb/`). `read_hdi_ion_images` rebuilds each
channel's raster from the export, and `ion_image_rgba` renders it as used for the figure:
linear from 0 to the 99.5th percentile of the non-zero pixels, clipped above, and rotated a
quarter turn anticlockwise into HDImaging's display orientation. The landmarks in
`09_Fig4_HE_exports_and_landmarks/bigwarp_landmarks/` were placed in this orientation.

Each ion image is then normalised to the 99th percentile of its non-zero pixels and resampled
into the H&E frame by bilinear interpolation through the co-registration transform.

- **RGB composites (Fig. 4a,b).** Linear normalisation. The three channels (R, PE 40:6,
  *m/z* 790.5367; G, adenine, *m/z* 134.0465; B, PC 36:1 as [M−CH3]−, *m/z* 772.5833) are
  used directly as the red, green and blue values, on black. Fig. 4a is warped into the
  tissue bounding box of `OLF_Ablated.jpg` with `landmarksCW_OLF.csv`, and Fig. 4b into
  `WILL_HE_MBI_OLF_2_Zoom.jpg` with `landmarksZoom.csv`. `region_outline` maps the footprint
  of the zoom export onto Fig. 4a through both transforms, giving the boxed region.
- **Single-ion overlays (Fig. 4d–f).** Square-root transform in the ion image's own grid
  before normalisation. Pixels below 0.12 of the normalised range are transparent. Above it,
  the values are rescaled to 0–1 and drawn in viridis with opacity rising to 0.85. The
  backdrop is the luminance of the contrast-stretched H&E of Fig. 4c, lightened by a uniform
  45% blend toward white.

The demo reads the 3 µm export (about a minute) and writes Fig. 4a, 4b and 4d–f to
`./fig4_panels/`, and prints the corners of the Fig. 4a box:
```
python he_overlay_render.py cw_msi_data
```

### `he_panel_contrast.py` (Fig. 4c)
```
crop_bottom_fraction(image, frac=0.07) -> image
enhance_he_panel(image_rgb, pct_lo=1, pct_hi=99) -> enhanced_rgb_uint8
```
The bottom 7% of the NDP.view export, which carries a burned-in scale bar, is cropped. Each
RGB channel is then stretched linearly so that its 1st percentile maps to 0 and its 99th
percentile to 255, with no other per-pixel operation. The unprocessed export is
Supplementary Fig. 6f.
```
python he_panel_contrast.py cw_msi_data/09_Fig4_HE_exports_and_landmarks/HE_exports/WILL_HE_MBI_OLF_2_Zoom.jpg
```

### `knife_edge_beam_diameter.py` (Supplementary Fig. 2)
```
fit_knife_edge(position_mm, transmitted_power_w) -> (x0_mm, w_mm, beam_diameter_um, diameter_sigma_um)
```
Fits the knife-edge power-versus-position scan to an error-function edge and returns the
1/e² diameter of the focused CW beam, reported as 10.5 ± 0.1 µm.
```
python knife_edge_beam_diameter.py cw_msi_data/05_beam_profile_knife_edge/knife_edge_measurements_20251219_161447.txt
```

### `line_spread_resolution.py` (Supplementary Fig. 7)
```
fit_psf_resolution(distance_um, intensity) -> (popt, perr, resolution_16_84_um)
```
Fits an intensity profile across a tissue step edge to an error-function edge model (an ideal
step blurred by a Gaussian point-spread function of standard deviation σ) and returns the
16–84% rise distance, 2√2·σ·erf⁻¹(0.68). The ten deposited profiles are
`06_line_spread_function/line_01.csv` to `line_10.csv`. Their mean ± s.d. is the reported
10.3 ± 1.1 µm (n = 10), and `line_fit_summary.csv` lists the value for each line.
```
python line_spread_resolution.py cw_msi_data/06_line_spread_function/line_01.csv
```

### `edge_width_resolution.py` (Fig. 5, photoresist line target)
```
target_edge_widths(image, rows, threshold, n_lines, pixel_um) -> widths (n_lines, 2, len(rows))
width_20_80(profile, pixel_um) -> (width_um, half_crossing_um)
```
Measures the 20–80% width of every edge of the photoresist lines on every raster line, without
averaging, smoothing or model fitting. Each edge is normalised between the background 25–40 µm
outside it (0) and the line 25–45 µm inside it (1), and the 20% and 80% crossings either side of
the 50% crossing are found by linear interpolation between pixels. On the *m/z* 195.0114 image
(5 µm pixels, raster lines 10–99, four lines, threshold 5000) this gives 10.6 ± 2.3 µm (n = 720).
```
python edge_width_resolution.py IMAGE.npz --mz 195.0114 --pixel-um 5
```
`IMAGE.npz` holds `mz` (n,) and `cube` (n, rows, columns) from the HDImaging text export.

### `thermal_model.py` (Fig. 2c,e; Supplementary Fig. 12)
```
solve_steady(d_um=10.0, substrate=GLASS, tissue=TISSUE, power_w=0.115, n_ramp=80) -> {"r_edges_um", "z_edges_um", "n_substrate_layers", "T_C", "tissue_present"}
solve_transient(t_out_s, d_um=10.0, substrate=GLASS, tissue=TISSUE, power_w=0.115, probes_um=((10, 9.9), (20, 9.9), (30, 9.9))) -> {..., "t_s", "probe_T_C"}
isotherm_full_width_um(result, T_C) -> width_um
removed_full_width_um(result) -> width_um
```
Solves the axisymmetric heat equation by the finite-volume method for a tissue section on a
1 mm substrate, heated by a stationary Gaussian beam focused on the substrate surface and
absorbed by Beer–Lambert attenuation in the section and the substrate. Tissue that reaches
225 °C is replaced by air. Heat transfer to the surrounding air is neglected: the top of the
section and the underside of the substrate are insulated, and the boundary 3 mm from the beam
axis is held at 20 °C (earlier versions had a 2 mm layer of air below the substrate). `solve_steady` raises the beam power in 80 steps and applies
the removal rule at each step (Fig. 2c and Supplementary Fig. 12); `solve_transient` follows the
temperature after the beam is switched on at full power (Fig. 2e; the figure used 0.05 µm
radial cells within 12 µm of the axis, `dr=0.05e-6, r_fine=12e-6`). The defaults are the tuned
parameter set of the Methods: the absorption coefficient of the section is 12 % of the FTIR
value (39 cm⁻¹), the one adjusted input; `GLASS` and `CAF2` are the two substrates. For a 10 µm
section on glass it gives a removed region 4.0 µm wide and a 60 °C region 81 µm wide; on
calcium fluoride the peak tissue temperature is 196 °C and no tissue is removed.
```
python thermal_model.py --d-um 10 --substrate glass
```

### `cw_ns_comparison.py` (Fig. 7)
```
tissue_mask(images) -> mask
on_off_means(intensities, mask) -> (on, off)
tissue_associated(on, off, ratio_min=4) -> bool array
match_peaks(mz_a, mz_b, ppm=10) -> [(index_a, index_b), ...]
signal_per_area(on_tissue_mean, area_um2) -> array
```
Compares the continuous-wave 6 µm and ns-pulsed 25 µm images. The tissue mask is built from the
summed, percentile-scaled images of the shared ions (Gaussian smoothing, 0.6 × Otsu threshold,
holes filled, largest region, one-pixel erosion); off tissue is every pixel outside it. Peaks with
an on/off-tissue ratio of at least 4 are tissue-associated, and the two peak lists are matched
within 10 ppm. On the 150 most intense peaks of each acquisition this gives 134 and 122
tissue-associated peaks and 52 matched between them; for the 24 shared annotated ions in Fig. 7c (Supplementary Table 6) the
continuous-wave signal per µm² ablated (36 µm² per pixel; ns-pulsed, 159 µm² per crater) is a
median 5.6 times higher.
```
python cw_ns_comparison.py CW.npz NS.npz --area-a 36 --area-b 159
```
Each npz holds `mz` (n,) and `cube` (n, rows, columns) from the HDImaging text export.

### `organoid_peak_picking.py` (Fig. 6) and `waters_raw_reader.py`
```
organoid_mask(seed_images) -> (organoid, background)
mean_spectra(mz, intensity, pixel, organoid, background, mz_lo, mz_hi, bin_da) -> (axis, organoid_mean, background_mean)
pick_peaks(axis, organoid_mean, background_mean, mz_lo, smooth_bins) -> peak m/z
ion_images(mz, intensity, pixel, peaks, n_pixels, organoid) -> (images, centroid_mz)
raw_to_arrays(path, mz_lo, mz_hi) -> (mz, intensity, pixel)        # waters_raw_reader.py
```
The organoid acquisition was processed from the raw spectra, because the organoids cover too few
pixels for their peaks to rank among the most intense of the whole image in HDImaging. Organoid
pixels are found from the FA 18:1 and adenine images (Otsu threshold); background pixels are those
more than 60 µm from any organoid. Peaks are picked from the mean organoid spectrum (0.001 Da bins
below *m/z* 500, 0.005 Da above; Gaussian smoothing of 3 and 1.5 bins) and kept if at least 1.5 times
the background; ion images sum the intensity within ±0.75 FWHM at a resolving power of 22,000.
This reproduces the 1046 organoid pixels and the *m/z* values in Fig. 6.

`waters_raw_reader.py` reads Waters .raw folders through `MassLynxRaw.dll`, which is Waters software
and is not included; it is installed with ProteoWizard (64-bit, Windows).

### `hdi_txt_to_imzml.py` (`02_MSI_IMZML_data/`)
```
python hdi_txt_to_imzml.py INPUT.txt OUTPUT_STEM --width W --pixel-size P --polarity {positive,negative}
```
Converts a Waters HDImaging (Maldichrom) peak-picked pixel `.txt` export into a centroid,
continuous-mode imzML + `.ibd` pair. The centroided imzML files in the data record were made
this way. HDImaging's own imzML export re-reads the raw file and writes full, uncentroided
profile spectra (tens to 100+ GB), so this script works from the much smaller peak-picked
export instead.

The script performs no centroiding, peak-picking or binning of its own, and applies no
smoothing, filtering, resampling or intensity transform. Peak picking was done upstream in
HDImaging (Methods: 0.02 Da *m/z* window, mass-resolution setting 20,000), and the export
already holds one shared peak list with each pixel's intensity at each of those *m/z* values.
The script writes that peak list and the per-pixel intensities to imzML/ibd unchanged. Its
only computation is each pixel's (x, y) raster position, reconstructed from the acquisition
order.

`--width` is always required. It is cross-checked against the raster width detected from the
stage x column, which resets at the start of each scan line, and a mismatch prints a warning.
Optional flags cover other raster geometries (scan direction, line-scan direction, scan
pattern, scan type). The module docstring describes the `.txt` format, including the two
trailing columns that look like pixel coordinates but are MassLynx bookkeeping. The deposited
files used:

| Dataset | `--width` | `--pixel-size` |
|---|---|---|
| 6 µm hippocampus (CW) | 1265 | 6 |
| 3 µm olfactory bulb (CW) | 1033 | 3 |
| 25 µm hippocampus (ns-pulsed) | 296 | 25 |

all with `--polarity negative`.

## Dependencies

NumPy and SciPy throughout. `he_overlay_render.py` also uses Matplotlib, for colour-map
lookup only. The demos use Pillow to read and write images. `hdi_txt_to_imzml.py` requires
pyimzML. See `requirements.txt`.

## Licence

MIT (see `LICENSE`).

## Citation

Please cite the associated article (see `CITATION.cff`). Software DOI (all versions): https://doi.org/10.5281/zenodo.23013962.
