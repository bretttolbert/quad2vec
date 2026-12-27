# quad2vec

Convert a scanned outline on quad-ruled grid paper into a single filled SVG outline in
millimeters, suitable for importing into OpenSCAD. The grid is used for scale
and is not part of the output. The largest enclosed outline is used; internal
cutouts and other marks are not preserved.

## Install

Requires Python 3.9 or later and [uv](https://docs.astral.sh/uv/):

```sh
uv venv
source .venv/bin/activate
uv pip install .
```

This installs the `quad2vec` command. The package can also be run with
`python -m quad2vec`.

## Usage

Provide one or more scans and an output SVG path:

```sh
quad2vec scan1.jpg scan2.jpg -o vectors/result.svg
```

Without `-o`, the output is `out/trace.svg` relative to the current working
directory. The output's parent directories are created if needed, and an
existing output file is overwritten. BMP, JPEG, PNG, and TIFF images are
supported.

All input images, including explicitly listed images, are assumed to trace the
same object. Each scan is calibrated separately. The outlines are aligned to the
first scan by translation and rotation without rescaling, then equally averaged
along their perimeters. Optional smoothing is applied to the combined outline.
The script logs every input, its grid correction and edge-smoothing cleanup,
the alignment of each subsequent outline, and any final smoothing. If any scan
fails, no new SVG is written; an existing
output file is left untouched. Alignment and averaging are approximations, so
inspect the result, especially when scans have substantially different outlines.
Strongly mismatched outlines are rejected rather than averaged; check for
incomplete scans or incorrectly detected traces if this happens.

For other paper types and options:

```sh
quad2vec --paper metric-1mm scan.jpg -o trace.svg
quad2vec --paper metric-2mm scans/*.jpg -o vectors/trace.svg
quad2vec --paper metric-5mm --dpi 600 scan.png
quad2vec --smoothing 25 scan.jpg
quad2vec --auto-rotate false scan.jpg
quad2vec --symmetry mirror-horizontal --symmetry mirror-vertical scan.jpg
```

`--paper` accepts `us-0.2in` (default, 5.08 mm cells), `metric-1mm`,
`metric-2mm`, and `metric-5mm`. `--dpi` is an approximate scan resolution used
to find the correct grid spacing; it defaults to 300. The measured horizontal
and vertical grid spacings, not DPI alone, determine the output dimensions.
If the grid cannot be measured reliably, conversion fails instead of assuming
the DPI is exact.

`--smoothing` accepts numbers from 0 to 100. The default, 0, leaves the
existing trace extraction unchanged; this includes its grid removal and gap
repair. Higher values progressively average the outline and round it toward an
equal-area circle at 100 when there are no image-edge closures. Inferred
image-edge closures remain straight: smoothing is applied to the drawn portions
between them, so a cropped outline cannot generally become a circle. For
uncropped outlines, smoothing preserves approximate area, not exact width or
height; for cropped outlines, area may change as well. Smoothing can erase
intentional details. Start with a low value and check the result against the
physical object.

`--symmetry mirror-horizontal` averages the left and right sides around the
outline's horizontal center, producing a left-right mirrored SVG.
`--symmetry mirror-vertical` similarly averages the top and bottom sides.
Repeat the argument to apply both. Symmetry is applied after scan averaging and
optional smoothing, using the outline's bounding-box center as the mirror axis.
It uses a raster resolution of 0.05 mm or coarser for large outlines, so fine
details and dimensions may change. Symmetry can also alter an image-edge
closure, since it averages the closure with the opposite side. The script
reports the resolution and rejects results that cannot be represented as one
filled outline.

`--auto-rotate` accepts `true` (the default) or `false`. When enabled, the
scan is rotated to align its grid with the image axes, by at most 30 degrees.
Scans with detected skew over 30.1 degrees are rejected; the small tolerance
allows for measurement error at the limit. Place the paper approximately
straight in the scanner. Because a square grid looks the same after a 90-degree
rotation, detection cannot determine which edge of the paper is up.
When disabled, the scan is not rotated; grid calibration and extraction require
an already aligned scan and may fail or be inaccurate if it is skewed. With
multiple scans, outline alignment can still rotate individual extracted shapes
to match the first scan, independently of grid auto-rotation.

Use a flat scan with a visible, roughly horizontal/vertical grid and a dark,
closed trace. The tool does not correct perspective distortion. It removes
grid lines and repairs small gaps, which can
smooth details or produce artifacts, especially where a trace follows a dark
grid line. On fine, dark grids, overlapping lines can also prevent conversion.
When a trace reaches the image edge, the tool closes it along the original
scan boundary, preferring the shortest boundary connections. This assumes the
edge is part of the desired shape; it cannot recover anything outside the scan.
Check the SVG outline and its dimensions against the physical object before
using it for a fit.

## Development

Scan extraction, outline processing, and SVG output live in the `scan`,
`outline`, and `svg` modules; `cli` handles command-line arguments.

Install the package in editable mode with development dependencies, then run
strict type checking and the tests:

```sh
uv pip install -e ".[dev]"
pyright --pythonpath "$(which python)"
python -m unittest discover -s tests -v
```

Publishing a GitHub release builds and uploads the package to PyPI. Configure
PyPI trusted publishing for this repository's `publish.yml` workflow and the
GitHub environment named `pypi` before publishing a release.

## License

GPL-3.0-only. See [LICENSE](LICENSE).
