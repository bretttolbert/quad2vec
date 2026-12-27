"""Write outlines as millimeter SVG silhouettes."""

from collections.abc import Sequence
from pathlib import Path

from .model import Outline, TraceError
from .outline import smooth_with_edges, symmetric_outline
from .scan import read_scan


def write_svg(
    outline: Outline, output_file: Path, smoothing: float = 0, symmetries: Sequence[str] = (),
) -> None:
    points = smooth_with_edges(outline, smoothing)
    if symmetries:
        points = symmetric_outline(points, symmetries)
    points = points - points.min(axis=0)
    width, height = points.max(axis=0)
    if width <= 0 or height <= 0:
        raise TraceError("detected outline has zero width or height")
    path = " ".join(
        ("M" if index == 0 else "L") + f"{x:.3f},{y:.3f}"
        for index, (x, y) in enumerate(points)
    ) + " Z"
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.3f}mm" '
        f'height="{height:.3f}mm" viewBox="0 0 {width:.3f} {height:.3f}">\n'
        f'  <path d="{path}" fill="black"/>\n</svg>\n'
    )
    output_file.write_text(svg, encoding="utf-8")
    print(f"Wrote {output_file}: {width:.2f} x {height:.2f} mm")


def convert_scan(
    input_file: Path, output_file: Path, cell_mm: float, dpi: float,
    smoothing: float = 0, auto_rotate: bool = True,
) -> None:
    write_svg(read_scan(input_file, cell_mm, dpi, auto_rotate), output_file, smoothing)
