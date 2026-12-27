"""Convert scanned graph-paper outlines into millimeter SVG silhouettes."""

import argparse
import math
import sys
from pathlib import Path

import cv2

from .model import Outline as Outline
from .model import TraceError as TraceError
from .outline import average_outlines as average_outlines
from .outline import smooth_outline as smooth_outline
from .outline import smooth_with_edges as smooth_with_edges
from .outline import symmetric_outline as symmetric_outline
from .scan import PAPER_SIZES_MM as PAPER_SIZES_MM
from .scan import close_at_boundary as close_at_boundary
from .scan import deskew as deskew
from .scan import extract_contour as extract_contour
from .scan import grid_contrast as grid_contrast
from .scan import grid_locations as grid_locations
from .scan import grid_spacing as grid_spacing
from .scan import grid_threshold as grid_threshold
from .scan import read_scan as read_scan
from .scan import rotation_transform as rotation_transform
from .svg import convert_scan as convert_scan
from .svg import write_svg as write_svg


def positive_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def smoothing_amount(value: str) -> float:
    try:
        number = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number from 0 to 100") from error
    if not math.isfinite(number) or not 0 <= number <= 100:
        raise argparse.ArgumentTypeError("must be a number from 0 to 100")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path, help="input image files")
    parser.add_argument("-o", dest="output", type=Path, default=Path("out/trace.svg"),
                        help="output SVG file (default: out/trace.svg)")
    parser.add_argument("--paper", choices=PAPER_SIZES_MM, default="us-0.2in",
                        help="graph paper cell size (default: us-0.2in)")
    parser.add_argument("--dpi", type=positive_float, default=300,
                        help="approximate scan DPI used to locate the grid (default: 300)")
    parser.add_argument("--smoothing", type=smoothing_amount, default=0,
                        help="outline smoothing from 0 (unchanged) to 100 (strongest); default: 0")
    parser.add_argument("--auto-rotate", choices=("true", "false"), default="true",
                        help="correct grid skew up to 30 degrees (default: true)")
    parser.add_argument("--symmetry", action="append", choices=("mirror-horizontal", "mirror-vertical"),
                        default=[], help="average mirrored sides; repeat for both axes")
    args = parser.parse_args()
    outlines: list[Outline] = []
    for image in args.images:
        try:
            outlines.append(read_scan(image, PAPER_SIZES_MM[args.paper], args.dpi, args.auto_rotate == "true"))
        except (TraceError, OSError, cv2.error) as error:
            print(f"{image}: {error}", file=sys.stderr)
    if len(outlines) != len(args.images):
        print("No SVG written: all input scans must be readable and convertible.", file=sys.stderr)
        return 1
    try:
        if len(outlines) > 1:
            print(f"Aligning and averaging {len(outlines)} outlines")
        outline = average_outlines(outlines)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_svg(outline, args.output, args.smoothing, args.symmetry)
    except (TraceError, OSError, cv2.error) as error:
        print(f"Cannot write combined SVG: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
