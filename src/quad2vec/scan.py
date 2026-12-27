"""Extract calibrated outlines from scanned graph paper."""

import math
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt

from .model import Outline, TraceError

PAPER_SIZES_MM = {
    "us-0.2in": 5.08,
    "metric-1mm": 1.0,
    "metric-2mm": 2.0,
    "metric-5mm": 5.0,
}


def grid_threshold(image: npt.NDArray[np.uint8]) -> float:
    return max(120.0, min(245.0, float(np.percentile(image, 90)) - 10))


def rotation_transform(width: int, height: int, angle: float) -> tuple[npt.NDArray[np.float64], tuple[int, int]]:
    matrix = np.asarray(cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1), dtype=np.float64)
    cosine, sine = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = math.ceil(height * sine + width * cosine)
    new_height = math.ceil(height * cosine + width * sine)
    matrix[0, 2] += (new_width - width) / 2
    matrix[1, 2] += (new_height - height) / 2
    return matrix, (new_width, new_height)


def deskew(image: npt.NDArray[np.uint8]) -> tuple[npt.NDArray[np.uint8], float]:
    height, width = image.shape
    ratio = min(1.0, 1600 / max(height, width))
    small = np.asarray(cv2.resize(image, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA), dtype=np.uint8)
    angles: list[float] = []
    for threshold in (min(210, grid_threshold(small)), grid_threshold(small)):
        dark = (small < threshold).astype(np.uint8) * 255
        lines = cv2.HoughLinesP(
            dark, 1, np.pi / 1800, threshold=max(30, round(min(small.shape) * 0.12)),
            minLineLength=max(30, round(min(small.shape) * 0.18)),
            maxLineGap=max(3, round(10 * ratio)),
        )
        angles = []
        if lines is not None:
            for x1, y1, x2, y2 in lines[:, 0]:
                angle = math.degrees(math.atan2(int(y2) - int(y1), int(x2) - int(x1)))
                angle = (angle + 45) % 90 - 45
                angles.append(angle)
        if len(angles) >= 8:
            break
    if len(angles) < 3:
        raise TraceError("could not detect enough straight grid lines to determine skew")
    # Grid directions are periodic over 90 degrees, including at the +/-45 seam.
    direction = np.angle(np.mean(np.exp(4j * np.radians(angles)))) * 180 / (4 * np.pi)
    deviations = (np.array(angles) - direction + 45) % 90 - 45
    angle = float((direction + np.median(deviations) + 45) % 90 - 45)
    # Allow for detection error at the boundary, but never rotate beyond it.
    if abs(angle) > 30.1:
        raise TraceError(f"grid skew {angle:.2f} degrees exceeds the 30 degree auto-rotation limit")
    angle = float(np.clip(angle, -30, 30))
    matrix, size = rotation_transform(width, height, angle)
    return np.asarray(cv2.warpAffine(image, matrix, size, borderValue=255), dtype=np.uint8), angle


def grid_spacing(profile: npt.NDArray[np.int64], expected: float, axis: str) -> float:
    if expected < 4:
        raise TraceError(f"{axis} grid cells are too small at the specified DPI")
    signal = profile.astype(np.float64)
    signal -= np.mean(signal)
    energy = float(np.dot(signal, signal))
    if energy == 0:
        raise TraceError(f"no {axis} grid lines detected")
    low = max(3, math.floor(expected * 0.7))
    high = min(len(signal) // 4, math.ceil(expected * 1.3))
    if high <= low:
        raise TraceError(f"image is too small to calibrate the {axis} grid")
    correlations = np.array([
        np.dot(signal[:-lag], signal[lag:]) / energy * len(signal) / (len(signal) - lag)
        for lag in range(low, high + 1)
    ])
    index = int(np.argmax(correlations))
    if correlations[index] < 0.12 or index == 0 or index == len(correlations) - 1:
        raise TraceError(f"could not reliably measure {axis} grid spacing; check paper type and DPI")
    left, center, right = correlations[index - 1:index + 2]
    denominator = left - 2 * center + right
    correction = 0.5 * (left - right) / denominator if denominator else 0
    return low + index + float(np.clip(correction, -0.5, 0.5))


def grid_locations(profile: npt.NDArray[np.int64], spacing: float) -> list[int]:
    signal = profile.astype(np.float64) - np.median(profile)
    signal = np.maximum(signal, 0)
    positions = np.arange(len(signal))
    phase = complex(np.sum(signal * np.exp(-2j * np.pi * positions / spacing)))
    if abs(phase) < 1:
        raise TraceError("could not determine grid line positions")
    first = (-np.angle(phase) * spacing / (2 * np.pi)) % spacing
    return [round(position) for position in np.arange(first, len(signal), spacing)]


def grid_contrast(profile: npt.NDArray[np.int64], spacing: float) -> float:
    signal = profile.astype(np.float64) - np.mean(profile)
    energy = float(np.dot(signal, signal))
    lag = round(spacing)
    if energy == 0 or lag >= len(signal):
        return 0
    return float(np.dot(signal[:-lag], signal[lag:]) / energy * len(signal) / (len(signal) - lag))


def close_at_boundary(
    mask: npt.NDArray[np.uint8], boundary: npt.NDArray[np.int32],
) -> list[npt.NDArray[np.int32]]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    edge_labels = labels[boundary[:, 1], boundary[:, 0]]
    changes = np.flatnonzero(edge_labels != np.roll(edge_labels, 1))
    runs: dict[int, list[tuple[int, int]]] = {}
    for index, start in enumerate(changes):
        label = int(edge_labels[start])
        if label == 0:
            continue
        end = int(changes[(index + 1) % len(changes)])
        if end <= start:
            end += len(boundary)
        runs.setdefault(label, []).append((int(start), end))
    segments = sorted(segment for label, group in runs.items()
                      if stats[label, cv2.CC_STAT_AREA] >= 20 for segment in group)
    if len(segments) >= 3 and len(segments) % 2:
        # A long extra contact can be a trace grazing the image boundary.
        by_length = sorted(range(len(segments)), key=lambda i: segments[i][1] - segments[i][0])
        longest, second = by_length[-1], by_length[-2]
        if segments[longest][1] - segments[longest][0] >= 2 * (
            segments[second][1] - segments[second][0]
        ):
            segments.pop(longest)
    if len(segments) < 2 or len(segments) % 2:
        return []
    pairings: list[list[tuple[int, int]]] = []
    for offset in (0, 1):
        arcs = [(segments[i][1] - 1, segments[(i + 1) % len(segments)][0])
                for i in range(offset, len(segments) + offset, 2)]
        pairings.append(arcs)
    arcs = min(pairings, key=lambda pairs: sum((end - start) % len(boundary) for start, end in pairs))
    closures: list[npt.NDArray[np.int32]] = []
    for start, end in arcs:
        indices = np.arange(start, start + (end - start) % len(boundary) + 1) % len(boundary)
        pixels = boundary[indices]
        mask[pixels[:, 1], pixels[:, 0]] = 255
        closures.append(pixels)
    return closures


def extract_contour(
    image: npt.NDArray[np.uint8], grid: npt.NDArray[np.bool_], x_spacing: float, y_spacing: float, cell_mm: float,
    valid_area: npt.NDArray[np.uint8],
) -> tuple[npt.NDArray[np.int32], list[npt.NDArray[np.int32]]]:
    dark_pixels = image < 120
    grid_is_dark = (
        grid_contrast(dark_pixels.sum(axis=0), x_spacing) >= 0.12
        or grid_contrast(dark_pixels.sum(axis=1), y_spacing) >= 0.12
    )
    dark = image < (180 if grid_is_dark else 120)
    x_profile = grid.sum(axis=0)
    y_profile = grid.sum(axis=1)
    if grid_contrast(dark.sum(axis=0), x_spacing) >= 0.12:
        for location in grid_locations(x_profile, x_spacing):
            half_width = max(1, round(x_spacing * 0.035))
            dark[:, max(0, location - half_width):location + half_width + 1] = False
    if grid_contrast(dark.sum(axis=1), y_spacing) >= 0.12:
        for location in grid_locations(y_profile, y_spacing):
            half_width = max(1, round(y_spacing * 0.035))
            dark[max(0, location - half_width):location + half_width + 1, :] = False
    pixels_per_mm = (x_spacing + y_spacing) / (2 * cell_mm)
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    print("  Applying noise removal and gap repair (may smooth edges)")
    mask = cv2.morphologyEx(dark.astype(np.uint8) * 255, cv2.MORPH_OPEN, small_kernel)
    boundaries, _ = cv2.findContours(valid_area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    boundary = np.asarray(max(boundaries, key=cv2.contourArea)[:, 0, :], dtype=np.int32)
    for gap_mm in (0.8, 1.5, 2.5, 3.5, 4.2, 5.0):
        kernel_size = max(3, round(pixels_per_mm * gap_mm) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        expanded = np.asarray(cv2.dilate(mask, kernel), dtype=np.uint8)
        expanded[valid_area == 0] = 0
        closed_at_edge = close_at_boundary(expanded, boundary)
        contours, _ = cv2.findContours(expanded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        _, _, width, height = cv2.boundingRect(contour)
        if area < image.size * 0.001 or area < width * height * 0.1:
            continue
        filled = np.zeros_like(expanded)
        cv2.drawContours(filled, [contour], -1, 255, cv2.FILLED)
        if closed_at_edge:
            filled[valid_area == 0] = 255
        restored = cv2.erode(filled, kernel)
        smooth_size = max(3, round(pixels_per_mm * 1.2) | 1)
        smooth_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (smooth_size, smooth_size))
        print(f"  Applying per-scan edge smoothing ({smooth_size / pixels_per_mm:.2f} mm kernel)")
        restored = cv2.morphologyEx(restored, cv2.MORPH_OPEN, smooth_kernel)
        restored[valid_area == 0] = 0
        contours, _ = cv2.findContours(restored, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        _, _, width, height = cv2.boundingRect(contour)
        if cv2.contourArea(contour) < image.size * 0.001 or cv2.contourArea(contour) < width * height * 0.1:
            continue
        if closed_at_edge or np.any(restored[boundary[:, 1].astype(int), boundary[:, 0].astype(int)]):
            print("  Closing outline along the image edge")
        return np.asarray(contour, dtype=np.int32), closed_at_edge
    raise TraceError("no sufficiently large closed outline found; check the scan and grid")


def read_scan(input_file: Path, cell_mm: float, dpi: float, auto_rotate: bool = True) -> Outline:
    print(f"Reading input: {input_file}")
    image = cv2.imread(str(input_file), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise TraceError(f"cannot read image: {input_file}")
    image = np.asarray(image, dtype=np.uint8)
    height, width = image.shape
    if auto_rotate:
        image, angle = deskew(image)
        matrix, size = rotation_transform(width, height, angle)
        valid_area = np.asarray(cv2.warpAffine(
            np.full((height, width), 255, np.uint8), matrix, size,
            flags=cv2.INTER_NEAREST, borderValue=0,
        ), dtype=np.uint8)
        print(f"  Auto-rotation applied: {angle:+.2f} degrees")
    else:
        valid_area = np.full(image.shape, 255, np.uint8)
        print("  Auto-rotation disabled")
    expected = dpi * cell_mm / 25.4
    thresholds = (min(210.0, grid_threshold(image)), grid_threshold(image))
    for threshold in thresholds:
        grid = image < threshold
        try:
            x_spacing = grid_spacing(grid.sum(axis=0), expected, "vertical")
            y_spacing = grid_spacing(grid.sum(axis=1), expected, "horizontal")
            break
        except TraceError:
            if threshold == thresholds[-1]:
                raise
    else:
        raise TraceError("could not calibrate grid spacing")
    if abs(x_spacing - y_spacing) / max(x_spacing, y_spacing) > 0.1:
        raise TraceError("horizontal and vertical grid scales differ by more than 10%")
    contour, closures = extract_contour(image, grid, x_spacing, y_spacing, cell_mm, valid_area)
    contour = cv2.approxPolyDP(contour, 0.1 * (x_spacing + y_spacing) / (2 * cell_mm), True)
    points = contour[:, 0, :].astype(np.float64)
    edge_directions = np.zeros(len(points), dtype=np.complex128)
    ends = np.roll(points, -1, axis=0)
    vectors = ends - points
    lengths = np.linalg.norm(vectors, axis=1)
    for closure in closures:
        corners = np.asarray(cv2.approxPolyDP(closure, 1.1, False)[:, 0, :], dtype=np.float64)
        for start, end in zip(corners[:-1], corners[1:]):
            direction = end - start
            length = math.hypot(float(direction[0]), float(direction[1]))
            if length < 2:
                continue
            direction /= length
            midpoint = (points + ends) / 2 - start
            along = midpoint @ direction
            distance = np.abs(midpoint[:, 0] * direction[1] - midpoint[:, 1] * direction[0])
            parallel = np.abs(vectors @ direction) >= lengths * 0.99
            matches = (distance <= 2.5) & (along >= -2.5) & (along <= length + 2.5) & parallel
            edge_directions[matches] = direction[0] + 1j * direction[1]
    points[:, 0] *= cell_mm / x_spacing
    points[:, 1] *= cell_mm / y_spacing
    edge_directions = edge_directions.real / x_spacing + 1j * edge_directions.imag / y_spacing
    nonzero = np.abs(edge_directions) > 0
    edge_directions[nonzero] /= np.abs(edge_directions[nonzero])
    print(f"  Grid spacing: {x_spacing:.2f} x {y_spacing:.2f} px")
    return Outline(points, edge_directions)
