"""Align, smooth, and symmetrize extracted outlines."""

import math
from collections.abc import Sequence
from typing import Optional, cast

import cv2
import numpy as np
import numpy.typing as npt

from .model import Outline, TraceError


def smooth_outline(points: npt.NDArray[np.float64], amount: float) -> npt.NDArray[np.float64]:
    if amount == 0:
        return points

    print(f"Applying final outline smoothing (amount: {amount:g}/100)")
    closed = np.vstack((points, points[0]))
    lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    keep = lengths > 0
    starts = closed[:-1][keep]
    lengths = lengths[keep]
    if len(starts) < 3:
        raise TraceError("detected outline has too few distinct points to smooth")
    distances = np.concatenate(([0.0], np.cumsum(lengths)))
    perimeter = float(distances[-1])
    count = max(256, min(4096, math.ceil(perimeter / 0.25)))
    positions = np.linspace(0.0, perimeter, count, endpoint=False)
    vertices = np.vstack((starts, starts[0]))
    samples = np.column_stack([
        np.interp(positions, distances, vertices[:, axis]) for axis in (0, 1)
    ])

    def signed_area(vertices: npt.NDArray[np.float64]) -> float:
        x, y = vertices.T
        return float((np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)

    area = signed_area(samples)
    if abs(area) < 1e-9:
        raise TraceError("detected outline has zero area")

    strength = amount / 100
    frequencies = np.fft.rfftfreq(count, d=1 / count)
    weights = np.exp(-0.5 * (2 * np.pi * frequencies * 0.15 * strength**2) ** 2)
    smoothed = np.fft.irfft(np.fft.rfft(samples, axis=0) * weights[:, None], n=count, axis=0)

    # Blend toward an equal-area circle only at higher strengths.
    angles = np.arange(count) * (2 * np.pi / count) * (1 if area > 0 else -1)
    centered = smoothed - smoothed.mean(axis=0)
    phase = float(np.angle(complex(np.sum(
        (centered[:, 0] + 1j * centered[:, 1]) * np.exp(-1j * angles)
    ))))
    circle = smoothed.mean(axis=0) + math.sqrt(abs(area) / np.pi) * np.column_stack(
        (np.cos(angles + phase), np.sin(angles + phase))
    )
    blend = strength**6
    smoothed = (1 - blend) * smoothed + blend * circle
    result_area = abs(signed_area(smoothed))
    if result_area < 1e-9:
        raise TraceError("smoothed outline has zero area")
    center = np.mean(smoothed, axis=0)
    smoothed = center + (smoothed - center) * math.sqrt(abs(area) / result_area)
    return cv2.approxPolyDP(
        np.asarray(smoothed, dtype=np.float32), 0.1, True
    )[:, 0, :].astype(np.float64)


def average_outlines(outlines: list[Outline]) -> Outline:
    if len(outlines) == 1:
        return outlines[0]

    def perimeter(points: npt.NDArray[np.float64]) -> float:
        return float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())

    count = max(256, min(4096, math.ceil(max(perimeter(outline.points) for outline in outlines) / 0.25)))

    def sample(outline: Outline) -> tuple[npt.NDArray[np.complex128], npt.NDArray[np.complex128]]:
        points = outline.points
        directions = outline.edge_directions
        x, y = points.T
        area = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
        if abs(area) < 1e-9:
            raise TraceError("detected outline has zero area")
        if area < 0:
            points = points[::-1]
            directions = np.roll(directions[::-1], -1)
        closed = np.vstack((points, points[0]))
        lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
        keep = lengths > 0
        starts = closed[:-1][keep]
        directions = directions[keep]
        lengths = lengths[keep]
        if len(starts) < 3:
            raise TraceError("detected outline has too few distinct points to average")
        distances = np.concatenate(([0.0], np.cumsum(lengths)))
        vertices = np.vstack((starts, starts[0]))
        positions = np.linspace(0.0, float(distances[-1]), count, endpoint=False)
        values: npt.NDArray[np.complex128] = np.interp(positions, distances, vertices[:, 0]) + 1j * np.interp(
            positions, distances, vertices[:, 1])
        indices = np.minimum(np.searchsorted(distances, positions, side="right") - 1, len(directions) - 1)
        return values, directions[indices]

    reference, reference_edges = sample(outlines[0])
    center = complex(reference.mean())
    reference -= center
    aligned = [reference]
    aligned_edges = [reference_edges]
    reference_fft = np.fft.fft(reference)
    reference_radius = float(np.sqrt(np.mean(np.abs(reference) ** 2)))
    frequencies = np.fft.fftfreq(count, d=1 / count)
    alignment_weights = np.exp(-0.5 * (frequencies / 8) ** 2)
    for index, outline in enumerate(outlines[1:], start=2):
        candidate, edges = sample(outline)
        candidate -= complex(candidate.mean())
        # Match the overall shape, not individual hand-drawn wobbles.
        correlations = np.fft.ifft(np.conj(reference_fft) * np.fft.fft(candidate) * alignment_weights)
        shift = int(np.argmax(np.abs(correlations)))
        candidate = np.roll(candidate, -shift)
        edges = np.roll(edges, -shift)
        rotation = complex(np.vdot(candidate, reference))
        if abs(rotation) < 1e-9:
            raise TraceError(f"could not align input {index} with the first outline")
        rotation /= abs(rotation)
        candidate *= rotation
        edges *= rotation
        error = float(np.sqrt(np.mean(np.abs(reference - candidate) ** 2)))
        candidate_radius = float(np.sqrt(np.mean(np.abs(candidate) ** 2)))
        if error > 0.5 * max(reference_radius, candidate_radius):
            raise TraceError(
                f"input {index} outline differs too much from the first "
                f"(RMS difference {error:.2f} mm); check the input traces"
            )
        print(f"  Input {index} alignment: {math.degrees(np.angle(rotation)):+.2f} degrees, "
              f"RMS difference {error:.2f} mm")
        aligned.append(candidate)
        aligned_edges.append(edges)

    average = np.mean(aligned, axis=0) + center
    points = np.column_stack((average.real, average.imag))
    directions = np.zeros(count, dtype=np.complex128)
    for edges in aligned_edges:
        missing = np.abs(directions) < 1e-9
        directions[missing] = edges[missing]
    nonzero = np.abs(directions) > 1e-9
    if not np.any(nonzero):
        points = cv2.approxPolyDP(points.astype(np.float32), 0.1, True)[:, 0, :].astype(np.float64)
        directions = np.zeros(len(points), dtype=np.complex128)
    return Outline(points, directions)


def smooth_with_edges(outline: Outline, amount: float) -> npt.NDArray[np.float64]:
    points = outline.points
    directions = outline.edge_directions
    if amount == 0:
        return points
    if not np.any(directions):
        return smooth_outline(points, amount)

    print(f"Applying final outline smoothing (amount: {amount:g}/100)")
    protected = np.abs(directions) > 1e-9
    previous = np.roll(directions, 1)
    changes = protected != np.roll(protected, 1)
    changes |= protected & np.roll(protected, 1) & (np.abs(np.real(directions * previous.conj())) < 0.99)
    starts = np.flatnonzero(changes)
    if len(starts) == 0:
        raise TraceError("cannot separate image-edge closures from the drawn outline")

    sections: list[tuple[bool, npt.NDArray[np.float64]]] = []
    for index, start in enumerate(starts):
        end = starts[(index + 1) % len(starts)]
        if end <= start:
            end += len(points)
        indices = np.arange(int(start), int(end) + 1) % len(points)
        vertices = points[indices].copy()
        if protected[start]:
            vertices = vertices[[0, -1]]
        sections.append((bool(protected[start]), vertices))

    perimeter = float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())
    result: list[npt.NDArray[np.float64]] = []
    for is_edge, vertices in sections:
        if not is_edge:
            lengths = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
            keep = lengths > 1e-9
            if not np.any(keep):
                continue
            distances = np.concatenate(([0.0], np.cumsum(lengths[keep])))
            vertices = np.vstack((vertices[:-1][keep], vertices[-1]))
            count = max(3, min(4096, math.ceil(distances[-1] / 0.25) + 1))
            positions = np.linspace(0.0, float(distances[-1]), count)
            samples = np.column_stack([np.interp(positions, distances, vertices[:, axis]) for axis in (0, 1)])
            baseline = cast(npt.NDArray[np.float64], np.linspace(samples[0], samples[-1], count))
            residual = samples - baseline
            # Odd reflection keeps both endpoints fixed while filtering the open arc.
            extended = np.concatenate((residual, -residual[-2:0:-1]))
            frequencies = np.fft.rfftfreq(len(extended))
            sigma = 0.15 * (amount / 100) ** 2 * perimeter / (distances[-1] / (count - 1))
            weights = np.exp(-0.5 * (2 * np.pi * frequencies * sigma) ** 2)
            vertices = baseline + np.fft.irfft(
                np.fft.rfft(extended, axis=0) * weights[:, None], n=len(extended), axis=0
            )[:count]
            vertices[0], vertices[-1] = samples[0], samples[-1]
        result.extend(vertices[:-1])
    return np.array(result)


def symmetric_outline(points: npt.NDArray[np.float64], symmetries: Sequence[str]) -> npt.NDArray[np.float64]:
    if not symmetries:
        return points

    minimum, maximum = points.min(axis=0), points.max(axis=0)
    extent = maximum - minimum
    if np.any(extent <= 0):
        raise TraceError("detected outline has zero width or height")
    center = (minimum + maximum) / 2
    step = max(0.05, math.ceil(float(max(extent)) / 2040 * 1000) / 1000)
    size = np.ceil(extent / step).astype(int) + 9
    origin = (size - 1) / 2
    vertices = np.rint((points - center) / step + origin).astype(np.int32)
    mask = np.zeros((size[1], size[0]), np.uint8)
    cv2.fillPoly(mask, [vertices], 255)
    inside = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(255 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    distances = inside - outside
    if "mirror-horizontal" in symmetries:
        distances = (distances + distances[:, ::-1]) / 2
    if "mirror-vertical" in symmetries:
        distances = (distances + distances[::-1, :]) / 2
    binary = (distances >= 0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    hierarchy = cast(Optional[npt.NDArray[np.int32]], hierarchy)
    if len(contours) != 1 or hierarchy is None or len(contours[0]) < 3:
        raise TraceError("symmetry produced a disconnected or invalid outline; check the input traces")
    print(f"Applying symmetry: {', '.join(dict.fromkeys(symmetries))} (resolution {step:.3f} mm)")
    return (contours[0][:, 0, :].astype(np.float64) - origin) * step + center
