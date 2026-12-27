import contextlib
import io
import math
import re
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import cast
from unittest import mock

import cv2
import numpy as np
import numpy.typing as npt

from quad2vec import scan
from quad2vec import cli as trace


def graph_scan(cell_mm: float, angle: float = 0, grid_value: int = 160) -> tuple[npt.NDArray[np.uint8], float, float]:
    spacing = round(300 * cell_mm / 25.4)
    image = np.full((1000, 1100), 255, np.uint8)
    for x in range(10, image.shape[1], spacing):
        cv2.line(image, (x, 0), (x, image.shape[0] - 1), grid_value, 1)
    for y in range(15, image.shape[0], spacing):
        cv2.line(image, (0, y), (image.shape[1] - 1, y), grid_value, 1)
    points = np.array([[230, 220], [810, 220], [810, 710], [550, 710],
                       [550, 660], [450, 660], [450, 710], [230, 710]])
    cv2.polylines(image, [points], True, 0, 4)
    if angle:
        matrix = cv2.getRotationMatrix2D((550, 500), angle, 1)
        image = np.asarray(cv2.warpAffine(image, matrix, (1100, 1000), borderValue=255), dtype=np.uint8)
    return image, 580 * cell_mm / spacing, 490 * cell_mm / spacing


def outline(points: npt.NDArray[np.float64]) -> trace.Outline:
    return trace.Outline(points, np.zeros(len(points), dtype=complex))


class TraceTests(unittest.TestCase):
    def test_paper_sizes_calibrate_and_create_single_closed_mm_path(self) -> None:
        for paper, cell_mm in trace.PAPER_SIZES_MM.items():
            with self.subTest(paper=paper), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                image, expected_width, expected_height = graph_scan(cell_mm)
                image_file = root / "scan.png"
                output_file = root / "result.svg"
                self.assertTrue(cv2.imwrite(str(image_file), image))
                with contextlib.redirect_stdout(io.StringIO()):
                    trace.convert_scan(image_file, output_file, cell_mm, 300)
                svg = ET.parse(output_file).getroot()
                self.assertTrue(svg.attrib["width"].endswith("mm"))
                self.assertTrue(svg.attrib["height"].endswith("mm"))
                self.assertAlmostEqual(float(svg.attrib["width"][:-2]), expected_width, delta=1)
                self.assertAlmostEqual(float(svg.attrib["height"][:-2]), expected_height, delta=1)
                paths = list(svg)
                self.assertEqual(len(paths), 1)
                self.assertTrue(paths[0].attrib["d"].endswith(" Z"))
                coords = re.findall(r"[ML]([0-9.]+),([0-9.]+)", paths[0].attrib["d"])
                actual = np.zeros((500, 590), np.uint8)
                vertices = np.array([
                    [round(float(x) * 580 / expected_width), round(float(y) * 490 / expected_height)]
                    for x, y in coords
                ], dtype=np.int32)
                cv2.fillPoly(actual, [vertices], 1)
                expected = np.zeros_like(actual)
                cv2.fillPoly(expected, [np.array([[0, 0], [580, 0], [580, 490], [320, 490],
                                                  [320, 440], [220, 440], [220, 490], [0, 490]])], 1)
                intersection = np.count_nonzero(actual & expected)
                union = np.count_nonzero(actual | expected)
                self.assertGreater(intersection / union, 0.97)

    def test_dark_grid_is_removed(self) -> None:
        image, width, height = graph_scan(5.08, grid_value=0)
        with tempfile.TemporaryDirectory() as directory:
            input_file = Path(directory) / "dark.png"
            output_file = Path(directory) / "output.svg"
            cv2.imwrite(str(input_file), image)
            with contextlib.redirect_stdout(io.StringIO()):
                trace.convert_scan(input_file, output_file, 5.08, 300)
            svg = ET.parse(output_file).getroot()
            self.assertAlmostEqual(float(svg.attrib["width"][:-2]), width, delta=1)
            self.assertAlmostEqual(float(svg.attrib["height"][:-2]), height, delta=1)

    def test_light_grid_is_calibrated(self) -> None:
        image, width, height = graph_scan(5.08, grid_value=225)
        with tempfile.TemporaryDirectory() as directory:
            input_file = Path(directory) / "light.png"
            output_file = Path(directory) / "output.svg"
            cv2.imwrite(str(input_file), image)
            with contextlib.redirect_stdout(io.StringIO()):
                trace.convert_scan(input_file, output_file, 5.08, 300)
            svg = ET.parse(output_file).getroot()
            self.assertAlmostEqual(float(svg.attrib["width"][:-2]), width, delta=1)
            self.assertAlmostEqual(float(svg.attrib["height"][:-2]), height, delta=1)

    def test_rotated_scan_is_deskewed(self) -> None:
        for rotation in (1.5, 29.9, -29.9):
            with self.subTest(rotation=rotation), tempfile.TemporaryDirectory() as directory:
                image, width, height = graph_scan(5.08, angle=rotation)
                input_file = Path(directory) / "rotated.png"
                output_file = Path(directory) / "output.svg"
                cv2.imwrite(str(input_file), image)
                with contextlib.redirect_stdout(io.StringIO()):
                    trace.convert_scan(input_file, output_file, 5.08, 300)
                svg = ET.parse(output_file).getroot()
                self.assertAlmostEqual(float(svg.attrib["width"][:-2]), width, delta=1)
                self.assertAlmostEqual(float(svg.attrib["height"][:-2]), height, delta=1)

    def test_cropped_outlines_close_along_image_edges(self) -> None:
        image, _, _ = graph_scan(5.08)
        expected = np.zeros_like(image)
        vertices = np.array([[230, 220], [810, 220], [810, 710], [550, 710],
                             [550, 660], [450, 660], [450, 710], [230, 710]])
        cv2.fillPoly(expected, [vertices], 1)
        cases = {
            "left": (slice(None), slice(400, None), ("left",)),
            "left-no-rotation": (slice(None), slice(400, None), ("left",)),
            "right": (slice(None), slice(None, 650), ("right",)),
            "top": (slice(400, None), slice(None), ("top",)),
            "bottom": (slice(None, 600), slice(None), ("bottom",)),
            "corner": (slice(350, None), slice(350, None), ("left", "top")),
            "opposite-horizontal": (slice(None), slice(300, 700), ("left", "right")),
            "opposite-vertical": (slice(300, 650), slice(None), ("top", "bottom")),
        }
        for name, (rows, columns, edges) in cases.items():
            with self.subTest(case=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                input_file = root / "cropped.png"
                output_file = root / "outline.svg"
                cv2.imwrite(str(input_file), image[rows, columns])
                log = io.StringIO()
                with contextlib.redirect_stdout(log):
                    trace.convert_scan(input_file, output_file, 5.08, 300,
                                       auto_rotate=name != "left-no-rotation")
                self.assertIn("Closing outline along the image edge", log.getvalue())
                svg = ET.parse(output_file).getroot()
                self.assertTrue(svg[0].attrib["d"].endswith(" Z"))
                coords = np.array(re.findall(r"[ML]([0-9.]+),([0-9.]+)", svg[0].attrib["d"]), dtype=float)
                width, height = (float(svg.attrib[key][:-2]) for key in ("width", "height"))
                for edge in edges:
                    axis = 0 if edge in ("left", "right") else 1
                    value = 0 if edge in ("left", "top") else (width, height)[axis]
                    edge_points = coords[np.isclose(coords[:, axis], value, atol=0.01)]
                    self.assertGreater(len(edge_points), 1)
                    self.assertGreater(np.ptp(edge_points[:, 1 - axis]), 5)

                crop = expected[rows, columns]
                y, x = np.nonzero(crop)
                reference = crop[y.min():y.max() + 1, x.min():x.max() + 1]
                actual = np.zeros((reference.shape[0] + 10, reference.shape[1] + 10), np.uint8)
                pixels = np.rint(coords * (60 / 5.08)).astype(np.int32)
                cv2.fillPoly(actual, [pixels], 1)
                reference_padded = np.zeros_like(actual)
                reference_padded[:reference.shape[0], :reference.shape[1]] = reference
                intersection = np.count_nonzero(actual & reference_padded)
                union = np.count_nonzero(actual | reference_padded)
                self.assertGreater(intersection / union, 0.96)

    def test_rotated_crop_closes_at_original_image_boundary(self) -> None:
        image, _, _ = graph_scan(5.08, angle=1.5)
        image = image[:, 400:]
        _, angle = trace.deskew(image)
        matrix, _ = trace.rotation_transform(image.shape[1], image.shape[0], angle)
        line_start = matrix @ np.array([0, 0, 1])
        line_end = matrix @ np.array([0, image.shape[0] - 1, 1])
        direction = line_end - line_start
        with tempfile.TemporaryDirectory() as directory:
            input_file = Path(directory) / "rotated-crop.png"
            cv2.imwrite(str(input_file), image)
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                points = trace.read_scan(input_file, 5.08, 300).points
        self.assertIn("Closing outline along the image edge", log.getvalue())
        offsets = points * (60 / 5.08) - line_start
        distances = np.abs(direction[0] * offsets[:, 1] - direction[1] * offsets[:, 0]) / np.linalg.norm(direction)
        boundary_points = points[distances < 0.9]
        self.assertGreaterEqual(len(boundary_points), 2)
        self.assertGreater(np.ptp(boundary_points[:, 1]), 20)

    def test_smoothing_preserves_image_edge_closures(self) -> None:
        image, _, _ = graph_scan(5.08)
        cases = {
            "left": (slice(None), slice(400, None), ("left",)),
            "top": (slice(400, None), slice(None), ("top",)),
            "corner": (slice(350, None), slice(350, None), ("left", "top")),
            "opposite": (slice(None), slice(300, 700), ("left", "right")),
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, (rows, columns, edges) in cases.items():
                with self.subTest(case=name):
                    input_file = Path(directory) / f"{name}.png"
                    cv2.imwrite(str(input_file), image[rows, columns])
                    with contextlib.redirect_stdout(io.StringIO()):
                        scan = trace.read_scan(input_file, 5.08, 300, auto_rotate=False)
                        self.assertIs(trace.smooth_with_edges(scan, 0), scan.points)
                        points = trace.smooth_with_edges(scan, 100)
                    for edge in edges:
                        axis = 0 if edge in ("left", "right") else 1
                        extreme = points[:, axis].min() if edge in ("left", "top") else points[:, axis].max()
                        on_edge = points[np.isclose(points[:, axis], extreme, atol=0.01)]
                        self.assertGreaterEqual(len(on_edge), 2)
                        self.assertGreater(np.ptp(on_edge[:, 1 - axis]), 10)

    def test_smoothing_preserves_rotated_image_edge(self) -> None:
        image, _, _ = graph_scan(5.08, angle=1.5)
        image = image[:, 400:]
        _, angle = trace.deskew(image)
        matrix, _ = trace.rotation_transform(image.shape[1], image.shape[0], angle)
        direction = matrix[:, 1]
        with tempfile.TemporaryDirectory() as directory:
            input_file = Path(directory) / "rotated.png"
            cv2.imwrite(str(input_file), image)
            with contextlib.redirect_stdout(io.StringIO()):
                scan = trace.read_scan(input_file, 5.08, 300)
                points = trace.smooth_with_edges(scan, 100)
        vectors = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(vectors, axis=1)
        edge = vectors[np.argmax(lengths)]
        self.assertGreater(np.max(lengths), 30)
        projection = float(edge[0] * direction[0] + edge[1] * direction[1])
        self.assertAlmostEqual(abs(projection) / math.hypot(float(edge[0]), float(edge[1])), 1, delta=0.001)

    def test_smoothing_still_smooths_drawn_portions_of_cropped_outline(self) -> None:
        x = np.linspace(100, 0, 401)
        points = np.vstack(([[0, 0], [100, 0]], np.column_stack((x, 50 + 2 * np.cos(x * np.pi / 4)))))
        directions = np.zeros(len(points), dtype=complex)
        directions[0] = 1
        with contextlib.redirect_stdout(io.StringIO()):
            result = trace.smooth_with_edges(trace.Outline(points, directions), 25)
        bottom = result[result[:, 1] > 45]
        self.assertGreater(len(bottom), 100)
        self.assertLess(np.sum(np.abs(np.diff(bottom[:, 1]))), np.sum(np.abs(np.diff(points[2:, 1]))) * 0.6)
        self.assertTrue(np.allclose(result[:2], points[:2]))

    def test_averaging_retains_reversed_and_rotated_edge_metadata(self) -> None:
        points = np.array([[0, 0], [90, 0], [100, 30], [80, 60], [0, 60]], dtype=float)
        directions = np.array([1, 0, 0, 0, 1j], dtype=complex)
        theta = np.radians(12)
        rotation = np.exp(1j * theta)
        complex_points = points[:, 0] + 1j * points[:, 1]
        rotated = complex_points * rotation + 100 + 50j
        other_points = np.column_stack((rotated.real, rotated.imag))[::-1]
        other_directions = np.roll((directions * rotation)[::-1], -1)
        with contextlib.redirect_stdout(io.StringIO()):
            combined = trace.average_outlines([
                trace.Outline(points, directions), trace.Outline(other_points, other_directions)
            ])
            result = trace.smooth_with_edges(combined, 100)
        vectors = np.roll(result, -1, axis=0) - result
        edge = vectors[np.argmax(np.linalg.norm(vectors, axis=1))]
        self.assertGreater(abs(edge[0]), 85)
        self.assertLess(abs(edge[1]), 0.3)
        edge = vectors[np.argmax(np.abs(vectors[:, 1]))]
        self.assertGreater(abs(edge[1]), 55)
        self.assertLess(abs(edge[0]), 0.3)

    def test_edge_closure_ignores_long_tangential_contact(self) -> None:
        mask = np.zeros((200, 300), dtype=np.uint8)
        vertices = np.array([[20, 0], [0, 40], [0, 120], [30, 150],
                             [250, 150], [280, 100], [280, 0]], dtype=np.int32)
        cv2.polylines(mask, [vertices], False, 255, 5)
        contours, _ = cv2.findContours(np.full_like(mask, 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        self.assertTrue(trace.close_at_boundary(mask, np.asarray(contours[0][:, 0, :], dtype=np.int32)))
        self.assertTrue(np.all(mask[0, 25:275]))

    def test_auto_rotation_aligns_grid_up_to_30_degrees(self) -> None:
        for rotation in (0.5, -0.5, 15, -15, 29.9, -29.9, 30, -30):
            with self.subTest(rotation=rotation):
                image, _, _ = graph_scan(5.08, angle=rotation)
                aligned, correction = trace.deskew(image)
                self.assertLessEqual(abs(correction), 30)
                self.assertAlmostEqual(correction, -rotation, delta=0.15)
                _, residual = trace.deskew(aligned)
                self.assertAlmostEqual(residual, 0, delta=0.15)

    def test_auto_rotation_rejects_excessive_skew(self) -> None:
        for rotation in (31, -31, 44, -44):
            with self.subTest(rotation=rotation):
                image, _, _ = graph_scan(5.08, angle=rotation)
                with self.assertRaisesRegex(trace.TraceError, "exceeds the 30 degree"):
                    trace.deskew(image)

    def test_auto_rotate_cli(self) -> None:
        image, width, height = graph_scan(5.08)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_file = root / "scan.png"
            cv2.imwrite(str(input_file), image)
            for name, options in (("default", []), ("true", ["--auto-rotate", "true"])):
                output_file = root / f"{name}.svg"
                arguments = ["trace", "-o", str(output_file), *options, str(input_file)]
                with mock.patch.object(sys, "argv", arguments), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(trace.main(), 0)
            self.assertEqual((root / "default.svg").read_text(),
                             (root / "true.svg").read_text())

            arguments = ["trace", "-o", str(root / "false.svg"),
                         "--auto-rotate", "false", str(input_file)]
            output = io.StringIO()
            with (mock.patch.object(sys, "argv", arguments),
                  mock.patch.object(scan, "deskew", side_effect=AssertionError("unexpected rotation")),
                  contextlib.redirect_stdout(output)):
                self.assertEqual(trace.main(), 0)
            self.assertIn("Auto-rotation disabled", output.getvalue())
            svg = ET.parse(root / "false.svg").getroot()
            self.assertAlmostEqual(float(svg.attrib["width"][:-2]), width, delta=1)
            self.assertAlmostEqual(float(svg.attrib["height"][:-2]), height, delta=1)

    def test_invalid_auto_rotate_is_rejected_by_cli(self) -> None:
        with mock.patch.object(sys, "argv", ["trace", "--auto-rotate", "yes"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                trace.main()
            self.assertEqual(result.exception.code, 2)

    def test_rejects_image_without_grid(self) -> None:
        image = np.full((400, 400), 255, np.uint8)
        cv2.rectangle(image, (80, 80), (320, 320), 0, 4)
        with tempfile.TemporaryDirectory() as directory:
            input_file = Path(directory) / "blank.png"
            output_file = Path(directory) / "output.svg"
            cv2.imwrite(str(input_file), image)
            with self.assertRaises(trace.TraceError):
                trace.convert_scan(input_file, output_file, 5.08, 300)
            self.assertFalse(output_file.exists())

    def test_rejects_grid_without_outline(self) -> None:
        image = np.full((1000, 1100), 255, np.uint8)
        for x in range(10, image.shape[1], 60):
            cv2.line(image, (x, 0), (x, image.shape[0] - 1), 160, 1)
        for y in range(15, image.shape[0], 60):
            cv2.line(image, (0, y), (image.shape[1] - 1, y), 160, 1)
        with tempfile.TemporaryDirectory() as directory:
            input_file = Path(directory) / "grid.png"
            output_file = Path(directory) / "output.svg"
            cv2.imwrite(str(input_file), image)
            with self.assertRaises(trace.TraceError):
                trace.convert_scan(input_file, output_file, 5.08, 300)
            self.assertFalse(output_file.exists())

    def test_rejects_bad_dpi(self) -> None:
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value), self.assertRaises(trace.argparse.ArgumentTypeError):
                trace.positive_float(value)

    def test_smoothing_removes_high_frequency_wobble(self) -> None:
        angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        radii = 30 + 4 * np.cos(3 * angles) + 2 * np.cos(24 * angles)
        points = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
        self.assertIs(trace.smooth_outline(points, 0), points)
        smoothed = trace.smooth_outline(points, 25)

        def radial_harmonic(vertices: npt.NDArray[np.float64], harmonic: int) -> float:
            vertex_angles = np.mod(np.arctan2(vertices[:, 1], vertices[:, 0]), 2 * np.pi)
            order = np.argsort(vertex_angles)
            values = cast(npt.NDArray[np.float64], np.interp(
                angles, vertex_angles[order], np.linalg.norm(vertices, axis=1)[order],
                period=2 * np.pi,
            ))
            return float(abs(np.mean(values * np.exp(-1j * harmonic * angles))) * 2)

        self.assertLess(radial_harmonic(smoothed, 24), 1)
        self.assertGreater(radial_harmonic(smoothed, 3), 3)

    def test_smoothing_cli_zero_and_circle(self) -> None:
        image, _, _ = graph_scan(5.08)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_file = root / "scan.png"
            cv2.imwrite(str(input_file), image)
            for name, options in (("default", []), ("zero", ["--smoothing", "0"]),
                                  ("circle", ["--smoothing", "100"])):
                output_file = root / f"{name}.svg"
                arguments = ["trace", "-o", str(output_file), *options, str(input_file)]
                with mock.patch.object(sys, "argv", arguments), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(trace.main(), 0)
            default_svg = (root / "default.svg").read_text()
            self.assertEqual(default_svg, (root / "zero.svg").read_text())
            svg = ET.parse(root / "circle.svg").getroot()
            width = float(svg.attrib["width"][:-2])
            height = float(svg.attrib["height"][:-2])
            self.assertAlmostEqual(width, height, delta=0.1)
            coords = np.array(re.findall(r"[ML]([0-9.]+),([0-9.]+)", svg[0].attrib["d"]), dtype=float)
            distances = np.linalg.norm(coords - [width / 2, height / 2], axis=1)
            self.assertLess(np.ptp(distances), 0.1)

    def test_maximum_smoothing_rounds_elongated_outline_in_either_direction(self) -> None:
        rectangle = np.array([[0, 0], [120, 0], [120, 20], [0, 20]], dtype=float)
        for points in (rectangle, rectangle[::-1]):
            with self.subTest(clockwise=points[0, 1] == 0):
                result = trace.smooth_outline(points, 100)
                self.assertAlmostEqual(np.ptp(result[:, 0]), np.ptp(result[:, 1]), delta=0.1)
                area = cv2.contourArea(result.astype(np.float32))
                self.assertAlmostEqual(area, 2400, delta=15)

    def test_invalid_smoothing_is_rejected_by_cli(self) -> None:
        for value in ("-1", "101", "nan", "inf", "bad"):
            with self.subTest(value=value), mock.patch.object(sys, "argv", ["trace", "--smoothing", value]):
                errors = io.StringIO()
                with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as result:
                    trace.main()
                self.assertEqual(result.exception.code, 2)
                self.assertIn("must be a number from 0 to 100", errors.getvalue())

    def test_input_files_are_required(self) -> None:
        with mock.patch.object(sys, "argv", ["trace"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                trace.main()
        self.assertEqual(result.exception.code, 2)

    def test_default_output_is_relative_to_working_directory(self) -> None:
        rectangle = outline(np.array([[0, 0], [40, 0], [40, 20], [0, 20]], dtype=float))
        with (mock.patch.object(sys, "argv", ["quad2vec", "scan.png"]),
              mock.patch.object(trace, "read_scan", return_value=rectangle),
              mock.patch.object(Path, "mkdir"),
              mock.patch.object(trace, "write_svg") as write_svg):
            self.assertEqual(trace.main(), 0)
        self.assertEqual(write_svg.call_args.args[1], Path("out/trace.svg"))

    def test_old_directory_options_are_rejected(self) -> None:
        for option in ("--input-dir", "--output-dir"):
            with self.subTest(option=option), mock.patch.object(sys, "argv", ["trace", option, "dir", "scan.png"]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                    trace.main()
                self.assertEqual(result.exception.code, 2)

    def test_averages_aligned_outlines_without_rescaling(self) -> None:
        rectangle = np.array([[0, 0], [40, 0], [40, 20], [0, 20]], dtype=float)
        theta = np.radians(38)
        matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        large = np.asarray((rectangle * 1.5 @ matrix.T + [100, 70])[::-1], dtype=np.float64)
        medium = np.asarray(np.roll(rectangle * 1.25 + [20, 40], 2, axis=0), dtype=np.float64)
        with contextlib.redirect_stdout(io.StringIO()):
            result = trace.average_outlines([outline(rectangle), outline(large), outline(medium)]).points
        self.assertAlmostEqual(np.ptp(result[:, 0]), 50, delta=0.15)
        self.assertAlmostEqual(np.ptp(result[:, 1]), 25, delta=0.15)

    def test_incompatible_outlines_do_not_overwrite_output(self) -> None:
        rectangle = np.array([[0, 0], [160, 0], [160, 90], [0, 90]], dtype=float)
        fragment = np.array([[0, 0], [10, 0], [10, 35], [0, 35]], dtype=float)
        with tempfile.TemporaryDirectory() as directory:
            output_file = Path(directory) / "trace.svg"
            output_file.write_text("existing output", encoding="utf-8")
            arguments = ["trace", "-o", str(output_file), "one.png", "two.png"]
            errors = io.StringIO()
            with (mock.patch.object(sys, "argv", arguments),
                  mock.patch.object(trace, "read_scan", side_effect=[outline(fragment), outline(rectangle)]),
                  contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors)):
                self.assertEqual(trace.main(), 1)
            self.assertIn("outline differs too much", errors.getvalue())
            self.assertEqual(output_file.read_text(encoding="utf-8"), "existing output")

    def test_bottom_example_aligns_full_outlines(self) -> None:
        input_dir = Path(__file__).resolve().parents[1] / "examples" / "example-input" / "input-letratag-bottom"
        with tempfile.TemporaryDirectory() as directory:
            arguments = ["trace", "-o", str(Path(directory) / "trace.svg"),
                         *(str(path) for path in sorted(input_dir.glob("*.jpg")))]
            output = io.StringIO()
            with mock.patch.object(sys, "argv", arguments), contextlib.redirect_stdout(output):
                self.assertEqual(trace.main(), 0)
            log = output.getvalue()
            self.assertEqual(log.count("Closing outline along the image edge"), 2)
            alignment = re.search(r"Input 2 alignment: ([+-]?[0-9.]+) degrees, RMS difference ([0-9.]+) mm", log)
            self.assertIsNotNone(alignment)
            if alignment is None:
                self.fail("alignment was not logged")
            self.assertLess(abs(float(alignment.group(1))), 5)
            self.assertLess(float(alignment.group(2)), 5)
            svg = ET.parse(Path(directory) / "trace.svg").getroot()
            width, height = (float(svg.attrib[key][:-2]) for key in ("width", "height"))
            self.assertGreater(width, 170)
            self.assertLess(width, 180)
            self.assertGreater(height, 90)
            self.assertLess(height, 100)
            coords = np.array(re.findall(r"[ML]([0-9.]+),([0-9.]+)", svg[0].attrib["d"]), dtype=float)
            self.assertGreater(np.ptp(coords[coords[:, 1] < 1, 0]), width * 0.8)

    def test_bottom_example_smoothing_keeps_averaged_closure_straight(self) -> None:
        input_dir = Path(__file__).resolve().parents[1] / "examples" / "example-input" / "input-letratag-bottom"
        with tempfile.TemporaryDirectory() as directory:
            arguments = ["trace", "-o", str(Path(directory) / "trace.svg"), "--smoothing", "100",
                         *(str(path) for path in sorted(input_dir.glob("*.jpg")))]
            with mock.patch.object(sys, "argv", arguments), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(trace.main(), 0)
            svg = ET.parse(Path(directory) / "trace.svg").getroot()
            points = np.array(re.findall(r"[ML]([0-9.]+),([0-9.]+)", svg[0].attrib["d"]), dtype=float)
            vectors = np.roll(points, -1, axis=0) - points
            edge = vectors[np.argmax(np.linalg.norm(vectors, axis=1))]
            self.assertGreater(abs(edge[0]), 150)
            self.assertLess(abs(edge[1]), 2)

    def test_averaging_reduces_opposing_trace_wobble(self) -> None:
        angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        base_radius = 30 + 4 * np.cos(3 * angles)
        outlines: list[npt.NDArray[np.float64]] = []
        for wobble in (2, -2):
            radii = base_radius + wobble * np.cos(24 * angles)
            outlines.append(np.column_stack((radii * np.cos(angles), radii * np.sin(angles))))
        with contextlib.redirect_stdout(io.StringIO()):
            result = trace.average_outlines([outline(points) for points in outlines]).points
        center = result.mean(axis=0)
        result_angles = np.mod(np.arctan2(result[:, 1] - center[1], result[:, 0] - center[0]), 2 * np.pi)
        order = np.argsort(result_angles)
        radii = cast(npt.NDArray[np.float64], np.interp(
            angles, result_angles[order], np.linalg.norm(result - center, axis=1)[order], period=2 * np.pi
        ))
        wobble = float(abs(np.mean(radii * np.exp(-24j * angles))) * 2)
        self.assertLess(wobble, 0.5)

    def test_multiple_scans_produce_one_svg_and_log_each_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_dir = root / "input"
            input_dir.mkdir()
            for name, angle in (("first.png", 1.5), ("second.png", -1.5)):
                image, width, height = graph_scan(5.08, angle=angle)
                cv2.imwrite(str(input_dir / name), image)
            output_dir = root / "output"
            arguments = ["trace", "-o", str(output_dir / "trace.svg"),
                         str(input_dir / "first.png"), str(input_dir / "second.png")]
            output = io.StringIO()
            with mock.patch.object(sys, "argv", arguments), contextlib.redirect_stdout(output):
                self.assertEqual(trace.main(), 0)
            self.assertEqual([path.name for path in output_dir.iterdir()], ["trace.svg"])
            log = output.getvalue()
            self.assertIn(str(input_dir / "first.png"), log)
            self.assertIn(str(input_dir / "second.png"), log)
            self.assertEqual(log.count("Auto-rotation applied:"), 2)
            for name in ("first.png", "second.png"):
                scan_log = log.split(f"Reading input: {input_dir / name}", 1)[1]
                scan_log = scan_log.split("Reading input:", 1)[0].split("Aligning and averaging", 1)[0]
                self.assertIn("Applying noise removal and gap repair (may smooth edges)", scan_log)
                self.assertIn("Applying per-scan edge smoothing", scan_log)
            self.assertNotIn("Applying final outline smoothing", log)
            self.assertIn("Aligning and averaging 2 outlines", log)
            svg = ET.parse(output_dir / "trace.svg").getroot()
            self.assertAlmostEqual(float(svg.attrib["width"][:-2]), width, delta=1)
            self.assertAlmostEqual(float(svg.attrib["height"][:-2]), height, delta=1)

    def test_final_smoothing_is_logged_after_averaging(self) -> None:
        rectangle = np.array([[0, 0], [40, 0], [40, 20], [0, 20]], dtype=float)
        with tempfile.TemporaryDirectory() as directory:
            arguments = ["trace", "-o", str(Path(directory) / "trace.svg"),
                         "--smoothing", "25", "one.png", "two.png"]
            output = io.StringIO()
            with (mock.patch.object(sys, "argv", arguments),
                  mock.patch.object(trace, "read_scan", side_effect=[outline(rectangle), outline(rectangle)]),
                  contextlib.redirect_stdout(output)):
                self.assertEqual(trace.main(), 0)
            log = output.getvalue()
            self.assertEqual(log.count("Applying final outline smoothing (amount: 25/100)"), 1)
            self.assertLess(log.index("Aligning and averaging"), log.index("Applying final outline smoothing"))
            self.assertLess(log.index("Applying final outline smoothing"), log.index("Wrote"))

    def test_symmetry_averages_both_sides(self) -> None:
        points = np.array([[-10, -10], [10, -10], [10, -3], [8, -3], [8, 3], [10, 3],
                           [10, 10], [-10, 10], [-10, 3], [-6, 3], [-6, -3], [-10, -3]], dtype=float)
        for mode, outline, axis in (("mirror-horizontal", points, 0),
                                    ("mirror-vertical", points[:, ::-1], 1)):
            with self.subTest(mode=mode), contextlib.redirect_stdout(io.StringIO()):
                result = trace.symmetric_outline(outline, [mode])
                middle = result[np.isclose(result[:, 1 - axis], 0), axis]
                self.assertAlmostEqual(middle.min(), -7, delta=0.1)
                self.assertAlmostEqual(middle.max(), 7, delta=0.1)

    def test_symmetry_cli_produces_mirrored_svg_with_smoothing(self) -> None:
        points = np.array([[0, 0], [30, 0], [32, 8], [28, 16], [25, 30],
                           [3, 28], [0, 15], [2, 8]], dtype=float)
        for modes in (["mirror-horizontal"], ["mirror-vertical"], ["mirror-horizontal", "mirror-vertical"]):
            with self.subTest(modes=modes), tempfile.TemporaryDirectory() as directory:
                options = [item for mode in modes for item in ("--symmetry", mode)]
                arguments = ["trace", "-o", str(Path(directory) / "trace.svg"),
                             "--smoothing", "25", *options, "scan.png"]
                output = io.StringIO()
                with (mock.patch.object(sys, "argv", arguments),
                      mock.patch.object(trace, "read_scan", return_value=outline(points)),
                      contextlib.redirect_stdout(output)):
                    self.assertEqual(trace.main(), 0)
                self.assertLess(output.getvalue().index("Applying final outline smoothing"),
                                output.getvalue().index("Applying symmetry"))
                svg = ET.parse(Path(directory) / "trace.svg").getroot()
                width = round(float(svg.attrib["width"][:-2]) * 1000)
                height = round(float(svg.attrib["height"][:-2]) * 1000)
                coords = {(round(float(x) * 1000), round(float(y) * 1000))
                          for x, y in re.findall(r"[ML]([0-9.]+),([0-9.]+)", svg[0].attrib["d"])}
                self.assertGreater(len(coords), 3)
                if "mirror-horizontal" in modes:
                    self.assertEqual(coords, {(width - x, y) for x, y in coords})
                if "mirror-vertical" in modes:
                    self.assertEqual(coords, {(x, height - y) for x, y in coords})

    def test_smoothing_cropped_scan_with_symmetry(self) -> None:
        image, _, _ = graph_scan(5.08)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_file = root / "cropped.png"
            cv2.imwrite(str(input_file), image[400:, :])
            arguments = ["trace", "-o", str(root / "trace.svg"), "--smoothing", "60",
                         "--symmetry", "mirror-horizontal", str(input_file)]
            with mock.patch.object(sys, "argv", arguments), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(trace.main(), 0)
            svg = ET.parse(root / "trace.svg").getroot()
            width = round(float(svg.attrib["width"][:-2]) * 1000)
            coords = {(round(float(x) * 1000), round(float(y) * 1000))
                      for x, y in re.findall(r"[ML]([0-9.]+),([0-9.]+)", svg[0].attrib["d"])}
            self.assertEqual(coords, {(width - x, y) for x, y in coords})
            edge_x = [x for x, y in coords if y == 0]
            self.assertGreater(max(edge_x) - min(edge_x), width * 0.8)

    def test_invalid_symmetry_is_rejected_by_cli(self) -> None:
        with mock.patch.object(sys, "argv", ["trace", "--symmetry", "diagonal"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as result:
                trace.main()
            self.assertEqual(result.exception.code, 2)

    def test_bad_image_prevents_incomplete_average(self) -> None:
        image, _, _ = graph_scan(5.08)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_dir = root / "input"
            input_dir.mkdir()
            cv2.imwrite(str(input_dir / "good.png"), image)
            (input_dir / "bad.jpg").write_text("not an image", encoding="utf-8")
            output_dir = root / "output"
            output_dir.mkdir()
            existing = output_dir / "trace.svg"
            existing.write_text("existing output", encoding="utf-8")
            arguments = ["trace", "-o", str(existing),
                         str(input_dir / "good.png"), str(input_dir / "bad.jpg")]
            errors = io.StringIO()
            with mock.patch.object(sys, "argv", arguments):
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(errors):
                    self.assertEqual(trace.main(), 1)
            self.assertIn("No SVG written", errors.getvalue())
            self.assertEqual(existing.read_text(encoding="utf-8"), "existing output")


if __name__ == "__main__":
    unittest.main()
