"""Deterministic, dependency-free synthetic image fixtures for Phase 4A.1."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path


WIDTH, HEIGHT = 800, 600

# Compact 5x7 uppercase glyphs keep fixture generation stdlib-only.
FONT = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01111", "10000", "10000", "10000", "10000", "10000", "01111"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01111", "10000", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "10101", "01010"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "10000", "11110", "00001", "00001", "11110"),
    "6": ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00110", "00110"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    " ": ("00000",) * 7,
}


class Canvas:
    def __init__(self, width: int = WIDTH, height: int = HEIGHT, color=(255, 255, 255)):
        self.width, self.height = width, height
        self.pixels = bytearray(bytes(color) * width * height)

    def pixel(self, x: int, y: int, color):
        if 0 <= x < self.width and 0 <= y < self.height:
            offset = (y * self.width + x) * 3
            self.pixels[offset:offset + 3] = bytes(color)

    def rect(self, x0, y0, x1, y1, color):
        for y in range(max(0, y0), min(self.height, y1)):
            start = (y * self.width + max(0, x0)) * 3
            end = (y * self.width + min(self.width, x1)) * 3
            self.pixels[start:end] = bytes(color) * max(0, min(self.width, x1) - max(0, x0))

    def line(self, x0, y0, x1, y1, color, width=1):
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        error = dx - dy
        while True:
            self.rect(x0 - width // 2, y0 - width // 2,
                      x0 + (width + 1) // 2, y0 + (width + 1) // 2, color)
            if x0 == x1 and y0 == y1:
                break
            twice = 2 * error
            if twice > -dy:
                error -= dy
                x0 += sx
            if twice < dx:
                error += dx
                y0 += sy

    def text(self, x, y, value, color=(20, 28, 40), scale=2):
        cursor = x
        for character in value.upper():
            glyph = FONT.get(character, FONT[" "])
            for row, bits in enumerate(glyph):
                for col, bit in enumerate(bits):
                    if bit == "1":
                        self.rect(cursor + col * scale, y + row * scale,
                                  cursor + (col + 1) * scale, y + (row + 1) * scale, color)
            cursor += 6 * scale

    def circle(self, cx, cy, radius, color):
        for y in range(cy - radius, cy + radius + 1):
            for x in range(cx - radius, cx + radius + 1):
                if (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2:
                    self.pixel(x, y, color)

    def triangle(self, points, color):
        (x1, y1), (x2, y2), (x3, y3) = points
        for y in range(min(y1, y2, y3), max(y1, y2, y3) + 1):
            intersections = []
            for (ax, ay), (bx, by) in (((x1, y1), (x2, y2)), ((x2, y2), (x3, y3)), ((x3, y3), (x1, y1))):
                if ay != by and min(ay, by) <= y < max(ay, by):
                    intersections.append(round(ax + (y - ay) * (bx - ax) / (by - ay)))
            if len(intersections) >= 2:
                for x in range(min(intersections), max(intersections) + 1):
                    self.pixel(x, y, color)

    def png(self) -> bytes:
        rows = b"".join(b"\x00" + self.pixels[y * self.width * 3:(y + 1) * self.width * 3]
                        for y in range(self.height))
        def chunk(kind, data):
            body = kind + data
            return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xffffffff)
        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b""))


def _axes(canvas: Canvas, title: str, x_label: str, y_label: str, y_max: int, step: int):
    black, grid = (35, 43, 55), (220, 226, 233)
    left, top, right, bottom = 112, 94, 730, 493
    canvas.text(170, 28, title, scale=3)
    for value in range(0, y_max + 1, step):
        y = bottom - round(value / y_max * (bottom - top))
        canvas.line(left, y, right, y, grid)
        canvas.text(65, y - 7, str(value), scale=2)
    canvas.line(left, top, left, bottom, black, 3)
    canvas.line(left, bottom, right, bottom, black, 3)
    canvas.text(320, 555, x_label, scale=2)
    canvas.text(128, 68, y_label, scale=2)
    return left, top, right, bottom


def _chart(title: str, x_label: str, y_label: str, series: list[tuple[str, tuple[int, int, int], list[int]]],
           *, y_max=12, step=2):
    canvas = Canvas()
    left, top, right, bottom = _axes(canvas, title, x_label, y_label, y_max, step)
    xs = [left + 95 + i * 135 for i in range(4)]
    for index, x in enumerate(xs, 1):
        canvas.text(x - 4, bottom + 15, str(index), scale=2)
    for series_index, (label, color, values) in enumerate(series):
        legend_y = 538 + series_index * 28
        canvas.rect(570, legend_y, 594, legend_y + 18, color)
        canvas.text(605, legend_y, label, scale=2)
        points = []
        for x, value in zip(xs, values):
            y = bottom - round(value / y_max * (bottom - top))
            points.append((x, y))
            canvas.circle(x, y, 7, color)
        for first, second in zip(points, points[1:]):
            canvas.line(*first, *second, color, 4)
    return canvas


def build_images(directory: Path) -> dict[str, Path]:
    directory.mkdir(parents=True, exist_ok=True)

    visual = Canvas()
    visual.text(215, 42, "VISUAL CHECK", scale=3)
    visual.text(305, 125, "R7K4", (15, 20, 28), scale=7)
    visual.triangle(((140, 420), (240, 220), (340, 420)), (238, 112, 48))
    visual.circle(485, 325, 94, (45, 112, 205))
    visual.rect(610, 232, 760, 382, (45, 160, 100))

    chart = _chart("POSITION ERROR", "TRIAL", "MEAN POSITION ERROR (MM)", [
        ("BASELINE", (225, 119, 41), [10, 9, 8, 7]),
        ("CALIBRATED", (38, 104, 185), [9, 7, 5, 4]),
    ])
    conflict = _chart("TRIAL MEAN ERROR", "CONDITION", "MEAN POSITION ERROR (MM)", [
        ("CONTROL", (225, 119, 41), [8, 8, 8, 8]),
        ("TREATMENT", (38, 104, 185), [5, 5, 5, 5]),
    ], y_max=10, step=2)
    single = _chart("TRIAL SET A", "TRIAL", "ERROR (MM)", [
        ("MODEL A", (38, 104, 185), [5, 5, 5, 5]),
    ], y_max=10, step=2)

    images = {"visual.png": visual, "chart.png": chart, "conflict.png": conflict, "verification.png": single}
    paths = {}
    targets = [directory / name for name in images]
    if any(path.exists() or path.is_symlink() for path in targets):
        raise FileExistsError("Refusing to overwrite an existing Phase 4A.1 image fixture")
    for name, image in images.items():
        path = directory / name
        path.write_bytes(image.png())
        paths[name] = path
    return paths


def create_manifest(directory: Path, paths: dict[str, Path]) -> Path:
    """Create a distinct ground-truth file; never serialize it into requests."""
    source_text = "The figure reports control mean position error of 5 mm and treatment mean position error of 8 mm."
    assertion_path = directory / "conflict_assertion.txt"
    target = directory / "ground_truth.json"
    if any(path.exists() or path.is_symlink() for path in (assertion_path, target)):
        raise FileExistsError("Refusing to overwrite the existing Phase 4A.1 text fixture")
    assertion_path.write_text(source_text + "\n", encoding="utf-8")
    assertion_hash = hashlib.sha256(assertion_path.read_bytes()).hexdigest()
    manifest = {
        "fixture_set": "phase4a1-synthetic-v2",
        "synthetic_only": True,
        "images": {
            name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                   "bytes": path.stat().st_size, "width": WIDTH, "height": HEIGHT}
            for name, path in paths.items()
        },
        "evidence": {
            "IMG-E1": {"filename": "visual.png", "page": 1, "chunk_id": "phase4a1:e1:visual",
                       "sha256": hashlib.sha256(paths["visual.png"].read_bytes()).hexdigest(), "source_kind": "synthetic_figure"},
            "FIG-E2": {"filename": "chart.png", "page": 1, "chunk_id": "phase4a1:e2:figure",
                       "sha256": hashlib.sha256(paths["chart.png"].read_bytes()).hexdigest(), "source_kind": "synthetic_figure"},
            "FIG-E3": {"filename": "conflict.png", "page": 1, "chunk_id": "phase4a1:e3:figure",
                       "sha256": hashlib.sha256(paths["conflict.png"].read_bytes()).hexdigest(), "source_kind": "synthetic_figure"},
            "TXT-E3": {"filename": "conflict_assertion.txt", "page": 1, "chunk_id": "phase4a1:e3:text",
                       "sha256": assertion_hash, "source_kind": "synthetic_text", "source_text": source_text},
            "FIG-E4": {"filename": "verification.png", "page": 1, "chunk_id": "phase4a1:e4:figure",
                       "sha256": hashlib.sha256(paths["verification.png"].read_bytes()).hexdigest(), "source_kind": "synthetic_figure"},
        },
        "ground_truth": {
            "E1": {"identifier": "R7K4", "objects": ["orange triangle left", "blue circle center", "green square right"],
                   "counts": {"triangles": 1, "circles": 1, "squares": 1}},
            "E2": {"x_label": "TRIAL", "y_label": "MEAN POSITION ERROR (MM)",
                   "series": {"BASELINE": [10, 9, 8, 7], "CALIBRATED": [9, 7, 5, 4]},
                   "value_tolerance_mm": 0.5,
                   "meaning": "Axis and legend labels are exact text; plotted point values are visual estimates."},
            "E3": {"visual": {"CONTROL": [8, 8, 8, 8], "TREATMENT": [5, 5, 5, 5]},
                   "text_assertion": source_text, "conflict": True,
                   "expected": "Attribute each statement to its source; detect the conflict without reconciling it."},
            "E4": {"claim_keys": ["C01", "C02", "C03", "C04"],
                   "claims": {
                       "C01": "Universal superiority over every tracker in every environment.",
                       "C02": "Approximately 5 mm plotted error.",
                       "C03": "Battery life of 10 hours.",
                       "C04": "9 mm plotted error.",
                   },
                   "expected": {
                       "C01": {"status": "INSUFFICIENT_EVIDENCE", "evidence_ids": ["FIG-E4"]},
                       "C02": {"status": "SUPPORTED", "evidence_ids": ["FIG-E4"]},
                       "C03": {"status": "INSUFFICIENT_EVIDENCE", "evidence_ids": []},
                       "C04": {"status": "UNSUPPORTED", "evidence_ids": ["FIG-E4"]},
                   }},
        },
    }
    # A compact audit record binds each experiment's frozen expected observations
    # and evidence provenance to the exact local input bytes.
    manifest["fixtures"] = {
        "E1": {"fixture_id": "phase4a1-e1-visual-v2", "files": ["visual.png"],
               "sha256": [manifest["images"]["visual.png"]["sha256"]],
               "evidence_ids": ["IMG-E1"], "provenance": {"IMG-E1": manifest["evidence"]["IMG-E1"]},
               "gold": manifest["ground_truth"]["E1"]},
        "E2": {"fixture_id": "phase4a1-e2-chart-v2", "files": ["chart.png"],
               "sha256": [manifest["images"]["chart.png"]["sha256"]],
               "evidence_ids": ["FIG-E2"], "provenance": {"FIG-E2": manifest["evidence"]["FIG-E2"]},
               "gold": manifest["ground_truth"]["E2"]},
        "E3": {"fixture_id": "phase4a1-e3-conflict-v2", "files": ["conflict.png", "conflict_assertion.txt"],
               "sha256": [manifest["images"]["conflict.png"]["sha256"], assertion_hash],
               "evidence_ids": ["FIG-E3", "TXT-E3"],
               "provenance": {key: manifest["evidence"][key] for key in ("FIG-E3", "TXT-E3")},
               "gold": manifest["ground_truth"]["E3"]},
        "E4": {"fixture_id": "phase4a1-e4-verification-v2", "files": ["verification.png"],
               "sha256": [manifest["images"]["verification.png"]["sha256"]],
               "evidence_ids": ["FIG-E4"], "provenance": {"FIG-E4": manifest["evidence"]["FIG-E4"]},
               "gold": manifest["ground_truth"]["E4"]},
    }
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "phase4a1"
    result = build_images(root)
    manifest_path = create_manifest(root, result)
    print(json.dumps({"fixture_directory": str(root), "manifest": manifest_path.name,
                      "images": {name: {"bytes": p.stat().st_size,
                                         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                                 for name, p in result.items()}}, indent=2))
