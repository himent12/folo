"""Shared stdlib-only helpers for FOLO Python SDK unittest suites."""

from __future__ import annotations

import importlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))


def make_temp_dir(prefix: str) -> Path:
    """Creates a scratch directory inside ``FOLO_TEST_TMP`` when set (cleanable via ``shutil.rmtree``)."""
    base = os.environ.get("FOLO_TEST_TMP", "").strip()
    if base:
        Path(base).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"folo-py-{prefix}-", dir=base or None))


def remove_temp_dir(path: Optional[Path]) -> None:
    if path is not None and path.exists():
        shutil.rmtree(path, ignore_errors=True)


def synthetic_rgb_bytes(width: int, height: int) -> bytes:
    """Generates a deterministic HWC RGB ``uint8`` gradient + high-contrast box image."""
    buf = bytearray(width * height * 3)
    for y in range(height):
        for x in range(width):
            off = (y * width + x) * 3
            if width // 4 <= x < 3 * width // 4 and height // 4 <= y < 3 * height // 4:
                buf[off] = 230
                buf[off + 1] = 45
                buf[off + 2] = 60
            else:
                buf[off] = (x * 255 // max(1, width - 1)) & 0xFF
                buf[off + 1] = (y * 255 // max(1, height - 1)) & 0xFF
                buf[off + 2] = ((x + y) * 127 // max(1, width + height - 2)) & 0xFF
    return bytes(buf)


def write_rgb_png(path: Path, rgb: bytes, width: int, height: int) -> None:
    """Writes an uncompressed-filter RGB PNG using only Python stdlib ``struct`` and ``zlib``."""
    assert len(rgb) == width * height * 3

    def chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    row_bytes = width * 3
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # PNG filter type 0 (None)
        raw_rows.extend(rgb[y * row_bytes : (y + 1) * row_bytes])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw_rows), 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def find_folo_cli() -> Optional[Path]:
    """Locates a built ``folo`` CLI binary if present in ``FOLO_CLI``, ``CARGO_TARGET_DIR``, or ``target/``."""
    exe = "folo.exe" if sys.platform == "win32" else "folo"
    env_cli = os.environ.get("FOLO_CLI", "").strip()
    if env_cli and Path(env_cli).is_file():
        return Path(env_cli).resolve()

    search_roots = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if cargo_target:
        search_roots.append(Path(cargo_target))
    search_roots.append(REPO_ROOT / "target")

    for root in search_roots:
        for profile in ("release", "fast", "debug"):
            cand = root / profile / exe
            if cand.is_file():
                return cand.resolve()
    return None


def prediction_boxes(records: str) -> List[Dict[str, Any]]:
    """Read the first prediction from CLI JSON lines, including saved golden runs."""
    parsed = [json.loads(line) for line in records.splitlines() if line.strip()]
    return next(record["boxes"] for record in parsed if "boxes" in record)


def cli_boxes(cli: Path, model: Path, image: Path, preset: str, *options: str) -> List[Dict[str, Any]]:
    """Run the CPU reference with the same preset and overrides as the SDK."""
    proc = subprocess.run(
        [str(cli), "predict", "--model", str(model), str(image), "--device", "cpu", "--preset", preset,
         *options, "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    return prediction_boxes(proc.stdout)


def pad_rows(raw: bytes, row_bytes: int, height: int, stride: int, fill: bytes = b"") -> bytearray:
    """Packs ``height`` tightly packed rows into a strided buffer with optional per-row trailing pad bytes."""
    out = bytearray(stride * height)
    for y in range(height):
        dst = y * stride
        out[dst : dst + row_bytes] = raw[y * row_bytes : (y + 1) * row_bytes]
        if fill:
            out[dst + row_bytes : dst + row_bytes + len(fill)] = fill
    return out


def optional_import(module: str, attr: Optional[str] = None) -> Any:
    """Imports an optional runtime extra (e.g. NumPy, PIL.Image) or returns ``None`` if unavailable."""
    try:
        mod = importlib.import_module(module)
        return getattr(mod, attr) if attr else mod
    except ImportError:
        return None


def assert_boxes_match_json(
    tc: unittest.TestCase,
    got_boxes: Sequence[Any],
    want_boxes: List[Dict[str, Any]],
    *,
    label: str = "boxes",
    check_name: bool = True,
) -> None:
    """Asserts SDK ``DetectionBox`` results match CLI/golden JSON boxes within standard tolerances."""
    tc.assertEqual(len(got_boxes), len(want_boxes), f"{label}: box count mismatch")
    for idx, (a, b) in enumerate(zip(got_boxes, want_boxes)):
        tc.assertEqual(a.class_id, int(b["class"]), f"{label}[{idx}] class_id")
        if check_name and "name" in b:
            tc.assertEqual(a.class_name, str(b["name"]), f"{label}[{idx}] class_name")
        tc.assertAlmostEqual(a.conf, float(b["score"]), places=5, msg=f"{label}[{idx}] conf")
        for coord in ("x1", "y1", "x2", "y2"):
            tc.assertAlmostEqual(getattr(a, coord), float(b[coord]), places=4, msg=f"{label}[{idx}] {coord}")


def real_checkpoints_dir() -> Optional[Path]:
    """Returns ``FOLO_REAL_CHECKPOINTS_DIR`` when ``folo-n.folo``, ``folo-s.folo``, and ``coco_139_rgb.png`` exist."""
    raw = os.environ.get("FOLO_REAL_CHECKPOINTS_DIR", "").strip()
    if not raw:
        return None
    d = Path(raw)
    if (d / "folo-n.folo").is_file() and (d / "folo-s.folo").is_file() and (d / "coco_139_rgb.png").is_file():
        return d
    return None
