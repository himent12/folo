"""Shared stdlib-only helpers for FOLO Python SDK unittest suites."""

from __future__ import annotations

import atexit, json, os, shutil, struct, subprocess, sys, tempfile, unittest, zlib
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Type, Union

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))


def make_temp_dir(prefix: str) -> Path:
    """Creates a scratch directory inside ``FOLO_TEST_TMP`` when set."""
    if base := os.environ.get("FOLO_TEST_TMP", "").strip(): Path(base).mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"folo-py-{prefix}-", dir=base or None))


def remove_temp_dir(path: Optional[Path]) -> None:
    if path is not None and path.exists(): shutil.rmtree(path, ignore_errors=True)


def synthetic_rgb_bytes(width: int, height: int) -> bytes:
    """Generates a deterministic HWC RGB ``uint8`` gradient + high-contrast box image."""
    buf, w1, h1, wh2 = bytearray(width * height * 3), max(1, width - 1), max(1, height - 1), max(1, width + height - 2)
    x0, x1, y0, y1 = width // 4, 3 * width // 4, height // 4, 3 * height // 4
    for y in range(height):
        for x in range(width):
            off = (y * width + x) * 3
            buf[off : off + 3] = (230, 45, 60) if (x0 <= x < x1 and y0 <= y < y1) else (
                (x * 255 // w1) & 0xFF, (y * 255 // h1) & 0xFF, ((x + y) * 127 // wh2) & 0xFF,
            )
    return bytes(buf)


def write_rgb_png(path: Path, rgb: bytes, width: int, height: int) -> None:
    """Writes an uncompressed-filter RGB PNG using only Python stdlib ``struct`` and ``zlib``."""
    assert len(rgb) == width * height * 3
    chunk = lambda tag, payload: struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
    row = width * 3
    raw = b"".join(b"\x00" + rgb[y * row : (y + 1) * row] for y in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def find_folo_cli() -> Optional[Path]:
    """Locates a built ``folo`` CLI binary if present in ``FOLO_CLI``, ``CARGO_TARGET_DIR``, or ``target/``."""
    exe = "folo.exe" if sys.platform == "win32" else "folo"
    if (env_cli := os.environ.get("FOLO_CLI", "").strip()) and Path(env_cli).is_file(): return Path(env_cli).resolve()
    roots = ([Path(ct)] if (ct := os.environ.get("CARGO_TARGET_DIR", "").strip()) else []) + [REPO_ROOT / "target"]
    for root in roots:
        for profile in ("release", "fast", "debug"):
            if (cand := root / profile / exe).is_file(): return cand.resolve()
    return None


def prediction_boxes(records: str) -> List[Dict[str, Any]]:
    """Read the first prediction from CLI JSON lines, including saved golden runs."""
    return next(rec["boxes"] for line in records.splitlines() if line.strip() and "boxes" in (rec := json.loads(line)))


def cli_boxes(cli: Path, model: Path, image: Path, preset: str, *options: str) -> List[Dict[str, Any]]:
    """Run the CPU reference with the same preset and overrides as the SDK."""
    proc = subprocess.run(
        [str(cli), "predict", "--model", str(model), str(image), "--device", "cpu", "--preset", preset, *options, "--json"],
        check=True, capture_output=True, text=True,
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
    from folo._converters import load_package  # Without the telemetry of some packages.

    try:
        mod = load_package(module)
        return getattr(mod, attr) if attr else mod
    except ImportError:
        return None


@lru_cache(maxsize=None)
def _has_library() -> bool:
    from folo import FoloLibraryNotFoundError, abi_version

    try:
        return abi_version() > 0
    except FoloLibraryNotFoundError:
        if os.environ.get("FOLO_LIB", "").strip(): raise  # A run that names a library must not skip its tests.
        return False


def needs_library(test: Any) -> Any:
    """Skips a test that calls native code when no ``folo_ffi`` library was built."""
    return unittest.skipUnless(_has_library(), "no built folo library")(test)


def bgra_to_rgba(pixels: Union[bytes, bytearray]) -> bytes:
    """Reference BGRA->RGBA byte swap for unit tests."""
    return bytes(pixels[i + c] for i in range(0, len(pixels), 4) for c in (2, 1, 0, 3))


def assert_raises_all(tc: unittest.TestCase, exc: Type[BaseException], calls: Iterable[Callable[[], Any]]) -> None:
    for fn in calls:
        with tc.assertRaises(exc):
            fn()


def assert_boxes_match_json(
    tc: unittest.TestCase, got_boxes: Sequence[Any], want_boxes: List[Dict[str, Any]],
    *, label: str = "boxes", check_name: bool = True,
) -> None:
    """Asserts SDK ``DetectionBox`` results match CLI/golden JSON boxes within standard tolerances."""
    tc.assertEqual(len(got_boxes), len(want_boxes), f"{label}: box count mismatch")
    for idx, (a, b) in enumerate(zip(got_boxes, want_boxes)):
        tc.assertEqual(a.class_id, int(b["class"]), f"{label}[{idx}] class_id")
        if check_name and "name" in b: tc.assertEqual(a.class_name, str(b["name"]), f"{label}[{idx}] class_name")
        tc.assertAlmostEqual(a.conf, float(b["score"]), places=5, msg=f"{label}[{idx}] conf")
        for coord in ("x1", "y1", "x2", "y2"):
            tc.assertAlmostEqual(getattr(a, coord), float(b[coord]), places=4, msg=f"{label}[{idx}] {coord}")


def real_checkpoints_dir() -> Optional[Path]:
    """Returns ``FOLO_REAL_CHECKPOINTS_DIR`` when ``folo-n.folo``, ``folo-s.folo``, and ``coco_139_rgb.png`` exist."""
    raw = os.environ.get("FOLO_REAL_CHECKPOINTS_DIR", "").strip()
    d = Path(raw) if raw else None
    return d if d and all((d / f).is_file() for f in ("folo-n.folo", "folo-s.folo", "coco_139_rgb.png")) else None


class SyntheticRun(NamedTuple):
    """The tiny model that the end-to-end tests share, its dataset, and what training it reported."""

    model: Path
    dataset: Path
    result: Any
    events: List[Dict[str, Any]]


@lru_cache(maxsize=None)
def synthetic_run() -> Optional[SyntheticRun]:
    """Trains one tiny model with ``Folo.train`` the first time a test asks, or returns ``None`` without a built CLI."""
    if (cli := find_folo_cli()) is None: return None
    import folo

    tmp = make_temp_dir("synthetic")
    atexit.register(remove_temp_dir, tmp)
    dataset, events = tmp / "shapes", []
    subprocess.run([str(cli), "dataset", "synth", str(dataset), "--images", "4", "--imgsz", "64"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    model = folo.Folo("folo-n", device="cpu", pretrained=False, cli=cli)
    result = model.train(dataset, epochs=1, batch=2, imgsz=64, project=tmp / "runs", name="synth", on_event=events.append, verbose=False)
    assert model.weights is not None
    return SyntheticRun(model.weights, dataset, result, events)


def write_folo_header(path: Path, classes: Sequence[str] = ("cat", "dog"), imgsz: int = 64) -> Path:
    """Writes a ``.folo`` file with metadata and no tensors: enough for whatever only plans or passes the file on."""
    header = json.dumps({"__metadata__": {"folo.format": "1", "folo.classes": json.dumps(list(classes)), "folo.imgsz": str(imgsz)}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header)
    return path


def write_program(path: Path, body: str) -> Path:
    """Writes an executable Python script that stands in for an external program."""
    if sys.platform == "win32":  # It has no shebang lines, but finds and runs `name.cmd` when asked for `name`.
        path.with_name(f"{path.name}.stub").write_text(body, encoding="utf-8")
        path = path.with_name(f"{path.name}.cmd")
        path.write_text(f'@"{sys.executable}" "%~dp0%~n0.stub" %*\n', encoding="utf-8")
        return path
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return path
