"""Low-level ctypes bindings and native library loader for ``folo-ffi``."""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from .errors import (
    FoloAbiMismatchError,
    FoloInvalidConfigError,
    FoloInvalidUtf8Error,
    FoloLibraryNotFoundError,
    FoloStatus,
    error_for_status,
)

EXPECTED_ABI_VERSION = 1


class CFoloDetection(ctypes.Structure):
    """Matches ``struct FoloDetection`` in ``crates/folo-ffi/include/folo.h``."""

    _fields_ = [
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("x2", ctypes.c_float),
        ("y2", ctypes.c_float),
        ("score", ctypes.c_float),
        ("class_id", ctypes.c_uint32),
    ]


class CFoloTiming(ctypes.Structure):
    """Matches ``struct FoloTiming`` in ``crates/folo-ffi/include/folo.h``."""

    _fields_ = [
        ("preprocess_ms", ctypes.c_double),
        ("inference_ms", ctypes.c_double),
        ("postprocess_ms", ctypes.c_double),
        ("total_ms", ctypes.c_double),
    ]


class CFoloPrediction(ctypes.Structure):
    """Matches ``struct FoloPrediction`` in ``crates/folo-ffi/include/folo.h``."""

    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("detections", ctypes.POINTER(CFoloDetection)),
        ("num_detections", ctypes.c_size_t),
        ("timing", CFoloTiming),
        ("json", ctypes.c_char_p),
    ]


class CFoloBatchPrediction(ctypes.Structure):
    """Matches ``struct FoloBatchPrediction`` in ``crates/folo-ffi/include/folo.h``."""

    _fields_ = [
        ("items", ctypes.POINTER(CFoloPrediction)),
        ("count", ctypes.c_size_t),
        ("json", ctypes.c_char_p),
    ]


class CFoloImageView(ctypes.Structure):
    """Matches ``struct FoloImageView`` in ``crates/folo-ffi/include/folo.h``."""

    _fields_ = [
        ("data", ctypes.c_void_p),
        ("data_len", ctypes.c_size_t),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("channels", ctypes.c_uint32),
        ("stride_bytes", ctypes.c_size_t),
    ]


class CFoloTrackedDetection(ctypes.Structure):
    """Matches ``struct FoloTrackedDetection`` in ``crates/folo-ffi/include/folo.h``."""

    _fields_ = [
        ("track_id", ctypes.c_uint64),
        ("age", ctypes.c_uint32),
        ("hits", ctypes.c_uint32),
        ("class_id", ctypes.c_uint32),
        ("score", ctypes.c_float),
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("x2", ctypes.c_float),
        ("y2", ctypes.c_float),
    ]


class CFoloTrackList(ctypes.Structure):
    """Matches ``struct FoloTrackList`` in ``crates/folo-ffi/include/folo.h``."""

    _fields_ = [
        ("tracks", ctypes.POINTER(CFoloTrackedDetection)),
        ("count", ctypes.c_size_t),
        ("frame_id", ctypes.c_uint64),
        ("json", ctypes.c_char_p),
    ]


def _platform_lib_name() -> str:
    if sys.platform == "win32":
        return "folo_ffi.dll"
    if sys.platform == "darwin":
        return "libfolo_ffi.dylib"
    return "libfolo_ffi.so"


def encode_cstr(value: Optional[str], *, name: str = "string") -> Optional[bytes]:
    """Encodes a Python string to UTF-8 ``bytes``, rejecting interior NUL bytes."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise FoloInvalidConfigError(
            f"{name} must be a str, got {type(value).__name__}",
            status=FoloStatus.INVALID_CONFIG,
            code="invalid_config",
        )
    if "\x00" in value:
        raise FoloInvalidConfigError(
            f"{name} must not contain NUL bytes",
            status=FoloStatus.INVALID_CONFIG,
            code="invalid_config",
        )
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise FoloInvalidUtf8Error(
            f"{name} is not valid UTF-8: {exc}",
            status=FoloStatus.INVALID_UTF8,
            code="invalid_utf8",
        ) from exc


def encode_options_json(options: Optional[Dict[str, Any]]) -> Optional[bytes]:
    """Serializes an options dictionary to UTF-8 JSON ``bytes`` (or ``None`` if empty)."""
    if not options:
        return None
    try:
        text = json.dumps(options, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise FoloInvalidConfigError(
            f"options cannot be serialized to JSON: {exc}",
            status=FoloStatus.INVALID_CONFIG,
            code="invalid_config",
        ) from exc
    return encode_cstr(text, name="options_json")


def _candidate_paths() -> List[Path]:
    """Returns ordered candidate filesystem paths for the ``folo_ffi`` shared library."""
    lib_name = _platform_lib_name()
    pkg_dir = Path(__file__).resolve().parent
    candidates: List[Path] = []

    # 1. Bundled wheel locations inside package directory
    candidates.append(pkg_dir / "_libs" / lib_name)
    candidates.append(pkg_dir / lib_name)

    # 2. Explicit CARGO_TARGET_DIR build directories (release > fast > debug)
    cargo_target = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if cargo_target:
        ct = Path(cargo_target)
        for profile in ("release", "fast", "debug"):
            candidates.append(ct / profile / lib_name)

    # 3. Repository checkout target/ directories relative to package or CWD
    roots: List[Path] = []
    for start in (pkg_dir, Path.cwd()):
        for parent in (start, *start.parents):
            if (parent / "Cargo.toml").is_file() and (parent / "crates" / "folo-ffi").is_dir():
                if parent not in roots:
                    roots.append(parent)
                break
    for root in roots:
        for profile in ("release", "fast", "debug"):
            candidates.append(root / "target" / profile / lib_name)

    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: List[Path] = []
    for p in candidates:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return unique


def resolve_library_path(lib_path: Optional[Union[str, os.PathLike[str]]] = None) -> Tuple[str, Optional[Path]]:
    """Resolves the path (or system name) of the ``folo_ffi`` shared library."""
    lib_name = _platform_lib_name()

    if lib_path is not None:
        raw = Path(os.fspath(lib_path))
        target = raw / lib_name if raw.is_dir() else raw
        if not target.is_file():
            raise FoloLibraryNotFoundError(
                f"specified FOLO shared library does not exist: {target}"
            )
        resolved = target.resolve()
        return (str(resolved), resolved)

    env_val = os.environ.get("FOLO_LIB", "").strip()
    if env_val:
        raw = Path(env_val)
        target = raw / lib_name if raw.is_dir() else raw
        if not target.is_file():
            raise FoloLibraryNotFoundError(
                f"FOLO_LIB points to a missing library: {target}"
            )
        resolved = target.resolve()
        return (str(resolved), resolved)

    searched = _candidate_paths()
    for cand in searched:
        if cand.is_file():
            resolved = cand.resolve()
            return (str(resolved), resolved)

    sys_found = ctypes.util.find_library("folo_ffi")
    if sys_found:
        return (sys_found, None)

    searched_str = ", ".join(str(p) for p in searched[:8])
    raise FoloLibraryNotFoundError(
        f"could not locate {lib_name}. Build it with `cargo build --release -p folo-ffi` "
        f"or set FOLO_LIB=/path/to/{lib_name}. Searched: {searched_str}"
    )


class FoloLib:
    """Loaded ``folo_ffi`` shared library with all 26 C ABI symbols bound and validated."""

    def __init__(self, path: str) -> None:
        self.path: str = path
        try:
            self._cdll = ctypes.CDLL(path)
        except OSError as exc:
            raise FoloLibraryNotFoundError(f"failed to load {path}: {exc}") from exc

        self._bind_symbols()
        abi = int(self.folo_abi_version())
        if abi != EXPECTED_ABI_VERSION:
            raise FoloAbiMismatchError(
                f"folo_ffi ABI version mismatch: Python SDK expects {EXPECTED_ABI_VERSION}, "
                f"but {path} reports {abi}"
            )

    def _bind_symbols(self) -> None:
        lib = self._cdll
        c_void_p = ctypes.c_void_p
        c_char_p = ctypes.c_char_p
        c_int32 = ctypes.c_int32
        c_uint32 = ctypes.c_uint32
        c_size_t = ctypes.c_size_t
        p_void_p = ctypes.POINTER(c_void_p)
        p_pred_p = ctypes.POINTER(ctypes.POINTER(CFoloPrediction))
        p_batch_p = ctypes.POINTER(ctypes.POINTER(CFoloBatchPrediction))
        p_tracks_p = ctypes.POINTER(ctypes.POINTER(CFoloTrackList))

        def bind(name: str, argtypes: List[Any], restype: Any) -> Any:
            try:
                fn = getattr(lib, name)
            except AttributeError as exc:
                raise FoloLibraryNotFoundError(
                    f"loaded library {self.path} is missing required symbol `{name}`"
                ) from exc
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        # Version, diagnostics, and heap string cleanup
        self.folo_abi_version = bind("folo_abi_version", [], c_uint32)
        self.folo_version = bind("folo_version", [], c_char_p)
        self.folo_last_error = bind("folo_last_error", [], c_char_p)
        self.folo_last_error_code = bind("folo_last_error_code", [], c_char_p)
        self.folo_clear_error = bind("folo_clear_error", [], None)
        self.folo_string_free = bind("folo_string_free", [c_void_p], None)

        # Devices
        self.folo_devices_json = bind("folo_devices_json", [p_void_p], c_int32)

        # Detector lifecycle, inference, and profiling
        self.folo_detector_load = bind("folo_detector_load", [c_char_p, c_char_p, p_void_p], c_int32)
        self.folo_detector_info_json = bind("folo_detector_info_json", [c_void_p, p_void_p], c_int32)
        self.folo_detector_free = bind("folo_detector_free", [c_void_p], None)

        self.folo_detector_predict_file = bind(
            "folo_detector_predict_file", [c_void_p, c_char_p, c_char_p, p_pred_p], c_int32
        )
        self.folo_detector_predict_rgb = bind(
            "folo_detector_predict_rgb",
            [c_void_p, c_void_p, c_size_t, c_uint32, c_uint32, c_char_p, p_pred_p],
            c_int32,
        )
        self.folo_detector_predict_rgba = bind(
            "folo_detector_predict_rgba",
            [c_void_p, c_void_p, c_size_t, c_uint32, c_uint32, c_char_p, p_pred_p],
            c_int32,
        )
        self.folo_detector_predict_image = bind(
            "folo_detector_predict_image",
            [c_void_p, ctypes.POINTER(CFoloImageView), c_char_p, p_pred_p],
            c_int32,
        )
        self.folo_detector_predict_batch_files = bind(
            "folo_detector_predict_batch_files",
            [c_void_p, ctypes.POINTER(c_char_p), c_size_t, c_char_p, p_batch_p],
            c_int32,
        )
        self.folo_detector_predict_batch_rgb = bind(
            "folo_detector_predict_batch_rgb",
            [c_void_p, ctypes.POINTER(CFoloImageView), c_size_t, c_char_p, p_batch_p],
            c_int32,
        )
        self.folo_prediction_free = bind(
            "folo_prediction_free", [ctypes.POINTER(CFoloPrediction)], None
        )
        self.folo_batch_prediction_free = bind(
            "folo_batch_prediction_free", [ctypes.POINTER(CFoloBatchPrediction)], None
        )

        self.folo_detector_profile_file = bind(
            "folo_detector_profile_file", [c_void_p, c_char_p, c_char_p, p_void_p], c_int32
        )
        self.folo_detector_profile_rgb = bind(
            "folo_detector_profile_rgb",
            [c_void_p, c_void_p, c_size_t, c_uint32, c_uint32, c_char_p, p_void_p],
            c_int32,
        )

        # ByteTrack multi-object tracker
        self.folo_tracker_new = bind("folo_tracker_new", [c_char_p, p_void_p], c_int32)
        self.folo_tracker_update = bind(
            "folo_tracker_update",
            [c_void_p, ctypes.POINTER(CFoloDetection), c_size_t, p_tracks_p],
            c_int32,
        )
        self.folo_tracker_reset = bind("folo_tracker_reset", [c_void_p], c_int32)
        self.folo_tracker_free = bind("folo_tracker_free", [c_void_p], None)
        self.folo_track_list_free = bind(
            "folo_track_list_free", [ctypes.POINTER(CFoloTrackList)], None
        )

        # Model export
        self.folo_export = bind(
            "folo_export", [c_char_p, c_char_p, c_char_p, c_char_p, p_void_p], c_int32
        )

    def check(self, rc: int) -> None:
        """Raises the matching :class:`FoloError` subclass if ``rc != FOLO_OK``."""
        if rc == FoloStatus.OK:
            return
        raw_msg = self.folo_last_error()
        raw_code = self.folo_last_error_code()
        msg = raw_msg.decode("utf-8", errors="replace") if raw_msg else None
        code = raw_code.decode("utf-8", errors="replace") if raw_code else None
        raise error_for_status(int(rc), msg, code)

    def take_json(self, ptr: ctypes.c_void_p) -> Dict[str, Any]:
        """Decodes and frees a heap-allocated UTF-8 JSON string returned by FOLO."""
        if not ptr.value:
            raise error_for_status(int(FoloStatus.INTERNAL), "native FOLO call returned NULL JSON")
        try:
            raw = ctypes.string_at(ptr.value).decode("utf-8")
        finally:
            self.folo_string_free(ptr)
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise error_for_status(
                int(FoloStatus.INTERNAL), f"expected JSON object from native FOLO, got {type(data).__name__}"
            )
        return data

    def version(self) -> str:
        raw = self.folo_version()
        return raw.decode("utf-8") if raw else ""


_LIB_LOCK = threading.Lock()
_LIB_CACHE: Dict[str, FoloLib] = {}


def get_lib(lib_path: Optional[Union[str, os.PathLike[str]]] = None) -> FoloLib:
    """Returns a cached, ABI-verified :class:`FoloLib` instance."""
    resolved, _ = resolve_library_path(lib_path)
    with _LIB_LOCK:
        cached = _LIB_CACHE.get(resolved)
        if cached is not None:
            return cached
        loaded = FoloLib(resolved)
        _LIB_CACHE[resolved] = loaded
        return loaded
