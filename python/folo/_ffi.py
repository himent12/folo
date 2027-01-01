"""Low-level ctypes bindings and native library loader for ``folo-ffi``."""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, Union

from .errors import (
    FoloAbiMismatchError, FoloLibraryNotFoundError, FoloStatus, _invalid_config, _status_error, error_for_status,
)

EXPECTED_ABI_VERSION = 1
_MAX_U32, _MAX_I32 = 0xFFFFFFFF, 0x7FFFFFFF
PathLike = Union[str, os.PathLike[str]]
_H = TypeVar("_H", bound="_NativeHandle")
_c_vp, _c_cp, _c_i32, _c_u32, _c_u64, _c_f32, _c_f64, _c_sz = (
    ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_uint32,
    ctypes.c_uint64, ctypes.c_float, ctypes.c_double, ctypes.c_size_t,
)


class _Default(str):
    """Text that stands for "not given". It equals the same text from a caller, but is another object."""


#: The default of ``preset``. Weights run it as ``balanced``. An exported model runs as ``fast`` unless the caller asks.
DEFAULT_PRESET = _Default("balanced")


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_bool(val: Any, *, name: str) -> bool:
    if not isinstance(val, bool):
        raise _invalid_config(f"{name} must be a bool, got {type(val).__name__}")
    return val


class CFoloDetection(ctypes.Structure):
    """Matches ``struct FoloDetection`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [("x1", _c_f32), ("y1", _c_f32), ("x2", _c_f32), ("y2", _c_f32), ("score", _c_f32), ("class_id", _c_u32)]


class CFoloTiming(ctypes.Structure):
    """Matches ``struct FoloTiming`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [("preprocess_ms", _c_f64), ("inference_ms", _c_f64), ("postprocess_ms", _c_f64), ("total_ms", _c_f64)]


class CFoloPrediction(ctypes.Structure):
    """Matches ``struct FoloPrediction`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [
        ("width", _c_u32), ("height", _c_u32), ("detections", ctypes.POINTER(CFoloDetection)),
        ("num_detections", _c_sz), ("timing", CFoloTiming), ("json", _c_cp),
    ]


class CFoloBatchPrediction(ctypes.Structure):
    """Matches ``struct FoloBatchPrediction`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [("items", ctypes.POINTER(CFoloPrediction)), ("count", _c_sz), ("json", _c_cp)]


class CFoloImageView(ctypes.Structure):
    """Matches ``struct FoloImageView`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [
        ("data", _c_vp), ("data_len", _c_sz), ("width", _c_u32),
        ("height", _c_u32), ("channels", _c_u32), ("stride_bytes", _c_sz),
    ]


class CFoloTrackedDetection(ctypes.Structure):
    """Matches ``struct FoloTrackedDetection`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [
        ("track_id", _c_u64), ("age", _c_u32), ("hits", _c_u32), ("class_id", _c_u32),
        ("score", _c_f32), ("x1", _c_f32), ("y1", _c_f32), ("x2", _c_f32), ("y2", _c_f32),
    ]


class CFoloTrackList(ctypes.Structure):
    """Matches ``struct FoloTrackList`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [("tracks", ctypes.POINTER(CFoloTrackedDetection)), ("count", _c_sz), ("frame_id", _c_u64), ("json", _c_cp)]


class CFoloMask(ctypes.Structure):
    """Matches ``struct FoloMask`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [
        ("x", _c_u32), ("y", _c_u32), ("width", _c_u32), ("height", _c_u32),
        ("stride_bytes", _c_sz), ("area", _c_u64), ("data", _c_vp),
    ]


class CFoloSegmentResult(ctypes.Structure):
    """Matches ``struct FoloSegmentResult`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [
        ("width", _c_u32), ("height", _c_u32), ("detections", ctypes.POINTER(CFoloDetection)),
        ("masks", ctypes.POINTER(CFoloMask)), ("num_detections", _c_sz), ("mask_data", _c_vp), ("mask_data_len", _c_sz),
        ("mask_format", _c_u32), ("timing", CFoloTiming), ("json", _c_cp),
    ]


class CFoloPoseResult(ctypes.Structure):
    """Matches ``struct FoloPoseResult`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [
        ("width", _c_u32), ("height", _c_u32), ("detections", ctypes.POINTER(CFoloDetection)), ("num_detections", _c_sz),
        ("keypoints", ctypes.POINTER(_c_f32)), ("kpt_count", _c_u32), ("kpt_stride", _c_u32), ("timing", CFoloTiming),
        ("json", _c_cp),
    ]


class CFoloClassScore(ctypes.Structure):
    """Matches ``struct FoloClassScore`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [("class_id", _c_u32), ("score", _c_f32), ("name", _c_cp)]


class CFoloClassifyResult(ctypes.Structure):
    """Matches ``struct FoloClassifyResult`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [
        ("width", _c_u32), ("height", _c_u32), ("top", ctypes.POINTER(CFoloClassScore)), ("num_top", _c_sz),
        ("scores", ctypes.POINTER(_c_f32)), ("num_classes", _c_sz), ("timing", CFoloTiming), ("json", _c_cp),
    ]


class CFoloObbDetection(ctypes.Structure):
    """Matches ``struct FoloObbDetection`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [
        ("cx", _c_f32), ("cy", _c_f32), ("w", _c_f32), ("h", _c_f32), ("angle", _c_f32),
        ("corners", _c_f32 * 8), ("score", _c_f32), ("class_id", _c_u32),
    ]


class CFoloObbResult(ctypes.Structure):
    """Matches ``struct FoloObbResult`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [
        ("width", _c_u32), ("height", _c_u32), ("detections", ctypes.POINTER(CFoloObbDetection)),
        ("num_detections", _c_sz), ("timing", CFoloTiming), ("json", _c_cp),
    ]


class CFoloClassShare(ctypes.Structure):
    """Matches ``struct FoloClassShare`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [("class_id", _c_u32), ("pixels", _c_u64), ("fraction", _c_f64), ("name", _c_cp)]


class CFoloSemsegResult(ctypes.Structure):
    """Matches ``struct FoloSemsegResult`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [
        ("width", _c_u32), ("height", _c_u32), ("class_map", ctypes.POINTER(ctypes.c_uint8)), ("class_map_len", _c_sz),
        ("shares", ctypes.POINTER(CFoloClassShare)), ("num_shares", _c_sz), ("timing", CFoloTiming), ("json", _c_cp),
    ]


class CFoloDepthResult(ctypes.Structure):
    """Matches ``struct FoloDepthResult`` in ``crates/folo-ffi/include/folo.h``."""
    _fields_ = [
        ("width", _c_u32), ("height", _c_u32), ("depth", ctypes.POINTER(_c_f32)), ("depth_len", _c_sz),
        ("min_depth", _c_f32), ("max_depth", _c_f32), ("mean_depth", _c_f32), ("timing", CFoloTiming), ("json", _c_cp),
    ]


def _platform_lib_name() -> str:
    return {"win32": "folo_ffi.dll", "darwin": "libfolo_ffi.dylib"}.get(sys.platform, "libfolo_ffi.so")


def _decode_fspath(path: Any, *, name: str, status: FoloStatus = FoloStatus.INVALID_UTF8, prefix: str = "") -> str:
    if not isinstance(path, (str, os.PathLike)):
        raise _invalid_config(f"{name} must be a str or PathLike, got {type(path).__name__}")
    raw = os.fspath(path)
    if isinstance(raw, bytes):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _status_error(status, f"{prefix or name} bytes are not valid UTF-8: {exc}") from exc
    return raw


def encode_cstr(value: Optional[str], *, name: str = "string") -> Optional[bytes]:
    """Encodes a Python string to UTF-8 ``bytes``, rejecting interior NUL bytes."""
    if value is None: return None
    if not isinstance(value, str): raise _invalid_config(f"{name} must be a str, got {type(value).__name__}")
    if "\x00" in value: raise _invalid_config(f"{name} must not contain NUL bytes")
    try: return value.encode("utf-8")
    except UnicodeEncodeError as exc: raise _status_error(FoloStatus.INVALID_UTF8, f"{name} is not valid UTF-8: {exc}") from exc


def _options(**values: Any) -> Dict[str, Any]:
    """Omit unspecified native options, retaining explicit False and zero values."""
    return {name: value for name, value in values.items() if value is not None}


_OPTIONS_ENCODER = json.JSONEncoder(allow_nan=False)


def encode_options_json(options: Optional[Dict[str, Any]]) -> Optional[bytes]:
    """Serializes an options dictionary to UTF-8 JSON ``bytes`` (or ``None`` if empty)."""
    if not options: return None
    try: text = _OPTIONS_ENCODER.encode(options)
    except (TypeError, ValueError) as exc: raise _invalid_config(f"options cannot be serialized to JSON: {exc}") from exc
    return encode_cstr(text, name="options_json")


def _candidate_paths(file_name: Optional[str] = None) -> List[Path]:
    """Returns ordered candidate filesystem paths for a built file, by default the ``folo_ffi`` shared library."""
    lib_name, pkg_dir = file_name or _platform_lib_name(), Path(__file__).resolve().parent
    candidates = [pkg_dir / "_libs" / lib_name, pkg_dir / lib_name]
    if cargo_target := os.environ.get("CARGO_TARGET_DIR", "").strip():
        candidates.extend(Path(cargo_target) / p / lib_name for p in ("release", "fast", "debug"))
    # Never search Path.cwd() ancestors, so an installed package cannot load untrusted native code from CWD.
    for parent in (pkg_dir, *pkg_dir.parents):
        if (parent / "Cargo.toml").is_file() and (parent / "crates" / "folo-ffi").is_dir():
            candidates.extend(parent / "target" / p / lib_name for p in ("release", "fast", "debug"))
            break
    return list(dict.fromkeys(candidates))


def resolve_library_path(lib_path: Optional[PathLike] = None) -> Tuple[str, Optional[Path]]:
    """Resolves the path (or system name) of the ``folo_ffi`` shared library."""
    lib_name = _platform_lib_name()
    location, reason = (
        (os.fspath(lib_path), "specified FOLO shared library does not exist") if lib_path is not None
        else (os.environ.get("FOLO_LIB", "").strip(), "FOLO_LIB points to a missing library")
    )
    if lib_path is not None or location:
        raw = Path(location)
        target = raw / lib_name if raw.is_dir() else raw
        if not target.is_file():
            raise FoloLibraryNotFoundError(f"{reason}: {target}")
        resolved = target.resolve()
        return str(resolved), resolved
    searched = _candidate_paths()
    for cand in searched:
        if cand.is_file():
            resolved = cand.resolve()
            return str(resolved), resolved
    if sys_found := ctypes.util.find_library("folo_ffi"):
        return sys_found, None
    raise FoloLibraryNotFoundError(
        f"could not locate {lib_name}. Build it with `cargo build --release -p folo-ffi` "
        f"or set FOLO_LIB=/path/to/{lib_name}. Searched: {', '.join(str(p) for p in searched[:8])}"
    )


# Libraries from before this function still do everything else, and its only caller does without it.
_OPTIONAL = ("folo_postprocess",)

# The functions that compute with the library's worker threads. A fork does not copy threads, so in a child process they would
# wait for them forever. The others, such as those that free something, work there too.
_USES_THREADS = ("_load", "_file", "_files", "_image", "_rgb", "_rgba", "_pixels", "_export", "_postprocess")
_FORKED = (
    "this process was forked after FOLO had been used, and a fork does not copy FOLO's worker threads. Use the model for the "
    "first time in the child process, or start processes with multiprocessing.get_context(\"spawn\")"
)
_IN_USE = "another thread used this tracker while this process was forked from its parent. Make a new tracker in this process"
# The process that the worker threads of each loaded library run in. By the system's handle, since two paths can lead to one library.
_THREADS_OF: Dict[int, int] = {}


class FoloLib:
    """Loaded ``folo_ffi`` shared library with every symbol of the C ABI bound and validated. One of ``_OPTIONAL`` may be None."""

    def __init__(self, path: str) -> None:
        self.path: str = path
        try: self._cdll = ctypes.CDLL(path)
        except OSError as exc: raise FoloLibraryNotFoundError(f"failed to load {path}: {exc}") from exc
        self._bind_symbols()
        if (abi := int(self.folo_abi_version())) != EXPECTED_ABI_VERSION:
            raise FoloAbiMismatchError(
                f"folo_ffi ABI version mismatch: Python SDK expects {EXPECTED_ABI_VERSION}, but {path} reports {abi}"
            )

    def _bind_symbols(self) -> None:
        vp, cp, i32, u32, sz = _c_vp, _c_cp, _c_i32, _c_u32, _c_sz
        p_vp, p_img, p_det = ctypes.POINTER(vp), ctypes.POINTER(CFoloImageView), ctypes.POINTER(CFoloDetection)
        p_pred, p_batch, p_trk = (
            ctypes.POINTER(CFoloPrediction), ctypes.POINTER(CFoloBatchPrediction), ctypes.POINTER(CFoloTrackList),
        )
        p_seg, p_pose = ctypes.POINTER(CFoloSegmentResult), ctypes.POINTER(CFoloPoseResult)
        p_cls, p_obb = ctypes.POINTER(CFoloClassifyResult), ctypes.POINTER(CFoloObbResult)
        p_sem, p_dep = ctypes.POINTER(CFoloSemsegResult), ctypes.POINTER(CFoloDepthResult)
        pp_pred, pp_batch, pp_trk = ctypes.POINTER(p_pred), ctypes.POINTER(p_batch), ctypes.POINTER(p_trk)
        pp_seg, pp_pose = ctypes.POINTER(p_seg), ctypes.POINTER(p_pose)
        pp_cls, pp_obb = ctypes.POINTER(p_cls), ctypes.POINTER(p_obb)
        pp_sem, pp_dep = ctypes.POINTER(p_sem), ctypes.POINTER(p_dep)
        specs = (
            ("folo_abi_version", [], u32), ("folo_version", [], cp),
            ("folo_last_error", [], cp), ("folo_last_error_code", [], cp),
            ("folo_clear_error", [], None), ("folo_string_free", [vp], None),
            ("folo_devices_json", [p_vp], i32), ("folo_detector_load", [cp, cp, p_vp], i32),
            ("folo_detector_info_json", [vp, p_vp], i32), ("folo_detector_free", [vp], None),
            ("folo_detector_predict_file", [vp, cp, cp, pp_pred], i32),
            ("folo_detector_predict_rgb", [vp, vp, sz, u32, u32, cp, pp_pred], i32),
            ("folo_detector_predict_rgba", [vp, vp, sz, u32, u32, cp, pp_pred], i32),
            ("folo_detector_predict_image", [vp, p_img, cp, pp_pred], i32),
            ("folo_detector_predict_batch_files", [vp, ctypes.POINTER(cp), sz, cp, pp_batch], i32),
            ("folo_detector_predict_batch_rgb", [vp, p_img, sz, cp, pp_batch], i32),
            ("folo_postprocess", [vp, sz, u32, u32, cp, cp, pp_pred], i32),
            ("folo_prediction_free", [p_pred], None), ("folo_batch_prediction_free", [p_batch], None),
            ("folo_detector_profile_file", [vp, cp, cp, p_vp], i32),
            ("folo_detector_profile_rgb", [vp, vp, sz, u32, u32, cp, p_vp], i32),
            ("folo_tracker_new", [cp, p_vp], i32), ("folo_tracker_update", [vp, p_det, sz, pp_trk], i32),
            ("folo_tracker_reset", [vp], i32), ("folo_tracker_free", [vp], None),
            ("folo_track_list_free", [p_trk], None), ("folo_export", [cp, cp, cp, cp, p_vp], i32),
            ("folo_model_inspect_task", [cp, p_vp], i32),
            ("folo_segment_load", [cp, cp, p_vp], i32), ("folo_segment_info_json", [vp, p_vp], i32),
            ("folo_segment_free", [vp], None), ("folo_segment_predict_image", [vp, p_img, cp, pp_seg], i32),
            ("folo_segment_predict_file", [vp, cp, cp, pp_seg], i32), ("folo_segment_result_free", [p_seg], None),
            ("folo_pose_load", [cp, cp, p_vp], i32), ("folo_pose_info_json", [vp, p_vp], i32),
            ("folo_pose_free", [vp], None), ("folo_pose_predict_image", [vp, p_img, cp, pp_pose], i32),
            ("folo_pose_predict_file", [vp, cp, cp, pp_pose], i32), ("folo_pose_result_free", [p_pose], None),
            ("folo_classify_load", [cp, cp, p_vp], i32), ("folo_classify_info_json", [vp, p_vp], i32),
            ("folo_classify_free", [vp], None), ("folo_classify_predict_image", [vp, p_img, cp, pp_cls], i32),
            ("folo_classify_predict_file", [vp, cp, cp, pp_cls], i32), ("folo_classify_result_free", [p_cls], None),
            ("folo_obb_load", [cp, cp, p_vp], i32), ("folo_obb_info_json", [vp, p_vp], i32),
            ("folo_obb_free", [vp], None), ("folo_obb_predict_image", [vp, p_img, cp, pp_obb], i32),
            ("folo_obb_predict_file", [vp, cp, cp, pp_obb], i32), ("folo_obb_result_free", [p_obb], None),
            ("folo_semseg_load", [cp, cp, p_vp], i32), ("folo_semseg_info_json", [vp, p_vp], i32),
            ("folo_semseg_free", [vp], None), ("folo_semseg_predict_image", [vp, p_img, cp, pp_sem], i32),
            ("folo_semseg_predict_file", [vp, cp, cp, pp_sem], i32), ("folo_semseg_result_free", [p_sem], None),
            ("folo_depth_load", [cp, cp, p_vp], i32), ("folo_depth_info_json", [vp, p_vp], i32),
            ("folo_depth_free", [vp], None), ("folo_depth_predict_image", [vp, p_img, cp, pp_dep], i32),
            ("folo_depth_predict_file", [vp, cp, cp, pp_dep], i32), ("folo_depth_result_free", [p_dep], None),
            ("folo_tracker_new_kind", [i32, cp, p_vp], i32),
            ("folo_tracker_update_pixels", [vp, p_det, sz, p_img, pp_trk], i32),
        )
        for name, argtypes, restype in specs:
            try: fn = getattr(self._cdll, name)
            except AttributeError as exc:
                if name in _OPTIONAL:
                    setattr(self, name, None)
                    continue
                raise FoloLibraryNotFoundError(
                    f"loaded library {self.path} is missing required symbol `{name}`: it is older than this SDK, so build or install it again"
                ) from exc
            fn.argtypes, fn.restype = argtypes, restype
            setattr(self, name, self._in_one_process(fn) if name.endswith(_USES_THREADS) else fn)
        # None in a library from before this function, which still does everything else.
        self.folo_tracker_skip_frames: Any = getattr(self._cdll, "folo_tracker_skip_frames", None)
        if (skip := self.folo_tracker_skip_frames) is not None: skip.argtypes, skip.restype = [vp, i32], i32

    def _in_one_process(self, fn: Callable[..., int]) -> Callable[..., int]:
        def call(*args: Any) -> int:
            here = os.getpid()
            if _THREADS_OF.setdefault(self._cdll._handle, here) != here:
                raise _status_error(FoloStatus.NOT_SUPPORTED, _FORKED)
            return fn(*args)
        return call

    def check(self, rc: int) -> None:
        """Raises the matching :class:`FoloError` subclass if ``rc != FOLO_OK``."""
        if rc == FoloStatus.OK: return
        raw_msg, raw_code = self.folo_last_error(), self.folo_last_error_code()
        raise error_for_status(int(rc), raw_msg.decode("utf-8", errors="replace") if raw_msg else None, raw_code.decode("utf-8", errors="replace") if raw_code else None)

    def _checked_result(self, rc: int, ptr: Any, operation: str) -> Any:
        """Borrow a result inside its caller's matching try/finally free."""
        self.check(rc)
        if not ptr: raise _status_error(FoloStatus.INTERNAL, f"native {operation} returned NULL pointer")
        return ptr.contents

    def _call_json(self, fn: Callable[..., int], *args: Any) -> Dict[str, Any]:
        out = ctypes.c_void_p(); self.check(fn(*args, ctypes.byref(out)))
        return self.take_json(out)

    def take_text(self, ptr: ctypes.c_void_p) -> str:
        """Decodes and frees a heap-allocated UTF-8 string returned by FOLO."""
        if not ptr.value: raise error_for_status(int(FoloStatus.INTERNAL), "native FOLO call returned a NULL string")
        try: return ctypes.string_at(ptr.value).decode("utf-8")
        finally: self.folo_string_free(ptr)

    def take_json(self, ptr: ctypes.c_void_p) -> Dict[str, Any]:
        """:meth:`take_text` for a JSON object."""
        if not isinstance(data := json.loads(self.take_text(ptr)), dict):
            raise error_for_status(int(FoloStatus.INTERNAL), f"expected JSON object from native FOLO, got {type(data).__name__}")
        return data

    def version(self) -> str:
        raw = self.folo_version()
        return raw.decode("utf-8") if raw else ""


_LIB_LOCK = threading.Lock()
_LIB_CACHE: Dict[str, FoloLib] = {}


def get_lib(lib_path: Optional[PathLike] = None) -> FoloLib:
    """Returns a cached, ABI-verified :class:`FoloLib` instance."""
    resolved, _ = resolve_library_path(lib_path)
    with _LIB_LOCK:
        if resolved not in _LIB_CACHE:
            _LIB_CACHE[resolved] = FoloLib(resolved)
        return _LIB_CACHE[resolved]


# By identity, since a subclass may define ``__eq__``.
_LOCK_OWNERS: "weakref.WeakValueDictionary[int, Any]" = weakref.WeakValueDictionary()


def lock_of(owner: Any) -> Any:
    """A lock for ``owner._lock`` that is free again in a forked process. A thread that holds it is not there to give it back."""
    _LOCK_OWNERS[id(owner)] = owner
    return threading.RLock()


def _free_locks() -> None:
    global _LIB_LOCK
    _LIB_LOCK = threading.Lock()
    for owner in list(_LOCK_OWNERS.values()):
        if isinstance(owner, _NativeHandle) and (lock := getattr(owner, "_lock", None)) and not lock.acquire(blocking=False):
            owner._in_use_at_fork = True
        owner._lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_free_locks)


class _NativeHandle:
    """Shared lifetime of a detector or tracker, including partially initialized instances."""

    _in_use_at_fork = False  # By a thread that this process does not have. The library's own lock of it may stay taken.

    def __init__(self, lib: FoloLib, kind: str, free: Callable[[ctypes.c_void_p], None]) -> None:
        self._lock = lock_of(self)
        self._handle: Optional[ctypes.c_void_p] = None
        self._lib, self._kind, self._free, self._process = lib, kind, free, os.getpid()

    def _open(self, fn: Callable[..., int], *args: Any) -> None:
        handle = ctypes.c_void_p()
        self._lib.check(fn(*args, ctypes.byref(handle)))
        self._handle = handle

    def _require_handle_unlocked(self) -> ctypes.c_void_p:
        if self._handle is None or not self._handle.value:
            raise _status_error(FoloStatus.INVALID_HANDLE, f"{self._kind} handle has been closed")
        if self._in_use_at_fork:
            raise _status_error(FoloStatus.NOT_SUPPORTED, _IN_USE if self._kind == "Tracker" else _FORKED)
        return self._handle

    def __enter__(self: _H) -> _H:
        with self._lock:
            self._require_handle_unlocked()
        return self

    @property
    def closed(self) -> bool:
        """True if the native handle has been released."""
        return self._handle is None or not self._handle.value

    def close(self) -> None:
        """Releases the underlying native handle (idempotent)."""
        if (lock := getattr(self, "_lock", None)) is None:
            return
        with lock:
            handle, self._handle = self._handle, None
            # In a forked process it stays the parent's: a thread of the parent may have held a lock that freeing it waits for.
            if handle is not None and handle.value and self._process == os.getpid():
                self._free(handle)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None: self.close()
    def __del__(self) -> None:
        try: self.close()
        except Exception: pass
