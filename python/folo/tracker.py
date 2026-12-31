"""Stateful ByteTrack multi-object tracker wrapper over ``folo-ffi``."""

from __future__ import annotations

import ctypes
import struct
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from ._decode import DETECTION, decode_tracks
from ._ffi import (
    CFoloDetection, CFoloTrackList, PathLike, _MAX_U32, _NativeHandle,
    _is_strict_int, _options, encode_options_json, get_lib,
)
from .errors import _invalid_config
from .types import DetectionBox, PredictionResult, TrackResult

DetectionInput = Union[DetectionBox, Tuple[float, float, float, float, float, int], Mapping[str, Any]]


def _native_detection(x1: Any, y1: Any, x2: Any, y2: Any, score: Any, cid: Any) -> CFoloDetection:
    if not _is_strict_int(cid) or cid < 0 or cid > _MAX_U32:
        raise _invalid_config(f"detection class_id must be an integer in 0..={_MAX_U32}, got {cid!r}")
    try:
        coords = float(x1), float(y1), float(x2), float(y2), float(score)
    except (TypeError, ValueError) as exc:
        raise _invalid_config(f"detection coordinates and score must be numeric: {exc}") from exc
    return CFoloDetection(*coords, cid)


def _pack_detection(item: Any, names: Dict[int, str]) -> bytes:
    """One detection as the bytes of a ``FoloDetection``, recording its class name."""
    if type(item) is DetectionBox and type(class_id := item.class_id) is int:
        try: packed = DETECTION.pack(item.x1, item.y1, item.x2, item.y2, item.conf, class_id)
        except (struct.error, OverflowError, TypeError): pass  # Converted or rejected by the checks below.
        else:
            if item.class_name:
                names[class_id] = item.class_name
            return packed
    return bytes(_coerce_detection(item, names))


def _coerce_detection(item: Any, names: Dict[int, str]) -> CFoloDetection:
    if isinstance(item, DetectionBox):
        det, name = _native_detection(item.x1, item.y1, item.x2, item.y2, item.conf, item.class_id), item.class_name
    elif isinstance(item, Mapping):
        try:
            det = _native_detection(
                item["x1"], item["y1"], item["x2"], item["y2"],
                item["score"] if "score" in item else item["conf"],
                item["class_id"] if "class_id" in item else item["class"],
            )
        except (KeyError, TypeError) as exc:
            raise _invalid_config(f"invalid detection mapping: {exc}") from exc
        name = str(item.get("class_name") or item.get("name") or "")
    elif isinstance(item, (tuple, list)) and len(item) == 6:
        return _native_detection(*item)
    else:
        raise _invalid_config(
            f"unsupported detection entry {type(item).__name__!r}; expected DetectionBox, "
            "(x1, y1, x2, y2, score, class_id) tuple, or dict"
        )
    if name:
        names[det.class_id] = name
    return det


class Tracker(_NativeHandle):
    """Stateful ByteTrack multi-object tracker backed by ``folo-ffi``."""

    def __init__(
        self, *, high_thresh: Optional[float] = None, low_thresh: Optional[float] = None,
        new_track_thresh: Optional[float] = None, match_iou: Optional[float] = None,
        second_match_iou: Optional[float] = None, tentative_match_iou: Optional[float] = None,
        track_buffer: Optional[int] = None, min_hits: Optional[int] = None,
        class_aware: Optional[bool] = None, lib: Optional[PathLike] = None,
    ) -> None:
        native = get_lib(lib)
        super().__init__(native, "Tracker", native.folo_tracker_free)
        self._known_names: Dict[int, str] = {}
        opts = _options(
            high_thresh=high_thresh, low_thresh=low_thresh, new_track_thresh=new_track_thresh,
            match_iou=match_iou, second_match_iou=second_match_iou, tentative_match_iou=tentative_match_iou,
            track_buffer=track_buffer, min_hits=min_hits, class_aware=class_aware,
        )
        self._open(self._lib.folo_tracker_new, encode_options_json(opts))

    def update(
        self, detections: Union[PredictionResult, Iterable[DetectionInput]], *,
        class_names: Optional[Union[Sequence[str], Mapping[int, str]]] = None,
    ) -> TrackResult:
        """Advances ByteTrack by one frame and returns the confirmed active tracks."""
        if isinstance(detections, (str, bytes, bytearray, memoryview, Mapping)):
            raise _invalid_config("Tracker.update expects a PredictionResult or an iterable of detections")
        if class_names is not None and isinstance(class_names, (str, bytes, bytearray)):
            raise _invalid_config("class_names must be a sequence of names or a {class_id: name} mapping, not a str/bytes")
        items: Iterable[Any] = detections.boxes if isinstance(detections, PredictionResult) else detections
        known = class_names if class_names is not None else detections.class_names if isinstance(detections, PredictionResult) else ()
        frame_names: Dict[int, str] = {}
        packed = [_pack_detection(item, frame_names) for item in items]

        with self._lock:
            handle = self._require_handle_unlocked()
            self._known_names.update(frame_names)
            count, tracks_ptr = len(packed), ctypes.POINTER(CFoloTrackList)()
            arr = (CFoloDetection * count).from_buffer_copy(b"".join(packed)) if count else None
            rc = self._lib.folo_tracker_update(handle, arr, count, ctypes.byref(tracks_ptr))
            try:
                tl = self._lib._checked_result(rc, tracks_ptr, "tracker update")
                return decode_tracks(
                    ctypes.cast(tl.tracks, ctypes.c_void_p).value or 0, tl.count, tl.frame_id, tl.json or b"{}",
                    lambda class_id: self._resolve_class_name(class_id, class_names), known,
                )
            finally:
                if tracks_ptr:
                    self._lib.folo_track_list_free(tracks_ptr)

    def _resolve_class_name(
        self, class_id: int, class_names: Optional[Union[Sequence[str], Mapping[int, str]]],
    ) -> str:
        if class_names is not None:
            if isinstance(class_names, Mapping):
                if class_id in class_names:
                    return str(class_names[class_id])
            elif 0 <= class_id < len(class_names):
                return str(class_names[class_id])
        return self._known_names.get(class_id, "")

    def reset(self) -> None:
        """Clears all active, tentative, and coasting tracks and resets frame/track ID counters."""
        with self._lock:
            self._lib.check(self._lib.folo_tracker_reset(self._require_handle_unlocked()))
            self._known_names.clear()
