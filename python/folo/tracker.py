"""Stateful ByteTrack multi-object tracker wrapper over ``folo-ffi``."""

from __future__ import annotations

import ctypes
import json
import os
import threading
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ._ffi import CFoloDetection, CFoloTrackList, FoloLib, encode_options_json, get_lib
from .errors import FoloInternalError, FoloInvalidConfigError, FoloInvalidHandleError, FoloStatus
from .types import DetectionBox, PredictionResult, TrackResult

PathLike = Union[str, os.PathLike[str]]
DetectionInput = Union[
    DetectionBox,
    Tuple[float, float, float, float, float, int],
    Mapping[str, Any],
]


_MAX_U32 = 0xFFFFFFFF


def _validate_class_id(raw_cls: Any) -> int:
    if isinstance(raw_cls, bool) or not isinstance(raw_cls, int) or raw_cls < 0 or raw_cls > _MAX_U32:
        raise FoloInvalidConfigError(
            f"detection class_id must be an integer in 0..={_MAX_U32}, got {raw_cls!r}",
            status=FoloStatus.INVALID_CONFIG,
            code="invalid_config",
        )
    return raw_cls


def _coerce_float_fields(x1: Any, y1: Any, x2: Any, y2: Any, score: Any) -> Tuple[float, float, float, float, float]:
    try:
        return (float(x1), float(y1), float(x2), float(y2), float(score))
    except (TypeError, ValueError) as exc:
        raise FoloInvalidConfigError(
            f"detection coordinates and score must be numeric: {exc}",
            status=FoloStatus.INVALID_CONFIG,
            code="invalid_config",
        ) from exc


def _coerce_detection(item: Any) -> Tuple[CFoloDetection, Optional[Tuple[int, str]]]:
    if isinstance(item, DetectionBox):
        cid = _validate_class_id(item.class_id)
        x1, y1, x2, y2, score = _coerce_float_fields(item.x1, item.y1, item.x2, item.y2, item.conf)
        name_hint = (cid, item.class_name) if item.class_name else None
        return (
            CFoloDetection(x1=x1, y1=y1, x2=x2, y2=y2, score=score, class_id=cid),
            name_hint,
        )

    if isinstance(item, Mapping):
        try:
            raw_x1 = item["x1"]
            raw_y1 = item["y1"]
            raw_x2 = item["x2"]
            raw_y2 = item["y2"]
            raw_score = item["score"] if "score" in item else item["conf"]
            raw_cls = item["class_id"] if "class_id" in item else item["class"]
        except (KeyError, TypeError) as exc:
            raise FoloInvalidConfigError(
                f"invalid detection mapping: {exc}",
                status=FoloStatus.INVALID_CONFIG,
                code="invalid_config",
            ) from exc
        cid = _validate_class_id(raw_cls)
        x1, y1, x2, y2, score = _coerce_float_fields(raw_x1, raw_y1, raw_x2, raw_y2, raw_score)
        cname = str(item.get("class_name") or item.get("name") or "")
        name_hint = (cid, cname) if cname else None
        return (
            CFoloDetection(x1=x1, y1=y1, x2=x2, y2=y2, score=score, class_id=cid),
            name_hint,
        )

    if isinstance(item, (tuple, list)) and len(item) == 6:
        raw_x1, raw_y1, raw_x2, raw_y2, raw_score, raw_cls = item
        cid = _validate_class_id(raw_cls)
        x1, y1, x2, y2, score = _coerce_float_fields(raw_x1, raw_y1, raw_x2, raw_y2, raw_score)
        return (
            CFoloDetection(x1=x1, y1=y1, x2=x2, y2=y2, score=score, class_id=cid),
            None,
        )

    raise FoloInvalidConfigError(
        f"unsupported detection entry {type(item).__name__!r}; expected DetectionBox, "
        "(x1, y1, x2, y2, score, class_id) tuple, or dict",
        status=FoloStatus.INVALID_CONFIG,
        code="invalid_config",
    )


class Tracker:
    """Stateful ByteTrack multi-object tracker backed by ``folo-ffi``.

    Feed :class:`folo.PredictionResult` objects directly from :meth:`folo.Detector.predict`
    (or sequences of :class:`folo.DetectionBox` / tuples / dicts) to :meth:`update`.
    """

    def __init__(
        self,
        *,
        high_thresh: Optional[float] = None,
        low_thresh: Optional[float] = None,
        new_track_thresh: Optional[float] = None,
        match_iou: Optional[float] = None,
        second_match_iou: Optional[float] = None,
        tentative_match_iou: Optional[float] = None,
        track_buffer: Optional[int] = None,
        min_hits: Optional[int] = None,
        class_aware: Optional[bool] = None,
        lib: Optional[PathLike] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._handle: Optional[ctypes.c_void_p] = None
        self._lib: FoloLib = get_lib(lib)
        self._known_names: Dict[int, str] = {}

        opts: Dict[str, Any] = {}
        if high_thresh is not None:
            opts["high_thresh"] = high_thresh
        if low_thresh is not None:
            opts["low_thresh"] = low_thresh
        if new_track_thresh is not None:
            opts["new_track_thresh"] = new_track_thresh
        if match_iou is not None:
            opts["match_iou"] = match_iou
        if second_match_iou is not None:
            opts["second_match_iou"] = second_match_iou
        if tentative_match_iou is not None:
            opts["tentative_match_iou"] = tentative_match_iou
        if track_buffer is not None:
            opts["track_buffer"] = track_buffer
        if min_hits is not None:
            opts["min_hits"] = min_hits
        if class_aware is not None:
            opts["class_aware"] = class_aware
        opts_bytes = encode_options_json(opts)

        handle = ctypes.c_void_p()
        rc = self._lib.folo_tracker_new(opts_bytes, ctypes.byref(handle))
        self._lib.check(rc)
        self._handle = handle

    def _require_handle_unlocked(self) -> ctypes.c_void_p:
        if self._handle is None or not self._handle.value:
            raise FoloInvalidHandleError(
                "Tracker handle has been closed",
                status=FoloStatus.INVALID_HANDLE,
                code="invalid_handle",
            )
        return self._handle

    @property
    def closed(self) -> bool:
        """``True`` if :meth:`close` has been called and the native handle was freed."""
        return self._handle is None or not self._handle.value

    def close(self) -> None:
        """Releases the underlying native tracker handle (idempotent)."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            handle = self._handle
            self._handle = None
            if handle is not None and handle.value:
                lib = getattr(self, "_lib", None)
                if lib is not None:
                    lib.folo_tracker_free(handle)

    def __enter__(self) -> Tracker:
        with self._lock:
            self._require_handle_unlocked()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def update(
        self,
        detections: Union[PredictionResult, Iterable[DetectionInput]],
        *,
        class_names: Optional[Union[Sequence[str], Mapping[int, str]]] = None,
    ) -> TrackResult:
        """Advances ByteTrack by one frame and returns the confirmed active tracks."""
        if isinstance(detections, (str, bytes, bytearray, memoryview, Mapping)):
            raise FoloInvalidConfigError(
                "Tracker.update expects a PredictionResult or an iterable of detections",
                status=FoloStatus.INVALID_CONFIG,
                code="invalid_config",
            )
        if class_names is not None and isinstance(class_names, (str, bytes, bytearray)):
            raise FoloInvalidConfigError(
                "class_names must be a sequence of names or a {class_id: name} mapping, not a str/bytes",
                status=FoloStatus.INVALID_CONFIG,
                code="invalid_config",
            )
        items: Iterable[Any] = detections.boxes if isinstance(detections, PredictionResult) else detections
        c_dets: List[CFoloDetection] = []
        frame_names: Dict[int, str] = {}
        for item in items:
            c_det, name_hint = _coerce_detection(item)
            c_dets.append(c_det)
            if name_hint is not None:
                frame_names[name_hint[0]] = name_hint[1]

        with self._lock:
            handle = self._require_handle_unlocked()
            self._known_names.update(frame_names)
            count = len(c_dets)
            tracks_ptr = ctypes.POINTER(CFoloTrackList)()
            if count == 0:
                rc = self._lib.folo_tracker_update(handle, None, 0, ctypes.byref(tracks_ptr))
            else:
                arr = (CFoloDetection * count)(*c_dets)
                rc = self._lib.folo_tracker_update(handle, arr, count, ctypes.byref(tracks_ptr))
            try:
                self._lib.check(rc)
                if not tracks_ptr:
                    raise FoloInternalError(
                        "native tracker update returned NULL pointer",
                        status=FoloStatus.INTERNAL,
                        code="internal",
                    )
                tl = tracks_ptr.contents
                raw_json_bytes = tl.json
                parsed: Dict[str, Any] = (
                    json.loads(raw_json_bytes.decode("utf-8")) if raw_json_bytes else {}
                )
                n_tracks = int(tl.count)
                boxes: List[DetectionBox] = []
                if n_tracks > 0:
                    arr_ptr = tl.tracks
                    for i in range(n_tracks):
                        t = arr_ptr[i]
                        cid = int(t.class_id)
                        cname = self._resolve_class_name(cid, class_names)
                        boxes.append(
                            DetectionBox(
                                x1=float(t.x1),
                                y1=float(t.y1),
                                x2=float(t.x2),
                                y2=float(t.y2),
                                conf=float(t.score),
                                class_id=cid,
                                class_name=cname,
                                track_id=int(t.track_id),
                                age=int(t.age),
                                hits=int(t.hits),
                            )
                        )
                return TrackResult(
                    frame_id=int(tl.frame_id),
                    active_count=int(parsed.get("active_count", n_tracks)),
                    lost_count=int(parsed.get("lost_count", 0)),
                    tracks=tuple(boxes),
                    raw_json=parsed,
                )
            finally:
                if tracks_ptr:
                    self._lib.folo_track_list_free(tracks_ptr)

    def _resolve_class_name(
        self,
        class_id: int,
        class_names: Optional[Union[Sequence[str], Mapping[int, str]]],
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
            handle = self._require_handle_unlocked()
            rc = self._lib.folo_tracker_reset(handle)
            self._lib.check(rc)
            self._known_names.clear()
