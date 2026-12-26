"""Stateful ByteTrack multi-object tracker wrapper over ``folo-ffi``."""

from __future__ import annotations

import ctypes
import json
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ._ffi import CFoloDetection, CFoloTrackList, _NativeHandle, _options, encode_options_json, get_lib
from .errors import _invalid_config
from .types import DetectionBox, PredictionResult, TrackResult

PathLike = Union[str, os.PathLike[str]]
DetectionInput = Union[
    DetectionBox,
    Tuple[float, float, float, float, float, int],
    Mapping[str, Any],
]


_MAX_U32 = 0xFFFFFFFF


def _native_detection(x1: Any, y1: Any, x2: Any, y2: Any, score: Any, cid: Any) -> CFoloDetection:
    if isinstance(cid, bool) or not isinstance(cid, int) or cid < 0 or cid > _MAX_U32:
        raise _invalid_config(f"detection class_id must be an integer in 0..={_MAX_U32}, got {cid!r}")
    try:
        coords = float(x1), float(y1), float(x2), float(y2), float(score)
    except (TypeError, ValueError) as exc:
        raise _invalid_config(f"detection coordinates and score must be numeric: {exc}") from exc
    return CFoloDetection(*coords, cid)


def _coerce_detection(item: Any, names: Dict[int, str]) -> CFoloDetection:
    if isinstance(item, DetectionBox):
        det = _native_detection(item.x1, item.y1, item.x2, item.y2, item.conf, item.class_id)
        name = item.class_name
    elif isinstance(item, Mapping):
        try:
            x1, y1, x2, y2 = item["x1"], item["y1"], item["x2"], item["y2"]
            raw_score = item["score"] if "score" in item else item["conf"]
            raw_cls = item["class_id"] if "class_id" in item else item["class"]
        except (KeyError, TypeError) as exc:
            raise _invalid_config(f"invalid detection mapping: {exc}") from exc
        det = _native_detection(x1, y1, x2, y2, raw_score, raw_cls)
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
        native = get_lib(lib)
        super().__init__(native, "Tracker", native.folo_tracker_free)
        self._known_names: Dict[int, str] = {}

        opts = _options(
            high_thresh=high_thresh, low_thresh=low_thresh, new_track_thresh=new_track_thresh,
            match_iou=match_iou, second_match_iou=second_match_iou, tentative_match_iou=tentative_match_iou,
            track_buffer=track_buffer, min_hits=min_hits, class_aware=class_aware,
        )
        opts_bytes = encode_options_json(opts)

        handle = ctypes.c_void_p()
        rc = self._lib.folo_tracker_new(opts_bytes, ctypes.byref(handle))
        self._lib.check(rc)
        self._handle = handle

    def __enter__(self) -> Tracker:
        with self._lock:
            self._require_handle_unlocked()
        return self

    def update(
        self,
        detections: Union[PredictionResult, Iterable[DetectionInput]],
        *,
        class_names: Optional[Union[Sequence[str], Mapping[int, str]]] = None,
    ) -> TrackResult:
        """Advances ByteTrack by one frame and returns the confirmed active tracks."""
        if isinstance(detections, (str, bytes, bytearray, memoryview, Mapping)):
            raise _invalid_config("Tracker.update expects a PredictionResult or an iterable of detections")
        if class_names is not None and isinstance(class_names, (str, bytes, bytearray)):
            raise _invalid_config(
                "class_names must be a sequence of names or a {class_id: name} mapping, not a str/bytes"
            )
        items: Iterable[Any] = detections.boxes if isinstance(detections, PredictionResult) else detections
        frame_names: Dict[int, str] = {}
        c_dets = [_coerce_detection(item, frame_names) for item in items]

        with self._lock:
            handle = self._require_handle_unlocked()
            self._known_names.update(frame_names)
            count = len(c_dets)
            tracks_ptr = ctypes.POINTER(CFoloTrackList)()
            arr = (CFoloDetection * count)(*c_dets) if count else None
            rc = self._lib.folo_tracker_update(handle, arr, count, ctypes.byref(tracks_ptr))
            try:
                tl = self._lib._checked_result(rc, tracks_ptr, "tracker update")
                raw = tl.json
                parsed: Dict[str, Any] = json.loads(raw.decode("utf-8")) if raw else {}
                boxes: List[DetectionBox] = []
                tracks = tl.tracks
                for i in range(tl.count):
                    t = tracks[i]
                    cid = t.class_id
                    name = self._resolve_class_name(cid, class_names)
                    boxes.append(
                        DetectionBox(
                            t.x1, t.y1, t.x2, t.y2, t.score, cid, name,
                            track_id=t.track_id, age=t.age, hits=t.hits,
                        )
                    )
                return TrackResult(
                    frame_id=tl.frame_id,
                    active_count=int(parsed.get("active_count", tl.count)),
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
