"""Stateful multi-object trackers over ``folo-ffi``: ByteTrack, BoT-SORT and OC-SORT."""

from __future__ import annotations

import ctypes
import struct
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ._decode import DETECTION, decode_tracks
from ._ffi import (
    CFoloDetection, CFoloTrackList, PathLike, _MAX_U32, _NativeHandle,
    _is_strict_int, _options, _require_bool, encode_options_json, get_lib,
)
from ._images import FileImageSource, MemoryImageSource, normalize_source
from .errors import _invalid_config
from .types import DetectionBox, PoseResult, PredictionResult, SegmentResult, TrackResult

#: The trackers by name, with their ``FoloTrackerKind``.
_KINDS = {"bytetrack": 0, "botsort": 1, "ocsort": 2}
_FLOAT, _FLOAT_BITS = struct.Struct("=f"), struct.Struct("=I")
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


def _tell_apart(packed: List[bytes], boxes: Sequence[DetectionBox]) -> Dict[float, DetectionBox]:
    """The detections by their scores, which a track repeats from the one that it was matched to.

    Where scores are equal, those in ``packed`` move apart by the smallest step there is, 0.00000006 or less. They go up,
    so that no threshold turns one away, or down from 1. Their order stays the one in which the trackers sort them.
    """
    rows = [DETECTION.unpack(row) for row in packed]
    if len({row[4] for row in rows}) < len(rows):
        # Trackers take the best first, then the lowest class and corners. Next to each other as floats is as integers too.
        order = sorted((i for i, row in enumerate(rows) if row[4] >= 0), key=lambda i: (-rows[i][4], rows[i][5], rows[i][:4]))
        bits = {i: _FLOAT_BITS.unpack(_FLOAT.pack(rows[i][4]))[0] for i in order}
        least, most = 0, max(_FLOAT_BITS.unpack(_FLOAT.pack(1.0))[0], *bits.values())
        for i in reversed(order):
            bits[i] = max(bits[i], least)
            least = bits[i] + 1
        for i in order:
            bits[i] = min(bits[i], most)
            most = bits[i] - 1
            rows[i] = (*rows[i][:4], _FLOAT.unpack(_FLOAT_BITS.pack(bits[i]))[0], rows[i][5])
            packed[i] = DETECTION.pack(*rows[i])
    return {row[4]: box for row, box in zip(rows, boxes)}


def _matched(result: TrackResult, known: Mapping[float, DetectionBox]) -> TrackResult:
    """The tracks with the scores that their detections really have. ``Results`` finds those in ``_matched``."""
    found = tuple(known.get(track.conf) for track in result.tracks)
    tracks = tuple(track if box is None or box.conf == track.conf else replace(track, conf=box.conf) for track, box in zip(result.tracks, found))
    result.__dict__.update(tracks=tracks, _matched=found)
    return result


def tracker_kind(kind: Any) -> str:
    """``kind`` when it names a tracker, or a clear error."""
    if not isinstance(kind, str) or kind not in _KINDS:
        raise _invalid_config(f"tracker must be one of {', '.join(_KINDS)}, got {kind!r}")
    return kind


class Tracker(_NativeHandle):
    """Follows objects from frame to frame by their boxes, and by the frame's pixels when it has a use for them.

    ``kind`` is the algorithm:

    - ``"bytetrack"``: the fastest, for a camera that stands still.
    - ``"botsort"``: for a camera that moves, which it finds in the pixels (``gmc``). ``with_reid=True`` also compares what
      objects look like.
    - ``"ocsort"``: for objects that turn, cross and disappear for a while. ``gmc="sparse_block_flow"`` makes it follow the
      camera too.
    """

    def __init__(
        self, kind: str = "bytetrack", *, high_thresh: Optional[float] = None, low_thresh: Optional[float] = None,
        new_track_thresh: Optional[float] = None, match_iou: Optional[float] = None,
        second_match_iou: Optional[float] = None, tentative_match_iou: Optional[float] = None,
        track_buffer: Optional[int] = None, min_hits: Optional[int] = None,
        class_aware: Optional[bool] = None, gmc: Optional[str] = None, fuse_score: Optional[bool] = None,
        with_reid: Optional[bool] = None, proximity_iou: Optional[float] = None, appearance_dist: Optional[float] = None,
        appearance_momentum: Optional[float] = None, duplicate_iou: Optional[float] = None, delta_t: Optional[int] = None,
        inertia: Optional[float] = None, use_low_scores: Optional[bool] = None, lib: Optional[PathLike] = None,
    ) -> None:
        """Every tracker takes the options up to ``class_aware``. OC-SORT has no use for some of them.

        BoT-SORT also takes ``gmc``, ``fuse_score``, ``with_reid``, ``proximity_iou``, ``appearance_dist``,
        ``appearance_momentum`` and ``duplicate_iou``, and OC-SORT ``gmc``, ``delta_t``, ``inertia`` and ``use_low_scores``.
        An option of another tracker is an error.
        """
        self._algorithm = tracker_kind(kind)
        native = get_lib(lib)
        super().__init__(native, "Tracker", native.folo_tracker_free)
        self._known_names: Dict[int, str] = {}
        opts = _options(
            high_thresh=high_thresh, low_thresh=low_thresh, new_track_thresh=new_track_thresh,
            match_iou=match_iou, second_match_iou=second_match_iou, tentative_match_iou=tentative_match_iou,
            track_buffer=track_buffer, min_hits=min_hits, class_aware=class_aware, gmc=gmc, fuse_score=fuse_score,
            with_reid=with_reid, proximity_iou=proximity_iou, appearance_dist=appearance_dist,
            appearance_momentum=appearance_momentum, duplicate_iou=duplicate_iou, delta_t=delta_t, inertia=inertia,
            use_low_scores=use_low_scores,
        )
        self._open(self._lib.folo_tracker_new_kind, _KINDS[kind], encode_options_json(opts))
        # The library accepted the options, so each of them belongs to this kind.
        self._uses_frames = bool(with_reid) or (gmc or ("sparse_block_flow" if kind == "botsort" else "none")) != "none"

    @property
    def kind(self) -> str:
        """The algorithm: ``bytetrack``, ``botsort`` or ``ocsort``."""
        return self._algorithm

    @property
    def uses_frames(self) -> bool:
        """Whether :meth:`update` gets better with the frame's pixels. A ``frame`` is not looked at otherwise."""
        return self._uses_frames

    def _frame(self, frame: Any, bgr: bool, detections: Any) -> Optional[MemoryImageSource]:
        """The pixels for the native tracker, borrowed when they are in memory already."""
        _require_bool(bgr, name="bgr")
        if frame is None or not self._uses_frames:
            return None
        image = normalize_source(frame, bgr=bgr)
        if isinstance(image, FileImageSource):
            from ._draw import open_rgb

            image = normalize_source(open_rgb(image.path, purpose=f"{self._algorithm} reads frames from files, which"))
        assert isinstance(image, MemoryImageSource)
        if isinstance(detections, PredictionResult) and (image.width, image.height) != (detections.width, detections.height):
            raise _invalid_config(
                f"the frame has {image.width}x{image.height} pixels, but its detections are from an image of "
                f"{detections.width}x{detections.height}"
            )
        return image

    def update(
        self, detections: Union[PredictionResult, Iterable[DetectionInput]], *,
        class_names: Optional[Union[Sequence[str], Mapping[int, str]]] = None, frame: Any = None, bgr: bool = False,
    ) -> TrackResult:
        """Advances the tracker by one frame and returns the confirmed active tracks.

        ``frame`` is the image that the detections come from, as :meth:`folo.Detector.predict` takes it, and ``bgr=True``
        says that it has blue first. BoT-SORT needs it to follow the camera and to compare appearance: without it, that
        frame is matched by its boxes alone. See :attr:`uses_frames`.
        """
        if isinstance(detections, (str, bytes, bytearray, memoryview, Mapping)):
            raise _invalid_config("Tracker.update expects a PredictionResult or an iterable of detections")
        if class_names is not None and isinstance(class_names, (str, bytes, bytearray)):
            raise _invalid_config("class_names must be a sequence of names or a {class_id: name} mapping, not a str/bytes")
        items: Iterable[Any] = detections.boxes if isinstance(detections, PredictionResult) else detections
        known = class_names if class_names is not None else detections.class_names if isinstance(detections, PredictionResult) else ()
        frame_names: Dict[int, str] = {}
        packed = [_pack_detection(item, frame_names) for item in items]
        # Which mask or keypoints a track has depends on its detection. The library does not say which one that is.
        apart = _tell_apart(packed, detections.boxes) if isinstance(detections, (SegmentResult, PoseResult)) else None
        image = self._frame(frame, bgr, detections)

        with self._lock:
            handle = self._require_handle_unlocked()
            self._known_names.update(frame_names)
            count, tracks_ptr = len(packed), ctypes.POINTER(CFoloTrackList)()
            arr = (CFoloDetection * count).from_buffer_copy(b"".join(packed)) if count else None
            if image is None:
                rc = self._lib.folo_tracker_update(handle, arr, count, ctypes.byref(tracks_ptr))
            else:
                rc = self._lib.folo_tracker_update_pixels(handle, arr, count, ctypes.byref(image.to_c_view()), ctypes.byref(tracks_ptr))
            try:
                tl = self._lib._checked_result(rc, tracks_ptr, "tracker update")
                result = decode_tracks(
                    ctypes.cast(tl.tracks, ctypes.c_void_p).value or 0, tl.count, tl.frame_id, tl.json or b"{}",
                    lambda class_id: self._resolve_class_name(class_id, class_names), known,
                )
                return result if apart is None else _matched(result, apart)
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
