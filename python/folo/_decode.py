"""Native results to SDK dataclasses: C arrays unpacked with ``struct``, and JSON parsed only when it is read."""

from __future__ import annotations

import ctypes
import json
import struct
from functools import lru_cache
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

from .types import DetectionBox, EffectiveInference, PredictionResult, Timing, TrackResult

# Layouts of the structs in ``crates/folo-ffi/include/folo.h`` (``_ffi.py`` declares the same ones for ``ctypes``).
PREDICTION = struct.Struct("@IIPN4dP")
DETECTION = struct.Struct("@5fI")
TRACK = struct.Struct("@QIII5f")

_new = object.__new__


class _Metadata(NamedTuple):
    """What a prediction's JSON says besides its boxes and timing: the same for every frame of a loop."""

    device: str
    precision: str
    effective: EffectiveInference
    iou_rank_blend: Optional[float]


def _metadata(parsed: Dict[str, Any]) -> _Metadata:
    blend = parsed.get("iou_rank_blend")
    return _Metadata(
        str(parsed.get("device", "")), str(parsed.get("precision", "")),
        EffectiveInference.from_dict(parsed.get("effective") or {}), float(blend) if blend is not None else None,
    )


@lru_cache(maxsize=32)
def _metadata_of_tail(tail: bytes) -> _Metadata:
    return _metadata(json.loads(b"{" + tail))


def prediction_metadata(raw: bytes) -> _Metadata:
    """Reads the fields after ``"timing"`` without parsing the boxes before it, or parses everything if it must.

    A quote inside a JSON string is always escaped, so the unescaped ``],"timing":{`` can only be the end of the
    top-level ``boxes``, whatever the class names hold.
    """
    if (timing := raw.rfind(b'],"timing":{')) >= 0:
        end = raw.find(b"}", timing)
        if end >= 0 and raw.startswith(b',"device":', end + 1):
            return _metadata_of_tail(raw[end + 2 :])
    return _metadata(json.loads(raw))


def _boxes(address: int, count: int, classes: Tuple[str, ...], raw: bytes) -> Tuple[DetectionBox, ...]:
    if not count:
        return ()
    known, boxes, named = len(classes), [], None
    for x1, y1, x2, y2, score, class_id in DETECTION.iter_unpack(ctypes.string_at(address, count * DETECTION.size)):
        box = _new(DetectionBox)
        # What the frozen dataclass's own __init__ stores, without a call per field.
        fields = box.__dict__
        fields["x1"], fields["y1"], fields["x2"], fields["y2"] = x1, y1, x2, y2
        fields["conf"], fields["class_id"] = score, class_id
        if class_id < known:
            fields["class_name"] = classes[class_id]
        else:
            if named is None:
                named = _json_boxes(raw)
            fields["class_name"] = _json_name(named, len(boxes))
        fields["track_id"] = fields["age"] = fields["hits"] = None
        boxes.append(box)
    return tuple(boxes)


def _json_boxes(raw: bytes) -> List[Any]:
    boxes = json.loads(raw).get("boxes")
    return boxes if isinstance(boxes, list) else []


def _json_name(boxes: List[Any], index: int) -> str:
    """The name the native library gave box ``index``, for a class outside the checkpoint's class list."""
    entry = boxes[index] if index < len(boxes) else None
    return str(entry.get("name", "")) if isinstance(entry, dict) else ""


def decode_prediction(prediction: Tuple[Any, ...], classes: Tuple[str, ...]) -> PredictionResult:
    """Copies one ``FoloPrediction``, unpacked with :data:`PREDICTION`, out of native memory."""
    width, height, detections, count, preprocess, inference, postprocess, total, text = prediction
    raw = ctypes.string_at(text) if text else b"{}"
    meta = prediction_metadata(raw)
    return PredictionResult._with_json(
        raw, width=width, height=height, boxes=_boxes(detections, count, classes, raw),
        timing=Timing(preprocess, inference, postprocess, total), device=meta.device, precision=meta.precision,
        effective=meta.effective, iou_rank_blend=meta.iou_rank_blend, class_names=classes,
    )


def _track_counts(raw: bytes, active: int) -> Tuple[int, int]:
    # The counts come before the track array, whose entries hold only numbers.
    head, found, _ = raw.partition(b',"tracks":[')
    counts = json.loads(head + b"}") if found else {}
    if "active_count" not in counts or "lost_count" not in counts:
        counts = json.loads(raw)
    return int(counts.get("active_count", active)), int(counts.get("lost_count", 0))


def decode_tracks(
    address: int, count: int, frame_id: int, raw: bytes, name_of: Callable[[int], str],
    class_names: Union[Sequence[str], Mapping[int, str]] = (),
) -> TrackResult:
    """Copies a ``FoloTrackList`` out of native memory, naming each class once with ``name_of``."""
    active_count, lost_count = _track_counts(raw, count)
    tracks: List[DetectionBox] = []
    names: Dict[int, str] = {}
    native = ctypes.string_at(address, count * TRACK.size) if count else b""
    for track_id, age, hits, class_id, score, x1, y1, x2, y2 in TRACK.iter_unpack(native):
        if (name := names.get(class_id)) is None:
            name = names[class_id] = name_of(class_id)
        box = _new(DetectionBox)
        fields = box.__dict__
        fields["x1"], fields["y1"], fields["x2"], fields["y2"] = x1, y1, x2, y2
        fields["conf"], fields["class_id"], fields["class_name"] = score, class_id, name
        fields["track_id"], fields["age"], fields["hits"] = track_id, age, hits
        tracks.append(box)
    return TrackResult._with_json(
        raw, frame_id=frame_id, active_count=active_count, lost_count=lost_count, tracks=tuple(tracks), class_names=class_names,
    )
