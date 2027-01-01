"""Native results to SDK dataclasses: C arrays unpacked with ``struct``, and JSON parsed only when it is read."""

from __future__ import annotations

import ctypes
import json
import struct
from functools import lru_cache
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Type, TypeVar, Union

from .maps import ClassMap, DepthMap, NativeValues, Owner
from .types import (
    ClassifyResult, ClassScore, ClassShare, DepthResult, DetectionBox, EffectiveInference, InstanceMask, ObbResult, OrientedBox,
    PoseResult, PredictionResult, SegmentResult, SemsegResult, Timing, TrackResult,
)

# Layouts of the structs in ``crates/folo-ffi/include/folo.h`` (``_ffi.py`` declares the same ones for ``ctypes``).
PREDICTION = struct.Struct("@IIPN4dP")
DETECTION = struct.Struct("@5fI")
TRACK = struct.Struct("@QIII5f")
SEGMENT_RESULT = struct.Struct("@IIPPNPNI4dP")
MASK = struct.Struct("@4INQP")
POSE_RESULT = struct.Struct("@IIPNPII4dP")
CLASSIFY_RESULT = struct.Struct("@IIPNPN4dP")
CLASS_SCORE = struct.Struct("@IfP")
OBB_RESULT = PREDICTION
OBB = struct.Struct("@14fI")
SEMSEG_RESULT = struct.Struct("@IIPNPN4dP")
CLASS_SHARE = struct.Struct("@IQdP")
DEPTH_RESULT = struct.Struct("@IIPN3f4dP")

_P = TypeVar("_P", bound=PredictionResult)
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

    A quote inside a JSON string is always escaped, so the unescaped ``,"timing":{`` can only be the top-level key after
    ``boxes``, whatever the class names hold.
    """
    if (timing := raw.rfind(b',"timing":{')) >= 0:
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


def _with_more(prediction: PredictionResult, kind: Type[_P], **fields: Any) -> _P:
    """A new prediction of ``kind`` with other or more ``fields``."""
    result = _new(kind)
    result.__dict__.update(prediction.__dict__, **fields)
    return result


def decode_segments(result: Tuple[Any, ...], classes: Tuple[str, ...], polygons: bool) -> SegmentResult:
    """Copies a ``FoloSegmentResult`` with masks of one bit per pixel, unpacked with :data:`SEGMENT_RESULT`.

    ``polygons`` says whether it was asked for outlines: without any object, the JSON looks the same.
    """
    width, height, detections, table, count, start, size, _, *timing, text = result
    pixels = ctypes.string_at(start, size) if size else b""
    masks = []
    for x, y, w, h, stride, area, data in MASK.iter_unpack(ctypes.string_at(table, count * MASK.size) if count else b""):
        first = data - start if data else 0
        masks.append(InstanceMask(x, y, w, h, area, pixels[first : first + stride * h]))
    found = _with_more(decode_prediction((width, height, detections, count, *timing, text), classes), SegmentResult, masks=tuple(masks))
    if not polygons:
        found.__dict__["_polygons"] = None
    return found


def decode_poses(result: Tuple[Any, ...], classes: Tuple[str, ...], kpt_shape: Tuple[int, int]) -> PoseResult:
    """Copies a ``FoloPoseResult``, unpacked with :data:`POSE_RESULT`, out of native memory."""
    width, height, detections, count, start, per_object, stride, *timing, text = result
    total = count * per_object * stride
    values = struct.unpack(f"@{total}f", ctypes.string_at(start, total * 4)) if total else ()
    points = [values[i : i + 3] for i in range(0, total, stride)] if total else []
    keypoints = tuple(tuple(points[i * per_object : (i + 1) * per_object]) for i in range(count))
    found = decode_prediction((width, height, detections, count, *timing, text), classes)
    return _with_more(found, PoseResult, keypoints=keypoints, kpt_shape=kpt_shape)


def decode_classes(result: Tuple[Any, ...], classes: Tuple[str, ...]) -> ClassifyResult:
    """Copies a ``FoloClassifyResult``, unpacked with :data:`CLASSIFY_RESULT`, out of native memory."""
    width, height, table, named, scores, count, *timing, text = result
    raw = ctypes.string_at(text) if text else b"{}"
    meta = prediction_metadata(raw)
    top = [
        ClassScore(class_id, score, classes[class_id])
        for class_id, score, _ in CLASS_SCORE.iter_unpack(ctypes.string_at(table, named * CLASS_SCORE.size) if named else b"")
    ]
    probs = struct.unpack(f"@{count}f", ctypes.string_at(scores, count * 4)) if count else ()
    return ClassifyResult._with_json(
        raw, width=width, height=height, top=tuple(top), probs=probs,
        timing=Timing(*timing), device=meta.device, precision=meta.precision, effective=meta.effective, class_names=classes,
    )


def decode_obb(result: Tuple[Any, ...], classes: Tuple[str, ...]) -> ObbResult:
    """Copies a ``FoloObbResult``, unpacked with :data:`OBB_RESULT`, out of native memory."""
    width, height, detections, count, *timing, text = result
    boxes: List[OrientedBox] = []
    native = ctypes.string_at(detections, count * OBB.size) if count else b""
    for cx, cy, w, h, angle, x0, y0, x1, y1, x2, y2, x3, y3, score, class_id in OBB.iter_unpack(native):
        box = _new(OrientedBox)
        box.__dict__.update(
            x1=min(x0, x1, x2, x3), y1=min(y0, y1, y2, y3), x2=max(x0, x1, x2, x3), y2=max(y0, y1, y2, y3), conf=score,
            class_id=class_id, class_name=classes[class_id], track_id=None, age=None, hits=None,
            cx=cx, cy=cy, w=w, h=h, angle=angle, corners=((x0, y0), (x1, y1), (x2, y2), (x3, y3)),
        )
        boxes.append(box)
    return _with_more(decode_prediction((width, height, None, 0, *timing, text), classes), ObbResult, boxes=tuple(boxes))


def decode_class_map(result: Tuple[Any, ...], classes: Tuple[str, ...], owner: Owner) -> SemsegResult:
    """Reads a ``FoloSemsegResult``, unpacked with :data:`SEMSEG_RESULT`. The map stays in the memory of ``owner``."""
    width, height, pixels, size, table, count, *timing, text = result
    raw = ctypes.string_at(text) if text else b"{}"
    meta = prediction_metadata(raw)
    shares = [
        ClassShare(class_id, covered, fraction, classes[class_id])
        for class_id, covered, fraction, _ in CLASS_SHARE.iter_unpack(ctypes.string_at(table, count * CLASS_SHARE.size) if count else b"")
    ]
    return SemsegResult._with_json(
        raw, width=width, height=height, class_map=ClassMap(width, height, NativeValues.of(owner, pixels, size)), shares=tuple(shares),
        timing=Timing(*timing), device=meta.device, precision=meta.precision, effective=meta.effective, class_names=classes,
    )


def decode_depth(result: Tuple[Any, ...], owner: Owner) -> DepthResult:
    """Reads a ``FoloDepthResult``, unpacked with :data:`DEPTH_RESULT`. The map stays in the memory of ``owner``."""
    width, height, depths, count, nearest, farthest, mean, *timing, text = result
    raw = ctypes.string_at(text) if text else b"{}"
    meta = prediction_metadata(raw)
    return DepthResult._with_json(
        raw, width=width, height=height, depth=DepthMap(width, height, NativeValues.of(owner, depths, count * 4), min=nearest, max=farthest, mean=mean),
        timing=Timing(*timing), device=meta.device, precision=meta.precision, effective=meta.effective,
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
