"""Runs ``folo predict`` on a video or live stream, which it decodes with ffmpeg, and turns its records into results."""

from __future__ import annotations

import os
import struct
import warnings
from contextlib import closing
from pathlib import Path, PurePath, PurePosixPath
from typing import Any, Dict, Generator, Iterator, List, Mapping, Optional, cast
from urllib.parse import urlsplit

from ._cli import Record, stream_cli
from ._ffi import PathLike
from ._sources import VIDEO_SUFFIXES, Item, SaveNames, input_keys
from .errors import _invalid_config
from .results import Results
from .tracker import Tracker
from .types import DetectionBox, EffectiveInference, PredictionResult, Timing, TrackResult

# Options of `Detector.predict` and `Tracker` that the command does not have.
_IN_PROCESS_ONLY = (
    "nms_kind", "nms_sigma", "iou_alpha", "per_class_conf", "conf_inclusive", "detailed_timing", "second_match_iou",
    "tentative_match_iou",
)
_TRACKER_FLAGS = {
    "high_thresh": "track_high_thresh", "low_thresh": "track_low_thresh", "new_track_thresh": "track_new_thresh",
    "match_iou": "track_match_iou", "track_buffer": "track_buffer", "min_hits": "track_min_hits",
}


def is_video(source: Any) -> bool:
    """Whether ``source`` is a video file or a stream URL, by the same rules as ``folo predict``."""
    if not isinstance(source, (str, os.PathLike)):
        return False
    text = os.fsdecode(source)
    return "://" in text or (Path(text).suffix.lower() in VIDEO_SUFFIXES and not os.path.isdir(text))


def is_live(source: Any) -> bool:
    """Whether the source may be a camera stream, which has no end of its own: any URL that does not name a video file."""
    text = os.fsdecode(source)
    return "://" in text and PurePosixPath(urlsplit(text).path).suffix.lower() not in VIDEO_SUFFIXES


def predict_flags(options: Mapping[str, Any]) -> Dict[str, Any]:
    """The options of ``Folo.predict`` as options of ``folo predict``."""
    flags = {name: value for name, value in options.items() if value is not None}
    if missing := [name for name in _IN_PROCESS_ONLY if flags.pop(name, False) is not False]:
        raise _invalid_config(f"`{'`, `'.join(missing)}` is not available for videos: decode the frames and pass them instead")
    # The command fits the canvas to the image unless it is told not to, and has a flag for each answer about edges.
    if (rect := flags.pop("rect", None)) is not None:
        flags["square"] = not rect
    if flags.get("refine_edges") is False:
        del flags["refine_edges"]
        flags["no_refine_edges"] = True
    return flags


def just_over(conf: float) -> float:
    """The lowest score over ``conf``, which a box must exceed. Scores are 32-bit, so the next one is a whole step away."""
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not 0.0 <= conf <= 1.0:
        raise _invalid_config(f"conf must be a number in 0..=1, got {conf!r}")
    (bits,) = struct.unpack("<I", struct.pack("<f", conf))
    return min(1.0, struct.unpack("<f", struct.pack("<I", bits + 1))[0])


def track_flags(settings: Mapping[str, Any], conf: Optional[float], lib: Optional[PathLike] = None) -> Dict[str, Any]:
    """Options of :class:`folo.Tracker` as options of ``folo predict --track``."""
    flags = predict_flags({name: value for name, value in settings.items() if name != "class_aware"})
    if unknown := sorted(set(flags) - set(_TRACKER_FLAGS)):
        raise _invalid_config(f"unknown tracker option `{'`, `'.join(unknown)}`")
    Tracker(**settings, lib=lib).close()  # Refuses what it refuses for frames, before `conf` hides it.
    if conf is not None:
        # The command lowers its detector to the tracker's low threshold whatever --conf is. Raising the thresholds keeps
        # boxes up to `conf` away from the tracks, as they are for frames.
        flags["low_thresh"] = max(flags["low_thresh"], just_over(conf))
        flags["high_thresh"] = max(flags.get("high_thresh", 0.5), flags["low_thresh"])
        flags["new_track_thresh"] = max(flags["new_track_thresh"], flags["high_thresh"])
    agnostic = None if settings.get("class_aware", True) else True
    return {"track": True, **{_TRACKER_FLAGS[name]: value for name, value in flags.items()}, "track_class_agnostic": agnostic}


def video_target(source: Any, saver: SaveNames) -> Path:
    """Where the annotated copy of ``source`` goes: an MP4 named after the file, or ``stream.mp4``."""
    text = os.fsdecode(source)
    is_url = "://" in text
    name = PurePath("stream.mp4") if is_url else PurePath(Path(text).stem + ".mp4")
    item = Item(source, None if is_url else text, name)
    target = saver.next(item, input_keys((item,)), suffix=".mp4", fresh=is_url)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def video_command(source: Any, flags: List[str]) -> List[str]:
    text = os.fsdecode(source)
    return ["predict", os.path.join(os.curdir, text) if text.startswith("-") else text, *flags]


def video_results(args: List[str], names: Mapping[int, str], *, cli: str, saved: Optional[Path]) -> Iterator[Results]:
    """Yields one result per frame while the command runs. Closing the generator early stops it."""
    with closing(cast(Generator[Record, None, None], stream_cli(args, cli=cli))) as records:
        for record in records:
            if record.get("event") == "prediction":
                result = _result(record, names)
                result.save_path = str(saved) if saved is not None else None
                yield result
            elif record.get("event") == "error":
                message = (record.get("error") or {}).get("message", "unknown error")
                warnings.warn(f"skipped frame {record.get('source_frame')} of {record.get('source')}: {message}", RuntimeWarning, stacklevel=2)


def _result(record: Record, names: Mapping[int, str]) -> Results:
    boxes = tuple(
        DetectionBox(
            float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"]), float(box["score"]), int(box["class"]),
            str(box.get("name", "")), box.get("track_id"), box.get("age"), box.get("hits"),
        )
        for box in record["boxes"]
    )
    prediction = PredictionResult(
        int(record["width"]), int(record["height"]), boxes, Timing.from_dict(record.get("timing") or {}),
        str(record.get("device", "")), str(record.get("dtype", "")),
        EffectiveInference.from_dict({"notes": ["`folo predict` does not report its settings per frame"]}), raw_json=record,
    )
    # Only tracked records count their frames for the tracker, from 0. `Tracker.update` counts from 1.
    tracks = None
    if (frame := record.get("frame_index")) is not None:
        tracks = TrackResult(int(frame) + 1, len(boxes), 0, boxes, raw_json=record)
    return Results(prediction, names, path=str(record.get("source", "")), tracks=tracks)
