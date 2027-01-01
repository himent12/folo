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
from ._ffi import _MAX_U32, _is_strict_int, _require_bool
from ._sources import VIDEO_SUFFIXES, Item, SaveNames, input_keys
from .errors import _invalid_config
from .results import Results
from .types import DetectionBox, EffectiveInference, PredictionResult, Timing, TrackResult

# Options of `Detector.predict` that the command does not have. The switches may be given as off.
_IN_PROCESS_ONLY = ("nms_kind", "nms_sigma", "iou_alpha", "per_class_conf")
_IN_PROCESS_SWITCHES = ("conf_inclusive", "detailed_timing")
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
    """Whether the source may be a camera, which has no end of its own: any RTSP URL, and any other that does not name a video file."""
    text = os.fsdecode(source)
    if "://" not in text:
        return False
    url = urlsplit(text)
    return url.scheme in ("rtsp", "rtsps") or PurePosixPath(url.path).suffix.lower() not in VIDEO_SUFFIXES


def _refuse_for_videos(names: List[str]) -> None:
    if names:
        raise _invalid_config(f"`{'`, `'.join(names)}` is not available for videos: decode the frames and pass them instead")


def predict_flags(options: Mapping[str, Any]) -> Dict[str, Any]:
    """The options of ``Folo.predict`` as options of ``folo predict``."""
    flags = {name: value for name, value in options.items() if value is not None}
    _refuse_for_videos([name for name in _IN_PROCESS_ONLY if name in flags])
    _refuse_for_videos([name for name in _IN_PROCESS_SWITCHES if flags.pop(name, False) is not False])
    # The command fits the canvas to the image unless it is told not to, and has a flag for each answer about edges.
    if (rect := flags.pop("rect", None)) is not None:
        flags["square"] = not _require_bool(rect, name="rect")
    if flags.get("refine_edges") is False:
        del flags["refine_edges"]
        flags["no_refine_edges"] = True
    return flags


def _f32(value: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", value))[0])


def _unit(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        raise _invalid_config(f"{name} must be a Python int or float in 0..=1, got {value!r}")
    return value


def score_floor(conf: float, inclusive: bool = False) -> float:
    """The lowest score that passes ``conf``, which a box must exceed, or reach if ``inclusive``.

    Scores are 32-bit and the detector compares them with ``conf`` as one, so the next score is a whole step away. After 1
    that is more than any box can score.
    """
    (bits,) = struct.unpack("<I", struct.pack("<f", _unit(conf, "conf") + 0.0))  # -0.0 becomes 0.0.
    return float(struct.unpack("<f", struct.pack("<I", bits + (not inclusive)))[0])


def _check_tracker(settings: Mapping[str, Any]) -> None:
    """Refuses what :class:`folo.Tracker` refuses for frames. Only frames need the native library, so it is not asked."""
    low, high, new, _ = (_unit(settings.get(name, 0.5), name) for name in ("low_thresh", "high_thresh", "new_track_thresh", "match_iou"))
    if _f32(low) > _f32(high):
        raise _invalid_config(f"low_thresh ({low}) must not exceed high_thresh ({high})")
    if _f32(new) < _f32(high):
        raise _invalid_config(f"new_track_thresh ({new}) must be at least high_thresh ({high})")
    for name, least in (("track_buffer", 0), ("min_hits", 1)):
        if not _is_strict_int(value := settings.get(name, least)) or not least <= value <= _MAX_U32:
            raise _invalid_config(f"{name} must be an integer in {least}..={_MAX_U32}, got {value!r}")
    _require_bool(settings.get("class_aware", True), name="class_aware")


def track_flags(settings: Mapping[str, Any], conf: Optional[float]) -> Dict[str, Any]:
    """Options of :class:`folo.Tracker` as options of ``folo predict --track``."""
    if (kind := settings.get("kind", "bytetrack")) != "bytetrack":
        raise _invalid_config(f"videos are tracked with bytetrack: decode the frames and pass them instead for {kind}")
    _refuse_for_videos(sorted(set(settings) - {*_TRACKER_FLAGS, "class_aware", "kind"}))
    flags = {name: value for name, value in settings.items() if name not in ("class_aware", "kind")}
    _check_tracker(settings)  # Before `conf` raises the thresholds, which would hide some mistakes from the command.
    if conf is not None:
        # The command lowers its detector to the tracker's low threshold whatever --conf is. Raising the thresholds keeps
        # boxes up to `conf` away from the tracks, as they are for frames.
        floor = score_floor(conf)
        if floor > 1.0:
            # Thresholds end at 1, which a box can score. So the tracks wait for more matches than any of them gets.
            floor, flags["min_hits"] = 1.0, _MAX_U32
        flags["low_thresh"] = max(flags["low_thresh"], floor)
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
    """The arguments of ``folo predict`` for ``source``, also when its name starts with a dash."""
    text = os.fsdecode(source)
    return ["predict", os.path.join(os.curdir, text) if text.startswith("-") else text, *flags]


def video_results(args: List[str], names: Mapping[int, str], *, cli: str, saved: Optional[Path]) -> Iterator[Results]:
    """Yields one result per frame while the command runs. Closing the generator early stops it."""
    told = False
    with closing(cast(Generator[Record, None, None], stream_cli(args, cli=cli))) as records:
        for record in records:
            if record.get("event") == "prediction":
                if record.get("dropped") and not told:
                    told = True
                    warnings.warn(
                        f"the predictions are slower than {record.get('source')}, so only its newest frame is used each time: "
                        "every_frame=True uses all of them, but then the results fall behind", RuntimeWarning, stacklevel=2,
                    )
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
    result = Results(prediction, names, path=str(record.get("source", "")), tracks=tracks)
    if tracks is not None:
        result._offered = None
    return result
