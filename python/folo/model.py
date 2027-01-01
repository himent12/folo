"""One object for everything a FOLO model does: predict, track, validate, train, profile, export and benchmark."""

from __future__ import annotations

import math
import os
from dataclasses import replace
from inspect import signature
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Type, Union

from ._cli import EventHook, ProgramOf, Record, build_flags, find_cli, run_cli
from ._ffi import DEFAULT_PRESET, PathLike, _is_strict_int, _require_bool, lock_of
from ._sources import Item, SaveNames, Sources, expand_sources, fresh_dir, input_keys, own_frame
from ._training import public_settings, read_overrides, training_keys
from ._video import is_live, is_video, predict_flags, score_floor, track_flags, video_command, video_results, video_target
from ._weights import class_names, exported_format, is_architecture, read_metadata, resolve_weights
from .benchmark import BenchmarkReport, run_benchmark
from .callbacks import TrainCallback, TrainRun, _Followers
from .detector import Detector
from .errors import FoloError, FoloStatus, _invalid_config, _status_error
from .export_formats import ExportPlan, export_model, get_format
from .results import Results
from .tasks import (
    Classifier, DepthEstimator, ObbDetector, PoseEstimator, Segmenter, SemanticSegmenter, _TaskModel, _wanted_classes, inspect_task,
)
from .tracker import Tracker, tracker_kind
from .types import (
    ClassifyResult, DepthResult, DetectorInfo, ExportResult, PredictionResult, ProfileReport, SemsegResult, TrainResult, ValMetrics,
)

if TYPE_CHECKING:
    from .runtimes import ExportedDetector

# Score rules that leave the network's scores as they are. The others move them, so a tracker that wants every box down
# to its low threshold has to ask the detector for lower ones (`folo predict --track` does the same).
_PLAIN_SCORES = ("", "none", "consensus")
_SCORE_MARGIN = 1.5  # In log-odds.
_TRACKER_OPTIONS = frozenset(signature(Tracker).parameters) - {"lib"}

ResultsOrList = Union[Results, List[Results], Iterator[Results]]
# An exported model behaves like the native detector, as far as its outputs allow.
TaskModel = Union[Segmenter, PoseEstimator, Classifier, ObbDetector, SemanticSegmenter, DepthEstimator]
AnyDetector = Union[Detector, TaskModel, "ExportedDetector"]
# The native models that are not detectors, by `folo.task`. They take one image at a time and have no presets.
_TASK_MODELS: Dict[str, Type[TaskModel]] = {
    "segment": Segmenter, "pose": PoseEstimator, "classify": Classifier, "obb": ObbDetector, "semseg": SemanticSegmenter,
    "depth": DepthEstimator,
}
# Those that do not look for objects.
_WITHOUT_BOXES = ("classify", "semseg", "depth")
_TASK_OPTIONS = {kind: frozenset(signature(kind.predict).parameters) for kind in _TASK_MODELS.values()}
# What the `folo` program trains and validates besides detectors.
_PROGRAM_TASKS = ("segment", "pose")


class Folo:
    """A FOLO model by file or published name.

    >>> model = Folo("folo-n", auto_download=True)      # doctest: +SKIP
    >>> model("photo.jpg", save=True).boxes.xyxy        # doctest: +SKIP

    The network is loaded the first time something needs it in this process, so a model that is only trained, validated
    or exported takes no memory here. Methods may be called from several threads.

    An exported model works too: an ``.onnx`` file, an OpenVINO folder or a TensorRT ``.engine``. It predicts, tracks and
    validates in its own runtime, with the same results as the weights have with ``preset="fast"``.
    """

    def __init__(
        self, weights: PathLike, device: str = "auto", precision: str = "f32", *, imgsz: Optional[int] = None,
        tensor_cores: bool = False, pretrained: bool = True, auto_download: bool = False,
        names: Optional[Union[Sequence[str], Mapping[int, str]]] = None, lib: Optional[PathLike] = None, cli: Optional[PathLike] = None,
    ) -> None:
        """``weights`` is a ``.folo`` file or a published name. ``auto_download`` fetches a name that is not cached.

        With ``pretrained=False`` it is an architecture such as ``folo2-n``, which :meth:`train` starts from scratch.
        For an exported model it is the file or folder. ``names`` are its class names, which only an engine from another tool needs.
        """
        for name, value in (("pretrained", pretrained), ("auto_download", auto_download), ("tensor_cores", tensor_cores)):
            _require_bool(value, name=name)
        self.device, self.precision = device, precision
        self._imgsz, self._tensor_cores, self._lib = imgsz, tensor_cores, lib
        self._cli = ProgramOf(lib) if cli is None and lib is not None else cli
        self._lock = lock_of(self)
        self._detector: Optional[AnyDetector] = None
        self._tracker: Optional[Tracker] = None
        self._tracker_options: Dict[str, Any] = {}
        self._track_floors: Dict[Any, float] = {}
        self._savers: Dict[Any, SaveNames] = {}
        self._closed = False
        self._weights: Optional[Path] = None
        self._architecture: Optional[str] = None
        self._class_names, self._exported = names, exported_format(Path(os.fsdecode(weights))) if pretrained else None
        if self._exported is not None:
            if precision != "f32" or tensor_cores:
                raise _invalid_config("the precision of an exported model was fixed by its export: leave precision and tensor_cores out")
            self._weights = Path(os.fsdecode(weights))
            if not self._weights.exists():
                raise _status_error(FoloStatus.IO, f"{self._weights} does not exist")
        elif names is not None:
            raise _invalid_config("names only applies to an exported model: weights hold their class names")
        elif pretrained:
            self._weights = resolve_weights(weights, auto_download=auto_download, cli=self._cli)
        elif is_architecture(str(weights)):
            self._architecture = str(weights)
        else:
            raise _invalid_config(f"pretrained=False needs an architecture such as folo2-n, got {str(weights)!r}")

    # --- State ------------------------------------------------------------------------------------------------------

    @property
    def weights(self) -> Optional[Path]:
        """The ``.folo`` file or exported model in use, or ``None`` for an architecture that is not trained yet."""
        return self._weights

    @property
    def detector(self) -> AnyDetector:
        """The native model, loaded on first use: a :class:`folo.Detector`, or by the task that the weights file names a
        :class:`folo.Segmenter`, :class:`folo.PoseEstimator`, :class:`folo.Classifier`, :class:`folo.ObbDetector`,
        :class:`folo.SemanticSegmenter` or :class:`folo.DepthEstimator`. For an exported model, a
        :class:`folo.runtimes.ExportedDetector`.
        """
        with self._lock:
            self._require_open()
            if self._detector is None and self._exported is not None:
                from .runtimes import ExportedDetector

                self._detector = ExportedDetector(
                    self._require_weights(), self.device, imgsz=self._imgsz, names=self._class_names, lib=self._lib,
                )
            elif self._detector is None:
                weights = self._require_weights()
                # Of a task without a model here, the detector says what the file holds.
                kind = _TASK_MODELS.get(inspect_task(weights, lib=self._lib), Detector)
                self._detector = kind(
                    weights, self.device, self.precision, imgsz=self._imgsz, tensor_cores=self._tensor_cores, lib=self._lib,
                )
            return self._detector

    @property
    def info(self) -> DetectorInfo:
        """Metadata of the loaded model."""
        return self.detector.info

    @property
    def names(self) -> Dict[int, str]:
        """Class names by class id."""
        return dict(enumerate(self.detector.classes))

    @property
    def task(self) -> str:
        """What the model does: ``detect``, ``segment``, ``pose``, ``classify``, ``obb``, ``semseg`` or ``depth``."""
        return self.info.task or "detect"

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` was called."""
        return self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise _status_error(FoloStatus.INVALID_HANDLE, "Folo model has been closed")

    def _require_weights(self) -> Path:
        if self._weights is None:
            raise _invalid_config(f"{self._architecture} has no weights yet: call train() first")
        return self._weights

    def _require_native(self, method: str) -> Path:
        """The ``.folo`` weights, for what an exported model cannot do."""
        self._require_open()
        if self._exported is not None:
            raise _invalid_config(f"{method}() needs the .folo weights that {self._weights} was exported from")
        return self._require_weights()

    def _require_detector(self, method: str) -> Path:
        """:meth:`_require_native`, for what only works with detection models."""
        weights = self._require_native(method)
        if (task := _task_of(weights)) != "detect":
            raise _invalid_config(f"{method}() is for detection models, and {weights} is a `{task}` model")
        return weights

    def _current_task(self) -> str:
        """What the model does, without loading it. The file is only asked before that: it may be gone or replaced since."""
        if self._exported is not None:
            return "detect"
        with self._lock:
            detector = self._detector
        return _task_of(self._require_weights()) if detector is None else detector.info.task or "detect"

    def _program_task(self, method: str) -> str:
        """The task of the weights, if the ``folo`` program has ``method`` for it."""
        weights = self._require_native(method)
        if (task := _task_of(weights)) in _TASK_MODELS and task not in _PROGRAM_TASKS:
            raise _invalid_config(f"{method}() is for detection, instance segmentation and pose models, and {weights} is a `{task}` model")
        return task

    def _unload(self) -> None:
        with self._lock:
            detector, self._detector = self._detector, None
            tracker, self._tracker = self._tracker, None
            self._track_floors.clear()
        for handle in (detector, tracker):
            if handle is not None:
                handle.close()

    def close(self) -> None:
        """Frees the native model and tracker. Safe to call twice."""
        self._closed = True
        self._unload()

    def __enter__(self) -> Folo:
        self._require_open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Folo({str(self._weights or self._architecture)!r}, device={self.device!r}, precision={self.precision!r})"

    # --- Prediction -------------------------------------------------------------------------------------------------

    def __call__(self, source: Any, **options: Any) -> ResultsOrList:
        """Shorthand for :meth:`predict`."""
        return self.predict(source, **options)

    def predict(
        self, source: Any, *, conf: Optional[float] = None, iou: Optional[float] = None, preset: Optional[str] = DEFAULT_PRESET,
        batch: int = 1, stream: bool = False, save: bool = False, save_dir: Optional[PathLike] = None, bgr: bool = False,
        **options: Any,
    ) -> ResultsOrList:
        """Finds objects in an image, or in every image of a folder, list, ``(N, H, W, C)`` array or iterator.

        One image gives one :class:`Results`, anything else a list, or a generator with ``stream=True`` that keeps one
        batch in memory at a time. ``save`` writes annotated copies to ``save_dir``, by default a new ``runs/predict``
        folder, and ``save_dir`` alone is enough to ask for them. ``options`` are those of :meth:`folo.Detector.predict`.
        In batches of more than one, images of different shapes share a square canvas, which can move scores slightly.

        The weights file decides what is found. A segmentation model also fills ``results.masks``, a pose model
        ``results.keypoints`` and an oriented-box model ``results.obb``. Instead of boxes, a classification model fills
        ``results.probs``, a semantic segmentation model ``results.class_map`` and a depth model ``results.depth``. Their
        ``options`` are those of ``predict`` of :class:`folo.Segmenter`, :class:`folo.PoseEstimator`,
        :class:`folo.ObbDetector`, :class:`folo.Classifier`, :class:`folo.SemanticSegmenter` and
        :class:`folo.DepthEstimator`. They have no presets and take one image at a time, whatever ``batch`` is.

        ``bgr=True`` says that the images in memory have blue first, like the frames that OpenCV reads. They are not copied
        to change that.

        Images in memory are borrowed, not copied: do not change one until the call returns. Frames of an iterator are
        only copied when they are kept, for a list or a batch. With ``stream=True`` and ``batch=1`` a result holds the
        iterator's own frame, so copy it yourself if you keep results and the iterator reuses one buffer.

        A video file or an ``http(s)://`` or ``rtsp(s)://`` stream runs through the ``folo`` program and ffmpeg instead,
        and gives one result per frame. It also takes the command's own options, such as ``vid_stride`` and
        ``max_frames``, and ``save`` writes one annotated MP4. Its results hold no pixels, so they cannot be drawn. The
        program runs until the generator is used up or closed: see ``contextlib.closing`` for leaving it early.
        """
        if is_video(source):
            flags = {**predict_flags({**options, "iou": iou, "preset": preset}), "conf": conf}
            return self._video(source, flags, batch, stream, save, save_dir, "predict")
        sources = self._sources(source, batch, stream, save)
        results = self._run(sources, batch, bgr, {**options, "conf": conf, "iou": iou, "preset": preset})
        return self._deliver(results, sources, stream, self._saver(save, save_dir, "predict"))

    def track(
        self, source: Any, *, persist: bool = False, tracker: Optional[Union[str, Mapping[str, Any], Tracker]] = None, conf: Optional[float] = None,
        iou: Optional[float] = None, preset: Optional[str] = DEFAULT_PRESET, batch: int = 1, stream: bool = False,
        save: bool = False, save_dir: Optional[PathLike] = None, bgr: bool = False, **options: Any,
    ) -> ResultsOrList:
        """Follows objects through frames in order. Every box of the results has an ``id``.

        ``source`` is what :meth:`predict` takes. To pass one frame at a time, use ``persist=True``, which continues the
        tracks of the previous call. So it is for one camera. For several, give each its own :class:`folo.Tracker` as
        ``tracker``: that one continues its tracks, with or without ``persist``, and this object never resets or closes it.

        ``tracker`` is ``"bytetrack"`` (the default), ``"botsort"`` for a camera that moves, or ``"ocsort"``, or the options
        of :class:`folo.Tracker` with the name as ``kind``, such as ``{"kind": "botsort", "with_reid": True}``. BoT-SORT
        looks at the pixels of every frame. Those of image files are read with Pillow. A video file or stream is tracked by
        the ``folo`` program, which has ByteTrack only.

        Only boxes that score over ``conf`` reach the tracker, or from ``conf`` on for oriented boxes, as in :meth:`predict`.
        Without it every box down to the tracker's low threshold does, because trackers use weak boxes to keep a track
        through an occlusion. A track has the mask, the keypoints or the rotated box of the box that it was matched to.
        Rotated boxes are followed by the upright ones around them.
        """
        _require_bool(persist, name="persist")
        self._require_open()
        own = _own_tracker(tracker)
        task = self._current_task()
        if task in _WITHOUT_BOXES:
            raise _invalid_config(f"track() follows boxes, and {self._weights} is a `{task}` model")
        if is_video(source):
            if own is not None:
                raise _invalid_config("the `folo` program tracks videos, with a tracker of its own: decode the frames and pass them instead")
            if persist:
                raise _invalid_config("persist=True continues tracks between frames: a video is tracked in one call")
            flags = {
                **predict_flags({**options, "iou": iou, "preset": preset}), "conf": conf,
                **track_flags(_tracker_settings(tracker), conf),
            }
            return self._video(source, flags, batch, stream, save, save_dir, "track")
        sources = self._sources(source, batch, stream, save)
        settings = {"low_thresh": own._low_thresh} if own is not None else _tracker_settings(tracker)
        # A preset may move scores after the detector's own cut, so that one is set lower and `over` decides.
        inclusive = _require_bool(options.get("conf_inclusive", task == "obb"), name="conf_inclusive")
        over = None if conf is None else score_floor(conf, inclusive)
        predict = {**options, "iou": iou, "preset": preset}
        if task != "obb":  # These models always include their conf, and have no option for it.
            predict["conf_inclusive"] = True
        active, owned = self._tracker_for(settings, persist) if own is None else (own, False)
        low = settings["low_thresh"] if conf is None else conf
        results = self._run(sources, batch, bgr, predict, tracker=active, owned=owned, low_thresh=low, over=over)
        return self._deliver(results, sources, stream, self._saver(save, save_dir, "track"))

    def reset_tracker(self) -> None:
        """Forgets the tracks that ``track(..., persist=True)`` continues."""
        with self._lock:
            tracker, self._tracker = self._tracker, None
        if tracker is not None:
            tracker.close()

    def _tracker_for(self, settings: Dict[str, Any], persist: bool) -> Tuple[Tracker, bool]:
        """The tracker to use, and whether it belongs to this call alone."""
        with self._lock:
            self._require_open()
            if not persist:
                return Tracker(**settings, lib=self._lib), True
            if self._tracker is None:
                self._tracker, self._tracker_options = Tracker(**settings, lib=self._lib), settings
            elif settings != self._tracker_options:
                raise _invalid_config("persist=True continues tracks made with other tracker options: call reset_tracker() first")
            return self._tracker, False

    def _video(
        self, source: Any, flags: Dict[str, Any], batch: int, stream: bool, save: bool, save_dir: Optional[PathLike], kind: str,
    ) -> ResultsOrList:
        self._check_call(batch, stream, save)
        if self._exported is not None:
            raise _invalid_config(
                "only .folo weights read videos and streams themselves: pass the frames of one to an exported model, as an "
                "iterator or one by one"
            )
        if is_live(source) and not stream and flags.get("max_frames") is None:
            raise _invalid_config("a live stream has no end: pass stream=True, or max_frames= to stop after so many frames")
        imgsz = flags.pop("imgsz", None)
        weights = self._require_weights()
        if (task := _task_of(weights)) in _TASK_MODELS:
            raise _invalid_config(f"videos are for detection models: decode the frames and pass them to this `{task}` model instead")
        cli = find_cli(self._cli)
        saver = self._saver(save, save_dir, kind)
        saved = video_target(source, saver) if saver is not None else None
        own = {
            "model": weights, "device": self.device, "precision": self.precision, "tensor_cores": self._tensor_cores or None,
            "batch": batch, "imgsz": imgsz if imgsz is not None else self._imgsz, "save_video": saved,
        }
        args = video_command(source, _merge_flags("predict", own, flags, cli))
        results = video_results(args, dict(enumerate(class_names(weights))), cli=cli, saved=saved)
        return results if stream else list(results)

    def _check_call(self, batch: int, stream: bool, save: bool) -> None:
        self._require_open()
        for name, value in (("stream", stream), ("save", save)):
            _require_bool(value, name=name)
        if not _is_strict_int(batch) or batch < 1:
            raise _invalid_config(f"batch must be an integer of at least 1, got {batch!r}")

    def _sources(self, source: Any, batch: int, stream: bool, save: bool) -> Sources:
        self._check_call(batch, stream, save)
        sources = expand_sources(source)
        if sources.lazy and (batch > 1 or not stream):
            sources = sources._replace(items=map(own_frame, sources.items))
        return sources

    def _run(
        self, sources: Sources, batch: int, bgr: bool, options: Dict[str, Any], *, tracker: Optional[Tracker] = None,
        owned: bool = False, low_thresh: Optional[float] = None, over: Optional[float] = None,
    ) -> Iterator[Tuple[Item, Results]]:
        try:
            detector = self.detector
            names, task, options = self.names, self.task, _options_for(detector, options)
            for items, predictions in self._batches(detector, sources, batch, bgr, options, low_thresh):
                for item, prediction in zip(items, predictions):
                    tracks = None
                    if tracker is not None:
                        boxes = prediction.boxes if over is None else [box for box in prediction.boxes if box.conf >= over]
                        frame = item.source if tracker.uses_frames else None
                        tracks = tracker.update(boxes, class_names=detector.classes, frame=frame, bgr=bgr and item.path is None)
                    result = Results(
                        prediction, names, orig_img=item.source, path=item.path, bgr=bgr and item.path is None,
                        tracks=tracks, task=task,
                    )
                    result._offered = over if over is not None else low_thresh or 0.0
                    yield item, result
        finally:
            if owned and tracker is not None:
                tracker.close()

    def _batches(
        self, detector: AnyDetector, sources: Sources, batch: int, bgr: bool, options: Dict[str, Any], low_thresh: Optional[float],
    ) -> Iterator[Tuple[List[Item], Sequence[Union[PredictionResult, ClassifyResult, SemsegResult, DepthResult]]]]:
        remaining = iter(sources.items)
        while items := list(islice(remaining, batch)):
            if low_thresh is not None:
                options = {**options, "conf": self._track_floor(detector, items[0], bgr, options, low_thresh)}
                low_thresh = None
            if batch == 1 or isinstance(detector, _TaskModel) or (bgr and any(item.path is not None for item in items)):
                # Files are always RGB, so a mix of files and BGR frames cannot share one call.
                yield items, [detector.predict(item.source, bgr=bgr and item.path is None, **options) for item in items]
            else:
                yield items, detector.predict_batch([item.source for item in items], bgr=bgr, **options)

    def _track_floor(self, detector: AnyDetector, item: Item, bgr: bool, options: Dict[str, Any], low: float) -> float:
        """The detector confidence that lets every box down to the tracker's ``low`` threshold through.

        Which score rule a preset uses depends on the checkpoint, so the first frame is asked once and then remembered.
        """
        if isinstance(detector, _TaskModel):
            return low
        # An exported model runs the default and a `preset="balanced"` of the caller in two ways, but both print the same.
        key = (low, options.get("preset") is DEFAULT_PRESET, repr(sorted(options.items(), key=lambda kv: kv[0])))
        with self._lock:
            floor = self._track_floors.get(key)
        if floor is None:
            effective = detector.predict(item.source, bgr=bgr and item.path is None, **{**options, "conf": low}).effective
            floor = low
            if effective.score not in _PLAIN_SCORES and effective.head != "o2o" and low > 0.0:
                odds = min(low, 1.0 - 1e-6)
                floor = 1.0 / (1.0 + math.exp(_SCORE_MARGIN - math.log(odds / (1.0 - odds))))
            with self._lock:
                if self._detector is detector:  # Not closed or retrained meanwhile.
                    self._track_floors[key] = floor
        return floor

    def _saver(self, save: bool, save_dir: Optional[PathLike], kind: str) -> Optional[SaveNames]:
        if not save and save_dir is None:
            return None
        # Kept between calls, so that frames saved one call at a time end up together and are numbered on. A relative
        # folder is another one after the working directory changed.
        key = kind if save_dir is None else (os.getcwd(), os.fspath(save_dir))
        with self._lock:
            if (names := self._savers.get(key)) is None:
                names = self._savers[key] = SaveNames(fresh_dir(Path("runs"), kind) if save_dir is None else Path(save_dir))
            return names

    def _deliver(
        self, results: Iterator[Tuple[Item, Results]], sources: Sources, stream: bool, saver: Optional[SaveNames],
    ) -> ResultsOrList:
        finished = _finish(results, sources, saver)
        if stream:
            return finished
        done = list(finished)
        return done[0] if sources.single else done

    # --- Validation, training, profiling, export, benchmark ----------------------------------------------------------

    def val(
        self, data: PathLike, *, split: Optional[str] = None, imgsz: Optional[int] = None, batch: Optional[int] = None,
        conf: Optional[float] = None, iou: Optional[float] = None, preset: Optional[str] = None, device: Optional[str] = None,
        verbose: bool = False, **options: Any,
    ) -> ValMetrics:
        """Measures accuracy on a dataset with ``folo val``.

        ``options`` are the command's other flags with underscores, such as ``coco=True`` or ``save_json="boxes.json"``.
        ``verbose`` shows its output while it runs.

        For a segmentation or pose model these are the metrics of its boxes. Those of its masks or keypoints are in
        ``masks`` or ``keypoints``.

        An exported model runs here, on the images and labels that the program would use, and is measured the same way. Of
        the other flags it takes ``max_det``.
        """
        self._require_open()
        if self._exported is not None:
            return self._val_exported(data, device, options, split=split, imgsz=imgsz, batch=batch, conf=conf, iou=iou, preset=preset)
        self._program_task("val")
        cli = find_cli(self._cli)
        flags = {
            "model": self._require_weights(), "data": data, "device": device if device is not None else self.device,
            "precision": self.precision, "tensor_cores": self._tensor_cores or None, "split": split,
            "imgsz": imgsz if imgsz is not None else self._imgsz, "batch": batch, "conf": conf, "iou": iou, "preset": preset,
        }
        return ValMetrics.from_dict(run_cli(["val", *_merge_flags("val", flags, options, cli)], cli=cli, verbose=verbose)[-1])

    def _val_exported(self, data: PathLike, device: Optional[str], options: Mapping[str, Any], **settings: Any) -> ValMetrics:
        if unknown := sorted(set(options) - {"max_det"}):
            raise _invalid_config(f"`{'`, `'.join(unknown)}` only applies to .folo weights")
        if device is not None and device != self.device:
            raise _invalid_config(f"this model runs on {self.device}: pass device={device!r} to Folo")
        detector: Any = self.detector
        return ValMetrics.from_dict(detector.validate(data, **settings, **options, cli=self._cli))

    def train(
        self, data: Optional[PathLike] = None, *, epochs: Optional[int] = None, imgsz: Optional[int] = None,
        batch: Optional[Union[int, str]] = None, recipe: Optional[str] = None, lora_rank: Optional[int] = None,
        lora_alpha: Optional[float] = None, lora_target: Optional[Union[str, Sequence[str]]] = None,
        lora_train_bn: Optional[bool] = None, lora_save_adapter: Optional[bool] = None, csv: Optional[bool] = None,
        tensorboard: Optional[bool] = None, jsonl: Optional[bool] = None, webhook: Optional[str] = None,
        device: Optional[str] = None, project: Optional[PathLike] = None, name: Optional[str] = None,
        resume: Optional[PathLike] = None, overrides: Optional[Mapping[str, Any]] = None,
        callbacks: Iterable[TrainCallback] = (), on_event: Optional[EventHook] = None, verbose: bool = True, **options: Any,
    ) -> TrainResult:
        """Trains with ``folo train``, starting from this model's weights, then switches this object to the best ones.

        ``resume`` continues a run, from its folder or a checkpoint in it. ``overrides`` sets any other training key (``--set``), and ``options`` are the
        command's other flags with underscores, such as ``patience=20`` or ``cos_lr=True``. ``task="segment"`` and
        ``task="pose"`` make such a model from a detector's weights. The weights of one go on with their own task.

        ``lora_rank`` above 0 trains low-rank adapters and the detection head, and keeps the rest of the weights.
        ``lora_target`` says which layers get one: ``backbone_and_neck`` (the default), ``all_conv1x1``, ``all_linear``,
        ``attention_qkv_proj``, or a list of patterns such as ``["neck", "backbone.*.cv1"]``. The update is scaled by
        ``lora_alpha / lora_rank``. The best weights have the adapters merged in, and ``lora_adapter`` of the result is
        the file that only has what was trained.

        ``csv``, ``tensorboard`` and ``jsonl`` write ``results.csv``, a TensorBoard event file and ``tracker.jsonl`` in the
        folder of the run. ``webhook`` is an ``http://`` address that gets the same records.

        ``callbacks`` are objects of :class:`folo.callbacks.TrainCallback`, for example for W&B, MLflow or ClearML.
        ``on_event`` gets every progress record as it is: ``status``, ``step``, ``epoch``, ``log`` and ``done``. An
        exception from either, or Ctrl+C, stops the run after its current batch, or by force when that takes over a minute.
        """
        self._require_open()
        if self._exported is not None:
            self._require_native("train")
        if (data is None) == (resume is None):
            raise _invalid_config("train() needs data=, or resume= with the folder of a run, and not both")
        lora = {
            "lora_rank": lora_rank, "lora_alpha": lora_alpha, "lora_target": lora_target, "lora_train_bn": lora_train_bn,
            "lora_save_adapter": lora_save_adapter,
        }
        trackers = {"csv": csv, "tensorboard": tensorboard, "jsonl": jsonl, "webhook": webhook}
        overrides = read_overrides(overrides)
        keys = training_keys(lora, trackers, overrides, resumed=resume is not None)
        if device is None and resume is None:  # A resumed run goes on where it was.
            device = self.device
        shown = public_settings({
            "epochs": epochs, "imgsz": imgsz, "batch": batch, "recipe": recipe, "device": device, **lora, **trackers, **options, **overrides,
        })
        start: Dict[str, Any] = {}
        if resume is None:
            start = {"model": self._architecture} if self._weights is None else {"weights": self._weights}
            if self._weights is not None and (task := self._program_task("train")) in _PROGRAM_TASKS:
                options.setdefault("task", task)
        if options.get("task") in _PROGRAM_TASKS:
            shown["task"] = options["task"]
        run = TrainRun(model=self._training_name(resume), name=name, settings=shown, resumed=resume is not None)
        followers = _Followers(callbacks, run)
        cli = find_cli(self._cli)
        flags = {
            **start, "resume": resume, "data": data, "epochs": epochs, "imgsz": imgsz, "batch": batch, "recipe": recipe,
            "device": device, "project": project, "name": name, "set": keys or None,
        }
        args = ["train", *_merge_flags("train", flags, options, cli)]
        self._unload()  # Training wants the GPU memory, and the weights change afterwards anyway.
        history: List[Record] = []

        def watch(record: Record) -> None:
            if record.get("event") == "epoch":
                history.append(record)
            if on_event is not None:
                on_event(record)
            followers.handle(record)

        try:
            # A long run writes a record per step: keep only the last one.
            records = run_cli(args, cli=cli, on_event=watch, verbose=verbose, keep=lambda r: r.get("event") == "done")
            if not records:
                raise _status_error(FoloStatus.INTERNAL, "`folo train` ended without a summary")
            weights = records[-1].get("weights") or {}
            trained = weights.get("best") or weights.get("last")
            if trained:
                with self._lock:
                    self._weights = Path(os.path.abspath(trained))
                self._unload()
            names, adapter = (class_names(self._weights), self._weights.with_name("best.lora.folo")) if trained and self._weights else ((), None)
            result = TrainResult.from_dict(records[-1], tuple(history), names)
            if adapter is not None and adapter.is_file():
                result = replace(result, lora_adapter=str(adapter))
        except BaseException as exc:
            followers.fail(exc)
            raise
        followers.finish(result)
        return result

    def _training_name(self, resume: Optional[PathLike]) -> str:
        """The architecture that a run trains, for its callbacks, or nothing if its file does not say. The name of the file can be private."""
        path = self._weights if resume is None else Path(os.fsdecode(resume))
        if path is None:
            return self._architecture or ""
        if path.is_dir():  # The folder of a run, which the program takes too.
            path = path / "weights" / "last.folo"
        try:
            return read_metadata(path).get("folo.arch", "")
        except FoloError:  # For the program to refuse.
            return ""

    def profile(self, source: Optional[Any] = None, *, budget_ms: Optional[float] = None, **options: Any) -> ProfileReport:
        """Times the inference presets on this machine and recommends one. See :meth:`folo.Detector.profile`."""
        self._require_detector("profile")
        detector: Any = self.detector
        return detector.profile(source, budget_ms=budget_ms, **options)

    def export(
        self, format: str = "onnx", output: Optional[PathLike] = None, *, half: bool = False, int8: bool = False,
        dynamic: bool = False, imgsz: Optional[int] = None, frame: Optional[Tuple[int, int]] = None, batch: Optional[int] = None,
        dry_run: bool = False, verbose: bool = False, **options: Any,
    ) -> Union[ExportResult, ExportPlan]:
        """Writes the model for another runtime. ``folo.SUPPORTED_EXPORT_FORMATS`` lists the formats and their options.

        ``output`` defaults to a name next to the weights, or in the current folder for a published model. ``dry_run``
        returns the :class:`ExportPlan`, with every command and what is not installed, and writes nothing.

        A graph is a square of ``imgsz`` pixels. ``frame=(1280, 720)``, the width and height of your camera's pictures, gives it
        their shape instead: 640x384 at 640 pixels, with 40% less to compute. Pictures of another shape get smaller on it.
        ``dynamic=True`` leaves the sizes open, in the formats that can.

        The graph decodes its boxes by default, unlike :func:`folo.export`: one ``detections`` output with corners in
        input pixels and a score per class. ``decode=False`` gives the raw head outputs, which ncnn always gets.

        Segmentation and pose models are exported with the ``folo`` program. Their first output is ``det_out``, whose rows go
        on after the classes with the mask coefficients for the second output ``proto_out``, or with the keypoints.
        """
        weights = self._require_native("export")
        if imgsz is None and (int8 or get_format(format).name != "folo"):  # Weights have no fixed size.
            imgsz = self._imgsz
        return export_model(
            weights, format, output, half=half, int8=int8, dynamic=dynamic, imgsz=imgsz, frame=frame, batch=batch,
            dry_run=dry_run, verbose=verbose, lib=self._lib, cli=self._cli, **options,
        )

    def benchmark(
        self, data: PathLike, *, formats: Optional[Sequence[str]] = None, split: Optional[str] = None, imgsz: Optional[int] = None,
        batch: Optional[int] = None, half: bool = False, runs: int = 30, tolerance: float = 0.01,
        output: Optional[PathLike] = None, verbose: bool = False,
    ) -> BenchmarkReport:
        """Exports the model, runs each format on ``data``, and compares accuracy, size and speed with the weights.

        ``formats`` are names such as ``["folo", "onnx", "openvino"]``, by default all that can run here. A format that
        fails gets a row with its ``error``, and the others still run. ``validated`` means that ``map50_95`` is within
        ``tolerance`` of the weights.

        The weights are measured with ``preset="fast"`` on square images, because that is what an exported graph gives.
        ``latency_ms`` is the median of ``runs`` images, one at a time. Compare it between rows with the same ``device``.
        This needs Pillow, which decodes the images before they are timed, and a split with labels.
        The exports go to a temporary folder, or stay in ``output``.
        """
        weights = self._require_detector("benchmark")
        return run_benchmark(
            self, weights, data, formats=formats, split=split, imgsz=imgsz, batch=batch, half=half, runs=runs, tolerance=tolerance,
            output=output, verbose=verbose,
        )


def _merge_flags(command: str, flags: Dict[str, Any], options: Mapping[str, Any], cli: str) -> List[str]:
    if clash := sorted(set(flags) & set(options)):
        raise _invalid_config(f"`{'`, `'.join(clash)}` is set by the model itself in {command}()")
    return build_flags(command, {**flags, **options}, cli=cli)


def _task_of(weights: Path) -> str:
    """The task of a ``.folo`` file, also where only the ``folo`` program is installed and not the library."""
    return read_metadata(weights).get("folo.task", "detect")


def _options_for(detector: AnyDetector, options: Dict[str, Any]) -> Dict[str, Any]:
    """The options of a call as this kind of model takes them."""
    if not isinstance(detector, _TaskModel):
        return options
    # `balanced` is what the caller gets by not saying anything, and other models have nothing to balance.
    options = {name: value for name, value in options.items() if value is not None and (name, value) != ("preset", "balanced")}
    if unknown := sorted(set(options) - _TASK_OPTIONS[type(detector)]):
        raise _invalid_config(f"`{'`, `'.join(unknown)}` is not an option of `{detector.info.task}` models")
    if "classes" in options:
        options["classes"] = _wanted_classes(options["classes"])  # An iterator would be used up by the first image.
    return {"polygons": True, **options} if isinstance(detector, Segmenter) else options


def _own_tracker(tracker: Any) -> Optional[Tracker]:
    """``tracker`` if it is one that the caller made, and None for the name or the options of one."""
    if tracker is None or isinstance(tracker, (str, Mapping)):
        return None
    if not isinstance(tracker, Tracker):
        raise _invalid_config(f"tracker must be a name, a mapping of options or a folo.Tracker, got {type(tracker).__name__}")
    if tracker.closed:
        raise _status_error(FoloStatus.INVALID_HANDLE, "the tracker has been closed")
    return tracker


def _tracker_settings(tracker: Any) -> Dict[str, Any]:
    """Tracker options with thresholds that fit together when only one is given, as ``folo predict --track`` does it."""
    options = {"kind": tracker} if isinstance(tracker, str) else tracker or {}
    if not isinstance(options, Mapping):
        raise _invalid_config(f"tracker must be a name or a mapping of options, got {type(tracker).__name__}")
    if "lib" in options:
        raise _invalid_config("the tracker uses the model's own library: pass lib= to Folo")
    if unknown := sorted(set(map(str, options)) - _TRACKER_OPTIONS):
        raise _invalid_config(f"unknown tracker option `{'`, `'.join(unknown)}`")
    settings = {name: value for name, value in options.items() if value is not None}
    settings["kind"] = tracker_kind(settings.get("kind", "bytetrack"))
    high = settings.get("high_thresh", 0.5)
    try:
        settings.setdefault("low_thresh", min(0.1, high))
        settings.setdefault("new_track_thresh", max(0.6, high))
    except TypeError as exc:
        raise _invalid_config(f"high_thresh must be a number, got {high!r}") from exc
    return settings


def _finish(results: Iterator[Tuple[Item, Results]], sources: Sources, saver: Optional[SaveNames]) -> Iterator[Results]:
    """Saves the annotated images as they come. A folder or list is known in full, so none of its files is replaced."""
    inputs: Set[str] = input_keys(sources.items) if saver is not None and not sources.lazy else set()
    for item, result in results:
        if saver is not None:
            inputs |= input_keys((item,))
            result.save(saver.next(item, inputs, fresh=sources.lazy))
        yield result


__all__ = ("Folo",)
