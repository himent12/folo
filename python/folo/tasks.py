"""The models over ``folo-ffi`` that are not plain detectors, and which of the native models a ``.folo`` file needs."""

from __future__ import annotations

import ctypes
import struct
from functools import lru_cache
from typing import Any, Callable, ClassVar, Iterable, Mapping, Optional, Tuple, Type, TypeVar, Union

from ._decode import (
    CLASSIFY_RESULT, DEPTH_RESULT, OBB_RESULT, POSE_RESULT, SEGMENT_RESULT, SEMSEG_RESULT, decode_class_map, decode_classes,
    decode_depth, decode_obb, decode_poses, decode_segments,
)
from ._ffi import (
    CFoloClassifyResult, CFoloDepthResult, CFoloObbResult, CFoloPoseResult, CFoloSegmentResult, CFoloSemsegResult, PathLike,
    _decode_fspath, _is_strict_int, _options, _require_bool, encode_cstr, encode_options_json, get_lib,
)
from ._images import FileImageSource, normalize_source
from .detector import LoadedModel, _build_predict_options, _enabled_flags
from .errors import _invalid_config
from .maps import Owner, own
from .types import ClassifyResult, DepthResult, ObbResult, PoseResult, SegmentResult, SemsegResult

_R = TypeVar("_R")


def inspect_task(weights: PathLike, *, lib: Optional[PathLike] = None) -> str:
    """What the model in a ``.folo`` file does, without loading its weights.

    :class:`folo.Detector` runs ``"detect"``, :class:`folo.Segmenter` ``"segment"``, :class:`folo.PoseEstimator` ``"pose"``,
    :class:`folo.Classifier` ``"classify"``, :class:`folo.ObbDetector` ``"obb"``, :class:`folo.SemanticSegmenter` ``"semseg"``
    and :class:`folo.DepthEstimator` ``"depth"``. A file can hold other tasks, which these do not run.
    """
    native, out = get_lib(lib), ctypes.c_void_p()
    native.check(native.folo_model_inspect_task(encode_cstr(_decode_fspath(weights, name="weights"), name="weights"), ctypes.byref(out)))
    return native.take_text(out)


@lru_cache(maxsize=64, typed=True)
def _encode_task_options(*, detailed_timing: bool, rect: bool = False, agnostic_nms: bool = False, **options: Any) -> Optional[bytes]:
    """The options JSON of a call. A loop repeats its settings on every frame, so they are encoded once."""
    flags = _enabled_flags(rect=rect, detailed_timing=detailed_timing, agnostic_nms=agnostic_nms)
    return encode_options_json({**_options(**options), **flags})


def _task_options(**options: Any) -> Optional[bytes]:
    try: return _encode_task_options(**options)
    except TypeError:  # An unhashable value: encoding it raises the SDK's own error, or the library does.
        return _encode_task_options.__wrapped__(**options)


class _TaskModel(LoadedModel):
    """A model with a head of its own. It takes one image at a time, by default in a square of ``imgsz`` pixels."""

    _struct: ClassVar[Type[ctypes.Structure]]
    _layout: ClassVar[struct.Struct]

    def _run(self, source: Any, options: Optional[bytes], bgr: bool, decode: Callable[[Tuple[Any, ...], Owner], _R]) -> _R:
        """Runs the model. ``decode`` gets the fields of the native result and its owner, which frees it at the end."""
        _require_bool(bgr, name="bgr")
        image = normalize_source(source, bgr=bgr)
        with self._lock:
            handle, found = self._require_handle_unlocked(), ctypes.POINTER(self._struct)()
            owner = own(found, self._function(self._lib, "result_free"))
            if isinstance(image, FileImageSource):
                rc = self._function(self._lib, "predict_file")(handle, encode_cstr(image.path, name="source"), options, ctypes.byref(found))
            else:
                rc = self._function(self._lib, "predict_image")(handle, ctypes.byref(image.to_c_view()), options, ctypes.byref(found))
            return decode(self._layout.unpack_from(self._lib._checked_result(rc, found, "prediction")), owner)


class Segmenter(_TaskModel):
    """Loaded instance segmentation model: a detector that also finds the pixels of every object."""

    _symbols, _struct, _layout = "segment", CFoloSegmentResult, SEGMENT_RESULT

    def __call__(self, source: Any, **options: Any) -> SegmentResult:
        """Shorthand for :meth:`predict`."""
        return self.predict(source, **options)

    def predict(
        self, source: Any, *, conf: Optional[float] = None, iou: Optional[float] = None, imgsz: Optional[int] = None,
        rect: bool = False, max_det: Optional[int] = None, nms_kind: Optional[str] = None, multi_label: Optional[bool] = None,
        per_class_conf: Optional[Mapping[Union[int, str], float]] = None, conf_inclusive: bool = False,
        detailed_timing: bool = False, mask_threshold: Optional[float] = None, polygons: bool = False, bgr: bool = False,
    ) -> SegmentResult:
        """Finds the objects in one image and their masks. ``source`` is what :meth:`folo.Detector.predict` takes.

        A pixel belongs to an object when its probability is over ``mask_threshold``, by default 0.5. ``polygons=True`` also
        traces the outlines of the masks. ``nms_kind`` is ``"standard"`` or ``"diou"``.

        The network sees the image in a square of ``imgsz`` pixels, with padding around it. ``rect=True`` leaves out the
        padding that the image does not need: 1280x720 then runs at 640x384 instead of 640x640, which is 40% fewer
        input pixels. Results can change. Neither speed nor accuracy has been compared.
        """
        options = _build_predict_options(
            conf=conf, iou=iou, imgsz=imgsz, rect=_require_bool(rect, name="rect") or None, max_det=max_det,
            nms_kind=nms_kind, multi_label=multi_label, per_class_conf=per_class_conf,
            conf_inclusive=conf_inclusive, detailed_timing=detailed_timing,
            mask_threshold=mask_threshold, polygons=_require_bool(polygons, name="polygons"),
        )
        classes = self._info.classes
        return self._run(source, options, bgr, lambda found, _: decode_segments(found, classes, polygons))


class PoseEstimator(_TaskModel):
    """Loaded pose model: a detector that also places keypoints, such as the joints of a person, on every object."""

    _symbols, _struct, _layout = "pose", CFoloPoseResult, POSE_RESULT

    def __call__(self, source: Any, **options: Any) -> PoseResult:
        """Shorthand for :meth:`predict`."""
        return self.predict(source, **options)

    def predict(
        self, source: Any, *, conf: Optional[float] = None, iou: Optional[float] = None, imgsz: Optional[int] = None,
        rect: bool = False, max_det: Optional[int] = None, nms_kind: Optional[str] = None, multi_label: Optional[bool] = None,
        per_class_conf: Optional[Mapping[Union[int, str], float]] = None, conf_inclusive: bool = False,
        detailed_timing: bool = False, bgr: bool = False,
    ) -> PoseResult:
        """Finds the objects in one image and their keypoints. ``source`` is what :meth:`folo.Detector.predict` takes.

        ``info.kpt_shape`` tells how many keypoints an object has. ``nms_kind`` is ``"standard"`` or ``"diou"``. ``rect=True``
        leaves out the padding that the image does not need, as in :meth:`Segmenter.predict`.
        """
        options = _build_predict_options(
            conf=conf, iou=iou, imgsz=imgsz, rect=_require_bool(rect, name="rect") or None, max_det=max_det,
            nms_kind=nms_kind, multi_label=multi_label, per_class_conf=per_class_conf,
            conf_inclusive=conf_inclusive, detailed_timing=detailed_timing,
        )
        classes, shape = self._info.classes, self._info.kpt_shape or (0, 3)
        return self._run(source, options, bgr, lambda found, _: decode_poses(found, classes, shape))


class Classifier(_TaskModel):
    """Loaded image classification model: it says what a picture shows as a whole."""

    _symbols, _struct, _layout = "classify", CFoloClassifyResult, CLASSIFY_RESULT

    def __call__(self, source: Any, **options: Any) -> ClassifyResult:
        """Shorthand for :meth:`predict`."""
        return self.predict(source, **options)

    def predict(
        self, source: Any, *, top_k: Optional[int] = None, imgsz: Optional[int] = None, detailed_timing: bool = False,
        bgr: bool = False,
    ) -> ClassifyResult:
        """The ``top_k`` most likely classes of one image, by default 5, and the probability of every class.

        ``source`` is what :meth:`folo.Detector.predict` takes. The model sees the square in the middle of the image, as in
        validation. To classify an object in it, pass that part, such as ``frame[y1:y2, x1:x2]``, which is not copied.
        """
        options, classes = _task_options(top_k=top_k, imgsz=imgsz, detailed_timing=detailed_timing), self._info.classes
        return self._run(source, options, bgr, lambda found, _: decode_classes(found, classes))


class ObbDetector(_TaskModel):
    """Loaded oriented-box model: a detector whose boxes turn with the objects, such as ships seen from above."""

    _symbols, _struct, _layout = "obb", CFoloObbResult, OBB_RESULT

    def __call__(self, source: Any, **options: Any) -> ObbResult:
        """Shorthand for :meth:`predict`."""
        return self.predict(source, **options)

    def predict(
        self, source: Any, *, conf: Optional[float] = None, iou: Optional[float] = None, imgsz: Optional[int] = None,
        rect: bool = False, max_det: Optional[int] = None, classes: Optional[Union[int, str, Iterable[Union[int, str]]]] = None,
        agnostic_nms: bool = False, detailed_timing: bool = False, bgr: bool = False,
    ) -> ObbResult:
        """Finds the objects in one image and their rotated boxes. ``source`` is what :meth:`folo.Detector.predict` takes.

        A box counts from a score of ``conf`` on, by default 0.25. Of two that overlap by more than ``iou``, by default 0.45
        and measured on the rotated shapes, the better one stays. With ``agnostic_nms=True`` that also holds for boxes of
        different classes. A model whose ``info.head_mode`` is ``"o2o"`` needs neither.

        ``classes`` are the ids or names of the only classes to look for. The others then do not count for ``max_det``.
        ``rect=True`` leaves out the padding that the image does not need, as in :meth:`Segmenter.predict`.
        """
        options = _task_options(
            conf=conf, iou=iou, imgsz=imgsz, rect=rect, max_det=max_det, classes=_wanted_classes(classes),
            agnostic_nms=agnostic_nms, detailed_timing=detailed_timing,
        )
        known = self._info.classes
        return self._run(source, options, bgr, lambda found, _: decode_obb(found, known))


class SemanticSegmenter(_TaskModel):
    """Loaded semantic segmentation model: it gives every pixel a class, such as road, sky or car."""

    _symbols, _struct, _layout = "semseg", CFoloSemsegResult, SEMSEG_RESULT

    def __call__(self, source: Any, **options: Any) -> SemsegResult:
        """Shorthand for :meth:`predict`."""
        return self.predict(source, **options)

    def predict(
        self, source: Any, *, imgsz: Optional[int] = None, rect: bool = False, detailed_timing: bool = False, bgr: bool = False,
    ) -> SemsegResult:
        """The class of every pixel of one image, and how much of it each class covers.

        ``source`` is what :meth:`folo.Detector.predict` takes. The map has the size of the image, whatever ``imgsz`` is.
        ``rect=True`` leaves out the padding that the image does not need, as in :meth:`Segmenter.predict`.
        """
        options, classes = _task_options(imgsz=imgsz, rect=rect, detailed_timing=detailed_timing), self._info.classes
        return self._run(source, options, bgr, lambda found, owner: decode_class_map(found, classes, owner))


class DepthEstimator(_TaskModel):
    """Loaded depth model: it tells from a single image how far away every pixel is."""

    _symbols, _struct, _layout = "depth", CFoloDepthResult, DEPTH_RESULT

    def __call__(self, source: Any, **options: Any) -> DepthResult:
        """Shorthand for :meth:`predict`."""
        return self.predict(source, **options)

    def predict(
        self, source: Any, *, imgsz: Optional[int] = None, rect: bool = False, detailed_timing: bool = False, bgr: bool = False,
    ) -> DepthResult:
        """The depth of every pixel of one image, from ``info.min_depth`` to ``info.max_depth``.

        ``source`` is what :meth:`folo.Detector.predict` takes. The map has the size of the image, whatever ``imgsz`` is.
        ``rect=True`` leaves out the padding that the image does not need, as in :meth:`Segmenter.predict`.
        """
        return self._run(source, _task_options(imgsz=imgsz, rect=rect, detailed_timing=detailed_timing), bgr, decode_depth)


def _wanted_classes(classes: Any) -> Optional[Tuple[Union[int, str], ...]]:
    """Class ids and names as a tuple. A single one stands for itself: a name is not a list of letters."""
    if classes is None:
        return None
    try:
        wanted = (classes,) if isinstance(classes, (int, str)) else tuple(classes)
    except TypeError:
        raise _invalid_config(f"classes must be ids or names of classes, got {type(classes).__name__}") from None
    for item in wanted:
        if not (_is_strict_int(item) or isinstance(item, str)):
            raise _invalid_config(f"classes must be ids or names of classes, got {type(item).__name__}")
    return wanted


__all__ = ("Classifier", "DepthEstimator", "ObbDetector", "PoseEstimator", "Segmenter", "SemanticSegmenter", "inspect_task")
