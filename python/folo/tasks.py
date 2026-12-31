"""Instance segmentation and pose models over ``folo-ffi``, and which of the native models a ``.folo`` file needs."""

from __future__ import annotations

import ctypes
import struct
from typing import Any, Callable, ClassVar, Mapping, Optional, Type, TypeVar, Union

from ._decode import POSE_RESULT, SEGMENT_RESULT, decode_poses, decode_segments
from ._ffi import CFoloPoseResult, CFoloSegmentResult, PathLike, _require_bool, encode_cstr, get_lib
from ._images import FileImageSource, normalize_source
from .detector import LoadedModel, _build_predict_options, _fspath_str
from .types import PoseResult, SegmentResult

_R = TypeVar("_R")


def inspect_task(weights: PathLike, *, lib: Optional[PathLike] = None) -> str:
    """What the model in a ``.folo`` file does, without loading its weights.

    :class:`folo.Detector` runs ``"detect"``, :class:`folo.Segmenter` ``"segment"`` and :class:`folo.PoseEstimator`
    ``"pose"``. A file can hold other tasks, such as ``"classify"`` and ``"obb"``.
    """
    native, out = get_lib(lib), ctypes.c_void_p()
    native.check(native.folo_model_inspect_task(encode_cstr(_fspath_str(weights, name="weights"), name="weights"), ctypes.byref(out)))
    return native.take_text(out)


class _TaskModel(LoadedModel):
    """A detector with one more head. It takes one image at a time, in a square of ``imgsz`` pixels."""

    _struct: ClassVar[Type[ctypes.Structure]]
    _layout: ClassVar[struct.Struct]

    def _run(self, source: Any, options: Optional[bytes], bgr: bool, decode: Callable[..., _R]) -> _R:
        _require_bool(bgr, name="bgr")
        image = normalize_source(source, bgr=bgr)
        with self._lock:
            handle, found = self._require_handle_unlocked(), ctypes.POINTER(self._struct)()
            if isinstance(image, FileImageSource):
                rc = self._function(self._lib, "predict_file")(handle, encode_cstr(image.path, name="source"), options, ctypes.byref(found))
            else:
                rc = self._function(self._lib, "predict_image")(handle, ctypes.byref(image.to_c_view()), options, ctypes.byref(found))
            try:
                return decode(self._layout.unpack_from(self._lib._checked_result(rc, found, "prediction")))
            finally:
                if found:
                    self._function(self._lib, "result_free")(found)


class Segmenter(_TaskModel):
    """Loaded instance segmentation model: a detector that also finds the pixels of every object."""

    _symbols, _struct, _layout = "segment", CFoloSegmentResult, SEGMENT_RESULT

    def __call__(self, source: Any, **options: Any) -> SegmentResult:
        """Shorthand for :meth:`predict`."""
        return self.predict(source, **options)

    def predict(
        self, source: Any, *, conf: Optional[float] = None, iou: Optional[float] = None, imgsz: Optional[int] = None,
        max_det: Optional[int] = None, nms_kind: Optional[str] = None, multi_label: Optional[bool] = None,
        per_class_conf: Optional[Mapping[Union[int, str], float]] = None, conf_inclusive: bool = False,
        detailed_timing: bool = False, mask_threshold: Optional[float] = None, polygons: bool = False, bgr: bool = False,
    ) -> SegmentResult:
        """Finds the objects in one image and their masks. ``source`` is what :meth:`folo.Detector.predict` takes.

        A pixel belongs to an object when its probability is over ``mask_threshold``, by default 0.5. ``polygons=True`` also
        traces the outlines of the masks. ``nms_kind`` is ``"standard"`` or ``"diou"``.
        """
        options = _build_predict_options(
            conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, nms_kind=nms_kind, multi_label=multi_label,
            per_class_conf=per_class_conf, conf_inclusive=conf_inclusive, detailed_timing=detailed_timing,
            mask_threshold=mask_threshold, polygons=_require_bool(polygons, name="polygons"),
        )
        classes = self._info.classes
        return self._run(source, options, bgr, lambda found: decode_segments(found, classes, polygons))


class PoseEstimator(_TaskModel):
    """Loaded pose model: a detector that also places keypoints, such as the joints of a person, on every object."""

    _symbols, _struct, _layout = "pose", CFoloPoseResult, POSE_RESULT

    def __call__(self, source: Any, **options: Any) -> PoseResult:
        """Shorthand for :meth:`predict`."""
        return self.predict(source, **options)

    def predict(
        self, source: Any, *, conf: Optional[float] = None, iou: Optional[float] = None, imgsz: Optional[int] = None,
        max_det: Optional[int] = None, nms_kind: Optional[str] = None, multi_label: Optional[bool] = None,
        per_class_conf: Optional[Mapping[Union[int, str], float]] = None, conf_inclusive: bool = False,
        detailed_timing: bool = False, bgr: bool = False,
    ) -> PoseResult:
        """Finds the objects in one image and their keypoints. ``source`` is what :meth:`folo.Detector.predict` takes.

        ``info.kpt_shape`` tells how many keypoints an object has. ``nms_kind`` is ``"standard"`` or ``"diou"``.
        """
        options = _build_predict_options(
            conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, nms_kind=nms_kind, multi_label=multi_label,
            per_class_conf=per_class_conf, conf_inclusive=conf_inclusive, detailed_timing=detailed_timing,
        )
        classes, shape = self._info.classes, self._info.kpt_shape or (0, 3)
        return self._run(source, options, bgr, lambda found: decode_poses(found, classes, shape))


__all__ = ("PoseEstimator", "Segmenter", "inspect_task")
