"""High-level Detector class, compute device enumeration, and model export."""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from itertools import groupby
from typing import Any, Callable, ClassVar, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union, cast

from ._canvas import check_frame, check_side
from ._decode import PREDICTION, decode_prediction
from ._ffi import (
    DEFAULT_PRESET, CFoloBatchPrediction, CFoloImageView, CFoloPrediction, PathLike,
    _NativeHandle, _is_strict_int, _options, _require_bool,
    encode_cstr, encode_options_json, get_lib,
)
from ._images import FileImageSource, MemoryImageSource, NormalizedSource, normalize_source, runs_no_user_code
from .errors import FoloStatus, _invalid_config, _status_error
from .types import DetectorInfo, DevicesReport, ExportResult, PredictionResult, ProfileReport


def _fspath_str(path: PathLike, *, name: str) -> str:
    if not isinstance(path, (str, os.PathLike)):
        raise _invalid_config(f"{name} must be a str or PathLike, got {type(path).__name__}")
    raw = os.fspath(path)
    if isinstance(raw, bytes):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _status_error(FoloStatus.INVALID_UTF8, f"{name} bytes are not valid UTF-8: {exc}") from exc
    return raw


def _enabled_flags(**flags: bool) -> Dict[str, bool]:
    return {name: True for name, value in flags.items() if _require_bool(value, name=name)}


def _encode_predict_options(
    *, per_class_conf: Optional[Mapping[Union[int, str], float]],
    conf_inclusive: bool, detailed_timing: bool, **raw_opts: Any,
) -> Optional[bytes]:
    opts = _options(**raw_opts)
    if isinstance(opts.get("nms_kind"), Mapping):
        opts["nms_kind"] = dict(opts["nms_kind"])
    if per_class_conf is not None:
        if not isinstance(per_class_conf, Mapping):
            raise _invalid_config(f"per_class_conf must be a mapping, got {type(per_class_conf).__name__}")
        norm_pcc: Dict[str, Any] = {}
        for k, v in per_class_conf.items():
            if not (_is_strict_int(k) or isinstance(k, str)):
                raise _invalid_config(f"per_class_conf key must be an int or str class ID, got {type(k).__name__}")
            key_str = str(k)
            if key_str in norm_pcc:
                raise _invalid_config(f"duplicate per_class_conf key for class ID {key_str!r}")
            norm_pcc[key_str] = v
        opts["per_class_conf"] = norm_pcc
    opts.update(_enabled_flags(conf_inclusive=conf_inclusive, detailed_timing=detailed_timing))
    return encode_options_json(opts)


# `typed` keeps apart arguments that compare equal but encode differently (`1`, `1.0` and `True`).
_cached_predict_options = lru_cache(maxsize=64, typed=True)(_encode_predict_options)


def _build_predict_options(**opts: Any) -> Optional[bytes]:
    """The options JSON of a call. A loop repeats its settings on every frame, so scalar ones are encoded once."""
    if opts["per_class_conf"] is None and (opts["nms_kind"] is None or isinstance(opts["nms_kind"], str)):
        try: return _cached_predict_options(**opts)
        except TypeError: pass  # An unhashable value: encoding it raises the SDK's own error.
    return _encode_predict_options(**opts)


class LoadedModel(_NativeHandle):
    """A ``.folo`` network in the native library: what :class:`Detector` and the models of :mod:`folo.tasks` share."""

    #: Its functions in the C ABI are called ``folo_<this>_*``.
    _symbols: ClassVar[str]

    def __init__(
        self, weights: PathLike, device: str = "auto", precision: str = "f32",
        *, imgsz: Optional[int] = None, tensor_cores: bool = False, lib: Optional[PathLike] = None,
    ) -> None:
        native = get_lib(lib)
        super().__init__(native, type(self).__name__, self._function(native, "free"))
        weights_bytes = encode_cstr(_fspath_str(weights, name="weights"), name="weights")
        load_opts = {**_options(device=device, precision=precision, imgsz=imgsz), **_enabled_flags(tensor_cores=tensor_cores)}
        self._open(self._function(native, "load"), weights_bytes, encode_options_json(load_opts))
        try:
            self._info = DetectorInfo.from_dict(native._call_json(self._function(native, "info_json"), self._require_handle_unlocked()))
        except BaseException:
            self.close()
            raise

    def _function(self, lib: Any, name: str) -> Callable[..., Any]:
        return getattr(lib, f"folo_{self._symbols}_{name}")

    @property
    def info(self) -> DetectorInfo:
        """Metadata of the loaded checkpoint, such as its family, classes, device and precision."""
        with self._lock:
            self._require_handle_unlocked()
            return self._info

    @property
    def classes(self) -> Tuple[str, ...]:
        """Tuple of class names indexed by ``class_id``."""
        return self.info.classes


class Detector(LoadedModel):
    """Loaded native FOLO v1 (``folo-*``) or v2 (``folo2-*``) object detector."""

    _symbols = "detector"

    def __call__(self, source: Any, **kwargs: Any) -> PredictionResult:
        """Shorthand alias for :meth:`predict`."""
        return self.predict(source, **kwargs)

    def predict(
        self, source: Any, *, preset: Optional[str] = DEFAULT_PRESET, conf: Optional[float] = None,
        iou: Optional[float] = None, imgsz: Optional[int] = None, max_det: Optional[int] = None,
        rect: Optional[bool] = None, head: Optional[str] = None, fusion: Optional[str] = None,
        fusion_iou: Optional[float] = None, score: Optional[str] = None,
        nms_kind: Optional[Union[str, Mapping[str, Any]]] = None, nms_sigma: Optional[float] = None,
        iou_alpha: Optional[float] = None, iou_rank_blend: Optional[float] = None,
        refine_edges: Optional[bool] = None, multi_label: Optional[bool] = None,
        per_class_conf: Optional[Mapping[Union[int, str], float]] = None,
        conf_inclusive: bool = False, detailed_timing: bool = False, bgr: bool = False,
    ) -> PredictionResult:
        """Runs single-image object detection on a path, NumPy array, PIL image, or raw buffer.

        ``bgr=True`` says that a frame in memory has blue first, as OpenCV's do. It is read where it is, like an RGB one.
        """
        opts_bytes = _build_predict_options(
            preset=preset, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, rect=rect,
            head=head, fusion=fusion, fusion_iou=fusion_iou, score=score, nms_kind=nms_kind,
            nms_sigma=nms_sigma, iou_alpha=iou_alpha, iou_rank_blend=iou_rank_blend,
            refine_edges=refine_edges, multi_label=multi_label,
            per_class_conf=per_class_conf, conf_inclusive=conf_inclusive, detailed_timing=detailed_timing,
        )
        _require_bool(bgr, name="bgr")
        normalized = normalize_source(source, bgr=bgr)
        with self._lock:
            handle, classes = self._require_handle_unlocked(), self._info.classes
            pred_ptr = ctypes.POINTER(CFoloPrediction)()
            if isinstance(normalized, FileImageSource):
                rc = self._lib.folo_detector_predict_file(
                    handle, encode_cstr(normalized.path, name="source"), opts_bytes, ctypes.byref(pred_ptr),
                )
            elif normalized.stride_bytes == 0 and not normalized.bgr:
                fn = self._lib.folo_detector_predict_rgb if normalized.channels == 3 else self._lib.folo_detector_predict_rgba
                rc = fn(handle, normalized.ptr, normalized.data_len, normalized.width, normalized.height, opts_bytes, ctypes.byref(pred_ptr))
            else:
                view = normalized.to_c_view()
                rc = self._lib.folo_detector_predict_image(handle, ctypes.byref(view), opts_bytes, ctypes.byref(pred_ptr))
            try:
                return decode_prediction(PREDICTION.unpack_from(self._lib._checked_result(rc, pred_ptr, "prediction")), classes)
            finally:
                if pred_ptr:
                    self._lib.folo_prediction_free(pred_ptr)

    def _run_batch_unlocked(
        self, handle: ctypes.c_void_p, items: Sequence[NormalizedSource], opts_bytes: Optional[bytes],
    ) -> List[PredictionResult]:
        count = len(items)
        inputs: Optional[ctypes.Array]
        if items and isinstance(items[0], FileImageSource):
            encoded = [encode_cstr(item.path, name="source") for item in cast(Sequence[FileImageSource], items)]
            inputs, predict = (ctypes.c_char_p * count)(*encoded), self._lib.folo_detector_predict_batch_files
        else:
            images = cast(Sequence[MemoryImageSource], items)
            inputs = (CFoloImageView * count)(*(item.to_c_view() for item in images)) if count else None
            predict = self._lib.folo_detector_predict_batch_rgb
        batch_ptr = ctypes.POINTER(CFoloBatchPrediction)()
        rc = predict(handle, inputs, count, opts_bytes, ctypes.byref(batch_ptr))
        try:
            batch = self._lib._checked_result(rc, batch_ptr, "batch prediction")
            classes = self._info.classes
            return [decode_prediction(PREDICTION.unpack_from(batch.items[i]), classes) for i in range(batch.count)]
        finally:
            if batch_ptr:
                self._lib.folo_batch_prediction_free(batch_ptr)

    def predict_batch(
        self, sources: Iterable[Any], *, preset: Optional[str] = DEFAULT_PRESET, conf: Optional[float] = None,
        iou: Optional[float] = None, imgsz: Optional[int] = None, max_det: Optional[int] = None,
        rect: Optional[bool] = None, head: Optional[str] = None, fusion: Optional[str] = None,
        fusion_iou: Optional[float] = None, score: Optional[str] = None,
        nms_kind: Optional[Union[str, Mapping[str, Any]]] = None, nms_sigma: Optional[float] = None,
        iou_alpha: Optional[float] = None, iou_rank_blend: Optional[float] = None,
        refine_edges: Optional[bool] = None, multi_label: Optional[bool] = None,
        per_class_conf: Optional[Mapping[Union[int, str], float]] = None,
        conf_inclusive: bool = False, detailed_timing: bool = False, bgr: bool = False,
    ) -> List[PredictionResult]:
        """Runs batched object detection across an iterable of image sources."""
        _require_bool(bgr, name="bgr")
        if isinstance(sources, (str, bytes, bytearray, memoryview, os.PathLike)):
            raise _invalid_config(
                "predict_batch expects an iterable of image sources, not a single path or bytes buffer; "
                "use predict() for a single image"
            )
        opts_bytes = _build_predict_options(
            preset=preset, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, rect=rect,
            head=head, fusion=fusion, fusion_iou=fusion_iou, score=score, nms_kind=nms_kind,
            nms_sigma=nms_sigma, iou_alpha=iou_alpha, iou_rank_blend=iou_rank_blend,
            refine_edges=refine_edges, multi_label=multi_label,
            per_class_conf=per_class_conf, conf_inclusive=conf_inclusive, detailed_timing=detailed_timing,
        )
        # A generator, or a source with code of its own, may reuse an image or buffer that an earlier item lent.
        borrow = type(sources) in (list, tuple) and all(map(runs_no_user_code, sources))
        normalized = [normalize_source(s, bgr=bgr, borrow=borrow) for s in sources]
        with self._lock:
            handle = self._require_handle_unlocked()
            if not normalized:
                return self._run_batch_unlocked(handle, (), opts_bytes)
            return [r for _, run in groupby(normalized, key=type) for r in self._run_batch_unlocked(handle, list(run), opts_bytes)]

    def profile(
        self, source: Optional[Any] = None, *, budget_ms: Optional[float] = None,
        override_preset: Optional[str] = None, task: Optional[str] = None, imgsz: Optional[int] = None,
        rect: Optional[bool] = None, conf: Optional[float] = None, max_det: Optional[int] = None,
        head: Optional[str] = None, warmup: Optional[int] = None, repeats: Optional[int] = None, bgr: bool = False,
    ) -> ProfileReport:
        """Profiles ``fast``, ``balanced``, and ``accurate`` presets on live hardware."""
        _require_bool(bgr, name="bgr")
        opts_bytes = encode_options_json(_options(
            budget_ms=budget_ms, override_preset=override_preset, task=task, imgsz=imgsz, rect=rect,
            conf=conf, max_det=max_det, head=head, warmup=warmup, repeats=repeats,
        ))
        normalized = normalize_source(source, bgr=bgr) if source is not None else None
        with self._lock:
            handle = self._require_handle_unlocked()
            if normalized is None or isinstance(normalized, FileImageSource):
                path = encode_cstr(normalized.path, name="source") if normalized is not None else None
                data = self._lib._call_json(self._lib.folo_detector_profile_file, handle, path, opts_bytes)
            else:
                rgb_bytes, width, height = normalized.to_tight_rgb_bytes()
                ptr = ctypes.cast(rgb_bytes, ctypes.c_void_p).value
                data = self._lib._call_json(
                    self._lib.folo_detector_profile_rgb, handle, ptr, len(rgb_bytes), width, height, opts_bytes,
                )
            return ProfileReport.from_dict(data)


def devices(*, lib: Optional[PathLike] = None) -> DevicesReport:
    """Enumerates available compute devices (CPU + physical ``wgpu`` GPUs)."""
    native = get_lib(lib)
    return DevicesReport.from_dict(native._call_json(native.folo_devices_json))


def export(
    model_path: PathLike, format: str, output_path: PathLike, *,
    imgsz: Optional[int] = None, batch: Optional[int] = None, dynamic: bool = False,
    dynamic_batch: bool = False, dynamic_hw: bool = False, half: bool = False,
    project_neck: bool = False, decode: bool = False, max_det: Optional[int] = None,
    head: Optional[str] = None, frame: Optional[Tuple[int, int]] = None, lib: Optional[PathLike] = None,
) -> ExportResult:
    """Exports a ``.folo`` checkpoint to ``"folo"``, ``"folo-f16"``, ``"weights"``, or ``"onnx"``.

    An ONNX graph is a square of ``imgsz`` pixels, or has the shape of the pictures of a camera whose ``(width, height)`` is
    ``frame``. Raises :class:`folo.FoloInvalidWeightsError` if the averaged weights of a checkpoint do not match their
    checksum.
    """
    if imgsz is not None:
        check_side(imgsz)
    frame, native = check_frame(frame), get_lib(lib)
    opts = {
        **_options(imgsz=imgsz, frame=frame, batch=batch, max_det=max_det, head=head),
        **_enabled_flags(
            dynamic=dynamic, dynamic_batch=dynamic_batch, dynamic_hw=dynamic_hw,
            half=half, project_neck=project_neck, decode=decode,
        ),
    }
    data = native._call_json(
        native.folo_export,
        encode_cstr(_fspath_str(model_path, name="model_path"), name="model_path"),
        encode_cstr(format, name="format"),
        encode_cstr(_fspath_str(output_path, name="output_path"), name="output_path"),
        encode_options_json(opts),
    )
    return ExportResult.from_dict(data)
