"""High-level Detector class, compute device enumeration, and model export."""

from __future__ import annotations

import ctypes
import json
import os
from itertools import groupby
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union, cast

from ._ffi import (
    CFoloBatchPrediction,
    CFoloImageView,
    CFoloPrediction,
    _NativeHandle,
    _options,
    encode_cstr,
    encode_options_json,
    get_lib,
)
from ._images import (
    FileImageSource,
    MemoryImageSource,
    NormalizedSource,
    normalize_source,
)
from .errors import FoloInvalidUtf8Error, FoloStatus, _invalid_config
from .types import (
    DetectionBox,
    DetectorInfo,
    DevicesReport,
    EffectiveInference,
    ExportResult,
    PredictionResult,
    ProfileReport,
    Timing,
)

PathLike = Union[str, os.PathLike[str]]


def _require_bool(val: Any, *, name: str) -> bool:
    if not isinstance(val, bool):
        raise _invalid_config(f"{name} must be a bool, got {type(val).__name__}")
    return val


def _fspath_str(path: PathLike, *, name: str) -> str:
    if not isinstance(path, (str, os.PathLike)):
        raise _invalid_config(f"{name} must be a str or PathLike, got {type(path).__name__}")
    raw = os.fspath(path)
    if isinstance(raw, bytes):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FoloInvalidUtf8Error(
                f"{name} bytes are not valid UTF-8: {exc}",
                status=FoloStatus.INVALID_UTF8,
                code="invalid_utf8",
            ) from exc
    return raw


def _enabled_flags(**flags: bool) -> Dict[str, bool]:
    return {name: True for name, value in flags.items() if _require_bool(value, name=name)}


def _build_predict_options(
    opts: Dict[str, Any],
    *,
    per_class_conf: Optional[Mapping[Union[int, str], float]],
    conf_inclusive: bool,
    detailed_timing: bool,
) -> Optional[bytes]:
    nms_kind = opts.get("nms_kind")
    if nms_kind is not None and isinstance(nms_kind, Mapping):
        opts["nms_kind"] = dict(nms_kind)
    if per_class_conf is not None:
        if not isinstance(per_class_conf, Mapping):
            raise _invalid_config(f"per_class_conf must be a mapping, got {type(per_class_conf).__name__}")
        norm_pcc: Dict[str, Any] = {}
        for k, v in per_class_conf.items():
            if isinstance(k, bool) or not isinstance(k, (int, str)):
                raise _invalid_config(f"per_class_conf key must be an int or str class ID, got {type(k).__name__}")
            key_str = str(k)
            if key_str in norm_pcc:
                raise _invalid_config(f"duplicate per_class_conf key for class ID {key_str!r}")
            norm_pcc[key_str] = v
        opts["per_class_conf"] = norm_pcc
    if _require_bool(conf_inclusive, name="conf_inclusive"):
        opts["conf_inclusive"] = True
    if _require_bool(detailed_timing, name="detailed_timing"):
        opts["detailed_timing"] = True
    return encode_options_json(opts)


def _prediction_from_c(pred: CFoloPrediction, classes: Tuple[str, ...]) -> PredictionResult:
    raw_json_bytes = pred.json
    parsed: Dict[str, Any] = json.loads(raw_json_bytes.decode("utf-8")) if raw_json_bytes else {}
    json_boxes = parsed.get("boxes") if isinstance(parsed.get("boxes"), list) else ()
    boxes_list: List[DetectionBox] = []
    dets = pred.detections
    for i in range(pred.num_detections):
        d = dets[i]
        cid = d.class_id
        if 0 <= cid < len(classes):
            cname = classes[cid]
        elif i < len(json_boxes) and isinstance(json_boxes[i], dict):
            cname = str(json_boxes[i].get("name", ""))
        else:
            cname = ""
        boxes_list.append(DetectionBox(d.x1, d.y1, d.x2, d.y2, d.score, cid, cname))
    t = pred.timing
    timing = Timing(t.preprocess_ms, t.inference_ms, t.postprocess_ms, t.total_ms)
    eff = EffectiveInference.from_dict(parsed.get("effective") or {})
    iou_rb = parsed.get("iou_rank_blend")
    return PredictionResult(
        width=pred.width,
        height=pred.height,
        boxes=tuple(boxes_list),
        timing=timing,
        device=str(parsed.get("device", "")),
        precision=str(parsed.get("precision", "")),
        effective=eff,
        iou_rank_blend=float(iou_rb) if iou_rb is not None else None,
        raw_json=parsed,
    )


class Detector(_NativeHandle):
    """Loaded native FOLO v1 (``folo-*``) or v2 (``folo2-*``) object detector.

    Supports context-manager cleanup (``with folo.Detector("folo-n.folo") as det:``)
    as well as explicit :meth:`close` and finalizer cleanup.

    Args:
        weights: Path to a ``.folo`` checkpoint or weights file.
        device: Target compute device (``"auto"``, ``"cpu"``, ``"gpu"``, ``"gpu:<n>"``, ``"cuda"``, ``"cuda:<n>"``).
        precision: Compute precision (``"f32"``, ``"f16"``, or ``"int8"`` on CPU).
        imgsz: Optional default input size override (multiple of 32 in ``32..=8192``).
        tensor_cores: Enable experimental GPU cooperative-matrix F16 tensor-core kernels.
        lib: Optional explicit path to the ``folo_ffi`` shared library.
    """

    def __init__(
        self,
        weights: PathLike,
        device: str = "auto",
        precision: str = "f32",
        *,
        imgsz: Optional[int] = None,
        tensor_cores: bool = False,
        lib: Optional[PathLike] = None,
    ) -> None:
        native = get_lib(lib)
        super().__init__(native, "Detector", native.folo_detector_free)

        weights_bytes = encode_cstr(_fspath_str(weights, name="weights"), name="weights")
        load_opts: Dict[str, Any] = {"device": device, "precision": precision}
        if imgsz is not None:
            load_opts["imgsz"] = imgsz
        if _require_bool(tensor_cores, name="tensor_cores"):
            load_opts["tensor_cores"] = True
        opts_bytes = encode_options_json(load_opts)

        handle = ctypes.c_void_p()
        rc = self._lib.folo_detector_load(weights_bytes, opts_bytes, ctypes.byref(handle))
        self._lib.check(rc)
        self._handle = handle
        try:
            info = native._call_json(native.folo_detector_info_json, self._require_handle_unlocked())
            self._info = DetectorInfo.from_dict(info)
        except BaseException:
            self.close()
            raise

    @property
    def info(self) -> DetectorInfo:
        """Metadata of the loaded checkpoint (family, classes, device, precision, profile tier)."""
        with self._lock:
            self._require_handle_unlocked()
            return self._info

    @property
    def classes(self) -> Tuple[str, ...]:
        """Tuple of class names indexed by ``class_id``."""
        return self.info.classes

    def __enter__(self) -> Detector:
        with self._lock:
            self._require_handle_unlocked()
        return self

    def __call__(self, source: Any, **kwargs: Any) -> PredictionResult:
        """Shorthand alias for :meth:`predict`."""
        return self.predict(source, **kwargs)

    def predict(
        self,
        source: Any,
        *,
        preset: Optional[str] = "balanced",
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        max_det: Optional[int] = None,
        rect: Optional[bool] = None,
        head: Optional[str] = None,
        fusion: Optional[str] = None,
        fusion_iou: Optional[float] = None,
        score: Optional[str] = None,
        nms_kind: Optional[Union[str, Mapping[str, Any]]] = None,
        nms_sigma: Optional[float] = None,
        iou_alpha: Optional[float] = None,
        iou_rank_blend: Optional[float] = None,
        refine_edges: Optional[bool] = None,
        multi_label: Optional[bool] = None,
        per_class_conf: Optional[Mapping[Union[int, str], float]] = None,
        conf_inclusive: bool = False,
        detailed_timing: bool = False,
        bgr: bool = False,
    ) -> PredictionResult:
        """Runs single-image object detection on a path, NumPy array, PIL image, or raw buffer."""
        opts_bytes = _build_predict_options(
            _options(
                preset=preset, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, rect=rect,
                head=head, fusion=fusion, fusion_iou=fusion_iou, score=score, nms_kind=nms_kind,
                nms_sigma=nms_sigma, iou_alpha=iou_alpha, iou_rank_blend=iou_rank_blend,
                refine_edges=refine_edges, multi_label=multi_label,
            ),
            per_class_conf=per_class_conf,
            conf_inclusive=conf_inclusive,
            detailed_timing=detailed_timing,
        )
        _require_bool(bgr, name="bgr")
        normalized = normalize_source(source, bgr=bgr)
        with self._lock:
            handle = self._require_handle_unlocked()
            classes = self._info.classes
            pred_ptr = ctypes.POINTER(CFoloPrediction)()
            if isinstance(normalized, FileImageSource):
                path_bytes = encode_cstr(normalized.path, name="source")
                rc = self._lib.folo_detector_predict_file(
                    handle, path_bytes, opts_bytes, ctypes.byref(pred_ptr)
                )
            elif normalized.stride_bytes == 0:
                predict = (
                    self._lib.folo_detector_predict_rgb
                    if normalized.channels == 3
                    else self._lib.folo_detector_predict_rgba
                )
                rc = predict(
                    handle,
                    normalized.ptr,
                    normalized.data_len,
                    normalized.width,
                    normalized.height,
                    opts_bytes,
                    ctypes.byref(pred_ptr),
                )
            else:
                view = normalized.to_c_view()
                rc = self._lib.folo_detector_predict_image(
                    handle, ctypes.byref(view), opts_bytes, ctypes.byref(pred_ptr)
                )
            try:
                pred = self._lib._checked_result(rc, pred_ptr, "prediction")
                return _prediction_from_c(pred, classes)
            finally:
                if pred_ptr:
                    self._lib.folo_prediction_free(pred_ptr)

    def _run_batch_unlocked(
        self,
        handle: ctypes.c_void_p,
        items: Sequence[NormalizedSource],
        opts_bytes: Optional[bytes],
    ) -> List[PredictionResult]:
        # Each run has one source type. Empty batches still go through native option validation.
        count = len(items)
        inputs: Optional[ctypes.Array]
        if items and isinstance(items[0], FileImageSource):
            files = cast(Sequence[FileImageSource], items)
            encoded = [encode_cstr(item.path, name="source") for item in files]
            inputs = (ctypes.c_char_p * count)(*encoded)
            predict = self._lib.folo_detector_predict_batch_files
        else:
            inputs = None
            if count:
                images = cast(Sequence[MemoryImageSource], items)
                inputs = (CFoloImageView * count)(*(item.to_c_view() for item in images))
            predict = self._lib.folo_detector_predict_batch_rgb
        batch_ptr = ctypes.POINTER(CFoloBatchPrediction)()
        rc = predict(handle, inputs, count, opts_bytes, ctypes.byref(batch_ptr))
        try:
            batch = self._lib._checked_result(rc, batch_ptr, "batch prediction")
            classes = self._info.classes
            return [_prediction_from_c(batch.items[i], classes) for i in range(batch.count)]
        finally:
            if batch_ptr:
                self._lib.folo_batch_prediction_free(batch_ptr)

    def predict_batch(
        self,
        sources: Iterable[Any],
        *,
        preset: Optional[str] = "balanced",
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        imgsz: Optional[int] = None,
        max_det: Optional[int] = None,
        rect: Optional[bool] = None,
        head: Optional[str] = None,
        fusion: Optional[str] = None,
        fusion_iou: Optional[float] = None,
        score: Optional[str] = None,
        nms_kind: Optional[Union[str, Mapping[str, Any]]] = None,
        nms_sigma: Optional[float] = None,
        iou_alpha: Optional[float] = None,
        iou_rank_blend: Optional[float] = None,
        refine_edges: Optional[bool] = None,
        multi_label: Optional[bool] = None,
        per_class_conf: Optional[Mapping[Union[int, str], float]] = None,
        conf_inclusive: bool = False,
        detailed_timing: bool = False,
        bgr: bool = False,
    ) -> List[PredictionResult]:
        """Runs batched object detection across an iterable of image sources.

        Homogeneous path batches execute as a single native ``folo_detector_predict_batch_files`` call,
        homogeneous in-memory batches (NumPy, PIL, ``ImageInput``) execute as a single native
        ``folo_detector_predict_batch_rgb`` call, and mixed path/buffer batches preserve input order
        by grouping contiguous file/memory runs (so ``rect=True`` shared-canvas sizing applies per
        contiguous run when mixing paths and in-memory buffers).
        """
        _require_bool(bgr, name="bgr")
        if isinstance(sources, (str, bytes, bytearray, memoryview, os.PathLike)):
            raise _invalid_config(
                "predict_batch expects an iterable of image sources, not a single path or bytes buffer; "
                "use predict() for a single image"
            )
        opts_bytes = _build_predict_options(
            _options(
                preset=preset, conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, rect=rect,
                head=head, fusion=fusion, fusion_iou=fusion_iou, score=score, nms_kind=nms_kind,
                nms_sigma=nms_sigma, iou_alpha=iou_alpha, iou_rank_blend=iou_rank_blend,
                refine_edges=refine_edges, multi_label=multi_label,
            ),
            per_class_conf=per_class_conf,
            conf_inclusive=conf_inclusive,
            detailed_timing=detailed_timing,
        )
        normalized = [normalize_source(s, bgr=bgr) for s in sources]
        with self._lock:
            handle = self._require_handle_unlocked()
            if not normalized:
                return self._run_batch_unlocked(handle, (), opts_bytes)
            results: List[PredictionResult] = []
            for _, run in groupby(normalized, key=type):
                results.extend(self._run_batch_unlocked(handle, list(run), opts_bytes))
            return results

    def profile(
        self,
        source: Optional[Any] = None,
        *,
        budget_ms: Optional[float] = None,
        override_preset: Optional[str] = None,
        task: Optional[str] = None,
        imgsz: Optional[int] = None,
        rect: Optional[bool] = None,
        conf: Optional[float] = None,
        max_det: Optional[int] = None,
        head: Optional[str] = None,
        warmup: Optional[int] = None,
        repeats: Optional[int] = None,
        bgr: bool = False,
    ) -> ProfileReport:
        """Profiles ``fast``, ``balanced``, and ``accurate`` presets on live hardware.

        Passing ``source=None`` uses FOLO's deterministic synthetic probe image (matching ``folo profile``).
        """
        opts = _options(
            budget_ms=budget_ms, override_preset=override_preset, task=task, imgsz=imgsz, rect=rect,
            conf=conf, max_det=max_det, head=head, warmup=warmup, repeats=repeats,
        )
        _require_bool(bgr, name="bgr")
        opts_bytes = encode_options_json(opts)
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
                    self._lib.folo_detector_profile_rgb, handle, ptr, len(rgb_bytes), width, height, opts_bytes
                )
            return ProfileReport.from_dict(data)


def devices(*, lib: Optional[PathLike] = None) -> DevicesReport:
    """Enumerates available compute devices (CPU + physical ``wgpu`` GPUs)."""
    native = get_lib(lib)
    return DevicesReport.from_dict(native._call_json(native.folo_devices_json))


def export(
    model_path: PathLike,
    format: str,
    output_path: PathLike,
    *,
    imgsz: Optional[int] = None,
    batch: Optional[int] = None,
    dynamic: bool = False,
    dynamic_batch: bool = False,
    dynamic_hw: bool = False,
    half: bool = False,
    project_neck: bool = False,
    decode: bool = False,
    max_det: Optional[int] = None,
    head: Optional[str] = None,
    lib: Optional[PathLike] = None,
) -> ExportResult:
    """Exports a ``.folo`` checkpoint to ``"folo"``, ``"folo-f16"``, ``"weights"``, or ``"onnx"``.

    Preserves ``folo.coco_fit`` metadata across ``.folo`` outputs and writes atomically via a sibling
    temporary file (overwriting ``output_path`` if it already exists).
    """
    native = get_lib(lib)
    src_bytes = encode_cstr(_fspath_str(model_path, name="model_path"), name="model_path")
    fmt_bytes = encode_cstr(format, name="format")
    dst_bytes = encode_cstr(_fspath_str(output_path, name="output_path"), name="output_path")

    opts = _options(imgsz=imgsz, batch=batch)
    opts.update(
        _enabled_flags(
            dynamic=dynamic, dynamic_batch=dynamic_batch, dynamic_hw=dynamic_hw,
            half=half, project_neck=project_neck, decode=decode,
        )
    )
    opts.update(_options(max_det=max_det, head=head))
    data = native._call_json(native.folo_export, src_bytes, fmt_bytes, dst_bytes, encode_options_json(opts))
    return ExportResult.from_dict(data)
