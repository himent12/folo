"""High-level Detector class, compute device enumeration, and model export."""

from __future__ import annotations

import ctypes
import json
import os
import threading
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from ._ffi import (
    CFoloBatchPrediction,
    CFoloImageView,
    CFoloPrediction,
    FoloLib,
    encode_cstr,
    encode_options_json,
    get_lib,
)
from ._images import (
    FileImageSource,
    MemoryImageSource,
    normalize_optional_profile_source,
    normalize_source,
)
from .errors import (
    FoloInternalError,
    FoloInvalidConfigError,
    FoloInvalidHandleError,
    FoloInvalidUtf8Error,
    FoloStatus,
)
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
        raise FoloInvalidConfigError(
            f"{name} must be a bool, got {type(val).__name__}",
            status=FoloStatus.INVALID_CONFIG,
            code="invalid_config",
        )
    return val


def _fspath_str(path: PathLike, *, name: str) -> str:
    if not isinstance(path, (str, os.PathLike)):
        raise FoloInvalidConfigError(
            f"{name} must be a str or PathLike, got {type(path).__name__}",
            status=FoloStatus.INVALID_CONFIG,
            code="invalid_config",
        )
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


def _build_predict_options(
    *,
    preset: Optional[str],
    conf: Optional[float],
    iou: Optional[float],
    imgsz: Optional[int],
    max_det: Optional[int],
    rect: Optional[bool],
    head: Optional[str],
    fusion: Optional[str],
    fusion_iou: Optional[float],
    score: Optional[str],
    nms_kind: Optional[Union[str, Mapping[str, Any]]],
    nms_sigma: Optional[float],
    iou_alpha: Optional[float],
    iou_rank_blend: Optional[float],
    refine_edges: Optional[bool],
    multi_label: Optional[bool],
    per_class_conf: Optional[Mapping[Union[int, str], float]],
    conf_inclusive: bool,
    detailed_timing: bool,
) -> Optional[bytes]:
    opts: Dict[str, Any] = {}
    if preset is not None:
        opts["preset"] = preset
    if conf is not None:
        opts["conf"] = conf
    if iou is not None:
        opts["iou"] = iou
    if imgsz is not None:
        opts["imgsz"] = imgsz
    if max_det is not None:
        opts["max_det"] = max_det
    if rect is not None:
        opts["rect"] = rect
    if head is not None:
        opts["head"] = head
    if fusion is not None:
        opts["fusion"] = fusion
    if fusion_iou is not None:
        opts["fusion_iou"] = fusion_iou
    if score is not None:
        opts["score"] = score
    if nms_kind is not None:
        opts["nms_kind"] = dict(nms_kind) if isinstance(nms_kind, Mapping) else nms_kind
    if nms_sigma is not None:
        opts["nms_sigma"] = nms_sigma
    if iou_alpha is not None:
        opts["iou_alpha"] = iou_alpha
    if iou_rank_blend is not None:
        opts["iou_rank_blend"] = iou_rank_blend
    if refine_edges is not None:
        opts["refine_edges"] = refine_edges
    if multi_label is not None:
        opts["multi_label"] = multi_label
    if per_class_conf is not None:
        if not isinstance(per_class_conf, Mapping):
            raise FoloInvalidConfigError(
                f"per_class_conf must be a mapping, got {type(per_class_conf).__name__}",
                status=FoloStatus.INVALID_CONFIG,
                code="invalid_config",
            )
        norm_pcc: Dict[str, Any] = {}
        for k, v in per_class_conf.items():
            if isinstance(k, bool) or not isinstance(k, (int, str)):
                raise FoloInvalidConfigError(
                    f"per_class_conf key must be an int or str class ID, got {type(k).__name__}",
                    status=FoloStatus.INVALID_CONFIG,
                    code="invalid_config",
                )
            key_str = str(k)
            if key_str in norm_pcc:
                raise FoloInvalidConfigError(
                    f"duplicate per_class_conf key for class ID {key_str!r}",
                    status=FoloStatus.INVALID_CONFIG,
                    code="invalid_config",
                )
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
    num_dets = int(pred.num_detections)
    boxes_list: List[DetectionBox] = []
    if num_dets > 0:
        dets_ptr = pred.detections
        for i in range(num_dets):
            d = dets_ptr[i]
            cid = int(d.class_id)
            if 0 <= cid < len(classes):
                cname = classes[cid]
            elif i < len(json_boxes) and isinstance(json_boxes[i], dict):
                cname = str(json_boxes[i].get("name", ""))
            else:
                cname = ""
            boxes_list.append(
                DetectionBox(
                    x1=float(d.x1),
                    y1=float(d.y1),
                    x2=float(d.x2),
                    y2=float(d.y2),
                    conf=float(d.score),
                    class_id=cid,
                    class_name=cname,
                )
            )
    timing = Timing(
        preprocess_ms=float(pred.timing.preprocess_ms),
        inference_ms=float(pred.timing.inference_ms),
        postprocess_ms=float(pred.timing.postprocess_ms),
        total_ms=float(pred.timing.total_ms),
    )
    eff = EffectiveInference.from_dict(parsed.get("effective") or {})
    iou_rb = parsed.get("iou_rank_blend")
    return PredictionResult(
        width=int(pred.width),
        height=int(pred.height),
        boxes=tuple(boxes_list),
        timing=timing,
        device=str(parsed.get("device", "")),
        precision=str(parsed.get("precision", "")),
        effective=eff,
        iou_rank_blend=float(iou_rb) if iou_rb is not None else None,
        raw_json=parsed,
    )


class Detector:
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
        self._lock = threading.RLock()
        self._handle: Optional[ctypes.c_void_p] = None
        self._lib: FoloLib = get_lib(lib)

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
            self._info: DetectorInfo = self._fetch_info_unlocked()
        except BaseException:
            self.close()
            raise

    def _require_handle_unlocked(self) -> ctypes.c_void_p:
        if self._handle is None or not self._handle.value:
            raise FoloInvalidHandleError(
                "Detector handle has been closed",
                status=FoloStatus.INVALID_HANDLE,
                code="invalid_handle",
            )
        return self._handle

    def _fetch_info_unlocked(self) -> DetectorInfo:
        handle = self._require_handle_unlocked()
        out_json = ctypes.c_void_p()
        rc = self._lib.folo_detector_info_json(handle, ctypes.byref(out_json))
        self._lib.check(rc)
        return DetectorInfo.from_dict(self._lib.take_json(out_json))

    @property
    def closed(self) -> bool:
        """``True`` if :meth:`close` has been called and the native handle was freed."""
        return self._handle is None or not self._handle.value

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

    def close(self) -> None:
        """Releases the underlying native detector handle (idempotent)."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            handle = self._handle
            self._handle = None
            if handle is not None and handle.value:
                lib = getattr(self, "_lib", None)
                if lib is not None:
                    lib.folo_detector_free(handle)

    def __enter__(self) -> Detector:
        with self._lock:
            self._require_handle_unlocked()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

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
            preset=preset,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            rect=rect,
            head=head,
            fusion=fusion,
            fusion_iou=fusion_iou,
            score=score,
            nms_kind=nms_kind,
            nms_sigma=nms_sigma,
            iou_alpha=iou_alpha,
            iou_rank_blend=iou_rank_blend,
            refine_edges=refine_edges,
            multi_label=multi_label,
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
            elif normalized.stride_bytes == 0 and normalized.channels == 3:
                rc = self._lib.folo_detector_predict_rgb(
                    handle,
                    normalized.ptr,
                    normalized.data_len,
                    normalized.width,
                    normalized.height,
                    opts_bytes,
                    ctypes.byref(pred_ptr),
                )
            elif normalized.stride_bytes == 0 and normalized.channels == 4:
                rc = self._lib.folo_detector_predict_rgba(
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
                self._lib.check(rc)
                if not pred_ptr:
                    raise FoloInternalError(
                        "native prediction returned NULL pointer",
                        status=FoloStatus.INTERNAL,
                        code="internal",
                    )
                return _prediction_from_c(pred_ptr.contents, classes)
            finally:
                if pred_ptr:
                    self._lib.folo_prediction_free(pred_ptr)

    def _run_batch_files_unlocked(
        self,
        handle: ctypes.c_void_p,
        classes: Tuple[str, ...],
        items: Sequence[FileImageSource],
        opts_bytes: Optional[bytes],
    ) -> List[PredictionResult]:
        encoded = [encode_cstr(item.path, name="source") for item in items]
        count = len(encoded)
        arr_type = ctypes.c_char_p * count
        c_paths = arr_type(*encoded)
        batch_ptr = ctypes.POINTER(CFoloBatchPrediction)()
        rc = self._lib.folo_detector_predict_batch_files(
            handle, c_paths, count, opts_bytes, ctypes.byref(batch_ptr)
        )
        try:
            self._lib.check(rc)
            if not batch_ptr:
                raise FoloInternalError(
                    "native batch prediction returned NULL pointer",
                    status=FoloStatus.INTERNAL,
                    code="internal",
                )
            batch = batch_ptr.contents
            return [_prediction_from_c(batch.items[i], classes) for i in range(int(batch.count))]
        finally:
            if batch_ptr:
                self._lib.folo_batch_prediction_free(batch_ptr)

    def _run_batch_memory_unlocked(
        self,
        handle: ctypes.c_void_p,
        classes: Tuple[str, ...],
        items: Sequence[MemoryImageSource],
        opts_bytes: Optional[bytes],
    ) -> List[PredictionResult]:
        count = len(items)
        batch_ptr = ctypes.POINTER(CFoloBatchPrediction)()
        if count == 0:
            rc = self._lib.folo_detector_predict_batch_rgb(
                handle, None, 0, opts_bytes, ctypes.byref(batch_ptr)
            )
        else:
            arr_type = CFoloImageView * count
            c_views = arr_type(*(item.to_c_view() for item in items))
            rc = self._lib.folo_detector_predict_batch_rgb(
                handle, c_views, count, opts_bytes, ctypes.byref(batch_ptr)
            )
        try:
            self._lib.check(rc)
            if not batch_ptr:
                raise FoloInternalError(
                    "native batch prediction returned NULL pointer",
                    status=FoloStatus.INTERNAL,
                    code="internal",
                )
            batch = batch_ptr.contents
            return [_prediction_from_c(batch.items[i], classes) for i in range(int(batch.count))]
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
            raise FoloInvalidConfigError(
                "predict_batch expects an iterable of image sources, not a single path or bytes buffer; "
                "use predict() for a single image",
                status=FoloStatus.INVALID_CONFIG,
                code="invalid_config",
            )
        opts_bytes = _build_predict_options(
            preset=preset,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            max_det=max_det,
            rect=rect,
            head=head,
            fusion=fusion,
            fusion_iou=fusion_iou,
            score=score,
            nms_kind=nms_kind,
            nms_sigma=nms_sigma,
            iou_alpha=iou_alpha,
            iou_rank_blend=iou_rank_blend,
            refine_edges=refine_edges,
            multi_label=multi_label,
            per_class_conf=per_class_conf,
            conf_inclusive=conf_inclusive,
            detailed_timing=detailed_timing,
        )
        normalized = [normalize_source(s, bgr=bgr) for s in sources]
        with self._lock:
            handle = self._require_handle_unlocked()
            classes = self._info.classes
            if not normalized:
                return self._run_batch_memory_unlocked(handle, classes, (), opts_bytes)
            if all(isinstance(x, FileImageSource) for x in normalized):
                file_items = [x for x in normalized if isinstance(x, FileImageSource)]
                return self._run_batch_files_unlocked(handle, classes, file_items, opts_bytes)
            if all(isinstance(x, MemoryImageSource) for x in normalized):
                mem_items = [x for x in normalized if isinstance(x, MemoryImageSource)]
                return self._run_batch_memory_unlocked(handle, classes, mem_items, opts_bytes)

            # Mixed path + memory sources: group contiguous runs to maximize batching while preserving order.
            results: List[PredictionResult] = []
            idx = 0
            n = len(normalized)
            while idx < n:
                if isinstance(normalized[idx], FileImageSource):
                    file_chunk: List[FileImageSource] = []
                    while idx < n and isinstance(normalized[idx], FileImageSource):
                        item = normalized[idx]
                        assert isinstance(item, FileImageSource)
                        file_chunk.append(item)
                        idx += 1
                    results.extend(self._run_batch_files_unlocked(handle, classes, file_chunk, opts_bytes))
                else:
                    mem_chunk: List[MemoryImageSource] = []
                    while idx < n and isinstance(normalized[idx], MemoryImageSource):
                        item = normalized[idx]
                        assert isinstance(item, MemoryImageSource)
                        mem_chunk.append(item)
                        idx += 1
                    results.extend(self._run_batch_memory_unlocked(handle, classes, mem_chunk, opts_bytes))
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
        opts: Dict[str, Any] = {}
        if budget_ms is not None:
            opts["budget_ms"] = budget_ms
        if override_preset is not None:
            opts["override_preset"] = override_preset
        if task is not None:
            opts["task"] = task
        if imgsz is not None:
            opts["imgsz"] = imgsz
        if rect is not None:
            opts["rect"] = rect
        if conf is not None:
            opts["conf"] = conf
        if max_det is not None:
            opts["max_det"] = max_det
        if head is not None:
            opts["head"] = head
        if warmup is not None:
            opts["warmup"] = warmup
        if repeats is not None:
            opts["repeats"] = repeats
        _require_bool(bgr, name="bgr")
        opts_bytes = encode_options_json(opts)
        normalized = normalize_optional_profile_source(source, bgr=bgr)

        with self._lock:
            handle = self._require_handle_unlocked()
            out_json = ctypes.c_void_p()
            if normalized is None:
                rc = self._lib.folo_detector_profile_file(handle, None, opts_bytes, ctypes.byref(out_json))
            elif isinstance(normalized, FileImageSource):
                path_bytes = encode_cstr(normalized.path, name="source")
                rc = self._lib.folo_detector_profile_file(
                    handle, path_bytes, opts_bytes, ctypes.byref(out_json)
                )
            else:
                rgb_bytes, width, height = normalized.to_tight_rgb_bytes()
                ptr = ctypes.cast(rgb_bytes, ctypes.c_void_p).value
                rc = self._lib.folo_detector_profile_rgb(
                    handle, ptr, len(rgb_bytes), width, height, opts_bytes, ctypes.byref(out_json)
                )
            self._lib.check(rc)
            return ProfileReport.from_dict(self._lib.take_json(out_json))


def devices(*, lib: Optional[PathLike] = None) -> DevicesReport:
    """Enumerates available compute devices (CPU + physical ``wgpu`` GPUs)."""
    native = get_lib(lib)
    out_json = ctypes.c_void_p()
    rc = native.folo_devices_json(ctypes.byref(out_json))
    native.check(rc)
    return DevicesReport.from_dict(native.take_json(out_json))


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

    opts: Dict[str, Any] = {}
    if imgsz is not None:
        opts["imgsz"] = imgsz
    if batch is not None:
        opts["batch"] = batch
    if _require_bool(dynamic, name="dynamic"):
        opts["dynamic"] = True
    if _require_bool(dynamic_batch, name="dynamic_batch"):
        opts["dynamic_batch"] = True
    if _require_bool(dynamic_hw, name="dynamic_hw"):
        opts["dynamic_hw"] = True
    if _require_bool(half, name="half"):
        opts["half"] = True
    if _require_bool(project_neck, name="project_neck"):
        opts["project_neck"] = True
    if _require_bool(decode, name="decode"):
        opts["decode"] = True
    if max_det is not None:
        opts["max_det"] = max_det
    if head is not None:
        opts["head"] = head
    opts_bytes = encode_options_json(opts)

    out_json = ctypes.c_void_p()
    rc = native.folo_export(src_bytes, fmt_bytes, dst_bytes, opts_bytes, ctypes.byref(out_json))
    native.check(rc)
    return ExportResult.from_dict(native.take_json(out_json))
