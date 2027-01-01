"""Native Python SDK for FOLO: detection, segmentation, pose, classification, oriented boxes, depth, tracking, training, export, and analytics."""

from __future__ import annotations

import os
from typing import Optional, Union

from . import callbacks, solutions
from ._ffi import EXPECTED_ABI_VERSION, get_lib
from .benchmark import BenchmarkReport, BenchmarkRow
from .detector import Detector, devices, export
from .errors import (
    FoloAbiMismatchError, FoloCliError, FoloCliNotFoundError, FoloDeviceNotFoundError, FoloError, FoloGpuOomError,
    FoloInternalError, FoloInvalidConfigError, FoloInvalidHandleError, FoloInvalidImageError,
    FoloInvalidUtf8Error, FoloInvalidWeightsError, FoloIoError, FoloLibraryNotFoundError, FoloMissingToolError,
    FoloNotSupportedError, FoloNullPointerError, FoloPanicError, FoloStatus,
)
from .export_formats import SUPPORTED_EXPORT_FORMATS, ExportFormat, ExportPlan, ExportStep
from .maps import ClassMap, DepthMap
from .model import Folo
from .results import Boxes, Keypoints, Masks, ObbBoxes, Probs, Results
from .tasks import Classifier, DepthEstimator, ObbDetector, PoseEstimator, Segmenter, SemanticSegmenter, inspect_task
from .tracker import Tracker
from .types import (
    ClassifyResult, ClassMetrics, ClassScore, ClassShare, DepthResult, DetectionBox, DetectorInfo, DeviceInfo, DevicesReport,
    EffectiveInference, ExportResult, ImageInput, InstanceMask, ObbResult, OrientedBox, PoseResult, PredictionResult, PresetProfileEntry,
    ProfileReport, SegmentResult, SemsegResult, TaskMetrics, Timing, TrackResult, TrainResult, ValMetrics,
)

#: :class:`Folo` under the name that code written for other YOLO packages uses.
YOLO = Folo

__version__ = "0.2.0-dev"


def abi_version(*, lib: Optional[Union[str, os.PathLike[str]]] = None) -> int:
    """Returns the C ABI version reported by the loaded ``folo_ffi`` shared library."""
    return int(get_lib(lib).folo_abi_version())


def library_version(*, lib: Optional[Union[str, os.PathLike[str]]] = None) -> str:
    """Returns the version string reported by the loaded ``folo_ffi`` shared library."""
    return get_lib(lib).version()


__all__ = [
    "EXPECTED_ABI_VERSION", "__version__", "abi_version", "library_version",
    "Folo", "YOLO", "Results", "Boxes", "Probs", "ObbBoxes", "Masks", "Keypoints", "ClassMap", "DepthMap",
    "ValMetrics", "ClassMetrics", "TaskMetrics", "TrainResult", "BenchmarkReport", "BenchmarkRow", "callbacks", "solutions",
    "SUPPORTED_EXPORT_FORMATS", "ExportFormat", "ExportPlan", "ExportStep",
    "Detector", "Segmenter", "PoseEstimator", "Classifier", "ObbDetector", "SemanticSegmenter", "DepthEstimator", "Tracker",
    "devices", "export", "inspect_task", "ImageInput", "DetectionBox", "OrientedBox", "ClassScore", "ClassShare", "Timing", "EffectiveInference", "PredictionResult", "SegmentResult",
    "InstanceMask", "PoseResult", "ClassifyResult", "ObbResult", "SemsegResult", "DepthResult", "TrackResult", "DeviceInfo",
    "DevicesReport", "DetectorInfo", "PresetProfileEntry", "ProfileReport", "ExportResult",
    "FoloStatus", "FoloError", "FoloLibraryNotFoundError", "FoloAbiMismatchError",
    "FoloNullPointerError", "FoloInvalidUtf8Error", "FoloInvalidConfigError",
    "FoloInvalidHandleError", "FoloInvalidImageError", "FoloInvalidWeightsError",
    "FoloIoError", "FoloDeviceNotFoundError", "FoloGpuOomError", "FoloNotSupportedError",
    "FoloInternalError", "FoloPanicError", "FoloCliError", "FoloCliNotFoundError", "FoloMissingToolError",
]
