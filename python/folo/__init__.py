"""Native Python SDK for FOLO real-time object detection, profiling, tracking, and export."""

from __future__ import annotations

import os
from typing import Optional, Union

from ._ffi import EXPECTED_ABI_VERSION, get_lib
from .detector import Detector, devices, export
from .errors import (
    FoloAbiMismatchError,
    FoloDeviceNotFoundError,
    FoloError,
    FoloGpuOomError,
    FoloInternalError,
    FoloInvalidConfigError,
    FoloInvalidHandleError,
    FoloInvalidImageError,
    FoloInvalidUtf8Error,
    FoloInvalidWeightsError,
    FoloIoError,
    FoloLibraryNotFoundError,
    FoloNotSupportedError,
    FoloNullPointerError,
    FoloPanicError,
    FoloStatus,
)
from .tracker import Tracker
from .types import (
    DetectionBox,
    DetectorInfo,
    DeviceInfo,
    DevicesReport,
    EffectiveInference,
    ExportResult,
    ImageInput,
    PredictionResult,
    PresetProfileEntry,
    ProfileReport,
    Timing,
    TrackResult,
)

__version__ = "0.1.0"


def abi_version(*, lib: Optional[Union[str, os.PathLike[str]]] = None) -> int:
    """Returns the C ABI version reported by the loaded ``folo_ffi`` shared library."""
    return int(get_lib(lib).folo_abi_version())


def library_version(*, lib: Optional[Union[str, os.PathLike[str]]] = None) -> str:
    """Returns the version string reported by the loaded ``folo_ffi`` shared library."""
    return get_lib(lib).version()


__all__ = [
    "EXPECTED_ABI_VERSION",
    "__version__",
    "abi_version",
    "library_version",
    "Detector",
    "Tracker",
    "devices",
    "export",
    "ImageInput",
    "DetectionBox",
    "Timing",
    "EffectiveInference",
    "PredictionResult",
    "TrackResult",
    "DeviceInfo",
    "DevicesReport",
    "DetectorInfo",
    "PresetProfileEntry",
    "ProfileReport",
    "ExportResult",
    "FoloStatus",
    "FoloError",
    "FoloLibraryNotFoundError",
    "FoloAbiMismatchError",
    "FoloNullPointerError",
    "FoloInvalidUtf8Error",
    "FoloInvalidConfigError",
    "FoloInvalidHandleError",
    "FoloInvalidImageError",
    "FoloInvalidWeightsError",
    "FoloIoError",
    "FoloDeviceNotFoundError",
    "FoloGpuOomError",
    "FoloNotSupportedError",
    "FoloInternalError",
    "FoloPanicError",
]
