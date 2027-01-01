"""Structured FOLO status codes and exception hierarchy."""

from __future__ import annotations

import sys
from enum import IntEnum
from importlib import import_module
from typing import Any, Dict, Optional, Type


class FoloStatus(IntEnum):
    """Status codes matching ``enum FoloStatus`` in ``crates/folo-ffi/include/folo.h``."""

    OK = 0
    NULL_POINTER = 1
    INVALID_UTF8 = 2
    INVALID_CONFIG = 3
    INVALID_HANDLE = 4
    INVALID_IMAGE = 5
    INVALID_WEIGHTS = 6
    IO = 7
    DEVICE_NOT_FOUND = 8
    GPU_OOM = 9
    NOT_SUPPORTED = 10
    INTERNAL = 11
    PANIC = 12


class FoloError(Exception):
    """Base exception raised by the native FOLO Python SDK."""

    def __init__(self, message: str, *, status: Optional[FoloStatus] = None, code: Optional[str] = None) -> None:
        self.message, self.status, self.code = message, status, code
        super().__init__(message)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.message!r}, status={self.status!r}, code={self.code!r})"


class FoloLibraryNotFoundError(FoloError):
    """Raised when the ``folo_ffi`` native shared library cannot be found or loaded."""

class FoloAbiMismatchError(FoloError):
    """Raised when the loaded ``folo_ffi`` shared library reports an incompatible ABI version."""

class FoloNullPointerError(FoloError):
    """Raised when a required native pointer argument was NULL (``FOLO_ERR_NULL_POINTER``)."""

class FoloInvalidUtf8Error(FoloError):
    """Raised when a string argument was not valid UTF-8 (``FOLO_ERR_INVALID_UTF8``)."""

class FoloInvalidConfigError(FoloError):
    """Raised on invalid options, preset, enum, or out-of-range parameter (``FOLO_ERR_INVALID_CONFIG``)."""

class FoloInvalidHandleError(FoloError):
    """Raised when using a closed, unknown, or wrong-type native handle (``FOLO_ERR_INVALID_HANDLE``)."""

class FoloInvalidImageError(FoloError):
    """Raised on invalid image dimensions, buffer layout, stride, or decode failure (``FOLO_ERR_INVALID_IMAGE``)."""

class FoloInvalidWeightsError(FoloError):
    """Raised on invalid ``.folo`` weights, metadata, or missing int8 calibration (``FOLO_ERR_INVALID_WEIGHTS``)."""

class FoloIoError(FoloError):
    """Raised on native filesystem read/write failure (``FOLO_ERR_IO``)."""

class FoloDeviceNotFoundError(FoloError):
    """Raised when a requested compute device (e.g. ``gpu:1``) is unavailable (``FOLO_ERR_DEVICE_NOT_FOUND``)."""

class FoloGpuOomError(FoloError):
    """Raised when the GPU runs out of memory or exceeds a buffer limit (``FOLO_ERR_GPU_OOM``)."""

class FoloNotSupportedError(FoloError):
    """Raised when a requested feature is unsupported on this machine (``FOLO_ERR_NOT_SUPPORTED``)."""

class FoloInternalError(FoloError):
    """Raised on an unexpected native engine failure (``FOLO_ERR_INTERNAL``)."""

class FoloPanicError(FoloError):
    """Raised when a Rust panic was caught at the FFI boundary (``FOLO_ERR_PANIC``)."""


class FoloCliError(FoloError):
    """Raised when a ``folo`` command that the SDK runs (``val``, ``train``, ``quantize``, ``weights pull``) fails.

    ``code`` is the CLI's stable error code and ``status`` the matching :class:`FoloStatus`, when there is one.
    """

    def __init__(self, message: str, *, code: Optional[str] = None, hint: Optional[str] = None, exit_code: Optional[int] = None) -> None:
        self.hint, self.exit_code = hint, exit_code
        super().__init__(f"{message} (hint: {hint})" if hint else message, status=_CLI_STATUS.get(code or ""), code=code)

class FoloCliNotFoundError(FoloError):
    """Raised when a method needs the ``folo`` command-line program and none can be found."""

class FoloMissingToolError(FoloError, ImportError):
    """Raised when an optional package or converter is not installed. The message says how to install it."""


# CLI error codes (``folo_api::codes``) that mean the same as a native status.
_CLI_STATUS: Dict[str, FoloStatus] = {
    "usage": FoloStatus.INVALID_CONFIG, "invalid_config": FoloStatus.INVALID_CONFIG,
    "invalid_weights": FoloStatus.INVALID_WEIGHTS, "invalid_image": FoloStatus.INVALID_IMAGE,
    "io_error": FoloStatus.IO, "device_not_found": FoloStatus.DEVICE_NOT_FOUND,
    "gpu_out_of_memory": FoloStatus.GPU_OOM, "not_supported": FoloStatus.NOT_SUPPORTED,
}

_STATUS_MAP: Dict[FoloStatus, Type[FoloError]] = {
    FoloStatus.NULL_POINTER: FoloNullPointerError, FoloStatus.INVALID_UTF8: FoloInvalidUtf8Error,
    FoloStatus.INVALID_CONFIG: FoloInvalidConfigError, FoloStatus.INVALID_HANDLE: FoloInvalidHandleError,
    FoloStatus.INVALID_IMAGE: FoloInvalidImageError, FoloStatus.INVALID_WEIGHTS: FoloInvalidWeightsError,
    FoloStatus.IO: FoloIoError, FoloStatus.DEVICE_NOT_FOUND: FoloDeviceNotFoundError,
    FoloStatus.GPU_OOM: FoloGpuOomError, FoloStatus.NOT_SUPPORTED: FoloNotSupportedError,
    FoloStatus.INTERNAL: FoloInternalError, FoloStatus.PANIC: FoloPanicError,
}


def error_for_status(status_code: int, message: Optional[str] = None, code: Optional[str] = None) -> FoloError:
    """Builds the typed :class:`FoloError` subclass corresponding to ``status_code``."""
    try:
        status: Optional[FoloStatus] = FoloStatus(status_code)
    except ValueError:
        status = None
    cls = _STATUS_MAP.get(status, FoloError) if status is not None else FoloError
    return cls(message or f"FOLO native call failed with status {status_code}", status=status, code=code)


def _status_error(status: FoloStatus, message: str) -> FoloError:
    return _STATUS_MAP[status](message, status=status, code=status.name.lower())


def _invalid_config(message: str) -> FoloInvalidConfigError:
    return FoloInvalidConfigError(message, status=FoloStatus.INVALID_CONFIG, code="invalid_config")


def _require_extra(module: str, label: str, what: str, package: Optional[str] = None, *, code: Optional[str] = None) -> Any:
    """Imports an optional extra or raises :class:`FoloMissingToolError` with install guidance."""
    if "." not in module:
        mod = sys.modules.get(module)
        if mod is not None:
            return mod
    try:
        return import_module(module)
    except ImportError as exc:
        raise FoloMissingToolError(f"{what} needs {label}: pip install {package or module}", code=code) from exc
