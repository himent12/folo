"""Structured FOLO status codes and exception hierarchy."""

from __future__ import annotations

from enum import IntEnum
from typing import Dict, Optional, Type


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

    def __init__(
        self,
        message: str,
        *,
        status: Optional[FoloStatus] = None,
        code: Optional[str] = None,
    ) -> None:
        self.message: str = message
        self.status: Optional[FoloStatus] = status
        self.code: Optional[str] = code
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


_STATUS_MAP: Dict[FoloStatus, Type[FoloError]] = {
    FoloStatus.NULL_POINTER: FoloNullPointerError,
    FoloStatus.INVALID_UTF8: FoloInvalidUtf8Error,
    FoloStatus.INVALID_CONFIG: FoloInvalidConfigError,
    FoloStatus.INVALID_HANDLE: FoloInvalidHandleError,
    FoloStatus.INVALID_IMAGE: FoloInvalidImageError,
    FoloStatus.INVALID_WEIGHTS: FoloInvalidWeightsError,
    FoloStatus.IO: FoloIoError,
    FoloStatus.DEVICE_NOT_FOUND: FoloDeviceNotFoundError,
    FoloStatus.GPU_OOM: FoloGpuOomError,
    FoloStatus.NOT_SUPPORTED: FoloNotSupportedError,
    FoloStatus.INTERNAL: FoloInternalError,
    FoloStatus.PANIC: FoloPanicError,
}


def error_for_status(
    status_code: int,
    message: Optional[str] = None,
    code: Optional[str] = None,
) -> FoloError:
    """Builds the typed :class:`FoloError` subclass corresponding to ``status_code``."""
    try:
        status: Optional[FoloStatus] = FoloStatus(status_code)
    except ValueError:
        status = None
    cls = _STATUS_MAP.get(status, FoloError) if status is not None else FoloError
    text = message or f"FOLO native call failed with status {status_code}"
    return cls(text, status=status, code=code)


def _status_error(status: FoloStatus, message: str) -> FoloError:
    return _STATUS_MAP[status](message, status=status, code=status.name.lower())


def _invalid_config(message: str) -> FoloInvalidConfigError:
    err = _status_error(FoloStatus.INVALID_CONFIG, message)
    assert isinstance(err, FoloInvalidConfigError)
    return err
