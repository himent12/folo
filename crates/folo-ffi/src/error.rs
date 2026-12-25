//! Error codes, thread-local last-error storage, panic isolation, and live pointer guards.

use std::any::Any;
use std::cell::RefCell;
use std::collections::HashSet;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, OnceLock};

/// Status codes returned by every `folo_*` C ABI entrypoint (`include/folo.h`).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FoloStatus {
    /// Operation succeeded.
    Ok = 0,
    /// A required pointer argument was NULL.
    NullPointer = 1,
    /// A C string argument was not valid UTF-8.
    InvalidUtf8 = 2,
    /// Configuration, JSON option, enum, or numeric range was invalid.
    InvalidConfig = 3,
    /// Opaque handle was NULL, unknown, freed, or of the wrong type.
    InvalidHandle = 4,
    /// Image buffer, dimensions, channel count, stride, or encoded image file was invalid.
    InvalidImage = 5,
    /// `.folo` checkpoint file format, metadata, or calibration was invalid.
    InvalidWeights = 6,
    /// Filesystem read or write failed.
    Io = 7,
    /// Requested compute device is unavailable on this machine.
    DeviceNotFound = 8,
    /// GPU ran out of memory or exceeded device buffer limits.
    GpuOom = 9,
    /// Feature or operation is not supported on this machine or configuration.
    NotSupported = 10,
    /// Unexpected internal engine failure.
    Internal = 11,
    /// A Rust panic was caught at the FFI boundary.
    Panic = 12,
}

impl FoloStatus {
    /// Raw C `int32_t` representation.
    #[inline]
    pub const fn code(self) -> i32 {
        self as i32
    }

    /// Stable snake_case error code string for `folo_last_error_code()`.
    pub const fn as_code_cstr(self) -> &'static CStr {
        match self {
            FoloStatus::Ok => c"ok",
            FoloStatus::NullPointer => c"null_pointer",
            FoloStatus::InvalidUtf8 => c"invalid_utf8",
            FoloStatus::InvalidConfig => c"invalid_config",
            FoloStatus::InvalidHandle => c"invalid_handle",
            FoloStatus::InvalidImage => c"invalid_image",
            FoloStatus::InvalidWeights => c"invalid_weights",
            FoloStatus::Io => c"io_error",
            FoloStatus::DeviceNotFound => c"device_not_found",
            FoloStatus::GpuOom => c"gpu_out_of_memory",
            FoloStatus::NotSupported => c"not_supported",
            FoloStatus::Internal => c"internal",
            FoloStatus::Panic => c"panic",
        }
    }
}

/// Structured internal FFI error mapped to [`FoloStatus`] and thread-local diagnostics.
#[derive(Debug, Clone)]
pub(crate) struct FfiError {
    pub(crate) status: FoloStatus,
    pub(crate) message: String,
}

pub(crate) type FfiResult<T> = std::result::Result<T, FfiError>;

impl FfiError {
    pub(crate) fn new(status: FoloStatus, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }

    pub(crate) fn null_ptr(name: &str) -> Self {
        Self::new(FoloStatus::NullPointer, format!("required pointer `{name}` must not be NULL"))
    }

    pub(crate) fn invalid_utf8(name: &str, err: std::str::Utf8Error) -> Self {
        Self::new(FoloStatus::InvalidUtf8, format!("argument `{name}` is not valid UTF-8: {err}"))
    }

    pub(crate) fn invalid_config(msg: impl Into<String>) -> Self {
        Self::new(FoloStatus::InvalidConfig, msg)
    }

    pub(crate) fn invalid_handle(kind: &str) -> Self {
        Self::new(FoloStatus::InvalidHandle, format!("invalid or already freed {kind} handle"))
    }

    pub(crate) fn invalid_image(msg: impl Into<String>) -> Self {
        Self::new(FoloStatus::InvalidImage, msg)
    }

    pub(crate) fn invalid_weights(msg: impl Into<String>) -> Self {
        Self::new(FoloStatus::InvalidWeights, msg)
    }

    pub(crate) fn io(msg: impl Into<String>) -> Self {
        Self::new(FoloStatus::Io, msg)
    }

    pub(crate) fn device_not_found(msg: impl Into<String>) -> Self {
        Self::new(FoloStatus::DeviceNotFound, msg)
    }

    pub(crate) fn internal(msg: impl Into<String>) -> Self {
        Self::new(FoloStatus::Internal, msg)
    }

    pub(crate) fn from_vision(err: folo_vision::Error) -> Self {
        let status = match err.code() {
            "gpu_out_of_memory" => FoloStatus::GpuOom,
            "invalid_config" => FoloStatus::InvalidConfig,
            "device_not_found" => FoloStatus::DeviceNotFound,
            "invalid_weights" => FoloStatus::InvalidWeights,
            "io_error" => FoloStatus::Io,
            "data_error" => FoloStatus::InvalidImage,
            "not_supported" | "not_implemented" => FoloStatus::NotSupported,
            _ => FoloStatus::Internal,
        };
        Self::new(status, err.summary())
    }

    pub(crate) fn from_nn(err: folo_nn::Error) -> Self {
        Self::from_vision(folo_vision::Error::Nn(err))
    }

    pub(crate) fn from_data(err: folo_data::DataError) -> Self {
        match &err {
            folo_data::DataError::Io { .. } => Self::io(err.to_string()),
            _ => Self::invalid_image(err.to_string()),
        }
    }
}

struct LastErrorSlot {
    message: Option<CString>,
    code: Option<&'static CStr>,
}

thread_local! {
    static LAST_ERROR: RefCell<LastErrorSlot> = const {
        RefCell::new(LastErrorSlot { message: None, code: None })
    };
}

/// Clears the current thread's last-error slot.
pub(crate) fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        let mut s = slot.borrow_mut();
        s.message = None;
        s.code = None;
    });
}

/// Records `err` into the current thread's last-error slot and returns its integer status code.
pub(crate) fn set_last_error(err: &FfiError) -> i32 {
    let sanitized =
        if err.message.contains('\0') { err.message.replace('\0', " ") } else { err.message.clone() };
    let cmsg = CString::new(sanitized).unwrap_or_else(|_| CString::new("error formatting message").unwrap());
    LAST_ERROR.with(|slot| {
        let mut s = slot.borrow_mut();
        s.message = Some(cmsg);
        s.code = Some(err.status.as_code_cstr());
    });
    err.status.code()
}

/// Returns a borrowed pointer to the thread-local error message, or NULL if no error is stored.
pub(crate) fn last_error_ptr() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().message.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()))
}

/// Returns a borrowed pointer to the thread-local snake_case error code, or NULL if no error is stored.
pub(crate) fn last_error_code_ptr() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().code.map_or(std::ptr::null(), |s| s.as_ptr()))
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("internal panic: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("internal panic: {s}")
    } else {
        "internal panic: non-string payload".into()
    }
}

/// Runs an FFI operation inside `catch_unwind`, clearing or populating `LAST_ERROR`.
pub(crate) fn ffi_guard<F>(f: F) -> i32
where
    F: FnOnce() -> FfiResult<()>,
{
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => FoloStatus::Ok.code(),
        Ok(Err(err)) => set_last_error(&err),
        Err(payload) => {
            let err = FfiError::new(FoloStatus::Panic, panic_message(payload.as_ref()));
            set_last_error(&err)
        }
    }
}

/// Runs a `*_free` cleanup inside `catch_unwind` without touching `LAST_ERROR`.
pub(crate) fn ffi_free_guard<F>(f: F)
where
    F: FnOnce(),
{
    let _ = catch_unwind(AssertUnwindSafe(f));
}

/// Validates and borrows a required NUL-terminated UTF-8 C string.
///
/// # Safety
/// If non-null, `ptr` must point to a valid NUL-terminated byte sequence readable for the
/// duration of `'a`.
pub(crate) unsafe fn read_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    if ptr.is_null() {
        return Err(FfiError::null_ptr(name));
    }
    // SAFETY: Caller guarantees `ptr` points to a readable NUL-terminated C string.
    let cstr = unsafe { CStr::from_ptr(ptr) };
    cstr.to_str().map_err(|e| FfiError::invalid_utf8(name, e))
}

/// Validates and borrows an optional NUL-terminated UTF-8 C string (`NULL` or empty returns `None`).
///
/// # Safety
/// If non-null, `ptr` must point to a valid NUL-terminated byte sequence readable for the
/// duration of `'a`.
pub(crate) unsafe fn read_opt_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: Caller guarantees `ptr` points to a readable NUL-terminated C string.
    let s = unsafe { read_cstr(ptr, name)? };
    if s.trim().is_empty() { Ok(None) } else { Ok(Some(s)) }
}

/// Clears a required out-pointer (`*out = NULL`) up front before fallible work runs.
///
/// # Safety
/// If non-null, `out` must be a valid, aligned, writable pointer to `*mut T`.
pub(crate) unsafe fn init_out_ptr<T>(out: *mut *mut T, name: &str) -> FfiResult<()> {
    if out.is_null() {
        return Err(FfiError::null_ptr(name));
    }
    // SAFETY: Caller guarantees `out` is valid and writable when non-null.
    unsafe { *out = std::ptr::null_mut() };
    Ok(())
}

/// Tracks live heap allocations for safe double-free protection across C ABI boundaries.
pub(crate) struct LiveSet {
    inner: OnceLock<Mutex<HashSet<usize>>>,
}

impl LiveSet {
    pub(crate) const fn new() -> Self {
        Self { inner: OnceLock::new() }
    }

    fn map(&self) -> &Mutex<HashSet<usize>> {
        self.inner.get_or_init(|| Mutex::new(HashSet::new()))
    }

    pub(crate) fn insert(&self, addr: usize) {
        self.map().lock().unwrap_or_else(|e| e.into_inner()).insert(addr);
    }

    pub(crate) fn remove(&self, addr: usize) -> bool {
        self.map().lock().unwrap_or_else(|e| e.into_inner()).remove(&addr)
    }
}

static LIVE_STRINGS: LiveSet = LiveSet::new();

/// Converts `s` into a heap-allocated NUL-terminated C string owned by the caller
/// (freed with `folo_string_free`).
pub(crate) fn alloc_owned_cstring(s: String) -> FfiResult<*mut c_char> {
    let cstr = CString::new(s)
        .map_err(|_| FfiError::internal("output string unexpectedly contained an interior NUL byte"))?;
    let ptr = cstr.into_raw();
    LIVE_STRINGS.insert(ptr as usize);
    Ok(ptr)
}

/// Converts `s` into a raw C string owned by an enclosing struct (NOT registered in `LIVE_STRINGS`).
pub(crate) fn alloc_struct_cstring(s: String) -> FfiResult<*mut c_char> {
    let cstr = CString::new(s)
        .map_err(|_| FfiError::internal("output JSON unexpectedly contained an interior NUL byte"))?;
    Ok(cstr.into_raw())
}

/// Frees a C string previously allocated by [`alloc_owned_cstring`].
/// Safe on NULL, invalid pointers, and double-free.
pub(crate) fn free_owned_cstring(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    if LIVE_STRINGS.remove(ptr as usize) {
        // SAFETY: `ptr` was returned by `CString::into_raw` in `alloc_owned_cstring` and has not been freed.
        let _ = unsafe { CString::from_raw(ptr) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_guard_catches_str_string_and_unknown_panics() {
        let rc = ffi_guard(|| panic!("synthetic str panic"));
        assert_eq!(rc, FoloStatus::Panic.code());
        let msg = unsafe { CStr::from_ptr(last_error_ptr()) }.to_str().unwrap();
        let code = unsafe { CStr::from_ptr(last_error_code_ptr()) }.to_str().unwrap();
        assert!(msg.contains("synthetic str panic"), "msg={msg}");
        assert_eq!(code, "panic");

        let rc = ffi_guard(|| panic!("{}", String::from("owned string panic")));
        assert_eq!(rc, FoloStatus::Panic.code());
        let msg = unsafe { CStr::from_ptr(last_error_ptr()) }.to_str().unwrap();
        assert!(msg.contains("owned string panic"), "msg={msg}");

        let rc = ffi_guard(|| std::panic::panic_any(42usize));
        assert_eq!(rc, FoloStatus::Panic.code());
        let msg = unsafe { CStr::from_ptr(last_error_ptr()) }.to_str().unwrap();
        assert!(msg.contains("non-string payload"), "msg={msg}");

        // Next succeeding call clears the thread-local error.
        assert_eq!(ffi_guard(|| Ok(())), FoloStatus::Ok.code());
        assert!(last_error_ptr().is_null());
        assert!(last_error_code_ptr().is_null());
    }

    #[test]
    fn owned_cstring_double_free_and_last_error_preservation() {
        let _ = ffi_guard(|| Err(FfiError::invalid_config("keep me")));
        let ptr = alloc_owned_cstring("hello".into()).unwrap();
        free_owned_cstring(ptr);
        free_owned_cstring(ptr); // double-free is a safe no-op
        free_owned_cstring(std::ptr::null_mut());
        // Freeing strings must not clobber thread-local last error.
        let msg = unsafe { CStr::from_ptr(last_error_ptr()) }.to_str().unwrap();
        assert_eq!(msg, "keep me");
        clear_last_error();
    }
}
