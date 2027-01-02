//! Error codes, thread-local last-error storage, panic isolation, and safe C string helpers.

use std::any::Any;
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

macro_rules! ffi_status {
    ($($v:ident = $n:literal => $c:literal => $doc:literal,)*) => {
        /// Status codes returned by every `folo_*` C ABI entrypoint (`include/folo.h`).
        #[repr(i32)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum FoloStatus { $(#[doc = $doc] $v = $n,)* }

        impl FoloStatus {
            /// Raw C `int32_t` representation.
            #[inline]
            pub const fn code(self) -> i32 { self as i32 }

            /// Stable snake_case error code string for `folo_last_error_code()`.
            pub const fn as_code_cstr(self) -> &'static CStr {
                match self { $(Self::$v => $c,)* }
            }
        }
    };
}

ffi_status! {
    Ok = 0 => c"ok" => "Operation succeeded.",
    NullPointer = 1 => c"null_pointer" => "A required pointer argument was NULL.",
    InvalidUtf8 = 2 => c"invalid_utf8" => "A C string argument was not valid UTF-8.",
    InvalidConfig = 3 => c"invalid_config" => "Configuration, JSON option, enum, or numeric range was invalid.",
    InvalidHandle = 4 => c"invalid_handle" => "Opaque handle was NULL, unknown, freed, or of the wrong type.",
    InvalidImage = 5 => c"invalid_image" => "Image buffer, dimensions, channel count, stride, or encoded image file was invalid.",
    InvalidWeights = 6 => c"invalid_weights" => "`.folo` checkpoint file format, metadata, or calibration was invalid.",
    Io = 7 => c"io_error" => "Filesystem read or write failed.",
    DeviceNotFound = 8 => c"device_not_found" => "Requested compute device is unavailable on this machine.",
    GpuOom = 9 => c"gpu_out_of_memory" => "GPU ran out of memory or exceeded device buffer limits.",
    NotSupported = 10 => c"not_supported" => "Feature or operation is not supported on this machine or configuration.",
    Internal = 11 => c"internal" => "Unexpected internal engine failure.",
    Panic = 12 => c"panic" => "A Rust panic was caught at the FFI boundary.",
}

macro_rules! ensure_ffi {
    ($cond:expr, $err:expr $(,)?) => { if !($cond) { return Err($err); } };
    ($($cond:expr => $err:expr;)+) => { $(if !($cond) { return Err($err); })+ };
}
pub(crate) use ensure_ffi;

/// Generate thin forwarding or expression/block-bodied functions/methods without repetitive formatting.
macro_rules! delegate_methods {
    () => {};
    (@gen [$($head:tt)*] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $($head)* < $($g)* > ($($args)*) $(-> $ret)? { $body }
        $crate::error::delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] > ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $($head)* < $($g)* > ($($args)*) $(-> $ret)? { $($body)* }
        $crate::error::delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $($head)* < $($g)* > > ($($args)*) $(-> $ret)? { $body }
        $crate::error::delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] >> ($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $($head)* < $($g)* > > ($($args)*) $(-> $ret)? { $($body)* }
        $crate::error::delegate_methods!($($rest)*);
    };
    (@gen [$($head:tt)*] [$($g:tt)*] $t:tt $($rest:tt)*) => {
        $crate::error::delegate_methods!(@gen [$($head)*] [$($g)* $t] $($rest)*);
    };
    ($(#[$m:meta])* $vis:vis const fn $name:ident < $($rest:tt)*) => { $crate::error::delegate_methods!(@gen [$(#[$m])* $vis const fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis unsafe fn $name:ident < $($rest:tt)*) => { $crate::error::delegate_methods!(@gen [$(#[$m])* $vis unsafe fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis fn $name:ident < $($rest:tt)*) => { $crate::error::delegate_methods!(@gen [$(#[$m])* $vis fn $name] [] $($rest)*); };
    ($(#[$m:meta])* $vis:vis const fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis const fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::error::delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis unsafe fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis unsafe fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::error::delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? => $body:expr; $($rest:tt)*) => {
        $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $body }
        $crate::error::delegate_methods!($($rest)*);
    };
    ($(#[$m:meta])* $vis:vis fn $name:ident($($args:tt)*) $(-> $ret:ty)? { $($body:tt)* } $($rest:tt)*) => {
        $(#[$m])* $vis fn $name($($args)*) $(-> $ret)? { $($body)* }
        $crate::error::delegate_methods!($($rest)*);
    };
}
pub(crate) use delegate_methods;

/// Structured internal FFI error mapped to [`FoloStatus`] and thread-local diagnostics.
#[derive(Debug, Clone)]
pub(crate) struct FfiError {
    pub(crate) status: FoloStatus,
    pub(crate) message: String,
}

pub(crate) type FfiResult<T> = std::result::Result<T, FfiError>;

macro_rules! err_ctors {
    ($($fn_name:ident => $variant:ident),* $(,)?) => {
        $(pub(crate) fn $fn_name(msg: impl Into<String>) -> Self { Self::new(FoloStatus::$variant, msg) })*
    };
}

impl FfiError {
    delegate_methods! {
        pub(crate) fn new(status: FoloStatus, message: impl Into<String>) -> Self => Self { status, message: message.into() };
        pub(crate) fn null_ptr(name: &str) -> Self => Self::new(FoloStatus::NullPointer, format!("required pointer `{name}` must not be NULL"));
        pub(crate) fn invalid_utf8(name: &str, err: std::str::Utf8Error) -> Self => Self::new(FoloStatus::InvalidUtf8, format!("argument `{name}` is not valid UTF-8: {err}"));
        pub(crate) fn invalid_handle(kind: &str) -> Self => Self::new(FoloStatus::InvalidHandle, format!("invalid or already freed {kind} handle"));
        pub(crate) fn from_nn(err: folo_nn::Error) -> Self => Self::from_vision(folo_vision::Error::Nn(err));
        pub(crate) fn from_data(err: folo_data::DataError) -> Self => match &err { folo_data::DataError::Io { .. } => Self::io(err.to_string()), _ => Self::invalid_image(err.to_string()) };
    }

    err_ctors! {
        invalid_config => InvalidConfig,
        invalid_image => InvalidImage,
        invalid_weights => InvalidWeights,
        io => Io,
        device_not_found => DeviceNotFound,
        internal => Internal,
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

delegate_methods! {
    /// Clears the current thread's last-error slot (TLS-teardown safe).
    pub(crate) fn clear_last_error() { let _ = LAST_ERROR.try_with(|slot| { if let Ok(mut s) = slot.try_borrow_mut() { (s.message, s.code) = (None, None); } }); }
    /// Records `err` into the current thread's last-error slot and returns its integer status code (TLS-teardown safe).
    pub(crate) fn set_last_error(err: &FfiError) -> i32 { let sanitized = if err.message.contains('\0') { err.message.replace('\0', " ") } else { err.message.clone() }; let cmsg = CString::new(sanitized).unwrap_or_else(|_| c"error formatting message".to_owned()); let _ = LAST_ERROR.try_with(|slot| { if let Ok(mut s) = slot.try_borrow_mut() { (s.message, s.code) = (Some(cmsg), Some(err.status.as_code_cstr())); } }); err.status.code() }
    fn read_last_error(pick: impl FnOnce(&LastErrorSlot) -> Option<*const c_char>) -> *const c_char { LAST_ERROR.try_with(|slot| slot.try_borrow().ok().and_then(|s| pick(&s)).unwrap_or(std::ptr::null())).unwrap_or(std::ptr::null()) }
    /// Returns a borrowed pointer to the thread-local error message, or NULL if no error is stored (or during TLS teardown).
    pub(crate) fn last_error_ptr() -> *const c_char => read_last_error(|s| s.message.as_ref().map(|m| m.as_ptr()));
    /// Returns a borrowed pointer to the thread-local snake_case error code, or NULL if no error is stored (or during TLS teardown).
    pub(crate) fn last_error_code_ptr() -> *const c_char => read_last_error(|s| s.code.map(CStr::as_ptr));
    /// Runs a `*_free` cleanup inside `catch_unwind` without touching `LAST_ERROR`.
    pub(crate) fn ffi_free_guard<F: FnOnce()>(f: F) => { let _ = catch_unwind(AssertUnwindSafe(f)); };
    /// Serializes `value` to JSON, mapping errors to [`FfiError::internal`].
    pub(crate) fn to_json(value: &impl serde::Serialize) -> FfiResult<String> => serde_json::to_string(value).map_err(json_error);
    /// Wraps a `serde_json::Error` as an internal [`FfiError`].
    pub(crate) fn json_error(e: serde_json::Error) -> FfiError => FfiError::internal(format!("JSON serialization failed: {e}"));
    /// Converts `s` into a [`CString`], failing cleanly on unexpected interior NUL bytes.
    pub(crate) fn make_cstring(s: impl Into<Vec<u8>>) -> FfiResult<CString> => CString::new(s).map_err(|_| FfiError::internal("output string unexpectedly contained an interior NUL byte"));
    /// Converts `s` into a heap-allocated NUL-terminated C string owned by the caller (must be freed at most once with `folo_string_free`).
    pub(crate) fn alloc_owned_cstring(s: String) -> FfiResult<*mut c_char> => Ok(make_cstring(s)?.into_raw());
    /// Locks `m`, recovering transparently from poison.
    pub(crate) fn lock_unpoisoned<T>(m: &Mutex<T>) -> MutexGuard<'_, T> => m.lock().unwrap_or_else(|e| e.into_inner());
    /// Rejects an empty path argument with [`FoloStatus::InvalidConfig`].
    pub(crate) fn check_non_empty_path(path: &Path, name: &str) -> FfiResult<()> => { ensure_ffi!(!path.as_os_str().is_empty(), FfiError::invalid_config(format!("{name} must not be empty"))); Ok(()) };
    /// Validates `sz` as a multiple of 32 in `32..=8192`.
    pub(crate) fn validate_imgsz(sz: u32, label: &str) -> FfiResult<()> => { ensure_ffi!(sz > 0 && sz.is_multiple_of(32) && sz <= 8192, FfiError::invalid_config(format!("{label} must be a multiple of 32 in 32..=8192, got {sz}"))); Ok(()) };
    fn panic_message(payload: &(dyn Any + Send)) -> String { if let Some(s) = payload.downcast_ref::<&str>() { format!("internal panic: {s}") } else if let Some(s) = payload.downcast_ref::<String>() { format!("internal panic: {s}") } else { "internal panic: non-string payload".into() } }
    /// Runs an FFI operation inside `catch_unwind`, clearing or populating `LAST_ERROR`.
    pub(crate) fn ffi_guard<F: FnOnce() -> FfiResult<()>>(f: F) -> i32 { clear_last_error(); match catch_unwind(AssertUnwindSafe(f)) { Ok(Ok(())) => FoloStatus::Ok.code(), Ok(Err(err)) => set_last_error(&err), Err(p) => set_last_error(&FfiError::new(FoloStatus::Panic, panic_message(p.as_ref()))) } }
    /// Validates and borrows a required NUL-terminated UTF-8 C string, constructing the argument label lazily only on error so hot paths allocate nothing.
    ///
    /// # Safety
    /// If non-null, `ptr` must point to a valid NUL-terminated byte sequence readable for the duration of `'a`.
    pub(crate) unsafe fn read_cstr_lazy<'a, N: AsRef<str>>(ptr: *const c_char, name: impl FnOnce() -> N) -> FfiResult<&'a str> { ensure_ffi!(!ptr.is_null(), FfiError::null_ptr(name().as_ref())); unsafe { CStr::from_ptr(ptr) }.to_str().map_err(|e| FfiError::invalid_utf8(name().as_ref(), e)) }
    /// Validates and borrows a required NUL-terminated UTF-8 C string.
    ///
    /// # Safety
    /// If non-null, `ptr` must point to a valid NUL-terminated byte sequence readable for the duration of `'a`.
    pub(crate) unsafe fn read_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> { unsafe { read_cstr_lazy(ptr, || name) } }
    /// Validates and borrows an optional NUL-terminated UTF-8 C string (`NULL` or empty returns `None`).
    ///
    /// # Safety
    /// If non-null, `ptr` must point to a valid NUL-terminated byte sequence readable for the duration of `'a`.
    pub(crate) unsafe fn read_opt_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> { if ptr.is_null() { return Ok(None); } let s = unsafe { read_cstr(ptr, name)? }; if s.trim().is_empty() { Ok(None) } else { Ok(Some(s)) } }
    /// Clear a required output before validation and publish it only after the operation succeeds.
    ///
    /// # Safety
    /// If non-null, `out` must stay aligned and writable for a pointer throughout the call.
    pub(crate) unsafe fn ffi_out<T>(out: *mut *mut T, name: &str, operation: impl FnOnce() -> FfiResult<*mut T>) -> i32 { ffi_guard(|| { ensure_ffi!(!out.is_null(), FfiError::null_ptr(name)); unsafe { *out = std::ptr::null_mut() }; let result = operation()?; unsafe { *out = result }; Ok(()) }) }
    /// Frees a C string previously allocated by [`alloc_owned_cstring`].
    ///
    /// # Safety
    /// `ptr` must be NULL or a live pointer previously returned by [`alloc_owned_cstring`].
    pub(crate) unsafe fn free_owned_cstring(ptr: *mut c_char) { if !ptr.is_null() { let _ = unsafe { CString::from_raw(ptr) }; } }
    /// Reads a model file for loading or export. Its tensors are the first large buffers of a process, so the CPU buffer cache is fitted to the container before.
    pub(crate) fn read_model_file(path: &Path) -> FfiResult<folo_nn::io::ModelFile> { check_non_empty_path(path, "model_path")?; crate::device::fit_cpu_cache(); let bytes = std::fs::read(path).map_err(|e| FfiError::io(format!("cannot read {}: {e}", path.display())))?; folo_nn::io::ModelFile::from_bytes(bytes).map_err(FfiError::from_nn) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn last_msg() -> &'static str {
        unsafe { CStr::from_ptr(last_error_ptr()) }.to_str().unwrap()
    }

    #[test]
    fn ffi_guard_catches_str_string_and_unknown_panics() {
        type Trigger = fn() -> FfiResult<()>;
        let cases: &[(&str, Trigger)] = &[
            ("synthetic str panic", || panic!("synthetic str panic")),
            ("owned string panic", || panic!("{}", String::from("owned string panic"))),
            ("non-string payload", || std::panic::panic_any(42usize)),
        ];
        for &(needle, trigger) in cases {
            assert_eq!(ffi_guard(trigger), FoloStatus::Panic.code());
            assert!(last_msg().contains(needle), "msg={}", last_msg());
            assert_eq!(unsafe { CStr::from_ptr(last_error_code_ptr()) }, c"panic");
        }
        assert_eq!(ffi_guard(|| Ok(())), FoloStatus::Ok.code());
        assert!(last_error_ptr().is_null() && last_error_code_ptr().is_null());
    }

    #[test]
    fn required_output_is_cleared_on_panic_and_checked_before_the_operation() {
        let mut out = std::ptr::dangling_mut::<u8>();
        let trigger = || panic!("failed to build result");
        // SAFETY: The slot is writable, and NULL must be rejected without calling the closure.
        assert_eq!(unsafe { ffi_out(&mut out, "result", trigger) }, FoloStatus::Panic.code());
        assert!(out.is_null());
        assert_eq!(
            unsafe { ffi_out::<u8>(std::ptr::null_mut(), "result", trigger) },
            FoloStatus::NullPointer.code()
        );
        assert_eq!(
            unsafe { CStr::from_ptr(last_error_ptr()) },
            c"required pointer `result` must not be NULL"
        );
    }

    #[test]
    fn owned_cstring_free_preserves_last_error_and_allows_null() {
        let _ = ffi_guard(|| Err(FfiError::invalid_config("keep me")));
        let ptr = alloc_owned_cstring("hello".into()).unwrap();
        unsafe {
            free_owned_cstring(ptr);
            free_owned_cstring(std::ptr::null_mut());
        }
        assert_eq!(last_msg(), "keep me");
        clear_last_error();
    }
}
