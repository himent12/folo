//! Error types for `folo-omni`.

use thiserror::Error;

/// Unified error type returned by `folo-omni` constructors, forward passes, and `.folo` IO.
#[derive(Debug, Error)]
pub enum OmniError {
    /// Core tensor / kernel / autograd error.
    #[error("core: {0}")]
    Core(#[from] folo_core::Error),
    /// Neural network layer / `.folo` container error.
    #[error("nn: {0}")]
    Nn(#[from] folo_nn::Error),
    /// Dataset / image error.
    #[error("data: {0}")]
    Data(#[from] folo_data::DataError),
    /// Vision detection / decoding / NMS error.
    #[error("vision: {0}")]
    Vision(#[from] folo_vision::Error),
    /// World model / codec / rollout error.
    #[error("world: {0}")]
    World(#[from] folo_world::WorldError),
    /// Invalid configuration, tensor shape, or metadata invariant.
    #[error("invalid: {0}")]
    Invalid(String),
    /// Host I/O error.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    /// Operation stopped early by caller cancellation.
    #[error("stopped")]
    Stopped,
}

/// Convenience result alias for `folo-omni`.
pub type Result<T> = std::result::Result<T, OmniError>;

/// Return `Err(OmniError::Invalid(...))` with formatted message (zero allocation unless triggered).
macro_rules! bail_omni {
    ($($arg:tt)+) => {
        return Err($crate::error::OmniError::Invalid(format!($($arg)+)))
    };
}

/// Guard invariant `$cond`, returning `Err(OmniError::Invalid(...))` only when `$cond` is false.
macro_rules! ensure_omni {
    ($cond:expr, $($arg:tt)+) => {{
        let ok: bool = $cond;
        if !ok {
            return Err($crate::error::OmniError::Invalid(format!($($arg)+)));
        }
    }};
}

/// Generate single-field `pub fn with_*` builder setters while preserving doc comments.
macro_rules! builder_setters {
    ($( $(#[$meta:meta])* $fn_name:ident($field:ident: $ty:ty); )*) => {
        $(
            $(#[$meta])*
            pub fn $fn_name(mut self, $field: $ty) -> Self {
                self.$field = $field;
                self
            }
        )*
    };
}

#[allow(unused_imports)]
pub(crate) use {bail_omni, builder_setters, ensure_omni};

/// Convert an [`OmniError`] into a [`folo_world::WorldError`] for [`folo_world::WorldModel`] impls.
pub(crate) fn omni_to_world_err(err: OmniError) -> folo_world::WorldError {
    match err {
        OmniError::Core(e) => folo_world::WorldError::Core(e),
        OmniError::Nn(e) => folo_world::WorldError::Nn(e),
        OmniError::Data(e) => folo_world::WorldError::Data(e),
        OmniError::World(e) => e,
        OmniError::Io(e) => folo_world::WorldError::Io(e),
        OmniError::Stopped => folo_world::WorldError::Stopped,
        OmniError::Vision(e) => folo_world::WorldError::Invalid(format!("vision: {e}")),
        OmniError::Invalid(msg) => folo_world::WorldError::Invalid(msg),
    }
}

/// Convert an [`OmniError`] into a [`folo_nn::Error`] for `folo_nn::checkpoint_module` closures.
pub(crate) fn omni_to_nn_err(err: OmniError) -> folo_nn::Error {
    match err {
        OmniError::Core(e) => folo_nn::Error::Core(e),
        OmniError::Nn(e) => e,
        other => folo_nn::Error::Invalid(other.to_string()),
    }
}

pub(crate) fn check_ge1(ctx: &str, name: &str, v: usize) -> Result<()> {
    ensure_omni!(v >= 1, "{ctx}: {name} must be >= 1");
    Ok(())
}

pub(crate) fn check_range_usize(ctx: &str, name: &str, v: usize, min: usize, max: usize) -> Result<()> {
    ensure_omni!((min..=max).contains(&v), "{ctx}: {name} must be in {min}..={max}, got {v}");
    Ok(())
}

pub(crate) fn check_nonneg_f32(ctx: &str, name: &str, v: f32) -> Result<()> {
    ensure_omni!(v.is_finite() && v >= 0.0, "{ctx}: {name} must be finite and >= 0.0, got {v}");
    Ok(())
}

pub(crate) fn check_prob_f32(ctx: &str, name: &str, v: f32) -> Result<()> {
    ensure_omni!(
        v.is_finite() && (0.0..=1.0).contains(&v),
        "{ctx}: {name} must be finite and in [0.0, 1.0], got {v}"
    );
    Ok(())
}

pub(crate) fn check_unit_open_lo_f32(ctx: &str, name: &str, v: f32) -> Result<()> {
    ensure_omni!(
        v.is_finite() && v > 0.0 && v <= 1.0,
        "{ctx}: {name} must be finite and in (0.0, 1.0], got {v}"
    );
    Ok(())
}

pub(crate) fn check_unit_open_hi_f32(ctx: &str, name: &str, v: f32) -> Result<()> {
    ensure_omni!(
        v.is_finite() && (0.0..1.0).contains(&v),
        "{ctx}: {name} must be finite and in [0.0, 1.0), got {v}"
    );
    Ok(())
}

pub(crate) fn check_mul_usize(ctx: &str, label: &str, a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| OmniError::Invalid(format!("{ctx}: {label} [{a}, {b}] overflows usize")))
}

pub(crate) fn check_pos_f32(ctx: &str, name: &str, v: f32) -> Result<()> {
    ensure_omni!(v.is_finite() && v > 0.0, "{ctx}: {name} must be finite and > 0.0, got {v}");
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn check_pos_f64(ctx: &str, name: &str, v: f64) -> Result<()> {
    ensure_omni!(v.is_finite() && v > 0.0, "{ctx}: {name} must be finite and > 0.0, got {v}");
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn check_nonneg_f64(ctx: &str, name: &str, v: f64) -> Result<()> {
    ensure_omni!(v.is_finite() && v >= 0.0, "{ctx}: {name} must be finite and >= 0.0, got {v}");
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn check_unit_open_lo_f64(ctx: &str, name: &str, v: f64) -> Result<()> {
    ensure_omni!(
        v.is_finite() && v > 0.0 && v <= 1.0,
        "{ctx}: {name} must be finite and in (0.0, 1.0], got {v}"
    );
    Ok(())
}
