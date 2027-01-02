//! Error types for `folo-world`.

use thiserror::Error;

/// Error returned by world-model construction, sampling, rollout, IO, training, or evaluation.
#[derive(Debug, Error)]
pub enum WorldError {
    /// Error from `folo-core` tensor or autograd operations.
    #[error("core error: {0}")]
    Core(#[from] folo_core::Error),

    /// Error from `folo-nn` layers, optimizers, EMA, or `.folo` IO.
    #[error("nn error: {0}")]
    Nn(#[from] folo_nn::Error),

    /// Error from `folo-data` episode datasets, environments, or sequence loaders.
    #[error("data error: {0}")]
    Data(#[from] folo_data::DataError),

    /// Invalid configuration, tensor shape, action, or runtime state.
    #[error("invalid world argument: {0}")]
    Invalid(String),

    /// Filesystem or stream IO error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    /// Training or evaluation was cancelled cleanly via a stop flag.
    #[error("world run stopped")]
    Stopped,
}

/// Convenience result alias for `folo-world`.
pub type Result<T> = std::result::Result<T, WorldError>;

pub(crate) use folo_data::pub_accessors;

#[inline]
pub(crate) fn check_pos_usize(val: usize, name: &str) -> Result<()> {
    invalid_if!(val == 0, "{name} must be >= 1");
    Ok(())
}

#[inline]
pub(crate) fn check_range_usize(val: usize, lo: usize, hi: usize, name: &str) -> Result<()> {
    invalid_if!(val < lo || val > hi, "{name} must be in {lo}..={hi}, got {val}");
    Ok(())
}

macro_rules! def_check_float {
    ($($(#[$meta:meta])* $name:ident($ty:ty, $desc:literal, |$v:ident| $bad:expr);)+) => {
        $(
            $(#[$meta])*
            #[inline]
            pub(crate) fn $name($v: $ty, name: &str) -> Result<()> {
                invalid_if!(!$v.is_finite() || ($bad), "{name} must be finite and {}, got {}", $desc, $v);
                Ok(())
            }
        )+
    };
}

def_check_float! {
    check_finite_nonneg_f32(f32, ">= 0.0", |v| v < 0.0);
    check_finite_pos_f32(f32, "> 0.0", |v| v <= 0.0);
    check_unit_f32(f32, "in [0.0, 1.0]", |v| !(0.0..=1.0).contains(&v));
    #[cfg(not(target_arch = "wasm32"))] check_finite_nonneg_f64(f64, ">= 0", |v| v < 0.0);
    #[cfg(not(target_arch = "wasm32"))] check_finite_pos_f64(f64, "> 0", |v| v <= 0.0);
    #[cfg(not(target_arch = "wasm32"))] check_half_open_01_f64(f64, "in (0, 1]", |v| v <= 0.0 || v > 1.0);
}

#[inline]
pub(crate) fn check_half_open_f32(val: f32, hi: f32, name: &str) -> Result<()> {
    invalid_if!(
        !val.is_finite() || val <= 0.0 || val > hi,
        "{name} must be finite and in (0.0, {hi}], got {val}"
    );
    Ok(())
}

#[inline]
pub(crate) fn check_divisible_hw(size: [u32; 2], factor: usize, name: &str) -> Result<()> {
    let [w, h] = size;
    let (wu, hu) = (w as usize, h as usize);
    invalid_if!(
        wu < factor || hu < factor || !wu.is_multiple_of(factor) || !hu.is_multiple_of(factor),
        "{name} [{w}, {h}] must be >= {factor} and divisible by {factor}"
    );
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub(crate) fn check_all_finite_f32(vals: &[f32], op: &str, label: &str) -> Result<()> {
    for (i, &v) in vals.iter().enumerate() {
        invalid_if!(!v.is_finite(), "{op}: {label}[{i}] is non-finite ({v})");
    }
    Ok(())
}
