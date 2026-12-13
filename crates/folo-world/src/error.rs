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

#[inline]
pub(crate) fn check_pos_usize(val: usize, name: &str) -> Result<()> {
    if val == 0 {
        return Err(WorldError::Invalid(format!("{name} must be >= 1")));
    }
    Ok(())
}

#[inline]
pub(crate) fn check_range_usize(val: usize, lo: usize, hi: usize, name: &str) -> Result<()> {
    if val < lo || val > hi {
        return Err(WorldError::Invalid(format!("{name} must be in {lo}..={hi}, got {val}")));
    }
    Ok(())
}

#[inline]
pub(crate) fn check_finite_nonneg_f32(val: f32, name: &str) -> Result<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(WorldError::Invalid(format!("{name} must be finite and >= 0.0, got {val}")));
    }
    Ok(())
}

#[inline]
pub(crate) fn check_finite_pos_f32(val: f32, name: &str) -> Result<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(WorldError::Invalid(format!("{name} must be finite and > 0.0, got {val}")));
    }
    Ok(())
}

#[inline]
pub(crate) fn check_unit_f32(val: f32, name: &str) -> Result<()> {
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(WorldError::Invalid(format!("{name} must be finite and in [0.0, 1.0], got {val}")));
    }
    Ok(())
}

#[inline]
pub(crate) fn check_half_open_f32(val: f32, hi: f32, name: &str) -> Result<()> {
    if !val.is_finite() || val <= 0.0 || val > hi {
        return Err(WorldError::Invalid(format!("{name} must be finite and in (0.0, {hi}], got {val}")));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub(crate) fn check_finite_nonneg_f64(val: f64, name: &str) -> Result<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(WorldError::Invalid(format!("{name} must be finite and >= 0, got {val}")));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub(crate) fn check_finite_pos_f64(val: f64, name: &str) -> Result<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(WorldError::Invalid(format!("{name} must be finite and > 0, got {val}")));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub(crate) fn check_half_open_01_f64(val: f64, name: &str) -> Result<()> {
    if !val.is_finite() || val <= 0.0 || val > 1.0 {
        return Err(WorldError::Invalid(format!("{name} must be finite and in (0, 1], got {val}")));
    }
    Ok(())
}

#[inline]
pub(crate) fn check_divisible_hw(size: [u32; 2], factor: usize, name: &str) -> Result<()> {
    let [w, h] = size;
    let (wu, hu) = (w as usize, h as usize);
    if wu < factor || hu < factor || !wu.is_multiple_of(factor) || !hu.is_multiple_of(factor) {
        return Err(WorldError::Invalid(format!(
            "{name} [{w}, {h}] must be >= {factor} and divisible by {factor}"
        )));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
pub(crate) fn check_all_finite_f32(vals: &[f32], op: &str, label: &str) -> Result<()> {
    for (i, &v) in vals.iter().enumerate() {
        if !v.is_finite() {
            return Err(WorldError::Invalid(format!("{op}: {label}[{i}] is non-finite ({v})")));
        }
    }
    Ok(())
}
