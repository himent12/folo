//! Error types for `folo-omni`.

use thiserror::Error;

crate::pub_enums! {
    /// Unified error type returned by `folo-omni` constructors, forward passes, and `.folo` IO.
    #[derive(Debug, Error)]
    pub enum OmniError {
        #[error("core: {0}")] Core(#[from] folo_core::Error) => "Core tensor / kernel / autograd error.",
        #[error("nn: {0}")] Nn(#[from] folo_nn::Error) => "Neural network layer / `.folo` container error.",
        #[error("data: {0}")] Data(#[from] folo_data::DataError) => "Dataset / image error.",
        #[error("vision: {0}")] Vision(#[from] folo_vision::Error) => "Vision detection / decoding / NMS error.",
        #[error("world: {0}")] World(#[from] folo_world::WorldError) => "World model / codec / rollout error.",
        #[error("invalid: {0}")] Invalid(String) => "Invalid configuration, tensor shape, or metadata invariant.",
        #[error("io: {0}")] Io(#[from] std::io::Error) => "Host I/O error.",
        #[error("stopped")] Stopped => "Operation stopped early by caller cancellation.",
    }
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

pub(crate) use folo_data::{builder_setters, pub_accessors};

/// Validate selected fields on `$self` via `check_*` helpers (`stringify!` for field names).
macro_rules! check_fields {
    ($self:expr, $ctx:expr $(,)?) => {};
    ($self:expr, $ctx:expr, ge1: [$($f:ident),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_ge1($ctx, stringify!($f), $self.$f)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, range: [$(($f:ident, $lo:expr, $hi:expr)),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_range_usize($ctx, stringify!($f), $self.$f, $lo, $hi)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, pos: [$($f:ident),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_pos_f32($ctx, stringify!($f), $self.$f)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, nonneg: [$($f:ident),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_nonneg_f32($ctx, stringify!($f), $self.$f)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, prob: [$($f:ident),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_prob_f32($ctx, stringify!($f), $self.$f)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, unit_open_lo: [$($f:ident),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_unit_open_lo_f32($ctx, stringify!($f), $self.$f)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, unit_open_hi: [$($f:ident),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_unit_open_hi_f32($ctx, stringify!($f), $self.$f)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, range_f32: [$(($f:ident, $lo:expr, $hi:expr)),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_range_f32($ctx, stringify!($f), $self.$f, $lo, $hi)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, ge_f32: [$(($f:ident, $lo:expr)),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_ge_f32($ctx, stringify!($f), $self.$f, $lo)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, opt_unit_open_lo: [$($f:ident),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( if let Some(v) = $self.$f { $crate::error::check_unit_open_lo_f32($ctx, stringify!($f), v)?; } )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, pos_f64: [$($f:ident),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_pos_f64($ctx, stringify!($f), $self.$f)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, nonneg_f64: [$($f:ident),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_nonneg_f64($ctx, stringify!($f), $self.$f)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
    ($self:expr, $ctx:expr, unit_open_lo_f64: [$($f:ident),+ $(,)?] $(, $($rest:tt)*)?) => {{
        $( $crate::error::check_unit_open_lo_f64($ctx, stringify!($f), $self.$f)?; )+
        $crate::error::check_fields!($self, $ctx $(, $($rest)*)?);
    }};
}

pub(crate) use {bail_omni, check_fields, ensure_omni};

crate::short_fns!(pub(crate) fn world_to_omni_err(err: folo_world::WorldError) -> OmniError => { match err { folo_world::WorldError::Invalid(msg) => OmniError::Invalid(msg), other => other.into(), } } => "Convert a [`folo_world::WorldError`] into [`OmniError`], preserving [`OmniError::Invalid`].";);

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

crate::short_fns! {
    pub(crate) fn omni_to_nn_err(err: OmniError) -> folo_nn::Error => { match err { OmniError::Core(e) => folo_nn::Error::Core(e), OmniError::Nn(e) => e, other => folo_nn::Error::Invalid(other.to_string()), } } => "Convert an [`OmniError`] into a [`folo_nn::Error`] for `folo_nn::checkpoint_module` closures.";
    pub(crate) fn check_ge1(ctx: &str, name: &str, v: usize) -> Result<()> => { ensure_omni!(v >= 1, "{ctx}: {name} must be >= 1"); Ok(()) };
    pub(crate) fn check_range_usize(ctx: &str, name: &str, v: usize, min: usize, max: usize) -> Result<()> => { ensure_omni!((min..=max).contains(&v), "{ctx}: {name} must be in {min}..={max}, got {v}"); Ok(()) };
    pub(crate) fn check_range_f32(ctx: &str, name: &str, v: f32, min: f32, max: f32) -> Result<()> => { ensure_omni!( v.is_finite() && (min..=max).contains(&v), "{ctx}: {name} must be finite in [{min}, {max}], got {v}" ); Ok(()) };
    pub(crate) fn check_ge_f32(ctx: &str, name: &str, v: f32, min: f32) -> Result<()> => { ensure_omni!(v.is_finite() && v >= min, "{ctx}: {name} must be finite and >= {min}, got {v}"); Ok(()) };
}

macro_rules! def_check_float {
    ($($(#[$meta:meta])* $name:ident($ty:ty, $desc:literal, |$v:ident| $pred:expr);)+) => {
        $(
            $(#[$meta])*
            pub(crate) fn $name(ctx: &str, name: &str, $v: $ty) -> Result<()> {
                ensure_omni!($v.is_finite() && ($pred), "{ctx}: {name} must be finite and {}, got {}", $desc, $v);
                Ok(())
            }
        )+
    };
}

def_check_float! {
    check_pos_f32(f32, "> 0.0", |v| v > 0.0);
    check_nonneg_f32(f32, ">= 0.0", |v| v >= 0.0);
    check_prob_f32(f32, "in [0.0, 1.0]", |v| (0.0..=1.0).contains(&v));
    check_unit_open_lo_f32(f32, "in (0.0, 1.0]", |v| v > 0.0 && v <= 1.0);
    check_unit_open_hi_f32(f32, "in [0.0, 1.0)", |v| (0.0..1.0).contains(&v));
    #[cfg(not(target_arch = "wasm32"))] check_pos_f64(f64, "> 0.0", |v| v > 0.0);
    check_nonneg_f64(f64, ">= 0.0", |v| v >= 0.0);
    #[cfg(not(target_arch = "wasm32"))] check_unit_open_lo_f64(f64, "in (0.0, 1.0]", |v| v > 0.0 && v <= 1.0);
}

crate::short_fns!(pub(crate) fn check_mul_usize(ctx: &str, label: &str, a: usize, b: usize) -> Result<usize> => a.checked_mul(b).ok_or_else(|| OmniError::Invalid(format!("{ctx}: {label} [{a}, {b}] overflows usize"))););
