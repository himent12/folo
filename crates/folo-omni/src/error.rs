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

/// Generate trivial public getters, setters, and zero-arg field delegations while preserving docs.
macro_rules! pub_accessors {
    () => {};
    ($(#[$meta:meta])* copy $fn_name:ident => $($path:ident).+ : $ty:ty; $($rest:tt)*) => {
        $(#[$meta])*
        pub fn $fn_name(&self) -> $ty { self.$($path).+ }
        $crate::error::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* ref $fn_name:ident => $($path:ident).+ : $ty:ty; $($rest:tt)*) => {
        $(#[$meta])*
        pub fn $fn_name(&self) -> &$ty { &self.$($path).+ }
        $crate::error::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* mut $fn_name:ident => $($path:ident).+ : $ty:ty; $($rest:tt)*) => {
        $(#[$meta])*
        pub fn $fn_name(&mut self) -> &mut $ty { &mut self.$($path).+ }
        $crate::error::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* opt_ref $fn_name:ident => $($path:ident).+ : $ty:ty; $($rest:tt)*) => {
        $(#[$meta])*
        pub fn $fn_name(&self) -> Option<&$ty> { self.$($path).+.as_ref() }
        $crate::error::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* set $fn_name:ident => $field:ident : $ty:ty; $($rest:tt)*) => {
        $(#[$meta])*
        pub fn $fn_name(&mut self, value: $ty) { self.$field = value; }
        $crate::error::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* call $fn_name:ident => $field:ident . $method:ident() -> $ty:ty; $($rest:tt)*) => {
        $(#[$meta])*
        pub fn $fn_name(&self) -> $ty { self.$field.$method() }
        $crate::error::pub_accessors!($($rest)*);
    };
    ($(#[$meta:meta])* const $fn_name:ident(&$self:ident) -> $ty:ty => $body:expr; $($rest:tt)*) => {
        $(#[$meta])*
        pub const fn $fn_name(&$self) -> $ty { $body }
        $crate::error::pub_accessors!($($rest)*);
    };
}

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

pub(crate) use {bail_omni, builder_setters, check_fields, ensure_omni, pub_accessors};

/// Convert a [`folo_world::WorldError`] into [`OmniError`], preserving [`OmniError::Invalid`].
pub(crate) fn world_to_omni_err(err: folo_world::WorldError) -> OmniError {
    match err {
        folo_world::WorldError::Invalid(msg) => OmniError::Invalid(msg),
        other => other.into(),
    }
}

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

pub(crate) fn check_range_f32(ctx: &str, name: &str, v: f32, min: f32, max: f32) -> Result<()> {
    ensure_omni!(
        v.is_finite() && (min..=max).contains(&v),
        "{ctx}: {name} must be finite in [{min}, {max}], got {v}"
    );
    Ok(())
}

pub(crate) fn check_ge_f32(ctx: &str, name: &str, v: f32, min: f32) -> Result<()> {
    ensure_omni!(v.is_finite() && v >= min, "{ctx}: {name} must be finite and >= {min}, got {v}");
    Ok(())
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

pub(crate) fn check_mul_usize(ctx: &str, label: &str, a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(|| OmniError::Invalid(format!("{ctx}: {label} [{a}, {b}] overflows usize")))
}
