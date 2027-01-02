// Adapted from GPUI (Apache-2.0): crates/gpui/src/geometry.rs
//! The units: `Pixels`, `DevicePixels`, `ScaledPixels`, and angles.

use std::fmt::{self, Debug, Display};

/// An angle in radians.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
#[repr(transparent)]
pub struct Radians(pub f32);

/// A type representing a percentage value.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
#[repr(transparent)]
pub struct Percentage(pub f32);

crate::impl_fns! {
    /// Create a `Radians` from a raw value.
    pub fn radians(value: f32) -> Radians => Radians(value);
    /// Generate a `Percentage` of a full circle.
    pub fn percentage(value: f32) -> Percentage => { debug_assert!((0.0..=1.0).contains(&value), "Percentage must be between 0 and 1"); Percentage(value) };
}

/// Represents a length in pixels, the base unit of measurement in the UI framework.
#[derive(Clone, Copy, Default, PartialEq)]
#[repr(transparent)]
pub struct Pixels(pub(crate) f32);

impl Pixels {
    /// Represents zero pixels.
    pub const ZERO: Pixels = Pixels(0.0);
    /// The maximum value that can be represented by `Pixels`.
    pub const MAX: Pixels = Pixels(f32::MAX);
    /// The minimum value that can be represented by `Pixels`.
    pub const MIN: Pixels = Pixels(f32::MIN);

    crate::impl_fns! {
        /// Scales the `Pixels` value by a given factor, producing `ScaledPixels`.
        #[must_use]
        pub fn scale(&self, factor: f32) -> ScaledPixels => ScaledPixels(self.0 * factor);
        /// Raises the `Pixels` value to a given power.
        pub fn pow(&self, exponent: f32) -> Self => Self(self.0.powf(exponent));
        /// Returns the absolute value of the `Pixels`.
        pub fn abs(&self) -> Self => Self(self.0.abs());
        /// Returns the sign of the `Pixels` value.
        pub fn signum(&self) -> f32 => self.0.signum();
        /// Returns the f64 value of `Pixels`.
        pub fn to_f64(self) -> f64 => self.0 as f64;
    }
}

impl Display for Pixels {
    crate::impl_fns! { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result => write!(f, "{}px", self.0); }
}
impl_debug_via_display!(Pixels);

impl std::hash::Hash for Pixels {
    crate::impl_fns! { fn hash[H: std::hash::Hasher](&self, state: &mut H) => self.0.to_bits().hash(state); }
}

/// Represents physical pixels on the display.
#[derive(Clone, Copy, Default, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub struct DevicePixels(pub i32);

impl DevicePixels {
    crate::impl_fns! {
        /// Converts the `DevicePixels` value to the number of bytes needed to represent it in memory.
        pub fn to_bytes(self, bytes_per_pixel: u8) -> u32 => self.0 as u32 * bytes_per_pixel as u32;
    }
}

impl Debug for DevicePixels {
    crate::impl_fns! { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result => write!(f, "{} px (device)", self.0); }
}

/// Represents scaled pixels that take into account the device's scale factor.
#[derive(Clone, Copy, Default, PartialEq)]
#[repr(transparent)]
pub struct ScaledPixels(pub(crate) f32);

impl Debug for ScaledPixels {
    crate::impl_fns! { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result => write!(f, "{}px (scaled)", self.0); }
}

impl_float_unit_ops!(Pixels, ScaledPixels);
impl_unit_ops!(base DevicePixels: i32);
impl_unit_ops!(signed Radians: f32, Percentage: f32, Pixels: f32, ScaledPixels: f32);

impl_from_casts! {
    Percentage => Radians : |v| radians(v.0 * std::f32::consts::PI * 2.0),
    f64 => Pixels : |v| Pixels(v as f32),
    f32 => Pixels : |v| Pixels(v),
    Pixels => f32 : |v| v.0,
    &Pixels => f32 : |v| v.0,
    Pixels => f64 : |v| v.0 as f64,
    Pixels => u32 : |v| v.0 as u32,
    &Pixels => u32 : |v| v.0 as u32,
    u32 => Pixels : |v| Pixels(v as f32),
    Pixels => usize : |v| v.0 as usize,
    usize => Pixels : |v| Pixels(v as f32),
    DevicePixels => i32 : |v| v.0,
    i32 => DevicePixels : |v| DevicePixels(v),
    u32 => DevicePixels : |v| DevicePixels(v as i32),
    DevicePixels => u32 : |v| v.0 as u32,
    DevicePixels => u64 : |v| v.0 as u64,
    u64 => DevicePixels : |v| DevicePixels(v as i32),
    DevicePixels => usize : |v| v.0 as usize,
    usize => DevicePixels : |v| DevicePixels(v as i32),
    ScaledPixels => DevicePixels : |v| DevicePixels(v.0.ceil() as i32),
    DevicePixels => ScaledPixels : |v| ScaledPixels(v.0 as f32),
    ScaledPixels => f64 : |v| v.0 as f64,
    ScaledPixels => u32 : |v| v.0 as u32,
    f32 => ScaledPixels : |v| Self(v),
}
