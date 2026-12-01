// Adapted from GPUI (Apache-2.0): crates/gpui/src/geometry.rs
//! Lengths: `Rems`, `AbsoluteLength`, `DefiniteLength`, `Length`.

use super::*;
use std::fmt::{self, Display};
use std::ops::Neg;

/// A length in rems: a multiple of the root font size.
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Rems(pub f32);

impl Rems {
    /// Convert this Rem value to pixels.
    pub fn to_pixels(self, rem_size: Pixels) -> Pixels {
        self * rem_size
    }
}

impl Display for Rems {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}rem", self.0)
    }
}

impl_binop!(Rems, Mul::mul, Pixels => Pixels, |a, b| Pixels(a.0 * b.0));
impl_binop!(Rems, Add::add, Self => Self, |a, b| Self(a.0 + b.0));
impl_binop!(Rems, Sub::sub, Self => Self, |a, b| Self(a.0 - b.0));
impl_binop!(Rems, Mul::mul, f32 => Self, |a, b| Self(a.0 * b));
impl_binop!(Rems, Div::div, f32 => Self, |a, b| Self(a.0 / b));
impl Neg for Rems {
    type Output = Self;
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

/// Represents an absolute length in pixels or rems.
#[derive(Clone, Copy, PartialEq)]
pub enum AbsoluteLength {
    /// A length in pixels.
    Pixels(Pixels),
    /// A length in rems.
    Rems(Rems),
}

impl AbsoluteLength {
    /// Checks if the absolute length is zero.
    pub fn is_zero(&self) -> bool {
        IsZero::is_zero(self)
    }

    /// Converts an `AbsoluteLength` to `Pixels` based on a given `rem_size`.
    pub fn to_pixels(self, rem_size: Pixels) -> Pixels {
        match self {
            AbsoluteLength::Pixels(pixels) => pixels,
            AbsoluteLength::Rems(rems) => rems.to_pixels(rem_size),
        }
    }

    /// Converts an `AbsoluteLength` to `Rems` based on a given `rem_size`.
    pub fn to_rems(self, rem_size: Pixels) -> Rems {
        match self {
            AbsoluteLength::Pixels(pixels) => Rems(pixels.0 / rem_size.0),
            AbsoluteLength::Rems(rems) => rems,
        }
    }
}

impl Default for AbsoluteLength {
    fn default() -> Self {
        px(0.).into()
    }
}

impl Display for AbsoluteLength {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pixels(pixels) => write!(f, "{pixels}"),
            Self::Rems(rems) => write!(f, "{rems}"),
        }
    }
}

impl Neg for AbsoluteLength {
    type Output = Self;
    fn neg(self) -> Self {
        match self {
            AbsoluteLength::Pixels(p) => AbsoluteLength::Pixels(-p),
            AbsoluteLength::Rems(r) => AbsoluteLength::Rems(-r),
        }
    }
}

/// A non-auto length that can be defined in pixels, rems, or percent of parent.
#[derive(Clone, Copy, PartialEq)]
pub enum DefiniteLength {
    /// An absolute length specified in pixels or rems.
    Absolute(AbsoluteLength),
    /// A relative length specified as a fraction of the parent's size, between 0 and 1.
    Fraction(f32),
}

impl DefiniteLength {
    /// Converts the `DefiniteLength` to `Pixels` based on a given `base_size` and `rem_size`.
    pub fn to_pixels(self, base_size: AbsoluteLength, rem_size: Pixels) -> Pixels {
        match self {
            DefiniteLength::Absolute(size) => size.to_pixels(rem_size),
            DefiniteLength::Fraction(fraction) => match base_size {
                AbsoluteLength::Pixels(px) => px * fraction,
                AbsoluteLength::Rems(rems) => rems * rem_size * fraction,
            },
        }
    }
}

impl Default for DefiniteLength {
    fn default() -> Self {
        Self::Absolute(AbsoluteLength::default())
    }
}

impl Display for DefiniteLength {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DefiniteLength::Absolute(length) => write!(f, "{length}"),
            DefiniteLength::Fraction(fraction) => write!(f, "{}%", (fraction * 100.0) as i32),
        }
    }
}

impl Neg for DefiniteLength {
    type Output = Self;
    fn neg(self) -> Self {
        match self {
            DefiniteLength::Absolute(a) => DefiniteLength::Absolute(-a),
            DefiniteLength::Fraction(f) => DefiniteLength::Fraction(-f),
        }
    }
}

/// A length that can be defined in pixels, rems, percent of parent, or auto.
#[derive(Clone, Copy, PartialEq)]
pub enum Length {
    /// A definite length specified either in pixels, rems, or as a fraction of the parent's size.
    Definite(DefiniteLength),
    /// An automatic length determined by context.
    Auto,
}

impl Default for Length {
    fn default() -> Self {
        Self::Definite(DefiniteLength::default())
    }
}

impl Display for Length {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Length::Definite(definite_length) => write!(f, "{definite_length}"),
            Length::Auto => write!(f, "auto"),
        }
    }
}

impl_debug_via_display!(Rems, AbsoluteLength, DefiniteLength, Length);

impl_from_casts! {
    Pixels => AbsoluteLength : |v| Self::Pixels(v),
    Rems => AbsoluteLength : |v| Self::Rems(v),
    Pixels => DefiniteLength : |v| Self::Absolute(v.into()),
    Rems => DefiniteLength : |v| Self::Absolute(v.into()),
    AbsoluteLength => DefiniteLength : |v| Self::Absolute(v),
    Pixels => Length : |v| Self::Definite(v.into()),
    Rems => Length : |v| Self::Definite(v.into()),
    DefiniteLength => Length : |v| Self::Definite(v),
    AbsoluteLength => Length : |v| Self::Definite(v.into()),
    () => Length : |_v| Self::Definite(DefiniteLength::default()),
}

/// Constructs a `DefiniteLength` representing a relative fraction of a parent size.
pub const fn relative(fraction: f32) -> DefiniteLength {
    DefiniteLength::Fraction(fraction)
}

/// Returns the Golden Ratio, i.e. `~(1.0 + sqrt(5.0)) / 2.0`.
pub fn phi() -> DefiniteLength {
    relative(1.618_034)
}

/// Constructs a `Rems` value representing a length in rems.
pub fn rems(rems: f32) -> Rems {
    Rems(rems)
}

/// Constructs a `Pixels` value representing a length in pixels.
pub const fn px(pixels: f32) -> Pixels {
    Pixels(pixels)
}

/// Returns a `Length` representing an automatic length.
pub fn auto() -> Length {
    Length::Auto
}
