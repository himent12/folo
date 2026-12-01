// Adapted from GPUI (Apache-2.0): crates/gpui/src/geometry.rs
//! Geometry: units, lengths, points, sizes, bounds, edges and corners (GPUI's value types).

#[macro_use]
mod macros {
    macro_rules! impl_debug_via_display {
        ($($t:ty),+ $(,)?) => {$(
            impl std::fmt::Debug for $t {
                fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                    std::fmt::Display::fmt(self, f)
                }
            }
        )+};
    }

    macro_rules! impl_from_casts {
        ($($src:ty => $dst:ty : |$v:ident| $body:expr),* $(,)?) => {$(
            impl From<$src> for $dst {
                fn from($v: $src) -> Self { $body }
            }
        )*};
    }

    macro_rules! impl_binop {
        ($t:ident, $trait:ident :: $fn:ident, $rhs:ty => $out:ty, |$a:ident, $b:ident| $body:expr) => {
            impl std::ops::$trait<$rhs> for $t {
                type Output = $out;
                fn $fn(self, $b: $rhs) -> $out {
                    let $a = self;
                    $body
                }
            }
        };
        (assign $t:ident, $trait:ident :: $fn:ident, $rhs:ty, |$a:ident, $b:ident| $body:expr) => {
            impl std::ops::$trait<$rhs> for $t {
                fn $fn(&mut self, $b: $rhs) {
                    let $a = self;
                    $body
                }
            }
        };
    }

    macro_rules! impl_unit_ops {
        ($($t:ident : $inner:ty),+ $(,)?) => {$(
            impl_binop!($t, Add::add, Self => Self, |a, b| Self(a.0 + b.0));
            impl_binop!(assign $t, AddAssign::add_assign, Self, |a, b| a.0 += b.0);
            impl_binop!($t, Sub::sub, Self => Self, |a, b| Self(a.0 - b.0));
            impl_binop!(assign $t, SubAssign::sub_assign, Self, |a, b| a.0 -= b.0);
            impl_binop!($t, Div::div, $inner => Self, |a, b| Self(a.0 / b));
        )+};
    }

    macro_rules! impl_neg_and_div_assign {
        ($($t:ident : $inner:ty),+ $(,)?) => {$(
            impl std::ops::Neg for $t {
                type Output = Self;
                fn neg(self) -> Self { Self(-self.0) }
            }
            impl_binop!(assign $t, DivAssign::div_assign, $inner, |a, b| a.0 /= b);
        )+};
    }

    macro_rules! impl_float_unit_ops {
        ($($t:ident),+ $(,)?) => {$(
            impl $t {
                /// Floors the value to the nearest whole number.
                pub fn floor(&self) -> Self { Self(self.0.floor()) }
                /// Rounds the value to the nearest whole number.
                pub fn round(&self) -> Self { Self(self.0.round()) }
                /// Returns the ceiling of the value to the nearest whole number.
                pub fn ceil(&self) -> Self { Self(self.0.ceil()) }
            }
            impl Eq for $t {}
            impl PartialOrd for $t {
                fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> { Some(self.cmp(other)) }
            }
            impl Ord for $t {
                fn cmp(&self, other: &Self) -> std::cmp::Ordering { self.0.total_cmp(&other.0) }
            }
            impl_binop!($t, Div::div, Self => f32, |a, b| a.0 / b.0);
            impl_binop!(assign $t, DivAssign::div_assign, Self, |a, b| *a = Self(a.0 / b.0));
            impl_binop!($t, Rem::rem, Self => Self, |a, b| Self(a.0 % b.0));
            impl_binop!(assign $t, RemAssign::rem_assign, Self, |a, b| a.0 %= b.0);
            impl_binop!($t, Mul::mul, f32 => Self, |a, b| Self(a.0 * b));
            impl_binop!(assign $t, MulAssign::mul_assign, f32, |a, b| a.0 *= b);
            impl_binop!($t, Mul::mul, usize => Self, |a, b| a * (b as f32));
            impl std::ops::Mul<$t> for f32 {
                type Output = $t;
                fn mul(self, rhs: $t) -> $t { rhs * self }
            }
            impl std::ops::Mul<$t> for usize {
                type Output = $t;
                fn mul(self, rhs: $t) -> $t { rhs * self }
            }
        )+};
    }

    macro_rules! impl_vec2_ops {
        ($ty:ident { $a:ident, $b:ident }) => {
            impl<T: Clone + std::fmt::Debug + Default + PartialEq> $ty<T> {
                /// Transforms both components by applying `f`.
                #[must_use]
                pub fn map<U: Clone + std::fmt::Debug + Default + PartialEq>(
                    &self,
                    f: impl Fn(T) -> U,
                ) -> $ty<U> {
                    $ty { $a: f(self.$a.clone()), $b: f(self.$b.clone()) }
                }
            }
            impl<T: Clone + std::fmt::Debug + Default + PartialEq> Along for $ty<T> {
                type Unit = T;
                fn along(&self, axis: Axis) -> T {
                    match axis {
                        Axis::Horizontal => self.$a.clone(),
                        Axis::Vertical => self.$b.clone(),
                    }
                }
                fn apply_along(&self, axis: Axis, f: impl FnOnce(T) -> T) -> Self {
                    match axis {
                        Axis::Horizontal => $ty { $a: f(self.$a.clone()), $b: self.$b.clone() },
                        Axis::Vertical => $ty { $a: self.$a.clone(), $b: f(self.$b.clone()) },
                    }
                }
            }
            impl<T: Clone + std::fmt::Debug + Default + PartialEq + std::ops::Add<Output = T>> std::ops::Add
                for $ty<T>
            {
                type Output = Self;
                fn add(self, rhs: Self) -> Self {
                    Self { $a: self.$a + rhs.$a, $b: self.$b + rhs.$b }
                }
            }
            impl<T: Clone + std::fmt::Debug + Default + PartialEq + std::ops::Sub<Output = T>> std::ops::Sub
                for $ty<T>
            {
                type Output = Self;
                fn sub(self, rhs: Self) -> Self {
                    Self { $a: self.$a - rhs.$a, $b: self.$b - rhs.$b }
                }
            }
            impl<T: std::ops::Mul<S, Output = T> + Clone + std::fmt::Debug + Default + PartialEq, S: Clone>
                std::ops::MulAssign<S> for $ty<T>
            {
                fn mul_assign(&mut self, rhs: S) {
                    self.$a = self.$a.clone() * rhs.clone();
                    self.$b = self.$b.clone() * rhs;
                }
            }
            impl<T: std::ops::Div<S, Output = T> + Clone + std::fmt::Debug + Default + PartialEq, S: Clone>
                std::ops::Div<S> for $ty<T>
            {
                type Output = Self;
                fn div(self, rhs: S) -> Self {
                    Self { $a: self.$a / rhs.clone(), $b: self.$b / rhs }
                }
            }
        };
    }

    macro_rules! impl_quad_box {
        ($ty:ident { $f0:ident, $f1:ident, $f2:ident, $f3:ident }) => {
            impl<T: Copy + Clone + std::fmt::Debug + Default + PartialEq> Copy for $ty<T> {}

            impl<T: Clone + std::fmt::Debug + Default + PartialEq> $ty<T> {
                /// Constructs a value where all four fields equal `value`.
                pub fn all(value: T) -> Self {
                    Self { $f0: value.clone(), $f1: value.clone(), $f2: value.clone(), $f3: value }
                }

                /// Applies `f` to each field, producing a new box.
                #[must_use]
                pub fn map<U: Clone + std::fmt::Debug + Default + PartialEq>(
                    &self,
                    f: impl Fn(&T) -> U,
                ) -> $ty<U> {
                    $ty { $f0: f(&self.$f0), $f1: f(&self.$f1), $f2: f(&self.$f2), $f3: f(&self.$f3) }
                }
            }

            impl $ty<AbsoluteLength> {
                /// Converts each `AbsoluteLength` field to `Pixels` using `rem_size`.
                pub fn to_pixels(self, rem_size: Pixels) -> $ty<Pixels> {
                    $ty {
                        $f0: self.$f0.to_pixels(rem_size),
                        $f1: self.$f1.to_pixels(rem_size),
                        $f2: self.$f2.to_pixels(rem_size),
                        $f3: self.$f3.to_pixels(rem_size),
                    }
                }
            }

            impl $ty<Pixels> {
                /// Scales each field by `factor`, returning `ScaledPixels`.
                #[must_use]
                pub fn scale(&self, factor: f32) -> $ty<ScaledPixels> {
                    $ty {
                        $f0: self.$f0.scale(factor),
                        $f1: self.$f1.scale(factor),
                        $f2: self.$f2.scale(factor),
                        $f3: self.$f3.scale(factor),
                    }
                }

                /// Returns the maximum value of any field.
                #[must_use]
                pub fn max(&self) -> Pixels {
                    self.$f0.max(self.$f1).max(self.$f2).max(self.$f3)
                }
            }

            impl<T: std::ops::Mul<Output = T> + Clone + std::fmt::Debug + Default + PartialEq> std::ops::Mul
                for $ty<T>
            {
                type Output = Self;
                fn mul(self, rhs: Self) -> Self {
                    Self {
                        $f0: self.$f0 * rhs.$f0,
                        $f1: self.$f1 * rhs.$f1,
                        $f2: self.$f2 * rhs.$f2,
                        $f3: self.$f3 * rhs.$f3,
                    }
                }
            }

            impl<T: std::ops::Mul<S, Output = T> + Clone + std::fmt::Debug + Default + PartialEq, S: Clone>
                std::ops::MulAssign<S> for $ty<T>
            {
                fn mul_assign(&mut self, rhs: S) {
                    self.$f0 = self.$f0.clone() * rhs.clone();
                    self.$f1 = self.$f1.clone() * rhs.clone();
                    self.$f2 = self.$f2.clone() * rhs.clone();
                    self.$f3 = self.$f3.clone() * rhs;
                }
            }

            impl From<f32> for $ty<Pixels> {
                fn from(val: f32) -> Self {
                    Self::all(Pixels::from(val))
                }
            }

            impl From<Pixels> for $ty<Pixels> {
                fn from(val: Pixels) -> Self {
                    Self::all(val)
                }
            }
        };
    }
}

mod bounds;
mod corners;
mod edges;
mod length;
mod point;
mod size;
mod units;

pub use bounds::*;
pub use corners::*;
pub use edges::*;
pub use length::*;
pub use point::*;
pub use size::*;
pub use units::*;

use std::fmt::Debug;

/// Axis in a 2D cartesian space.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Axis {
    /// The y axis, or up and down
    Vertical,
    /// The x axis, or left and right
    Horizontal,
}

impl Axis {
    /// Swap this axis to the opposite axis.
    pub fn invert(self) -> Self {
        match self {
            Axis::Vertical => Axis::Horizontal,
            Axis::Horizontal => Axis::Vertical,
        }
    }
}

/// A trait for accessing the given unit along a certain axis.
pub trait Along {
    /// The unit associated with this type
    type Unit;
    /// Returns the unit along the given axis.
    fn along(&self, axis: Axis) -> Self::Unit;
    /// Applies the given function to the unit along the given axis and returns a new value.
    fn apply_along(&self, axis: Axis, f: impl FnOnce(Self::Unit) -> Self::Unit) -> Self;
}

/// Types that can be halved.
pub trait Half {
    /// Returns half of the current value.
    fn half(&self) -> Self;
}

/// Provides a trait for types that can negate their values.
pub trait Negate {
    /// Returns the negation of the given value.
    fn negate(self) -> Self;
}

/// A trait for checking if a value is zero.
pub trait IsZero {
    /// Determines if the value is zero.
    fn is_zero(&self) -> bool;
}

macro_rules! impl_scalar_traits {
    (prim $($t:ty : $two:expr),+ $(,)?) => {$(
        impl Half for $t { fn half(&self) -> Self { self / $two } }
        impl Negate for $t { fn negate(self) -> Self { -self } }
    )+};
    (unit $($t:ident : $two:expr, $zero:expr),+ $(,)?) => {$(
        impl Half for $t { fn half(&self) -> Self { Self(self.0 / $two) } }
        impl Negate for $t { fn negate(self) -> Self { Self(-self.0) } }
        impl IsZero for $t { fn is_zero(&self) -> bool { self.0 == $zero } }
    )+};
}

impl_scalar_traits!(prim i32: 2, f32: 2.);
impl_scalar_traits!(unit DevicePixels: 2, 0, ScaledPixels: 2., 0., Pixels: 2., 0., Rems: 2., 0.);

impl IsZero for AbsoluteLength {
    fn is_zero(&self) -> bool {
        match self {
            AbsoluteLength::Pixels(p) => p.is_zero(),
            AbsoluteLength::Rems(r) => r.is_zero(),
        }
    }
}

impl IsZero for DefiniteLength {
    fn is_zero(&self) -> bool {
        match self {
            DefiniteLength::Absolute(length) => length.is_zero(),
            DefiniteLength::Fraction(fraction) => *fraction == 0.,
        }
    }
}

impl IsZero for Length {
    fn is_zero(&self) -> bool {
        matches!(self, Length::Definite(length) if length.is_zero())
    }
}

impl<T: IsZero + Clone + Debug + Default + PartialEq> IsZero for Point<T> {
    fn is_zero(&self) -> bool {
        self.x.is_zero() && self.y.is_zero()
    }
}

impl<T: IsZero + Clone + Debug + Default + PartialEq> IsZero for Size<T> {
    fn is_zero(&self) -> bool {
        self.width.is_zero() || self.height.is_zero()
    }
}

impl<T: IsZero + Clone + Debug + Default + PartialEq> IsZero for Bounds<T> {
    fn is_zero(&self) -> bool {
        self.size.is_zero()
    }
}

impl<T: IsZero + Clone + Debug + Default + PartialEq> IsZero for Corners<T> {
    fn is_zero(&self) -> bool {
        self.top_left.is_zero()
            && self.top_right.is_zero()
            && self.bottom_right.is_zero()
            && self.bottom_left.is_zero()
    }
}

#[cfg(test)]
mod tests;
