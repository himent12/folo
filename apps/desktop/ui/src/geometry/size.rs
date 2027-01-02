// Adapted from GPUI (Apache-2.0): crates/gpui/src/geometry.rs
//! `Size`: a width and a height.

use super::*;
use std::fmt::{self, Debug, Display};
use std::ops::Mul;

/// A size: a width and a height.
#[derive(Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(C)]
pub struct Size<T: Clone + Debug + Default + PartialEq> {
    /// The width component of the size.
    pub width: T,
    /// The height component of the size.
    pub height: T,
}

/// Constructs a new `Size<T>` with the provided width and height.
pub const fn size<T: Clone + Debug + Default + PartialEq>(width: T, height: T) -> Size<T> {
    Size { width, height }
}

impl_vec2_ops!(Size { width, height });

impl<T: PartialOrd + Clone + Debug + Default + PartialEq> Size<T> {
    crate::impl_fns! {
        /// Returns a new `Size` with the maximum width and height from `self` and `other`.
        pub fn max(&self, other: &Self) -> Self => Size { width: if self.width >= other.width { self.width.clone() } else { other.width.clone() }, height: if self.height >= other.height { self.height.clone() } else { other.height.clone() } };
        /// Returns a new `Size` with the minimum width and height from `self` and `other`.
        pub fn min(&self, other: &Self) -> Self => Size { width: if self.width >= other.width { other.width.clone() } else { self.width.clone() }, height: if self.height >= other.height { other.height.clone() } else { self.height.clone() } };
    }
}

impl<T: Clone + Debug + Default + PartialEq + Half> Size<T> {
    crate::impl_fns! {
        /// Compute the center point of the size.
        pub fn center(&self) -> Point<T> => Point { x: self.width.half(), y: self.height.half() };
    }
}

impl<T, Rhs> Mul<Rhs> for Size<T>
where
    T: Mul<Rhs, Output = Rhs> + Clone + Debug + Default + PartialEq,
    Rhs: Clone + Debug + Default + PartialEq,
{
    type Output = Size<Rhs>;
    crate::impl_fns! { fn mul(self, rhs: Rhs) -> Self::Output => Size { width: self.width * rhs.clone(), height: self.height * rhs }; }
}

impl<T: Clone + Debug + Default + PartialEq> Debug for Size<T> {
    crate::impl_fns! { fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result => write!(f, "Size {{ {:?} × {:?} }}", self.width, self.height); }
}

impl<T: Clone + Debug + Default + PartialEq + Display> Display for Size<T> {
    crate::impl_fns! { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result => write!(f, "{} × {}", self.width, self.height); }
}

impl<T: Clone + Debug + Default + PartialEq> From<Point<T>> for Size<T> {
    crate::impl_fns! { fn from(point: Point<T>) -> Self => Self { width: point.x, height: point.y }; }
}

impl_from_casts! {
    Size<Pixels> => Size<DefiniteLength> : |s| s.map(Into::into),
    Size<Pixels> => Size<AbsoluteLength> : |s| s.map(Into::into),
}

impl Size<Length> {
    crate::impl_fns! {
        /// Returns a `Size` with both width and height set to fill the available space.
        pub fn full() -> Self => size(relative(1.).into(), relative(1.).into());
        /// Returns a `Size` with both width and height set to `auto`.
        pub fn auto() -> Self => size(Length::Auto, Length::Auto);
    }
}
