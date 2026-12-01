// Adapted from GPUI (Apache-2.0): crates/gpui/src/geometry.rs
//! `Size`: a width and a height.

use super::*;
use std::fmt::{self, Debug, Display};
use std::ops::Mul;

/// A size: a width and a height.
#[derive(Default, Clone, Copy, PartialEq, Hash)]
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

impl<T: Clone + Debug + Default + PartialEq> Size<T> {
    /// Create a new Size, a synonym for [`size`].
    pub fn new(width: T, height: T) -> Self {
        size(width, height)
    }
}

impl_vec2_ops!(Size { width, height });

impl<T: Clone + Debug + Default + PartialEq + Half> Size<T> {
    /// Compute the center point of the size.
    pub fn center(&self) -> Point<T> {
        Point { x: self.width.half(), y: self.height.half() }
    }
}

impl Size<Pixels> {
    /// Scales the size by a given factor.
    pub fn scale(&self, factor: f32) -> Size<ScaledPixels> {
        Size { width: self.width.scale(factor), height: self.height.scale(factor) }
    }
}

impl<T: PartialOrd + Clone + Debug + Default + PartialEq> Size<T> {
    /// Returns a new `Size` with the maximum width and height from `self` and `other`.
    pub fn max(&self, other: &Self) -> Self {
        Size {
            width: if self.width >= other.width { self.width.clone() } else { other.width.clone() },
            height: if self.height >= other.height { self.height.clone() } else { other.height.clone() },
        }
    }

    /// Returns a new `Size` with the minimum width and height from `self` and `other`.
    pub fn min(&self, other: &Self) -> Self {
        Size {
            width: if self.width >= other.width { other.width.clone() } else { self.width.clone() },
            height: if self.height >= other.height { other.height.clone() } else { self.height.clone() },
        }
    }
}

impl<T, Rhs> Mul<Rhs> for Size<T>
where
    T: Mul<Rhs, Output = Rhs> + Clone + Debug + Default + PartialEq,
    Rhs: Clone + Debug + Default + PartialEq,
{
    type Output = Size<Rhs>;
    fn mul(self, rhs: Rhs) -> Self::Output {
        Size { width: self.width * rhs.clone(), height: self.height * rhs }
    }
}

impl<T: Eq + Clone + Debug + Default + PartialEq> Eq for Size<T> {}

impl<T: Clone + Debug + Default + PartialEq> Debug for Size<T> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "Size {{ {:?} × {:?} }}", self.width, self.height)
    }
}

impl<T: Clone + Debug + Default + PartialEq + Display> Display for Size<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} × {}", self.width, self.height)
    }
}

impl<T: Clone + Debug + Default + PartialEq> From<Point<T>> for Size<T> {
    fn from(point: Point<T>) -> Self {
        Self { width: point.x, height: point.y }
    }
}

impl_from_casts! {
    Size<Pixels> => Size<DefiniteLength> : |s| Size { width: s.width.into(), height: s.height.into() },
    Size<Pixels> => Size<AbsoluteLength> : |s| Size { width: s.width.into(), height: s.height.into() },
}

impl Size<Length> {
    /// Returns a `Size` with both width and height set to fill the available space.
    pub fn full() -> Self {
        Self { width: relative(1.).into(), height: relative(1.).into() }
    }

    /// Returns a `Size` with both width and height set to `auto`.
    pub fn auto() -> Self {
        Self { width: Length::Auto, height: Length::Auto }
    }
}
