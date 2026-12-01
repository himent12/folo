// Adapted from GPUI (Apache-2.0): crates/gpui/src/geometry.rs
//! `Edges`: a value for each side of a box.

use super::*;
use std::fmt::Debug;

/// A value for each edge of a box (top, right, bottom, left).
#[derive(Clone, Default, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct Edges<T: Clone + Debug + Default + PartialEq> {
    /// The size of the top edge.
    pub top: T,
    /// The size of the right edge.
    pub right: T,
    /// The size of the bottom edge.
    pub bottom: T,
    /// The size of the left edge.
    pub left: T,
}

impl_quad_box!(Edges { top, right, bottom, left });

impl<T: Clone + Debug + Default + PartialEq> Edges<T> {
    /// Checks if any of the edges satisfy a given predicate.
    pub fn any<F: Fn(&T) -> bool>(&self, predicate: F) -> bool {
        predicate(&self.top) || predicate(&self.right) || predicate(&self.bottom) || predicate(&self.left)
    }
}

impl Edges<Length> {
    /// Sets all edges to `auto`.
    pub fn auto() -> Self {
        Self::all(Length::Auto)
    }

    /// Sets all edges to zero.
    pub fn zero() -> Self {
        Self::all(px(0.).into())
    }
}

impl Edges<DefiniteLength> {
    /// Sets all edges to zero.
    pub fn zero() -> Self {
        Self::all(px(0.).into())
    }

    /// Converts the `DefiniteLength` to `Pixels` based on the parent size and the REM size.
    pub fn to_pixels(self, parent_size: Size<AbsoluteLength>, rem_size: Pixels) -> Edges<Pixels> {
        Edges {
            top: self.top.to_pixels(parent_size.height, rem_size),
            right: self.right.to_pixels(parent_size.width, rem_size),
            bottom: self.bottom.to_pixels(parent_size.height, rem_size),
            left: self.left.to_pixels(parent_size.width, rem_size),
        }
    }
}

impl Edges<AbsoluteLength> {
    /// Sets all edges to zero.
    pub fn zero() -> Self {
        Self::all(px(0.).into())
    }
}
