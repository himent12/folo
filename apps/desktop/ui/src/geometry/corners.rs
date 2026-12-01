// Adapted from GPUI (Apache-2.0): crates/gpui/src/geometry.rs
//! `Corner` and `Corners`: a value for each corner of a box.

use super::*;
use std::cmp;
use std::fmt::Debug;
use std::ops::Div;

/// One of the four corners of a box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Corner {
    /// The top left corner.
    TopLeft,
    /// The top right corner.
    TopRight,
    /// The bottom left corner.
    BottomLeft,
    /// The bottom right corner.
    BottomRight,
}

impl Corner {
    /// Returns the directly opposite corner.
    #[must_use]
    pub fn opposite_corner(self) -> Self {
        match self {
            Corner::TopLeft => Corner::BottomRight,
            Corner::TopRight => Corner::BottomLeft,
            Corner::BottomLeft => Corner::TopRight,
            Corner::BottomRight => Corner::TopLeft,
        }
    }

    /// Returns the corner across from this corner, moving along the specified axis.
    #[must_use]
    pub fn other_side_corner_along(self, axis: Axis) -> Self {
        match (axis, self) {
            (Axis::Vertical, Corner::TopLeft) | (Axis::Horizontal, Corner::BottomRight) => Corner::BottomLeft,
            (Axis::Vertical, Corner::TopRight) | (Axis::Horizontal, Corner::BottomLeft) => {
                Corner::BottomRight
            }
            (Axis::Vertical, Corner::BottomLeft) | (Axis::Horizontal, Corner::TopRight) => Corner::TopLeft,
            (Axis::Vertical, Corner::BottomRight) | (Axis::Horizontal, Corner::TopLeft) => Corner::TopRight,
        }
    }
}

/// Represents the corners of a box in a 2D space, such as border radius.
#[derive(Clone, Default, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct Corners<T: Clone + Debug + Default + PartialEq> {
    /// The value associated with the top left corner.
    pub top_left: T,
    /// The value associated with the top right corner.
    pub top_right: T,
    /// The value associated with the bottom right corner.
    pub bottom_right: T,
    /// The value associated with the bottom left corner.
    pub bottom_left: T,
}

impl_quad_box!(Corners { top_left, top_right, bottom_right, bottom_left });

impl<T: Clone + Debug + Default + PartialEq> Corners<T> {
    /// Returns the requested corner.
    #[must_use]
    pub fn corner(&self, corner: Corner) -> T {
        match corner {
            Corner::TopLeft => self.top_left.clone(),
            Corner::TopRight => self.top_right.clone(),
            Corner::BottomLeft => self.bottom_left.clone(),
            Corner::BottomRight => self.bottom_right.clone(),
        }
    }
}

impl<T: Div<f32, Output = T> + Ord + Clone + Debug + Default + PartialEq> Corners<T> {
    /// Clamps corner radii to be less than or equal to half the shortest side of a quad.
    #[must_use]
    pub fn clamp_radii_for_quad_size(self, size: Size<T>) -> Corners<T> {
        let max = cmp::min(size.width, size.height) / 2.;
        self.map(|r| cmp::min(r.clone(), max.clone()))
    }
}
