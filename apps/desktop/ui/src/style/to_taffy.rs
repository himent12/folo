// Adapted from GPUI (Apache-2.0): crates/gpui/src/taffy.rs (ToTaffy)
//! `Style::to_taffy`: GPUI's style-to-taffy mapping (lengths scaled to device pixels, unrounded).

use super::Style;
use crate::{AbsoluteLength, DefiniteLength, Edges, Length, Pixels, Point, Size};
use std::fmt::Debug;
use taffy::geometry::{Point as TaffyPoint, Rect as TaffyRect, Size as TaffySize};
use taffy::style::{Dimension, GridTemplateComponent, LengthPercentage, LengthPercentageAuto};

/// A value that converts to its taffy form at a rem size and scale factor.
pub trait ToTaffy<Output> {
    /// The taffy value, in device pixels.
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> Output;
}

impl Style {
    /// This style as taffy's, with every length in device pixels (`rem_size` and `scale_factor` applied).
    pub fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::Style {
        ToTaffy::to_taffy(self, rem_size, scale_factor)
    }
}

fn to_grid_repeat(unit: &Option<u16>) -> Vec<GridTemplateComponent<String>> {
    use taffy::style_helpers::{fr, length, minmax, repeat};
    unit.map(|count| vec![repeat(count, vec![minmax(length(0.0_f32), fr(1.0_f32))])]).unwrap_or_default()
}

fn absolute_px(length: &AbsoluteLength, rem_size: Pixels, scale_factor: f32) -> f32 {
    f32::from(length.to_pixels(rem_size)) * scale_factor
}

impl ToTaffy<taffy::style::Style> for Style {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> taffy::style::Style {
        taffy::style::Style {
            display: self.display.into(),
            overflow: self.overflow.into(),
            scrollbar_width: self.scrollbar_width.to_taffy(rem_size, scale_factor),
            position: self.position.into(),
            inset: self.inset.to_taffy(rem_size, scale_factor),
            size: self.size.to_taffy(rem_size, scale_factor),
            min_size: self.min_size.to_taffy(rem_size, scale_factor),
            max_size: self.max_size.to_taffy(rem_size, scale_factor),
            aspect_ratio: self.aspect_ratio,
            margin: self.margin.to_taffy(rem_size, scale_factor),
            padding: self.padding.to_taffy(rem_size, scale_factor),
            border: self.border_widths.to_taffy(rem_size, scale_factor),
            align_items: self.align_items.map(Into::into),
            align_self: self.align_self.map(Into::into),
            align_content: self.align_content.map(Into::into),
            justify_content: self.justify_content.map(Into::into),
            gap: self.gap.to_taffy(rem_size, scale_factor),
            flex_direction: self.flex_direction.into(),
            flex_wrap: self.flex_wrap.into(),
            flex_basis: self.flex_basis.to_taffy(rem_size, scale_factor),
            flex_grow: self.flex_grow,
            flex_shrink: self.flex_shrink,
            grid_template_rows: to_grid_repeat(&self.grid_rows),
            grid_template_columns: to_grid_repeat(&self.grid_cols),
            ..Default::default()
        }
    }
}

impl ToTaffy<f32> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> f32 {
        absolute_px(self, rem_size, scale_factor)
    }
}

impl ToTaffy<LengthPercentage> for AbsoluteLength {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> LengthPercentage {
        LengthPercentage::length(absolute_px(self, rem_size, scale_factor))
    }
}

macro_rules! impl_length_to_taffy {
    (definite $($out:ident),+ $(,)?) => {$(
        impl ToTaffy<$out> for DefiniteLength {
            fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> $out {
                match self {
                    DefiniteLength::Absolute(length) => $out::length(absolute_px(length, rem_size, scale_factor)),
                    DefiniteLength::Fraction(fraction) => $out::percent(*fraction),
                }
            }
        }
    )+};
    (auto $($out:ident),+ $(,)?) => {$(
        impl ToTaffy<$out> for Length {
            fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> $out {
                match self {
                    Length::Definite(length) => length.to_taffy(rem_size, scale_factor),
                    Length::Auto => $out::auto(),
                }
            }
        }
    )+};
}

impl_length_to_taffy!(definite LengthPercentage, LengthPercentageAuto, Dimension);
impl_length_to_taffy!(auto LengthPercentageAuto, Dimension);

impl<T: ToTaffy<U> + Clone + Debug + Default + PartialEq, U> ToTaffy<TaffySize<U>> for Size<T> {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> TaffySize<U> {
        TaffySize {
            width: self.width.to_taffy(rem_size, scale_factor),
            height: self.height.to_taffy(rem_size, scale_factor),
        }
    }
}

impl<T: ToTaffy<U> + Clone + Debug + Default + PartialEq, U> ToTaffy<TaffyRect<U>> for Edges<T> {
    fn to_taffy(&self, rem_size: Pixels, scale_factor: f32) -> TaffyRect<U> {
        TaffyRect {
            top: self.top.to_taffy(rem_size, scale_factor),
            right: self.right.to_taffy(rem_size, scale_factor),
            bottom: self.bottom.to_taffy(rem_size, scale_factor),
            left: self.left.to_taffy(rem_size, scale_factor),
        }
    }
}

macro_rules! impl_taffy_pair_from {
    ($( $local:ident <=> $taffy:ident { $a:ident, $b:ident } )*) => {$(
        impl<T: Into<U>, U: Clone + Debug + Default + PartialEq> From<$taffy<T>> for $local<U> {
            fn from(v: $taffy<T>) -> Self { Self { $a: v.$a.into(), $b: v.$b.into() } }
        }
        impl<T: Into<U> + Clone + Debug + Default + PartialEq, U> From<$local<T>> for $taffy<U> {
            fn from(v: $local<T>) -> Self { Self { $a: v.$a.into(), $b: v.$b.into() } }
        }
    )*};
}

impl_taffy_pair_from! {
    Point <=> TaffyPoint { x, y }
    Size <=> TaffySize { width, height }
}

/// The space available to lay an element out in (GPUI's `AvailableSpace`).
#[derive(Copy, Clone, Default, Debug, Eq, PartialEq)]
pub enum AvailableSpace {
    /// This many pixels.
    Definite(Pixels),
    /// Indefinite: lay out under a min-content constraint.
    #[default]
    MinContent,
    /// Indefinite: lay out under a max-content constraint.
    MaxContent,
}

impl AvailableSpace {
    /// Min-content on both axes.
    pub const fn min_size() -> Size<Self> {
        Size { width: Self::MinContent, height: Self::MinContent }
    }
}

impl From<AvailableSpace> for taffy::style::AvailableSpace {
    fn from(space: AvailableSpace) -> Self {
        match space {
            AvailableSpace::Definite(Pixels(v)) => Self::Definite(v),
            AvailableSpace::MinContent => Self::MinContent,
            AvailableSpace::MaxContent => Self::MaxContent,
        }
    }
}

impl From<taffy::style::AvailableSpace> for AvailableSpace {
    fn from(space: taffy::style::AvailableSpace) -> Self {
        match space {
            taffy::style::AvailableSpace::Definite(v) => Self::Definite(Pixels(v)),
            taffy::style::AvailableSpace::MinContent => Self::MinContent,
            taffy::style::AvailableSpace::MaxContent => Self::MaxContent,
        }
    }
}

impl From<Pixels> for AvailableSpace {
    fn from(pixels: Pixels) -> Self {
        AvailableSpace::Definite(pixels)
    }
}

impl From<Size<Pixels>> for Size<AvailableSpace> {
    fn from(size: Size<Pixels>) -> Self {
        size.map(AvailableSpace::Definite)
    }
}
