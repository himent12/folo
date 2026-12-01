// Adapted from GPUI (Apache-2.0): crates/gpui/src/style.rs
//! The layout enums (copies of taffy's, as GPUI keeps them) and their conversions to taffy.

/// How children are aligned on the cross axis (flex) or block axis (grid).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AlignItems {
    /// Packed toward the start of the axis.
    Start,
    /// Packed toward the end of the axis.
    End,
    /// Packed toward the flex-relative start of the axis.
    FlexStart,
    /// Packed toward the flex-relative end of the axis.
    FlexEnd,
    /// Centered on the cross axis.
    Center,
    /// Aligned on their baselines.
    Baseline,
    /// Stretched to fill the container.
    Stretch,
}

/// How a grid item is aligned on the inline axis.
pub type JustifyItems = AlignItems;
/// How this element is aligned on its parent's cross axis (overrides the parent's `AlignItems`).
pub type AlignSelf = AlignItems;
/// How this grid item is aligned on the inline axis.
pub type JustifySelf = AlignItems;

/// How space is distributed between and around lines of content (cross axis in flex).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum AlignContent {
    /// Packed toward the start of the axis.
    Start,
    /// Packed toward the end of the axis.
    End,
    /// Packed toward the flex-relative start of the axis.
    FlexStart,
    /// Packed toward the flex-relative end of the axis.
    FlexEnd,
    /// Centered.
    Center,
    /// Stretched to fill the container.
    Stretch,
    /// Flush with the edges, the free space shared between items.
    SpaceBetween,
    /// Equal space between items and at the edges.
    SpaceEvenly,
    /// Half the space between items at the edges.
    SpaceAround,
}

/// How space is distributed between and around items on the main axis (flex).
pub type JustifyContent = AlignContent;

/// The layout algorithm used for an element's children.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum Display {
    /// Block layout.
    Block,
    /// Flexbox layout.
    #[default]
    Flex,
    /// CSS grid layout.
    Grid,
    /// Not laid out (and not drawn).
    None,
}

/// Whether flex items stay on one line or wrap.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum FlexWrap {
    /// One line.
    #[default]
    NoWrap,
    /// Wrap in the flex direction.
    Wrap,
    /// Wrap in the opposite direction.
    WrapReverse,
}

/// The direction of the main axis.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum FlexDirection {
    /// Left to right.
    #[default]
    Row,
    /// Top to bottom.
    Column,
    /// Right to left.
    RowReverse,
    /// Bottom to top.
    ColumnReverse,
}

/// How children that overflow their container affect layout (and whether they are clipped).
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum Overflow {
    /// Content-based automatic minimum size; overflow contributes to the parent's scroll region.
    #[default]
    Visible,
    /// Content-based automatic minimum size; overflow does not contribute to the parent's scroll region.
    Clip,
    /// Automatic minimum size of zero; overflow does not contribute to the parent's scroll region.
    Hidden,
    /// Like `Hidden`, with space reserved for a scrollbar (`scrollbar_width`).
    Scroll,
}

/// What an element's `inset` is relative to (`Relative` is the default, unlike CSS).
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum Position {
    /// Relative to where the layout puts the element; does not move other elements.
    #[default]
    Relative,
    /// Relative to the closest positioned ancestor; takes no space in the layout.
    Absolute,
}

macro_rules! impl_to_taffy_enum {
    ($( $name:ident { $($variant:ident),+ $(,)? } )*) => {$(
        impl From<$name> for taffy::style::$name {
            fn from(value: $name) -> Self {
                match value {
                    $( $name::$variant => Self::$variant, )+
                }
            }
        }
    )*};
}

impl_to_taffy_enum! {
    AlignItems { Start, End, FlexStart, FlexEnd, Center, Baseline, Stretch }
    AlignContent { Start, End, FlexStart, FlexEnd, Center, Stretch, SpaceBetween, SpaceEvenly, SpaceAround }
    Display { Block, Flex, Grid, None }
    FlexWrap { NoWrap, Wrap, WrapReverse }
    FlexDirection { Row, Column, RowReverse, ColumnReverse }
    Overflow { Visible, Clip, Hidden, Scroll }
    Position { Relative, Absolute }
}
