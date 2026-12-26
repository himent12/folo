//! Compact, `Copy`, zero-allocation layout style for [`super::LayoutTree`].
//!
//! Implements Taffy 0.9's style traits directly without storing unused CSS Grid `Vec`/`String`
//! allocations from `taffy::Style`. Owner tag: `"window"`.

use std::{hash::Hasher, marker::PhantomData};

use taffy::{
    AlignContent, AlignItems, AlignSelf, BlockContainerStyle, BlockItemStyle, BoxGenerationMode,
    CompactLength, CoreStyle, Dimension, Display, FlexDirection, FlexWrap, FlexboxContainerStyle,
    FlexboxItemStyle, GenericGridTemplateComponent, GenericRepetition, GridContainerStyle, GridItemStyle,
    JustifyContent, LengthPercentage, LengthPercentageAuto, Overflow, Point, Position, Rect, RepetitionCount,
    Size, TemplateLineNames, TrackSizingFunction,
    prelude::{TaffyAuto, TaffyZero},
    style_helpers::{fr, length, minmax},
};

use crate::{Pixels, Style as UiStyle, ToTaffy, text::fx_hash::FxHasher};

/// Compact layout style matching [`crate::Style::to_taffy`] with zero heap allocations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LayoutStyle {
    pub(crate) display: Display,
    pub(crate) overflow: Point<Overflow>,
    pub(crate) scrollbar_width: f32,
    pub(crate) position: Position,
    pub(crate) inset: Rect<LengthPercentageAuto>,
    pub(crate) size: Size<Dimension>,
    pub(crate) min_size: Size<Dimension>,
    pub(crate) max_size: Size<Dimension>,
    pub(crate) aspect_ratio: Option<f32>,
    pub(crate) margin: Rect<LengthPercentageAuto>,
    pub(crate) padding: Rect<LengthPercentage>,
    pub(crate) border: Rect<LengthPercentage>,
    pub(crate) align_items: Option<AlignItems>,
    pub(crate) align_self: Option<AlignSelf>,
    pub(crate) align_content: Option<AlignContent>,
    pub(crate) justify_content: Option<JustifyContent>,
    pub(crate) gap: Size<LengthPercentage>,
    pub(crate) flex_direction: FlexDirection,
    pub(crate) flex_wrap: FlexWrap,
    pub(crate) flex_basis: Dimension,
    pub(crate) flex_grow: f32,
    pub(crate) flex_shrink: f32,
    pub(crate) grid_rows: Option<u16>,
    pub(crate) grid_cols: Option<u16>,
}

impl LayoutStyle {
    /// Matches `crate::Style::default().to_taffy(rem, scale)` for any finite `rem` and `scale`.
    pub(crate) const DEFAULT: Self = Self {
        display: Display::Block,
        overflow: Point { x: Overflow::Visible, y: Overflow::Visible },
        scrollbar_width: 0.0,
        position: Position::Relative,
        inset: Rect {
            left: LengthPercentageAuto::AUTO,
            right: LengthPercentageAuto::AUTO,
            top: LengthPercentageAuto::AUTO,
            bottom: LengthPercentageAuto::AUTO,
        },
        size: Size { width: Dimension::AUTO, height: Dimension::AUTO },
        min_size: Size { width: Dimension::AUTO, height: Dimension::AUTO },
        max_size: Size { width: Dimension::AUTO, height: Dimension::AUTO },
        aspect_ratio: None,
        margin: Rect {
            left: LengthPercentageAuto::ZERO,
            right: LengthPercentageAuto::ZERO,
            top: LengthPercentageAuto::ZERO,
            bottom: LengthPercentageAuto::ZERO,
        },
        padding: Rect {
            left: LengthPercentage::ZERO,
            right: LengthPercentage::ZERO,
            top: LengthPercentage::ZERO,
            bottom: LengthPercentage::ZERO,
        },
        border: Rect {
            left: LengthPercentage::ZERO,
            right: LengthPercentage::ZERO,
            top: LengthPercentage::ZERO,
            bottom: LengthPercentage::ZERO,
        },
        align_items: None,
        align_self: None,
        align_content: None,
        justify_content: None,
        gap: Size { width: LengthPercentage::ZERO, height: LengthPercentage::ZERO },
        flex_direction: FlexDirection::Row,
        flex_wrap: FlexWrap::NoWrap,
        flex_basis: Dimension::AUTO,
        flex_grow: 0.0,
        flex_shrink: 1.0,
        grid_rows: None,
        grid_cols: None,
    };

    /// Converts a UI [`UiStyle`] into a device-pixel [`LayoutStyle`] without heap allocations.
    #[inline]
    pub(crate) fn from_ui(style: &UiStyle, rem_size: Pixels, scale_factor: f32) -> Self {
        Self {
            display: style.display.into(),
            overflow: style.overflow.into(),
            scrollbar_width: style.scrollbar_width.to_taffy(rem_size, scale_factor),
            position: style.position.into(),
            inset: style.inset.to_taffy(rem_size, scale_factor),
            size: style.size.to_taffy(rem_size, scale_factor),
            min_size: style.min_size.to_taffy(rem_size, scale_factor),
            max_size: style.max_size.to_taffy(rem_size, scale_factor),
            aspect_ratio: style.aspect_ratio,
            margin: style.margin.to_taffy(rem_size, scale_factor),
            padding: style.padding.to_taffy(rem_size, scale_factor),
            border: style.border_widths.to_taffy(rem_size, scale_factor),
            align_items: style.align_items.map(Into::into),
            align_self: style.align_self.map(Into::into),
            align_content: style.align_content.map(Into::into),
            justify_content: style.justify_content.map(Into::into),
            gap: style.gap.to_taffy(rem_size, scale_factor),
            flex_direction: style.flex_direction.into(),
            flex_wrap: style.flex_wrap.into(),
            flex_basis: style.flex_basis.to_taffy(rem_size, scale_factor),
            flex_grow: style.flex_grow,
            flex_shrink: style.flex_shrink,
            grid_rows: style.grid_rows,
            grid_cols: style.grid_cols,
        }
    }

    /// Hashes every layout-relevant field into `h`.
    pub(crate) fn hash_into(&self, h: &mut FxHasher) {
        let mut raw = |v: CompactLength| {
            h.write_u64(((v.value().to_bits() as u64) << 32) | (v.tag() as u32 as u64));
        };
        for v in [
            self.size.width,
            self.size.height,
            self.min_size.width,
            self.min_size.height,
            self.max_size.width,
            self.max_size.height,
            self.flex_basis,
        ] {
            raw(v.into_raw());
        }
        for r in [self.inset, self.margin] {
            [r.left, r.right, r.top, r.bottom].into_iter().for_each(|v| raw(v.into_raw()));
        }
        for r in [self.padding, self.border] {
            [r.left, r.right, r.top, r.bottom].into_iter().for_each(|v| raw(v.into_raw()));
        }
        [self.gap.width, self.gap.height].into_iter().for_each(|v| raw(v.into_raw()));
        let opt_u8 = |o: Option<AlignItems>| o.map_or(255, |v| v as u8);
        let opt_c = |o: Option<AlignContent>| o.map_or(255, |v| v as u8);
        h.write_u64(u64::from_le_bytes([
            self.display as u8,
            self.position as u8,
            self.overflow.x as u8,
            self.overflow.y as u8,
            self.flex_direction as u8,
            self.flex_wrap as u8,
            opt_u8(self.align_items),
            opt_u8(self.align_self),
        ]));
        h.write_u16(u16::from_le_bytes([opt_c(self.align_content), opt_c(self.justify_content)]));
        h.write_u64(((self.flex_grow.to_bits() as u64) << 32) | (self.flex_shrink.to_bits() as u64));
        h.write_u64(
            ((self.scrollbar_width.to_bits() as u64) << 32)
                | (self.aspect_ratio.map_or(u32::MAX, f32::to_bits) as u64),
        );
        h.write_u64(
            ((self.grid_rows.map_or(u32::MAX, u32::from) as u64) << 32)
                | (self.grid_cols.map_or(u32::MAX, u32::from) as u64),
        );
    }

    /// Precomputed style hash for [`Self::DEFAULT`].
    #[inline]
    pub(crate) fn default_style_hash() -> u64 {
        static HASH: std::sync::LazyLock<u64> = std::sync::LazyLock::new(|| {
            let mut h = FxHasher::default();
            LayoutStyle::DEFAULT.hash_into(&mut h);
            h.finish()
        });
        *HASH
    }

    /// Precomputed [`FxHasher`] seeded with [`Self::DEFAULT`], matching `DEFAULT.hash_into(&mut h)`.
    #[inline]
    pub(crate) fn default_hasher() -> FxHasher {
        FxHasher::from_hash(Self::default_style_hash())
    }
}

impl Default for LayoutStyle {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Empty nested line-name iterator for zero-allocation CSS Grid repetition.
#[derive(Clone, Copy, Default)]
pub(crate) struct EmptyLineNames<'a>(PhantomData<&'a String>);

impl<'a> Iterator for EmptyLineNames<'a> {
    type Item = std::iter::Empty<&'a String>;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        None
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(0))
    }
}

impl ExactSizeIterator for EmptyLineNames<'_> {
    #[inline]
    fn len(&self) -> usize {
        0
    }
}

impl<'a> TemplateLineNames<'a, String> for EmptyLineNames<'a> {
    type LineNameSet<'b>
        = std::iter::Empty<&'b String>
    where
        Self: 'b;
}

/// Zero-allocation representation of `repeat(count, minmax(0px, 1fr))`.
#[derive(Clone, Copy)]
pub(crate) struct UniformRepeat(u16);

impl GenericRepetition for UniformRepeat {
    type CustomIdent = String;
    type RepetitionTrackList<'a>
        = std::iter::Once<TrackSizingFunction>
    where
        Self: 'a;
    type TemplateLineNames<'a>
        = EmptyLineNames<'a>
    where
        Self: 'a;

    #[inline(always)]
    fn count(&self) -> RepetitionCount {
        RepetitionCount::Count(self.0)
    }

    #[inline(always)]
    fn tracks(&self) -> Self::RepetitionTrackList<'_> {
        std::iter::once(minmax(length(0.0_f32), fr(1.0_f32)))
    }

    #[inline(always)]
    fn lines_names(&self) -> Self::TemplateLineNames<'_> {
        EmptyLineNames(PhantomData)
    }
}

impl CoreStyle for LayoutStyle {
    type CustomIdent = String;

    #[inline(always)]
    fn box_generation_mode(&self) -> BoxGenerationMode {
        match self.display {
            Display::None => BoxGenerationMode::None,
            _ => BoxGenerationMode::Normal,
        }
    }
    #[inline(always)]
    fn is_block(&self) -> bool {
        matches!(self.display, Display::Block)
    }
    #[inline(always)]
    fn overflow(&self) -> Point<Overflow> {
        self.overflow
    }
    #[inline(always)]
    fn scrollbar_width(&self) -> f32 {
        self.scrollbar_width
    }
    #[inline(always)]
    fn position(&self) -> Position {
        self.position
    }
    #[inline(always)]
    fn inset(&self) -> Rect<LengthPercentageAuto> {
        self.inset
    }
    #[inline(always)]
    fn size(&self) -> Size<Dimension> {
        self.size
    }
    #[inline(always)]
    fn min_size(&self) -> Size<Dimension> {
        self.min_size
    }
    #[inline(always)]
    fn max_size(&self) -> Size<Dimension> {
        self.max_size
    }
    #[inline(always)]
    fn aspect_ratio(&self) -> Option<f32> {
        self.aspect_ratio
    }
    #[inline(always)]
    fn margin(&self) -> Rect<LengthPercentageAuto> {
        self.margin
    }
    #[inline(always)]
    fn padding(&self) -> Rect<LengthPercentage> {
        self.padding
    }
    #[inline(always)]
    fn border(&self) -> Rect<LengthPercentage> {
        self.border
    }
}

impl BlockContainerStyle for LayoutStyle {}
impl BlockItemStyle for LayoutStyle {}

impl FlexboxContainerStyle for LayoutStyle {
    #[inline(always)]
    fn flex_direction(&self) -> FlexDirection {
        self.flex_direction
    }
    #[inline(always)]
    fn flex_wrap(&self) -> FlexWrap {
        self.flex_wrap
    }
    #[inline(always)]
    fn gap(&self) -> Size<LengthPercentage> {
        self.gap
    }
    #[inline(always)]
    fn align_content(&self) -> Option<AlignContent> {
        self.align_content
    }
    #[inline(always)]
    fn align_items(&self) -> Option<AlignItems> {
        self.align_items
    }
    #[inline(always)]
    fn justify_content(&self) -> Option<JustifyContent> {
        self.justify_content
    }
}

impl FlexboxItemStyle for LayoutStyle {
    #[inline(always)]
    fn flex_basis(&self) -> Dimension {
        self.flex_basis
    }
    #[inline(always)]
    fn flex_grow(&self) -> f32 {
        self.flex_grow
    }
    #[inline(always)]
    fn flex_shrink(&self) -> f32 {
        self.flex_shrink
    }
    #[inline(always)]
    fn align_self(&self) -> Option<AlignSelf> {
        self.align_self
    }
}

impl GridContainerStyle for LayoutStyle {
    type Repetition<'a>
        = UniformRepeat
    where
        Self: 'a;
    type TemplateTrackList<'a>
        = std::option::IntoIter<GenericGridTemplateComponent<String, UniformRepeat>>
    where
        Self: 'a;
    type AutoTrackList<'a>
        = std::iter::Empty<TrackSizingFunction>
    where
        Self: 'a;
    type TemplateLineNames<'a>
        = EmptyLineNames<'a>
    where
        Self: 'a;
    type GridTemplateAreas<'a>
        = std::iter::Empty<taffy::GridTemplateArea<String>>
    where
        Self: 'a;

    #[inline(always)]
    fn grid_template_rows(&self) -> Option<Self::TemplateTrackList<'_>> {
        Some(self.grid_rows.map(|c| GenericGridTemplateComponent::Repeat(UniformRepeat(c))).into_iter())
    }
    #[inline(always)]
    fn grid_template_columns(&self) -> Option<Self::TemplateTrackList<'_>> {
        Some(self.grid_cols.map(|c| GenericGridTemplateComponent::Repeat(UniformRepeat(c))).into_iter())
    }
    #[inline(always)]
    fn grid_auto_rows(&self) -> Self::AutoTrackList<'_> {
        std::iter::empty()
    }
    #[inline(always)]
    fn grid_auto_columns(&self) -> Self::AutoTrackList<'_> {
        std::iter::empty()
    }
    #[inline(always)]
    fn grid_template_areas(&self) -> Option<Self::GridTemplateAreas<'_>> {
        Some(std::iter::empty())
    }
    #[inline(always)]
    fn grid_template_column_names(&self) -> Option<Self::TemplateLineNames<'_>> {
        Some(EmptyLineNames(PhantomData))
    }
    #[inline(always)]
    fn grid_template_row_names(&self) -> Option<Self::TemplateLineNames<'_>> {
        Some(EmptyLineNames(PhantomData))
    }
    #[inline(always)]
    fn gap(&self) -> Size<LengthPercentage> {
        self.gap
    }
    #[inline(always)]
    fn align_content(&self) -> Option<AlignContent> {
        self.align_content
    }
    #[inline(always)]
    fn justify_content(&self) -> Option<JustifyContent> {
        self.justify_content
    }
    #[inline(always)]
    fn align_items(&self) -> Option<AlignItems> {
        self.align_items
    }
}

impl GridItemStyle for LayoutStyle {
    #[inline(always)]
    fn align_self(&self) -> Option<AlignSelf> {
        self.align_self
    }
}
