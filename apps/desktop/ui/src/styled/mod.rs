// Adapted from GPUI (Apache-2.0): crates/gpui/src/styled.rs, crates/gpui_macros/src/styles.rs
//! `Styled`: GPUI's fluent, Tailwind-like style methods, each writing into the element's
//! [`StyleRefinement`]. `FluentBuilder` (`map`, `when`, …) is in `fluent.rs`.

mod fluent;
mod macros;

pub use fluent::*;

use macros::{
    border_scales, delegate_setters, fixed_setters, length_scales, rounded_scales, spacing_and_size_methods,
    text_fixed_setters, value_setters,
};

use crate::{
    AbsoluteLength, AlignContent, AlignItems, BorderStyle, BoxShadow, CursorStyle, DefiniteLength, Display,
    Fill, FlexDirection, FlexWrap, Font, FontStyle, FontWeight, Hsla, JustifyContent, Length, Overflow,
    Position, SharedString, StrikethroughStyle, StyleRefinement, TextAlign, TextOverflow,
    TextStyleRefinement, UnderlineStyle, Visibility, WhiteSpace, auto, hsla, point, px, relative, rems,
};

const ELLIPSIS: SharedString = SharedString::new_static("…");

macro_rules! style_field_setters {
    (style $( $doc:literal $name:ident($arg:ident: $ty:ty) => $field:ident = $val:expr; )*) => {$(
        #[doc = concat!("Sets ", $doc, ".")]
        fn $name(mut self, $arg: $ty) -> Self {
            self.style().$field = Some($val);
            self
        }
    )*};
    (text $( $doc:literal $name:ident($arg:ident: $ty:ty) => $field:ident = $val:expr; )*) => {$(
        #[doc = concat!("Sets ", $doc, ".")]
        fn $name(mut self, $arg: $ty) -> Self {
            self.text_style().get_or_insert_with(Default::default).$field = Some($val);
            self
        }
    )*};
}

macro_rules! underline_thickness_setters {
    ($( $name:ident = $px:expr ),* $(,)?) => {$(
        #[doc = concat!("A ", stringify!($px), " px underline.")]
        fn $name(mut self) -> Self {
            underline_of(&mut self).thickness = px($px);
            self
        }
    )*};
}

macro_rules! flex_shorthands {
    ($( $(#[$doc:meta])* $name:ident = ($grow:expr, $shrink:expr, $basis:expr); )*) => {$(
        $(#[$doc])*
        fn $name(mut self) -> Self {
            let style = self.style();
            style.flex_grow = Some($grow);
            style.flex_shrink = Some($shrink);
            style.flex_basis = Some($basis);
            self
        }
    )*};
}

/// An element whose style can be set with GPUI's utility methods.
pub trait Styled: Sized {
    /// The element's style refinement, which every method writes into.
    fn style(&mut self) -> &mut StyleRefinement;

    spacing_and_size_methods!();

    fixed_setters! {
        [visibility] { visible = Visibility::Visible, invisible = Visibility::Hidden }
        [position] { relative = Position::Relative, absolute = Position::Absolute }
        [overflow.x, overflow.y] { overflow_hidden = Overflow::Hidden }
        [overflow.x] { overflow_x_hidden = Overflow::Hidden }
        [overflow.y] { overflow_y_hidden = Overflow::Hidden }
        [border_style] { border_dashed = BorderStyle::Dashed }
        [box_shadow] { shadow_none = Vec::new() }
        [display] { block = Display::Block, flex = Display::Flex, grid = Display::Grid, hidden = Display::None }
        [flex_direction] {
            flex_col = FlexDirection::Column,
            flex_col_reverse = FlexDirection::ColumnReverse,
            flex_row = FlexDirection::Row,
            flex_row_reverse = FlexDirection::RowReverse,
        }
        [flex_grow] { flex_grow = 1_f32 }
        [flex_shrink] { flex_shrink = 1_f32, flex_shrink_0 = 0_f32 }
        [flex_wrap] { flex_wrap = FlexWrap::Wrap, flex_wrap_reverse = FlexWrap::WrapReverse, flex_nowrap = FlexWrap::NoWrap }
        [align_items] {
            items_start = AlignItems::FlexStart,
            items_end = AlignItems::FlexEnd,
            items_center = AlignItems::Center,
            items_baseline = AlignItems::Baseline,
        }
        [justify_content] {
            justify_start = JustifyContent::Start,
            justify_end = JustifyContent::End,
            justify_center = JustifyContent::Center,
            justify_between = JustifyContent::SpaceBetween,
            justify_around = JustifyContent::SpaceAround,
        }
        [align_content] {
            content_center = AlignContent::Center,
            content_start = AlignContent::FlexStart,
            content_end = AlignContent::FlexEnd,
            content_between = AlignContent::SpaceBetween,
            content_around = AlignContent::SpaceAround,
            content_evenly = AlignContent::SpaceEvenly,
            content_stretch = AlignContent::Stretch,
        }
    }

    flex_shorthands! {
        /// Grows and shrinks as needed, ignoring its initial size (`flex: 1 1 0%`).
        flex_1 = (1., 1., relative(0.).into());
        /// Grows and shrinks from its initial size (`flex: 1 1 auto`).
        flex_auto = (1., 1., Length::Auto);
        /// Shrinks but does not grow (`flex: 0 1 auto`).
        flex_initial = (0., 1., Length::Auto);
        /// Neither grows nor shrinks (`flex: none`, i.e. `0 0 auto`).
        flex_none = (0., 0., Length::Auto);
    }

    delegate_setters! {
        cursor {
            cursor_default = CursorStyle::Arrow,
            cursor_pointer = CursorStyle::PointingHand,
            cursor_text = CursorStyle::IBeam,
            cursor_move = CursorStyle::ClosedHand,
            cursor_not_allowed = CursorStyle::OperationNotAllowed,
            cursor_context_menu = CursorStyle::ContextualMenu,
            cursor_crosshair = CursorStyle::Crosshair,
            cursor_vertical_text = CursorStyle::IBeamCursorForVerticalLayout,
            cursor_alias = CursorStyle::DragLink,
            cursor_copy = CursorStyle::DragCopy,
            cursor_no_drop = CursorStyle::OperationNotAllowed,
            cursor_grab = CursorStyle::OpenHand,
            cursor_grabbing = CursorStyle::ClosedHand,
            cursor_ew_resize = CursorStyle::ResizeLeftRight,
            cursor_ns_resize = CursorStyle::ResizeUpDown,
            cursor_nesw_resize = CursorStyle::ResizeUpRightDownLeft,
            cursor_nwse_resize = CursorStyle::ResizeUpLeftDownRight,
            cursor_col_resize = CursorStyle::ResizeColumn,
            cursor_row_resize = CursorStyle::ResizeRow,
            cursor_n_resize = CursorStyle::ResizeUp,
            cursor_e_resize = CursorStyle::ResizeRight,
            cursor_s_resize = CursorStyle::ResizeDown,
            cursor_w_resize = CursorStyle::ResizeLeft,
        }
        shadow {
            shadow_2xs = vec![shadow_layer(0.05, 1., 0., 0.)],
            shadow_xs = vec![shadow_layer(0.05, 1., 2., 0.)],
            shadow_sm = vec![shadow_layer(0.1, 1., 3., 0.), shadow_layer(0.1, 1., 2., -1.)],
            shadow_md = vec![shadow_layer(0.1, 4., 6., -1.), shadow_layer(0.1, 2., 4., -2.)],
            shadow_lg = vec![shadow_layer(0.1, 10., 15., -3.), shadow_layer(0.1, 4., 6., -4.)],
            shadow_xl = vec![shadow_layer(0.1, 20., 25., -5.), shadow_layer(0.1, 8., 10., -6.)],
            shadow_2xl = vec![shadow_layer(0.25, 25., 50., -12.)],
        }
        text_align {
            text_left = TextAlign::Left,
            text_center = TextAlign::Center,
            text_right = TextAlign::Right,
        }
        text_size {
            text_xs = rems(0.75),
            text_sm = rems(0.875),
            text_base = rems(1.0),
            text_lg = rems(1.125),
            text_xl = rems(1.25),
            text_2xl = rems(1.5),
            text_3xl = rems(1.875),
        }
    }

    text_fixed_setters! {
        whitespace_normal: white_space = WhiteSpace::Normal;
        whitespace_nowrap: white_space = WhiteSpace::Nowrap;
        text_ellipsis: text_overflow = TextOverflow::Truncate(ELLIPSIS);
        italic: font_style = FontStyle::Italic;
        not_italic: font_style = FontStyle::Normal;
        underline: underline = UnderlineStyle { thickness: px(1.), ..Default::default() };
        line_through: strikethrough = StrikethroughStyle { thickness: px(1.), ..Default::default() };
    }

    underline_thickness_setters!(
        text_decoration_0 = 0.,
        text_decoration_1 = 1.,
        text_decoration_2 = 2.,
        text_decoration_4 = 4.,
        text_decoration_8 = 8.,
    );

    style_field_setters! { style
        "the cursor shown over this element" cursor(cursor: CursorStyle) => mouse_cursor = cursor;
        "the box shadow layers" shadow(shadows: Vec<BoxShadow>) => box_shadow = shadows;
        "the initial main-axis size" flex_basis(basis: impl Into<Length>) => flex_basis = basis.into();
        "the opacity of this element and its children" opacity(opacity: f32) => opacity = opacity;
        "the number of grid columns" grid_cols(cols: u16) => grid_cols = cols;
        "the number of grid rows" grid_rows(rows: u16) => grid_rows = rows;
    }

    style_field_setters! { text
        "how overflowing text is truncated" text_overflow(overflow: TextOverflow) => text_overflow = overflow;
        "the text alignment" text_align(align: TextAlign) => text_align = align;
        "the text color (cascades to children)" text_color(color: impl Into<Hsla>) => color = color.into();
        "the font weight (cascades to children)" font_weight(weight: FontWeight) => font_weight = weight;
        "the text background color (cascades to children)" text_bg(bg: impl Into<Hsla>) => background_color = bg.into();
        "the font size (cascades to children)" text_size(size: impl Into<AbsoluteLength>) => font_size = size.into();
        "the font family (cascades to children)" font_family(family_name: impl Into<SharedString>) => font_family = family_name.into();
        "the line height (cascades to children)" line_height(line_height: impl Into<DefiniteLength>) => line_height = line_height.into();
    }

    /// No cursor (GPUI's signature takes, and ignores, a cursor style).
    fn cursor_none(self, _cursor: CursorStyle) -> Self {
        self.cursor(CursorStyle::None)
    }

    /// Sets the border color.
    fn border_color<C: Into<Hsla>>(mut self, border_color: C) -> Self {
        self.style().border_color = Some(border_color.into());
        self
    }

    /// Sets the background fill.
    fn bg<F: Into<Fill>>(mut self, fill: F) -> Self {
        self.style().background = Some(fill.into());
        self
    }

    /// One line of text, clipped, truncated with an ellipsis.
    fn truncate(self) -> Self {
        self.overflow_hidden().whitespace_nowrap().text_ellipsis()
    }

    /// Shows at most `lines` lines of text, then truncates (and clips overflow).
    fn line_clamp(mut self, lines: usize) -> Self {
        self.text_style().get_or_insert_with(Default::default).line_clamp = Some(lines);
        self.overflow_hidden()
    }

    /// Lines of content in their default position (unsets `align_content`).
    fn content_normal(mut self) -> Self {
        self.style().align_content = None;
        self
    }

    /// The text style this element sets for its children (created on first write).
    fn text_style(&mut self) -> &mut Option<TextStyleRefinement> {
        &mut self.style().text
    }

    /// Removes the underline (cascades to children).
    fn text_decoration_none(mut self) -> Self {
        self.text_style().get_or_insert_with(Default::default).underline = None;
        self
    }

    /// Sets the underline color.
    fn text_decoration_color(mut self, color: impl Into<Hsla>) -> Self {
        underline_of(&mut self).color = Some(color.into());
        self
    }

    /// A straight underline.
    fn text_decoration_solid(mut self) -> Self {
        underline_of(&mut self).wavy = false;
        self
    }

    /// A wavy underline.
    fn text_decoration_wavy(mut self) -> Self {
        underline_of(&mut self).wavy = true;
        self
    }

    /// Sets the whole font: family, features, weight, style and fallbacks (cascades to children).
    fn font(mut self, font: Font) -> Self {
        let Font { family, features, fallbacks, weight, style } = font;
        let ts = self.text_style().get_or_insert_with(Default::default);
        ts.font_family = Some(family);
        ts.font_features = Some(features);
        ts.font_weight = Some(weight);
        ts.font_style = Some(style);
        ts.font_fallbacks = fallbacks;
        self
    }
}

fn underline_of<S: Styled>(styled: &mut S) -> &mut UnderlineStyle {
    styled.text_style().get_or_insert_with(Default::default).underline.get_or_insert_with(Default::default)
}

fn shadow_layer(alpha: f32, y: f32, blur: f32, spread: f32) -> BoxShadow {
    BoxShadow {
        color: hsla(0., 0., 0., alpha),
        offset: point(px(0.), px(y)),
        blur_radius: px(blur),
        spread_radius: px(spread),
    }
}

impl Styled for StyleRefinement {
    fn style(&mut self) -> &mut StyleRefinement {
        self
    }
}
