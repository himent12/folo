// Adapted from GPUI (Apache-2.0): crates/gpui_macros/src/styles.rs
//! The method generators behind `Styled` (GPUI generates the same methods with proc macros).

/// Setters taking a value: `name(length)`, setting every listed field.
macro_rules! value_setters {
    ($( $doc:literal $name:ident: $ty:ident => [$($($field:ident).+),+]; )*) => {$(
        #[doc = concat!("Sets ", $doc, ".")]
        fn $name(mut self, length: impl Clone + Into<$ty>) -> Self {
            let style = self.style();
            $( style.$($field).+ = Some(length.clone().into()); )+
            self
        }
    )*};
}

/// Setters with fixed values, grouped by the fields they set.
macro_rules! fixed_setters {
    ($( $fields:tt { $($name:ident = $value:expr),* $(,)? } )*) => {
        $( $( fixed_setters!(@one $fields $name = $value); )* )*
    };
    (@one [$($($field:ident).+),+] $name:ident = $value:expr) => {
        #[doc = concat!("Sets `", stringify!($($($field).+),+), "` to `", stringify!($value), "`.")]
        fn $name(mut self) -> Self {
            let style = self.style();
            $( style.$($field).+ = Some(($value).into()); )+
            self
        }
    };
}

/// Zero-arg setters that delegate to another `Styled` method with a fixed expression.
macro_rules! delegate_setters {
    ($( $target:ident { $( $name:ident = $val:expr ),* $(,)? } )*) => {$( $(
        #[doc = concat!("Calls `", stringify!($target), "(", stringify!($val), ")`.")]
        fn $name(self) -> Self { self.$target($val) }
    )* )*};
}

/// Setters writing a fixed value into a `TextStyleRefinement` field.
macro_rules! text_fixed_setters {
    ($( $name:ident : $field:ident = $val:expr; )*) => {$(
        #[doc = concat!("Sets text `", stringify!($field), "` to `", stringify!($val), "`.")]
        fn $name(mut self) -> Self {
            self.text_style().get_or_insert_with(Default::default).$field = Some($val);
            self
        }
    )*};
}

/// Length scale (`_0`, `_px`, `_full`, and optionally `_auto`) for one or more fields.
macro_rules! length_scales {
    (auto $( $fields:tt => ($n0:ident, $npx:ident, $nfull:ident, $nauto:ident); )*) => {
        fixed_setters! {
            $( $fields { $n0 = px(0.), $npx = px(1.), $nfull = relative(1.), $nauto = auto() } )*
        }
    };
    (definite $( $fields:tt => ($n0:ident, $npx:ident, $nfull:ident); )*) => {
        fixed_setters! {
            $( $fields { $n0 = px(0.), $npx = px(1.), $nfull = relative(1.) } )*
        }
    };
}

/// Corner radius scale (`_none`, `_xs`, `_sm`, `_md`, `_lg`, `_xl`, `_2xl`, `_3xl`, `_full`).
macro_rules! rounded_scales {
    ($( $fields:tt => ($none:ident, $xs:ident, $sm:ident, $md:ident, $lg:ident, $xl:ident, $x2:ident, $x3:ident, $full:ident); )*) => {
        fixed_setters! {
            $( $fields {
                $none = px(0.), $xs = rems(0.125), $sm = rems(0.25), $md = rems(0.375),
                $lg = rems(0.5), $xl = rems(0.75), $x2 = rems(1.), $x3 = rems(1.5), $full = px(9999.),
            } )*
        }
    };
}

/// Border width scale (0..=12, 16, 20, 24, 32 px).
macro_rules! border_scales {
    ($( $fields:tt => ($w0:ident $w1:ident $w2:ident $w3:ident $w4:ident $w5:ident $w6:ident $w7:ident $w8:ident
                       $w9:ident $w10:ident $w11:ident $w12:ident $w16:ident $w20:ident $w24:ident $w32:ident); )*) => {
        fixed_setters! {
            $( $fields {
                $w0 = px(0.), $w1 = px(1.), $w2 = px(2.), $w3 = px(3.), $w4 = px(4.), $w5 = px(5.),
                $w6 = px(6.), $w7 = px(7.), $w8 = px(8.), $w9 = px(9.), $w10 = px(10.), $w11 = px(11.),
                $w12 = px(12.), $w16 = px(16.), $w20 = px(20.), $w24 = px(24.), $w32 = px(32.),
            } )*
        }
    };
}

macro_rules! spacing_and_size_methods {
    () => {
        value_setters! {
            "the width" w: Length => [size.width];
            "the height" h: Length => [size.height];
            "the width and height" size: Length => [size.width, size.height];
            "the minimum width" min_w: Length => [min_size.width];
            "the minimum height" min_h: Length => [min_size.height];
            "the maximum width" max_w: Length => [max_size.width];
            "the maximum height" max_h: Length => [max_size.height];
            "the gap between children on both axes" gap: DefiniteLength => [gap.width, gap.height];
            "the gap between columns" gap_x: DefiniteLength => [gap.width];
            "the gap between rows" gap_y: DefiniteLength => [gap.height];
            "the margin on every side" m: Length => [margin.top, margin.bottom, margin.left, margin.right];
            "the top margin" mt: Length => [margin.top];
            "the bottom margin" mb: Length => [margin.bottom];
            "the top and bottom margins" my: Length => [margin.top, margin.bottom];
            "the left and right margins" mx: Length => [margin.left, margin.right];
            "the left margin" ml: Length => [margin.left];
            "the right margin" mr: Length => [margin.right];
            "the padding on every side" p: DefiniteLength => [padding.top, padding.bottom, padding.left, padding.right];
            "the top padding" pt: DefiniteLength => [padding.top];
            "the bottom padding" pb: DefiniteLength => [padding.bottom];
            "the left and right padding" px: DefiniteLength => [padding.left, padding.right];
            "the top and bottom padding" py: DefiniteLength => [padding.top, padding.bottom];
            "the left padding" pl: DefiniteLength => [padding.left];
            "the right padding" pr: DefiniteLength => [padding.right];
            "the inset on every side" inset: Length => [inset.top, inset.right, inset.bottom, inset.left];
            "the top inset" top: Length => [inset.top];
            "the bottom inset" bottom: Length => [inset.bottom];
            "the left inset" left: Length => [inset.left];
            "the right inset" right: Length => [inset.right];
            "every corner radius" rounded: AbsoluteLength => [corner_radii.top_left, corner_radii.top_right, corner_radii.bottom_right, corner_radii.bottom_left];
            "the top corner radii" rounded_t: AbsoluteLength => [corner_radii.top_left, corner_radii.top_right];
            "the bottom corner radii" rounded_b: AbsoluteLength => [corner_radii.bottom_left, corner_radii.bottom_right];
            "the right corner radii" rounded_r: AbsoluteLength => [corner_radii.top_right, corner_radii.bottom_right];
            "the left corner radii" rounded_l: AbsoluteLength => [corner_radii.top_left, corner_radii.bottom_left];
            "the top-left corner radius" rounded_tl: AbsoluteLength => [corner_radii.top_left];
            "the top-right corner radius" rounded_tr: AbsoluteLength => [corner_radii.top_right];
            "the bottom-left corner radius" rounded_bl: AbsoluteLength => [corner_radii.bottom_left];
            "the bottom-right corner radius" rounded_br: AbsoluteLength => [corner_radii.bottom_right];
            "the border width on every side" border: AbsoluteLength => [border_widths.top, border_widths.right, border_widths.bottom, border_widths.left];
            "the top border width" border_t: AbsoluteLength => [border_widths.top];
            "the bottom border width" border_b: AbsoluteLength => [border_widths.bottom];
            "the right border width" border_r: AbsoluteLength => [border_widths.right];
            "the left border width" border_l: AbsoluteLength => [border_widths.left];
            "the left and right border widths" border_x: AbsoluteLength => [border_widths.left, border_widths.right];
            "the top and bottom border widths" border_y: AbsoluteLength => [border_widths.top, border_widths.bottom];
        }
        length_scales! { auto
            [size.width] => (w_0, w_px, w_full, w_auto);
            [size.height] => (h_0, h_px, h_full, h_auto);
            [size.width, size.height] => (size_0, size_px, size_full, size_auto);
            [min_size.width] => (min_w_0, min_w_px, min_w_full, min_w_auto);
            [min_size.height] => (min_h_0, min_h_px, min_h_full, min_h_auto);
            [max_size.width] => (max_w_0, max_w_px, max_w_full, max_w_auto);
            [max_size.height] => (max_h_0, max_h_px, max_h_full, max_h_auto);
            [margin.top, margin.bottom, margin.left, margin.right] => (m_0, m_px, m_full, m_auto);
            [margin.top] => (mt_0, mt_px, mt_full, mt_auto);
            [margin.bottom] => (mb_0, mb_px, mb_full, mb_auto);
            [margin.top, margin.bottom] => (my_0, my_px, my_full, my_auto);
            [margin.left, margin.right] => (mx_0, mx_px, mx_full, mx_auto);
            [margin.left] => (ml_0, ml_px, ml_full, ml_auto);
            [margin.right] => (mr_0, mr_px, mr_full, mr_auto);
            [inset.top, inset.right, inset.bottom, inset.left] => (inset_0, inset_px, inset_full, inset_auto);
            [inset.top] => (top_0, top_px, top_full, top_auto);
            [inset.bottom] => (bottom_0, bottom_px, bottom_full, bottom_auto);
            [inset.left] => (left_0, left_px, left_full, left_auto);
            [inset.right] => (right_0, right_px, right_full, right_auto);
        }
        length_scales! { definite
            [gap.width, gap.height] => (gap_0, gap_px, gap_full);
            [gap.width] => (gap_x_0, gap_x_px, gap_x_full);
            [gap.height] => (gap_y_0, gap_y_px, gap_y_full);
            [padding.top, padding.bottom, padding.left, padding.right] => (p_0, p_px, p_full);
            [padding.top] => (pt_0, pt_px, pt_full);
            [padding.bottom] => (pb_0, pb_px, pb_full);
            [padding.left, padding.right] => (px_0, px_px, px_full);
            [padding.top, padding.bottom] => (py_0, py_px, py_full);
            [padding.left] => (pl_0, pl_px, pl_full);
            [padding.right] => (pr_0, pr_px, pr_full);
        }
        rounded_scales! {
            [corner_radii.top_left, corner_radii.top_right, corner_radii.bottom_right, corner_radii.bottom_left] =>
                (rounded_none, rounded_xs, rounded_sm, rounded_md, rounded_lg, rounded_xl, rounded_2xl, rounded_3xl, rounded_full);
            [corner_radii.top_left, corner_radii.top_right] =>
                (rounded_t_none, rounded_t_xs, rounded_t_sm, rounded_t_md, rounded_t_lg, rounded_t_xl, rounded_t_2xl, rounded_t_3xl, rounded_t_full);
            [corner_radii.bottom_left, corner_radii.bottom_right] =>
                (rounded_b_none, rounded_b_xs, rounded_b_sm, rounded_b_md, rounded_b_lg, rounded_b_xl, rounded_b_2xl, rounded_b_3xl, rounded_b_full);
            [corner_radii.top_right, corner_radii.bottom_right] =>
                (rounded_r_none, rounded_r_xs, rounded_r_sm, rounded_r_md, rounded_r_lg, rounded_r_xl, rounded_r_2xl, rounded_r_3xl, rounded_r_full);
            [corner_radii.top_left, corner_radii.bottom_left] =>
                (rounded_l_none, rounded_l_xs, rounded_l_sm, rounded_l_md, rounded_l_lg, rounded_l_xl, rounded_l_2xl, rounded_l_3xl, rounded_l_full);
            [corner_radii.top_left] =>
                (rounded_tl_none, rounded_tl_xs, rounded_tl_sm, rounded_tl_md, rounded_tl_lg, rounded_tl_xl, rounded_tl_2xl, rounded_tl_3xl, rounded_tl_full);
            [corner_radii.top_right] =>
                (rounded_tr_none, rounded_tr_xs, rounded_tr_sm, rounded_tr_md, rounded_tr_lg, rounded_tr_xl, rounded_tr_2xl, rounded_tr_3xl, rounded_tr_full);
            [corner_radii.bottom_left] =>
                (rounded_bl_none, rounded_bl_xs, rounded_bl_sm, rounded_bl_md, rounded_bl_lg, rounded_bl_xl, rounded_bl_2xl, rounded_bl_3xl, rounded_bl_full);
            [corner_radii.bottom_right] =>
                (rounded_br_none, rounded_br_xs, rounded_br_sm, rounded_br_md, rounded_br_lg, rounded_br_xl, rounded_br_2xl, rounded_br_3xl, rounded_br_full);
        }
        border_scales! {
            [border_widths.top, border_widths.right, border_widths.bottom, border_widths.left] =>
                (border_0 border_1 border_2 border_3 border_4 border_5 border_6 border_7 border_8 border_9
                 border_10 border_11 border_12 border_16 border_20 border_24 border_32);
            [border_widths.top] =>
                (border_t_0 border_t_1 border_t_2 border_t_3 border_t_4 border_t_5 border_t_6 border_t_7 border_t_8 border_t_9
                 border_t_10 border_t_11 border_t_12 border_t_16 border_t_20 border_t_24 border_t_32);
            [border_widths.bottom] =>
                (border_b_0 border_b_1 border_b_2 border_b_3 border_b_4 border_b_5 border_b_6 border_b_7 border_b_8 border_b_9
                 border_b_10 border_b_11 border_b_12 border_b_16 border_b_20 border_b_24 border_b_32);
            [border_widths.right] =>
                (border_r_0 border_r_1 border_r_2 border_r_3 border_r_4 border_r_5 border_r_6 border_r_7 border_r_8 border_r_9
                 border_r_10 border_r_11 border_r_12 border_r_16 border_r_20 border_r_24 border_r_32);
            [border_widths.left] =>
                (border_l_0 border_l_1 border_l_2 border_l_3 border_l_4 border_l_5 border_l_6 border_l_7 border_l_8 border_l_9
                 border_l_10 border_l_11 border_l_12 border_l_16 border_l_20 border_l_24 border_l_32);
            [border_widths.left, border_widths.right] =>
                (border_x_0 border_x_1 border_x_2 border_x_3 border_x_4 border_x_5 border_x_6 border_x_7 border_x_8 border_x_9
                 border_x_10 border_x_11 border_x_12 border_x_16 border_x_20 border_x_24 border_x_32);
            [border_widths.top, border_widths.bottom] =>
                (border_y_0 border_y_1 border_y_2 border_y_3 border_y_4 border_y_5 border_y_6 border_y_7 border_y_8 border_y_9
                 border_y_10 border_y_11 border_y_12 border_y_16 border_y_20 border_y_24 border_y_32);
        }
    };
}

pub(super) use {
    border_scales, delegate_setters, fixed_setters, length_scales, rounded_scales, spacing_and_size_methods,
    text_fixed_setters, value_setters,
};
