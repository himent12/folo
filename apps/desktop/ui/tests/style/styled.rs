//! `Styled` and `FluentBuilder`, style refinement, text cascading, and style-to-taffy mapping.

use folo_ui::prelude::*;
use folo_ui::{
    AlignItems, AvailableSpace, BoxShadow, CursorStyle, Display, Fill, FontFeatures, FontWeight, Length,
    Overflow, Position, SharedString, Size, Style, StyleRefinement, TextAlign, TextOverflow, TextStyle,
    TextStyleRefinement, Visibility, WhiteSpace, auto, blue, font, green, hsla, linear_color_stop,
    linear_gradient, point, px, red, relative, rems, rgb, size,
};
use std::sync::Arc;
use taffy::style::{Dimension, LengthPercentage, LengthPercentageAuto};

#[derive(Default)]
struct El(StyleRefinement);
impl Styled for El {
    fn style(&mut self) -> &mut StyleRefinement {
        &mut self.0
    }
}
impl FluentBuilder for El {}

fn style(f: impl FnOnce(StyleRefinement) -> StyleRefinement) -> Style {
    Style::default().refined(f(StyleRefinement::default()))
}

#[test]
fn styled_builders_and_tailwind_scales() {
    let color = hsla(0.5, 0.5, 0.5, 1.);
    let sh =
        vec![BoxShadow { color, offset: point(px(0.), px(1.)), blur_radius: px(2.), spread_radius: px(0.) }];
    let mut e = El::default();
    e = e.flex().flex_col().flex_1().flex_none().flex_grow().flex_shrink().flex_basis(px(12.)).flex_wrap();
    e = e.grid().grid_cols(4).items_center().items_start().items_end().items_baseline();
    e = e.justify_center().justify_end().justify_between().gap(px(8.)).gap_x(px(4.)).gap_y(px(4.));
    e = e.w(relative(0.5)).w(px(100.)).h_full().size_full().min_w(px(10.)).min_w_0().min_h(px(10.)).min_h_0();
    e = e
        .max_w(px(200.))
        .max_w_full()
        .max_h(px(200.))
        .p(px(4.))
        .px(px(2.))
        .py(px(2.))
        .pt(px(1.))
        .pb(px(1.))
        .pl(px(1.))
        .pr(px(1.));
    e = e.m(px(1.)).mx(px(1.)).my(px(1.)).mt(px(1.)).mb(px(1.)).ml(px(1.)).mr(px(1.)).mx_auto();
    e = e.absolute().top(px(0.)).left(px(0.)).right(px(0.)).bottom(px(0.)).inset_0();
    e = e
        .border_1()
        .border_2()
        .border_t_1()
        .border_b_0()
        .border_b_1()
        .border_b_2()
        .border_l_1()
        .border_r_1()
        .border_color(color)
        .border_dashed();
    e = e
        .rounded(px(6.))
        .rounded_t(px(4.))
        .rounded_b(px(4.))
        .rounded_l(px(4.))
        .rounded_full()
        .bg(rgb(0x112233));
    e = e.bg(linear_gradient(180., linear_color_stop(color, 0.), linear_color_stop(color, 1.)));
    e = e.shadow(sh).shadow_sm().shadow_md().shadow_lg().opacity(0.8).overflow_hidden().visible().invisible();
    e = e.cursor(CursorStyle::PointingHand).cursor_default().cursor_pointer().cursor_not_allowed();
    e = e.text_color(color).text_size(px(13.)).line_height(px(17.)).font_weight(FontWeight::MEDIUM);
    e = e.font_family("Geist").font_family(SharedString::from("Geist")).font(font("Geist"));
    e = e
        .text_left()
        .text_center()
        .text_right()
        .text_ellipsis()
        .truncate()
        .whitespace_normal()
        .whitespace_nowrap()
        .line_clamp(1);
    e = e
        .when(true, |e| e.p(px(1.)))
        .when_some(Some(2.), |e, v| e.gap(px(v)))
        .when_none(&None::<()>, |e| e)
        .when_else(true, |e| e, |e| e)
        .map(|e| e.opacity(0.5));
    e.text_style().get_or_insert_with(Default::default).font_features =
        Some(FontFeatures(Arc::new(vec![("tnum".into(), 1)])));
    let El(s) = e;

    assert!(s.display == Some(Display::Grid) && s.size.width == Some(relative(1.).into()));
    assert!(
        s.padding.top == Some(px(1.).into())
            && s.gap.width == Some(px(2.).into())
            && s.margin.left == Some(Length::Auto)
    );
    assert!(s.position == Some(Position::Absolute) && s.align_items == Some(AlignItems::Baseline));
    assert!(s.overflow.x == Some(Overflow::Hidden) && s.visibility == Some(Visibility::Hidden));
    assert!(s.mouse_cursor == Some(CursorStyle::OperationNotAllowed) && s.opacity == Some(0.5));
    assert!(
        s.corner_radii.top_left == Some(px(9999.).into()) && s.border_widths.bottom == Some(px(2.).into())
    );
    assert!(matches!(s.background, Some(Fill::Color(_))) && s.box_shadow.as_ref().map(Vec::len) == Some(2));
    let text = s.text.expect("text style");
    assert!(text.white_space == Some(WhiteSpace::Nowrap) && text.text_align == Some(TextAlign::Right));
    assert!(text.line_clamp == Some(1) && text.text_overflow == Some(TextOverflow::Truncate("…".into())));
    assert!(text.font_family == Some("Geist".into()) && text.font_weight == Some(FontWeight::default()));
    assert_eq!(text.font_features.map(|f| f.tag_value_list().to_vec()), Some(vec![("tnum".into(), 1)]));

    let El(s) = El::default().shadow_md().rounded_lg().border_x_3().mx_0().text_sm();
    let md = s.box_shadow.unwrap();
    assert_eq!(
        (md[0].offset, md[0].blur_radius, md[0].spread_radius),
        (point(px(0.), px(4.)), px(6.), px(-1.))
    );
    assert_eq!(
        (md[1].blur_radius, md[1].spread_radius, md[1].color),
        (px(4.), px(-2.), hsla(0., 0., 0., 0.1))
    );
    assert!(
        s.corner_radii.bottom_left == Some(rems(0.5).into()) && s.border_widths.left == Some(px(3.).into())
    );
    assert!(
        s.border_widths.top.is_none()
            && s.margin.right == Some(px(0.).into())
            && s.text.unwrap().font_size == Some(rems(0.875).into())
    );
}

#[test]
fn refinement_text_cascading_and_taffy_conversion() {
    let base = StyleRefinement::default().w(px(10.)).bg(red()).p(px(4.)).overflow_x_hidden();
    let hover = StyleRefinement::default().bg(blue()).pl(px(9.)).overflow_y_hidden();
    let mut merged = base.clone();
    merged.refine(&hover);
    assert!(merged.background == Some(Fill::from(blue())) && merged.size.width == Some(px(10.).into()));
    assert!(merged.padding.left == Some(px(9.).into()) && merged.padding.top == Some(px(4.).into()));
    assert_eq!((merged.overflow.x, merged.overflow.y), (Some(Overflow::Hidden), Some(Overflow::Hidden)));

    let s = Style::default().refined(base).refined(hover);
    assert!(
        s.background == Some(Fill::from(blue()))
            && s.size.width == px(10.).into()
            && s.size.height == Length::Auto
    );
    assert!(
        s.padding.left == px(9.).into() && s.padding.right == px(4.).into() && s.display == Display::Block
    );

    // StyleRefinement replaces whole text block (GPUI rule); TextStyle::refine cascades per field.
    let tb = StyleRefinement::default().text_color(red()).text_size(px(12.));
    let th = StyleRefinement::default().text_color(blue());
    let s = Style::default().refined(tb.clone()).refined(th.clone());
    let mut tm = tb;
    tm.refine(&th);
    assert!(
        s.text.color == Some(blue()) && s.text.font_size.is_none() && tm.text.unwrap().font_size.is_none()
    );
    assert!(StyleRefinement::default().is_empty() && !th.is_empty());

    let mut text = TextStyle::default();
    text.refine(&TextStyleRefinement {
        color: Some(green()),
        font_size: Some(px(13.).into()),
        ..Default::default()
    });
    text.refine(&TextStyleRefinement { line_height: Some(px(20.).into()), ..Default::default() });
    assert_eq!((text.color, text.font_size, text.line_height), (green(), px(13.).into(), px(20.).into()));
    assert_eq!(
        TextStyle { font_size: px(13.).into(), ..Default::default() }.line_height_in_pixels(px(16.)),
        px(21.)
    );
    let run = text.to_run(5);
    assert_eq!((run.len, run.color, run.font.family.as_str()), (5, green(), ".SystemUIFont"));

    let t0 = Style::default().to_taffy(px(16.), 1.);
    assert!(
        t0.display == taffy::Display::Block
            && t0.position == taffy::Position::Relative
            && t0.flex_shrink == 1.
    );
    assert!(
        t0.size.width == Dimension::auto()
            && t0.inset.left == LengthPercentageAuto::auto()
            && t0.grid_template_columns.is_empty()
    );

    let s = style(|mut s| {
        s = s
            .flex()
            .flex_col()
            .w(px(100.))
            .h(relative(0.5))
            .min_w_0()
            .max_w(rems(10.))
            .p(rems(1.))
            .pt(px(3.));
        s = s.mx_auto().mt(px(-4.)).gap_x(px(6.)).gap_y(relative(0.25)).border_1().border_l(rems(0.25));
        s.absolute()
            .top(px(2.))
            .left(relative(0.1))
            .flex_1()
            .items_center()
            .justify_between()
            .overflow_hidden()
            .grid_cols(4)
    });
    let t = s.to_taffy(px(16.), 1.5);
    assert!(
        t.display == taffy::Display::Flex
            && t.flex_direction == taffy::FlexDirection::Column
            && t.position == taffy::Position::Absolute
    );
    assert!(
        t.size.width == Dimension::length(150.)
            && t.size.height == Dimension::percent(0.5)
            && t.max_size.width == Dimension::length(240.)
    );
    assert!(
        t.padding.left == LengthPercentage::length(24.) && t.padding.top == LengthPercentage::length(4.5)
    );
    assert!(t.border.top == LengthPercentage::length(1.5) && t.border.left == LengthPercentage::length(6.));
    assert!(
        t.margin.left == LengthPercentageAuto::auto() && t.margin.top == LengthPercentageAuto::length(-6.)
    );
    assert!(t.gap.width == LengthPercentage::length(9.) && t.gap.height == LengthPercentage::percent(0.25));
    assert!(
        t.inset.top == LengthPercentageAuto::length(3.) && t.inset.left == LengthPercentageAuto::percent(0.1)
    );
    assert!(
        t.flex_grow == 1. && t.flex_basis == Dimension::percent(0.) && t.grid_template_columns.len() == 1
    );

    let mut direct = Style {
        display: Display::Grid,
        position: Position::Absolute,
        aspect_ratio: Some(1.),
        align_self: Some(AlignItems::End),
        scrollbar_width: px(8.).into(),
        flex_basis: rems(2.).into(),
        ..Default::default()
    };
    (direct.overflow.y, direct.size.width) = (Overflow::Scroll, auto());
    let td = direct.to_taffy(px(10.), 2.);
    assert!(
        td.display == taffy::Display::Grid
            && td.aspect_ratio == Some(1.)
            && td.align_self == Some(taffy::AlignSelf::End)
    );
    assert!(
        td.overflow.y == taffy::Overflow::Scroll
            && td.scrollbar_width == 16.
            && td.flex_basis == Dimension::length(40.)
    );

    let av: Size<AvailableSpace> = size(px(10.), px(20.)).into();
    assert!(
        av.width == AvailableSpace::Definite(px(10.))
            && taffy::AvailableSpace::from(av.height) == taffy::AvailableSpace::Definite(20.)
    );
    assert!(
        AvailableSpace::from(taffy::AvailableSpace::MaxContent) == AvailableSpace::MaxContent
            && AvailableSpace::min_size().height == AvailableSpace::MinContent
    );
}
