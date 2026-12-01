//! `Styled` and `FluentBuilder` API surface (fails to compile if any app method is missing),
//! style refinement (`style/refine.rs`), and the style-to-taffy mapping (`style/to_taffy.rs`).

use folo_ui::prelude::*;
use folo_ui::{
    AlignItems, AvailableSpace, BoxShadow, CursorStyle, Display, Fill, FontFeatures, FontWeight, Length,
    Overflow, Pixels, Position, SharedString, Size, Style, StyleRefinement, TextAlign, TextOverflow,
    TextStyle, TextStyleRefinement, Visibility, WhiteSpace, auto, blue, font, green, hsla, linear_color_stop,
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

fn tnum<S: Styled>(mut s: S) -> S {
    s.text_style().get_or_insert_with(Default::default).font_features =
        Some(FontFeatures(Arc::new(vec![("tnum".into(), 1)])));
    s
}

#[test]
fn every_method_the_app_calls_exists_with_its_argument_forms() {
    let color = hsla(0.5, 0.5, 0.5, 1.);
    let w: Pixels = px(30.);
    let shadows =
        vec![BoxShadow { color, offset: point(px(0.), px(1.)), blur_radius: px(2.), spread_radius: px(0.) }];
    let family: SharedString = "Geist".into();
    let maybe: Option<f32> = Some(2.);

    // Layout and flex.
    let e = El::default().flex().flex_col().flex_1().flex_none().flex_grow().flex_shrink().flex_wrap();
    let e = e.flex_basis(relative(0.21)).flex_basis(px(0.)).grid().grid_cols(4);
    let e = e.items_center().items_start().items_end().items_baseline();
    let e = e.justify_between().justify_center().justify_end().gap(px(8.)).gap_x(px(12.)).gap_y(px(4.));
    // Sizes.
    let e =
        e.w(px(100.)).w(relative(0.5)).w(w + px(4.)).w_full().h(px(20.)).h_full().size(px(14.)).size_full();
    let e = e.min_w(px(20.)).min_w_0().min_h(px(28.)).min_h_0();
    let e = e.max_w(px(400.)).max_w_full().max_h(px(420.)).max_h(relative(0.92));
    // Spacing.
    let e = e.p(px(4.)).px(px(12.)).py(px(6.)).pt(px(2.)).pb(px(2.)).pl(px(2.)).pr(px(2.));
    let e = e.m(px(-4.)).mx(px(-16.)).my(px(-4.)).mt(px(1.)).mb(px(1.)).ml(px(1.)).mr(px(1.)).mx_auto();
    // Position.
    let e = e.relative().absolute().inset_0().top(px(-4.)).top_0().left(relative(0.3)).left(px(7.)).left_0();
    let e = e.right(px(8.)).right_0().bottom(px(24.)).bottom_0();
    // Borders and corners.
    let e =
        e.border_1().border_2().border_t_1().border_b_0().border_b_1().border_b_2().border_l_1().border_r_1();
    let e = e.border_color(color).border_dashed();
    let e = e.rounded(px(6.)).rounded_t(px(2.)).rounded_b(px(3.)).rounded_full().rounded_l_full();
    // Paint.
    let e = e.bg(color).bg(rgb(0x112233));
    let e = e.bg(linear_gradient(180., linear_color_stop(color, 0.), linear_color_stop(color, 1.)));
    let e = e.shadow(shadows.clone()).shadow_sm().shadow_md().shadow_lg().opacity(0.8);
    let e = e.overflow_hidden().visible().invisible();
    let e = e.cursor(CursorStyle::IBeam).cursor_default().cursor_pointer().cursor_not_allowed();
    // Text.
    let e = e.text_color(color).text_size(px(13.)).line_height(px(17.));
    let e = e.font_family("Geist Mono").font_family(family.clone()).font_weight(FontWeight::MEDIUM);
    let e = e.font(font("Geist")).text_left().text_center().text_right().text_ellipsis().truncate();
    let e = e.whitespace_normal().whitespace_nowrap().line_clamp(1);
    // FluentBuilder.
    let e = e.when(true, |e| e.p(px(1.))).when_some(maybe, |e, v| e.gap(px(v)));
    let e = e.when_none(&None::<u8>, |e| e).when_else(false, |e| e, |e| e).map(|e| e.opacity(0.5));
    let El(s) = tnum(e);

    assert_eq!(s.display, Some(Display::Grid));
    assert_eq!(
        (s.size.width, s.size.height),
        (Some(Length::from(relative(1.))), Some(Length::from(relative(1.))))
    );
    assert_eq!(
        (s.padding.top, s.gap.width, s.margin.left),
        (Some(px(1.).into()), Some(px(2.).into()), Some(Length::Auto))
    );
    assert_eq!((s.position, s.align_items), (Some(Position::Absolute), Some(AlignItems::Baseline)));
    assert_eq!((s.overflow.x, s.overflow.y), (Some(Overflow::Hidden), Some(Overflow::Hidden)));
    assert_eq!(
        (s.visibility, s.mouse_cursor, s.opacity),
        (Some(Visibility::Hidden), Some(CursorStyle::OperationNotAllowed), Some(0.5))
    );
    assert_eq!(
        (s.corner_radii.top_left, s.corner_radii.top_right),
        (Some(px(9999.).into()), Some(px(9999.).into()))
    );
    assert_eq!((s.border_widths.left, s.border_widths.bottom), (Some(px(1.).into()), Some(px(2.).into())));
    assert!(matches!(s.background, Some(Fill::Color(_))));
    assert_eq!(s.box_shadow.as_ref().map(Vec::len), Some(2), "shadow_lg's two layers, last set");
    let text = s.text.expect("text style set");
    assert_eq!(
        (text.white_space, text.text_align, text.line_clamp),
        (Some(WhiteSpace::Nowrap), Some(TextAlign::Right), Some(1))
    );
    assert_eq!(text.text_overflow, Some(TextOverflow::Truncate("…".into())));
    assert_eq!((text.font_family, text.font_weight), (Some("Geist".into()), Some(FontWeight::default())));
    assert_eq!(text.font_features.map(|f| f.tag_value_list().to_vec()), Some(vec![("tnum".to_string(), 1)]));
}

#[test]
fn gpuis_tailwind_values() {
    let El(s) = El::default().shadow_md().rounded_lg().border_x_3().mx_0().text_sm();
    let md = s.box_shadow.unwrap();
    assert_eq!(md[0].offset, point(px(0.), px(4.)));
    assert_eq!((md[0].blur_radius, md[0].spread_radius), (px(6.), px(-1.)));
    assert_eq!(
        (md[1].blur_radius, md[1].spread_radius, md[1].color),
        (px(4.), px(-2.), hsla(0., 0., 0., 0.1))
    );
    assert_eq!(s.corner_radii.bottom_left, Some(rems(0.5).into()));
    assert_eq!(
        (s.border_widths.left, s.border_widths.top, s.margin.right),
        (Some(px(3.).into()), None, Some(px(0.).into()))
    );
    assert_eq!(s.text.unwrap().font_size, Some(rems(0.875).into()));
}

#[test]
fn later_refinements_win_and_unset_fields_keep_earlier_values() {
    let base = StyleRefinement::default().w(px(10.)).bg(red()).p(px(4.)).overflow_x_hidden();
    let hover = StyleRefinement::default().bg(blue()).pl(px(9.)).overflow_y_hidden();

    let mut merged = base.clone();
    merged.refine(&hover);
    assert_eq!((merged.background, merged.size.width), (Some(Fill::from(blue())), Some(px(10.).into())));
    assert_eq!((merged.padding.left, merged.padding.top), (Some(px(9.).into()), Some(px(4.).into())));
    assert_eq!((merged.overflow.x, merged.overflow.y), (Some(Overflow::Hidden), Some(Overflow::Hidden)));

    let s = Style::default().refined(base).refined(hover);
    assert_eq!(s.background, Some(Fill::from(blue())));
    assert_eq!((s.size.width, s.size.height), (Length::from(px(10.)), Length::Auto));
    assert_eq!((s.padding.left, s.padding.right), (px(9.).into(), px(4.).into()));
    assert_eq!(s.display, Display::Block);
    assert_eq!(style(|s| s.flex()).display, Display::Flex);
}

#[test]
fn a_text_refinement_replaces_the_whole_text_style_as_gpui_does() {
    let base = StyleRefinement::default().text_color(red()).text_size(px(12.));
    let hover = StyleRefinement::default().text_color(blue());
    let s = Style::default().refined(base.clone()).refined(hover.clone());
    assert_eq!((s.text.color, s.text.font_size), (Some(blue()), None));

    let mut merged = base;
    merged.refine(&hover);
    assert_eq!(merged.text.as_ref().and_then(|t| t.font_size), None);
    assert!(StyleRefinement::default().is_empty() && !hover.is_empty());
}

#[test]
fn text_styles_cascade_field_by_field() {
    let mut text = TextStyle::default();
    assert_eq!(text.font_size, rems(1.).into());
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
}

#[test]
fn default_style_maps_to_gpuis_taffy_defaults() {
    let t = Style::default().to_taffy(px(16.), 1.);
    assert_eq!((t.display, t.position), (taffy::Display::Block, taffy::Position::Relative));
    assert_eq!((t.size.width, t.flex_basis), (Dimension::auto(), Dimension::auto()));
    assert_eq!(
        (t.inset.left, t.margin.top),
        (LengthPercentageAuto::auto(), LengthPercentageAuto::length(0.))
    );
    assert_eq!((t.padding.top, t.gap.width), (LengthPercentage::length(0.), LengthPercentage::length(0.)));
    assert_eq!((t.flex_grow, t.flex_shrink), (0., 1.));
    assert!(t.grid_template_columns.is_empty() && t.align_items.is_none());
}

#[test]
fn lengths_scale_to_device_pixels_and_rems_resolve() {
    let s = style(|s| {
        s.flex()
            .flex_col()
            .w(px(100.))
            .h(relative(0.5))
            .min_w_0()
            .max_w(rems(10.))
            .p(rems(1.))
            .pt(px(3.))
            .mx_auto()
            .mt(px(-4.))
            .gap_x(px(6.))
            .gap_y(relative(0.25))
            .border_1()
            .border_l(rems(0.25))
            .absolute()
            .top(px(2.))
            .left(relative(0.1))
            .flex_1()
            .items_center()
            .justify_between()
            .overflow_hidden()
            .grid_cols(4)
    });
    let t = s.to_taffy(px(16.), 1.5);
    assert_eq!(
        (t.display, t.flex_direction, t.position),
        (taffy::Display::Flex, taffy::FlexDirection::Column, taffy::Position::Absolute)
    );
    assert_eq!((t.size.width, t.size.height), (Dimension::length(150.), Dimension::percent(0.5)));
    assert_eq!((t.min_size.width, t.max_size.width), (Dimension::length(0.), Dimension::length(240.)));
    assert_eq!(
        (t.padding.left, t.padding.top),
        (LengthPercentage::length(24.), LengthPercentage::length(4.5))
    );
    assert_eq!(
        (t.margin.left, t.margin.top, t.margin.bottom),
        (LengthPercentageAuto::auto(), LengthPercentageAuto::length(-6.), LengthPercentageAuto::length(0.))
    );
    assert_eq!((t.gap.width, t.gap.height), (LengthPercentage::length(9.), LengthPercentage::percent(0.25)));
    assert_eq!((t.border.top, t.border.left), (LengthPercentage::length(1.5), LengthPercentage::length(6.)));
    assert_eq!(
        (t.inset.top, t.inset.left, t.inset.right),
        (LengthPercentageAuto::length(3.), LengthPercentageAuto::percent(0.1), LengthPercentageAuto::auto())
    );
    assert_eq!((t.flex_grow, t.flex_shrink, t.flex_basis), (1., 1., Dimension::percent(0.)));
    assert_eq!(
        (t.align_items, t.justify_content),
        (Some(taffy::AlignItems::Center), Some(taffy::JustifyContent::SpaceBetween))
    );
    assert_eq!((t.overflow.x, t.overflow.y), (taffy::Overflow::Hidden, taffy::Overflow::Hidden));
    assert_eq!(t.grid_template_columns.len(), 1);
    assert!(t.grid_template_rows.is_empty());
}

#[test]
fn fields_set_directly_map_through() {
    let mut s = Style {
        display: Display::Grid,
        position: Position::Absolute,
        aspect_ratio: Some(1.0),
        align_self: Some(AlignItems::End),
        scrollbar_width: px(8.).into(),
        flex_basis: rems(2.).into(),
        ..Default::default()
    };
    s.overflow.y = Overflow::Scroll;
    s.size.width = auto();
    let t = s.to_taffy(px(10.), 2.);
    assert_eq!(
        (t.display, t.aspect_ratio, t.align_self),
        (taffy::Display::Grid, Some(1.0), Some(taffy::AlignSelf::End))
    );
    assert_eq!((t.overflow.x, t.overflow.y), (taffy::Overflow::Visible, taffy::Overflow::Scroll));
    assert_eq!(
        (t.scrollbar_width, t.size.width, t.flex_basis),
        (16., Dimension::auto(), Dimension::length(40.))
    );
}

#[test]
fn available_space_converts_both_ways() {
    let s: Size<AvailableSpace> = size(px(10.), px(20.)).into();
    assert_eq!(s.width, AvailableSpace::Definite(px(10.)));
    assert_eq!(taffy::AvailableSpace::from(s.height), taffy::AvailableSpace::Definite(20.));
    assert_eq!(AvailableSpace::from(taffy::AvailableSpace::MaxContent), AvailableSpace::MaxContent);
    assert_eq!(AvailableSpace::min_size().height, AvailableSpace::MinContent);
}
