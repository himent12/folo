//! Surfaces and placeholders: panels, section headers, rules, progress bars, skeletons and empty states.

use std::time::Duration;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    Animation, AnimationExt, AnyElement, Div, FontWeight, Hsla, IntoElement, ParentElement, SharedString,
    Styled, div, px, relative,
};

use super::format::sci;
use super::motion::reduce_motion;
use super::status::Tone;
use super::text::{icon, rich, text};
use super::ui_ext::LayoutExt;
use crate::theme::{Theme, radius, ty};

pub fn panel(t: &Theme) -> Div {
    div().bg(t.bg_panel).border_1().border_color(t.line_default).rounded(px(radius::LG))
}

pub fn chart_section(
    t: &Theme,
    title: &str,
    sub: &str,
    legend: impl IntoElement,
    plot: impl IntoElement,
    short: bool,
) -> Div {
    div()
        .w_full()
        .col()
        .min_w_0()
        .child(
            panel_header(t, title)
                .child(sci(ty::SM, t.text_tertiary, sub.to_string()).font_weight(FontWeight::MEDIUM))
                .when(short, |d| d.h(px(32.))),
        )
        .child(
            div()
                .h(px(if short { 24. } else { 28. }))
                .px(px(16.))
                .pt(px(if short { 4. } else { 6. }))
                .row()
                .child(legend),
        )
        .child(div().px(px(12.)).pb(px(6.)).child(plot))
}

pub fn panel_header(t: &Theme, title: &str) -> Div {
    div()
        .row()
        .justify_between()
        .gap(px(8.))
        .h(px(40.))
        .px(px(16.))
        .border_b_1()
        .border_color(t.line_subtle)
        .child(text(ty::BASE, t.text_primary).font_weight(FontWeight::MEDIUM).child(title.to_string()))
}

pub fn vline(t: &Theme) -> Div {
    div().w(px(1.)).h_full().flex_none().bg(t.line_subtle)
}

pub fn progress(t: &Theme, frac: f32, color: Hsla, height: f32) -> Div {
    let r = px(height / 2.);
    div()
        .w_full()
        .h(px(height))
        .rounded(r)
        .bg(t.bg_active)
        .overflow_hidden()
        .child(div().h_full().w(relative(frac.clamp(0.0, 1.0))).rounded(r).bg(color))
}

pub fn skeleton(t: &Theme, id: impl Into<SharedString>) -> AnyElement {
    let block = div().size_full().rounded(px(radius::SM)).bg(t.bg_active);
    if reduce_motion() {
        return block.into_any_element();
    }
    block
        .with_opacity_animation(
            folo_ui::ElementId::Name(format!("skel-{}", id.into()).into()),
            Animation::new(Duration::from_millis(1400)).repeat(),
            |p| 0.55 + 0.45 * ((p * std::f32::consts::TAU).sin() * 0.5 + 0.5),
        )
        .into_any_element()
}

pub fn empty_state(t: &Theme, icon_path: &'static str, title: &str, body: &str, tone: Tone) -> Div {
    let (bg, _, dotc) = tone.colors(t);
    let (icon_bg, icon_fg) = if tone == Tone::Neutral { (t.bg_raised, t.text_secondary) } else { (bg, dotc) };
    div()
        .col()
        .items_center()
        .justify_center()
        .gap(px(12.))
        .py(px(40.))
        .px(px(24.))
        .child(
            div()
                .size(px(40.))
                .rounded(px(radius::LG))
                .bg(icon_bg)
                .border_1()
                .border_color(t.line_subtle)
                .center()
                .child(icon(icon_path, 18., icon_fg)),
        )
        .child(
            div()
                .col()
                .items_center()
                .gap(px(4.))
                .child(text(ty::MD, t.text_primary).font_weight(FontWeight::MEDIUM).child(title.to_string()))
                .child(rich(t, ty::SM, t.text_secondary, body).max_w(px(400.))),
        )
}

pub fn select_bar(t: &Theme) -> Div {
    div().absolute().left_0().top(px(4.)).bottom(px(4.)).w(px(2.)).rounded_full().bg(t.accent_fill())
}
