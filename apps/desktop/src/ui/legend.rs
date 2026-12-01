//! Legend swatches: line samples, best ring, colour squares and class swatches.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{Div, Hsla, ParentElement, Styled, div, px};

use super::format::sci;
use super::text::{StyledExt, text};
use super::ui_ext::LayoutExt;
use crate::theme::{Surface, Theme, ty};

pub fn line_swatch(color: Hsla, dashed: bool, dotted: bool, weight: f32) -> Div {
    if dotted {
        div()
            .w(px(10.))
            .flex()
            .gap(px(2.))
            .children((0..3).map(move |_| div().size(px(2.)).rounded_full().bg(color)))
    } else if dashed {
        div().w(px(10.)).flex().gap(px(2.)).children((0..2).map(move |_| div().w(px(4.)).h(px(2.)).bg(color)))
    } else {
        div().w(px(10.)).h(px(weight)).rounded_full().bg(color)
    }
}

pub fn legend_value(t: &Theme, name: &str, color: Hsla, dashed: bool, value: Option<String>) -> Div {
    div()
        .row()
        .gap(px(5.))
        .child(line_swatch(color, dashed, false, 2.))
        .child(text(ty::SM, t.text_secondary).whitespace_nowrap().child(name.to_string()))
        .when_some(value, |d, v| d.child(sci(ty::SM, t.text_primary, v)))
}

pub fn best_legend(t: &Theme, value: String) -> Div {
    div()
        .row()
        .gap(px(5.))
        .child(div().size(px(9.)).flex_none().rounded_full().border(px(1.5)).border_color(t.text_primary))
        .child(text(ty::SM, t.text_secondary).child("best"))
        .child(text(ty::SM, t.text_primary).tnum().child(value))
}

pub fn swatch(color: Hsla, size: f32) -> Div {
    div().size(px(size)).flex_none().rounded(px(2.)).bg(color)
}

pub fn class_swatch(t: &Theme, class: u32, size: f32) -> Div {
    let edge = if t.is_dark() { t.chart_swatch_edge } else { t.class_on(class, Surface::Panel) };
    swatch(t.class_on(class, Surface::Photo), size).border_1().border_color(edge)
}
