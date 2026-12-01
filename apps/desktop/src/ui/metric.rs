//! Metrics: value pairs, KPI stats, durations and key/value rows.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{Div, IntoElement, ParentElement, SharedString, Styled, div, px};

use super::text::{StyledExt, text};
use super::ui_ext::LayoutExt;
use crate::theme::{Theme, TypeStep, ty};

pub const KPI_VALUE: TypeStep = ty::X2XL;
pub const KPI_UNIT: TypeStep = ty::SM;
pub const KPI_HEADLINE: TypeStep = ty::X3XL;

pub fn kpi_label(t: &Theme, label: &str) -> Div {
    text(ty::SM, t.text_secondary).whitespace_nowrap().child(label.to_string())
}

pub fn kpi_note(t: &Theme) -> Div {
    text(ty::SM, t.text_secondary).tnum()
}

pub fn metric_pair(t: &Theme, size: TypeStep, a: String, b: String) -> Div {
    div()
        .flex()
        .items_baseline()
        .gap(px(4.))
        .child(text(size, t.text_primary).tnum().child(a))
        .child(text(ty::LG, t.text_tertiary).child("/"))
        .child(text(size, t.text_primary).tnum().child(b))
}

pub fn metric(
    t: &Theme,
    value: impl Into<SharedString>,
    unit: &str,
    s: TypeStep,
    unit_step: TypeStep,
) -> Div {
    div()
        .flex()
        .items_end()
        .gap(px(4.))
        .whitespace_nowrap()
        .child(text(s, t.text_primary).tnum().child(value.into()))
        .when(!unit.is_empty(), |d| {
            d.child(
                text(unit_step, t.text_tertiary)
                    .tnum()
                    .pb(px(baseline_lift(s, unit_step)))
                    .child(unit.to_string()),
            )
        })
}

fn stat_col(
    t: &Theme,
    label: &str,
    value: impl Into<SharedString>,
    unit: &str,
    step: TypeStep,
    gap: f32,
    detail: Option<Div>,
) -> Div {
    div()
        .col()
        .gap(px(gap))
        .min_w_0()
        .child(kpi_label(t, label))
        .child(metric(t, value, unit, step, ty::SM))
        .children(detail)
}

pub fn stat_sized(
    t: &Theme,
    label: &str,
    value: impl Into<SharedString>,
    size: TypeStep,
    detail: Option<Div>,
) -> Div {
    stat_col(t, label, value, "", size, 6., detail)
}

pub fn stat_at(
    t: &Theme,
    label: &str,
    value: impl Into<SharedString>,
    unit: &str,
    detail: Option<Div>,
    step: TypeStep,
) -> Div {
    stat_col(t, label, value, unit, step, if step.size < ty::X2XL.size { 4. } else { 6. }, detail)
}

pub fn detail_line(content: impl IntoElement) -> Div {
    div().h(px(ty::SM.line)).w_full().row().child(content)
}

pub fn baseline_lift(big: TypeStep, small: TypeStep) -> f32 {
    let from_bottom = |s: TypeStep| (s.line - s.size) / 2. + 0.2 * s.size;
    (from_bottom(big) - from_bottom(small)).max(0.)
}

pub fn duration_metric(t: &Theme, secs: Option<f64>, s: TypeStep, unit_step: TypeStep) -> Div {
    let Some(secs) = secs else { return text(s, t.text_primary).child("–") };
    let total = secs.max(0.0).round() as i64;
    let parts = if total < 60 {
        vec![(total.to_string(), "s")]
    } else if total < 3600 {
        vec![((total / 60).to_string(), "m"), (format!("{:02}", total % 60), "s")]
    } else {
        vec![((total / 3600).to_string(), "h"), (format!("{:02}", total / 60 % 60), "m")]
    };
    let lift = baseline_lift(s, unit_step);
    div().flex().items_end().gap(px(5.)).whitespace_nowrap().children(parts.into_iter().map(|(v, u)| {
        div()
            .flex()
            .items_end()
            .gap(px(1.))
            .child(text(s, t.text_primary).tnum().child(v))
            .child(text(unit_step, t.text_tertiary).pb(px(lift)).child(u))
    }))
}

pub fn kv(t: &Theme, key: &str, value: impl IntoElement) -> Div {
    div()
        .row()
        .justify_between()
        .gap(px(12.))
        .min_h(px(28.))
        .child(text(ty::SM, t.text_tertiary).flex_none().child(key.to_string()))
        .child(div().min_w_0().flex().justify_end().child(value))
}
