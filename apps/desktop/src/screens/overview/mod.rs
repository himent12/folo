//! Overview: the live run, the machine, recent runs, best models and datasets at a glance.

mod activity;
mod datasets;
mod getting_started;
mod idle;
mod live;
mod page;
mod tables;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{Div, InteractiveElement, ParentElement, SharedString, Styled, px};

use crate::api::SystemInfo;
use crate::theme::{Theme, radius};
use crate::ui::{LayoutExt, bytes};

#[cfg(test)]
pub(crate) use datasets::card_facts;
pub(crate) use datasets::dataset_problem;

pub(in crate::screens) use crate::screens::kit;
pub(super) use kit::*;

pub(super) fn ov_panel(t: &Theme) -> Div {
    panel_col(t).grow()
}
pub(super) fn ov_table_head(t: &Theme) -> Div {
    hstack(12.).h(px(32.)).px(px(16.)).bg(t.bg_hover).rule_b(t)
}
pub(super) fn ov_table_row(t: &Theme, key: &str, focus_text: Option<String>) -> S {
    hstack(12.)
        .id(SharedString::from(key.to_string()))
        .when_some(focus_text, |d, s| d.child(crate::controls::focus_tip(t, s, 36.)))
        .h(px(36.))
        .mx(px(4.))
        .px(px(12.))
        .rounded(px(radius::MD))
        .click_bg(t)
}
pub(super) fn mem_meter_data(s: &SystemInfo) -> (f32, String) {
    let frac = s.memory.used_bytes as f32 / s.memory.total_bytes.max(1) as f32;
    let ((used, _), (total, unit)) = (bytes(s.memory.used_bytes), bytes(s.memory.total_bytes));
    (frac, format!("{used} / {total} {unit}"))
}
