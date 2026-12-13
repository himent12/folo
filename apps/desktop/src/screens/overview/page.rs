//! The Overview page's layout, and its hero chart's height.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div, px};

use super::{ScreenDivExt, row, vstack, w_fix};
use crate::api::RunStatus;
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::screens::page_header;
use crate::theme::{size, theme, ty};
use crate::ui::*;

impl FoloApp {
    pub fn overview(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let n_ds = self.store.datasets.ready().map(Vec::len);
        let n_models = self.store.models.ready().map(Vec::len);
        let n_live =
            self.store.runs.ready().map(|r| r.iter().filter(|r| r.status == RunStatus::Running).count());
        let subtitle = match (n_ds, n_models, n_live) {
            (Some(d), Some(m), _) if self.store.health.error().is_some() => {
                format!("Last known · {} · {}", plural(d, "dataset"), plural(m, "model"))
            }
            (Some(0), Some(0), Some(0)) if self.store.runs.ready().is_some_and(Vec::is_empty) => {
                "Your workspace is ready for its first dataset.".into()
            }
            (Some(d), Some(m), Some(l)) => {
                let live = match l {
                    0 => "nothing training".into(),
                    1 => "1 run training".into(),
                    n => format!("{n} runs training"),
                };
                format!("{} · {} · {live}", plural(d, "dataset"), plural(m, "model"))
            }
            _ if self.store.runs.error().is_some() => {
                format!("Not connected · {}", self.store.api.describe())
            }
            _ if self.store.models.error().is_some() || self.store.datasets.error().is_some() => {
                "Some data didn't load · retry in its panel".into()
            }
            _ if self.store.health.is_loading() => "Connecting…".into(),
            _ => "Loading…".into(),
        };
        let no_ds = self.store.datasets.ready().is_some_and(Vec::is_empty);
        let blocked = if self.store.runs.error().is_some() {
            Some("Connect to folo serve first")
        } else if no_ds {
            Some("Add a dataset first")
        } else if self.store.datasets.error().is_some() {
            Some("Datasets didn't load · retry on the Datasets page")
        } else if self.store.datasets.ready().is_none() {
            Some("Loading datasets…")
        } else {
            None
        };
        let nothing_yet = no_ds
            && self.store.runs.ready().is_some_and(Vec::is_empty)
            && self.store.models.ready().is_some_and(Vec::is_empty);
        let pending = [
            self.store.runs.ready().is_none() && self.store.runs.error().is_none(),
            self.store.models.ready().is_none() && self.store.models.error().is_none(),
            self.store.datasets.ready().is_none() && self.store.datasets.error().is_none(),
        ]
        .contains(&true);
        let actions = if nothing_yet || pending || self.store.runs.error().is_some() {
            Vec::new()
        } else {
            let open_blocked = self.open_image_blocked();
            let mut ui = self.kit(window, cx);
            let open = ui
                .opt_tip(
                    "ov-open",
                    "Open image",
                    Btn::Secondary,
                    Some("icons/image-up.svg"),
                    open_blocked,
                    ("Run a model on an image", Some("Ctrl O")),
                    |this, w, cx| this.pick_image(w, cx),
                )
                .h(px(size::CONTROL_LG))
                .into_any_element();
            let new_run = ui
                .opt_tip(
                    "ov-new",
                    "New run",
                    Btn::Primary,
                    Some("icons/plus.svg"),
                    blocked,
                    ("Start training", Some("Ctrl N")),
                    |this, w, cx| this.open_new_run(None, w, cx),
                )
                .h(px(size::CONTROL_LG))
                .into_any_element();
            vec![open, new_run]
        };
        let header =
            page_header(&t, "Overview", text(ty::BASE, t.text_secondary).ellipsis().child(subtitle), actions);

        if let Some(e) = self.store.runs.error().cloned() {
            let err = self.error_panel(&e, "ov-retry", window, cx);
            let body = vstack(16.).max_w(px(1040.)).w_full().mx_auto().child(err).when(
                e.code == "server_unreachable"
                    && !e.is_bad_address()
                    && self.store.unreachable()
                    && !self.store.bad_address(),
                |d| d.child(self.server_help(window, cx)),
            );
            return self.page_frame(&t, header, body, cx);
        }
        self.ensure_overview_work(false, cx);
        let activity = self.overview_work(window, cx);
        if nothing_yet {
            // A cloud instance can still be billing after the final run is removed.
            let body = vstack(16.).children(activity).child(self.getting_started(window, cx));
            return self.page_frame(&t, header, body, cx);
        }
        let live = self.store.live_run().cloned();
        let hero = match &live {
            Some(r) => self.live_panel(r, window, cx),
            None => self.idle_panel(window, cx),
        };
        let strip = (live.is_none() && !self.store.runs.is_loading()).then(|| self.system_strip(cx));
        let recent = self.recent_runs(window, cx);
        let models = self.top_models(window, cx);
        let datasets = self.dataset_strip(window, cx);
        let body = vstack(16.)
            .child(div().flex().child(hero))
            .when_some(strip, |d, s| d.child(s))
            .children(activity)
            .map(|d| {
                if !self.tables_beside(window) {
                    d.child(div().flex().child(recent)).child(div().flex().child(models))
                } else {
                    d.child(
                        row(COLUMN_GAP)
                            .child(div().grow().flex().child(recent))
                            .child(w_fix(self.side_w(window)).flex().child(models)),
                    )
                }
            })
            .child(datasets);
        self.page_frame(&t, header, body, cx)
    }

    /// Whether the page has two columns: Recent runs beside Best models, and the live run's KPI
    /// block beside its chart. From 1280 px.
    pub(super) fn tables_beside(&self, window: &Window) -> bool {
        two_columns(window)
    }

    /// The one-third column's width (Best models), in whole pixels.
    pub(super) fn side_w(&self, window: &Window) -> f32 {
        side_width(self.content_width(window))
    }

    /// Recent runs' width: the two thirds beside Best models, or the content when they stack.
    pub(super) fn main_w(&self, window: &Window) -> f32 {
        let content = self.content_width(window);
        if self.tables_beside(window) { content - COLUMN_GAP - self.side_w(window) } else { content }
    }
}

const COLUMN_GAP: f32 = 16.;
const SIDE_MIN: f32 = 380.;

/// Best models' column in a row `content` wide: a third of it, at least `SIDE_MIN`, in whole
/// pixels. Recent runs takes the rest.
pub(super) fn side_width(content: f32) -> f32 {
    ((content - COLUMN_GAP) / 3.).floor().max(SIDE_MIN)
}

/// Whether the Overview has two columns (UNIFIED.md §4: from 1280 px).
pub(super) fn two_columns(window: &Window) -> bool {
    window.viewport_size().width >= px(1280.)
}

/// The Overview hero chart's plot height. The skeleton and the live card share it.
pub(super) fn hero_height(window: &Window) -> f32 {
    let v = window.viewport_size();
    if v.height < px(700.) {
        136.
    } else if v.width >= px(1600.) && v.height >= px(960.) {
        216.
    } else {
        180.
    }
}
