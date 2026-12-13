//! The panel shown while nothing trains, and the machine at a glance.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{AnyElement, Context, Hsla, IntoElement, ParentElement, SharedString, Styled, Window, div, px};

use super::page::{hero_height, two_columns};
use super::{ScreenDivExt, hstack, mem_meter_data, sm, sm_tnum, vstack};
use crate::app::{FoloApp, Route};
use crate::theme::theme;
use crate::ui::*;

impl FoloApp {
    pub(super) fn idle_panel(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        if self.store.runs.is_loading() {
            let hero_h = hero_height(window);
            let pad_y = if hero_h < 120. { 12. } else { 16. };
            let chart = vstack(4.)
                .child(div().h(px(20.)).w(px(120.)).child(skeleton(&t, "hero-chart-title")))
                .child(div().mt(px(2.)).h(px(18.)).w(px(220.)).child(skeleton(&t, "hero-chart-legend")))
                .child(div().h(px(hero_h + 10.)).child(skeleton(&t, "hero-chart")));
            let sk = |k: String| skeleton(&t, k);
            let body = if two_columns(window) {
                div()
                    .flex()
                    .child(div().w(px(self.side_w(window) - 1.)).flex_none().grid().grid_cols(2).children(
                        (0..4).map(|c| {
                            div()
                                .min_w_0()
                                .h(px(72. + 2. * pad_y))
                                .pad_xy(16., pad_y)
                                .when(c % 2 == 1, |d| d.border_l_1())
                                .when(c >= 2, |d| d.border_t_1())
                                .border_color(t.line_subtle)
                                .child(sk(format!("hero-kpi-{c}")))
                        }),
                    ))
                    .child(chart.grow().pad_xy(16., pad_y).rule_l(&t))
            } else {
                vstack(if hero_h < 120. { 8. } else { 16. })
                    .pad_xy(16., pad_y)
                    .child(div().grid().grid_cols(4).children((0..4).map(|c| {
                        div()
                            .min_w_0()
                            .h(px(72.))
                            .pr(px(16.))
                            .when(c > 0, |d| d.rule_l(&t).pl(px(16.)))
                            .child(sk(format!("hero-kpi-{c}")))
                    })))
                    .child(chart.flex_1().mx(px(-16.)).px(px(16.)).pt(px(pad_y)).rule_t(&t))
            };
            return panel(&t)
                .flex_1()
                .flex()
                .flex_col()
                .child(
                    hstack(0.)
                        .h(px(52.))
                        .px(px(16.))
                        .child(div().w(px(260.)).h(px(18.)).child(skeleton(&t, "hero-title"))),
                )
                .child(div().h(px(3.)).bg(t.bg_active))
                .child(body)
                .child(hstack(24.).h(px(40.)).px(px(16.)).rule_t(&t).children(
                    (0..3).map(|i| div().w(px(150.)).h(px(10.)).child(sk(format!("hero-meter-{i}")))),
                ))
                .into_any_element();
        }
        let has_ds = self.store.datasets.ready().is_some_and(|d| !d.is_empty());
        let ds_failed = self.store.datasets.error().is_some();
        let (title, body) = if has_ds {
            ("Nothing is training", "Start a run to watch loss, mAP and throughput update live here.")
        } else if ds_failed {
            ("Nothing is training", "The datasets didn't load: the Datasets panel below says why.")
        } else {
            (
                "No datasets yet",
                "Register a YOLO or COCO folder, or generate a synthetic shapes dataset to try FOLO end to end.",
            )
        };
        let mut ui = self.kit(window, cx);
        let action = (!ds_failed).then(|| {
            if has_ds {
                ui.pri("ov-empty-new", "New run", Some("icons/plus.svg"), |this, w, cx| {
                    this.open_new_run(None, w, cx)
                })
            } else {
                ui.pri("ov-empty-ds", "Add dataset", Some("icons/plus.svg"), |this, w, cx| {
                    this.navigate(Route::Datasets, w, cx);
                    this.add_dataset_folder(w, cx);
                })
            }
        });
        panel(&t)
            .flex_1()
            .flex()
            .items_center()
            .justify_center()
            .child(
                empty_state(
                    &t,
                    if has_ds || ds_failed { "icons/activity.svg" } else { "icons/images.svg" },
                    title,
                    body,
                    Tone::Neutral,
                )
                .children(action),
            )
            .into_any_element()
    }

    pub(super) fn system_strip(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let Some(s) = self.store.system.ready().cloned() else {
            let Some(e) = self.store.system.error() else {
                return panel(&t).h(px(48.)).child(skeleton(&t, "sys-strip")).into_any_element();
            };
            let what = if e.code == "server_unreachable" {
                "Server unreachable: no live CPU, memory or GPU figures"
            } else {
                "System figures didn't load"
            };
            return panel(&t)
                .h(px(48.))
                .px(px(16.))
                .flex()
                .items_center()
                .gap(px(8.))
                .child(icon("icons/circle-alert.svg", 14., t.text_tertiary))
                .child(sm(t.text_secondary, what))
                .into_any_element();
        };
        if self.store.health.error().is_some() {
            return sm(t.text_tertiary, "Hardware readings unavailable while disconnected")
                .into_any_element();
        }
        let cell_base = || hstack(10.).grow().px(px(16.));
        let cell = |label: SharedString, value: String, frac: f32, color: Hsla| {
            cell_base()
                .child(sm(t.text_secondary, label).min_w_0().ellipsis())
                .child(div().flex_1().min_w(px(36.)).child(progress(&t, frac, color, 4.)))
                .child(sm_tnum(t.text_primary, value).flex_none().nw())
        };
        let mut row = hstack(0.).h(px(48.));
        if let Some(g) = s.gpus.first() {
            row = row
                .child(match g.util {
                    Some(u) => cell(
                        gpu_label(g).into(),
                        format!("{:.0}% load", u * 100.),
                        u,
                        if u > 0.95 { t.warning_solid } else { t.text_tertiary },
                    ),
                    None => cell_base()
                        .child(sm(t.text_secondary, gpu_label(g)).min_w_0().ellipsis().flex_1())
                        .child(sm(t.text_tertiary, "Load —").flex_none().nw()),
                })
                .child(vline(&t));
        }
        let (mem, mem_text) = mem_meter_data(&s);
        row = row
            .child(cell("CPU".into(), format!("{:.0}%", s.cpu.util * 100.), s.cpu.util, t.text_tertiary))
            .child(vline(&t))
            .child(cell("Memory".into(), mem_text, mem, t.text_tertiary));
        panel(&t).child(row).into_any_element()
    }
}
