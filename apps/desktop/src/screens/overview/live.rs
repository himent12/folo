//! The live run panel, with the machine's meters as its footer.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, FontWeight, Hsla, IntoElement, ParentElement, SharedString, Styled, Window, div, px,
};

use super::page::{hero_height, two_columns};
use super::{ScreenDivExt, col, hstack, mem_meter_data, ov_panel, sm, sm_tnum, vstack};
use crate::api::{Run, RunExt, time};
use crate::app::{FoloApp, Route, act};
use crate::charts::{End, LineChart, Series, line_chart};
use crate::theme::{theme, ty};
use crate::ui::*;

// Match Studio's liveHorizon: step the right edge through 5, 10, 20, 50, … so the
// chart stays legible without rescaling after every point.
fn live_extent(observed: u32, planned: u32) -> u32 {
    let need = observed.max(5);
    let mut unit = 1u32;
    loop {
        for step in [1, 2, 5] {
            let edge = unit.saturating_mul(step);
            if edge >= need {
                return edge.min(planned.max(1));
            }
        }
        unit = unit.saturating_mul(10);
    }
}

impl FoloApp {
    pub(super) fn live_panel(&mut self, r: &Run, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let stale = self.store.run_is_stale(r);
        let eta = if stale { None } else { r.eta_s };
        let hero_h = hero_height(window);
        let (card_pad, card_pad_y) = (16., if hero_h < 140. { 12. } else { 16. });
        let t = theme(cx);
        self.ensure_run_data(&r.id, cx);
        let id = r.id.clone();
        let open = self.quiet_link(
            "ov-dash",
            "Open run",
            window,
            cx,
            act(move |this, w, cx| this.navigate(Route::Run(id.clone()), w, cx)),
        );
        let run_ready = self.store.run_data.get(&r.id).and_then(|l| l.ready());
        let data = run_ready.map(|d| (d.derived(), d.last_step().cloned(), d.last_epoch().cloned()));
        let observed = run_ready.map_or(0, |d| {
            let epoch = d.last_epoch().map_or(0, |e| e.epoch);
            epoch.max(d.last_step().map_or(0, |s| s.epoch))
        });
        let extent = live_extent(observed, r.epochs);
        let fit = self.run_x_fit.unwrap_or(true);
        let total = if fit { extent } else { r.epochs.max(1) } as f32;
        let recent_ips = run_ready.map(|d| d.recent_ips(120)).unwrap_or_default();
        let best = r.best;
        let ips_avg =
            (!recent_ips.is_empty()).then(|| recent_ips.iter().sum::<f32>() / recent_ips.len() as f32);
        let ips_latest = recent_ips.last().copied();
        let elapsed = if stale {
            Some("Awaiting update".to_owned())
        } else {
            crate::screens::runs::duration_of(r, self.store.api.now())
                .map(|d| format!("{} elapsed", time::duration(d)))
        };
        let (chart, legend_el, ips, map_now) = match data {
            Some((d, step, _)) if d.map50_95.is_empty() && d.map50.is_empty() => (
                div()
                    .h(px(hero_h + 16.))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        text(ty::BASE, t.text_secondary)
                            .child("Accuracy appears after the first validation."),
                    )
                    .into_any_element(),
                div().into_any_element(),
                step.map(|s| s.imgs_per_s).filter(|v| v.is_finite()).or(ips_latest),
                None,
            ),
            Some((d, step, epoch)) => {
                let (hover, view) = (self.chart_hover, cx.entity().downgrade());
                let on_hover: crate::charts::HoverFn = Rc::new(move |f, _, cx| {
                    view.update(cx, |this, cx| {
                        if this.chart_hover != f {
                            this.chart_hover = f;
                            cx.notify();
                        }
                    })
                    .ok();
                });
                let unit_max = d
                    .map50
                    .iter()
                    .chain(d.map50_95.iter())
                    .map(|p| p.1)
                    .filter(|v| v.is_finite())
                    .fold(0., f32::max);
                let top = crate::charts::domain::unit_top(unit_max);
                let map = LineChart {
                    x_range: Some((0., total)),
                    x_int: true,
                    ease_key: crate::charts::ease_key(&r.id),
                    x_fmt: |v| format!("{v:.0}"),
                    unit_max: Some(unit_max),
                    min_lanes: 1,
                    height: hero_h + 16. + if hero_h < 140. { 0. } else { 16. },
                    hover,
                    on_hover: Some(on_hover),
                    x_name: "epoch",
                    readout: false,
                    future: (!stale).then(|| {
                        (
                            (r.epoch as f32).min(total),
                            eta.map_or(SharedString::default(), |s| {
                                format!("ETA {}", time::duration(s)).into()
                            }),
                        )
                    }),
                    best: best.as_ref().map(|b| (b.epoch as f32, b.map50_95)),
                    ..LineChart::new(
                        "ov-map",
                        vec![
                            Series::new("mAP50-95", t.chart_series[0], d.map50_95.clone())
                                .area()
                                .width(2.)
                                .live(!stale),
                            Series::new("mAP50", t.chart_series[1], d.map50.clone())
                                .width(1.5)
                                .dashed()
                                .end(End::Done),
                        ],
                    )
                };
                let sv = |x: f32| fmt_score_on(x, top);
                let v = |pts: &[(f32, f32)]| crate::charts::value_at(pts, hover, 0., total).map(sv);
                let legend_el = hstack(12.)
                    .when_some(epoch.as_ref().filter(|_| hover.is_none()), |d, e| {
                        d.child(sm_tnum(t.text_tertiary, format!("Latest · ep {}", e.epoch)))
                    })
                    .child(legend_value(&t, "mAP50-95", t.chart_series[0], false, v(&d.map50_95)))
                    .child(legend_value(&t, "mAP50", t.chart_series[1], true, v(&d.map50)))
                    .children(
                        best.as_ref().map(|b| best_legend(&t, format!("{} @ {}", sv(b.map50_95), b.epoch))),
                    )
                    .into_any_element();
                let last = d.map50_95.last().map_or(0., |p| p.0);
                let chart = self.chart_group(
                    "ov-chart",
                    1. / total.max(1.),
                    (last / total.max(1.)).clamp(0., 1.),
                    crate::controls::Cursor::Run,
                    div().child(line_chart(&t, map)),
                    window,
                    cx,
                );
                (
                    chart,
                    legend_el,
                    step.map(|s| s.imgs_per_s).filter(|v| v.is_finite()).or(ips_latest),
                    epoch.map(|e| e.val.map50_95),
                )
            }
            None => (
                div().h(px(hero_h + 16.)).child(skeleton(&t, "ov-charts")).into_any_element(),
                div().into_any_element(),
                None,
                None,
            ),
        };
        let best_line =
            best.map(|b| format!("best {} @ {}", fmt_score(b.map50_95), b.epoch)).unwrap_or_default();
        let block = two_columns(window);
        let value_size = if block { KPI_HEADLINE } else { KPI_VALUE };
        let icons = ["icons/repeat.svg", "icons/target.svg", "icons/gauge.svg", "icons/clock.svg"];
        let tile = |i: usize, label: &str, value: AnyElement, detail: Option<String>| {
            div()
                .min_w_0()
                .pl(px(card_pad))
                .when(block, |d| {
                    d.flex()
                        .flex_col()
                        .justify_center()
                        .pr(px(card_pad))
                        .py(px(card_pad_y))
                        .when(i % 2 == 1, |d| d.border_l_1())
                        .when(i >= 2, |d| d.border_t_1())
                        .border_color(t.line_subtle)
                })
                .when(!block && i > 0, |d| d.rule_l(&t))
                .child(
                    vstack(if block { 8. } else { 4. })
                        .min_w_0()
                        .child(
                            hstack(6.)
                                .child(icon(icons[i], 14., t.text_secondary))
                                .child(kpi_label(&t, label)),
                        )
                        .child(value)
                        .when_some(detail, |d, s| d.child(kpi_note(&t).child(s))),
                )
        };
        let kpis = div()
            .w_full()
            .grid()
            .grid_cols(if block { 2 } else { 4 })
            .when(block, |d| d.flex_1().grid_rows(2))
            .child(tile(
                0,
                "Epoch",
                metric(&t, r.epoch.to_string(), &format!("/ {}", r.epochs), value_size, KPI_UNIT)
                    .into_any_element(),
                Some(format!("{}% complete", r.progress_percent())),
            ))
            .child(tile(
                1,
                if stale { "mAP50-95 · last" } else { "mAP50-95 · latest" },
                text(value_size, t.text_primary).tnum().child(latest_score(map_now)).into_any_element(),
                Some(best_line),
            ))
            .child(tile(
                2,
                if stale { "Last throughput" } else { "Throughput" },
                metric(&t, ips.map_or("–".into(), |v| format!("{v:.0}")), "img/s", value_size, KPI_UNIT)
                    .into_any_element(),
                ips_avg.map(|a| format!("avg {a:.0}")),
            ))
            .child(tile(
                3,
                "Time left",
                duration_metric(&t, eta, value_size, KPI_UNIT).into_any_element(),
                elapsed,
            ));
        let footer = if stale { None } else { self.system_footer(cx) };
        let range = (observed > 0 && observed < r.epochs).then(|| {
            let all = format!("All {}", r.epochs);
            self.kit(window, cx)
                .seg_bool("ov-x-fit", ["So far", &all], fit, |this, fit| {
                    this.run_x_fit = Some(fit);
                    this.chart_hover = None;
                })
                .into_any_element()
        });
        let section =
            chart_section(&t, self.map_title(r), "by epoch", range, legend_el, chart, hero_h < 140.);
        ov_panel(&t)
            .child(
                hstack(10.)
                    .h(px(52.))
                    .px(px(16.))
                    .child(
                        text(ty::LG, t.text_primary)
                            .font_weight(FontWeight::SEMIBOLD)
                            .flex_shrink()
                            .min_w(px(80.))
                            .ellipsis()
                            .child(r.name.clone()),
                    )
                    .child(status_badge(&t, r, &r.id, stale))
                    .child(div().grow().overflow_hidden().child(self.run_subtitle(
                        &t,
                        r,
                        ty::SM,
                        t.text_tertiary,
                        "hero",
                    )))
                    .child(open),
            )
            .child(div().h(px(4.)).bg(t.bg_active).child(
                div().h_full().w(folo_ui::relative(r.progress().clamp(0., 1.))).bg(if stale {
                    t.text_tertiary
                } else {
                    t.accent_fill()
                }),
            ))
            .map(|d| {
                if block {
                    d.child(
                        div()
                            .w_full()
                            .flex()
                            .child(col().w(px(self.side_w(window) - 1.)).flex_none().child(kpis))
                            .child(div().grow().rule_l(&t).child(section)),
                    )
                } else {
                    d.child(div().w_full().py(px(card_pad_y)).child(kpis))
                        .child(div().w_full().min_w_0().rule_t(&t).child(section))
                }
            })
            .children(footer)
            .into_any_element()
    }

    fn system_footer(&mut self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let t = theme(cx);
        let s = self.store.system.ready()?.clone();
        let meter = |glyph, label: SharedString, value: String, frac: f32, color: Hsla| {
            hstack(8.)
                .flex_none()
                .child(icon(glyph, 14., t.text_tertiary))
                .child(sm(t.text_secondary, label).nw())
                .child(div().w(px(48.)).child(progress(&t, frac, color, 4.)))
                .child(sm_tnum(t.text_primary, value).nw())
        };
        let mut row = div()
            .min_h(px(40.))
            .pad_xy(16., 8.)
            .flex()
            .flex_wrap()
            .items_center()
            .gap_x(px(24.))
            .justify_between()
            .gap_y(px(6.))
            .rule_t(&t);
        if let Some(g) = s.gpus.first() {
            row = row.child(match g.util {
                Some(u) => meter(
                    "icons/microchip.svg",
                    gpu_label(g).into(),
                    format!("{:.0}% load", u * 100.),
                    u,
                    if u > 0.95 { t.warning_solid } else { t.text_tertiary },
                )
                .into_any_element(),
                None => sm(t.text_tertiary, gpu_label(g)).nw().into_any_element(),
            });
        }
        let (mem, mem_text) = mem_meter_data(&s);
        row = row
            .child(meter(
                "icons/cpu.svg",
                format!("CPU · {} threads", s.cpu.threads).into(),
                format!("{:.0}%", s.cpu.util * 100.),
                s.cpu.util,
                t.text_tertiary,
            ))
            .child(meter("icons/layers.svg", "Memory".into(), mem_text, mem, t.text_tertiary));
        Some(row.into_any_element())
    }
}

fn latest_score(v: Option<f32>) -> String {
    v.map_or("–".into(), fmt_score)
}

#[cfg(test)]
mod tests {
    use super::live_extent;

    #[test]
    fn overview_range_is_stable_and_stops_at_the_training_budget() {
        for (observed, planned, expected) in [
            (0, 100, 5),
            (5, 100, 5),
            (6, 100, 10),
            (16, 100, 20),
            (38, 100, 50),
            (51, 74, 74),
            (2, 3, 3),
            (301, 10_000, 500),
            (0, 0, 1),
            (u32::MAX, u32::MAX, u32::MAX),
        ] {
            assert_eq!(live_extent(observed, planned), expected);
        }
    }
}
