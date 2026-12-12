//! A run's training charts: losses, metrics, precision / recall, learning rate and throughput.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, KeyDownEvent, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{
    LOSS_EMA, RunDivExt, apply_loss_y, chart_card, epoch_tick, hover_bg, hover_cb, hstack, linear_top,
    resolved_opt_name, run_end, tnum_sm, two_col, vstack,
};
use crate::api::{Optimizer, Run, RunExt, RunStatus, time};
use crate::app::{FoloApp, act};
use crate::charts::{LineChart, Marker, Series, line_chart};
use crate::controls::tip;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

const CHARTS: [&str; 5] = ["run-map", "run-loss", "run-pr", "run-lr", "run-ips"];
const FIRST_CHART: &str = CHARTS[0];

/// User display toggles for the run charts and checkpoint CLI quick-copy block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunChartOpts {
    pub loss_smooth: bool,
    pub loss_log_y: bool,
    pub ckpt_cli_mode: super::export::CheckpointCliMode,
}

impl Default for RunChartOpts {
    fn default() -> Self {
        Self { loss_smooth: true, loss_log_y: true, ckpt_cli_mode: super::export::CheckpointCliMode::Val }
    }
}

impl FoloApp {
    pub(super) fn run_charts(
        &mut self,
        r: &Run,
        d: &crate::store::Derived,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let stale = self.store.run_is_stale(r);
        let live = !stale && r.status == RunStatus::Running;
        let end = run_end(r.status, stale);
        let trail = end.trailing();
        let (cursor, hover_on) = (self.chart_hover, self.chart_hover_on);
        let hover_of = move |id: &str| cursor_on(cursor, hover_on, id);
        let (split, map_title) = (self.eval_split(r), self.map_title(r));
        let total = self.run_x_total(r);
        let planned = total >= r.epochs as f32;

        let pr_conf = {
            let epochs: Vec<(f32, Option<f32>)> = self
                .ready_run_data(&r.id)
                .map(|x| {
                    x.metrics
                        .epochs
                        .iter()
                        .map(|e| {
                            (
                                e.epoch as f32,
                                operating_conf(e.val.best_f1_conf, e.val.precision, e.val.recall),
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            let xs: Vec<(f32, f32)> = epochs.iter().map(|e| (e.0, 0.)).collect();
            let at = hover_of("run-pr")
                .map_or_else(|| epochs.len().checked_sub(1), |f| crate::charts::nearest(&xs, total * f));
            at.and_then(|i| epochs[i].1)
        };

        let view = cx.entity().downgrade();
        let on_hover = |id: &'static str| {
            hover_cb(view.clone(), id, |this| (&mut this.chart_hover, &mut this.chart_hover_on))
        };

        let close_n = r.close_mosaic_epochs();
        let close_marker = Marker {
            x: r.epochs.saturating_sub(close_n) as f32,
            label: "close mosaic".into(),
            color: t.text_tertiary,
            lane: Some(0),
        };
        let spe = self.ready_run_data(&r.id).map_or(r.steps_per_epoch, |d| d.spe);
        let cursor_epoch: Rc<dyn Fn(f32) -> String> = Rc::new(move |x| epoch_at(x, spe));
        let base = |id: &'static str, series: Vec<Series>, height: f32| {
            let mut c = LineChart::new(id.to_string(), series);
            c.x_range = Some((0., total));
            c.hover = hover_of(id);
            c.on_hover = Some(on_hover(id));
            c.height = height;
            c.min_lanes = 1;
            c.x_int = true;
            c.x_name = "epoch";
            c.x_fmt = epoch_tick;
            c.cursor_fmt = Some(cursor_epoch.clone());
            c.markers = if close_n == 0 || close_n >= r.epochs {
                Vec::new()
            } else if id == "run-map" || id == "run-loss" {
                vec![close_marker.clone()]
            } else {
                vec![Marker { label: SharedString::default(), ..close_marker.clone() }]
            };
            c.readout = false;
            c.x_ticks = Some(6);
            c.ease_key = crate::charts::ease_key(&r.id);
            if live && planned {
                c.future = Some((r.epoch as f32, SharedString::default()));
            }
            c
        };

        let short = window.viewport_size().height < px(700.);
        let (primary_h, secondary_h) = if short { (128., 110.) } else { (220., 140.) };
        let (smooth_on, log_on) = (self.run_chart_opts.loss_smooth, self.run_chart_opts.loss_log_y);
        let ema = if smooth_on { LOSS_EMA } else { 0.0 };
        let (names, colors) = (["box", "cls", "dfl", "total"], t.loss_colors());
        let lead = if self.loss_parts[3] { 3 } else { (0..4).find(|&i| self.loss_parts[i]).unwrap_or(3) };
        let label_inks = [t.chart_text[1], t.chart_text[4], t.chart_text[3], t.text_primary];
        let loss_series: Vec<Series> = (0..4)
            .filter(|&i| self.loss_parts[i])
            .map(|i| {
                let s = Series::new(names[i], colors[i], d.loss[i].clone())
                    .smooth(ema)
                    .end(if i == lead { end } else { trail })
                    .end_label(label_inks[i]);
                match i {
                    1 => s.dashed(),
                    2 => s.dotted(),
                    3 => s.width(2.25),
                    _ => s,
                }
            })
            .collect();
        let loss_max = (0..4)
            .filter(|&i| self.loss_parts[i])
            .map(|i| d.loss_max[i])
            .filter(|v| v.is_finite())
            .fold(0f32, f32::max);
        let loss_min =
            (0..4).filter(|&i| self.loss_parts[i]).map(|i| d.loss_min[i]).fold(f32::INFINITY, f32::min);
        let mut loss = base("run-loss", loss_series, primary_h);
        apply_loss_y(&mut loss, log_on, loss_min, loss_max);
        loss.end_labels = true;

        let mut map = base(
            "run-map",
            vec![
                Series::new("mAP50-95", t.chart_series[0], d.map50_95.clone()).area().end(end).width(2.),
                Series::new("mAP50", t.chart_series[1], d.map50.clone()).width(1.5).dashed().end(trail),
            ],
            primary_h,
        );
        let map_max = series_max(&[&d.map50, &d.map50_95]);
        map.unit_max = Some(map_max);
        if live && planned {
            map.future = Some((
                r.epoch as f32,
                r.eta_s.map_or("remaining".into(), |s| format!("ETA {}", time::duration(s)).into()),
            ));
        }
        map.best = r.best.as_ref().map(|b| (b.epoch as f32, b.map50_95));
        if let Some((x, label)) =
            fail_mark(r.status == RunStatus::Failed, r.failed_epoch(), r.epoch, d.loss[3].last().map(|p| p.0))
        {
            let fail = Marker { x, label: label.into(), color: t.danger_text, lane: Some(0) };
            loss.markers.insert(0, fail.clone());
            map.markers.insert(0, fail);
        }

        let mut pr = base(
            "run-pr",
            vec![
                Series::new("precision", t.chart_series[2], d.precision.clone()).end(end),
                Series::new("recall", t.chart_series[3], d.recall.clone()).dashed().end(trail),
            ],
            secondary_h,
        );
        let pr_max = series_max(&[&d.precision, &d.recall]);
        pr.unit_max = Some(pr_max);

        let mut lr = base(
            "run-lr",
            vec![Series::new("lr", t.text_tertiary, d.lr.clone()).area().end(end)],
            secondary_h,
        );
        let top = (d.lr_max * 1.05).max(1e-4);
        let step = crate::charts::nice_step(top, 3);
        let lr_top = (top / step).ceil() * step;
        (lr.y_range, lr.pow_caption, lr.y_ticks) = (Some((0., lr_top)), false, 3);

        let mut ips = base(
            "run-ips",
            vec![Series::new("imgs/s", t.chart_series[4], d.ips.clone()).area().end(end)],
            secondary_h,
        );
        (ips.y_range, ips.y_ticks) = (Some((0., linear_top(d.ips_max, 3))), 3);

        let v = |id: &str, pts: &[(f32, f32)], fmt: &dyn Fn(f32) -> String| {
            crate::charts::value_at(pts, hover_of(id), 0., total).map(fmt)
        };
        let f3v = &|x: f32| format!("{x:.3}");
        let mpv = &|x: f32| fmt_score_on(x, crate::charts::domain::unit_top(map_max));
        let prv = &|x: f32| fmt_score_on(x, crate::charts::domain::unit_top(pr_max));
        let ipsv = &|x: f32| {
            if !x.is_finite() {
                "–".into()
            } else if x >= 100. {
                format!("{x:.0} imgs/s")
            } else {
                format!("{x:.1} imgs/s")
            }
        };

        let shown = self.loss_parts.iter().filter(|b| **b).count();
        let legend: Vec<AnyElement> = names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let (on, key, color) = (self.loss_parts[i], format!("loss-part-{name}"), colors[i]);
                let value = on
                    .then(|| {
                        if smooth_on {
                            v("run-loss", &crate::charts::smoothed(&d.loss[i], LOSS_EMA), f3v)
                        } else {
                            v("run-loss", &d.loss[i], f3v)
                        }
                    })
                    .flatten();
                let tip_txt = if on && shown == 1 {
                    "Keep at least one series visible"
                } else if on {
                    "Hide this series"
                } else {
                    "Show this series"
                };
                let el = hover_bg(
                    &t,
                    hstack(5.)
                        .id(SharedString::from(key.clone()))
                        .h(px(20.))
                        .px(px(6.))
                        .rounded(px(radius::SM)),
                )
                .tooltip(tip(tip_txt, None))
                .child(if on {
                    line_swatch(color, i == 1, i == 2, if i == 3 { 3. } else { 2. })
                } else {
                    div().w(px(10.)).h(px(6.)).rounded(px(2.)).border_1().border_color(color)
                })
                .child(
                    text(ty::SM, if on { t.text_secondary } else { t.text_tertiary }).child(name.to_string()),
                )
                .when_some(value, |d, val| d.child(tnum_sm(t.text_primary, val)));
                self.bind(
                    el,
                    &key,
                    radius::SM,
                    window,
                    cx,
                    act(move |this, _, cx| {
                        let n = this.loss_parts.iter().filter(|b| **b).count();
                        if !(this.loss_parts[i] && n == 1) {
                            this.loss_parts[i] = !this.loss_parts[i];
                        }
                        cx.notify();
                    }),
                )
                .into_any_element()
            })
            .collect();

        let plot = |spec: LineChart, validation: bool| {
            if spec.series.iter().any(|s| !s.points.is_empty()) {
                return line_chart(&t, spec);
            }
            let message = match (r.status.is_active(), validation) {
                (true, true) => "Waiting for the first validation.",
                (true, false) => "Waiting for training steps.",
                (false, true) => "No validation results recorded.",
                (false, false) => "No steps recorded for this metric.",
            };
            div()
                .h(px(spec.height))
                .flex()
                .items_center()
                .justify_center()
                .child(text(ty::BASE, t.text_secondary).child(message))
                .into_any_element()
        };
        let card = |title: &str, sub: &str, extra: AnyElement, chart: AnyElement| {
            panel(&t).grow_min0().child(chart_section(&t, title, sub, extra, chart, short))
        };
        let custom_card = |head: folo_ui::Div,
                           leg: AnyElement,
                           chart: AnyElement,
                           plot_pb: f32,
                           footer: Option<folo_ui::Div>| {
            let leg_row = div()
                .h(px(if short { 24. } else { 28. }))
                .px(px(16.))
                .pt(px(if short { 4. } else { 6. }))
                .flex()
                .items_center()
                .child(leg);
            chart_card(&t, head.when(short, |d| d.h(px(32.))), leg_row, chart, plot_pb, footer)
        };

        let loss_help = self.help_icon(
            "loss-ema-help",
            if smooth_on {
                "Lines and their values are an exponential moving average (0.98, about the last 50 steps) of per-step loss, as in Studio; the faint trace is raw"
            } else {
                "Showing raw per-step loss without smoothing"
            },
            window,
            cx,
        );
        let loss_legend =
            hstack(2.).id("loss-ema").ml(px(-6.)).children(legend).child(loss_help).into_any_element();
        let map_legend = hstack(12.)
            .child(legend_value(&t, "mAP50-95", t.chart_series[0], false, v("run-map", &d.map50_95, mpv)))
            .child(legend_value(&t, "mAP50", t.chart_series[1], true, v("run-map", &d.map50, mpv)))
            .when_some(r.best.as_ref(), |d, b| {
                d.child(best_legend(&t, format!("{} @ {}", mpv(b.map50_95), b.epoch)))
            })
            .into_any_element();
        let pr_legend = hstack(12.)
            .child(legend_value(&t, "precision", t.chart_series[2], false, v("run-pr", &d.precision, prv)))
            .child(legend_value(&t, "recall", t.chart_series[3], true, v("run-pr", &d.recall, prv)))
            .into_any_element();
        let lr_value =
            crate::charts::value_at(&d.lr, hover_of("run-lr"), 0., total).map(|x| lr_sci(x as f64));
        let lr_legend = legend_value(&t, "lr", t.text_tertiary, false, lr_value).into_any_element();
        let ips_legend = legend_value(&t, "throughput", t.chart_series[4], false, v("run-ips", &d.ips, ipsv))
            .into_any_element();

        let resolved = r.resolved.as_ref().map(|s| {
            let opt = resolved_opt_name(s.optimizer, "an unknown optimizer");
            let auto = if r.config.optimizer == Optimizer::Auto { " (auto)" } else { "" };
            let pct = format!("{:.2}", s.lrf * 100.);
            format!(
                "{opt}{auto} · {} to {}%",
                if s.cos_lr { "cosine" } else { "linear" },
                pct.trim_end_matches('0').trim_end_matches('.')
            )
        });
        let lr_caption = match (resolved, crate::charts::axis_pow(0., lr_top, 3)) {
            (Some(s), Some(p)) => format!("{s} · × 10{}", crate::charts::superscript(p)),
            (Some(s), None) => s,
            (None, Some(p)) => format!("per step · by epoch · × 10{}", crate::charts::superscript(p)),
            (None, None) => "per step · by epoch".into(),
        };
        let scale_label = if log_on { "log scale" } else { "linear scale" };
        let loss_caption = if smooth_on {
            match (
                v("run-loss", &d.loss[3], f3v),
                v("run-loss", &crate::charts::smoothed(&d.loss[3], LOSS_EMA), f3v),
            ) {
                (Some(raw), Some(smooth)) => format!("raw {raw} · smoothed {smooth} · {scale_label}"),
                _ => format!("{scale_label} · EMA 0.98"),
            }
        } else {
            v("run-loss", &d.loss[3], f3v).map_or_else(
                || format!("per step · {scale_label}"),
                |raw| format!("raw {raw} · {scale_label}"),
            )
        };

        let stack = window.viewport_size().width < px(1120.);
        let pair_a = stack && short;
        let row = |a: AnyElement, b: AnyElement, ga: f32, gb: f32| {
            two_col(a, b, ga.abs(), gb, stack && !(pair_a && ga < 0.), false)
        };
        let show_x_switch = r.epoch > 0 && self.run_x_so_far(r) < r.epochs as f32;
        let (x_switch, loss_smooth_seg, loss_scale_seg) = {
            let mut ui = self.ui_ctx(window, cx);
            let x_switch = show_x_switch.then(|| {
                let all = format!("All {}", r.epochs);
                ui.seg("run-x-fit", &["So far", &all], usize::from(planned), |this, i, _, _| {
                    this.run_x_fit = Some(i == 0)
                })
                .tooltip(tip("The x axis of every chart: the epochs trained, or the planned run", None))
                .into_any_element()
            });
            let smooth = ui
                .seg_bool("run-loss-smooth", ["Smooth", "Raw"], smooth_on, |this, on| {
                    this.run_chart_opts.loss_smooth = on
                })
                .tooltip(tip("EMA 0.98 smoothed curves or raw per-step loss", None));
            let scale = ui
                .seg_bool("run-loss-scale", ["Log", "Lin"], log_on, |this, on| {
                    this.run_chart_opts.loss_log_y = on
                })
                .tooltip(tip("Logarithmic or linear y axis for Training loss", None));
            (x_switch, smooth, scale)
        };
        let zoom = |q: &str, max: f32| {
            if crate::charts::domain::unit_zoomed(max) {
                format!("{q} · {}", crate::charts::domain::UNIT_ZOOM_NOTE)
            } else {
                q.into()
            }
        };
        let scoped = |id: &str, points: &[(f32, f32)], caption: &str| {
            inspection_caption(caption, points, cursor.is_some(), hover_of(id).map(|x| x * total), spe)
        };
        let map_caption = scoped(
            "run-map",
            &d.map50_95,
            &zoom(if cursor.is_some() { "validation" } else { "per epoch" }, map_max),
        );
        let loss_caption = scoped("run-loss", &d.loss[3], &loss_caption);
        let pr_caption = scoped("run-pr", &d.precision, &zoom(&pr_caption(pr_conf, split, true), pr_max));
        let lr_caption = scoped("run-lr", &d.lr, &lr_caption);
        let ips_caption = scoped("run-ips", &d.ips, "per step · images / sec");
        let map_footer = x_switch.is_some() || crate::charts::domain::unit_zoomed(map_max);
        let map_card = custom_card(
            panel_header(&t, map_title).min_w_0().child(
                hstack(12.)
                    .min_w_0()
                    .when(!map_footer, |d| {
                        d.child(text(ty::SM, t.text_tertiary).med().ellipsis().child(map_caption.clone()))
                    })
                    .children(x_switch),
            ),
            map_legend,
            plot(map, true),
            if map_footer { 4. } else { 6. },
            map_footer.then(|| text(ty::SM, t.text_tertiary).ellipsis().child(map_caption)),
        );
        let loss_card = custom_card(
            panel_header(&t, "Training loss").child(hstack(6.).child(loss_smooth_seg).child(loss_scale_seg)),
            loss_legend,
            plot(loss, false),
            4.,
            Some(text(ty::SM, t.text_tertiary).tnum().ellipsis().child(loss_caption)),
        );
        let even_primary = pair_a || window.viewport_size().width < px(1200.);
        let grid = vstack(16.)
            .child(row(
                map_card.into_any_element(),
                loss_card.into_any_element(),
                if even_primary { -0.5 } else { -0.6 },
                if even_primary { 0.5 } else { 0.4 },
            ))
            .child(row(
                card("Precision / Recall", &pr_caption, pr_legend, plot(pr, true)).into_any_element(),
                card("Learning rate", &lr_caption, lr_legend, plot(lr, false)).into_any_element(),
                0.6,
                0.4,
            ))
            .child(card("Throughput", &ips_caption, ips_legend, plot(ips, false)).into_any_element());

        let recorded = d.loss[3]
            .last()
            .map_or(0., |p| p.0)
            .max(d.map50_95.last().map_or(0., |p| p.0))
            .max(d.ips.last().map_or(0., |p| p.0));
        let end = (recorded / total.max(1.0)).clamp(0., 1.);
        let grid = grid.on_key_down(cx.listener(move |this, ev: &KeyDownEvent, _, cx| {
            let m = &ev.keystroke.modifiers;
            if m.control || m.alt || m.platform {
                return;
            }
            let by = match ev.keystroke.key.as_str() {
                "up" => -1,
                "down" => 1,
                _ => return,
            };
            this.chart_hover_on = Some(step_chart(this.chart_hover_on, by));
            this.chart_hover = Some(this.chart_hover.map_or(end, |c| c.min(end)));
            cx.stop_propagation();
            cx.notify();
        }));
        let charts = self.chart_group(
            "run-charts",
            1.0 / total.max(1.0),
            end,
            crate::controls::Cursor::Run,
            grid,
            window,
            cx,
        );
        if self.ring(&self.fh("run-charts", cx), window) {
            self.hint_keys("← → inspect · ↑ ↓ another chart · Shift ×10 · Home / End · PgUp / PgDn scroll the page · Esc clears");
        }
        charts
    }

    pub(super) fn run_x_total(&self, r: &Run) -> f32 {
        let fit = self.run_x_fit.unwrap_or(!(r.status.is_active() || r.status == RunStatus::Completed));
        x_total(fit, r.epochs, r.epoch, self.run_last_step_epoch(r))
    }

    fn run_x_so_far(&self, r: &Run) -> f32 {
        fitted_total(r.epoch, self.run_last_step_epoch(r))
    }
    fn run_last_step_epoch(&self, r: &Run) -> Option<u32> {
        self.ready_run_data(&r.id)?.metrics.steps.last().map(|s| s.epoch)
    }
}

/// A hovered legend follows the nearest recorded point. Neighbouring legends
/// still report their last measurement, even when their x axes are aligned.
fn inspection_caption(
    caption: &str,
    points: &[(f32, f32)],
    inspecting: bool,
    cursor_x: Option<f32>,
    steps_per_epoch: u64,
) -> String {
    if !inspecting || points.is_empty() {
        return caption.into();
    }
    match cursor_x {
        Some(x) => match crate::charts::nearest(points, x) {
            Some(i) => format!("Epoch {} · {caption}", epoch_at(points[i].0, steps_per_epoch)),
            None => caption.into(),
        },
        None => format!("Latest · {caption}"),
    }
}

fn cursor_on(cursor: Option<f32>, on: Option<&'static str>, id: &str) -> Option<f32> {
    cursor.filter(|_| on.unwrap_or(FIRST_CHART) == id)
}

fn step_chart(on: Option<&'static str>, by: isize) -> &'static str {
    let at = on.and_then(|on| CHARTS.iter().position(|c| *c == on)).unwrap_or(0) as isize;
    CHARTS[(at + by).clamp(0, CHARTS.len() as isize - 1) as usize]
}

fn series_max(series: &[&[(f32, f32)]]) -> f32 {
    series.iter().flat_map(|s| s.iter()).map(|p| p.1).filter(|v| v.is_finite()).fold(0., f32::max)
}

fn fail_mark(failed: bool, failed_epoch: u32, kept: u32, last_step_x: Option<f32>) -> Option<(f32, String)> {
    (failed && failed_epoch > 0)
        .then(|| (last_step_x.unwrap_or(kept as f32), format!("failed during epoch {failed_epoch}")))
}

fn epoch_at(x: f32, spe: u64) -> String {
    let spe = spe.max(1);
    format!("{}", ((f64::from(x) * spe as f64).round().max(0.) as u64).div_ceil(spe))
}

fn x_total(fit: bool, planned: u32, kept: u32, last_step_epoch: Option<u32>) -> f32 {
    if fit && (kept > 0 || last_step_epoch.is_some()) {
        fitted_total(kept, last_step_epoch)
    } else {
        planned.max(1) as f32
    }
}

fn fitted_total(kept: u32, last_step_epoch: Option<u32>) -> f32 {
    kept.max(last_step_epoch.unwrap_or(0)).max(1) as f32
}

#[cfg(test)]
mod tests {
    #[test]
    fn cursor_caption_distinguishes_the_inspected_epoch_from_the_latest_point() {
        let p = &[(1., 0.3), (2.25, 0.4)];
        let scope = |active, cursor| super::inspection_caption("loss", p, active, cursor, 4);
        assert_eq!(scope(false, None), "loss");
        assert_eq!(scope(true, None), "Latest · loss");
        assert_eq!(scope(true, Some(4.)), "Epoch 3 · loss");
        assert_eq!(scope(true, Some(1.2)), "Epoch 1 · loss");
        assert_eq!(super::inspection_caption("loss", &[], true, None, 4), "loss");
    }

    use super::super::{chart_hovered, log_range};
    use super::*;

    #[test]
    fn cursor_navigation_axes_extents_and_epoch_ticks() {
        let (cursor, on) = chart_hovered(None, "run-loss", Some(0.4)).unwrap();
        assert_eq!(cursor_on(cursor, on, "run-loss"), Some(0.4));
        for other in ["run-map", "run-pr", "run-lr", "run-ips"] {
            assert_eq!(cursor_on(cursor, on, other), None, "{other}");
        }
        let (cursor, on) = chart_hovered(on, "run-map", Some(0.7)).unwrap();
        assert_eq!(chart_hovered(on, "run-loss", None), None);
        assert_eq!((cursor_on(cursor, on, "run-map"), cursor_on(cursor, on, "run-loss")), (Some(0.7), None));
        assert_eq!(chart_hovered(on, "run-map", None), Some((None, None)));
        assert_eq!(
            (cursor_on(Some(0.5), None, "run-map"), cursor_on(Some(0.5), None, "run-lr")),
            (Some(0.5), None)
        );

        for (cur, by, want) in [
            (None, 1, "run-loss"),
            (Some("run-loss"), 1, "run-pr"),
            (Some("run-pr"), 1, "run-lr"),
            (Some("run-lr"), 1, "run-ips"),
            (Some("run-ips"), 1, "run-ips"),
            (Some("run-ips"), -1, "run-lr"),
            (None, -1, "run-map"),
        ] {
            assert_eq!(step_chart(cur, by), want);
        }
        assert_eq!(series_max(&[&[(1., 0.2), (2., f32::NAN), (3., 0.6)], &[(1., 0.4)]]), 0.6);
        assert_eq!(series_max(&[]), 0.);

        for (k, l, w) in [(2, Some(3), 3.), (2, Some(2), 2.), (2, None, 2.), (0, None, 1.)] {
            assert_eq!(fitted_total(k, l), w);
        }
        for (fit, plan, k, l, w) in [
            (true, 4, 0, None, 4.),
            (true, 4, 2, None, 2.),
            (true, 4, 2, Some(3), 3.),
            (false, 4, 2, None, 4.),
        ] {
            assert_eq!(x_total(fit, plan, k, l), w);
        }
        assert_eq!(fail_mark(true, 0, 0, None), None);
        assert_eq!(fail_mark(true, 2, 1, Some(21. / 12.)), Some((21. / 12., "failed during epoch 2".into())));
        assert_eq!(fail_mark(true, 2, 1, None), Some((1., "failed during epoch 2".into())));
        assert_eq!(fail_mark(false, 2, 1, Some(1.5)), None);

        let x = |step: u64, spe: u64| step as f32 / spe as f32;
        for (s, spe, w) in [
            (4, 12, "1"),
            (17, 12, "2"),
            (24, 12, "2"),
            (25, 12, "3"),
            (1, 20_000, "1"),
            (20_000, 20_000, "1"),
            (20_001, 20_000, "2"),
        ] {
            assert_eq!(epoch_at(x(s, spe), spe), w);
        }
        for spe in [1u64, 7, 12, 1_000, 20_000] {
            for e in 1..=300u64 {
                let end = e * spe;
                assert_eq!(epoch_at(x(end, spe), spe), e.to_string());
                assert_eq!(epoch_at(x(end + 1, spe), spe), (e + 1).to_string());
                if spe > 1 {
                    assert_eq!(epoch_at(x(end - 1, spe), spe), e.to_string());
                }
            }
        }
        for (val, w) in [(3., "3"), (0., "0"), (-0., "0")] {
            assert_eq!(epoch_at(val, 12), w);
        }
        for (val, w) in [(0., "0"), (-0., "0"), (3., "3"), (0.1 * 30., "3")] {
            assert_eq!(epoch_tick(val), w);
        }

        let (a, b) = log_range(1e-4, 1e-4);
        assert!(a <= 1e-4 && 1e-4 < b && b >= a * 2.);
        assert_eq!((log_range(0.3, 6.), log_range(f32::INFINITY, 0.)), ((0.25, 8.), (0.5, 4.)));
        for (hi, ticks) in [(0., 4), (-2., 4), (f32::NAN, 4), (f32::INFINITY, 3)] {
            assert_eq!(linear_top(hi, ticks), 1.0);
        }
        let top = linear_top(115., 4);
        assert!((115. * 1.05..=160.).contains(&top), "got {top}");
        let ips_top = linear_top(700., 3);
        let step = crate::charts::nice_step(ips_top, 3);
        assert!(ips_top >= 700. && ((ips_top / step) - (ips_top / step).round()).abs() < 1e-4);
    }
}
