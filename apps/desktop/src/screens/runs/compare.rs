//! Side-by-side Multi-Run Compare screen (`Route::RunCompare`): overlaid mAP & training loss
//! curves, selectable baseline, per-run chip isolation, and hyperparameter diff table.

use std::rc::Rc;
use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Hsla, InteractiveElement, IntoElement, ParentElement, StatefulInteractiveElement,
    Styled, Window, div, px,
};

use super::compare_data::{
    CompareMapMetric, CompareXAxis, LossSeriesCacheKey, RUN_COMPARE_MAX, build_loss_points, build_map_points,
    default_compare_runs, reconcile_compare_runs, same_dataset, shared_x_max,
};
use super::{
    LOSS_EMA, RunDivExt, apply_loss_y, chart_card, epoch_tick, hover_cb, hstack, hwrap, run_end, vstack,
};
use crate::api::Run;
use crate::app::{FoloApp, Route};
use crate::charts::{LineChart, Series, line_chart};
use crate::controls::tip;
use crate::screens::{detail_header, loading_rows, page_header};
use crate::theme::{Theme, alpha, radius, theme, ty};
use crate::ui::*;

const RUN_SLOTS: [usize; 4] = [0, 1, 2, 4];

pub(super) fn run_slot_color(t: &Theme, slot: usize) -> Hsla {
    t.chart_series[RUN_SLOTS[slot % RUN_SLOTS.len()]]
}

pub(crate) fn compare_legend_scope(hover: Option<f32>, has_data: bool) -> Option<&'static str> {
    has_data.then(|| if hover.is_some_and(f32::is_finite) { "cursor" } else { "latest" })
}

pub(super) fn slot_swatch(color: Hsla, slot: usize) -> AnyElement {
    line_swatch(color, slot == 1, slot == 2, if slot == 0 { 2.5 } else { 2.0 }).into_any_element()
}

impl FoloApp {
    fn sync_compare_ids(&mut self) {
        if let Some(runs) = self.store.runs.ready() {
            self.run_compare.ids = reconcile_compare_runs(&self.run_compare.ids, runs);
        }
    }

    pub fn open_run_compare(&mut self, preferred: Option<&str>, window: &mut Window, cx: &mut Context<Self>) {
        let runs = self.store.runs.ready().cloned().unwrap_or_default();
        let mut ids = reconcile_compare_runs(&self.run_compare.ids, &runs);
        if let Some(pref) = preferred
            && runs.iter().any(|r| r.id == pref)
        {
            ids.retain(|id| id != pref);
            ids.insert(0, pref.into());
            ids.truncate(RUN_COMPARE_MAX);
        }
        if ids.len() < 2 {
            for id in default_compare_runs(&runs, preferred.or_else(|| ids.first().map(String::as_str))) {
                if !ids.contains(&id) && ids.len() < RUN_COMPARE_MAX {
                    ids.push(id);
                }
            }
        }
        (self.run_compare.ids, self.run_compare.seeded, self.run_compare.select_mode) = (ids, true, false);
        (self.run_compare.pinned_run, self.run_compare.hover, self.run_compare.hover_on) = (None, None, None);
        self.navigate(Route::RunCompare, window, cx);
    }

    pub fn toggle_run_compare_pin(&mut self, id: String, cx: &mut Context<Self>) {
        self.sync_compare_ids();
        if let Some(pos) = self.run_compare.ids.iter().position(|x| x == &id) {
            self.run_compare.ids.remove(pos);
            if self.run_compare.pinned_run.as_deref() == Some(id.as_str()) {
                self.run_compare.pinned_run = None;
            }
            cx.notify();
            return;
        }
        if self.run_compare.ids.len() >= RUN_COMPARE_MAX {
            self.toast(
                Tone::Info,
                format!("Up to {RUN_COMPARE_MAX} runs can be compared at once"),
                Some("Remove a selected run first to add another.".into()),
                cx,
            );
            return;
        }
        self.run_compare.ids.push(id);
        self.run_compare.seeded = true;
        cx.notify();
    }

    pub fn run_compare_add(&mut self, id: String, cx: &mut Context<Self>) {
        self.sync_compare_ids();
        if !self.run_compare.ids.contains(&id) && self.run_compare.ids.len() < RUN_COMPARE_MAX {
            self.run_compare.ids.push(id);
            self.run_compare.seeded = true;
            cx.notify();
        }
    }

    pub fn run_compare_remove(&mut self, id: &str, cx: &mut Context<Self>) {
        self.run_compare.ids.retain(|x| x != id);
        self.run_compare.seeded = true;
        if self.run_compare.pinned_run.as_deref() == Some(id) {
            self.run_compare.pinned_run = None;
        }
        cx.notify();
    }

    pub fn run_compare_make_baseline(&mut self, id: &str, cx: &mut Context<Self>) {
        if let Some(pos) = self.run_compare.ids.iter().position(|x| x == id) {
            let item = self.run_compare.ids.remove(pos);
            self.run_compare.ids.insert(0, item);
            cx.notify();
        }
    }

    pub fn run_compare_view(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let back = self
            .ui_ctx(window, cx)
            .sec("run-cmp-back", "All runs", Some("icons/arrow-left.svg"), |this, w, cx| {
                this.navigate(Route::Runs, w, cx)
            })
            .into_any_element();

        if let Some(e) = self.store.runs.error().cloned() {
            let header = page_header(&t, "Compare runs", "The run list didn't load", vec![back]);
            let body = self.error_panel(&e, "run-cmp-retry", window, cx);
            return self.page_frame(&t, header, body, cx);
        }
        let Some(all_runs) = self.store.runs.ready().cloned() else {
            let header = page_header(&t, "Compare runs", "Loading…", vec![back]);
            let body = panel(&t).child(loading_rows(&t, "run-cmp", 6)).into_any_element();
            return self.page_frame(&t, header, body, cx);
        };

        let mut reconciled = reconcile_compare_runs(&self.run_compare.ids, &all_runs);
        if !self.run_compare.seeded && reconciled.is_empty() && all_runs.len() >= 2 {
            reconciled = default_compare_runs(&all_runs, None);
            self.run_compare.seeded = true;
        } else if !reconciled.is_empty() {
            self.run_compare.seeded = true;
        }
        if reconciled != self.run_compare.ids {
            self.run_compare.ids = reconciled.clone();
        }
        if self.run_compare.pinned_run.as_deref().is_some_and(|p| !reconciled.iter().any(|id| id == p)) {
            self.run_compare.pinned_run = None;
        }

        let chosen: Vec<Run> =
            reconciled.iter().filter_map(|id| all_runs.iter().find(|r| r.id == *id).cloned()).collect();
        let candidates: Vec<Run> =
            all_runs.iter().filter(|r| !reconciled.iter().any(|id| id == &r.id)).cloned().collect();
        let same_ds = same_dataset(&chosen);
        let subtitle = if chosen.len() < 2 {
            format!("{} selected · pick at least 2 runs to overlay curves", chosen.len())
        } else {
            format!(
                "{} · {}",
                counted(chosen.len() as u64, "run", "runs"),
                if same_ds { "same dataset" } else { "different datasets" }
            )
        };
        let header =
            detail_header(&t, text(ty::XL, t.text_primary).child("Compare runs"), subtitle, vec![back]);
        let chips_bar = self.run_compare_chips(&t, &chosen, &candidates, window, cx);
        if chosen.len() < 2 {
            let back_btn = self.ui_ctx(window, cx).sec(
                "run-cmp-empty-back",
                "Back to Runs",
                Some("icons/arrow-left.svg"),
                |this, w, cx| this.navigate(Route::Runs, w, cx),
            );
            let title = if chosen.is_empty() {
                "Pick two to four runs to compare"
            } else {
                "Add one more run to compare"
            };
            let desc = if candidates.is_empty() {
                "Train at least two runs to overlay their loss and mAP curves side by side."
            } else {
                "Choose another run from the picker above, or select runs on the Runs page."
            };
            let body = vstack(16.).child(chips_bar).child(panel(&t).child(
                empty_state(&t, "icons/git-compare-arrows.svg", title, desc, Tone::Neutral).child(back_btn),
            ));
            return self.page_frame(&t, header, body, cx);
        }

        for r in &chosen {
            self.ensure_run_data(&r.id, cx);
        }
        let caveat = (!same_ds).then(|| {
            panel(&t).bg(t.warning_muted).border_color(t.warning_solid).child(
                hstack(8.)
                    .pad_xy(16., 10.)
                    .child(icon("icons/triangle-alert.svg", 15., t.warning_text))
                    .child(text(ty::SM, t.warning_text).whitespace_normal().child("Different datasets — mAP and loss values are only directly comparable on the same dataset.")),
            )
        });
        let failed_banner = self.run_compare_metric_errors(&t, &chosen, window, cx);
        let charts = self.run_compare_charts(&t, &chosen, window, cx);
        let table = self.run_compare_table(&t, &chosen, same_ds, window, cx);
        let body =
            vstack(16.).child(chips_bar).children(caveat).children(failed_banner).child(charts).child(table);
        self.page_frame(&t, header, body, cx)
    }

    fn run_compare_chips(
        &mut self,
        t: &Theme,
        chosen: &[Run],
        candidates: &[Run],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let pinned = self.run_compare.pinned_run.clone();
        let mut bar = hwrap(8.);
        let mut ui = self.ui_ctx(window, cx);
        for (slot, r) in chosen.iter().enumerate() {
            let (is_base, is_focused) = (slot == 0, pinned.as_deref() == Some(r.id.as_str()));
            let (rid_open, rid_rm, rid_pin) = (r.id.clone(), r.id.clone(), r.id.clone());
            let open_btn = ui.ico(
                &format!("run-cmp-open-{}", r.id),
                "icons/arrow-up-right.svg",
                "Open run",
                move |this, w, cx| this.navigate(Route::Run(rid_open.clone()), w, cx),
            );
            let rm_btn = ui.ico(
                &format!("run-cmp-rm-{}", r.id),
                "icons/x.svg",
                "Remove from comparison",
                move |this, _, cx| this.run_compare_remove(&rid_rm, cx),
            );
            let pin_tip = if is_focused { "Clear highlight" } else { "Highlight this run's curves" };
            let pin_btn =
                ui.ico(&format!("run-cmp-pin-{}", r.id), "icons/pin.svg", pin_tip, move |this, _, cx| {
                    this.run_compare.pinned_run = (this.run_compare.pinned_run.as_deref()
                        != Some(rid_pin.as_str()))
                    .then(|| rid_pin.clone());
                    cx.notify();
                });
            let best_el = match &r.best {
                Some(b) => div()
                    .id(("cmp-chip-best", slot))
                    .flex_none()
                    .tooltip(tip(format!("Best mAP50-95: {} at epoch {}", f3(b.map50_95), b.epoch), None))
                    .child(
                        text(ty::SM, t.text_secondary)
                            .tnum()
                            .whitespace_nowrap()
                            .child(format!("best {}", f3(b.map50_95))),
                    ),
                None => div()
                    .id(("cmp-chip-best", slot))
                    .flex_none()
                    .child(text(ty::SM, t.text_tertiary).whitespace_nowrap().child("–")),
            };
            bar = bar.child(
                hstack(8.)
                    .pad_xy(10., 6.)
                    .rounded(px(radius::MD))
                    .surface(
                        if is_focused { t.bg_active } else { t.bg_panel },
                        if is_focused || is_base { t.accent_line } else { t.line_default },
                    )
                    .child(slot_swatch(run_slot_color(&t, slot), slot))
                    .child(
                        text(ty::SM, t.text_primary).med().max_w(px(180.)).ellipsis().child(r.name.clone()),
                    )
                    .child(best_el)
                    .when(is_base, |d| d.child(badge(&t, "baseline", Tone::Accent)))
                    .child(hstack(2.).child(pin_btn).child(open_btn).child(rm_btn)),
            );
        }
        if chosen.len() < RUN_COMPARE_MAX && !candidates.is_empty() {
            let cand_ids: Vec<String> = candidates.iter().map(|c| c.id.clone()).collect();
            let options = candidates
                .iter()
                .map(|c| {
                    let arch = self.store.run_arch(c).as_str();
                    let detail = c.best.as_ref().map_or_else(
                        || format!("{arch} · {}", status_label(c).to_lowercase()),
                        |b| format!("{arch} · mAP {}", f3(b.map50_95)),
                    );
                    (c.name.clone().into(), Some(detail.into()))
                })
                .collect();
            let adder = self.select(
                "run-cmp-add",
                "Add run…".into(),
                options,
                candidates.len(),
                window,
                cx,
                Rc::new(move |this, i, _, cx| {
                    if let Some(rid) = cand_ids.get(i).cloned() {
                        this.run_compare_add(rid, cx);
                    }
                }),
            );
            bar = bar.child(div().w(px(210.)).child(adder));
        }
        bar.into_any_element()
    }

    fn run_compare_metric_errors(
        &self,
        t: &Theme,
        chosen: &[Run],
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Option<AnyElement> {
        let failed: Vec<(&Run, crate::api::ApiError)> = chosen
            .iter()
            .filter_map(|r| self.store.run_data.get(&r.id)?.error().map(|e| (r, e.clone())))
            .collect();
        if failed.is_empty() {
            return None;
        }
        let mut ui = self.ui_ctx(window, cx);
        let rows: Vec<_> = failed
            .into_iter()
            .map(|(r, err)| {
                let rid = r.id.clone();
                let retry = ui.sec(
                    &format!("run-cmp-mretry-{}", r.id),
                    "Retry",
                    Some("icons/refresh-cw.svg"),
                    move |this, _, cx| {
                        this.store.run_data.remove(&rid);
                        this.ensure_run_data(&rid, cx);
                        cx.notify();
                    },
                );
                div()
                    .row_between(12.)
                    .child(
                        hstack(8.).min_w_0().child(icon("icons/circle-alert.svg", 14., t.danger_text)).child(
                            text(ty::SM, t.danger_text)
                                .whitespace_normal()
                                .child(format!("Could not load metrics for {}: {}", r.name, err.message)),
                        ),
                    )
                    .child(retry)
            })
            .collect();
        Some(
            panel(t)
                .bg(t.danger_muted)
                .border_color(t.danger_solid)
                .child(vstack(8.).pad_xy(16., 10.).children(rows))
                .into_any_element(),
        )
    }

    fn run_compare_charts(
        &mut self,
        t: &Theme,
        chosen: &[Run],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let (x_axis, map_metric, loss_part) =
            (self.run_compare.x_axis, self.run_compare.map_metric, self.run_compare.loss_part);
        let (smooth_on, log_on) = (self.run_compare.loss_smooth, self.run_compare.loss_log_y);
        let pinned = self.run_compare.pinned_run.clone();
        let ema = if smooth_on { LOSS_EMA } else { 0.0 };

        let map_pts: Vec<Vec<(f32, f32)>> = chosen
            .iter()
            .map(|r| {
                self.ready_run_data(&r.id)
                    .map(|d| build_map_points(r, d, map_metric, x_axis))
                    .unwrap_or_default()
            })
            .collect();
        let loss_key = LossSeriesCacheKey {
            runs: chosen
                .iter()
                .map(|r| {
                    let (n, last_step, spe) = self
                        .ready_run_data(&r.id)
                        .map(|d| (d.metrics.steps.len(), d.metrics.steps.last().map_or(0, |s| s.step), d.spe))
                        .unwrap_or((0, 0, r.steps_per_epoch));
                    (r.id.clone(), n, last_step, r.epochs, spe)
                })
                .collect(),
            loss_part,
            x_axis,
        };
        let loss_arcs: Vec<Arc<Vec<(f32, f32)>>> = match &self.run_compare.loss_cache {
            Some((k, cached)) if *k == loss_key => cached.clone(),
            _ => {
                let built: Vec<_> = chosen
                    .iter()
                    .map(|r| {
                        Arc::new(
                            self.ready_run_data(&r.id)
                                .map(|d| build_loss_points(r, d, loss_part, x_axis))
                                .unwrap_or_default(),
                        )
                    })
                    .collect();
                self.run_compare.loss_cache = Some((loss_key, built.clone()));
                built
            }
        };

        let x_max = shared_x_max(chosen, &map_pts, x_axis).max(shared_x_max(chosen, &loss_arcs, x_axis));
        let (hover_on, hover_val) = (self.run_compare.hover_on, self.run_compare.hover);
        let hover_of = |id: &str| hover_val.filter(|_| hover_on == Some(id));
        let view = cx.entity().downgrade();
        let make_hover = |id: &'static str| {
            hover_cb(view.clone(), id, |this| (&mut this.run_compare.hover, &mut this.run_compare.hover_on))
        };

        let style_series = |mut s: Series, slot: usize, run: &Run| -> Series {
            if pinned.as_deref().is_some_and(|p| p != run.id) {
                s.color = alpha(s.color, 0.25);
            }
            s = s.width(if slot == 0 { 2.0 } else { 1.6 }).end(run_end(run.status));
            match slot {
                1 => s.dashed(),
                2 => s.dotted(),
                _ => s,
            }
        };
        let init_chart = |id: &'static str, series: Vec<Series>| {
            let mut c = LineChart::new(id, series);
            c.x_range = Some((0.0, x_max));
            c.height = 230.;
            c.x_int = x_axis == CompareXAxis::Epochs;
            c.x_name = if x_axis == CompareXAxis::Progress { "progress" } else { "epoch" };
            c.x_fmt = if x_axis == CompareXAxis::Progress {
                |x| format!("{}%", x.round() as u32)
            } else {
                epoch_tick
            };
            c.hover = hover_of(id);
            c.on_hover = Some(make_hover(id));
            c.readout = false;
            c.x_ticks = Some(6);
            c
        };

        let map_series = chosen
            .iter()
            .enumerate()
            .map(|(slot, r)| {
                style_series(
                    Series::new(r.name.clone(), run_slot_color(&t, slot), Arc::new(map_pts[slot].clone())),
                    slot,
                    r,
                )
            })
            .collect();
        let mut map_chart = init_chart("cmp-map", map_series);
        map_chart.unit_max = Some(map_pts.iter().flat_map(|p| p.iter()).map(|p| p.1).fold(0.0f32, f32::max));

        let loss_series = chosen
            .iter()
            .enumerate()
            .map(|(slot, r)| {
                style_series(
                    Series::new(r.name.clone(), run_slot_color(&t, slot), loss_arcs[slot].clone())
                        .smooth(ema),
                    slot,
                    r,
                )
            })
            .collect();
        let loss_max = loss_arcs.iter().flat_map(|p| p.iter()).map(|p| p.1).fold(0.0f32, f32::max);
        let loss_min = loss_arcs
            .iter()
            .flat_map(|p| p.iter())
            .map(|p| p.1)
            .filter(|v| v.is_finite() && *v > 0.0)
            .fold(f32::INFINITY, f32::min);
        let mut loss_chart = init_chart("cmp-loss", loss_series);
        apply_loss_y(&mut loss_chart, log_on, loss_min, loss_max);

        let legend_val = |pts: &[(f32, f32)], hv: Option<f32>| match hv {
            Some(f) if f.is_finite() => crate::charts::value_near(pts, x_max * f, x_max).map(f3),
            Some(_) => None,
            None => crate::charts::value_at(pts, None, 0.0, x_max).map(f3),
        };
        let make_legend = |hv: Option<f32>, has_data: bool, vals: Vec<Option<String>>| {
            hwrap(12.)
                .when_some(compare_legend_scope(hv, has_data), |d, scope| {
                    d.child(
                        div()
                            .w_fix(44.)
                            .child(text(ty::XS, t.text_tertiary).whitespace_nowrap().child(scope)),
                    )
                })
                .children(chosen.iter().enumerate().zip(vals).map(|((slot, r), val)| {
                    hstack(5.)
                        .child(line_swatch(
                            run_slot_color(&t, slot),
                            slot == 1,
                            slot == 2,
                            if slot == 0 { 2.5 } else { 2.0 },
                        ))
                        .child(text(ty::SM, t.text_secondary).whitespace_nowrap().child(r.name.clone()))
                        .when_some(val, |d, v| d.child(sci(ty::SM, t.text_primary, v)))
                }))
        };
        let (map_hv, loss_hv) = (hover_of("cmp-map"), hover_of("cmp-loss"));
        let map_legend = make_legend(
            map_hv,
            map_pts.iter().any(|p| !p.is_empty()),
            map_pts.iter().map(|pts| legend_val(pts, map_hv)).collect(),
        );
        let loss_legend = make_legend(
            loss_hv,
            loss_arcs.iter().any(|p| !p.is_empty()),
            loss_arcs
                .iter()
                .map(|pts| {
                    if smooth_on {
                        legend_val(&crate::charts::smoothed(pts, LOSS_EMA), loss_hv)
                    } else {
                        legend_val(pts, loss_hv)
                    }
                })
                .collect(),
        );

        let any_loading = chosen.iter().any(|r| {
            self.store
                .run_data
                .get(&r.id)
                .is_none_or(|l| l.is_loading() || matches!(l, crate::store::Load::Idle))
        });
        let (map_metric_seg, x_axis_seg, loss_part_seg, loss_scale_seg, loss_smooth_seg) = {
            const PARTS: [usize; 4] = [3, 0, 1, 2];
            let mut ui = self.ui_ctx(window, cx);
            (
                ui.seg_bool(
                    "run-cmp-map-metric",
                    ["mAP50-95", "mAP50"],
                    map_metric == CompareMapMetric::Map50_95,
                    |this, f| {
                        this.run_compare.map_metric =
                            if f { CompareMapMetric::Map50_95 } else { CompareMapMetric::Map50 };
                    },
                ),
                ui.seg_bool(
                    "run-cmp-x-axis",
                    ["Epochs", "Progress %"],
                    x_axis == CompareXAxis::Epochs,
                    |this, f| {
                        this.run_compare.x_axis =
                            if f { CompareXAxis::Epochs } else { CompareXAxis::Progress };
                        this.run_compare.hover = None;
                    },
                ),
                ui.seg(
                    "run-cmp-loss-part",
                    &["Total", "Box", "Cls", "DFL"],
                    PARTS.iter().position(|&p| p == loss_part).unwrap_or(3),
                    |this, i, _, cx| {
                        this.run_compare.loss_part = PARTS.get(i).copied().unwrap_or(2);
                        cx.notify();
                    },
                ),
                ui.seg_bool("run-cmp-loss-scale", ["Log", "Lin"], log_on, |this, on| {
                    this.run_compare.loss_log_y = on
                }),
                ui.seg_bool("run-cmp-loss-smooth", ["Smooth", "Raw"], smooth_on, |this, on| {
                    this.run_compare.loss_smooth = on
                }),
            )
        };
        let cmp_card =
            |title: &str, controls: folo_ui::Div, leg: folo_ui::Div, plot: AnyElement, loading: bool| {
                let head = div()
                    .wrap_between(8.)
                    .min_h(px(40.))
                    .pad_xy(16., 6.)
                    .rule_b(&t)
                    .child(text(ty::SM, t.text_primary).med().child(title.to_string()))
                    .child(controls);
                let foot = loading.then(|| text(ty::XS, t.text_tertiary).child("Loading run metrics…"));
                chart_card(&t, head, div().px(px(16.)).pt(px(8.)).child(leg), plot, 8., foot)
            };
        let map_card = cmp_card(
            "Validation mAP",
            hwrap(6.).child(map_metric_seg).child(x_axis_seg),
            map_legend,
            line_chart(&t, map_chart),
            any_loading,
        );
        let loss_card = cmp_card(
            "Training loss",
            hwrap(6.).child(loss_part_seg).child(loss_smooth_seg).child(loss_scale_seg),
            loss_legend,
            line_chart(&t, loss_chart),
            false,
        );
        if self.content_width(window) < 1040. {
            vstack(16.).child(map_card).child(loss_card).into_any_element()
        } else {
            div().flex().gap(px(16.)).child(map_card).child(loss_card).into_any_element()
        }
    }
}
