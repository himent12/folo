//! Side-by-side Multi-Run Compare screen (`Route::RunCompare`): overlaid mAP & training loss
//! curves, selectable baseline, per-run chip isolation, and hyperparameter & outcome diff table.

use std::rc::Rc;
use std::sync::Arc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, FontWeight, Hsla, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::compare_data::{
    CompareMapMetric, CompareXAxis, HyperparamRow, LossSeriesCacheKey, RUN_COMPARE_MAX, best_map_winners,
    build_loss_points, build_map_points, default_compare_runs, reconcile_compare_runs, same_dataset,
    shared_x_max,
};
use super::{
    LOSS_EMA, RunDivExt, apply_loss_y, chart_card, delta_color, dot_px, duration_of, ell_sm, epoch_tick,
    hover_cb, hstack, hwrap, pad_row, run_end, tnum_sm, vstack,
};
use crate::api::{Run, time};
use crate::app::{FoloApp, Route};
use crate::charts::{LineChart, Series, line_chart};
use crate::controls::tip;
use crate::screens::{detail_header, loading_rows, page_header};
use crate::theme::{Theme, alpha, radius, theme, ty};
use crate::ui::*;

const RUN_SLOTS: [usize; 4] = [0, 1, 2, 4];

fn run_slot_color(t: &Theme, slot: usize) -> Hsla {
    t.chart_series[RUN_SLOTS[slot % RUN_SLOTS.len()]]
}

pub(crate) fn compare_legend_scope(hover: Option<f32>, has_data: bool) -> Option<&'static str> {
    has_data.then(|| if hover.is_some_and(f32::is_finite) { "cursor" } else { "latest" })
}

/// Badge label for the highest-mAP run in the comparison table.
pub(crate) fn compare_best_badge_label(same_ds: bool) -> &'static str {
    if same_ds { "best" } else { "best in dataset" }
}

fn slot_swatch(t: &Theme, slot: usize) -> AnyElement {
    let color = run_slot_color(t, slot);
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
            let body = self.error_panel(&e, "run-cmp-retry", window, cx);
            return self.page_frame(
                &t,
                page_header(&t, "Compare runs", "The run list didn't load", vec![back]),
                body,
                cx,
            );
        }
        let Some(all_runs) = self.store.runs.ready().cloned() else {
            let body = panel(&t).child(loading_rows(&t, "run-cmp", 6)).into_any_element();
            return self.page_frame(&t, page_header(&t, "Compare runs", "Loading…", vec![back]), body, cx);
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

        self.run_compare.styles.sync(&reconciled);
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
        let mut actions = vec![back];
        if chosen.len() >= 2 {
            let mut ui = self.ui_ctx(window, cx);
            actions.push(
                ui.sec("run-cmp-save-csv", "Save CSV", Some("icons/download.svg"), |this, _, cx| {
                    this.export_run_comparison(false, cx)
                })
                .into_any_element(),
            );
            actions.push(
                ui.sec("run-cmp-copy-md", "Copy Markdown", Some("icons/copy.svg"), |this, _, cx| {
                    this.export_run_comparison(true, cx)
                })
                .into_any_element(),
            );
        }
        let header =
            detail_header(&t, text(ty::X2XL, t.text_primary).child("Compare runs"), subtitle, actions);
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
                    .child(text(ty::SM, t.warning_text).whitespace_normal().child(
                        "Different datasets — mAP and loss values are only directly comparable on the same dataset.",
                    )),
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
            let best_el = div().id(("cmp-chip-best", slot)).flex_none().map(|d| match &r.best {
                Some(b) => d
                    .tooltip(tip(format!("Best mAP50-95: {} at epoch {}", f3(b.map50_95), b.epoch), None))
                    .child(tnum_sm(t.text_secondary, format!("best {}", f3(b.map50_95))).whitespace_nowrap()),
                None => d.child(text(ty::SM, t.text_tertiary).whitespace_nowrap().child("–")),
            });
            bar = bar.child(
                hstack(8.)
                    .pad_xy(10., 6.)
                    .surface_box(
                        if is_focused { t.bg_active } else { t.bg_panel },
                        if is_focused || is_base { t.accent_line } else { t.line_default },
                        radius::MD,
                    )
                    .child(slot_swatch(&t, self.run_compare.styles.slot(&r.id)))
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
                let retry = ui.retry(&format!("run-cmp-mretry-{}", r.id), move |this, _, cx| {
                    this.store.run_data.remove(&rid);
                    this.ensure_run_data(&rid, cx);
                    cx.notify();
                });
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

        let style_series = |run: &Run, pts: Arc<Vec<(f32, f32)>>, smooth: f32| -> Series {
            let slot = self.run_compare.styles.slot(&run.id);
            let mut s = Series::new(run.name.clone(), run_slot_color(&t, slot), pts).smooth(smooth);
            if pinned.as_deref().is_some_and(|p| p != run.id) {
                s.color = alpha(s.color, 0.25);
            }
            s = s
                .width(if slot == 0 { 2.0 } else { 1.6 })
                .end(run_end(run.status, self.store.run_is_stale(run)));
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
            .map(|(slot, r)| style_series(r, Arc::new(map_pts[slot].clone()), 0.0))
            .collect();
        let mut map_chart = init_chart("cmp-map", map_series);
        map_chart.unit_max = Some(map_pts.iter().flat_map(|p| p.iter()).map(|p| p.1).fold(0.0f32, f32::max));

        let loss_series = chosen
            .iter()
            .enumerate()
            .map(|(slot, r)| style_series(r, loss_arcs[slot].clone(), ema))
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
                .children(chosen.iter().zip(vals).map(|(r, val)| {
                    hstack(5.)
                        .child(slot_swatch(&t, self.run_compare.styles.slot(&r.id)))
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
                    |this, i, cx| {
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

    fn run_compare_table(
        &mut self,
        t: &Theme,
        chosen: &[Run],
        same_ds: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let now = self.store.api.now();
        let (lead_w, col_gap) = if self.content_width(window) < 880. { (120., 8.) } else { (164., 12.) };

        let mut head = div()
            .flex()
            .items_end()
            .gap(px(col_gap))
            .pad_xy(16., 10.)
            .rule_b(&t)
            .child(div().w_fix(lead_w).child(caption(&t, "Setting")));
        {
            let mut ui = self.ui_ctx(window, cx);
            for (slot, r) in chosen.iter().enumerate() {
                let role = if slot == 0 {
                    div()
                        .h(px(crate::theme::size::CONTROL_MD))
                        .flex()
                        .items_center()
                        .child(text(ty::SM, t.accent_text).child("Baseline"))
                        .into_any_element()
                } else {
                    let rid = r.id.clone();
                    ui.sec(&format!("run-cmp-base-{}", r.id), "Make baseline", None, move |this, w, cx| {
                        this.run_compare_make_baseline(&rid, cx);
                        this.focus_key_and_reveal(&format!("run-cmp-open-{rid}"), w, cx);
                    })
                    .into_any_element()
                };
                head = head.child(
                    vstack(4.)
                        .flex_1()
                        .min_w(px(110.))
                        .items_end()
                        .child(
                            hstack(6.)
                                .justify_end()
                                .w_full()
                                .min_w_0()
                                .child(slot_swatch(&t, self.run_compare.styles.slot(&r.id)))
                                .child(ell_sm(t.text_primary, r.name.clone()).med().flex_shrink()),
                        )
                        .child(role),
                );
            }
        }

        let row_frame =
            |label: &str, bold: bool, cells: Vec<AnyElement>| {
                pad_row(&t, col_gap, 16., 10.)
                    .child(
                        text(ty::SM, if bold { t.text_primary } else { t.text_secondary })
                            .when(bold, |d| d.font_weight(FontWeight::SEMIBOLD))
                            .w_fix(lead_w)
                            .ellipsis()
                            .child(label.to_string()),
                    )
                    .children(cells.into_iter().map(|c| {
                        div().flex_1().min_w(px(110.)).overflow_hidden().flex().justify_end().child(c)
                    }))
            };
        let winners = best_map_winners(chosen);
        let base_best = chosen.first().and_then(|r| r.best.as_ref().map(|b| b.map50_95));
        let dash = || text(ty::SM, t.text_tertiary).child("–").into_any_element();
        let map_cells =
            |f: &dyn Fn(usize, &Run) -> AnyElement| chosen.iter().enumerate().map(|(i, r)| f(i, r)).collect();

        let status_cells = map_cells(&|_, r| {
            status_dot(&t, r, &format!("cmp-st-{}", r.id), self.store.run_is_stale(r)).into_any_element()
        });
        let best_cells = map_cells(&|i, r| match &r.best {
            None => dash(),
            Some(b) => {
                let delta = (i > 0 && same_ds)
                    .then(|| base_best.map(|bv| score_delta(b.map50_95 - bv)))
                    .flatten()
                    .map(|(s, dir)| text(ty::XS, delta_color(&t, dir)).tnum().child(s));
                let best_badge = winners[i].then(|| {
                    let tip_text = if same_ds {
                        format!("Highest mAP50-95 among compared runs ({})", f3(b.map50_95))
                    } else {
                        format!("Highest mAP50-95 among compared runs on {}", self.store.run_dataset_name(r))
                    };
                    div()
                        .id(SharedString::from(format!("cmp-best-badge-{}", r.id)))
                        .flex_none()
                        .tooltip(tip(tip_text, None))
                        .child(badge(&t, compare_best_badge_label(same_ds), Tone::Success))
                });
                vstack(1.)
                    .items_end()
                    .child(
                        hwrap(6.).justify_end().children(best_badge).child(
                            text(ty::MD, t.text_primary)
                                .tnum()
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(f3(b.map50_95)),
                        ),
                    )
                    .child(
                        hstack(6.)
                            .children(delta)
                            .child(text(ty::XS, t.text_tertiary).tnum().child(format!("ep {}", b.epoch))),
                    )
                    .into_any_element()
            }
        });
        let pr_cells = map_cells(&|_, r| {
            let v = self.comparison_best_val(r);
            v.map_or_else(dash, |v| {
                tnum_sm(t.text_primary, format!("{} · {}", f3(v.precision), f3(v.recall))).into_any_element()
            })
        });
        let epoch_cells = map_cells(&|_, r| {
            tnum_sm(t.text_primary, format!("{} / {}", r.epoch, r.epochs)).into_any_element()
        });
        let dur_cells = map_cells(&|_, r| {
            tnum_sm(
                t.text_secondary,
                if self.store.run_is_stale(r) {
                    "–".into()
                } else {
                    duration_of(r, now).map_or_else(|| "–".into(), time::duration)
                },
            )
            .into_any_element()
        });

        let all_hp = self.comparison_settings(chosen);
        let (diff_rows, same_rows): (Vec<_>, Vec<_>) = all_hp.iter().partition(|r| r.differs);
        let show_same = self.run_compare.show_identical;

        let hp_row = |hp: &HyperparamRow, show_diff: bool| {
            let is_sci = hp.label == "Learning rate";
            let cells = hp
                .values
                .iter()
                .enumerate()
                .map(|(i, val)| {
                    let off = show_diff && hp.off_base[i];
                    let col = if show_diff && (i == 0 || off) { t.text_primary } else { t.text_tertiary };
                    let value_el = if is_sci {
                        sci(ty::SM, col, val.clone()).when(off, |d| d.med()).min_w_0().into_any_element()
                    } else {
                        tnum_sm(col, val.clone())
                            .when(off, |d| d.med())
                            .min_w_0()
                            .ellipsis()
                            .into_any_element()
                    };
                    div()
                        .id(SharedString::from(format!("cmp-hp-{}-{}", hp.label, chosen[i].id)))
                        .row_end()
                        .when(show_diff, |d| d.gap(px(6.)))
                        .min_w_0()
                        .when(val.chars().count() > 10, |d| d.tooltip(tip(val.clone(), None)))
                        .when(off, |d| d.child(dot_px(6., t.accent_solid)))
                        .child(value_el)
                        .into_any_element()
                })
                .collect();
            row_frame(hp.label, false, cells)
        };

        let mut rows = div()
            .col()
            .children([
                row_frame("Status", false, status_cells),
                row_frame("Best mAP50-95", true, best_cells),
                row_frame("Precision · recall", false, pr_cells),
                row_frame("Epochs", false, epoch_cells),
                row_frame("Duration", false, dur_cells),
            ])
            .children(diff_rows.iter().map(|hp| hp_row(hp, true)));

        if !same_rows.is_empty() {
            let n = same_rows.len();
            let lbl = format!(
                "{} {} identical {}",
                if show_same { "Hide" } else { "Show" },
                n,
                if n == 1 { "setting" } else { "settings" }
            );
            let ic = if show_same { "icons/chevron-up.svg" } else { "icons/chevron-down.svg" };
            let toggle = self.ui_ctx(window, cx).sec("run-cmp-same-toggle", lbl, Some(ic), |this, _, cx| {
                this.run_compare.show_identical = !this.run_compare.show_identical;
                cx.notify();
            });
            rows = rows
                .child(div().pad_xy(16., 6.).rule_b(&t).child(toggle))
                .when(show_same, |d| d.children(same_rows.iter().map(|hp| hp_row(hp, false))));
        }

        let diff_summary = format!(
            "{} {}",
            counted(diff_rows.len() as u64, "setting", "settings"),
            if diff_rows.len() == 1 { "differs" } else { "differ" }
        );
        panel(&t)
            .overflow_hidden()
            .child(
                panel_header(&t, "Hyperparameters & results")
                    .child(text(ty::SM, t.text_tertiary).child(diff_summary)),
            )
            .child(head)
            .child(rows)
            .into_any_element()
    }
}
