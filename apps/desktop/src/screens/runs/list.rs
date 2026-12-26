//! The run list: its status filters, sorting and the runs table.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, AvailableSpace, Context, Focusable, InteractiveElement, IntoElement, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, Window, canvas, div, px, size,
};

use super::{
    duration_of, fit_prefix, fixed_cols_width, hover_bg, hstack, hwrap, nbsp_count, right_tnum, tnum_sm,
    vstack,
};
use crate::api::{Arch, Head, Label, Run, RunStatus, time};
use crate::app::{FoloApp, Route, RunFilter};
use crate::arch::{ArchFamily, ModelArch};
use crate::controls::{Btn, focus_tip, tip};
use crate::screens::kit::RowKeys;
use crate::screens::{FirstStep, loading_rows, page_header, th};
use crate::theme::{Theme, theme, ty};
use crate::ui::*;

/// Filters `runs` by status, optional architecture family, optional scale, and case-insensitive
/// substring query across run name, id, dataset name, canonical architecture, and status label.
fn filter_runs_with_family<'a>(
    runs: &'a [Run],
    status: RunFilter,
    family: Option<ArchFamily>,
    arch: Option<Arch>,
    query: &str,
    dataset_name: impl Fn(&Run) -> String,
    arch_of: impl Fn(&Run) -> ModelArch,
) -> Vec<(usize, &'a Run)> {
    let q = query.trim().to_lowercase();
    runs.iter()
        .enumerate()
        .filter(|(_, r)| {
            let ra = arch_of(r);
            matches_filter(r, status)
                && family.is_none_or(|f| ra.family == f)
                && arch.is_none_or(|a| ra.scale == a)
                && (q.is_empty()
                    || r.name.to_lowercase().contains(&q)
                    || r.id.to_lowercase().contains(&q)
                    || ra.matches_query(&q)
                    || r.status.label().to_lowercase().contains(&q)
                    || dataset_name(r).to_lowercase().contains(&q))
        })
        .collect()
}

/// Filters `runs` by status, optional architecture, and case-insensitive substring query.
#[cfg(test)]
pub fn filter_runs<'a>(
    runs: &'a [Run],
    status: RunFilter,
    arch: Option<Arch>,
    query: &str,
    dataset_name: impl Fn(&Run) -> String,
) -> Vec<&'a Run> {
    filter_runs_with_family(runs, status, None, arch, query, dataset_name, |r| ModelArch::v1(r.config.arch))
        .into_iter()
        .map(|(_, r)| r)
        .collect()
}

const ROW_HEIGHT: f32 = 36.;

#[derive(Clone, Copy)]
struct CellLayout {
    columns: RunCols,
    name_w: f32,
    now: i64,
    select_mode: bool,
    is_pinned: bool,
}

impl FoloApp {
    pub fn runs(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let runs = self.store.runs.ready().map(Vec::as_slice).unwrap_or_default();
        let total = runs.len();
        let count = |f: RunFilter| runs.iter().filter(|r| matches_filter(r, f)).count();
        let subtitle = if self.store.runs.is_loading() {
            "Loading…".into()
        } else if self.store.runs.error().is_some() {
            "The run list didn't load".into()
        } else {
            format!(
                "{} · {} active · {} failed",
                plural(total, "run"),
                count(RunFilter::Active),
                count(RunFilter::Failed)
            )
        };
        let ds_err = self.store.datasets.error().cloned();
        let runs_ok = self.store.runs.error().is_none();
        let retry_ds_stop = self.passing_stop("runs-retry-ds", ds_err.is_some() && runs_ok, cx);
        let pinned_n = self.run_compare.ids.iter().filter(|id| runs.iter().any(|r| r.id == **id)).count();
        let new_disabled = if !runs_ok {
            Some("Connect to folo serve first")
        } else if ds_err.is_some() {
            Some("Datasets didn't load · retry to start a run")
        } else if self.store.datasets.ready().is_none() {
            Some("Loading datasets…")
        } else if self.store.datasets.ready().is_some_and(Vec::is_empty) {
            Some("Add a dataset first")
        } else {
            None
        };
        let mut header_actions = Vec::new();
        {
            let mut ui = self.kit(window, cx);
            if let Some(err) = ds_err.as_ref().filter(|_| runs_ok) {
                header_actions.push(
                    ui.sec("runs-retry-ds", "Retry datasets", "icons/refresh-cw.svg", |this, _, cx| {
                        this.retry_datasets(cx)
                    })
                    .tooltip(tip(format!("Datasets didn't load: {}", err.message), None))
                    .into_any_element(),
                );
            } else if let Some(fh) = retry_ds_stop {
                header_actions.push(div().track_focus(&fh).into_any_element());
            }
            let cmp_btn = if total >= 2 && runs_ok {
                let lbl = if pinned_n >= 2 { format!("Compare ({pinned_n})") } else { "Compare runs".into() };
                ui.sec("runs-compare", lbl, "icons/git-compare-arrows.svg", |this, w, cx| {
                    this.open_run_compare(None, w, cx)
                })
                .tooltip(tip("Overlay loss & mAP curves and diff hyperparameters of 2–4 runs", None))
            } else {
                ui.dis(
                    "runs-compare",
                    "Compare runs",
                    Btn::Secondary,
                    "icons/git-compare-arrows.svg",
                    "Train at least two runs to compare them side by side",
                )
            };
            let new_btn = match new_disabled {
                Some(why) => ui.dis("runs-new", "New run", Btn::Primary, "icons/plus.svg", why),
                None => ui
                    .pri("runs-new", "New run", "icons/plus.svg", FoloApp::start_new_run)
                    .tooltip(tip("Start training", Some("Ctrl N"))),
            };
            header_actions.extend([cmp_btn.into_any_element(), new_btn.into_any_element()]);
        }
        let header = page_header(&t, "Runs", subtitle, header_actions);
        if let Some(e) = self.store.runs.error().cloned() {
            let err = self.error_panel(&e, "runs-retry", window, cx);
            return self.page_frame(&t, header, err, cx);
        }

        let select_mode = self.run_compare.select_mode && total >= 2;
        let query = self.run_search.read(cx).text().to_string();
        let (seg, fam_seg, arch_seg, select_toggle) = {
            let status_items = [
                (RunFilter::All, "All", count(RunFilter::All)),
                (RunFilter::Active, "Active", count(RunFilter::Active)),
                (RunFilter::Completed, "Finished", count(RunFilter::Completed)),
                (RunFilter::Failed, "Failed", count(RunFilter::Failed)),
            ];
            let mut ui = self.kit(window, cx);
            let seg =
                ui.count_seg("runs-filter", status_items, self.run_filter, |this, v, _| this.run_filter = v);
            let (fam_seg, arch_seg) = ui.arch_filters(
                ("runs-family-filter", "runs-arch-filter"),
                runs.iter().map(|r| self.store.run_arch(r)),
                (self.run_family_filter, self.run_arch_filter),
                |app, family| app.run_family_filter = family,
                |app, scale| app.run_arch_filter = scale,
            );
            let select_toggle = (total >= 2).then(|| {
                let (lbl, kind) = if select_mode {
                    ("Done selecting", Btn::Primary)
                } else {
                    ("Pin to compare", Btn::Secondary)
                };
                ui.btn("runs-select-cmp", lbl, kind, "icons/pin.svg", |this, _, cx| {
                    this.run_compare.select_mode = !this.run_compare.select_mode;
                    cx.notify();
                })
                .tooltip(tip("Pin 2–4 runs from the table to compare side by side", None))
            });
            (seg, fam_seg, arch_seg, select_toggle)
        };
        let search = self.search_field("runs-search", self.run_search.clone(), 220., window, cx);
        let extra_filter =
            self.run_family_filter.is_some() || self.run_arch_filter.is_some() || !query.trim().is_empty();
        let now = self.store.api.now();
        let mut visible = filter_runs_with_family(
            runs,
            self.run_filter,
            self.run_family_filter,
            self.run_arch_filter,
            &query,
            |r| self.store.run_dataset_name(r),
            |r| self.store.run_arch(r),
        );
        sort_runs(&mut visible, self.runs_sort, now);
        let visible_count = visible.len();
        let keys = RowKeys::new("run-row", visible.iter().map(|(_, r)| &r.id));
        let content = self.content_width(window);
        let c = RunCols::fit(content);
        let name_w = (content - c.fixed() - RUN_SLACK).clamp(RUN_NAME_MIN, 360.);
        let sort_th = |k: &'static str, label: &'static str, w: f32, cx: &mut Context<Self>| {
            self.sort_th_on(self.runs_sort, |a| &mut a.runs_sort, "rsort", k, label, w, true, window, cx)
        };
        let head = hstack(16.)
            .bg(t.bg_hover)
            .px(px(16.))
            .h(px(36.))
            .rule_b(&t)
            .pair(th(&t, "Run").grow_from(RUN_NAME_MIN), th(&t, "Architecture").w_fix(96.))
            .child_if(c.dataset, || th(&t, "Dataset").w_fix(120.))
            .child_if(c.setup, || th(&t, "Image size · batch").w_fix(120.))
            .child(th(&t, "Status").w_fix(96.))
            .child(th(&t, "Progress").w_fix(120.))
            .child(sort_th("best", "Best mAP50-95", 96., cx))
            .child_if(c.trend, || th(&t, "Trend").w_fix(TREND_W))
            .child_if(c.duration, || sort_th("duration", "Duration", 80., cx))
            .child_if(c.created, || sort_th("created", "Created", 80., cx));

        // Short tables cost less as a single layout. Only split the cells from the row when the
        // rows alone would fill more than a viewport.
        let defer_cells = px(ROW_HEIGHT * visible.len() as f32) > window.viewport_size().height;
        let mut history = Vec::new();
        let rows: Vec<AnyElement> = visible
            .into_iter()
            .enumerate()
            .map(|(i, (source_index, r))| {
                let id = Rc::<str>::from(r.id.as_str());
                let key = format!("run-row-{id}");
                let is_e2e = r.config.head == Head::O2o;
                let focus_text = self.ring(&self.fh(key.clone(), cx), window).then(|| {
                    let base = time::parse(&r.created).map_or_else(
                        || r.name.clone(),
                        |ts| format!("{} · created {}", r.name, time::local_datetime(ts)),
                    );
                    if is_e2e { base + " · end-to-end head: predicts without NMS" } else { base }
                });
                let is_pinned = self.run_compare.ids.iter().any(|x| x == &r.id);
                let needs_history = c.trend && r.epoch > 0;
                let layout = CellLayout { columns: c, name_w, now, select_mode, is_pinned };
                let row = hover_bg(
                    &t,
                    hstack(16.)
                        .id(SharedString::from(key.clone()))
                        .child_some(focus_text, |s| focus_tip(&t, s, ROW_HEIGHT))
                        .px(px(16.))
                        .h(px(ROW_HEIGHT))
                        .rule_b(&t)
                        .when(select_mode && is_pinned, |d| d.bg(t.accent_muted)),
                )
                .on_key_down(cx.listener(keys.at(i)));
                let row = if defer_cells {
                    let cell_id = Rc::clone(&id);
                    let build = cx.processor(move |this, _: (), _, cx| {
                        let id = cell_id.as_ref();
                        if needs_history {
                            this.ensure_run_data(id, cx);
                        }
                        let run = this.store.runs.ready()?.get(source_index).filter(|run| run.id == id)?;
                        Some(this.run_cells(hstack(16.), run, layout, &theme(cx)))
                    });
                    // Leave a real row in the layout and focus chain for every result. Wait for the
                    // final page scroll offset and clip before building cells or requesting history.
                    let cells = canvas(
                        move |bounds, window, cx| {
                            let clip = bounds.intersect(&window.content_mask().bounds);
                            if clip.size.width <= px(0.) || clip.size.height <= px(0.) {
                                return None;
                            }
                            let mut cells = build((), window, cx)?
                                .w(bounds.size.width)
                                .h(px(ROW_HEIGHT - 1.))
                                .into_any_element();
                            let space = size(
                                AvailableSpace::Definite(bounds.size.width),
                                AvailableSpace::Definite(bounds.size.height),
                            );
                            cells.prepaint_as_root(bounds.origin, space, window, cx);
                            Some(cells)
                        },
                        |_, mut cells, window, cx| {
                            if let Some(cells) = cells.as_mut() {
                                cells.paint(window, cx);
                            }
                        },
                    )
                    .size_full();
                    row.child(cells)
                } else {
                    if needs_history {
                        history.push(Rc::clone(&id));
                    }
                    self.run_cells(row, r, layout, &t)
                };
                self.kit(window, cx)
                    .bind(row, &key, 0., move |this, w, cx| {
                        if select_mode {
                            this.toggle_run_compare_pin(id.to_string(), cx);
                        } else {
                            this.navigate(Route::Run(id.to_string()), w, cx);
                        }
                    })
                    .into_any_element()
            })
            .collect();

        for id in history {
            self.ensure_run_data(&id, cx);
        }
        let step = self.next_first_step();
        let mut first = self.first_step_button("runs-first", step, window, cx);
        let empty_retry_ds_stop = self.passing_stop(
            "runs-empty-retry-ds",
            !self.store.runs.is_loading() && total == 0 && ds_err.is_some(),
            cx,
        );
        let (show_all, empty_retry, select_bar) = {
            let mut ui = self.kit(window, cx);
            let show_all = (rows.is_empty() && total > 0).then(|| {
                let lbl = if extra_filter {
                    "Clear filters".into()
                } else if total == 1 {
                    "Show the 1 run".into()
                } else {
                    format!("Show all {total} runs")
                };
                ui.plain("runs-show-all", lbl, |this, w, cx| {
                    this.run_filter = RunFilter::All;
                    this.run_family_filter = None;
                    this.run_arch_filter = None;
                    this.run_search.update(cx, |i, cx| i.set_text("", cx));
                    w.focus(&this.run_search.read(cx).focus_handle(cx));
                    cx.notify();
                })
            });
            let empty_retry = (!self.store.runs.is_loading() && total == 0 && ds_err.is_some()).then(|| {
                ui.sec("runs-empty-retry-ds", "Retry datasets", "icons/refresh-cw.svg", |this, _, cx| {
                    this.retry_datasets(cx)
                })
            });
            let select_bar = select_mode.then(|| {
                let open_cmp = if pinned_n >= 2 {
                    ui.pri(
                        "runs-sel-open",
                        format!("Compare {pinned_n} runs"),
                        "icons/git-compare-arrows.svg",
                        |this, w, cx| this.open_run_compare(None, w, cx),
                    )
                } else {
                    ui.dis(
                        "runs-sel-open",
                        "Compare selected",
                        Btn::Primary,
                        "icons/git-compare-arrows.svg",
                        "Click at least 2 runs below to compare them",
                    )
                };
                let clear_btn = ui.plain("runs-sel-clear", "Clear", |this, _, cx| {
                    this.run_compare.ids.clear();
                    this.run_compare.pinned_run = None;
                    cx.notify();
                });
                panel(&t).bg(t.bg_raised).pad_xy(14., 8.).wrap_between(8.).pair(
                    text(ty::SM, t.text_secondary).child(format!(
                        "{pinned_n} of {} runs pinned · click rows below to pin or unpin",
                        super::compare_data::RUN_COMPARE_MAX
                    )),
                    hstack(8.).pair(clear_btn, open_cmp),
                )
            });
            (show_all, empty_retry, select_bar)
        };
        let table = panel(&t).overflow_hidden().child(head).map(|d| {
            if self.store.runs.is_loading() {
                d.child(loading_rows(&t, "runs", 6))
            } else if total == 0 {
                if let Some(err) = ds_err.as_ref() {
                    d.child(
                        empty_state(
                            &t,
                            "icons/circle-alert.svg",
                            "Datasets didn't load",
                            &format!("{} · retry datasets to start a run.", err.message),
                            Tone::Danger,
                        )
                        .children(empty_retry),
                    )
                } else {
                    let body = match step {
                        FirstStep::AddDataset => "Training needs a dataset first: add a YOLO or COCO folder, or generate a synthetic one.",
                        _ => "Start one with New run: pick a dataset, an architecture and how long to train.",
                    };
                    d.child(
                        empty_state(&t, "icons/activity.svg", "No runs yet", body, Tone::Neutral)
                            .child_some(empty_retry_ds_stop.clone(), |fh| div().track_focus(&fh))
                            .children(first.take()),
                    )
                }
            } else if rows.is_empty() {
                d.child(
                    empty_state(&t, "icons/activity.svg", "No runs here", "Runs matching this filter will show up here.", Tone::Neutral)
                        .children(show_all),
                )
            } else {
                d.children(rows)
            }
        });
        let narrowed = shown_line(visible_count, total)
            .map(|line| text(ty::SM, t.text_tertiary).tnum().px(px(16.)).child(line));
        let toolbar = hwrap(12.)
            .child(seg)
            .child(fam_seg)
            .child(arch_seg)
            .child(div().grow_from(8.))
            .child(hstack(12.).flex_none().children(select_toggle).child(search));
        let body = vstack(12.).child(toolbar).children(select_bar).child(table).children(narrowed);
        self.page_frame(&t, header, body, cx)
    }

    fn run_cells<T: ParentElement + IntoElement>(&self, row: T, r: &Run, layout: CellLayout, t: &Theme) -> T {
        let CellLayout { columns: c, name_w, now, select_mode, is_pinned } = layout;
        let is_e2e = r.config.head == Head::O2o;
        let run_arch = self.store.run_arch(r);
        let stale = self.store.run_is_stale(r);
        let dur = if stale { "–".into() } else { duration_of(r, now).map_or("–".into(), time::duration) };
        let created_at = time::parse(&r.created);
        let created = created_at.map_or(String::new(), |ts| time::ago(ts, now));
        let progress_cell = match r.status {
            RunStatus::Queued => text(ty::SM, t.text_tertiary)
                .whitespace_nowrap()
                .ellipsis()
                .child(if stale { "Queued".into() } else { waiting_text(r) })
                .into_any_element(),
            _ => run_progress_cell(t, r, stale, 56.).into_any_element(),
        };
        let trend = c.trend.then(|| {
            let vals = self
                .ready_run_data(&r.id)
                .map(|d| d.metrics.epochs.iter().map(|e| e.val.map50_95).collect())
                .unwrap_or_default();
            run_trend(t, vals, r.epochs, !stale && r.status == RunStatus::Running)
        });
        let best = r.best.as_ref().map_or(text(ty::SM, t.text_tertiary).child("–"), |b| {
            text(ty::SM, t.text_primary).med().tnum().child(f3(b.map50_95))
        });

        row.child(
            hstack(8.)
                .id(SharedString::from(format!("rn-{}", r.id)))
                .grow_from(RUN_NAME_MIN)
                .when(may_overflow(&r.name, ty::SM.size, name_w), |d| d.tooltip(tip(r.name.clone(), None)))
                .child_if(select_mode, || {
                    div()
                        .size(px(16.))
                        .flex_none()
                        .surface_box(
                            if is_pinned { t.accent_solid } else { t.bg_raised },
                            if is_pinned { t.accent_solid } else { t.line_control },
                            4.,
                        )
                        .center()
                        .child_if(is_pinned, || icon("icons/check.svg", 11., t.accent_on))
                })
                .child(text(ty::SM, t.text_primary).med().grow().ellipsis().child(r.name.clone())),
        )
        .child(
            hstack(4.)
                .w_fix(96.)
                .child(
                    text(ty::SM, if run_arch.is_v2() { t.accent_text } else { t.text_secondary })
                        .whitespace_nowrap()
                        .child(run_arch.as_str()),
                )
                .child_if(run_arch.is_v2() && !is_e2e, || badge(t, "v2", Tone::Accent))
                .child_if(is_e2e, || e2e_tag(t, format!("e2e-r-{}", r.id))),
        )
        .child_if(c.dataset, || {
            text(ty::SM, t.text_secondary).w_fix(120.).ellipsis().child(self.store.run_dataset_name(r))
        })
        .child_if(c.setup, || {
            tnum_sm(t.text_secondary, format!("{} px · {}", r.config.imgsz, r.config.batch))
                .w_fix(120.)
                .whitespace_nowrap()
        })
        .child(fixed_cell(96., status_dot(t, r, &format!("row-{}", r.id), stale)))
        .child(fixed_cell(120., progress_cell))
        .child(right_cell(96., best))
        .children(trend.map(|el| fixed_cell(TREND_W, el)))
        .child_if(c.duration, || right_tnum(t.text_secondary, 80., dur))
        .when(c.created, |d| {
            d.child(
                right_tnum(t.text_tertiary, 80., created)
                    .id(SharedString::from(format!("rc-{}", r.id)))
                    .when_some(created_at, |d, ts| d.tooltip(tip(time::local_datetime(ts), None)))
                    .whitespace_nowrap(),
            )
        })
    }
}

/// Sorts `runs` stably by `(column_key, descending)`. Missing or non-finite values always sort last.
fn sort_runs(runs: &mut [(usize, &Run)], sort: Option<(&str, bool)>, now: i64) {
    let Some((k, desc)) = sort else { return };
    let score = |r: &Run| -> Option<f64> {
        match k {
            "best" => r.best.as_ref().map(|b| b.map50_95 as f64),
            "duration" => duration_of(r, now),
            _ => time::parse(&r.created).map(|t| t as f64),
        }
    };
    runs.sort_by(|(_, a), (_, b)| {
        match (score(a).filter(|v| v.is_finite()), score(b).filter(|v| v.is_finite())) {
            (Some(va), Some(vb)) => {
                if desc {
                    vb.total_cmp(&va)
                } else {
                    va.total_cmp(&vb)
                }
            }
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        }
    });
}

/// Family totals span the whole list. Scale totals respect the selected family.
fn arch_filter_labels(
    arches: impl Iterator<Item = ModelArch>,
    family: Option<ArchFamily>,
) -> ([String; 3], [String; 6]) {
    let mut families = [0usize; 3];
    let mut scales = [0usize; 6];
    for arch in arches {
        families[0] += 1;
        families[if arch.is_v2() { 2 } else { 1 }] += 1;
        if family.is_none_or(|f| f == arch.family) {
            scales[0] += 1;
            scales[match arch.scale {
                Arch::N => 1,
                Arch::S => 2,
                Arch::M => 3,
                Arch::L => 4,
                Arch::X => 5,
            }] += 1;
        }
    }
    let family_labels = ["All", "v1", "v2"];
    let scale_labels = ["All", "n", "s", "m", "l", "x"];
    (
        std::array::from_fn(|i| nbsp_count(family_labels[i], families[i])),
        std::array::from_fn(|i| nbsp_count(scale_labels[i], scales[i])),
    )
}

impl crate::screens::kit::ScreenUi<'_, '_, '_, '_> {
    /// The Runs and Models lists have independent selections but share counts and option order.
    pub(in crate::screens) fn arch_filters(
        &mut self,
        keys: (&str, &str),
        arches: impl Iterator<Item = ModelArch>,
        (family, scale): (Option<ArchFamily>, Option<Arch>),
        set_family: impl Fn(&mut FoloApp, Option<ArchFamily>) + 'static,
        set_scale: impl Fn(&mut FoloApp, Option<Arch>) + 'static,
    ) -> (crate::screens::kit::S, crate::screens::kit::S) {
        let (families, scales) = arch_filter_labels(arches, family);
        let family = self.enum_seg(
            keys.0,
            &[None, Some(ArchFamily::Folo), Some(ArchFamily::Folo2)],
            &families.each_ref().map(String::as_str),
            family,
            set_family,
        );
        let scale = self.enum_seg(
            keys.1,
            &[None, Some(Arch::N), Some(Arch::S), Some(Arch::M), Some(Arch::L), Some(Arch::X)],
            &scales.each_ref().map(String::as_str),
            scale,
            set_scale,
        );
        (family, scale)
    }
}

fn shown_line(shown: usize, total: usize) -> Option<String> {
    (shown < total).then(|| format!("{shown} of {}", plural(total, "run")))
}

fn matches_filter(r: &Run, f: RunFilter) -> bool {
    match f {
        RunFilter::All => true,
        RunFilter::Active => r.status.is_active(),
        RunFilter::Completed => matches!(r.status, RunStatus::Completed | RunStatus::Stopped),
        RunFilter::Failed => r.status == RunStatus::Failed,
    }
}

const RUN_NAME_MIN: f32 = 140.;
const RUN_SLACK: f32 = 32. + 2. + 8.;
const TREND_W: f32 = 96.;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RunCols {
    pub trend: bool,
    pub created: bool,
    pub dataset: bool,
    pub duration: bool,
    pub setup: bool,
}

impl RunCols {
    const BASE: [f32; 4] = [96., 96., 120., 96.];
    const WIDTHS: [f32; 5] = [TREND_W, 80., 120., 80., 120.];

    pub fn fit(content: f32) -> Self {
        let n = fit_prefix(content, &Self::BASE, &Self::WIDTHS, RUN_NAME_MIN + RUN_SLACK);
        Self { trend: n >= 1, created: n >= 2, dataset: n >= 3, duration: n >= 4, setup: n >= 5 }
    }

    fn fixed(&self) -> f32 {
        let opt = [
            (self.trend, TREND_W),
            (self.created, 80.),
            (self.dataset, 120.),
            (self.duration, 80.),
            (self.setup, 120.),
        ];
        fixed_cols_width(&Self::BASE, &opt)
    }
}

fn run_trend(t: &crate::theme::Theme, values: Vec<f32>, epochs: u32, live: bool) -> AnyElement {
    const H: f32 = 20.;
    const INSET: f32 = 3.;
    let values: Vec<f32> = values.into_iter().filter(|v| v.is_finite()).collect();
    let n = values.len();
    if n < 2 {
        return div().h(px(H)).into_any_element();
    }
    let hi = values.iter().copied().fold(0.1f32, f32::max);
    let span = (epochs.max(n as u32) - 1).max(1) as f32;
    let w = 2. * INSET + (TREND_W - 2. * INSET) * ((n - 1) as f32 / span);
    let end = (w - INSET, INSET + (H - 2. * INSET) * (1. - (values[n - 1] / hi).clamp(0.0, 1.0)));
    div()
        .relative()
        .w(px(TREND_W))
        .h(px(H))
        .child(div().w(px(w)).h(px(H)).child(crate::charts::sparkline_in(
            t,
            std::sync::Arc::new(values),
            t.text_tertiary,
            H,
            false,
            Some((0., hi)),
        )))
        .child_if(live, || {
            div()
                .absolute()
                .left(px(end.0 - 2.5))
                .top(px(end.1 - 2.5))
                .size(px(5.))
                .rounded_full()
                .bg(t.accent_fill())
        })
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::{arch_filter_labels, shown_line, sort_runs};
    use crate::api::{Arch, Backend, BestEpoch, Run};

    #[test]
    fn scale_counts_follow_the_family_but_family_counts_stay_global() {
        use crate::arch::{ArchFamily, ModelArch};

        let items = [ModelArch::v1(Arch::N), ModelArch::v2(Arch::S), ModelArch::v2(Arch::X)];
        let (families, scales) = arch_filter_labels(items.into_iter(), Some(ArchFamily::Folo2));
        assert_eq!(families, ["All\u{a0}3", "v1\u{a0}1", "v2\u{a0}2"]);
        assert_eq!(scales, ["All\u{a0}2", "n\u{a0}0", "s\u{a0}1", "m\u{a0}0", "l\u{a0}0", "x\u{a0}1"]);
    }

    #[test]
    fn run_list_sorting_and_arch_filter_labels() {
        let base = crate::api::mock::MockBackend::new(4200, true).runs().unwrap().remove(0);
        let mk = |id: &str, best: Option<f32>, st: Option<&str>, fin: Option<&str>, cr: &str| Run {
            id: id.into(),
            name: id.into(),
            best: best.map(|m| BestEpoch { epoch: 1, map50_95: m }),
            started: st.map(str::to_string),
            finished: fin.map(str::to_string),
            paused_s: None,
            created: cr.into(),
            ..base.clone()
        };
        let now = crate::api::time::parse("2026-11-10T12:00:00Z").unwrap();
        let initial = [
            mk("none_first", None, None, None, "not-a-timestamp"),
            mk(
                "low",
                Some(0.20),
                Some("2026-11-10T11:59:00Z"),
                Some("2026-11-10T11:59:10Z"),
                "2026-11-01T00:00:00Z",
            ),
            mk("nan", Some(f32::NAN), None, None, ""),
            mk(
                "high",
                Some(0.80),
                Some("2026-11-10T11:00:00Z"),
                Some("2026-11-10T11:10:00Z"),
                "2026-11-05T00:00:00Z",
            ),
        ];
        for key in ["best", "duration", "created"] {
            for (desc, want) in
                [(true, ["high", "low", "none_first", "nan"]), (false, ["low", "high", "none_first", "nan"])]
            {
                let mut s: Vec<_> = initial.iter().enumerate().collect();
                sort_runs(&mut s, Some((key, desc)), now);
                assert_eq!(
                    s.iter().map(|(_, r)| r.id.as_str()).collect::<Vec<_>>(),
                    want,
                    "{key} desc={desc}"
                );
            }
        }
        let runs: Vec<Run> = [Arch::N, Arch::N, Arch::S, Arch::L]
            .map(|a| {
                let mut r = base.clone();
                r.config.arch = a;
                r
            })
            .into();
        let (families, scales) =
            arch_filter_labels(runs.iter().map(|r| crate::arch::ModelArch::v1(r.config.arch)), None);
        assert_eq!(families, ["All\u{a0}4", "v1\u{a0}4", "v2\u{a0}0"]);
        assert_eq!(scales, ["All\u{a0}4", "n\u{a0}2", "s\u{a0}1", "m\u{a0}0", "l\u{a0}1", "x\u{a0}0"]);
        for (s, t, w) in [(3, 10, Some("3 of 10 runs")), (0, 1, Some("0 of 1 run")), (10, 10, None)] {
            assert_eq!(shown_line(s, t).as_deref(), w);
        }
    }
}
