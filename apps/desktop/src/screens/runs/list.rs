//! The run list: its status filters, sorting and the runs table.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Focusable, InteractiveElement, IntoElement, KeyDownEvent, ParentElement,
    SharedString, StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{RunDivExt, duration_of, hstack, hwrap, nbsp_count, vstack};
use crate::api::{Arch, Head, Label, Run, RunStatus, time};
use crate::app::{FoloApp, Route, RunFilter, act};
use crate::arch::{ArchFamily, ModelArch};
use crate::controls::{Btn, focus_tip, tip};
use crate::screens::{FirstStep, loading_rows, page_header, th};
use crate::theme::{theme, ty};
use crate::ui::*;

/// Filters `runs` by status, optional architecture family, optional scale, and case-insensitive
/// substring query across run name, id, dataset name, canonical architecture, and status label.
pub fn filter_runs_with_family<'a>(
    runs: &'a [Run],
    status: RunFilter,
    family: Option<ArchFamily>,
    arch: Option<Arch>,
    query: &str,
    dataset_name: impl Fn(&Run) -> String,
    arch_of: impl Fn(&Run) -> ModelArch,
) -> Vec<&'a Run> {
    let q = query.trim().to_lowercase();
    runs.iter()
        .filter(|r| {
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
}

impl FoloApp {
    pub fn runs(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let runs = self.store.runs.ready().cloned().unwrap_or_default();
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
            let mut ui = self.ui_ctx(window, cx);
            if let Some(err) = ds_err.as_ref().filter(|_| runs_ok) {
                header_actions.push(
                    ui.sec("runs-retry-ds", "Retry datasets", Some("icons/refresh-cw.svg"), |this, _, cx| {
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
                ui.sec("runs-compare", lbl, Some("icons/git-compare-arrows.svg"), |this, w, cx| {
                    this.open_run_compare(None, w, cx)
                })
                .tooltip(tip("Overlay loss & mAP curves and diff hyperparameters of 2–4 runs", None))
            } else {
                ui.dis(
                    "runs-compare",
                    "Compare runs",
                    Btn::Secondary,
                    Some("icons/git-compare-arrows.svg"),
                    "Train at least two runs to compare them side by side",
                )
            };
            let new_btn = match new_disabled {
                Some(why) => ui.dis("runs-new", "New run", Btn::Primary, Some("icons/plus.svg"), why),
                None => ui
                    .btn("runs-new", "New run", Btn::Primary, Some("icons/plus.svg"), |this, w, cx| {
                        this.open_new_run(None, w, cx)
                    })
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
            let fam_items = [(None, "All"), (Some(ArchFamily::Folo), "v1"), (Some(ArchFamily::Folo2), "v2")]
                .map(|(f, n)| {
                    (
                        f,
                        n,
                        runs.iter().filter(|r| f.is_none_or(|w| self.store.run_arch(r).family == w)).count(),
                    )
                });
            let arch_labels = arch_filter_labels(&runs, self.run_family_filter, |r| self.store.run_arch(r));
            let arch_refs: Vec<&str> = arch_labels.iter().map(String::as_str).collect();
            let archs = [None, Some(Arch::N), Some(Arch::S), Some(Arch::M), Some(Arch::L), Some(Arch::X)];
            let arch_sel = archs.iter().position(|a| *a == self.run_arch_filter).unwrap_or(0);
            let mut ui = self.ui_ctx(window, cx);
            let seg =
                ui.count_seg("runs-filter", &status_items, self.run_filter, |this, v, _| this.run_filter = v);
            let fam_seg =
                ui.count_seg("runs-family-filter", &fam_items, self.run_family_filter, |this, v, cx| {
                    this.run_family_filter = v;
                    cx.notify();
                });
            let arch_seg = ui.seg("runs-arch-filter", &arch_refs, arch_sel, move |this, i, _, cx| {
                this.run_arch_filter = archs[i];
                cx.notify();
            });
            let select_toggle = (total >= 2).then(|| {
                let (lbl, kind) = if select_mode {
                    ("Done selecting", Btn::Primary)
                } else {
                    ("Pin to compare", Btn::Secondary)
                };
                ui.btn("runs-select-cmp", lbl, kind, Some("icons/pin.svg"), |this, _, cx| {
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
        let mut visible: Vec<Run> = filter_runs_with_family(
            &runs,
            self.run_filter,
            self.run_family_filter,
            self.run_arch_filter,
            &query,
            |r| self.store.run_dataset_name(r),
            |r| self.store.run_arch(r),
        )
        .into_iter()
        .cloned()
        .collect();
        sort_runs(&mut visible, self.runs_sort, now);
        let ids: Vec<String> = visible.iter().map(|r| r.id.clone()).collect();
        let content = self.content_width(window);
        let c = RunCols::fit(content);
        let name_w = (content - c.fixed() - RUN_SLACK).clamp(RUN_NAME_MIN, 360.);
        let sort_th = |k: &'static str, label: &'static str, w: f32, cx: &mut Context<Self>| {
            self.sort_th_on(self.runs_sort, |a| &mut a.runs_sort, "rsort", k, label, w, true, window, cx)
        };
        let head = hstack(16.)
            .px(px(16.))
            .h(px(36.))
            .rule_b(&t)
            .child(th(&t, "Run").flex_1().min_w(px(RUN_NAME_MIN)))
            .child(th(&t, "Architecture").w_fix(96.))
            .when(c.dataset, |d| d.child(th(&t, "Dataset").w_fix(120.)))
            .when(c.setup, |d| d.child(th(&t, "Image size · batch").w_fix(120.)))
            .child(th(&t, "Status").w_fix(96.))
            .child(th(&t, "Progress").w_fix(120.))
            .child(sort_th("best", "Best mAP50-95", 96., cx))
            .when(c.trend, |d| d.child(th(&t, "Trend").w_fix(TREND_W)))
            .when(c.duration, |d| d.child(sort_th("duration", "Duration", 80., cx)))
            .when(c.created, |d| d.child(sort_th("created", "Created", 80., cx)));

        let rows: Vec<AnyElement> = visible
            .iter()
            .enumerate()
            .map(|(i, r)| {
                let ds = self.store.run_dataset_name(r);
                let dur = duration_of(r, now).map_or("–".into(), time::duration);
                let created_at = time::parse(&r.created);
                let created = created_at.map_or(String::new(), |ts| time::ago(ts, now));
                let progress_cell = match r.status {
                    RunStatus::Queued => text(ty::SM, t.text_tertiary)
                        .whitespace_nowrap()
                        .ellipsis()
                        .child(waiting_text(r))
                        .into_any_element(),
                    _ => run_progress_cell(&t, r, true, 56.).into_any_element(),
                };
                let trend = c.trend.then(|| {
                    if r.epoch > 0 {
                        self.ensure_run_data(&r.id, cx);
                    }
                    let vals = self
                        .ready_run_data(&r.id)
                        .map(|d| d.metrics.epochs.iter().map(|e| e.val.map50_95).collect())
                        .unwrap_or_default();
                    run_trend(&t, vals, r.epochs, r.status == RunStatus::Running)
                });
                let best = r.best.as_ref().map_or(text(ty::SM, t.text_tertiary).child("–"), |b| {
                    text(ty::SM, t.text_primary).med().tnum().child(f3(b.map50_95))
                });
                let (id, key, ids_up) = (r.id.clone(), format!("run-row-{}", r.id), ids.clone());
                let is_e2e = r.config.head == Head::O2o;
                let focus_text = self.ring(&self.fh(key.clone(), cx), window).then(|| {
                    let base = created_at.map_or(r.name.clone(), |ts| {
                        format!("{} · created {}", r.name, time::local_datetime(ts))
                    });
                    if is_e2e { base + " · end-to-end head: predicts without NMS" } else { base }
                });
                let is_pinned = self.run_compare.ids.iter().any(|x| x == &r.id);
                let run_arch = self.store.run_arch(r);
                let row = hstack(16.)
                    .id(SharedString::from(key.clone()))
                    .when_some(focus_text, |d, s| d.child(focus_tip(&t, s, 36.)))
                    .px(px(16.))
                    .h(px(36.))
                    .rule_b(&t)
                    .when(select_mode && is_pinned, |d| d.bg(t.accent_muted))
                    .cursor_pointer()
                    .hover(|s| s.bg(t.bg_hover))
                    .active(|s| s.bg(t.bg_active))
                    .on_key_down(cx.listener(move |this, ev: &KeyDownEvent, w, cx| {
                        let m = &ev.keystroke.modifiers;
                        if m.control || m.alt || m.platform || m.shift {
                            return;
                        }
                        let next = match ev.keystroke.key.as_str() {
                            "down" => i + 1,
                            "up" if i > 0 => i - 1,
                            "home" if i > 0 => 0,
                            "end" if i + 1 < ids_up.len() => ids_up.len() - 1,
                            _ => return,
                        };
                        if let Some(id) = ids_up.get(next) {
                            this.focus_key_and_reveal(&format!("run-row-{id}"), w, cx);
                            cx.stop_propagation();
                        }
                    }))
                    .child(
                        hstack(8.)
                            .id(SharedString::from(format!("rn-{}", r.id)))
                            .flex_1()
                            .min_w(px(RUN_NAME_MIN))
                            .when(may_overflow(&r.name, ty::SM.size, name_w), |d| {
                                d.tooltip(tip(r.name.clone(), None))
                            })
                            .when(select_mode, |d| {
                                d.child(
                                    div()
                                        .size(px(16.))
                                        .flex_none()
                                        .rounded(px(4.))
                                        .surface(
                                            if is_pinned { t.accent_solid } else { t.bg_raised },
                                            if is_pinned { t.accent_solid } else { t.line_control },
                                        )
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .when(is_pinned, |d| {
                                            d.child(icon("icons/check.svg", 11., t.accent_on))
                                        }),
                                )
                            })
                            .child(
                                text(ty::SM, t.text_primary)
                                    .med()
                                    .grow_min0()
                                    .ellipsis()
                                    .child(r.name.clone()),
                            ),
                    )
                    .child(
                        hstack(4.)
                            .w_fix(96.)
                            .child(
                                text(ty::SM, if run_arch.is_v2() { t.accent_text } else { t.text_secondary })
                                    .whitespace_nowrap()
                                    .child(run_arch.as_str()),
                            )
                            .when(run_arch.is_v2() && !is_e2e, |d| d.child(badge(&t, "v2", Tone::Accent)))
                            .when(is_e2e, |d| d.child(e2e_tag(&t, format!("e2e-r-{}", r.id)))),
                    )
                    .when(c.dataset, |d| {
                        d.child(text(ty::SM, t.text_secondary).w_fix(120.).ellipsis().child(ds))
                    })
                    .when(c.setup, |d| {
                        d.child(
                            text(ty::SM, t.text_secondary)
                                .w_fix(120.)
                                .tnum()
                                .whitespace_nowrap()
                                .child(format!("{} px · {}", r.config.imgsz, r.config.batch)),
                        )
                    })
                    .child(div().w_fix(96.).child(status_dot(&t, r, &format!("row-{}", r.id))))
                    .child(div().w_fix(120.).child(progress_cell))
                    .child(div().w_fix(96.).flex().justify_end().child(best))
                    .children(trend.map(|el| div().w_fix(TREND_W).child(el)))
                    .when(c.duration, |d| {
                        d.child(text(ty::SM, t.text_secondary).tnum().w_fix(80.).text_right().child(dur))
                    })
                    .when(c.created, |d| {
                        d.child(
                            text(ty::SM, t.text_tertiary)
                                .id(SharedString::from(format!("rc-{}", r.id)))
                                .when_some(created_at, |d, ts| d.tooltip(tip(time::local_datetime(ts), None)))
                                .tnum()
                                .w_fix(80.)
                                .whitespace_nowrap()
                                .text_right()
                                .child(created),
                        )
                    });
                self.bind(
                    row,
                    &key,
                    0.,
                    window,
                    cx,
                    act(move |this, w, cx| {
                        if select_mode {
                            this.toggle_run_compare_pin(id.clone(), cx);
                        } else {
                            this.navigate(Route::Run(id.clone()), w, cx);
                        }
                    }),
                )
                .into_any_element()
            })
            .collect();

        let step = self.next_first_step();
        let mut first = self.first_step_button("runs-first", step, window, cx);
        let empty_retry_ds_stop = self.passing_stop(
            "runs-empty-retry-ds",
            !self.store.runs.is_loading() && total == 0 && ds_err.is_some(),
            cx,
        );
        let (show_all, empty_retry, select_bar) = {
            let mut ui = self.ui_ctx(window, cx);
            let show_all = (rows.is_empty() && total > 0).then(|| {
                let lbl = if extra_filter {
                    "Clear filters".into()
                } else if total == 1 {
                    "Show the 1 run".into()
                } else {
                    format!("Show all {total} runs")
                };
                ui.sec("runs-show-all", lbl, None, |this, w, cx| {
                    this.run_filter = RunFilter::All;
                    this.run_family_filter = None;
                    this.run_arch_filter = None;
                    this.run_search.update(cx, |i, cx| i.set_text("", cx));
                    w.focus(&this.run_search.read(cx).focus_handle(cx));
                    cx.notify();
                })
            });
            let empty_retry = (!self.store.runs.is_loading() && total == 0 && ds_err.is_some()).then(|| {
                ui.sec(
                    "runs-empty-retry-ds",
                    "Retry datasets",
                    Some("icons/refresh-cw.svg"),
                    |this, _, cx| this.retry_datasets(cx),
                )
            });
            let select_bar = select_mode.then(|| {
                let open_cmp = if pinned_n >= 2 {
                    ui.btn(
                        "runs-sel-open",
                        format!("Compare {pinned_n} runs"),
                        Btn::Primary,
                        Some("icons/git-compare-arrows.svg"),
                        |this, w, cx| this.open_run_compare(None, w, cx),
                    )
                } else {
                    ui.dis(
                        "runs-sel-open",
                        "Compare selected",
                        Btn::Primary,
                        Some("icons/git-compare-arrows.svg"),
                        "Click at least 2 runs below to compare them",
                    )
                };
                let clear_btn = ui.sec("runs-sel-clear", "Clear", None, |this, _, cx| {
                    this.run_compare.ids.clear();
                    this.run_compare.pinned_run = None;
                    cx.notify();
                });
                panel(&t)
                    .bg(t.bg_raised)
                    .pad_xy(14., 8.)
                    .wrap_between(8.)
                    .child(text(ty::SM, t.text_secondary).child(format!(
                        "{pinned_n} of {} runs pinned · click rows below to pin or unpin",
                        super::compare_data::RUN_COMPARE_MAX
                    )))
                    .child(hstack(8.).child(clear_btn).child(open_cmp))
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
                            .when_some(empty_retry_ds_stop.clone(), |d, fh| d.child(div().track_focus(&fh)))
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
        let narrowed = shown_line(ids.len(), total)
            .map(|line| text(ty::SM, t.text_tertiary).tnum().px(px(16.)).child(line));
        let toolbar = hwrap(12.)
            .child(seg)
            .child(fam_seg)
            .child(arch_seg)
            .child(div().flex_1().min_w(px(8.)))
            .children(select_toggle)
            .child(search);
        let body = vstack(12.).child(toolbar).children(select_bar).child(table).children(narrowed);
        self.page_frame(&t, header, body, cx)
    }
}

/// Sorts `runs` stably by `(column_key, descending)`. Missing or non-finite values always sort last.
pub(crate) fn sort_runs(runs: &mut [Run], sort: Option<(&str, bool)>, now: i64) {
    let Some((k, desc)) = sort else { return };
    let score = |r: &Run| -> Option<f64> {
        match k {
            "best" => r.best.as_ref().map(|b| b.map50_95 as f64),
            "duration" => duration_of(r, now),
            _ => time::parse(&r.created).map(|t| t as f64),
        }
    };
    runs.sort_by(|a, b| match (score(a).filter(|v| v.is_finite()), score(b).filter(|v| v.is_finite())) {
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
    });
}

fn arch_filter_labels(
    runs: &[Run],
    family: Option<ArchFamily>,
    arch_of: impl Fn(&Run) -> ModelArch,
) -> Vec<String> {
    [
        (None, "All"),
        (Some(Arch::N), "n"),
        (Some(Arch::S), "s"),
        (Some(Arch::M), "m"),
        (Some(Arch::L), "l"),
        (Some(Arch::X), "x"),
    ]
    .iter()
    .map(|&(arch, name)| {
        let n = runs
            .iter()
            .filter(|r| {
                let ra = arch_of(r);
                family.is_none_or(|f| ra.family == f) && arch.is_none_or(|w| ra.scale == w)
            })
            .count();
        nbsp_count(name, n)
    })
    .collect()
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
    const BASE_SUM: f32 = (96. + 16.) + (96. + 16.) + (120. + 16.) + (96. + 16.);
    const WIDTHS: [f32; 5] = [TREND_W, 80., 120., 80., 120.];

    pub fn fit(content: f32) -> Self {
        let (mut used, mut n) = (Self::BASE_SUM, 0usize);
        for w in Self::WIDTHS {
            if used + w + 16. + RUN_NAME_MIN + RUN_SLACK > content {
                break;
            }
            used += w + 16.;
            n += 1;
        }
        Self { trend: n >= 1, created: n >= 2, dataset: n >= 3, duration: n >= 4, setup: n >= 5 }
    }

    fn fixed(&self) -> f32 {
        let on = [self.trend, self.created, self.dataset, self.duration, self.setup];
        Self::BASE_SUM
            + Self::WIDTHS.into_iter().zip(on).filter(|(_, o)| *o).map(|(w, _)| w + 16.).sum::<f32>()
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
        .when(live, |d| {
            d.child(
                div()
                    .absolute()
                    .left(px(end.0 - 2.5))
                    .top(px(end.1 - 2.5))
                    .size(px(5.))
                    .rounded_full()
                    .bg(t.accent_fill()),
            )
        })
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use super::{RunCols, arch_filter_labels, shown_line, sort_runs};
    use crate::api::{Arch, Backend, BestEpoch, Run};

    #[test]
    fn missing_run_sort_values_always_sort_last_in_both_directions() {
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
        let initial = vec![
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
                let mut sorted = initial.clone();
                sort_runs(&mut sorted, Some((key, desc)), now);
                assert_eq!(
                    sorted.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
                    want,
                    "{key} desc={desc}"
                );
            }
        }
    }

    #[test]
    fn arch_filter_labels_shown_line_and_columns() {
        let base = crate::api::mock::MockBackend::new(4200, true).runs().unwrap().remove(0);
        let runs: Vec<Run> = [Arch::N, Arch::N, Arch::S, Arch::L]
            .map(|arch| {
                let mut r = base.clone();
                r.config.arch = arch;
                r
            })
            .into();
        assert_eq!(
            arch_filter_labels(&runs, None, |r| crate::arch::ModelArch::v1(r.config.arch)),
            ["All\u{a0}4", "n\u{a0}2", "s\u{a0}1", "m\u{a0}0", "l\u{a0}1", "x\u{a0}0"]
        );
        for (s, t, w) in [
            (3, 10, Some("3 of 10 runs")),
            (0, 10, Some("0 of 10 runs")),
            (0, 1, Some("0 of 1 run")),
            (10, 10, None),
            (0, 0, None),
        ] {
            assert_eq!(shown_line(s, t).as_deref(), w);
        }
        let (c872, c1000, c1160) = (RunCols::fit(872.), RunCols::fit(1000.), RunCols::fit(1160.));
        assert!(c872.trend && c872.created && !c872.dataset && !c872.duration && !c872.setup);
        assert!(c1000.trend && c1000.created && c1000.dataset && !c1000.duration);
        assert!(c1160.duration && !c1160.setup);
        assert_eq!(
            RunCols::fit(1392.),
            RunCols { trend: true, created: true, dataset: true, duration: true, setup: true }
        );
        for w in [872., 1000., 1160., 1392.] {
            assert!(w - RunCols::fit(w).fixed() - super::RUN_SLACK >= super::RUN_NAME_MIN, "{w}");
        }
    }
}
