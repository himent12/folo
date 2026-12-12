//! A benchmark's Leaderboard tab: who can run, sortable ranked entries, baseline pinning with
//! `+/-` deltas, expandable error panels, and progress tooltips.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, FontWeight, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::cells::{delta_el, name_with_badges, num_cell, tnum_cell};
use super::format::{
    agent_name, axis_compact, axis_short, axis_text, contestant_line, entry_frac, partial_why, pct, ranks,
    score_text,
};
use super::{
    axis_val, cmp_opt_f32, col, hstack, hwrap, id_div, sm, sm_tnum, table_head, tip0, vstack, w_fix,
};
use crate::api::{Bench, BenchAxis, BenchEntry, BenchEntryStatus, Label};
use crate::app::{FoloApp, Route};
use crate::bench::{BenchForm, Contender, model_fits};
use crate::controls::Btn;
use crate::screens::{loading_rows, th};
use crate::store::Load;
use crate::theme::{Theme, radius, size as tsize, ty};
use crate::ui::*;

// Keep the interval beside its estimate. It applies to mAP, not the weighted score.
const MAP_W: f32 = 92.;

fn measured_map(entry: &BenchEntry) -> Option<(f32, Option<[f32; 2]>)> {
    if entry.status != BenchEntryStatus::Done {
        return None;
    }
    let map = entry.map50_95?;
    Some((map, entry.ci95))
}

#[derive(Clone, Copy)]
struct BoardCols {
    rank_w: f32,
    entry_min_w: f32,
    score_w: f32,
    axis_w: [f32; 5],
    actions_w: f32,
    gap: f32,
    pad_x: f32,
    compact: bool,
}

impl BoardCols {
    fn for_width(content_width: f32, confirming: bool) -> Self {
        let (compact, actions_w) = (
            content_width < 870. + MAP_W + if confirming { 76. } else { 12. },
            if confirming { 132. } else { 68. },
        );
        let (rank_w, entry_min_w, score_w, axis_w, gap, pad_x) = if compact {
            (20., if confirming { 112. } else { 176. }, 52., [48., 48., 46., 44., 44.], 6., 12.)
        } else {
            (24., 160., 68., [74., 70., 76., 64., 64.], 12., 16.)
        };
        Self { rank_w, entry_min_w, score_w, axis_w, actions_w, gap, pad_x, compact }
    }
}

/// Sort column key for a benchmark axis.
pub(crate) fn axis_key(a: BenchAxis) -> &'static str {
    match a {
        BenchAxis::Accuracy => "accuracy",
        BenchAxis::Robustness => "robustness",
        BenchAxis::SelfLabeling => "self_labeling",
        BenchAxis::Calibration => "calibration",
        BenchAxis::Localization => "localization",
    }
}

/// Numeric value for leaderboard sorting (Score on 0–100, axes on 0–1).
pub(crate) fn entry_metric(e: &BenchEntry, key: &str) -> Option<f32> {
    match key {
        "score" => e.score.as_ref().map(|s| s.total).filter(|v| v.is_finite()),
        k => BenchAxis::ALL.iter().find(|a| axis_key(**a) == k).and_then(|a| axis_val(e, *a)),
    }
}

/// Sorts leaderboard `(entry, official_rank)` pairs by `sort`. Unmeasured entries always sort
/// after measured ones in both directions; ties preserve original server rank order.
pub(crate) fn sort_leaderboard(rows: &mut [(BenchEntry, Option<usize>)], sort: Option<(&'static str, bool)>) {
    let Some((key, desc)) = sort else { return };
    rows.sort_by(|(a, _), (b, _)| cmp_opt_f32(entry_metric(a, key), entry_metric(b, key), desc));
}

fn displayed_scaled(v: f32, decimals: usize) -> i64 {
    if !v.is_finite() {
        return 0;
    }
    let formatted = format!("{v:.decimals$}");
    let mag = formatted.chars().filter(char::is_ascii_digit).collect::<String>().parse::<i64>().unwrap_or(0);
    if formatted.starts_with('-') { -mag } else { mag }
}

/// Formats `displayed(val) - displayed(base)` with `decimals` places and a semantic tone, never
/// emitting signed zeros and always staying consistent with the rounded values shown in each cell.
pub(crate) fn delta_text(val: f32, base: f32, decimals: usize) -> (String, Tone) {
    let diff = displayed_scaled(val, decimals) - displayed_scaled(base, decimals);
    let (scale, abs) = (10_i64.pow(decimals as u32), diff.unsigned_abs() as i64);
    let mag =
        if decimals == 0 { format!("{abs}") } else { format!("{}.{:0decimals$}", abs / scale, abs % scale) };
    match diff.cmp(&0) {
        std::cmp::Ordering::Equal => (mag, Tone::Neutral),
        std::cmp::Ordering::Greater => (format!("+{mag}"), Tone::Success),
        std::cmp::Ordering::Less => (format!("−{mag}"), Tone::Danger),
    }
}

/// Empty-leaderboard guidance copy, accounting for coding agents when no models fit yet.
pub(crate) fn empty_leaderboard_copy(has_models: bool, has_agents: bool) -> &'static str {
    match (has_models, has_agents) {
        (true, true) => {
            "Pick a model (every image across every condition) or a coding agent (unchanged sample images) above and run it."
        }
        (true, false) => {
            "Pick a model and run it: every image, unchanged and under each condition of the plan."
        }
        (false, true) => {
            "No trained models match this benchmark's classes yet — pick a coding agent above to run unchanged sample images, or train a model first."
        }
        (false, false) => {
            "Train a model first, then run it here: every image, unchanged and under each condition of the plan."
        }
    }
}

fn entry_cond_label(e: &BenchEntry, cond_name: Option<&str>) -> String {
    cond_name.map_or_else(
        || "unchanged images".into(),
        |n| format!("{n} · severity {}", e.progress.severity.unwrap_or(1)),
    )
}

/// Full tooltip text for an active entry's progress bar (percentage, counts, condition, severity).
pub(crate) fn progress_tooltip(e: &BenchEntry, cond_name: Option<&str>) -> String {
    let where_at = entry_cond_label(e, cond_name);
    if e.progress.total > 0 {
        format!("{} ({} of {}) · {where_at}", pct(entry_frac(e)), int(e.progress.done), int(e.progress.total))
    } else {
        format!("{} · {where_at}", pct(entry_frac(e)))
    }
}

fn stack_delta(main: Div, delta: Option<Div>) -> AnyElement {
    match delta {
        Some(d) => col().items_end().child(main).child(d).into_any_element(),
        None => main.into_any_element(),
    }
}

impl FoloApp {
    fn toggle_expanded_error(&mut self, bid: &str, eid: &str, cx: &mut Context<Self>) {
        let pair = (bid.to_string(), eid.to_string());
        if !self.bench.expanded_errors.remove(&pair) {
            self.bench.expanded_errors.insert(pair);
        }
        cx.notify();
    }

    fn contender_option(&self, c: &Contender) -> (SharedString, Option<SharedString>) {
        match c {
            Contender::Model(id) => self.store.model(id).map_or_else(
                || (id.clone().into(), None),
                |m| {
                    (
                        m.name.clone().into(),
                        Some(format!("{} · {} px", self.store.model_arch(m).as_str(), m.imgsz).into()),
                    )
                },
            ),
            Contender::Agent(a) => {
                let agent = self.bench_agents().into_iter().find(|x| x.id == *a);
                let name = agent.as_ref().map_or_else(|| agent_name(*a).into(), |x| x.name.clone());
                let model = agent.and_then(|x| x.default_model).unwrap_or_else(|| "default model".into());
                (name.into(), Some(format!("agent · {model} · first images, unchanged").into()))
            }
        }
    }

    pub(super) fn bench_leaderboard(
        &mut self,
        t: &Theme,
        b: &Bench,
        entries: &Load<Vec<BenchEntry>>,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let contenders = self.bench_contenders(b);
        let (has_models, has_agents) = (
            contenders.iter().any(|c| matches!(c, Contender::Model(_))),
            contenders.iter().any(|c| matches!(c, Contender::Agent(_))),
        );
        let picked_i = self
            .bench_run_model(b)
            .as_ref()
            .and_then(|p| contenders.iter().position(|c| c == p))
            .unwrap_or(0);
        let unfit: Vec<Contender> = self
            .store
            .models
            .ready()
            .into_iter()
            .flatten()
            .filter(|m| !model_fits(&m.classes, &b.classes))
            .map(|m| Contender::Model(m.id.clone()))
            .collect();
        let finished_count =
            entries.ready().map_or(0, |l| l.iter().filter(|e| crate::bench::is_comparable(e)).count());
        let ext_open = self.bench.external.as_ref().is_some_and(|f| f.bench == b.id);
        let external_form = ext_open.then(|| self.external_entry_form(&t, b, w, cx));
        let confirming_any =
            self.bench.confirm_delete.as_ref().is_some_and(|(bid, eid)| bid == &b.id && eid.is_some());
        let bc = BoardCols::for_width(self.content_width(w), confirming_any);
        let sort = self.bench.leaderboard_sort;
        let retry_anchor = self.retry_anchor("bench-board-retry", entries.error().is_some(), cx);

        let (head_row, head) = {
            let mut u = self.bui(t, w, cx);
            let (bid_cmp, bid_ext) = (b.id.clone(), b.id.clone());
            let cmp_btn = u.opt(
                "bench-compare-open",
                "Compare",
                Btn::Secondary,
                Some("icons/git-compare-arrows.svg"),
                (finished_count < 2).then_some("Need at least two finished entries to compare"),
                move |this, w, cx| this.open_bench_compare(&bid_cmp, None, w, cx),
            );
            let ext_btn = u.btn(
                "bench-external-open",
                "Import predictions",
                Some("icons/file-text.svg"),
                move |this, w, cx| {
                    if ext_open {
                        this.close_bench_form(BenchForm::External, w, cx)
                    } else {
                        this.open_external_entry(&bid_ext, w, cx)
                    }
                },
            );
            let mut run_controls = hwrap(8.).justify_end().child(cmp_btn).child(ext_btn);
            if !contenders.is_empty() {
                let list: Vec<Contender> = contenders.iter().chain(&unfit).cloned().collect();
                let opts: Vec<_> = list.iter().map(|c| u.app.contender_option(c)).collect();
                let off: Vec<Option<SharedString>> = (0..list.len())
                    .map(|i| {
                        (i >= contenders.len()).then(|| "It knows none of this benchmark's classes".into())
                    })
                    .collect();
                let label = opts.get(picked_i).map_or_else(|| "Model".into(), |o| o.0.clone());
                let select =
                    u.sel_with("bench-run-model", label, opts, picked_i, &off, move |this, i, cx| {
                        this.bench.run_model = list.get(i).cloned();
                        cx.notify();
                    });
                let bid = b.id.clone();
                let run = u.opt(
                    "bench-run",
                    if u.app.bench.starting { "Starting…" } else { "Run" },
                    Btn::Primary,
                    Some("icons/play.svg"),
                    u.app.bench.starting.then_some("Starting the entry"),
                    move |this, _, cx| this.run_bench_model(&bid, cx),
                );
                run_controls = run_controls.child(div().w(px(200.)).child(select)).child(run);
            }
            let mut sort_col = |key: &'static str, label: &'static str, cw: f32| {
                u.app.sort_th_on(
                    sort,
                    |a| &mut a.bench.leaderboard_sort,
                    "bench-sort",
                    key,
                    label,
                    cw,
                    true,
                    u.w,
                    u.cx,
                )
            };
            let score_th = sort_col("score", "Score", bc.score_w);
            let axis_ths: Vec<_> = BenchAxis::ALL
                .iter()
                .zip(bc.axis_w)
                .map(|(a, cw)| {
                    sort_col(axis_key(*a), if bc.compact { axis_compact(*a) } else { axis_short(*a) }, cw)
                })
                .collect();
            let map_head =
                vstack(0.).items_end().child(th(&t, "mAP50–95")).child(sm(t.text_tertiary, "95% interval"));
            let head = table_head(&t, bc.gap, bc.pad_x)
                .h(px(42.))
                .child(num_cell(bc.rank_w, th(&t, "#")))
                .child(th(&t, "Entry").flex_1().min_w(px(bc.entry_min_w)))
                .child(score_th)
                .child(num_cell(MAP_W, map_head))
                .children(axis_ths)
                .child(w_fix(bc.actions_w));
            let score_key = self.help_icon(
                "bench-score-key",
                "Score combines the measured axes into a weighted total out of 100. The five columns show accuracy, robustness, self-labeling, calibration and localization, each from 0 to 1. The 95% interval applies to mAP50–95.",
                w, cx,
            );
            (
                panel_header(&t, "Leaderboard")
                    .child(div().flex_1().flex().child(score_key))
                    .child(run_controls),
                head,
            )
        };

        let board = match entries {
            Load::Failed(e) => {
                let bid = b.id.clone();
                let err = self.bui(t, w, cx).retry_empty(
                    "bench-board-retry",
                    "The leaderboard didn't load",
                    &e.message,
                    move |this, _, cx| this.retry_bench_entries(&bid, cx),
                );
                panel(&t).child(head_row).child(err).into_any_element()
            }
            Load::Ready(list) if list.is_empty() => panel(&t)
                .child(head_row)
                .children(retry_anchor)
                .child(empty_state(
                    &t,
                    "icons/play.svg",
                    "No entries yet",
                    empty_leaderboard_copy(has_models, has_agents),
                    Tone::Neutral,
                ))
                .into_any_element(),
            Load::Ready(list) => {
                let mut ranked: Vec<(BenchEntry, Option<usize>)> =
                    list.iter().cloned().zip(ranks(b, list)).collect();
                sort_leaderboard(&mut ranked, sort);
                let pinned = self
                    .bench
                    .pinned_entry
                    .as_ref()
                    .filter(|(bid, _)| bid == &b.id)
                    .and_then(|(_, eid)| {
                        list.iter()
                            .find(|e| e.id == *eid && e.status == BenchEntryStatus::Done && e.score.is_some())
                    })
                    .cloned();
                let rows: Vec<AnyElement> = ranked
                    .iter()
                    .map(|(e, rank)| self.leaderboard_row(&t, b, e, *rank, pinned.as_ref(), bc, w, cx))
                    .collect();
                let footer_actions = (pinned.is_some() || sort.is_some()).then(|| {
                    let mut u = self.bui(t, w, cx);
                    let clear_pin = pinned.as_ref().map(|p| {
                        hstack(8.).child(sm(t.text_secondary, format!("Baseline: {}", p.name))).child(
                            u.plain("bench-pin-clear", "Clear baseline", |this, _, cx| {
                                this.bench.pinned_entry = None;
                                cx.notify();
                            }),
                        )
                    });
                    let reset_sort = sort.map(|_| {
                        u.plain("bench-sort-reset", "Reset order", |this, _, cx| {
                            this.bench.leaderboard_sort = None;
                            cx.notify();
                        })
                    });
                    hwrap(8.).children(clear_pin).children(reset_sort)
                });
                panel(&t)
                    .overflow_hidden()
                    .child(head_row)
                    .children(retry_anchor)
                    .child(head)
                    .children(rows)
                    .child(
                        hwrap(12.)
                            .px(px(16.))
                            .py(px(10.))
                            .justify_between()
                            .child(vstack(4.).flex_1().min_w(px(220.))
                                .child(sm(t.text_secondary, "Score axes (0–1) · Accuracy · Robustness · Self-labeling · Calibration · Localization").whitespace_normal())
                                .child(sm(t.text_tertiary, "Intervals describe mAP on unchanged images. Overlap can make close results hard to distinguish. Partial entries rank after complete ones.").whitespace_normal()))
                            .children(footer_actions),
                    )
                    .into_any_element()
            }
            _ => panel(&t)
                .child(head_row)
                .children(retry_anchor)
                .child(head)
                .child(loading_rows(&t, "board", 4))
                .into_any_element(),
        };
        match external_form {
            Some(form) => vstack(16.).child(form).child(board).into_any_element(),
            None => board,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn leaderboard_row(
        &mut self,
        t: &Theme,
        b: &Bench,
        e: &BenchEntry,
        rank: Option<usize>,
        pinned: Option<&BenchEntry>,
        bc: BoardCols,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let fixed_w = bc.rank_w + bc.score_w + MAP_W + bc.axis_w.iter().sum::<f32>() + bc.actions_w;
        let name_w =
            (self.content_width(w) - fixed_w - 9. * bc.gap - 2. * bc.pad_x - 10.).clamp(bc.entry_min_w, 640.);
        let key = format!("bench-entry-{}", e.id);
        let (done, failed) = (e.status == BenchEntryStatus::Done, e.status == BenchEntryStatus::Failed);
        let (stale, busy, confirming) = (
            done && e.fingerprint != b.fingerprint,
            self.bench.busy.contains(&e.id),
            self.is_confirming(&b.id, Some(&e.id)),
        );
        let (is_pinned, compare_base) =
            (pinned.is_some_and(|p| p.id == e.id), pinned.filter(|p| p.id != e.id));
        let trimmed_err = e.error.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let has_err_detail = trimmed_err.is_some();
        let err_full = failed.then(|| trimmed_err.unwrap_or("Failed").to_string());
        let err_expanded =
            failed && has_err_detail && self.bench.expanded_errors.contains(&(b.id.clone(), e.id.clone()));

        let mut badges: Vec<(&str, Tone, Option<String>)> = Vec::new();
        if is_pinned {
            badges.push(("baseline", Tone::Accent, None));
        }
        if e.score.as_ref().is_some_and(|s| s.partial) {
            badges.push(("partial", Tone::Neutral, Some(partial_why(e, b))));
        }
        if stale {
            badges.push(("earlier version", Tone::Warning, None));
        }
        let status = (!done).then(|| (StatusKind::of_entry(e.status), e.status.label()));
        let name_line = name_with_badges(&t, w, &e.name, status, &badges, name_w, &key);
        let detail: AnyElement = match e.status {
            BenchEntryStatus::Running | BenchEntryStatus::Queued | BenchEntryStatus::Stopping => {
                let cond_name = e.progress.condition.as_deref().map(|c| self.bench_condition_name(c));
                let at = entry_cond_label(e, cond_name.as_deref());
                hstack(8.)
                    .id(SharedString::from(format!("{key}-prog")))
                    .tooltip(tip0(progress_tooltip(e, cond_name.as_deref())))
                    .min_w_0()
                    .child(w_fix(if name_w < 240. { 60. } else { 96. }).child(progress(
                        &t,
                        entry_frac(e),
                        if e.status == BenchEntryStatus::Running { t.accent_fill() } else { t.text_tertiary },
                        2.,
                    )))
                    .child(
                        sm_tnum(t.text_tertiary, format!("{} · {at}", pct(entry_frac(e))))
                            .flex_1()
                            .min_w_0()
                            .ellipsis(),
                    )
                    .into_any_element()
            }
            BenchEntryStatus::Failed => {
                let msg = err_full.clone().unwrap_or_else(|| "Failed".into());
                id_div(format!("{key}-err-line"))
                    .min_w_0()
                    .tooltip(tip0(msg.clone()))
                    .child(sm(t.danger_text, msg).ellipsis())
                    .into_any_element()
            }
            _ => {
                let mut s = contestant_line(e);
                if let Some(sp) = &e.speed {
                    s += &format!(" · {:.1} ms/image", sp.ms_per_image);
                }
                sm(t.text_tertiary, s).ellipsis().into_any_element()
            }
        };
        let score: AnyElement = match &e.score {
            None => sm(t.text_tertiary, "–").into_any_element(),
            Some(s) => stack_delta(
                text(ty::MD, t.text_primary)
                    .tnum()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(score_text(s.total)),
                compare_base
                    .and_then(|base| base.score.as_ref())
                    .map(|bs| delta_el(&t, s.total, bs.total, 1, true)),
            ),
        };
        let mut u = self.bui(t, w, cx);
        let actions: AnyElement = if busy {
            sm(t.text_tertiary, "…").into_any_element()
        } else if confirming {
            u.del_confirm(&key)
        } else if e.status.is_active() && e.status != BenchEntryStatus::Stopping {
            let (bid, eid) = (b.id.clone(), e.id.clone());
            u.ico(&format!("{key}-stop"), "icons/stop.svg", "Stop this entry", move |this, _, cx| {
                this.stop_bench_entry(&bid, &eid, cx)
            })
            .into_any_element()
        } else if e.status.is_active() {
            div().into_any_element()
        } else {
            let pin_btn = (done && e.score.is_some()).then(|| {
                let (bid, eid, pin_key) = (b.id.clone(), e.id.clone(), format!("{key}-pin"));
                let tip_label = if is_pinned { "Unpin baseline" } else { "Pin as baseline" };
                let ring = u.app.ring(&u.app.fh(pin_key.clone(), u.cx), u.w);
                let el = div()
                    .id(SharedString::from(pin_key.clone()))
                    .size(px(tsize::CONTROL_MD))
                    .flex()
                    .flex_none()
                    .items_center()
                    .justify_center()
                    .rounded(px(radius::MD))
                    .cursor_pointer()
                    .when(is_pinned, |d| d.bg(t.accent_muted))
                    .hover(move |s| s.bg(if is_pinned { t.accent_muted } else { t.bg_hover }))
                    .active(move |s| s.bg(t.bg_active))
                    .tooltip(tip0(tip_label))
                    .when(ring, |d| d.child(crate::controls::focus_tip(&t, tip_label, tsize::CONTROL_MD)))
                    .child(icon(
                        "icons/pin.svg",
                        15.,
                        if is_pinned { t.accent_text } else { t.text_secondary },
                    ));
                u.bind(el, &pin_key, radius::MD, move |this, _, cx| {
                    let target = (bid.clone(), eid.clone());
                    this.bench.pinned_entry =
                        (this.bench.pinned_entry.as_ref() != Some(&target)).then_some(target);
                    cx.notify();
                })
            });
            let err_btn = (failed && has_err_detail).then(|| {
                let (bid, eid) = (b.id.clone(), e.id.clone());
                u.ico(
                    &format!("{key}-err-toggle"),
                    if err_expanded { "icons/chevron-up.svg" } else { "icons/chevron-down.svg" },
                    if err_expanded { "Hide error details" } else { "Show full error" },
                    move |this, _, cx| this.toggle_expanded_error(&bid, &eid, cx),
                )
            });
            let del_btn = u.del_icon(&key, "Delete this entry", b.id.clone(), e.id.clone());
            hstack(4.).children(pin_btn).children(err_btn).child(del_btn).into_any_element()
        };
        let faded = !done || stale;
        let map_cell = match measured_map(e) {
            Some((map, ci)) => num_cell(
                MAP_W,
                vstack(2.)
                    .items_end()
                    .child(sm_tnum(if stale { t.text_tertiary } else { t.text_primary }, fmt_score(map)))
                    .child(sm_tnum(
                        t.text_tertiary,
                        ci.map_or_else(
                            || "—".into(),
                            |[lo, hi]| format!("{}–{}", fmt_score(lo), fmt_score(hi)),
                        ),
                    )),
            ),
            None => tnum_cell(MAP_W, t.text_tertiary, "–"),
        };
        let clickable = done || (failed && has_err_detail && !confirming && !busy);
        let row = hstack(bc.gap)
            .id(SharedString::from(key.clone()))
            .px(px(bc.pad_x))
            .h(px(52.))
            .when(!err_expanded, |d| d.border_b_1().border_color(t.line_subtle))
            .when(clickable, |d| d.cursor_pointer().hover(|s| s.bg(t.bg_hover)).active(|s| s.bg(t.bg_active)))
            .child(tnum_cell(bc.rank_w, t.text_tertiary, rank.map_or_else(|| "–".into(), |r| r.to_string())))
            .child(vstack(2.).flex_1().min_w(px(bc.entry_min_w)).child(name_line).child(detail))
            .child(num_cell(bc.score_w, score))
            .child(map_cell)
            .children(BenchAxis::ALL.iter().zip(bc.axis_w).map(|(a, cw)| {
                let v = axis_val(e, *a);
                let main = sm_tnum(
                    if faded || v.is_none() { t.text_tertiary } else { t.text_secondary },
                    if *a == BenchAxis::Accuracy { v.map_or_else(|| "–".into(), f3) } else { axis_text(v) },
                );
                let delta = v.and_then(|val| {
                    let bv = compare_base.and_then(|base| axis_val(base, *a))?;
                    Some(delta_el(&t, val, bv, if *a == BenchAxis::Accuracy { 3 } else { 2 }, true))
                });
                num_cell(cw, stack_delta(main, delta))
            }))
            .child(
                num_cell(bc.actions_w, actions)
                    .on_mouse_down(folo_ui::MouseButton::Left, |_, _, cx| cx.stop_propagation()),
            );
        let row_el: AnyElement = if clickable {
            let (bid, eid) = (b.id.clone(), e.id.clone());
            u.bind(row, &key, 0., move |this, w, cx| {
                if done {
                    this.navigate(Route::BenchEntry(bid.clone(), eid.clone()), w, cx)
                } else {
                    this.toggle_expanded_error(&bid, &eid, cx)
                }
            })
            .into_any_element()
        } else {
            row.into_any_element()
        };
        if !err_expanded {
            return row_el;
        }
        let msg = err_full.unwrap_or_default();
        let copy_btn =
            u.copy_btn(&format!("{key}-err-copy"), "Copy error", msg.clone(), "Copied error message");
        col()
            .child(row_el)
            .child(
                id_div(format!("{key}-err-panel"))
                    .px(px(16.))
                    .py(px(10.))
                    .bg(t.danger_muted)
                    .border_b_1()
                    .border_color(t.line_subtle)
                    .flex()
                    .items_start()
                    .gap(px(12.))
                    .child(sm(t.danger_text, msg).flex_1().min_w_0().whitespace_normal())
                    .child(copy_btn),
            )
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Backend, BenchProgress};

    fn entry_ids(rows: &[(BenchEntry, Option<usize>)]) -> Vec<&str> {
        rows.iter().map(|(e, _)| e.id.as_str()).collect()
    }

    fn dummy_entry(
        id: &str,
        status: BenchEntryStatus,
        total: Option<f32>,
        acc: Option<f32>,
        rob: Option<f32>,
    ) -> BenchEntry {
        use folo_api::{BenchAxisScore, BenchScore};
        let base = crate::api::mock::MockBackend::new(4200, true).bench_entries("bn_3c90").unwrap().remove(0);
        let ax = |axis, value, weight| BenchAxisScore { axis, value, weight };
        BenchEntry {
            id: id.into(),
            name: id.into(),
            status,
            progress: BenchProgress { done: 42, total: 100, condition: None, severity: None },
            score: total.map(|t| BenchScore {
                total: t,
                partial: false,
                axes: vec![
                    ax(BenchAxis::Accuracy, acc, 0.35),
                    ax(BenchAxis::Robustness, rob, 0.25),
                    ax(BenchAxis::SelfLabeling, Some(0.5), 0.15),
                    ax(BenchAxis::Calibration, Some(0.6), 0.15),
                    ax(BenchAxis::Localization, Some(0.7), 0.10),
                ],
            }),
            error: (status == BenchEntryStatus::Failed).then(|| "worker OOM".into()),
            ..base
        }
    }

    #[test]
    fn map_and_interval_are_independent_of_the_weighted_score_and_require_a_finished_entry() {
        let mut e = dummy_entry("e", BenchEntryStatus::Done, Some(67.1), None, None);
        e.map50_95 = Some(0.64);
        e.ci95 = Some([0.61, 0.67]);
        assert_eq!(measured_map(&e), Some((0.64, Some([0.61, 0.67]))));
        e.ci95 = None;
        assert_eq!(measured_map(&e), Some((0.64, None)));
        e.status = BenchEntryStatus::Running;
        assert_eq!(measured_map(&e), None);
    }

    #[test]
    fn sort_leaderboard_orders_by_axis_and_keeps_unmeasured_entries_last() {
        let mut rows = vec![
            (dummy_entry("a", BenchEntryStatus::Done, Some(80.0), Some(0.90), Some(0.50)), Some(1)),
            (dummy_entry("b", BenchEntryStatus::Done, Some(70.0), Some(0.70), Some(0.85)), Some(2)),
            (dummy_entry("c", BenchEntryStatus::Running, None, None, None), None),
            (dummy_entry("d", BenchEntryStatus::Failed, None, None, None), None),
        ];
        sort_leaderboard(&mut rows, Some(("robustness", true)));
        assert_eq!(entry_ids(&rows), ["b", "a", "c", "d"]);
        assert_eq!(rows.iter().map(|(_, r)| *r).collect::<Vec<_>>(), [Some(2), Some(1), None, None]);
        sort_leaderboard(&mut rows, Some(("accuracy", false)));
        assert_eq!(entry_ids(&rows), ["b", "a", "c", "d"]);

        let mut bad = vec![
            (dummy_entry("nan", BenchEntryStatus::Done, Some(f32::NAN), Some(f32::NAN), Some(0.5)), Some(1)),
            (dummy_entry("inf", BenchEntryStatus::Done, Some(f32::INFINITY), Some(0.8), Some(0.5)), Some(2)),
            (dummy_entry("ok", BenchEntryStatus::Done, Some(75.0), Some(0.75), Some(0.5)), Some(3)),
        ];
        for desc in [true, false] {
            sort_leaderboard(&mut bad, Some(("score", desc)));
            assert_eq!(bad[0].0.id, "ok");
        }
        sort_leaderboard(&mut bad, Some(("accuracy", true)));
        assert_eq!(entry_ids(&bad), ["inf", "ok", "nan"]);
    }

    #[test]
    fn delta_text_formats_positive_negative_and_zero_within_rounding() {
        for (val, base, dec, label, tone) in [
            (75.4, 70.0, 1, "+5.4", Tone::Success),
            (68.2, 70.0, 1, "−1.8", Tone::Danger),
            (70.02, 70.0, 1, "0.0", Tone::Neutral),
            (82.0, 75.0, 0, "+7", Tone::Success),
            (70.0, 75.0, 0, "−5", Tone::Danger),
            (75.3, 75.0, 0, "0", Tone::Neutral),
            (96.4, 96.6, 0, "−1", Tone::Danger),
            (96.6, 96.4, 0, "+1", Tone::Success),
            (75.5, 75.0, 0, "+1", Tone::Success),
            (74.5, 75.0, 0, "−1", Tone::Danger),
            (96.51, 96.59, 0, "0", Tone::Neutral),
        ] {
            assert_eq!(delta_text(val, base, dec), (label.to_string(), tone));
        }
    }

    #[test]
    fn empty_leaderboard_copy_mentions_coding_agents_when_only_agents_are_available() {
        assert!(empty_leaderboard_copy(false, true).contains("coding agent"));
        assert!(empty_leaderboard_copy(true, true).contains("coding agent"));
        assert!(empty_leaderboard_copy(true, true).contains("unchanged sample images"));
        assert!(!empty_leaderboard_copy(true, false).contains("coding agent"));
        assert!(empty_leaderboard_copy(false, false).contains("Train a model first"));
    }

    #[test]
    fn progress_tooltip_includes_counts_condition_and_severity() {
        let mut e = dummy_entry("r", BenchEntryStatus::Running, None, None, None);
        assert_eq!(progress_tooltip(&e, None), "42% (42 of 100) · unchanged images");
        (e.progress.condition, e.progress.severity) = (Some("low_contrast".into()), Some(2));
        assert_eq!(progress_tooltip(&e, Some("Low contrast")), "42% (42 of 100) · Low contrast · severity 2");
    }
}
