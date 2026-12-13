//! Benchmark Compare screen (`Route::BenchCompare`): 2 to 4 finished entries side by side and
//! overlaid against a selectable baseline, with apples-to-apples caveats, 95% confidence intervals,
//! robustness by condition, calibration/self-labeling summaries, and per-class AP50-95.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, Div, FontWeight, Hsla, IntoElement, ParentElement, StatefulInteractiveElement,
    Styled, Window, div, px, relative,
};

use super::cells::{delta_el, tnum_right};
use super::format::{axis_name, calibration_none, pct, score_text};
use super::{
    axis_val, col, grow, hrow, hstack, hwrap, id_div, panel_card_sub, panel_sub, readiness_tone, sm, sm_tnum,
    vpad, vstack, w_fix, wrap_gap,
};
use crate::api::{Bench, BenchAxis, BenchEntry, BenchResult, Label};
use crate::app::{FoloApp, Route};
use crate::bench::{
    COMPARE_CLS_SHOWN, COMPARE_MAX, COMPARE_SLOTS, best_in_row, compare_caveats, compare_class_rows,
    compare_condition_rows, intervals_domain, intervals_verdict, is_comparable,
};
use crate::screens::{detail_header, loading_rows};
use crate::store::Load;
use crate::theme::{Theme, alpha, radius, theme, ty};
use crate::ui::*;

// Prefix the whole set on collisions so that repeated names remain
// distinct even when truncated. Slots follow entries across baseline changes.
fn distinguish_names(shown: &mut [BenchEntry], slots: &crate::charts::ComparisonSlots) {
    if shown.iter().enumerate().any(|(i, e)| shown[..i].iter().any(|other| e.name == other.name)) {
        for e in shown {
            let mark = char::from(b'A' + slots.slot(&e.id) as u8);
            e.name = format!("{mark} · {}", e.name);
        }
    }
}

fn slot_color(t: &Theme, slot: usize) -> Hsla {
    t.chart_series[COMPARE_SLOTS[slot % COMPARE_SLOTS.len()]]
}
fn slot_swatch(c: Hsla) -> Div {
    w_fix(12.).h(px(4.)).rounded(px(2.)).bg(c)
}
fn bar_track(t: &Theme, val: Option<f32>, c: Hsla) -> Div {
    grow().child(progress(t, val.unwrap_or(0.), if val.is_some() { c } else { t.line_subtle }, 5.))
}
fn bar_group_row(label: impl IntoElement, bars: impl IntoIterator<Item = Div>) -> Div {
    div().flex().items_start().gap(px(12.)).child(label).child(vstack(4.).flex_1().min_w_0().children(bars))
}
fn finite_vals(shown: &[BenchEntry], f: impl Fn(&BenchEntry) -> Option<f32>) -> Vec<Option<f32>> {
    shown.iter().map(|e| f(e).filter(|v| v.is_finite())).collect()
}

impl FoloApp {
    fn entry_color(&self, t: &Theme, b: &Bench, entry: &BenchEntry) -> Hsla {
        slot_color(t, self.bench.styles[&b.id].slot(&entry.id))
    }

    pub fn bench_compare_view(&mut self, id: &str, w: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        self.ensure_bench(id, cx);
        if self.bench_unsupported() {
            return self.bench_unsupported_page(&t, "Compare entries", w, cx);
        }
        let entries_load = self.bench.entries.get(id).cloned().unwrap_or_default();
        let (Some(b), Load::Ready(all_entries)) = (self.bench_ready(id).cloned(), entries_load) else {
            return self.bench_missing_page(
                &t,
                "Compare entries",
                "bench-cmp-retry",
                ("cmp", 6),
                "Benchmark not found",
                Some(id),
                w,
                cx,
            );
        };

        let mut shown = self.resolved_compare_entries(id, &all_entries);
        distinguish_names(&mut shown, &self.bench.styles[id]);
        let stale: Vec<bool> = shown.iter().map(|e| e.fingerprint != b.fingerprint).collect();
        let candidates: Vec<BenchEntry> = all_entries
            .iter()
            .filter(|e| is_comparable(e) && !shown.iter().any(|s| s.id == e.id))
            .cloned()
            .collect();
        let sub = format!(
            "{} · {} · {}",
            b.name,
            counted(shown.len() as u64, "entry", "entries"),
            if stale.iter().any(|&x| x) { "not all on current fingerprint" } else { "current fingerprint" }
        );
        let back =
            self.bui(t, w, cx).board_btn("bench-cmp-back", "Leaderboard", b.id.clone()).into_any_element();
        let header =
            detail_header(&t, text(ty::X2XL, t.text_primary).child("Compare entries"), sub, vec![back]);
        let chips_bar = self.compare_chips_bar(&t, &b, &shown, &candidates, w, cx);
        if shown.len() < 2 {
            let back_btn =
                self.bui(t, w, cx).board_btn("bench-cmp-empty-back", "Back to leaderboard", b.id.clone());
            let title = if shown.is_empty() {
                "Pick two to four finished entries"
            } else {
                "Add one more entry to compare"
            };
            let desc = if candidates.is_empty() {
                format!("Run at least two entries on {} to compare them side by side.", b.name)
            } else {
                format!(
                    "Choose another finished entry of {} above, or pick entries on the leaderboard.",
                    b.name
                )
            };
            let body = vstack(16.).child(chips_bar).child(panel(&t).child(
                empty_state(&t, "icons/git-compare-arrows.svg", title, &desc, Tone::Neutral).child(back_btn),
            ));
            return self.page_frame(&t, header, body, cx);
        }

        for e in &shown {
            self.ensure_bench_result(&b.id, &e.id, cx);
        }
        let caveats = compare_caveats(&shown, &b);
        let caveats_el = (!caveats.is_empty()).then(|| {
            panel(&t).bg(t.warning_muted).border_color(t.warning_solid).child(
                vpad(6., 16., 12.)
                    .child(
                        hstack(8.)
                            .child(icon("icons/triangle-alert.svg", 15., t.warning_text))
                            .child(sm(t.warning_text, "Not like for like").font_weight(FontWeight::SEMIBOLD)),
                    )
                    .children(
                        caveats.into_iter().map(|c| sm(t.text_primary, format!("• {c}")).whitespace_normal()),
                    ),
            )
        });
        let body = vstack(16.)
            .child(chips_bar)
            .children(caveats_el)
            .child(self.compare_side_by_side(&t, &b, &shown, &stale, w, cx))
            .child(self.compare_intervals_panel(&t, &b, &shown))
            .child(self.compare_details_section(&t, &b, &shown, &stale, w, cx));
        self.page_frame(&t, header, body, cx)
    }

    fn compare_chips_bar(
        &mut self,
        t: &Theme,
        b: &Bench,
        shown: &[BenchEntry],
        candidates: &[BenchEntry],
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let mut u = self.bui(t, w, cx);
        let mut bar = hwrap(8.);
        for (slot, e) in shown.iter().enumerate() {
            let is_base = slot == 0;
            let (bid1, eid1, bid2, eid2) = (b.id.clone(), e.id.clone(), b.id.clone(), e.id.clone());
            let open_btn = u.ico(
                &format!("bench-cmp-open-{}", e.id),
                "icons/arrow-up-right.svg",
                "Open entry result",
                move |this, w, cx| this.navigate(Route::BenchEntry(bid1.clone(), eid1.clone()), w, cx),
            );
            let rm_btn = u.ico(
                &format!("bench-cmp-rm-{}", e.id),
                "icons/x.svg",
                "Remove from comparison",
                move |this, _, cx| this.compare_remove_entry(&bid2, &eid2, cx),
            );
            bar = bar.child(
                hstack(8.)
                    .px(px(10.))
                    .py(px(6.))
                    .rounded(px(radius::MD))
                    .bg(t.bg_panel)
                    .border_1()
                    .border_color(if is_base { t.accent_line } else { t.line_default })
                    .child(slot_swatch(self.entry_color(&t, b, e)))
                    .child(
                        sm(t.text_primary, e.name.clone())
                            .font_weight(FontWeight::MEDIUM)
                            .max_w(px(180.))
                            .ellipsis(),
                    )
                    .child(sm_tnum(
                        t.text_secondary,
                        e.score.as_ref().map_or("–".into(), |s| score_text(s.total)),
                    ))
                    .when(is_base, |d| d.child(badge(&t, "baseline", Tone::Accent)))
                    .when(e.score.as_ref().is_some_and(|s| s.partial), |d| {
                        d.child(badge(&t, "partial", Tone::Neutral))
                    })
                    .when(e.fingerprint != b.fingerprint, |d| d.child(badge(&t, "earlier", Tone::Warning)))
                    .child(hstack(2.).child(open_btn).child(rm_btn)),
            );
        }
        if shown.len() < COMPARE_MAX && !candidates.is_empty() {
            let (bid, cand_ids) = (b.id.clone(), candidates.iter().map(|c| c.id.clone()).collect::<Vec<_>>());
            let opts = candidates
                .iter()
                .map(|c| {
                    (
                        c.name.clone().into(),
                        c.score.as_ref().map(|s| format!("score {}", score_text(s.total)).into()),
                    )
                })
                .collect();
            let adder = u.sel_with(
                "bench-cmp-add",
                "Add entry…".into(),
                opts,
                candidates.len(),
                &[],
                move |this, i, cx| {
                    if let Some(eid) = cand_ids.get(i).cloned() {
                        this.compare_add_entry(&bid, eid, cx);
                    }
                },
            );
            bar = bar.child(div().w(px(200.)).child(adder));
        }
        bar.into_any_element()
    }

    fn compare_side_by_side(
        &mut self,
        t: &Theme,
        b: &Bench,
        shown: &[BenchEntry],
        stale: &[bool],
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let (lead_w, col_gap) = if self.content_width(w) < 880. { (144., 8.) } else { (164., 12.) };
        let n_cols = shown.len().max(1) as f32;
        let name_budget =
            ((((self.content_width(w) - 32. - lead_w - col_gap * n_cols).max(0.)) / n_cols).max(110.) - 18.)
                .max(0.);
        let widths: Vec<f32> =
            shown.iter().map(|e| f32::from(crate::charts::text_width(w, &e.name, ty::SM.size))).collect();

        let mut u = self.bui(t, w, cx);
        let mut head = div()
            .flex()
            .items_end()
            .gap(px(col_gap))
            .px(px(16.))
            .py(px(10.))
            .border_b_1()
            .border_color(t.line_subtle)
            .child(w_fix(lead_w).child(caption(&t, "Measure")));
        for (i, e) in shown.iter().enumerate() {
            let head_key = format!("bench-cmp-head-{}", e.id);
            let role_el: AnyElement = if i == 0 {
                div()
                    .h(px(crate::theme::size::CONTROL_MD))
                    .flex()
                    .items_center()
                    .child(sm(t.accent_text, "Baseline"))
                    .into_any_element()
            } else {
                let (bid, eid) = (b.id.clone(), e.id.clone());
                u.plain(&format!("bench-cmp-base-{}", e.id), "Make baseline", move |this, _, cx| {
                    this.compare_make_baseline(&bid, &eid, cx)
                })
                .into_any_element()
            };
            head = head.child(
                vstack(4.)
                    .flex_1()
                    .min_w(px(110.))
                    .items_end()
                    .child(
                        u.app
                            .disclose(
                                id_div(head_key.clone()),
                                &head_key,
                                e.name.clone(),
                                widths[i] * 1.04 > name_budget,
                                22.,
                                true,
                                u.w,
                                u.cx,
                            )
                            .flex()
                            .items_center()
                            .justify_end()
                            .gap(px(6.))
                            .w_full()
                            .min_w_0()
                            .child(slot_swatch(self.entry_color(&t, b, e)))
                            .child(
                                sm(t.text_primary, e.name.clone())
                                    .font_weight(FontWeight::MEDIUM)
                                    .flex_shrink()
                                    .min_w_0()
                                    .ellipsis(),
                            ),
                    )
                    .child(role_el),
            );
        }

        let exclude_ap: Vec<_> = shown.iter().zip(stale).map(|(e, old)| *old || !e.scored).collect();
        let make_row = |label: &str,
                        values: Vec<Option<f32>>,
                        exclude: &[bool],
                        (dec, higher, bold): (usize, bool, bool),
                        fmt: fn(f32) -> String,
                        suf: &'static str| {
            let (best, base_val) =
                (best_in_row(&values, exclude, dec, higher), (!exclude[0]).then_some(values[0]).flatten());
            let mut row = hrow(&t, col_gap, 16.).py(px(10.)).child(
                sm(if bold { t.text_primary } else { t.text_secondary }, label.to_string())
                    .when(bold, |d| d.font_weight(FontWeight::SEMIBOLD))
                    .w(px(lead_w))
                    .flex_none()
                    .ellipsis(),
            );
            for (i, val) in values.iter().enumerate() {
                let cell: AnyElement = match val {
                    None => sm(t.text_tertiary, "–").into_any_element(),
                    Some(v) => {
                        let main = hstack(6.)
                            .justify_end()
                            .when(best[i], |d| d.child(badge(&t, "best", Tone::Success)))
                            .child(
                                text(
                                    if bold { ty::MD } else { ty::SM },
                                    if stale[i] { t.text_tertiary } else { t.text_primary },
                                )
                                .tnum()
                                .when(bold || best[i], |d| d.font_weight(FontWeight::SEMIBOLD))
                                .child(format!("{}{suf}", fmt(*v))),
                            );
                        let delta = (i > 0 && !exclude[i])
                            .then(|| base_val.map(|bv| delta_el(&t, *v, bv, dec, higher)))
                            .flatten();
                        vstack(1.).items_end().child(main).children(delta).into_any_element()
                    }
                };
                row = row.child(div().flex_1().min_w(px(110.)).flex().justify_end().child(cell));
            }
            row
        };

        let speeds = finite_vals(shown, |e| e.speed.as_ref().map(|s| s.ms_per_image));
        let mut rows = col()
            .child(make_row(
                "Score",
                finite_vals(shown, |e| e.score.as_ref().map(|s| s.total)),
                stale,
                (1, true, true),
                score_text,
                "",
            ))
            .children(BenchAxis::ALL.into_iter().map(|a| {
                if a == BenchAxis::Accuracy {
                    return make_row(
                        "Accuracy · mAP50-95",
                        finite_vals(shown, |e| axis_val(e, a).or(e.map50_95)),
                        &exclude_ap,
                        (3, true, false),
                        f3,
                        "",
                    );
                }
                make_row(
                    axis_name(a),
                    shown.iter().map(|e| axis_val(e, a)).collect(),
                    stale,
                    (2, true, false),
                    |v| format!("{v:.2}"),
                    "",
                )
            }));
        if speeds.iter().any(Option::is_some) {
            rows =
                rows.child(make_row("Speed", speeds, stale, (1, false, false), |v| format!("{v:.1}"), " ms"));
        }
        panel_sub(&t, "Side by side", "Score out of 100 · axes from 0 to 1 · changes from the first column")
            .overflow_hidden()
            .child(head)
            .child(rows)
            .into_any_element()
    }

    fn compare_intervals_panel(&self, t: &Theme, b: &Bench, shown: &[BenchEntry]) -> AnyElement {
        let t = *t;
        let Some((lo, hi)) = intervals_domain(shown) else { return div().into_any_element() };
        let span = (hi - lo).max(1e-4);
        let frac = |v: f32| ((v - lo) / span).clamp(0., 1.);
        let rows = vpad(10., 16., 12.)
            .children(shown.iter().map(|e| {
                let color = self.entry_color(&t, b, e);
                let (m, ci) = (
                    e.map50_95.filter(|v| v.is_finite()),
                    e.ci95.filter(|c| c[0].is_finite() && c[1].is_finite()),
                );
                let track = div()
                    .relative()
                    .flex_1()
                    .min_w(px(140.))
                    .h(px(20.))
                    .flex()
                    .items_center()
                    .child(div().w_full().h(px(2.)).rounded(px(1.)).bg(t.line_subtle))
                    .when_some(ci, |d, [a, c]| {
                        let (l, r) = (frac(a.min(c)), frac(a.max(c)));
                        d.child(
                            div()
                                .absolute()
                                .top(px(7.))
                                .left(relative(l))
                                .w(relative((r - l).max(0.008)))
                                .h(px(6.))
                                .rounded(px(3.))
                                .bg(alpha(color, 0.35))
                                .border_1()
                                .border_color(color),
                        )
                    })
                    .when_some(m, |d, mv| {
                        d.child(
                            div()
                                .absolute()
                                .top(px(6.))
                                .left(relative(frac(mv)))
                                .ml(px(-4.))
                                .size(px(8.))
                                .rounded_full()
                                .bg(color),
                        )
                    });
                let ci_text = ci.map_or_else(|| "–".into(), |[a, c]| format!("{} – {}", f3(a), f3(c)));
                hstack(12.)
                    .child(
                        hstack(6.)
                            .w(px(164.))
                            .flex_none()
                            .child(slot_swatch(color))
                            .child(sm(t.text_primary, e.name.clone()).ellipsis()),
                    )
                    .child(tnum_right(46., t.text_primary, m.map_or_else(|| "–".into(), f3)))
                    .child(track)
                    .child(tnum_right(104., t.text_tertiary, ci_text))
            }))
            .child(
                hstack(12.)
                    .child(w_fix(222.))
                    .child(
                        div()
                            .flex_1()
                            .flex()
                            .justify_between()
                            .child(sm_tnum(t.text_tertiary, format!("{lo:.2}")))
                            .child(sm_tnum(t.text_tertiary, format!("{:.2}", (lo + hi) * 0.5)))
                            .child(sm_tnum(t.text_tertiary, format!("{hi:.2}"))),
                    )
                    .child(w_fix(104.)),
            )
            .child(sm(t.text_secondary, intervals_verdict(shown, b)).whitespace_normal().pt(px(4.)));
        panel_sub(&t, "mAP50-95 with 95% intervals", "unchanged images").child(rows).into_any_element()
    }

    fn compare_details_section(
        &mut self,
        t: &Theme,
        b: &Bench,
        shown: &[BenchEntry],
        stale: &[bool],
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let loads: Vec<Load<BenchResult>> = shown
            .iter()
            .map(|e| self.bench.results.get(&(b.id.clone(), e.id.clone())).cloned().unwrap_or_default())
            .collect();
        let failed: Vec<_> =
            loads.iter().enumerate().filter_map(|(i, l)| l.error().map(|e| (i, e.clone()))).collect();
        let name_width = (self.content_width(w) * 0.21).clamp(160., 248.);
        let mut u = self.bui(t, w, cx);
        if !loads.iter().any(|l| l.ready().is_some()) {
            if let Some((idx, err)) = failed.first() {
                let (bid, eid, name) = (b.id.clone(), shown[*idx].id.clone(), shown[*idx].name.clone());
                let empty = u.retry_empty(
                    &t,
                    &format!("bench-cmp-res-retry-{eid}"),
                    &format!("Could not load result for {name}"),
                    &err.message,
                    move |this, _, cx| this.retry_bench_result(&bid, &eid, cx),
                );
                return panel(&t).child(empty).into_any_element();
            }
            if loads.iter().any(|l| l.is_loading() || matches!(l, Load::Idle)) {
                return panel(&t).child(loading_rows(&t, "cmp-res", 5)).into_any_element();
            }
        }
        let failed_banner = (!failed.is_empty()).then(|| {
            let box_el = vpad(8., 16., 10.).children(failed.iter().map(|(idx, err)| {
                let (bid, eid, name) = (b.id.clone(), shown[*idx].id.clone(), shown[*idx].name.clone());
                let retry = u.sec(
                    &format!("bench-cmp-res-retry-{eid}"),
                    "Retry",
                    Some("icons/refresh-cw.svg"),
                    move |this, _, cx| this.retry_bench_result(&bid, &eid, cx),
                );
                hstack(12.)
                    .justify_between()
                    .child(
                        hstack(8.).min_w_0().child(icon("icons/circle-alert.svg", 14., t.danger_text)).child(
                            sm(t.danger_text, format!("Could not load details for {name}: {}", err.message))
                                .whitespace_normal(),
                        ),
                    )
                    .child(retry)
            }));
            panel(&t).bg(t.danger_muted).border_color(t.danger_solid).child(box_el)
        });
        let results: Vec<Option<&BenchResult>> = loads.iter().map(|l| l.ready()).collect();

        // Keep the entry name beside every bar, including missing results.
        // The comparison header can be several viewports above these groups.
        let bar_name = |id: String, slot: usize| {
            let entry = &shown[slot];
            id_div(id)
                .w(px(name_width))
                .flex_none()
                .tooltip(crate::controls::tip(entry.name.clone(), None))
                .child(
                    sm(if slot == 0 { t.text_primary } else { t.text_secondary }, entry.name.clone())
                        .ellipsis(),
                )
        };
        let cond_rows = compare_condition_rows(b, &results);
        let no_rob: Vec<&str> = shown
            .iter()
            .enumerate()
            .filter(|(i, _)| results[*i].is_some_and(|r| r.robustness.is_none()))
            .map(|(_, e)| e.name.as_str())
            .collect();
        let robustness_panel = (!cond_rows.is_empty()).then(|| {
            let body = vpad(10., 16., 10.)
                .children(cond_rows.iter().enumerate().map(|(index, row)| {
                    let base_v = (!stale[0]).then_some(row.values[0]).flatten();
                    bar_group_row(
                        sm(t.text_secondary, u.app.bench_condition_name(&row.condition))
                            .w(px(140.))
                            .flex_none()
                            .ellipsis(),
                        row.values.iter().enumerate().map(|(slot, val)| {
                            let track = bar_track(&t, *val, self.entry_color(&t, b, &shown[slot]));
                            let bar = hstack(8.)
                                .h(px(16.))
                                .child(bar_name(format!("bench-condition-{index}-{slot}"), slot))
                                .child(track);
                            match val {
                                Some(v) => {
                                    let delta = (slot > 0 && !stale[slot])
                                        .then(|| base_v.map(|bv| delta_el(&t, v * 100., bv * 100., 0, true)))
                                        .flatten();
                                    bar.child(tnum_right(38., t.text_primary, pct(*v)))
                                        .child(w_fix(36.).flex().justify_end().children(delta))
                                }
                                None => bar.child(tnum_right(82., t.text_tertiary, "–")),
                            }
                        }),
                    )
                }))
                .when(!no_rob.is_empty(), |d| {
                    d.child(
                        sm(
                            t.text_tertiary,
                            format!("{} ran no conditions (no robustness bars).", no_rob.join(", ")),
                        )
                        .whitespace_normal(),
                    )
                });
            panel_sub(&t, "Robustness by condition", "accuracy kept").child(body)
        });

        let max_ece =
            results.iter().flatten().filter_map(|r| r.calibration.as_ref()).map(|c| c.ece).fold(0., f32::max);
        let ece_limit = [0.1, 0.25, 0.5].into_iter().find(|limit| *limit >= max_ece).unwrap_or(1.);
        let cal_body = vpad(8., 16., 10.).children(shown.iter().enumerate().map(|(slot, e)| {
            let (color, cal) =
                (self.entry_color(&t, b, e), results[slot].and_then(|r| r.calibration.as_ref()));
            let right = match (results[slot], cal) {
                (None, _) => "–".into(),
                (Some(_), Some(c)) => format!("ECE {} · {} boxes", f3(c.ece), int(c.detections)),
                (Some(_), None) => calibration_none(e),
            };
            hstack(8.)
                .child(slot_swatch(color))
                .child(sm(t.text_primary, e.name.clone()).w(px(136.)).flex_none().ellipsis())
                .child(div().flex_1().min_w(px(60.)).child(progress(
                    &t,
                    cal.map_or(0., |c| (c.ece / ece_limit).clamp(0., 1.)),
                    if cal.is_some() { color } else { t.line_subtle },
                    5.,
                )))
                .child(sm_tnum(t.text_secondary, right))
        }));
        let sl_body = vpad(8., 16., 10.).children(shown.iter().enumerate().map(|(slot, e)| {
            let row = hstack(8.)
                .child(slot_swatch(self.entry_color(&t, b, e)))
                .child(sm(t.text_primary, e.name.clone()).flex_1().min_w_0().ellipsis());
            match results[slot].map(|r| &r.self_labeling) {
                Some(sl) => {
                    let thr = if !e.scored {
                        "no confidences".into()
                    } else {
                        sl.threshold.map_or_else(
                            || "90% precision not reached".into(),
                            |c| format!("cutoff {}", fmt_conf(c)),
                        )
                    };
                    row.child(badge(&t, sl.readiness.label(), readiness_tone(sl.readiness))).child(
                        sm_tnum(t.text_secondary, format!("{} recall · {thr}", pct(sl.recall)))
                            .max_w(px(212.))
                            .whitespace_normal(),
                    )
                }
                None => row.child(sm(t.text_tertiary, "–")),
            }
        }));
        let pair = wrap_gap(16.)
            .child(
                panel_card_sub(
                    &t,
                    400.,
                    "Calibration error",
                    format!("ECE 0–{ece_limit:.2} · lower is better"),
                )
                .child(cal_body),
            )
            .child(
                panel_card_sub(&t, 400., "Self-labeling", "objects labeled at 90% precision").child(sl_body),
            );

        let cls_rows = compare_class_rows(b, &results);
        let coverage =
            cls_rows.iter().any(|row| row.values.iter().flatten().any(|(_, graded)| *graded != row.truths))
                || shown.iter().any(|e| e.images != b.images);
        let (total_cls, show_all) = (cls_rows.len(), u.app.bench.compare_all_classes);
        let visible_cls = if show_all { total_cls } else { total_cls.min(COMPARE_CLS_SHOWN) };
        let cls_meta = if total_cls > COMPARE_CLS_SHOWN && !show_all {
            format!("the {COMPARE_CLS_SHOWN} hardest of {total_cls}")
        } else {
            format!("{total_cls} classes, hardest first")
        };
        let mut cls_body = vpad(10., 16., 10.).children(cls_rows.iter().take(visible_cls).map(|row| {
            bar_group_row(
                hstack(6.).w(px(152.)).flex_none().child(class_swatch(&t, row.class, 9.)).child(
                    sm(t.text_secondary, format!("{} · {} boxes", row.name, int(row.truths))).ellipsis(),
                ),
                row.values.iter().enumerate().map(|(slot, result)| {
                    let ap = result.map(|(ap, _)| ap);
                    hstack(8.)
                        .h(px(16.))
                        .child(bar_name(format!("bench-class-{}-{slot}", row.class), slot))
                        .child(bar_track(&t, ap, self.entry_color(&t, b, &shown[slot])))
                        .child(tnum_right(
                            46.,
                            if ap.is_some() { t.text_primary } else { t.text_tertiary },
                            ap.map_or_else(|| "–".into(), f3),
                        ))
                        .when(coverage, |d| {
                            let (graded, partial) = match result {
                                Some((_, n)) if !stale[slot] && *n < row.truths => {
                                    (format!("{} of {} graded", int(*n), int(row.truths)), true)
                                }
                                Some((_, n)) => (format!("{} graded", int(*n)), false),
                                None => ("–".into(), false),
                            };
                            d.child(
                                hstack(6.)
                                    .w(px(204.))
                                    .flex_none()
                                    .justify_end()
                                    .when(partial, |d| {
                                        d.child(badge(&t, "Partial", Tone::Neutral).h(px(16.)))
                                    })
                                    .child(sm_tnum(t.text_secondary, graded)),
                            )
                        })
                }),
            )
        }));
        if total_cls > COMPARE_CLS_SHOWN {
            let label = if show_all {
                format!("Show {COMPARE_CLS_SHOWN} hardest")
            } else {
                format!("Show all {total_cls} classes")
            };
            cls_body = cls_body.child(div().pt(px(4.)).child(u.plain(
                "bench-cmp-classes-toggle",
                label,
                |this, _, cx| {
                    this.bench.compare_all_classes = !this.bench.compare_all_classes;
                    cx.notify();
                },
            )));
        }
        let cls_panel =
            (!cls_rows.is_empty()).then(|| panel_sub(&t, "AP50-95 per class", cls_meta).child(cls_body));
        vstack(16.)
            .children(failed_banner)
            .children(robustness_panel)
            .child(pair)
            .children(cls_panel)
            .into_any_element()
    }
}

#[test]
fn duplicate_benchmark_names_remain_distinct_when_rebased() {
    use crate::api::{Backend, mock::MockBackend};
    let mut entries = MockBackend::new(4200, true).bench_entries("bn_3c90").unwrap();
    entries.truncate(2);
    let mut slots = crate::charts::ComparisonSlots::default();
    slots.sync(&[entries[0].id.clone(), entries[1].id.clone()]);
    entries[0].name = "Detector".into();
    entries[1].name = "Detector".into();
    let mut original = entries.clone();
    distinguish_names(&mut original, &slots);
    entries.reverse();
    distinguish_names(&mut entries, &slots);
    assert_ne!(original[0].name, original[1].name);
    assert_eq!(original[0].name, entries[1].name);
    assert_eq!(original[1].name, entries[0].name);
}
