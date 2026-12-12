//! The confusion matrix panel: the matrix on one luminance ramp (`confusion_ink`), the share of its
//! row in each cell (or its count), and beside it the Most confused and Most missed lists.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::confusion_ink::{
    FLOOR, Kind, RANK_MAX, cell_fill, label_ink, missed_overall, rank_confusions, share_pct,
};
use super::{
    ModelDivExt, class_name, col, eval_dataset_split, hover_bg, muted, muted_wrap, panel_col, row,
    run_dataset_split, sm, sm_tnum, sm_wrap,
};
use crate::api::{Model, ModelEval};
use crate::app::FoloApp;
use crate::controls::tip;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

const LABEL_W: f32 = 64.;
const CELL_MAX: f32 = 76.;
const RAIL_W: f32 = 300.;
const MIN_ROW: u32 = 20;

impl FoloApp {
    pub(super) fn confusion_panel(
        &mut self,
        m: &Model,
        ev: &ModelEval,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let norm = self.confusion_norm;
        let eval_ds = eval_dataset_split(ev)
            .or_else(|| run_dataset_split(&self.store, m).map(|(_, name, split)| (name, split)));
        let cm_rule = ev
            .confusion_conf
            .zip(ev.confusion_iou)
            .map(|(c, i)| format!(" · conf {} · IoU {:.2}", fmt_conf(c), i))
            .unwrap_or_default();
        let seg =
            self.mctx(window, cx).seg("cm-norm", &["Row %", "Counts"], usize::from(!norm), |t, i, _, _| {
                t.confusion_norm = i == 0;
            });
        let n = ev.confusion.len();
        let mut labels: Vec<String> = m.classes.iter().take(n.saturating_sub(1)).cloned().collect();
        labels.push("Missed".into());
        let row_sums: Vec<u32> = ev.confusion.iter().map(|r| r.iter().sum::<u32>().max(1)).collect();
        let share = |r: usize, v: u32| v as f32 / row_sums[r] as f32;
        let cols = self.cm_cols.clone();
        let wide = |window: &mut Window, s: &str| crate::charts::text_width(window, s, ty::SM.size) * 1.04;
        let missed_need = wide(window, "Missed") + px(4.);
        let missed_w = cols
            .get()
            .filter(|w| (*w - px(6.)) / n.max(1) as f32 <= missed_need)
            .map(|w| missed_need.min(((w - px(6.)) * 0.5).max(px(0.))));
        let col_w = cols.get().map(|w| {
            let k = if missed_w.is_some() { n.saturating_sub(1) } else { n };
            ((w - px(6.) - missed_w.unwrap_or_default()).max(px(0.)) / k.max(1) as f32 - px(2.)).max(px(0.))
        });
        let cell_px = if col_w.is_some_and(|w| w <= px(4.)) { px(0.) } else { px(1.) };
        let col_slot = |d: folo_ui::Stateful<folo_ui::Div>, is_last: bool| match (is_last, missed_w) {
            (true, Some(w)) => d.ml(px(6.)).flex_none().w(w),
            (true, None) => d.ml(px(6.)).grow_min0(),
            (false, _) => d.grow_min0(),
        };
        let header_row = div().flex().pl(px(LABEL_W)).child(
            div()
                .relative()
                .grow_min0()
                .flex()
                .child(
                    folo_ui::canvas(
                        move |b, window, _| {
                            if cols.get() != Some(b.size.width) {
                                cols.set(Some(b.size.width));
                                window.request_animation_frame();
                            }
                        },
                        |_, _, _, _| {},
                    )
                    .absolute()
                    .top_0()
                    .left_0()
                    .size_full(),
                )
                .children(labels.iter().enumerate().map(|(i, l)| {
                    let room = |w: &mut Window, s: &str| col_w.is_none_or(|cw| wide(w, s) <= cw + px(4.));
                    let fits = i == n - 1 || room(window, l);
                    let shown = if fits {
                        l.clone()
                    } else if room(window, &short_name(l)) {
                        short_name(l)
                    } else {
                        l.chars().next().map(String::from).unwrap_or_default()
                    };
                    col_slot(div().id(SharedString::from(format!("cm-col-{i}"))).px(cell_px), i == n - 1)
                        .flex()
                        .justify_center()
                        .when(!fits, |d| d.tooltip(tip(l.clone(), None)))
                        .child(
                            sm(if i == n - 1 { t.text_tertiary } else { t.text_secondary }, shown)
                                .med()
                                .whitespace_nowrap()
                                .when(!fits, |d| {
                                    d.when_some(col_w, |d, w| d.max_w(w + px(4.)).overflow_hidden())
                                }),
                        )
                })),
        );
        let sel = self.cm_cell.filter(|&(r, c)| r < n && c < n);
        let readout = sel.map(|(r, c)| {
            let v = ev.confusion[r][c];
            let pct = if v == 0 { "0%".into() } else { format!("{}%", share_pct(share(r, v))) };
            let name = |i: usize| labels.get(i).map_or("", String::as_str);
            let count = int(v as u64);
            match (r == n - 1, c == n - 1) {
                (true, true) => "No value: there is no unmatched detection of no object".into(),
                (true, false) => format!(
                    "False positives predicted as {}: {count} · {pct} of all false positives",
                    name(c)
                ),
                (false, true) => format!("{} missed: {count} · {pct} of {} objects", name(r), name(r)),
                (false, false) if r == c => {
                    format!("{} found: {count} · {pct} of {} objects", name(r), name(r))
                }
                (false, false) => {
                    format!("{} predicted as {}: {count} · {pct} of {} objects", name(r), name(c), name(r))
                }
            }
        });
        let rows: Vec<AnyElement> = ev
            .confusion
            .iter()
            .enumerate()
            .map(|(r, row_vals)| {
                div()
                    .flex()
                    .items_center()
                    .when(r == n - 1, |d| d.mt(px(8.)))
                    .child(
                        sm(
                            if r == n - 1 { t.text_tertiary } else { t.text_secondary },
                            if r == n - 1 {
                                SharedString::from(if norm { "FP share" } else { "FP count" })
                            } else {
                                labels[r].clone().into()
                            },
                        )
                        .med()
                        .w_fix(LABEL_W)
                        .pr(px(8.))
                        .text_right()
                        .ellipsis(),
                    )
                    .children(row_vals.iter().enumerate().map(|(c, &v)| {
                        let na = r == n - 1 && c == n - 1;
                        let fill = if na { folo_ui::transparent_black() } else { cell_fill(&t, share(r, v)) };
                        let label: SharedString = if na {
                            "–".into()
                        } else if v == 0 {
                            "".into()
                        } else if norm {
                            format!("{}%", share_pct(share(r, v))).into()
                        } else {
                            int(v as u64).into()
                        };
                        col_slot(
                            div()
                                .id(SharedString::from(format!("cm-{r}-{c}")))
                                .h(px(32.))
                                .py(px(1.))
                                .px(cell_px),
                            c == n - 1,
                        )
                        .on_hover(cx.listener(move |this, h: &bool, _, cx| {
                            if *h || this.cm_cell == Some((r, c)) {
                                this.cm_cell = h.then_some((r, c));
                                cx.notify();
                            }
                        }))
                        .child(
                            div()
                                .size_full()
                                .rounded(px(3.))
                                .bg(fill)
                                .when(v == 0 && !na, |d| d.border_1().border_color(t.line_subtle))
                                .when(sel == Some((r, c)), |d| d.border_2().border_color(t.text_primary))
                                .flex()
                                .items_center()
                                .justify_center()
                                .child(sm_tnum(if na { t.text_tertiary } else { label_ink(fill) }, label)),
                        )
                    }))
                    .into_any_element()
            })
            .collect();
        let swatch = |v: f32| {
            div()
                .w(px(14.))
                .h(px(10.))
                .rounded(px(2.))
                .bg(cell_fill(&t, v))
                .when(v == 0., |d| d.border_1().border_color(t.line_subtle))
        };
        let tick = |s: &'static str| sm_tnum(t.text_tertiary, s);
        let key = col(6.)
            .w_full()
            .min_w_0()
            .child(
                row(6.)
                    .child(muted(&t, "Share of the row").mr(px(4.)))
                    .child(swatch(0.))
                    .child(tick("0").mr(px(4.)))
                    .children(
                        [(0.005, "<1%"), (FLOOR[0], "1%"), (FLOOR[1], "5%")]
                            .into_iter()
                            .map(|(v, s)| row(4.).mr(px(4.)).child(swatch(v)).child(tick(s))),
                    ),
            )
            .child(
                row(6.)
                    .child(tick("10%"))
                    .child(div().flex().h(px(10.)).w(px(96.)).rounded(px(2.)).overflow_hidden().children(
                        (0..12).map(|i| {
                            div()
                                .flex_1()
                                .h_full()
                                .bg(cell_fill(&t, FLOOR[2] + (1. - FLOOR[2]) * i as f32 / 11.))
                        }),
                    ))
                    .child(tick("100%")),
            );
        let fh = self.fh("cm-grid", cx);
        let ring = self.ring(&fh, window);
        let grid = col(2.)
            .id("cm-grid")
            .track_focus(&fh)
            .when(window.accessibility_requested(), |d| {
                let value = sel.map_or_else(|| "Use the arrow keys to inspect a cell".into(), |(r,c)| {
                    let v = ev.confusion[r][c];
                    cell_description(r, c, n - 1, v, share(r, v)).into()
                });
                d.accessible("Confusion matrix", folo_ui::AccessibleRole::Chart {
                    value,
                    help: "Rows are actual classes, columns are predictions. Use arrows to move, Home and End within a row, Escape to clear.",
                })
            })
            .relative()
            .when(ring, |d| d.child(crate::app::focus_ring(&t, radius::MD)))
            .on_action(cx.listener(|this, _: &crate::app::Dismiss, _, cx| {
                if this.cm_cell.take().is_some() {
                    cx.notify();
                } else {
                    cx.propagate();
                }
            }))
            .on_key_down(cx.listener(move |this, ev: &folo_ui::KeyDownEvent, _, cx| {
                let key = ev.keystroke.key.as_str();
                let cur = this.cm_cell.filter(|&(r, c)| r < n && c < n);
                let next = match (cur, key) {
                    (None, "left" | "right" | "up" | "down" | "home" | "end") => Some((0, 0)),
                    (Some((r, c)), "left") => Some((r, c.saturating_sub(1))),
                    (Some((r, c)), "right") => Some((r, (c + 1).min(n - 1))),
                    (Some((r, c)), "up") => Some((r.saturating_sub(1), c)),
                    (Some((r, c)), "down") => Some(((r + 1).min(n - 1), c)),
                    (Some((r, _)), "home") => Some((r, 0)),
                    (Some((r, _)), "end") => Some((r, n - 1)),
                    _ => None,
                };
                if let Some(cell) = next {
                    this.cm_cell = Some(cell);
                    cx.stop_propagation();
                    cx.notify();
                }
            }))
            .children(rows);
        let matrix_table = col(2.)
            .w_full()
            .max_w(px(LABEL_W + 6. + n as f32 * (CELL_MAX + 2.)))
            .child(
                div()
                    .flex()
                    .items_center()
                    .child(muted(&t, "Actual ↓").w(px(LABEL_W)).pr(px(8.)).text_right())
                    .child(muted(&t, "Predicted →").flex_1()),
            )
            .child(header_row)
            .child(grid);
        let matrix = col(2.)
            .full_min0()
            .child(matrix_table)
            .child(div().full_min0().pt(px(10.)).child(key))
            .child(div().full_min0().pt(px(4.)).child(match readout {
                Some(r) => sm_wrap(t.text_primary, r).full_min0().tnum(),
                None => muted_wrap(
                    &t,
                    if norm {
                        "Rows are actual objects; the bottom row splits false positives by class. Hover or focus a cell to read it."
                    } else {
                        "Counts of objects and unmatched detections. Hover or focus a cell to read it."
                    },
                )
                .full_min0(),
            }))
            .when(ring, |d| {
                self.hint_keys("Arrows move the cell · Home / End row ends · Esc clears");
                d
            })
            .child(
                div().full_min0().pt(px(4.)).child(
                    muted_wrap(
                        &t,
                        match &eval_ds {
                            Some((d, split)) => {
                                format!("{}{cm_rule}", split_label(d, split, Some(ev.images as u64)))
                            }
                            None => format!(
                                "Evaluation · {}{cm_rule}",
                                counted(ev.images as u64, "image", "images")
                            ),
                        },
                    )
                    .full_min0()
                    .tnum(),
                ),
            )
            .when_some(ev.split_fallback.as_ref(), |d, f| {
                d.child(sm_wrap(t.text_secondary, f.message.clone()).full_min0())
            });
        let stacked = self.content_width(window) < LABEL_W + n as f32 * 48. + RAIL_W + 80.;
        let rail = self.confusion_rail(ev, &labels, window, cx);
        panel_col(&t)
            .grow_min0()
            .child(panel_header(&t, "Confusion matrix").child(seg))
            .child(
                div()
                    .flex()
                    .when(stacked, |d| d.flex_col())
                    .gap(px(24.))
                    .pad_xy(16., 12.)
                    .child(div().grow_min0().child(matrix))
                    .child(div().when(!stacked, |d| d.w_fix(RAIL_W)).child(rail)),
            )
            .into_any_element()
    }

    fn confusion_rail(
        &mut self,
        ev: &ModelEval,
        labels: &[String],
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let all = rank_confusions(&ev.confusion, usize::MAX, MIN_ROW);
        let name = |i: usize| class_name(labels, i);
        let mut stack = col(12.);
        for (kind, title) in [(Kind::Confused, "Most confused"), (Kind::Missed, "Most missed")] {
            let lines: Vec<_> = all.iter().filter(|e| e.kind == kind).take(RANK_MAX).copied().collect();
            if lines.is_empty() {
                continue;
            }
            let mut list = div().flex().flex_col().child(sm(t.text_secondary, title).med().h(px(24.)));
            for e in lines {
                let key = format!("cm-rank-{}-{}", e.r, e.c);
                let what = if e.kind == Kind::Missed {
                    name(e.r)
                } else {
                    format!("{} → {}", name(e.r), name(e.c))
                };
                let (pct, of) = (
                    format!("{}%", share_pct(e.v)),
                    format!("{} of {}", int(e.count as u64), int(e.total as u64)),
                );
                let el = hover_bg(
                    &t,
                    row(8.).id(SharedString::from(key.clone())).h(px(30.)).px(px(6.)).mx(px(-6.)),
                )
                .when(self.cm_cell == Some((e.r, e.c)), |d| d.bg(t.bg_selected))
                .tooltip(tip(format!("{what}: {of}, {pct} · show in the matrix"), None))
                .child(class_swatch(&t, e.r as u32, 8.))
                .child(sm(t.text_primary, what).grow_min0().ellipsis())
                .child(sm_tnum(t.text_tertiary, of).flex_none())
                .child(sm_tnum(t.text_primary, pct).w_fix(36.).text_right());
                let cell = (e.r, e.c);
                list = list.child(self.mctx(window, cx).bind_sm(el, &key, move |this, _, cx| {
                    this.cm_cell = (this.cm_cell != Some(cell)).then_some(cell);
                    cx.notify();
                }));
            }
            stack = stack.child(list);
        }
        if all.is_empty() {
            stack = stack.child(muted_wrap(&t, empty_rank_summary(&ev.confusion)));
        }
        if let Some(v) = missed_overall(&ev.confusion) {
            let pct = share_pct(v);
            stack = stack.child(
                div()
                    .flex()
                    .gap(px(4.))
                    .child(
                        sm_tnum(t.text_primary, format!("{}%", if pct.is_empty() { "0" } else { &pct }))
                            .med(),
                    )
                    .child(muted(&t, "of all objects missed overall.")),
            );
        }
        stack.into_any_element()
    }
}

// Publish class positions without exposing user-supplied class names.
fn cell_description(r: usize, c: usize, classes: usize, count: u32, share: f32) -> String {
    let pct = if count == 0 { "0".into() } else { share_pct(share) };
    match (r == classes, c == classes) {
        (true, true) => "No object and no prediction. No value.".into(),
        (true, false) => {
            format!("No actual object, predicted class {}. {count}, {pct}% of false positives.", c + 1)
        }
        (false, true) => format!("Actual class {}, missed. {count}, {pct}% of this class.", r + 1),
        (false, false) => {
            format!("Actual class {}, predicted class {}. {count}, {pct}% of this class.", r + 1, c + 1)
        }
    }
}

fn short_name(name: &str) -> String {
    let short: String = name.chars().take(3).collect();
    if short.chars().count() < name.chars().count() { format!("{short}.") } else { short }
}

fn empty_rank_summary(conf: &[Vec<u32>]) -> &'static str {
    if rank_confusions(conf, 1, 1).is_empty() {
        return "No confusions and no misses: every object was found as its own class.";
    }
    let k = conf.len().saturating_sub(1);
    if conf.iter().take(k).any(|r| r.iter().sum::<u32>() >= MIN_ROW) {
        "No class with 20 or more objects had errors; classes with fewer than 20 objects are shown in the matrix."
    } else {
        "Classes need at least 20 objects to rank here; see the matrix for per-class errors."
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::Route;
    use crate::app::test_helpers::{AppHarness, quads_in, sprites_in};
    use crate::store::Load;
    use crate::theme::{Mode, Theme};

    #[test]
    fn public_cell_description_includes_row_column_count_and_share() {
        assert_eq!(
            cell_description(0, 1, 3, 4, 0.25),
            "Actual class 1, predicted class 2. 4, 25% of this class."
        );
        assert_eq!(cell_description(2, 3, 3, 0, 0.), "Actual class 3, missed. 0, 0% of this class.");
        assert_eq!(
            cell_description(3, 1, 3, 1, 0.001),
            "No actual object, predicted class 2. 1, <1% of false positives."
        );
        assert_eq!(cell_description(3, 3, 3, 0, 0.), "No object and no prediction. No value.");
    }

    #[test]
    fn empty_rank_summary_explains_sample_floor_without_saying_few_errors() {
        let msg = empty_rank_summary(&[vec![0, 0, 5], vec![0, 0, 4], vec![0, 0, 0]]);
        assert!(msg.contains("20 objects") && !msg.contains("few"), "{msg}");
        let msg_mixed = empty_rank_summary(&[vec![25, 0, 0], vec![0, 0, 3], vec![0, 0, 0]]);
        assert!(msg_mixed.contains("fewer than 20") && !msg_mixed.contains("few errors"), "{msg_mixed}");
        assert!(
            empty_rank_summary(&[vec![10, 0, 0], vec![0, 12, 0], vec![0, 0, 0]])
                .contains("No confusions and no misses")
        );
    }

    #[test]
    fn many_class_confusion_matrix_keeps_missed_column_width_and_fill() {
        let mut h = AppHarness::open_at(960., 2400.);
        h.settle();
        let n_classes = 25usize;
        let mut conf = vec![vec![0u32; n_classes + 1]; n_classes + 1];
        for row in conf.iter_mut().take(n_classes) {
            row[n_classes] = 4;
        }
        let mid = h.drive_settle(|this, w, cx| {
            let mut m = this.store.models.ready().unwrap()[0].clone();
            m.classes = (0..n_classes).map(|i| format!("cls{i:02}")).collect();
            let mid = m.id.clone();
            if let Load::Ready(list) = &mut this.store.models {
                list[0] = m;
            }
            let base = this.store.api.model_eval(&mid).unwrap();
            this.store.evals.insert(mid.clone(), Load::Ready(ModelEval { confusion: conf, ..base }));
            this.navigate(Route::Model(mid.clone()), w, cx);
            mid
        });
        let scene = h.scene();
        let expected_fill = cell_fill(&Theme::new(Mode::Dark), 1.0);
        let missed_quads = quads_in(scene, |q| {
            q.background.solid == expected_fill
                && q.bounds.size.height >= px(24.).scale(1.)
                && q.bounds.size.width >= px(35.).scale(1.)
        });
        assert!(
            missed_quads.len() >= n_classes,
            "expected >= {n_classes} wide filled Missed cells for {mid}, got {}",
            missed_quads.len()
        );
        let (col_left, col_right) = (missed_quads[0].bounds.origin.x, missed_quads[0].bounds.right());
        assert!(col_right <= px(960.).scale(1.), "Missed column stayed inside 960 px viewport");
        let first_row_top =
            missed_quads.iter().map(|q| q.bounds.origin.y).min_by(|a, b| a.partial_cmp(b).unwrap()).unwrap();
        let header_glyphs = sprites_in(scene, |s| {
            s.bounds.origin.y >= first_row_top - px(28.).scale(1.)
                && s.bounds.origin.y < first_row_top
                && s.bounds.origin.x >= col_left - px(4.).scale(1.)
                && s.bounds.right() <= col_right + px(4.).scale(1.)
        })
        .len();
        assert!(
            header_glyphs >= 6,
            "Missed heading (6 glyphs) must align above the Missed column (got {header_glyphs})"
        );
    }
}
