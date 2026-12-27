//! The confusion matrix panel: the matrix on one luminance ramp (`confusion_ink`), the share of its
//! row in each cell (or its count), and beside it the Most confused and Most missed lists.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use folo_ui::{Bounds, Pixels, canvas};

use crate::screens::kit::prelude::*;

use super::confusion_grid::{
    GridPaint, LAST_ROW_MT, ROW_GAP, ROW_H, cm_grid_height, cm_hit_test, paint_cells_grid,
};
use super::confusion_ink::{FLOOR, Kind, cell_fill, share_pct};
use super::eval_cache::PreparedEval;
use super::{class_name, col, eval_dataset_split, hover_bg, muted, panel_col, row, run_dataset_split};
use crate::api::{Model, ModelEval};
use crate::app::FoloApp;
use crate::controls::tip;
use crate::theme::{radius, theme, ty};
use crate::ui::*;

const LABEL_W: f32 = 84.;
const CELL_MAX: f32 = 88.;
const RAIL_W: f32 = 300.;

/// A window on either axis. The background row and column stay visible on every page.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Page {
    pub(super) start: usize,
    pub(super) size: usize,
    pub(super) classes: usize,
}

impl Page {
    pub(super) fn new(classes: usize, capacity: usize, anchor: usize) -> Self {
        let size = capacity.max(1).min(classes.max(1));
        let start = anchor.min(classes.saturating_sub(1)) / size * size;
        Self { start, size, classes }
    }

    pub(super) fn end(self) -> usize {
        (self.start + self.size).min(self.classes)
    }

    pub(super) fn indices(self) -> impl Iterator<Item = usize> {
        (self.start..self.end()).chain(std::iter::once(self.classes))
    }

    fn step(self, next: bool) -> usize {
        if next {
            if self.end() < self.classes { self.end() } else { 0 }
        } else if self.start > 0 {
            self.start - self.size
        } else {
            self.classes.saturating_sub(1) / self.size * self.size
        }
    }
}

impl FoloApp {
    // Leaving the grid or entering a gap only clears a pointer-owned reading.
    fn hover_matrix_cell(&mut self, cell: Option<(usize, usize)>, cx: &mut Context<Self>) {
        if cell.is_none() && !self.cm_hovered {
            return;
        }
        self.cm_hovered = cell.is_some();
        if self.cm_cell != cell {
            self.cm_cell = cell;
            cx.notify();
        }
    }

    fn reveal_cell(&mut self, (r, c): (usize, usize), classes: usize) {
        if r < classes {
            self.cm_anchor.0 = r;
        }
        if c < classes {
            self.cm_anchor.1 = c;
        }
        self.cm_cell = Some((r, c));
        self.cm_hovered = false;
    }

    fn matrix_pages(&self, page: Page, rows: bool, window: &Window, cx: &mut Context<Self>) -> AnyElement {
        let mut u = self.kit(window, cx);
        let axis = if rows { "Rows" } else { "Columns" };
        let mut button = |next| {
            let (key, hint) = match (rows, next) {
                (true, false) => ("cm-prev-rows", "Previous actual classes"),
                (true, true) => ("cm-next-rows", "Next actual classes"),
                (false, false) => ("cm-prev-cols", "Previous predicted classes"),
                (false, true) => ("cm-next-cols", "Next predicted classes"),
            };
            let arrow = if next { "icons/chevron-right.svg" } else { "icons/chevron-left.svg" };
            u.ico(key, arrow, hint, move |this, _, cx| {
                if rows {
                    this.cm_anchor.0 = page.step(next);
                } else {
                    this.cm_anchor.1 = page.step(next);
                }
                this.cm_cell = None;
                this.cm_hovered = false;
                cx.notify();
            })
        };
        let range = format!("{axis} {}–{} of {}", page.start + 1, page.end(), page.classes);
        let prev = button(false);
        let next = button(true);
        row(4.).child(prev).child(sm_tnum(theme(cx).text_secondary, range)).child(next).into_any_element()
    }

    pub(super) fn confusion_panel(
        &mut self,
        m: &Model,
        ev: &Arc<ModelEval>,
        prepared: &Arc<PreparedEval>,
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
        let seg = self.kit(window, cx).seg("cm-norm", &["Row %", "Counts"], usize::from(!norm), |t, i, _| {
            t.confusion_norm = i == 0;
        });
        let n = ev.confusion.len();
        if !prepared.cm_valid {
            return panel_col(&t)
                .grow()
                .child(panel_header(&t, "Confusion matrix"))
                .child(muted(&t, "No confusion counts for this evaluation.").pad_xy(16., 12.))
                .into_any_element();
        }
        let classes = n - 1;
        let body_w = self.content_width(window) - 32.;
        let grid_w = body_w - RAIL_W - 24.;
        let stacked = grid_w < LABEL_W + 6. + 52. * n.min(6) as f32;
        let available = if stacked { body_w } else { grid_w };
        let capacity = (((available - LABEL_W - 6.) / 56.) as usize).saturating_sub(1).max(1);
        let col_page = Page::new(classes, capacity, self.cm_anchor.1);
        let row_page = Page::new(
            classes,
            ((f32::from(window.viewport_size().height) - 370.) / 34.) as usize,
            self.cm_anchor.0,
        );
        let columns = col_page.end() - col_page.start + 1;
        let labels = self.model_eval_cache.confusion_labels(&m.classes, classes);
        let row_sums = &prepared.cm_row_sums;
        let share = |r: usize, v: u32| v as f32 / row_sums[r].max(1) as f32;
        let cols = self.cm_cols.clone();
        let wide = |window: &mut Window, s: &str| crate::charts::text_width(window, s, ty::SM.size) * 1.04;
        let missed_need = wide(window, "Missed") + px(4.);
        let missed_w = cols
            .get()
            .filter(|w| (*w - px(6.)) / columns as f32 <= missed_need)
            .map(|w| missed_need.min(((w - px(6.)) * 0.5).max(px(0.))));
        let col_w = cols.get().map(|w| {
            let k = columns - usize::from(missed_w.is_some());
            ((w - px(6.) - missed_w.unwrap_or_default()).max(px(0.)) / k.max(1) as f32 - px(2.)).max(px(0.))
        });
        let cell_px = if col_w.is_some_and(|w| w <= px(4.)) { px(0.) } else { px(1.) };
        let col_slot = |d: folo_ui::Stateful<folo_ui::Div>, is_last: bool| match (is_last, missed_w) {
            (true, Some(w)) => d.ml(px(6.)).flex_none().w(w),
            (true, None) => d.ml(px(6.)).grow(),
            (false, _) => d.grow(),
        };
        let header_row = div().flex().pl(px(LABEL_W)).child(
            div()
                .relative()
                .grow()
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
                    .inset_fill(),
                )
                .children(col_page.indices().map(|i| {
                    let l = &labels[i];
                    let room = |w: &mut Window, s: &str| col_w.is_none_or(|cw| wide(w, s) <= cw + px(4.));
                    let fits = i == n - 1 || room(window, l);
                    let shown: SharedString = if fits {
                        l.clone()
                    } else {
                        let s = short_name(l);
                        if room(window, &s) {
                            s.into()
                        } else {
                            l.chars().next().map(String::from).unwrap_or_default().into()
                        }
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
            // Match the numbered curve rows and public UI Automation descriptions
            // without publishing arbitrary dataset text through the provider.
            let name = |i: usize| format!("{} (#{})", labels[i], i + 1);
            let count = int(v as u64);
            match (r == n - 1, c == n - 1) {
                (true, true) => "No actual object or prediction for this cell.".into(),
                (true, false) if row_sums[r] == 0 => "No false positives recorded.".into(),
                (false, _) if row_sums[r] == 0 => {
                    format!("No actual {} objects in this evaluation.", name(r))
                }
                (true, false) => format!(
                    "False detection of {} · {count} of {} false positives ({pct})",
                    name(c),
                    int(row_sums[r])
                ),
                (false, true) => {
                    format!("{} missed · {count} of {} objects ({pct})", name(r), int(row_sums[r]))
                }
                (false, false) if r == c => {
                    format!("{} found · {count} of {} objects ({pct})", name(r), int(row_sums[r]))
                }
                (false, false) => {
                    format!(
                        "{} predicted as {} · {count} of {} objects ({pct})",
                        name(r),
                        name(c),
                        int(row_sums[r])
                    )
                }
            }
        });
        let row_count = row_page.end() - row_page.start + 1;
        let grid_h = cm_grid_height(row_count);
        let row_labels = col(ROW_GAP).w_fix(LABEL_W).children(row_page.indices().map(|r| {
            div().h(px(ROW_H)).row().when(r == n - 1, |d| d.mt(px(LAST_ROW_MT))).child(
                sm(
                    if r == n - 1 { t.text_tertiary } else { t.text_secondary },
                    if r == n - 1 {
                        SharedString::from(if norm { "FP share" } else { "FP count" })
                    } else {
                        labels[r].clone()
                    },
                )
                .med()
                .w_full()
                .pr(px(8.))
                .text_right()
                .ellipsis(),
            )
        }));
        let cells_bounds = Rc::new(Cell::new(None::<Bounds<Pixels>>));
        let cells_bounds_paint = cells_bounds.clone();
        let ev_paint = ev.clone();
        let prepared_paint = prepared.clone();
        let cells_canvas = canvas(
            move |b, _, _| {
                cells_bounds_paint.set(Some(b));
                b
            },
            move |bounds, _, window, cx| {
                paint_cells_grid(
                    GridPaint {
                        bounds,
                        theme: &t,
                        ev: &ev_paint,
                        prepared: &prepared_paint,
                        row_page,
                        col_page,
                        missed_w,
                        cell_px,
                        norm,
                        sel,
                    },
                    window,
                    cx,
                );
            },
        )
        .size_full();
        let cells_box = div()
            .id("cm-cells")
            .grow()
            .h(px(grid_h))
            .on_mouse_move(cx.listener(move |this, ev: &folo_ui::MouseMoveEvent, window, cx| {
                let hit = cells_bounds.get().and_then(|b| {
                    cm_hit_test(b, ev.position, row_page, col_page, missed_w, window.scale_factor())
                });
                this.hover_matrix_cell(hit, cx);
            }))
            .on_hover(cx.listener(move |this, h: &bool, _, cx| {
                if !*h {
                    this.hover_matrix_cell(None, cx);
                }
            }))
            .child(cells_canvas);
        let grid_body = div().flex().items_start().pair(row_labels, cells_box);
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
            .full_min0()
            .child(
                row(6.)
                    .child(muted(&t, "Share of the row").mr(px(4.)))
                    .child(swatch(0.))
                    .child(tick("0").mr(px(4.)))
                    .children(
                        [(0.005, "<1%"), (FLOOR[0], "1%"), (FLOOR[1], "5%")]
                            .into_iter()
                            .map(|(v, s)| row(4.).mr(px(4.)).pair(swatch(v), tick(s))),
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
                    help: "Rows are actual classes, columns are predictions. Numbers match the class table. Use arrows to move, Home and End within a row, Escape to clear.",
                })
            })
            .relative().child_if(ring, || crate::app::focus_ring(&t, radius::MD))
            .on_action(cx.listener(|this, _: &crate::app::Dismiss, _, cx| {
                if this.cm_cell.take().is_some() {
                    this.cm_hovered = false;
                    cx.notify();
                } else {
                    cx.propagate();
                }
            }))
            .on_key_down(cx.listener(move |this, ev: &folo_ui::KeyDownEvent, _, cx| {
                let key = ev.keystroke.key.as_str();
                let cur = this.cm_cell.filter(|&(r, c)| r < n && c < n);
                let next = match (cur, key) {
                    (None, "left" | "right" | "up" | "down" | "home" | "end") => Some((row_page.start, col_page.start)),
                    (Some((r, c)), "left") => Some((r, c.saturating_sub(1))),
                    (Some((r, c)), "right") => Some((r, (c + 1).min(n - 1))),
                    (Some((r, c)), "up") => Some((r.saturating_sub(1), c)),
                    (Some((r, c)), "down") => Some(((r + 1).min(n - 1), c)),
                    (Some((r, _)), "home") => Some((r, 0)),
                    (Some((r, _)), "end") => Some((r, n - 1)),
                    _ => None,
                };
                if let Some(cell) = next {
                    this.reveal_cell(cell, classes);
                    cx.stop_propagation();
                    cx.notify();
                }
            }))
            .child(grid_body);
        let reading = match readout {
            Some(r) => sm_wrap(t.text_primary, r).full_min0().tnum(),
            None => muted_wrap(&t, "Hover or use the arrow keys to inspect a cell.").full_min0(),
        };
        let matrix_table = col(2.)
            .w_full()
            .max_w(px(LABEL_W + 6. + columns as f32 * (CELL_MAX + 2.)))
            .child(div().full_min0().min_h(px(36.)).child(reading))
            .child(div().row().pair(
                muted(&t, "Actual ↓").w(px(LABEL_W)).pr(px(8.)).text_right(),
                muted(&t, "Predicted →").flex_1(),
            ))
            .child(header_row)
            .child(grid);
        let matrix = col(2.)
            .full_min0()
            .child(matrix_table)
            .child(div().full_min0().pt(px(10.)).child(key))
            .child(div().full_min0().pt(px(4.)).child(muted_wrap(&t, if norm {
                "Percentages use the full row, including misses. The last row shows false positives by predicted class."
            } else {
                "Counts include missed objects. The last row shows unmatched detections."
            }).full_min0()))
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
            .child_some(ev.split_fallback.as_ref(), |f| {
                sm_wrap(t.text_secondary, f.message.clone()).full_min0()
            });
        let matrix_max = LABEL_W + 6. + columns.max(6) as f32 * (CELL_MAX + 2.);
        let paired = body_w >= matrix_max + 24. + RAIL_W * 2. + 24.;
        let rail = self.confusion_rail(ev, prepared, &labels, paired, window, cx);
        let mut header = panel_header(&t, "Confusion matrix");
        if row_page.size < classes {
            header = header.child(self.matrix_pages(row_page, true, window, cx));
        }
        if col_page.size < classes {
            header = header.child(self.matrix_pages(col_page, false, window, cx));
        }
        panel_col(&t)
            .grow()
            .pair(
                header.child(seg),
                div().flex().when(stacked, |d| d.flex_col()).gap(px(24.)).pad_xy(16., 12.).pair(
                    div().grow().max_w(px(matrix_max)).child(matrix),
                    div()
                        .when(!stacked, |d| d.w_fix(if paired { RAIL_W * 2. + 24. } else { RAIL_W }))
                        .child(rail),
                ),
            )
            .into_any_element()
    }

    fn confusion_rail(
        &mut self,
        ev: &ModelEval,
        prepared: &PreparedEval,
        labels: &[SharedString],
        paired: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let name = |i: usize| -> SharedString {
            labels.get(i).cloned().unwrap_or_else(|| class_name(&[], i).into())
        };
        let mut groups = div().flex().when(!paired, |d| d.flex_col()).gap(px(if paired { 24. } else { 12. }));
        for (lines, title) in
            [(&prepared.cm_top_confused, "Most confused"), (&prepared.cm_top_missed, "Most missed")]
        {
            if lines.is_empty() {
                continue;
            }
            let mut list = div().col().child(sm(t.text_secondary, title).med().h(px(24.)));
            for &e in lines {
                let key = format!("cm-rank-{}-{}", e.r, e.c);
                let what: SharedString = if e.kind == Kind::Missed {
                    name(e.r)
                } else {
                    format!("{} → {}", name(e.r), name(e.c)).into()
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
                .child(sm(t.text_primary, what).grow().ellipsis())
                .child(sm_tnum(t.text_tertiary, of).flex_none())
                .child(sm_tnum(t.text_primary, pct).w_fix(36.).text_right());
                let cell = (e.r, e.c);
                let classes = ev.confusion.len() - 1;
                list = list.child(self.kit(window, cx).bind_sm(el, &key, move |this, w, cx| {
                    if this.cm_cell == Some(cell) {
                        this.cm_cell = None;
                        this.cm_hovered = false;
                    } else {
                        this.reveal_cell(cell, classes);
                        this.focus_key("cm-grid", w, cx);
                    }
                    cx.notify();
                }));
            }
            groups = groups.child(list.when(paired, |d| d.w_fix(RAIL_W)));
        }
        let mut stack = col(12.).child_if(prepared.cm_has_ranked, || groups);
        if !prepared.cm_has_ranked {
            stack = stack.child(muted_wrap(&t, prepared.cm_empty_summary));
        }
        if let Some(v) = prepared.cm_missed_overall {
            let pct = share_pct(v);
            stack = stack.child(div().flex_gap(4.).pair(
                sm_tnum(t.text_primary, format!("{}%", if pct.is_empty() { "0" } else { &pct })).med(),
                muted(&t, "of all objects missed overall."),
            ));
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

#[cfg(test)]
mod tests {
    use super::super::confusion_ink::empty_rank_summary;
    use super::*;
    use crate::app::Route;
    use crate::app::test_helpers::{AppHarness, quads_in, sprites_in};
    use crate::store::Load;
    use crate::theme::{Mode, Theme};

    #[test]
    fn matrix_pages_descriptions_and_rank_summaries() {
        let p = Page::new(80, 6, 74);
        assert_eq!(
            (p.indices().collect::<Vec<_>>(), p.step(false), p.step(true)),
            (vec![72, 73, 74, 75, 76, 77, 80], 66, 78)
        );
        let last = Page::new(80, 6, 78);
        assert_eq!(
            (last.indices().collect::<Vec<_>>(), last.step(true), Page::new(80, 6, 0).step(false)),
            (vec![78, 79, 80], 0, 78)
        );
        assert_eq!(Page::new(3, 12, 79).indices().collect::<Vec<_>>(), [0, 1, 2, 3]);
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
        assert!(empty_rank_summary(&[vec![0, 0, 5], vec![0, 0, 4], vec![0, 0, 0]]).contains("20 objects"));
        assert!(
            empty_rank_summary(&[vec![25, 0, 0], vec![0, 0, 3], vec![0, 0, 0]]).contains("fewer than 20")
        );
        assert!(
            empty_rank_summary(&[vec![10, 0, 0], vec![0, 12, 0], vec![0, 0, 0]])
                .contains("No confusions and no misses")
        );
    }

    #[test]
    fn matrix_keyboard_follows_the_global_class_across_both_pages_at_minimum_size() {
        let mut h = AppHarness::settled_at(960., 620.);
        let spec = crate::scenario::Spec::parse("model+matrix-focus+many-classes");
        h.drive_settle(|this, w, cx| crate::scenario::apply(this, &spec, w, cx));
        assert_eq!(h.read(|t| t.cm_cell), Some((72, 74)));
        h.activate_settle("cm-next-cols");
        let next_col = h.read(|t| t.cm_anchor.1);
        assert_ne!(next_col, 74);
        assert_eq!(h.read(|t| (t.cm_cell, t.cm_anchor.0)), (None, 72));
        h.activate_settle("cm-prev-rows");
        let next_row = h.read(|t| t.cm_anchor.0);
        assert!(next_row < 72);
        h.focus("cm-grid");
        h.press_settle("right");
        assert_eq!(h.read(|t| t.cm_cell), Some((next_row, next_col)));
        h.press_settle("end");
        assert_eq!(h.read(|t| t.cm_cell), Some((next_row, 80)));
        h.press_settle("left");
        assert_eq!(h.read(|t| t.cm_anchor), (next_row, 79));
        h.press_settle("home");
        assert_eq!(h.read(|t| t.cm_anchor), (next_row, 0));
    }

    #[test]
    fn many_class_confusion_matrix_keeps_missed_column_width_and_fill() {
        let mut h = AppHarness::settled_at(960., 2400.);
        let n_classes = 25usize;
        let mut conf = vec![vec![0u32; n_classes + 1]; n_classes + 1];
        for row in conf.iter_mut().take(n_classes) {
            row[n_classes] = 4;
        }
        let mid = h.drive_settle(|this, w, cx| {
            let mut m = this.model_list()[0].clone();
            m.classes = (0..n_classes).map(|i| format!("cls{i:02}")).collect();
            let mid = m.id.clone();
            if let Load::Ready(list) = &mut this.store.models {
                list[0] = m;
            }
            let base = this.store.api.model_eval(&mid).unwrap();
            this.store
                .evals
                .insert(mid.clone(), Load::Ready(Arc::new(ModelEval { confusion: conf, ..base })));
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

    #[test]
    fn canvas_cells_support_counts_toggle_theme_switch_and_pointer_hover_leave() {
        let mut h = AppHarness::settled_at(1280., 1200.);
        let spec = crate::scenario::Spec::parse("model+matrix-focus+many-classes");
        h.drive_settle(|this, w, cx| crate::scenario::apply(this, &spec, w, cx));

        // Keyboard-selected cell (72, 74) must survive moving the pointer outside the matrix.
        h.hover(10., 10.);
        assert_eq!(h.read(|t| t.cm_cell), Some((72, 74)));

        // Toggle Row % -> Counts via the segmented control and switch Light <-> Dark themes cleanly.
        h.focus("cm-norm");
        h.press_settle("right");
        assert!(!h.read(|t| t.confusion_norm));
        let dark_quads = quads_in(h.scene(), |_| true).len();
        assert!(dark_quads > 0);
        h.act_settle(|this, cx| this.set_mode(crate::theme::ModePref::Light, cx));
        let light_quads = quads_in(h.scene(), |_| true).len();
        assert!(light_quads > 0);
        h.focus("cm-norm");
        h.press_settle("left");
        assert!(h.read(|t| t.confusion_norm));

        // Moving over the already-selected cell transfers control to the pointer.
        let cell_quad = quads_in(h.scene(), |q| {
            q.corner_radii.top_left == px(3.).scale(1.)
                && q.bounds.size.height == px(30.).scale(1.)
                && q.border_widths.top == px(2.).scale(1.)
        })
        .into_iter()
        .next()
        .expect("visible selected confusion cell quad")
        .bounds;
        let cx_pt = f64::from(cell_quad.center().x) as f32;
        let cy_pt = f64::from(cell_quad.center().y) as f32;
        h.hover(cx_pt, cy_pt);
        assert_eq!(h.read(|t| (t.cm_cell, t.cm_hovered)), (Some((72, 74)), true));
        // Moving the pointer out of the matrix clears the hovered cell.
        h.hover(10., 10.);
        assert_eq!(h.read(|t| (t.cm_cell, t.cm_hovered)), (None, false));
        // Hovering again then navigating with keyboard hands ownership back to keyboard selection.
        h.hover(cx_pt, cy_pt);
        h.focus("cm-grid");
        h.press_settle("right");
        assert_eq!(h.read(|t| (t.cm_cell, t.cm_hovered)), (Some((72, 75)), false));
        h.hover(10., 10.);
        assert_eq!(h.read(|t| t.cm_cell), Some((72, 75)));
    }
}
