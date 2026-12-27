//! The per-class table, the precision-recall plot's legend: Class, AP50, AP50-95, Precision and
//! Recall. Hovering a row isolates its curve, a click (Enter, Space) pins it; the rows scroll inside
//! the panel.

use std::ops::Range;
use std::sync::Arc;

use crate::screens::kit::prelude::*;

use super::{cmp_opt_f64, col, row, row_rule};
use crate::api::{ClassMetrics, Model, ModelEval};
use crate::app::FoloApp;
use crate::theme::theme;
use crate::ui::*;

const COL_W: [f32; 4] = [56., 66., 68., 56.];
const ROW: f32 = 32.;
const SCROLL_PAD: f32 = 4.;
const OVERSCAN: usize = 2;

/// Computes the visible row index window `[start..end)` for a fixed-height virtualised list
/// inside a padded scroll container (`SCROLL_PAD` top padding, `ROW` px per row).
pub(super) fn visible_row_range(total: usize, scroll_y: f32, viewport_h: f32) -> Range<usize> {
    if total == 0 {
        return 0..0;
    }
    let scroll_y = scroll_y.max(0.0);
    let viewport_h = viewport_h.max(ROW);
    let first = ((scroll_y - SCROLL_PAD).max(0.0) / ROW).floor() as usize;
    let last = ((scroll_y + viewport_h - SCROLL_PAD).max(0.0) / ROW).ceil() as usize;
    let start = first.saturating_sub(OVERSCAN).min(total);
    let end = last.saturating_add(OVERSCAN).min(total);
    start..end
}

fn row_spacer(rows: usize) -> Option<AnyElement> {
    (rows > 0).then(|| div().h(px(rows as f32 * ROW)).flex_none().into_any_element())
}

/// Order row indices so equal metrics keep ascending class IDs and non-finite values
/// come last in either direction. A name sort folds each class name only once.
pub(super) fn sorted_class_indices(
    per: &[ClassMetrics],
    classes: &[String],
    sort: Option<(&str, bool)>,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..per.len()).collect();
    match sort {
        None => order.sort_by_key(|&i| per[i].class),
        Some(("class", desc)) => {
            let name =
                |i: usize| classes.get(per[i].class as usize).map_or("", String::as_str).to_lowercase();
            if desc {
                order.sort_by_cached_key(|&i| (std::cmp::Reverse(name(i)), per[i].class));
            } else {
                order.sort_by_cached_key(|&i| (name(i), per[i].class));
            }
        }
        Some((col, desc)) => order.sort_by(|&i, &j| {
            let val = |c: &ClassMetrics| match col {
                "map50" => Some(c.map50 as f64),
                "map50_95" => Some(c.map50_95 as f64),
                "precision" => Some(c.precision as f64),
                "recall" => Some(c.recall as f64),
                _ => None,
            };
            cmp_opt_f64(val(&per[i]), val(&per[j]), desc).then_with(|| per[i].class.cmp(&per[j].class))
        }),
    }
    order
}

impl FoloApp {
    /// The table. `beside`: it sits beside the plot, so its rows take the plot's height and scroll;
    /// under it, they stop at 320 px.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn class_table(
        &mut self,
        m: &Model,
        ev: &Arc<ModelEval>,
        lit: &[u32],
        focused_class: Option<u32>,
        beside: bool,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let pin = self.pr_pin;
        let nums = |vals: [f32; 4], ink: folo_ui::Hsla| {
            vals.into_iter().zip(COL_W).map(move |(v, w)| sm_tnum(ink, f3(v)).w_fix(w).text_right())
        };
        let sort_th =
            |key: &'static str, label: &'static str, w: f32, right: bool, cx: &mut Context<Self>| {
                self.sort_th_on(
                    self.class_table_sort,
                    |a| &mut a.class_table_sort,
                    "pc-sort",
                    key,
                    label,
                    w,
                    right,
                    window,
                    cx,
                )
            };
        let class_th = sort_th("class", "Class", 52., false, cx);
        let metric_ths = [
            ("AP50", "map50", COL_W[0]),
            ("AP50-95", "map50_95", COL_W[1]),
            ("Precision", "precision", COL_W[2]),
            ("Recall", "recall", COL_W[3]),
        ]
        .map(|(label, key, w)| sort_th(key, label, w, true, cx));
        let head = row_rule(&t, 8.).h(px(36.)).flex_none().child(flex_cell(class_th)).children(metric_ths);
        let all = super::detail::run_metrics(m).map(|mm| {
            row_rule(&t, 8.)
                .h(px(ROW))
                .flex_none()
                .child(
                    row(8.)
                        .grow()
                        .child(fixed_cell(10., line_swatch(t.text_primary, false, false, 2.)))
                        .child(sm(t.text_primary, "All classes").med().min_w_0().ellipsis()),
                )
                .children(nums([mm.map50, mm.map50_95, mm.precision, mm.recall], t.text_primary))
        });

        let order = self.model_eval_cache.sorted_per_class(ev, &m.classes, self.class_table_sort);
        let total_rows = order.len();
        let accessible = window.accessibility_requested();
        let vis = if accessible {
            0..total_rows
        } else {
            let measured_h = f32::from(self.pc_scroll.bounds().size.height);
            let viewport_h = if measured_h > 0.0 {
                measured_h
            } else if beside {
                f32::from(window.viewport_size().height).min(480.0)
            } else {
                320.0
            };
            let max_scroll = (total_rows as f32 * ROW + SCROLL_PAD * 2.0 - viewport_h).max(0.0);
            let scroll_y = f32::from(-self.pc_scroll.offset().y).clamp(0.0, max_scroll);
            visible_row_range(total_rows, scroll_y, viewport_h)
        };
        let focused_pos =
            focused_class.and_then(|fc| order.iter().position(|&idx| ev.per_class[idx].class == fc));
        let hovered_pos =
            self.pr_focus.and_then(|hc| order.iter().position(|&idx| ev.per_class[idx].class == hc));
        let num_w = if m.classes.len() <= 9 { 10. } else { 24. };

        let build_row = |c: &ClassMetrics, app: &Self, cx: &mut Context<Self>| -> AnyElement {
            let (class, on, pinned) = (c.class, lit.contains(&c.class), pin == Some(c.class));
            let key = format!("pc-row-{class}");
            let name = m.classes.get(class as usize).cloned().unwrap_or_default();
            let tip_txt = format!(
                "{name} · class {} · {}",
                u64::from(class) + 1,
                if pinned { "click to unpin" } else { "click to pin its curve" }
            );
            // The scrollport clips the outside focus ring. Reserve its four pixels
            // inside the port while keeping each cell aligned with its heading.
            let el = row_rule(&t, 8.)
                .px(px(12.))
                .id(SharedString::from(key.clone()))
                .when(accessible, |d| {
                    let state = if pinned { "Pinned" } else { "Not pinned" };
                    let value = format!(
                        "AP50 {:.3}, AP50 to 95 {:.3}, precision {:.3}, recall {:.3}. {state}.",
                        c.map50, c.map50_95, c.precision, c.recall,
                    );
                    d.accessible(
                        "Class curve",
                        folo_ui::AccessibleRole::IndexedButton {
                            number: class as usize + 1,
                            value: value.into(),
                        },
                    )
                })
                .h(px(ROW))
                .flex_none()
                .cursor_pointer()
                .tooltip(crate::controls::tip(tip_txt, None))
                .when(on && !pinned, |d| d.bg(t.bg_hover))
                .when(pinned, |d| d.bg(t.bg_selected))
                .hover(|s| s.bg(t.bg_hover))
                .active(|s| s.bg(t.bg_active))
                .on_hover(cx.listener(move |this, h: &bool, _, cx| {
                    let next = h.then_some(class);
                    if this.pr_focus != next && (*h || this.pr_focus == Some(class)) {
                        this.pr_focus = next;
                        cx.notify();
                    }
                }))
                .on_mouse_move(cx.listener(move |this, _: &folo_ui::MouseMoveEvent, _, cx| {
                    if this.kb {
                        (this.kb, this.pr_focus) = (false, Some(class));
                        cx.notify();
                    }
                }))
                .child(
                    row(8.)
                        .grow()
                        .child(fixed_cell(10., class_swatch(&t, class, 8.)))
                        .child(
                            sm_tnum(t.text_tertiary, (u64::from(class) + 1).to_string())
                                .w_fix(num_w)
                                .text_right(),
                        )
                        .child(
                            sm(if on || pinned { t.text_primary } else { t.text_secondary }, name)
                                .min_w_0()
                                .ellipsis(),
                        )
                        .child_if(pinned, || icon("icons/pin.svg", 12., t.text_secondary)),
                )
                .children(nums([c.map50, c.map50_95, c.precision, c.recall], t.text_secondary));
            app.kit(window, cx)
                .bind_sm(el, &key, move |this, _, cx| {
                    this.pr_pin = (this.pr_pin != Some(class)).then_some(class);
                    cx.notify();
                })
                .into_any_element()
        };

        // Tab follows paint order. Keep both entry points, the neighbours of the focused row,
        // and any hovered row mounted so off-screen hover-out still clears `pr_focus`.
        let focus = focused_pos.map_or(0..0, |p| p.saturating_sub(1)..(p + 2).min(total_rows));
        let hover = hovered_pos.map_or(0..0, |p| p..p + 1);
        let mut ranges =
            [0..total_rows.min(1), vis.clone(), focus, hover, total_rows.saturating_sub(1)..total_rows];
        ranges.sort_by_key(|r| r.start);
        let mut children = Vec::with_capacity(vis.len() + 10);
        let mut next = 0;
        for range in ranges {
            if range.end <= next {
                continue;
            }
            let start = range.start.max(next);
            children.extend(row_spacer(start - next));
            for &idx in &order[start..range.end] {
                children.push(build_row(&ev.per_class[idx], self, cx));
            }
            next = range.end;
        }
        // If layout changes the scrollport height or clamps the scroll offset after `vis` was
        // chosen, schedule one follow-up draw so newly exposed rows never stay blank spacers.
        let sync_viewport = (!accessible && total_rows > 0).then(|| {
            let scroll = self.pc_scroll.clone();
            let built = vis;
            folo_ui::canvas(
                move |_, window, _| {
                    let post_h = f32::from(scroll.bounds().size.height);
                    if post_h > 0.0 {
                        let post_y = f32::from(-scroll.offset().y).max(0.0);
                        let needed = visible_row_range(total_rows, post_y, post_h);
                        if needed.start < built.start || needed.end > built.end {
                            window.on_next_frame(|w, _| w.refresh());
                        }
                    }
                },
                |_, _, _, _| {},
            )
            .h(px(0.))
            .flex_none()
        });

        let row_focused = self.kb && focused_class.is_some_and(|fc| ev.pr.iter().any(|c| c.class == fc));
        if row_focused {
            self.hint_keys("Enter pins the class on the Precision–recall chart (again to unpin)");
        }
        let pr_focused = self.kb && self.focus.borrow().get("pr-chart").is_some_and(|f| f.is_focused(window));
        let hint = if pr_focused {
            "← → inspect recall · Esc clears"
        } else if row_focused {
            if pin.is_some() { "Enter pins the class (again to unpin)" } else { "Enter pins the class" }
        } else if pin.is_some() {
            "Pinned: click the class again to unpin."
        } else {
            "Hover a class to isolate its curve · click to pin"
        };
        let list = div()
            .id("pc-scroll")
            .p(px(SCROLL_PAD))
            .col()
            .overflow_y_scroll()
            .track_scroll(&self.pc_scroll)
            .when(beside, |d| d.flex_1().flex_basis(px(0.)).min_h(px(0.)))
            .when(!beside, |d| d.max_h(px(320.)))
            .children(children)
            .children(sync_viewport);
        div()
            .flex_1()
            .min_h(px(0.))
            .col()
            .child(head)
            .children(all)
            .pair(
                list,
                col(2.).flex_none().pad_xy(16., 8.).pair(
                    muted_wrap(&t, hint),
                    muted_wrap(&t, "Dot: precision and recall at the best F1 threshold."),
                ),
            )
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::{ROW, SCROLL_PAD, sorted_class_indices, visible_row_range};
    use crate::api::ClassMetrics;
    use crate::app::test_helpers::AppHarness;

    fn cm(class: u32, map50: f32, map50_95: f32, precision: f32, recall: f32) -> ClassMetrics {
        ClassMetrics { class, map50, map50_95, precision, recall }
    }

    #[test]
    fn visible_row_range_handles_empty_edges_and_overscan() {
        assert_eq!(visible_row_range(0, 0.0, 320.0), 0..0);
        assert_eq!(visible_row_range(5, -20.0, 320.0), 0..5);
        assert_eq!(visible_row_range(80, 0.0, 0.0), 0..3);
        let top = visible_row_range(80, 0.0, 320.0);
        assert_eq!(top, 0..12);
        let mid = visible_row_range(80, 20.0 * ROW + SCROLL_PAD, 320.0);
        assert_eq!(mid, 18..32);
        let bot = visible_row_range(80, 75.0 * ROW, 320.0);
        assert_eq!(bot.end, 80);
        assert!(bot.start <= 73);
    }

    #[test]
    fn virtualised_per_class_table_keeps_scroll_height_and_pins_focused_row() {
        let mut h = AppHarness::settled_at(1280., 800.);
        let spec = crate::scenario::Spec::parse("model+matrix-focus+many-classes");
        h.drive_settle(|this, w, cx| crate::scenario::apply(this, &spec, w, cx));

        let mounted = h.keys_with("pc-row-").into_iter().filter(|k| h.is_mounted(k)).count();
        assert!(mounted > 0 && mounted < 25, "expected virtualised slice of 80 rows, got {mounted}");
        let (max_y, vp_h) = h.read(|t| {
            (f32::from(t.pc_scroll.max_offset().height), f32::from(t.pc_scroll.bounds().size.height))
        });
        let expected_content_h = 80.0 * ROW + 2.0 * SCROLL_PAD;
        assert!(
            ((max_y + vp_h) - expected_content_h).abs() <= 2.0,
            "virtualised scroll height must match 80 rows (max_y={max_y}, vp_h={vp_h}, want={expected_content_h})"
        );

        // Focusing an off-screen row keeps it mounted and focused at its exact position.
        h.focus("pc-row-70");
        h.assert_focused("pc-row-70");
        h.assert_mounted(&["pc-row-70", "pc-row-0"]);

        // Sorting still updates the table cleanly without dropping focus state.
        h.activate_settle("pc-sort-map50");
        assert_eq!(h.read(|t| t.class_table_sort), Some(("map50", true)));
    }

    #[test]
    fn scrolled_away_hovered_row_clears_pr_focus_and_viewport_growth_mounts_rows() {
        let mut h = AppHarness::settled_at(1280., 800.);
        let spec = crate::scenario::Spec::parse("model+many-classes");
        h.drive_settle(|this, w, cx| {
            crate::scenario::apply(this, &spec, w, cx);
            cx.notify();
        });

        // Scroll the page so the per-class table sits squarely inside the 800px window.
        h.drive_settle(|this, _, cx| {
            let y = f32::from(this.pc_scroll.bounds().origin.y);
            if y > 240. {
                this.page_scroll.set_offset(folo_ui::point(folo_ui::px(0.), folo_ui::px(-(y - 240.))));
                cx.notify();
            }
        });
        // Hover row 1, then scroll far below it so it leaves the visible range.
        let b = h.read(|t| t.pc_scroll.bounds());
        let (x, y1) = (f32::from(b.center().x), f32::from(b.origin.y) + SCROLL_PAD + ROW * 1.5);
        h.hover(x, y1);
        assert_eq!(h.read(|t| t.pr_focus), Some(1));
        h.drive_settle(|this, _, cx| {
            this.pc_scroll.set_offset(folo_ui::point(folo_ui::px(0.), folo_ui::px(-1500.)));
            cx.notify();
        });
        assert!(h.is_mounted("pc-row-1"), "hovered row stays mounted until hover ends");
        // Moving the pointer outside the table clears `pr_focus`.
        h.hover(10., 10.);
        assert_eq!(h.read(|t| t.pr_focus), None);

        // Growing the window height exposes more rows without leaving blank spacers.
        h.drive_settle(|this, _, cx| {
            this.pc_scroll.set_offset(folo_ui::point(folo_ui::px(0.), folo_ui::px(0.)));
            cx.notify();
        });
        h.resize(1280., 1200.);
        h.settle();
        let vp_h = h.read(|t| f32::from(t.pc_scroll.bounds().size.height));
        let want = visible_row_range(80, 0.0, vp_h);
        for idx in want {
            assert!(h.is_mounted(&format!("pc-row-{idx}")), "expected pc-row-{idx} mounted after resize");
        }
    }

    #[test]
    fn tab_follows_class_order_even_after_scrolling_away_from_focus() {
        let mut h = AppHarness::open_keys(1280., 800., crate::theme::Mode::Dark);
        let spec = crate::scenario::Spec::parse("model+many-classes");
        h.drive_settle(|this, w, cx| crate::scenario::apply(this, &spec, w, cx));

        h.focus("pc-sort-class");
        h.press_settle("shift-tab");
        h.assert_focused("pr-chart");
        h.press_settle("tab");
        h.assert_focused("pc-sort-class");

        // Entering the table backwards always starts on its final row.
        h.focus("pc-row-79");
        h.press_settle("tab");
        assert!(!h.is_focused("pc-row-79"));
        h.press_settle("shift-tab");
        h.assert_focused("pc-row-79");

        // When a pointer scroll moves the viewport away, Tab and Shift+Tab still
        // visit the direct neighbours of the class that owns keyboard focus.
        h.focus("pc-row-50");
        h.assert_mounted(&["pc-row-49", "pc-row-50", "pc-row-51"]);
        h.press_settle("tab");
        h.assert_focused("pc-row-51");
        h.focus("pc-row-20");
        h.press_settle("shift-tab");
        h.assert_focused("pc-row-19");
        h.press_settle("enter");
        assert_eq!(h.read(|t| t.pr_pin), Some(19));
    }

    #[test]
    fn sort_per_class_orders_metrics_and_keeps_non_finite_last() {
        let classes = vec!["zebra".into(), "apple".into(), "mango".into(), "berry".into()];
        let data = [
            cm(0, 0.70, 0.50, 0.80, 0.60),
            cm(1, f32::NAN, 0.40, 0.90, 0.50),
            cm(2, 0.90, 0.50, 0.70, f32::INFINITY),
            cm(3, 0.70, 0.80, 0.85, 0.75),
        ];
        for (sort, want) in [
            (None, [0, 1, 2, 3]),
            (Some(("map50", true)), [2, 0, 3, 1]),
            (Some(("map50", false)), [0, 3, 2, 1]),
            (Some(("recall", true)), [3, 0, 1, 2]),
            (Some(("recall", false)), [1, 0, 3, 2]),
            (Some(("map50_95", true)), [3, 0, 2, 1]),
            (Some(("precision", true)), [1, 3, 0, 2]),
            (Some(("class", false)), [1, 3, 2, 0]),
            (Some(("class", true)), [0, 2, 3, 1]),
        ] {
            let order = sorted_class_indices(&data, &classes, sort);
            assert_eq!(order.iter().map(|&i| data[i].class).collect::<Vec<_>>(), want, "{sort:?}");
        }
    }
}
