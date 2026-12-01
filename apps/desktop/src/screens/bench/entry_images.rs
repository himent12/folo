//! An entry's images panel: error-analysis filter chips (All, Missed GT / FN, False Positives / FP,
//! Has errors), error-focused sorting, GT vs Prediction overlay toggles, per-image TP/FP/FN badges,
//! and clickable inline detail inspection.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::error_analysis::{
    EntryImageFilter, EntryImageOrder, FilterCounts, ImageErrorStats, analyze_entry_image,
    count_analyzed_filters, entry_image_matches_filter, filter_and_sort_analyzed,
};
use super::format::images_shown;
use super::{entry_draw_boxes, hstack, hwrap, sm, sm_tnum, tip0, vstack, when_reveal, wrap_gap};
use crate::api::{Bench, BenchAccuracy, BenchEntry};
use crate::app::{FoloApp, act};
use crate::bench::EntryImageReveal;
use crate::controls::Btn;
use crate::screens::image_canvas;
use crate::store::Load;
use crate::theme::{Theme, radius};
use crate::ui::*;
use crate::viz::Fit;

impl FoloApp {
    /// An entry's images: GT (dashed) and detections at operating confidence, with error-analysis
    /// filter chips, sort controls, GT/Prediction overlay toggles, and per-image TP/FP/FN badges.
    pub(super) fn entry_images_panel(
        &mut self,
        t: &Theme,
        b: &Bench,
        e: &BenchEntry,
        accuracy: &BenchAccuracy,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = *t;
        let order = self.bench.entry_image_order;
        self.bench.image_sort = order.server_sort();
        self.ensure_entry_images(&b.id, &e.id, cx);
        let (bid, eid) = (b.id.clone(), e.id.clone());
        let orders = [
            EntryImageOrder::MostErrors,
            EntryImageOrder::MostFn,
            EntryImageOrder::MostFp,
            EntryImageOrder::LowestIou,
            EntryImageOrder::InOrder,
        ];
        let seg = self.bui(t, w, cx).seg(
            "entry-img-sort",
            &["Most errors", "Most FN", "Most FP", "Lowest IoU", "In order"],
            orders.iter().position(|s| *s == order).unwrap_or(0),
            move |this, i, cx| {
                let next = orders[i.min(orders.len() - 1)];
                if this.bench.entry_image_order != next {
                    (this.bench.entry_image_order, this.bench.entry_grid_min_h) = (next, None);
                    let server = next.server_sort();
                    if this.bench.image_sort != server {
                        (
                            this.bench.image_sort,
                            this.bench.selected_entry_image,
                            this.bench.entry_image_reveal,
                        ) = (server, None, None);
                    }
                }
                this.ensure_entry_images(&bid, &eid, cx);
                cx.notify();
            },
        );
        let header = panel_header(&t, "Images").child(seg);
        let state = self
            .bench
            .entry_images
            .get(&(b.id.clone(), e.id.clone()))
            .map(|x| (x.page.clone(), x.more, x.more_error.clone()));
        let retry_anchor = self.retry_anchor(
            "bench-entry-images-retry",
            matches!(&state, Some((Load::Failed(_), _, _))),
            cx,
        );
        let (page, loading_more, more_error) = match state {
            Some((Load::Ready(p), more, err)) => (p, more, err),
            Some((Load::Failed(err), _, _)) => {
                let (bid, eid) = (b.id.clone(), e.id.clone());
                let retry = self.bui(t, w, cx).btn(
                    "bench-entry-images-retry",
                    "Retry",
                    Some("icons/refresh-cw.svg"),
                    move |this, _, cx| this.retry_entry_images(&bid, &eid, cx),
                );
                return panel(&t)
                    .child(header)
                    .child(
                        hstack(16.)
                            .p(px(16.))
                            .justify_between()
                            .child(sm(t.danger_text, err.message).flex_1().min_w_0())
                            .child(retry),
                    )
                    .into_any_element();
            }
            _ => {
                return panel(&t)
                    .child(header)
                    .children(retry_anchor)
                    .child(wrap_gap(8.).p(px(16.)).children(
                        (0..8).map(|i| div().w(px(152.)).h(px(152.)).child(skeleton(&t, format!("eimg{i}")))),
                    ))
                    .into_any_element();
            }
        };

        let analyzed: Vec<_> =
            page.images.iter().enumerate().map(|(i, im)| (i, im, analyze_entry_image(im))).collect();
        let counts = count_analyzed_filters(&analyzed);
        let active_filter = self.bench.entry_image_filter;
        let (show_truth, show_preds) =
            (!self.bench.entry_inspect_hide_truth, !self.bench.entry_inspect_hide_preds);
        let filter_bar = self.entry_image_filter_bar(&t, &b.id, &e.id, counts, w, cx);
        let filtered = if active_filter == EntryImageFilter::All && order == EntryImageOrder::MostErrors {
            analyzed
        } else {
            filter_and_sort_analyzed(analyzed, active_filter, order)
        };
        let selected_id = self
            .bench
            .selected_entry_image
            .as_ref()
            .filter(|(sb, se, _)| sb == &b.id && se == &e.id)
            .map(|(_, _, img)| img.clone());
        let inspector = selected_id
            .as_deref()
            .and_then(|sid| filtered.iter().position(|(_, im, _)| im.image.id == sid))
            .map(|idx| self.entry_image_detail(&t, b, e, &filtered, idx, w, cx));
        let reveal_tile = match self.bench.entry_image_reveal.take() {
            Some(EntryImageReveal::Tile(id)) => Some(id),
            other => {
                self.bench.entry_image_reveal = other;
                None
            }
        };
        let page_scroll = self.page_scroll.clone();
        let tiles: Vec<AnyElement> = filtered
            .iter()
            .map(|(_, im, stats)| {
                let img = self.bench_image(&b.id, &im.image.id, None, cx);
                let boxes = entry_draw_boxes(b, e, im, None, show_truth, show_preds, false);
                let failed = img.is_none() && self.bench_image_failed(&b.id, &im.image.id, None);
                let is_selected = selected_id.as_deref() == Some(im.image.id.as_str());
                let painted = image_canvas(
                    &t,
                    img,
                    (im.image.width as f32, im.image.height as f32),
                    boxes,
                    Fit::Contain,
                    true,
                    false,
                );
                let painted =
                    if failed { crate::screens::unavailable_over(&t, painted, true) } else { painted };
                let frame = div()
                    .w(px(152.))
                    .h(px(152.))
                    .rounded(px(radius::MD))
                    .bg(t.bg_inset)
                    .border_1()
                    .border_color(if is_selected { t.accent_line } else { folo_ui::transparent_black() })
                    .child(div().size_full().rounded(px(radius::MD)).overflow_hidden().child(painted));
                let retry_key = format!("eimg-retry-{}", im.image.id);
                let retry_stop = (!failed).then(|| self.passing_stop(&retry_key, false, cx)).flatten();
                let mut u = self.bui(t, w, cx);
                let frame = if failed {
                    u.app.passing_stop(&retry_key, true, u.cx);
                    let (bid, iid) = (b.id.clone(), im.image.id.clone());
                    let el = frame.id(SharedString::from(retry_key.clone())).cursor_pointer();
                    u.bind(el, &retry_key, radius::MD, move |this, _, cx| {
                        this.retry_bench_image(&bid, &iid, None, cx)
                    })
                    .into_any_element()
                } else {
                    let open_key = format!("eimg-open-{}", im.image.id);
                    let (bid, eid, iid) = (b.id.clone(), e.id.clone(), im.image.id.clone());
                    let el = frame
                        .id(SharedString::from(open_key.clone()))
                        .cursor_pointer()
                        .hover(|s| s.border_color(if is_selected { t.accent_line } else { t.line_strong }))
                        .active(|s| s.border_color(t.accent_line));
                    u.bind(el, &open_key, radius::MD, move |this, w, cx| {
                        let target = (bid.clone(), eid.clone(), iid.clone());
                        if this.bench.selected_entry_image.as_ref() == Some(&target) {
                            (this.bench.selected_entry_image, this.bench.entry_image_reveal) = (None, None);
                        } else {
                            (
                                this.bench.selected_entry_image,
                                this.bench.entry_image_reveal,
                                this.bench.entry_grid_min_h,
                            ) = (Some(target), Some(EntryImageReveal::Preview), None);
                            this.bench.entry_inspect_scroll.set_offset(folo_ui::point(px(0.), px(0.)));
                            let fh = this.fh("eimg-prev", cx);
                            w.focus(&fh);
                        }
                        cx.notify();
                    })
                    .into_any_element()
                };
                let tip_text = if failed {
                    format!("{} · {} · Retry", im.image.file, crate::screens::TILE_UNAVAILABLE)
                } else if is_selected {
                    format!("{} · Click to close preview", im.image.file)
                } else {
                    format!(
                        "{} · TP {} · FP {} · FN {} · Click to inspect",
                        im.image.file, stats.tp, stats.fp, stats.fn_count
                    )
                };
                when_reveal(
                    vstack(4.).relative().w(px(152.)).flex_none(),
                    reveal_tile.as_deref() == Some(im.image.id.as_str()),
                    page_scroll.clone(),
                )
                .id(SharedString::from(format!("eimg-{}", im.image.id)))
                .tooltip(tip0(tip_text))
                .child(frame)
                .when_some(retry_stop, |d, fh| d.child(div().track_focus(&fh)))
                .child(tile_error_badges(&t, stats))
                .into_any_element()
            })
            .collect();

        let grid_min_h = self
            .bench
            .entry_grid_min_h
            .as_ref()
            .filter(|((sb, se), _)| sb == &b.id && se == &e.id)
            .map(|(_, h)| *h);
        let grid_height_cell = self.bench.entry_grid_height.clone();
        let more = (page.images.len() as u64) < page.total;
        let (bid, eid) = (b.id.clone(), e.id.clone());
        let mut u = self.bui(t, w, cx);
        let empty_filter = tiles.is_empty().then(|| {
            let clear = u.plain("entry-img-clear-filter", "Show all images", |this, _, cx| {
                (this.bench.entry_image_filter, this.bench.entry_grid_min_h) = (EntryImageFilter::All, None);
                cx.notify();
            });
            hwrap(12.)
                .p(px(16.))
                .justify_between()
                .child(sm(t.text_tertiary, "No loaded images match this error filter.").whitespace_normal())
                .child(clear)
        });
        let shown_summary = match (active_filter, order.is_client_subsort(), more) {
            (EntryImageFilter::All, true, true) => format!(
                "{} loaded images sorted (of {} total · Show more to scan remaining)",
                int(page.images.len() as u64),
                int(page.total)
            ),
            (EntryImageFilter::All, _, _) => {
                format!("{} of {} images", int(page.images.len() as u64), int(page.total))
            }
            (_, _, true) => format!(
                "{} matching in {} loaded ({} total · Show more to scan remaining)",
                int(filtered.len() as u64),
                int(page.images.len() as u64),
                int(page.total)
            ),
            (_, _, false) => format!("{} matching of {} images", int(filtered.len() as u64), int(page.total)),
        };
        let more_btn = more.then(|| {
            div().flex_none().child(u.opt(
                "entry-img-more",
                if loading_more { "Loading…" } else { "Show more" },
                Btn::Secondary,
                Some("icons/chevron-down.svg"),
                loading_more.then_some("Loading the next images"),
                move |this, _, cx| {
                    this.bench.entry_grid_min_h = None;
                    this.more_entry_images(&bid, &eid, cx);
                },
            ))
        });
        let footer = hwrap(12.)
            .px(px(16.))
            .pb(px(12.))
            .justify_between()
            .child(
                sm_tnum(
                    t.text_tertiary,
                    format!(
                        "{shown_summary} · click any image to inspect · dashed: GT · solid: predictions{}",
                        if e.scored { images_shown(&page, accuracy) } else { String::new() }
                    ),
                )
                .flex_1()
                .min_w(px(220.))
                .whitespace_normal(),
            )
            .when_some(more_error, |d, err| d.child(sm(t.danger_text, err.message)))
            .children(more_btn);
        let results_body = div()
            .relative()
            .when_some(grid_min_h, |d, h| d.min_h(px(h)))
            .child(
                folo_ui::canvas(
                    move |b, _, _| grid_height_cell.set(f32::from(b.size.height)),
                    |_, _, _, _| {},
                )
                .absolute()
                .top_0()
                .left_0()
                .size_full(),
            )
            .children(inspector)
            .children(empty_filter)
            .when(!tiles.is_empty(), |d| d.child(wrap_gap(12.).p(px(16.)).children(tiles)));
        panel(&t)
            .child(header)
            .children(retry_anchor)
            .child(filter_bar)
            .child(results_body)
            .child(footer)
            .into_any_element()
    }

    fn set_entry_image_filter(
        &mut self,
        bid: &str,
        eid: &str,
        filter: EntryImageFilter,
        cx: &mut Context<Self>,
    ) {
        if filter == EntryImageFilter::All {
            self.bench.entry_grid_min_h = None;
        } else if self.bench.entry_image_filter != filter {
            let depth = -f32::from(self.page_scroll.offset().y);
            let floor = if depth > 0.5 {
                let slack = (f32::from(self.page_scroll.max_offset().height) - depth).max(0.);
                (self.bench.entry_grid_height.get() - slack).max(0.)
            } else {
                0.
            };
            self.bench.entry_grid_min_h = (floor > 1.).then(|| ((bid.to_string(), eid.to_string()), floor));
        }
        self.bench.entry_image_filter = filter;
        if let Some((sb, se, sid)) = self.bench.selected_entry_image.clone() {
            let keep = self.bench.entry_images.get(&(sb, se)).and_then(|x| x.page.ready()).is_some_and(|p| {
                p.images.iter().any(|im| im.image.id == sid && entry_image_matches_filter(im, filter))
            });
            if !keep {
                (self.bench.selected_entry_image, self.bench.entry_image_reveal) = (None, None);
            }
        }
        cx.notify();
    }

    fn entry_image_filter_bar(
        &mut self,
        t: &Theme,
        bench_id: &str,
        entry_id: &str,
        counts: FilterCounts,
        w: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (active, show_truth, show_preds) = (
            self.bench.entry_image_filter,
            !self.bench.entry_inspect_hide_truth,
            !self.bench.entry_inspect_hide_preds,
        );
        let mut u = self.bui(*t, w, cx);
        let chips_row = hwrap(6.).children(
            [
                ("eimg-filter-all", "All", EntryImageFilter::All, counts.all as u64),
                ("eimg-filter-fn", "Missed GT (FN)", EntryImageFilter::MissedGt, counts.missed_gt as u64),
                (
                    "eimg-filter-fp",
                    "False Positives (FP)",
                    EntryImageFilter::FalsePositives,
                    counts.false_positives as u64,
                ),
                ("eimg-filter-err", "Has errors", EntryImageFilter::HasErrors, counts.has_errors as u64),
            ]
            .into_iter()
            .map(|(key, label, filter, cnt)| {
                let (bid, eid) = (bench_id.to_string(), entry_id.to_string());
                u.app.chip(
                    key,
                    label,
                    active == filter,
                    None,
                    Some(cnt),
                    u.w,
                    u.cx,
                    act(move |this, _, cx| this.set_entry_image_filter(&bid, &eid, filter, cx)),
                )
            }),
        );
        let gt_toggle = u.flag_chip(
            "eimg-grid-gt",
            "GT overlay",
            show_truth,
            "Toggle dashed ground-truth boxes across tiles and inspector",
            |b| &mut b.entry_inspect_hide_truth,
        );
        let pred_toggle = u.flag_chip(
            "eimg-grid-preds",
            "Predictions",
            show_preds,
            "Toggle solid prediction boxes across tiles and inspector",
            |b| &mut b.entry_inspect_hide_preds,
        );
        hwrap(8.)
            .px(px(16.))
            .py(px(8.))
            .border_b_1()
            .border_color(t.line_subtle)
            .justify_between()
            .child(chips_row)
            .child(hstack(6.).child(gt_toggle).child(pred_toggle))
            .into_any_element()
    }
}

/// Compact per-tile TP / FP / FN badge strip computed directly from each image's error stats.
fn tile_error_badges(t: &Theme, st: &ImageErrorStats) -> AnyElement {
    hwrap(4.)
        .child(badge(t, format!("TP {}", st.tp), if st.tp > 0 { Tone::Success } else { Tone::Neutral }))
        .when(st.fp > 0, |d| d.child(badge(t, format!("FP {}", st.fp), Tone::Danger)))
        .when(st.fn_count > 0, |d| d.child(badge(t, format!("FN {}", st.fn_count), Tone::Warning)))
        .when(!st.has_errors() && st.tp == 0, |d| d.child(badge(t, "Clean", Tone::Neutral)))
        .into_any_element()
}

#[cfg(test)]
mod tests {
    use folo_ui::{point, px};

    use crate::app::Route;
    use crate::app::test_helpers::AppHarness;
    use crate::theme::Mode;

    #[test]
    fn entry_preview_reveals_on_pointer_open_scrolls_side_rail_and_handles_deleted_entry() {
        let mut h = AppHarness::open_keys(960., 620., Mode::Dark);
        let bid = "bn_5e12";
        let eid = h.open_done_bench_entry(bid);
        h.frame();

        let (bottom_y, last_img) = h.drive_frame(|this, _, cx| {
            let page = this
                .bench
                .entry_images
                .get_mut(&(bid.into(), eid.clone()))
                .and_then(|x| x.page.ready_mut())
                .unwrap();
            let last = page.images.last().unwrap().image.id.clone();
            let sample = page.images.iter().find_map(|im| im.image.boxes.first().copied()).unwrap();
            let boxes = &mut page.images.last_mut().unwrap().image.boxes;
            while boxes.len() < 16 {
                boxes.push(sample);
            }
            let max_y = this.page_scroll.max_offset().height;
            this.page_scroll.set_offset(point(px(0.), -max_y));
            this.kb = false;
            cx.notify();
            (f32::from(max_y), last)
        });
        assert!(bottom_y > 400., "page overflows vertically (bottom_y={bottom_y})");

        let find_click = |h: &mut AppHarness, ys: &[f32], xs: &[f32], want: bool| {
            ys.iter().find_map(|&y| {
                xs.iter().find_map(|&x| {
                    h.mouse_down(x, y, 1);
                    h.mouse_up(x, y, 1);
                    (h.read(|t| t.bench.selected_entry_image.is_some()) == want).then_some((x, y))
                })
            })
        };
        let (tile_x, tile_y) =
            find_click(&mut h, &[460., 500., 420.], &[840., 760., 680., 600., 520., 440., 360.], true)
                .expect("pointer click hit a tile in the bottom row");
        h.read(|t| {
            assert!(!t.kb);
            assert_eq!(t.bench.selected_entry_image, Some((bid.into(), eid.clone(), last_img.clone())));
        });
        h.frame();
        assert!(h.app.wants_frame(h.window.into()));
        h.frame();
        let revealed_y = h.read(|t| f32::from(-t.page_scroll.offset().y));
        assert!(revealed_y < bottom_y - 100., "before={bottom_y}, after={revealed_y}");

        let (side_max, page_before) = h.drive_frame(|this, w, cx| {
            this.kb = true;
            this.focus_key("eimg-detail-side", w, cx);
            cx.notify();
            (
                f32::from(this.bench.entry_inspect_scroll.max_offset().height),
                f32::from(-this.page_scroll.offset().y),
            )
        });
        assert!(side_max > 40., "max={side_max}");
        let side_y = |h: &mut AppHarness| h.read(|t| f32::from(-t.bench.entry_inspect_scroll.offset().y));
        h.key_down("down");
        let after_down = side_y(&mut h);
        assert!(after_down >= 30.);
        h.key_down("pagedown");
        assert!(side_y(&mut h) > after_down);
        assert!((h.read(|t| f32::from(-t.page_scroll.offset().y)) - page_before).abs() < 1.0);
        h.key_down("end");
        assert!((side_y(&mut h) - side_max).abs() < 1.5);
        h.key_down("home");
        assert_eq!(side_y(&mut h), 0.);

        h.drive(|this, _, _| this.kb = false);
        h.key_down("escape");
        h.read(|t| assert!(!t.kb && t.reveal_pending == 0 && t.bench.selected_entry_image.is_none()));
        assert!(h.app.wants_frame(h.window.into()));
        h.frame();
        assert!(h.read(|t| f32::from(-t.page_scroll.offset().y)) > revealed_y + 100.);

        h.notify_frame(|this, _| {
            let max_y = this.page_scroll.max_offset().height;
            this.page_scroll.set_offset(point(px(0.), -max_y));
        });
        h.mouse_down(tile_x, tile_y, 1);
        h.mouse_up(tile_x, tile_y, 1);
        h.frame();
        h.frame();
        assert_eq!(
            h.read(|t| t.bench.selected_entry_image.clone()),
            Some((bid.into(), eid.clone(), last_img.clone()))
        );

        assert!(
            find_click(&mut h, &[76., 84., 92., 100., 112., 120.], &[900., 892., 884., 908., 914.], false)
                .is_some()
        );
        h.frame();
        assert!(h.app.wants_frame(h.window.into()));
        h.frame();
        assert!(h.read(|t| f32::from(-t.page_scroll.offset().y)) > revealed_y + 100.);

        h.notify_frame(|this, _| {
            this.bench.selected_entry_image = Some((bid.into(), eid.clone(), last_img.clone()));
            if let Some(list) = this.bench.entries.get_mut(bid).and_then(|l| l.ready_mut()) {
                list.retain(|e| e.id != eid);
            }
        });
        h.key_down("escape");
        h.read(|t| assert!(t.bench.selected_entry_image.is_none() && t.route == Route::Bench(bid.into())));
    }
}
