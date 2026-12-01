//! Expanded inline detail inspector for a benchmark entry image: GT vs Prediction / Errors-only
//! overlays, per-image TP / FP / FN and mean IoU badges, and per-box match diagnostics.

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, FontWeight, InteractiveElement, IntoElement, KeyDownEvent, ParentElement,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::error_analysis::{DetMatch, ImageErrorStats};
use super::{entry_draw_boxes, hstack, hwrap, sm, sm_tnum, vpad, vstack, w_fix, when_reveal, wrap_gap};
use crate::api::{Bench, BenchEntry, BenchEntryImage};
use crate::app::FoloApp;
use crate::bench::EntryImageReveal;
use crate::screens::image_canvas;
use crate::theme::{Theme, radius};
use crate::ui::*;
use crate::viz::Fit;

impl FoloApp {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn entry_image_detail(
        &mut self,
        t: &Theme,
        b: &Bench,
        e: &BenchEntry,
        items: &[(usize, &BenchEntryImage, ImageErrorStats)],
        idx: usize,
        w: &Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let (_, im, stats) = &items[idx];
        let (show_truth, show_preds, errors_only) = (
            !self.bench.entry_inspect_hide_truth,
            !self.bench.entry_inspect_hide_preds,
            self.bench.entry_inspect_errors_only,
        );
        let img = self.bench_image(&b.id, &im.image.id, None, cx);
        let failed = img.is_none() && self.bench_image_failed(&b.id, &im.image.id, None);
        let boxes = entry_draw_boxes(b, e, im, Some(stats), show_truth, show_preds, errors_only);
        let painted = image_canvas(
            t,
            img,
            (im.image.width as f32, im.image.height as f32),
            boxes,
            Fit::Contain,
            true,
            true,
        );
        let painted = if failed { crate::screens::unavailable_over(t, painted, true) } else { painted };
        let stage = div()
            .flex_1()
            .min_w(px(320.))
            .h(px(340.))
            .rounded(px(radius::MD))
            .overflow_hidden()
            .bg(t.bg_inset)
            .border_1()
            .border_color(t.line_subtle)
            .child(painted);

        let (n, side_fh) = (items.len(), self.fh("eimg-detail-side", cx));
        let side_ring = self.ring(&side_fh, w);
        if side_ring {
            self.hint_keys("↑ / ↓ or Page Up / Down scroll detections and ground truth");
        }
        let side_scroll = self.bench.entry_inspect_scroll.clone();
        let side_chrome = self.scroll_chrome(side_scroll.clone(), t.bg_raised, 0., 0., cx);
        let should_scroll = match self.bench.entry_image_reveal.take() {
            Some(EntryImageReveal::Preview) => true,
            other => {
                self.bench.entry_image_reveal = other;
                false
            }
        };
        let page_scroll = self.page_scroll.clone();

        let mut u = self.bui(*t, w, cx);
        let mut step_btn = |key, ic, tip, target_id: String| {
            let (bid, eid) = (b.id.clone(), e.id.clone());
            u.ico(key, ic, tip, move |this, _, cx| {
                this.bench.selected_entry_image = Some((bid.clone(), eid.clone(), target_id.clone()));
                this.bench.entry_inspect_scroll.set_offset(folo_ui::point(px(0.), px(0.)));
                cx.notify();
            })
        };
        let prev = step_btn(
            "eimg-prev",
            "icons/chevron-left.svg",
            "Previous image",
            items[(idx + n - 1) % n].1.image.id.clone(),
        );
        let next = step_btn(
            "eimg-next",
            "icons/chevron-right.svg",
            "Next image",
            items[(idx + 1) % n].1.image.id.clone(),
        );
        let retry_btn = failed.then(|| {
            let (bid, iid) = (b.id.clone(), im.image.id.clone());
            u.btn("eimg-detail-retry", "Retry", Some("icons/refresh-cw.svg"), move |this, _, cx| {
                this.retry_bench_image(&bid, &iid, None, cx)
            })
        });
        let (close_bid, close_img_id) = (b.id.clone(), im.image.id.clone());
        let close = u.ico("eimg-close", "icons/x.svg", "Close preview", move |this, w, cx| {
            this.bench.selected_entry_image = None;
            this.bench.entry_image_reveal = Some(EntryImageReveal::Tile(close_img_id.clone()));
            let key = if this.bench_image_failed(&close_bid, &close_img_id, None) {
                format!("eimg-retry-{close_img_id}")
            } else {
                format!("eimg-open-{close_img_id}")
            };
            let fh = this.fh(key, cx);
            w.focus(&fh);
            cx.notify();
        });
        let truth_chip = u.flag_chip(
            "eimg-toggle-truth",
            format!("GT ({})", im.image.boxes.len()),
            show_truth,
            "Toggle dashed ground-truth boxes",
            |b| &mut b.entry_inspect_hide_truth,
        );
        let preds_chip = u.flag_chip(
            "eimg-toggle-preds",
            format!("Pred ({})", im.detections.len()),
            show_preds,
            "Toggle solid prediction boxes",
            |b| &mut b.entry_inspect_hide_preds,
        );
        let errors_chip = u.flag_chip(
            "eimg-toggle-errors",
            "Errors only",
            errors_only,
            "Show only missed GT (FN) and false-positive (FP) boxes",
            |b| &mut b.entry_inspect_errors_only,
        );

        let mut dets: Vec<(usize, &_)> = im.detections.iter().enumerate().collect();
        dets.sort_by(|(_, a), (_, b)| b.score.total_cmp(&a.score));
        let class_name =
            |cls: u32| b.classes.get(cls as usize).cloned().unwrap_or_else(|| format!("class {cls}"));
        let det_rows: Vec<AnyElement> = dets
            .into_iter()
            .map(|(di, d)| {
                let (tag, tone) = match stats
                    .det_matches
                    .get(di)
                    .copied()
                    .unwrap_or(DetMatch::Fp { best_same_class_iou: 0. })
                {
                    DetMatch::Tp { iou, .. } => (format!("TP {iou:.2}"), Tone::Success),
                    DetMatch::Fp { best_same_class_iou: v } if v > 0. => (format!("FP {v:.2}"), Tone::Danger),
                    DetMatch::Fp { .. } => ("FP".into(), Tone::Danger),
                };
                hstack(6.)
                    .py(px(3.))
                    .child(class_swatch(t, d.class, 8.))
                    .child(sm(t.text_primary, class_name(d.class)).flex_1().min_w_0().ellipsis())
                    .when(e.scored, |el| el.child(sm_tnum(t.text_primary, format!("{:.2}", d.score))))
                    .child(badge(t, tag, tone).flex_none())
                    .into_any_element()
            })
            .collect();
        let truth_rows: Vec<AnyElement> = im
            .image
            .boxes
            .iter()
            .enumerate()
            .map(|(gi, x)| {
                let matched = stats.gt_matched.get(gi).copied().unwrap_or(false);
                hstack(6.)
                    .py(px(3.))
                    .child(class_swatch(t, x.class, 8.))
                    .child(sm(t.text_secondary, class_name(x.class)).flex_1().min_w_0().ellipsis())
                    .child(sm_tnum(
                        t.text_tertiary,
                        format!("{:.0}×{:.0}", (x.x2 - x.x1).max(0.), (x.y2 - x.y1).max(0.)),
                    ))
                    .child(
                        badge(
                            t,
                            if matched { "TP" } else { "FN" },
                            if matched { Tone::Success } else { Tone::Warning },
                        )
                        .flex_none(),
                    )
                    .into_any_element()
            })
            .collect();

        let section_list = |title: &str, empty: &str, rows: Vec<AnyElement>| {
            vstack(2.)
                .child(overline(t, title))
                .when(rows.is_empty(), |d| d.child(sm(t.text_tertiary, empty.to_string())))
                .children(rows)
        };
        let stat_badge = |lbl: &str, n: u32, on_tone: Tone| {
            badge(t, format!("{lbl} {n}"), if n > 0 { on_tone } else { Tone::Neutral })
        };
        let side_list = vstack(10.)
            .id("eimg-detail-side")
            .track_focus(&side_fh)
            .w_full()
            .max_h(px(340.))
            .pr(px(8.))
            .overflow_y_scroll()
            .track_scroll(&side_scroll)
            .on_key_down(u.cx.listener(|this, ev: &KeyDownEvent, _, cx| {
                let m = &ev.keystroke.modifiers;
                if m.control || m.alt || m.platform {
                    return;
                }
                let s = &this.bench.entry_inspect_scroll;
                let max = s.max_offset().height;
                if max <= px(0.) {
                    return;
                }
                let (y, page) = (-s.offset().y, (s.bounds().size.height - px(32.)).max(px(32.)));
                let to = match ev.keystroke.key.as_str() {
                    "down" => y + px(32.),
                    "up" => y - px(32.),
                    "pagedown" => y + page,
                    "pageup" => y - page,
                    "home" => px(0.),
                    "end" => max,
                    _ => return,
                };
                s.set_offset(folo_ui::point(s.offset().x, -to.clamp(px(0.), max)));
                cx.stop_propagation();
                cx.notify();
            }))
            .child(
                hwrap(6.)
                    .child(badge(t, format!("{} × {}", im.image.width, im.image.height), Tone::Neutral))
                    .child(stat_badge("TP", stats.tp, Tone::Success))
                    .child(stat_badge("FP", stats.fp, Tone::Danger))
                    .child(stat_badge("FN", stats.fn_count, Tone::Warning))
                    .when_some(stats.mean_iou, |d, iou| {
                        d.child(badge(t, format!("IoU {iou:.2}"), Tone::Info))
                    }),
            )
            .child(section_list("Detections", "No detections above threshold.", det_rows))
            .child(section_list("Ground truth", "No ground-truth labels.", truth_rows));
        let side = w_fix(270.)
            .relative()
            .rounded(px(radius::SM))
            .when(side_ring, |d| d.child(crate::app::focus_ring(t, radius::SM)))
            .child(side_list)
            .children(side_chrome);

        let bar = hwrap(8.)
            .child(prev)
            .child(next)
            .child(sm_tnum(t.text_tertiary, format!("{} of {n}", idx + 1)))
            .child(
                sm(t.text_primary, im.image.file.clone())
                    .font_family(crate::theme::MONO)
                    .font_weight(FontWeight::MEDIUM)
                    .flex_1()
                    .min_w(px(120.))
                    .ellipsis(),
            )
            .children(retry_btn)
            .child(truth_chip)
            .child(preds_chip)
            .child(errors_chip)
            .child(close);
        let outer = vpad(10., 16., 12.).relative().border_b_1().border_color(t.line_subtle).bg(t.bg_raised);
        when_reveal(outer, should_scroll, page_scroll)
            .child(bar)
            .child(wrap_gap(16.).child(stage).child(side))
            .into_any_element()
    }
}
