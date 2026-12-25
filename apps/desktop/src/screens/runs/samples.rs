//! Validation samples panel (up to 8 fixed evaluation images, view/epoch/confidence controls) and
//! per-image TP/FP/FN error explorer (greedy IoU-0.50 matching, filter pills, worst-error sorting).

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::{RunDivExt, flex_panel, hbetween, hstack, hwrap, tnum_sm, vstack};
use crate::api::{Run, Sample};
use crate::app::{FoloApp, SampleView, act};
use crate::controls::{focus_tip, tip};
use crate::screens::bench::{MATCH_IOU_THRESHOLD, box_iou};
use crate::screens::image_canvas;
use crate::store::{ImgKind, Load};
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;
use crate::viz::{DrawBox, Fit};

pub(crate) const SAMPLE_CONF: (f32, f32, f32) = (0.25, 0.95, 0.05);
const PER_ROW: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum SampleErrorFilter {
    #[default]
    All,
    Fp,
    Fn,
    Tp,
}

impl SampleErrorFilter {
    pub fn matches(self, st: &SampleErrorStats) -> bool {
        match self {
            Self::All => true,
            Self::Fp => st.fp > 0,
            Self::Fn => st.fn_count > 0,
            Self::Tp => st.tp > 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum SampleSort {
    #[default]
    Default,
    WorstErrors,
    MostFp,
    MostFn,
}

impl SampleSort {
    pub const ALL: [Self; 4] = [Self::Default, Self::WorstErrors, Self::MostFp, Self::MostFn];
    pub fn label(self) -> &'static str {
        match self {
            Self::Default => "Order",
            Self::WorstErrors => "Worst",
            Self::MostFp => "Most FP",
            Self::MostFn => "Most FN",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleErrorStats {
    pub tp: u32,
    pub fp: u32,
    pub fn_count: u32,
    pub mean_iou: Option<f32>,
}

impl SampleErrorStats {
    pub fn total_errors(&self) -> u32 {
        self.fp.saturating_add(self.fn_count)
    }
    pub fn has_errors(&self) -> bool {
        self.fp > 0 || self.fn_count > 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleFilterCounts {
    pub all: usize,
    pub fp: usize,
    pub fn_count: usize,
    pub tp: usize,
}

#[inline]
fn valid_box(x1: f32, y1: f32, x2: f32, y2: f32) -> bool {
    x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite() && x2 > x1 && y2 > y1
}

/// Classifies a validation sample's predictions (`score >= min_conf`) against its ground truth
/// using greedy highest-confidence same-class matching at IoU ≥ 0.50.
pub fn analyze_sample(sample: &Sample, min_conf: f32) -> SampleErrorStats {
    let gt_valid: Vec<bool> = sample.truth.iter().map(|g| valid_box(g.x1, g.y1, g.x2, g.y2)).collect();
    let mut gt_matched = vec![false; sample.truth.len()];
    let mut kept: Vec<usize> = sample
        .pred
        .iter()
        .enumerate()
        .filter(|(_, p)| p.score.is_finite() && p.score >= min_conf)
        .map(|(i, _)| i)
        .collect();
    let norm = |s: f32| if s == 0.0 { 0.0f32 } else { s };
    kept.sort_by(|&a, &b| {
        norm(sample.pred[b].score).total_cmp(&norm(sample.pred[a].score)).then_with(|| a.cmp(&b))
    });

    let (mut tp, mut iou_sum) = (0u32, 0.0f64);
    for &pred_idx in &kept {
        let p = &sample.pred[pred_idx];
        let pr = (p.x1, p.y1, p.x2, p.y2);
        if !valid_box(pr.0, pr.1, pr.2, pr.3) {
            continue;
        }
        let (mut best, mut thresh) = (None, MATCH_IOU_THRESHOLD);
        for (gt_idx, gt) in sample.truth.iter().enumerate() {
            if !gt_valid[gt_idx] || gt.class != p.class || gt_matched[gt_idx] {
                continue;
            }
            let iou = box_iou(pr, (gt.x1, gt.y1, gt.x2, gt.y2));
            if iou >= thresh {
                (thresh, best) = (iou, Some((gt_idx, iou)));
            }
        }
        if let Some((gt_idx, iou)) = best {
            gt_matched[gt_idx] = true;
            tp += 1;
            iou_sum += iou;
        }
    }
    let valid_gt = gt_valid.iter().filter(|&&v| v).count() as u32;
    SampleErrorStats {
        tp,
        fp: (kept.len() as u32).saturating_sub(tp),
        fn_count: valid_gt.saturating_sub(tp),
        mean_iou: if tp > 0 { Some((iou_sum / tp as f64) as f32) } else { None },
    }
}

pub fn count_sample_filters(analyzed: &[(usize, &Sample, SampleErrorStats)]) -> SampleFilterCounts {
    let mut c = SampleFilterCounts { all: analyzed.len(), ..Default::default() };
    for (_, _, st) in analyzed {
        c.fp += usize::from(st.fp > 0);
        c.fn_count += usize::from(st.fn_count > 0);
        c.tp += usize::from(st.tp > 0);
    }
    c
}

pub fn filter_and_sort_samples(
    analyzed: Vec<(usize, &Sample, SampleErrorStats)>,
    filter: SampleErrorFilter,
    sort: SampleSort,
) -> Vec<(usize, &Sample, SampleErrorStats)> {
    let mut out: Vec<_> = analyzed.into_iter().filter(|(_, _, st)| filter.matches(st)).collect();
    let iou_key = |st: &SampleErrorStats| st.mean_iou.unwrap_or(if st.has_errors() { 0.0 } else { 2.0 });
    match sort {
        SampleSort::Default => {}
        SampleSort::WorstErrors => out.sort_by(|a, b| {
            b.2.total_errors()
                .cmp(&a.2.total_errors())
                .then_with(|| b.2.fn_count.cmp(&a.2.fn_count))
                .then_with(|| b.2.fp.cmp(&a.2.fp))
                .then_with(|| iou_key(&a.2).total_cmp(&iou_key(&b.2)))
                .then_with(|| a.0.cmp(&b.0))
        }),
        SampleSort::MostFp => out.sort_by(|a, b| {
            b.2.fp
                .cmp(&a.2.fp)
                .then_with(|| b.2.total_errors().cmp(&a.2.total_errors()))
                .then_with(|| a.0.cmp(&b.0))
        }),
        SampleSort::MostFn => out.sort_by(|a, b| {
            b.2.fn_count
                .cmp(&a.2.fn_count)
                .then_with(|| b.2.total_errors().cmp(&a.2.total_errors()))
                .then_with(|| a.0.cmp(&b.0))
        }),
    }
    out
}

pub fn ordered_filtered_samples(
    samples: &[Sample],
    min_conf: f32,
    filter: SampleErrorFilter,
    sort: SampleSort,
) -> Vec<Sample> {
    let analyzed = samples.iter().enumerate().map(|(i, s)| (i, s, analyze_sample(s, min_conf))).collect();
    filter_and_sort_samples(analyzed, filter, sort).into_iter().map(|(_, s, _)| s.clone()).collect()
}

/// Saved sample epochs in dropdown order, excluding the live "Latest" slot.
pub(crate) fn sample_epochs(latest: u32) -> Vec<u32> {
    (1..latest).rev().filter(|&e| e == 1 || e % 5 == 0).collect()
}

impl FoloApp {
    pub(super) fn samples_panel(
        &mut self,
        r: &Run,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = theme(cx);
        let images = if self.eval_split(r) == "train" { "training" } else { "validation" };
        let views = [SampleView::Both, SampleView::Predictions, SampleView::Truth];
        let seg = self.ui_ctx(window, cx).seg(
            "samples-view",
            &["Both", "Predicted", "Truth"],
            views.iter().position(|v| *v == self.sample_view).unwrap_or(0),
            move |this, i, _| this.sample_view = views[i],
        );

        let latest = self.evaluated_epoch(r);
        let past = sample_epochs(latest);
        let picked = self.sample_epoch.filter(|e| *e < latest);
        let epoch_sel = picked.and_then(|e| past.iter().position(|p| *p == e)).map_or(0, |i| i + 1);
        let mut options = vec![(format!("Latest (epoch {latest})").into(), None)];
        options.extend(past.iter().map(|e| (SharedString::from(format!("Epoch {e}")), None)));
        let current: SharedString = picked.map_or("Latest".into(), |e| format!("Epoch {e}").into());
        let rid = r.id.clone();
        let picker = (latest > 1).then(|| {
            self.select(
                "samples-epoch",
                current,
                options,
                epoch_sel,
                window,
                cx,
                Rc::new(move |this, i, _, cx| {
                    let e = if i == 0 { None } else { past.get(i - 1).copied() };
                    if e != this.sample_epoch {
                        this.sample_epoch = e;
                        this.store.samples.remove(&rid);
                        this.store.samples_stale.remove(&rid);
                        this.store.samples_refreshing.remove(&rid);
                        this.store.samples_refresh_error.remove(&rid);
                        this.ensure_samples(&rid, cx);
                    }
                    cx.notify();
                }),
            )
        });

        let conf = self.sample_conf;
        let (lo, hi, step) = SAMPLE_CONF;
        let slider = self.slider("sample-conf", conf, lo, hi, step, window, cx);
        let conf_tip = format!("Minimum confidence · {conf:.2}");
        let conf_ring = self.ring(&self.fh("sample-conf", cx), window);
        let classes = self.run_classes(r);
        let refresh_failed =
            latest > 0 && self.sample_epoch.is_none() && self.store.samples_refresh_error.contains_key(&r.id);
        let samples_failed = latest > 0
            && (self.store.samples.get(&r.id).is_some_and(|l| l.error().is_some()) || refresh_failed);
        let retry_anchor = self.passing_anchor("run-samples-retry", samples_failed, cx);

        let body = match self.store.samples.get(&r.id) {
            _ if latest == 0 => div()
                .child(empty_state(
                    &t,
                    "icons/image.svg",
                    "No evaluation yet",
                    &format!("Predictions on up to 8 fixed {images} images appear after the first epoch."),
                    Tone::Neutral,
                ))
                .into_any_element(),
            Some(Load::Ready(s)) => {
                let (all_samples, epoch) = (s.samples.clone(), s.epoch);
                let total = all_samples.len();
                let (view, active_filter, active_sort) =
                    (self.sample_view, self.sample_error_filter, self.sample_sort);
                let analyzed: Vec<_> = all_samples
                    .iter()
                    .enumerate()
                    .map(|(i, smp)| (i, smp, analyze_sample(smp, conf)))
                    .collect();
                let counts = count_sample_filters(&analyzed);
                let matched = filter_and_sort_samples(analyzed, active_filter, active_sort);
                let matched_total = matched.len();
                const FIRST: usize = 8;
                let limit = if self.sample_show_all { matched_total } else { FIRST };
                let shown_samples: Vec<_> =
                    matched.into_iter().take(limit).map(|(_, smp, st)| (smp.clone(), st)).collect();

                let filter_chips: Vec<AnyElement> = [
                    (
                        "smp-filter-all",
                        "All",
                        SampleErrorFilter::All,
                        counts.all as u64,
                        "Show all validation samples",
                    ),
                    (
                        "smp-filter-fp",
                        "FP",
                        SampleErrorFilter::Fp,
                        counts.fp as u64,
                        "Samples with false-positive detections (FP > 0)",
                    ),
                    (
                        "smp-filter-fn",
                        "FN",
                        SampleErrorFilter::Fn,
                        counts.fn_count as u64,
                        "Samples with missed ground-truth objects (FN > 0)",
                    ),
                    (
                        "smp-filter-tp",
                        "TP",
                        SampleErrorFilter::Tp,
                        counts.tp as u64,
                        "Samples with matched true-positive detections (TP > 0)",
                    ),
                ]
                .into_iter()
                .map(|(key, label, filter, cnt, help)| {
                    self.chip(
                        key,
                        label,
                        active_filter == filter,
                        None,
                        Some(cnt),
                        window,
                        cx,
                        act(move |this, _, cx| {
                            this.sample_error_filter = filter;
                            cx.notify();
                        }),
                    )
                    .tooltip(tip(help, None))
                    .into_any_element()
                })
                .collect();
                let sort_labels: Vec<&str> = SampleSort::ALL.iter().map(|s| s.label()).collect();
                let sort_seg = self.ui_ctx(window, cx).seg(
                    "smp-sort",
                    &sort_labels,
                    SampleSort::ALL.iter().position(|&s| s == active_sort).unwrap_or(0),
                    |this, i, cx| {
                        this.sample_sort = SampleSort::ALL[i.min(SampleSort::ALL.len() - 1)];
                        cx.notify();
                    },
                );
                let error_bar = (!all_samples.is_empty())
                    .then(|| hbetween(8.).pb(px(6.)).child(hwrap(6.).children(filter_chips)).child(sort_seg));

                let mut tiles: Vec<AnyElement> = shown_samples
                    .iter()
                    .enumerate()
                    .map(|(n, (smp, stats))| {
                        let img = self.image(&smp.dataset_id, &smp.image_id, ImgKind::Thumb, cx);
                        let mut boxes = Vec::new();
                        if view != SampleView::Predictions {
                            boxes.extend(smp.truth.iter().map(|b| DrawBox {
                                truth: true,
                                ..DrawBox::new(b.class, b.x1, b.y1, b.x2, b.y2)
                            }));
                        }
                        if view != SampleView::Truth {
                            boxes.extend(smp.pred.iter().filter(|p| p.score >= conf).map(|p| DrawBox {
                                label: classes.get(p.class as usize).cloned().map(Into::into),
                                score: Some(p.score),
                                ..DrawBox::new(p.class, p.x1, p.y1, p.x2, p.y2)
                            }));
                        }
                        let failed = img.is_none() && self.thumb_unavailable(&smp.dataset_id, &smp.image_id);
                        let painted = image_canvas(
                            &t,
                            img,
                            (smp.width as f32, smp.height as f32),
                            boxes,
                            Fit::Cover,
                            true,
                            false,
                        );
                        let mut square = div()
                            .w_full()
                            .relative()
                            .rounded(px(radius::MD))
                            .overflow_hidden()
                            .bg(t.bg_inset)
                            .child(painted)
                            .when(failed, |s| s.child(crate::screens::unavailable_mark(&t, true)));
                        square.style().aspect_ratio = Some(1.0);
                        let key = format!("smp-{n}");
                        if self.ring(&self.fh(key.clone(), cx), window) {
                            self.hint_keys(
                                "Enter opens the sample in the inspector, with this epoch's predictions",
                            );
                        }
                        let (ds, image, run) = (smp.dataset_id.clone(), smp.image_id.clone(), r.id.clone());
                        let gkey = SharedString::from(key.clone());
                        let tile = div()
                            .id(gkey.clone())
                            .grow_min0()
                            .rounded(px(radius::MD))
                            .cursor_pointer()
                            .tooltip(tip(
                                format!(
                                    "TP {} · FP {} · FN {} · Open in the inspector",
                                    stats.tp, stats.fp, stats.fn_count
                                ),
                                None,
                            ))
                            .child(
                                square.relative().child(
                                    div()
                                        .id(SharedString::from(format!("smp-edge-{n}")))
                                        .absolute()
                                        .inset_0()
                                        .rounded(px(radius::MD))
                                        .border_2()
                                        .border_color(folo_ui::transparent_black())
                                        .group_hover(gkey.clone(), |s| {
                                            s.border_1().border_color(t.line_strong)
                                        })
                                        .group_active(gkey.clone(), |s| {
                                            s.border_2().border_color(t.text_secondary)
                                        }),
                                ),
                            )
                            .child(div().w_full().pt(px(6.)).child(sample_error_badges(&t, stats)))
                            .group(gkey);
                        self.bind(
                            tile,
                            &key,
                            radius::MD,
                            window,
                            cx,
                            act(move |this, w, cx| {
                                this.open_sample(ds.clone(), image.clone(), run.clone(), w, cx)
                            }),
                        )
                        .into_any_element()
                    })
                    .collect();

                let (empty_filter, refresh_notice) = {
                    let mut ui = self.ui_ctx(window, cx);
                    let empty = (tiles.is_empty() && total > 0).then(|| {
                        let reset = ui.sec("smp-filter-reset", "Show all samples", None, |this, w, cx| {
                            this.sample_error_filter = SampleErrorFilter::All;
                            let fh = this.fh("smp-filter-all", cx);
                            w.focus(&fh);
                            cx.notify();
                        });
                        hbetween(12.)
                            .pad_xy(12., 20.)
                            .rounded(px(radius::MD))
                            .bg(t.bg_inset)
                            .child(
                                text(ty::SM, t.text_tertiary).whitespace_normal().child(format!(
                                    "No samples match this filter at confidence ≥ {conf:.2}."
                                )),
                            )
                            .child(reset)
                    });
                    let notice = refresh_failed.then(|| {
                        let rid = r.id.clone();
                        let retry =
                            ui.retry("run-samples-retry", move |this, _, cx| this.retry_samples(&rid, cx));
                        hstack(8.)
                            .flex_none()
                            .child(text(ty::SM, t.danger_text).child("Latest refresh failed"))
                            .child(retry)
                    });
                    (empty, notice)
                };
                if !tiles.is_empty() {
                    while !tiles.len().is_multiple_of(PER_ROW) {
                        tiles.push(div().grow_min0().into_any_element());
                    }
                }
                let (mut rows, mut it) = (Vec::new(), tiles.into_iter().peekable());
                while it.peek().is_some() {
                    rows.push(div().flex().items_start().gap(px(8.)).children(it.by_ref().take(PER_ROW)));
                }
                let scope_note = if active_filter == SampleErrorFilter::All {
                    shown_of(shown_samples.len(), total, images)
                } else {
                    format!(
                        "{} of {} matching (from {})",
                        shown_samples.len(),
                        matched_total,
                        shown_of(total, total, images)
                    )
                };
                let mode_note = match view {
                    SampleView::Predictions => format!("predictions with score ≥ {conf:.2}"),
                    SampleView::Truth => format!("ground-truth labels · error badges at score ≥ {conf:.2}"),
                    SampleView::Both => format!("ground truth and predictions with score ≥ {conf:.2}"),
                };
                let expand = (matched_total > FIRST).then(|| {
                    let label = if self.sample_show_all {
                        "Show fewer".into()
                    } else {
                        format!("Show all {matched_total} samples")
                    };
                    self.ui_ctx(window, cx).sec("smp-more", &label, None, |app, _, cx| {
                        app.sample_show_all = !app.sample_show_all;
                        cx.notify();
                    })
                });
                vstack(8.)
                    .pad(16.)
                    .children(error_bar)
                    .children(empty_filter)
                    .children(rows)
                    .children(expand)
                    .child(
                        hbetween(12.)
                            .child(
                                tnum_sm(
                                    t.text_tertiary,
                                    format!("Epoch {epoch} · {scope_note} · {mode_note}"),
                                )
                                .min_w_0(),
                            )
                            .children(refresh_notice),
                    )
                    .into_any_element()
            }
            Some(Load::Failed(e)) => {
                let (msg, rid) = (e.message.clone(), r.id.clone());
                self.ui_ctx(window, cx)
                    .failed_row(&t, msg, "run-samples-retry", move |this, _, cx| this.retry_samples(&rid, cx))
            }
            _ => vstack(8.)
                .pad(16.)
                .children((0..2).map(|row| {
                    div().flex().gap(px(8.)).children((0..PER_ROW).map(move |i| {
                        let mut sq = div().w_full().child(skeleton(&t, format!("smp{}", row * PER_ROW + i)));
                        sq.style().aspect_ratio = Some(1.0);
                        div().grow_min0().child(sq)
                    }))
                }))
                .into_any_element(),
        };

        let tools = hbetween(12.)
            .px(px(16.))
            .pt(px(10.))
            .child(div().flex_1().min_w(px(180.)).flex().flex_wrap().gap(px(12.)).children(
                classes.into_iter().enumerate().map(|(i, name)| {
                    hstack(6.)
                        .child(class_swatch(&t, i as u32, 8.))
                        .child(text(ty::SM, t.text_secondary).child(name))
                }),
            ))
            .child(
                hstack(8.)
                    .id("sample-conf-field")
                    .relative()
                    .flex_none()
                    .tooltip(tip(conf_tip.clone(), Some("← →")))
                    .when(conf_ring, |d| d.child(focus_tip(&t, format!("{conf_tip} · ← → adjust"), 20.)))
                    .child(text(ty::SM, t.text_tertiary).child("Min confidence"))
                    .child(div().w(px(120.)).child(slider))
                    .child(tnum_sm(t.text_primary, format!("{conf:.2}")).w(px(28.))),
            );
        flex_panel(&t)
            .child(
                panel_header(
                    &t,
                    if images == "training" { "Training samples" } else { "Validation samples" },
                )
                .child(hstack(8.).child(seg).children(picker)),
            )
            .child(tools)
            .children(retry_anchor)
            .child(body)
            .into_any_element()
    }
}

fn sample_error_badges(t: &Theme, st: &SampleErrorStats) -> AnyElement {
    if !st.has_errors() && st.tp == 0 {
        return div().flex().items_center().child(badge(t, "Clean", Tone::Neutral)).into_any_element();
    }
    hwrap(4.)
        .child(badge(t, format!("TP {}", st.tp), if st.tp > 0 { Tone::Success } else { Tone::Neutral }))
        .when(st.fp > 0, |d| d.child(badge(t, format!("FP {}", st.fp), Tone::Danger)))
        .when(st.fn_count > 0, |d| d.child(badge(t, format!("FN {}", st.fn_count), Tone::Warning)))
        .into_any_element()
}

fn shown_of(shown: usize, total: usize, images: &str) -> String {
    let noun = if total == 1 { "image" } else { "images" };
    if shown < total {
        format!("{shown} of {total} fixed {images} {noun}")
    } else {
        format!("{total} fixed {images} {noun}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{BBox, ScoredBox};

    fn gt(class: u32, r: [f32; 4]) -> BBox {
        BBox { class, x1: r[0], y1: r[1], x2: r[2], y2: r[3] }
    }
    fn pred(class: u32, score: f32, r: [f32; 4]) -> ScoredBox {
        ScoredBox { class, name: format!("c{class}"), score, x1: r[0], y1: r[1], x2: r[2], y2: r[3] }
    }
    fn sample(id: &str, truth: Vec<BBox>, pred: Vec<ScoredBox>) -> Sample {
        Sample { image_id: id.into(), dataset_id: "ds_1".into(), width: 640, height: 480, truth, pred }
    }

    #[test]
    fn caption_epochs_tp_fp_fn_and_error_sorting() {
        for (s, t, k, w) in [
            (8, 16, "validation", "8 of 16 fixed validation images"),
            (8, 12, "training", "8 of 12 fixed training images"),
            (3, 3, "validation", "3 fixed validation images"),
            (1, 1, "validation", "1 fixed validation image"),
        ] {
            assert_eq!(shown_of(s, t, k), w);
        }
        for (latest, want) in
            [(23, vec![20, 15, 10, 5, 1]), (20, vec![15, 10, 5, 1]), (2, vec![1]), (1, vec![])]
        {
            assert_eq!(sample_epochs(latest), want);
        }

        let s = sample(
            "img_a",
            vec![gt(0, [0., 0., 100., 100.]), gt(1, [200., 200., 300., 300.])],
            vec![
                pred(0, 0.60, [0., 0., 100., 100.]),
                pred(0, 0.50, [0., 0., 100., 100.]),
                pred(0, 0.90, [200., 200., 300., 300.]),
            ],
        );
        let st_low = analyze_sample(&s, 0.25);
        assert_eq!((st_low.tp, st_low.fp, st_low.fn_count), (1, 2, 1));
        assert!((st_low.mean_iou.unwrap() - 1.0).abs() < 1e-5);
        let st_high = analyze_sample(&s, 0.80);
        assert_eq!((st_high.tp, st_high.fp, st_high.fn_count, st_high.mean_iou), (0, 1, 2, None));

        let nan_s = sample(
            "nan",
            vec![gt(0, [0., 0., 100., 100.])],
            vec![
                pred(0, 0.9, [f32::NAN, 0., 100., 100.]),
                pred(0, f32::NAN, [0., 0., 100., 100.]),
                pred(0, 0.8, [50., 50., 50., 100.]),
            ],
        );
        let st = analyze_sample(&nan_s, 0.25);
        assert_eq!((st.tp, st.fp, st.fn_count), (0, 2, 1));

        let all = [
            sample("clean", vec![gt(0, [0., 0., 100., 100.])], vec![pred(0, 0.9, [0., 0., 100., 100.])]),
            sample("only_fn", vec![gt(0, [0., 0., 50., 50.]), gt(0, [100., 100., 150., 150.])], vec![]),
            sample(
                "only_fp",
                vec![],
                vec![
                    pred(0, 0.9, [0., 0., 50., 50.]),
                    pred(0, 0.8, [60., 60., 110., 110.]),
                    pred(0, 0.7, [120., 120., 170., 170.]),
                ],
            ),
            sample(
                "mixed",
                vec![gt(0, [0., 0., 100., 100.]), gt(1, [200., 200., 300., 300.])],
                vec![pred(0, 0.9, [0., 0., 100., 100.]), pred(0, 0.7, [400., 400., 450., 450.])],
            ),
        ];
        let analyzed =
            || all.iter().enumerate().map(|(i, s)| (i, s, analyze_sample(s, 0.25))).collect::<Vec<_>>();
        assert_eq!(
            count_sample_filters(&analyzed()),
            SampleFilterCounts { all: 4, fp: 2, fn_count: 2, tp: 2 }
        );
        for (filter, sort, want) in [
            (SampleErrorFilter::All, SampleSort::WorstErrors, vec!["only_fp", "only_fn", "mixed", "clean"]),
            (SampleErrorFilter::Fp, SampleSort::MostFp, vec!["only_fp", "mixed"]),
            (SampleErrorFilter::Fn, SampleSort::MostFn, vec!["only_fn", "mixed"]),
            (SampleErrorFilter::Tp, SampleSort::Default, vec!["clean", "mixed"]),
        ] {
            let ids: Vec<&str> = filter_and_sort_samples(analyzed(), filter, sort)
                .into_iter()
                .map(|(_, s, _)| s.image_id.as_str())
                .collect();
            assert_eq!(ids, want);
        }
    }
}
