//! A run's validation samples panel: eight of the fixed evaluation images at an epoch, with the
//! view (Both / Predicted / Truth), the epoch picker and the minimum confidence.

use std::rc::Rc;

use folo_ui::prelude::FluentBuilder;
use folo_ui::{
    AnyElement, Context, InteractiveElement, IntoElement, ParentElement, SharedString,
    StatefulInteractiveElement, Styled, Window, div, px,
};

use super::sample_errors::{
    SampleErrorFilter, SampleErrorStats, SampleSort, analyze_sample, count_sample_filters,
    filter_and_sort_samples,
};
use super::{RunDivExt, flex_panel, hbetween, hstack, hwrap, vstack};
use crate::api::Run;
use crate::app::{FoloApp, SampleView, act};
use crate::controls::{focus_tip, tip};
use crate::screens::image_canvas;
use crate::store::{ImgKind, Load};
use crate::theme::{Theme, radius, theme, ty};
use crate::ui::*;
use crate::viz::{DrawBox, Fit};

pub(crate) const SAMPLE_CONF: (f32, f32, f32) = (0.25, 0.95, 0.05);
const PER_ROW: usize = 4;

pub(super) fn sample_epochs(latest: u32) -> Vec<u32> {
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
            move |this, i, _, _| this.sample_view = views[i],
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
                let shown_samples: Vec<_> =
                    matched.into_iter().take(8).map(|(_, smp, st)| (smp.clone(), st)).collect();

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
                    |this, i, _, cx| {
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
                            .when(failed, |s| s.child(crate::screens::unavailable_mark(&t, true)))
                            .child(
                                div()
                                    .absolute()
                                    .left(px(5.))
                                    .bottom(px(5.))
                                    .max_w(folo_ui::relative(0.92))
                                    .pad_xy(4., 2.)
                                    .rounded(px(radius::SM))
                                    .bg(crate::theme::alpha(t.bg_app, 0.84))
                                    .child(sample_error_badges(&t, stats)),
                            );
                        square.style().aspect_ratio = Some(1.0);
                        let key = format!("smp-{n}");
                        if self.ring(&self.fh(key.clone(), cx), window) {
                            self.hint_keys(
                                "Enter opens the sample in the inspector, with this epoch's predictions",
                            );
                        }
                        let (ds, image, run) = (smp.dataset_id.clone(), smp.image_id.clone(), r.id.clone());
                        let tile = div()
                            .id(SharedString::from(key.clone()))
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
                                        .group_hover(SharedString::from(key.clone()), |s| {
                                            s.border_1().border_color(t.line_strong)
                                        })
                                        .group_active(SharedString::from(key.clone()), |s| {
                                            s.border_2().border_color(t.text_secondary)
                                        }),
                                ),
                            )
                            .group(SharedString::from(key.clone()));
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
                        let retry = ui.sec(
                            "run-samples-retry",
                            "Retry",
                            Some("icons/refresh-cw.svg"),
                            move |this, _, cx| this.retry_samples(&rid, cx),
                        );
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
                vstack(8.)
                    .pad(16.)
                    .children(error_bar)
                    .children(empty_filter)
                    .children(rows)
                    .child(
                        hbetween(12.)
                            .child(
                                text(ty::SM, t.text_tertiary)
                                    .min_w_0()
                                    .tnum()
                                    .child(format!("Epoch {epoch} · {scope_note} · {mode_note}")),
                            )
                            .children(refresh_notice),
                    )
                    .into_any_element()
            }
            Some(Load::Failed(e)) => {
                let (msg, rid) = (e.message.clone(), r.id.clone());
                self.ui_ctx(window, cx)
                    .retry_row(&t, "run-samples-retry", msg, move |this, _, cx| this.retry_samples(&rid, cx))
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
                    .child(text(ty::SM, t.text_primary).tnum().w(px(28.)).child(format!("{conf:.2}"))),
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
    use super::{sample_epochs, shown_of};

    #[test]
    fn caption_and_epoch_picker() {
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
    }
}
