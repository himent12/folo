//! Playground page layout, visible detection/export helpers, and validation sample selection.

use crate::screens::kit::prelude::*;

use super::{BatchQaFilter, col};
use crate::api::{ImageInfo, ModelMetrics, PredictResponse, ScoredBox, Split};
use crate::app::FoloApp;
use crate::controls::Btn;
use crate::screens::page_header;
use crate::theme::theme;
use crate::ui::{Tone, counted, operating_conf};
use crate::viz::DrawBox;

/// Picks up to `cap` validation images for the Playground sample strip: annotated images first, then
/// background (0-box) validation images so false-positive checks and background-only val splits still
/// offer clickable samples.
pub(crate) fn pick_val_samples(images: &[ImageInfo], cap: usize) -> Vec<ImageInfo> {
    let mut out: Vec<ImageInfo> =
        images.iter().filter(|m| m.split == Split::Val && !m.boxes.is_empty()).take(cap).cloned().collect();
    if out.len() < cap {
        out.extend(
            images
                .iter()
                .filter(|m| m.split == Split::Val && m.boxes.is_empty())
                .take(cap - out.len())
                .cloned(),
        );
    }
    out
}

/// Tooltip copy for a validation sample tile, calling out background (0-box) images explicitly.
pub(super) fn sample_tile_tip(m: &ImageInfo) -> String {
    let file = crate::screens::datasets::file_name(&m.file);
    let name = if file.is_empty() { m.id.as_str() } else { file };
    if m.boxes.is_empty() {
        format!("{name} · background · 0 boxes")
    } else {
        format!("{name} · {}", counted(m.boxes.len() as u64, "box", "boxes"))
    }
}

/// The confidence Playground offers as "Use … (best F1)": the model's best-F1 threshold, unless the
/// model found nothing (precision and recall 0).
pub(super) fn offered_conf(m: &ModelMetrics) -> Option<f32> {
    operating_conf(m.best_f1_conf, m.precision, m.recall)
}

/// Filters `boxes` by confidence threshold and optional class index.
#[cfg(test)]
pub(crate) fn filter_detections(boxes: &[ScoredBox], conf: f32, class: Option<u32>) -> Vec<&ScoredBox> {
    boxes.iter().filter(|b| b.score >= conf && class.is_none_or(|c| b.class == c)).collect()
}

/// Formats the currently visible Playground detections as pretty-printed JSON for clipboard or file export.
#[allow(clippy::too_many_arguments)]
pub(crate) fn detections_json(
    inference: Option<super::inference::Enhancement>,
    effective: Option<&crate::api::EffectiveInference>,
    truncated: bool,
    model: &str,
    image: &str,
    conf: f32,
    per_class_conf: Option<&std::collections::BTreeMap<u32, f32>>,
    iou: Option<f32>,
    class_filter: Option<u32>,
    boxes: &[&ScoredBox],
) -> anyhow::Result<String> {
    #[derive(serde::Serialize)]
    struct Export<'a> {
        #[serde(skip_serializing_if = "Option::is_none")]
        inference: Option<super::inference::Enhancement>,
        #[serde(skip_serializing_if = "Option::is_none")]
        effective: Option<&'a crate::api::EffectiveInference>,
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        truncated: bool,
        model: &'a str,
        image: &'a str,
        #[serde(flatten)]
        filter: super::PlayExportFilter<'a>,
        detections: &'a [&'a ScoredBox],
    }
    Ok(serde_json::to_string_pretty(&Export {
        inference,
        effective,
        truncated,
        model,
        image,
        filter: super::PlayExportFilter::new(conf, per_class_conf, iou, class_filter),
        detections: boxes,
    })?)
}

fn to_draw_boxes(boxes: Vec<&ScoredBox>, active: Option<usize>) -> Vec<DrawBox> {
    boxes
        .into_iter()
        .enumerate()
        .map(|(i, b)| DrawBox {
            label: Some(b.name.clone().into()),
            score: Some(b.score),
            highlight: active == Some(i),
            dim: active.is_some_and(|h| h != i),
            ..DrawBox::new(b.class, b.x1, b.y1, b.x2, b.y2)
        })
        .collect()
}

impl FoloApp {
    /// Active effective class filter for Model A detections across stage, rail, hover, Compare A/B, and exports.
    pub(crate) fn play_effective_class(&self) -> Option<u32> {
        if self.play_batch.is_active() {
            self.play_batch.effective_class(self.play_class)
        } else {
            self.play_class
        }
    }

    /// True when batch mode has a non-`All` QA filter active that currently matches zero images.
    pub(crate) fn play_batch_qa_zero_match(&self) -> bool {
        self.play_batch.is_active()
            && self.play_batch.qa_filter != BatchQaFilter::All
            && self.batch_view().indices().next().is_none()
    }

    /// True when batch mode has a non-`All` QA filter active and either zero images match OR the
    /// currently loaded `play_image` belongs to a batch item outside the filtered set.
    pub(crate) fn play_stage_excluded_by_qa(&self) -> bool {
        if !self.play_batch.is_active() || self.play_batch.qa_filter == BatchQaFilter::All {
            return false;
        }
        let view = self.batch_view();
        match self.play_image.as_ref().and_then(|image| image.batch_ref) {
            Some((id, index)) if id == self.play_batch.batch_id => !view.includes(index),
            _ => view.indices().next().is_none(),
        }
    }

    /// Resolves the display name of Model A class `cid` from Model A's class list, current pred, or batch.
    pub(crate) fn play_class_name(&self, cid: u32) -> Option<String> {
        let find_in = |boxes: &[ScoredBox]| {
            boxes.iter().find(|b| b.class == cid && !b.name.trim().is_empty()).map(|b| b.name.clone())
        };
        self.play_shown_model()
            .and_then(|m| m.classes.get(cid as usize))
            .filter(|s| !s.trim().is_empty())
            .cloned()
            .or_else(|| self.play_pred.ready().and_then(|p| find_in(&p.boxes)))
            .or_else(|| {
                self.play_batch.items.iter().find_map(|item| match &item.status {
                    super::BatchItemStatus::Done(res) => find_in(&res.pred.boxes),
                    _ => None,
                })
            })
    }

    /// Boxes of the current prediction that pass the confidence threshold and active class filter.
    pub(crate) fn visible_boxes(&self, p: &PredictResponse, active: Option<usize>) -> Vec<DrawBox> {
        to_draw_boxes(self.play_filter_a(&p.boxes, self.play_effective_class()), active)
    }

    /// Boxes of Model B's prediction that pass the confidence threshold and active class filter.
    pub(crate) fn visible_boxes_b(&self, p: &PredictResponse, active: Option<usize>) -> Vec<DrawBox> {
        to_draw_boxes(self.filter_detections_b(&p.boxes), active)
    }

    /// Copies the currently filtered Playground detections (Single or Compare A/B) as formatted JSON.
    pub(crate) fn copy_play_json(&mut self, cx: &mut Context<Self>) {
        let Some(built) = self.build_play_export_json() else { return };
        match built {
            Ok((json, _, summary)) => {
                let title = if self.play_compare.enabled {
                    "Copied A/B compare JSON"
                } else {
                    "Copied detection JSON"
                };
                self.copy_toast(json, Tone::Success, title, Some(summary.into()), cx);
            }
            Err(e) => self.toast(Tone::Danger, "JSON export failed", Some(e.to_string().into()), cx),
        }
    }

    pub fn playground(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let t = theme(cx);
        let no_models = self.store.models.ready().is_some_and(|m| m.is_empty());
        let blocked = self.open_image_blocked();
        let actions = if no_models {
            Vec::new()
        } else {
            let mut ui = self.kit(window, cx);
            let mode = ui.seg(
                "play-mode",
                &["Single", "Compare A/B"],
                usize::from(self.play_compare.enabled),
                |app, i, cx| app.set_play_compare(i == 1, cx),
            );
            let images = ui.opt_tip(
                "play-open",
                "Open images",
                Btn::Secondary,
                "icons/image-up.svg",
                blocked,
                ("Open one or more images", Some("Ctrl O")),
                Self::pick_image,
            );
            let folder = ui.opt_tip(
                "play-open-folder",
                "Folder",
                Btn::Secondary,
                "icons/folder-open.svg",
                blocked,
                ("Open a folder of images as a batch", None),
                Self::pick_play_folder,
            );
            vec![mode.into_any_element(), images.into_any_element(), folder.into_any_element()]
        };
        let subtitle = if no_models {
            "Run a model on any image."
        } else if self.play_compare.enabled {
            "Compare two models side-by-side on any image. Drop files or a folder anywhere in the window."
        } else {
            "Run a model on any image or folder batch. Drop files or a folder anywhere in the window."
        };
        let header = page_header(&t, "Playground", subtitle, actions);
        // The fitted canvas and side rail must use the same filtered, current results.
        let summary = self.play_compare_on().then(|| self.play_comparison());
        let stage = self.stage(summary.as_ref(), window, cx);
        self.probe_local_gpu(cx);
        let side = (!self.store.models.ready().is_some_and(|m| m.is_empty()))
            .then(|| self.play_side(summary.as_ref(), window, cx));
        col(16.)
            .size_full()
            .px(px(self.gutter()))
            .py(px(20.))
            .child(header)
            .child(div().flex_1().min_h_0().flex().gap(px(16.)).child(stage).children(side))
            .into_any_element()
    }

    fn active_det(
        &self,
        prefix: &str,
        n: usize,
        hover: Option<usize>,
        window: &Window,
        cx: &mut Context<Self>,
    ) -> Option<usize> {
        let focused = (0..n).find(|i| self.fh(format!("{prefix}-{i}"), cx).is_focused(window));
        let hover = hover.filter(|&i| i < n);
        if self.kb { focused.or(hover) } else { hover.or(focused) }
    }

    /// The detection being inspected: under the pointer, or a keyboard-focused row.
    pub fn play_active(&self, window: &Window, cx: &mut Context<Self>) -> Option<usize> {
        let n = self
            .play_pred
            .ready()
            .map_or(0, |p| self.play_filter_a(&p.boxes, self.play_effective_class()).len());
        self.active_det("det", n, self.play_hover, window, cx)
    }

    /// The Model B detection being inspected in Compare mode.
    pub fn play_active_b(&self, window: &Window, cx: &mut Context<Self>) -> Option<usize> {
        let n = self.play_compare.pred_b.ready().map_or(0, |p| self.filter_detections_b(&p.boxes).len());
        self.active_det("det-b", n, self.play_compare.hover_b, window, cx)
    }
}

#[cfg(test)]
mod tests {

    use super::super::test_util::open_compare_sample;
    use super::*;
    use crate::store::Load;

    fn val_img(id: &str, file: &str, split: Split, n: usize) -> ImageInfo {
        let b = crate::api::BBox { class: 0, x1: 10., y1: 10., x2: 50., y2: 50. };
        ImageInfo { id: id.into(), file: file.into(), split, width: 640, height: 480, boxes: vec![b; n] }
    }

    #[test]
    fn best_f1_and_val_sample_selection() {
        for (p, r, c, want) in [
            (0., 0., Some(1.0), None),
            (0.4, 0., Some(1.0), Some(1.0)),
            (0.8, 0.6, Some(1.0), Some(1.0)),
            (0.8, 0.6, None, None),
        ] {
            assert_eq!(
                offered_conf(&ModelMetrics {
                    map50: 0.,
                    map50_95: 0.,
                    precision: p,
                    recall: r,
                    best_f1_conf: c
                }),
                want
            );
        }
        let images = [
            val_img("t1", "train/a.jpg", Split::Train, 2),
            val_img("bg1", "val/bg_1.jpg", Split::Val, 0),
            val_img("ann1", "val/ann_1.jpg", Split::Val, 3),
            val_img("bg2", "val/bg_2.jpg", Split::Val, 0),
            val_img("ann2", "val/ann_2.jpg", Split::Val, 1),
            val_img("bg3", "val/bg_3.jpg", Split::Val, 0),
        ];
        let picked = pick_val_samples(&images, 4);
        assert_eq!(picked.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(), ["ann1", "ann2", "bg1", "bg2"]);
        assert_eq!(
            (sample_tile_tip(&picked[0]), sample_tile_tip(&picked[1]), sample_tile_tip(&picked[2])),
            (
                "ann_1.jpg · 3 boxes".into(),
                "ann_2.jpg · 1 box".into(),
                "bg_1.jpg · background · 0 boxes".into()
            )
        );
        let bg_only = [
            val_img("t1", "train/a.jpg", Split::Train, 4),
            val_img("bg1", "val/empty_a.jpg", Split::Val, 0),
            val_img("bg2", "val/empty_b.jpg", Split::Val, 0),
        ];
        assert_eq!(
            pick_val_samples(&bg_only, 4).iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            ["bg1", "bg2"]
        );
    }

    #[test]
    fn play_compare_class_filter_keeps_keyboard_focus_during_pending_batch_reload() {
        let mut h = open_compare_sample(false);
        h.drive_frame(|this, w, cx| {
            this.focus_key("play-cmp-cls-a", w, cx);
            (this.kb, this.play_pred, this.play_pred_pending) = (true, Load::Loading, true);
            (this.play_compare.pred_b, this.play_compare.pred_b_pending) = (Load::Loading, true);
            cx.notify();
        });
        h.key_down("tab");
        h.drive(|this, w, cx| {
            assert!(
                this.fh("play-cmp-cls-b", cx).is_focused(w) && !this.fh("nav-Overview", cx).is_focused(w)
            );
        });
    }

    #[test]
    fn play_thresholds_virtualise_and_tab_reveals_focused_rows_in_both_directions() {
        use crate::app::{Route, test_helpers::AppHarness};

        let mut h = AppHarness::open_keys(1280., 800., crate::theme::Mode::Dark);
        let classes: Vec<String> = (0..80).map(|i| format!("part_{i:02}")).collect();
        h.drive_settle(|this, w, cx| {
            this.navigate(Route::Playground, w, cx);
        });
        h.drive_settle(|this, _w, cx| {
            if let Some(models) = this.store.models.ready_mut() {
                for m in models.iter_mut() {
                    m.classes = classes.clone();
                }
            }
            this.play_thresholds.expanded = true;
            cx.notify();
        });

        let (top_children, max_off) = h.read(|t| {
            (t.play_thresh_scroll.children_count(), f32::from(t.play_thresh_scroll.max_offset().height))
        });
        assert!(
            top_children > 0 && top_children < 40,
            "expected threshold rows to be culled, mounted {top_children} children for 80 classes"
        );
        assert!(max_off > 1500.0, "expected full 80-row scrollable height, got max_off={max_off}");

        // Tab forward from row 0 across the 210 px scrollport: reveal chain must scroll play_thresh_scroll down.
        h.focus("play-cls-thr-dec-0");
        for _ in 0..24 {
            h.press_settle("tab");
        }
        h.assert_focused("play-cls-thr-dec-12");
        let scrolled_down = h.read(|t| f32::from(-t.play_thresh_scroll.offset().y));
        assert!(
            scrolled_down > 0.0,
            "Tab traversal past the 210 px threshold viewport should reveal focused rows (scroll_y={scrolled_down})"
        );

        // Start scrolled to the bottom on row 79 and Shift+Tab upward: reveal chain must scroll back up.
        h.drive_settle(|this, _w, cx| {
            this.play_thresh_scroll.set_offset(folo_ui::point(px(0.), px(-max_off)));
            cx.notify();
        });
        h.focus("play-cls-thr-inc-79");
        let bottom_y = h.read(|t| f32::from(-t.play_thresh_scroll.offset().y));
        for _ in 0..24 {
            h.press_settle("shift-tab");
        }
        h.assert_focused("play-cls-thr-inc-67");
        let scrolled_up = h.read(|t| f32::from(-t.play_thresh_scroll.offset().y));
        assert!(
            scrolled_up < bottom_y,
            "Shift+Tab upward past the threshold viewport should scroll back up (before={bottom_y}, after={scrolled_up})"
        );
    }
}
