//! The Playground page's layout, and what it shows: the boxes that pass and the one inspected.

use folo_ui::{AnyElement, Context, IntoElement, ParentElement, Styled, Window, div, px};

use super::batch_qa::BatchQaFilter;
use super::{BtnState, col};
use crate::api::{PredictResponse, ScoredBox};
use crate::app::{FoloApp, act};
use crate::screens::page_header;
use crate::theme::theme;
use crate::ui::Tone;
use crate::viz::DrawBox;

/// Filters `boxes` by confidence threshold and optional class index.
#[cfg(test)]
pub(crate) fn filter_detections(boxes: &[ScoredBox], conf: f32, class: Option<u32>) -> Vec<&ScoredBox> {
    boxes.iter().filter(|b| b.score >= conf && class.is_none_or(|c| b.class == c)).collect()
}

/// Formats the currently visible Playground detections as pretty-printed JSON for clipboard or file export.
pub(crate) fn detections_json(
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
        model: &'a str,
        image: &'a str,
        conf: f32,
        #[serde(skip_serializing_if = "Option::is_none")]
        per_class_conf: Option<&'a std::collections::BTreeMap<u32, f32>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        iou: Option<f32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        class_filter: Option<u32>,
        detections: &'a [&'a ScoredBox],
    }
    Ok(serde_json::to_string_pretty(&Export {
        model,
        image,
        conf,
        per_class_conf: per_class_conf.filter(|m| !m.is_empty()),
        iou,
        class_filter,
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
            && self.play_batch_filtered_indices().is_empty()
    }

    /// True when batch mode has a non-`All` QA filter active and either zero images match OR the
    /// currently loaded `play_image` belongs to a batch item outside the filtered set.
    pub(crate) fn play_stage_excluded_by_qa(&self) -> bool {
        if !self.play_batch.is_active() || self.play_batch.qa_filter == BatchQaFilter::All {
            return false;
        }
        let filtered = self.play_batch_filtered_indices();
        filtered.is_empty()
            || matches!(
                self.play_image.as_ref().and_then(|img| img.batch_ref),
                Some((bid, idx)) if bid == self.play_batch.batch_id && !filtered.contains(&idx)
            )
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
                    super::batch::BatchItemStatus::Done(res) => find_in(&res.pred.boxes),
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
                cx.write_to_clipboard(folo_ui::ClipboardItem::new_string(json));
                let title = if self.play_compare.enabled {
                    "Copied A/B compare JSON"
                } else {
                    "Copied detection JSON"
                };
                self.toast(Tone::Success, title, Some(summary.into()), cx);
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
            let st = |msg: &'static str, kbd| blocked.map_or(BtnState::Tip(msg.into(), kbd), BtnState::Off);
            vec![
                self.segmented(
                    "play-mode",
                    &["Single", "Compare A/B"],
                    usize::from(self.play_compare.enabled),
                    window,
                    cx,
                    std::rc::Rc::new(|this, i, _, cx| this.set_play_compare(i == 1, cx)),
                )
                .into_any_element(),
                self.sec_btn(
                    "play-open",
                    "Open images",
                    "icons/image-up.svg",
                    st("Open one or more images", Some("Ctrl O")),
                    window,
                    cx,
                    act(|this, w, cx| this.pick_image(w, cx)),
                ),
                self.sec_btn(
                    "play-open-folder",
                    "Folder",
                    "icons/folder-open.svg",
                    st("Open a folder of images as a batch", None),
                    window,
                    cx,
                    act(|this, w, cx| this.pick_play_folder(w, cx)),
                ),
            ]
        };
        let subtitle = if no_models {
            "Run a model on any image."
        } else if self.play_compare.enabled {
            "Compare two models side-by-side on any image. Drop files or a folder anywhere in the window."
        } else {
            "Run a model on any image or folder batch. Drop files or a folder anywhere in the window."
        };
        let header = page_header(&t, "Playground", subtitle, actions);
        let stage = self.stage(window, cx);
        self.probe_local_gpu(cx);
        let side =
            (!self.store.models.ready().is_some_and(|m| m.is_empty())).then(|| self.play_side(window, cx));
        col(16.)
            .size_full()
            .px(px(self.gutter()))
            .pt(px(20.))
            .pb(px(20.))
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
    use folo_ui::{KeyDownEvent, Keystroke, PlatformInput};

    use super::super::test_util::open_compare_sample;
    use crate::app::tests::drive;
    use crate::store::Load;

    #[test]
    fn play_compare_class_filter_keeps_keyboard_focus_during_pending_batch_reload() {
        let (mut app, window) = open_compare_sample(false);
        drive(&mut app, window, |this, w, cx| {
            this.focus_key("play-cmp-cls-a", w, cx);
            (this.kb, this.play_pred, this.play_pred_pending) = (true, Load::Loading, true);
            (this.play_compare.pred_b, this.play_compare.pred_b_pending) = (Load::Loading, true);
            cx.notify();
        });
        app.frame(window.into());
        app.simulate_input(
            window.into(),
            PlatformInput::KeyDown(KeyDownEvent {
                keystroke: Keystroke::parse("tab").unwrap(),
                is_held: false,
            }),
        );
        app.run_until_idle();
        app.frame(window.into());
        drive(&mut app, window, |this, w, cx| {
            assert!(
                this.fh("play-cmp-cls-b", cx).is_focused(w) && !this.fh("nav-Overview", cx).is_focused(w)
            );
        });
    }
}
